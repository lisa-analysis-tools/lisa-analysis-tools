"""Sample a run's cards and host memory until its process ends; one CSV line per sample.

Per card: utilisation, memory used in all, and the part held by the run's main process and by its other
processes (the card workers). Host: resident memory of the main process and of its descendants, and the
shared-memory segments of this user in /dev/shm (counted once, though both sides map them).

    python run_monitor.py <pid of the run> <out.csv> <physical cards, e.g. 0,1,2> [interval in s, default 1]

Reads nvidia-smi and /proc only; touches no card.
"""

import os
import subprocess
import sys
import time

pid, out, cards = int(sys.argv[1]), sys.argv[2], [int(c) for c in sys.argv[3].split(",")]
interval = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0
PAGE = os.sysconf("SC_PAGE_SIZE")
ME = os.getuid()


def smi(query: str, kind: str) -> list:
    text = subprocess.run(
        ["nvidia-smi", f"--query-{kind}={query}", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=30,
    ).stdout
    return [[x.strip() for x in line.split(",")] for line in text.strip().splitlines() if line.strip()]


uuid_to_index = {u: int(i) for i, u in smi("index,uuid", "gpu")}


def descendants(root: int) -> set:
    children: dict = {}
    for entry in os.listdir("/proc"):
        if entry.isdigit():
            try:
                with open(f"/proc/{entry}/stat") as f:
                    ppid = int(f.read().rsplit(")", 1)[1].split()[1])
            except OSError:
                continue
            children.setdefault(ppid, []).append(int(entry))
    found, todo = set(), [root]
    while todo:
        for child in children.get(todo.pop(), []):
            if child not in found:
                found.add(child)
                todo.append(child)
    return found


def rss(p: int) -> int:
    try:
        with open(f"/proc/{p}/statm") as f:
            return int(f.read().split()[1]) * PAGE
    except OSError:
        return 0


def shm_bytes() -> int:
    total = 0
    for name in os.listdir("/dev/shm"):
        try:
            st = os.stat(f"/dev/shm/{name}")
        except OSError:
            continue
        if st.st_uid == ME:
            total += st.st_blocks * 512
    return total


G = 2**30
with open(out, "w") as f:
    cols = ["t"]
    for c in cards:
        cols += [f"util{c}", f"mem{c}", f"main{c}", f"other{c}"]
    cols += ["host_main", "host_children", "nchildren", "shm"]
    f.write(",".join(cols) + "\n")
    start = time.time()
    while os.path.exists(f"/proc/{pid}"):
        kids = descendants(pid)
        gpu = {int(i): (float(u), float(m) / 1024) for i, u, m in smi("index,utilization.gpu,memory.used", "gpu")}
        per_card = {c: [0.0, 0.0] for c in cards}
        for u, p, m in smi("gpu_uuid,pid,used_memory", "compute-apps"):
            card, p = uuid_to_index.get(u), int(p)
            if card in per_card and (p == pid or p in kids):
                per_card[card][0 if p == pid else 1] += float(m) / 1024
        row = [f"{time.time() - start:.1f}"]
        for c in cards:
            row += [f"{gpu[c][0]:.0f}", f"{gpu[c][1]:.2f}", f"{per_card[c][0]:.2f}", f"{per_card[c][1]:.2f}"]
        row += [f"{rss(pid) / G:.2f}", f"{sum(rss(k) for k in kids) / G:.2f}", str(len(kids)), f"{shm_bytes() / G:.2f}"]
        f.write(",".join(row) + "\n")
        f.flush()
        time.sleep(interval)

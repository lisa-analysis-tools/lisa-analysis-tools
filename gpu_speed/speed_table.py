"""The tables of gpu_speed.sh.

    python speed_table.py profile REPORT.sqlite OUT.json     what the time of each call goes into
    python speed_table.py table RESULTS SPEED.json           the table of all variants; collects all numbers

`RESULTS` holds what speed_calls.py wrote: VARIANT.json with the times, VARIANT.npz with the results,
and profile_VARIANT.json from the first command.
"""
import json
import re
import sqlite3
import sys
from pathlib import Path

import numpy as np

ORDER = ("lto", "fewer", "fewer-lto", "classes", "classes-lto", "blocks", "whole", "raw", "raw-direct")
#: What one step adds: the second against the first.
STEPS = (("fewer", "classes"), ("fewer-lto", "classes-lto"), ("classes-lto", "blocks"))
#: The two calls that the fit repeats most.
IMPORTANT = ("step at fixed dimension: 4096 rows", "lookup likelihood: 4096 rows")


# ---- the profile
def length(*groups, window):
    """How long at least one of the intervals in `groups` is active inside `window`."""
    x = np.concatenate([g for g in groups]) if groups else np.zeros((0, 2))
    x = np.clip(x[(x[:, 1] > window[0]) & (x[:, 0] < window[1])], *window)
    total, end = 0.0, window[0]
    for a, b in x[np.argsort(x[:, 0])]:
        if b > end:
            total, end = total + b - max(a, end), b
    return total


def read_profile(path):
    """`{call: times}` from a report of nsys that was exported to sqlite. Milliseconds per call, in
    this order, each only while none of the earlier ones is going on: kernels, copies, allocate and
    free, waiting for an idle device, and the rest (Python, and launching)."""
    db = sqlite3.connect(path)
    tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master")}
    strings = dict(db.execute("SELECT id, value FROM StringIds"))

    def spans(table, name=None):
        if table not in tables:
            return np.zeros((0, 2))
        if name is None:
            rows = db.execute(f"SELECT start, end FROM {table} WHERE end IS NOT NULL").fetchall()
        else:
            rows = [r[:2] for r in db.execute(f"SELECT start, end, nameId FROM {table} WHERE end IS NOT NULL")
                    if re.search(name, strings.get(r[2], ""))]
        return np.array(rows, dtype=float).reshape(-1, 2)

    kernels = spans("CUPTI_ACTIVITY_KIND_KERNEL")
    copies = np.concatenate([spans("CUPTI_ACTIVITY_KIND_MEMCPY"), spans("CUPTI_ACTIVITY_KIND_MEMSET")])
    api = "CUPTI_ACTIVITY_KIND_RUNTIME"
    memory = spans(api, r"^cu(da)?(Mem)?(Malloc|Alloc|Free)")
    waiting = spans(api, "Synchronize")
    columns = {r[1] for r in db.execute("PRAGMA table_info(NVTX_EVENTS)")}
    out = {}
    for row in db.execute("SELECT start, end, text" + (", textId" if "textId" in columns else ", NULL") + " FROM NVTX_EVENTS"):
        text = row[2] or strings.get(row[3], "")
        if row[1] is None or not text.startswith("call|"):
            continue
        _, n, call = text.split("|", 2)
        window, steps, before = (float(row[0]), float(row[1])), [], 0.0
        groups = (kernels, copies, memory, waiting)
        for i in range(len(groups)):
            now = length(*groups[:i + 1], window=window)
            steps.append(now - before)
            before = now
        inside = lambda g: int(((g[:, 0] >= window[0]) & (g[:, 0] < window[1])).sum())
        per = lambda ns: float(ns) / 1e6 / int(n)
        out[call] = dict(zip(("kernels", "copies", "memory", "waiting"), map(per, steps)),
                         rest=per(window[1] - window[0] - before), total=per(window[1] - window[0]),
                         launches=inside(kernels) / int(n), allocations=inside(memory) / int(n))
    return out


# ---- the table
def split(call):
    """Name, number, and the rest of the size: `swap: 256 rows` is ("swap", 256, "rows")."""
    what, size = call.split(": ")
    n, rest = size.split(" ", 1)
    return what, int(n), rest


def groups_of(calls):
    """Calls that differ only in the first number, the largest last."""
    out = {}
    for c in calls:
        if ": " in c:
            what, n, rest = split(c)
            out.setdefault((what, rest.split(", ")[-1]), []).append((n, c))
    return {k: [c for _, c in sorted(v)] for k, v in out.items()}


def spread(t):
    return 0.5 * (t["high"] - t["low"]) / t["median"]


def fixed_part(calls, times):
    """Share of the largest call that does not grow with the number of sources."""
    if len(calls) < 2:
        return None
    (n1, t1), (n2, t2) = [(split(c)[1], times[c]["median"]) for c in calls[-2:]]
    return min(1.0, max(0.0, (t1 - n1 * (t2 - t1) / (n2 - n1)) / t2))


def line(call, times, variants, idle, fixed, drift):
    percent = lambda x: f"{'-':>7s}" if x is None else f"{100 * x:6.0f}%"
    t = times["now"][call]
    row = f"{call:58s}{1e3 * t['median']:10.3f} {100 * spread(t):3.0f}%{percent(idle)}{percent(fixed)}"
    for v in variants:
        o = times[v].get(call)
        if o is None:
            row += f"{'-':>12s}"
            continue
        gain = t["median"] / o["median"]
        same = abs(gain - 1) <= max(spread(t) + spread(o), drift)
        row += f"{gain:10.2f}x{'~' if same else ' '}"
    return row


def table(folder, collected):
    folder = Path(folder)
    read = lambda name: json.loads((folder / f"{name}.json").read_text()) if (folder / f"{name}.json").exists() else None
    times = {v: t for v in ("now",) + ORDER + ("now-again",) if (t := read(v))}
    if "now" not in times:
        print("there is no result of the variant 'now'")
        return 1
    profile = {v: p for v in times if (p := read(f"profile_{v}"))}
    Path(collected).write_text(json.dumps(dict(times=times, profile=profile), indent=1))
    now, variants = times["now"], [v for v in ORDER if v in times]

    def idle(call):          # the kernels from the profile, the whole from the run without profiler
        p = profile.get("now", {}).get(call)
        return None if p is None else min(1.0, max(0.0, 1 - p["kernels"] / (1e3 * now[call]["median"])))

    again = {c: t["median"] / now[c]["median"] - 1 for c, t in times.get("now-again", {}).items() if c in now}
    drift = max(map(abs, again.values()), default=0.0)
    head = f"{'':58s}{'now':>10s}{'+-':>5s}{'idle':>7s}{'fixed':>7s}" + "".join(f"{v:>12s}" for v in variants)
    groups = groups_of(now)
    print("Milliseconds per call now, then how many times faster each variant is (1.00 = the same).")
    print("  ~      not more than the noise: the spread of the blocks, or the change of 'now' when it is repeated at the end")
    print("  idle   share of the call in which no kernel runs: Python, launching, allocating, copying, waiting")
    print("  fixed  share of the call that does not grow with the number of sources or rows\n")
    print(head)
    for calls in groups.values():
        print(line(calls[-1], times, variants, idle(calls[-1]), fixed_part(calls, now), drift))
    print("\nThe same for smaller numbers of sources or rows:")
    for calls in groups.values():
        for c in calls[:-1]:
            print(line(c, times, variants, idle(c), None, drift))
    small = [c for c in now if c.startswith("only")]
    if small:
        print()
    for c in small:
        print(f"{c:58s}{1e3 * now[c]['median']:10.3f} {100 * spread(now[c]):3.0f}%")

    steps = [(a, b) for a, b in STEPS if a in times and b in times]
    if steps:
        print("\nThe later steps against the variant before them, how many times faster:")
        print(f"{'':58s}" + "".join(f"{f'{a} -> {b}':>26s}" for a, b in steps))
        for c in [c for calls in groups.values() for c in calls]:
            row = f"{c:58s}"
            for a, b in steps:
                x, y = times[a].get(c), times[b].get(c)
                if x is None or y is None:
                    row += f"{'-':>26s}"
                    continue
                gain = x["median"] / y["median"]
                row += f"{gain:24.2f}x" + ("~" if abs(gain - 1) <= max(spread(x) + spread(y), drift) else " ")
            if "x" in row[58:]:
                print(row)

    for v, p in profile.items():
        print(f"\nWhat the time goes into, '{v}', milliseconds per call, under the profiler:")
        print(f"{'':58s}{'total':>9s}{'kernels':>9s}{'copies':>9s}{'memory':>9s}{'waiting':>9s}{'rest':>9s}"
              f"{'launches':>10s}{'alloc+free':>11s}")
        last = [c[-1] for c in groups.values() if c[-1] in p]
        for c in sorted(last, key=lambda c: c not in IMPORTANT):
            x = p[c]
            print(f"{c:58s}" + "".join(f"{x[k]:9.3f}" for k in ("total", "kernels", "copies", "memory", "waiting", "rest"))
                  + f"{x['launches']:10.0f}{x['allocations']:11.0f}")

    if again:
        print("\n'now' once more at the end, against the first time:")
        for c, change in again.items():
            print(f"  {c}: {100 * change:+.1f} %")
    print("\nLargest difference of the results against 'now', relative to the largest value:")
    with np.load(folder / "now.npz") as ref:
        for v in variants:
            with np.load(folder / f"{v}.npz") as x:
                off = {k: float(np.abs(x[k] - ref[k]).max() / np.abs(ref[k]).max()) for k in ref.files if k in x.files}
            worst = max(off, key=off.get) if off else None
            print(f"  {v}: " + (f"{off[worst]:.1e} ({worst}), {len(off)} results" if off else "nothing to compare"))
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] not in ("profile", "table"):
        sys.exit(__doc__)
    if sys.argv[1] == "profile":
        Path(sys.argv[3]).write_text(json.dumps(read_profile(sys.argv[2]), indent=1))
    else:
        sys.exit(table(*sys.argv[2:]))

"""Batch of the heterodyned-template harness on the mojito sources, and its summary.

Runs ``heterodyned_templates.py`` once per (stage, source), ONE process at a time, in the order of
STAGES (each stage is useful on its own). Resumable: a run whose table ends with its "done" line,
or that left a ``.skipped`` / ``.failed`` marker, is not run again; start the batch again to go on.
Between runs it waits while a file ``PAUSE`` exists in the output folder, and while another
python process holds more than 2 GB (the heavy slot is shared). A run above 16 GB resident or 90
minutes is stopped and marked skipped. One line per finished run goes to ``progress.log``; the
summary (``SUMMARY.md``) is rewritten after every run, and by ``--summary`` at any time. To rerun
some stages after a change, move their tables to a subfolder (``a2_uncapped/`` holds the first
MBHB tables) and start the batch with ``--stages``: the tables still in place are not rerun.

    nohup python scripts/validation/mojito_batch.py --mojito PATH > /dev/null 2>&1 &
    python scripts/validation/mojito_batch.py --mojito PATH --stages S2 S4 S5  # MBHB rerun
    python scripts/validation/mojito_batch.py --summary
"""

import argparse
import os
import re
import subprocess
import sys
import time
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
HARNESS = os.path.join(HERE, "heterodyned_templates.py")
OUT = os.path.join(HERE, "heterodyned_out", "mojito")
HOME = os.path.expanduser("~")
FEW_ENV = {
    "FEW_FILE_ALLOW_DOWNLOAD": "0",
    "FEW_FILE_EXTRA_PATHS": os.path.join(HOME, "Library/Application Support/few/v2.1.0/download"),
}
PHENTAX_PATH = [
    os.path.join(HOME, ".claude/jobs/c75107a3/tmp/bbhx_overlay"),
    os.path.join(HOME, "reps/packages/Phentax/src"),
]
DAY = 86400.0
LIMIT_KB, LIMIT_S, OTHER_KB = 16e6, 5400.0, 2e6  # 16 GB, 90 min; another heavy process: 2 GB
COMMON = ["--scales", "1", "10", "--precision", "single"]
EMRI_S1 = ["--sampling-dt", "10", "--fallback", "exact", "--pin-fallback-modes"]
MBH_S2 = ["--sampling-dt", "5", "--scale", "12"]
#: The MBHB stages (S2, S4, S5 MBHB) were rerun after two changes; the first tables stay on record.
MBH_RERUN_NOTE = (
    "MBHB tables (S2, S4, S5 MBHB): node grid refined where the reference's envelope varies "
    "fast (`mbh_heterodyned_template` defaults `refine=0.1, lo=0.005`) and noise weights from "
    "the XYZSensitivityBackend of `mojito_input/mojito_run_2` with the window convolved (the "
    "harness's `--noise backend`); the first tables (marching grid only, `lo=0.03`, lisa_psd_x "
    "to 0.1 Hz) and their summary are in `a2_uncapped/`. The EMRI tables still use the earlier "
    "analytic A, E, T weights (`--noise psd`)."
)
ONSET_INSIDE = (4, *range(6, 20))  # rows whose onset falls inside the window at 2e-4 Hz (survey)
FILE_START = 850.5  # the file start after REF [s] (mojito_sources' docstring)


def stages(path):
    """``[(stage, [(kind, index, options)])]`` in the order of the brief."""
    out = [
        ("S1", [("emri", i, EMRI_S1) for i in range(8)]),
        ("S2", [("mbh", i, MBH_S2) for i in range(20)]),
        ("S3", [("emri", i, EMRI_S1 + ["--tail", "0"]) for i in range(8)]),
        ("S4", [("mbh", i, MBH_S2 + ["--start-freq", "2e-4"]) for i in ONSET_INSIDE]),
        ("S5", [("mbh", i, ["--scale", "48"]) for i in (0, 15, 18)] + [("emri", 1, EMRI_S1[2:])]),
    ]
    s6 = []
    try:  # a 36 d window ending one day after the plunge
        sys.path.insert(0, HERE)
        import mojito_sources as ms

        rows = ms.catalogue(path, "emri")
        for i in (3, 1):
            start = rows[i]["t_plunge"] - FILE_START + DAY - 36 * DAY
            window = ["--window", f"{start:.1f}", f"{36 * DAY:.1f}"]
            s6.append(("emri", i, EMRI_S1 + window))
            s6.append(("emri", i, EMRI_S1 + window + ["--tail", "43200"]))
    except Exception as exc:  # noqa: BLE001 - S6 is optional: reported in the log
        log(f"S6 not built: {type(exc).__name__}: {exc}")
    out.append(("S6", s6))
    return out


def stem_of(stage, kind, index, options):
    tail = "_tail43200" if "43200" in options else ""
    return f"{stage}_{kind}{index}{tail}"


def finished(table):
    try:
        with open(table) as f:
            return f.read().rstrip().splitlines()[-1].startswith("done")
    except (OSError, IndexError):
        return False


def log(message):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "progress.log"), "a") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}\n")


def heavy_others(own=None):
    """Python processes above OTHER_KB resident, other than ``own`` (no command lines read)."""
    text = subprocess.run(["ps", "-axo", "pid,rss,comm"], capture_output=True, text=True).stdout
    found = []
    for line in text.splitlines()[1:]:
        pid, rss, comm = line.split(None, 2)
        if "python" in comm.lower() and int(rss) > OTHER_KB and int(pid) not in (own, os.getpid()):
            found.append((int(pid), int(rss)))
    return found


def wait_for_slot():
    said = False
    while os.path.exists(os.path.join(OUT, "PAUSE")) or heavy_others():
        if not said:
            log("waiting: PAUSE file or another heavy python process")
            said = True
        time.sleep(60)


def rss_kb(pid):
    text = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True)
    return int(text.stdout.strip() or 0)


def run_one(path, stage, kind, index, options):
    """One harness process; returns (status, message)."""
    stem = stem_of(stage, kind, index, options)
    cmd = [sys.executable, HARNESS, "--source", kind, "--mojito", path, "--index", str(index)]
    noise = "psd" if kind == "emri" else "backend"
    cmd += COMMON + options + ["--noise", noise, "--tag", stem, "--out", OUT]
    env = dict(os.environ)
    if kind == "emri":
        env.update(FEW_ENV)
    else:
        env["PYTHONPATH"] = os.pathsep.join(PHENTAX_PATH + [env.get("PYTHONPATH", "")]).strip(":")
    logfile = os.path.join(OUT, "logs", stem + ".log")
    os.makedirs(os.path.dirname(logfile), exist_ok=True)
    tic, peak = time.time(), 0
    with open(logfile, "w") as f:
        proc = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
        while proc.poll() is None:
            time.sleep(15)
            peak = max(peak, rss_kb(proc.pid))
            reason = None
            if peak > LIMIT_KB:
                reason = f"skipped: resident {peak / 1e6:.1f} GB > 16 GB"
            elif time.time() - tic > LIMIT_S:
                reason = "skipped: more than 90 minutes"
            if reason:
                proc.kill()
                proc.wait()
                return reason, f"{time.time() - tic:.0f} s, peak {peak / 1e6:.1f} GB"
    took = f"{time.time() - tic:.0f} s, peak {peak / 1e6:.1f} GB"
    if finished(os.path.join(OUT, stem + ".txt")):
        return "done", took
    with open(logfile) as f:
        lines = [line.strip() for line in f if line.strip()]
    errors = [line for line in lines if re.search(r"Error|Exception|Killed", line)]
    return "failed", f"{took}; exit {proc.returncode}: {(errors or lines or ['no output'])[-1]}"


def run_batch(path, only):
    log(f"batch started (pid {os.getpid()})")
    for stage, runs in stages(path):
        if only and stage not in only:
            continue
        for kind, index, options in runs:
            stem = stem_of(stage, kind, index, options)
            table = os.path.join(OUT, stem + ".txt")
            markers = [os.path.join(OUT, stem + s) for s in (".skipped", ".failed")]
            if finished(table) or any(os.path.exists(m) for m in markers):
                continue
            wait_for_slot()
            status, message = run_one(path, stage, kind, index, options)
            log(f"{stem} {status} ({message})")
            if status != "done":
                kind_of = ".skipped" if status.startswith("skipped") else ".failed"
                with open(os.path.join(OUT, stem + kind_of), "w") as f:
                    f.write(f"{status} {message}\n")
            write_summary()
    log("batch finished")


# ---- summary ------------------------------------------------------------------------------------

NUM = r"([-+0-9.e]+|nan|inf)"


def parse(table):
    """The numbers the summary needs from one harness table."""
    text = open(table).read()
    lines = text.splitlines()
    t = {"done": finished(table), "scales": {}, "rows": [], "where": {}}
    for m in re.finditer(
        r"mojito at ([\d.]+) s(?:, threshold ([\de.-]+))?: flat mismatch (\S+), \|h\| (\S+), "
        r"\|d\| (\S+); noise mismatch (\S+), \|h\| (\S+), \|d\| (\S+)",
        text,
    ):
        t.setdefault("mojito", []).append(m.groups())
    for key, pattern in (
        ("snr", r"^SNR ([\d.]+) \(STFT"),
        ("bitequal", r"heterodyned == fallback bit for bit: (\w+)"),
        ("nodes", r"^correction \(\w+\): (\d+) (?:marching )?nodes"),
        ("segments", r"segments (\d+ from tables, \d+ exact, \d+ zero)"),
        ("held", r"arrays held ([\d.]+) MB"),
        ("ratio", r"(\d+ of \d+) \(mode, channel\) terms in ratio form"),
        ("setup_fallback", r"reference set-up ([\d.]+) s; fallback call ([\d.]+) s"),
        ("het_call", r"heterodyned call ([\d.]+) s"),
        ("onset", r"template starts ([-\d.]+) d before the merger, ([-\d.]+) d before"),
    ):
        m = re.search(pattern, text, re.M)
        t[key] = m.groups() if m and len(m.groups()) > 1 else (m.group(1) if m else None)
    scale = None
    for i, line in enumerate(lines):
        m = re.match(r"^scale (\S+): (.*)$", line)
        if m:
            scale = m.group(1)
            t["scales"][scale] = {"paths": m.group(2)}
            continue
        m = re.match(
            rf"^  (err|err free|single\+) over the heterodyned rows: worst {NUM}, "
            rf"median {NUM}",
            line,
        )
        if m and scale:
            t["scales"][scale][m.group(1)] = (m.group(2), m.group(3))
        m = re.match(r"^  free FEW mode list differs from the reference's: (\d+/\d+)", line)
        if m and scale:
            t["scales"][scale]["lists"] = m.group(1)
        m = re.match(
            r"^  scale (\S+), worst direction (.+?) \(err (\S+)\): last 1 tabled (\S+), "
            r"last 2 tabled (\S+), last 4 tabled (\S+)",
            line,
        )
        if m:
            t["where"][
                m.group(1)
            ] = f"{m.group(2)}: last 1/2/4 tabled {m.group(4)}/{m.group(5)}/{m.group(6)}"
        m = re.match(r"^  scale (\S+), worst direction (.+?): <delta", line)
        if m and i + 1 < len(lines):
            share = re.search(r"first day of the signal (\S+),", lines[i + 1])
            t["where"][m.group(1)] = f"{m.group(2)}: first day {share.group(1) if share else '?'}"
        path = line[31:52].strip() if len(line) >= 93 else ""
        if path.startswith(("heterodyned", "fallback", "raised")) and scale is None:
            try:
                row = dict(
                    label=line[:14].strip(),
                    scale=float(line[15:20]),
                    path=line[31:52].strip(),
                    dh2=line[21:30].strip(),
                    drift=line[53:62].strip(),
                    err=line[63:72].strip(),
                )
            except ValueError:
                continue
            t["rows"].append(row)
    return t


def number(text):
    try:
        return float(str(text).strip("()"))
    except (TypeError, ValueError):
        return float("nan")


def worst(t, scale, key="err"):
    v = t["scales"].get(scale, {}).get(key)
    return f"{v[0]} / {v[1]}" if v else "-"


def write_summary():
    tables = {}
    for name in sorted(os.listdir(OUT)) if os.path.isdir(OUT) else []:
        if re.match(r"^S\d_(emri|mbh)\d+.*\.txt$", name):
            try:
                tables[name[:-4]] = parse(os.path.join(OUT, name))
            except Exception as exc:  # noqa: BLE001 - one unreadable table does not stop the rest
                tables[name[:-4]] = {"error": str(exc), "scales": {}, "rows": [], "where": {}}
    md = [
        "# Heterodyned templates on the mojito sources: summary",
        f"\nWritten {time.strftime('%Y-%m-%d %H:%M')} from {len(tables)} tables "
        "(an unfinished table shows what it has). Worst / median `err` = sqrt(<delta|delta>).\n",
        MBH_RERUN_NOTE + "\n",
    ]

    def section(title, head, rows, reading="Reading: to be written when the batch is done."):
        md.append(f"\n## {title}\n")
        md.append("| " + " | ".join(head) + " |")
        md.append("|" + "---|" * len(head))
        md.extend("| " + " | ".join(str(c) for c in r) + " |" for r in rows)
        md.append(f"\n{reading}\n")

    def get(stem):
        return tables.get(stem)

    def sources(stage):
        return [s for s in tables if s.startswith(stage + "_") and "tail43200" not in s]

    rows = []
    for stem in sources("S1") + sources("S2"):
        for g in get(stem).get("mojito", []):
            dt, eps, fm, fh, fd, nm, nh, nd = g
            rows.append([stem.split("_")[1], eps or "-", f"{dt} s", fm, nm, nh, nd])
    section(
        "1. Templates against mojito (fallback at the catalogue parameters, data's 2.5 s)",
        ["source", "threshold", "spacing", "mm flat", "mm noise", "|h| noise", "|d| noise"],
        rows,
    )

    rows = []
    for stem in sources("S1") + sources("S2"):
        t = get(stem)
        reasons = Counter(r["path"] for r in t["rows"])
        drift = max(
            [number(r["drift"]) for r in t["rows"] if number(r["drift"]) < float("inf")]
            or [float("nan")]
        )
        sf = t.get("setup_fallback") or ("-", "-")
        rows.append(
            [
                stem,
                t.get("bitequal"),
                worst(t, "1"),
                worst(t, "10"),
                "; ".join(f"{k} {v}" for k, v in reasons.items()),
                f"{drift:.2e}",
                t.get("nodes"),
                t.get("het_call"),
                sf[1],
                sf[0],
                t.get("held"),
            ]
        )
    section(
        "2. Heterodyned against fallback (S1, S2)",
        [
            "run",
            "ref bit-equal",
            "err 1 step",
            "err 10 steps",
            "paths",
            "max drift",
            "nodes",
            "het call [s]",
            "fallback call [s]",
            "set-up [s]",
            "held [MB]",
        ],
        rows,
    )

    rows = []
    for stem in sources("S1"):
        a, b = get(stem), get(stem.replace("S1_", "S3_"))
        if b is None:
            continue
        rows.append(
            [
                stem.split("_")[1],
                a.get("segments"),
                b.get("segments"),
                a.get("het_call"),
                b.get("het_call"),
                worst(a, "1"),
                worst(b, "1"),
                worst(a, "10"),
                worst(b, "10"),
                a["where"].get("10", "-"),
                b["where"].get("10", "-"),
            ]
        )
    section(
        "3. Open item 1: tail at the end of the data (S1 default tail against S3 tail 0)",
        [
            "source",
            "segments S1",
            "segments S3",
            "het S1 [s]",
            "het S3 [s]",
            "err 1 S1",
            "err 1 S3",
            "err 10 S1",
            "err 10 S3",
            "where S1 (10)",
            "where S3 (10)",
        ],
        rows,
    )

    rows = []
    moving = ("m1", "m2", "t_merge", "ra", "dec")
    for stem in sources("S4"):
        a, b = get(stem.replace("S4_", "S2_")), get(stem)
        if a is None:
            continue

        def movers(t):
            return ", ".join(
                f"{r['label']} {r['err']} ({number(r['dh2']) ** 0.5:.3g})"
                for r in t["rows"]
                if r["label"] in moving and r["scale"] == 1
            )

        onset = b.get("onset") or ("-", "-")
        rows.append(
            [
                stem.split("_")[1],
                worst(a, "1"),
                worst(b, "1"),
                worst(a, "10"),
                worst(b, "10"),
                a["where"].get("1", "-"),
                b["where"].get("1", "-"),
                movers(b),
                onset[0],
            ]
        )
    section(
        "4. Open item 2: MBHB onset inside the data (S2 against S4)",
        [
            "source",
            "err 1 S2",
            "err 1 S4",
            "err 10 S2",
            "err 10 S4",
            "where S2 (1)",
            "where S4 (1)",
            "S4 start-moving err (sqrt dh2), 1 step",
            "S4 onset [d before merger]",
        ],
        rows,
    )

    rows = []
    for stem in sources("S2") + sources("S4"):
        t = get(stem)
        limit = [f"{r['label']}@{r['scale']:g}" for r in t["rows"] if "limit" in r["path"]]
        rows.append([stem, t.get("ratio"), ", ".join(limit) or "none"])
    section(
        "5. Open item 3: zero modes (terms in ratio form of all terms; rows sent back by 'limit')",
        ["run", "ratio-form terms", "rows with reason limit"],
        rows,
    )

    rows = []
    for stem in sources("S1"):
        t = get(stem)
        moj = {g[1]: g[5] for g in t.get("mojito", [])}
        rows.append(
            [
                stem.split("_")[1],
                t["scales"].get("1", {}).get("lists", "-"),
                t["scales"].get("10", {}).get("lists", "-"),
                worst(t, "1"),
                worst(t, "10"),
                worst(t, "1", "err free"),
                worst(t, "10", "err free"),
                moj.get("0.001", "-"),
                moj.get("1e-05", "-"),
            ]
        )
    section(
        "6. Open item 6: pinning (S1)",
        [
            "source",
            "lists differ 1",
            "lists differ 10",
            "err 1",
            "err 10",
            "err free 1",
            "err free 10",
            "mojito mm noise 1e-3",
            "mojito mm noise 1e-5",
        ],
        rows,
    )

    rows = []
    for stem in sources("S5") + [s for s in tables if s.startswith("S6_")]:
        t = get(stem)
        base = get(stem.replace("S5_", "S2_" if "mbh" in stem else "S1_"))
        rows.append(
            [
                stem,
                worst(t, "1"),
                worst(t, "10"),
                t.get("het_call"),
                worst(base, "1") if base and stem.startswith("S5") else "-",
                worst(base, "10") if base and stem.startswith("S5") else "-",
                t.get("segments") or "-",
                t["where"].get("10", "-"),
            ]
        )
    section(
        "7. Controls (S5, against S1/S2 of the same source) and plunge windows (S6)",
        [
            "run",
            "err 1",
            "err 10",
            "het call [s]",
            "base err 1",
            "base err 10",
            "segments",
            "where (10)",
        ],
        rows,
    )

    rows = []
    for name in sorted(os.listdir(OUT)) if os.path.isdir(OUT) else []:
        if name.endswith((".skipped", ".failed")):
            rows.append([name, open(os.path.join(OUT, name)).read().strip()])
    rows += [[s, "table without its done line"] for s, t in tables.items() if not t.get("done")]
    section("8. Failed or skipped", ["run", "message"], rows, reading="")
    with open(os.path.join(OUT, "SUMMARY.md"), "w") as f:
        f.write("\n".join(md) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--mojito", help="mojito data folder (or MOJITO_DATA_PATH)")
    p.add_argument("--stages", nargs="+", help="only these stages (S1 ... S6)")
    p.add_argument("--summary", action="store_true", help="only rewrite SUMMARY.md")
    args = p.parse_args()
    if args.summary:
        write_summary()
        return
    path = args.mojito or os.environ.get("MOJITO_DATA_PATH")
    if not path or not os.path.isdir(path):
        p.error(f"--mojito {path}: no such directory")
    run_batch(path, args.stages)


if __name__ == "__main__":
    main()

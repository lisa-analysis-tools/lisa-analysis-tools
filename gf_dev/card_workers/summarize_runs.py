"""Summarise the check runs of one block folder written by ``make_run_check.py`` and run by a chain script.

Per run: exit, warnings, per-leaf times of the source move, the time per repeat (from the progress bars,
first repeat left out: it carries compilation) and the fixed cost per leaf (leaf time minus its repeats), the
snapshot timings, and from the monitor CSV (``run_monitor.py``) the card-equivalents in use (sum over the
cards of the utilisation) and the peak memory per card and on the host while the move ran. With a backup
of the backend and a resume log: stored against rebuilt likelihoods, and which walkers' sources moved.

    python summarize_runs.py <block folder> <run name> [<run name> ...]

The run's start time is read from ``<block folder>/../chain.log`` (``HH:MM:SS <block>/<name>: start``). The
move's window: it starts after the first iteration (the psd search step), i.e. at the timestamp of "GPU memory
before the MCMC" plus that iteration's time from the outer progress bar, to within a few seconds. (Since
ereborpriors calls ``logging.basicConfig`` at import, most log lines carry no timestamp.)
"""

import datetime as dt
import re
import sys
from pathlib import Path

import h5py
import numpy as np
import yaml

folder, names = Path(sys.argv[1]), sys.argv[2:]
block_dir = folder.name  # "emri" or "mbh"
STAMP = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d),(\d{3})")


def stamp(line: str):
    m = STAMP.match(line)
    return None if m is None else dt.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S").timestamp() + int(m.group(2)) / 1e3


def seconds(clock: str) -> float:
    parts = [int(x) for x in clock.split(":")]
    return float(sum(x * 60**i for i, x in enumerate(reversed(parts))))


def run_start(name: str, first_log_time: float) -> float:
    chain = (folder.parent / "chain.log").read_text()
    m = re.search(rf"^(\d\d:\d\d:\d\d) {block_dir}/{name}: start$", chain, re.M)
    day = dt.datetime.fromtimestamp(first_log_time).date()
    start = dt.datetime.combine(day, dt.time.fromisoformat(m.group(1))).timestamp()
    return start if start <= first_log_time else start - 86400


def monitor_window(csv: Path, t0: float, t1: float) -> dict:
    data = np.genfromtxt(csv, delimiter=",", names=True)
    sel = data[(data["t"] >= t0) & (data["t"] <= t1)]
    cards = sorted(int(c[4:]) for c in data.dtype.names if c.startswith("util"))
    out = {"samples": len(sel)}
    if len(sel):
        out["card_equivalents"] = float(np.mean(sum(sel[f"util{c}"] for c in cards)) / 100)
        out["util_per_card"] = [float(np.mean(sel[f"util{c}"])) for c in cards]
    out["peak_mem"] = [float(data[f"mem{c}"].max()) for c in cards]
    out["peak_main"] = [float(data[f"main{c}"].max()) for c in cards]
    out["peak_workers"] = [float(data[f"other{c}"].max()) for c in cards]
    out["peak_host_main"] = float(data["host_main"].max())
    out["peak_host_children"] = float(data["host_children"].max())
    out["peak_shm"] = float(data["shm"].max())
    return out


def moved_by_walker(h5: Path, branch: str) -> np.ndarray:
    """Per cold-chain walker: how many of its sources differ between the two stored iterations."""
    with h5py.File(h5, "r") as f:
        chain = np.asarray(f[f"global_fit/chain/{branch}"])  # (iteration, 1, temp, walker, leaf, dim)
    return np.any(chain[-1, 0, 0] != chain[0, 0, 0], axis=-1).sum(axis=-1)


for name in names:
    run = folder / name
    g = yaml.safe_load((run / "global.yaml").read_text())
    branch = "emri" if (run / "blocks" / "emri.yaml").exists() and block_dir == "emri" else "mbh"
    b = yaml.safe_load((run / "blocks" / f"{branch}.yaml").read_text())
    nwalkers, ntemps, repeats = g["sampler"]["nwalkers"], g["sampler"]["ntemps"], b["num_prop_repeats"]
    ncards = len(g["compute"]["gpus"])
    lines = (folder / f"{name}.log").read_text().splitlines()
    times = [t for t in (stamp(line) for line in lines) if t is not None]
    print(f"===== {block_dir}/{name}: {ncards} cards, {nwalkers} walkers x {ntemps} temps, {repeats} repeats per leaf")
    print("  ", [line for line in lines if line.startswith("EXIT")][-1:],
          {k: sum(k.lower() in line.lower() for line in lines)
           for k in ("Traceback", "Non-finite", "invariant", "out of date", "leaked")})
    leaf = [(int(m.group(1)), float(m.group(2)))
            for line in lines if (m := re.search(rf"{branch} leaf (\d+) complete \(([\d.]+)s\)", line))]
    if not leaf:
        print("   no leaf completed")
        continue
    cumulative = [0.0] + [c for _, c in leaf]
    durations = np.diff(cumulative)
    text = "\n".join(lines)
    bars: dict = {}  # leaf -> {repeats done: elapsed s}
    for m in re.finditer(rf"{branch} update, leaf (\d+):\s+\d+%\|[^|]*\|\s*(\d+)/(\d+) \[([\d:]+)<", text):
        bars.setdefault(int(m.group(1)), {})[int(m.group(2))] = seconds(m.group(4))
    print("   leaf (in order): time, of which repeats, fixed, s per repeat (from the first printed repeat on)")
    per_repeat = []
    for (i, _), d in zip(leaf, durations):
        bar = bars.get(i, {})
        n = max(bar) if bar else 0
        rep = bar.get(n, float("nan"))
        k = min((x for x in bar if x >= 1), default=0)  # the bar does not always print repeat 1
        steady = (bar[n] - bar[k]) / (n - k) if n > k >= 1 else float("nan")
        per_repeat.append(steady)
        print(f"     leaf {i}: {d:6.1f} s, repeats {rep:5.0f} s, fixed {d - rep:5.1f} s, {steady:.2f} s/repeat")
    later = per_repeat[1:]
    props = nwalkers * ntemps
    print(f"   total {cumulative[-1]:.1f} s; later leaves {np.mean(durations[1:]):.1f} s each, "
          f"{np.mean(later):.2f} s per repeat -> {props / np.mean(later):.0f} proposals/s ({props} per repeat)")
    for line in lines:
        if "lisatools.utils.cardsnapshot" in line and "snapshot" in line:
            print("   ", line.split(" - ")[-1][:160])
        if "ready: pid" in line:
            print("   ", line.split(" - ")[-1][:120])
    start = run_start(name, times[0])
    mcmc = next(stamp(line) for line in lines if "GPU memory before the MCMC" in line)
    first_iteration = seconds(re.search(r" 1/2 \[([\d:]+)<", text).group(1))
    begin = mcmc + first_iteration - start  # the move's start, on the monitor's clock
    mon = monitor_window(folder / f"{name}.mon.csv", begin, begin + cumulative[-1])
    steady_mon = monitor_window(folder / f"{name}.mon.csv", begin + cumulative[1], begin + cumulative[-1])
    fmt = lambda xs: "[" + ", ".join(f"{x:.1f}" for x in xs) + "]"
    print(f"   card-equivalents during the move: {mon.get('card_equivalents', float('nan')):.2f} of {ncards} "
          f"(steady leaves {steady_mon.get('card_equivalents', float('nan')):.2f}); "
          f"utilisation per card {fmt(steady_mon.get('util_per_card', []))} %")
    print(f"   peak card memory over the run (GiB): all {fmt(mon['peak_mem'])}, main process {fmt(mon['peak_main'])}, "
          f"workers {fmt(mon['peak_workers'])}")
    print(f"   peak host memory (GiB): main {mon['peak_host_main']:.1f}, its children {mon['peak_host_children']:.1f}, "
          f"/dev/shm {mon['peak_shm']:.1f}")
    for i, line in enumerate(lines):
        if f"GPU memory after the propose of '{branch}'" in line:
            print("   ", " | ".join(x.split(" - ")[-1].strip() for x in lines[i + 1:i + 1 + ncards]))
    backup = folder / "backup" / f"check_{name}_parameter_estimation_main.h5"
    resume = folder / f"resume_{name}.log"
    if backup.exists() and resume.exists():
        with h5py.File(backup, "r") as f:
            stored = np.asarray(f["global_fit/log_like"])[-1, 0, 0]
        m = re.search(r"initial log likelihood: \[([^\]]+)\]", resume.read_text())
        if m is None:
            print("   resume: no 'initial log likelihood' line")
        else:
            rebuilt = np.array([float(x) for x in m.group(1).split()])
            moved = moved_by_walker(backup, branch)
            per_card = np.array_split(np.arange(nwalkers), ncards)
            print(f"   resume: max |rebuilt - stored| = {np.max(np.abs(rebuilt - stored)):.3e} over {rebuilt.size} walkers"
                  f" (|ln L| ~ {np.abs(stored).max():.3e})")
            for c, walkers in enumerate(per_card):
                print(f"     card {c}: walkers {walkers[0]}-{walkers[-1]}, sources moved {moved[walkers].tolist()}, "
                      f"max |diff| {np.max(np.abs(rebuilt - stored)[walkers]):.3e}")

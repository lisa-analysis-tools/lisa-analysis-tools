#!/usr/bin/env python
"""Look at a run, or compare runs: stages, time, memory, binaries found, and what a refit does.

    python scripts/runs/compare.py RUN_FOLDER [RUN_FOLDER ...] [--since ROW] [--truth gb_truth.npz]

A folder holds a store (``*_testing.h5``) or the extract from a snapshot (``*_extract.h5``). Files that
are missing are left out of the table. Nothing is written. The completeness needs the list of injected
binaries, ``gb_truth_*.npz``, which the monitor page puts into the folder of a run; ``--truth`` names one.
"""
import argparse
import datetime
import glob
import json
import os
import re
import sys

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
import h5py
import numpy as np

SNR_BINS = (0, 6, 7, 8, 10, 1e9)


def store_of(folder):
    # the store, and the extract only without one: the page of a run writes an extract beside its store
    for kind in ("testing", "extract"):
        names = glob.glob(os.path.join(folder, f"*_{kind}.h5"))
        if names:
            return max(names, key=os.path.getmtime)
    sys.exit(f"no store in {folder}")


def stages(path):
    """``{stage: (first row, rows, finished)}`` of the stages that have begun, and the seconds of data."""
    import lisatools

    run = lisatools.open_store(path)
    grid, out = run.domain_settings(), {}
    for name, row in run.stages().dropna(subset=["first_iteration"]).iterrows():
        first, end = int(row["first_iteration"]), int(row["end"]) if row["finished"] else run.iterations
        out[name] = (first, end - first, bool(row["finished"]))
    return out, grid.Nt * grid.layer_dt


def refits(folder):
    """Rows after which the warm start was fitted again to the run itself."""
    out = []
    for name in glob.glob(os.path.join(folder, "warmstart", "self", "*", "DONE.json")):
        with open(name) as f:
            out.append(int(json.load(f)["built_at_row"]))
    return sorted(out)


def times(folder):
    """Seconds from one stored row to the next by stage, from the logs of all jobs."""
    out = {}
    for name in sorted(glob.glob(os.path.join(folder, "slurm_stdout_*.log"))):
        stage = last = None                   # the first row of a job has no row before it: it compiles and loads
        with open(name, errors="replace") as f:
            for line in f:
                if line.startswith("[GF_TIMING] stage="):
                    stage = line.split()[1][len("stage="):]
                elif "[SAVE] save_step" in line:
                    now = datetime.datetime.fromisoformat(line[:19])
                    if last:
                        out.setdefault(stage, []).append((now - last).total_seconds())
                    last = now
    return out


def peak_memory(folder):
    """Highest memory in use on one GPU, in GB, and the memory of the GPU."""
    peak, size = 0.0, 0.0
    for name in glob.glob(os.path.join(folder, "gpu_util_*.csv")):
        with open(name, errors="replace") as f:
            for line in f:
                c = line.split(",")
                try:
                    peak, size = max(peak, float(c[5])), max(size, float(c[6]))
                except (IndexError, ValueError):
                    pass
    return peak / 1024, size / 1024


def read(folder, since):
    with h5py.File(store_of(folder), "r") as f:
        g = f["global_fit"]
        n = int(g.attrs["iteration"])
        inds = g["inds/gb"]
        nw = inds.shape[3]
        rows = np.arange(min(since, n - 1), n)
        count = np.array([inds[i, 0, 0].sum(-1) for i in rows])
        live = inds[n - 1, 0, 0]
        snr = np.sqrt(np.abs(g["sub_backend/gb/h_h"][n - 1]))
        f0 = g["chain/gb"][n - 1, 0, 0][..., 1]
        out = dict(rows=rows, count=count, nw=nw, n=n,
                   bins=np.array([np.histogram(snr[w][live[w]], SNR_BINS)[0] for w in range(nw)]),
                   f0=[f0[w][live[w]] / 1e3 for w in range(nw)], snr=[snr[w][live[w]] for w in range(nw)])
        if "chain/galfor" in g:
            c = g["chain/galfor"][max(0, n - 50):n, 0, 0, :, 0]
            out["galfor"] = (c.mean((0, 1)), c.mean(0).std(0))
        out["lnl"] = g["log_like"][max(0, n - 50):n, 0, 0].mean(0)
    return out


def completeness(run, truth, duration):
    """Share of the injected binaries of SNR > 8 found by a walker, and by any walker."""
    t = np.load(truth, allow_pickle=True)
    tf = np.sort(t["f0"][t["det"] & (t["snr"] > 8)])
    hit = np.zeros((run["nw"], len(tf)), bool)
    for w in range(run["nw"]):
        f = np.sort(run["f0"][w])
        j = 0
        for i, x in enumerate(tf):            # one binary of the run for one injected binary
            while j < len(f) and f[j] < x - 2 / duration:
                j += 1
            if j < len(f) and f[j] <= x + 2 / duration:
                hit[w, i] = True
                j += 1
    return hit.mean(1).mean(), hit.any(0).mean()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--since", type=int, default=0, help="first row to look at")
    ap.add_argument("--truth")
    a = ap.parse_args()
    for folder in a.folders:
        r = read(folder, a.since)
        begun, duration = stages(store_of(folder))
        total = r["count"].mean(1)
        print(f"\n=== {os.path.basename(os.path.abspath(folder))}: {r['nw']} walkers, {r['n']} rows")
        print("stages: " + ", ".join(f"{name} {n} rows from row {first}" + ("" if done else ", not finished")
                                     for name, (first, n, done) in begun.items()))
        print(f"binaries in a walker: {r['count'][-1].mean():.0f} (from {r['count'][-1].min()} to "
              f"{r['count'][-1].max()}); at row {r['rows'][0]}: {r['count'][0].mean():.0f}")
        for lo, hi, x in zip(SNR_BINS, SNR_BINS[1:], r["bins"].T):
            print(f"   SNR {lo:g} to {hi:g}: {x.mean():.0f} +- {x.std():.0f}" if hi < 1e8 else
                  f"   SNR above {lo:g}: {x.mean():.0f} +- {x.std():.0f}")
        truth = a.truth or max(glob.glob(os.path.join(folder, "gb_truth_*.npz")), key=os.path.getmtime, default=None)
        if truth:
            one, some = completeness(r, truth, duration)
            print(f"injected binaries of SNR > 8: {100 * one:.1f} % found by a walker, {100 * some:.1f} % by any")
        if "galfor" in r:
            print("foreground parameters, last 50 rows: "
                  + ", ".join(f"{m:.4g} +- {s:.2g}" for m, s in zip(*r["galfor"])))
        print(f"log-likelihood, last 50 rows: walkers spread over {np.ptp(r['lnl']):.0f}")
        # what a refit does to the number of binaries
        built = [k for k in refits(folder) if r["rows"][0] + 1 < k < r["n"] - 3]
        noise = np.std(total[3:] - total[:-3]) if len(total) > 10 else np.nan
        if built:
            change = np.array([total[k + 2 - r["rows"][0]] - total[k - 1 - r["rows"][0]] for k in built])
            print(f"refits at rows {built}")
            print(f"   change of the mean number in a walker over the next three rows: "
                  f"{np.round(change, 1).tolist()}")
            print(f"   mean {change.mean():.2f} +- {noise / np.sqrt(len(change)):.2f} (from the usual change over three rows)")
        else:
            down = np.argsort(np.diff(total))[:5]
            print("no record of refits; the largest falls in one row: "
                  + ", ".join(f"row {r['rows'][k + 1]}: {np.diff(total)[k]:.1f}" for k in down))
        for stage, t in times(folder).items():
            mean = np.mean(t)
            print(f"{stage}: {len(t)} rows timed, {np.sum(t) / 3600:.1f} h, {mean:.0f} s for a row "
                  f"(half of them below {np.median(t):.0f}), {86400 / max(mean, 1) * r['nw']:.0f} samples per day")
        peak, size = peak_memory(folder)
        if size:
            print(f"highest memory on one GPU: {peak:.1f} of {size:.0f} GB")


if __name__ == "__main__":
    main()

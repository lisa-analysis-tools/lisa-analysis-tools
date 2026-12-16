"""Replay the nine legacy evaluation-count failures against an accuracy-matched prototype.

Reads cached knots only. Use --all for all 18 cases. Prints a JSON record per case.
The exit status covers accuracy and both the raw and matched 1.5x cost gates.
"""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import direct_stft_spike as prototype
import direct_stft_validation as validation
from lisatools.direct_stft import direct_stft

# The nine archived raw cost failures. Grid abbreviations follow make_grids order.
CASES = (
    ("mbh_1e6_5e5_tm20", 0, (1e-4, 1e-5)),
    ("mbh_1e6_5e5_tm20", 2, (1e-4,)),
    ("mbh_1e6_5e5_tm19.6", 0, (1e-4,)),
    ("mbh_3e5_1.5e5_tm20", 0, (1e-4, 1e-5)),
    ("mbh_3e5_1.5e5_tm20", 1, (1e-4,)),
    ("mbh_3e5_1.5e5_tm20", 2, (1e-4, 1e-5)),
)


def score(pixels, ref):
    """Worst relative L2 over every nonzero segment. Empty segments must be exact."""
    norms = np.linalg.norm(ref, axis=(0, 2))
    live = norms > 0
    if not np.all(np.isfinite(pixels)) or np.any(pixels[:, ~live] != 0):
        raise ValueError("Nonfinite pixels or leakage onto an empty segment")
    return float((np.linalg.norm(pixels - ref, axis=(0, 2))[live] / norms[live]).max(initial=0))


def replay(system, name, grid, core_grid, nominal, old, tracks, ref):
    # Score the package on the same independent full-cadence SciPy/NumPy oracle.
    # Measure per-segment counts to distinguish full-cadence work from retries.
    costs = []
    worst = 0.0
    complex_points = rfft_points = 0
    for i in range(len(grid.starts)):
        stats = {}
        h = direct_stft(
            tracks,
            validation.sub_grid(core_grid, slice(i, i + 1)),
            nominal,
            max_depth="full",
            max_pairs=8192,
            stats=stats,
        )
        worst = max(worst, score(h[0], ref[:, i : i + 1]))
        complex_points += sum(stats["fft_points"].values())
        rfft_points += stats["rfft_points"]
        costs.append([stats[k] for k in ("evaluations", "evaluations_full", "redone")])
    count, full, redone = (int(n) for n in np.sum(costs, axis=0))
    trials = []
    for step in range(50):
        setting = nominal * 0.9**step
        info = {}
        h = prototype.direct_stft_from_tracks(
            old, grid, setting, split=True, refine=True, info=info
        )
        err = score(h, ref)
        trials.append(
            dict(
                setting=setting,
                worst=err,
                evaluations=int(info["evals"].sum()),
                evaluations_full=int(info["full_n"].sum()),
                redone=int(info["redone"].sum()),
            )
        )
        if err <= nominal:
            break
    if err > nominal:
        raise RuntimeError(f"No matching prototype for {system}/{name}/{nominal:g}")
    excess = np.array(costs)[:, 0] - info["evals"]
    peak = int(excess.argmax())
    raw_pass = count <= 1.5 * trials[0]["evaluations"]
    matched_pass = count <= 1.5 * trials[-1]["evaluations"]
    return dict(
        system=system,
        grid=name,
        nominal=nominal,
        worst=worst,
        evaluations=count,
        complex_fft_points=complex_points,
        rfft_points=rfft_points,
        evaluations_full=full,
        redone=redone,
        trials=trials,
        calibration_evaluations=sum(t["evaluations"] for t in trials),
        raw_ratio=count / trials[0]["evaluations"],
        matched_ratio=count / trials[-1]["evaluations"],
        peak_excess_segment=peak,
        peak_excess_evaluations=int(excess[peak]),
        raw_pass=raw_pass,
        matched_pass=matched_pass,
        passes=worst <= nominal and raw_pass and matched_pass,
    )


def main():
    args = SimpleNamespace(tukey_alpha=0.1, f_min=validation.F_MIN, f_max=validation.F_MAX)
    grids = prototype.make_grids(args, validation.N_DATA)
    core_grids = validation.prototype_grids()
    passed = True
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="replay all cached system/grid pairs")
    cases = CASES
    if parser.parse_args().all:
        cases = [(s, i, (1e-4, 1e-5)) for s in validation.SYSTEMS for i in range(len(grids))]
    for system, grid_id, tols in cases:
        grid = grids[grid_id]
        with np.load(Path(validation.CACHE) / f"tracks_{system}_30d.npz") as data:
            old = prototype.Tracks(data["x"], data["c"], data["phi"])
        tracks = validation.load_cached(system)
        ref, _, _ = prototype.dense_reference(old, grid)
        for nominal in tols:
            result = replay(
                system, grid.name, grid, core_grids[grid.name], nominal, old, tracks, ref
            )
            print(json.dumps(result, allow_nan=False), flush=True)
            passed &= result["passes"]
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

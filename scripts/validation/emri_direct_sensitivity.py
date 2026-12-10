"""Reference-only direct EMRI sensitivity on the worst two catalogue reference errors.

Run with --rank to read the eight pilot compare JSONLs without loading a waveform.
Run one selected --index per process with its independent pilot --cache and a new --out.
On CUDA, pass --backend cuda12x or cuda13x and a pilot dense cache made on that
backend. Pass --catalogue for the directory containing the eight pilot compare
JSONLs to rank. The default ranks the archived CPU catalogue.
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np

import emri_run2_sweep as sweep
import heterodyned_templates as h
from emri_direct_control import direct_control
from mbh_knot_sweep import norm

CASES = (
    ("catalogue", 30, 0.03),
    ("wider_band", 120, 0.03),
    ("tighter_cubic", 30, 0.003),
    ("exact", 30, -1.0),
)


def ranked_references(directory):
    ranked = []
    for index in range(8):
        path = directory / f"compare{index}.jsonl"
        with path.open() as f:
            rows = [json.loads(line) for line in f]
        if not rows or rows[-1]["kind"] != "complete":
            raise ValueError(f"{path}: catalogue pilot incomplete")
        if rows[0].get("index") != index or rows[0].get("stft_preset") != "run2":
            raise ValueError(f"{path}: wrong source or STFT preset")
        (ref,) = [
            r
            for r in rows
            if r["kind"] == "baseline" and r["direction"] == "reference" and r["scale"] == 0
        ]
        error = ref["direct_vs_dense"]["err"]
        if (
            (ref["direct_n_side"], ref["direct_cubic_tol"]) != CASES[0][1:]
            or not np.isfinite(error)
            or error < 0
        ):
            raise ValueError(f"{path}: incompatible baseline")
        ranked.append((index, error))
    return sorted(ranked, key=lambda pair: (-pair[1], pair[0]))


def measurements(wf, theta, grid, sync, kw, weights, dense, evaluate):
    """Same full-band metric for every case and for the per-segment error breakdown."""
    inner = h.make_inner(weights)
    original = wf.n_side, wf.cubic_tol
    try:
        for case, side, tolerance in CASES:
            wf.n_side, wf.cubic_tol = side, tolerance
            (pixels, freq, start), elapsed = evaluate(wf, theta, grid, sync, **kw)
            direct = pixels[0]
            result = direct_control(inner, direct, dense)
            errors = []
            for j in range(len(grid.start)):
                w = (
                    weights[:, :, j : j + 1]
                    if weights.ndim == 4 and weights.shape[2] > 1
                    else weights
                )
                diff = direct[:, j : j + 1] - dense[:, j : j + 1]
                errors.append(norm(h.make_inner(w), diff))
            counts = sweep.counts(wf.last_segment_mode)
            if case == "exact" and counts[1]:
                raise RuntimeError("The exact control contains track-summed segments")
            yield dict(
                case=case,
                n_side=side,
                cubic_tol=tolerance,
                call_s=elapsed,
                counts=counts,
                segment_err=errors,
                start_freq=freq.tolist(),
                start_time=start.tolist(),
                **result,
            )
    finally:
        wf.n_side, wf.cubic_tol = original


def reference_case(args):
    """Rebuild the pilot sparse source and verify the backend, coordinates and grid of row0."""
    args.phase, args.coverage = "compare", "pilot"
    with np.load(args.cache, allow_pickle=False) as cache:
        cached_setup = json.loads(cache["setup"].item())
        if (cached_setup["index"], cached_setup["backend"]) != (args.index, args.backend):
            raise ValueError("Select the dense cache for this source and backend")
        src, wf, grid, rows, kw, sync, meta = sweep.prepare(args)
        if cached_setup != json.loads(json.dumps(meta)) or rows[0][:2] != ("reference", 0):
            raise ValueError("Dense cache and reference configuration differ")
        dense = cache["row0"]
    preset = sweep.load_stft_preset("run2")
    orbit = (
        wf.orbits
        if args.backend == "cpu"
        else sweep.ms.orbits(
            args.mojito, src.orbit_span(), force_backend="cpu", **preset.orbit_kwargs()
        )
    )
    weights, noise = preset.noise_weights(grid, orbit, input_dt=src.dt)
    return wf, grid, rows[0][2], kw, sync, meta, dense, weights, noise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--catalogue", type=Path, default=Path(__file__).with_name("emri_run2_results"))
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--rank", action="store_true")
    group.add_argument("--index", type=int, choices=range(8))
    p.add_argument("--mojito", default=os.environ.get("MOJITO_DATA_PATH"))
    p.add_argument("--backend", choices=("cpu", "cuda12x", "cuda13x"), default="cpu")
    p.add_argument("--cache", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    try:
        ranking = ranked_references(args.catalogue)
    except (FileNotFoundError, ValueError) as exc:
        p.error(str(exc))
    if args.rank:
        print(json.dumps(ranking))
        return
    if args.index not in dict(ranking[:2]) or not (args.cache and args.out and args.mojito):
        p.error(
            "Select a top-two index and supply its dense cache, Mojito path and new output path"
        )
    if args.out.exists():
        p.error(f"Output already exists: {args.out}")
    wf, grid, theta, kw, sync, meta, dense, weights, noise = reference_case(args)
    with args.out.open("x") as f:

        def emit(row):
            print(json.dumps(row, allow_nan=False), file=f, flush=True)

        emit(dict(kind="setup", ranking=ranking, noise=noise, **meta))
        for row in measurements(wf, theta, grid, sync, kw, weights, dense, sweep.evaluate):
            if row["case"] == "catalogue":
                row["err_minus_catalogue"] = row["err"] - dict(ranking)[args.index]
            emit(dict(kind="reference", **row))
        emit(dict(kind="complete"))


if __name__ == "__main__":
    main()

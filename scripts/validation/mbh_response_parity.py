"""Measure dense on-the-fly versus production pyResponse for one Run 2 MBHB.

Pass a fac6446c row-NN.jsonl to --direct-record and a new filename to --out.
Use the acceptance host's shared waveform lock and a fresh CPU process per binary.
Both generators use the observation window from the reference catalogue row at
both parameter values. Each generator determines its physical signal support.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np


def comparison(oracle, onfly, weights, *, reference_name="pyresponse", candidate_name="onfly"):
    """Weighted residual and normalized mismatch without time or phase alignment."""

    def power(x):
        p = 2 * np.einsum("itf,ijtf,jtf->t", x.conj(), weights, x).real
        if not np.all(np.isfinite(p)) or np.any(p < 0):
            raise ValueError("Invalid noise-weighted segment power")
        return p

    a, b, e = power(oracle), power(onfly), power(onfly - oracle)
    norm_a, norm_b, error = (float(np.sqrt(v.sum())) for v in (a, b, e))
    mismatch = None
    if norm_a and norm_b:
        mismatch = float(0.5 * power(onfly / norm_b - oracle / norm_a).sum())
    live = np.flatnonzero((a > 0) | (b > 0))
    interior = live[1:-1]
    result = dict(
        weighted_error=error,
        mismatch=mismatch,
        relative_error=error / norm_a if norm_a else None,
        interior_error=float(np.sqrt(e[interior].sum())),
        segment_error=np.sqrt(e).tolist(),
    )
    for name, norm, daily in ((reference_name, norm_a, a), (candidate_name, norm_b, b)):
        result[f"{name}_norm"] = norm
        result[f"{name}_segment_norm"] = np.sqrt(daily).tolist()
    for name, pos in (("first", 0), ("middle", len(live) // 2), ("last", -1)):
        k = int(live[pos]) if len(live) else None
        result[name] = dict(segment=k, error=float(np.sqrt(e[k]))) if k is not None else None
    return result


def evaluate(model, theta, runtime, grid):
    start_time = perf_counter()
    pixels, freqs, starts = model(*(np.array([v], dtype=np.float64) for v in theta), **runtime)
    if pixels.shape[:2] != (1, 3) or pixels.ndim != 4 or pixels.shape[3] != grid.num_freqs:
        raise ValueError(f"Unexpected waveform dimensions {pixels.shape}")
    offset = (starts - grid.t0) / grid.duration
    np.testing.assert_allclose(offset, np.rint(offset), atol=1e-8, rtol=0)
    np.testing.assert_allclose(freqs * grid.duration, grid.bin_lo, atol=1e-8, rtol=0)
    out = grid.place(pixels, starts)[0]
    return out, dict(
        elapsed_s=perf_counter() - start_time,
        pixel_sha256=sha256(out.tobytes()).hexdigest(),
        local_start_segment=int(np.rint(offset).item()),
        local_segments=pixels.shape[2],
    )


def measure(index, record, emit, *, production_buffer, reference_cache=None, include_10x=False):
    from correction_backend_results.mbhb19_response_baseline import prepare
    from mbh_native_hermite import archived_steps, selected_trials
    from lisatools.sources import waveformbase
    from lisatools.sources.bbh import waveform

    src, full, onfly, grid, weights, runtime, setup, historical = prepare(
        record, index, production_buffer=production_buffer
    )
    table, sigma = archived_steps(f"S2_mbh{index}")
    scales = [1, 10] if include_10x else [1]
    trials = selected_trials(src.theta, sigma, ["random 0"], scales)
    proposals = {scale: theta for _, scale, theta in trials}
    if list(proposals) != scales:
        raise ValueError(f"Missing archived mixed proposals for row {index}")
    setup.update(
        step_table=table,
        directions="S2 random 0, scale 1, seed 1",
        mixed=dict(zip(src.names, proposals[1], strict=True)),
        proposal_scales=scales,
        sigma=sigma,
        waveform_source_sha256=sha256(Path(waveform.__file__).read_bytes()).hexdigest(),
        waveformbase_source_sha256=sha256(Path(waveformbase.__file__).read_bytes()).hexdigest(),
    )
    if include_10x:
        setup["mixed10"] = dict(zip(src.names, proposals[10], strict=True))
    emit(setup)
    ref = None
    for scale, theta in [(0, src.theta), *proposals.items()]:
        label = {0: "reference", 1: "mixed", 10: "mixed10"}[scale]
        a, pa = evaluate(full, theta, runtime, grid)
        b, pb = evaluate(onfly, theta, runtime, grid)
        metrics = comparison(a, b, weights)
        if label == "reference":
            metrics["direct_archive"] = dict(
                weighted_error=historical["err_vs_ref"],
                mismatch=historical["mismatch"],
                weighted_error_difference=metrics["weighted_error"] - historical["err_vs_ref"],
                mismatch_difference=metrics["mismatch"] - historical["mismatch"],
                largest_segment_difference=float(
                    np.max(
                        np.abs(
                            np.array(metrics["segment_error"])
                            - historical["segment_weighted_error"]
                        )
                    )
                ),
            )
            ref = (a, b)
            if reference_cache:
                with reference_cache.open("xb") as f:
                    np.savez(
                        f,
                        production=a,
                        onfly=b,
                        weights=weights,
                        t0=grid.t0,
                        dt=grid.dt,
                        nperseg=grid.nperseg,
                        bin_lo=grid.bin_lo,
                        row=index,
                        integration_head=setup["integration_head"],
                        direct_record_sha256=setup["direct_record_sha256"],
                    )
        emit(dict(kind=label, scale=scale, pyresponse=pa, onfly=pb, **metrics))
        if scale:
            kind = "differential" if scale == 1 else "differential10"
            emit(dict(kind=kind, scale=scale, **comparison(a - ref[0], b - ref[1], weights)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index", type=int, required=True, choices=range(20))
    p.add_argument("--direct-record", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--onfly-buffer",
        required=True,
        choices=["production", "historical"],
        help="Forward the production buffer_time or reproduce the original omitted argument.",
    )
    p.add_argument(
        "--reference-cache",
        type=Path,
        help="Save the two reference pixels and their weights for injection checks.",
    )
    p.add_argument(
        "--include-10x", action="store_true", help="Also evaluate the archived 10× random-0 draw."
    )
    args = p.parse_args()
    with args.out.open("x") as stream:

        def emit(record):
            print(json.dumps(record, allow_nan=False), file=stream, flush=True)

        measure(
            args.index,
            args.direct_record,
            emit,
            production_buffer=args.onfly_buffer == "production",
            reference_cache=args.reference_cache,
            include_10x=args.include_10x,
        )

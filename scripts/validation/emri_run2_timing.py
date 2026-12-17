"""Time a single EMRI method at Run 2 cadence with the same six mixed proposals.

Run one method per process. The dense benchmark calls the single-source production
waveform once per row. Direct and heterodyned benchmarks use their public batch calls.
See emri_run2_sweep.py for weighted residuals at the same physical parameters.
"""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np

import emri_run2_sweep as sweep
from mbh_knot_timing import batches, measure, routes


def signatures(result):
    fields = [sweep.host(a) for a in result]
    return [
        tuple(
            (a[i].shape, a.dtype.str, sha256(np.ascontiguousarray(a[i])).hexdigest())
            for a in fields
        )
        for i in range(len(fields[0]))
    ]


def run(args, emit):
    args.phase = "dense" if args.method == "dense" else "compare"
    args.coverage = "pilot"
    src, wf, _, pilot, kw, fence, meta = sweep.prepare(args)
    remaining, _ = sweep.proposals(src, "remaining")
    trials = [r for r in pilot + remaining if r[0].startswith("random ")]
    theta = np.array([r[2] for r in trials])
    xp = wf.xp
    jax = None
    if (args.method == "heterodyne" and args.correction_backend == "jax"
            or args.method == "direct" and args.track_backend == "jax"):
        import jax

        expected = "cpu" if xp is np else "gpu"
        if jax.default_backend() != expected:
            raise RuntimeError(f"Expected JAX {expected}, found {jax.default_backend()}")

    def sync(_=None):
        if jax is not None:
            jax.effects_barrier()
        fence()

    def call(*params):
        if args.method == "dense":
            # Keep each row's own transform labels; pre-existing dense generators are scalar.
            rows = [
                tuple(v.copy() for v in wf(*map(float, row), **kw))
                for row in zip(*params, strict=True)
            ]
            return tuple(xp.concatenate(column) for column in zip(*rows, strict=True))
        return (wf if adapter is None else adapter)(*params, **kw)

    def row_routes(size):
        return [args.method] * size if adapter is None else routes(adapter, size)

    sync()
    start = perf_counter()
    adapter = None
    if args.method == "heterodyne":
        from lisatools.sources.emri.reftemplate import emri_heterodyned_template

        adapter = emri_heterodyned_template(
            wf, correction_backend=args.correction_backend, pin_fallback_modes=True,
            reference_threshold_factor=args.reference_threshold_factor,
        )
        adapter.set_reference(*src.theta, **kw)
    elif args.method == "direct":
        wf.cubic_tol = 0.03
        if args.track_backend == "jax":
            wf = wf.with_jax()
    sync()
    emit(
        dict(
            kind="setup",
            method=args.method,
            correction_backend=args.correction_backend,
            direct_track_backend=args.track_backend if args.method == "direct" else None,
            linear_envelope=getattr(args, "linear_envelope", False) if args.method == "direct" else None,
            reference_threshold_factor=(
                args.reference_threshold_factor if args.method == "heterodyne" else None
            ),
            num_reference_modes=len(adapter.tracks_of.modes) if adapter is not None else None,
            setup_s=perf_counter() - start,
            index=src.index,
            backend=args.backend,
            grid=meta,
            trials=[dict(direction=d, scale=s, theta=t) for d, s, t in trials],
        )
    )

    single = []
    for row in theta:
        result = call(*(np.array([value]) for value in row))
        sync(result)
        single.append((signatures(result)[0], row_routes(1)[0]))
        del result
    for size in args.batches:
        for ids in batches(len(trials), size):
            params = theta[ids].T
            result, warmup, elapsed, _ = measure(call, params, sync, 1, args.repeat, adapter)
            got = signatures(result)
            reasons = row_routes(size)
            del result
            reverse = call(*params[:, ::-1])
            sync(reverse)
            back = list(zip(signatures(reverse), row_routes(size), strict=True))[::-1]
            del reverse
            expected = [single[i] for i in ids]
            ok = expected == back == list(zip(got, reasons, strict=True))
            emit(
                dict(
                    kind="timing",
                    batch=size,
                    trial_ids=ids,
                    reasons=reasons,
                    warmup_s=warmup,
                    repeat_s=elapsed,
                    rows_per_s=size / float(np.median(elapsed)),
                    identical=ok,
                    host_peak_rss_bytes=sweep.peak_rss(),
                    cupy_pool_reserved_bytes=(
                        None if xp is np else xp.get_default_memory_pool().total_bytes()
                    ),
                )
            )
            if not ok:
                raise ValueError(f"{args.method} differs between singleton and batch {ids}")
    emit(dict(kind="complete"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mojito", default=os.environ.get("MOJITO_DATA_PATH"))
    p.add_argument("--index", type=int, required=True, choices=range(8))
    p.add_argument("--backend", choices=("cpu", "cuda12x", "cuda13x"), default="cpu")
    p.add_argument("--method", choices=("dense", "direct", "heterodyne"), required=True)
    p.add_argument("--correction-backend", choices=("array", "native", "jax"), default="native")
    p.add_argument("--track-backend", choices=("native", "jax"), default="native")
    p.add_argument("--reference-threshold-factor", type=float, default=1.0,
                   help="heterodyne: the reference's harmonic list at this factor times the run's "
                   "threshold; 1 (default) keeps the recorded timings' list, 0.01 is the factory "
                   "default since 2026-12-17")
    p.add_argument("--linear-envelope", action="store_true",
                   help="include the signed first Fresnel moment (the waveform default; without "
                   "the flag the recorded constant-amplitude transform, passed explicitly)")
    p.add_argument("--batches", nargs="+", type=int, choices=(1, 4, 8, 16), default=[1, 4, 8, 16])
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if not args.mojito or args.repeat < 1:
        p.error("Supply the dataset path and a positive repeat count")
    if args.linear_envelope and args.method != "direct":
        p.error("--linear-envelope selects a direct EMRI waveform")
    with args.out.open("x") as stream:
        run(args, lambda r: print(json.dumps(r, allow_nan=False), file=stream, flush=True))


if __name__ == "__main__":
    main()

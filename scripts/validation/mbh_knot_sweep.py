r"""Paired CPU sweep of MBHB response evaluations on the windowed Run 2 XYZ grid.

    python scripts/validation/mbh_knot_sweep.py --stage S4 --index 19 \
        --directions t_merge 'random 2' --scales 10 --mojito PATH --out sweep.jsonl

Each anchored Hermite4 approximation is h0 + H4(ref_policy, proposal_policy).
Both builds select their own SSB input times before the detector delay and TDI.
All stride policies keep the first/last two native knots. Edge windows add native
knots within the specified seconds of either end (NativeKnotGrid). The stride-one
result is reported once as hermite4_native. Synthetic anchors and subdivisions cost no TDI
evaluations. Marching uses the waveform's per-row marching_node_grid(a) hook.
The sparse baseline uses the production reference grid, refinement and drift gate.
"""

import argparse
import copy
import json
import os
import sys
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

import mbh_native_hermite as H


class CountedWaveform:
    """Measure successful actual TDI builds (one binary per call), including fallback."""

    def __init__(self, waveform, policy=None):
        self.wf = copy.copy(waveform)
        self.wf.node_grid = policy
        self.calls = []
        build = self.wf.build_tdi_tracks

        def measured(*params, **kwargs):
            start = perf_counter()
            tracks = build(*params, **kwargs)
            self.calls.append(
                dict(
                    grid="own" if kwargs.get("evaluation_times") is None else "caller",
                    knots_per_mode=int(tracks.eval_times.shape[-1]),
                    build_s=perf_counter() - start,
                )
            )
            return tracks

        self.wf.build_tdi_tracks = measured

    def counts(self):
        calls, self.calls = self.calls, []
        return dict(tdi_calls=calls, tdi_evals_per_mode=sum(c["knots_per_mode"] for c in calls))


class Paired:
    def __init__(self, meter, grid, theta0):
        self.meter, self.grid = meter, grid
        self.count = int(grid.start[-1]) + grid.nperseg
        start = perf_counter()
        self.ref = self.build(theta0)
        cached = perf_counter()
        self.cache = H.phase_cache(self.ref, grid.nperseg)
        self.setup = dict(
            ref_build_s=cached - start,
            phase_cache_s=perf_counter() - cached,
            anchors_s=self.ref.x[[0, -1]].tolist(),
            phase_cache_bytes=self.cache.nbytes,
        )

    def build(self, theta):
        return H.SplineRow(H.NativeRow(self.meter.wf, theta, self.grid), self.count)

    def evaluate(self, theta, h0):
        tic = perf_counter()
        prop = self.build(theta)  # independently rebuilt even at zero offset
        built = perf_counter()
        delta, unequal = H.spectrum(self.grid, self.ref, prop, self.cache, 4)
        return (
            h0 + delta,
            delta,
            dict(
                status="ungated",
                native_build_s=built - tic,
                hermite_stft_s=perf_counter() - built,
                unequal_clock_samples=unequal,
                anchors_s=prop.x[[0, -1]].tolist(),
            ),
        )


class Sparse:
    def __init__(self, meter, grid, theta0):
        from lisatools.sources.bbh.reftemplate import mbh_heterodyned_template

        self.meter = meter
        self.het = mbh_heterodyned_template(meter.wf)
        self.het.set_reference(*theta0)
        self.setup = dict(sparse_nodes=len(self.het.correction.nodes))
        # Observe the actual pre-add delta (roundoff in h0 + delta can hide a nonzero).
        delta = self.het.correction.delta

        def capture(*args):
            self.delta = delta(*args)
            return self.delta

        self.het.correction.delta = capture

    def evaluate(self, theta, h0):
        self.delta = None
        pixels = self.het(*theta)[0][0]
        used = bool(self.het.last_heterodyned[0])
        delta, self.delta = self.delta, None
        drift = float(self.het.last_drift[0])
        return (
            pixels,
            delta,
            dict(
                status="heterodyned" if used else f"fallback: {self.het.last_reason[0]}",
                drift=drift if np.isfinite(drift) else None,
            ),
        )


def squared_norm(inner, x):
    power = inner(x, x)
    if not np.isfinite(power) or power < 0:
        raise FloatingPointError(f"Invalid weighted squared norm {power}")
    return float(power)


def norm(inner, x):
    return float(np.sqrt(squared_norm(inner, x)))


def evaluate(method, theta, h0):
    tic = perf_counter()
    pixels, delta, stats = method.evaluate(theta, h0)
    return pixels, delta, dict(**stats, call_s=perf_counter() - tic, **method.meter.counts())


def normalized_mismatch(inner, pixels, full, diff, err, full_power):
    """1 - real normalized overlap; rationalize the small angle using its orthogonal power."""
    if full_power == 0:
        return None
    if err == 0:
        return 0.0
    full_norm = np.sqrt(full_power)
    x = inner(full, diff) / full_power
    along = 1.0 + x
    if along < 0.5:
        # Near cancellation, compute the projection from the candidate itself.
        r = norm(inner, pixels) / full_norm
        if r == 0:
            return None
        along = inner(full, pixels) / full_power
        if along <= 0:
            return float(np.clip(1.0 - along / r, 1.0, 2.0))
        perpendicular = norm(inner, pixels - along * full) / full_norm
    else:
        # This is sqrt(E²/F² - x²), evaluated directly to retain tiny shape
        # errors even in the presence of a much larger amplitude change.
        perpendicular = norm(inner, diff - x * full) / full_norm
    r = np.hypot(along, perpendicular)
    return float((perpendicular / r) * (perpendicular / (r + along)))


def comparison(pixels, delta, stats, full, native4, h0, scale, inner, full_power=None):
    diff = pixels - full
    err = norm(inner, diff)
    if full_power is None:
        full_power = squared_norm(inner, full)
    accepted = not stats["status"].startswith("fallback:")
    return dict(
        **stats,
        err_vs_full=err,
        mismatch_vs_full=normalized_mismatch(inner, pixels, full, diff, err, full_power),
        err_vs_hermite4=norm(inner, pixels - native4),
        meets_0p1=(err <= H.h.MBH_ERROR_BUDGET) if accepted else None,
        zero_delta=(delta is not None and not np.any(delta)) if scale == 0 else None,
        zero_delta_peak=float(np.max(np.abs(delta))) if scale == 0 and delta is not None else None,
        equals_h0=np.array_equal(pixels, h0) if scale == 0 else None,
    )


def policies(args):
    from lisatools.reftemplate import NativeKnotGrid, marching_node_grid

    yield "hermite4_native", Paired, None, dict(stride=1, edge_seconds=0)
    yield "sparse", Sparse, None, {}
    for stride in dict.fromkeys(args.strides):
        if stride == 1:
            continue
        for edge in dict.fromkeys(args.edge_seconds):
            yield (
                f"stride_{stride}_edge_{edge:g}",
                Paired,
                NativeKnotGrid(stride, edge),
                dict(stride=stride, edge_seconds=edge),
            )
    for period in dict.fromkeys(args.drop_every):
        for edge in dict.fromkeys(args.edge_seconds):
            yield (
                f"drop_1_in_{period}_edge_{edge:g}",
                Paired,
                NativeKnotGrid(period, edge, keep=period - 1),
                dict(stride=period, keep=period - 1, edge_seconds=edge),
            )
    for a in dict.fromkeys(args.marching_a):
        yield f"marching_a{a:g}", Paired, marching_node_grid(a), dict(marching_a=a)


def run(args, emit):
    from lisatools.reftemplate import segment_grid

    case = f"{args.stage}_mbh{args.index}"
    table, sigma = H.archived_steps(case)
    src = H.ms.load_source(args.mojito, "mbh", args.index)
    theta0 = list(map(float, src.theta))
    rows = H.selected_trials(theta0, sigma, args.directions, args.scales)
    wf, orbit, lead = H.source_waveform(src, args.stage, args.mojito)
    grid = segment_grid(wf)
    if not len(grid.start) or grid.start[0] != 0 or np.any(np.diff(grid.start) != grid.nperseg):
        raise ValueError("Expected complete contiguous data segments")
    noise = SimpleNamespace(noise="backend", galfor=None)
    weights, _ = H.h.noise_weights(noise, "mbh", grid, orbit)
    inner = H.h.make_inner(weights)
    emit(
        dict(
            kind="setup",
            case=case,
            names=H.h.MBH_NAMES,
            theta0=theta0,
            sigma=sigma,
            step_table=table,
            seed=1,
            directions=args.directions,
            scales=args.scales,
            strides=args.strides,
            drop_every=args.drop_every,
            edge_seconds=args.edge_seconds,
            marching_a=args.marching_a,
            subdivisions=4,
            t0=grid.t0,
            dt=grid.dt,
            nperseg=grid.nperseg,
            segments=len(grid.start),
            lead_s=lead,
            noise=H.h.noise_description(noise),
        )
    )
    gold = CountedWaveform(wf)
    tic = perf_counter()
    h0 = H.h.on_grid(gold.wf(*theta0), grid)
    emit(
        dict(
            kind="method_setup",
            case=case,
            method="full_fallback",
            setup_s=perf_counter() - tic,
            **gold.counts(),
        )
    )

    methods = []
    for name, cls, policy, meta in policies(args):
        meter = CountedWaveform(wf, policy)
        tic = perf_counter()
        try:
            impl = cls(meter, grid, theta0)
        except Exception as exc:
            emit(
                dict(
                    kind="error",
                    phase="method_setup",
                    case=case,
                    method=name,
                    **meta,
                    message=repr(exc),
                    **meter.counts(),
                )
            )
            raise
        emit(
            dict(
                kind="method_setup",
                case=case,
                method=name,
                **meta,
                setup_s=perf_counter() - tic,
                **meter.counts(),
                **impl.setup,
            )
        )
        methods.append((name, impl, meta))

    zero_ok = True
    for label, scale, theta in [("reference", 0, theta0), *rows]:
        common = dict(
            case=case,
            direction=label,
            scale=scale,
            theta=theta,
            offset=(np.asarray(theta) - theta0).tolist(),
        )
        tic = perf_counter()
        full = H.h.on_grid(gold.wf(*theta), grid)
        fallback_s = perf_counter() - tic
        full_power = squared_norm(inner, full)
        emit(
            dict(
                kind="fallback",
                **common,
                call_s=fallback_s,
                full_norm=float(np.sqrt(full_power)),
                **gold.counts(),
                fallback_step_norm=norm(inner, full - h0),
            )
        )
        native4 = None
        for name, impl, meta in methods:
            try:
                pixels, delta, stats = evaluate(impl, theta, h0)
                if name == "hermite4_native":
                    native4 = pixels
                result = comparison(
                    pixels, delta, stats, full, native4, h0, scale, inner, full_power
                )
            except Exception as exc:
                emit(
                    dict(
                        kind="error",
                        phase="comparison",
                        **common,
                        method=name,
                        **meta,
                        message=repr(exc),
                    )
                )
                raise
            emit(dict(kind="comparison", **common, method=name, **meta, **result))
            if scale == 0:
                zero_ok &= bool(
                    result["zero_delta"]
                    and result["equals_h0"]
                    and result["meets_0p1"] is not None
                    and result["err_vs_full"] == 0
                )
    emit(dict(kind="complete", case=case, zero_ok=zero_ok))
    return zero_ok


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--stage", choices=("S2", "S4"), default="S2")
    p.add_argument("--index", type=int, required=True)
    p.add_argument(
        "--directions", nargs="+", choices=("mixed", *H.MIXED, *H.h.MBH_NAMES), default=["mixed"]
    )
    p.add_argument("--scales", nargs="+", type=int, choices=H.SCALES, default=H.SCALES)
    p.add_argument("--strides", nargs="+", type=int, default=[8, 4, 2, 1])
    p.add_argument("--drop-every", nargs="+", type=int, default=[], metavar="N",
                   help="near-native grids that omit every N-th interior knot (N >= 3)")
    p.add_argument("--edge-seconds", nargs="+", type=float, default=[0, 3600])
    p.add_argument(
        "--marching-a", nargs="*", type=float, default=[1.0], help="empty disables marching"
    )
    p.add_argument("--mojito", default=os.environ.get("MOJITO_DATA_PATH"))
    p.add_argument("--out", type=Path, help="new JSONL file; default stdout")
    args = p.parse_args()
    if not args.mojito or min(args.strides) < 1:
        p.error("Supply a Mojito directory and positive strides")
    if any(n < 3 for n in args.drop_every):
        p.error("--drop-every needs periods of at least three; --strides 2 covers half density")
    if any(not np.isfinite(e) or e < 0 for e in args.edge_seconds):
        p.error("Edge windows must be finite and nonnegative")
    if any(not np.isfinite(a) or a <= 0 for a in args.marching_a):
        p.error("Marching tolerances must be finite and positive")
    os.environ.update(JAX_PLATFORMS="cpu", JAX_ENABLE_X64="1")
    with args.out.open("x") if args.out else nullcontext(sys.stdout) as stream:

        def emit(row):
            print(json.dumps(row, default=H.json_scalar, allow_nan=False), file=stream, flush=True)

        if not run(args, emit):
            raise SystemExit("A zero-offset control failed; see comparison records")


if __name__ == "__main__":
    main()

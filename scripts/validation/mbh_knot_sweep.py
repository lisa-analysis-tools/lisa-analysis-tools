r"""Paired CPU sweep of MBHB response evaluations on the windowed Run 2 XYZ grid.

    python scripts/validation/mbh_knot_sweep.py --stage S4 --index 19 \
        --directions t_merge 'random 2' --scales 10 --mojito PATH --out sweep.jsonl

The default STFT uses Run 2's cadence, segment, band and taper on the source
window. Use --stft-preset historical to reproduce the earlier grid with the
same archived proposal steps.

Each anchored Hermite4 approximation is h0 + H4(ref_policy, proposal_policy).
The default --implementation package calls the shipped adapters, including their
phase guard, full-reference support treatment and row fallback. With --implementation
oracle, SciPy fits the ungated four-subcell Hermite correction on the same GBT fields.
Every policy is compared to the independent waveform and the full-knot package.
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
from unittest.mock import patch

import numpy as np

import mbh_native_hermite as H
from mbh_stft_preset import add_stft_preset_argument, load_stft_preset


class CountedWaveform:
    """Measure successful actual TDI builds (one binary per call), including fallback."""

    def __init__(self, waveform):
        self.wf = copy.copy(waveform)
        self.original_grid = getattr(waveform, "node_grid", None)
        self.calls = []

    def measure(self):
        # Scope the observer to this serial call. Normal method binding ensures the
        # factory's correction copy and its original fallback each use their own grid.
        cls = type(self.wf)
        build = cls.build_tdi_tracks

        def measured(owner, *params, **kwargs):
            start = perf_counter()
            tracks = build(owner, *params, **kwargs)
            caller = kwargs.get("evaluation_times") is not None
            grid = (
                "original" if getattr(owner, "node_grid", None) is self.original_grid else "policy"
            )
            self.calls.append(
                dict(
                    grid="caller" if caller else "own",
                    response_grid="caller" if caller else grid,
                    knots_per_mode=int(tracks.eval_times.shape[-1]),
                    build_s=perf_counter() - start,
                )
            )
            return tracks

        return patch.object(cls, "build_tdi_tracks", measured)

    def counts(self):
        calls, self.calls = self.calls, []
        return dict(tdi_calls=calls, tdi_evals_per_mode=sum(c["knots_per_mode"] for c in calls))


class Paired:
    implementation = "oracle"

    def __init__(self, meter, grid, theta0, policy=None):
        self.meter, self.grid = meter, grid
        if policy is not None:
            meter.wf.node_grid = policy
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

    @staticmethod
    def hermite(ref, prop, mode, left, right, ir, ip, gather, u):
        from scipy.interpolate import CubicHermiteSpline

        # Fit each occupied cell on [0, 1] with its own one-sided endpoints.
        # SciPy batches cells/channels. Gather one cell per sample to avoid an
        # outer product of all sample coordinates and all occupied cells.
        z0, d0 = H.residual_at(ref, prop, mode, ir, ip, left)
        z1, d1 = H.residual_at(ref, prop, mode, ir, ip, right)
        slopes = np.stack((d0, d1)) * (right - left)
        fit = CubicHermiteSpline([0.0, 1.0], np.stack((z0, z1)), slopes)
        a, b, c, d = fit.c[:, 0]
        return ((a[:, gather] * u + b[:, gather]) * u + c[:, gather]) * u + d[:, gather]

    def evaluate(self, theta, h0):
        tic = perf_counter()
        prop = self.build(theta)  # independently rebuilt even at zero offset
        built = perf_counter()
        with patch.object(H, "hermite", self.hermite):
            delta, unequal = H.spectrum(self.grid, self.ref, prop, self.cache, 4)
        return (
            h0 + delta,
            delta,
            dict(
                status="ungated",
                route="oracle",
                native_build_s=built - tic,
                hermite_stft_s=perf_counter() - built,
                unequal_clock_samples=unequal,
                anchors_s=prop.x[[0, -1]].tolist(),
            ),
        )


class Packaged:
    implementation = "package"
    method = "native_hermite"

    def __init__(self, meter, grid, theta0, policy=None):
        from lisatools.sources.bbh.reftemplate import mbh_heterodyned_template

        self.meter, self.theta0 = meter, theta0
        self.het = mbh_heterodyned_template(meter.wf, method=self.method, response_grid=policy)
        self.het.set_reference(*theta0)
        self.setup = (
            dict(sparse_nodes=len(self.het.correction.nodes)) if self.method == "sparse" else {}
        )

    def evaluate(self, theta, h0):
        from lisatools.sources.bbh import native_heterodyne

        # Observe the pre-add correction on the zero control; h0 + delta may round to h0.
        delta = None
        observer = nullcontext()
        if np.array_equal(theta, self.theta0):
            sparse = self.method == "sparse"
            owner, attr = (
                (self.het.correction, "delta") if sparse else (native_heterodyne, "_delta")
            )
            compute = getattr(owner, attr)

            def capture(*args, **kwargs):
                nonlocal delta
                result = compute(*args, **kwargs)
                delta = result if sparse else result[0]
                return result

            observer = patch.object(owner, attr, capture)
        with observer:
            fields = self.het(*theta)
        self.labels = fields[1:]
        used = bool(self.het.last_heterodyned[0])
        reason = str(self.het.last_reason[0])
        drift = float(self.het.last_drift[0])
        stats = dict(
            status="heterodyned" if used else f"fallback: {reason}",
            route="heterodyned" if used else "fallback",
            reason=reason,
            drift=drift if np.isfinite(drift) else None,
        )
        if self.method == "native_hermite":
            stats.update(
                max_phase_bound_rad=stats["drift"],
                exact_phase_mode_samples=int(self.het.last_exact_phase_samples[0]),
            )
        return fields[0][0], delta, stats


class Sparse(Packaged):
    method = "sparse"


def squared_norm(inner, x):
    power = inner(x, x)
    if not np.isfinite(power) or power < 0:
        raise FloatingPointError(f"Invalid weighted squared norm {power}")
    return float(power)


def norm(inner, x):
    return float(np.sqrt(squared_norm(inner, x)))


def evaluate(method, theta, h0):
    tic = perf_counter()
    with method.meter.measure():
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


def comparison(
    pixels, delta, stats, full, native4, h0, scale, inner, full_power=None, *, package_power=None
):
    if pixels.shape != full.shape:
        raise ValueError(f"Candidate STFT shape {pixels.shape} differs from full {full.shape}")
    diff = pixels - full
    err = norm(inner, diff)
    if full_power is None:
        full_power = squared_norm(inner, full)
    mismatch = normalized_mismatch(inner, pixels, full, diff, err, full_power)
    del diff
    package_diff = pixels - native4
    native_err = norm(inner, package_diff)
    baseline = (
        {}
        if package_power is None
        else dict(
            err_vs_full_knot_package=native_err,
            mismatch_vs_full_knot_package=normalized_mismatch(
                inner, pixels, native4, package_diff, native_err, package_power
            ),
        )
    )
    del package_diff
    accepted = not stats["status"].startswith("fallback:")
    return dict(
        **stats,
        err_vs_full=err,
        mismatch_vs_full=mismatch,
        err_vs_hermite4=native_err,
        **baseline,
        step_norm=norm(inner, pixels - h0),
        meets_0p1=(err <= H.h.MBH_ERROR_BUDGET) if accepted else None,
        zero_delta=(delta is not None and not np.any(delta)) if scale == 0 else None,
        zero_delta_peak=float(np.max(np.abs(delta))) if scale == 0 and delta is not None else None,
        equals_h0=np.array_equal(pixels, h0) if scale == 0 else None,
    )


def policies(args):
    from lisatools.reftemplate import NativeKnotGrid, marching_node_grid

    cls = Packaged if args.implementation == "package" else Paired
    yield "hermite4_native", Packaged, None, dict(stride=1, edge_seconds=0)
    if cls is Paired:
        yield "hermite4_native_oracle", Paired, None, dict(stride=1, edge_seconds=0)
    yield "sparse", Sparse, None, {}
    for stride in dict.fromkeys(args.strides):
        if stride == 1:
            continue
        for edge in dict.fromkeys(args.edge_seconds):
            yield (
                f"stride_{stride}_edge_{edge:g}",
                cls,
                NativeKnotGrid(stride, edge),
                dict(stride=stride, edge_seconds=edge),
            )
    for period in dict.fromkeys(args.drop_every):
        for edge in dict.fromkeys(args.edge_seconds):
            yield (
                f"drop_1_in_{period}_edge_{edge:g}",
                cls,
                NativeKnotGrid(period, edge, keep=period - 1),
                dict(stride=period, keep=period - 1, edge_seconds=edge),
            )
    for a in dict.fromkeys(args.marching_a):
        yield f"marching_a{a:g}", cls, marching_node_grid(a), dict(marching_a=a)


def full_output(meter, theta, grid):
    """Independent waveform call, placed on the data grid with its frequency and data-time labels."""
    with meter.measure():
        fields = meter.wf(*theta)
    return H.h.on_grid(fields, grid), (np.asarray(fields[1]), np.full(1, grid.t0))


def same_bits(a, b):
    return (
        a.shape == b.shape
        and a.dtype == b.dtype
        and np.array_equal(a.ravel().view(np.uint8), b.ravel().view(np.uint8))
    )


def parity(pixels, full, labels, full_labels, fallback):
    equal = same_bits(pixels, full)
    labels_ok = None
    freqs = times = None
    if labels is not None:
        labels_ok = all(same_bits(a, b) for a, b in zip(labels, full_labels, strict=True))
        freqs, times = (a.tolist() for a in labels)
    return dict(
        start_freqs=freqs,
        start_times=times,
        full_pixels_equal=equal,
        full_labels_equal=labels_ok,
        fallback_parity=(equal and labels_ok) if fallback else None,
    )


def run(args, emit):
    case = f"{args.stage}_mbh{args.index}"
    table, sigma = H.archived_steps(case)
    src = H.ms.load_source(args.mojito, "mbh", args.index)
    theta0 = list(map(float, src.theta))
    rows = H.selected_trials(theta0, sigma, args.directions, args.scales)
    preset = load_stft_preset(args.stft_preset)
    wf, orbit, lead = H.source_waveform(src, args.stage, args.mojito, stft_preset=preset)
    grid = preset.checked_grid(wf)
    weights, noise_meta = preset.noise_weights(grid, orbit, input_dt=src.dt)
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
            implementation=args.implementation,
            **preset.metadata(grid),
            lead_s=lead,
            noise=noise_meta,
        )
    )
    return sweep_trials(wf, grid, theta0, rows, inner, case, args, emit)


def sweep_trials(wf, grid, theta0, rows, inner, case, args, emit):
    """Set up each selected adapter once, then share each full proposal across its comparisons."""
    gold = CountedWaveform(wf)
    tic = perf_counter()
    h0, _ = full_output(gold, theta0, grid)
    emit(
        dict(
            kind="method_setup",
            case=case,
            method="full_fallback",
            implementation="waveform",
            setup_s=perf_counter() - tic,
            **gold.counts(),
        )
    )

    methods = []
    for name, cls, policy, meta in policies(args):
        meter = CountedWaveform(wf)
        meta = dict(**meta, implementation=cls.implementation)
        tic = perf_counter()
        try:
            with meter.measure():
                impl = cls(meter, grid, theta0, policy)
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

    zero_ok = parity_ok = True
    for label, scale, theta in [("reference", 0, theta0), *rows]:
        common = dict(
            case=case,
            direction=label,
            scale=scale,
            theta=theta,
            offset=(np.asarray(theta) - theta0).tolist(),
        )
        tic = perf_counter()
        full, full_labels = full_output(gold, theta, grid)
        fallback_s = perf_counter() - tic
        full_power = squared_norm(inner, full)
        common["fallback_step_norm"] = norm(inner, full - h0)
        emit(
            dict(
                kind="fallback",
                route="full_waveform",
                **common,
                start_freqs=full_labels[0].tolist(),
                start_times=full_labels[1].tolist(),
                call_s=fallback_s,
                full_norm=float(np.sqrt(full_power)),
                **gold.counts(),
            )
        )
        native4 = None
        for name, impl, meta in methods:
            try:
                pixels, delta, stats = evaluate(impl, theta, h0)
                if name == "hermite4_native":
                    native4 = pixels
                    baseline_route = stats["route"]
                    package_power = squared_norm(inner, native4)
                result = comparison(
                    pixels,
                    delta,
                    stats,
                    full,
                    native4,
                    h0,
                    scale,
                    inner,
                    full_power,
                    package_power=package_power,
                )
                result.update(
                    full_knot_package_route=baseline_route,
                    **parity(
                        pixels,
                        full,
                        getattr(impl, "labels", None),
                        full_labels,
                        stats["route"] == "fallback",
                    ),
                )
                parity_ok &= (
                    result["full_labels_equal"] is not False
                    and result["fallback_parity"] is not False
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
            del pixels, delta
    emit(dict(kind="complete", case=case, zero_ok=zero_ok, parity_ok=parity_ok))
    return zero_ok and parity_ok


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--stage", choices=("S2", "S4"), default="S2")
    p.add_argument("--index", type=int, required=True)
    p.add_argument(
        "--implementation",
        choices=("package", "oracle"),
        default="package",
        help="Hermite grid policies to evaluate (default: shipped package)",
    )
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
    add_stft_preset_argument(p)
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
            raise SystemExit("A zero-offset or output parity check failed; see comparison records")


if __name__ == "__main__":
    main()

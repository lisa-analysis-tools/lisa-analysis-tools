r"""Compare a cubic Hermite MBHB correction to the native on-the-fly fallback.

Run one source per process in the MBHB validation environment. For example,

    python scripts/validation/mbh_native_hermite.py --stage S4 --index 18 \
        --directions dec 'random 0' --mojito PATH --out S4_mbh18.jsonl

S2 verifies the reference's automatic start. S4 fixes it at 2e-4 Hz. Both use
the archived step sizes, the harness's seed-1 directions, a 5 s waveform cadence
and the windowed Run 2 XYZ covariance. The step table in the JSONL setup record
is relative to this repository. Each comparison records the actual proposal.

On shared support, interpolate c_p exp(-i (phi_p - phi_r)) - c_r between the
union of the anchored native knots, then remodulate with the cached reference
carrier. The GBT fields are piecewise cubic; the rotated difference generally
isn't. The subdivision sweep measures its error on the full STFT grid.
"""

import argparse
import json
import os
import sys
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

import heterodyned_templates as h
import mojito_sources as ms
from mbh_native_patch import NativeRow, trial_steps
from mojito_batch import finished

SCALES = (1, 10)
MIXED = tuple(f"random {k}" for k in range(3))


class SplineRow:
    """Views of the GBT fits and the row's actual dense times inside the data window."""

    def __init__(self, native, sample_count):
        out = native.output
        self.x = np.asarray(out.x[0])
        env, phase = out.tdi_envelope_spl, out.phase_ref_spl
        self.modes = phase.y.shape[0]
        if (
            env.degree != 3
            or phase.degree != 3
            or not np.all(np.diff(self.x) > 0)
            or env.y.shape != (self.modes, 6, len(self.x))
            or phase.y.shape != (self.modes, len(self.x))
            or not np.all(env.x == self.x)
            or not np.all(phase.x == self.x)
            or np.any(env.y[..., [0, -1]] != 0)
        ):
            raise ValueError("Expected anchored cubic XYZ/phase fits on shared increasing knots")
        self.env = tuple(np.asarray(getattr(env, k)) for k in ("y", "c1", "c2", "c3"))
        self.phase = tuple(np.asarray(getattr(phase, k)) for k in ("y", "c1", "c2", "c3"))
        if any(a.dtype != np.float64 for a in (*self.env, *self.phase, self.x)):
            raise ValueError("This probe needs double-precision native spline coefficients")
        # NativeRow already intersects its segment-snapped lattice with the two anchors.
        lo, hi = max(0, -native.first), min(len(native.times), sample_count - native.first)
        self.times = native.times[lo : max(lo, hi)].copy()
        self.first = int(native.first + lo)

    def inside(self, indices):
        return (indices >= self.first) & (indices < self.first + len(self.times))


def interval(x, t):
    return np.clip(np.searchsorted(x, t, side="right") - 1, 0, len(x) - 2)


def polynomial(coefficients, mode, idx, dx, slope=False):
    """GBT CubicSplineInterpolant.__call__ value and derivative on specified intervals."""
    y, a, b, c = (field[mode][..., idx] for field in coefficients)
    value = y + a * dx + b * dx**2 + c * dx**3
    if slope:
        return value, a + 2 * b * dx + 3 * c * dx**2
    return value


def complex_xyz(v):
    return v[:3] + 1j * v[3:]


def native_signal(row, mode, indices, cache=None):
    local = indices - row.first
    times = row.times[local]
    idx = interval(row.x, times)
    dx = times - row.x[idx]
    env = complex_xyz(polynomial(row.env, mode, idx, dx))
    carrier = (
        np.exp(-1j * polynomial(row.phase, mode, idx, dx)) if cache is None else cache[mode, local]
    )
    return (env * carrier).real


def phase_cache(ref, chunk):
    result = np.empty((ref.modes, len(ref.times)), np.complex128)
    for begin in range(0, len(ref.times), chunk):
        part = slice(begin, begin + chunk)
        times = ref.times[part]
        idx = interval(ref.x, times)
        dx = times - ref.x[idx]
        for mode in range(ref.modes):
            result[mode, part] = np.exp(-1j * polynomial(ref.phase, mode, idx, dx))
    return result


def shared_breaks(ref, prop):
    x = np.union1d(ref.x, prop.x)
    return x[(x >= max(ref.x[0], prop.x[0])) & (x <= min(ref.x[-1], prop.x[-1]))]


def cells_for_samples(breaks, times, parts):
    """Identify occupied subintervals only. Preserve both native endpoints exactly."""
    seg = interval(breaks, times)
    lo, hi = breaks[seg], breaks[seg + 1]
    sub = np.clip(np.floor(parts * ((times - lo) / (hi - lo))).astype(np.int64), 0, parts - 1)
    ids, gather = np.unique(parts * seg + sub, return_inverse=True)
    seg, sub = np.divmod(ids, parts)
    lo, hi = breaks[seg], breaks[seg + 1]
    width = hi - lo
    left = np.where(sub == 0, lo, lo + width * (sub / parts))
    right = np.where(sub + 1 == parts, hi, lo + width * ((sub + 1) / parts))
    if np.any(right <= left):
        raise ValueError("Requested subdivision is finer than the detector clock can represent")
    u = (times - left[gather]) / (right - left)[gather]
    if np.any((u < 0) | (u > 1)):
        raise ValueError("A sample falls outside its assigned Hermite interval")
    return left, right, gather, u


def endpoint(row, mode, idx, times):
    dx = times - row.x[idx]
    env, denv = polynomial(row.env, mode, idx, dx, slope=True)
    phi, dphi = polynomial(row.phase, mode, idx, dx, slope=True)
    return complex_xyz(env), complex_xyz(denv), phi, dphi


def residual_at(ref, prop, mode, ir, ip, times):
    c_ref, dc_ref, phi_ref, rate_ref = endpoint(ref, mode, ir, times)
    c, dc, phi, rate = endpoint(prop, mode, ip, times)
    rotation = np.exp(-1j * (phi - phi_ref))
    return c * rotation - c_ref, (dc - 1j * (rate - rate_ref) * c) * rotation - dc_ref


def hermite(ref, prop, mode, left, right, ir, ip, gather, u):
    # Both ends use the very same native interval on each row: the right endpoint
    # takes its derivative from the left, the left endpoint from the right.
    z0, d0 = residual_at(ref, prop, mode, ir, ip, left)
    z1, d1 = residual_at(ref, prop, mode, ir, ip, right)
    width = right - left
    d0, d1 = d0 * width, d1 * width
    change = z1 - z0
    a, b = d0 + d1 - 2 * change, 3 * change - 2 * d0 - d1
    return ((a[:, gather] * u + b[:, gather]) * u + d0[:, gather]) * u + z0[:, gather]


def segment_samples(indices, ref, prop, cache, breaks, parts):
    """Outside joint support use the exact available native signal, zero outside both."""
    result = np.zeros((3, len(indices)))
    rin = ref.inside(indices)
    if prop is None:  # independent full reference reconstruction for the placement check
        for mode in range(ref.modes):
            result[:, rin] += native_signal(ref, mode, indices[rin], cache)
        return result, 0

    pin = prop.inside(indices)
    common = np.flatnonzero(rin & pin)
    rt = ref.times[indices[common] - ref.first]
    pt = prop.times[indices[common] - prop.first]
    # Even rows assigned to the same data pixel may have different rounded
    # detector times. In that case subtract their two native samples exactly.
    paired = rt == pt
    clock_count = int(np.count_nonzero(~paired))
    overlap = common[paired] if len(breaks) >= 2 else common[:0]
    use_ref, use_prop = rin.copy(), pin.copy()
    use_ref[overlap] = use_prop[overlap] = False
    if overlap.size:
        times = ref.times[indices[overlap] - ref.first]
        left, right, gather, u = cells_for_samples(breaks, times, parts)
        ir, ip = interval(ref.x, left), interval(prop.x, left)
    for mode in range(ref.modes):
        if use_ref.any():
            result[:, use_ref] -= native_signal(ref, mode, indices[use_ref], cache)
        if use_prop.any():
            result[:, use_prop] += native_signal(prop, mode, indices[use_prop])
        if overlap.size:
            dz = hermite(ref, prop, mode, left, right, ir, ip, gather, u)
            result[:, overlap] += (dz * cache[mode, indices[overlap] - ref.first]).real
    return result, clock_count


def spectrum(grid, ref, prop, cache, parts):
    if prop is not None and prop.modes != ref.modes:
        raise ValueError("The reference and proposal must carry the same modes")
    breaks = shared_breaks(ref, prop) if prop is not None else None
    pixels = np.empty((3, len(grid.start), grid.num_freqs), np.complex128)
    offsets = np.arange(grid.nperseg)
    clock_count = 0
    for seg, first in enumerate(grid.start):
        xyz, count = segment_samples(first + offsets, ref, prop, cache, breaks, parts)
        pixels[:, seg] = grid.transform(xyz)
        clock_count += count
    return pixels, clock_count


def archived_steps(case):
    """Use the patch probe's verified table selection and full-precision override."""
    try:
        table, sigma = trial_steps(case)
    except (FileNotFoundError, StopIteration, ValueError):
        raise ValueError(f"{case} has no complete archived MBHB step table") from None
    if (
        not finished(table)
        or set(sigma) != set(h.MBH_NAMES)
        or not np.isfinite(list(sigma.values())).all()
    ):
        raise ValueError(f"{case} has no complete archived MBHB step table")
    return table.relative_to(h.REPO).as_posix(), sigma


def selected_trials(theta0, sigma, directions, scales):
    labels = set(directions)
    if "mixed" in labels:
        labels.update(MIXED)
    ctx = SimpleNamespace(theta0=theta0, names=h.MBH_NAMES, scan=h.MBH_NAMES)
    # Generate both scales before filtering: the three random draws change at 10x.
    rows = h.make_trials(ctx, sigma, SCALES, len(MIXED), np.random.default_rng(1))
    return [(label, s, theta) for label, s, theta in rows if label in labels and s in scales]


def source_waveform(src, stage, mojito, *, stft_preset=None):
    """Build on the source window. Three-argument callers use the historical probe grid."""
    options = dict(waveform_kwargs={**ms.MBH_PHENTAX, "coarse_graining_scale_factor": 12})
    sampling_dt = 5.0
    if stft_preset is not None:
        sampling_dt = stft_preset.sampling_dt
        options.update(stft_preset.waveform_kwargs())
    if stage == "S2":
        lead = ms.verified_mbh_lead(src, sampling_dt, **options)
        options["lead"] = lead
        span = src.orbit_span(lead=lead)
    else:
        lead = None
        options["start_freq"] = 2e-4
        span = src.orbit_span(options["start_freq"])
    orbit_kwargs = {} if stft_preset is None else stft_preset.orbit_kwargs()
    orbit = ms.orbits(mojito, span, **orbit_kwargs)
    return ms.mbh_waveform(src, orbit, sampling_dt=sampling_dt, **options), orbit, lead


def run(args, table, sigma, emit):
    from lisatools.reftemplate import segment_grid

    src = ms.load_source(args.mojito, "mbh", args.index)
    theta0 = list(map(float, src.theta))
    proposals = selected_trials(theta0, sigma, args.directions, args.scales)
    wf, orbit, lead = source_waveform(src, args.stage, args.mojito)
    grid = segment_grid(wf)
    if not len(grid.start) or grid.start[0] != 0 or np.any(np.diff(grid.start) != grid.nperseg):
        raise ValueError("Expected complete, contiguous STFT segments from the data epoch")
    count = int(grid.start[-1]) + grid.nperseg
    noise = SimpleNamespace(noise="backend", galfor=None)
    weights, _ = h.noise_weights(noise, "mbh", grid, orbit)
    inner = h.make_inner(weights)

    def norm(x):
        power = inner(x, x)
        if not np.isfinite(power) or power < 0:
            raise FloatingPointError(f"Invalid weighted squared norm {power}")
        return float(np.sqrt(power))

    def native(theta):
        return SplineRow(NativeRow(wf, theta, grid), count)

    def fallback(theta):
        return h.on_grid(wf(*theta), grid)

    emit(
        dict(
            kind="setup",
            case=f"{args.stage}_mbh{args.index}",
            names=h.MBH_NAMES,
            theta0=theta0,
            seed=1,
            sigma=sigma,
            step_table=table,
            directions=args.directions,
            scales=args.scales,
            subdivisions=args.subdivisions,
            lead_s=lead,
            start_freq_hz=float(wf.start_freq),
            t0=grid.t0,
            dt=grid.dt,
            segments=len(grid.start),
            nperseg=grid.nperseg,
            noise=h.noise_description(noise),
            budget=h.MBH_ERROR_BUDGET,
        )
    )
    tic = perf_counter()
    ref = native(theta0)
    built = perf_counter()
    cache = phase_cache(ref, grid.nperseg)
    cached = perf_counter()
    h0 = fallback(theta0)
    ref_pixels, _ = spectrum(grid, ref, None, cache, 1)
    ref_err = norm(ref_pixels - h0)
    del ref_pixels
    emit(
        dict(
            kind="reference",
            knots=len(ref.x),
            anchors=ref.x[[0, -1]].tolist(),
            samples=len(ref.times),
            modes=ref.modes,
            mode_m=np.asarray(wf.mode_m).tolist(),
            cache_bytes=cache.nbytes,
            build_s=built - tic,
            cache_s=cached - built,
            native_reconstruction_err=ref_err,
            h0_norm=norm(h0),
        )
    )

    for label, scale, theta in [("reference", 0, theta0), *proposals]:
        tic = perf_counter()
        prop = native(theta)  # independently rebuilt even for the zero-offset control
        built = perf_counter()
        full = h0 if scale == 0 else fallback(theta)
        gold = perf_counter()
        step_norm = norm(full - h0)
        overlap = max(
            0,
            min(ref.first + len(ref.times), prop.first + len(prop.times))
            - max(ref.first, prop.first),
        )
        for parts in args.subdivisions:
            tic_eval = perf_counter()
            delta, clock_count = spectrum(grid, ref, prop, cache, parts)
            eval_s = perf_counter() - tic_eval
            err = norm((h0 + delta) - full)
            emit(
                dict(
                    kind="comparison",
                    direction=label,
                    scale=scale,
                    theta=theta,
                    offset=(np.asarray(theta) - theta0).tolist(),
                    subdivisions=parts,
                    native_build_s=built - tic,
                    fallback_s=gold - built if scale else None,
                    hermite_and_stft_s=eval_s,
                    knots=len(prop.x),
                    anchors=prop.x[[0, -1]].tolist(),
                    common_samples=overlap,
                    reference_only_samples=len(ref.times) - overlap,
                    proposal_only_samples=len(prop.times) - overlap,
                    unequal_clock_samples=clock_count,
                    delta_norm=norm(delta),
                    fallback_step_norm=step_norm,
                    zero_pixels=bool(not delta.any()) if scale == 0 else None,
                    err=err,
                    meets_0p1=bool(err <= h.MBH_ERROR_BUDGET),
                )
            )
            del delta


def json_scalar(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--stage",
        choices=("S2", "S4"),
        default="S2",
        help="verified automatic (S2) or explicit 2e-4 Hz (S4) start",
    )
    parser.add_argument(
        "--index", type=int, required=True, help="source with a finished stage table"
    )
    parser.add_argument(
        "--directions", nargs="+", metavar="DIRECTION", choices=("mixed", *MIXED, *h.MBH_NAMES),
        default=["mixed"], help="mixed (all three), 'random 0', 'random 1', 'random 2', "
        "or a parameter: " + ", ".join(h.MBH_NAMES),
    )
    parser.add_argument("--scales", type=int, nargs="+", default=SCALES, choices=SCALES)
    parser.add_argument(
        "--subdivisions",
        type=int,
        nargs="+",
        default=[1, 2, 4],
        help="equal subdivisions of each union interval",
    )
    parser.add_argument("--mojito", default=os.environ.get("MOJITO_DATA_PATH"))
    parser.add_argument("--out", type=Path, help="new JSONL file; default stdout")
    args = parser.parse_args()
    if not args.mojito or min(args.subdivisions) < 1:
        parser.error("Provide a Mojito directory and positive subdivision counts")
    try:
        table, sigma = archived_steps(f"{args.stage}_mbh{args.index}")
    except ValueError as exc:
        parser.error(str(exc))
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["JAX_ENABLE_X64"] = "1"

    with args.out.open("x") if args.out else nullcontext(sys.stdout) as stream:

        def emit(row):
            print(json.dumps(row, default=json_scalar, allow_nan=False), file=stream, flush=True)

        run(args, table, sigma, emit)


if __name__ == "__main__":
    main()

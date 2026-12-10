"""Split the direct EMRI discrepancy on catalogue references 3 and 6.

Run once per source with its independent pilot dense cache, e.g.
python scripts/validation/emri_direct_breakdown.py --index 3 --cache dense3.npz --out split3.jsonl
"""

import argparse
import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np

import emri_run2_sweep as sweep
from emri_direct_control import direct_control
from emri_direct_sensitivity import reference_case
from mbh_knot_sweep import norm


def sampled(source, grid, starts, chunk):
    """Transform real, signed mode sums before applying the production bin crop."""
    xp = source.xp
    mid = xp.asarray(starts + grid.duration / 2)
    amp, phase, freq, fdot = source.eval_tracks(mid)

    def slope(h):
        return (source.eval_envelope(mid + h)[0] - source.eval_envelope(mid - h)[0]) / (2 * h)

    # Absolute signed slope per harmonic and channel, including midpoint amplitude zero.
    adot = slope(grid.dt)
    peak_slope = float(xp.abs(adot).max())
    fd_difference = float(xp.abs(adot - slope(grid.dt / 2)).max())
    nyquist = 0.5 / grid.dt
    af = xp.abs(freq)
    span = xp.abs(fdot) * (grid.duration / 2)
    above = af > nyquist
    info = dict(
        components=int(amp.shape[0]),
        component_channel_days=int(af.size),
        min_abs_midpoint_hz=float(af.min()),
        max_abs_midpoint_hz=float(af.max()),
        nyquist_hz=nyquist,
        above_nyquist_centres=int(above.sum()),
        chirp_intersects_nyquist=int(((af - span <= nyquist) & (af + span >= nyquist)).sum()),
        amplitude_fd_half_width_s=grid.dt,
        fd_change_over_peak_slope=fd_difference / peak_slope if peak_slope else None,
    )
    names = ["midpoint", "linear_amp_midpoint_phase", "fitted_amp_midpoint_phase", "fitted"]
    if info["above_nyquist_centres"]:
        names.append("midpoint_without_super_nyquist_centres")
    spectra = {
        k: np.empty((amp.shape[1], len(starts), grid.num_freqs), np.complex128) for k in names
    }
    offsets = xp.arange(grid.nperseg, dtype=xp.float64) * grid.dt
    for j, start in enumerate(starts):
        day = {k: xp.empty((amp.shape[1], grid.nperseg), dtype=xp.float64) for k in names}
        a, p, f, df = (x[..., j, None] for x in (amp, phase, freq, fdot))
        for i in range(0, grid.nperseg, chunk):
            part = slice(i, i + chunk)
            u = offsets[part] - grid.duration / 2
            qcos = xp.cos(p + np.pi * u * (2 * f + df * u))
            terms = a * qcos
            day["midpoint"][:, part] = terms.sum(axis=0)
            day["linear_amp_midpoint_phase"][:, part] = ((a + adot[..., j, None] * u) * qcos).sum(
                axis=0
            )
            if info["above_nyquist_centres"]:
                day[names[-1]][:, part] = xp.where(above[..., j, None], 0.0, terms).sum(axis=0)
            fitted_amp, residual, carrier = source.eval_envelope(start + offsets[part])
            day["fitted_amp_midpoint_phase"][:, part] = (fitted_amp * qcos).sum(axis=0)
            day["fitted"][:, part] = (fitted_amp * xp.cos(carrier[:, None] + residual)).sum(axis=0)
        for name, channels in day.items():
            spectra[name][:, j] = sweep.host(grid.transform(channels, xp=xp))
    if any(not np.isfinite(pixels).all() for pixels in spectra.values()):
        raise FloatingPointError("Nonfinite sampled template")
    return spectra, info


def sampled_public_tracks(source, grid, starts, chunk, public, mode):
    """Evaluate the alternatives on track days, preserving the public exact and zero pixels."""
    zero_days, track_days, exact_days = (np.flatnonzero(mode == k) for k in range(3))
    spectra, info = sampled(source, grid, starts[track_days], chunk)
    shared = mode != 1
    shared_bytes = public[:, shared].tobytes()
    for name, track_pixels in spectra.items():
        pixels = public.copy()
        pixels[:, track_days] = track_pixels
        if pixels[:, shared].tobytes() != shared_bytes:
            raise ValueError(f"{name} changed a public exact or zero day")
        spectra[name] = pixels
    info.update(
        sampled_track_days=track_days.tolist(),
        shared_public_exact_days=exact_days.tolist(),
        shared_public_zero_days=zero_days.tolist(),
    )
    return spectra, info


def run(args, emit):
    wf, grid, theta, kw, sync, meta, dense, weights, noise = reference_case(args)
    if (grid.dt, grid.nperseg, len(grid.start)) != (5.0, 17280, 36):
        raise ValueError("Expected the complete 36-day, 5-second grid")
    starts = wf._sample_times(grid.start)
    for j, start in enumerate(starts):
        if not np.array_equal(start + np.arange(grid.nperseg) * grid.dt, grid.times([j])[0]):
            raise ValueError("Diagnostic and analysis sample clocks differ")
    emit(
        dict(
            kind="setup",
            backend=args.backend,
            index=args.index,
            reference=theta,
            noise=noise,
            sample_chunk=args.chunk,
            n_side=30,
            cubic_tol=0.03,
            **{k: meta[k] for k in ("brick", "dt", "t0", "nperseg", "bin_lo", "bin_hi_inclusive")},
        )
    )
    wf.n_side, wf.cubic_tol = 30, 0.03
    captured = []
    build = wf._track_source

    def capture(*params, **kwargs):
        result = build(*params, **kwargs)
        captured.append(result[0])
        return result

    with patch.object(wf, "_track_source", capture):
        (fields, freq_label, time_label), _ = sweep.evaluate(wf, theta, grid, sync, **kw)
    if len(captured) != 1 or captured[0].num_rows != 1:
        raise ValueError("Expected tracks from one public singleton call")
    mode = sweep.host(wf.last_segment_mode)
    counts = sweep.counts(mode)
    # The post-fix references for sources 3 and 6 both use exact day zero.
    if mode.shape != (1, len(grid.start)) or counts != [0, 35, 1] or mode[0, 0] != 2:
        raise ValueError(f"Unexpected public segment routes for source {args.index}: {mode}")
    public = fields[0]
    spectra, info = sampled_public_tracks(captured[0], grid, starts, args.chunk, public, mode[0])
    emit(
        dict(
            kind="tracks",
            counts=counts,
            start_freq=freq_label.tolist(),
            start_time=time_label.tolist(),
            **info,
        )
    )
    spectra.update(direct=public, dense=dense)
    inner = sweep.h.make_inner(weights)
    chain = [("direct", "midpoint"), ("midpoint", "fitted"), ("fitted", "dense")]
    pairs = [
        *chain,
        ("direct", "dense"),
        ("midpoint", "dense"),
        ("midpoint", "fitted_amp_midpoint_phase"),
        ("fitted_amp_midpoint_phase", "fitted"),
        ("fitted_amp_midpoint_phase", "dense"),
        ("midpoint", "linear_amp_midpoint_phase"),
        ("linear_amp_midpoint_phase", "fitted_amp_midpoint_phase"),
        ("linear_amp_midpoint_phase", "fitted"),
        ("linear_amp_midpoint_phase", "dense"),
    ]
    if info["above_nyquist_centres"]:
        pairs.append(("direct", "midpoint_without_super_nyquist_centres"))
    for left, right in pairs:
        a, b = spectra[left], spectra[right]
        score = direct_control(inner, a, b)
        if right == "dense":
            # The first day includes the initial production response buffer.
            w = weights[:, :, :1] if weights.ndim == 4 else weights
            score["first_day_error"] = norm(sweep.h.make_inner(w), (a - b)[:, :1])
        emit(dict(kind="score", left=left, right=right, **score))
    # Cross terms matter when the errors in consecutive approximations are correlated.
    deltas = [spectra[a] - spectra[b] for a, b in chain]
    gram = [[float(inner(a, b)) for b in deltas] for a in deltas]
    total = norm(inner, spectra["direct"] - dense)
    if not np.isclose(np.sum(gram), total**2, rtol=2e-10, atol=1e-20):
        raise ValueError("Step residuals do not reconstruct the direct error")
    emit(dict(kind="complete", chain=chain, residual_gram=gram, total_error=total))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index", type=int, required=True, choices=(3, 6))
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--mojito", default=os.environ.get("MOJITO_DATA_PATH"))
    p.add_argument("--backend", choices=("cpu", "cuda12x", "cuda13x"), default="cpu")
    p.add_argument("--chunk", type=int, default=512, help="sample times per mode-evaluation block")
    args = p.parse_args()
    if not args.mojito or args.chunk < 1:
        p.error("Supply the Mojito path and a positive chunk length")
    with args.out.open("x") as f:

        def emit(row):
            print(json.dumps(row, allow_nan=False, default=lambda x: x.item()), file=f, flush=True)

        run(args, emit)


if __name__ == "__main__":
    main()

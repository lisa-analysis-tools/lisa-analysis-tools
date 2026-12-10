"""Isolate finite-cadence response errors on fixed coarse MBHB modes and test a local projection.

Use --index 3 or 2 and a matching archived --direct-record. Every spectrum is
on the production Run 2 detector lattice. The shorter projection starts on the
*production input* lattice and has its own link prehistory. No package settings
are changed. All records precede any acceptance interpretation.
"""
import argparse
from hashlib import sha256
import json
from inspect import getfile
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
from scipy.interpolate import CubicSpline
from gpubackendtools.interpolate import CubicSplineInterpolant

from mbhb_interior import IntrinsicNodes, polarizations, spectra

VALIDATION = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VALIDATION))
from correction_backend_results.mbhb19_response_baseline import prepare
from emri_run2_brick import brick_pixels
from mbh_response_parity import comparison
from mbh_stft_preset import RUN2_YAML
from lisatools.domains import TDSettings
from lisatools.globalfit.stock.l2d.io import DataSection, read_yaml
from lisatools.sources.bbh.waveform import PhenomTHMTDIWaveform
from lisatools.utils.constants import MTSUN_SI


def select(clock, xyz, times):
    """Select all requested detector labels, zeroing only outside the emitted array."""
    clock = clock[0]
    step = clock[1] - clock[0]
    index = np.rint((times - clock[0]) / step).astype(int)
    valid = (index >= 0) & (index < clock.size)
    np.testing.assert_allclose(clock[index[valid]], times[valid], rtol=0, atol=1e-7)
    values = np.zeros((xyz.shape[1], times.size), dtype=xyz.dtype)
    values[:, valid] = xyz[0][:, index[valid]]
    return values


def incident_polarizations(wf, modes, theta, delay):
    """Reuse the response's padded GBT amplitude/phase fits on requested strain labels."""
    times, amp, phase = modes
    tc = theta[-1].item()
    times = np.repeat(times + tc + wf.waveform_t0, amp.shape[1], axis=0)
    amp, phase = wf.process_amp_phase(amp, phase)
    knots, amps, phases = wf.pad(times, amp[0], phase[0], wf.tdi_buffer_time + abs(delay))
    afit = CubicSplineInterpolant(knots.copy(), amps, force_backend="cpu")
    pfit = CubicSplineInterpolant(knots.copy(), phases, force_backend="cpu")
    rotation = np.exp(2j * theta[7].item())

    def evaluate(relative_times):
        strain = np.empty(relative_times.size, dtype=np.complex128)
        for start in range(0, strain.size, 16384):
            sl = slice(start, start + 16384)
            query = np.tile(relative_times[sl] + tc + wf.waveform_t0, (len(knots), 1))
            amp = afit(query, error_out_of_bounds=False)
            phase = pfit(query, error_out_of_bounds=False)
            # Undo onfly's A/2, pi-phi convention, conjugate for h+ + i hx,
            # and rotate by the physical polarization angle.
            strain[sl] = (-2 * amp * np.exp(1j * phase)).sum(axis=0) * rotation
        return strain.real[None], strain.imag[None]

    return evaluate


def run(index, record, emit):
    src, prod, wf, g, weights, runtime, setup, _ = prepare(record, index, production_buffer=True)
    wf.node_grid = IntrinsicNodes()
    theta = tuple(np.array([v]) for v in src.theta)
    mass = (theta[0] + theta[1]).item() * MTSUN_SI
    epoch = wf.waveform_t0 + theta[-1].item()
    peak = epoch + wf.detector_frame_delay(*theta[-3:]).item()
    day = int((peak - g.t0) // g.duration)
    t = g.t0 + (g.start[day] + np.arange(g.nperseg)) * g.dt
    setup.update(response_policy="production buffer, original intrinsic nodes, coarse scale 12",
                 helper_sha256={fn.__name__: sha256(Path(getfile(fn)).read_bytes()).hexdigest()
                                for fn in (prepare, comparison, polarizations, brick_pixels)},
                 merger_day=day, detector_peak_s=peak, mass_s=mass,
                 driver_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    emit(setup)

    def compare(name, oracle, candidate):
        scored = comparison(oracle, candidate, weights, reference_name="reference", candidate_name="candidate")
        emit(dict(kind="comparison", case=name, merger_error=scored["segment_error"][day], **scored))

    pt, hp, hx, pad = prod.wave_gen_batch(*theta, **runtime)
    assert pad.item() == 0
    def apply(response, times, plus, cross):
        return response._apply_response(times.copy(), plus, cross, *theta[-3:], num_pad=pad)

    at, ax = apply(prod, pt, hp, hx)
    a = spectra(g, at, ax)
    modes = wf.get_amp_phase(*theta, **runtime)
    # The configured gate and the finite detector-mode fit are distinct bounds.
    # Measure production power after that pre-existing fit ends on the data grid.
    mode_end = peak + modes[0][0, -1]
    exposed = (at > mode_end) & (at >= g.t0) & (at < g.t0 + len(g.start) * g.duration)
    tail = spectra(g, at, np.where(exposed[:, None], ax, 0.))
    emit(dict(kind="terminal_support", detector_delay_s=peak - epoch,
              shifted_mode_end_s=float(mode_end), last_production_label_s=float(at[0, -1]),
              exposed_data_samples=int(exposed.sum())))
    compare("production_after_shifted_mode_end_vs_zero", np.zeros_like(tail), tail)
    del ax
    psi = theta[7].item()
    incident = incident_polarizations(wf, modes, theta, peak - epoch)
    coarse_pol = incident(pt[0])
    check = np.flatnonzero(np.abs(pt[0]) < 120 * mass)
    other = polarizations(modes, pt[0, check], psi)
    emit(dict(kind="mode_convention_control", samples=len(check),
              gbt_vs_independent_cubic_relative_l2=float(
                  np.linalg.norm(np.stack(other) - np.stack(coarse_pol)[:, :, check]) / np.linalg.norm(other))))
    ct, cx = apply(prod, pt, *coarse_pol)
    c = spectra(g, ct, cx)
    compare("coarse_modes_through_production_vs_production", a, c)
    with patch.object(wf, "get_amp_phase", return_value=modes):
        bt, bx = wf.compute_tdi_channels(*theta, **runtime)
        b = spectra(g, bt, bx)
        tracks = wf.build_tdi_tracks(*theta, evaluation_times=t, fill_splines=False, **runtime)
    out = tracks.output
    direct = np.where(tracks.inside[:, None], out.tdi_amp * np.cos(
        out.tdi_phase + out.phase_ref[:, None]), 0.).sum(axis=0)
    def replace_day(base, samples):
        result = base.copy()
        result[:, day] = g.transform(samples)
        return result

    # These comparisons isolate a single day; all other segments cancel exactly.
    compare("direct_minus_finite_projection_same_modes_on_merger_day", c, replace_day(c, direct))
    compare("detector_spline_minus_direct_same_modes_on_merger_day", replace_day(b, direct), b)
    compare("configured_onfly_vs_production", a, b)
    # Frequencies of the incident modes at detector times minus the merger sky delay.
    t_rel = t - peak
    near = np.abs(t - peak) < 120 * mass
    knots, amps, phases = (field[0] for field in modes)
    freq = np.abs(CubicSpline(knots, phases, axis=-1).derivative()(t_rel[near])) / (2 * np.pi)
    emit(dict(kind="modes", m=wf.mode_m.tolist(), window_halfwidth_M=120,
              samples=int(near.sum()), nyquist_Hz=.5 / g.dt, max_frequency_Hz=freq.max(axis=1).tolist(),
              samples_above_nyquist=(freq > .5 / g.dt).sum(axis=1).tolist(),
              polarization_relative_l2=float(np.linalg.norm(np.stack(coarse_pol) - np.stack((hp, hx))) /
                                             np.linalg.norm([hp, hx]))))

    # Crop only the incident waveform. Use a true buffered response, then verify
    # its central samples against those produced by the full-length coarse replay.
    half = 2048 * mass
    region = np.abs(t - peak) <= half
    if not region.any() or region[[0, -1]].any():
        raise ValueError("The chosen control must lie inside one merger day")
    margin = prod.buffer_time + wf.tdi_buffer_time + abs(peak - epoch)
    start, stop = np.searchsorted(pt[0], [t[region][0] - epoch - margin, t[region][-1] - epoch + margin])
    if stop - start < 4:
        raise ValueError("Insufficient input for bounded projection")
    base_t = pt[0, start:stop]
    ref_xyz = select(ct, cx, t[region])
    local_pol = incident(base_t)
    for short, full in zip(local_pol, coarse_pol, strict=True):
        np.testing.assert_allclose(short, full[:, start:stop], rtol=0, atol=1e-12 * np.max(np.abs(full)))
    local = apply(prod, base_t[None], *local_pol)
    local_xyz = select(*local, t[region])
    delta = local_xyz - ref_xyz
    parity = float(np.linalg.norm(delta) / np.linalg.norm(ref_xyz))
    emit(dict(kind="local_replay", source_samples=len(base_t), full_source_samples=pt.size,
              observed_halfwidth_s=half, detector_samples=int(region.sum()),
              relative_channel_l2=parity, max_abs_channel=float(np.abs(delta).max())))
    if not np.isfinite(parity) or parity > 1e-7:
        raise ValueError(f"Local projection clock/history differs from full replay: {parity}")
    def links(response):
        r = response.response
        times = r.t_arr_proj + (r.t0_arr + r.t0_shift_arr).item()
        return times, r.y_gw_flat.reshape(6, -1)

    link_clock, link5 = links(prod)
    def delayed(link_values):
        # Keep the projection origin, fractional alignment and link ordering
        # of the preceding, genuine local 5 s call. Replace only the six values.
        with patch.object(prod.response, "y_gw_flat", np.ascontiguousarray(link_values).ravel()):
            xyz = np.stack(prod.response.get_tdi_delays())
        return select(link_clock[None], xyz[None], t[region])

    link_repeat = delayed(link5)
    repeat_rel = np.linalg.norm(link_repeat - local_xyz) / np.linalg.norm(local_xyz)
    emit(dict(kind="link_replay", relative_channel_l2=float(repeat_rel)))
    if not np.isfinite(repeat_rel) or repeat_rel > 1e-7:
        raise ValueError(f"Explicit six-link input does not reproduce local XYZ: {repeat_rel}")
    raw = select(bt, bx, t)
    # Store only the replacement day, and retain every other measured pixel.
    patched_days = {}
    extents = (20, 60, 120, 512, 2048)
    for extent in extents:
        mask = np.abs(t[region] - peak) <= extent * mass
        patched = raw.copy()
        patched[:, np.flatnonzero(region)[mask]] = local_xyz[:, mask]
        candidate = replace_day(b, patched)
        patched_days[extent] = candidate[:, day].copy()
        compare(f"bounded_{extent}M_projection_vs_production", a, candidate)

    # Refine only the receiver/incident sampling, holding the continuous coarse
    # modes, absolute start, history duration and all analysis samples fixed.
    fixed5 = direct.copy()
    fixed5[:, region] = local_xyz
    compare("direct_minus_5s_fixed_modes_inside_2048M", replace_day(b, fixed5), replace_day(b, direct))
    for factor in (2, 4):
        dt = g.dt / factor
        fine_td = TDSettings(prod.domain_settings.N * factor, dt, t0=g.t0, force_backend="cpu")
        opts = dict(setup["production"]["kwargs"], waveform_t0=src.ref_epoch, data_td_settings=fine_td,
                    sampling_frequency=1 / dt, orbits=prod.orbits, force_backend="cpu")
        fine = PhenomTHMTDIWaveform(**opts)
        ft = base_t[0] + np.arange((len(base_t)-1) * factor + 1) * dt
        fxyz = select(*apply(fine, ft[None], *incident(ft)), t[region])
        updated = direct.copy()
        updated[:, region] = fxyz
        compare(f"direct_minus_{dt}s_fixed_modes_inside_2048M", replace_day(b, updated), replace_day(b, direct))
        # Fine incident-wave projection, sampled back onto the identical six-link
        # 5 s clock, then combined with the original 5 s TDI delay interpolation.
        lt, fine_links = links(fine)
        hybrid = direct.copy()
        hybrid[:, region] = delayed(select(lt[None], fine_links[None], link_clock))
        compare(f"first_stage_{dt}s_vs_5s_at_fixed_5s_tdi", replace_day(b, fixed5), replace_day(b, hybrid))
        compare(f"second_stage_{dt}s_vs_5s_at_fixed_fine_links", replace_day(b, hybrid), replace_day(b, updated))
    # Verify a genuinely shortened input, including its response prehistory,
    # for each smaller output window. Recompute just its incident samples.
    for extent in extents[:-1]:
        mask = np.abs(t - peak) <= extent * mass
        bounds = [t[mask][0] - epoch - margin, t[mask][-1] - epoch + margin]
        left, right = np.searchsorted(pt[0], bounds)
        short_t = pt[0, left:right]
        short = select(*apply(prod, short_t[None], *incident(short_t)), t[mask])
        full = select(ct, cx, t[mask])
        defect = float(np.linalg.norm(short - full) / np.linalg.norm(full))
        emit(dict(kind="short_crop", extent_M=extent, source_samples=len(short_t),
                  output_samples=int(mask.sum()), relative_channel_l2=defect))
        if not np.isfinite(defect) or defect > 1e-7:
            raise ValueError(f"{extent} M crop differs from full replay: {defect}")
    data = DataSection.model_validate(read_yaml(RUN2_YAML)["data"])
    inj = brick_pixels(src, g, data, 8, left_days=8)
    for name, result in (("production", a), ("onfly", b), ("coarse_production", c)):
        compare(f"{name}_vs_filtered_injection", inj, result)
    for extent, spectrum in patched_days.items():
        candidate = b.copy()
        candidate[:, day] = spectrum
        compare(f"bounded_{extent}M_vs_filtered_injection", inj, candidate)
    emit(dict(kind="complete", index=index))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index", required=True, type=int)
    p.add_argument("--direct-record", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    with args.out.open("x") as stream:
        run(args.index, args.direct_record, lambda row: print(json.dumps(row, allow_nan=False),
                                                            file=stream, flush=True))

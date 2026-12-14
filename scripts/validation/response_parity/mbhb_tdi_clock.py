"""Measure the TDI clock and best common fractional lag on a fixed-mode merger day."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize_scalar
from scipy.signal import resample_poly

from mbhb_light_projection import (
    IntrinsicNodes, MTSUN_SI, PhenomTHMTDIWaveform, TDSettings, incident_polarizations,
    prepare, select,
)


def lag_fit(reference, candidate, f, weights, shifts):
    """Fit exp(-2 pi i f lag) to all three windowed candidate channels, with fixed weights."""
    def freq_power(lag):
        z = reference - candidate * np.exp(-2j * np.pi * f * lag)
        return 2 * np.einsum("if,ijf,jf->f", z.conj(), weights, z).real

    def norm(lag):
        return float(np.sqrt(freq_power(lag).sum()))

    fit = minimize_scalar(norm, bounds=(-5., 5.), method="bounded", options={"xatol": 1e-10})
    if not fit.success:
        raise ValueError(fit.message)
    raw = freq_power(0)
    return dict(unshifted=norm(0), best_lag_s=float(fit.x), fitted=norm(fit.x),
                at_shift=norm(shifts), at_negative_shift=norm(-shifts),
                residual_bands=[float(np.sqrt(raw[(f >= lo) & (f < hi)].sum()))
                                for lo, hi in zip((0, .001, .005, .020), (.001, .005, .020, np.inf))])


def analytic_clock(r, link_clock, t):
    """Test one 5 mHz analytic link using the stock X delay words on the real orbit."""
    from lisatools.response.tdiconfig import TDI_SECOND_GENERATION

    omega = 2*np.pi*.005
    origin = t[0]
    idx = list(r.response_orbits.LINKS).index(13)
    # A single nonzero complex exponential makes both phase and gain observable.
    z = np.exp(1j*omega*(link_clock - origin))
    wave = np.zeros((6, len(link_clock)))
    observed = []
    for component in (z.real, z.imag):
        wave[idx] = component
        with patch.object(r, "y_gw_flat", wave.ravel()):
            x = r.get_tdi_delays()[0]
        observed.append(select(link_clock[None], x[None, None], t)[0])
    measured = observed[0] + 1j*observed[1]
    expected = np.zeros(t.size, complex)
    for term in TDI_SECOND_GENERATION:
        if term["link"] == 13:
            retarded = t.copy()
            for link in term["links_for_delay"]:
                retarded -= r.response_orbits.get_light_travel_times(t, int(link))
            expected += term["sign"] * np.exp(1j*omega*(retarded-origin))
    gain = np.vdot(expected, measured) / np.vdot(expected, expected)
    return dict(tone_Hz=.005, samples=len(t), relative_l2=float(
        np.linalg.norm(measured-expected)/np.linalg.norm(expected)),
        lag_s=float(-np.angle(gain)/omega), gain=float(abs(gain)))


def run(index, record, emit):
    src, prod, wf, g, weights, runtime, setup, _ = prepare(record, index, production_buffer=True)
    wf.node_grid = IntrinsicNodes()
    theta = tuple(np.array([v]) for v in src.theta)
    mass = (theta[0] + theta[1]).item() * MTSUN_SI
    epoch = wf.waveform_t0 + theta[-1].item()
    delay = wf.detector_frame_delay(*theta[-3:]).item()
    peak = epoch + delay
    day = int((peak - g.t0)//g.duration)
    t = g.t0 + (g.start[day] + np.arange(g.nperseg))*g.dt
    region = abs(t-peak) <= 2048*mass
    freq = (g.bin_lo + np.arange(g.num_freqs))/g.duration
    weights = weights[:, :, day]
    emit(dict(setup, driver_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
              merger_day=day, peak_s=peak, coarse_scale=12, bands_Hz=[0,.001,.005,.020,.1]))
    modes = wf.get_amp_phase(*theta, **runtime)
    incident = incident_polarizations(wf, modes, theta, delay)
    pt, _, _, pad = prod.wave_gen_batch(*theta, **runtime)
    margin = prod.buffer_time + wf.tdi_buffer_time + abs(delay)
    left, right = np.searchsorted(pt[0], [t[0]-epoch-margin, t[-1]-epoch+margin])
    base_t = pt[0, left:right]
    if pad.item() or len(base_t) < 4:
        raise ValueError("Unexpected strain clock")

    def direct(clock):
        with patch.object(wf, "get_amp_phase", return_value=modes):
            r = wf.build_tdi_tracks(*theta, evaluation_times=clock, fill_splines=False, **runtime)
        out = r.output
        return np.where(r.inside[:,None], out.tdi_amp*np.cos(
            out.tdi_phase+out.phase_ref[:,None]), 0.).sum(axis=0)

    raw = direct(t)
    ref = g.transform(raw)
    # A second fit shifts the continuous detector signal locally, before any FFT.
    # Oversample its merger on the same origin to avoid fitting an interpolated 5 s signal.
    core = abs(t-peak) <= 120*mass
    center = t[core]
    knots = center[0]-g.dt + np.arange((len(center)+1)*8+1)*(g.dt/8)
    fit_direct = CubicSpline(knots-center[0], direct(knots), axis=-1)
    for factor in (1, 2, 4, 8):
        dt = g.dt/factor
        td = TDSettings(prod.domain_settings.N*factor, dt, t0=g.t0, force_backend="cpu")
        opts = dict(setup["production"]["kwargs"], waveform_t0=src.ref_epoch, data_td_settings=td,
                    sampling_frequency=1/dt, orbits=prod.orbits, force_backend="cpu")
        model = PhenomTHMTDIWaveform(**opts) if factor != 1 else prod
        ft = base_t[0] + np.arange((len(base_t)-1)*factor+1)*dt
        clock, xyz = model._apply_response(ft[None].copy(), *incident(ft), *theta[-3:], num_pad=pad)
        r = model.response
        shift = r.t0_shift_arr.item()
        link_clock = r.t_arr_proj+(r.t0_arr+r.t0_shift_arr).item()
        values = select(clock, xyz, t)
        # Compare actual post-trim labels/samples with the raw, pre-trim TDI buffer.
        ids = np.rint((clock[0]-link_clock[0])/dt).astype(int)
        label_error = np.max(abs(link_clock[ids]-clock[0]))
        if label_error > 1e-7 or not np.array_equal(r.XYZ[:, ids], xyz[0]):
            raise ValueError(f"Raw TDI and public output differ, label error {label_error}")
        live = np.flatnonzero(np.any(xyz[0] != 0, axis=0))
        trimmed = [int(ids[0]), int(ids[-1])]
        emit(dict(kind="clock", dt=dt, input_origin_s=float(ft[0]+theta[-1].item()+wf.waveform_t0),
                  stored_t0_s=r.t0_arr.item(), input_to_grid_shift_s=shift,
                  link_origin_s=float(link_clock[0]), detector_labels_s=clock[0,[0,-1]].tolist(),
                  raw_indices_for_emitted=trimmed, raw_tdi_count=r.num_pts,
                  raw_kernel_half_discard=r.tdi_start_ind, emitted_first_last_nonzero_s=clock[0,live[[0,-1]]].tolist(),
                  raw_vs_emitted_max_label_s=float(label_error), raw_vs_emitted_samples_equal=True))
        score = lag_fit(ref, g.transform(values), freq, weights, shift)
        def local_l2(lag):
            delta = values[:,core] - fit_direct(center-center[0]+lag)
            return float(np.linalg.norm(delta)/np.linalg.norm(raw[:,core]))
        timed = minimize_scalar(local_l2, bounds=(-5.,5.), method="bounded")
        if not timed.success:
            raise ValueError(timed.message)
        score.update(merger_sample_best_lag_s=float(timed.x),
                     merger_sample_l2_unshifted=local_l2(0), merger_sample_l2_fitted=timed.fun)
        diff = np.zeros_like(raw)
        diff[:,region] = (values-raw)[:,region]
        regional = g.transform(diff)
        regional_norm = np.sqrt(2*np.einsum("if,ijf,jf->", regional.conj(), weights, regional).real)
        emit(dict(kind="physical", dt=dt, region_2048M=float(regional_norm),
                  relative_sample_l2=float(np.linalg.norm(values-raw)/np.linalg.norm(raw)), **score))
        # Filter the high-rate residual before taking the analysis labels. Evaluate
        # extra physical samples outside the scored region for the FIR's support.
        first, last = np.flatnonzero(region)[[0,-1]]
        ft = t[first-30] + np.arange((last-first+60)*factor+1)*dt
        fine_xyz = select(clock, xyz, ft)
        fine_direct = direct(ft)

        def filtered(series):
            coarse = resample_poly(series, 1, factor, axis=-1, window=("kaiser",10.))
            return coarse[:,30:30+region.sum()]

        def local_norm(z):
            diff[:,region] = z
            pixel = g.transform(diff)
            return float(np.sqrt(2*np.einsum("if,ijf,jf->", pixel.conj(), weights, pixel).real))

        low_xyz, low_direct = filtered(fine_xyz), filtered(fine_direct)
        if factor == 1:
            prod5_region = values[:,region].copy()
        emit(dict(kind="prefilter", dt=dt, region_2048M=local_norm(low_xyz-low_direct),
                  direct_sample_vs_filtered=local_norm(raw[:,region]-low_direct),
                  finite_sample_vs_filtered=local_norm(values[:,region]-low_xyz),
                  production5_vs_filtered_direct=local_norm(prod5_region-low_direct)))
        # Restrict the analytic wave to interior receiver times, before the physical input ends.
        interior = t[(abs(t-peak)<120*mass) & (t>=link_clock[r.tdi_start_ind])
                     & (t<=link_clock[-r.tdi_start_ind-1])]
        emit(dict(kind="analytic_link", dt=dt, **analytic_clock(r, link_clock, interior)))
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

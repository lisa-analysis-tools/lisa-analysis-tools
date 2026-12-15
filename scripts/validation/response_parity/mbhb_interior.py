"""MBHB 19 merger controls on the Run 2 detector clock and convolved XYZ weights.

Run from the integration checkout with the same local Phentax/BBHx and CPU
extension as mbhb19_response_baseline.py; set MOJITO_DATA_PATH, use the shared
waveform lock, and pass a new --out JSONL path. The oracle is the configured
production waveform. Cadence variants are diagnostics of that response only.
"""
import argparse
from copy import copy
from hashlib import sha256
from importlib.util import find_spec
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
from unittest.mock import patch

import jax
import numpy as np
from scipy.interpolate import CubicSpline

VALIDATION = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VALIDATION))
from mbh_stft_preset import RUN2_YAML, load_stft_preset
from mojito_sources import DAY, load_source, orbits
from lisatools.domains import TDSettings
from lisatools.globalfit.stock.l2d.io import read_yaml
from lisatools.sources.bbh.waveform import PhenomTHMTDIOnFlyWaveform, PhenomTHMTDIWaveform


class IntrinsicNodes:
    """Replay the original detector knot placement independently of the current default."""

    @staticmethod
    def select_times(times, *, xp):
        return times

    def __call__(self, times, frequencies, amplitudes):
        return times


def spectra(grid, clock, xyz):
    """Select the original detector samples, checking their actual absolute labels."""
    t = grid.t0 + np.arange(grid.start[-1] + grid.nperseg) * grid.dt
    clock = clock[0]
    cadence = float(clock[1] - clock[0])
    take = np.rint((t - clock[0]) / cadence).astype(int)
    live = (take >= 0) & (take < clock.size)
    np.testing.assert_allclose(clock[take[live]], t[live], rtol=0, atol=1e-7)
    a = np.zeros((3, t.size))
    a[:, live] = xyz[0][:, take[live]]
    return grid.transform(a.reshape(3, -1, grid.nperseg))


def direct(wf, theta, modes, grid):
    """Evaluate every supported detector sample without fitting an output TDI spline."""
    result = np.zeros((3, len(grid.start), grid.num_freqs), complex)
    with patch.object(wf, "get_amp_phase", return_value=modes):
        # Detector support includes the source-dependent light travel shift.
        delay = float(wf.detector_frame_delay(*theta[-3:]).item())
        span = modes[0][0, [0, -1]] + float(theta[-1].item()) + wf.waveform_t0 + delay
        for j in range(len(grid.start)):
            t = grid.t0 + (grid.start[j] + np.arange(grid.nperseg)) * grid.dt
            if t[-1] < span[0] or t[0] > span[1]:
                continue
            tracks = wf.build_tdi_tracks(*theta, evaluation_times=t, fill_splines=False)
            out = tracks.output
            values = out.tdi_amp * np.cos(out.tdi_phase + out.phase_ref[:, None])
            result[:, j] = grid.transform(np.where(tracks.inside[:, None], values, 0).sum(axis=0))
    return result, span


def polarizations(modes, t, psi):
    """The actual signed harmonic series before the on-the-fly convention change."""
    knots, amps, phases = (field[0] for field in modes)
    live = (t >= knots[0]) & (t <= knots[-1])
    strain = np.zeros(t.size, complex)
    # Interpolate mode amplitude and unwrapped phase, never the rapidly rotating complex sum.
    for a, p in zip(amps, phases, strict=True):
        if np.array_equal(knots, t):
            strain += a * np.exp(1j * p)
        else:
            strain[live] += CubicSpline(knots, a)(t[live]) * np.exp(1j * CubicSpline(knots, p)(t[live]))
    h = np.conj(strain) * np.exp(2j * psi)
    return h.real[None], h.imag[None]


def measure(emit):
    if jax.default_backend() != "cpu" or not jax.config.x64_enabled:
        raise ValueError("CPU and JAX x64 required")
    root = os.environ["MOJITO_DATA_PATH"]
    src = load_source(root, "mbh", 19)
    theta = tuple(np.array([v], dtype=np.float64) for v in src.theta)
    prod = read_yaml(RUN2_YAML.parent / "blocks/mbh.yaml")["waveform"]
    preset = load_stft_preset("run2")
    span = [min(src.t0, src.t_event - prod["kwargs"]["Tobs"]) - DAY, max(src.t_end, src.t_event) + DAY]
    orbit = orbits(root, span, force_backend="cpu", **preset.orbit_kwargs())

    def kwargs(dt):
        td = TDSettings(round(src.num * src.dt / dt), dt, t0=src.t0, force_backend="cpu")
        return dict(prod["kwargs"], waveform_t0=src.ref_epoch, data_td_settings=td,
                    sampling_frequency=1 / dt, orbits=orbit, force_backend="cpu", **preset.waveform_kwargs())

    full = PhenomTHMTDIWaveform(**kwargs(preset.sampling_dt))
    grid = preset.checked_grid(full)
    weights, noise = preset.noise_weights(grid, orbit, input_dt=src.dt)
    opts = kwargs(grid.dt)
    for k in ("order", "buffer_time", "run_async"):
        opts.pop(k)
    opts["waveform_kwargs"] = dict(opts["waveform_kwargs"], coarse_grain=True, coarse_graining_scale_factor=12)
    wf = PhenomTHMTDIOnFlyWaveform(node_grid=IntrinsicNodes(), **{**opts, "merger_response": "onfly", "response_epoch": None})
    binary = Path(find_spec("lisatools_backend_cpu.pycppdetector").origin)
    emit(dict(kind="setup", row=19, head=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
              binary_sha256=sha256(binary.read_bytes()).hexdigest(), production=prod, grid=preset.metadata(grid),
              noise=noise, segment_groups=dict(onset=[27], interior=list(range(28, 34)), merger=[34])))
    p = full.wave_gen_batch(*theta)
    pt, hp, hc, pad = p
    def apply(response, times, plus, cross):
        clock, xyz = response._apply_response(times.copy(), plus, cross, *theta[-3:], num_pad=pad)
        return spectra(grid, clock, xyz)

    oracle = apply(full, pt, hp, hc)
    def compare(name, a, b=oracle, **metadata):
        d = a-b
        norm = np.sqrt(np.maximum(0, 2*np.einsum("itf,ijtf,jtf->t", d.conj(), weights, d).real))
        f = (grid.bin_lo + np.arange(grid.num_freqs)) / grid.duration
        tangent = -2j*np.pi*f*b[:, 34]
        def inner(x, y):
            return 2*np.einsum("if,ijf,jf->", x.conj(), weights[:, :, 34], y).real
        lag = inner(tangent, d[:, 34]) / inner(tangent, tangent)
        residual = a[:, 34] - b[:, 34]*np.exp(-2j*np.pi*f*lag)
        frequency_power = 2*np.einsum("if,ijf,jf->f", d[:, 34].conj(), weights[:, :, 34], d[:, 34]).real
        bands = [0, .001, .005, .020, np.inf]
        band_norms = [float(np.sqrt(max(0, frequency_power[(f >= lo) & (f < hi)].sum())))
                      for lo, hi in zip(bands[:-1], bands[1:], strict=True)]
        emit(dict(kind="comparison", case=name, total=float(np.linalg.norm(norm)),
                  onset=float(norm[27]), interior=float(np.linalg.norm(norm[28:34])),
                  merger=float(norm[34]), after_merger=float(np.linalg.norm(norm[35:])),
                  merger_linearized_lag_s=float(lag), merger_after_lag=float(np.sqrt(inner(residual, residual))),
                  merger_band_norms_lt1_1to5_5to20_gt20_mHz=band_norms,
                  segment_error=norm.tolist(), **metadata))

    coarse = wf.get_amp_phase(*theta)
    with patch.object(wf, "get_amp_phase", return_value=coarse):
        baseline = spectra(grid, *wf.compute_tdi_channels(*theta))
    compare("configured_onfly_vs_production", baseline)
    c5, cspan = direct(wf, theta, coarse, grid)
    compare("direct_nodes_coarse_modes_vs_production", c5, span_s=cspan.tolist(), knot_count=coarse[0].size)
    compare("direct_nodes_minus_spline_same_coarse_modes", c5, baseline)
    coarse_pol = polarizations(coarse, pt[0], float(theta[7].item()))
    p_coarse = apply(full, pt, *coarse_pol)
    compare("production_response_coarse_modes_vs_production", p_coarse)
    compare("direct_nodes_minus_production_response_same_coarse_modes", c5, p_coarse)
    for scale, step in ((24, 0.1), (12, 5.0)):
        changed = dict(opts, waveform_delta_t=step,
                       waveform_kwargs=dict(opts["waveform_kwargs"], coarse_graining_scale_factor=scale))
        variant = PhenomTHMTDIOnFlyWaveform(**{**changed, "merger_response": "onfly", "response_epoch": None}).get_amp_phase(*theta)
        p_variant = apply(full, pt, *polarizations(variant, pt[0], theta[7].item()))
        compare(f"production_response_scale{scale}_step{step}_vs_production", p_variant,
                knot_count=variant[0].size)

    uniform = copy(wf)
    uniform.waveform = full.waveform
    modes = uniform.get_amp_phase(*theta)
    ut = modes[0][0]
    np.testing.assert_array_equal(ut, pt[0])
    u_pol = polarizations(modes, ut, float(theta[7].item()))
    ratio = float(np.linalg.norm(np.stack(u_pol)-np.stack((hp,hc))) / np.linalg.norm([hp,hc]))
    p5 = apply(full, pt, *u_pol)
    compare("production_response_uniform_modes_vs_production", p5, polarization_relative_l2=ratio)
    u5, uspan = direct(uniform, theta, modes, grid)
    compare("direct_nodes_uniform_modes_vs_production", u5, span_s=uspan.tolist(), knot_count=ut.size)
    compare("direct_nodes_minus_production_response_same_uniform_modes", u5, p5)
    compare("uniform_minus_coarse_modes_at_direct_detector_nodes", u5, c5)
    # Shift only the input sample lattice to the data clock, resampling the same mode
    # cubics at those new physical times. Preserve the detector comparison grid.
    native_start = ut[0] + theta[-1].item() + src.ref_epoch
    delta = grid.t0 - native_start
    shift = delta - np.rint(delta / grid.dt) * grid.dt
    aligned_t = ut + shift
    pa = apply(full, aligned_t[None], *polarizations(modes, aligned_t, theta[7].item()))
    compare("direct_nodes_minus_aligned_input_production", u5, pa, input_shift_s=float(shift))
    # Hold the continuous signed mode cubics, input start and model support fixed. Change
    # only the cadence of the production projection and link delay filtering. Compare XYZ
    # at original 5-s data samples, retaining the original analysis band/window/noise.
    for dt in (2.5, 1.25):
        fine = PhenomTHMTDIWaveform(**kwargs(dt))
        t = ut[0] + np.arange(round((ut[-1] - ut[0])/dt) + 1)*dt
        np.testing.assert_allclose(t[::round(grid.dt/dt)], ut, atol=1e-7, rtol=0)
        pfine = apply(fine, t[None], *polarizations(modes, t, theta[7].item()))
        compare(f"production_response_dt{dt}_same_uniform_modes_vs_production", pfine)
        compare(f"direct_nodes_minus_production_dt{dt}_same_uniform_modes", u5, pfine)
        if dt == 2.5:
            # Generate h+/hx at the finer physical cadence too. This exposes content
            # a reconstruction using only the 5-s input could never recover.
            ft, fhp, fhc, fpad = fine.wave_gen_batch(*theta)
            np.testing.assert_array_equal(fpad, pad)
            actual = apply(fine, ft, fhp, fhc)
            band = np.abs(ft[0]) < DAY/4
            h = (fhp + 1j*fhc)[0, band]
            bins = np.fft.fftfreq(h.size, dt)
            ps = np.abs(np.fft.fft(h*np.hanning(h.size)))**2
            compare("generated_fine_minus_cubic_fine_production", actual, pfine,
                    merger_polarization_power_above_5s_nyquist=float(ps[np.abs(bins) > .5/grid.dt].sum()/ps.sum()))
            compare("direct_uniform_nodes_minus_generated_fine_production", u5, actual)
        del fine
    emit(dict(kind="complete", peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with args.out.open("x") as stream:
        measure(lambda record: print(json.dumps(record, allow_nan=False), file=stream, flush=True))

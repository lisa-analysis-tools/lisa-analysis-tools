"""Row 19 fixed-mode control for absolute-time precision in the on-the-fly TDI.

Translate the detector query times, padded input knots and both configured orbit
table origins together. Restore absolute labels before output spline fitting.
The Phenom modes, spacecraft positions, link delays, lookup spacings, retained
detector samples and STFT are shared between the two treatments.
"""
import argparse
import json
from pathlib import Path
import resource
import sys
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mbh_heterodyne_vs_production import evaluate, prepare
from lisatools.response.tdionfly import TDTDIonTheFly, TDTDIOutput


def translated_response(waveform, epoch):
    def generate(times, knots, amps, phases, sky, fill_splines):
        # The clock shift itself must not perturb any supplied binary64 label.
        np.testing.assert_array_equal((times - epoch) + epoch, times)
        np.testing.assert_array_equal((knots - epoch) + epoch, knots)
        generator = TDTDIonTheFly(
            times - epoch, amps, phases, t_input=knots - epoch,
            num_sub=times.shape[0], sampling_frequency=waveform.sampling_frequency,
            tdi_config=waveform.tdi_config, orbits=waveform.orbits, force_backend="cpu",
        )
        orbit_args = list(generator.orbits.pycppdetector_args)
        for index in (0, 3):  # configured spacecraft and light-time table origins
            origin = orbit_args[index]
            orbit_args[index] = origin - epoch
            assert orbit_args[index] + epoch == origin
        generator.cpp_orbits = generator.backend.OrbitsWrap(*orbit_args)
        out = generator(*sky, return_spline=False)
        return TDTDIOutput(times, out.tdi_amp, out.tdi_phase, out.phase_ref,
                           fill_splines=fill_splines, force_backend="cpu")
    return generate


def fit_samples(fitted, times):
    # Evaluate only live samples; the ordinary public waveform returns zero
    # outside sample_support. All modes in this single binary share that gate.
    out = fitted.output
    low, high = out.sample_support[0]
    live = (times >= low) & (times <= high)
    result = np.zeros((fitted.num_modes, 3, times.size))
    if live.any():
        result[:, :, live] = out.eval_tdi(times[live], error_out_of_bounds=False)
    return result


def direct_samples(waveform, args, times, kw):
    tracks = waveform.build_tdi_tracks(*args, evaluation_times=times, fill_splines=False, **kw)
    out = tracks.output
    raw = out.tdi_amp * np.cos(out.tdi_phase + out.phase_ref[:, None])
    return np.where(tracks.inside[:, None], raw, 0.0)


def inner(left, weight, right):
    """Real per-frequency contribution; leading axes (if any) are independent modes."""
    return 2 * np.einsum("...if,ijf,...jf->...f", left.conj(), weight, right).real


def run(record, emit):
    src, production, waveform, grid, weights, kw, setup, _ = prepare(record, 19, production_buffer=True)
    args = tuple(np.asarray([v]) for v in src.theta)
    modes = waveform.get_amp_phase(*args, **kw)
    oracle, _ = evaluate(production, src.theta, kw, grid)
    epoch = float(np.rint((waveform.waveform_t0 + src.theta[-1]) / 86400) * 86400)
    shift = translated_response(waveform, epoch)
    frequencies = (grid.bin_lo + np.arange(grid.num_freqs)) / grid.duration
    edges = [0, .0003, .001, .005, .020, .1]
    bands = [(frequencies >= a) & (frequencies < b) for a, b in zip(edges, edges[1:])]
    emit(dict({k: v for k, v in setup.items() if k != "params"}, shift_s=epoch,
              signed_m=waveform.mode_m.astype(int).tolist(), band_edges_hz=edges))

    totals = {}
    summed_modes = {}
    with patch.object(waveform, "get_amp_phase", return_value=modes):
        nominal = waveform.build_tdi_tracks(*args, fill_splines=True, **kw)
        public, _ = evaluate(waveform, src.theta, kw, grid)
        with patch.object(waveform, "_response_at_nodes", shift):
            shifted = waveform.build_tdi_tracks(*args, fill_splines=True, **kw)
        np.testing.assert_array_equal(shifted.output.x, nominal.output.x)
        np.testing.assert_array_equal(shifted.output.sample_support, nominal.output.sample_support)
        for j, t in enumerate(grid.times(np.arange(grid.start.size))):
            lo, hi = nominal.output.sample_support[0]
            if t[-1] < lo or t[0] > hi:
                assert not np.any(public[:, j])
                continue
            raw = direct_samples(waveform, args, t, kw)
            fit = fit_samples(nominal, t)
            with patch.object(waveform, "_response_at_nodes", shift):
                raw_shift = direct_samples(waveform, args, t, kw)
            fit_shift = fit_samples(shifted, t)
            weight = weights[:, :, j]
            cases = {
                "absolute_fit_minus_direct": grid.transform(fit - raw),
                "relative_fit_minus_direct": grid.transform(fit_shift - raw_shift),
                "direct_change": grid.transform(raw_shift - raw),
                "fit_change": grid.transform(fit_shift - fit),
            }
            records = {}
            for name, per_mode in cases.items():
                total = per_mode.sum(axis=0)
                power = inner(total, weight, total)
                band_sq = np.array([power[band].sum() for band in bands])
                mode_sq = inner(per_mode, weight, per_mode).sum(axis=-1)
                # Projections include cross terms and sum to the squared norm.
                contributions = inner(per_mode, weight, total).sum(axis=-1)
                np.testing.assert_allclose(contributions.sum(), power.sum(), rtol=2e-6, atol=1e-14)
                records[name] = dict(
                    norm=float(np.sqrt(power.sum())), band_norms=np.sqrt(band_sq).tolist(),
                    peak_bin=int(np.argmax(power) + grid.bin_lo),
                    mode_norms=np.sqrt(mode_sq).tolist(), signed_mode_power=contributions.tolist(),
                )
                totals[name] = totals.get(name, 0) + power.sum()
                summed_modes[name] = summed_modes.get(name, 0) + contributions
            for name, pixels in {
                "absolute_fit_minus_public": grid.transform(fit.sum(axis=0)) - public[:, j],
                "absolute_direct_minus_production": grid.transform(raw.sum(axis=0)) - oracle[:, j],
                "relative_direct_minus_production": grid.transform(raw_shift.sum(axis=0)) - oracle[:, j],
                "relative_fit_minus_production": grid.transform(fit_shift.sum(axis=0)) - oracle[:, j],
            }.items():
                totals[name] = totals.get(name, 0) + inner(pixels, weight, pixels).sum()
            emit(dict(kind="segment", segment=j, cases=records))
    emit(dict(kind="complete", norm={k: float(np.sqrt(v)) for k, v in totals.items()},
              signed_mode_power={k: v.tolist() for k, v in summed_modes.items()},
              peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, default=Path(".claude/worktrees/mbh-direct-stft/docs/direct_stft/catalogue-fac6446c"))
    parser.add_argument("--out", type=Path, required=True)
    ns = parser.parse_args()
    with ns.out.open("x") as stream:
        run(ns.records / "row-19.jsonl", lambda r: print(json.dumps(r, allow_nan=False), file=stream, flush=True))

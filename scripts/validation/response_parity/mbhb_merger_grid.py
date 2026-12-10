"""Measure detector-knot refinements with fixed Phentax modes and the Run 2 response."""

import argparse
import json
from pathlib import Path
import resource
import subprocess
import sys
from unittest.mock import patch

import numpy as np

from mbhb_interior import IntrinsicNodes, spectra

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "correction_backend_results"))
from mbhb19_response_baseline import prepare
from lisatools.reftemplate.marching import NativeKnotGrid
from lisatools.utils.constants import MTSUN_SI


def segment_norms(delta, weights):
    power = 2 * np.einsum("itf,ijtf,jtf->t", delta.conj(), weights, delta).real
    return np.sqrt(np.maximum(0, power))


def check_consumers(wf, args, grid, track, arrival, direct_type):
    """Check the compiled sample and every used coefficient on the physical merger clock."""
    from lisatools.reftemplate._native import resolve_kernel
    from lisatools.sources.bbh.native_heterodyne import _Row, _signal

    native = _Row(wf, grid, args, {})
    np.testing.assert_array_equal(native.x, track.output.x[0])
    mid = int(np.rint((arrival - grid.t0) / grid.dt))
    indices = mid + np.arange(-100, 101, dtype=np.int64)
    indices = indices[native.inside(indices)]
    assert indices.size
    native.evaluate_signal = resolve_kernel(wf, "native", "mbh_hermite_signal")
    samples = np.stack([_signal(native, m, indices) for m in range(native.modes)])
    fitted = track.output.eval_tdi(native.times[indices - native.first])
    peak_relative = np.max(np.abs(samples - fitted)) / np.max(np.abs(fitted))
    assert peak_relative < 1e-10, peak_relative
    if direct_type is not None:
        packed = direct_type(wf).tracks(*args)
        np.testing.assert_array_equal(packed.knots, track.output.x)
        for order in range(4):
            # c1..c3 have an unused slot after the last interval.
            cols = slice(None) if order == 0 else slice(None, -1)
            curve = packed.envelope[order][..., cols]
            env = native.env[order][..., cols]
            np.testing.assert_array_equal(curve.real, env[:, :native.nch])
            np.testing.assert_array_equal(curve.imag, env[:, native.nch:])
            np.testing.assert_array_equal(packed.phase[order][..., cols], native.phase[order][..., cols])
    return float(peak_relative)


def correction_only(wf, args, generate_modes, full_reference, all_weights, first):
    # With response_grid on the factory, only its correction uses
    # thinned tracks. Its public fallback and reference use wf's full fit.
    from lisatools.sources.bbh.reftemplate import mbh_heterodyned_template
    wf.node_grid = None
    template = mbh_heterodyned_template(wf, method="native_hermite",
                                         correction_backend="native",
                                         response_grid=NativeKnotGrid(4, edge_seconds=3600))
    template.set_reference(*args)
    np.testing.assert_array_equal(template(*args)[0][0], full_reference)
    np.testing.assert_array_equal(template.fallback(*args)[0][0], full_reference)
    proposal = list(args)
    proposal[4] = args[4] * 1.01
    proposal_modes = generate_modes(*proposal)
    with patch.object(wf, "get_amp_phase", return_value=proposal_modes), patch.object(
        template.waveform, "get_amp_phase", return_value=proposal_modes
    ):
        corrected = template(*proposal)[0][0]
        exact = template.fallback(*proposal)[0][0]
    delta = corrected - exact
    errors = segment_norms(delta, all_weights)
    return dict(case="correction_only", stride=4, distance_ratio=1.01,
              used_correction=bool(template.last_heterodyned[0]),
              vs_full_onset=float(errors[first]), vs_full_total=float(np.linalg.norm(errors)),
              full_reference_pixels_equal=True, full_fallback_pixels_equal=True)


def measure(row, records, emit, *, public=False, direct_checkout=None, scan_prefix=False):
    src, prod, wf, grid, weights, _, setup, _ = prepare(
        records / f"row-{row:02d}.jsonl", row, production_buffer=public
    )
    args = tuple(np.array([v]) for v in src.theta)
    oracle = spectra(grid, *prod.compute_tdi_channels(*args))
    generate_modes = wf.get_amp_phase
    modes = generate_modes(*args)
    mt = (args[0] + args[1]).item() * MTSUN_SI
    peak = wf.waveform_t0 + args[-1].item()
    delay = wf.detector_frame_delay(*args[-3:]).item()
    j = int((peak + delay - grid.t0) // grid.duration)
    first = np.flatnonzero(np.any(oracle != 0, axis=(0, 2)))[0]
    t = grid.t0 + (grid.start[j] + np.arange(grid.nperseg)) * grid.dt
    all_weights = weights
    weights = weights[:, :, j]

    def norm(a, b):
        diff = a - b
        return float(np.sqrt(2 * np.einsum("if,ijf,jf->", diff.conj(), weights, diff).real))

    # Intrinsic samples, the detector clock and the production response stay fixed.
    with patch.object(wf, "get_amp_phase", return_value=modes):
        track = wf.build_tdi_tracks(*args, evaluation_times=t, fill_splines=False)
        out = track.output
        value = out.tdi_amp * np.cos(out.tdi_phase + out.phase_ref[:, None])
        direct = grid.transform(np.where(track.inside[:, None], value, 0).sum(axis=0))
        emit(dict(row=row, segment=j, first_segment=int(first), mass_seconds=mt, detector_delay_s=delay, case="direct",
                  integration_head=setup["integration_head"], binary_sha256=setup["binary_sha256"],
                  vs_production=norm(direct, oracle[:, j]), intrinsic_knots=modes[0].size))

        if public:
            direct_type = None
            if direct_checkout is not None:
                import lisatools
                import lisatools.sources.bbh as bbh
                source = direct_checkout.resolve() / "src/lisatools"
                lisatools.__path__.append(str(source))
                bbh.__path__.append(str(source / "sources/bbh"))
                from lisatools.sources.bbh.direct_stft import MBHDirectSTFT
                direct_type = MBHDirectSTFT

            for stride in (1, 4):
                wf.node_grid = None if stride == 1 else NativeKnotGrid(stride, edge_seconds=3600)
                track = wf.build_tdi_tracks(*args)
                peak_relative = check_consumers(wf, args, grid, track, peak + delay, direct_type)
                # Full public waveform clocks and segment placement, including the onset mask.
                pixels, _, start = wf(*args)
                actual = grid.place(pixels, start)[0]
                if stride == 1:
                    full_reference = actual
                diff = actual - oracle
                errors = segment_norms(diff, all_weights)
                emit(dict(row=row, case="public", segment=j, stride=stride, response_knots=track.eval_times.shape[-1],
                          vs_direct=norm(actual[:, j], direct), vs_production=norm(actual[:, j], oracle[:, j]),
                          total_norm=float(np.linalg.norm(errors)), onset_norm=float(errors[first]),
                          native_knots_equal=True, native_peak_relative=float(peak_relative),
                          direct_knots_and_coefficients_equal=direct_checkout is not None))
            if row in (18, 19):
                # Apply the same 120M merger selector in every trial. The native
                # mode samples and the actual production support mask stay fixed.
                merger_refiner = wf._response_node_refiner
                for margin in ((0, 4, 8, 16) if scan_prefix else ()):
                    added = []
                    def factory(intrinsic, keywords, mergers):
                        refine = merger_refiner(intrinsic, keywords, mergers)
                        def keep_prefix(binary, times, selected, delay):
                            mer = refine(binary, times, selected, delay)
                            boundary = times[0] + wf.buffer_time + wf.dt - delay
                            end = np.searchsorted(times, boundary, side="right") + margin
                            result = np.union1d(mer, times[:end])
                            added.append(result.size - mer.size)
                            return result
                        return keep_prefix
                    with patch.object(wf, "_response_node_refiner", side_effect=factory):
                        pixels, _, start = wf(*args)
                    diff = grid.place(pixels, start)[0] - oracle
                    errors = segment_norms(diff, all_weights)
                    emit(dict(row=row, case="prefix", stride=4, margin_native_knots=margin,
                              extra_knots=added[0], onset_norm=float(errors[first]),
                              merger_norm=float(errors[j]), total_norm=float(np.linalg.norm(errors))))
                result = correction_only(wf, args, generate_modes, full_reference, all_weights, first)
                emit(dict(row=row, **result))
            return

        class Grid:
            def select_times(self, times, *, xp):
                left = times[:-1]
                width = np.diff(times)
                near = (times[1:] >= peak - extent*mt - delay_margin) & (left <= peak + extent*mt + delay_margin)
                # Refine from intrinsic intervals even if the remaining nodes are thinned.
                selected = times if stride == 1 else NativeKnotGrid(stride, edge_seconds=3600).select_times(times, xp=xp)
                if factor:
                    extra = left[near, None] + width[near, None] * (np.arange(factor)/factor)
                else:
                    # Add only actual data-clock samples, in the same detector interval.
                    lo = max(times[0], peak - extent*mt - delay_margin)
                    hi = min(times[-1], peak + extent*mt + delay_margin)
                    indices = np.arange(np.ceil((lo + delay - grid.t0)/grid.dt),
                                        np.floor((hi + delay - grid.t0)/grid.dt) + 1)
                    extra = grid.t0 + indices*grid.dt - delay
                return np.unique(np.concatenate((selected, extra.ravel(), times[1:][near], left[near])))
            def __call__(self, times, frequencies, amplitudes):
                return self.select_times(times, xp=np)

        for stride, extent, factor in [(1, 0, 1), (1, 20, 4), (1, 60, 4),
                                       (1, 120, 4), (1, 120, 8), (1, 120, 16),
                                       (4, 120, 8), (1, 120, 0), (4, 120, 0)]:
            # 600 s is the existing response's conservative delay buffer.
            delay_margin = wf.tdi_buffer_time
            wf.node_grid = IntrinsicNodes() if extent == 0 else Grid()
            track = wf.build_tdi_tracks(*args)
            inside = (t >= track.eval_times[0, 0]) & (t <= track.eval_times[0, -1])
            v = np.zeros((3, t.size))
            v[:, inside] = track.output.eval_tdi(t[inside]).sum(axis=0)
            spectrum = grid.transform(v)
            emit(dict(row=row, case="fit", segment=j, stride=stride, extent_M=extent,
                      subdivisions=factor, response_knots=track.eval_times.shape[-1],
                      vs_direct=norm(spectrum, direct), vs_production=norm(spectrum, oracle[:, j])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--rows", nargs="+", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--public", action="store_true", help="Check the configured source policy and its consumers")
    parser.add_argument("--direct-checkout", type=Path, help="Local direct-STFT checkout for the packed-knot check")
    parser.add_argument("--scan-prefix", action="store_true", help="Sweep four prefix margins on the pre-protection revision")
    args = parser.parse_args()
    with args.out.open("x") as stream:
        for row in args.rows:
            measure(row, args.records, lambda item: print(json.dumps(item, allow_nan=False), file=stream, flush=True),
                    public=args.public, direct_checkout=args.direct_checkout, scan_prefix=args.scan_prefix)
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        print(json.dumps(dict(case="complete", peak_rss_bytes=rss if sys.platform == "darwin" else rss * 1024,
                              direct_checkout_head=subprocess.check_output(
                                  ["git", "-C", str(args.direct_checkout), "rev-parse", "HEAD"], text=True
                              ).strip() if args.direct_checkout else None)), file=stream)

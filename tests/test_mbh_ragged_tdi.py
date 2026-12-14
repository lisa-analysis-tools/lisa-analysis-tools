"""A genuine delayed TDI response from analytic intrinsic rows on unequal physical grids."""

from types import SimpleNamespace
import numpy as np
import pytest


def groups(xp):
    result = []
    for rows, knots, n, nonlinear in ((2, 45, 37, False), (1, 33, 50, True), (1, 56, 12, True)):
        clock = np.linspace(0, 1, knots)**(1.3 if nonlinear else 1.)
        x = 1e5 + 2e4*clock + 13*np.arange(rows)[:,None]
        t = 1.03e5 + 1.4e4*np.linspace(0, 1, n)**1.07 + 13*np.arange(rows)[:,None]
        u = (x-1e5)/2e4
        amp = 1e-21 * (0.25 + 2*u*u)
        phase = 350*u + 170*u*u
        sky = tuple(xp.asarray(v+0.125*np.arange(rows)) for v in (0.6, 0.1, 1.45, -0.3))
        result.append((*map(xp.asarray, (t, x, amp, phase)), sky))
    return result


def compare(backend, xp):
    from pathlib import Path
    from lisatools import detector, get_backend
    from lisatools.detector import EqualArmlengthOrbits
    from lisatools.response.ragged_tdi import _batch_responses
    from lisatools.response.tdiconfig import TDIConfig
    from lisatools.response.tdionfly import TDTDIonTheFly, waveform_stream

    assert (Path(detector.__file__).parent / "orbit_files" / "equalarmlength-orbits.h5").is_file()
    orbits = EqualArmlengthOrbits(dt=3600., linear_interp_setup=False, force_backend=backend)
    orbits.pycppdetector_args
    wf = SimpleNamespace(backend=get_backend(backend), xp=xp, orbits=orbits,
                         tdi_config=TDIConfig("2nd generation", force_backend=backend),
                         sampling_frequency=0.1)
    data = groups(xp)
    assert callable(wf.backend.mbh_ragged_tdi), "Rebuild the native backend"
    fields = ("x", "tdi_amp", "tdi_phase", "phase_ref")
    with waveform_stream(xp):
        expected = []
        for t, x, a, p, sky in data:
            ordinary = TDTDIonTheFly(t, a, p, 0.1, t.shape[0], t_input=x,
                                     tdi_config=wf.tdi_config, orbits=orbits, force_backend=backend)
            expected.append(ordinary(*sky, return_spline=False))
    native = wf.backend.mbh_ragged_tdi
    records = []
    def record(*args):
        records.append(args)
        native(*args)
    wf.backend = SimpleNamespace(name=wf.backend.name, mbh_ragged_tdi=record)
    result = _batch_responses(wf, data, False)
    reverse = _batch_responses(wf, data[::-1], False)[::-1]
    for got, single, reordered in zip(result, expected, reverse):
        for field in fields:
            actual = getattr(got, field)
            xp.testing.assert_array_equal(actual, getattr(reordered, field))
            reference = getattr(single, field)
            # Across binaries CPU/CUDA compilers can contract individual products differently.
            scale = xp.max(xp.abs(reference))
            xp.testing.assert_allclose(actual, reference, rtol=2e-13, atol=float(scale)*2e-13)
        assert bool(xp.any(got.tdi_amp != 0))


    orbits_handle, cfg, batch = records[0]
    bad = list(batch[0])
    bad[0] = bad[0][:, :-1]
    with pytest.raises((TypeError, ValueError)):
        native(orbits_handle, cfg, (tuple(bad),))
    with pytest.raises(ValueError, match="overlap"):
        native(orbits_handle, cfg, (batch[0], batch[0]))
    if xp is not np:
        stream = xp.cuda.get_current_stream()
        before = batch[0][0].copy()
        stream.begin_capture()
        native(orbits_handle, cfg, batch)
        graph = stream.end_capture()
        batch[0][0].fill(xp.nan)
        graph.launch(stream)
        xp.testing.assert_array_equal(batch[0][0], before)

    check_waveform_entry(wf, backend, xp)


def check_waveform_entry(response, backend, xp):
    from lisatools.domains import TDSettings
    from lisatools.response.ragged_tdi import with_ragged_response
    from lisatools.response.tdionfly import waveform_stream
    from lisatools.sources.waveformbase import TDTDIOnFlyWaveformBase

    class AnalyticWaveform(TDTDIOnFlyWaveformBase):
        def get_amp_phase(self, rows, *_args, **_kwargs):
            ids = rows.get() if hasattr(rows, "get") else rows
            sizes = [40 + 7*int(row) for row in ids]
            clocks = [np.linspace(0, 20000, n)**1.01 for n in sizes]
            time = xp.asarray(np.stack([np.pad(t, (max(sizes)-n, 0), mode="edge")
                                        for t, n in zip(clocks, sizes)]))
            u = time[:, None, :]/20000
            return time, 1.e-21*(1+u*u), 200*u+90*u*u

        def process_amp_phase(self, amp, phase):
            return amp, phase

        def detector_frame_delay(self, ra, dec, merger_time):
            return 90*ra

    wf = AnalyticWaveform(waveform_t0=1.e5, data_td_settings=TDSettings(4096,10,t0=1.e5),
                          orbits=response.orbits, freq_max=0.04, force_backend=backend)
    native = with_ragged_response(wf)
    assert native is not wf
    def tracks(w, ids, nodes):
        ids = xp.asarray(ids)
        return w.build_tdi_tracks(ids, inclination=0.3+0.1*ids, psi=0.2, ra=0.5+ids,
                                  dec=0.1+0.1*ids, merger_time=100.*ids,
                                  evaluation_times=nodes, fill_splines=nodes is None)
    # Caller nodes include the two clipped ends. Own nodes exercise unequal
    # query lengths and a complete output spline fit on each genuine grid.
    for nodes in (xp.linspace(99500., 126000., 61), None):
        with waveform_stream(xp):
            mixed = tracks(native, [1,0], nodes)
            oracle = tracks(wf, [1,0], nodes)
            assert mixed.parts is not None
            if nodes is not None:
                xp.testing.assert_array_equal(mixed.inside, oracle.inside)
            for field in ("x", "tdi_amp", "tdi_phase", "phase_ref"):
                got = getattr(mixed.output,field)
                xp.testing.assert_array_equal(got, getattr(oracle.output,field))
            for j, ident in enumerate((1,0)):
                alone = tracks(native, [ident], nodes)
                for field in ("x", "tdi_amp", "tdi_phase", "phase_ref"):
                    value = getattr(alone.output,field)[0]
                    xp.testing.assert_array_equal(getattr(mixed.output,field)[j,...,-value.shape[-1]:],
                                                  value)


def test_cpu_ragged_tdi():
    compare("cpu", np)


def test_cuda_ragged_tdi():
    cp = pytest.importorskip("cupy")
    from lisatools import has_backend
    try:
        count = cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError as exc:
        pytest.skip(str(exc))
    if not count:
        pytest.skip("CUDA device unavailable")
    backend = next((name for name in ("cuda13x","cuda12x","cuda11x") if has_backend(name)), None)
    assert backend, "Install the local CUDA backend on the GPU acceptance runner"
    with cp.cuda.Stream(non_blocking=True):
        compare(backend, cp)

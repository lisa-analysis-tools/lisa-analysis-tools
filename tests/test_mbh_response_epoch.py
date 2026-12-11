"""Translate known orbit and mode clocks and recover their original delayed responses."""
from copy import copy
from types import SimpleNamespace

import numpy as np
import pytest


def test_fixed_epoch():
    from lisatools.response.local_clock import fixed_epoch, orbit_arguments
    from lisatools.sources.waveformbase import TDTDIOnFlyWaveformBase
    assert fixed_epoch(None) is None
    assert fixed_epoch(np.int64(-7)) == -7.
    for value in (True, np.inf, np.nan, "auto", [1., 2.]):
        with pytest.raises(ValueError, match="response_epoch"):
            fixed_epoch(value)
    assert TDTDIOnFlyWaveformBase.response_epoch.fset is None
    args = [5., 30., 4, 17., 4., 13, object()]
    moved = orbit_arguments(args, 3.)
    assert moved == (2., 30., 4, 14., 4., 13, args[-1])
    assert orbit_arguments(args, None) is args
    from lisatools.response.local_clock import MERGER_DAY, epoch_setting, merger_day_origin
    assert MERGER_DAY == "merger_day" and epoch_setting("merger_day") == "merger_day"
    assert epoch_setting(None) is None and epoch_setting(np.int64(-7)) == -7.
    for value in (True, np.inf, "auto", "Merger_Day", [1., 2.]):
        with pytest.raises(ValueError, match="response_epoch"):
            epoch_setting(value)
    # np.rint: ties go to the even day
    np.testing.assert_array_equal(
        merger_day_origin(0.0, np.array([43200.0, 129600.0, 43199.999, 43200.001])),
        [0.0, 172800.0, 0.0, 86400.0])


def check_projection(backend, xp, adapter):
    from tests.test_mbh_ragged_tdi import groups
    from lisatools import get_backend
    from lisatools.detector import EqualArmlengthOrbits
    from lisatools.response.ragged_tdi import _batch_responses
    from lisatools.response.tdiconfig import TDIConfig
    from lisatools.response.tdionfly import waveform_stream
    from lisatools.sources.waveformbase import TDTDIOnFlyWaveformBase

    class Waveform(SimpleNamespace):
        _response_at_nodes = TDTDIOnFlyWaveformBase._response_at_nodes

    epoch = float(2**27)
    orbit = EqualArmlengthOrbits(dt=3600., linear_interp_setup=False, force_backend=backend)
    args = list(orbit.pycppdetector_args)
    args[0], args[3] = 15., -27.
    orbit.pycppdetector_args = args
    wf = Waveform(xp=xp, backend=get_backend(backend), force_backend=backend,
                  orbits=orbit, tdi_config=TDIConfig("2nd generation", force_backend=backend),
                  sampling_frequency=0.1)
    source = copy(wf)
    source.orbits = copy(wf.orbits)
    later = list(args)
    later[0] += epoch
    later[3] += epoch
    source.orbits.pycppdetector_args = later

    def project(waveform, inputs, epochs):
        if adapter == "native":
            return _batch_responses(waveform, inputs, False, epochs=epochs)
        if adapter == "jax":
            from lisatools.jax.reftemplate.mbh import response_waveform
            port = response_waveform(waveform)
            return port._batch_responses(port, inputs, False, epochs=epochs)
        return [waveform._response_at_nodes(*row, False, epoch=e)
                for row, e in zip(inputs, epochs, strict=True)]

    # Dyadic labels isolate any error in the translation or in returning the
    # absolute clock. Keep sky, input amplitudes and phases identical.
    with waveform_stream(xp):
        near, far = [], []
        for t, x, *fields in groups(xp):
            t, x = (xp.rint(a * 2**14) / 2**14 for a in (t, x))
            near.append((t, x, *fields))
            far.append((t + epoch, x + epoch, *fields))
        expected = project(wf, near, [None] * len(near))
        actual = project(source, far[::-1], [epoch] * len(far))[::-1]
        for (t, *_), a, b in zip(far, expected, actual, strict=True):
            xp.testing.assert_array_equal(b.x, t)
            assert bool(xp.any(a.tdi_amp))
            for field in ("tdi_amp", "tdi_phase", "phase_ref"):
                xp.testing.assert_array_equal(getattr(a, field), getattr(b, field))
        # Two origins in one call: grouping the rows by origin changes no row, in either order.
        origins = [epoch + (i % 2) * 2.0**20 for i in range(len(far))]
        mixed = project(source, far, origins)
        reverse = project(source, far[::-1], origins[::-1])[::-1]
        for row, origin, together, reordered in zip(far, origins, mixed, reverse, strict=True):
            alone, = project(source, [row], [origin])
            assert bool(xp.any(alone.tdi_amp))
            for field in ("x", "tdi_amp", "tdi_phase", "phase_ref"):
                xp.testing.assert_array_equal(getattr(together, field), getattr(alone, field))
                xp.testing.assert_array_equal(getattr(reordered, field), getattr(alone, field))
        assert source.orbits.pycppdetector_args[0] == 15. + epoch
        assert source.orbits.pycppdetector_args[3] == -27. + epoch


@pytest.mark.parametrize("adapter", ["single", "native", "jax"])
def test_response_epoch_cpu(adapter):
    check_projection("cpu", np, adapter)


def test_response_epoch_cuda():
    cp = pytest.importorskip("cupy")
    from tests.test_emri_mode_sum_kernel import _gpu_backend
    if cp.cuda.runtime.getDeviceCount() < 1:
        pytest.skip("CUDA device required")
    backend = _gpu_backend()
    assert backend, "Install the local CUDA backend on the GPU acceptance runner"
    with cp.cuda.Stream(non_blocking=True):
        for adapter in ("single", "native", "jax"):
            check_projection(backend, cp, adapter)

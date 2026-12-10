"""Exact MBHB mode samples on their own clock, including guarded and support-edge pixels."""

from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest

from lisatools import get_backend, has_backend
from lisatools.reftemplate import NativeKnotGrid
from lisatools.sources.bbh.native_heterodyne import _Row, _signal
from lisatools.sources.bbh.reftemplate import mbh_heterodyned_template
from lisatools.utils.utility import asnumpy
from tests.test_mbh_native_device_dispatch import ArrayWaveform, _module


def _check_arrays(xp, binding):
    rng = np.random.default_rng(42)
    row = object.__new__(_Row)
    row.xp, row.first, row.nch = xp, -77, 3
    row.x = xp.array([10.0, 10.001, 12.5, 15.0, 29.0])
    row.times = xp.asarray(np.r_[10, 10.001, 12.5, 15, 29, rng.uniform(10, 29, 300)])
    row.env = tuple(xp.asarray(rng.normal(size=(2, 6, 5))) for _ in range(4))
    row.phase = tuple(xp.asarray(rng.normal(size=(2, 5))) for _ in range(4))
    row.phase[0][...] += 2000
    cache = xp.asarray(np.exp(1j * rng.normal(size=(2, len(row.times)))))
    indices = xp.arange(row.times.size - 1, -1, -1, dtype=xp.int64) + row.first
    for carrier in (None, cache):
        row.evaluate_signal = None
        oracle = _signal(row, 1, indices, carrier)
        row.evaluate_signal = binding
        actual = _signal(row, 1, indices, carrier)
        xp.testing.assert_allclose(actual, oracle, atol=2e-9, rtol=2e-12)
    out = xp.zeros((3, 2))
    args = (out, row.x, row.packed_cubics[1], row.times)
    invalid = xp.asarray([-1, len(row.times)], dtype=xp.int64)
    binding(*args, invalid, None)
    assert bool(xp.isnan(out).all())
    with pytest.raises((TypeError, ValueError)):
        binding(*args, invalid.astype(xp.int32), None)
    with pytest.raises((TypeError, ValueError)):
        binding(*args, invalid, cache[1, :-1])
    if xp is not np:
        # Replay must consume the new cache in the captured nondefault stream.
        local = xp.arange(2, dtype=xp.int64)
        carrier = cache[1].copy()
        stream = xp.cuda.get_current_stream()
        stream.begin_capture()
        binding(*args, local, carrier)
        graph = stream.end_capture()
        out.fill(xp.nan)
        carrier.fill(0)
        graph.launch(stream)
        xp.testing.assert_array_equal(out, xp.zeros_like(out))


def _check_template(xp, backend, intermediate):
    calls = []

    def signal(out, x, poly, times, indices, carrier):
        calls.append((x.size, carrier is not None))
        backend.mbh_hermite_signal(out, x, poly, times, indices, carrier)

    bindings = SimpleNamespace(mbh_hermite_project=backend.mbh_hermite_project,
                               mbh_hermite_cells=backend.mbh_hermite_cells,
                               mbh_hermite_signal=signal)

    class Waveform(ArrayWaveform):
        def get_dense_times(self, nodes):
            times = super().get_dense_times(nodes)
            # Delay only the shifted proposal clock by one ULP, including its edge samples.
            if float(nodes[0, 0]) > self.data_t0 - 4.0:
                times = self.xp.nextafter(times, self.xp.inf)
            return times

    def template(implementation):
        return mbh_heterodyned_template(
            Waveform(xp, bindings), method="native_hermite", correction_backend=implementation,
            response_grid=NativeKnotGrid(4) if intermediate else None,
        )

    native, array = template("native"), template("array")
    for candidate in (native, array):
        candidate.set_reference(0.0)
    intrinsic = xp.asarray([0.0, 0.0, 0.14])
    kw = dict(ra=xp.asarray([0.0, 1.0, 0.11]), merger_time=xp.asarray([0.0, 0.0, 2.25]))
    fields = native(intrinsic, **kw)
    xp.testing.assert_array_equal(fields[0][0:1], native._reference[2][0])
    ref = native._reference[0]
    assert (ref.x.size, True) in calls and (ref.x.size, False) in calls
    if intermediate:
        assert (ref.full_reference[0].x.size, False) in calls
    calls.clear()
    gold = array(intrinsic, **kw)
    assert not calls
    assert native.last_reason.tolist() == ["heterodyned"] * 3
    assert native.last_exact_phase_samples[1] > 0
    assert native.last_drift[2] == 0.0
    np.testing.assert_array_equal(native.last_exact_phase_samples, array.last_exact_phase_samples)
    for result, expected in zip(fields, gold, strict=True):
        np.testing.assert_allclose(asnumpy(result), asnumpy(expected), rtol=3e-12, atol=3e-12)
    order = xp.asarray([2, 1, 0, 1])
    mixed = native(intrinsic[order], **{k: v[order] for k, v in kw.items()})
    for i, original in enumerate(order.tolist()):
        single = native(intrinsic[original], **{k: v[original] for k, v in kw.items()})
        for result, one in zip(mixed, single, strict=True):
            xp.testing.assert_array_equal(result[i:i+1], one)


@pytest.mark.parametrize("module", ["numpy", "cupy"])
def test_exact_samples(module):
    xp = _module(module)
    names = ("cpu",) if xp is np else ("cuda13x", "cuda12x", "cuda11x")
    name = next((name for name in names if has_backend(name)), None)
    if name is None:
        pytest.skip(f"No {module} backend")
    backend = get_backend(name)
    signal = backend.mbh_hermite_signal
    assert callable(signal), "Rebuild the Hermite backend"
    with nullcontext() if xp is np else xp.cuda.Stream(non_blocking=True):
        _check_arrays(xp, signal)
        for intermediate in (False, True):
            _check_template(xp, backend, intermediate)

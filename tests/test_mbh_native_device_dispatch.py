"""Small CPU/CUDA array-dispatch checks; synthetic GBT fits, no binary generation."""

import weakref
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest

from lisatools.reftemplate import NativeKnotGrid
from lisatools.sources.bbh import native_heterodyne as native
from lisatools.sources.bbh.reftemplate import mbh_heterodyned_template
from lisatools.utils.utility import asnumpy
from tests.test_mbh_native_heterodyne import Waveform


class _Source(Waveform):
    def build_tdi_tracks(self, intrinsic, *, ra=0.0, **kw):
        tracks = super().build_tdi_tracks(intrinsic, ra=ra, **kw)
        if ra == 1.0:
            # One mode traverses both guarded and interpolated cells.
            out = tracks.output
            phi = out.phase_ref.copy()
            phi[0] += 0.17 * (out.x[0] - self.data_t0 - 8) ** 2
            out.phase_ref = phi
        return tracks


class ArrayWaveform(Waveform):
    """Expose the same tiny fits on either module, independently of a compiled LAT CUDA build."""

    def __init__(self, xp, backend=None):
        super().__init__()
        self.xp = xp
        self.backend = backend

    def _source(self):
        src = _Source()
        src.node_grid = getattr(self, "node_grid", None)
        return src

    def build_tdi_tracks(self, intrinsic, **kwargs):
        src = self._source()
        kwargs = {k: asnumpy(v) if isinstance(v, self.xp.ndarray) else v for k, v in kwargs.items()}
        tracks = src.build_tdi_tracks(asnumpy(intrinsic), **kwargs)
        out = tracks.output
        copy = self.xp.asarray

        def spline(fit):
            fields = {k: copy(getattr(fit, k)) for k in ("x", "y", "c1", "c2", "c3")}
            return SimpleNamespace(degree=fit.degree, **fields)

        tracks.eval_times = copy(tracks.eval_times)
        tracks.output = SimpleNamespace(
            x=copy(out.x),
            tdi_amp=copy(out.tdi_amp),
            tdi_envelope_spl=spline(out.tdi_envelope_spl),
            phase_ref_spl=spline(out.phase_ref_spl),
        )
        return tracks

    def __call__(self, intrinsic, **kwargs):
        fields = self._source()(asnumpy(intrinsic), **{k: asnumpy(v) for k, v in kwargs.items()})
        return tuple(self.xp.asarray(field) for field in fields)


class RecordingBackend:
    def __init__(self, xp, delegate=None):
        self.xp, self.delegate = xp, delegate
        self.lookups = 0
        self.calls = []

    @property
    def mbh_hermite_project(self):
        self.lookups += 1
        return self.project

    def project(self, output, a, b, d0, z0, cell, u, phasor):
        xp = self.xp
        assert all(
            isinstance(v, xp.ndarray) and v.flags.c_contiguous
            for v in (output, a, b, d0, z0, cell, u, phasor)
        )
        assert output.dtype == np.float64 and output.shape == (a.shape[0], cell.size)
        assert all(v.shape == a.shape and v.dtype == np.complex128 for v in (a, b, d0, z0))
        assert cell.shape == u.shape == phasor.shape == (cell.size,)
        assert (cell.dtype, u.dtype, phasor.dtype) == (np.int32, np.float64, np.complex128)
        stream = None if xp is np else xp.cuda.get_current_stream().ptr
        self.calls.append((cell.size, stream))
        if self.delegate is not None:
            self.delegate(output, a, b, d0, z0, cell, u, phasor)
        else:
            dz = ((a[:, cell] * u + b[:, cell]) * u + d0[:, cell]) * u + z0[:, cell]
            output[...] = (dz * phasor).real


def _module(name):
    if name == "numpy":
        return np
    cp = pytest.importorskip("cupy")
    if cp.cuda.runtime.is_hip:
        pytest.skip("CUDA CuPy required")
    try:
        devices = cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError as exc:
        pytest.skip(f"CUDA runtime unavailable: {exc}")
    if not devices:
        pytest.skip("No CUDA device")
    return cp


def _template(wf, policy):
    return mbh_heterodyned_template(wf, method="native_hermite", response_grid=policy)


@pytest.mark.parametrize("module", ["numpy", "cupy"])
@pytest.mark.parametrize("intermediate", [False, True])
@pytest.mark.parametrize("fused", [False, True])
def test_device_dispatch(module, intermediate, fused):
    xp = _module(module)
    policy = NativeKnotGrid(4) if intermediate else None
    oracle = _template(ArrayWaveform(np), policy)
    oracle.set_reference(0.0)
    mass = [0.14, 0.20, 0.0, 0.0]
    kw = dict(ra=[0.11, 0.2, 1.0, 0.0], merger_time=[2.25, 38.0, 0.0, 0.0])
    expected = oracle(mass, **kw)

    recorder = RecordingBackend(xp) if fused else None
    het = _template(ArrayWaveform(xp, recorder), policy)
    with xp.cuda.Stream(non_blocking=True) if xp is not np else nullcontext():
        het.set_reference(0.0)
    ref, carrier, base = het._reference
    for v in (*ref.env, *ref.phase, ref.times, ref.x, carrier, *base):
        assert isinstance(v, xp.ndarray)
    # A second stream consumes the reference and produces the proposal inputs.
    with xp.cuda.Stream(non_blocking=True) if xp is not np else nullcontext():
        got = het(xp.asarray(mass), **{k: xp.asarray(v) for k, v in kw.items()})
        assert all(isinstance(v, xp.ndarray) for v in got)
        assert het.last_reason.tolist() == ["heterodyned", "span", "heterodyned", "heterodyned"]
        np.testing.assert_array_equal(het.last_exact_phase_samples, oracle.last_exact_phase_samples)
        assert 0 < het.last_exact_phase_samples[2] < ref.times.size
        np.testing.assert_allclose(het.last_drift, oracle.last_drift, rtol=2e-12)
        for actual, gold in zip(got, expected, strict=True):
            np.testing.assert_allclose(asnumpy(actual), gold, rtol=2e-12, atol=2e-12)
        if recorder:
            stream = xp.cuda.get_current_stream().ptr if xp is not np else None
            assert recorder.lookups == 1 and recorder.calls
            assert all(ptr == stream for _, ptr in recorder.calls)
            recorder.calls.clear()
            het(0.0, ra=1.0)
            # Only unguarded mode-samples reach the binding. Both rows have identical clocks.
            assert sum(n for n, _ in recorder.calls) == (
                ref.modes * ref.times.size - het.last_exact_phase_samples[0]
            )


@pytest.mark.parametrize("module", ["numpy", "cupy"])
def test_registered_project_if_built(module):
    from lisatools import get_backend, has_backend

    xp = _module(module)
    names = ("cpu",) if xp is np else ("cuda13x", "cuda12x", "cuda11x")
    name = next((name for name in names if has_backend(name)), None)
    if name is None:
        pytest.skip(f"No {module} LAT backend")
    project = getattr(get_backend(name), "mbh_hermite_project", None)
    if project is None:
        pytest.skip(f"installed {name} backend lacks mbh_hermite_project")
    backend = RecordingBackend(xp, project)
    backend.mbh_hermite_cells = get_backend(name).mbh_hermite_cells
    reference = _template(ArrayWaveform(np), None)
    candidate = _template(ArrayWaveform(xp, backend), None)
    reference.set_reference(0.0)
    candidate.set_reference(0.0)
    expected = reference(0.1)[0]
    streams = (
        [nullcontext()]
        if xp is np
        else [xp.cuda.Stream.null, xp.cuda.Stream.ptds, xp.cuda.Stream(non_blocking=True)]
    )
    for stream in streams:
        with stream:
            np.testing.assert_allclose(asnumpy(candidate(0.1)[0]), expected, rtol=2e-12, atol=2e-12)
            if xp is not np:
                assert backend.calls[-1][1] == stream.ptr
    assert backend.calls


def test_jax_response_rejected_before_fitting():
    wf = Waveform()
    wf.xp = pytest.importorskip("jax.numpy")
    with pytest.raises(ValueError, match="JAX response"):
        _template(wf, None)


@pytest.mark.parametrize("module", ["numpy", "cupy"])
def test_coefficients_require_matching_storage(module):
    class MixedStorage(ArrayWaveform):
        def build_tdi_tracks(self, *args, **kwargs):
            tracks = super().build_tdi_tracks(*args, **kwargs)
            fit = tracks.output.tdi_envelope_spl
            fit.c3 = memoryview(asnumpy(fit.c3))
            return tracks

    xp = _module(module)
    with pytest.raises(ValueError, match=f"requires {xp.__name__} waveform arrays"):
        _template(MixedStorage(xp), None).set_reference(0.0)


@pytest.mark.parametrize("fail", [False, True])
def test_last_launch_buffers_live_until_row_completes(monkeypatch, fail):
    # Model an asynchronous binding which borrows raw pointers and returns immediately.
    # Deliberately discard the output and all caller refs after each launch.
    borrowed = []

    def binding(*buffers):
        borrowed.append([weakref.ref(v) for v in buffers])

    def check_live():
        assert borrowed and all(ref() is not None for ref in borrowed[-1])

    def delta(ref, prop, cache, grid, project):
        for _ in range(2):
            if borrowed:
                check_live()  # the next guard readback retires this launch
            coeff = np.ones((3, 5), np.complex128).T
            native._project(
                np,
                project,
                coeff,
                coeff,
                coeff,
                coeff,
                np.arange(3),
                np.ones(3),
                np.ones(3, np.complex128),
            )
        assert all(ref() is None for ref in borrowed[0])
        if fail:
            raise MemoryError("after launch")
        return np.ones(3), 0.0, 0

    monkeypatch.setattr(native, "_delta", delta)
    stream = Mock()
    stream.synchronize.side_effect = check_live

    def finite(h):
        check_live()  # the row's final blocking check
        return np.isfinite(h)

    xp = SimpleNamespace(isfinite=finite, cuda=SimpleNamespace(get_current_stream=lambda: stream))
    template = SimpleNamespace(
        xp=xp,
        _project=binding,
        _row=lambda *args: None,
        _reference=(None, None, (np.zeros(3),)),
        _transform_grid=None,
    )
    with pytest.raises(MemoryError, match="after launch") if fail else nullcontext():
        native.NativeHermiteTemplate._correct(template, (), {})
    assert stream.synchronize.call_count == int(fail)
    assert all(ref() is None for ref in borrowed[-1])


@pytest.mark.parametrize("failure", [None, "waveform", "copy", "fence"])
def test_legacy_reuse_follows_last_fallback_copy(failure):
    order = []
    caller, legacy = Mock(ptr=7), MagicMock(ptr=0)
    caller.record.side_effect = ["inputs ready", "last copy queued"]
    legacy.record.return_value = "waveform ready"
    caller.wait_event.side_effect = order.append
    caller.synchronize.side_effect = lambda: order.append("caller completed")
    legacy.synchronize.side_effect = lambda: order.append("legacy completed")

    def wait_on_legacy(event):
        order.append(event)
        if failure == "fence" and event == "last copy queued":
            raise MemoryError("fence")

    legacy.wait_event.side_effect = wait_on_legacy

    class Field:
        device = SimpleNamespace(id=0)

        def copy(self):
            order.append("copy")
            if failure == "copy" and order.count("copy") == 2:
                raise MemoryError("copy")
            return Field()

    def fallback():
        order.append("waveform")
        if failure == "waveform":
            raise MemoryError("waveform")
        return Field(), Field()

    cuda = SimpleNamespace(
        get_current_stream=lambda: caller,
        Stream=SimpleNamespace(null=legacy),
        runtime=SimpleNamespace(getDevice=lambda: 0),
    )
    template = SimpleNamespace(xp=SimpleNamespace(cuda=cuda, ndarray=Field), _fallback=fallback)
    with pytest.raises(MemoryError, match=failure) if failure else nullcontext():
        native.NativeHermiteTemplate._on_grid(template)
    if failure == "waveform":
        assert order == ["inputs ready", "waveform", "legacy completed"]
        return
    expected = ["inputs ready", "waveform", "waveform ready", "copy", "copy"]
    if failure != "copy":
        expected.append("last copy queued")
    if failure:
        expected.append("caller completed")
    assert order == expected

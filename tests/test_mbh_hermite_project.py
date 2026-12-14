"""Fused projection in isolation. No waveform generator, orbit or STFT setup."""

import numpy as np
import pytest


def inputs(xp, nch=3, ncell=9, n=67):
    rng = np.random.default_rng(413)
    coeffs = [
        xp.asarray(rng.normal(size=(nch, ncell)) + 1j * rng.normal(size=(nch, ncell)))
        for _ in range(4)
    ]
    cell = rng.integers(0, ncell, n, dtype=np.int32) if ncell else np.zeros(n, np.int32)
    u = rng.uniform(size=n)
    if n >= 2:
        u[:2] = [0.0, 1.0]
    phase = np.exp(1j * rng.uniform(-np.pi, np.pi, n))
    return [xp.full((nch, n), -98.0), *coeffs, xp.asarray(cell), xp.asarray(u), xp.asarray(phase)]


def expected(args):
    _, a, b, d0, z0, cell, u, phasor = args
    z = ((a[:, cell] * u + b[:, cell]) * u + d0[:, cell]) * u + z0[:, cell]
    return (z * phasor).real


@pytest.fixture
def cpu():
    from lisatools import get_backend

    project = get_backend("cpu").mbh_hermite_project
    assert callable(project), "Rebuild the CPU mirror to run this kernel test"
    return project


@pytest.mark.parametrize("shape", [(3, 9, 67), (1, 1, 1), (2, 0, 0), (0, 3, 7)])
def test_cpu_arrays(cpu, shape):
    args = inputs(np, *shape)
    ref = expected(args)
    for coeff in args[1:5]:
        coeff.flags.writeable = False
    assert cpu(*args) is None
    np.testing.assert_allclose(args[0], ref, rtol=2e-15, atol=3e-15)


def check_invalid_cells(project, xp):
    args = inputs(xp)
    ref = expected(args)
    args[5][:4] = xp.asarray([np.iinfo(np.int32).min, -1, args[1].shape[1], np.iinfo(np.int32).max],
                              dtype=xp.int32)
    project(*args)
    xp.testing.assert_array_equal(xp.isnan(args[0][:, :4]), True)
    xp.testing.assert_allclose(args[0][:, 4:], ref[:, 4:], rtol=2e-15, atol=3e-15)
    empty = inputs(xp, 2, 0, 3)
    project(*empty)
    xp.testing.assert_array_equal(xp.isnan(empty[0]), True)


def test_invalid_cells(cpu):
    check_invalid_cells(cpu, np)


@pytest.mark.parametrize("field,change", [
    (0, lambda v: v.astype(np.float32)),
    (1, lambda v: v.astype(np.complex64)),
    (5, lambda v: v.astype(np.int64)),
    (6, lambda v: v.astype(np.float32)),
    (7, lambda v: v.real.copy()),
    (0, lambda v: v.T),
    (2, lambda v: np.asfortranarray(v)),
    (4, lambda v: v.ravel()),
    (3, lambda v: np.empty((1, v.size), v.dtype)),
    (5, lambda v: v[:-1]),
    (6, lambda v: v[::-1]),
    (7, lambda v: v[None]),
])
def test_bad_arrays(cpu, field, change):
    args = inputs(np)
    args[field] = change(args[field])
    with pytest.raises((TypeError, ValueError)):
        cpu(*args)


def test_cell_count_overflow(cpu):
    args = inputs(np, nch=0, n=0)
    # No allocation. The last column's cell ID would exceed int32.
    args[1:5] = [np.empty((0, int(np.iinfo(np.int32).max) + 2), np.complex128)] * 4
    with pytest.raises(OverflowError, match="cell"):
        cpu(*args)


def test_output_storage(cpu):
    args = inputs(np)
    args[0].flags.writeable = False
    with pytest.raises((TypeError, ValueError)):
        cpu(*args)
    args = inputs(np, nch=1)
    args[0] = args[6].reshape(1, -1)
    with pytest.raises(ValueError, match="overlap"):
        cpu(*args)
    args[0] = np.ndarray(args[0].shape, dtype=np.float64, buffer=bytearray(args[0].nbytes + 1),
                         offset=1)
    with pytest.raises(ValueError, match="aligned"):
        cpu(*args)


def check_native_cells(binding, xp):
    from lisatools.sources.bbh.native_heterodyne import _Row, _hermite_cells

    rng = np.random.default_rng(174)
    def row(x):
        fit = object.__new__(_Row)
        fit.xp, fit.nch = xp, 3
        fit.x = xp.array(x, dtype=xp.float64)
        fit.env = tuple(xp.asarray(rng.normal(size=(2, 6, len(x)))) for _ in range(4))
        fit.phase = tuple(xp.asarray(rng.normal(size=(2, len(x)))) for _ in range(4))
        fit.phase[0][:] += 3500
        fit.prepare_cells = None
        return fit

    ref, prop = row([0, 0.6, 1, 1.5, 2]), row([-0.5, 0.2, 1.2, 2])
    left = xp.array([0.2, 0.5, 0.6, 1.0, 1.45, 1.5])
    right = xp.array([0.3, 0.6, 0.75, 1.2, 1.5, 1.8])
    ir, ip = [xp.searchsorted(fit.x, left, side="right").astype(xp.int64)-1 for fit in (ref, prop)]
    expected, bound = _hermite_cells(ref, prop, 1, left, right, ir, ip)
    prop.prepare_cells = binding
    actual, actual_bound = _hermite_cells(ref, prop, 1, left, right, ir, ip)
    xp.testing.assert_allclose(actual, xp.stack(expected), rtol=2e-12, atol=4e-12)
    xp.testing.assert_allclose(actual_bound, bound, rtol=1e-14, atol=2e-15)
    assert bool((bound > 0.6).any()) and bool((bound < 0.6).any())
    ir[1] = -1
    bad, bounds = _hermite_cells(ref, prop, 1, left, right, ir, ip)
    assert bool(xp.isnan(bounds[1])) and bool(xp.isnan(bad[:, :, 1]).all())


def test_cpu_occupied_cells():
    from lisatools import get_backend

    check_native_cells(get_backend("cpu").mbh_hermite_cells, np)


def test_cuda_current_stream():
    cp = pytest.importorskip("cupy")
    from lisatools import get_backend, has_backend

    try:
        devices = cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError as exc:
        pytest.skip(str(exc))
    if not devices:
        pytest.skip("CUDA device unavailable")
    name = next((name for name in ("cuda13x", "cuda12x", "cuda11x") if has_backend(name)), None)
    if name is None:
        pytest.skip("CUDA backend unavailable")
    project = get_backend(name).mbh_hermite_project
    assert callable(project), "Rebuild the CUDA backend to run this kernel test"
    stream = cp.cuda.Stream(non_blocking=True)
    with stream:
        check_native_cells(get_backend(name).mbh_hermite_cells, cp)
        ref = expected(inputs(np))
        args = inputs(cp)
        project(*args)
        np.testing.assert_allclose(args[0].get(), ref, rtol=2e-15, atol=3e-15)
        check_invalid_cells(project, cp)
        # Replaying the captured stream must rerun the kernel with the new coefficients.
        stream.begin_capture()
        project(*args)
        graph = stream.end_capture()
        args[1] *= 2
        args[0].fill(np.nan)
        graph.launch(stream)
        cp.testing.assert_allclose(args[0], expected(args), rtol=2e-15, atol=3e-15)

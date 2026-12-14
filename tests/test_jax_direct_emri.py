"""The direct EMRI JAX band projector uses the native Fourier convention."""

import numpy as np
import pytest

from lisatools.stft_tracks import STFTTrackAccumulator


@pytest.mark.parametrize("alpha,samples", [(0.0, None), (0.23, 1024), (0.5, None)])
@pytest.mark.parametrize("slope", [False, True])
def test_fresnel_projector(alpha, samples, slope):
    pytest.importorskip("jax")

    dt = 4096.0
    native = STFTTrackAccumulator(
        dt, 0.001, 50, alpha, window_samples=samples, linear_envelope=slope
    )
    jax_acc = STFTTrackAccumulator(
        dt, 0.001, 50, alpha, window_samples=samples, linear_envelope=slope, implementation="jax"
    )
    rng = np.random.default_rng(42)
    shape = (4, 3, 5)
    a = rng.normal(size=shape)
    ph = rng.normal(size=shape)
    f = rng.uniform(-0.02, 0.02, size=shape)
    fd = rng.choice([0, -0.5e-20, 2e-6, -1.7e-7], size=shape)
    widths = rng.choice([-1, 0, 3, 15, 70], size=(4, 5))
    rows = np.array([1, 0, 1, 0])
    widths[rows == 1] = np.minimum(widths[rows == 1], 3)
    slopes = rng.uniform(-1e-5, 1e-5, size=shape) if slope else None

    def run(acc, subset, labels, output):
        return acc(
            a[subset],
            ph[subset],
            f[subset],
            fd[subset],
            half_width=widths[subset],
            component_row=labels,
            out=output,
            slope=None if slopes is None else slopes[subset],
        )

    initial = rng.normal(size=(2, 3, 5, 50)).astype(np.complex128)
    reference = run(native, slice(None), rows, initial.copy())
    actual = run(jax_acc, slice(None), rows, initial.copy())
    np.testing.assert_allclose(actual, reference, rtol=2e-8, atol=1e-7)
    for row in [0, 1]:
        sel = rows == row
        one = run(jax_acc, sel, np.zeros(sel.sum(), dtype=int), initial[row : row + 1].copy())
        np.testing.assert_array_equal(actual[row], one[0])


def test_jax_rounded_band_edges():
    pytest.importorskip("jax")
    duration = 64.0
    z = np.ones((1, 1, 2))
    freqs = np.array([9.75, 13.25])[None, None, :] / duration
    inputs = (z, z, freqs, z * 0.0)
    full = STFTTrackAccumulator(duration, 0.0, 20)(*inputs, half_width=[[0, 0]])
    acc = STFTTrackAccumulator(duration, 10 / duration, 4, implementation="jax")
    crop = acc(*inputs, half_width=[[0, 0]])
    assert np.count_nonzero(crop) == 2
    np.testing.assert_allclose(crop, full[..., 10:14], rtol=1e-10, atol=1e-10)


def test_weak_chirp_with_linear_envelope():
    pytest.importorskip("jax")
    length = 4096.0
    f = float.fromhex("0x1.8e10d3a69204cp-37")
    z = np.ones((1, 1, 1))
    acc = STFTTrackAccumulator(length, 0.0, 1, linear_envelope=True, implementation="jax")
    value = acc(z, z * 0, z * f, z * 1e-22, slope=1e-5 * z, half_width=[[0]], scale=1.0).item()
    # Independent quadrature of the complex chirp over the whole rectangle.
    nodes, weights = np.polynomial.legendre.leggauss(20)
    tau = nodes * length / 2
    phase = np.pi * (2 * f * tau + 1e-22 * tau * tau)
    expected = length / 2 * (weights @ ((1 + 1e-5 * tau) * np.exp(1j * phase)))
    np.testing.assert_allclose(value, expected, rtol=0.0, atol=1e-12 * length)


def _check_daily_half_bins(xp, backend):
    length = 86400.0
    df = 1.0 / length
    half_bins = (np.arange(4, 40) + 0.5) * df
    freqs = np.concatenate((np.nextafter(half_bins, 0), half_bins, np.nextafter(half_bins, np.inf)))
    ones = xp.ones((1, 1, freqs.size))
    expected = np.floor(freqs / df + 0.5).astype(int)
    for implementation in ("native", "jax"):
        acc = STFTTrackAccumulator(length, 0.0, 45, force_backend=backend, implementation=implementation)
        out = acc(
            ones, ones * 0, xp.asarray(freqs).reshape(ones.shape), ones * 1e-14,
            half_width=xp.zeros((1, freqs.size), dtype=xp.int32),
        )
        assert int(xp.count_nonzero(out)) == freqs.size
        xp.testing.assert_array_equal(xp.abs(out[0, 0]).argmax(axis=-1), xp.asarray(expected))


def test_daily_half_bins_and_neighbouring_frequencies():
    pytest.importorskip("jax")
    _check_daily_half_bins(np, "cpu")


def test_cuda_fresnel_projector():
    jax = pytest.importorskip("jax")
    cp = pytest.importorskip("cupy")
    if jax.default_backend() != "gpu":
        pytest.skip("requires a JAX CUDA device")
    from tests.test_emri_mode_sum_kernel import _gpu_backend

    backend = _gpu_backend()
    if backend is None:
        pytest.skip("requires the LAT CUDA backend")
    stream = cp.cuda.Stream(non_blocking=True)
    with stream:
        shape = (6, 3, 5)
        a = cp.linspace(-1.0, 1.0, np.prod(shape)).reshape(shape)
        f = cp.full(shape, 0.02)
        fdot = cp.full(shape, 1e-10)
        p = cp.ones(shape)
        rows = cp.array([1, 0, 1, 0, 1, 0])
        acc = STFTTrackAccumulator(
            2048.0, 0.01, 64, 0.21, window_samples=512, force_backend=backend
        )
        native = acc(a, p, f, fdot, component_row=rows)
        acc.implementation = "jax"
        result = acc(a, p, f, fdot, component_row=rows)
        one = acc(a[::2], p[::2], f[::2], fdot[::2])
        _check_daily_half_bins(cp, backend)
    stream.synchronize()
    cp.testing.assert_allclose(result, native, rtol=2e-8, atol=1e-7)
    cp.testing.assert_array_equal(result[1], one[0])

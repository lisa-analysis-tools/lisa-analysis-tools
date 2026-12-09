"""Ordered JAX family samples from original cubic coefficients and their public STFT selector."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)

from lisatools.direct_stft import CellTable, CubicTracks, dense_stft, knot_summary, transform_cells
from lisatools.direct_stft._jax import prepare_family_track
from lisatools.direct_stft.tracks import evaluate
from lisatools.reftemplate import SegmentGrid
from lisatools.utils.utility import asnumpy


def _tracks(xp, order=(0, 1)):
    # The second source has repeats of its first knot; only the last copy
    # carries the first physical cubic. Its family has two members, beside a triple.
    clocks = np.array([[0.0, 2.0, 11.0, 23.0, 41.0], [5.0, 5.0, 5.0, 16.0, 31.0]])
    row = np.array([0, 0, 0, 1, 1])
    indices = np.concatenate([np.flatnonzero(row == i) for i in order])
    x = clocks[row]
    n = len(row)
    i = np.arange(n)[:, None]
    rate = np.where(i % 2, -1.0, 1.0) * (0.36 + 0.01 * i)
    y = (1 + 0.2 * i + 0.001 * x) * np.exp(0.2j * i)
    levels = np.stack((y, -0.3j * y), axis=1)
    levels[row == 1, :, :2] = 0.0
    amp = (levels, 0.0003 * levels, 0.00001j * levels, -0.00000003 * levels)
    slope = np.broadcast_to(rate, x.shape)
    phase = (rate * x + 0.3 * i, slope, 0.00021 * slope, -0.000003 * slope)
    return CubicTracks(
        xp.asarray(1e6 + x[indices]),
        tuple(xp.asarray(v[indices]) for v in amp),
        tuple(xp.asarray(v[indices]) for v in phase),
        xp.asarray([order.index(v) for v in row[indices]]),
        xp.zeros(len(indices), dtype=xp.int64),
        len(order),
    )


def _reference(tracks, summary, family, times, het, planes, seed):
    acc = seed.copy()
    for slot in range(summary.members.shape[1]):
        ids = summary.members[family, slot]
        keep = ids >= 0
        component = np.maximum(0, ids)
        envelope, phase = evaluate(tracks, component, times)
        conjugate = summary.conj[component]
        if het is not None:
            phase = np.where(conjugate, phase - het, phase + het)
        angle = np.where(conjugate, phase, -phase)[:, None]
        imag = np.where(conjugate[:, None], -envelope.imag, envelope.imag)
        re = envelope.real * np.cos(angle) - imag * np.sin(angle)
        acc[0] += np.where(keep[:, None], re, 0.0)
        if planes == 2:
            im = envelope.real * np.sin(angle) + imag * np.cos(angle)
            acc[1] += np.where(keep[:, None], im, 0.0)
    return acc


def _check(xp):
    tracks = _tracks(xp)
    source = _tracks(np)
    summary = knot_summary(tracks)
    oracle = knot_summary(source)
    prepared = prepare_family_track(
        tracks.knots,
        xp.stack(tracks.envelope, -1),
        xp.stack(tracks.phase, -1),
        summary.members,
        summary.conj,
    )
    family = np.array([0, 1, 1, 1, 0, 1, 0, 1, 0, 1, 0])
    times = 1e6 + np.array([-1.0, 5.0, 16.0, 31.0, 41.0, 44.0, 11.0, 0.0, 23.0, 7.5, 2.0])
    for planes, het in ((1, None), (2, np.linspace(-0.2, 0.7, len(family)))):
        seed = np.linspace(-0.8, 0.4, planes * len(family) * 2).reshape(planes, len(family), 2)

        def run(order, pieces):
            carry = xp.asarray(seed[:, order]).copy()
            for start, stop in pieces:
                carry = prepared(
                    carry,
                    xp.asarray(family[order]),
                    xp.asarray(times[order]),
                    None if het is None else xp.asarray(het[order]),
                    start,
                    stop,
                )
            return asnumpy(carry)

        all_slots = [(0, summary.members.shape[1])]
        result = run(slice(None), all_slots)
        assert result.dtype == np.float64
        expected = _reference(source, oracle, family, times, het, planes, seed)
        np.testing.assert_allclose(result, expected, rtol=3e-14, atol=2e-14)
        np.testing.assert_array_equal(result, run(slice(None), [(0, 1), (1, 3)]))
        np.testing.assert_array_equal(result[:, ::-1], run(slice(None, None, -1), all_slots))
        for i in range(len(family)):
            np.testing.assert_array_equal(result[:, i : i + 1], run(slice(i, i + 1), all_slots))

    # Public full-cadence path on the same components. Check both row order and physical padding.
    grid = SegmentGrid(1e6, 1.0, np.arange(0, 48, 16), 16, np.hanning(16), 1, 7)

    def dense(tracks, impl, budget):
        return asnumpy(dense_stft(tracks, grid, family_backend=impl, max_pairs=budget))

    pixels = dense(tracks, "jax", 13)
    np.testing.assert_allclose(pixels, dense(source, "array", 13), rtol=3e-13, atol=3e-13)
    np.testing.assert_array_equal(pixels, dense(tracks, "jax", 3))
    np.testing.assert_array_equal(pixels[::-1], dense(_tracks(xp, (1, 0)), "jax", 13))
    # Drop the two repeated columns of source one. The interval beginning at
    # the true first knot is shared with the padded representation.
    single = _tracks(xp, (1,))
    shorter = CubicTracks(
        single.knots[:, 2:],
        tuple(v[..., 2:] for v in single.envelope),
        tuple(v[:, 2:] for v in single.phase),
        single.row,
        single.family,
        1,
    )
    np.testing.assert_array_equal(pixels[1:], dense(shorter, "jax", 13))

    def decimated(tr, summary, backend):
        ids = tr.xp.arange(2)
        cells = CellTable(ids, ids, ids, 0, 16, 0, 0, 2, 1)
        return transform_cells(tr, summary, grid, cells, None, family_backend=backend, max_pairs=5)

    result, info = decimated(tracks, summary, "jax")
    expected, control = decimated(source, oracle, "array")
    np.testing.assert_allclose(asnumpy(result), expected, rtol=3e-13, atol=3e-13)
    for name in ("energy", "outer_energy", "band_energy"):
        np.testing.assert_allclose(asnumpy(info[name]), control[name], rtol=3e-13, atol=3e-13)


def test_family_samples():
    _check(np)


def test_cuda_family_samples():
    xp = pytest.importorskip("cupy")
    if jax.default_backend() != "gpu" or xp.cuda.runtime.is_hip:
        pytest.skip("CUDA JAX required")
    with xp.cuda.Stream(non_blocking=True):
        _check(xp)
        xp.cuda.get_current_stream().synchronize()

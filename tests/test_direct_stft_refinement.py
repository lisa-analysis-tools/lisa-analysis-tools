"""Counted-work reductions in the full-cadence and refinement paths."""

import numpy as np

from lisatools.direct_stft import cubic_tracks, dense_stft, direct_stft
from lisatools.reftemplate.grid import SegmentGrid
from lisatools.direct_stft.margins import KAPPA, _tone_guard, _window_guards, design_crossfade
from lisatools.direct_stft.plan import CellTable
from lisatools.direct_stft.stft import _extent, _fade, _join_full_cells, _sample_indices


def test_full_leaf_union_preserves_weights_and_reduces_actual_samples():
    # Deliberately unordered. Retain the outer tapers, a gap, and separate keys.
    cells = CellTable(
        row=np.array([0, 0, 0, 1, 0, 0]),
        family=[0, 0, 0, 1, 0, 0],
        segment=[0, 0, 0, 0, 1, 0],
        a=[16, 8, 24, 8, 8, 36],
        e=[24, 16, 32, 16, 16, 44],
        h_l=[2, 1, 2, 0, 0, 0],
        h_r=[2, 2, 1, 0, 0, 0],
        D=1,
        j_c=0,
    )
    table = design_crossfade(1e-4)[1]

    def weights(leaves):
        first, count = _extent(leaves)
        times = np.arange(count.sum())
        cell, n = _sample_indices(leaves, first, count, count.cumsum(), times)
        w = np.zeros((2, 2, 48))
        np.add.at(w, (leaves.family[cell], leaves.segment[cell], n), _fade(leaves, cell, n, table))
        return times.size, w

    raw_n, raw = weights(cells)
    merged = _join_full_cells(cells)
    merged_n, result = weights(merged)
    assert merged.size == 4
    assert raw_n - merged_n == 8
    np.testing.assert_array_equal(result, raw)


def test_tone_guard_against_time_domain_tones():
    for window in (np.hanning(128), np.ones(132)):
        D = 4
        w = window[::D]
        M = w.size
        guard = abs(np.rint(np.fft.fftfreq(M) * M)) >= 7 * M // 16
        lookup = _tone_guard(window, D)
        worst = 0.0
        for r in range(lookup.size):
            for shift in (-r, r):
                for sub in range(8):
                    tone = w * np.exp(-2j * np.pi * (shift + sub / 8) * np.arange(M) / M)
                    power = abs(np.fft.fft(tone)) ** 2
                    worst = max(worst, power[guard].sum() / power.sum())
            np.testing.assert_allclose(lookup[r], worst, atol=1e-14)


def test_stride_cannot_hide_a_window_sideband():
    n = np.arange(4096)
    w = (0.5 - 0.5 * np.cos(2 * np.pi * n / n.size)) * (
        1 + 0.1 * np.cos(2 * np.pi * 64 * n / n.size)
    )
    stride = 128
    # The +/-64 sidebands coincide with DC on this 32-point grid.
    assert _tone_guard(w, stride)[0] < 1e-5
    starts, _, power = _window_guards(w.tobytes(), (stride,))
    assert power[starts[0]] > KAPPA * 0.004

    # Two equal-strength carriers activate the family-share schedule. At 1e-3
    # the decimated-window estimate alone selected 32 samples and lost 12% of
    # the full spectrum despite zero retries.
    knots = np.tile(np.linspace(-w.size, 2 * w.size, 25), (2, 1))
    phase = 2 * np.pi * np.array([400, 700])[:, None] * knots / w.size
    tracks = cubic_tracks(
        knots, np.ones((2, 1, 25), complex), phase, np.array([0, 0]), np.array([0, 1])
    )
    grid = SegmentGrid(0., 1., np.array([0]), w.size, w, 0, w.size // 2 + 1)
    reference = dense_stft(tracks, grid)
    got = direct_stft(tracks, grid, 1e-3, max_depth=0)
    assert np.linalg.norm(got - reference) <= 1e-3 * np.linalg.norm(reference)

"""Counted-work reductions in the full-cadence and refinement paths."""

import numpy as np

from lisatools.direct_stft.margins import _tone_guard, design_crossfade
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

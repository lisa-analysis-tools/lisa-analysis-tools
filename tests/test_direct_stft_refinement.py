"""Counted-work reductions in the full-cadence and refinement paths."""

import numpy as np

from lisatools.direct_stft import cubic_tracks, dense_stft, direct_stft
from lisatools.reftemplate.grid import SegmentGrid
from lisatools.direct_stft.margins import _window_guards, design_crossfade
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
        _, _, lookup, errors = _window_guards(window.tobytes(), (D,))
        bins = np.arange(-(M // 2), M - M // 2)
        worst_error = 0.0
        worst = 0.0
        for r in range(lookup.size):
            for shift in (-r, r):
                for sub in range(8):
                    tone = w * np.exp(-2j * np.pi * (shift + sub / 8) * np.arange(M) / M)
                    power = abs(np.fft.fft(tone)) ** 2
                    worst = max(worst, power[guard].sum() / power.sum())
                    full_tone = window * np.exp(
                        -2j * np.pi * (shift + sub / 8) * np.arange(window.size) / window.size
                    )
                    reference = np.fft.fft(full_tone)
                    got = np.zeros_like(reference)
                    got[bins] = D * np.fft.fft(tone)[bins % M]
                    worst_error = max(
                        worst_error,
                        np.linalg.norm(got - reference) ** 2 / np.linalg.norm(reference) ** 2,
                    )
            np.testing.assert_allclose(lookup[r], worst, atol=1e-14)
            np.testing.assert_allclose(errors[r], worst_error, atol=1e-14)


def test_stride_cannot_hide_a_window_sideband():
    n = np.arange(4096)
    w = (0.5 - 0.5 * np.cos(2 * np.pi * n / n.size)) * (
        1 + 0.1 * np.cos(2 * np.pi * 64 * n / n.size)
    )
    stride = 128
    # The +/-64 sidebands coincide with DC on this 32-point grid.
    starts, _, guard, error = _window_guards(w.tobytes(), (stride,))
    assert guard[starts[0]] < 1e-5
    assert error[starts[0]] > 0.004

    # Two equal-strength carriers activate the family-share schedule. At 1e-3
    # the decimated-window estimate alone selected 32 samples and lost 12% of
    # the full spectrum despite zero retries.
    knots = np.tile(np.linspace(-w.size, 2 * w.size, 25), (2, 1))
    phase = 2 * np.pi * np.array([400, 700])[:, None] * knots / w.size
    tracks = cubic_tracks(
        knots, np.ones((2, 1, 25), complex), phase, np.array([0, 0]), np.array([0, 1])
    )
    grid = SegmentGrid(0.0, 1.0, np.array([0]), w.size, w, 0, w.size // 2 + 1)
    reference = dense_stft(tracks, grid)
    got = direct_stft(tracks, grid, 1e-3, max_depth=0)
    assert np.linalg.norm(got - reference) <= 1e-3 * np.linalg.norm(reference)


def test_overlapping_families_that_nearly_cancel_meet_tolerance():
    N = 4096
    n = np.arange(N)
    w = 0.5 - 0.5 * np.cos(2 * np.pi * n / N)
    grid = SegmentGrid(0.0, 1.0, np.array([0]), N, w, 0, N // 2 + 1)
    knots = np.tile(np.linspace(-N, 2 * N, 25), (3, 1))
    phi = -2 * np.pi * 211.25 * knots / N
    c = np.broadcast_to(np.array([2.0, -1.0, -0.99])[:, None, None], (3, 1, 25)).astype(complex)
    tracks = cubic_tracks(knots, c, phi, np.zeros(3, int), np.array([0, 0, 1]))
    ref = np.fft.rfft(0.01 * w * np.cos(2 * np.pi * 211.25 * n / N))
    for tol in (1e-3, 1e-4):
        got = direct_stft(tracks, grid, tol, max_depth=0)[0, 0, 0]
        assert np.linalg.norm(got - ref) <= tol * np.linalg.norm(ref)


def test_coherently_aliasing_window_sidebands():
    N = 4096
    n = np.arange(N)
    tol = 1e-4
    teeth = sum(np.cos(2 * np.pi * 64 * k * n / N) for k in range(1, 9))
    w = (0.5 - 0.5 * np.cos(2 * np.pi * n / N)) * (1 + 0.35 * tol * teeth)
    grid = SegmentGrid(0.0, 1.0, np.array([0]), N, w, 0, N // 2 + 1)
    for tones in ([301.25], [301.25, 551.25]):
        bins = np.array(tones)[:, None]
        knots = np.tile(np.linspace(-N, 2 * N, 25), (len(tones), 1))
        tracks = cubic_tracks(
            knots,
            np.ones((len(tones), 1, 25), complex),
            -2 * np.pi * bins * knots / N,
            np.zeros(len(tones), int),
            np.arange(len(tones)),
        )
        ref = np.fft.rfft(w * np.cos(2 * np.pi * bins * n / N).sum(axis=0))
        got = direct_stft(tracks, grid, tol, max_depth=0)[0, 0, 0]
        assert np.linalg.norm(got - ref) <= tol * np.linalg.norm(ref)


def test_mixed_cadences_use_completed_segment_energy_and_count_all_work():
    N = 4096
    n = np.arange(N)
    grid = SegmentGrid(
        0.0, 1.0, np.array([0]), N, 0.5 - 0.5 * np.cos(2 * np.pi * n / N), 0, N // 2 + 1
    )
    knots = np.array([np.linspace(0, 2 * N, 25), np.linspace(-N, 2 * N, 25)])
    tones = np.array([211.25, 211.251])[:, None]
    env = np.broadcast_to(np.array([1.0, -0.99])[:, None, None], (2, 1, 25)).astype(complex)
    tracks = cubic_tracks(knots, env, -2 * np.pi * tones * knots / N, [0, 0], [0, 1])
    reference = dense_stft(tracks, grid)
    stats = {}
    got = direct_stft(tracks, grid, 1e-4, max_depth=0, stats=stats)
    np.testing.assert_array_equal(got.view(np.uint64), reference.view(np.uint64))
    assert stats["coherent_rechecks"] == stats["repeated_full_buffers"] == 1
    assert stats["full_buffers"] == 1 and stats["rfft_points"] == 2 * N
    assert stats["evaluations_full"] == 3 * N
    assert stats["evaluations"] == 3 * N + 64


def test_single_family_at_rounding_boundary_keeps_identical_bits_in_mixed_batch():
    N = 4096
    n = np.arange(N)
    from scipy.signal.windows import hann

    grid = SegmentGrid(0.0, 1.0, np.array([0]), N, hann(N, sym=False), 0, N // 2 + 1)

    def signal(rows, families):
        knots = np.tile(np.linspace(-N, 2 * N, 25), (len(rows), 1))
        phase = -2 * np.pi * 211.171875 * knots / N
        return cubic_tracks(knots, np.ones((len(rows), 1, 25), complex), phase, rows, families)

    alone = signal([0], [0])
    forward = signal([0, 1, 1], [0, 0, 1])
    reverse = signal([0, 0, 1], [0, 1, 0])
    tol = 0.00034962655758977813
    ref = direct_stft(alone, grid, tol, max_depth=0, max_pairs=None)[0].view(np.uint64)
    for limit in (None, 64):
        for tracks, row in [(forward, 0), (reverse, 1)]:
            got = direct_stft(tracks, grid, tol, max_depth=0, max_pairs=limit)[row]
            np.testing.assert_array_equal(got.view(np.uint64), ref)

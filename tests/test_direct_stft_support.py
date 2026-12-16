"""Independent detector-sample support controls for the sparse and dense STFTs."""

import numpy as np
import pytest
from scipy.signal.windows import hann

from lisatools.direct_stft import CubicTracks, direct_stft
from lisatools.direct_stft.plan import plan_cells
from lisatools.direct_stft.tracks import knot_summary
from lisatools.reftemplate.grid import SegmentGrid


def supported_tones(rows):
    n = 2048
    grid = SegmentGrid(97729089.327664, 5.0, np.arange(5) * n, n, hann(n, sym=False), 0, n // 2 + 1)
    bounds = np.array([[n + 32, 3 * n + 802], [17.25, 2 * n - 45.25], [2 * n, n]])
    support = grid.t0 + grid.dt * bounds[rows]
    row = np.repeat(np.arange(len(rows)), 2)
    offsets = np.arange(-3 * n, 8 * n, 97) * grid.dt
    knots = np.tile(grid.t0 + offsets, (len(row), 1))
    # Two opposite-m members. Both contribute to the real waveform at each retained sample.
    slope = np.tile([1.0, -1.0], len(rows))[:, None] * 2 * np.pi * 71.375 / grid.duration
    phase = slope * offsets
    zero = np.zeros_like(phase)
    envelope = np.ones_like(phase[:, None], dtype=complex)
    blank = np.zeros_like(envelope)
    tracks = CubicTracks(
        knots,
        (envelope, blank, blank, blank),
        (phase, np.broadcast_to(slope, phase.shape), zero, zero),
        row,
        np.zeros_like(row),
        len(rows),
        sample_support=support[row],
    )

    index = grid.start[:, None] + np.arange(n)
    query = grid.t0 + grid.dt * index
    keep = (query >= support[:, 0, None, None]) & (query <= support[:, 1, None, None])
    signal = np.where(keep, 2 * np.cos(2 * np.pi * 71.375 * index / n), 0.0)
    return tracks, grid, grid.transform(signal[:, None])


@pytest.mark.parametrize("backend", ["array", "native", "jax"])
@pytest.mark.parametrize("tol", [0.0, 1.0e-4])
def test_supported_templates_and_row_order(backend, tol):
    if backend == "jax":
        pytest.importorskip("jax")
    tracks, grid, want = supported_tones([0, 1, 2])
    stats = {}
    got = direct_stft(tracks, grid, tol, family_backend=backend, max_pairs=1024, stats=stats)
    error = np.linalg.norm(got - want, axis=(1, 3))
    norm = np.linalg.norm(want, axis=(1, 3))
    assert np.all(error[norm > 0] <= max(tol, 3.0e-12) * norm[norm > 0])
    assert np.all(error[norm == 0] == 0)
    if tol:
        assert stats["fft_points"]
    reversed_tracks, _, _ = supported_tones([2, 1, 0])
    reversed_out = direct_stft(reversed_tracks, grid, tol, family_backend=backend, max_pairs=1024)
    np.testing.assert_array_equal(reversed_out.view(np.uint64), got[::-1].view(np.uint64))


def test_support_edges_are_full_cadence_and_empty_pairs_are_excluded():
    tracks, grid, _ = supported_tones([0, 1, 2])
    summary = knot_summary(tracks, max_span=grid.duration)
    cells = plan_cells(summary, grid, 1.0e-4, max_depth="full")
    assert set(cells.row) == {0, 1}
    t0 = grid.t0 + grid.start[cells.segment] * grid.dt
    left = t0 + (cells.a - cells.h_l) * grid.dt
    right = t0 + (cells.e + cells.h_r - 1) * grid.dt
    support = summary.sample_support[cells.family]
    crosses = ((left[:, None] <= support) & (support <= right[:, None])).any(axis=1)
    assert np.any(crosses) and np.all(cells.D[crosses] == 1)


def test_one_supported_endpoint_on_fractional_cadence():
    grid = SegmentGrid(1.3, 0.1, np.array([32]), 32, np.ones(32), 0, 17)
    t = grid.t0 + 63 * grid.dt
    assert (grid.t0 + 32 * grid.dt) + 31 * grid.dt < t
    knots = np.array([np.arange(-5.0, 25.0)])
    zero = np.zeros_like(knots)
    blank = zero[:, None].astype(complex)
    tracks = CubicTracks(
        knots,
        (blank + 1, blank, blank, blank),
        (zero,) * 4,
        np.array([0]),
        np.array([0]),
        1,
        sample_support=np.array([[t, t]]),
    )
    signal = np.zeros((1, 1, 1, 32))
    signal[..., -1] = 1.0
    for tol in (0.0, 1.0e-4):
        np.testing.assert_array_equal(direct_stft(tracks, grid, tol), grid.transform(signal))


def test_output_bounds_intersect_each_input_spline_domain():
    grid = SegmentGrid(0.0, 1.0, np.array([0, 32]), 32, np.ones(32), 0, 17)
    knots = np.tile([5.0, 18.0, 27.0, 51.0], (3, 1))
    row = np.arange(3)
    zero = np.zeros_like(knots)
    blank = zero[:, None].astype(complex)
    tracks = CubicTracks(
        knots,
        (blank + 1, blank, blank, blank),
        (zero,) * 4,
        row,
        row,
        3,
        sample_support=np.array([[-10.0, 19.0], [6.5, 80.0], [65.0, 90.0]]),
    )
    time = np.arange(64)
    expected = grid.transform(
        np.stack(
            [
                (time >= 5) & (time <= 19),
                (time >= 7) & (time <= 51),
                np.zeros(time.shape, bool),
            ]
        ).reshape(3, 1, 2, 32)
    )
    for tol in (0.0, 1.0e-4):
        np.testing.assert_array_equal(direct_stft(tracks, grid, tol), expected)

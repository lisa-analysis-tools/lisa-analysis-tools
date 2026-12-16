"""``direct_stft`` and ``plan_cells`` of ``lisatools.direct_stft`` (NumPy only).

The cells of a live (row, family, segment) are the leaves of a dyadic tree over its span (full
depth) or the span itself (depth 0), checked a posteriori and redone with a wider
band or at full cadence where they fail. Checked against ``dense_stft`` on the synthetic tracks and
the three grids of ``tests/_direct_stft_synthetic.py``: the error of every segment within ``tol``
(at both depths; at full depth also a smooth onset, a narrow band that cuts the tracks, tones at
f = 0 and at Nyquist, and the tolerance floor); merger and hard-edge segments at full cadence at
depth 0, the cells that hold them at full depth; the cost of inspiral-only segments and of the
merger segment of the long grid; ``tol = 0``; a track outside the band; a prime ``nperseg``; batch
independence (bitwise) of the template and of the plan at both depths; the invariants of a plan;
the energy a cell puts on the kept bins; the counters, exactly on a small case at depth 0.
"""

from __future__ import annotations

import inspect
import itertools
import unittest
import warnings
from dataclasses import replace

import numpy as np
from scipy.signal.windows import hann
from scipy.special import expit

from lisatools.direct_stft import (
    CellTable,
    CubicTracks,
    cubic_tracks,
    dense_stft,
    direct_stft,
    knot_summary,
    plan_cells,
    transform_cells,
)
from lisatools.direct_stft.margins import decimation_ladder, plan_constants
from lisatools.direct_stft.plan import FULL
from lisatools.direct_stft.stft import TOL_FLOOR
from lisatools.reftemplate.grid import SegmentGrid

try:
    from tests._direct_stft_synthetic import DAY, DT, T0, grids, merger_tracks
except ImportError:  # direct invocation from inside tests/
    from _direct_stft_synthetic import DAY, DT, T0, grids, merger_tracks

#: Three rows of different duration: the longest in the middle, the others left-padded.
T_MERGE, T_START = (5.3 * DAY, 6.1 * DAY, 4.2 * DAY), (1.5 * DAY, 0.4 * DAY, 3.1 * DAY)
TOLS = (1e-3, 1e-4, 1e-5)
#: Depth 0 (one cell per span) and the full depth.
DEPTHS = (0, FULL)
#: A segment's error is relative to its own dense norm; segments whose dense norm is below this
#: fraction of their row's largest are skipped (pure rounding: nothing there but the last ringing
#: of the spline, well below any tolerance).
FLOOR = 1e-13
GRIDS = grids()


def _fixtures():
    """The node values of the accuracy tests, by name. Every start is a hard edge under the
    planner's rule: a jump next to the zero anchor, or for "onset and null" a raised-cosine ramp
    whose first non-zero knot already holds 7e-2 of the largest envelope (the knots are 0.1 d
    apart). :func:`_logistic_onset` makes a start that is not."""
    return {
        "default": merger_tracks(),
        "hard start, 3 rows": merger_tracks(T_MERGE, T_START),
        "heavily padded": merger_tracks(T_MERGE, T_START, pad_fraction=0.9),
        "onset and null": merger_tracks(T_MERGE, T_START, onset=0.2 * DAY, null=3 * DAY),
    }


def _fit(nodes):
    return cubic_tracks(nodes.knots, nodes.envelope, nodes.phase, nodes.row, nodes.family)


def segment_errors(got, want):
    """(R, NT) relative L2 difference of each (row, segment) over channels and bins, against the
    segment's own dense norm; 0 for a segment skipped by ``FLOOR``, the absolute difference for
    one without signal (it must be 0)."""
    err = np.sqrt(np.sum(np.abs(got - want) ** 2, axis=(1, 3)))
    norm = np.sqrt(np.sum(np.abs(want) ** 2, axis=(1, 3)))
    measured = norm >= FLOOR * norm.max(axis=1, keepdims=True)
    relative = err / np.where(norm > 0, norm, 1.0)
    return np.where(norm == 0, err, np.where(measured, relative, 0.0))


def _select(tracks, rows):
    """The components of ``rows`` as rows ``0, 1, ...`` in that order (coefficients copied)."""
    keep = np.concatenate([np.flatnonzero(tracks.row == r) for r in rows])
    return CubicTracks(
        knots=tracks.knots[keep],
        envelope=tuple(a[keep] for a in tracks.envelope),
        phase=tuple(a[keep] for a in tracks.phase),
        row=np.array([list(rows).index(r) for r in tracks.row[keep]]),
        family=tracks.family[keep],
        num_rows=len(rows),
    )


def _shifted(tracks, shift):
    """The same tracks ``shift`` [s] later (knots moved, coefficients as they are)."""
    return replace(tracks, knots=tracks.knots + shift)


def dense_by_rows(tracks, grid):
    """``dense_stft`` built one row at a time (the memory of one row): the same bits as the whole
    batch at once (``test_direct_stft_executor`` checks that rows do not interact)."""
    rows = [dense_stft(_select(tracks, [r]), grid) for r in range(tracks.num_rows)]
    return np.concatenate(rows)


def _segments_holding(grid, t):
    """The segments whose samples span the time ``t`` [s after T0]."""
    first = grid.start * grid.dt
    return np.flatnonzero((first <= t) & (t < first + grid.duration))


def _sub_grid(grid, segments=None, band=None):
    """The grid restricted to some segments, or with another band ``(bin_lo, num_freqs)``."""
    start = grid.start if segments is None else grid.start[segments]
    bin_lo, num = (grid.bin_lo, grid.num_freqs) if band is None else band
    return SegmentGrid(grid.t0, grid.dt, start, grid.nperseg, grid.window, bin_lo, num)


def _logistic_onset(nodes, width, start_value):
    """The tracks times a logistic ramp of ``width`` [s] that is ``start_value`` at the first
    real knot: a smooth onset, not a hard edge."""
    x, real = nodes.knots, nodes.real
    ramp = np.where(real, expit((x - x[real].min()) / width + np.log(start_value)), 0.0)
    return replace(nodes, envelope=nodes.envelope * ramp[:, None, :])


def _tone(f, envelope=None, span=(-1.0, 9.0), shift=0.0):
    """One component ``c exp(2 pi i f (t - T0))`` on 401 knots over ``span`` [d after T0 + shift
    s]: ``c`` slowly modulated in size and turning by 0.3 rad a day on three channels, or the
    given ``(3,)`` constant."""
    x = T0 + shift + np.linspace(*span, 401) * DAY
    rel = (x - T0) / DAY
    if envelope is None:
        c = np.outer([1.0, 0.7, -1.2], 1 + 0.2 * np.sin(rel)) * np.exp(0.3j * rel)
    else:
        c = np.outer(envelope, np.ones(x.size))
    return x, c, -2 * np.pi * f * (x - T0)


class AccuracyTest(unittest.TestCase):
    """Every segment of every row within ``tol`` of the dense template."""

    def test_segments_within_tol(self):
        """At depth 0 and at full depth."""
        for name, nodes in _fixtures().items():
            tracks = _fit(nodes)
            for key, grid in GRIDS.items():
                dense = dense_by_rows(tracks, grid)
                for tol in TOLS:
                    for depth in DEPTHS:
                        with self.subTest(fixture=name, grid=key, tol=tol, depth=depth):
                            got = direct_stft(tracks, grid, tol, max_depth=depth)
                            self.assertLessEqual(segment_errors(got, dense).max(), tol)

    def test_tol_zero_is_dense(self):
        """Exactly the dense template, row by row (the memory of one row; the dense path's rows
        do not interact, ``test_direct_stft_executor``)."""
        tracks = _fit(merger_tracks(T_MERGE, T_START))
        for key, grid in GRIDS.items():
            for r in range(tracks.num_rows):
                with self.subTest(grid=key, row=r):
                    row = _select(tracks, [r])
                    want = dense_stft(row, grid)
                    np.testing.assert_array_equal(direct_stft(row, grid, 0.0), want)

    def test_track_outside_the_band_gives_zeros(self):
        """A tone at 0.08 Hz (band up to 0.05 Hz) over the whole grid: the dense template holds
        its leakage, the direct one drops every cell."""
        knots = T0 + np.linspace(-1.0, 9.0, 101) * DAY
        rel = (knots - T0) / DAY
        envelope = np.outer([1.0, 0.7, -1.2], 1 + 0.2 * np.sin(rel)) * np.exp(0.3j * rel)
        tracks = cubic_tracks(
            knots[None], envelope[None], -2 * np.pi * 0.08 * (knots - T0)[None], [0], [0]
        )
        for key, grid in GRIDS.items():
            with self.subTest(grid=key):
                self.assertGreater(np.abs(dense_stft(tracks, grid)).max(), 0.0)
                got = direct_stft(tracks, grid, 1e-4, max_depth=FULL)
                np.testing.assert_array_equal(got, 0.0)
                for depth in DEPTHS:
                    cells = plan_cells(knot_summary(tracks), grid, 1e-4, max_depth=depth)
                    self.assertEqual(cells.size, 0)

    def test_prime_nperseg_is_dense_with_a_warning(self):
        tracks = _fit(merger_tracks())
        grid = grids(n_data=8 * 17291, nperseg=17291)["tukey"]  # 17291 is prime
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            stats = {}
            got = direct_stft(tracks, grid, 1e-4, max_depth=FULL, stats=stats)
        self.assertTrue(any("full cadence" in str(w.message) for w in caught))
        dense = dense_stft(tracks, grid)
        self.assertLess(np.abs(got - dense).max(), 1e-12 * np.abs(dense).max())
        self.assertEqual((stats["fft_points"], stats["check_rounds"]), ({}, 0))

    def test_tolerance_floor(self):
        """``TOL_FLOOR = 1e-6`` is met; below it the template is the dense one, exactly (row by
        row, as in :meth:`test_tol_zero_is_dense`)."""
        tracks = _fit(merger_tracks(T_MERGE, T_START))
        for key, grid in GRIDS.items():
            with self.subTest(grid=key):
                dense = dense_by_rows(tracks, grid)
                got = direct_stft(tracks, grid, 1e-6, max_depth=FULL)
                self.assertLessEqual(segment_errors(got, dense).max(), 1e-6)
                for r in range(tracks.num_rows):
                    below = direct_stft(_select(tracks, [r]), grid, 3e-7)
                    np.testing.assert_array_equal(below[0], dense[r])

    def test_smooth_onset(self):
        """A padded row whose envelope rises as a logistic ramp (1e-9 at the first knot, 0.04 d
        wide): not a hard edge, so the segments holding its start are decimated in the depth-0
        plan, and within ``tol`` after the check (it once took the check below the prototype's
        constant)."""
        nodes = _logistic_onset(merger_tracks(pad_fraction=0.5), 0.04 * DAY, 1e-9)
        tracks = _fit(nodes)
        summary = knot_summary(tracks)
        start = nodes.knots[nodes.real].min() - T0
        for key in ("hann_hop4", "tukey"):
            grid = GRIDS[key]
            dense = dense_stft(tracks, grid)
            for tol in (1e-4, 1e-5):
                with self.subTest(grid=key, tol=tol):
                    cells = plan_cells(summary, grid, tol, max_depth=0)
                    onset = np.isin(cells.segment, _segments_holding(grid, start))
                    self.assertEqual(onset.sum(), 2 * _segments_holding(grid, start).size)
                    self.assertTrue(np.all(cells.D[onset] > 1))
                    got = direct_stft(tracks, grid, tol, max_depth=FULL)
                    self.assertLessEqual(segment_errors(got, dense).max(), tol)

    def test_smooth_onsets_shifted(self):
        """Two shifted smooth onsets on Hann hop 4 that ``KAPPA = 0.03`` left above ``tol`` (a
        review's 1.05 and 1.51 tol, on segments holding about 1e-7 of the row's norm, whose cells
        were redone at D = 8 and then passed): (ramp width [d], padding, shift [s], tol)."""
        grid = GRIDS["hann_hop4"]
        for width, pad, shift, tol in ((0.04, 0.0, 68503.0, 1e-4), (0.06, 0.5, 53864.0, 1e-5)):
            with self.subTest(width=width, pad=pad):
                nodes = _logistic_onset(merger_tracks(pad_fraction=pad), width * DAY, 1e-9)
                tracks = _shifted(_fit(nodes), shift)
                got = direct_stft(tracks, grid, tol, max_depth=FULL)
                self.assertLessEqual(segment_errors(got, dense_by_rows(tracks, grid)).max(), tol)

    def test_narrow_band(self):
        """A band of 7e-4 to 1.5e-3 Hz cuts the tracks of the last days before the merger. On
        segments where no cell was dropped, the error over the kept bins is within ``tol`` of the
        dense norm over the kept bins; on every segment, within ``tol`` of the dense norm at all
        frequencies (a dropped cell leaves its leakage tail out, by design)."""
        tracks = _fit(merger_tracks(T_MERGE, T_START))
        narrow = grids(f_min=7e-4, f_max=1.5e-3)["tukey"]
        whole = _sub_grid(narrow, band=(0, narrow.nperseg // 2 + 1))
        dense, full = dense_stft(tracks, narrow), dense_stft(tracks, whole)
        kept_norm = np.sqrt(np.sum(np.abs(dense) ** 2, axis=(1, 3)))
        full_norm = np.sqrt(np.sum(np.abs(full) ** 2, axis=(1, 3)))
        self.assertTrue(np.any((kept_norm > 0.05 * full_norm) & (kept_norm < 0.5 * full_norm)))
        for tol in TOLS:
            with self.subTest(tol=tol):
                stats = {}
                got = direct_stft(tracks, narrow, tol, max_depth=FULL, stats=stats)
                err = np.sqrt(np.sum(np.abs(got - dense) ** 2, axis=(1, 3)))
                clean = np.ones(err.shape, bool)
                clean[stats["dropped_pairs"]] = False
                self.assertTrue(np.all(err[clean] <= tol * kept_norm[clean]))
                self.assertTrue(np.all(err <= tol * full_norm))

    def test_tones_at_nyquist_and_near_zero(self):
        """Turning envelopes at f = 0 and at Nyquist, on the whole rfft range: there a cell's
        bins hold both ``j`` and ``-j``, and ``Re z`` may cancel what ``|Z|^2`` counts."""
        grid = GRIDS["tukey"]
        whole = _sub_grid(grid, band=(0, grid.nperseg // 2 + 1))
        for f in (0.0, 1e-6, 0.5 / DT, 0.5 / DT - 1e-6):
            tracks = cubic_tracks(*(a[None] for a in _tone(f)), [0], [0])
            dense = dense_stft(tracks, whole)
            for tol in (1e-4, 1e-5):
                with self.subTest(f=f, tol=tol):
                    stats = {}
                    got = direct_stft(tracks, whole, tol, max_depth=FULL, stats=stats)
                    self.assertTrue(stats["fft_points"])  # decimated, not all at full cadence
                    self.assertLessEqual(segment_errors(got, dense).max(), tol)

    def test_band_energy_is_what_lands_on_the_kept_bins(self):
        """For one decimated cell, ``band_energy`` is 4 times the energy it adds to the template
        (its values are halves of the folded spectrum), and equals ``energy`` for a cell inside
        the band; checked inside, across f = 0, across Nyquist and across a band edge."""
        grid = GRIDS["tukey"]
        N = grid.nperseg
        whole = _sub_grid(grid, band=(0, N // 2 + 1))
        cases = (  # (f [bins], band, j_c, D)
            (300, (5, 4000), 300, 320),
            (2, (0, N // 2 + 1), 0, 320),
            (N // 2 - 1, (0, N // 2 + 1), N // 2, 320),
            (300, (310, 400), 300, 64),
        )
        for f, band, j_c, D in cases:
            with self.subTest(f=f, band=band):
                tracks = cubic_tracks(*(a[None] for a in _tone(f / grid.duration)), [0], [0])
                cells = CellTable(np.array([0]), 0, 2, 0, N, 0, 0, D, j_c)
                on = _sub_grid(whole, band=band)
                out, info = transform_cells(tracks, knot_summary(tracks), on, cells, None)
                band_energy, close = info["band_energy"][0], 1e-12 * info["band_energy"][0]
                self.assertAlmostEqual(band_energy, 4 * np.sum(np.abs(out) ** 2), delta=close)
                if f == 300 and band[0] < 300:  # wholly inside the band
                    self.assertAlmostEqual(band_energy, info["energy"][0], delta=close)


def _events(name, nodes):
    """Per row of a fixture, the times [s after T0] that must be at full cadence: the merger,
    and the start when it is a hard edge."""
    single = nodes.num_rows == 1  # the default fixture: merger_tracks()'s own times
    starts = (0.4 * DAY,) if single else T_START
    merges = (5.3 * DAY,) if single else T_MERGE
    hard = name != "onset and null"
    return [[merges[row]] + ([starts[row]] if hard else []) for row in range(nodes.num_rows)]


class DefaultToleranceTest(unittest.TestCase):
    def test_default_tol_is_1e_5(self):
        """The default tolerance is 1e-5 (since 2026-12-16; 1e-4 before): a call without ``tol``
        is the explicit 1e-5 call bit for bit, every segment within 1e-5 of the dense template."""
        self.assertEqual(inspect.signature(direct_stft).parameters["tol"].default, 1e-5)
        tracks, grid = _fit(merger_tracks()), GRIDS["tukey"]
        got = direct_stft(tracks, grid)
        np.testing.assert_array_equal(got, direct_stft(tracks, grid, 1e-5))
        self.assertLessEqual(segment_errors(got, dense_by_rows(tracks, grid)).max(), 1e-5)


class CostTest(unittest.TestCase):
    """Where the plan decimates and where it does not, and what it costs."""

    def test_merger_and_hard_start_segments_at_full_cadence(self):
        """In the depth-0 plan: a segment that holds a hard start is at full cadence (its edge
        zone), and so is one that holds the merger (only D <= 2 would hold its band)."""
        for name, nodes in _fixtures().items():
            summary = knot_summary(_fit(nodes))
            for key, grid in GRIDS.items():
                cells = plan_cells(summary, grid, 1e-4, max_depth=0)
                for row, events in enumerate(_events(name, nodes)):
                    for segment in np.concatenate([_segments_holding(grid, t) for t in events]):
                        with self.subTest(fixture=name, grid=key, row=row, segment=segment):
                            mine = (cells.row == row) & (cells.segment == segment)
                            self.assertEqual(mine.sum(), 2)  # both families
                            np.testing.assert_array_equal(cells.D[mine], 1)

    def test_merger_and_hard_start_cells_at_full_cadence(self):
        """In the full-depth plan: the cell of each family that holds the merger, or a hard
        start, is at full cadence (the other cells of those segments need not be: the cost of
        the long grid's merger segment below)."""
        for name, nodes in _fixtures().items():
            summary = knot_summary(_fit(nodes))
            for key, grid in GRIDS.items():
                cells = plan_cells(summary, grid, 1e-4, max_depth=FULL)
                first = grid.t0 + grid.start[cells.segment] * grid.dt
                for row, events in enumerate(_events(name, nodes)):
                    for t in events:
                        n = (T0 + t - first) / grid.dt  # the event's sample in each segment
                        holds = (cells.row == row) & (cells.a <= n) & (n < cells.e)
                        with self.subTest(fixture=name, grid=key, row=row, day=t / DAY):
                            self.assertEqual(holds.sum(), 2 * _segments_holding(grid, t).size)
                            np.testing.assert_array_equal(cells.D[holds], 1)

    def test_long_segment_merger_is_cheap(self):
        """On the long-segment grid (4 days) the segment that holds the merger takes less than
        15 % of its dense evaluations at full depth (all of it at depth 0: only D <= 2 holds the
        band of the whole span); measured 3.2 %, 5.4 %, 7.3 % at 1e-3, 1e-4, 1e-5."""
        tracks = _fit(merger_tracks())  # start at 0.4 d, merger at 5.3 d
        grid = GRIDS["tukey_long"]
        sub = _sub_grid(grid, _segments_holding(grid, 5.3 * DAY))
        for tol in TOLS:
            with self.subTest(tol=tol):
                direct, dense = {}, {}
                got = direct_stft(tracks, sub, tol, max_depth=FULL, stats=direct)
                want = dense_stft(tracks, sub, stats=dense)
                self.assertLessEqual(segment_errors(got, want).max(), tol)
                self.assertLess(direct["evaluations"], 0.15 * dense["evaluations"])

    def test_inspiral_segments_are_cheap(self):
        """Segments that hold neither the start nor the last 6 hours before the merger, whatever
        the check redoes, at full depth: under 5 % of the dense evaluations at 1e-3, 6 % at 1e-4,
        13 % at 1e-5. The plan's margin holds the window's leakage at ``tol`` while ``KAPPA =
        0.02`` asks the outer eighth for far less, so on the Tukey grid the check redoes most of
        these cells once, at the next length at least twice as long: measured 2.1 %, 5.0 % (1.6 %
        as planned), 9.0 % (12.1 % at depth 0, where 6 of the 8 cells are redone from FFTs of 540
        and 864 points; the partition cuts some of these segments at 1e-5). Matching the margin to
        ``KAPPA`` (Task 5, Part A) planned fewer redone cells but cost more evaluations: not
        kept."""
        tracks = _fit(merger_tracks())  # start at 0.4 d, merger at 5.3 d
        for key in ("tukey", "hann_hop4"):
            grid = GRIDS[key]
            first = grid.start * grid.dt
            inspiral = np.flatnonzero((first > 0.5 * DAY) & (first + grid.duration < 5.05 * DAY))
            sub = _sub_grid(grid, inspiral)
            self.assertGreaterEqual(inspiral.size, 3)
            for tol, bound in ((1e-3, 0.05), (1e-4, 0.06), (1e-5, 0.13)):
                with self.subTest(grid=key, tol=tol):
                    direct, dense = {}, {}
                    got = direct_stft(tracks, sub, tol, max_depth=FULL, stats=direct)
                    want = dense_stft(tracks, sub, stats=dense)
                    self.assertLessEqual(segment_errors(got, want).max(), tol)
                    self.assertLess(direct["evaluations"], bound * dense["evaluations"])
                    self.assertEqual(direct["full_buffers"], 0)

    def test_counters_exact(self):
        """A small case counted by hand, at depth 0. Three contiguous Hann segments of N = 17280
        samples;
        row 0 a tone on bin 300 over all three, row 1 the same tone starting with a jump half-way
        between samples 5000 and 5001 of segment 1. On-bin through a periodic Hann window, a tone
        has three non-zero bins, so no decimated cell fails the check.

        Plan: the band is bin 300 +- 17 (Hann's margin at 1e-4), one more bin each side from
        rounding: 37 bins, the ladder's M = 54, D = 320; row 1's segment 1 is a hard start, at full
        cadence from sample 5000 (the span's first sample, minus one). So: 5 cells; 4 decimated of
        54 samples x 1 member; 17280 - 5000 = 12280 at full cadence, in 1 buffer of 3 x 17280 real
        points; 4 x 3 x 54 complex FFT points; one round, one FFT length."""
        N = 17280
        f = 300 / (N * DT)
        grid = SegmentGrid(T0, DT, np.arange(3) * N, N, hann(N, sym=False), 10, 2000)
        gains = [1.0, 0.7, -1.2]
        rows = [_tone(f, gains, (-1.0, 4.0)), _tone(f, gains, (0.0, 3.0), (N + 5000.5) * DT)]
        knots, envelope, phase = (np.stack(a) for a in zip(*rows))
        tracks = cubic_tracks(knots, envelope, phase, [0, 1], [0, 0])
        cells = plan_cells(knot_summary(tracks), grid, 1e-4, max_depth=0)
        np.testing.assert_array_equal(cells.D, [320, 320, 320, 1, 320])
        np.testing.assert_array_equal(cells.a, [0, 0, 0, 5000, 0])
        stats = {}
        direct_stft(tracks, grid, 1e-4, max_depth=0, stats=stats)
        expect = dict(
            cells=5,
            redone=0,
            check_rounds=1,
            evaluations=4 * 54 + 12280,
            evaluations_full=12280,
            fft_points={54: 4 * 3 * 54},
            full_buffers=1,
            rfft_points=3 * N,
            host_steps=dict(fft_lengths=1, check_rounds=1, tree_levels=1, chunks=2),
        )
        self.assertEqual({key: stats[key] for key in expect}, expect)
        self.assertEqual([a.size for a in stats["dropped_pairs"]], [0, 0])

    def test_stats_keys_at_every_tol(self):
        """``stats`` has the same keys whatever the path (dense below ``TOL_FLOOR``), its
        ``seconds`` and ``host_steps`` too; ``decimated`` and ``full_cadence`` are the sums of
        their two parts; the dense path visits no tree level, the full-depth plan those it
        reports."""
        tracks = _fit(merger_tracks())
        info = {}
        plan_cells(knot_summary(tracks), GRIDS["tukey"], 1e-4, max_depth=FULL, info=info)
        self.assertGreater(info["tree_levels"], 1)
        keys = []
        for tol in (0.0, 3e-7, 1e-4):
            stats = {}
            direct_stft(tracks, GRIDS["tukey"], tol, max_depth=FULL, stats=stats)
            keys.append((set(stats), set(stats["seconds"]), set(stats["host_steps"])))
            seconds = stats["seconds"]
            for stage, parts in (("decimated", "evaluate fft"), ("full_cadence", "evaluate rfft")):
                total = sum(seconds[f"{stage}_{part}"] for part in parts.split())
                self.assertEqual(seconds[stage], total)
            levels = 0 if tol < TOL_FLOOR else info["tree_levels"]
            self.assertEqual(stats["host_steps"]["tree_levels"], levels)
        self.assertEqual(keys[0], keys[2])
        self.assertEqual(keys[1], keys[2])

    def test_counters_with_redone_cells(self):
        """The counters against the plan (full depth): redone cells add evaluations, FFT points
        and possibly full-cadence buffers to those of the planned cells."""
        tracks = _fit(merger_tracks(T_MERGE, T_START))
        grid = GRIDS["hann_hop4"]
        stats = {}
        from unittest.mock import patch
        from lisatools.direct_stft import stft

        observed = {True: 0, False: 0}
        sampler = stft._family_track

        def count_samples(tracks, summary, family, t, het, work, real=False):
            observed[real] += int(summary.num_members[family].sum())
            return sampler(tracks, summary, family, t, het, work, real)

        with patch.object(stft, "_family_track", count_samples):
            direct_stft(tracks, grid, 1e-5, max_depth=FULL, stats=stats)
        self.assertEqual(stats["evaluations_full"], observed[True])
        self.assertEqual(stats["evaluations"], sum(observed.values()))
        summary = knot_summary(tracks)
        cells = plan_cells(summary, grid, 1e-5, max_depth=FULL)
        table = plan_constants(grid, 1e-5, np).table
        _, planned = transform_cells(tracks, summary, grid, cells, table)
        self.assertEqual(stats["cells"], cells.size)
        self.assertGreater(stats["redone"], 0)
        self.assertEqual(stats["check_rounds"], stats["host_steps"]["check_rounds"])
        self.assertGreaterEqual(stats["check_rounds"], 2)
        self.assertGreaterEqual(stats["host_steps"]["fft_lengths"], len(stats["fft_points"]))
        self.assertEqual(
            set(stats["seconds"]),
            {"plan", "decimated", "decimated_evaluate", "decimated_fft", "check", "accumulate"}
            | {"full_cadence", "full_cadence_evaluate", "full_cadence_rfft"},
        )
        self.assertGreater(stats["seconds"]["decimated_fft"], 0.0)
        # Count the union of the planned full-rate intervals independently.
        # Adjacent full-rate leaves share their taper samples in direct_stft.
        seen = {}
        for f, seg, a, e, hl, hr, d in zip(
            cells.family, cells.segment, cells.a, cells.e, cells.h_l, cells.h_r, cells.D
        ):
            if d == 1:
                if (f, seg) not in seen:
                    seen[f, seg] = np.zeros(grid.nperseg, dtype=bool)
                seen[f, seg][a - hl : e + hr] = True
        full = sum(mask.sum() * summary.num_members[f] for (f, _), mask in seen.items())
        planned_decimated = planned["evaluations"] - planned["evaluations_full"]
        self.assertGreater(stats["evaluations"], full + planned_decimated)
        self.assertGreaterEqual(stats["evaluations_full"], full)
        self.assertGreaterEqual(stats["full_buffers"], planned["full_buffers"])
        self.assertEqual(stats["rfft_points"], stats["full_buffers"] * 3 * grid.nperseg)
        for M, points in stats["fft_points"].items():
            self.assertEqual(points % (3 * M), 0)
            self.assertGreaterEqual(points, planned["fft_points"].get(M, 0))


class BatchTest(unittest.TestCase):
    """A row's plan and template do not depend on the rest of the batch, at both depths."""

    @classmethod
    def setUpClass(cls):
        # Include a single-mode row to exercise the retry loop alongside the
        # multi-family first-FFT schedule. Keep the original three rows intact.
        nodes = merger_tracks(
            (*T_MERGE, T_MERGE[1]), (*T_START, T_START[1]), onset=0.2 * DAY, null=3 * DAY
        )
        keep = (nodes.row != 3) | (nodes.family == 0)
        cls.tracks = cubic_tracks(
            nodes.knots[keep], nodes.envelope[keep], nodes.phase[keep], nodes.row[keep],
            nodes.family[keep],
        )

    def test_template_alone_and_in_both_orders_is_bitwise_equal(self):
        rows = self.tracks.num_rows
        reverse_order = range(rows - 1, -1, -1)
        for key in ("tukey", "hann_hop4"):
            grid = GRIDS[key]
            for depth in DEPTHS:
                stats = {}
                batch = direct_stft(self.tracks, grid, 1e-4, max_depth=depth, stats=stats)
                self.assertGreater(stats["redone"], 0)  # the check rounds are exercised
                reverse = direct_stft(_select(self.tracks, reverse_order), grid, 1e-4, max_depth=depth)
                for r in range(rows):
                    alone = direct_stft(_select(self.tracks, [r]), grid, 1e-4, max_depth=depth)
                    where = f"{key} depth {depth} row {r}"
                    expected = batch[r].view(np.uint64)
                    np.testing.assert_array_equal(alone[0].view(np.uint64), expected, err_msg=where)
                    np.testing.assert_array_equal(
                        reverse[rows - 1 - r].view(np.uint64), expected, err_msg=where
                    )

    def test_plan_alone_equals_plan_in_batch(self):
        summary = knot_summary(self.tracks)
        for (key, grid), depth in itertools.product(GRIDS.items(), DEPTHS):
            cells = plan_cells(summary, grid, 1e-4, max_depth=depth)
            for r in range(self.tracks.num_rows):
                mine = _select(self.tracks, [r])
                alone = plan_cells(knot_summary(mine), grid, 1e-4, max_depth=depth)
                part = cells.take(cells.row == r)
                with self.subTest(grid=key, depth=depth, row=r):
                    for name in CellTable.__dataclass_fields__:
                        want = getattr(part, name)
                        if name == "row":
                            want = want * 0
                        elif name == "family":
                            want = want - 2 * r  # two families per row
                        np.testing.assert_array_equal(getattr(alone, name), want, err_msg=name)


class PlanTest(unittest.TestCase):
    def test_invariants(self):
        """At both depths; no crossfade at depth 0. The structure of the partition (tiling,
        crossfades adding to one, neighbours within a factor two) is tested in
        ``test_direct_stft_plan``."""
        for name, nodes in _fixtures().items():
            tracks = _fit(nodes)
            summary = knot_summary(tracks)
            for key, grid in GRIDS.items():
                N = grid.nperseg
                ladder = decimation_ladder(N)[0]
                for tol, depth in itertools.product(TOLS, DEPTHS):
                    with self.subTest(fixture=name, grid=key, tol=tol, depth=depth):
                        cells = plan_cells(summary, grid, tol, max_depth=depth)
                        self.assertGreater(cells.size, 0)
                        self.assertTrue(np.all(cells.a - cells.h_l >= 0))
                        self.assertTrue(np.all(cells.a < cells.e))
                        self.assertTrue(np.all(cells.e + cells.h_r <= N))
                        if depth == 0:
                            np.testing.assert_array_equal(cells.h_l, 0)
                            np.testing.assert_array_equal(cells.h_r, 0)
                        self.assertTrue(np.all(np.isin(cells.D, ladder)))
                        np.testing.assert_array_equal(cells.j_c[cells.D == 1], 0)
                        np.testing.assert_array_equal(cells.row, summary.row[cells.family])
                        order = (cells.family * 10**6 + cells.segment) * 10**6 + cells.a
                        self.assertTrue(np.all(np.diff(order) > 0))

    def test_cell_is_the_span_inside_the_segment(self):
        """At depth 0, a cell holds every sample of its segment inside the family's span, one
        more on each side at most."""
        tracks = _fit(merger_tracks(T_MERGE, T_START))
        summary = knot_summary(tracks)
        grid = GRIDS["hann_hop4"]
        cells = plan_cells(summary, grid, 1e-4, max_depth=0)
        n = np.arange(grid.nperseg)
        times = grid.t0 + (grid.start[cells.segment][:, None] + n) * grid.dt
        span = summary.t_lo[cells.family, None], summary.t_hi[cells.family, None]
        inside = (times >= span[0]) & (times <= span[1])
        self.assertTrue(np.all(~inside | ((n >= cells.a[:, None]) & (n < cells.e[:, None]))))
        self.assertTrue(np.all(inside.sum(axis=1) + 2 >= cells.e - cells.a))


if __name__ == "__main__":
    unittest.main()

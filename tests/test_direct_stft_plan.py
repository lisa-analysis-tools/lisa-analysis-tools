"""Leakage margins, crossfades and the decimation ladder of ``lisatools.direct_stft.margins``; the
partition of ``lisatools.direct_stft.plan`` (the leaves of the dyadic tree of each span) and the
capped range tables it reads.

The reference numbers are those of the prototype, ``scripts/mbh/direct_stft_spike.py``, on one day
at 5 s (17280 samples). NumPy / SciPy only.
"""

from __future__ import annotations

import unittest
import warnings
from dataclasses import replace
from unittest import mock

import numpy as np
from scipy.signal.windows import hann, tukey

from lisatools.direct_stft import cubic_tracks, knot_summary, margins, plan_cells
from lisatools.direct_stft.plan import FULL, full_depth
from lisatools.direct_stft.stft import _fade, _samples
from lisatools.direct_stft.tracks import range_max, range_min

try:
    from tests._direct_stft_synthetic import DAY, grids, merger_tracks
except ImportError:  # direct invocation from inside tests/
    from _direct_stft_synthetic import DAY, grids, merger_tracks

N = 17280  # = 2^7 3^3 5: 64 divisors
PRIME = 17291


def _divisors(n):
    return [d for d in range(1, n + 1) if n % d == 0]


class WindowMarginTest(unittest.TestCase):
    def test_prototype_numbers(self):
        cases = ((tukey(N, 0.1), 102), (tukey(N, 0.01), 624), (hann(N, sym=False), 17))
        for window, margin in cases:
            self.assertEqual(margins.window_margin(window, 1e-4), margin)

    def test_no_margin_is_window_size(self):
        """tol = 0, or a window whose leakage never gets small (a boxcar): full cadence."""
        self.assertEqual(margins.window_margin(hann(N, sym=False), 0.0), N)
        self.assertEqual(margins.window_margin(np.ones(N), 1e-4), N)

    def test_cached_by_content(self):
        window = tukey(N, 0.1)
        margins.window_margin(window, 1e-4)
        with mock.patch.object(margins, "_tail_start", wraps=margins._tail_start) as spy:
            self.assertEqual(margins.window_margin(window.copy(), 1e-4), 102)  # same bytes: a hit
            spy.assert_not_called()
            window[0] = 1e-3
            margins.window_margin(window, 1e-4)  # other bytes: computed
            spy.assert_called_once()


class CrossfadeTest(unittest.TestCase):
    def test_prototype_numbers(self):
        for tol, g in ((1e-3, 1.91), (1e-4, 2.66), (1e-5, 3.53), (1e-6, 4.16)):
            self.assertAlmostEqual(margins.design_crossfade(tol)[0], g, delta=0.01)

    def test_no_crossfade_meets_tol(self):
        """tol = 0, or one so small that the tail drops below it only where the spectrum wraps."""
        self.assertEqual(margins.design_crossfade(0.0)[0], np.inf)
        self.assertEqual(margins.design_crossfade(1e-16)[0], np.inf)

    def test_margin(self):
        h = np.array([0, 1, 64, 4320])
        np.testing.assert_array_equal(margins.crossfade_margin(np.inf, N, h, np), [0, N, N, N])
        np.testing.assert_array_equal(margins.crossfade_margin(2.66, N, h, np), [0, N, 360, 6])
        self.assertEqual(margins.crossfade_margin(2.66, N, h, np).dtype, np.int64)

    def test_table(self):
        _, table = margins.design_crossfade(1e-4)
        self.assertIs(margins.design_crossfade(1e-4)[1], table)  # cached
        self.assertFalse(table.flags.writeable)
        self.assertEqual((table[0], table[-1]), (0.0, 1.0))
        self.assertTrue(np.all(np.diff(table) >= 0.0))

    def test_values(self):
        _, table = margins.design_crossfade(1e-4)
        u = np.array([[-1.0, 0.0, 0.5], [1.0, 2.0, 0.25]])
        cf = margins.crossfade(table, u, np)
        self.assertEqual(cf.shape, u.shape)
        np.testing.assert_array_equal(cf[:, :2], [[0.0, 0.0], [1.0, 1.0]])
        self.assertAlmostEqual(cf[0, 2], 0.5, delta=1e-12)
        self.assertTrue(0.0 < cf[1, 2] < 0.5)

    def test_equals_interp(self):
        _, table = margins.design_crossfade(1e-4)
        u = np.random.default_rng(1).uniform(-0.1, 1.1, (50, 40))
        reference = np.interp(u, np.linspace(0.0, 1.0, table.size), table)
        np.testing.assert_allclose(margins.crossfade(table, u, np), reference, rtol=0, atol=1e-15)

    def test_partition_of_unity(self):
        """Cells of unequal lengths, each crossfading with its neighbours over half the shorter of
        the two (the prototype's rule), sum to one at every sample."""
        _, table = margins.design_crossfade(1e-4)
        cuts = np.array([0, 128, 384, 448, 1024])
        length = np.diff(cuts)
        total = np.zeros(cuts[-1])
        for i in range(length.size):
            a, e = cuts[i], cuts[i + 1]
            h_l = min(length[i - 1], length[i]) // 2 if i > 0 else 0
            h_r = min(length[i], length[i + 1]) // 2 if i + 1 < length.size else 0
            n = np.arange(a - h_l, e + h_r)
            q = np.ones(n.size)
            if h_l:
                q *= margins.crossfade(table, (n - (a - h_l) + 0.5) / (2 * h_l), np)
            if h_r:
                q *= 1.0 - margins.crossfade(table, (n - (e - h_r) + 0.5) / (2 * h_r), np)
            total[n] += q
        np.testing.assert_array_equal(total, 1.0)


class LadderTest(unittest.TestCase):
    def ladder(self, n, **kwargs):
        """The ladder of ``n``, checked against the rules; returns ``(D, M, warnings caught)``."""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            D, M = margins.decimation_ladder(n, **kwargs)
        min_length, ratio = kwargs.get("min_length", 16), kwargs.get("ratio", 1.4)
        divisors = _divisors(n)
        np.testing.assert_array_equal(D * M, n)
        self.assertTrue(np.all(n % D == 0))
        self.assertEqual((D[-1], M[-1]), (1, n))
        self.assertTrue(np.all(M[1:] >= ratio * M[:-1]))
        usable = [m for m in divisors if min_length <= m and ratio * m <= n]
        self.assertEqual(M.size == 1, not usable)
        if usable:  # the smallest usable length, then each the smallest that is ratio longer
            self.assertEqual(M[0], usable[0])
            for m0, m1 in zip(M[:-2], M[1:-1]):
                self.assertEqual(m1, min(m for m in divisors if m >= ratio * m0))
            self.assertFalse([m for m in usable if m >= ratio * M[-2]])  # none left out at the top
        return D, M, caught

    def test_17280(self):
        D, M, caught = self.ladder(N)
        expect = [1080, 720, 480, 320, 216, 144, 96, 64, 45, 32, 20, 12, 8, 5, 3, 2, 1]
        np.testing.assert_array_equal(D, expect)
        self.assertEqual(caught, [])

    def test_power_of_two(self):
        D, M, _ = self.ladder(4096)
        np.testing.assert_array_equal(M, 2 ** np.arange(4, 13))

    def test_arguments(self):
        _, M, _ = self.ladder(N, min_length=100)
        self.assertEqual(M[0], 108)
        _, M, _ = self.ladder(N, ratio=2.5)
        np.testing.assert_array_equal(M, [16, 40, 108, 270, 720, 1920, 5760, N])

    def test_two_factors(self):
        D, M, caught = self.ladder(17281)  # = 11 x 1571
        np.testing.assert_array_equal(D, [11, 1])
        self.assertEqual(caught, [])

    def test_no_decimation_warns_once(self):
        # a prime; shorter than min_length; a divisor (17) too close to nperseg for the ratio
        for n, kwargs in ((PRIME, {}), (12, {}), (34, {"ratio": 3.0})):
            D, M, caught = self.ladder(n, **kwargs)
            np.testing.assert_array_equal(D, [1])
            self.assertEqual(len(caught), 1)
            self.assertIn("full cadence", str(caught[0].message))


class PickTest(unittest.TestCase):
    def test_smallest_length_that_fits(self):
        ladder = margins.decimation_ladder(N)
        need = np.array([[0, 16, 17, 100, 865], [8640, 8641, N, N + 1, 10 * N]])
        D, M = margins.pick(ladder, need, np)
        lengths = ladder[1]
        expect = [lengths[lengths >= k].min() if k <= N else N for k in need.ravel()]
        np.testing.assert_array_equal(M.ravel(), expect)
        np.testing.assert_array_equal(D * M, N)
        self.assertEqual(D.shape, need.shape)

    def test_no_decimation(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ladder = margins.decimation_ladder(PRIME)
        D, M = margins.pick(ladder, np.array([1, 100, PRIME, 2 * PRIME]), np)
        np.testing.assert_array_equal(D, 1)
        np.testing.assert_array_equal(M, PRIME)


def _fixture_tracks():
    """Two rows of the synthetic merger tracks: hard starts at 1.5 d and 0.4 d (inside a
    segment), mergers at 5.3 d and 6.1 d, a null of one channel at 3 d."""
    nodes = merger_tracks((5.3 * DAY, 6.1 * DAY), (1.5 * DAY, 0.4 * DAY), null=3 * DAY)
    return cubic_tracks(nodes.knots, nodes.envelope, nodes.phase, nodes.row, nodes.family)


class PartitionTest(unittest.TestCase):
    """The cells of a span at full depth: the leaves of its dyadic tree."""

    @classmethod
    def setUpClass(cls):
        cls.summary = knot_summary(_fixture_tracks())
        cls.grids = grids()

    def plans(self):
        """``(name, grid, tol, spans, cells)``: the depth-0 cells (one per span) and the
        full-depth ones, on the three grids at 1e-4 and 1e-5; no cell is dropped there."""
        for key, grid in self.grids.items():
            for tol in (1e-4, 1e-5):
                info = {}
                cells = plan_cells(self.summary, grid, tol, max_depth=FULL, info=info)
                spans = plan_cells(self.summary, grid, tol, max_depth=0)
                self.assertEqual(info["dropped"][0].size, 0)
                yield key, grid, tol, spans, cells

    def test_full_depth(self):
        """floor(log2(nperseg / min_cell)), the default ``min_cell`` 64."""
        for nperseg, depth in ((17280, 8), (69120, 10), (120960, 10), (128, 1), (127, 0), (5, 0)):
            self.assertEqual(full_depth(nperseg), depth)
        self.assertEqual(full_depth(17280, 1000), 4)

    def test_cells_tile_each_span(self):
        """The cells of a (family, segment) follow each other without gap or overlap from the
        first sample of its span (its depth-0 cell) to the last; no crossfade at the span's
        ends; between two cells, a transition spanning half the shorter leaf."""
        for key, _, tol, spans, cells in self.plans():
            with self.subTest(grid=key, tol=tol):
                pair = cells.family * 10**6 + cells.segment
                np.testing.assert_array_equal(np.unique(pair), spans.family * 10**6 + spans.segment)
                self.assertTrue(np.all(np.diff(pair * 10**6 + cells.a) > 0))  # table order
                first = np.r_[True, pair[1:] != pair[:-1]]
                last = np.r_[pair[1:] != pair[:-1], True]
                np.testing.assert_array_equal(cells.a[first], spans.a)
                np.testing.assert_array_equal(cells.e[last], spans.e)
                np.testing.assert_array_equal(cells.e[~last], cells.a[~first])
                np.testing.assert_array_equal(cells.h_l[first], 0)
                np.testing.assert_array_equal(cells.h_r[last], 0)
                length = cells.e - cells.a
                size = np.minimum(length[~last], length[~first])
                shorter = np.maximum(size // 4, np.minimum(size // 2, 1))
                np.testing.assert_array_equal(cells.h_r[~last], shorter)
                np.testing.assert_array_equal(cells.h_l[~first], shorter)
                self.assertGreater(cells.size, spans.size)  # the partition does cut

    def test_neighbours_within_a_factor_two(self):
        """Up to the rounding of the node bounds: a node of level ``l`` has ``floor`` or
        ``ceil`` of ``size / 2^l`` samples, so a neighbour one level coarser has at most twice as
        many plus two."""
        for key, _, tol, _, cells in self.plans():
            with self.subTest(grid=key, tol=tol):
                pair = cells.family * 10**6 + cells.segment
                same = pair[1:] == pair[:-1]
                length = cells.e - cells.a
                longer = np.maximum(length[1:], length[:-1])[same]
                shorter = np.minimum(length[1:], length[:-1])[same]
                self.assertTrue(np.all(longer <= 2 * shorter + 2))
                self.assertGreater(np.sum(longer > shorter + 2), 0)  # levels do differ

    def test_crossfades_add_to_one(self):
        """The executor's weights (``window`` aside) of the cells of a span sum to one at every
        sample of it, and to zero outside."""
        for key, grid, tol, spans, cells in self.plans():
            with self.subTest(grid=key, tol=tol):
                table = margins.plan_constants(grid, tol, np).table
                every = replace(cells, D=np.ones_like(cells.D))  # every sample of every cell
                cell, n = _samples(every)
                key_of = np.searchsorted(
                    spans.family * 10**6 + spans.segment, cells.family * 10**6 + cells.segment
                )
                total = np.zeros((spans.size, grid.nperseg))
                np.add.at(total, (key_of[cell], n), _fade(every, cell, n, table))
                inside = (np.arange(grid.nperseg) >= spans.a[:, None]) & (
                    np.arange(grid.nperseg) < spans.e[:, None]
                )
                np.testing.assert_allclose(total[inside], 1.0, rtol=0, atol=1e-15)
                np.testing.assert_array_equal(total[~inside], 0.0)

    def test_depths(self):
        """Depth 0 keeps each span whole. Depth 1 is the default. Larger depths are clamped to
        the full depth. A negative depth or an unknown string is refused. The planner
        reports its host iterations over tree levels, ``6 depth + 5`` (1 at depth 0)."""
        grid = self.grids["tukey"]
        info = {}
        spans = plan_cells(self.summary, grid, 1e-4, max_depth=0, info=info)
        self.assertEqual(info["tree_levels"], 1)
        np.testing.assert_array_equal(spans.h_l, 0)
        np.testing.assert_array_equal(spans.h_r, 0)
        self.assertEqual(np.unique(spans.family * 10**6 + spans.segment).size, spans.size)
        default = plan_cells(self.summary, grid, 1e-4, info=info)
        one = plan_cells(self.summary, grid, 1e-4, max_depth=1)
        self.assertEqual(info["tree_levels"], 6 * 1 + 5)
        for name in ("family", "segment", "a", "e", "h_l", "h_r", "D", "j_c"):
            np.testing.assert_array_equal(getattr(default, name), getattr(one, name))
        full = plan_cells(self.summary, grid, 1e-4, max_depth=FULL, info=info)
        self.assertEqual(info["tree_levels"], 6 * full_depth(grid.nperseg) + 5)
        deeper = plan_cells(self.summary, grid, 1e-4, max_depth=99)
        for name in ("a", "e", "h_l", "h_r", "D", "j_c"):
            np.testing.assert_array_equal(getattr(deeper, name), getattr(full, name))
        shallow = plan_cells(self.summary, grid, 1e-4, max_depth=2)
        self.assertTrue(spans.size < shallow.size < full.size)
        for wrong in (-1, "deep"):
            with self.assertRaises(ValueError):
                plan_cells(self.summary, grid, 1e-4, max_depth=wrong)


class CappedTablesTest(unittest.TestCase):
    """``knot_summary(tracks, max_span)``: range tables with only the levels a query over at most
    ``max_span`` seconds needs give the same minima and maxima (bitwise) for such queries. The
    knots crowd towards the merger, so a day may already need every level (as for the cached
    MBHB tracks); two hours do not."""

    def test_same_answers_fewer_levels(self):
        tracks = _fixture_tracks()
        whole = knot_summary(tracks)
        rng = np.random.default_rng(3)
        for span in (2 * 3600.0, DAY, 4 * DAY):
            capped = knot_summary(tracks, max_span=span)
            with self.subTest(span=span):
                self.assertLessEqual(capped.amp_max.shape[0], whole.amp_max.shape[0])
                if span < DAY:
                    self.assertLess(capped.amp_max.shape[0], whole.amp_max.shape[0])
                family = rng.integers(0, whole.row.size, 4000)
                lo, hi = whole.knots[family, 0], whole.knots[family, -1]
                ta = rng.uniform(lo - DAY, hi)
                tb = ta + rng.uniform(0.0, 1.0, ta.size) * span
                i0, i1 = whole.interval(family, ta), whole.interval(family, tb) + 2
                for name, query in (
                    ("nu_lo_min", range_min),
                    ("nu_hi_max", range_max),
                    ("amp_max", range_max),
                    ("damp_max", range_max),
                ):
                    want = query(getattr(whole, name), family, i0, i1)
                    got = query(getattr(capped, name), family, i0, i1)
                    np.testing.assert_array_equal(got, want, err_msg=name)


if __name__ == "__main__":
    unittest.main()

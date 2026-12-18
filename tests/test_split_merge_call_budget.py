"""The windows of each call of the split and merge's one-off searches, cut from the device memory.

``FStatResidualSearch.call_window_counts`` cuts consecutive windows into calls that fit a budget of device bytes, where
the seed ranking pads every window of a call to the call's largest grid. ``seed_grid_entries`` gives the grid sizes that
the cut reads. The card test checks that the ranking takes no more than ``SEED_RANK_BYTES_PER_ENTRY`` bytes per padded
entry.
"""

import unittest

import numpy as np

from lisatools.globalfit.moves.gbspecialmove import FStatResidualSearch, GBFStatSplitMergeRJMove

try:
    import cupy as cp

    HAS_CUPY = cp.cuda.runtime.getDeviceCount() > 0
except Exception:  # noqa: BLE001
    cp, HAS_CUPY = None, False

# Span, epoch fraction, taper and prior f0 range (mHz) of the mojito_galaxy_psd_v2 run
OBSERVATION_SECONDS = 61603200.0
EPOCH_FRACTION = 0.5117
WINDOW_ALPHA = 0.11574
PRIOR_F0_MHZ = (0.1056422, 26.3461589)
SEARCH = FStatResidualSearch


def run_prior():
    """The run's GB prior with the joint (f0, fdot) entry over the run's f0 range."""
    from ereborpriors.priors import F0FdotPrior
    from ereborpriors.stock.mojitolight import GBPrior

    stock = GBPrior.prior_factory()
    priors_in = dict(stock.priors_in)
    priors_in[("f0", "fdot")] = F0FdotPrior(f0_min=PRIOR_F0_MHZ[0], f0_max=PRIOR_F0_MHZ[1], f0_units="mHz")
    return type(stock)(priors_in=priors_in, branch_name="gb", include_fddot=stock.include_fddot)


def window_inputs(prior, f0_mhz, num_sources, spread_reach):
    """Sources, range and reach (bins) of a window with ``num_sources`` sources over ``spread_reach`` reach windows."""
    reach_mhz = float(GBFStatSplitMergeRJMove.own_source_window_mhz(f0_mhz * 1e-3, OBSERVATION_SECONDS,
                                                                    WINDOW_ALPHA)[0])
    source_f0 = f0_mhz + reach_mhz * np.linspace(0.0, spread_reach, num_sources)
    fdot_low, fdot_high = SEARCH.joint_f0_fdot_prior(prior).get_fdot_bounds(source_f0)
    sources = np.zeros((num_sources, SEARCH.NDIM))
    sources[:, SEARCH.COL_F0] = source_f0
    sources[:, SEARCH.COL_FDOT] = 0.5 * (np.asarray(fdot_low) + np.asarray(fdot_high))
    return sources, source_f0.min() - reach_mhz, source_f0.max() + reach_mhz, reach_mhz * OBSERVATION_SECONDS * 1e-3


def call_needs(counts, entries, rows_per_window):
    """Bytes of each call of ``counts`` over the windows with seed grids of ``entries`` entries."""
    ends = np.cumsum(counts)
    return [count * SEARCH.call_window_bytes(entries[last - count:last].max(), rows_per_window)
            for count, last in zip(counts, ends)]


class CallWindowCountsTest(unittest.TestCase):
    ROWS = 384

    def check_cut(self, entries, budget):
        """The rules of the cut: every window once in order, 1 to MAX_WINDOWS_PER_CALL per call, a call of several
        windows within the budget, and no call that could have taken the next window."""
        counts = SEARCH.call_window_counts(entries, self.ROWS, budget)
        self.assertEqual(sum(counts), len(entries))
        self.assertTrue(all(1 <= count <= SEARCH.MAX_WINDOWS_PER_CALL for count in counts))
        needs = call_needs(counts, entries, self.ROWS)
        ends = np.cumsum(counts)
        for count, need, last in zip(counts, needs, ends):
            if count > 1:
                self.assertLessEqual(need, budget)
            if last < len(entries) and count < SEARCH.MAX_WINDOWS_PER_CALL:
                grown = (count + 1) * SEARCH.call_window_bytes(entries[last - count:last + 1].max(), self.ROWS)
                self.assertGreater(grown, budget)
        return counts

    def test_large_budget_takes_the_cap(self):
        entries = np.full(1500, 10_000)
        counts = self.check_cut(entries, 2**50)
        cap = SEARCH.MAX_WINDOWS_PER_CALL
        self.assertEqual(counts, [cap, cap, 1500 - 2 * cap])

    def test_uniform_grids_fill_the_budget(self):
        entries = np.full(100, 50_000)
        per_window = SEARCH.call_window_bytes(50_000, self.ROWS)
        counts = self.check_cut(entries, 7 * per_window + per_window // 2)
        self.assertEqual(counts, [7] * 14 + [2])

    def test_one_wide_grid_shortens_its_call(self):
        # * windows after the wide one are padded to it, so the call that holds it ends sooner
        entries = np.full(60, 1_000)
        entries[20] = 2_000_000
        budget = 10 * SEARCH.call_window_bytes(2_000_000, self.ROWS)
        counts = self.check_cut(entries, budget)
        self.assertEqual(counts, [20, 10, 30])

    def test_window_above_the_budget_runs_alone(self):
        entries = np.array([1_000, 5_000_000, 1_000])
        budget = 3 * SEARCH.call_window_bytes(1_000, self.ROWS)
        counts = self.check_cut(entries, budget)
        self.assertEqual(counts, [1, 1, 1])

    def test_zero_budget_gives_calls_of_one(self):
        self.assertEqual(self.check_cut(np.full(5, 100), 0), [1] * 5)

    def test_no_windows(self):
        self.assertEqual(SEARCH.call_window_counts(np.zeros(0, dtype=np.int64), self.ROWS, 2**40), [])

    def test_random_grids(self):
        generator = np.random.default_rng(3)
        for _ in range(20):
            entries = (10 ** generator.uniform(2.5, 6.2, size=generator.integers(1, 3000))).astype(np.int64)
            self.check_cut(entries, int(10 ** generator.uniform(8, 11)))


class SeedGridEntriesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prior = run_prior()

    def test_entries_are_the_grid_sizes(self):
        windows = [window_inputs(self.prior, f0_mhz, num_sources, 1.5)
                   for f0_mhz, num_sources in ((0.4, 1), (1.0, 3), (6.0, 2), (20.0, 1))]
        sources, low, high, reach = zip(*windows)
        entries = SEARCH.seed_grid_entries(list(sources), np.array(low), np.array(high), np.array(reach),
                                           EPOCH_FRACTION, OBSERVATION_SECONDS, self.prior)
        for window, (rows, low_mhz, high_mhz, reach_bins) in enumerate(windows):
            grid = SEARCH.seed_grid(rows, low_mhz, high_mhz, reach_bins, EPOCH_FRACTION, OBSERVATION_SECONDS,
                                    self.prior)
            self.assertEqual(entries[window], grid.n_chirp * grid.n_sky)
            self.assertGreater(entries[window], 0)
        # * the reach grows with f0, and the grid with it
        self.assertGreater(entries[3], entries[0])


@unittest.skipUnless(HAS_CUPY, "needs a card")
class SeedRankingMemoryTest(unittest.TestCase):
    """The seed ranking's peak of device bytes in use, against SEED_RANK_BYTES_PER_ENTRY per padded entry."""

    def peak_bytes(self, grids, scores, reach_bins):
        pool = cp.get_default_memory_pool()
        cp.cuda.runtime.deviceSynchronize()
        pool.free_all_blocks()
        base = pool.used_bytes()

        class Peak(cp.cuda.MemoryHook):
            name = "peak"

            def __init__(self):
                self.peak = 0

            def malloc_postprocess(self, **kwargs):
                self.peak = max(self.peak, pool.used_bytes() - base)

        hook = Peak()
        with hook:
            SEARCH.select_seeds_of_windows(grids, scores, 32, reach_bins, xp=cp)
            cp.cuda.runtime.deviceSynchronize()
        return hook.peak

    def test_bytes_per_padded_entry(self):
        prior = run_prior()
        generator = np.random.default_rng(5)
        # * windows from low to high frequency, so the padding to the largest grid is large; one with a pool cut
        for f0_list in ((0.5, 1.0, 2.0), (4.0, 12.0, 20.0, 24.0)):
            grids, scores, reach = [], [], []
            for f0_mhz in f0_list:
                rows, low, high, reach_bins = window_inputs(prior, f0_mhz, 3, 1.5)
                grid = SEARCH.seed_grid(rows, low, high, reach_bins, EPOCH_FRACTION, OBSERVATION_SECONDS, prior)
                grids.append(grid)
                scores.append(0.5 * generator.chisquare(4, size=(grid.n_chirp, grid.n_sky)))
                reach.append(reach_bins)
            padded = len(grids) * max(grid.n_chirp for grid in grids) * max(grid.n_sky for grid in grids)
            peak = self.peak_bytes(grids, scores, reach)
            print(f"\nseed ranking: {len(grids)} windows, {padded} padded entries, peak {peak / 2**20:.1f} MiB, "
                  f"{peak / padded:.2f} bytes per padded entry")
            self.assertLessEqual(peak, SEARCH.SEED_RANK_BYTES_PER_ENTRY * padded)


if __name__ == "__main__":
    unittest.main()

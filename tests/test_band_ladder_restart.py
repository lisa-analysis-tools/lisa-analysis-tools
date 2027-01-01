"""A restarted run goes on with the adapted temperatures of its bands.

Each band of the galactic and of the verification binaries adapts its own
ladder. Until 2026-12-30 every start wrote the configured ladder over it. Now
the ladder of the last stored row is kept, with the clock of its adaptation
(``GBState.settle_band_ladder``), except where the store cannot vouch for it.

Everything here goes through a real store file. ``Run`` is one process: what
``build_gb_moves`` does with the band information at the start, and per proposal
the adaptation, the write-back and the clock as the propose bodies do them.
tests/test_vertical_ladder_pass.py restarts a real fit.
"""

import importlib.util
import os
import tempfile
import unittest

import h5py
import numpy as np

from lisatools.globalfit.hdfbackend import GBHDFBackend, GFHDFBackend
from lisatools.globalfit.moves import gbspecialstretch as gbs
from lisatools.globalfit.state import GBState, GFState

NW, NB, NL, ND = 2, 6, 3, 3
EDGES = np.linspace(1e-3, 7e-3, NB + 1)
CONFIGURED = np.array([1.0, 0.6, 0.35, 0.2, 0.05])
LOG = "lisatools.globalfit.state"


class _Control:
    adaptation_lag, adaptation_time = 50.0, 2.0        # so that the clock matters


def _tool(name):
    path = os.path.join(os.path.dirname(__file__), "..", "scripts", "fstat_proposal", name + ".py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Run:
    """One process of a run: from a store row, or fresh."""

    def __init__(self, path, betas=CONFIGURED, row=-1, branch="gb"):
        self.path, self.branch, nt = path, branch, len(betas)
        self.backend = GFHDFBackend(
            path, sub_backend={branch: GBHDFBackend}, sub_state_bases={branch: GBState})
        if os.path.exists(path):
            row = self.backend.iteration + row if row < 0 else row
            self.state = self.backend.get_a_sample(row)
        else:
            self.backend.reset(
                NW, {branch: ND}, nleaves_max={branch: NL}, ntemps=nt, branch_names=[branch],
                nbranches=1, rj=False, moves=None, sub_reset_kwargs={branch: dict(
                    nleaves_max=NL, ndim=ND, num_bands=NB, band_edges=EDGES)})
            self.state = GFState(
                {branch: np.zeros((nt, NW, NL, ND))}, inds={branch: np.zeros((nt, NW, NL), bool)},
                log_like=np.zeros((nt, NW)), log_prior=np.zeros((nt, NW)), betas=np.array(betas),
                random_state=np.random.get_state(), sub_state_bases={branch: GBState})
            self.sub.initialize_band_information(NW, nt, EDGES, np.zeros((NB, nt)))
            self.sub.pull_from_main(self.state, branch)
        # the part of build_gb_moves
        used = self.sub.initialize_band_information(
            NW, nt, EDGES, np.tile(betas, (NB, 1)), branch_name=branch)
        if used == nt:
            self.sub.settle_band_ladder(betas, branch)
        self.moves = {}

    @property
    def sub(self):
        return self.state.sub_states[self.branch]

    def ladder(self):
        return self.sub.band_info["band_temps"].copy()

    def clock(self):
        return self.sub.band_info["band_ladder_clock"].tolist()

    def propose(self, seed, move="in_model"):
        """One proposal with the swaps of ``seed``; band 0 never has any."""
        if move not in self.moves:
            m = self.moves[move] = gbs.GBSpecialStretchMove.__new__(gbs.GBSpecialStretchMove)
            m.__dict__.update(_backend_name="lisatools_cpu", name=move, _temperature_control=_Control())
        rng, info = np.random.default_rng(seed), self.sub.band_info
        tried = rng.integers(1, 50, info["band_swaps_proposed"].shape)
        tried[0] = 0
        temps = info["band_temps"].copy()
        self.moves[move]._ladder_clock = info["band_ladder_clock"].copy()
        self.moves[move]._adapt_band_temps(temps, rng.binomial(tried, 0.4), tried)
        info["band_temps"][:] = temps
        self.sub.advance_ladder_clock(tried)

    def save(self):
        self.backend.grow(1, None)
        self.backend.save_step(self.state, np.ones(self.state.log_like.shape))


class RestartTest(unittest.TestCase):

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = os.path.join(folder.name, "run.h5")

    def _stored_run(self, n=6, **kwargs):
        """A run that has adapted its ladders and stored one row."""
        run = Run(self.path, **kwargs)
        for seed in range(n):
            run.propose(seed)
        run.save()
        return run

    def _make_old(self):
        """The store as the code before full passes has left it."""
        with h5py.File(self.path, "r+") as f:
            group = f["global_fit/sub_backend/gb"]
            del group["band_ladder_start"], group["band_ladder_clock"]

    def test_a_fresh_run_begins_with_the_configured_ladder(self):
        with self.assertNoLogs(LOG, level="INFO"):
            run = Run(self.path)
        np.testing.assert_array_equal(run.ladder(), np.tile(CONFIGURED, (NB, 1)))
        self.assertEqual(run.clock(), [0] * NB)

    def test_a_restart_goes_on_as_if_nothing_had_happened(self):
        """The temperatures come back bit for bit, and the next steps are those
        of the run that was not stopped."""
        run = self._stored_run()
        self.assertGreater(np.abs(run.ladder() - CONFIGURED)[1:, 1:-1].min(), 1e-4)
        with self.assertLogs(LOG, level="INFO") as cm:
            again = Run(self.path)
        self.assertIn("kept in 6 of 6 bands, after 0 to 6 proposals with swaps", cm.output[0])
        np.testing.assert_array_equal(again.ladder(), run.ladder())
        for seed in (10, 11, 12):
            for r in (run, again):
                r.propose(seed)
            np.testing.assert_array_equal(again.ladder(), run.ladder())
        self.assertEqual(again.clock(), [0, 9, 9, 9, 9, 9])

    def test_the_clock_belongs_to_the_ladder_and_not_to_the_move(self):
        """A second move, or the first one of the next stage, goes on where the
        ladder is. With a clock of its own its steps would be larger again."""
        one, two = self._stored_run(), Run(self.path)
        one.propose(20)
        two.propose(20, move="another")
        np.testing.assert_array_equal(one.ladder(), two.ladder())
        two.propose(21)
        two.sub.band_info["band_ladder_clock"][:] = 1
        slow, fast = one, two
        fast.sub.band_info["band_temps"][:] = slow.ladder()
        before = slow.ladder()
        slow.propose(22)
        fast.propose(22)
        step = [np.abs(np.log(r.ladder() / before))[1:, 1:-1].sum() for r in (slow, fast)]
        self.assertGreater(step[1], 1.05 * step[0])

    def test_a_band_without_swaps_keeps_its_ladder_to_the_last_bit(self):
        run = Run(self.path)
        # a ladder that a step of zero would change by rounding
        some = 1.0 / np.cumprod(np.random.default_rng(1).uniform(2.1, 5.0, (100, 5)), axis=1)
        some[:, 0] = 1.0
        again = 1 / (np.cumsum(np.diff(1 / some[:, :-1], axis=1), axis=1) + 1)
        odd = some[np.any(again != some[:, 1:-1], axis=1)][0]
        run.sub.band_info["band_temps"][0] = odd
        run.sub.band_info["band_ladder_clock"][:] = 7
        run.propose(1)
        np.testing.assert_array_equal(run.ladder()[0], odd)
        self.assertEqual(run.clock(), [7, 8, 8, 8, 8, 8])

    def test_an_old_store_begins_with_the_configured_ladder_once(self):
        self._stored_run()
        self._make_old()
        with self.assertLogs(LOG, level="INFO") as cm:
            run = Run(self.path)
        self.assertEqual(len(cm.output), 1)
        self.assertIn("INFO", cm.output[0])
        self.assertIn("adapted without full passes of swaps down the ladder", cm.output[0])
        np.testing.assert_array_equal(run.ladder(), np.tile(CONFIGURED, (NB, 1)))
        self.assertEqual(run.clock(), [0] * NB)
        # it goes on in the same store: the rows from now on are good, those from before are not
        run.propose(3)
        run.propose(4)
        run.save()
        again = Run(self.path)
        np.testing.assert_array_equal(again.ladder(), run.ladder())
        self.assertEqual(again.clock(), [0, 2, 2, 2, 2, 2])
        np.testing.assert_array_equal(Run(self.path, row=0).ladder(), np.tile(CONFIGURED, (NB, 1)))

    def test_changed_settings_win(self):
        """The hottest temperature, and the spacing with the same ends."""
        self._stored_run()
        for betas in (np.append(CONFIGURED[:-1], 0.001), np.array([1.0, 0.7, 0.35, 0.2, 0.05])):
            with self.subTest(betas), self.assertLogs(LOG, level="WARNING") as cm:
                run = Run(self.path, betas=betas)
            self.assertIn("the settings of the ladder have changed", cm.output[0])
            np.testing.assert_array_equal(run.ladder(), np.tile(betas, (NB, 1)))
            self.assertEqual(run.clock(), [0] * NB)

    def test_the_number_of_rungs_stays_that_of_the_store(self):
        """The stored sources sit on those rungs; a tool is needed to change it."""
        stored = self._stored_run()
        with self.assertLogs(LOG, level="WARNING") as cm:
            run = Run(self.path, betas=CONFIGURED[[0, 1, 4]])
        self.assertIn("THE STORED 5-RUNG LADDER WINS", cm.output[0])
        np.testing.assert_array_equal(run.ladder(), stored.ladder())

    def test_bands_with_impossible_temperatures_begin_anew(self):
        stored = self._stored_run()
        with h5py.File(self.path, "r+") as f:
            temps = f["global_fit/sub_backend/gb/band_temps"]
            row = temps[0]
            row[1, 2] = np.nan
            row[3, 1:3] = row[3, 2:0:-1]                 # two rungs exchanged
            temps[0] = row
        with self.assertLogs(LOG, level="INFO") as cm:
            run = Run(self.path)
        self.assertIn("kept in 4 of 6 bands", cm.output[0])
        self.assertIn("2 band(s) had values that are not finite or do not decrease", cm.output[0])
        want, bad = stored.ladder(), [1, 3]
        want[bad] = CONFIGURED
        np.testing.assert_array_equal(run.ladder(), want)
        self.assertEqual(run.clock(), [0, 0, 6, 0, 6, 6])

    def test_a_ladder_from_the_tool_for_the_rungs_is_kept(self):
        for old in (False, True):
            with self.subTest("a store from before" if old else "a new store"):
                if os.path.exists(self.path):
                    os.remove(self.path)
                self._stored_run()
                if old:
                    self._make_old()
                tool = _tool("rerunge_gb_ladder")
                self.assertEqual(tool.main([self.path, "gb", "4", "--apply"]), 0)
                self._assert_kept_and_adapted(tool.ladder_for(4), np.array([1.0, 0.5, 0.2, 0.1]))

    def test_a_ladder_from_the_tool_for_verification_binaries_is_kept(self):
        self._stored_run(branch="vgb")
        _tool("fix_vgb_band_temps").main(self.path)
        written = 1.0 / 1.2 ** np.arange(5)
        written[-1] = 1e-4
        self._assert_kept_and_adapted(written, CONFIGURED, branch="vgb")

    def _assert_kept_and_adapted(self, written, betas, branch="gb"):
        run = Run(self.path, betas=betas, branch=branch)
        np.testing.assert_array_equal(run.ladder(), np.tile(written, (NB, 1)))
        for seed in range(3):
            run.propose(seed)
        run.save()
        np.testing.assert_array_equal(Run(self.path, betas=betas, branch=branch).ladder(), run.ladder())
        with self.assertLogs(LOG, level="WARNING"):            # and new settings win over it
            Run(self.path, betas=betas ** 1.1, branch=branch)


if __name__ == "__main__":
    unittest.main()

"""The free places of a rung in the decision of a swap (``_FreePlaces``).

Births are tried in the free places of a rung. So the number of sources ``n`` in ``L`` places has
the weight ``L! / (L - n)!``, and a swap of one band, which changes ``n`` on two rungs, must know it.
"""

import logging
import os
import tempfile
import unittest
from unittest import mock

import numpy as np
from scipy.special import gammaln

from lisatools.globalfit.moves import gbspecialstretch as gbs

LOG = "lisatools.globalfit.moves.gbspecialstretch"


def _in_a_loop(ratio, ln_u, gain, w_cold, w_hot, n, places):
    """The swaps of one step between the rungs 0 and 1, one after the other."""
    n, accepted = n.copy(), []
    for r, u, g, c, h in zip(ratio, ln_u, gain, w_cold, w_hot):
        after = n[0, c] + g, n[1, h] - g
        ok = max(after) <= places and r + sum(
            gammaln(places - a + 1) - gammaln(places - b + 1)
            for a, b in zip((n[0, c], n[1, h]), after)) >= u
        accepted.append(ok)
        if ok:
            n[0, c], n[1, h] = after
    return np.array(accepted), n


class DecisionTest(unittest.TestCase):

    def test_all_at_once_is_one_after_the_other(self):
        """Few places, so that every swap depends on the ones before; walkers permuted or not."""
        rng, refused = np.random.default_rng(1), 0
        for trial in range(300):
            rows, nw = int(rng.integers(1, 60)), int(rng.integers(1, 5))
            w_cold = rng.integers(0, nw, rows)
            w_hot = w_cold if trial % 2 else rng.integers(0, nw, rows)
            cold, hot = rng.integers(0, 4, (2, rows))                 # the sources of each band
            n = np.array([np.bincount(w, k, nw) for w, k in ((w_cold, cold), (w_hot, hot))]).astype(int)
            places = int(n.max() + rng.integers(0, 4))
            gain, ratio = hot - cold, rng.normal(0, 2, rows)
            ln_u = np.log(rng.random(rows))
            some = gbs._FreePlaces(places, n)
            sides = (0, w_cold), (1, w_hot)
            accepted = some.accept(lambda ln_factor: ratio + ln_factor >= ln_u, gain, *sides)
            some.move(np.where(accepted, gain, 0), *sides)
            expected, after = _in_a_loop(ratio, ln_u, gain, w_cold, w_hot, n, places)
            np.testing.assert_array_equal(accepted, expected)
            np.testing.assert_array_equal(some.n, after)
            self.assertLessEqual(some.n.max(), places)
            refused += int(((ratio >= ln_u) & ~accepted).sum())
        self.assertGreater(refused, 500)

    def test_a_full_rung_gets_no_more(self):
        for n_cold, wanted in ((9, True), (10, False)):
            some = gbs._FreePlaces(10, [[n_cold], [5]])
            accepted = some.accept(lambda ln_factor: 1e6 + ln_factor >= 0.0, np.array([1]),
                                   (0, np.array([0])), (1, np.array([0])))
            self.assertEqual(accepted.tolist(), [wanted])

    def test_nothing_changes_when_no_number_changes(self):
        """Every cell holds two sources: the pass is the same, to the last decision."""
        rng = np.random.default_rng(4)
        shape = (50, 6)
        L, full = rng.normal(0, 3, shape), np.ones(shape, bool)
        dbeta, ln_u = np.full((50, 5), 0.3), np.log(rng.random((50, 5)))
        places = gbs._FreePlaces(200, np.full((6, 2), 60), held=np.full(shape, 2),
                                 walker=np.arange(50) // 25)
        without = gbs._vert_ladder_pass(L, full, full, dbeta, ln_u, np)
        for a, b in zip(without, gbs._vert_ladder_pass(L, full, full, dbeta, ln_u, np, places=places)):
            np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(places.n, 60)

    def test_a_branch_with_a_fixed_number_of_sources_has_none(self):
        move = gbs.VGBSpecialStretchMove.__new__(gbs.VGBSpecialStretchMove)
        move.preserve_leaf_identity = True
        self.assertIsNone(move._free_places(None))


class ModelTest(unittest.TestCase):
    """Births, deaths and the real pass on 40 places, 8 bands and 3 rungs.

    The log-likelihood is -0.4 per source, so every place is filled with the probability
    ``1 / (1 + exp(0.4 beta))``: 16.05 sources on the cold rung.
    """

    PLACES, BANDS, WALKERS, COST, SHARE = 40, 8, 500, 0.4, 0.2
    BETAS = np.array([1.0, 0.5, 0.05])

    def _sources_per_rung(self, factor, proposals=120):
        rng, (nt, nw, nb) = np.random.default_rng(7), (3, self.WALKERS, self.BANDS)
        held, total = np.zeros((nw, nb, nt), dtype=int), []
        dbeta = np.tile(self.BETAS[:-1] - self.BETAS[1:], (nw * nb, 1))
        for proposal in range(proposals):
            # a death for a share of the sources, always accepted, a birth in the same share of
            # the free places
            free = self.PLACES - held.sum(axis=1)
            held = held - rng.binomial(held, self.SHARE)
            for t, beta in enumerate(self.BETAS):
                born = rng.binomial(free[:, t], self.SHARE * np.exp(-beta * self.COST))
                held[:, :, t] += rng.multinomial(born, np.full(nb, 1 / nb))
            table = held.reshape(-1, nt)
            places = gbs._FreePlaces(self.PLACES, held.sum(axis=1).T, held=table,
                                     walker=np.arange(nw).repeat(nb))
            came_from = gbs._vert_ladder_pass(
                -self.COST * table, table > 0, np.ones(table.shape, bool), dbeta,
                np.log(rng.random(dbeta.shape)), np, places=places if factor else None)[0]
            held = np.take_along_axis(table, came_from, axis=1).reshape(held.shape)
            if factor:
                np.testing.assert_array_equal(places.n, held.sum(axis=1).T)
            if proposal >= 20:
                total.append(held.sum(axis=1).mean(axis=0))
        return np.mean(total, axis=0)

    def test_births_deaths_and_swaps_agree(self):
        exact = self.PLACES / (1 + np.exp(self.BETAS * self.COST))
        np.testing.assert_allclose(self._sources_per_rung(factor=True), exact, atol=0.12)
        # without the factor the rungs become more alike
        self.assertLess(self._sources_per_rung(factor=False)[0], exact[0] - 0.5)


class FitTest(unittest.TestCase):
    """Three days of galactic binaries with the schedule of the long runs, on the CPU.

    Births and deaths staged by the scheduler (``GB_RJ_DIRECT_BATCH=0``), a buffer for two ladders,
    vertical swaps through all rungs. There are six places per rung and walker, and the hot rungs
    fill half of them: without the factor a swap soon puts a seventh source on a rung, and the run
    stops when the sources are written back.
    """

    PLACES, NTEMPS, WALKERS, ROWS, SEED = 6, 7, 2, 8, 1
    ENV = dict(
        USE_GPU="0", GB_DEBUG="0", DATA_BAND_LAYERS="8", GB_SUBBAND_DIVISOR="8", GB_BAND_UNIT_STRIDE="9",
        GB_CAP_DIVISOR="1", GB_CAP_STAGGER="1", GB_LEAF_CAP_START="", GB_OPT_SNR_LIMIT="0",
        GB_RJ_DIRECT_BATCH="0", GB_RJ_GROUPED_INMODEL="1", GB_PE_RJ_REPLACE="0", GB_RJ_PHASE_MAXIMIZE="0",
        GB_TEMPER_VERTICAL="1", GB_TEMPER_ALL_RUNGS="1", GB_TEMPER_VERTICAL_AT_REFIT="1",
        GB_TEMPER_CELL_ORDER="band", GB_RUN_FANCY_TEMPERING="0", GB_SIGHET_REFRESH_EVERY="25",
        GB_INMODEL_REPEATS_NEWBORN="30", GB_INMODEL_REPEATS_SURVIVOR="25", GB_START_FACTOR="0",
        GB_RJ_FLIP_FRACTION="1", GB_INMODEL_PROPOSAL="observable", GB_INMODEL_OBSERVABLE_EIGEN="axis",
        GB_CHOL_CACHE="1", SIGHET_INFOMAT="1", SIGHET_INFOMAT_ENGINE="lookup", GB_INDEX_ASSERTS="1")

    @classmethod
    def setUpClass(cls):
        cls.lines, cls.sources, cls.tried = [], [], []
        cls.enterClassContext(mock.patch.dict(os.environ, cls.ENV))
        cls.enterClassContext(mock.patch("lisatools.detector.LINEAR_INTERP_TIMESTEP", 600.0))     # memory
        write_back = gbs.GBSpecialBase._write_back_state

        def visited(self, state, sorter):
            """Which rows of the open bands had a birth or a death tried."""
            inside = (sorter.band_inds > 0) & (sorter.band_inds < self.num_bands - 1)
            cls.tried.append((int(inside.sum()), int((inside & sorter.has_run_rj).sum())))
            return write_back(self, state, sorter)

        cls.enterClassContext(mock.patch.object(gbs.GBSpecialBase, "_write_back_state", visited))
        handler = logging.Handler(level=logging.INFO)
        handler.emit = lambda record: cls.lines.append((record.levelname, record.getMessage()))
        log = logging.getLogger(LOG)
        log.addHandler(handler)
        cls.addClassCleanup(log.removeHandler, handler)
        cls.addClassCleanup(log.setLevel, log.level)
        with tempfile.TemporaryDirectory() as folder:
            fit = cls._fit(folder)
            log.setLevel(logging.INFO)
            for _, state in fit.sample(store=False):
                cls.sources.append(np.array(state.sub_states["gb"].branch.inds).sum(axis=-1))

    @classmethod
    def _fit(cls, folder):
        from lisatools.globalfit.moves import Move
        from lisatools.globalfit.recipe import Recipe, Stage
        from lisatools.globalfit.stock.erebor.gb import build_gb_wdm_comp, build_sighet_engine
        from lisatools.globalfit.stock.erebor.variants.gb_no_fg import GBNoForegroundGlobalFit

        fit = GBNoForegroundGlobalFit(debug=True, nwalkers=cls.WALKERS, data_mode="synthetic",
                                      file_store_dir=folder + os.sep, make_diagnostic_plots=False)
        g, gb = fit.general, fit.gb
        g.num_iterations, g.random_seed, g.fixed_psd_params = cls.ROWS, cls.SEED, [15e-12, 3e-15]
        g.gb_injection_params = [[2e-22, 7.45e-3, 1e-16, 0.0, 1.0, 1.2, 0.9, 1.0, 0.3],
                                 [3e-22, 7.55e-3, 1e-16, 0.0, 2.0, 0.6, 0.4, 3.0, -0.3]]
        gb.ntemps, gb.betas = cls.NTEMPS, np.array([1, 0.3, 0.1, 0.03, 0.01, 1e-3, 1e-5])
        gb.nleaves_max, gb.n_subbands, gb.num_repeat_proposals = cls.PLACES, 2 * cls.NTEMPS, 25
        gb.likelihood = gb.sighet_ref_build = gb.sighet_anchor_engine = "lookup"
        gb.sighet_inmodel = True
        fit.recipe = Recipe([Stage(name="gb_pe", kind="pe", moves=[Move("rj_prior_pe", branch="gb")])])
        fit.build()
        info = fit.source_info["gb"]
        info.gb_wdm_comp = build_sighet_engine(
            info, build_gb_wdm_comp(info, fit.general_info, branch="gb"), branch="gb")
        return fit

    def test_no_rung_gets_more_sources_than_places(self):
        self.assertEqual(len(self.sources), self.ROWS)
        self.assertLessEqual(np.max(self.sources), self.PLACES)
        self.assertGreater(np.mean(self.sources[-4:]), 1.5)              # and there are many of them

    def test_every_place_is_tried_once(self):
        """The factor rests on this: births and deaths have the same chance, here one try per place."""
        self.assertEqual(len(self.tried), self.ROWS)
        for rows, tried in self.tried:
            self.assertGreater(rows, 0)
            self.assertEqual(tried, rows)

    def test_the_credited_likelihood_does_not_have_the_factor(self):
        """Per group of bands: the credited change against the change of the residual."""
        found = [float(m.split(" max ")[1].split()[0]) for _, m in self.lines
                 if m.startswith("[GB_ORTHO_LL") and " max " in m]
        self.assertGreater(len(found), 5 * self.ROWS)
        self.assertLess(max(found), 0.2)

    def test_there_are_swaps(self):
        swaps = [m for _, m in self.lines if m.startswith("[GB_VERT")]
        self.assertGreater(sum(int(m.split("accepted ")[1].split()[0]) for m in swaps), 50)


class PermutedFitTest(FitTest):
    """The same with the swaps of the stock fits, between permuted walkers (``run_tempering``)."""

    ROWS, SEED = 4, 2
    ENV = dict(FitTest.ENV, GB_TEMPER_VERTICAL="0", GB_TEMPER_ALL_RUNGS="0", GB_RUN_FANCY_TEMPERING="1")

    @classmethod
    def setUpClass(cls):
        cls.moved, move = 0, gbs._FreePlaces.move

        def counted(self, moved, cold, hot):
            cls.moved += int(np.abs(moved).sum())
            move(self, moved, cold, hot)

        with mock.patch.object(gbs._FreePlaces, "move", counted):
            super().setUpClass()

    def test_there_are_swaps(self):
        self.assertGreater(self.moved, 20)


if __name__ == "__main__":
    unittest.main()

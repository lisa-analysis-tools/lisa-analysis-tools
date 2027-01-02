"""The moves of a real fit give the two-group prior back when the data do not count.

Three days of synthetic data and an infinite temperature (beta 1e-10): births and
deaths, the in-model steps between them, the step between the groups and the
ridge move must leave the shares, the chirp masses and the ratios of the prior.
"""

import logging
import os
import re
import shutil
import tempfile
import unittest
from unittest import mock

import numpy as np

from lisatools.sampling.gb_two_groups import two_group_prior


class RecoveryTest(unittest.TestCase):

    ENV = dict(
        GB_TWO_GROUP_PRIOR="1", GB_USE_GALAXY_PRIOR="1", DATA_BAND_LAYERS="8", GB_DEBUG="0", USE_GPU="0",
        GB_SUBBAND_DIVISOR="8", GB_BAND_UNIT_STRIDE="9", GB_CAP_DIVISOR="1", GB_CAP_STAGGER="1",
        GB_INMODEL_PROPOSAL="observable", GB_INMODEL_OBSERVABLE_EIGEN="axis", GB_CHOL_CACHE="1",
        GB_INFOMAT_PER_BLOCK="1", SIGHET_INFOMAT_ENGINE="lookup", GB_RJ_GROUPED_INMODEL="1",
        GB_INMODEL_REPEATS_NEWBORN="25", GB_INMODEL_REPEATS_SURVIVOR="25", GB_PE_RJ_REPLACE="0",
        GB_OPT_SNR_LIMIT="0", GB_LEAF_CAP_START="", GB_SIGHET_TRUST_PHASE_C="0", GB_RJ_PHASE_MAXIMIZE="0",
        # No exchange between the chains: _assertChainsGive takes them as independent. With exchange in
        # every iteration (the default since January 2027) its error is half the scatter between seeds.
        GB_RUN_FANCY_TEMPERING="0")
    WALKERS, ROWS, BURN = 4, 6, 2

    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.mkdtemp()
        cls.addClassCleanup(shutil.rmtree, cls.folder, True)
        env = mock.patch.dict(os.environ, cls.ENV)
        env.start()
        cls.addClassCleanup(env.stop)
        coarse = mock.patch("lisatools.detector.LINEAR_INTERP_TIMESTEP", 600.0)      # memory
        coarse.start()
        cls.addClassCleanup(coarse.stop)
        cls.groups = []                       # of every binary: chain, chirp mass, ratio
        cls.lines = []
        handler = logging.Handler(level=logging.INFO)
        handler.emit = lambda record: cls.lines.append(record.getMessage())
        log = logging.getLogger("lisatools.globalfit.moves.gbspecialstretch")
        log.addHandler(handler)
        cls.addClassCleanup(log.removeHandler, handler)
        cls.addClassCleanup(log.setLevel, log.level)
        fit = cls._fit()
        log.setLevel(logging.INFO)
        for i, (_, state) in enumerate(fit.sample(store=True)):
            if i < cls.BURN:
                continue
            branch = state.sub_states["gb"].branch
            alive, x = np.array(branch.inds), np.array(branch.coords)
            chain = np.arange(alive[..., 0].size).reshape(alive.shape[:2])
            cls.groups.append(np.column_stack([
                np.broadcast_to(chain[..., None], alive.shape)[alive], x[alive][:, [2, 8]]]))
        cls.groups = np.concatenate(cls.groups)
        cls.prior = fit.source_info["gb"].priors["gb"]

    @classmethod
    def _fit(cls):
        from lisatools.globalfit.moves import Move
        from lisatools.globalfit.recipe import Recipe, Stage
        from lisatools.globalfit.stock.erebor.gb import build_gb_wdm_comp, build_sighet_engine
        from lisatools.globalfit.stock.erebor.variants.gb_no_fg import GBNoForegroundGlobalFit

        fit = GBNoForegroundGlobalFit(debug=True, nwalkers=cls.WALKERS, data_mode="synthetic",
                                file_store_dir=cls.folder + os.sep, make_diagnostic_plots=False)
        g, gb = fit.general, fit.gb
        g.num_iterations, g.random_seed, g.fixed_psd_params = cls.ROWS, 1, [15e-12, 3e-15]
        g.gb_injection_params = [[6e-22, 7.5e-3, 5e-16, 0.0, 1.0, 1.2, 0.9, 1.0, 0.3]]
        gb.ntemps, gb.betas, gb.num_repeat_proposals = 2, np.array([1e-10, 5e-11]), 25
        gb.likelihood = gb.sighet_ref_build = gb.sighet_anchor_engine = "lookup"
        gb.sighet_inmodel = True
        fit.recipe = Recipe([Stage(name="gb_pe", kind="pe", moves=[
            Move("rj_prior_pe", branch="gb"), Move("gb_ridge_gibbs", branch="gb")])])
        fit.build()
        info = fit.source_info["gb"]
        info.gb_wdm_comp = build_sighet_engine(
            info, build_gb_wdm_comp(info, fit.general_info, branch="gb"), branch="gb")
        return fit

    def _assertChainsGive(self, function, want):
        """The mean over the chains, with the scatter of the chains as its error."""
        chains = [function(self.groups[self.groups[:, 0] == c]) for c in np.unique(self.groups[:, 0])]
        self.assertGreater(len(chains), 6)
        error = np.std(chains, ddof=1) / np.sqrt(len(chains))
        self.assertLess(abs(np.mean(chains) - want), 4 * error)
        self.assertLess(error, 0.05)

    def test_the_shares_and_the_masses_come_back(self):
        falls = self.groups[:, 2] < -0.5
        self.assertGreater(len(falls), 500)
        self.assertTrue(np.isfinite(two_group_prior(self.prior).logpdf_mass_ratio(*self.groups[:, 1:].T)).all())
        self._assertChainsGive(lambda x: (x[:, 2] < -0.5).mean(), 0.5)
        self._assertChainsGive(lambda x: x[x[:, 2] > -0.5, 1].mean(), 0.55)
        self._assertChainsGive(lambda x: x[x[:, 2] < -0.5, 1].mean(), 0.2)

    def test_the_step_between_the_groups_is_taken_and_reported(self):
        """In a fifth of the in-model steps; the log has its share of accepted steps."""
        (accepted, proposed), (_, others) = (np.sum([[int(v) for v in found] for line in self.lines for found in re.findall(
            kind + r": cold \d+/\d+ \([\d.]+\) all (\d+)/(\d+)", line)], axis=0) for kind in ("two_groups", "obs_basis"))
        self.assertGreater(accepted / proposed, 0.2)
        self.assertAlmostEqual(proposed / (proposed + others), 0.2, delta=0.07)

    def test_the_store_wants_the_same_prior(self):
        with mock.patch.dict(os.environ, GB_TWO_GROUP_PRIOR="0"):
            with self.assertRaisesRegex(ValueError, "it was made with the two-group prior"):
                next(iter(self._fit().sample(iterations=1, store=True)))


if __name__ == "__main__":
    unittest.main()

"""The uniform priors count in the width of an in-model step (GB and VGB).

The in-model step takes its widths from the information matrix of the source.
Below about 3 mHz the data measure the frequency derivative of a galactic
binary worse than its prior box is wide. A step with the width of the
likelihood alone then ends outside the box nearly every time. The matrix
therefore has the information of the uniform priors added, 12 / width**2 per
parameter.

``PriorInformationTest`` checks which priors enter, on the containers the stock
fits build. ``RealStepTest`` runs the real in-model move on one binary, through
the factor cache and with the settings of the long runs, and asks for the share
of accepted steps.
"""

import contextlib
import os
import shutil
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

from lisatools.globalfit.moves import gb_chol_cache
from lisatools.globalfit.moves.gbspecialstretch import (
    GBSpecialBase,
    GBSpecialRJPriorMove,
    GBSpecialStretchMove,
    VGBSpecialStretchMove,
)

GB_BASIS = ["dist", "f0", "Mc", "phi0", "cos_iota", "psi", "alpha", "sin_delta",
            "fdot_astro_ratio"]


class PriorInformationTest(unittest.TestCase):

    @staticmethod
    def _information(priors, ndim, dist_col, branch="gb"):
        move = SimpleNamespace(xp=np, branch_name=branch, _dist_col=dist_col,
                               gpu_priors={branch: priors})
        return GBSpecialBase._prior_information(move, ndim)

    def test_the_stock_priors_of_the_galactic_binaries(self):
        """Keyed by name, two joint priors, columns put in place afterwards."""
        from eryn.priors import ProbDistContainer, UniformDistribution as U

        joint_sky = ProbDistContainer({0: U(0.001, 40.0), 1: U(0.0, 2 * np.pi), 2: U(-1.0, 1.0)})
        joint_mass = ProbDistContainer({0: U(0.5, 22.0), 1: U(0.001, 1.0)})
        priors = ProbDistContainer({
            ("dist", "alpha", "sin_delta"): joint_sky, ("f0", "Mc"): joint_mass,
            "phi0": U(0.0, 2 * np.pi), "cos_iota": U(-1.0, 1.0), "psi": U(0.0, np.pi),
            "fdot_astro_ratio": U(-5.0, 5.0)})
        priors.reset_key_order(GB_BASIS)
        got = dict(zip(GB_BASIS, self._information(priors, 9, dist_col=0)))
        want = dict.fromkeys(GB_BASIS, 0.0)
        want.update(phi0=12 / (2 * np.pi) ** 2, cos_iota=3.0, psi=12 / np.pi**2,
                    fdot_astro_ratio=0.12)
        for name in GB_BASIS:
            self.assertAlmostEqual(got[name], want[name], places=12, msg=name)

    def test_a_uniform_prior_of_the_distance_is_left_out(self):
        from eryn.priors import ProbDistContainer, UniformDistribution as U

        priors = ProbDistContainer({0: U(0.0, 40.0), 1: U(0.0, 2.0), 2: U(-5.0, 5.0)})
        np.testing.assert_allclose(
            self._information(priors, 3, dist_col=0, branch="vgb"), [0.0, 3.0, 0.12])
        np.testing.assert_allclose(
            self._information(priors, 3, dist_col=None, branch="vgb"), [12 / 1600, 3.0, 0.12])

    def test_every_move_of_a_branch_has_the_same_value(self):
        """The moves of a branch share the factor cache."""
        for cls in (GBSpecialBase, GBSpecialStretchMove, GBSpecialRJPriorMove,
                    VGBSpecialStretchMove):
            self.assertTrue(cls.infomat_add_prior, cls.__name__)


class RealStepTest(unittest.TestCase):
    """One binary, 30 days, fixed noise, only the in-model move, two temperatures.

    At 3 mHz and SNR 17 the frequency derivative is measured to about 100 times
    the width of its prior box, as for a binary near 1 mHz after nine months.
    """

    #: the step, the matrix and the cache of the long runs; no early stop
    ENV = dict(
        GB_INMODEL_PROPOSAL="observable", GB_INMODEL_OBSERVABLE_EIGEN="axis",
        GB_INMODEL_OBSERVABLE_JUMP="1.5", GB_CHOL_CACHE="1", GB_CHOL_CACHE_EVERY="3",
        GB_INFOMAT_PER_BLOCK="1", SIGHET_INFOMAT_ENGINE="lookup", GB_INMODEL_CONVERGE="off",
        GB_INMODEL_GROUP="0", GB_LEAF_CAP_START="", GB_START_FACTOR="0",
        GB_OPT_SNR_LIMIT_SEARCH="5.0")
    F0, PROPOSES, REPEATS, WALKERS = 3.0e-3, 5, 25, 4

    @classmethod
    @contextlib.contextmanager
    def _fit(cls):
        from lisatools.globalfit.moves import Move
        from lisatools.globalfit.recipe import Recipe, Stage
        from lisatools.globalfit.stock import erebor
        from lisatools.globalfit.stock.erebor.gb import build_gb_wdm_comp, build_sighet_engine
        from lisatools.globalfit.stock.erebor.transforms import make_gb_transform_container

        convert = make_gb_transform_container(
            use_chirp_mass=True, use_fdot_astro=True, use_distance=True)
        source = dict(dist=0.72, f0=cls.F0 * 1e3, Mc=0.25, phi0=1.0, cos_iota=0.6, psi=0.7,
                      alpha=2.1, sin_delta=0.3, fdot_astro_ratio=0.0)
        source = np.array([[source[name] for name in convert.input_basis]])
        layer = 1.0 / (2 * 180 * 20.0)
        k = int(cls.F0 / layer)
        root = tempfile.mkdtemp()
        try:
            with mock.patch.dict(os.environ, cls.ENV), \
                    mock.patch.dict(gb_chol_cache._CHOL_CACHES, clear=True), \
                    mock.patch("lisatools.detector.LINEAR_INTERP_TIMESTEP", 600.0):  # memory
                fit = erebor.gb_no_fg(data_mode="synthetic", file_store_dir=root + os.sep)
                g, gb = fit.general, fit.gb
                g.nf, g.nt, g.dt, g.edge_crop_wavelets = 180, 720, 20.0, 20
                g.min_freq, g.max_freq = (k - 3.99) * layer, (k + 5.99) * layer
                g.nwalkers, g.num_iterations, g.random_seed = cls.WALKERS, cls.PROPOSES, 11
                g.fixed_psd_params = [15e-12, 3e-15]
                g.gb_injection_params = np.asarray(convert.both_transforms(source))
                gb.min_freq, gb.max_freq = (k - 2) * layer, (k + 3) * layer
                gb.mode, gb.search_in_model = "search", True
                gb.search_prior_removal = gb.search_rj_replace = False
                gb.ntemps, gb.betas, gb.nleaves_max = 2, np.array([1.0, 0.7]), 2
                gb.num_repeat_proposals = cls.REPEATS
                gb.likelihood = gb.sighet_ref_build = gb.sighet_anchor_engine = "lookup"
                gb.sighet_inmodel = True
                fit.recipe = Recipe([Stage(
                    name="gb_pe", kind="pe", moves=[Move("in_model", branch="gb")],
                    combine_kwargs=dict(share_temperature_control=False))])
                fit.build()
                info = fit.source_info["gb"]
                info.injection = source
                info.gb_wdm_comp = build_sighet_engine(
                    info, build_gb_wdm_comp(info, fit.general_info, branch="gb"), branch="gb")
                yield fit
        finally:
            shutil.rmtree(root, ignore_errors=True)

    def test_the_binary_accepts_a_good_share_of_its_steps(self):
        """At least 45 % at both temperatures.

        With the width of the likelihood alone it was 0.21 to 0.28 here (three
        seeds of 500 steps per temperature), with the priors 0.66 to 0.72 (five).
        """
        with self._fit() as fit:
            for _, state in fit.sample(store=False):
                pass
            sub = state.sub_states["gb"]
            cache, = gb_chol_cache._CHOL_CACHES.values()
            self.assertFalse(cache.disabled)
            self.assertEqual(sum(t.n for t in cache.tables.values()), 2 * self.WALKERS)
        proposed = np.array(sub.band_info["band_num_proposed"]).sum(axis=0)
        accepted = np.array(sub.band_info["band_num_accepted"]).sum(axis=0)
        np.testing.assert_array_equal(
            proposed, self.PROPOSES * self.REPEATS * self.WALKERS)
        self.assertGreater((accepted / proposed).min(), 0.45, accepted / proposed)
        # the data hold no noise; there <d|h> / sqrt(<h|h>) is 16.7, and a walker is about 1 away
        np.testing.assert_allclose(np.sqrt(np.array(sub.h_h)[:, 0]), 16.7, atol=5.0)


if __name__ == "__main__":
    unittest.main()

"""An in-model block that may not leave a region around the source must still sample the posterior.

The signal heterodyne is trusted within a region in ln A, f0 and fdot. If the
region is centred on the source where the block starts, a block samples the
posterior times the probability inside the region, and what comes out is too
narrow. With a centre that is uniform in the region around the source it is exact.

``RuleTest`` uses the function of the move with a small sampler of its own, in the
three parameters of the region and with swaps of temperatures inside the block.
``RealMoveTest`` runs the in-model move of a fit where the exact answer is known:
at infinite temperature the ratio of the frequency derivative has its prior.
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
from lisatools.globalfit.moves.gbspecialstretch import GBSpecialBase, GBSpecialStretchMove
from lisatools.sampling.gb_observable_basis import fdot_gr

TOBS = 2.3e7


def region(dlna=0.6, dphase=8.0):
    """The function of the move, on an object that has only what it reads."""
    move = SimpleNamespace(xp=np, sighet_trust_dlna=dlna, sighet_trust_dphase_max=dphase)
    return lambda state: GBSpecialBase._sighet_gate_around(move, state, TOBS), (dlna, dphase)


def inside(state, centre, size):
    """The test of the repeat loop."""
    drift = 2 * np.pi * abs(state[1] - centre[1]) * TOBS + np.pi * abs(state[2] - centre[2]) * TOBS ** 2
    return (abs(np.log(state[0] / centre[0])) <= size[0]) & (drift <= size[1])


class RuleTest(unittest.TestCase):

    def setUp(self):
        np.random.seed(3)

    def test_the_centre_is_uniform_and_the_source_is_inside(self):
        """The same distances for a loud and a faint source at any place."""
        around, size = region()
        for amp, f0, fdot in ((1e-22, 5e-3, 1e-15), (3e-20, 2e-2, -4e-13)):
            state = tuple(np.full(40000, v) for v in (amp, f0, fdot))
            centre = around(state)
            self.assertTrue(inside(state, centre, size).all())
            x = np.log(centre[0] / amp) / size[0]
            y = 2 * np.pi * (centre[1] - f0) * TOBS / size[1]
            z = np.pi * (centre[2] - fdot) * TOBS ** 2 / size[1]
            self.assertAlmostEqual(np.mean(x ** 2), 1 / 3, delta=0.01)          # uniform in -1 .. 1
            self.assertAlmostEqual(np.mean(abs(y) + abs(z) < 0.5), 0.25, delta=0.01)
            for a, b in ((x, y), (x, z), (y, z)):
                self.assertAlmostEqual(np.corrcoef(a, b)[0, 1], 0.0, delta=0.02)

    @staticmethod
    def sample(rule, n=6000, blocks=60, repeats=12):
        """Widths of the three parameters at two temperatures.

        The posterior is a Gaussian in which f0 and fdot go against each other.
        Within a block a source and its region change the temperature together, as
        in the move.
        """
        around, size = region()
        rng = np.random.default_rng(4)
        width = np.array([0.4, 1.0, 1.0])               # ln A, 2 pi f0 T / 4, pi fdot T^2 / 4
        cov = np.outer(width, width) * np.array([[1, 0.3, 0], [0.3, 1, -0.7], [0, -0.7, 1]])
        inverse = np.linalg.inv(cov)

        def physical(x):
            return (1e-22 * np.exp(x[..., 0]), 5e-3 + 4 * x[..., 1] / (2 * np.pi * TOBS),
                    4 * x[..., 2] / (np.pi * TOBS ** 2))

        def log_l(x):
            return -0.5 * np.einsum("...i,ij,...j->...", x, inverse, x)

        beta = np.array([1.0, 0.4])[:, None] * np.ones((2, n))
        x = np.stack([rng.multivariate_normal(np.zeros(3), cov / b, n) for b in (1.0, 0.4)])
        seen = [[], []]
        for block in range(blocks):
            centre = physical(x)
            if rule == "random":
                centre = tuple(np.reshape(c, (2, n)) for c in around(tuple(p.ravel() for p in centre)))
            for step in range(repeats):
                new = x + 0.9 * width / np.sqrt(beta)[..., None] * rng.standard_normal(x.shape)
                ok = np.log(rng.random((2, n))) < beta * (log_l(new) - log_l(x))
                x = np.where((ok & inside(physical(new), centre, size))[..., None], new, x)
                if step % 4 == 3:
                    swap = np.log(rng.random(n)) < (beta[0] - beta[1]) * (log_l(x[1]) - log_l(x[0]))
                    beta = np.where(swap, beta[::-1], beta)
            if block >= 20:
                for k, b in enumerate((1.0, 0.4)):
                    seen[k].append(np.sqrt(np.mean(x[beta == b] ** 2, axis=0)) * np.sqrt(b) / width)
        return np.mean(seen, axis=1)

    def test_a_random_centre_keeps_the_posterior(self):
        np.testing.assert_allclose(self.sample("random"), 1.0, atol=0.01)

    def test_the_source_as_the_centre_makes_it_narrow(self):
        """Which shows that the test above can fail."""
        self.assertLess(self.sample("start").max(), 0.97)


class RealMoveTest(unittest.TestCase):
    """The ratio of the frequency derivative of one binary, uniform between -5 and 5.

    The region has the size of half that box, 0.16 rad for 30 days at 5 mHz. There the
    wrong centre does most: at the ends of the box half of the region is outside. The
    loop of the block is the real one; every step changes this ratio only.
    """

    ENV = dict(
        GB_INMODEL_PROPOSAL="observable", GB_INMODEL_OBSERVABLE_EIGEN="axis", GB_INMODEL_OBSERVABLE_JUMP="1.5",
        GB_CHOL_CACHE="1", GB_CHOL_CACHE_EVERY="3", GB_INFOMAT_PER_BLOCK="1", SIGHET_INFOMAT_ENGINE="lookup",
        GB_INMODEL_CONVERGE="off", GB_INMODEL_GROUP="0", GB_LEAF_CAP_START="", GB_START_FACTOR="0",
        GB_OPT_SNR_LIMIT_SEARCH="0", GB_OPT_SNR_LIMIT_SEARCH_COARSE="0",
        GB_OPT_SNR_LIMIT_SEARCH_FINE="0", GB_USE_GALAXY_PRIOR="0", SIGHET_N_CP="48",
        GB_SIGHET_REFRESH_EVERY="20", GB_SIGHET_REFRESH_DPHASE="0", GB_SIGHET_REFRESH_MIN_BETA="0", GB_SIGHET_TRUST_PHASE_C="49",
        GB_SIGHET_TRUST_DPHASE="0.16", GB_SIGHET_TRUST_DPHASE_MAX="0.16")
    F0, WALKERS, ROWS, REPEATS = 5.0e-3, 40, 8, 40        # a second region after 20 steps

    @classmethod
    @contextlib.contextmanager
    def _fit(cls, center):
        from lisatools.globalfit.moves import Move
        from lisatools.globalfit.recipe import Recipe, Stage
        from lisatools.globalfit.stock.erebor.gb import build_gb_wdm_comp, build_sighet_engine
        from lisatools.globalfit.stock.erebor.transforms import make_gb_transform_container
        from lisatools.globalfit.stock.erebor.variants.gb_no_fg import GBNoForegroundGlobalFit

        convert = make_gb_transform_container(use_chirp_mass=True, use_fdot_astro=True, use_distance=True)
        source = np.array([[8.0, cls.F0 * 1e3, 0.55, 1.0, 0.6, 0.7, 2.1, 0.3, 0.0]])
        layer = 1.0 / (2 * 180 * 20.0)
        k = int(cls.F0 / layer)
        root = tempfile.mkdtemp()
        try:
            with mock.patch.dict(os.environ, cls.ENV), \
                    mock.patch.dict(gb_chol_cache._CHOL_CACHES, clear=True), \
                    mock.patch("lisatools.detector.LINEAR_INTERP_TIMESTEP", 600.0):  # memory
                fit = GBNoForegroundGlobalFit(data_mode="synthetic", file_store_dir=root + os.sep)
                g, gb = fit.general, fit.gb
                g.nf, g.nt, g.dt, g.edge_crop_wavelets = 180, 720, 20.0, 20
                g.min_freq, g.max_freq = (k - 3.99) * layer, (k + 5.99) * layer
                g.nwalkers, g.num_iterations, g.random_seed = cls.WALKERS, cls.ROWS, 11
                g.fixed_psd_params = [15e-12, 3e-15]       # SNR 3: the steps are as long as the prior is wide
                g.gb_injection_params = np.asarray(convert.both_transforms(source))
                gb.min_freq, gb.max_freq = (k - 2) * layer, (k + 3) * layer
                gb.mode, gb.search_in_model = "search", True
                gb.search_prior_removal = gb.search_rj_replace = False
                gb.ntemps, gb.betas, gb.nleaves_max = 2, np.array([1e-10, 5e-11]), 2
                gb.num_repeat_proposals, gb.sighet_gate_center = cls.REPEATS, center
                gb.likelihood = gb.sighet_ref_build = gb.sighet_anchor_engine = "lookup"
                gb.sighet_inmodel = True
                fit.recipe = Recipe([Stage(name="gb_pe", kind="pe", moves=[Move("in_model", branch="gb")],
                                           combine_kwargs=dict(share_temperature_control=False))])
                fit.build()
                info = fit.source_info["gb"]
                info.injection = source
                info.gb_wdm_comp = build_sighet_engine(
                    info, build_gb_wdm_comp(info, fit.general_info, branch="gb"), branch="gb")
                yield fit
        finally:
            shutil.rmtree(root, ignore_errors=True)

    @staticmethod
    def _step(move, coords, *_):
        """The ratio alone, at the same frequency in the middle of the data."""
        new = coords.copy()
        new[:, 8] += 4.0 * np.random.standard_normal(len(new))
        fdot = fdot_gr(coords[:, 1] * 1e-3, coords[:, 2]) * (new[:, 8] - coords[:, 8])
        new[:, 1] -= 0.5e3 / move.df * fdot
        return new, np.zeros(len(new))

    def _width(self, center):
        """Against that of the prior, and how many centres were drawn for each source and row."""
        around = GBSpecialBase._sighet_gate_around
        with mock.patch.object(GBSpecialStretchMove, "in_model_proposal", self._step), \
                mock.patch.object(GBSpecialBase, "_sighet_gate_around", autospec=True, side_effect=around) as drawn, \
                self._fit(center) as fit:
            rows = [np.array(state.sub_states["gb"].branch.coords[:, :, 0, 8])
                    for _, state in fit.sample(store=False)]
        regions = sum(len(call.args[1][0]) for call in drawn.call_args_list) / (self.ROWS * self.WALKERS * 2)
        return np.sqrt(np.mean(np.square(rows[1:])) * 12) / 10, regions

    def test_the_prior_comes_back(self):
        """Its width is 10 / sqrt(12). With the source as the centre it is 8.5 % less."""
        found = {center: self._width(center) for center in ("random", "start")}
        self.assertAlmostEqual(found["random"][0], 1.0, delta=0.05, msg=str(found))
        self.assertLess(found["start"][0], 0.97, found)
        # one at the start and one with the new reference after 20 steps, for every source
        self.assertEqual((found["random"][1], found["start"][1]), (2.0, 0.0))

    def test_the_setting(self):
        with self.assertRaisesRegex(ValueError, "'random' or 'start'"):
            with self._fit("middle") as fit:
                next(iter(fit.sample(store=False)))


if __name__ == "__main__":
    unittest.main()

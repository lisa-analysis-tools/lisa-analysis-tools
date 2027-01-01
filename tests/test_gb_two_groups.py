"""The two-group prior of the galactic binaries (detached, mass-transferring).

Everything here runs without a likelihood. The density, the draws, the chirp mass
at a fixed frequency derivative, the step between the groups, the ridge move and
the two kinds of birth must describe one and the same prior. The moves of a real
fit are in ``test_gb_two_groups_fit.py``.
"""

import pickle
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
from scipy import stats

from lisatools.sampling.gb_observable_basis import fdot_axis_bounds, fdot_gr
from lisatools.sampling.gb_two_groups import TwoGroupPrior, two_group_prior, without_groups

BASIS = ["dist", "f0", "Mc", "phi0", "cos_iota", "psi", "alpha", "sin_delta", "fdot_astro_ratio"]
TOBS = 2.3328e7
DIST = (0.001, 40.0)


def container(groups, dist_lims=DIST):
    from eryn.priors import ProbDistContainer, UniformDistribution as U

    priors = ProbDistContainer({
        ("f0", "Mc", "fdot_astro_ratio"): groups, "dist": U(*dist_lims),
        "phi0": U(0.0, 2 * np.pi), "cos_iota": U(-1.0, 1.0), "psi": U(0.0, np.pi),
        "alpha": U(0.0, 2 * np.pi), "sin_delta": U(-1.0, 1.0)})
    priors.reset_key_order(BASIS)
    return priors


def metropolis(rows, new, log_alpha, rng):
    accept = np.log(rng.random(len(rows))) < log_alpha
    return np.where(accept[:, None], new, rows), accept


class TwoGroupTest(unittest.TestCase):

    def assertSameSamples(self, a, b, columns=(0, 1, 2, 8), low=1e-3):
        for col in columns:
            p = stats.ks_2samp(a[:, col], b[:, col]).pvalue
            self.assertGreater(p, low, BASIS[col])
        share = [(x[:, 8] < -0.5).mean() for x in (a, b)]
        self.assertLess(abs(share[0] - share[1]), 4 * np.sqrt(0.25 * (1 / len(a) + 1 / len(b))))

    def assertDifferentSamples(self, a, b, columns=(0, 1, 2, 8)):
        self.assertLess(min(stats.ks_2samp(a[:, c], b[:, c]).pvalue for c in columns), 1e-6)


class DistributionTest(TwoGroupTest):

    def test_it_is_normalized_over_the_box_of_the_run(self):
        """The ranges of the groups are cut to the box; the upper end here is 0.6."""
        prior = TwoGroupPrior((0.5, 22.0), (0.001, 0.6), 4.0, transferring_share=0.3)
        self.assertEqual(prior.detached_mc_lims, (0.1, 0.6))
        self.assertEqual(prior.mc_lims, (0.05, 0.6))
        f0 = np.geomspace(0.5, 22.0, 4001)
        rows = np.column_stack([f0, np.full_like(f0, 0.3), np.zeros_like(f0)])
        of_f0 = np.exp(prior.logpdf(rows) - prior.logpdf_mass_ratio(rows[:, 1], rows[:, 2]))
        self.assertAlmostEqual(np.trapezoid(of_f0, f0), 1.0, places=5)

        def mass(mc_range, ratio_range, n=1200):
            mc, ratio = (np.linspace(a, b, n + 1)[:-1] + (b - a) / n / 2 for a, b in (mc_range, ratio_range))
            grid = np.meshgrid(mc, ratio, indexing="ij")
            density = np.exp(prior.logpdf_mass_ratio(*(g.ravel() for g in grid)))
            return density.sum() * (mc[1] - mc[0]) * (ratio[1] - ratio[0])

        self.assertAlmostEqual(mass((0.0, 0.7), (-0.21, 0.21)), 0.7, places=2)
        self.assertAlmostEqual(mass((0.0, 0.7), (-4.1, -0.9)), 0.3, places=2)
        self.assertEqual(mass((0.0, 0.7), (-0.99, -0.21), 50) + mass((0.0, 0.7), (0.21, 4.0), 50), 0.0)

    def test_the_frequency_is_distributed_as_with_the_prior_without_groups(self):
        from lisatools.sampling.f0_mchirp_prior import F0McGMMSampling

        old = F0McGMMSampling.from_heatmap((0.5, 22.0), (0.001, 1.0), seed=1).rvs(20000)
        new = TwoGroupPrior((0.5, 22.0), seed=2).rvs(20000)
        self.assertGreater(stats.ks_2samp(old[:, 0], new[:, 0]).pvalue, 1e-3)

    def test_the_draws_follow_the_density(self):
        prior = TwoGroupPrior((1.0, 8.0), transferring_share=0.3, seed=3)
        x = prior.rvs((200, 200)).reshape(-1, 3)
        log_p = prior.logpdf(x)
        self.assertTrue(np.isfinite(log_p).all())
        moving = x[:, 2] <= -1.0
        self.assertAlmostEqual(moving.mean(), 0.3, delta=0.01)
        f0 = np.linspace(1.0, 8.0, 5001)
        cdf = np.exp(prior.logpdf(np.column_stack([f0, 0 * f0 + 0.3, 0 * f0]))
                     - prior.logpdf_mass_ratio(np.array([0.3]), np.array([0.0])))
        cdf = np.concatenate([[0.0], np.cumsum(0.5 * (cdf[1:] + cdf[:-1]) * np.diff(f0))])
        for sample, law in (
                (x[:, 0], lambda v: np.interp(v, f0, cdf)),
                (x[~moving, 1], stats.uniform(0.1, 0.9).cdf),
                (x[moving, 1], stats.uniform(0.05, 0.3).cdf),
                (x[~moving, 2], stats.truncnorm(-4, 4, scale=0.05).cdf),
                (x[moving, 2], stats.uniform(-5.0, 4.0).cdf)):
            self.assertGreater(stats.kstest(sample, law).pvalue, 1e-3)

    def test_it_travels_to_another_process(self):
        prior = pickle.loads(pickle.dumps(TwoGroupPrior((1.0, 8.0), seed=3)))
        np.testing.assert_array_equal(prior.rvs(5), TwoGroupPrior((1.0, 8.0), seed=3).rvs(5))

    def test_what_makes_no_sense_is_refused(self):
        for changed, message in ((dict(transferring_share=1.0), "transferring_share"),
                                 (dict(ratio_max=1.0), "no frequency falls"),
                                 (dict(detached_ratio_width=0.3), "detached_ratio_width"),
                                 (dict(mc_lims=(0.4, 1.0)), "transferring_mc_lims has no part"),
                                 (dict(f0_lims_mHz=(3.0, 3.0)), "f0_lims_mHz")):
            with self.assertRaisesRegex(ValueError, message):
                TwoGroupPrior(**{"f0_lims_mHz": (1.0, 8.0), **changed})

    def test_in_a_container(self):
        groups = TwoGroupPrior((1.0, 8.0), seed=3)
        priors = container(groups)
        self.assertIs(two_group_prior(priors), groups)
        x = priors.rvs(1000)
        want = groups.logpdf(x[:, [1, 2, 8]]) - np.log(39.999 * 16 * np.pi ** 3)
        np.testing.assert_allclose(priors.logpdf(x), want, rtol=1e-12)
        plain = without_groups(priors.priors_in)
        self.assertEqual((plain["Mc"].minimum, plain["Mc"].maximum), (0.05, 1.0))
        self.assertEqual(plain["fdot_astro_ratio"].minimum, -5.0)
        self.assertIsNone(two_group_prior(SimpleNamespace(priors_in=plain)))
        self.assertIs(without_groups(plain), plain)


class FixedFdotTest(TwoGroupTest):
    """The chirp mass at a given frequency derivative, which the births use."""

    def test_draws_and_density(self):
        prior, rng, f0 = TwoGroupPrior((1.0, 8.0)), np.random.default_rng(4), np.full(20000, 5e-3)
        for mc, ratio in ((0.3, 0.0), (0.105, 0.1), (0.99, -0.1), (1.0, 0.19),       # rises
                          (0.2, -2.0), (0.07, -4.5), (0.34, -1.01),                  # falls
                          (1.0, 1.0), (0.35, -5.5)):                                 # in no group
            with self.subTest(mc=mc, ratio=ratio):
                fdot = np.full(20000, fdot_gr(5e-3, mc) * (1 + ratio))
                draws = prior.draw_mc(fdot, f0, rng.random(20000))
                self.assertTrue(np.isfinite(prior.logpdf_mc(draws, fdot, f0)).all())
                grid = np.linspace(0.04, 1.01, 20000)
                density = np.exp(prior.logpdf_mc(grid, fdot, f0))
                cdf = np.concatenate([[0], np.cumsum(0.5 * (density[1:] + density[:-1]) * np.diff(grid))])
                self.assertAlmostEqual(cdf[-1], 1.0, delta=0.02)
                self.assertGreater(stats.kstest(draws, lambda v: np.interp(v, grid, cdf)).pvalue, 1e-4)
                made = fdot / fdot_gr(f0, draws) - 1.0
                possible = np.isfinite(prior.logpdf_mass_ratio(draws, made))
                self.assertEqual(possible.all(), ratio not in (1.0, -5.5))
                self.assertEqual(possible.any(), ratio not in (1.0, -5.5))


class StepTest(TwoGroupTest):

    def setUp(self):
        self.prior = container(TwoGroupPrior((3.0, 22.0), seed=5))
        self.groups, self.rng = two_group_prior(self.prior), np.random.default_rng(6)
        np.random.seed(7)

    def uniform(self, n, kind="both"):
        """The random numbers of a step; ``kind``: anew from the prior, near the present value, or both."""
        u = self.rng.random((n, 4))
        if kind != "both":
            u[:, 0] = 0.5 * u[:, 0] + 0.5 * (kind == "near")
        return u

    def test_amplitude_mean_frequency_and_mean_phase_stay(self):
        x = self.prior.rvs(2000)
        new, _ = self.groups.step(x, self.uniform(2000), TOBS)

        def data(rows):
            f0, fdot = rows[:, 1] * 1e-3, fdot_gr(rows[:, 1] * 1e-3, rows[:, 2]) * (1 + rows[:, 8])
            phase = rows[:, 3] + np.pi * f0 * TOBS + np.pi * fdot * TOBS ** 2 / 3    # mean of 2 pi (f0 t + fdot t^2 / 2)
            return f0 + 0.5 * TOBS * fdot, rows[:, 2] ** (5 / 3) * f0 ** (2 / 3) / rows[:, 0], np.exp(1j * phase)

        possible = np.isfinite(self.prior.logpdf(new))
        for old_value, new_value in zip(data(x[possible]), data(new[possible])):
            np.testing.assert_allclose(new_value, old_value, rtol=1e-7)
        np.testing.assert_array_equal(new[:, 4:8], x[:, 4:8])
        self.assertTrue(((new[:, 3] >= 0) & (new[:, 3] < 2 * np.pi)).all())
        self.assertGreater(((x[:, 8] < -0.5) != (new[:, 8] < -0.5)).mean(), 0.25)

    def test_the_factor_is_the_determinant_of_the_step(self):
        """Anew from the prior: old and new pair (Mc, ratio) change places, so what is
        left are the derivatives of the new distance and frequency by the old ones. The
        time is ten times that of the other tests: the frequency's part is small."""
        x, u, tobs = self.prior.rvs(2000), self.uniform(2000, "anew"), 10 * TOBS
        new, factor = self.groups.step(x, u, tobs)
        nudged = x.copy()
        nudged[:, 1] += 1e-3
        slope = (self.groups.step(nudged, u, tobs)[0][:, 1] - new[:, 1]) / 1e-3
        self.assertGreater(np.abs(np.log(slope)).max(), 0.005)
        want = (self.groups.logpdf_mass_ratio(x[:, 2], x[:, 8])
                - self.groups.logpdf_mass_ratio(new[:, 2], new[:, 8])
                + np.log(new[:, 0] / x[:, 0]) + np.log(slope))
        np.testing.assert_allclose(factor, want, atol=2e-5)

    def test_the_prior_stays(self):
        """Without a likelihood; it stays only with the factor."""
        start = self.prior.rvs(20000)
        for kind in ("anew", "near"):
            for keep_factor, check in ((True, self.assertSameSamples), (False, self.assertDifferentSamples)):
                x = start
                for _ in range(20):
                    new, factor = self.groups.step(x, self.uniform(len(x), kind), TOBS)
                    x, accept = metropolis(x, new, self.prior.logpdf(new) - self.prior.logpdf(x)
                                           + keep_factor * factor, self.rng)
                with self.subTest(kind=kind, with_factor=keep_factor):
                    self.assertGreater(accept.mean(), 0.3)
                    check(x, self.prior.rvs(20000))

    def test_the_shares_come_back_from_one_group(self):
        """All start detached, on one place of the prior."""
        prior = container(TwoGroupPrior((4.99, 5.01), transferring_share=0.3), (0.001, 1000.0))
        # at a fixed amplitude the uniform distance favours the heavy: Mc**(5/3)
        weight = [(1 - s) * np.mean(np.linspace(*lims, 10001) ** (5 / 3))
                  for s, lims in ((0.3, (0.1, 1.0)), (0.7, (0.05, 0.35)))]
        for kind, steps in (("anew", 60), ("near", 200)):
            x = np.tile([8.0, 5.0, 0.4, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0], (20000, 1))
            for _ in range(steps):
                new, factor = two_group_prior(prior).step(x, self.uniform(len(x), kind), TOBS)
                x, _ = metropolis(x, new, prior.logpdf(new) - prior.logpdf(x) + factor, self.rng)
            with self.subTest(kind):
                self.assertAlmostEqual((x[:, 8] < -0.5).mean(), weight[1] / sum(weight), delta=0.015)


class RidgeTest(TwoGroupTest):

    def test_the_prior_stays_and_the_group_as_well(self):
        from eryn.model import Model
        from eryn.state import State
        from lisatools.globalfit.stock.erebor.transforms import make_gb_transform_container
        from lisatools.sampling.ridge_fiber import TwoGroupFiber, make_gb_ridge_gibbs_move

        np.random.seed(8)
        prior = container(TwoGroupPrior((3.0, 22.0), seed=9))
        transform = make_gb_transform_container(use_chirp_mass=True, use_fdot_astro=True, use_distance=True)
        move = make_gb_ridge_gibbs_move(prior, transform, (0.001, 1.0), DIST, 5.0)
        self.assertIsInstance(move.fiber_map, TwoGroupFiber)
        start = prior.rvs(20000)
        state = State({"gb": start[None, None]}, log_like=np.zeros((1, 1)), log_prior=np.zeros((1, 1)))
        model = Model(None, None, None, None, map, np.random.RandomState(10))
        moved = np.zeros(20000, dtype=bool)
        for _ in range(30):
            before = state.branches["gb"].coords[0, 0].copy()
            state, _ = move.propose(model, state)
            moved |= (state.branches["gb"].coords[0, 0] != before).any(axis=1)
        x = state.branches["gb"].coords[0, 0]
        self.assertGreater(moved.mean(), 0.95)
        np.testing.assert_array_equal(x[:, 8] < -0.5, start[:, 8] < -0.5)
        self.assertSameSamples(x, prior.rvs(20000))
        one, two = (transform.both_transforms(r) for r in (start, x))
        np.testing.assert_allclose(two[:, :3], one[:, :3], rtol=1e-9)


class BirthTest(TwoGroupTest):
    """Births must reproduce the prior when they are weighted with prior / proposal."""

    def assertGivesThePrior(self, births, prior, n):
        """Share, mean chirp mass and mean ratio of each group under the prior."""
        x = births.rvs(n)
        log_q = births.logpdf(x)
        self.assertTrue(np.isfinite(log_q).all())
        weight = np.exp(prior.logpdf(x) - log_q)
        falls = x[:, 8] < -0.5
        for group, mc, ratio in ((~falls, 0.55, 0.0), (falls, 0.2, -3.0)):
            for values, want in ((1.0, 1.0), (x[:, 2], mc), (x[:, 8], ratio)):
                values = weight * group * values
                self.assertLess(abs(values.mean() - 0.5 * want), 4 * values.std() / np.sqrt(n))

    def test_from_the_f_statistic(self):
        from lisatools.sampling.fstat_proposal import make_gb_rj_birth_container

        class Grid:                                   # flat in f_mid, fdot and the sky
            low = np.array([4.8, fdot_axis_bounds(5.2e-3, 1.0, 5.0)[0], 0.0, -1.0])
            high = np.array([5.2, fdot_axis_bounds(5.2e-3, 1.0, 5.0)[1], 2 * np.pi, 1.0])
            rng = np.random.default_rng(11)

            def rvs(self, size):
                return self.low + self.rng.random((size, 4)) * (self.high - self.low)

            def logpdf(self, x):
                inside = ((x >= self.low) & (x <= self.high)).all(axis=1)
                return np.where(inside, -np.log(self.high - self.low).sum(), -np.inf)

        groups = TwoGroupPrior((4.9, 5.1))            # inside the grid
        with mock.patch.dict("os.environ", FSTAT_FDOT_AXIS="1"):
            births, blind = (make_gb_rj_birth_container(
                Grid(), None, fdot_astro_ratio_max=5.0, dist_lims=DIST, tobs=TOBS,
                mc_lims=[0.001, 1.0], groups=g) for g in (groups, None))
        np.random.seed(12)
        prior = container(groups)
        self.assertGivesThePrior(births, prior, 100000)

        def share(proposal):
            """Of the births that rise no faster than a detached binary can."""
            x = proposal.rvs(40000)
            fdot = fdot_gr(x[:, 1] * 1e-3, x[:, 2]) * (1 + x[:, 8])
            slow = (fdot > fdot_gr(5.1e-3, 0.11)) & (fdot < fdot_gr(4.9e-3, 0.99))
            slow &= (x[:, 1] > 4.9) & (x[:, 1] < 5.1)
            return np.isfinite(prior.logpdf(x[slow])).mean()

        self.assertGreater(share(births), 0.99)
        self.assertLess(share(blind), 0.3)            # 0.18 to 0.21, from run to run

    def test_from_the_warm_start(self):
        from lisatools.globalfit.stock.erebor.transforms import make_gb_transform_container
        from lisatools.globalfit.warmstart import basis
        from lisatools.globalfit.warmstart.proposal import WarmStartComponents

        transform = make_gb_transform_container(use_chirp_mass=True, use_fdot_astro=True, use_distance=True)
        to_z = basis.build_map(transform, Tobs=TOBS)
        # two components as an earlier run would leave them: chirp mass free, tied to the amplitude
        source = np.array([[8.0, 5.0, 0.4, 1.0, 0.1, 1.0, 2.0, 0.2, 0.0],
                           [2.0, 5.0, 0.2, 3.0, -0.5, 2.0, 5.0, -0.3, -2.0]])
        width = np.array([0.8, 4e-6, 6e-17, 2.0, 0.6, 1.0, 2.0, 0.6, 0.2])
        cov = np.diag(width ** 2)
        cov[0, 8] = cov[8, 0] = 0.7 * width[0] * width[8]
        groups = TwoGroupPrior((4.9, 5.1))
        # (lnA, ...) of a prior on the distance is broad, so the floor does most of the work
        births = WarmStartComponents(
            to_z.to_internal(source), np.stack([cov, cov]), np.ones(2), new_tobs=TOBS,
            basis="observable", map_params=basis.map_params_from_map(to_z), circ_images=3,
            floor_eps=0.3, floor_box=([0.5, 4.89, 0.001, 0, -1, 0, 0, -1, -5],
                                      [40, 5.11, 1.0, 2 * np.pi, 1, np.pi, 2 * np.pi, 1, 5]),
            groups=groups, bounded_cols={4: (-1.0, 1.0), 8: (0.001, 1.0)}, seed=13)
        np.random.seed(14)
        prior = container(groups, (0.5, 40.0))
        self.assertGivesThePrior(births, prior, 200000)
        # without the floor nearly every birth is a binary the prior allows
        births.floor_eps = 0.0
        x = births.rvs(5000)
        fdot = fdot_gr(x[:, 1] * 1e-3, x[:, 2]) * (1 + x[:, 8])
        possible = (fdot < fdot_gr(4.9e-3, 0.99)) & ((fdot > fdot_gr(5.1e-3, 0.11)) | (fdot < 0))
        possible &= (x[:, 1] > 4.9) & (x[:, 1] < 5.1) & (x[:, 0] > 0.5) & (x[:, 0] < 40)
        possible &= np.abs(x[:, 7]) <= 1
        self.assertGreater(possible.mean(), 0.4)
        self.assertGreater(np.isfinite(prior.logpdf(x[possible])).mean(), 0.95)


class WiringTest(unittest.TestCase):
    """The setting, the matrix of the steps, the searches and the stores."""

    @staticmethod
    def _prior(**settings):
        from lisatools.globalfit.stock.erebor.gb import GBSetup
        from lisatools.globalfit.stock.erebor.variants.gb_no_fg import GBNoFgGBSettings

        gb = GBNoFgGBSettings()
        gb.f0_lims, gb.Tobs, gb.dt, gb.use_galaxy_prior = [6e-3, 2.5e-2], TOBS, 5.0, False
        for name, value in settings.items():
            setattr(gb, name, value)
        setup = GBSetup(gb)
        setup.init_sampling_info()
        return setup.priors["gb"]

    def test_the_switch_and_the_numbers(self):
        self.assertIsNone(two_group_prior(self._prior()))
        self.assertIn(("f0", "Mc"), self._prior().priors_in)
        priors = self._prior(two_group_prior=True, transferring_share=0.2, detached_mc_lims=[0.2, 0.9],
                             transferring_mc_lims=[0.1, 0.3], detached_ratio_width=0.02,
                             fdot_astro_ratio_max=3.0)
        self.assertEqual(two_group_prior(priors).record(), {
            "kind": "two groups", "transferring_share": 0.2, "detached_mc_low": 0.2,
            "detached_mc_high": 0.9, "transferring_mc_low": 0.1, "transferring_mc_high": 0.3,
            "detached_ratio_width": 0.02, "ratio_max": 3.0})
        x = priors.rvs(500)
        self.assertEqual(x.shape, (500, 9))
        self.assertTrue(np.isfinite(priors.logpdf(x)).all())
        with mock.patch.dict("os.environ", GB_TWO_GROUP_PRIOR="1"):
            self.assertEqual(two_group_prior(self._prior()).transferring_share, 0.5)
        with self.assertRaisesRegex(ValueError, "needs use_chirp_mass"):
            self._prior(two_group_prior=True, use_astrophysical_f0_mc_prior=False)

    def test_the_information_is_the_same_for_both_groups(self):
        from lisatools.globalfit.moves.gbspecialstretch import GBSpecialBase

        move = SimpleNamespace(xp=np, branch_name="gb", _dist_col=0,
                               gpu_priors={"gb": container(TwoGroupPrior((1.0, 8.0)))})
        got = dict(zip(BASIS, GBSpecialBase._prior_information(move, 9)))
        self.assertAlmostEqual(got["fdot_astro_ratio"], 400.0)
        self.assertEqual((got["f0"], got["Mc"], got["dist"]), (0.0, 0.0, 0.0))
        self.assertAlmostEqual(got["cos_iota"], 3.0)

    def test_the_limits_that_the_moves_look_up(self):
        from lisatools.globalfit.moves import gbspecialstretch as gbs
        from lisatools.globalfit.warmstart.para_search import band_restricted_priors_in

        priors = container(TwoGroupPrior((1.0, 8.0), (0.001, 0.8), 4.0))
        move = SimpleNamespace(branch_name="gb", priors={"gb": priors}, _fdot_astro_col=8)
        self.assertEqual(gbs._gb_fdot_astro_ratio_max(move), 4.0)
        self.assertEqual(gbs._para_mc_lims(move), (0.05, 0.8))
        search = band_restricted_priors_in(priors.priors_in)
        self.assertEqual((search["f0"].maximum, search["Mc"].maximum), (1.0, 1.0))
        self.assertEqual(search["fdot_astro_ratio"].minimum, -4.0)

    def test_a_store_is_continued_with_its_own_prior_only(self):
        from lisatools.globalfit.run import check_store_two_group_prior as check

        with_groups, without = (SimpleNamespace(priors={"gb": p}) for p in (
            container(TwoGroupPrior((1.0, 8.0))), SimpleNamespace(priors_in={})))
        record = TwoGroupPrior((1.0, 8.0)).record()
        check(record, with_groups, "run.h5")
        check(None, without, "run.h5")
        check(None, None, "run.h5")
        with self.assertRaisesRegex(ValueError, "'run.h5': it was made without .*unset GB_TWO_GROUP_PRIOR"):
            check(None, with_groups, "run.h5")
        with self.assertRaisesRegex(ValueError, "it was made with the two-group .*GB_TWO_GROUP_PRIOR=1"):
            check(record, without, "run.h5")
        with self.assertRaisesRegex(ValueError, "transferring_share 0.2 -> 0.5. Set them as they were"):
            check({**record, "transferring_share": 0.2}, with_groups, "run.h5")


if __name__ == "__main__":
    unittest.main()

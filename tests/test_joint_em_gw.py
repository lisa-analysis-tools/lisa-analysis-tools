"""The joint EM + GW fitter, with a stand-in for the light-curve model."""

import unittest

import numpy as np
from eryn.priors import ProbDistContainer, UniformDistribution

from lisatools.sampling.joint import JointFitter, ParameterMapping

TRUTH = np.array([0.4, 80.0, 1.0])          # q, inclination [deg], log amplitude
EM_SIGMA, GW_SIGMA = np.array([0.02, 1.0]), np.array([0.05, np.radians(0.5)])


class StandInModel:
    """The four calls of ``lcurve_rs.Model`` that the fitter uses, with a Gaussian chi^2."""

    def copy(self):
        return StandInModel()

    def set_params(self, names, values):
        if names != ["q", "iangle"]:
            raise KeyError(names)
        self.values = np.asarray(values)

    def light_curve(self, data=None, scale=True):
        self.chisq = float((((self.values - TRUTH[:2]) / EM_SIGMA) ** 2).sum())
        return self

    def chisq_batch(self, data, names, params, scale):
        return (((params - TRUTH[:2]) / EM_SIGMA) ** 2).sum(axis=1)


def gw_log_like(theta):
    """theta = [log amplitude, inclination in radians]."""
    want = np.array([TRUTH[2], np.radians(TRUTH[1])])
    return -0.5 * float((((theta - want) / GW_SIGMA) ** 2).sum())


def fitter(em_names=("q", "iangle"), gw=gw_log_like):
    mapping = ParameterMapping(
        joint_names=["q", "iangle_deg", "log_amp"], em_param_names=list(em_names),
        gw_param_names=["log_amp", "iota"], em_indices=[0, 1], gw_indices=[2, 1],
        gw_transforms={1: np.radians})
    priors = ProbDistContainer({0: UniformDistribution(0.2, 0.6), 1: UniformDistribution(70.0, 90.0),
                                2: UniformDistribution(0.0, 2.0)})
    return JointFitter(StandInModel(), "no file", gw, mapping, priors=priors)


class JointFitterTest(unittest.TestCase):
    def test_the_two_likelihoods_add_and_share_the_inclination(self):
        jf, theta = fitter(), TRUTH + [0.01, 0.5, -0.02]
        want = -0.5 * (0.25 + 0.25) - 0.5 * (0.16 + 1.0)
        self.assertAlmostEqual(jf.log_likelihood(theta), want, places=10)
        np.testing.assert_allclose(jf.log_likelihood_batch(np.stack([theta, TRUTH])), [want, 0.0], atol=1e-12)

    def test_eryn_recovers_the_injection_with_the_combined_width(self):
        np.random.seed(5)
        result = fitter().run_eryn(nwalkers=24, nsteps=1500, burn=300, ntemps=1)
        self.assertEqual(result.param_names, ["q", "iangle_deg", "log_amp"])
        for i, width in enumerate([0.02, 1 / np.sqrt(1 / 1.0**2 + 1 / 0.5**2), 0.05]):
            self.assertLess(abs(result.samples[:, i].mean() - TRUTH[i]), 0.25 * width)
            self.assertLess(abs(result.samples[:, i].std() / width - 1), 0.12)

    def test_starting_points(self):
        start = TRUTH + 1e-3 * np.random.default_rng(1).normal(size=(12, 3))
        result = fitter().run_eryn(nwalkers=12, nsteps=1, burn=0, ntemps=1, start=start)
        self.assertLess(np.abs(result.samples - TRUTH).max(), 0.02)
        with self.assertRaisesRegex(ValueError, "expected"):
            fitter().run_eryn(nwalkers=14, nsteps=1, burn=0, ntemps=1, start=start)

    def test_a_failing_likelihood_is_reported_once_and_rejects_the_point(self):
        jf = fitter(em_names=("q", "typo"))
        with self.assertLogs("lisatools.sampling.joint", "WARNING") as log:
            self.assertEqual(jf.log_likelihood(TRUTH), jf._BAD_LL)
            self.assertEqual(jf.log_likelihood(TRUTH), jf._BAD_LL)
        self.assertEqual(len(log.records), 1)
        self.assertIn("typo", log.output[0])


if __name__ == "__main__":
    unittest.main()

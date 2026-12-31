"""The density of ``FullGaussianMixtureModel`` against scipy.

Six columns are evaluated by the compiled kernel, every other number of
columns in Python. Until 2026-12-30 the CPU build of the kernel took the
logarithm of a log-density, so a six-column density was not a number wherever
its logarithm was negative.
"""

import unittest

import numpy as np
from scipy.special import logsumexp
from scipy.stats import multivariate_normal

from lisatools.sampling.prior import FullGaussianMixtureModel


def _mixture(ndim, seed=3):
    """Two boxes with two components and one component; ``(model, reference)``."""
    rng = np.random.default_rng(seed)
    weights = [np.array([0.3, 0.7]), np.array([1.0])]
    means, covs, mins, maxs = [], [], [], []
    for i, w in enumerate(weights):
        a = rng.normal(size=(len(w), ndim, ndim))
        covs.append(0.05 * (a @ a.transpose(0, 2, 1) / ndim + np.eye(ndim)))
        means.append(rng.uniform(-0.4, 0.4, size=(len(w), ndim)))
        mins.append(np.full(ndim, 0.0 - i))
        maxs.append(np.full(ndim, 1.0 + 2.0 * i))
    model = FullGaussianMixtureModel(
        weights, means, covs, [np.linalg.inv(c) for c in covs],
        [np.linalg.det(c) for c in covs], mins, maxs)

    def reference(x):
        terms = []
        for w, mu, cov, lo, hi in zip(weights, means, covs, mins, maxs):
            y = 2.0 * (x - lo) / (hi - lo) - 1.0
            log_jac = np.sum(np.log(2.0 / (hi - lo)))
            for k in range(len(w)):
                terms.append(np.log(w[k] / len(weights)) + log_jac
                             + multivariate_normal(mu[k], cov[k]).logpdf(y))
        return logsumexp(terms, axis=0)

    return model, reference


class MixtureDensityTest(unittest.TestCase):
    def test_the_density_is_the_reference(self):
        rng = np.random.default_rng(8)
        for ndim in (4, 6):
            model, reference = _mixture(ndim)
            np.random.seed(1)
            x = np.concatenate([model.rvs(size=(300,)),
                                rng.uniform(-0.5, 1.5, size=(100, ndim))])
            want = reference(x)
            # both signs: the logarithm of a negative one was the failure
            self.assertGreater(int((want < 0).sum()), 50)
            self.assertGreater(int((want > 0).sum()), 50)
            with self.subTest(ndim=ndim):
                np.testing.assert_allclose(model.logpdf(x), want, rtol=1e-9, atol=1e-9)
            with self.subTest(ndim=ndim, python=True):
                np.testing.assert_allclose(model._logpdf_xp(x), want, rtol=1e-9, atol=1e-9)

    def test_a_point_outside_every_frequency_window(self):
        for ndim in (4, 6):
            model, _ = _mixture(ndim)
            x = np.zeros((2, ndim))
            x[1, 1] = 1e4
            with self.subTest(ndim=ndim):
                out = model.logpdf(x)
                self.assertTrue(np.isfinite(out[0]))
                self.assertEqual(out[1], -np.inf)


if __name__ == "__main__":
    unittest.main()

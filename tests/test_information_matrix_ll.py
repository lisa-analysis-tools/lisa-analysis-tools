"""Second differences of a log-likelihood, against a model whose matrix is known."""

import unittest

import numpy as np

from lisatools.info_matrix_ll import information_matrix_from_ll


class LogLikelihoodDifferencesTest(unittest.TestCase):
    """``-d_i d_j lnL`` of ``-1/2 (x - m)^T G (x - m)``, away from the maximum."""

    G = np.array([[4.0, 1.0, 0.0], [1.0, 9.0, -2.0], [0.0, -2.0, 5.0]])
    X = np.array([[0.3, -0.2, 0.5], [1.0, 2.0, 3.0]])      # the gradient is not zero here

    def _matrix(self, cubic=0.0, **kwargs):
        def lnl(x):
            return -0.5 * np.einsum("ni,ij,nj->n", x, self.G, x) + cubic * x[:, 0] ** 3

        return information_matrix_from_ll(lnl, self.X, xp=np, psd_project=False, **kwargs)

    def test_both_forms_are_exact_for_a_quadratic(self):
        for one_sided in (False, True):
            with self.subTest(one_sided=one_sided):
                got = self._matrix(param_eps=[1e-3, 2e-3, 5e-4], one_sided=one_sided)
                np.testing.assert_allclose(got, np.stack([self.G] * 2), atol=1e-6)

    def test_a_subset_of_parameters(self):
        for one_sided in (False, True):
            with self.subTest(one_sided=one_sided):
                got = self._matrix(param_eps=[1e-3, 2e-3, 5e-4], inds=[2, 0],
                                   one_sided=one_sided)
                np.testing.assert_allclose(got[0], self.G[np.ix_([2, 0], [2, 0])], atol=1e-6)

    def test_the_forward_form_converges_with_the_step(self):
        want = 4.0 - 6.0 * 0.7 * self.X[0, 0]              # -d^2/dx0^2 with 0.7 x0^3
        errors = [self._matrix(cubic=0.7, param_eps=[eps] * 3, one_sided=True)[0, 0, 0] - want
                  for eps in (1e-2, 5e-3)]
        self.assertAlmostEqual(errors[0] / errors[1], 2.0, places=2)
        self.assertAlmostEqual(errors[0], -6.0 * 0.7 * 1e-2, places=6)


if __name__ == "__main__":
    unittest.main()

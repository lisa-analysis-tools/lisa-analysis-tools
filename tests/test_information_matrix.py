"""The information matrix of a waveform, against derivatives that are written out."""

import unittest

import numpy as np

from lisatools.diagnostic import info_matrix, inner_product
from lisatools.domains import FDSettings


class WaveformDerivativesTest(unittest.TestCase):
    """``h = a f + b^3 f^2 + c^3``: the difference of ``c^3`` depends on the step."""

    PARAMS = np.array([2.0, 1.5, 0.5])
    SETTINGS = FDSettings(N=9, df=0.125, force_backend="cpu")

    @staticmethod
    def _wave(a, b, c):
        f = np.arange(9) * 0.125
        return np.array([a * f + b ** 3 * f ** 2 + c ** 3], dtype=complex)

    def _info(self, eps, deriv_inds=None):
        return info_matrix(eps, self._wave, self.PARAMS, deriv_inds=deriv_inds,
                           more_accurate=False, return_derivs=True,
                           inner_product_kwargs=dict(basis_settings=self.SETTINGS))

    def _derivs(self, eps):
        """The central differences, written out."""
        f = np.arange(9) * 0.125
        _, b, c = self.PARAMS
        return [f, (3 * b ** 2 + eps[1] ** 2) * f ** 2, (3 * c ** 2 + eps[2] ** 2) * np.ones(9)]

    def test_steps_belong_to_their_parameters(self):
        steps = np.array([1e-3, 0.2, 0.4])
        want = self._derivs(steps)
        full, _ = self._info(steps)
        for inds in ([1, 2], [2], [2, 1], [2, 0]):
            for eps in (steps, steps[inds]):            # one per parameter, one per entry
                with self.subTest(inds=inds, n_steps=len(eps)):
                    info, dh = self._info(eps, inds)
                    for k, i in enumerate(inds):
                        np.testing.assert_allclose(dh[k][0].real, want[i], atol=1e-9)
                    np.testing.assert_allclose(info, full[np.ix_(inds, inds)], rtol=1e-9)
        first = [want[0] + 0j]
        np.testing.assert_allclose(
            full[0, 0], inner_product(first, first, basis_settings=self.SETTINGS), rtol=1e-9)

    def test_one_step_for_all(self):
        for eps in (0.2, 1, np.float64(0.2)):
            with self.subTest(eps=eps):
                _, dh = self._info(eps, [1, 2])
                np.testing.assert_allclose(dh[1][0].real, self._derivs([eps] * 3)[2], atol=1e-9)

    def test_a_wrong_number_of_steps(self):
        with self.assertRaises(ValueError):
            self._info([0.1, 0.1], [0])


if __name__ == "__main__":
    unittest.main()

"""One noise curve serves a signal with several channels in inner_product, as in 1.2."""

import unittest

import numpy as np

from lisatools.diagnostic import inner_product
from lisatools.domains import FDSettings, FDSignal
from lisatools.sensitivity import SensitivityMatrix


class OnePSD(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        self.fd = FDSettings(N=1001, df=1e-5, min_freq=1e-4, force_backend="cpu")
        shape = (2, 3, self.fd.N_active)
        a, b = 1e-20 * (rng.normal(size=shape) + 1j * rng.normal(size=shape))
        self.a, self.b = FDSignal(a, self.fd), FDSignal(b, self.fd)

    def test_sum_of_the_channels(self):
        each = SensitivityMatrix(self.fd, ["A1TDISens"] * 3)
        got = inner_product(self.a, self.b, psd="A1TDISens")
        self.assertAlmostEqual(got / inner_product(self.a, self.b, psd=each), 1.0, places=13)

    def test_a_wrong_number_of_curves_is_refused(self):
        two = SensitivityMatrix(self.fd, ["A1TDISens"] * 2)
        with self.assertRaises(ValueError):
            inner_product(self.a, self.b, psd=two)


if __name__ == "__main__":
    unittest.main()

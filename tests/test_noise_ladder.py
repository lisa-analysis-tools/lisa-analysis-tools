"""Two temperatures of the instrument noise are close enough to exchange."""

import unittest

import numpy as np

from lisatools.globalfit.stock import erebor


def ladder(ntemps):
    fit = erebor.get_stock("noise_only_lite", data_mode="synthetic", make_diagnostic_plots=False)
    fit.psd.ntemps = ntemps
    fit.build()
    return np.asarray(fit.source_info["psd"].betas)


class NoiseLadderTest(unittest.TestCase):

    def test_two_temperatures_are_neighbours(self):
        betas = ladder(2)
        self.assertEqual(len(betas), 2)
        self.assertEqual(betas[0], 1.0)
        self.assertTrue(0.3 < betas[1] < 0.8, betas)

    def test_the_last_of_many_sees_only_the_prior(self):
        betas = ladder(12)
        self.assertEqual((len(betas), betas[0], betas[-1]), (12, 1.0, 0.0))


if __name__ == "__main__":
    unittest.main()

"""What ``general.random_seed`` does, and what it does not."""

import tempfile
import unittest

import numpy as np

from lisatools.globalfit.stock import erebor
from tests._orbits import small_orbits


class RandomSeedTest(unittest.TestCase):
    @unittest.expectedFailure
    def test_the_same_seed_repeats_a_noise_fit(self):
        """Not yet: see "random_seed" on the page "Open TODOs"."""
        runs = []
        for _ in range(2):
            with tempfile.TemporaryDirectory(prefix="gf_seed_") as folder:
                fit = erebor.noise_only_lite(data_mode="synthetic", nwalkers=2, file_store_dir=folder,
                                             make_diagnostic_plots=False)
                fit.general.orbits = fit.general.gpu_orbits = small_orbits()
                fit.general.random_seed = 7
                runs.append([state.log_like.copy() for _, state in fit.sample(iterations=1, store=False)])
        np.testing.assert_array_equal(*runs)


if __name__ == "__main__":
    unittest.main()

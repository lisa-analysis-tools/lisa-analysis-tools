"""The synthetic data of ``gb_no_fg`` hold binaries that the fit looks for."""

import unittest
from unittest import mock

from lisatools.globalfit.stock import erebor


class SyntheticBinariesTest(unittest.TestCase):

    def test_they_are_in_the_band(self):
        """Until January 2027 both binaries of ``gb_no_fg`` lay outside its band, and no move did anything."""
        for name in ("gb_no_fg", "gb_no_fg_lite"):
            with self.subTest(fit=name):
                fit = erebor.get_stock(name, data_mode="synthetic")
                with mock.patch.object(type(fit), "synthetic_data_orbits", return_value=None):
                    fit.set_default_processor(fit.general)
                f0 = fit.general.processor_init_kwargs["injection_params"][:, 1]
                self.assertGreater(f0.min(), fit.gb.min_freq)
                self.assertLess(f0.max(), fit.gb.max_freq)


if __name__ == "__main__":
    unittest.main()

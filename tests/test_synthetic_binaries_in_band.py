"""The synthetic data of the fits of galactic binaries hold binaries that the fit looks for."""

import unittest
from unittest import mock

from lisatools.globalfit.stock import erebor


class SyntheticBinariesTest(unittest.TestCase):

    def _frequencies(self, fit):
        """Of the galactic binaries in the data; the other sources are left out."""
        from lisatools.globalfit.stock.erebor.injections import SyntheticGBProcessingStep

        for branch in {"vgb", "mbh", "emri", "sobbh"} & set(fit.branches):
            fit.remove_branch(branch)
        with mock.patch.object(type(fit), "synthetic_data_orbits", return_value=None):
            fit.set_default_processor(fit.general)
        kwargs = fit.general.processor_init_kwargs
        if "injection_params" not in kwargs:
            kwargs = next(k for step, k in kwargs["processor_specs"] if step is SyntheticGBProcessingStep)
        return kwargs["injection_params"][:, 1]

    def test_they_are_in_the_band(self):
        """Until January 2027 both binaries of ``gb_no_fg`` lay outside its band, and no move did anything."""
        for name in ("gb_no_fg", "gb_no_fg_lite", "all_sources_lite"):
            with self.subTest(fit=name):
                fit = erebor.get_stock(name, data_mode="synthetic")
                f0 = self._frequencies(fit)
                self.assertEqual(len(f0), 3)
                self.assertGreater(f0.min(), fit.gb.min_freq)
                self.assertLess(f0.max(), fit.gb.max_freq)


if __name__ == "__main__":
    unittest.main()

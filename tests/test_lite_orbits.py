"""The laptop presets make synthetic data with a coarser grid of the default orbits."""

import tempfile
import unittest

import numpy as np

from lisatools.detector import EqualArmlengthOrbits, ESAOrbits
from lisatools.globalfit.stock import erebor

LITE = ["gb_no_fg_lite", "vgb_lite", "noise_only_lite", "noise_sgwb_lite", "all_sources_lite",
        "full_year_combined_lite"]


class LiteOrbits(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name

    def orbits(self, name, data_mode="synthetic", **general):
        fit = erebor.get_stock(name, data_mode=data_mode, mojito_data_path=self.folder, use_gpu=False)
        for key, value in general.items():
            setattr(fit.general, key, value)
        gs = fit.make_general_settings()
        self.assertIsNone(fit.general.orbits if "orbits" not in general else None)
        return gs

    def test_which_fits(self):
        for name in LITE:
            with self.subTest(name):
                gs = self.orbits(name)
                self.assertEqual(gs.orbits._configure_kwargs["dt"], 600.0)
                self.assertEqual(gs.orbits.frame, gs.orbits_frame)
                self.assertIsNone(gs.gpu_orbits)            # the run takes the same object
        for name in ("gb_no_fg", "vgb", "blank"):
            with self.subTest(name):
                self.assertIsNone(self.orbits(name).orbits)
        self.assertIsNotNone(erebor.vgb(lite=True, data_mode="synthetic").make_general_settings().orbits)

    def test_not_with_other_data_or_orbits(self):
        self.assertIsNone(self.orbits("vgb_lite", data_mode="mojito").orbits)
        mine = ESAOrbits(force_backend="cpu", frame="icrs")
        self.assertEqual(type(self.orbits("vgb_lite", orbits=mine).orbits), ESAOrbits)
        self.assertIsNone(self.orbits("vgb_lite", data_processor_class=object).orbits)

    def test_what_it_changes(self):
        """The spacecraft move by less than 400 m, a light travel time of about 1e-6 s; the arms do not change."""
        coarse = EqualArmlengthOrbits(force_backend="cpu", dt=600.0, linear_interp_setup=False)
        fine = EqualArmlengthOrbits(force_backend="cpu", dt=60.0, linear_interp_setup=False)
        t = np.linspace(1e4, 3e7, 50001)
        for sc in (1, 2, 3):
            difference = np.abs(coarse.get_pos(t, sc) - fine.get_pos(t, sc)).max()
            self.assertLess(difference, 400.0)              # metres
        for link in coarse.LINKS:
            difference = coarse.get_light_travel_times(t, link) - fine.get_light_travel_times(t, link)
            self.assertLess(np.abs(difference).max(), 1e-9)     # seconds


if __name__ == "__main__":
    unittest.main()

"""The WDM computations use the orbit grid that the caller chose."""

import unittest
from unittest import mock

from lisatools import detector
from lisatools.domains import WDMSettings

try:
    from gbgpu.gbcomps import GBWDMComputations
except (ImportError, ModuleNotFoundError):  # pragma: no cover
    GBWDMComputations = None

DAY = 86400.0


@unittest.skipIf(GBWDMComputations is None, "requires gbgpu")
class OrbitGridTest(unittest.TestCase):
    def _comp(self, orbits):
        return GBWDMComputations(
            WDMSettings(Nf=32, Nt=64, dt=15.0, force_backend="cpu"),
            t_ref=0.0, Nt_sub=16, n_pad=2, N_sparse=64, orbits=orbits,
            tdi_config="1st generation", force_backend="cpu")

    def test_the_step_given_at_construction_is_kept(self):
        orbits = detector.EqualArmlengthOrbits(
            force_backend="cpu", linear_interp_setup=False, dt=DAY)
        comp = self._comp(orbits)
        self.assertEqual(comp.orbits.t[1] - comp.orbits.t[0], DAY)
        self.assertFalse(orbits.configured)         # the comp works on its own copy

    def test_the_default_grid_is_the_default_grid_of_the_orbits(self):
        with mock.patch.object(detector, "LINEAR_INTERP_TIMESTEP", 2 * DAY):
            for kwargs in ({}, {"linear_interp_setup": False}):
                with self.subTest(kwargs):
                    comp = self._comp(
                        detector.EqualArmlengthOrbits(force_backend="cpu", **kwargs))
                    self.assertEqual(comp.orbits.t[1] - comp.orbits.t[0], 2 * DAY)


if __name__ == "__main__":
    unittest.main()

"""Arm-length factors of the galactic foreground response.

The galaxy response uses one arm length in the TDI transfer function, which alone gives X + Y + Z = 0
exactly. The sky-averaged response R_IJ is therefore multiplied by s_I s_J, the long-wavelength amplitude
of each Michelson combination for the actual (unequal) arm light travel times.
"""

import unittest
from unittest import mock

import numpy as np

from lisatools.detector import EqualArmlengthOrbits, ESAOrbits
from lisatools.domains import FDSettings
from lisatools.sensitivity import XYZSensitivityBackend
from lisatools.utils.constants import C_SI

GRID = dict(R_d=2.0, z_d=0.2, t0=3.0e7, N_lambda=24, N_beta=12, f_b=0.3, r_b=1.0)
GALAXY_ONLY = dict(Soms_d_in=0.0, Sa_a_in=0.0, Amp=1e-44, alpha=1.5, f_1=1e-3, kn=2e-3, f_2=1e-3)


def _galaxy_covariance(orbits, tdi_generation, **grid_kwargs):
    settings = FDSettings(N=256, df=2e-5, min_freq=1e-4, max_freq=5e-3, force_backend="cpu")
    sm = XYZSensitivityBackend(orbits=orbits, settings=settings, force_backend="cpu", tdi_generation=tdi_generation,
                               galactic_grid_kwargs=dict(GRID, **grid_kwargs))
    return sm, np.asarray(sm.compute_sensitivity_matrix(**GALAXY_ONLY)).reshape(3, 3, -1)


def _unscaled_galaxy_covariance(orbits, tdi_generation, **grid_kwargs):
    """Covariance of the single-arm-length response alone (factors forced to 1)."""
    ones = lambda self, times: np.ones((len(np.atleast_1d(times)), 3))
    with mock.patch.object(XYZSensitivityBackend, "_arm_length_scales", ones):
        return _galaxy_covariance(orbits, tdi_generation, **grid_kwargs)[1]


def _null_fraction(C):
    """Power of T = (X + Y + Z) / sqrt(3) over the total power."""
    return C.real.sum((0, 1)).sum() / 3.0 / np.einsum("iif->", C).real


class ArmLengthScalingTest(unittest.TestCase):
    def test_scales_from_the_light_travel_times(self):
        orbits = ESAOrbits(force_backend="cpu")
        t = np.array([GRID["t0"]])
        ltt = lambda link: float(orbits.get_light_travel_times(t, np.array([link]))[0])
        L12, L23, L13 = [0.5 * (ltt(a) + ltt(b)) for a, b in ((12, 21), (23, 32), (13, 31))]
        L = orbits.armlength / C_SI
        for gen, expected in (
            (1, [L12 * L13 / L**2, L23 * L12 / L**2, L13 * L23 / L**2]),
            (2, [L12 * L13 * (L12 + L13) / (2 * L**3), L23 * L12 * (L23 + L12) / (2 * L**3),
                 L13 * L23 * (L13 + L23) / (2 * L**3)]),
        ):
            sm, _ = _galaxy_covariance(orbits, gen)
            np.testing.assert_allclose(sm._arm_length_scales(t)[0], expected, rtol=1e-13)

    def test_covariance_is_scaled_by_s_i_s_j(self):
        orbits = ESAOrbits(force_backend="cpu")
        for gen in (1, 2):
            for response in ("orbits", "analytic"):
                with self.subTest(tdi_generation=gen, response=response):
                    C0 = _unscaled_galaxy_covariance(orbits, gen, response=response)
                    sm, C1 = _galaxy_covariance(orbits, gen, response=response)
                    s = sm._arm_length_scales(np.array([GRID["t0"]]))[0]
                    self.assertGreater(np.abs(s - 1.0).max(), 1e-3)  # the arms are unequal
                    np.testing.assert_allclose(C1.real, C0.real * np.outer(s, s)[:, :, None], rtol=1e-12)
                    # the single-arm-length response has no null channel, the scaled one does
                    self.assertLess(abs(_null_fraction(C0)), 1e-12)
                    self.assertGreater(_null_fraction(C1), 1e-6)

    def test_no_effect_for_equal_arms(self):
        orbits = EqualArmlengthOrbits(force_backend="cpu")
        C0 = _unscaled_galaxy_covariance(orbits, 2)
        sm, C1 = _galaxy_covariance(orbits, 2)
        np.testing.assert_allclose(sm._arm_length_scales(np.array([GRID["t0"]])), 1.0, rtol=1e-12)
        np.testing.assert_allclose(C1, C0, rtol=1e-12)
        self.assertLess(abs(_null_fraction(C1)), 1e-12)


if __name__ == "__main__":
    unittest.main()

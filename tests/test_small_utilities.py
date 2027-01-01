"""Helpers that failed with a wrong or an unfinished message."""

import unittest

import numpy as np
from scipy.interpolate import CubicSpline

from lisatools.detector import EqualArmlengthOrbits, scirdv1
from lisatools.response.tdionfly import FDTDIonTheFly, TDTDIonTheFly
from lisatools.sensitivity import get_sensitivity
from lisatools.utils.utility import generate_noise_fd, tukey


class NoiseTest(unittest.TestCase):
    def test_the_default_noise_curve(self):
        np.random.seed(3)
        got = generate_noise_fd(50, 1e-4, sens_fn="LISASens")
        np.random.seed(3)
        want = generate_noise_fd(50, 1e-4, func=get_sensitivity, sens_fn="LISASens")
        np.testing.assert_array_equal(got[1:], want[1:])
        self.assertTrue(np.all(np.isfinite(got[1:])))

    def test_the_message_names_the_right_argument(self):
        with self.assertRaisesRegex(ValueError, "df"):
            generate_noise_fd(50, 1)
        with self.assertRaisesRegex(ValueError, "unit"):
            scirdv1.lisanoises(np.array([1e-3]), unit="metres")


class WindowTest(unittest.TestCase):
    def test_symmetric_for_even_and_odd_lengths(self):
        for n in (8, 9, 100, 101):
            w = tukey(n, 0.3)
            np.testing.assert_array_equal(w, w[::-1])


class SplineInputTest(unittest.TestCase):
    def test_the_message_says_what_to_give(self):
        orbits = EqualArmlengthOrbits(linear_interp_setup=False, dt=2000.0, force_backend="cpu")
        t = np.linspace(1e5, 2e5, 50)
        spline = CubicSpline(t, np.ones_like(t))
        for cls, more in ((TDTDIonTheFly, (0.1, 1)), (FDTDIonTheFly, (0.0, 0.1, 1))):
            for bad, error, text in ((spline, NotImplementedError, "t_input"), (1.0, ValueError, "not float")):
                with self.subTest(cls.__name__, given=bad), self.assertRaisesRegex(error, text):
                    cls(t, bad, bad, *more, tdi_config="2nd generation", orbits=orbits, force_backend="cpu")


if __name__ == "__main__":
    unittest.main()

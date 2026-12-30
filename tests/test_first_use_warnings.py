"""The first steps of a new user print no warnings."""

import pathlib
import unittest
import warnings

import numpy as np

import lisatools
from lisatools.detector import sangria


class FirstUseWarnings(unittest.TestCase):
    def test_no_syntax_warning(self):
        # Python prints these once, when it first compiles a file after the installation.
        with warnings.catch_warnings():
            warnings.simplefilter("error", SyntaxWarning)
            for path in pathlib.Path(lisatools.__file__).parent.rglob("*.py"):
                with self.subTest(path=path.name):
                    compile(path.read_bytes(), str(path), "exec")

    def test_noise_at_zero_frequency(self):
        # The frequency grid of a Fourier transform starts at zero.
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            for unit in ("relative_frequency", "displacement"):
                noise = sangria.lisanoises(np.array([0.0, 1e-3]), unit=unit)
                self.assertFalse(np.isfinite(noise.tm_noise[0]))
                self.assertTrue(np.isfinite(noise.tm_noise[1]))


if __name__ == "__main__":
    unittest.main()

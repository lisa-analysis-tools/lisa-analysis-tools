"""The first steps of a new user print no warnings."""

import logging
import os
import pathlib
import unittest
import warnings
from types import SimpleNamespace
from unittest import mock

import numpy as np

import lisatools
from lisatools.detector import sangria
from lisatools.domains import FDSettings
from lisatools.globalfit.warmstart import self_refit
from lisatools.sensitivity import XYZ1SensitivityMatrix, XYZ2SensitivityMatrix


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

    def test_the_foreground_at_zero_frequency(self):
        grid = FDSettings(N=101, df=1e-5, force_backend="cpu")
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            for matrix in (XYZ1SensitivityMatrix, XYZ2SensitivityMatrix):
                noise = matrix(grid, model="scirdv1", stochastic_params=(3e7,))
                self.assertTrue(np.isfinite(noise.sens_mat[..., 1:]).all())

    def test_a_small_fit_without_a_warm_start(self):
        """Building the proposal from the run's own samples is the default, and needs one."""
        gb = SimpleNamespace(warm_self=True, warm_self_at_entry=True, warm_start_components="")
        fit = SimpleNamespace(source_info={"gb": gb}, general_info=SimpleNamespace())
        for name, value, make, level in (
            ("head", "", self_refit.make_head_builder, logging.INFO),
            ("head, asked for", "1", self_refit.make_head_builder, logging.WARNING),
            ("saver", "", self_refit.make_warm_self_hook, logging.INFO),
            ("saver, asked for", "1", self_refit.make_warm_self_hook, logging.WARNING),
        ):
            gb.warm_self_at_entry = make is self_refit.make_head_builder
            env = {"GB_WARM_SELF": value, "GB_WARM_START_COMPONENTS": ""}
            with self.subTest(name), mock.patch.dict(os.environ, env), \
                    self.assertLogs(self_refit.logger, level="INFO") as caught:
                self.assertIsNone(make(fit))
            self.assertEqual(caught.records[0].levelno, level)


if __name__ == "__main__":
    unittest.main()

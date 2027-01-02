"""The errors that a new user meets first: each names what was given, and what to do."""

import os
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest import mock

import numpy as np

import lisatools
from lisatools.analysiscontainer import AnalysisContainer
from lisatools.domains import FDSettings, FDSignal, TDSettings, TDSignal
from lisatools.globalfit.stock.base import env_resolve
from lisatools.sensitivity import XYZ2SensitivityMatrix, get_sensitivity

FREQUENCIES = np.logspace(-4, -1, 20)


def grid(min_freq=1e-3):
    return FDSettings(N=513, df=1 / (1024 * 5.0), min_freq=min_freq, max_freq=1e-2, force_backend="cpu")


def signal(settings, nchannels=3):
    return FDSignal(np.ones((nchannels, settings.N_active), dtype=complex), settings)


class NamesTest(unittest.TestCase):
    def test_a_name_that_does_not_exist(self):
        for known, arguments in (("scirdv1", dict(model="SciRDv1")),
                                 ("LISASens", dict(sens_fn="LisaSens")),
                                 ("PowerLawSGWB", dict(stochastic_function="galfor"))):
            (given,) = arguments.values()
            with self.subTest(given), self.assertRaisesRegex(ValueError, f"'{given}'.*{known}"):
                get_sensitivity(FREQUENCIES, **{"sens_fn": "X2TDISens", **arguments})


class ForegroundTest(unittest.TestCase):
    """Each of these gave a curve without the foreground, or with that of one second of data."""

    def curve(self, **kwargs):
        return get_sensitivity(FREQUENCIES, sens_fn="LISASens", model="scirdv1", **kwargs)

    def test_it_is_there(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            self.assertGreater((self.curve(stochastic_params=(3.15e7,)) / self.curve()).max(), 5.0)

    def test_a_misspelt_argument(self):
        with self.assertRaisesRegex(TypeError, "'stochastic_param'.*stochastic_params"):
            self.curve(stochastic_param=(3.15e7,))

    def test_a_number_in_place_of_a_tuple(self):
        with self.assertRaisesRegex(TypeError, r"stochastic_params=\(31500000\.0,\).*seconds"):
            self.curve(stochastic_params=3.15e7)

    def test_years_in_place_of_seconds(self):
        with self.assertWarnsRegex(UserWarning, "in seconds, not in years"):
            self.curve(stochastic_params=(1.0,))


class GridsTest(unittest.TestCase):
    def test_signal_and_noise_on_two_grids(self):
        with self.assertRaisesRegex(ValueError, "min_freq at bin = .*Make the noise with the settings of the data"):
            AnalysisContainer(signal(grid()), XYZ2SensitivityMatrix(grid(2e-3))).snr()

    def test_numbers_of_channels(self):
        with self.assertRaisesRegex(ValueError, "XYZ2SensitivityMatrix has 3, and the signal has 2"):
            AnalysisContainer(signal(grid(), 2), XYZ2SensitivityMatrix(grid())).snr()
        settings = TDSettings(N=64, dt=5.0, force_backend="cpu")
        data = TDSignal(np.zeros((3, 64)), settings)
        for number in (1, 2):
            with self.assertRaisesRegex(ValueError, rf"has {number} channel\(s\), and the data have 3"):
                data.add_signal(TDSignal(np.ones((number, 64)), settings))


class GlobalFitTest(unittest.TestCase):
    def test_a_variable_that_is_no_number(self):
        with mock.patch.dict(os.environ, {"NWALKERS": "four"}):
            with self.assertRaisesRegex(ValueError, "NWALKERS='four'"):
                env_resolve("NWALKERS", 4, int)

    def test_a_folder_in_place_of_a_store(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(FileNotFoundError, "is a folder.*There is none"):
                lisatools.open_store(folder)
            (Path(folder) / "fit_testing.h5").touch()
            with self.assertRaisesRegex(FileNotFoundError, r"is a folder.*fit_testing\.h5"):
                lisatools.open_store(folder)


if __name__ == "__main__":
    unittest.main()

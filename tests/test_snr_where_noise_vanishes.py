"""An SNR that comes from where the noise model goes to zero says so, and what to do about it."""

import re
import unittest
import warnings
from unittest import mock

import numpy as np

from lisatools import diagnostic
from lisatools.analysiscontainer import AnalysisContainer
from lisatools.domains import FDSettings, FDSignal, TDSettings, TDSignal, WDMSettings
from lisatools.sensitivity import XYZ2SensitivityMatrix

CPU = dict(force_backend="cpu")
LOW, HIGH = "below 0.1 mHz.*min_freq=1e-4", r"multiple of 30 mHz.*max_freq=2.9e-2\), or min_freq=3.1e-2"


def grid(min_freq=1e-4, max_freq=2.9e-2):
    return FDSettings(N=35001, df=2e-6, min_freq=min_freq, max_freq=max_freq, **CPU)


def signal(settings, floor=1e-22):
    """A line at 5 mHz, and a little at all frequencies, as from the abrupt ends of a signal."""
    arr = np.zeros((3, settings.N_active), dtype=complex)
    arr[0] = floor
    arr[0, np.argmin(np.abs(settings.f_arr - 5e-3))] = 2e-17
    return FDSignal(arr, settings)


def noise(settings):
    return XYZ2SensitivityMatrix(settings, model="scirdv1")


class LikeCupy:
    """NumPy under the name of CuPy, which takes arrays only: a number is an error."""

    __name__ = "cupy"

    def __getattr__(self, name):
        function = getattr(np, name)
        if name not in ("atleast_1d", "sqrt", "rint", "where"):
            return function

        def only_arrays(first, *others):
            if not isinstance(first, np.ndarray):
                raise TypeError(f"{name}: got a {type(first).__name__}")
            return function(first, *others)

        return only_arrays


class SNRWhereNoiseVanishesTest(unittest.TestCase):
    def of(self, settings, **kwargs):
        return diagnostic.snr(signal(settings, **kwargs), psd=noise(settings))

    def test_the_message_has_the_remedy_and_the_snr_after_it(self):
        good = self.of(grid())
        for settings, text in ((grid(min_freq=0.0), LOW), (grid(max_freq=None), HIGH)):
            with self.subTest(text), self.assertWarnsRegex(UserWarning, text) as caught:
                bad = self.of(settings)
            self.assertGreater(bad, 2 * good)
            message = str(caught.warnings[0].message)
            without = float(re.search(r"Without them it is (\d+\.?\d*)", message).group(1))
            self.assertAlmostEqual(without, good, delta=0.02 * good)

    def test_nothing_is_said_about_a_good_snr(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            self.of(grid())
            self.of(grid(min_freq=0.0, max_freq=None), floor=0.0)  # the grid alone is no reason
            diagnostic.snr(FDSignal(np.zeros((3, 35001), complex), grid(0.0, None)),
                           psd=noise(grid(0.0, None)))

    def test_every_function_that_gives_an_snr(self):
        settings = grid(min_freq=0.0)
        h = signal(settings)
        box = AnalysisContainer(h, noise(settings), signal_gen=lambda a: FDSignal(a * h.arr, settings))
        one_curve = dict(basis_settings=settings, psd=noise(settings))
        for name, call in (
            ("snr", box.snr),
            ("template_snr", lambda: box.template_snr(h)),
            ("calculate_signal_snr", lambda: box.calculate_signal_snr(1.0)),
            ("detected", lambda: diagnostic.snr(h, data=h, psd=noise(settings))),
            ("array", lambda: diagnostic.snr(h.arr, **one_curve)),
            ("batch", lambda: diagnostic.snr(FDSignal(np.stack([0 * h.arr, h.arr]), settings),
                                             psd=noise(settings))),
        ):
            with self.subTest(name), self.assertWarnsRegex(UserWarning, LOW):
                call()

    def test_the_numbers_that_a_gpu_returns(self):
        settings = grid(min_freq=0.0)
        h, n = signal(settings), noise(settings)
        with mock.patch.object(diagnostic, "get_array_module", return_value=LikeCupy()), \
                self.assertWarnsRegex(UserWarning, LOW):
            diagnostic._warn_if_noise_vanishes(h, np.float64(2e4), psd=n)

    def test_a_wavelet_grid_with_thin_layers(self):
        N, dt = 2**16, 5.0
        phase = 2 * np.pi * 3.0021e-3 * np.arange(N) * dt
        line = TDSignal(1e-22 * np.sin(phase + 2 * np.pi / 3 * np.arange(3)[:, None]),
                        TDSettings(N=N, dt=dt, **CPU))
        thin, wide = (WDMSettings(Nf=nf, Nt=N // nf, dt=dt, **CPU) for nf in (8192, 256))
        with self.assertWarnsRegex(UserWarning, HIGH):
            diagnostic.snr(line.transform(thin), psd=noise(thin))
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            diagnostic.snr(line.transform(wide), psd=noise(wide))

    def test_the_likelihoods_do_not_look(self):
        settings = grid(min_freq=0.0)
        h = signal(settings)
        box = AnalysisContainer(h, noise(settings), signal_gen=lambda a: FDSignal(a * h.arr, settings))
        with mock.patch.object(diagnostic, "_warn_if_noise_vanishes", side_effect=AssertionError), \
                mock.patch("lisatools.analysiscontainer._warn_if_noise_vanishes", side_effect=AssertionError):
            box.likelihood()
            box.inner_product()
            box.template_likelihood(h)
            box.calculate_signal_likelihood(1.0)
        # and on a good grid the SNR is one inner product, as before
        settings = grid()
        with mock.patch.object(diagnostic, "inner_product", wraps=diagnostic.inner_product) as product:
            self.of(settings)
        self.assertEqual(product.call_count, 1)


if __name__ == "__main__":
    unittest.main()

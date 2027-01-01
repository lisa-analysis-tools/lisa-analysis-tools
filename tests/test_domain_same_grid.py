"""A transform to a grid does what the grid says: cut, fill with zeros, or stop with an error."""

import unittest
import warnings

import numpy as np

from lisatools.datacontainer import DataResidualArray
from lisatools.domains import (
    FDSettings,
    FDSignal,
    STFTSettings,
    TDSettings,
    TDSignal,
    WDMSettings,
)

CPU = dict(force_backend="cpu")
N, DT = 1024, 5.0
DF = 1 / (N * DT)


class SameGridTest(unittest.TestCase):
    def setUp(self):
        self.td = TDSignal(np.random.default_rng(1).normal(size=(3, N)), TDSettings(N=N, dt=DT, **CPU))
        self.full = FDSettings(N=N // 2 + 1, df=DF, **CPU)
        self.band = FDSettings(N=N // 2 + 1, df=DF, min_freq=1e-2, max_freq=3e-2, **CPU)
        self.wdm = WDMSettings(Nf=32, Nt=32, dt=DT, **CPU)

    def test_a_band_in_frequency_is_cut_or_filled_with_zeros(self):
        whole = self.td.transform(self.full)
        cut = whole.transform(self.band)
        self.assertEqual(cut.settings, self.band)
        np.testing.assert_array_equal(cut.arr, self.td.transform(self.band).arr)
        # bands that overlap in part, on either side, and not at all
        for low, high in ((None, None), (0.0, 2e-2), (2e-2, 5e-2), (1.5e-2, 2e-2)):
            with self.subTest(low=low, high=high):
                target = FDSettings(N=N // 2 + 1, df=DF, min_freq=low, max_freq=high, **CPU)
                want = np.where((target.f_arr >= 1e-2) & (target.f_arr <= 3e-2),
                                self.td.transform(target).arr, 0.0)
                np.testing.assert_array_equal(cut.transform(target).arr, want)
        with self.assertWarnsRegex(UserWarning, "do not overlap"):
            far = cut.transform(FDSettings(N=N // 2 + 1, df=DF, min_freq=6e-2, **CPU))
        self.assertFalse(far.arr.any())

    def test_a_batch_and_a_window(self):
        window = np.linspace(0.0, 1.0, N // 2 + 1)
        batch = FDSignal(np.stack([self.td.transform(self.full).arr] * 2), self.full)
        cut = batch.transform(self.band, window=window)
        self.assertEqual(cut.arr.shape, (2, 3, self.band.N_active))
        np.testing.assert_array_equal(cut.arr[1], (batch.arr[1] * window)[:, self.band.active_slice])

    def test_a_cut_signal_goes_to_time_and_to_wavelets(self):
        whole, cut = self.td.transform(self.full), self.td.transform(self.band)
        top = self.td.transform(FDSettings(N=N // 2 + 1, df=DF, max_freq=3e-2, **CPU))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # "Zero-padding"
            for signal in (cut, top):
                zeros = whole.arr * np.isin(self.full.f_arr, signal.f_arr)
                for target in (self.td.settings, self.wdm):
                    want = FDSignal(zeros, self.full).transform(target)
                    np.testing.assert_allclose(signal.transform(target).arr, want.arr, atol=1e-12)

    def test_another_length_or_spacing_is_an_error(self):
        whole, wavelets = self.td.transform(self.full), self.td.transform(self.wdm)
        year, longer = (FDSettings(N=100, df=1 / (t * 3.15e7), **CPU) for t in (1.0, 1.1))
        twice = TDSettings(N=2 * N, dt=DT, **CPU)
        for text, signal, target in (
            ("df", whole, FDSettings(N=N + 1, df=DF / 2, **CPU)),
            ("df", FDSignal(np.ones((3, 100), complex), year), longer),
            ("dt", self.td, TDSettings(N=N, dt=2.5, **CPU)),
            ("whole number of samples", self.td, TDSettings(N=N, dt=DT, t0=2.0, **CPU)),
            ("samples", whole, twice),
            ("samples", whole, TDSettings(N=N, dt=2.5, **CPU)),
            ("samples", wavelets, twice),
            ("samples", TDSignal(np.zeros((3, 2 * N)), twice), self.wdm),
            ("samples", TDSignal(np.zeros((3, N // 2)), TDSettings(N=N // 2, dt=DT, **CPU)), self.wdm),
        ):
            with self.subTest(signal=signal, target=target), self.assertRaisesRegex(ValueError, text):
                signal.transform(target)

    def test_a_length_that_is_not_a_whole_number_of_samples(self):
        """``df = 1 / Tobs`` is accepted by the Fourier transform, and so it is everywhere."""
        near = FDSettings(N=N // 2 + 1, df=1 / (N * DT + 1.0), max_freq=3e-2, **CPU)
        spectrum = self.td.transform(near)
        self.assertEqual(spectrum.transform(self.full).arr.shape, (3, N // 2 + 1))
        whole = self.td.transform(FDSettings(N=N // 2 + 1, df=near.df, **CPU))
        np.testing.assert_allclose(whole.transform(self.td.settings).arr, self.td.arr, atol=1e-12)
        self.assertEqual(whole.transform(self.wdm).arr.shape, (3, 32, 32))

    def test_a_grid_in_time_is_cut_or_filled_with_zeros(self):
        later = self.td.transform(TDSettings(N=N, dt=DT, t0=100 * DT, **CPU))
        self.assertEqual(later.t0, 100 * DT)
        np.testing.assert_array_equal(later.arr[:, :-100], self.td.arr[:, 100:])
        self.assertFalse(later.arr[:, -100:].any())
        longer = self.td.transform(TDSettings(N=2 * N, dt=DT, **CPU))
        np.testing.assert_array_equal(longer.arr[:, :N], self.td.arr)
        self.assertFalse(longer.arr[:, N:].any())

    def test_an_odd_number_of_samples(self):
        odd = TDSignal(self.td.arr[:, :-1], TDSettings(N=N - 1, dt=DT, **CPU))
        spectrum = odd.transform(FDSettings(N=N // 2, df=1 / ((N - 1) * DT), **CPU))
        np.testing.assert_allclose(spectrum.transform(odd.settings).arr, odd.arr, atol=1e-12)

    def test_settings_are_equal_if_the_band_is(self):
        self.assertNotEqual(self.full, FDSettings(N=N // 2 + 1, df=DF, max_freq=3e-2, **CPU))
        self.assertNotEqual(FDSettings(N=N // 2 + 1, df=DF, max_freq=3e-2, **CPU), self.full)
        self.assertEqual(self.full, FDSettings(N=N // 2 + 1, df=DF, min_freq=None, **CPU))
        grid = dict(t0=0.0, dt=640.0, df=1 / 640.0, NT=8, NF=65)
        self.assertEqual(STFTSettings(**grid, **CPU), STFTSettings(**grid, **CPU))
        self.assertNotEqual(STFTSettings(**grid, **CPU), STFTSettings(**grid, max_freq=3e-2, **CPU))

    def test_a_container_uses_the_band_that_is_asked_for(self):
        whole = self.td.transform(self.full)
        for settings in (self.band, FDSettings(N=N // 2 + 1, df=DF, max_freq=3e-2, **CPU)):
            held = DataResidualArray(whole, signal_domain=settings).data_res_arr
            self.assertEqual(held.arr.shape[-1], settings.N_active)


if __name__ == "__main__":
    unittest.main()

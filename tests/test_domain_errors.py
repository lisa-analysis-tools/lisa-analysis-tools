"""Wrong input to the domain classes: a TypeError for a wrong type, a ValueError for a wrong value."""

import unittest

import numpy as np

from lisatools.domains import (
    FDSettings,
    FDSignal,
    STFTSettings,
    STFTSignal,
    TDSettings,
    TDSignal,
    WDMSettings,
    WDMSignal,
    pad_td_signal,
)

CPU = dict(force_backend="cpu")


class DomainErrorsTest(unittest.TestCase):
    def setUp(self):
        self.td = TDSignal(np.zeros((3, 1024)), TDSettings(N=1024, dt=5.0, **CPU))
        self.fd = FDSettings(N=513, df=1 / (1024 * 5.0), min_freq=1e-3, max_freq=1e-2, **CPU)
        self.wdm = WDMSettings(Nf=32, Nt=32, dt=5.0, **CPU)

    def test_a_wrong_type_is_a_type_error(self):
        fd = FDSignal(np.zeros((3, 513), complex), FDSettings(N=513, df=self.fd.df, **CPU))
        for call in (lambda: self.td.fft(settings=self.wdm), lambda: self.td.stft(settings=self.fd),
                     lambda: self.td.wdmtransform(settings=self.fd), lambda: fd.wdmtransform(self.fd)):
            with self.assertRaisesRegex(TypeError, "Expected .*Settings; got .*Settings"):
                call()

    def test_a_wrong_value_is_a_value_error(self):
        stft = STFTSettings(t0=0.0, dt=640.0, df=1 / 640.0, NT=8, NF=65, **CPU)
        grid = np.arange(16) * 5.0
        for text, call in (
            ("needs at least the axes", lambda: WDMSignal(np.zeros(32), self.wdm)),
            ("The last axis of an FDSignal", lambda: FDSignal(np.zeros((3, 100), complex), self.fd)),
            ("STFTSignal array last axis", lambda: STFTSignal(np.zeros((3, 8, 7), complex), stft)),
            ("frequency axis of a WDMSignal", lambda: WDMSignal(np.zeros((3, 31, 32)), self.wdm)),
            ("time axis of a WDMSignal", lambda: WDMSignal(np.zeros((3, 32, 30)), self.wdm)),
            ("target FFT length", lambda: self.td.fft(settings=FDSettings(N=101, df=1e-3, **CPU))),
            ("integer multiple of dt", lambda: stft.get_nperseg(7.0)),
            ("Must provide omega", lambda: WDMSettings(Nf=32, Nt=32, dt=5.0,
                                                       window=np.ones(32), **CPU)),
            ("window must have Nt = 32", lambda: WDMSettings(Nf=32, Nt=32, dt=5.0, omega=np.zeros(32),
                                                             window=np.ones(30), **CPU)),
            ("different n_left", lambda: pad_td_signal(np.stack([grid, grid + 5.0]), np.zeros((2, 3, 16)),
                                                       data_t0=0.0, dt=5.0, align_samples=4)),
        ):
            with self.subTest(text), self.assertRaisesRegex(ValueError, text):
                call()


    def test_signals_that_do_not_fit_their_grid(self):
        with self.assertRaisesRegex(ValueError, r"N = 1024 samples; got the shape \(3, 1000\)"):
            TDSignal(np.zeros((3, 1000)), self.td.settings)
        with self.assertRaisesRegex(ValueError, "no batch"):
            WDMSignal(np.zeros((2, 3, 32, 32)), self.wdm).wdm_to_fd()
        short = WDMSettings(Nf=32, Nt=32, dt=5.0, min_time=1000.0, **CPU)
        with self.assertRaisesRegex(ValueError, "needs all Nt = 32 time pixels; this signal has 7 to 31"):
            self.td.transform(short).wdm_to_td()
        with self.assertRaisesRegex(ValueError, "axes .*frequency layer, time.*got the shape"):
            self.wdm.apply_frequency_layer_mask(np.zeros(32))
        with self.assertRaisesRegex(ValueError, "the grid FDSettings|the grid TDSettings"):
            self.td.loglog()

    def test_a_band_without_a_point(self):
        stft = dict(t0=0.0, dt=640.0, df=1 / 640.0, NT=8, NF=65, **CPU)
        for make in (lambda **band: FDSettings(N=513, df=1e-4, **band, **CPU), lambda **band: STFTSettings(**stft, **band),
                     lambda **band: WDMSettings(Nf=32, Nt=32, dt=5.0, **band, **CPU)):
            for band in (dict(min_freq=2e-2, max_freq=1e-2), dict(min_freq=1.0)):
                with self.subTest(band=band), self.assertRaisesRegex(ValueError, "min_freq = .* no point of the grid"):
                    make(**band)

    def test_a_band_that_goes_beyond_the_grid_ends_with_it(self):
        """The number of bins was counted to ``max_freq``, and no array had it."""
        stft = STFTSettings(t0=0.0, dt=640.0, df=1 / 640.0, NT=8, NF=65, max_freq=1.0, **CPU)
        for settings in (FDSettings(N=513, df=self.fd.df, max_freq=1.0, **CPU), stft):
            with self.subTest(type(settings).__name__):
                self.assertEqual(settings.basis_shape_active[-1], len(settings.f_arr))
                self.assertEqual(self.td.transform(settings).arr.shape[-1], len(settings.f_arr))

    def test_a_batch_on_the_whole_grid_is_cut(self):
        """The cut was along the channels."""
        batch = np.arange(2 * 3 * 513).reshape(2, 3, 513) * (1.0 + 0j)
        np.testing.assert_array_equal(FDSignal(batch, self.fd).arr, batch[..., self.fd.active_slice])
        box = WDMSettings(Nf=32, Nt=32, dt=5.0, min_freq=1e-2, max_freq=5e-2, min_time=500.0, **CPU)
        batch = np.arange(2.0 * 3 * 32 * 32).reshape(2, 3, 32, 32)
        np.testing.assert_array_equal(WDMSignal(batch, box).arr,
                                      batch[..., box.active_slice_f, box.active_slice_t])

    def test_a_part_of_a_time_grid(self):
        """It came back with the number of samples, the step and the start exchanged."""
        whole = TDSettings(N=100, dt=5.0, t0=1000.0, **CPU)
        for index, (n, dt, t0) in ((slice(10, 20), (10, 5.0, 1050.0)), (slice(1, 10, 2), (5, 10.0, 1005.0)),
                                   ((slice(90, None),), (10, 5.0, 1450.0))):
            part = whole.get_slice(index)
            self.assertEqual((part.N, part.dt, part.t0), (n, dt, t0))
            signal = TDSignal(np.arange(100.0)[None], whole)
            index = index if isinstance(index, tuple) else (index,)
            np.testing.assert_array_equal(signal.get_array_slice(index).arr[0] * 5.0 + 1000.0, part.t_arr)
        self.assertEqual(whole.get_slice(tmin=1050.0, tmax=1100.0).N, 10)
        for index, error in ((slice(5, 5), ValueError), (slice(9, 2, -1), ValueError), (3, TypeError)):
            with self.assertRaises(error):
                whole.get_slice(index)

    def test_another_number_of_channels(self):
        """One channel was added to all three."""
        one = TDSignal(np.ones((1, 1024)), self.td.settings)
        for call in (lambda: self.td + one, lambda: self.td - one):
            with self.assertRaisesRegex(ValueError, "as many channels; got 3 and 1"):
                call()
        batch = TDSignal(np.ones((2, 3, 1024)), self.td.settings)
        self.assertEqual((batch - self.td).shape, (2, 3, 1024))

    def test_signals_and_numbers(self):
        for call in (lambda: self.td + 1.0, lambda: self.td - np.ones(3), lambda: self.td * "a", lambda: self.td / None):
            with self.assertRaisesRegex(ValueError, "got (float|ndarray|str|NoneType)"):
                call()


if __name__ == "__main__":
    unittest.main()

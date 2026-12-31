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


if __name__ == "__main__":
    unittest.main()

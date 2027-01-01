"""Characteristic strain of a signal: 2 f |h(f)| (pull request #25).

The definition is that of Moore, Cole & Berry (arXiv:1408.0740). The tests compare it with
two things that do not use it: the SNR that lisatools computes, and the result of Finn &
Thorne (gr-qc/0007074) for a chirp, h_c = h_rms sqrt(2 f^2 / fdot).
"""

import unittest

import matplotlib

matplotlib.use("Agg")

import numpy as np

from lisatools.analysiscontainer import AnalysisContainer
from lisatools.domains import FDSettings, FDSignal, TDSettings, TDSignal, WDMSettings
from lisatools.sensitivity import A1TDISens, E1TDISens, SensitivityMatrix, get_sensitivity

CPU = dict(force_backend="cpu")


def chirp(n, dt, h_rms, f0, fdot, taper=0.1):
    """A linear chirp with smooth ends, and its frequency at each time."""
    t = np.arange(n) * dt
    edge = np.clip(np.minimum(t, t[-1] - t) / (taper * t[-1]), 0, 1)
    window = 0.5 * (1 - np.cos(np.pi * edge))
    return window * np.sqrt(2) * h_rms * np.cos(2 * np.pi * (f0 * t + 0.5 * fdot * t**2)), t


class CharStrainTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        n = 4001
        self.fd = FDSettings(n, 1e-5, min_freq=1e-4, max_freq=3e-2, **CPU)
        self.arr = 1e-20 * (rng.normal(size=(2, n)) + 1j * rng.normal(size=(2, n)))
        self.sig = FDSignal(self.arr, self.fd)
        self.sens = SensitivityMatrix(self.fd, [A1TDISens, E1TDISens])

    def test_ratio_to_the_noise_amplitude_gives_the_snr(self):
        f, total = self.fd.f_arr, 0.0
        for channel, sens_fn in enumerate((A1TDISens, E1TDISens)):
            noise = get_sensitivity(self.fd, sens_fn=sens_fn, return_type="char_strain")
            total += np.sum((self.sig.char_strain[channel] / noise) ** 2 / f) * self.fd.df
        snr = AnalysisContainer(self.sig, self.sens).snr()
        np.testing.assert_allclose(np.sqrt(total), snr, rtol=1e-10)

    def test_a_chirp_has_the_value_of_finn_and_thorne(self):
        dt, n, h_rms, f0, fdot = 10.0, 2**20, 1e-21, 2e-3, 1.5e-9
        h, t = chirp(n, dt, h_rms, f0, fdot)
        sig = TDSignal(h[None], TDSettings(N=n, dt=dt, **CPU)).fft()
        f = np.asarray(sig.f_arr)
        middle = (f > f0 + 0.3 * fdot * t[-1]) & (f < f0 + 0.7 * fdot * t[-1])
        want = h_rms * np.sqrt(2 * f[middle] ** 2 / fdot)
        np.testing.assert_allclose(sig.char_strain[0][middle], want, rtol=5e-3)

    def test_a_monochromatic_source(self):
        # The peak grows like T. The integral gives SNR^2 = 2 h_rms^2 T / S, so the point
        # that shows the SNR is h_rms sqrt(2 f T), smaller than the peak by sqrt(f T).
        dt, h_rms, f0 = 10.0, 1e-21, 2e-3
        for n in (2**15, 2**17):
            n = int(round(n * dt * f0)) / f0 / dt  # a whole number of cycles
            n, T = int(round(n)), int(round(n)) * dt
            h = np.sqrt(2) * h_rms * np.cos(2 * np.pi * f0 * np.arange(n) * dt)
            sig = TDSignal(h[None], TDSettings(N=n, dt=dt, **CPU)).fft()
            hc, f = sig.char_strain[0][1:], np.asarray(sig.f_arr)[1:]
            point = h_rms * np.sqrt(2 * f0 * T)
            np.testing.assert_allclose(np.sum(hc**2 / f**2) * sig.settings.df, point**2 / f0, rtol=1e-6)
            np.testing.assert_allclose(hc.max() / point, np.sqrt(f0 * T), rtol=1e-6)

    def test_every_plot_uses_it(self):
        _, ax = self.sig.loglog(char_strain=True)
        np.testing.assert_allclose(ax[0].lines[0].get_ydata(), self.sig.char_strain[0])
        _, ax = AnalysisContainer(self.sig, self.sens).loglog()
        for channel in range(2):
            noise, signal = (line.get_ydata() for line in ax[channel].lines)
            np.testing.assert_allclose(noise, np.sqrt(self.fd.f_arr * self.sens.sens_mat[channel]))
            np.testing.assert_allclose(signal, self.sig.char_strain[channel])

    def test_only_in_the_frequency_domain(self):
        td = TDSignal(np.zeros((1, 64 * 32)), TDSettings(N=64 * 32, dt=10.0, **CPU))
        with self.assertRaisesRegex(ValueError, "frequency-domain"):
            td.char_strain
        wdm = td.transform(WDMSettings(Nf=32, Nt=64, dt=10.0, **CPU))
        with self.assertRaisesRegex(ValueError, "frequency-domain"):
            wdm.char_strain


if __name__ == "__main__":
    unittest.main()

"""The characteristic strain of a signal goes with that of the noise (pull request #25)."""

import unittest

import numpy as np

from lisatools.domains import FDSettings, FDSignal


class CharStrainTest(unittest.TestCase):
    def setUp(self):
        self.df, n = 1e-5, 2000
        rng = np.random.default_rng(1)
        self.arr = rng.normal(size=(2, n)) + 1j * rng.normal(size=(2, n))
        self.sig = FDSignal(self.arr, FDSettings(n, self.df))

    def test_definition(self):
        np.testing.assert_allclose(
            self.sig.char_strain, 2 * self.sig.f_arr * np.abs(self.arr), rtol=1e-14
        )

    def test_ratio_to_the_noise_gives_the_snr(self):
        # 4 sum |h|^2 / S df, against the integral of (h_c / h_n)^2 over ln f.
        f = self.sig.f_arr[1:]
        psd = 1.0 + (f / 1e-3) ** 2
        direct = 4 * np.sum(np.abs(self.arr[:, 1:]) ** 2 / psd) * self.df
        ratio = self.sig.char_strain[:, 1:] / np.sqrt(f * psd)
        np.testing.assert_allclose(np.sum(ratio**2 / f) * self.df, direct, rtol=1e-12)

    def test_plot_uses_the_same_definition(self):
        import matplotlib

        matplotlib.use("Agg")
        fig, ax = self.sig.loglog(char_strain=True)
        np.testing.assert_allclose(ax[0].lines[0].get_ydata(), self.sig.char_strain[0])


if __name__ == "__main__":
    unittest.main()

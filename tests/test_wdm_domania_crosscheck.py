"""The WDM transform and its noise fold against domania, a separate implementation.

domania (https://github.com/nsgs-analysis-center/domania, MIT licence) is plain NumPy code by
Aaron Johnson, who also gave the lisatools transform its present normalisation and window
(commit ``ea13f16d``). So the conventions agree by design; what is compared here is two
separate pieces of code.

Both store the same ``(Nf, Nt)`` array: row ``m >= 1`` is layer ``m``, and row 0 holds layer 0
(DC) on its even slots and layer ``Nf`` (Nyquist) on its odd slots. So every number is compared
as it is, with no factor in between, and the comparison starts from the time samples.

Run it with ``pip install domania`` (Python 3.12 or newer). Without it the file is skipped:
domania is not a dependency of lisatools.
"""

import unittest

import numpy as np

try:
    import domania
except ImportError:
    domania = None

from lisatools.domains import FDSettings, FDSignal, TDSettings, TDSignal, WDMSettings, WDMSignal
from lisatools.sensitivity import (
    LISASens,
    SensitivityMatrix,
    X2TDISens,
    XY2TDISens,
    XYZ2SensitivityMatrix,
    Y2TDISens,
    YZ2TDISens,
    Z2TDISens,
    ZX2TDISens,
)

TOL = 1e-12

#: ``(Nf, Nt, dt)``: more layers than pixels and the reverse, sizes that are not powers of
#: two, the smallest even sizes, and a layer of one hour (720 x 5 s).
GRIDS = (
    (32, 64, 5.0),
    (64, 32, 2.5),
    (6, 10, 1.0),
    (30, 34, 0.3),
    (2, 12, 1.0),
    (12, 2, 1.0),
    (720, 60, 5.0),
)


def smooth_psd(f):
    """One-sided, finite at zero, and different at DC and at Nyquist on every grid here."""
    return 2.0 + 3.0 / (1.0 + (np.abs(f) / 0.02) ** 2)


class SmoothSens(LISASens):
    """``smooth_psd`` as a lisatools sensitivity."""

    @staticmethod
    def get_Sn(f, **kwargs):
        return smooth_psd(f)


@unittest.skipIf(domania is None, "needs domania, a test-only package: pip install domania")
class WDMDomaniaTest(unittest.TestCase):

    # ---- helpers

    def signals(self, N, dt):
        """Two random signals, a chirp through every layer, DC alone and Nyquist alone."""
        t = np.arange(N) * dt
        rate = 0.5 / dt / (N * dt)
        return np.concatenate([
            np.random.default_rng(1).standard_normal((2, N)),
            np.cos(np.pi * rate * t**2)[None],
            np.ones((1, N)),
            ((-1.0) ** np.arange(N))[None],
        ])

    def ours(self, x, settings):
        return TDSignal(x, TDSettings(settings.N, settings.data_dt, force_backend="cpu")).wdmtransform(settings)

    def assert_close(self, got, want, axis=None):
        """Relative to the largest wanted value, along ``axis`` if given."""
        scale = np.abs(want).max(axis=axis, keepdims=axis is not None)
        self.assertLess(float((np.abs(got - want) / scale).max()), TOL)

    # ---- the transform

    def test_forward(self):
        for Nf, Nt, dt in GRIDS:
            with self.subTest(Nf=Nf, Nt=Nt, dt=dt):
                s = WDMSettings(Nf, Nt, dt, force_backend="cpu")
                x = self.signals(s.N, dt)
                got = np.asarray(self.ours(x, s).arr)
                want = domania.transform(x, "time", "wdm", N=s.N, dt=dt, target_wdm=(Nf, Nt))
                self.assertEqual(got.shape, want.shape)
                self.assert_close(got, want, axis=(1, 2))
                # Row 0 on its own scale. DC fills the even slots only, Nyquist the odd ones.
                self.assert_close(got[:2, 0], want[:2, 0], axis=1)
                for w in (got, want):
                    self.assertGreater(np.abs(w[3, 0, 0::2]).min(), 0.1 * dt**0.5)
                    self.assertLess(np.abs(w[3, 0, 1::2]).max(), 1e-10)
                    self.assertGreater(np.abs(w[4, 0, 1::2]).min(), 0.1 * dt**0.5)
                    self.assertLess(np.abs(w[4, 0, 0::2]).max(), 1e-10)

    def test_every_pair_of_sample_and_pixel(self):
        """The two matrices of the transform, entry by entry."""
        for Nf, Nt, dt in ((8, 16, 5.0), (16, 8, 2.5), (6, 10, 1.0)):
            with self.subTest(Nf=Nf, Nt=Nt, dt=dt):
                s = WDMSettings(Nf, Nt, dt, force_backend="cpu")
                eye = np.eye(s.N)
                want = domania.transform(eye, "time", "wdm", N=s.N, dt=dt, target_wdm=(Nf, Nt))
                self.assert_close(np.asarray(self.ours(eye, s).arr), want)

    def test_inverse(self):
        for Nf, Nt, dt in GRIDS:
            with self.subTest(Nf=Nf, Nt=Nt, dt=dt):
                s = WDMSettings(Nf, Nt, dt, force_backend="cpu")
                w = np.random.default_rng(2).standard_normal((3, Nf, Nt))
                got = np.asarray(WDMSignal(w, s).wdm_to_td().arr)
                want = domania.transform(w, "wdm", "time", N=s.N, dt=dt, source_wdm=(Nf, Nt))
                self.assert_close(got, want, axis=1)

    def test_frequency_domain(self):
        """The two frequency containers hold the same ``dt * rfft(x)``."""
        for Nf, Nt, dt in GRIDS:
            with self.subTest(Nf=Nf, Nt=Nt, dt=dt):
                x = self.signals(Nf * Nt, dt)
                got = np.asarray(TDSignal(x, TDSettings(Nf * Nt, dt, force_backend="cpu")).fft().arr)
                want = domania.transform(x, "time", "frequency", N=Nf * Nt, dt=dt)
                self.assert_close(got, want, axis=1)

    # ---- the noise

    def test_variance_of_every_pixel(self):
        """The folded PSD is the diagonal of the exact covariance, row 0 included."""
        for Nf, Nt, dt in GRIDS:
            with self.subTest(Nf=Nf, Nt=Nt, dt=dt):
                s = WDMSettings(Nf, Nt, dt, force_backend="cpu")
                f = np.fft.rfftfreq(s.N, dt)
                psd = FDSignal(smooth_psd(f)[None], FDSettings(f.size, f[1], force_backend="cpu"))
                got = np.asarray(psd.wdmtransform(s, is_psd=True)).real[0]
                self.assert_close(got, domania.wilson.band_averaged_variance(Nf, Nt, dt, smooth_psd))
                if s.N <= 1024:
                    exact = np.diag(domania.wilson.matrix.build_C_wdm(Nf, Nt, dt, smooth_psd))
                    self.assert_close(got.ravel(), exact)

    def test_sensitivity_matrix_of_a_smooth_noise(self):
        """The route the likelihood uses. Layers 1 and up; row 0 is the test after this one."""
        s = WDMSettings(32, 64, 5.0, force_backend="cpu")
        got = np.asarray(SensitivityMatrix(s, [SmoothSens]).sens_mat)[0]
        want = domania.wilson.band_averaged_variance(32, 64, 5.0, smooth_psd)
        self.assert_close(got[1:], want[1:])

    @unittest.expectedFailure
    def test_sensitivity_matrix_in_row_0(self):
        """Not implemented: the odd slots of row 0 get the noise of layer 0, not of layer ``Nf``.

        Those slots hold the Nyquist layer of the data. ``FDSignal.wdmtransform(is_psd=True)``
        has it right; ``get_sensitivity`` repeats one value along the row. It matters only
        when the active band starts at zero. Remove the decorator when it is corrected.
        """
        s = WDMSettings(32, 64, 5.0, force_backend="cpu")
        got = np.asarray(SensitivityMatrix(s, [SmoothSens]).sens_mat)[0]
        want = domania.wilson.band_averaged_variance(32, 64, 5.0, smooth_psd)
        self.assert_close(got[0], want[0])

    def test_instrument_noise_of_the_three_channels(self):
        """The stock 3 x 3 covariance of X, Y, Z, zeros of the response included."""
        Nf, Nt, dt = 32, 64, 5.0
        s = WDMSettings(Nf, Nt, dt, force_backend="cpu", min_freq=1.5 / (2 * Nf * dt))
        self.assertEqual(s.ind_min_f, 2)
        got = np.asarray(XYZ2SensitivityMatrix(s).sens_mat)
        classes = ((X2TDISens, XY2TDISens, ZX2TDISens), (XY2TDISens, Y2TDISens, YZ2TDISens),
                   (ZX2TDISens, YZ2TDISens, Z2TDISens))

        def model(f, t):
            safe = np.where(f > 0, f, 1e-5)  # the formulas are singular at zero
            return np.array([[c.get_Sn(safe) for c in row] for row in classes])

        want = domania.wdm_covariance(model, Nf=Nf, Nt=Nt, dt=dt)[:, :, 2:]
        self.assertEqual(got.shape, want.shape)
        self.assert_close(got, want, axis=(0, 1, 3))


if __name__ == "__main__":
    unittest.main()

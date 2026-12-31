"""The WDM transform keeps energy and inner products, and inverts exactly.

The constant. ``FDSignal.wdmtransform`` works on ``dt * rfft(x)`` and, for a pixel
away from the two edge layers, returns::

    w[m, n] = kappa * Re( conj(C_mn) * ifft_Nt( X[k + m Nt/2] * phi[k] ) )

with ``X = rfft(x)``, ``kappa = 2 sqrt(pi dt) / Nf`` and a window ``phi`` whose square,
summed over the two layers that share a bin, is ``Nf / pi`` (``WDMSettings.phitilde``
with ``dOmega = pi / Nf``). Then, summing over ``n`` and ``m``::

    sum w^2 = kappa^2 * (1/2) * (1/Nt) * (Nf/pi) * sum_{k > 0} |X_k|^2
            = kappa^2 * (1/2) * (1/Nt) * (Nf/pi) * (Nf Nt / 2) * sum x^2
            = dt * sum x^2

So the constant is ``dt``: ``sum(w_a * w_b) == dt * sum(a * b)`` for any two signals.
The same algebra gives a stationary one-sided PSD ``S`` the pixel variance ``S / 2``;
together they make the WDM inner product equal the frequency-domain one.
"""

import unittest

import numpy as np

try:
    import cupy as cp

    cp.abs(cp.ones(2))
    gpu_available = True
except Exception:
    gpu_available = False

from lisatools.diagnostic import inner_product
from lisatools.domains import (
    FDSettings,
    FDSignal,
    TDSettings,
    TDSignal,
    WDMSettings,
    WDMSignal,
)
from lisatools.sensitivity import SensitivityMatrix

TOL = 1e-12

#: ``(Nf, Nt, dt)``: more layers than pixels and the reverse, sizes that are not powers
#: of two, the smallest even sizes, and the production layer (720 x 5 s = 1 hour).
GRIDS = (
    (32, 64, 5.0),
    (64, 32, 2.5),
    (6, 10, 1.0),
    (30, 34, 2.5),
    (2, 12, 1.0),
    (12, 2, 1.0),
    (720, 60, 5.0),
)


class WDMTransformCPUTest(unittest.TestCase):
    backend = "cpu"

    # ---- helpers

    def grid(self, Nf, Nt, dt, **kwargs):
        return WDMSettings(Nf, Nt, dt, force_backend=self.backend, **kwargs)

    def signal(self, seed, settings, shape=(3,)):
        x = np.random.default_rng(seed).standard_normal(shape + (settings.N,))
        td = TDSettings(settings.N, settings.data_dt, force_backend=self.backend)
        return TDSignal(td.xp.asarray(x), td)

    def assert_dot(self, wa, wb, xa, xb, dt):
        """``sum(wa wb) == dt sum(xa xb)``, relative to the norms of the two signals."""
        scale = dt * float(((xa**2).sum() * (xb**2).sum()) ** 0.5)
        got, want = float((wa * wb).sum()), dt * float((xa * xb).sum())
        self.assertLess(abs(got - want) / scale, TOL)

    # ---- the full grid

    def test_energy(self):
        for Nf, Nt, dt in GRIDS:
            with self.subTest(Nf=Nf, Nt=Nt, dt=dt):
                s = self.grid(Nf, Nt, dt)
                x = self.signal(1, s)
                w = x.wdmtransform(s)
                self.assertEqual(w.shape, (3, Nf, Nt))
                ratio = float((w.arr**2).sum() / (x.arr**2).sum())
                self.assertLess(abs(ratio / dt - 1.0), TOL)

    def test_inner_product_of_two_signals(self):
        for Nf, Nt, dt in GRIDS:
            with self.subTest(Nf=Nf, Nt=Nt, dt=dt):
                s = self.grid(Nf, Nt, dt)
                a, b = self.signal(1, s), self.signal(2, s)
                self.assert_dot(a.wdmtransform(s).arr, b.wdmtransform(s).arr, a.arr, b.arr, dt)

    def test_every_pair_of_samples(self):
        """The whole matrix of the transform: ``W^T W = dt * 1`` and ``W W^T = dt * 1``."""
        for Nf, Nt, dt in ((8, 16, 5.0), (16, 8, 2.5), (6, 10, 1.0)):
            with self.subTest(Nf=Nf, Nt=Nt, dt=dt):
                s = self.grid(Nf, Nt, dt)
                td = TDSettings(s.N, dt, force_backend=self.backend)
                eye = td.xp.eye(s.N)
                w = TDSignal(eye, td).wdmtransform(s)
                matrix = w.arr.reshape(s.N, s.N)
                self.assertLess(float(abs(matrix @ matrix.T / dt - eye).max()), TOL)
                self.assertLess(float(abs(matrix.T @ matrix / dt - eye).max()), TOL)
                self.assertLess(float(abs(w.wdm_to_td().arr - eye).max()), TOL)

    def test_round_trip(self):
        for Nf, Nt, dt in GRIDS:
            with self.subTest(Nf=Nf, Nt=Nt, dt=dt):
                s = self.grid(Nf, Nt, dt)
                x = self.signal(3, s)
                back = x.wdmtransform(s).wdm_to_td()
                self.assertEqual(back.arr.shape, x.arr.shape)
                self.assertAlmostEqual(back.dt / dt, 1.0, places=12)
                self.assertLess(float(abs(back.arr - x.arr).max() / abs(x.arr).max()), TOL)

    def test_batched_and_blocked_transform_is_the_same(self):
        """A batch axis and the byte budget that splits the layer loop change nothing."""
        s, blocked = self.grid(32, 64, 5.0), self.grid(32, 64, 5.0)
        blocked.wdm_layer_chunk = 5
        x = self.signal(4, s, shape=(2, 3))
        w = x.wdmtransform(s).arr
        self.assertTrue(bool((x.wdmtransform(blocked).arr == w).all()))
        for i in range(2):
            one = TDSignal(x.arr[i], x.settings).wdmtransform(s).arr
            self.assertLess(float(abs(w[i] - one).max() / abs(one).max()), TOL)

    # ---- an active box

    def boxes(self):
        """Interior box, box touching layer 0, and box touching the last layer.

        The time edges start on an odd pixel: layer 0 stores two layers on alternating
        pixels, and that packing must follow the absolute pixel index.
        """
        Nf, Nt, dt = 32, 64, 5.0
        df, layer_dt = 1.0 / (2 * Nf * dt), Nf * dt
        for lo, hi in ((5, 12), (0, 6), (20, Nf - 1)):
            yield lo, hi, self.grid(
                Nf, Nt, dt, min_freq=(lo - 0.5) * df if lo else None, max_freq=(hi + 0.5) * df,
                min_time=(9 - 0.5) * layer_dt, max_time=(50 + 0.5) * layer_dt)

    def test_box_is_the_slice_of_the_full_grid(self):
        for lo, hi, box in self.boxes():
            with self.subTest(layers=(lo, hi)):
                self.assertEqual((box.ind_min_f, box.ind_max_f), (lo, hi))
                self.assertEqual((box.ind_min_t, box.ind_max_t), (9, 50))
                x = self.signal(5, box)
                full = x.wdmtransform(self.grid(32, 64, 5.0)).arr[:, lo:hi + 1, 9:51]
                self.assertLess(
                    float(abs(x.wdmtransform(box).arr - full).max() / abs(full).max()), TOL)

    def test_signal_inside_a_box(self):
        """Signals built from coefficients inside the box lose nothing outside it."""
        full = self.grid(32, 64, 5.0)
        rng = np.random.default_rng(6)
        for lo, hi, box in self.boxes():
            with self.subTest(layers=(lo, hi)):
                signals = []
                for _ in range(2):
                    coefs = full.xp.zeros((3, full.Nf, full.Nt))
                    coefs[:, lo:hi + 1, 9:51] = full.xp.asarray(
                        rng.standard_normal((3,) + box.basis_shape_active))
                    signals.append((coefs, WDMSignal(coefs, full).wdm_to_td()))
                (ca, a), (cb, b) = signals
                wa, wb = a.wdmtransform(box), b.wdmtransform(box)
                self.assertLess(float(abs(wa.arr - ca[:, lo:hi + 1, 9:51]).max()), TOL * 10)
                self.assert_dot(wa.arr, wa.arr, a.arr, a.arr, full.data_dt)
                self.assert_dot(wa.arr, wb.arr, a.arr, b.arr, full.data_dt)

    def test_band_limited_spectrum_inside_a_box(self):
        """Fourier content strictly between two layer centres needs only those layers."""
        Nf, Nt, dt = 32, 64, 5.0
        df = 1.0 / (2 * Nf * dt)
        lo, hi = 5, 12
        box = self.grid(Nf, Nt, dt, min_freq=(lo - 0.5) * df, max_freq=(hi + 0.5) * df)
        a, b = self.signal(7, box), self.signal(8, box)
        keep = slice(lo * Nt // 2, hi * Nt // 2 + 1)
        limited = []
        for x in (a, b):
            fd = x.fft()
            arr = fd.xp.zeros_like(fd.arr)
            arr[:, keep] = fd.arr[:, keep]
            limited.append(FDSignal(arr, fd.settings))
        ta, tb = (fd.ifft() for fd in limited)
        wa, wb = (fd.wdmtransform(box).arr for fd in limited)
        self.assert_dot(wa, wa, ta.arr, ta.arr, dt)
        self.assert_dot(wa, wb, ta.arr, tb.arr, dt)

    # ---- what the likelihood relies on

    def test_pixel_variance_and_inner_product_match_the_frequency_domain(self):
        """A flat PSD ``S`` folds to ``S / 2``, and ``<a|b>`` is the same in both domains."""
        S = 3.0
        s = self.grid(32, 64, 5.0)
        a, b = self.signal(9, s), self.signal(10, s)
        fd_a, fd_b = a.fft(), b.fft()
        # The frequency-domain sum counts the zero and Nyquist bins twice; leave them out.
        for fd in (fd_a, fd_b):
            fd.arr[:, 0] = 0.0
            fd.arr[:, -1] = 0.0
        flat = FDSignal(s.xp.full((3, fd_a.settings.N), S), fd_a.settings)
        variance = flat.wdmtransform(s, is_psd=True)
        self.assertLess(float(abs(variance - S / 2).max()), TOL * S)

        fd_noise = SensitivityMatrix(fd_a.settings, flat.arr)
        wdm_noise = SensitivityMatrix(s, variance.real)
        want = float(inner_product(fd_a, fd_b, psd=fd_noise))
        got = float(inner_product(fd_a.wdmtransform(s), fd_b.wdmtransform(s), psd=wdm_noise))
        norm = float(inner_product(fd_a, fd_a, psd=fd_noise))
        self.assertLess(abs(got - want) / norm, TOL)

    # ---- known gap

    @unittest.expectedFailure
    def test_an_odd_number_of_layers_is_refused(self):
        """Not implemented: ``WDMSettings`` accepts an odd ``Nf`` and loses energy silently.

        ``7 x 16`` is off by 4 per cent in energy. Remove the decorator when the
        constructor checks that both sizes are even.
        """
        with self.assertRaises((ValueError, AssertionError)):
            self.grid(7, 16, 1.0)


@unittest.skipUnless(gpu_available, "needs a GPU")
class WDMTransformGPUTest(WDMTransformCPUTest):
    backend = "gpu"


if __name__ == "__main__":
    unittest.main()

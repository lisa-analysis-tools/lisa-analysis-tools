"""The transforms on grids whose sizes and bands are drawn at random, from a fixed seed.

``test_wdm_roundtrip.py`` has the theory and some chosen grids. Here each grid is another one, among them the
smallest, and bands that end at the first or the last layer. A failure names the grid.
"""

import unittest
import warnings

import numpy as np

from lisatools.domains import FDSettings, TDSettings, TDSignal, WDMSettings

CPU = dict(force_backend="cpu")
TOL = 1e-11

#: Grids that a draw would hardly hit: (Nf, Nt, layers, pixels).
LIMITS = (
    (2, 2, (0, 1), (0, 1)),             # the smallest
    (2, 2, (1, 1), (1, 1)),             # one coefficient of it
    (2, 64, (0, 0), (0, 63)),           # layer 0 alone: it holds zero frequency and the highest one
    (64, 2, (63, 63), (0, 1)),          # the last layer alone
    (32, 32, (0, 7), (3, 20)),          # from the first layer, and an odd first pixel
    (32, 32, (20, 31), (31, 31)),       # to the last layer, the last pixel
)


def drawn_grids(rng, number):
    """``(Nf, Nt, layers, pixels)``: even sizes, and a box that in one case of three touches an end."""
    for _ in range(number):
        Nf, Nt = 2 * rng.integers(1, 40, size=2)
        box = []
        for size in (Nf, Nt):
            first, last = np.sort(rng.integers(0, size, size=2))
            end = rng.integers(3)
            box.append((int(0 if end == 0 else first), int(size - 1 if end == 1 else last)))
        yield int(Nf), int(Nt), *box


class DrawnWDMTest(unittest.TestCase):
    """Real signals ``x`` and ``y`` of random numbers on every grid."""

    def on_each_grid(self, check):
        """``check(full, box, x, y)`` with the whole grid and a box of it."""
        rng = np.random.default_rng(20270102)
        for Nf, Nt, layers, pixels in (*LIMITS, *drawn_grids(rng, 100)):
            dt = float(10.0 ** rng.uniform(-1.0, 2.0))
            full = WDMSettings(Nf, Nt, dt, **CPU)
            # a band ends between two layers, and at the ends of the grid there is no limit
            low, high = ((n - 0.5) * full.layer_df if n else None for n in (layers[0], (layers[1] + 1) % Nf))
            early, late = ((n - 0.5) * full.layer_dt if n else None for n in (pixels[0], (pixels[1] + 1) % Nt))
            box = WDMSettings(Nf, Nt, dt, min_freq=low, max_freq=high, min_time=early, max_time=late, **CPU)
            self.assertEqual((box.ind_min_f, box.ind_max_f, box.ind_min_t, box.ind_max_t), (*layers, *pixels))
            x, y = (TDSignal(rng.standard_normal((2, Nf * Nt)), TDSettings(Nf * Nt, dt, **CPU)) for _ in range(2))
            with self.subTest(Nf=Nf, Nt=Nt, dt=dt, layers=layers, pixels=pixels):
                check(full, box, x, y)

    def assert_same(self, got, want, scale):
        """Equal to ``TOL`` of ``scale``, the size of the numbers that the result is made of."""
        self.assertEqual(got.shape, want.shape)
        self.assertLess(np.abs(got - want).max(), TOL * scale)

    def test_there_and_back(self):
        def check(full, box, x, y):
            self.assert_same(x.transform(full).transform(x.settings).arr, x.arr, np.abs(x.arr).max())

        self.on_each_grid(check)

    def test_energy_and_inner_products(self):
        def check(full, box, x, y):
            wx, wy = x.transform(full).arr, y.transform(full).arr
            for a, b, one, two in ((wx, wx, x, x), (wx, wy, x, y)):
                want = x.dt * (one.arr * two.arr).sum(axis=-1)
                norm = x.dt * np.sqrt((one.arr**2).sum(axis=-1) * (two.arr**2).sum(axis=-1))
                self.assert_same((a * b).sum(axis=(-2, -1)) / norm, want / norm, 1.0)

        self.on_each_grid(check)

    def test_sums(self):
        def check(full, box, x, y):
            wx, wy = x.transform(box).arr, y.transform(box).arr
            both = TDSignal(3.0 * x.arr - 0.5 * y.arr, x.settings).transform(box).arr
            self.assert_same(both, 3.0 * wx - 0.5 * wy, np.sqrt(x.dt) * np.abs(x.arr).max() * 4)

        self.on_each_grid(check)

    def test_a_box_is_a_part_of_the_full_grid(self):
        def check(full, box, x, y):
            want = x.transform(full).arr[..., box.active_slice_f, box.active_slice_t]
            self.assert_same(x.transform(box).arr, want, np.sqrt(x.dt) * np.abs(x.arr).max())

        self.on_each_grid(check)

    def test_later_by_some_columns(self):
        """An even number of columns moves the coefficients. An odd one also exchanges sine and cosine.

        A pixel has the cosine or the sine of its layer, by turns. The complex transform has both, the second one
        as the imaginary part. Layer 0 holds two layers by turns, and moves only by even numbers.
        """
        def check(full, box, x, y):
            scale = np.sqrt(x.dt) * np.abs(x.arr).max()
            both = WDMSettings(full.Nf, full.Nt, full.data_dt, is_complex=True, **CPU)
            w, pair = x.transform(full).arr, x.transform(both).arr
            self.assert_same(pair.real, w, scale)
            for columns in {2 % full.Nt, full.Nt // 2, full.Nt - 1}:
                later = TDSignal(np.roll(x.arr, columns * full.Nf, axis=-1), x.settings).transform(full).arr
                if columns % 2 == 0:
                    self.assert_same(later, np.roll(w, columns, axis=-1), scale)
                else:
                    want = np.roll(pair.imag, columns, axis=-1)
                    self.assert_same(np.abs(later[:, 1:]), np.abs(want[:, 1:]), scale)

        self.on_each_grid(check)

    def test_sizes_that_are_refused(self):
        rng = np.random.default_rng(7)
        odd = [(2 * a + 1, 2 * b) for a, b in rng.integers(1, 200, size=(10, 2))]
        for Nf, Nt in (*odd, *[(b, a) for a, b in odd], (0, 8), (8, 0), (-2, 8), (8.5, 8), (1, 1)):
            with self.subTest(Nf=Nf, Nt=Nt), self.assertRaisesRegex(ValueError, "even number"):
                WDMSettings(Nf, Nt, 5.0, **CPU)
        for _ in range(10):                                         # a box without a point
            Nf, Nt = 2 * rng.integers(2, 40, size=2)
            grid = WDMSettings(Nf, Nt, 5.0, **CPU)
            n = int(rng.integers(1, min(Nf, Nt)))
            for name, step in (("freq", grid.layer_df), ("time", grid.layer_dt)):
                between = {f"min_{name}": (n + 0.2) * step, f"max_{name}": (n + 0.8) * step}
                with self.subTest(Nf=Nf, Nt=Nt, **between), self.assertRaisesRegex(ValueError, f"min_{name} = "):
                    WDMSettings(Nf, Nt, 5.0, **between, **CPU)


class DrawnFourierTest(unittest.TestCase):
    """Time to frequency and back, with an even and an odd number of samples."""

    def on_each_grid(self, check):
        rng = np.random.default_rng(3)
        for N in (2, 3, 4, *rng.integers(5, 3000, size=40)):
            N, dt = int(N), float(10.0 ** rng.uniform(-1.0, 2.0))
            df, bins = 1.0 / (N * dt), N // 2 + 1
            first, last = np.sort(rng.integers(0, bins, size=2))
            band = FDSettings(bins, df, min_freq=(first - 0.5) * df if first else None, max_freq=(last + 0.5) * df, **CPU)
            self.assertEqual((band.ind_min, band.ind_max), (first, last))
            x, y = (TDSignal(rng.standard_normal((2, N)), TDSettings(N, dt, **CPU)) for _ in range(2))
            with self.subTest(N=N, dt=dt, first=first, last=last):
                check(x, y, FDSettings(bins, df, **CPU), band)

    def test_all(self):
        def check(x, y, full, band):
            fx, fy, N = x.transform(full), y.transform(full), x.N
            np.testing.assert_allclose(fx.transform(x.settings).arr, x.arr, atol=TOL)
            # every bin stands for its negative frequency too, without the ends
            twice = np.full(full.N, 2.0)
            twice[0] = 1.0
            if N % 2 == 0:
                twice[-1] = 1.0
            got = (twice * (fx.arr.conj() * fy.arr).real).sum(axis=-1) * full.df
            norm = x.dt * np.linalg.norm(x.arr, axis=-1) * np.linalg.norm(y.arr, axis=-1)
            self.assertLess(np.abs(got - x.dt * (x.arr * y.arr).sum(axis=-1)).max() / norm.min(), TOL)
            # a band is a part of it, and comes back as that part
            cut = x.transform(band)
            np.testing.assert_array_equal(cut.arr, fx.arr[:, band.active_slice])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")                     # "Zero-padding"
                again = cut.transform(x.settings).transform(full).arr
            want = np.where((np.arange(full.N) >= band.ind_min) & (np.arange(full.N) <= band.ind_max), fx.arr, 0.0)
            self.assertLess(np.abs(again - want).max(), TOL * np.abs(fx.arr).max())

        self.on_each_grid(check)

if __name__ == "__main__":
    unittest.main()

"""Leakage margins, crossfades and the decimation ladder of ``lisatools.direct_stft.margins``.

The reference numbers are those of the prototype, ``scripts/mbh/direct_stft_spike.py``, on one day
at 5 s (17280 samples). NumPy / SciPy only.
"""

from __future__ import annotations

import unittest
import warnings
from unittest import mock

import numpy as np
from scipy.signal.windows import hann, tukey

from lisatools.direct_stft import margins

N = 17280  # = 2^7 3^3 5: 64 divisors
PRIME = 17291


def _divisors(n):
    return [d for d in range(1, n + 1) if n % d == 0]


class WindowMarginTest(unittest.TestCase):
    def test_prototype_numbers(self):
        cases = ((tukey(N, 0.1), 102), (tukey(N, 0.01), 624), (hann(N, sym=False), 17))
        for window, margin in cases:
            self.assertEqual(margins.window_margin(window, 1e-4), margin)

    def test_no_margin_is_window_size(self):
        """tol = 0, or a window whose leakage never gets small (a boxcar): full cadence."""
        self.assertEqual(margins.window_margin(hann(N, sym=False), 0.0), N)
        self.assertEqual(margins.window_margin(np.ones(N), 1e-4), N)

    def test_cached_by_content(self):
        window = tukey(N, 0.1)
        margins.window_margin(window, 1e-4)
        with mock.patch.object(margins, "_tail_start", wraps=margins._tail_start) as spy:
            self.assertEqual(margins.window_margin(window.copy(), 1e-4), 102)  # same bytes: a hit
            spy.assert_not_called()
            window[0] = 1e-3
            margins.window_margin(window, 1e-4)  # other bytes: computed
            spy.assert_called_once()


class CrossfadeTest(unittest.TestCase):
    def test_prototype_numbers(self):
        for tol, g in ((1e-3, 1.91), (1e-4, 2.66), (1e-5, 3.53), (1e-6, 4.16)):
            self.assertAlmostEqual(margins.design_crossfade(tol)[0], g, delta=0.01)

    def test_no_crossfade_meets_tol(self):
        """tol = 0, or one so small that the tail drops below it only where the spectrum wraps."""
        self.assertEqual(margins.design_crossfade(0.0)[0], np.inf)
        self.assertEqual(margins.design_crossfade(1e-16)[0], np.inf)

    def test_margin(self):
        h = np.array([0, 1, 64, 4320])
        np.testing.assert_array_equal(margins.crossfade_margin(np.inf, N, h, np), [0, N, N, N])
        np.testing.assert_array_equal(margins.crossfade_margin(2.66, N, h, np), [0, N, 360, 6])
        self.assertEqual(margins.crossfade_margin(2.66, N, h, np).dtype, np.int64)

    def test_table(self):
        _, table = margins.design_crossfade(1e-4)
        self.assertIs(margins.design_crossfade(1e-4)[1], table)  # cached
        self.assertFalse(table.flags.writeable)
        self.assertEqual((table[0], table[-1]), (0.0, 1.0))
        self.assertTrue(np.all(np.diff(table) >= 0.0))

    def test_values(self):
        _, table = margins.design_crossfade(1e-4)
        u = np.array([[-1.0, 0.0, 0.5], [1.0, 2.0, 0.25]])
        cf = margins.crossfade(table, u, np)
        self.assertEqual(cf.shape, u.shape)
        np.testing.assert_array_equal(cf[:, :2], [[0.0, 0.0], [1.0, 1.0]])
        self.assertAlmostEqual(cf[0, 2], 0.5, delta=1e-12)
        self.assertTrue(0.0 < cf[1, 2] < 0.5)

    def test_equals_interp(self):
        _, table = margins.design_crossfade(1e-4)
        u = np.random.default_rng(1).uniform(-0.1, 1.1, (50, 40))
        reference = np.interp(u, np.linspace(0.0, 1.0, table.size), table)
        np.testing.assert_allclose(margins.crossfade(table, u, np), reference, rtol=0, atol=1e-15)

    def test_partition_of_unity(self):
        """Cells of unequal lengths, each crossfading with its neighbours over half the shorter of
        the two (the prototype's rule), sum to one at every sample."""
        _, table = margins.design_crossfade(1e-4)
        cuts = np.array([0, 128, 384, 448, 1024])
        length = np.diff(cuts)
        total = np.zeros(cuts[-1])
        for i in range(length.size):
            a, e = cuts[i], cuts[i + 1]
            h_l = min(length[i - 1], length[i]) // 2 if i > 0 else 0
            h_r = min(length[i], length[i + 1]) // 2 if i + 1 < length.size else 0
            n = np.arange(a - h_l, e + h_r)
            q = np.ones(n.size)
            if h_l:
                q *= margins.crossfade(table, (n - (a - h_l) + 0.5) / (2 * h_l), np)
            if h_r:
                q *= 1.0 - margins.crossfade(table, (n - (e - h_r) + 0.5) / (2 * h_r), np)
            total[n] += q
        np.testing.assert_array_equal(total, 1.0)


class LadderTest(unittest.TestCase):
    def ladder(self, n, **kwargs):
        """The ladder of ``n``, checked against the rules; returns ``(D, M, warnings caught)``."""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            D, M = margins.decimation_ladder(n, **kwargs)
        min_length, ratio = kwargs.get("min_length", 16), kwargs.get("ratio", 1.4)
        divisors = _divisors(n)
        np.testing.assert_array_equal(D * M, n)
        self.assertTrue(np.all(n % D == 0))
        self.assertEqual((D[-1], M[-1]), (1, n))
        self.assertTrue(np.all(M[1:] >= ratio * M[:-1]))
        usable = [m for m in divisors if min_length <= m and ratio * m <= n]
        self.assertEqual(M.size == 1, not usable)
        if usable:  # the smallest usable length, then each the smallest that is ratio longer
            self.assertEqual(M[0], usable[0])
            for m0, m1 in zip(M[:-2], M[1:-1]):
                self.assertEqual(m1, min(m for m in divisors if m >= ratio * m0))
            self.assertFalse([m for m in usable if m >= ratio * M[-2]])  # none left out at the top
        return D, M, caught

    def test_17280(self):
        D, M, caught = self.ladder(N)
        expect = [1080, 720, 480, 320, 216, 144, 96, 64, 45, 32, 20, 12, 8, 5, 3, 2, 1]
        np.testing.assert_array_equal(D, expect)
        self.assertEqual(caught, [])

    def test_power_of_two(self):
        D, M, _ = self.ladder(4096)
        np.testing.assert_array_equal(M, 2 ** np.arange(4, 13))

    def test_arguments(self):
        _, M, _ = self.ladder(N, min_length=100)
        self.assertEqual(M[0], 108)
        _, M, _ = self.ladder(N, ratio=2.5)
        np.testing.assert_array_equal(M, [16, 40, 108, 270, 720, 1920, 5760, N])

    def test_two_factors(self):
        D, M, caught = self.ladder(17281)  # = 11 x 1571
        np.testing.assert_array_equal(D, [11, 1])
        self.assertEqual(caught, [])

    def test_no_decimation_warns_once(self):
        # a prime; shorter than min_length; a divisor (17) too close to nperseg for the ratio
        for n, kwargs in ((PRIME, {}), (12, {}), (34, {"ratio": 3.0})):
            D, M, caught = self.ladder(n, **kwargs)
            np.testing.assert_array_equal(D, [1])
            self.assertEqual(len(caught), 1)
            self.assertIn("full cadence", str(caught[0].message))


class PickTest(unittest.TestCase):
    def test_smallest_length_that_fits(self):
        ladder = margins.decimation_ladder(N)
        need = np.array([[0, 16, 17, 100, 865], [8640, 8641, N, N + 1, 10 * N]])
        D, M = margins.pick(ladder, need, np)
        lengths = ladder[1]
        expect = [lengths[lengths >= k].min() if k <= N else N for k in need.ravel()]
        np.testing.assert_array_equal(M.ravel(), expect)
        np.testing.assert_array_equal(D * M, N)
        self.assertEqual(D.shape, need.shape)

    def test_no_decimation(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ladder = margins.decimation_ladder(PRIME)
        D, M = margins.pick(ladder, np.array([1, 100, PRIME, 2 * PRIME]), np)
        np.testing.assert_array_equal(D, 1)
        np.testing.assert_array_equal(M, PRIME)


if __name__ == "__main__":
    unittest.main()

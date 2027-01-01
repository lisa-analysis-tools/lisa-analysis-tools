"""``ResponseWrapper``: the length from ``Tobs``, or from the waveform (lisa-on-gpu pull request #28)."""

import unittest

import numpy as np

from lisatools.response import ResponseWrapper
from lisatools.utils.constants import YRSID_SI

DT = 10.0


def chirp(f0, lam, beta, T=None, dt=None, n=None):
    """h+ + i hx; ``n`` sets the length when ``T`` is not given."""
    t = np.arange(int(T * YRSID_SI / dt) if n is None else n) * dt
    return 1e-20 * np.exp(2j * np.pi * (f0 * t + 0.5 * 1e-12 * t**2))


def wrapper(tobs, **kwargs):
    return ResponseWrapper(chirp, tobs, DT, 1, 2, t0=20000.0, order=25, tdi="2nd generation",
                           force_backend="cpu", **kwargs)


class ResponseWrapperLengthTest(unittest.TestCase):
    args = (2e-3, 0.4, 0.3)

    def test_same_channels_either_way(self):
        fixed = wrapper(20000 * DT / YRSID_SI)
        free = wrapper(None)
        want = fixed(*self.args)
        got = free(*self.args, n=fixed.n)
        self.assertEqual(len(want), 3)
        for a, b in zip(want, got):
            self.assertGreater(np.abs(a).max(), 0.0)
            np.testing.assert_array_equal(a, b)

    def test_the_setup_is_kept_while_the_length_stays_the_same(self):
        free = wrapper(None)
        first = free(*self.args, n=15000)
        model = free.response_model
        free(*self.args, n=15000)
        self.assertIs(free.response_model, model)
        second = free(*self.args, n=16000)
        self.assertIsNot(free.response_model, model)
        self.assertEqual(len(second[0]) - len(first[0]), 1000)

    def test_longer_than_the_orbits(self):
        free = wrapper(None)
        free.waveform_gen = lambda *a, **k: np.broadcast_to(0.0, (10**9,))
        with self.assertRaisesRegex(ValueError, "longer than the orbits"):
            free(*self.args)


if __name__ == "__main__":
    unittest.main()

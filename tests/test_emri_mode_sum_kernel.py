"""Compiled EMRI mode sum (cutils/lat_emri_mode_sum.{hh,cu}) against its Python reference.

``polarizations_from_item`` runs the kernel; ``polarizations_from_item_reference`` is the Python
implementation it replaces, itself tested against production in
test_emri_sparse_stft_waveform.py. FEW-free: synthetic items with uneven knots, smooth random
coefficients, phases of the size of a real EMRI's (about 7e5 rad) and harmonics with their -m
partners.

* Parity to 1e-12 of the largest reference value, h_+ and h_x: every knot interval, the knots
  themselves, unsorted times with duplicates, a 2-D ``t_few``.
* Zeros before ``t_k[0]`` and after ``t_end`` (inside the trajectory, up to ``T_END_SLACK``
  past it); ``ValueError`` beyond the slack.
* An empty ``t_few``.
* Harmonic content: one, two or three fundamental phases, a (0, 0, 0) harmonic, indices at
  ``MODE_SUM_MAX_INDEX``; the native function itself and its index limit.
* An index above ``MODE_SUM_MAX_INDEX``: the reference, and one warning.
* ``implementation="reference"`` is the reference, bit for bit.
* The CUDA backend against the CPU backend (skipped without a usable GPU).
"""

import logging
import unittest

import numpy as np

import lisatools
from lisatools.sources.emri.sparse_tracks import (
    MODE_SUM_MAX_INDEX,
    T_END_SLACK,
    polarizations_from_item,
    polarizations_from_item_reference,
)

LOGGER = "lisatools.sources.emri.sparse_tracks"
T0 = 3.0e4  # FEW clock of the first knot [s]
SPAN = 3.0e7  # trajectory length [s]
TOL = 1e-12  # of the largest reference value


def harmonics(seed=1, num=15):
    """``num`` distinct (m, k, n), then the -m partner of every one with m != 0, as FEW's holder."""
    rng = np.random.default_rng(seed)
    modes = []
    while len(modes) < num:
        mode = (int(rng.integers(0, 7)), int(rng.integers(-2, 3)), int(rng.integers(-8, 9)))
        if mode not in modes:
            modes.append(mode)
    return modes + [(-m, -k, -n) for m, k, n in modes if m != 0]


def synthetic_item(mkn, seed=0, K=12):
    """A template item ``((t_k, C, mkn, amp_re, amp_im), (psi, lam, beta))`` without FEW.

    Uneven knots over ``SPAN``; continuous chirping fundamental phases (DOPR853 coefficients
    with ``Phi(s = 1) = c0 + c1`` plus small smooth corrections); amplitude cubics with
    coefficients ``a_j ~ 1 / h**j``, so every ``c_s`` is of order one.
    """
    rng = np.random.default_rng(seed)
    w = rng.uniform(0.3, 1.7, K - 1)
    t_k = T0 + SPAN * np.concatenate([[0.0], np.cumsum(w)]) / w.sum()
    tau = (t_k - T0)[:, None]
    f = np.array([3.1e-3, 1.9e-3, 1.2e-3])  # Phi_phi, Phi_theta, Phi_r [Hz]
    fdot = np.array([4e-11, 2e-11, 1e-11])
    Phi = 2 * np.pi * (f * tau + 0.5 * fdot * tau**2)  # (K, 3)
    C = np.empty((K - 1, 3, 8))
    C[:, :, 0] = Phi[:-1]
    C[:, :, 1] = np.diff(Phi, axis=0)
    C[:, :, 2:] = 1e-3 * C[:, :, 1:2] * rng.normal(size=(K - 1, 3, 6))
    mkn = np.asarray(mkn, dtype=np.int32).reshape(-1, 3)
    scale = np.diff(t_k)[None, :, None] ** -np.arange(4.0)
    amp_re = rng.normal(size=(mkn.shape[0], K - 1, 4)) * scale
    amp_im = rng.normal(size=(mkn.shape[0], K - 1, 4)) * scale
    return (t_k, C, mkn, amp_re, amp_im), (rng.uniform(0.0, np.pi), 0.4, -0.2)


def every_interval(t_k, seed=2, per=150):
    """``per`` random times inside each knot interval, then the knots themselves."""
    rng = np.random.default_rng(seed)
    inside = [rng.uniform(a, b, per) for a, b in zip(t_k[:-1], t_k[1:])]
    return np.concatenate(inside + [t_k])


class ModeSumTest(unittest.TestCase):
    def kernel(self, item, t, **kw):
        """The kernel, which must not fall back to the reference (no warning)."""
        with self.assertNoLogs(LOGGER, logging.WARNING):
            return polarizations_from_item(item, t, **kw)

    def assert_parity(self, item, t, **kw):
        got = self.kernel(item, t, **kw)
        ref = polarizations_from_item_reference(item, t, **kw)
        for name, g, r in zip(("h_plus", "h_cross"), got, ref):
            self.assertEqual(g.shape, np.shape(t), name)
            self.assertEqual(g.dtype, np.float64, name)
            scale = np.abs(r).max()
            self.assertGreater(scale, 0.0, name)
            self.assertLessEqual(np.abs(g - r).max(), TOL * scale, name)
            np.testing.assert_array_equal(g == 0, r == 0, name)
        return got, ref

    def test_every_interval_and_knot(self):
        item = synthetic_item(harmonics())
        t = every_interval(item[0][0])
        got, _ = self.assert_parity(item, t)
        # every sample lies in [t_k[0], t_k[-1]]: all signal
        self.assertTrue(np.all(got[0] != 0) and np.all(got[1] != 0))

    def test_unsorted_with_duplicates(self):
        item = synthetic_item(harmonics(), seed=3)
        t_k = item[0][0]
        t = every_interval(t_k, seed=4)
        rng = np.random.default_rng(5)
        t = rng.permutation(
            np.concatenate([t, t[rng.integers(0, t.size, 300)], t_k[2:6], t_k[2:6]])
        )
        self.assert_parity(item, t)

    def test_two_dimensional_times(self):
        item = synthetic_item(harmonics(), seed=6)
        t = np.random.default_rng(7).permutation(every_interval(item[0][0], seed=8))
        t = t[: t.size // 12 * 12].reshape(12, -1)
        self.assert_parity(item, t)
        self.assert_parity(item, t.T)  # not C-contiguous

    def test_zeros_outside_the_signal(self):
        item = synthetic_item(harmonics(), seed=9)
        t_k = item[0][0]
        rng = np.random.default_rng(10)
        before = np.concatenate([t_k[0] - rng.uniform(0.0, 1e6, 40), [t_k[0] - 1e-3, -1.0, 0.0]])
        t_in = 0.5 * (t_k[5] + t_k[6])
        past = t_k[-1] + T_END_SLACK * np.array([0.25, 0.5, 1.0])
        for t_end in (None, t_in, t_k[-1] + 0.5 * T_END_SLACK, t_k[-1] + T_END_SLACK):
            stop = t_k[-1] if t_end is None else t_end
            after = stop + np.array([1e-7, 1.0, 1e5])
            t = rng.permutation(
                np.concatenate([before, every_interval(t_k, per=40), past, [stop], after])
            )
            with self.subTest(t_end=t_end):
                got, ref = self.assert_parity(item, t, t_end=t_end)
                outside = (t < t_k[0]) | (t > stop)
                for h in got + ref:
                    self.assertTrue(np.all(h[outside] == 0) and np.all(h[~outside] != 0))
                # samples past the last knot, up to t_end, are evaluated (on the last interval)
                if stop > t_k[-1]:
                    self.assertGreaterEqual(int(np.count_nonzero(~outside & (t > t_k[-1]))), 3)
        for impl in (polarizations_from_item, polarizations_from_item_reference):
            with self.assertRaises(ValueError):
                impl(item, t_k, t_end=t_k[-1] + 2 * T_END_SLACK)
        # a single knot: no interval, no signal
        (t1, C, mkn, are, aim), angles = item
        one = ((t1[:1], C[:0], mkn, are[:, :0], aim[:, :0]), angles)
        for h in self.kernel(one, t1[:3]) + polarizations_from_item_reference(one, t1[:3]):
            np.testing.assert_array_equal(h, 0.0)

    def test_empty_times(self):
        item = synthetic_item(harmonics())
        for shape in ((0,), (0, 4), (3, 0)):
            t = np.empty(shape)
            for h in self.kernel(item, t) + polarizations_from_item_reference(item, t):
                self.assertEqual(h.shape, shape)
                self.assertEqual(h.dtype, np.float64)

    def test_harmonic_content(self):
        M = MODE_SUM_MAX_INDEX
        cases = {
            "Phi_phi": [(2, 0, 0), (-2, 0, 0), (5, 0, 0)],
            "Phi_theta": [(0, 1, 0), (0, -3, 0)],
            "Phi_r": [(0, 0, 4), (0, 0, -4), (0, 0, 1)],
            "Phi_phi and Phi_r": [(2, 0, 1), (-2, 0, -1), (3, 0, -4)],
            "Phi_theta and Phi_r": [(0, 2, -1), (0, -1, 3)],
            "Phi_phi and Phi_theta": [(1, 1, 0), (-4, 2, 0)],
            "all three": [(2, 1, -1), (-2, -1, 1), (1, -2, 3), (0, 1, 5)],
            "(0, 0, 0) alone": [(0, 0, 0)],
            "(0, 0, 0) and others": [(0, 0, 0), (2, 0, 3), (-2, 0, -3)],
            "MODE_SUM_MAX_INDEX": [(M, 0, 0), (-M, 0, 0), (0, M, -M), (1, -M, M), (2, 0, 1)],
        }
        for i, (name, mkn) in enumerate(cases.items()):
            item = synthetic_item(mkn, seed=20 + i)
            with self.subTest(name):
                self.assert_parity(item, every_interval(item[0][0], seed=40 + i, per=60))

    def native_args(self, item, t):
        """Arguments of the native function for ``item`` at ``t`` (``t_end = t_k[-1]``,
        ``amp_factor = 1/2``) and its two outputs."""
        (t_k, C, mkn, are, aim), (psi, _, _) = item
        c2p, s2p = np.cos(2 * psi), np.sin(2 * psi)
        A_p, A_c = complex(-c2p, s2p), complex(-s2p, -c2p)
        hp, hc = np.empty(t.size), np.empty(t.size)
        arrays = (t_k, C, np.asarray(mkn, dtype=np.int32), are, aim)
        args = (hp, hc, t, t_k[-1], *(np.ascontiguousarray(a).reshape(-1) for a in arrays))
        return args + (A_p.real, A_p.imag, A_c.real, A_c.imag), (hp, hc)

    def test_native_function(self):
        """The backend's native ``emri_mode_sum`` itself, its size checks and its index limit."""
        mode_sum = lisatools.get_backend("cpu").emri_mode_sum
        self.assertIsNotNone(mode_sum, "the CPU backend module has no emri_mode_sum: rebuild it")
        M = MODE_SUM_MAX_INDEX
        item = synthetic_item([(M, 0, 1), (-M, 0, -1), (0, M, -M)], seed=60)
        t = every_interval(item[0][0], seed=61, per=30)
        args, out = self.native_args(item, t)
        mode_sum(*args)
        for g, r in zip(out, polarizations_from_item_reference(item, t, amp_factor=0.5)):
            self.assertLessEqual(np.abs(g - r).max(), TOL * np.abs(r).max())
        # one index past the native limit: the whole output is NaN, inside and outside the signal
        for bad in ((M + 1, 0, 1), (0, 0, -(M + 1))):
            item = synthetic_item([(1, 0, 1), bad], seed=62)
            args, out = self.native_args(item, np.concatenate([t, [T0 - 1.0]]))
            mode_sum(*args)
            self.assertTrue(np.all(np.isnan(out[0])) and np.all(np.isnan(out[1])), bad)
        # sizes are checked: h_cross, phase_coeffs, mkn, amp_re one element short
        args, _ = self.native_args(item, t)
        for i in (1, 5, 6, 7):
            with self.subTest(argument=i), self.assertRaises(ValueError):
                mode_sum(*args[:i], args[i][1:], *args[i + 1 :])

    def test_index_above_max_uses_the_reference(self):
        M = MODE_SUM_MAX_INDEX
        for bad in ((M + 1, 0, 0), (2, 0, -(M + 1))):
            item = synthetic_item([(2, 0, 1), (-2, 0, -1), bad], seed=70)
            t = every_interval(item[0][0], seed=71, per=40)
            with self.subTest(bad=bad):
                with self.assertLogs(LOGGER, logging.WARNING) as logs:
                    got = polarizations_from_item(item, t)
                self.assertEqual(len(logs.records), 1)
                for g, r in zip(got, polarizations_from_item_reference(item, t)):
                    np.testing.assert_array_equal(g, r)

    def test_reference_on_request(self):
        item = synthetic_item(harmonics(), seed=80)
        t = np.random.default_rng(81).permutation(every_interval(item[0][0], seed=82, per=50))
        with self.assertNoLogs(LOGGER, logging.WARNING):
            got = polarizations_from_item(item, t, t_end=item[0][0][-2], implementation="reference")
        for g, r in zip(got, polarizations_from_item_reference(item, t, t_end=item[0][0][-2])):
            np.testing.assert_array_equal(g, r)
        with self.assertRaises(ValueError):
            polarizations_from_item(item, t, implementation="python")


def _gpu_backend():
    for name in ("cuda13x", "cuda12x", "cuda11x"):
        try:
            be = lisatools.get_backend(name)
            be.xp.zeros(1)
            return name
        except Exception:
            continue
    return None


@unittest.skipIf(_gpu_backend() is None, "no usable GPU backend")
class ModeSumGPUTest(unittest.TestCase):
    def test_matches_cpu(self):
        xp = lisatools.get_backend(_gpu_backend()).xp
        M = MODE_SUM_MAX_INDEX
        item = synthetic_item(harmonics() + [(M, 0, 1), (-M, 0, -1)], seed=90)
        (t_k, C, mkn, are, aim), angles = item
        rng = np.random.default_rng(91)
        t = rng.permutation(
            np.concatenate(
                [
                    t_k[0] - rng.uniform(0, 1e5, 20),
                    every_interval(t_k, seed=92),
                    t_k[1:4],
                    t_k[-1] + T_END_SLACK * np.array([0.5, 1.0, 2.0]),
                ]
            )
        )
        t = t[: t.size // 4 * 4].reshape(4, -1)
        t_end = t_k[-1] + T_END_SLACK
        cpu = polarizations_from_item(item, t, t_end=t_end)
        on_gpu = ((xp.asarray(t_k), xp.asarray(C), mkn, xp.asarray(are), xp.asarray(aim)), angles)
        with self.assertNoLogs(LOGGER, logging.WARNING):
            gpu = polarizations_from_item(on_gpu, xp.asarray(t), t_end=t_end, xp=xp)
        for g, c in zip(gpu, cpu):
            self.assertIsInstance(g, xp.ndarray)
            g = g.get()
            self.assertEqual(g.shape, t.shape)
            self.assertLessEqual(np.abs(g - c).max(), TOL * np.abs(c).max())
            np.testing.assert_array_equal(g == 0, c == 0)


if __name__ == "__main__":
    unittest.main()

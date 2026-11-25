"""Compiled EMRI mode sum (cutils/lat_emri_mode_sum.{hh,cu}) against its Python reference.

``polarizations_from_item`` runs the kernel; ``polarizations_from_item_reference`` is the Python
implementation it replaces, itself tested against production in
test_emri_sparse_stft_waveform.py. No FEW computation: synthetic items with uneven knots, smooth
random coefficients, phases of the size of a real EMRI's (about 7e5 rad) and harmonics with their
-m partners. Every call passes ``amp_factor`` (``AMP``, not production's 1/2), so the default's
lookup of ``EMRITDIonFly.AMP_FACTOR`` is never needed.

* Parity to 1e-12 of the largest reference value, h_+ and h_x: every knot interval, the knots
  themselves, two knots only, unsorted times with duplicates, a 2-D ``t_few``.
* Zeros before ``t_k[0]``, after ``t_end`` (inside the trajectory, up to ``T_END_SLACK`` past
  it) and at a NaN time; ``ValueError`` beyond the slack and for a NaN ``t_end``.
* ``ValueError`` for an item whose arrays have the right sizes but the wrong shapes.
* A :func:`kernel_item` reaches the native function without a conversion or a copy, call after
  call (what ``EMRISparseSTFTWaveform._fallback_channels`` relies on, one call per window).
* An empty ``t_few``.
* Harmonic content: one, two or three fundamental phases, a (0, 0, 0) harmonic, indices at the
  backend's limit (255).
* The native function: parity at its limit, NaN above it, size checks; outputs written in place
  (float32 or strided ones raise), strided, read-only or int64 inputs converted.
* An index above the limit: the reference, one warning per call.
* A backend module without the kernel, cupy without a CUDA backend: the reference, one warning
  per process. ``backend=`` by name or object.
* ``implementation="reference"`` is the reference, bit for bit.
* The CUDA backend against the CPU backend, for cupy items, numpy items (production's) and their
  :func:`kernel_item` (skipped without a usable GPU).
"""

import logging
import unittest
from unittest import mock

import numpy as np

import lisatools
from lisatools.sources.emri import sparse_tracks
from lisatools.sources.emri.sparse_tracks import (
    T_END_SLACK,
    kernel_item,
    polarizations_from_item,
    polarizations_from_item_reference,
)

LOGGER = "lisatools.sources.emri.sparse_tracks"
T0 = 3.0e4  # FEW clock of the first knot [s]
SPAN = 3.0e7  # trajectory length [s]
TOL = 1e-12  # of the largest reference value
AMP = 0.37  # amplitude factor of every call
MAX_INDEX = lisatools.get_backend("cpu").emri_mode_sum_max_index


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


def reference(item, t, **kw):
    kw.setdefault("amp_factor", AMP)
    return polarizations_from_item_reference(item, t, **kw)


class NumpyStandIn:
    """numpy under another identity: an array module that is not numpy, as cupy is."""

    __name__ = "numpy_stand_in"

    def __getattr__(self, name):
        return getattr(np, name)


class ModeSumTest(unittest.TestCase):
    def kernel(self, item, t, **kw):
        """The kernel, which must not fall back to the reference (no warning)."""
        kw.setdefault("amp_factor", AMP)
        with self.assertNoLogs(LOGGER, logging.WARNING):
            return polarizations_from_item(item, t, **kw)

    def assert_parity(self, item, t, **kw):
        got = self.kernel(item, t, **kw)
        ref = reference(item, t, **kw)
        for name, g, r in zip(("h_plus", "h_cross"), got, ref):
            self.assertEqual(g.shape, np.shape(t), name)
            self.assertEqual(g.dtype, np.float64, name)
            scale = np.abs(r).max()
            self.assertGreater(scale, 0.0, name)
            self.assertLessEqual(np.abs(g - r).max(), TOL * scale, name)
            np.testing.assert_array_equal(g == 0, r == 0, name)
        return got, ref

    def forget_logged_fallbacks(self):
        sparse_tracks._FALLBACKS_LOGGED.clear()
        self.addCleanup(sparse_tracks._FALLBACKS_LOGGED.clear)

    def test_every_interval_and_knot(self):
        item = synthetic_item(harmonics())
        t = every_interval(item[0][0])
        got, _ = self.assert_parity(item, t)
        # every sample lies in [t_k[0], t_k[-1]]: all signal
        self.assertTrue(np.all(got[0] != 0) and np.all(got[1] != 0))

    def test_two_knots(self):
        item = synthetic_item(harmonics(), seed=12, K=2)
        got, _ = self.assert_parity(item, every_interval(item[0][0], seed=13, per=500))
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
            t = np.concatenate([before, every_interval(t_k, per=40), past, [stop], after])
            t = rng.permutation(np.concatenate([t, [np.nan, np.nan]]))
            with self.subTest(t_end=t_end):
                got, ref = self.assert_parity(item, t, t_end=t_end)
                outside = ~((t >= t_k[0]) & (t <= stop))  # NaN: outside
                for h in got + ref:
                    self.assertTrue(np.all(h[outside] == 0) and np.all(h[~outside] != 0))
                # samples past the last knot, up to t_end, are evaluated (on the last interval)
                if stop > t_k[-1]:
                    self.assertGreaterEqual(int(np.count_nonzero(~outside & (t > t_k[-1]))), 3)
        for impl in (polarizations_from_item, polarizations_from_item_reference):
            for t_end in (t_k[-1] + 2 * T_END_SLACK, np.nan):
                with self.subTest(impl=impl.__name__, t_end=t_end), self.assertRaises(ValueError):
                    impl(item, t_k, t_end=t_end, amp_factor=AMP)
        # a single knot: no interval, no signal
        (t1, C, mkn, are, aim), angles = item
        one = ((t1[:1], C[:0], mkn, are[:, :0], aim[:, :0]), angles)
        for h in self.kernel(one, t1[:3]) + reference(one, t1[:3]):
            np.testing.assert_array_equal(h, 0.0)

    def test_item_layout_is_checked(self):
        (t_k, C, mkn, are, aim), angles = synthetic_item(harmonics(), seed=14)
        swapped = np.ascontiguousarray(are.transpose(1, 0, 2))  # (K - 1, S, 4): the same size
        bad = {
            "C": (t_k, np.ascontiguousarray(C.transpose(0, 2, 1)), mkn, are, aim),
            "mkn": (t_k, C, mkn.reshape(-1), are, aim),
            "amp_re": (t_k, C, mkn, swapped, aim),
            "amp_im": (t_k, C, mkn, are, swapped),
        }
        for name, arrays in bad.items():
            with self.subTest(array=name), self.assertRaises(ValueError):
                polarizations_from_item((arrays, angles), t_k, amp_factor=AMP)

    def test_kernel_item_reaches_the_kernel_without_a_copy(self):
        (t_k, C, mkn, are, aim), angles = synthetic_item(harmonics(), seed=15)
        host = ((t_k, C, mkn.astype(np.int64), are, aim), angles)  # production's int64 indices
        item = kernel_item(host)
        for a, dtype in zip(item[0], (np.float64, np.float64, np.int32, np.float64, np.float64)):
            self.assertEqual(a.dtype, dtype)
            self.assertTrue(a.flags.c_contiguous)

        def address(a):
            return a.__array_interface__["data"][0]

        t = every_interval(t_k, seed=16, per=20)
        windows = (t[:100], t[100:])  # two calls of one template, as two windows
        cpu = lisatools.get_backend("cpu")
        # the mock keeps every argument alive: a per-call copy would get a new address
        with mock.patch.object(cpu, "emri_mode_sum", wraps=cpu.emri_mode_sum) as native:
            got = [self.kernel(item, w) for w in windows]
            want = [self.kernel(host, w) for w in windows]
        calls = native.call_args_list
        self.assertEqual(len(calls), 4)
        for call in calls[:2]:  # the kernel item's own arrays, every call
            self.assertEqual([address(a) for a in call.args[4:9]], [address(a) for a in item[0]])
        for call in calls[2:]:  # the host item's int64 indices are converted on every call
            self.assertNotEqual(address(call.args[6]), address(host[0][2]))
        for g, w in zip(got, want):
            for a, b in zip(g, w):
                np.testing.assert_array_equal(a, b)

    def test_empty_times(self):
        item = synthetic_item(harmonics())
        for shape in ((0,), (0, 4), (3, 0)):
            t = np.empty(shape)
            for h in self.kernel(item, t) + reference(item, t):
                self.assertEqual(h.shape, shape)
                self.assertEqual(h.dtype, np.float64)

    def test_harmonic_content(self):
        M = MAX_INDEX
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
            "every rung": [(128, 0, 0), (0, 64, 0), (0, 0, -127), (37, -93, 200)],
            "FEW order, |m| repeats": [(m, 0, n) for m in (1, 2, 3) for n in range(-3, 4)]
            + [(-m, 0, -n) for m in (1, 2, 3) for n in range(-3, 4)],
            "the limit": [(M, 0, 0), (-M, 0, 0), (0, M, -M), (1, -M, M), (2, 0, 1)],
        }
        for i, (name, mkn) in enumerate(cases.items()):
            item = synthetic_item(mkn, seed=20 + i)
            with self.subTest(name):
                self.assert_parity(item, every_interval(item[0][0], seed=40 + i, per=60))

    def native_args(self, item, t):
        """Arguments of the native function for ``item`` at ``t`` (``t_end = t_k[-1]``,
        ``amp_factor = AMP``) and its two outputs."""
        (t_k, C, mkn, are, aim), (psi, _, _) = item
        c2p, s2p = np.cos(2.0 * psi), np.sin(2.0 * psi)
        A_p = complex(-2.0 * c2p, 2.0 * s2p) * AMP
        A_c = complex(-2.0 * s2p, -2.0 * c2p) * AMP
        hp, hc = np.empty(t.size), np.empty(t.size)
        arrays = (t_k, C, np.asarray(mkn, dtype=np.int32), are, aim)
        args = (hp, hc, t, t_k[-1], *(np.ascontiguousarray(a).reshape(-1) for a in arrays))
        return args + (A_p.real, A_p.imag, A_c.real, A_c.imag), (hp, hc)

    def test_native_function(self):
        """The backend's native ``emri_mode_sum`` itself, its index limit and its size checks."""
        mode_sum = lisatools.get_backend("cpu").emri_mode_sum
        self.assertIsNotNone(mode_sum, "the CPU backend module has no emri_mode_sum: rebuild it")
        self.assertEqual(MAX_INDEX, 255)
        M = MAX_INDEX
        item = synthetic_item([(M, 0, 1), (-M, 0, -1), (0, M, -M)], seed=60)
        t = every_interval(item[0][0], seed=61, per=30)
        args, out = self.native_args(item, t)
        mode_sum(*args)
        for g, r in zip(out, reference(item, t)):
            self.assertLessEqual(np.abs(g - r).max(), TOL * np.abs(r).max())
        # one index past the native limit: the whole output is NaN, inside and outside the signal
        for bad in ((M + 1, 0, 1), (0, 0, -(M + 1))):
            item = synthetic_item([(1, 0, 1), bad], seed=62)
            args, out = self.native_args(item, np.concatenate([t, [T0 - 1.0]]))
            mode_sum(*args)
            self.assertTrue(np.all(np.isnan(out[0])) and np.all(np.isnan(out[1])), bad)
        # sizes are checked: h_plus, h_cross, phase_coeffs, mkn, amp_re, amp_im one element short
        args, _ = self.native_args(item, t)
        for i in (0, 1, 5, 6, 7, 8):
            with self.subTest(argument=i), self.assertRaises(ValueError):
                mode_sum(*args[:i], args[i][1:], *args[i + 1 :])

    def test_native_arrays(self):
        """Outputs are written in place or refused; inputs are converted when needed."""
        mode_sum = lisatools.get_backend("cpu").emri_mode_sum
        item = synthetic_item(harmonics(), seed=63)
        t = every_interval(item[0][0], seed=64, per=30)
        args, out = self.native_args(item, t)
        mode_sum(*args)
        n = t.size
        for i in (0, 1):  # a float32 or a strided output would be a temporary: refused
            for bad in (np.empty(n, dtype=np.float32), np.empty(2 * n)[::2]):
                with self.subTest(output=i, dtype=bad.dtype, strides=bad.strides):
                    with self.assertRaises(TypeError):
                        mode_sum(*args[:i], bad, *args[i + 1 :])
        # a strided time array, read-only knots, int64 indices: the same values
        t_k = args[4].copy()
        t_k.setflags(write=False)
        other = (np.repeat(t, 2)[::2], args[3], t_k, args[5], args[6].astype(np.int64))
        again = (np.empty(n), np.empty(n))
        mode_sum(*again, *other, *args[7:])
        for g, r in zip(again, out):
            np.testing.assert_array_equal(g, r)

    def test_index_above_the_limit_uses_the_reference(self):
        M = MAX_INDEX
        for bad in ((M + 1, 0, 0), (2, 0, -(M + 1))):
            item = synthetic_item([(2, 0, 1), (-2, 0, -1), bad], seed=70)
            t = every_interval(item[0][0], seed=71, per=40)
            with self.subTest(bad=bad):
                for _ in range(2):  # a warning on every call
                    with self.assertLogs(LOGGER, logging.WARNING) as logs:
                        got = polarizations_from_item(item, t, amp_factor=AMP)
                    self.assertEqual(len(logs.records), 1)
                    for g, r in zip(got, reference(item, t)):
                        np.testing.assert_array_equal(g, r)

    def test_missing_kernel_logged_once(self):
        self.forget_logged_fallbacks()
        item = synthetic_item(harmonics(), seed=72)
        t = every_interval(item[0][0], seed=73, per=40)
        ref = reference(item, t)
        with mock.patch.object(lisatools.get_backend("cpu"), "emri_mode_sum", None):
            with self.assertLogs(LOGGER, logging.WARNING) as logs:
                first = polarizations_from_item(item, t, amp_factor=AMP)
            self.assertEqual(len(logs.records), 1)
            self.assertIn("has no emri_mode_sum", logs.records[0].getMessage())
            with self.assertNoLogs(LOGGER, logging.WARNING):
                second = polarizations_from_item(item, t, amp_factor=AMP)
        for got in (first, second):
            for g, r in zip(got, ref):
                np.testing.assert_array_equal(g, r)

    def test_unavailable_cuda_backend_logged_once(self):
        try:
            lisatools.get_backend("cuda")
        except Exception:
            pass
        else:
            self.skipTest("a lisatools CUDA backend is available")
        self.forget_logged_fallbacks()
        item = synthetic_item(harmonics(), seed=74)
        t = every_interval(item[0][0], seed=75, per=40)
        ref = reference(item, t)
        xp = NumpyStandIn()  # not numpy: resolved to the (missing) CUDA backend
        with self.assertLogs(LOGGER, logging.WARNING) as logs:
            first = polarizations_from_item(item, t, amp_factor=AMP, xp=xp)
        self.assertEqual(len(logs.records), 1)
        self.assertIn("'cuda'", logs.records[0].getMessage())
        with self.assertNoLogs(LOGGER, logging.WARNING):
            second = polarizations_from_item(item, t, amp_factor=AMP, xp=xp)
        for got in (first, second):
            for g, r in zip(got, ref):
                np.testing.assert_array_equal(g, r)

    def test_backend_keyword(self):
        item = synthetic_item(harmonics(), seed=76)
        t = every_interval(item[0][0], seed=77, per=40)
        default = self.kernel(item, t)
        for backend in ("cpu", lisatools.get_backend("cpu")):
            with self.subTest(backend=backend):
                for g, d in zip(self.kernel(item, t, backend=backend), default):
                    np.testing.assert_array_equal(g, d)
        with self.assertRaises(ValueError):  # the backend's array module is not xp
            polarizations_from_item(item, t, amp_factor=AMP, xp=NumpyStandIn(), backend="cpu")

    def test_reference_on_request(self):
        item = synthetic_item(harmonics(), seed=80)
        t = np.random.default_rng(81).permutation(every_interval(item[0][0], seed=82, per=50))
        t_end = item[0][0][-2]
        with self.assertNoLogs(LOGGER, logging.WARNING):
            got = polarizations_from_item(
                item, t, t_end=t_end, amp_factor=AMP, implementation="reference"
            )
        for g, r in zip(got, reference(item, t, t_end=t_end)):
            np.testing.assert_array_equal(g, r)
        with self.assertRaises(ValueError):
            polarizations_from_item(item, t, amp_factor=AMP, implementation="python")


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
        name = _gpu_backend()
        backend = lisatools.get_backend(name)
        xp = backend.xp
        M = backend.emri_mode_sum_max_index
        self.assertEqual(M, MAX_INDEX)
        item = synthetic_item(harmonics() + [(M, 0, 1), (-M, 0, -1), (37, -93, 200)], seed=90)
        (t_k, C, mkn, are, aim), angles = item
        rng = np.random.default_rng(91)
        t = rng.permutation(
            np.concatenate(
                [
                    t_k[0] - rng.uniform(0, 1e5, 20),
                    every_interval(t_k, seed=92),
                    t_k[1:4],
                    t_k[-1] + T_END_SLACK * np.array([0.5, 1.0, 2.0]),
                    [np.nan],
                ]
            )
        )
        t = t[: t.size // 4 * 4].reshape(4, -1)
        t_end = t_k[-1] + T_END_SLACK
        cpu = polarizations_from_item(item, t, t_end=t_end, amp_factor=AMP)
        on_gpu = ((xp.asarray(t_k), xp.asarray(C), mkn, xp.asarray(are), xp.asarray(aim)), angles)
        # cupy arrays; production's numpy arrays with xp = cupy; their kernel_item (uploaded once)
        items = {"cupy": on_gpu, "numpy": item, "kernel_item": kernel_item(item, xp)}
        for label, it in items.items():
            with self.subTest(item=label):
                with self.assertNoLogs(LOGGER, logging.WARNING):
                    gpu = polarizations_from_item(
                        it, xp.asarray(t), t_end=t_end, amp_factor=AMP, xp=xp, backend=name
                    )
                for g, c in zip(gpu, cpu):
                    self.assertIsInstance(g, xp.ndarray)
                    g = g.get()
                    self.assertEqual(g.shape, t.shape)
                    self.assertLessEqual(np.abs(g - c).max(), TOL * np.abs(c).max())
                    np.testing.assert_array_equal(g == 0, c == 0)


if __name__ == "__main__":
    unittest.main()

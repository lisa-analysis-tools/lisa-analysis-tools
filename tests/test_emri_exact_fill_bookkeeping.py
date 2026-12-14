"""The exact fill of ``EMRISparseSTFTWaveform`` without the host round trip.

The segments of a template the tracks cannot represent are filled from production's exact time
series (``_fallback_channels``: the compiled mode sum, then production's response on windows of
the data). Its bookkeeping stays on the waveform's array module:

* ``_fallback_channels`` computes the sample indices, tests their order (unsorted input is
  sorted there) and cuts them into runs on the array module; the host gets the run boundaries
  only, in one read-back, and the runs are written back with index arrays already there;
* ``kernel_item`` carries the last knot and the largest harmonic index as host values, so
  ``polarizations_from_item`` reads nothing back on a window;
* ``response_on_window`` computes the response's first time label on the host.

Each is pinned, bit for bit, to its pre-change implementation (kept here as the reference), and
the device side is checked on stand-ins: the logging device of
``tests.test_stft_track_classification`` and an opaque device array that only a kernel may read.
No FEW generator: the bookkeeping runs on a stand-in waveform with recording fakes of the
response and of the mode sum; the items are synthetic (``tests.test_emri_mode_sum_kernel``);
``response_on_window`` runs production's response on an ``EMRITDIWaveform`` built without its
FEW generator.
"""
import contextlib
import copy
import logging
import pickle
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

import lisatools.sources.emri.sparse_tracks as st
import lisatools.sources.emri.waveform as emri_waveform
import lisatools.sources.windowed_response as wr
from lisatools.sources.emri.sparse_tracks import (T_END_SLACK, KernelItem, kernel_item,
                                                  polarizations_from_item, polarizations_from_item_reference)
from lisatools.sources.emri.waveform import EMRISparseSTFTWaveform, EMRITDIWaveform
from tests.test_emri_amplitude_cubics import _OnDevice as _RaisingOnDevice
from tests.test_emri_mode_sum_kernel import AMP, MAX_INDEX, every_interval, harmonics, synthetic_item
from tests.test_stft_track_classification import _HostOnlyNumpy, _OnDevice, _StandInDevice, _assert_identical

LOGGER = "lisatools.sources.emri.sparse_tracks"
DT = 10.0
W0 = 2.0e7 - 86400.0              # waveform_t0 of the stand-in waveform
D0 = 2.0e7 + 3.7                  # data_t0: production's input samples lie 3.7 s off the data grid
LEFT, BACK, FWD = 12, 7, 5        # response margins of the fakes [samples]: runs split at gaps > 18
_REAL_WINDOW_INPUT_RANGE = wr.window_input_range


def _bits(a):
    """dtype, shape and bytes of an array or a number, device stand-ins seen without a read."""
    a = np.asarray(a.view(np.ndarray) if isinstance(a, np.ndarray) else a)
    return a.dtype.str, a.shape, a.tobytes()


# --------------------------------------------------------------------------------------------
# (a) _fallback_channels
# --------------------------------------------------------------------------------------------
def _host_bookkeeping_fallback_channels(self, item, t, n_signal, n_prod):
    """``EMRISparseSTFTWaveform._fallback_channels`` as it kept its bookkeeping on the host: the
    reference of these tests (verbatim but for the absolute imports)."""
    from lisatools.sources.emri.sparse_tracks import kernel_item, polarizations_from_item
    from lisatools.sources.windowed_response import response_margins, response_on_window, window_input_range

    xp = self.xp
    dt = float(self.dt)
    t_host = np.asarray(t.get() if hasattr(t, "get") else t, dtype=float).reshape(-1)
    out = xp.zeros((len(self.tdi_channels), t_host.size), dtype=xp.float64)
    if t_host.size == 0:
        return out
    j = np.rint((t_host - float(self.data_t0)) / dt).astype(np.int64)
    order = np.argsort(j, kind="stable")
    js = j[order]
    left, _back, fwd = response_margins(self)
    cuts = np.flatnonzero(np.diff(js) > left + fwd + 1) + 1
    span = (float(self.waveform_t0), int(n_prod))
    t_end = (int(n_signal) - 1) * dt         # FEW clock of production's last summed sample
    item = kernel_item(item, xp)             # once: every window reuses these arrays
    _psi, lam, beta = item[1]
    for a, b in zip(np.r_[0, cuts], np.r_[cuts, js.size]):
        j_lo, j_hi = int(js[a]), int(js[b - 1])
        t_out = float(self.data_t0) + np.arange(j_lo, j_hi + 1) * dt
        k0, n_in, n_zero = window_input_range(self, span, t_out[0], t_out[-1])
        n_sum = min(n_in, int(n_signal) - k0)    # summed samples of the window (then padding)
        if n_in == 0 or n_sum <= n_zero:
            continue                             # reads only zeros: production is 0 there
        hp = xp.zeros(n_in, dtype=xp.float64)
        hc = xp.zeros(n_in, dtype=xp.float64)
        # production's FEW clock: input sample k at k dt
        t_few = xp.arange(k0 + n_zero, k0 + n_sum, dtype=xp.float64) * dt
        hp[n_zero:n_sum], hc[n_zero:n_sum] = polarizations_from_item(
            item, t_few, t_end=t_end, xp=xp, backend=self.backend)
        run = response_on_window(self, span, k0, hp, hc, lam, beta, t_out)
        out[:, xp.asarray(order[a:b])] = run[:, xp.asarray(js[a:b] - j_lo)]
    return out


class _Recorder:
    """Recording fakes of the margins, the window range, the mode sum and the response of the
    waveform ``wf``. Each call is logged with the bits of its arguments; the outputs are fixed
    functions of the arguments, on the waveform's array module (the window range is the real
    one, on the fake margins)."""

    def __init__(self, wf):
        self.wf = wf
        self.calls = []

    def response_margins(self, wf):
        assert wf is self.wf
        return LEFT, BACK, FWD

    def window_input_range(self, wf, span, t_first, t_last):
        got = _REAL_WINDOW_INPUT_RANGE(wf, span, t_first, t_last)
        self.calls.append(("window", span, _bits(t_first), _bits(t_last), got))
        return got

    def polarizations_from_item(self, item, t_few, *, t_end, xp, backend):
        assert xp is self.wf.xp and backend is self.wf.backend and isinstance(item, KernelItem)
        self.calls.append(("polarizations", _bits(t_few), _bits(t_end)))
        return xp.cos(1e-3 * t_few), xp.sin(2e-3 * t_few)

    def response_on_window(self, wf, span, k0, h_plus, h_cross, ra, dec, t_out):
        self.calls.append(("response", span, k0, _bits(h_plus), _bits(h_cross), ra, dec, _bits(t_out)))
        xp = wf.xp
        ramp = xp.arange(t_out.size, dtype=xp.float64) * 0.5 + float(t_out[0]) + k0
        return xp.stack([(c + 1.0) * ramp for c in range(3)])

    def patches(self):
        return (mock.patch.multiple(wr, response_margins=self.response_margins,
                                    window_input_range=self.window_input_range,
                                    response_on_window=self.response_on_window),
                mock.patch.object(st, "polarizations_from_item", self.polarizations_from_item))


def _stand_in_waveform(xp):
    return SimpleNamespace(xp=xp, dt=DT, data_t0=D0, waveform_t0=W0, tdi_channels="XYZ",
                           backend=SimpleNamespace(name="stand-in"))


def _fill(fill, xp, item, j, samples, host_numpy=False):
    """``fill(wf, item, t, *samples)`` on a stand-in waveform of ``xp`` at the data samples ``j``
    (a device stand-in gets ``t`` on the device); returns ``(out, recorded calls)``."""
    wf = _stand_in_waveform(xp)
    t = D0 + np.asarray(j, dtype=np.int64) * DT
    if isinstance(xp, _StandInDevice):
        t = t.view(_OnDevice)
    rec = _Recorder(wf)
    with contextlib.ExitStack() as stack:
        for patch in rec.patches():
            stack.enter_context(patch)
        if host_numpy:
            for module in (emri_waveform, st):
                stack.enter_context(mock.patch.object(module, "np", _HostOnlyNumpy()))
        return fill(wf, item, t, *samples), rec.calls


#: production's (n_signal, n_prod): the data sample j is production's input sample j + 8640
SAMPLES = {"padded": (8640 + 1200, 8640 + 1600),       # summed up to data sample ~1200, then zeros
           "unpadded": (8640 + 1600, 8640 + 1600)}     # production ends with its signal


def _cases():
    runs = np.concatenate([
        np.arange(0, 50), np.arange(60, 80),          # 10 apart: one run
        np.arange(200, 260), np.arange(261, 300),     # one run
        np.arange(500, 520), [540],                   # 21 apart: two runs
        np.arange(800, 811), np.arange(828, 841),     # 18 apart (left + fwd + 1): one run
        np.arange(859, 871),                          # 19 apart: a new run
        np.arange(1180, 1230),                        # across the padded signal's end
        np.arange(1260, 1300),                        # padded: only zeros (no window)
        np.arange(1590, 1610),                        # across production's end
        np.arange(1700, 1720),                        # after production: no input
    ])
    rng = np.random.default_rng(31)
    return {"one run": np.arange(100, 400), "runs": runs, "one sample": np.array([700]),
            "unsorted": rng.permutation(np.concatenate([runs, runs[::7], runs[:3]])),
            "empty": np.zeros(0, dtype=np.int64)}


class FallbackBookkeepingTest(unittest.TestCase):
    """``_fallback_channels``: the output and every call of the response and the mode sum are
    those of the host bookkeeping, bit for bit, on numpy and on the stand-in device; there, only
    the run boundaries are read back (one read-back, two for unsorted input) and the only uploads
    are the item's arrays (``kernel_item``, once per call)."""

    def setUp(self):
        self.item = synthetic_item(harmonics(), seed=5, K=6)
        (t_k, C, mkn, are, aim), _ = self.item
        self.item_uploads = [np.shape(a) for a in (t_k, C, mkn, are, aim)]

    def test_matches_the_host_bookkeeping(self):
        fill = EMRISparseSTFTWaveform._fallback_channels
        for label, samples in SAMPLES.items():
            for name, j in _cases().items():
                with self.subTest(samples=label, case=name):
                    ref, ref_calls = _fill(_host_bookkeeping_fallback_channels, np, self.item, j, samples)
                    got, calls = _fill(fill, np, self.item, j, samples)
                    _assert_identical(got, ref)
                    self.assertEqual(calls, ref_calls)

                    device = _StandInDevice()
                    out, calls = _fill(fill, device, self.item, j, samples, host_numpy=True)
                    self.assertIsInstance(out, _OnDevice)
                    _assert_identical(out, ref)
                    self.assertEqual(calls, ref_calls)
                    num_runs = sum(c[0] == "window" for c in calls)
                    one_read = [(1 + 4 * num_runs,)]   # the order test, (a, b, j[a], j[b - 1]) per run
                    if j.size == 0:
                        self.assertEqual((device.reads, device.uploads), ([], []))
                    elif name == "unsorted":
                        self.assertEqual(device.reads, [(5,)] + one_read)
                    else:
                        self.assertEqual(device.reads, one_read)
                    if j.size:
                        self.assertEqual(device.uploads, self.item_uploads)

    def test_runs_read_only_zeros_are_skipped(self):
        """The cases cover runs merged across a gap, runs that read only zeros and runs without
        production input: fewer responses than windows, zeros there."""
        j = _cases()["runs"]
        out, calls = _fill(EMRISparseSTFTWaveform._fallback_channels, np, self.item, j, SAMPLES["padded"])
        windows = [c for c in calls if c[0] == "window"]
        self.assertEqual(len(windows), 10)
        self.assertEqual(sum(c[0] == "response" for c in calls), 7)
        self.assertEqual(sum(c[0] == "polarizations" for c in calls), 7)
        self.assertEqual(windows[-1][-1][1], 0)                        # after production: no input
        late = j >= 1260
        self.assertFalse(np.any(out[:, late]))
        self.assertTrue(np.all(out[:, ~late] != 0))


# --------------------------------------------------------------------------------------------
# (b) kernel_item
# --------------------------------------------------------------------------------------------
class _Opaque(_RaisingOnDevice):
    """A device array the host never computes with: reading it back (``.get()``, ``.item()``,
    ``.tolist()``, ``.tobytes()``, ``int()``, ``float()``, ``bool()``, iteration), indexing it, a
    ufunc or an array function of it fails the test. Only a kernel reads it (the CPU kernel
    through its buffer, as a GPU kernel reads device memory).

    Not seen: ``np.asarray`` / ``np.ascontiguousarray`` of it return a plain view (numpy calls no
    hook for an ndarray subclass), which is also how the CPU kernel's arrays are handed over
    (``xp.asarray`` with ``xp`` numpy); ``.copy()`` and ``.view()`` (they stay on the device with
    cupy)."""

    def __array_ufunc__(self, *args, **kwargs):
        raise AssertionError("the host computed with a device array")

    def __array_function__(self, *args, **kwargs):
        raise AssertionError("the host computed with a device array")

    def __getitem__(self, key):
        raise AssertionError("the host indexed a device array")

    def _read_back(self, *args, **kwargs):
        raise AssertionError("a device array was read back to the host")

    item = tolist = tobytes = __iter__ = _read_back
    __int__ = __float__ = __complex__ = __index__ = __bool__ = _read_back


class _OpaqueDevice:
    """An array module whose arrays are :class:`_Opaque` (numpy underneath)."""

    float64, int32 = np.float64, np.int32

    def asarray(self, a, dtype=None):
        return np.asarray(a, dtype=dtype).view(_Opaque)

    def ascontiguousarray(self, a, dtype=None):
        return np.ascontiguousarray(np.asarray(a, dtype=dtype)).view(_Opaque)


class KernelItemTest(unittest.TestCase):
    """``kernel_item`` carries the last knot and the largest index as host values: on a kernel
    item whose arrays only a kernel may read, ``polarizations_from_item`` gives the plain item's
    polarizations, bit for bit, through the real CPU kernel."""

    def test_unpacks_as_the_item_and_carries_host_values(self):
        item = synthetic_item(harmonics(), seed=40)
        k = kernel_item(item)
        self.assertIsInstance(k, KernelItem)
        self.assertIsInstance(k, tuple)
        (t_k, C, mkn, are, aim), (psi, lam, beta) = k
        self.assertEqual((psi, lam, beta), item[1])
        self.assertEqual(k.t_last, float(item[0][0][-1]))
        self.assertEqual(k.max_index, int(np.abs(item[0][2]).max()))
        self.assertIs(k[0][0], item[0][0])                      # a float64 host t_k: no copy
        for other in (copy.copy(k), copy.deepcopy(k), pickle.loads(pickle.dumps(k))):
            self.assertIsInstance(other, KernelItem)
            self.assertEqual((other.t_last, other.max_index), (k.t_last, k.max_index))
            np.testing.assert_array_equal(other[0][0], t_k)
        (t1, C1, _, are1, aim1), angles = item
        none = kernel_item(((t1, C1, np.zeros((0, 3), dtype=np.int64), are1[:0], aim1[:0]), angles))
        self.assertEqual(none.max_index, 0)

    def test_device_kernel_item_reads_nothing_back(self):
        item = synthetic_item(harmonics(), seed=41)
        t_k = item[0][0]
        k = kernel_item(item, _OpaqueDevice())
        self.assertTrue(all(isinstance(a, _Opaque) for a in k[0]))
        t = np.random.default_rng(42).permutation(every_interval(t_k, seed=43, per=60))
        t = np.concatenate([t, [t_k[0] - 5.0, t_k[-1] + 0.5 * T_END_SLACK, np.nan]])
        for t_end in (None, 0.5 * (t_k[2] + t_k[3]), t_k[-1] + 0.5 * T_END_SLACK):
            with self.subTest(t_end=t_end), self.assertNoLogs(LOGGER, logging.WARNING):
                got = polarizations_from_item(k, t, t_end=t_end, amp_factor=AMP)
                want = polarizations_from_item(item, t, t_end=t_end, amp_factor=AMP)
                for g, w in zip(got, want):
                    _assert_identical(g, w)
                self.assertTrue(np.any(got[0] != 0))
        for t_end in (t_k[-1] + 2 * T_END_SLACK, np.nan):
            with self.subTest(t_end=t_end), self.assertRaises(ValueError):
                polarizations_from_item(k, t, t_end=t_end, amp_factor=AMP)

    def test_index_above_the_limit_and_the_reference(self):
        item = synthetic_item([(2, 0, 1), (-2, 0, -1), (MAX_INDEX + 1, 0, 0)], seed=44)
        t = every_interval(item[0][0], seed=45, per=30)
        k = kernel_item(item)
        with self.assertLogs(LOGGER, logging.WARNING) as logs:
            got = polarizations_from_item(k, t, amp_factor=AMP)
        self.assertEqual(len(logs.records), 1)
        for g, w in zip(got, polarizations_from_item_reference(item, t, amp_factor=AMP)):
            _assert_identical(g, w)
        item = synthetic_item(harmonics(), seed=46)
        for g, w in zip(polarizations_from_item_reference(kernel_item(item), t, amp_factor=AMP),
                        polarizations_from_item_reference(item, t, amp_factor=AMP)):
            _assert_identical(g, w)


# --------------------------------------------------------------------------------------------
# (c) response_on_window
# --------------------------------------------------------------------------------------------
def _read_back_response_on_window(wf, span, k0, h_plus, h_cross, ra, dec, t_out):
    """``windowed_response.response_on_window`` as it read ``times[0]`` back: the reference of
    these tests (verbatim but for the module prefixes)."""
    xp = wf.xp
    dt = float(wf.dt)
    t_out = np.asarray(wr._host(t_out), dtype=float).reshape(-1)
    t_w0, n_prod = float(span[0]), int(span[1])
    k0 = int(k0)
    lo, hi = max(0, -k0), min(int(h_plus.shape[-1]), n_prod - k0)
    out = xp.zeros((len(wf.tdi_channels), t_out.size), dtype=xp.float64)
    if lo >= hi or t_out.size == 0:
        return out
    h_plus, h_cross = h_plus[lo:hi], h_cross[lo:hi]
    k0, n_in = k0 + lo, hi - lo

    left, _back, fwd = wr.response_margins(wf)
    s = wr._grid_shift(wf, t_w0 + k0 * dt)
    i_a = int(np.rint((t_out[0] - s - t_w0) / dt)) - k0      # window index of t_out[0]
    i_b = int(np.rint((t_out[-1] - s - t_w0) / dt)) - k0
    # outputs before int(buffer_time / dt) are not computed; production zeroes the same span
    # after its first input sample, so a window starting at production's first sample is exact
    if i_a < left and k0 > 0:
        raise ValueError(f"left margin {i_a} < {left} samples (int(buffer_time / dt)).")
    if i_b + fwd > n_in - 1 and k0 + n_in < n_prod:
        raise ValueError(f"right margin {n_in - 1 - i_b} < {fwd} samples before production's end.")

    # production's time labels: input sample k at t_w0 + k dt (merger_time 0 adds nothing)
    t_arr = (t_w0 - float(wf.waveform_t0)) + xp.arange(k0, k0 + n_in, dtype=xp.float64) * dt
    times, chans = wf._apply_response(t_arr, xp.asarray(h_plus), xp.asarray(h_cross),
                                      float(ra), float(dec), 0.0)
    j0 = int(np.rint((t_out[0] - float(times[0])) / dt))
    a, b = max(0, -j0), min(t_out.size, int(chans.shape[-1]) - j0)
    if a < b:
        out[:, a:b] = chans[:, j0 + a:j0 + b]
    return out


def _response_waveform(offset, orbits, days=4.0, dt=DT, buffer_time=10000):
    """An ``EMRITDIWaveform`` with production's response and without its FEW generator (its
    ``_apply_response`` needs none): data from 2e7 s, ``waveform_t0`` ``offset`` s before."""
    from lisatools.domains import TDSettings
    from lisatools.sources.waveformbase import TDPyResponseWaveformBase

    wf = EMRITDIWaveform.__new__(EMRITDIWaveform)
    data = TDSettings(N=int(days * 86400 / dt), dt=dt, t0=2.0e7)
    TDPyResponseWaveformBase.__init__(
        wf, waveform_t0=2.0e7 - offset, data_td_settings=data, sampling_frequency=1 / dt, orbits=orbits,
        tukey_alpha=0.5, stft_dt=2160*dt, freq_min=1e-4, freq_max=3e-2, buffer_time=buffer_time, force_backend="cpu")
    return wf


class FirstLabelTest(unittest.TestCase):
    """``response_on_window`` takes the response's first time label from the host: production's
    channels on every window, bit for bit as when it read ``times[0]`` back, with ``times`` never
    read; ``waveform_t0`` on the data grid, 3.7 s off it, and on a rounding tie (``dt / 2``)."""

    @classmethod
    def setUpClass(cls):
        from lisatools.detector import EqualArmlengthOrbits

        orbits = EqualArmlengthOrbits(force_backend="cpu")
        cls.waveforms = {name: _response_waveform(offset, orbits)
                         for name, offset in (("on the grid", 86400.0), ("3.7 s off", 1996.3),
                                              ("tie", 86405.0))}

    @classmethod
    def tearDownClass(cls):
        del cls.waveforms

    def windows(self, wf):
        """``(span, k0, h_plus, h_cross, t_out)`` of windows over the data: its start (production's
        first sample when the waveform starts less than a buffer before), inside, short ones, and
        at production's end; then a few of an input series that starts 1234.56 s after
        ``waveform_t0`` (``t_w0 - waveform_t0`` is not a whole number of samples, nor exact)."""
        rng = np.random.default_rng(50)
        dt, d0 = float(wf.dt), float(wf.data_t0)
        n_data = int(wf.domain_settings.N)
        k_data = int(np.rint((d0 - float(wf.waveform_t0)) / dt))    # production index of the data start
        n_prod = k_data + n_data - 3000
        firsts = [(0, 1300), (5000, 2000), (17000, 1), (23000, 10), (int(rng.integers(100, 20000)), 37),
                  (n_prod - k_data - 400, 400), (n_prod - k_data - 200, 260)]
        spans = [(float(wf.waveform_t0), n_prod, firsts),
                 (float(wf.waveform_t0) + 1234.56, n_prod - 123, firsts[1:4])]
        for t_w0, n, starts in spans:
            for j_first, n_out in starts:
                t_out = d0 + (j_first + np.arange(n_out)) * dt
                k0, n_in, _n_zero = wr.window_input_range(wf, (t_w0, n), t_out[0], t_out[-1])
                yield (t_w0, n), k0, rng.normal(size=n_in), rng.normal(size=n_in), t_out

    def test_emri_windows_respect_full_output_at_both_half_sample_ties(self):
        wf0 = self.waveforms["tie"]
        item = synthetic_item(harmonics(), seed=71)
        _, lam, beta = item[1]
        def mode_sum(item, t, **kw):
            return np.sin(0.0017 * t), np.cos(0.0021 * t)

        for wf in [wf0, _response_waveform(86415.0, wf0.orbits),
                   _response_waveform(-3.15, wf0.orbits, dt=6.3, buffer_time=18900)]:
            n = 17000
            t = np.arange(n) * wf.dt
            hp, hc = mode_sum(item, t)
            for unit in (True, False):
                with self.subTest(w0=wf.waveform_t0, unit=unit), contextlib.ExitStack() as stack:
                    if unit:
                        stack.enter_context(mock.patch.object(wf.response, "get_projections"))
                        stack.enter_context(mock.patch.object(wf.response, "get_tdi_delays",
                            side_effect=lambda **kw: np.ones((3, wf.response.num_pts))))
                    times, full = wf._apply_response(t, hp, hc, lam, beta, 0.0)
                    for j in [-3, -2, -1, 0, 1]:
                        target = times[-1:] + (j + 1) * wf.dt
                        actual = EMRISparseSTFTWaveform._fallback_channels(
                            wf, item, target, n, n, mode_sum=mode_sum)
                        want = full[:, [j]] if j < 0 else np.zeros((3, 1))
                        np.testing.assert_allclose(actual, want, atol=1e-12, rtol=1e-12)
                    if unit:
                        first = np.flatnonzero(full[0])[0]
                        actual = EMRISparseSTFTWaveform._fallback_channels(
                            wf, item, times[first:first+1], n, n, mode_sum=mode_sum)
                        np.testing.assert_array_equal(actual, full[:,first:first+1])

    def test_matches_the_read_back(self):
        for name, wf in self.waveforms.items():
            for i, (span, k0, hp, hc, t_out) in enumerate(self.windows(wf)):
                with self.subTest(waveform=name, window=i):
                    want = _read_back_response_on_window(wf, span, k0, hp, hc, 1.1, 0.4, t_out)
                    apply_response, labels = wf._apply_response, []

                    def opaque_times(*args, **kwargs):
                        times, chans = apply_response(*args, **kwargs)
                        labels.append(float(times[0]))
                        return times.view(_Opaque), chans

                    with mock.patch.object(wf, "_apply_response", side_effect=opaque_times):
                        got = wr.response_on_window(wf, span, k0, hp, hc, 1.1, 0.4, t_out)
                    _assert_identical(got, want)
                    self.assertTrue(np.any(got != 0))
                    # the label itself, not only its sample index, is the device's
                    self.assertEqual(len(labels), 1)
                    self.assertEqual(_bits(wr._first_label(wf, span[0], k0)), _bits(labels[0]))
        tie = self.waveforms["tie"]
        self.assertEqual(wr._grid_shift(tie, float(tie.waveform_t0)), 5.0)   # 8640.5 samples: a tie

    def test_input_before_the_data_gives_zeros(self):
        """A window whose input ends before ``data_t0``: production has no output there. The
        response returns no label; the read-back raised IndexError, the host label gives zeros."""
        wf = self.waveforms["3.7 s off"]
        n_prod = 150                       # production's last sample 506.3 s before the data
        span, t_out = (float(wf.waveform_t0), n_prod), float(wf.data_t0) + np.arange(10) * DT
        k0, n_in, n_zero = wr.window_input_range(wf, span, t_out[0], t_out[-1])
        self.assertEqual((k0, n_in), (0, n_prod))
        self.assertLess(n_zero, n_in)      # _fallback_channels evaluates such a window
        h = np.random.default_rng(51).normal(size=n_in)
        with self.assertRaises(IndexError):
            _read_back_response_on_window(wf, span, k0, h, h, 1.1, 0.4, t_out)
        got = wr.response_on_window(wf, span, k0, h, h, 1.1, 0.4, t_out)
        _assert_identical(got, np.zeros((3, 10)))


if __name__ == "__main__":
    unittest.main()

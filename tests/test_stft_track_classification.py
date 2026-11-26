"""The (row, segment) classification of ``stft_templates_from_tracks``.

Every segment of a template row is filled from the tracks, from the row's exact time series
(dense) or left zero. The classification runs on the accumulator's array module: only the
``(rows, segments)`` mode comes to the host, for the loop over the dense segments. These tests
pin the template and the classification to the implementation that classified on the host (kept
here as the reference), and check on a stand-in device that nothing else is read back and no
``(components, segments)`` array is uploaded. No FEW generator is needed: the source is
synthetic, the accumulator the real CPU one.
"""
import unittest

import numpy as np

from lisatools.stft_tracks import (SparseTrackSource, STFTTrackAccumulator, cubic_phase_error, periodic_tukey,
                                   stft_templates_from_tracks, track_half_width)

T_SEG = 1000.0
DT = 10.0
NUM_SEG = 23
SEG = 1.0e5 + T_SEG * np.arange(NUM_SEG)
N_SIDE = 4
MAX_HALF_WIDTH = 6
KW = dict(n_side=N_SIDE, cubic_tol=0.03)


def _accumulator():
    return STFTTrackAccumulator(T_SEG, 5.0 / T_SEG, 40, 0.3)


def _host_classified_templates(source, accumulator, segment_start, data_dt, *, n_side=30, cubic_tol=0.03,
                               max_half_width=None, window=None, fallback_block=20_000_000):
    """``stft_templates_from_tracks(..., return_info=True)`` as it classified on the host: the
    reference of these tests (the argument checks left out)."""
    xp = accumulator.xp
    T = accumulator.window_length
    nper = int(round(T / data_dt))
    bin_lo = int(round(accumulator.f_min / accumulator.df))

    def host(a):
        return a.get() if hasattr(a, "get") else np.asarray(a)

    seg = np.asarray(host(segment_start), dtype=float).reshape(-1)
    num_seg = seg.size
    rows = np.asarray(host(source.component_row), dtype=np.int64).reshape(-1)
    num_rows = int(source.num_rows)
    t_mid = seg + 0.5 * T
    amp, phase, f, fdot = source.eval_tracks(xp.asarray(t_mid))

    # --- classification, on the host: (C, NT) and (num_rows, NT) are small
    t_lo, t_hi = (np.asarray(host(v), dtype=float).reshape(-1, 1) for v in source.track_span())
    s_lo, s_hi = (np.asarray(host(v), dtype=float).reshape(-1, 1) for v in source.signal_span())
    in_track = (seg[None, :] >= t_lo) & (seg[None, :] + T <= t_hi)                # (C, NT)
    in_signal = (seg[None, :] < s_hi) & (seg[None, :] + T > s_lo)                 # (R, NT)
    half_width = host(track_half_width(fdot, T, n_side, xp=xp)).astype(np.int64)
    cubic = host(cubic_phase_error(fdot, t_mid, T, valid=xp.asarray(in_track), xp=xp))
    finite = host(xp.isfinite(amp).all(axis=1) & xp.isfinite(phase).all(axis=1)
                  & xp.isfinite(f).all(axis=1) & xp.isfinite(fdot).all(axis=1))
    bad = ~in_track | ~finite | ~(cubic <= cubic_tol)
    if max_half_width is not None:
        bad |= half_width > int(max_half_width)
    row_bad = np.zeros((num_rows, num_seg), dtype=bool)
    np.logical_or.at(row_bad, rows, bad)
    row_bad[np.bincount(rows, minlength=num_rows) == 0] = True   # a row without tracks is dense
    dense = in_signal & row_bad
    use_tracks = in_signal & ~row_bad
    half_width = np.where(use_tracks[rows], half_width, -1).astype(np.int32)

    out = accumulator(amp, phase, f, fdot, component_row=rows, num_rows=num_rows,
                      half_width=half_width)

    # --- dense segments: window + FFT of the exact time series, per row
    if dense.any():
        if window is not None:
            w = xp.asarray(window)
        elif accumulator.window_samples is None:
            w = periodic_tukey(nper, accumulator.window_alpha, xp=xp)
        elif 0.0 < accumulator.window_alpha < 1.0:
            from lisatools.utils.utility import tukey

            w = tukey(nper, accumulator.window_alpha, xp=xp)
        else:
            w = periodic_tukey(nper - 1, accumulator.window_alpha, xp=xp)   # alpha 0 or 1: closed forms
            w = xp.concatenate([w, w[:1]])
        offsets = xp.arange(nper) * data_dt
        nch = out.shape[1]
        per_call = max(1, int(fallback_block) // (nch * nper))
        for r in np.flatnonzero(dense.any(axis=1)):
            js = np.flatnonzero(dense[r])
            for i in range(0, js.size, per_call):
                jb = js[i:i + per_call]
                t = (xp.asarray(seg[jb])[:, None] + offsets[None, :]).reshape(-1)
                x = xp.asarray(source.td_channels(int(r), t)).reshape(nch, jb.size, nper)
                spec = data_dt * xp.fft.rfft(x * w, axis=-1)
                out[int(r)][:, xp.asarray(jb)] = spec[..., bin_lo:bin_lo + accumulator.num_freqs]
    mode = np.where(dense, 2, np.where(use_tracks, 1, 0)).astype(np.int8)
    return out, dict(mode=mode, cubic=cubic, half_width=half_width)


class _RandomTracks:
    """A :class:`SparseTrackSource` of random tracks, no relation to any physical signal.

    Five rows over ``NUM_SEG`` segments, components listed out of row order:

    * row 0: c0 chirps erratically over segments 9-15 (cubic error above the tolerance), c3's
      track starts at segment 3, c5 has an infinite fdot in segment 20: tracks and dense;
    * row 1: c1 (infinite phase in segment 0, before the row's signal) and c4 (fdot ramping
      across ``MAX_HALF_WIDTH`` at segment 12); the signal starts in segment 3: zero, then
      tracks (dense from segment 12 with the cap);
    * row 2: no component, signal over segments 5-11: dense there, zero elsewhere;
    * row 3: c2 (NaN amplitude in segment 7, track ending in segment 18), signal up to segment
      20: tracks, dense, zero;
    * row 4: c6, smooth everywhere: tracks only.

    ``td_channels`` is a fixed function of the row and the times. ``empty``: the same rows without
    any component (every row dense wherever its signal is).
    """

    num_rows = 5

    def __init__(self, xp=np, empty=False):
        self.xp = xp
        rng = np.random.default_rng(20261125)
        rows, nch, j = np.array([0, 1, 3, 0, 1, 0, 4]), 3, np.arange(NUM_SEG)
        shape = (rows.size, nch, NUM_SEG)
        amp = rng.normal(1.0, 0.5, shape)
        phase = rng.uniform(0.0, 2 * np.pi, shape)
        f = rng.uniform(0.012, 0.035, shape[:2] + (1,)) + 1e-6 * rng.normal(size=shape)
        fdot = rng.uniform(-1e-6, 1e-6, shape[:2] + (1,)) + 1e-9 * rng.normal(size=shape)
        fdot[0, :, 9:16] += 4e-7 * rng.normal(size=(nch, 7))
        fdot[4] = 3e-6 + 2e-6 * j / NUM_SEG
        fdot[5, 2, 20] = np.inf
        phase[1, 0, 0] = -np.inf
        amp[2, 1, 7] = np.nan
        t_lo, t_hi = np.full(rows.size, -np.inf), np.full(rows.size, np.inf)
        t_lo[3], t_hi[2] = SEG[3], SEG[18] + 0.5 * T_SEG
        keep = slice(0 if empty else None)
        self.component_row = rows[keep]
        self._tracks = tuple(xp.asarray(a[keep]) for a in (amp, phase, f, fdot))
        self._track_span = (t_lo[keep], t_hi[keep])
        self._signal_span = (np.array([-np.inf, SEG[3] + 0.5 * T_SEG, SEG[5], -np.inf, -np.inf]),
                             np.array([np.inf, np.inf, SEG[12], SEG[20] + 0.3 * T_SEG, np.inf]))

    def eval_tracks(self, t_anchor):
        assert t_anchor.shape == (NUM_SEG,)
        return tuple(a.copy() for a in self._tracks)

    def track_span(self):
        return self._track_span

    def signal_span(self):
        return self._signal_span

    def td_channels(self, row, t):
        xp = self.xp
        t = xp.asarray(t, dtype=float)
        return xp.stack([(1.0 + 0.2 * ch) * xp.cos(2 * np.pi * (0.015 + 0.004 * row) * t + ch)
                         for ch in range(3)])


def _assert_identical(got, ref):
    """Same dtype, shape and bits."""
    got, ref = np.ascontiguousarray(np.asarray(got)), np.ascontiguousarray(ref)
    assert (got.dtype, got.shape) == (ref.dtype, ref.shape), ((got.dtype, got.shape), (ref.dtype, ref.shape))
    np.testing.assert_array_equal(got.view(np.uint8), ref.view(np.uint8))


class ClassificationTest(unittest.TestCase):
    """Template, ``mode``, ``cubic`` and ``half_width`` equal those of the host classification."""

    def check(self, max_half_width):
        src = _RandomTracks()
        self.assertIsInstance(src, SparseTrackSource)
        kw = dict(KW, max_half_width=max_half_width)
        ref, ref_info = _host_classified_templates(src, _accumulator(), SEG, DT, **kw)
        out, info = stft_templates_from_tracks(src, _accumulator(), SEG, DT, return_info=True, **kw)
        for name in ("mode", "cubic", "half_width"):
            with self.subTest(name):
                _assert_identical(info[name], ref_info[name])
        _assert_identical(out, ref)
        _assert_identical(stft_templates_from_tracks(src, _accumulator(), SEG, DT, **kw), ref)
        mode = info["mode"]
        # the batch has rows with dense segments, rows without, and a row without components
        self.assertTrue(np.all(mode[0, :3] == 2) and mode[0, 20] == 2 and np.any(mode[0, 9:16] == 2))
        self.assertTrue(np.any(mode[0] == 1))
        np.testing.assert_array_equal(mode[2], [0] * 5 + [2] * 7 + [0] * 11)
        np.testing.assert_array_equal(mode[3], [1] * 7 + [2] + [1] * 10 + [2] * 3 + [0] * 2)
        np.testing.assert_array_equal(mode[4], 1)
        self.assertTrue(np.all(mode[1, :3] == 0))
        return mode

    def test_without_a_cap_on_the_half_width(self):
        mode = self.check(None)
        np.testing.assert_array_equal(mode[1, 3:], 1)

    def test_with_a_cap_on_the_half_width(self):
        mode = self.check(MAX_HALF_WIDTH)
        np.testing.assert_array_equal(mode[1, 3:], [1] * 9 + [2] * 11)

    def test_without_any_component(self):
        src = _RandomTracks(empty=True)
        ref, ref_info = _host_classified_templates(src, _accumulator(), SEG, DT, **KW)
        out, info = stft_templates_from_tracks(src, _accumulator(), SEG, DT, return_info=True, **KW)
        for name in ("mode", "cubic", "half_width"):
            with self.subTest(name):
                _assert_identical(info[name], ref_info[name])
        _assert_identical(out, ref)
        np.testing.assert_array_equal(info["mode"][1], [0] * 3 + [2] * 20)


class _OnDevice(np.ndarray):
    """An array of :class:`_StandInDevice`: what is computed from it stays on the device, mixing
    it with a host array fails (as with cupy), and reading it back (``.get()``) is logged."""

    device = None

    def get(self):
        _OnDevice.device.reads.append(self.shape)
        return self.view(np.ndarray).copy()

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        if method == "at":
            raise TypeError("ufunc.at is numpy only")
        out = kwargs.get("out") or ()
        if any(type(a) is np.ndarray for a in inputs + out):
            raise TypeError(f"{ufunc.__name__} of a host array and a device array")
        inputs = tuple(a.view(np.ndarray) if isinstance(a, _OnDevice) else a for a in inputs)
        if out:
            kwargs["out"] = tuple(o.view(np.ndarray) for o in out)
        result = getattr(ufunc, method)(*inputs, **kwargs)
        if out:
            return out[0] if len(out) == 1 else out
        return _on_device(result)

    def __array_function__(self, func, types, args, kwargs):
        flat = [b for a in args for b in (a if isinstance(a, (list, tuple)) else (a,))]
        if any(type(a) is np.ndarray for a in flat):
            raise TypeError(f"{func.__name__} of a host array and a device array")
        return _on_device(super().__array_function__(func, types, args, kwargs))


def _on_device(a):
    if isinstance(a, np.ndarray):
        return a.view(_OnDevice)
    if isinstance(a, (list, tuple)):
        return type(a)(_on_device(b) for b in a)
    return a


class _StandInDevice:
    """numpy dressed as a device array module: every array it makes is an :class:`_OnDevice`.
    Logs the shapes of the host arrays uploaded (``asarray`` / ``array`` / ``ascontiguousarray``
    of a host array) and of the device arrays read back."""

    _UPLOADS = ("asarray", "array", "ascontiguousarray")

    def __init__(self):
        self.reads, self.uploads = [], []
        _OnDevice.device = self

    def __getattr__(self, name):
        obj = getattr(np, name)
        if isinstance(obj, type) or not callable(obj):
            return obj

        def call(*args, **kwargs):
            if name in self._UPLOADS and not isinstance(args[0], _OnDevice):
                self.uploads.append(np.shape(args[0]))
            return _on_device(obj(*args, **kwargs))

        return call


class StaysOnTheArrayModuleTest(unittest.TestCase):
    """With every array of the accumulator's module on a stand-in device, the classification
    reads back only the ``(rows, segments)`` mode and uploads no ``(components, segments)``
    array; ``cubic`` and ``half_width`` are returned on the device."""

    def test_only_the_mode_comes_to_the_host(self):
        ref, ref_info = _host_classified_templates(_RandomTracks(), _accumulator(), SEG, DT,
                                                   max_half_width=MAX_HALF_WIDTH, **KW)
        device = _StandInDevice()
        acc = _accumulator()
        acc.xp = device
        src = _RandomTracks(xp=device)
        device.reads.clear()
        device.uploads.clear()
        out, info = stft_templates_from_tracks(src, acc, SEG, DT, max_half_width=MAX_HALF_WIDTH,
                                               return_info=True, **KW)
        rows_by_seg = (src.num_rows, NUM_SEG)
        self.assertTrue(device.reads)
        self.assertEqual(set(device.reads), {rows_by_seg})
        comps_by_seg = (src.component_row.size, NUM_SEG)
        self.assertNotIn(comps_by_seg, device.uploads)
        self.assertNotIn(rows_by_seg, device.uploads)
        self.assertIs(type(info["mode"]), np.ndarray)
        self.assertIsInstance(info["cubic"], _OnDevice)
        self.assertIsInstance(info["half_width"], _OnDevice)
        self.assertIsInstance(out, _OnDevice)
        for got, want in ((out, ref), (info["mode"], ref_info["mode"]), (info["cubic"], ref_info["cubic"]),
                          (info["half_width"], ref_info["half_width"])):
            _assert_identical(got, want)


if __name__ == "__main__":
    unittest.main()

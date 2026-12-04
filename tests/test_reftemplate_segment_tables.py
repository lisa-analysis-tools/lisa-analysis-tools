"""Backend 1 of ``lisatools.reftemplate``, :class:`SegmentTables`, on a synthetic source.

Three linear chirps (``tests/_reftemplate_synthetic.py``) seen on 6 h segments of 6 days of data,
the signal stopping at 5.3 days. The truth is the exact template of a proposal minus that of the
reference, both as the fallback makes them.
"""

from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np

from lisatools.reftemplate import segment_grid
from lisatools.reftemplate.segment_tables import SegmentTables

try:
    from tests._reftemplate_synthetic import ChirpTracks, stub_waveform, toy_fallback
except ImportError:  # direct invocation from inside tests/
    from _reftemplate_synthetic import ChirpTracks, stub_waveform, toy_fallback

DAY, HOUR, DT = 86400.0, 3600.0, 10.0
NPERSEG = 2160  # 6 h segments
SEGMENT = NPERSEG * DT
T_END = 5.3 * DAY  # where the reference's signal stops
TAIL = 12 * HOUR


def _grid(overlap=1, nperseg=NPERSEG):
    """Hann-windowed segments (6 h by default) over 6 days, band 1e-4 to 3e-2 Hz."""
    stub = stub_waveform(int(6 * DAY / DT), DT, nperseg, freq_min=1e-4, freq_max=3e-2)
    return segment_grid(stub, overlap=overlap, window=np.hanning(nperseg))


def _chirps(offsets, t_end=T_END, **kwargs):
    """Chirps with rows ``offsets`` ``(da, df, dphi)``, ``(3,)`` or ``(R, 3)``."""
    return ChirpTracks(np.atleast_2d(offsets), t_end=t_end, **kwargs)


class _PerChannelChirps(ChirpTracks):
    """The chirps with their carrier repeated over the three channels."""

    def carrier(self, t):
        return np.repeat(super().carrier(t), 3, axis=2)


def _per_channel(offsets, t_end=T_END):
    return _PerChannelChirps(np.atleast_2d(offsets), t_end=t_end)


def _referenced(grid, t_end=T_END, reference=None, n_side=60, chirps=_chirps, **kwargs):
    """A :class:`SegmentTables` on ``grid`` whose reference is the unperturbed ``chirps`` (tracks
    ``reference`` at any time, when given)."""
    backend = SegmentTables(grid, tail=TAIL, n_side=n_side, **kwargs)
    tracks0 = chirps((0.0, 0.0, 0.0), t_end) if reference is None else reference
    backend.set_reference(tracks0, lambda nodes: chirps((0.0, 0.0, 0.0), t_end))
    return backend


def _without_exact_channels(tracks):
    """The same tracks, without the optional ``exact_channels``."""
    names = ("num_rows", "num_components", "ok", "envelope", "carrier", "span", "signal_span")
    return SimpleNamespace(**{name: getattr(tracks, name) for name in names})


class SegmentTablesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.grid = _grid()
        cls.backend = _referenced(cls.grid)
        cls.tab = np.flatnonzero(cls.backend.segment_mode == 1)
        cls.exact = np.flatnonzero(cls.backend.segment_mode == 2)
        cls.ref_offsets = (0.0, 0.0, 0.0)
        cls.near = (1e-3, 0.15 / (np.pi * SEGMENT), 0.0)  # pi df T = 0.15 rad per half segment
        cls.nearer = (1e-3, 0.015 / (np.pi * SEGMENT), 0.0)

    def delta(self, offsets, backend=None, chirps=_chirps):
        """``delta`` of every row of ``offsets``, ``(R, 3, NT, NF)``."""
        backend = self.backend if backend is None else backend
        tracks = chirps(offsets)
        values = backend.relative_envelope(tracks)
        return backend.delta(values, tracks, np.arange(tracks.num_rows))

    def truth(self, offsets, grid):
        """The fallback's template of ``offsets`` minus the reference's, ``(R, 3, NT, NF)``."""
        fallback = toy_fallback(lambda params: _chirps(np.stack(params, axis=-1)), grid)
        return fallback(*np.atleast_2d(offsets).T)[0] - fallback(*self.ref_offsets)[0]

    def positive_half(self, offsets, grid, segments):
        """``0.5 dt fft(w sum_c E exp(i Psi))`` of ``offsets`` minus the reference's on
        ``segments`` (where the signal is not tapered): what the tables model, without the
        negative-frequency image. ``(R, 3, len(segments), NF)``."""
        times = grid.times(segments)

        def half(offs):
            tracks = _chirps(offs)
            z = tracks.envelope(times.ravel()) * np.exp(1j * tracks.carrier(times.ravel()))
            z = z.sum(axis=1).reshape(tracks.num_rows, 3, *times.shape)
            spectrum = 0.5 * grid.dt * np.fft.fft(grid.window * z, axis=-1)
            return spectrum[..., grid.bin_lo : grid.bin_lo + grid.num_freqs]

        return half(offsets) - half(self.ref_offsets)

    def rel(self, offsets, segments, backend=None, positive_half=False):
        """``|delta - truth| / |truth|`` on ``segments``; the truth is the fallback's difference,
        or its positive-frequency half alone."""
        backend = self.backend if backend is None else backend
        if positive_half:
            truth = self.positive_half(offsets, backend.grid, segments)
        else:
            truth = self.truth(offsets, backend.grid)[:, :, segments]
        error = self.delta(offsets, backend)[:, :, segments] - truth
        return np.linalg.norm(error) / np.linalg.norm(truth)

    def test_reference_gives_exactly_zero(self):
        self.assertEqual(np.abs(self.delta(self.ref_offsets)).max(), 0.0)

    def test_tables_follow_a_small_change(self):  # df with pi * df * T = 0.15 rad, da = 1e-3
        self.assertLess(self.rel(self.near, self.tab), 3e-4)  # measured 8.6e-5

    def test_error_scales_as_the_cube_of_the_phase(self):  # df / 10: relative error ~100x smaller
        # against the full truth, a floor of ~5e-6: the negative-frequency image the tables leave
        # out and the band truncation at n_side
        self.assertLess(self.rel(self.nearer, self.tab), 2e-5)  # measured 5.8e-6
        # without both (positive-frequency half, wide band, double), only the quadratic's error:
        # cubic in the phase per half segment
        wide = _referenced(self.grid, n_side=240, precision="double")
        near, nearer = (
            self.rel(o, self.tab, wide, positive_half=True) for o in (self.near, self.nearer)
        )
        self.assertGreater(near / nearer, 50)  # measured 213

    def test_exact_segments_are_exact(self):  # grid.transform of the same samples on both sides
        exact = (self.delta(self.near) - self.truth(self.near, self.grid))[:, :, self.exact]
        self.assertEqual(np.abs(exact).max(), 0.0)

    def test_modes(self):  # segments past the taper + tail are 0; the 12 h before t_hi are 2
        with self.subTest("signal to 5.3 d: the tail and the segments after it are exact"):
            self.assertEqual(self.backend.segment_mode.dtype, np.int8)
            np.testing.assert_array_equal(self.backend.segment_mode, np.repeat([1, 2], [19, 5]))
            self.assertEqual(self.backend.nodes.size, 2 * 19 + 1)  # shared ends are one node
        with self.subTest("signal to 4.4 d: segments from 4.4 d + 12 h on are zero"):
            backend = _referenced(self.grid, t_end=4.4 * DAY)
            np.testing.assert_array_equal(backend.segment_mode, np.repeat([1, 2, 0], [15, 5, 4]))
            self.assertEqual(backend._need, (0.0, 15 * SEGMENT))
            self.assertEqual(backend._limit, (-np.inf, 20 * SEGMENT))
        with self.subTest("signal from 2 d: segments ending 12 h before it are zero"):
            backend = _referenced(self.grid, chirps=lambda o, t: _chirps(o, t, t_lo=2 * DAY))
            np.testing.assert_array_equal(
                backend.segment_mode, np.repeat([0, 2, 1, 2], [6, 2, 11, 5])
            )
            self.assertEqual(backend._limit, (6 * SEGMENT, np.inf))
            for t_lo, ok in ((1.4 * DAY, False), (1.6 * DAY, True)):  # signal from 33.6 h, 38.4 h
                values = backend.relative_envelope(_chirps(self.ref_offsets, t_lo=t_lo))
                self.assertEqual(values.ok[0], ok)
        with self.subTest("exact segments need exact_channels"):
            with self.assertRaisesRegex(ValueError, "exact_channels"):
                _referenced(self.grid, reference=_without_exact_channels(_chirps(self.ref_offsets)))
            proposal = _without_exact_channels(_chirps(self.near))
            values = self.backend.relative_envelope(proposal)
            with self.assertRaisesRegex(ValueError, "exact_channels"):
                self.backend.delta(values, proposal, np.arange(1))
        with self.subTest("no segment can use tables"):  # the tracks end 14.4 h into the data
            with self.assertRaisesRegex(ValueError, "No segment can use tables"):
                _referenced(self.grid, t_end=0.6 * DAY)
        with self.subTest("a reference without components"):  # envelope (1, 0, 3, M)
            none = lambda offsets, t_end: _chirps(offsets, t_end, f0=(), fdot=(), amp=())
            with self.assertRaisesRegex(ValueError, "0 components"):
                _referenced(self.grid, chirps=none)
        with self.subTest("a band wider than max_width makes the segment exact"):
            widest = self.backend.tables.shape[-1]
            narrow = _referenced(self.grid, max_width=widest - 1)
            moved = (self.backend.segment_mode == 1) & (narrow.segment_mode == 2)
            self.assertTrue(moved.any())
            self.assertLess(narrow.tables.shape[-1], widest)
            np.testing.assert_array_equal(
                narrow.segment_mode[~moved], self.backend.segment_mode[~moved]
            )

    def test_overlapping_grid(self):
        backend = _referenced(_grid(overlap=4))
        tab = np.flatnonzero(backend.segment_mode == 1)
        self.assertEqual(tab.size, 73)  # starts every 1.5 h up to 108 h
        self.assertLess(self.rel(self.near, tab, backend), 2.5e-4)  # measured 8.5e-5
        self.assertLess(self.rel(self.nearer, tab, backend), 1.7e-5)  # measured 5.6e-6

    def test_single_precision_adds_little(self):
        double = _referenced(self.grid, precision="double")
        delta32, delta64 = self.delta(self.near), self.delta(self.near, double)
        self.assertEqual((delta32.dtype, double.tables.dtype), (np.complex128, np.complex128))
        self.assertEqual(self.backend.tables.dtype, np.complex64)
        self.assertLess(np.linalg.norm(delta32 - delta64) / np.linalg.norm(delta64), 1e-6)

    def test_odd_segment_length(self):  # the centre nodes fall half-way between two samples
        backend = _referenced(_grid(nperseg=NPERSEG - 1))
        tab = np.flatnonzero(backend.segment_mode == 1)
        self.assertEqual(np.count_nonzero(backend.nodes % DT), tab.size)
        self.assertLess(self.rel(self.near, tab, backend), 3e-4)

    def test_carrier_per_channel(self):  # tables per channel: the same delta, bit for bit
        backend = _referenced(self.grid, chirps=_per_channel)
        self.assertEqual(backend.tables.shape[2], 3)
        np.testing.assert_array_equal(
            self.delta(self.near, backend, _per_channel), self.delta(self.near)
        )

    def test_memory_budget_only_sets_the_blocks(self):  # one segment per block: the same delta
        backend = _referenced(self.grid, max_elements=1)
        np.testing.assert_array_equal(self.delta(self.near, backend), self.delta(self.near))

    def test_row_that_stops_early_is_not_ok(self):  # its tracks end inside the tables
        values = self.backend.relative_envelope(_chirps(self.near, t_end=4 * DAY))
        self.assertFalse(values.ok[0])
        self.assertEqual(self.backend.drift(values)[0], np.inf)

    def test_rows_are_independent(self):
        batch = np.array([self.near, self.ref_offsets, self.nearer])
        together = self.delta(batch)
        for row, offsets in enumerate(batch):
            np.testing.assert_array_equal(together[row], self.delta(offsets)[0])
        tracks = _chirps(batch)
        some = self.backend.delta(self.backend.relative_envelope(tracks), tracks, np.array([2, 0]))
        np.testing.assert_array_equal(some, together[[2, 0]])


if __name__ == "__main__":
    unittest.main()

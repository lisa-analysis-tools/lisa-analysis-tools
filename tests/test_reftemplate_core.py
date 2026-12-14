"""Core of ``lisatools.reftemplate`` on a synthetic source (NumPy only).

The toy source is three linear chirps (``tests/_reftemplate_synthetic.py``) with parameters
``(da, df, dphi)``. The correction is a made-up linear rule: only the plumbing of
:class:`HeterodynedTemplate` and :class:`Correction` is under test, plus the segment grid.
"""

from __future__ import annotations

import unittest

import numpy as np

from lisatools.reftemplate import (
    CarrierTracks,
    Correction,
    HeterodynedTemplate,
    NodeTracks,
    segment_grid,
)
from lisatools.utils.utility import tukey

try:
    from tests._reftemplate_synthetic import ChirpTracks, stub_waveform, toy_fallback
except ImportError:  # direct invocation from inside tests/
    from _reftemplate_synthetic import ChirpTracks, stub_waveform, toy_fallback

DAY = 86400.0
#: The toy tracks span 6 days; the test backend puts 5 nodes on it, 1.5 days apart.
NODE_SPACING = 6 * DAY / 4


def _chirps(params):
    """Tracks of the toy source; ``params = (da, df, dphi)``, each a scalar or a ``(B,)`` array."""
    return ChirpTracks(np.stack(np.broadcast_arrays(*map(np.atleast_1d, params)), axis=-1))


def _tracks_of(params, nodes, **kwargs):
    return _chirps(params)


def _broken_at_nodes(broken):
    """A ``tracks_of`` whose tracks at the nodes are ``broken(tracks, nodes)``."""

    def tracks_of(params, nodes, **kwargs):
        tracks = _chirps(params)
        return tracks if nodes is None else broken(tracks, nodes)

    return tracks_of


class _LinearBackend(Correction):
    """Five equally spaced nodes, consecutive pairs and a made-up linear ``delta``. The signal
    must stay within a day of the nodes."""

    def __init__(self, tail):
        super().__init__(precision="double")
        self.tail = tail

    def _prepare(self, tracks0):
        t_lo, t_hi = tracks0.span()
        nodes = np.linspace(t_lo[0], t_hi[0], 5)
        self._pairs = np.stack([np.arange(4), np.arange(1, 5)], axis=1)
        self._need = (nodes[0], nodes[-1])
        self._limit = (nodes[0] - DAY, nodes[-1] + DAY)
        return nodes

    def delta(self, values, tracks, rows):
        return values.dz.sum(axis=(1, 3))[rows][:, :, None, None] * np.ones(self.tail)


class HeterodynedTemplateTest(unittest.TestCase):
    def setUp(self):
        self.stub = stub_waveform(640, 5.0, 64)
        self.grid = segment_grid(self.stub)
        self.fallback = toy_fallback(_chirps, self.grid)
        self.theta0 = (0.0, 0.0, 0.0)
        self.tail = self.fallback(*self.theta0)[0].shape[1:]
        self.backend = _LinearBackend(self.tail)
        self.calls = []  # parameters of every call self.het makes to its fallback

        def recorded(*params, **kwargs):
            self.calls.append(params)
            return self.fallback(*params, **kwargs)

        self.het = HeterodynedTemplate(recorded, _tracks_of, self.backend, max_drift=0.6)
        self.near = (0.01, 2e-8, 0.05)  # drift 2 pi * 2e-8 Hz * NODE_SPACING = 0.016 rad per pair
        self.far = (0.0, 3.0 / (2 * np.pi * NODE_SPACING), 0.0)  # drift 3 rad per pair
        self.batch = tuple(np.array([n, f, n]) for n, f in zip(self.near, self.far))
        self.one_cycle = ChirpTracks([[0.0, 1.0 / NODE_SPACING, 0.0]])

    def test_call_before_reference_raises(self):
        with self.assertRaisesRegex(RuntimeError, "set_reference"):
            self.het(*self.theta0)

    def test_reference_returns_the_fallback_bit_for_bit(self):
        self.het.set_reference(*self.theta0)
        out = self.het(*self.theta0)
        np.testing.assert_array_equal(out[0], self.fallback(*self.theta0)[0])
        self.assertTrue(self.het.last_heterodyned.all())

    def test_far_row_is_the_fallback_bit_for_bit(self):
        self.het.set_reference(*self.theta0)
        out = self.het(*self.far)
        np.testing.assert_array_equal(out[0], self.fallback(*self.far)[0])
        self.assertFalse(self.het.last_heterodyned.any())

    def test_mixed_batch_keeps_the_order(self):  # rows: near, far, near
        self.het.set_reference(*self.theta0)
        out = self.het(*self.batch)
        np.testing.assert_array_equal(self.het.last_heterodyned, [True, False, True])
        # checked before the last line calls the object again
        self.assertEqual(self.het.last_drift.shape, (3,))
        self.assertEqual((self.het.num_heterodyned, self.het.num_fallback), (2, 1))
        self.assertEqual(len(self.calls), 2)  # the reference, then the fallback on row 1 only
        np.testing.assert_array_equal(_chirps(self.calls[1]).offsets, [self.far])
        for extra, expected in zip(out[1:], self.fallback(*self.batch)[1:]):
            np.testing.assert_array_equal(extra, expected)
        np.testing.assert_array_equal(out[0][1], self.fallback(*self.far)[0][0])
        near = self.het(*self.near)[0][0]
        np.testing.assert_array_equal(out[0][0], near)
        np.testing.assert_array_equal(out[0][2], near)

    def test_row_not_ok_or_not_finite_falls_back(self):
        def corrupted(params, nodes, **kwargs):
            """Proposal rows: 1 has lost a component, 2 has a NaN at a node. Reference: clean."""
            tracks = _chirps(params)
            if tracks.num_rows == 1:
                return tracks
            envelope = tracks.envelope(nodes)
            envelope[2, 0, 0, 2] = np.nan
            spans = tracks.span(), tracks.signal_span()
            return NodeTracks(nodes, envelope, tracks.carrier(nodes), *spans, ok=[1, 0, 1])

        het = HeterodynedTemplate(self.fallback, corrupted, _LinearBackend(self.tail))
        het.set_reference(*self.theta0)
        out = het(*(np.full(3, p) for p in self.near))
        np.testing.assert_array_equal(het.last_heterodyned, [True, False, False])
        np.testing.assert_array_equal(het.last_drift[1:], np.inf)
        self.assertTrue(np.isfinite(out[0]).all())
        fallback = self.fallback(*self.near)[0][0]
        np.testing.assert_array_equal(out[0][1], fallback)
        np.testing.assert_array_equal(out[0][2], fallback)
        self.het.set_reference(*self.theta0)
        np.testing.assert_array_equal(out[0][0], self.het(*self.near)[0][0])  # row 0 untouched

    def test_drift_is_not_aliased(self):  # one cycle per node spacing
        self.het.set_reference(*self.theta0)
        self.assertGreater(
            self.backend.drift(self.backend.relative_envelope(self.one_cycle))[0], 6.0
        )

    def test_envelope_zero_at_nodes_does_not_drift(self):  # a signal that starts later
        def silent_at_first_two_nodes(tracks, nodes):
            envelope = tracks.envelope(nodes)
            envelope[..., 0] = 0.0 * envelope[..., 0]  # signed zeros of both signs
            envelope[..., 1] = -0.0 * envelope[..., 1]
            spans = tracks.span(), tracks.signal_span()
            return NodeTracks(nodes, envelope, tracks.carrier(nodes), *spans)

        self.het.set_reference(*self.theta0)
        self.het.tracks_of = _broken_at_nodes(silent_at_first_two_nodes)
        self.het(*self.theta0)
        self.assertEqual(self.het.last_drift[0], 0.0)
        self.assertTrue(self.het.last_heterodyned[0])
        self.het(0.0, 0.0, 2.0)  # a constant phase offset: no drift either (pi before the fix)
        self.assertLess(self.het.last_drift[0], 1e-9)
        self.assertTrue(self.het.last_heterodyned[0])

    def test_span_rules_and_component_count(self):
        self.het.set_reference(*self.theta0)
        refused = {
            "ends before the last node": ChirpTracks([0, 0, 0], t_end=5 * DAY),
            "signal starts before the limit": ChirpTracks([0, 0, 0], t_lo=-2 * DAY),
            "four components": ChirpTracks([0, 0, 0], f0=(2e-3,) * 4, fdot=(0,) * 4, amp=(1,) * 4),
        }
        for name, tracks in refused.items():
            with self.subTest(name):
                values = self.backend.relative_envelope(tracks)
                self.assertFalse(values.ok[0])
                self.assertEqual(self.backend.drift(values)[0], np.inf)
        inside = ChirpTracks([0, 0, 0], t_lo=-0.5 * DAY)  # starts early, within the limit
        self.assertTrue(self.backend.relative_envelope(inside).ok[0])

    def test_reference_that_fails_its_own_rule_is_refused(self):
        def nan_at_a_node(tracks, nodes):
            envelope = tracks.envelope(nodes)
            envelope[0, 0, 0, 2] = np.nan
            spans = tracks.span(), tracks.signal_span()
            return NodeTracks(nodes, envelope, tracks.carrier(nodes), *spans)

        breaks = {
            "not finite at a node": nan_at_a_node,
            "not ok": lambda tracks, nodes: ChirpTracks(tracks.offsets, ok=[False]),
            "span short of the nodes": lambda tracks, nodes: ChirpTracks(
                tracks.offsets, t_end=5 * DAY
            ),
        }
        for name, broken in breaks.items():
            with self.subTest(name):
                het = HeterodynedTemplate(self.fallback, _tracks_of, _LinearBackend(self.tail))
                het.set_reference(*self.theta0)  # a valid reference first: it must be dropped
                het.tracks_of = _broken_at_nodes(broken)
                with self.assertRaisesRegex(ValueError, "validity rule"):
                    het.set_reference(*self.theta0)
                self.assertIsNone(het.correction.E0)
                with self.assertRaisesRegex(RuntimeError, "set_reference"):
                    het(*self.near)

    def test_forgotten_hook_is_named(self):
        class Forgetful(_LinearBackend):
            def _prepare(self, tracks0):
                nodes = super()._prepare(tracks0)
                self._limit = None
                return nodes

        het = HeterodynedTemplate(self.fallback, _tracks_of, Forgetful(self.tail))
        with self.assertRaisesRegex(NotImplementedError, "_limit"):
            het.set_reference(*self.theta0)
        # hooks left by a previous reference do not count
        backend = _LinearBackend(self.tail)
        HeterodynedTemplate(self.fallback, _tracks_of, backend).set_reference(*self.theta0)
        backend._prepare = lambda tracks0: np.linspace(0.0, 6 * DAY, 5)  # sets no hook
        with self.assertRaisesRegex(NotImplementedError, "_pairs"):
            backend.set_reference(_chirps(self.theta0), lambda nodes: _chirps(self.theta0))
        self.assertIsNone(backend._need)

    def test_fallback_on_another_grid_raises(self):  # would broadcast silently into the batch
        def lopsided(*params, **kwargs):
            """The reference's template keeps one bin, every other call all of them."""
            template, *extras = self.fallback(*params)
            return (template if np.ndim(params[1]) else template[..., :1], *extras)

        het = HeterodynedTemplate(lopsided, _tracks_of, _LinearBackend(self.tail[:-1] + (1,)))
        het.set_reference(*self.theta0)
        with self.assertRaisesRegex(ValueError, "same grid"):
            het(*self.batch)

    def test_last_reason_names_the_rule_a_row_fails(self):
        def per_row_faults(tracks, nodes):
            """Rows: 0 clean, 1 not ok, 2 short of the last node, 3 signal before the limit,
            4 NaN at a node, 5 clean (its parameters drift)."""
            envelope = tracks.envelope(nodes)
            envelope[4, 0, 0, 2] = np.nan
            t_lo, t_hi = (v.copy() for v in tracks.span())
            t_hi[2], t_lo[3] = 5 * DAY, -2 * DAY
            ok = [1, 0, 1, 1, 1, 1]
            return NodeTracks(
                nodes, envelope, tracks.carrier(nodes), (t_lo, t_hi), (t_lo, t_hi), ok
            )

        self.het.set_reference(*self.theta0)
        self.het.tracks_of = _broken_at_nodes(per_row_faults)
        self.het(*(np.array([n] * 5 + [f]) for n, f in zip(self.near, self.far)))
        expected = ["heterodyned", "tracks", "span", "limit", "not finite", "drift"]
        np.testing.assert_array_equal(self.het.last_reason, expected)
        four = ChirpTracks([0, 0, 0], f0=(2e-3,) * 4, fdot=(0,) * 4, amp=(1,) * 4)
        self.het.tracks_of = lambda params, nodes, **kwargs: four
        self.het(*self.theta0)
        np.testing.assert_array_equal(self.het.last_reason, ["components"])

    def test_list_parameters(self):  # a mixed batch given as lists
        self.het.set_reference(*self.theta0)
        expected = self.het(*self.batch)
        for got, want in zip(self.het(*(list(p) for p in self.batch)), expected):
            np.testing.assert_array_equal(got, want)

    def test_keywords_are_shared_unless_declared_per_row(self):
        modes = [(2, 2, 0), (3, 3, 0), (4, 4, 0)]  # one list shared by the three proposals
        frequencies = np.array([0.1, 0.2, 0.3])

        def fallback(*params, mode_selection, start_freq):
            self.assertIs(mode_selection, modes)
            self.assertIs(start_freq, frequencies)
            return self.fallback(*params)

        het = HeterodynedTemplate(fallback, _tracks_of, self.backend)
        kw = dict(mode_selection=modes, start_freq=frequencies)
        het.set_reference(*self.theta0, **kw)
        het(*self.batch, **kw)
        np.testing.assert_array_equal(het.last_heterodyned, [True, False, True])

    def test_extras_keep_their_shape(self):  # per-row extras need not be 1-D
        def paired(*params, **kwargs):
            template, start_freqs, start_times = self.fallback(*params)
            return template, np.stack([start_freqs, start_times], axis=-1)

        het = HeterodynedTemplate(paired, _tracks_of, _LinearBackend(self.tail))
        het.set_reference(*self.theta0)
        near2 = tuple(np.full(2, p) for p in self.near)
        np.testing.assert_array_equal(het(*near2)[1], paired(*near2)[1])

    def test_delta_of_another_shape_raises(self):  # (..., 1) would broadcast silently
        het = HeterodynedTemplate(self.fallback, _tracks_of, _LinearBackend(self.tail[:-1] + (1,)))
        het.set_reference(*self.theta0)
        with self.assertRaisesRegex(ValueError, "shape"):
            het(*self.near)

    def test_node_tracks_answer_only_at_their_nodes(self):
        nodes = np.linspace(0.0, 1.0, 5)
        envelope, carrier = np.ones((1, 2, 3, 5), complex), np.zeros((1, 2, 1, 5))
        tracks = NodeTracks(nodes, envelope, carrier, (0.0, 1.0), (0.0, 1.0))
        self.assertIsInstance(tracks, CarrierTracks)
        self.assertIsInstance(self.one_cycle, CarrierTracks)
        self.assertTrue(tracks.ok.all())
        np.testing.assert_array_equal(tracks.span()[1], [1.0])
        with self.assertRaises(ValueError):
            tracks.envelope(nodes[:3])

    def test_segment_grid_contiguous_and_overlapping(self):
        stub = self.stub  # nperseg=64, N=640, dt=5, tukey_alpha=0.5
        g = segment_grid(stub)
        np.testing.assert_array_equal(g.start, np.arange(10) * 64)
        g4 = segment_grid(stub, overlap=4)
        np.testing.assert_array_equal(g4.start, np.arange(37) * 16)
        self.assertEqual(g4.times([1])[0, 0], stub.data_t0 + 16 * 5.0)
        # the band of TDWaveformBase.fft: bins 1..9 of 1/320 Hz lie in [1e-4, 3e-2] Hz
        self.assertEqual((g.bin_lo, g.num_freqs), (1, 9))
        np.testing.assert_array_equal(g.window, tukey(64, 0.5))
        x = np.random.default_rng(1).standard_normal((2, 64))
        np.testing.assert_array_equal(g.transform(x), 5.0 * np.fft.rfft(g.window * x)[:, 1:10])
        self.assertNotEqual(g, segment_grid(stub))  # equality is identity, no array comparison
        self.assertIn(g, {g})
        with self.assertRaises(ValueError):
            segment_grid(stub, overlap=3)
        with self.assertRaisesRegex(ValueError, "tukey_alpha"):
            segment_grid(stub_waveform(640, 5.0, 64, tukey_alpha=0.0))
        ones = segment_grid(stub_waveform(640, 5.0, 64, tukey_alpha=0.0), window=np.ones(64))
        np.testing.assert_array_equal(ones.window, 1.0)
        stub.analysis_domain = "FD"
        with self.assertRaises(ValueError):
            segment_grid(stub)

    def test_place_puts_a_local_template_on_the_grid(self):
        g = self.grid
        local = (np.arange(3 * 2 * g.num_freqs) + 1.0).reshape(1, 3, 2, g.num_freqs) * (1 + 1j)
        out = g.place(local, np.array([g.t0 + 3 * g.duration]))
        self.assertEqual(out.shape, (1, 3, g.start.size, g.num_freqs))
        np.testing.assert_array_equal(out[:, :, 3:5], local)
        self.assertFalse(np.delete(out, [3, 4], axis=2).any())
        cropped = g.place(local, np.array([g.t0 + 9 * g.duration]))  # only its first segment fits
        np.testing.assert_array_equal(cropped[:, :, 9], local[:, :, 0])
        self.assertFalse(cropped[:, :, :9].any())


if __name__ == "__main__":
    unittest.main()

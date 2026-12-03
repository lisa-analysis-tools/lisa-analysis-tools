"""Backend 2 of ``lisatools.reftemplate`` (:class:`DenseTracks`) and its marching node grid.

Synthetic source (NumPy only): four linear chirps over 2 d at 5 s, the fourth of zero amplitude
(``tests/_reftemplate_synthetic.py``). The nodes are the marching grid of the chirps' analytic
frequency and amplitude; ``to_domain`` is the identity, so ``dh`` is a time series and the truth
is the exact series of the proposal minus the reference's.
"""

from __future__ import annotations

import unittest
import warnings

import numpy as np

from lisatools.reftemplate.dense_tracks import DenseTracks
from lisatools.reftemplate.marching import marching_grid

try:
    from tests._reftemplate_synthetic import ChirpTracks
except ImportError:  # direct invocation from inside tests/
    from _reftemplate_synthetic import ChirpTracks

DAY = 86400.0
T = 2 * DAY
TIMES = np.arange(0.0, T, 5.0)
F0 = (2e-3, 3.1e-3, 4.7e-3, 2.5e-3)
FDOT = (2e-10, -1e-10, 5e-10, 1e-10)
AMP = (1.0, 0.6, 0.3, 0.0)


class _FadingChirps(ChirpTracks):
    """The chirps with component 0 fading in linearly from zero at ``t_lo`` over a day, and
    optional ``native_nodes``: the reference vanishes at the first node."""

    def __init__(self, offsets, *, native_nodes=None, **kwargs):
        super().__init__(offsets, **kwargs)
        if native_nodes is not None:
            self.native_nodes = native_nodes

    def envelope(self, t):
        envelope = super().envelope(t)
        envelope[:, 0] *= np.clip((np.asarray(t, dtype=np.float64) - self.t_lo) / DAY, 0.0, 1.0)
        return envelope

    def exact_channels(self, row, t):
        return (self.envelope(t)[row] * np.exp(1j * self.carrier(t)[row])).real.sum(axis=0)


def _chirps(offsets, components=4, cls=ChirpTracks, **kwargs):
    """The fixture's chirps (the first ``components`` of them) at ``offsets = (da, df, dphi)``."""
    kwargs = {"t_hi": T, **kwargs}
    c = slice(components)
    return cls(offsets, f0=F0[c], fdot=FDOT[c], amp=AMP[c], **kwargs)


def _node_grid(tracks0):
    t_lo, t_hi = (v[0] for v in tracks0.span())
    return marching_grid(tracks0.frequency, tracks0.amplitude, t_lo, t_hi)


def _dense(precision="single", node_grid=_node_grid):
    return DenseTracks(lambda tracks0: TIMES, node_grid, lambda t, dh: dh, precision=precision)


def _with_reference(dense, reference):
    dense.set_reference(reference, lambda nodes: reference)
    return dense


def _delta(dense, tracks, rows=None):
    """``dh`` of the rows ``rows`` of ``tracks`` (all by default)."""
    rows = np.arange(tracks.num_rows) if rows is None else np.asarray(rows)
    return dense.delta(dense.relative_envelope(tracks), tracks, rows)


def _truth(proposal, reference):
    return proposal.exact_channels(0, TIMES) - reference.exact_channels(0, TIMES)


def _relative_error(estimate, truth):
    return np.linalg.norm(estimate - truth) / np.linalg.norm(truth)


class MarchingGridTest(unittest.TestCase):
    def setUp(self):  # linear chirp 1e-3 Hz -> 2e-3 Hz over 2 d, constant amplitude
        chirp = ChirpTracks([0.0, 0.0, 0.0], t_hi=T, f0=(1e-3,), fdot=(1e-3 / T,), amp=(1.0,))
        self.freq, self.amp = chirp.frequency, chirp.amplitude

    def test_marching_grid_bounds(self):
        g = marching_grid(self.freq, self.amp, 0.0, T)
        self.assertEqual((g[0], g[-1]), (0.0, T))
        self.assertTrue((np.diff(g) > 0).all())
        self.assertLessEqual(np.diff(g).max(), 1.0e4)
        f = self.freq(g)[0]
        self.assertLessEqual((np.abs(np.diff(f)) / np.maximum(f[1:], f[:-1])).max(), 0.05 * 1.0001)

    def test_marching_grid_loosens_with_a(self):
        loose = marching_grid(self.freq, self.amp, 0.0, T, a=4.0)
        self.assertLess(loose.size, marching_grid(self.freq, self.amp, 0.0, T).size)

    def test_marching_grid_resolves_an_onset(self):
        ramp = 3000.0

        def onset(t):  # raised cosine from 0 to 1 over the first 3000 s, then flat
            t = np.asarray(t, dtype=np.float64)
            return np.where(t < ramp, np.sin(0.5 * np.pi * t / ramp) ** 2, 1.0)[None]

        g = marching_grid(self.freq, onset, 0.0, T)
        self.assertGreaterEqual(np.count_nonzero(g <= ramp), 8)
        self.assertLess(g.size, 200)  # the floor ends the bisection at the zero


class DenseTracksTest(unittest.TestCase):
    def setUp(self):
        self.ref = _chirps([0.0, 0.0, 0.0])
        self.dense = _with_reference(_dense(), self.ref)
        self.df = 0.1 / (2 * np.pi * np.diff(self.dense.nodes).max())  # 0.1 rad between nodes
        self.near = _chirps([1e-3, self.df, 0.0])

    def test_reference_gives_exactly_zero(self):
        for precision in ("single", "double"):
            with self.subTest(precision):
                dense = _with_reference(_dense(precision), self.ref)
                dh = _delta(dense, _chirps([0.0, 0.0, 0.0]))
                self.assertEqual(dh.shape, (1, 3, TIMES.size))
                self.assertFalse(dh.any())

    def test_ratio_follows_a_small_change(self):
        values = self.dense.relative_envelope(self.near)
        self.assertLessEqual(self.dense.drift(values)[0], 0.1 * 1.0001)
        dh = self.dense.delta(values, self.near, np.arange(1))[0]
        self.assertLess(_relative_error(dh, _truth(self.near, self.ref)), 1e-3)

    def test_zero_component_is_harmless(self):
        with np.errstate(divide="raise", invalid="raise"), warnings.catch_warnings():
            warnings.simplefilter("error")
            four = _with_reference(_dense(), self.ref)
            dh = _delta(four, self.near)
        self.assertTrue(np.isfinite(dh).all())
        # the same nodes without the zero component: bit for bit the same correction
        three = _with_reference(_dense(node_grid=lambda _: four.nodes), _chirps([0, 0, 0], 3))
        np.testing.assert_array_equal(dh, _delta(three, _chirps(self.near.offsets, 3)))

    def test_single_precision_adds_little(self):
        d32 = _delta(self.dense, self.near)
        d64 = _delta(_with_reference(_dense("double"), self.ref), self.near)
        self.assertEqual((d32.dtype, d64.dtype), (np.float32, np.float64))
        self.assertLess(_relative_error(d32, d64), 1e-5)

    def test_span_rule(self):
        for shift, ok in ((100.0, True), (-100.0, True), (1000.0, False), (-1000.0, False)):
            with self.subTest(shift=shift):
                shifted = _chirps([0.0, 0.0, 0.0], t_lo=shift, t_hi=T + shift)
                self.assertEqual(self.dense.relative_envelope(shifted).ok[0], ok)

    def test_rows_are_independent(self):
        dense = _with_reference(_dense("double"), self.ref)
        offsets = [[1e-3, self.df, 0.0], [-2e-3, 0.0, 0.3], [5e-4, -self.df, -0.2]]
        batch = _delta(dense, _chirps(offsets), rows=[2, 0])
        for k, row in enumerate([2, 0]):
            alone = _delta(dense, _chirps(offsets[row]))[0]
            np.testing.assert_allclose(batch[k], alone, rtol=0, atol=1e-12 * np.abs(alone).max())

    def test_nodes_where_the_reference_vanishes_are_left_out(self):  # else 0 / 0 at node 0
        native = np.arange(0.0, T + 1.0, 600.0)
        for name, native_nodes in (("node grid", None), ("native nodes", native)):
            with self.subTest(name), np.errstate(divide="raise", invalid="raise"):
                ref = _chirps([0.0, 0.0, 0.0], cls=_FadingChirps, native_nodes=native_nodes)
                near = _chirps(self.near.offsets, cls=_FadingChirps)
                dh = _delta(_with_reference(_dense(), ref), near)[0]
                self.assertLess(_relative_error(dh, _truth(near, ref)), 1e-3)


if __name__ == "__main__":
    unittest.main()

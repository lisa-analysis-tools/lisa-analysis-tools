"""Tracks container, flat evaluation and knot summaries of ``lisatools.direct_stft.tracks``.

Synthetic MBHB-like tracks (``tests/_direct_stft_synthetic.py``) laid out as in production: rows
of different duration left-padded with zero-envelope knots, zero anchors at both ends, times near
1e8 s with knots 2 s apart at the merger. NumPy only.
"""

from __future__ import annotations

import unittest

import numpy as np
from scipy.interpolate import CubicSpline

from lisatools.direct_stft import (
    CubicTracks,
    cubic_tracks,
    evaluate,
    knot_summary,
    range_max,
    range_min,
)

try:
    from tests._direct_stft_synthetic import DAY, merger_tracks
except ImportError:  # direct invocation from inside tests/
    from _direct_stft_synthetic import DAY, merger_tracks

#: Three rows: the longest in the middle, the others left-padded.
T_MERGE, T_START = (5.3 * DAY, 6.1 * DAY, 4.2 * DAY), (1.5 * DAY, 0.4 * DAY, 3.1 * DAY)
#: Knots next to a jump of the envelope (track start, zero anchor) where the spline still rings.
RINGING = 20


def _fit(nodes, **changes):
    args = dict(knots=nodes.knots, envelope=nodes.envelope, phase=nodes.phase, row=nodes.row)
    args["family"] = nodes.family
    return cubic_tracks(**{**args, **changes})


def _rows(tracks, rows):
    """The components of ``rows`` alone, with the same coefficients."""
    keep = np.flatnonzero(np.isin(tracks.row, rows))
    return CubicTracks(
        knots=tracks.knots[keep],
        envelope=tuple(a[keep] for a in tracks.envelope),
        phase=tuple(a[keep] for a in tracks.phase),
        row=np.searchsorted(np.sort(rows), tracks.row[keep]),
        family=tracks.family[keep],
        num_rows=len(rows),
    )


def _scipy(nodes, k, t):
    """``(c (M, 3), phi (M,), inside (M,))`` of component ``k`` through scipy's splines."""
    x = nodes.knots[k]
    inside = (t >= x[0]) & (t <= x[-1])
    c = CubicSpline(x, nodes.envelope[k], axis=-1)(t).T
    return np.where(inside[:, None], c, 0.0), CubicSpline(x, nodes.phase[k])(t), inside


def _expected_nu(nodes, frequency, rotation):
    """Per family ``(nu_lo, nu_hi)`` from the carrier frequencies (K, n) of the positive-frequency
    members (``conj z`` for the ones at negative frequency) and the envelope rotations (K, 3, n),
    which count where ``|c| > 1e-3 max |c|``, with the sign of that member."""
    size = np.abs(nodes.envelope)
    big = size > 1e-3 * size.max(axis=-1, keepdims=True)
    term = np.where(big, np.where(nodes.conj, -1.0, 1.0)[:, None, None] * rotation, 0.0)
    lo, hi = frequency + term.min(axis=1), frequency + term.max(axis=1)
    family = nodes.row * 2 + nodes.family  # families sorted by (row, label)
    num = 2 * nodes.num_rows
    return (
        np.array([lo[family == f].min(axis=0) for f in range(num)]),
        np.array([hi[family == f].max(axis=0) for f in range(num)]),
    )


class EvaluateTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.nodes = merger_tracks(T_MERGE, T_START)
        cls.tracks = _fit(cls.nodes)

    def _queries(self, seed=3):
        """Per component: its knots, random times inside, and times before and after its span."""
        rng = np.random.default_rng(seed)
        comp, times = [], []
        for k, x in enumerate(self.nodes.knots):
            outside = np.concatenate(
                [x[0] - rng.uniform(0, 1e5, 4), x[-1] + rng.uniform(0, 1e5, 4)]
            )
            t = np.concatenate([x, rng.uniform(x[0], x[-1], 300), x[-1] + [1e-6], outside])
            comp.append(np.full(t.size, k))
            times.append(t)
        order = rng.permutation(sum(t.size for t in times))  # components mixed in one call
        return np.concatenate(comp)[order], np.concatenate(times)[order]

    def test_equals_scipy_not_a_knot(self):
        comp, t = self._queries()
        c, phi = evaluate(self.tracks, comp, t)
        self.assertEqual((c.shape, phi.shape), ((t.size, 3), t.shape))
        for k in range(self.nodes.knots.shape[0]):
            mine = comp == k
            want_c, want_phi, inside = _scipy(self.nodes, k, t[mine])
            np.testing.assert_allclose(c[mine], want_c, rtol=0, atol=1e-12 * np.abs(want_c).max())
            scale = np.abs(want_phi[inside]).max()
            np.testing.assert_allclose(
                phi[mine][inside], want_phi[inside], rtol=0, atol=1e-12 * scale
            )

    def test_zero_outside_with_the_phase_held(self):
        comp, t = self._queries()
        c, phi = evaluate(self.tracks, comp, t)
        x = self.nodes.knots[comp]
        before, after = t < x[:, 0], t > x[:, -1]
        self.assertTrue(before.any() and after.any())
        np.testing.assert_array_equal(c[before | after], 0.0)
        np.testing.assert_array_equal(phi[before], self.nodes.phase[comp[before], 0])
        np.testing.assert_array_equal(
            phi[after], evaluate(self.tracks, comp[after], x[after, -1])[1]
        )

    def test_left_knots_are_exact(self):
        num, n = self.nodes.knots.shape
        comp = np.repeat(np.arange(num), n - 1)
        c, phi = evaluate(self.tracks, comp, self.nodes.knots[:, :-1].ravel())
        np.testing.assert_array_equal(
            c, self.nodes.envelope[:, :, :-1].transpose(0, 2, 1).reshape(-1, 3)
        )
        np.testing.assert_array_equal(phi, self.nodes.phase[:, :-1].ravel())

    def test_components_do_not_mix(self):
        # a padded component (row 0) and the longest one (row 1) at the same times, interleaved
        t = np.linspace(self.nodes.knots[4, 0] - 100.0, self.nodes.knots[0, -1] + 100.0, 5001)
        both = evaluate(self.tracks, np.tile([0, 4], t.size), np.repeat(t, 2))
        for i, k in enumerate((0, 4)):
            alone = evaluate(self.tracks, np.full(t.size, k), t)
            np.testing.assert_array_equal(both[0][i::2], alone[0])
            np.testing.assert_array_equal(both[1][i::2], alone[1])
        self.assertFalse(np.allclose(both[0][0::2], both[0][1::2]))

    def test_a_row_alone_equals_the_row_in_the_batch(self):
        comp, t = self._queries(seed=4)
        mine = comp >= 8  # row 2
        batch = evaluate(self.tracks, comp[mine], t[mine])
        alone = evaluate(_rows(self.tracks, [2]), comp[mine] - 8, t[mine])
        np.testing.assert_array_equal(alone[0], batch[0])
        np.testing.assert_array_equal(alone[1], batch[1])

    def test_needs_four_increasing_knots(self):
        nodes = self.nodes
        with self.assertRaisesRegex(ValueError, "at least 4 knots"):
            cubic_tracks(
                nodes.knots[:, :3],
                nodes.envelope[..., :3],
                nodes.phase[:, :3],
                nodes.row,
                nodes.family,
            )
        knots = nodes.knots.copy()
        knots[0, 5] = knots[0, 4]
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            _fit(nodes, knots=knots)


class KnotSummaryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.nodes = merger_tracks(T_MERGE, T_START)
        cls.tracks = _fit(cls.nodes)
        cls.summary = knot_summary(cls.tracks)

    def test_frequencies_match_the_chirp(self):
        s, nodes = self.summary, self.nodes
        lo, hi = _expected_nu(nodes, nodes.frequency, nodes.rotation)
        for f in range(s.nu_lo.shape[0]):
            real = np.flatnonzero(nodes.real[2 * f])  # the members of family f share their knots
            inner = real[RINGING:-RINGING]
            frequency = nodes.frequency[2 * f, inner]
            np.testing.assert_array_less(np.abs(s.nu_lo[f, inner] - lo[f, inner]), 1e-6 * frequency)
            np.testing.assert_array_less(np.abs(s.nu_hi[f, inner] - hi[f, inner]), 1e-6 * frequency)
            self.assertTrue(np.all(s.nu_hi[f, inner] >= s.nu_lo[f, inner]))  # = in the ringdown

    def test_frequencies_follow_the_splines_at_every_knot(self):
        # the same conventions against scipy's derivatives, padding, onset and anchors included
        s, nodes = self.summary, self.nodes
        frequency = np.zeros_like(nodes.phase)
        rotation = np.zeros(nodes.envelope.shape)
        for k, x in enumerate(nodes.knots):
            sign = 1.0 if nodes.conj[k] else -1.0  # of the slope, which changes at an anchor
            frequency[k] = sign * CubicSpline(x, nodes.phase[k])(x, 1) / (2 * np.pi)
            c = nodes.envelope[k]
            dc = CubicSpline(x, c, axis=-1)(x, 1)
            rotation[k] = (dc * np.conj(c)).imag / np.maximum(np.abs(c) ** 2, 1e-300) / (2 * np.pi)
        lo, hi = _expected_nu(nodes, frequency, rotation)
        scale = np.abs(s.nu_hi).max()
        np.testing.assert_allclose(s.nu_lo, lo, rtol=1e-9, atol=1e-12 * scale)
        np.testing.assert_allclose(s.nu_hi, hi, rtol=1e-9, atol=1e-12 * scale)

    def test_signs_and_families_as_built(self):
        s, nodes = self.summary, self.nodes
        np.testing.assert_array_equal(s.conj, nodes.conj)
        np.testing.assert_array_equal(s.row, [0, 0, 1, 1, 2, 2])
        np.testing.assert_array_equal(s.label, [0, 1, 0, 1, 0, 1])
        np.testing.assert_array_equal(s.component_family, 2 * nodes.row + nodes.family)
        members = [[4 * r + label, 4 * r + label + 2] for r in range(3) for label in (0, 1)]
        np.testing.assert_array_equal(s.members, members)
        np.testing.assert_array_equal(s.knots, nodes.knots[0::2])

    def test_family_labels_are_an_input(self):
        num = self.nodes.knots.shape[0]
        one = knot_summary(_fit(self.nodes, family=np.full(num, 7)))  # one family per row
        np.testing.assert_array_equal(one.members, np.arange(num).reshape(3, 4))
        np.testing.assert_array_equal(one.label, [7, 7, 7])
        alone = knot_summary(_fit(self.nodes, family=np.arange(num) % 4))  # no families at all
        np.testing.assert_array_equal(alone.members, np.arange(num)[:, None])
        knots = self.nodes.knots.copy()
        knots[2, 1:-1] += 0.5  # component 2 no longer shares the knots of its family
        with self.assertRaisesRegex(ValueError, "share their knots"):
            knot_summary(_fit(self.nodes, knots=knots))

    def test_amp_and_damp(self):
        s, nodes = self.summary, self.nodes
        size = np.abs(nodes.envelope).max(axis=1)
        rate = np.array(
            [
                np.abs(CubicSpline(x, c, axis=-1)(x, 1)).max(axis=0)
                for x, c in zip(nodes.knots, nodes.envelope)
            ]
        )
        for f, members in enumerate(s.members):
            np.testing.assert_array_equal(s.amp[f], size[members].max(axis=0))
            want = rate[members].max(axis=0)
            np.testing.assert_allclose(s.damp[f], want, rtol=1e-9, atol=1e-12 * want.max())

    def test_sign_where_padding_dominates(self):
        # every row 90 % padding with a constant phase there (as at the anchors): the slope is
        # exactly 0 on most knots, where a median of the slopes would decide nothing
        nodes = merger_tracks(T_MERGE, T_START, pad_fraction=0.9, pad_phase="constant")
        self.assertTrue(np.all((~nodes.real).mean(axis=1) > 0.5))
        np.testing.assert_array_equal(knot_summary(_fit(nodes)).conj, nodes.conj)

    def test_edges_and_active_span(self):
        nodes, s = self.nodes, self.summary  # the tracks start with a jump
        n = nodes.knots.shape[1]
        first_real = nodes.real[0::2].argmax(axis=1)  # per family
        np.testing.assert_array_equal(s.edge_lo, first_real)
        np.testing.assert_array_equal(s.edge_hi, n - 2)  # the last real knot, before the anchor
        np.testing.assert_array_equal(s.knot_hi, n - 1)
        np.testing.assert_array_equal(s.t_hi, nodes.knots[0::2, -1])
        np.testing.assert_array_equal(s.t_lo, s.knots[np.arange(6), s.knot_lo])
        padded = first_real > 1  # rows 0 and 2
        # (a) the span holds the ringing of the jump into the zero padding
        self.assertTrue(np.all(s.knot_lo[padded] < s.edge_lo[padded] - 10))
        for f in np.flatnonzero(padded):
            x, k = s.knots[f], s.members[f, 0]
            # (b) inside the span, before the first non-zero knot: non-zero, equal to scipy
            mid = 0.5 * (x[s.knot_lo[f] : s.edge_lo[f]] + x[s.knot_lo[f] + 1 : s.edge_lo[f] + 1])
            c = evaluate(self.tracks, np.full(mid.size, k), mid)[0]
            self.assertTrue(np.all(np.abs(c).max(axis=1) > 0))
            want, scale = _scipy(nodes, k, mid)[0], np.abs(nodes.envelope[k]).max()
            np.testing.assert_allclose(c, want, rtol=0, atol=1e-12 * scale)
            # (c) before the span: below 1e-17 of the largest envelope
            before = np.linspace(x[0], s.t_lo[f], 2001)
            for member in s.members[f]:
                c = evaluate(self.tracks, np.full(before.size, member), before)[0]
                self.assertLess(np.abs(c).max(), 1e-17 * np.abs(nodes.envelope[member]).max())
        # (d) a smooth onset (the ramp is 0 at the first real knot) rings less far
        smooth = knot_summary(_fit(merger_tracks(T_MERGE, T_START, onset=0.2 * DAY)))
        np.testing.assert_array_equal(smooth.edge_lo, first_real + 1)
        reach, jump = smooth.edge_lo - smooth.knot_lo, s.edge_lo - s.knot_lo
        self.assertTrue(np.all(reach <= 20) and np.all(reach[padded] < jump[padded]))
        # no signal
        envelope = nodes.envelope.copy()
        envelope[[9, 11]] = 0.0  # row 2, family 1
        dead = knot_summary(_fit(nodes, envelope=envelope))
        np.testing.assert_array_equal(dead.live, [True] * 5 + [False])
        self.assertGreater(dead.knot_lo[5], dead.knot_hi[5])
        self.assertGreater(dead.edge_lo[5], dead.edge_hi[5])

    def test_empty_ranges(self):
        s = self.summary
        n = s.nu_lo.shape[1]
        family, i0, i1 = np.array([0, 3, 1]), np.array([5, n, 9]), np.array([5, n, 4])
        np.testing.assert_array_equal(range_min(s.nu_lo_min, family, i0, i1), np.inf)
        np.testing.assert_array_equal(range_max(s.amp_max, family, i0, i1), -np.inf)

    def test_range_tables_equal_brute_force(self):
        s = self.summary
        num, n = s.nu_lo.shape
        rng = np.random.default_rng(5)
        family = np.concatenate([rng.integers(0, num, 400), [0, num - 1, 1, 2]])
        i0 = np.concatenate([rng.integers(0, n, 400), [0, 0, n - 1, 64]])
        i1 = np.concatenate([i0[:400] + 1 + rng.integers(0, n - i0[:400]), [n, 1, n, 128]])
        for table, values, query, reduce in (
            (s.nu_lo_min, s.nu_lo, range_min, np.min),
            (s.nu_hi_max, s.nu_hi, range_max, np.max),
            (s.amp_max, s.amp, range_max, np.max),
            (s.damp_max, s.damp, range_max, np.max),
        ):
            want = [reduce(values[f, a:b]) for f, a, b in zip(family, i0, i1)]
            np.testing.assert_array_equal(query(table, family, i0, i1), want)
        # broadcasting: every family over one range
        np.testing.assert_array_equal(
            range_max(s.amp_max, np.arange(num), 10, 20), s.amp[:, 10:20].max(axis=1)
        )

    def test_a_row_alone_equals_the_row_in_the_batch(self):
        s, alone = self.summary, knot_summary(_rows(self.tracks, [2]))
        np.testing.assert_array_equal(alone.conj, s.conj[8:])
        for name in ("knots", "nu_lo", "nu_hi", "amp", "damp", "knot_lo", "knot_hi"):
            np.testing.assert_array_equal(getattr(alone, name), getattr(s, name)[4:], err_msg=name)
        for name in ("nu_lo_min", "nu_hi_max", "amp_max", "damp_max"):
            np.testing.assert_array_equal(
                getattr(alone, name), getattr(s, name)[:, 4:], err_msg=name
            )


if __name__ == "__main__":
    unittest.main()

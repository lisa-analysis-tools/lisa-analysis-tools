"""Backend 2 of ``lisatools.reftemplate`` (:class:`DenseTracks`) and its marching node grid.

Synthetic source (NumPy only): four linear chirps over 2 d at 5 s, the fourth of zero amplitude
(``tests/_reftemplate_synthetic.py``). The nodes are the marching grid of the chirps' analytic
frequency and amplitude; ``to_domain`` is the identity, so ``dh`` is a time series and the truth
is the exact series of the proposal minus the reference's.
"""

from __future__ import annotations

import pickle
import unittest
import warnings

import numpy as np
from scipy.interpolate import CubicSpline

from lisatools.reftemplate import HeterodynedTemplate
from lisatools.reftemplate.dense_tracks import DenseTracks
from lisatools.reftemplate.marching import ARM_DELAY, marching_grid, marching_node_grid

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
#: Length of the amplitude onset of the marching tests [s].
RAMP = 3000.0
#: Native nodes for the fading reference: 600 s apart, so +-16 of them span +-9600 s.
NATIVE = np.arange(0.0, T + 1.0, 600.0)
#: Centre of the near-null of the dipping reference [s], and the window its error is measured in.
DIP, NEAR_DIP = DAY, np.abs(TIMES - DAY) < 600.0
#: The envelope refinement as the MBHB factory sets it.
REFINED = {"refine": 0.1, "lo": 0.005}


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


class _DippingChirps(ChirpTracks):
    """The chirps through a near-null at ``DIP``: every channel's envelope times
    ``(u + i depth) / sqrt(u^2 + 1)``, ``u = (t - shift - DIP) / width``, while the carriers stay
    smooth; ``shift`` [s] moves the whole signal in time (an arrival-time change)."""

    width = 300.0

    def __init__(self, offsets, *, shift=0.0, depth=0.05, **kwargs):
        super().__init__(offsets, **kwargs)
        self.shift, self.depth = float(shift), float(depth)

    def envelope(self, t):
        u = (np.asarray(t, dtype=np.float64) - self.shift - DIP) / self.width
        return super().envelope(t) * (u + 1j * self.depth) / np.sqrt(u**2 + 1.0)

    def carrier(self, t):
        return super().carrier(np.asarray(t, dtype=np.float64) - self.shift)

    def exact_channels(self, row, t):
        return (self.envelope(t)[row] * np.exp(1j * self.carrier(t)[row])).real.sum(axis=0)


def _onset(t):
    """``(1, M)``: a raised cosine from 0 to 1 over the first ``RAMP`` seconds, then flat."""
    t = np.asarray(t, dtype=np.float64)
    return np.where(t < RAMP, np.sin(0.5 * np.pi * t / RAMP) ** 2, 1.0)[None]


def _chirps(offsets, components=4, cls=ChirpTracks, **kwargs):
    """The fixture's chirps (the first ``components`` of them) at ``offsets = (da, df, dphi)``."""
    kwargs = {"t_hi": T, **kwargs}
    c = slice(components)
    return cls(offsets, f0=F0[c], fdot=FDOT[c], amp=AMP[c], **kwargs)


def _with_mode(params, cls=ChirpTracks):
    """The chirps at ``params = (da, df, dphi, amp3)``: component 3 of amplitude ``amp3``, with
    no carrier (constant phase, as a mode that vanishes) where ``amp3 = 0``."""
    *offsets, amp3 = (float(np.ravel(p)[0]) for p in params)
    f0, fdot = (F0, FDOT) if amp3 else (F0[:3] + (0.0,), FDOT[:3] + (0.0,))
    return cls(offsets, t_hi=T, f0=f0, fdot=fdot, amp=AMP[:3] + (amp3,))


def _node_grid(tracks0):
    t_lo, t_hi = (v[0] for v in tracks0.span())
    return marching_grid(tracks0.frequency, tracks0.amplitude, t_lo, t_hi)


def _dense(precision="single", node_grid=_node_grid, **kwargs):
    identity = lambda t, dh: dh  # noqa: E731
    return DenseTracks(lambda _: TIMES, node_grid, identity, precision=precision, **kwargs)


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


class MarchingNodeGridTest(unittest.TestCase):
    """The marching grid as a ``node_grid`` of the on-the-fly response."""

    t = np.linspace(0.0, 2000.0, 21)  # a short, slowly varying track
    modes = (np.full((2, 21), 1e-3), np.ones((2, 21)))

    def test_at_least_four_nodes(self):
        spline = (CubicSpline(self.t, m, axis=-1) for m in self.modes)
        self.assertLess(marching_grid(*spline, 0.0, 2000.0).size, 4)  # 2 without the cap
        nodes = marching_node_grid(a=1.0)(self.t, *self.modes)
        self.assertEqual(nodes.size, 4)
        self.assertEqual((nodes[0], nodes[-1]), (0.0, 2000.0))

    def test_short_span_keeps_four_nodes(self):  # dq_min <= span / 12
        for span in (0.6, 0.65, 0.7, 0.74):
            with self.subTest(span=span):
                t = np.linspace(0.0, span, 21)
                self.assertEqual(marching_node_grid(a=1.0)(t, *self.modes).size, 4)
                # the cap alone: the default dq_min (0.25 s) merges the last two steps
                spline = (CubicSpline(t, m, axis=-1) for m in self.modes)
                self.assertEqual(marching_grid(*spline, 0.0, span, cap=span / 3).size, 3)

    def test_settings_are_checked_when_built(self):  # not on a sampler's first call
        for settings in ({"a": 0.0}, {"dq_min": -1.0}, {"grow": 0.5}, {"cap": 0.0}):
            with self.subTest(**settings), self.assertRaisesRegex(ValueError, "marching_grid"):
                marching_node_grid(**settings)
        with self.assertRaisesRegex(TypeError, "amp_tolerance"):
            marching_node_grid(amp_tolerance=0.01)

    def test_pickles_and_shows_its_settings(self):
        grid = marching_node_grid(a=0.5, amp_tol=0.01)
        copy = pickle.loads(pickle.dumps(grid))
        np.testing.assert_array_equal(copy(self.t, *self.modes), grid(self.t, *self.modes))
        self.assertIn("a=0.5", repr(grid))
        self.assertIn("amp_tol=0.01", repr(grid))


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
        g = marching_grid(self.freq, _onset, 0.0, T)
        self.assertGreaterEqual(np.count_nonzero(g <= RAMP), 8)
        self.assertLess(g.size, 200)
        # the amplitude floor ends the refinement at the zero; without it, steps of dq_min
        self.assertGreater(np.diff(g).min(), 10.0)
        no_floor = marching_grid(self.freq, _onset, 0.0, T, amp_floor=0.0)
        self.assertEqual(np.diff(no_floor).min(), 0.25)

    def test_marching_grid_tests_the_magnitude(self):  # a signed amplitude must not stall it
        span = 2.0e4
        np.testing.assert_array_equal(
            marching_grid(self.freq, lambda t: -_onset(t), 0.0, span),
            marching_grid(self.freq, _onset, 0.0, span),
        )

    def test_marching_grid_checks_the_delays(self):
        """A 10 s frequency step at 1000 s: the delayed frequencies still step after it ends."""

        def freq(t):
            t = np.asarray(t, dtype=np.float64)
            return (1e-3 * (1.0 + 0.5 * np.clip((t - 1000.0) / 10.0, 0.0, 1.0)))[None]

        def after_the_step(g):
            return np.count_nonzero((g > 1010.0) & (g < 1010.0 + 4 * ARM_DELAY))

        g = marching_grid(freq, self.amp, 0.0, 5000.0)
        undelayed = marching_grid(freq, self.amp, 0.0, 5000.0, delays=(0.0,))
        self.assertGreater(after_the_step(g), after_the_step(undelayed))
        self.assertGreater(g.size, undelayed.size)

    def test_marching_grid_has_no_sliver_at_the_end(self):  # 0.1 s left after the last full step
        def flat(t):
            return np.full((1, np.size(t)), 1e-3)

        g = marching_grid(flat, self.amp, 0.0, 3.0e4 + 0.1)
        np.testing.assert_array_equal(g, [0.0, 1.0e4, 2.0e4, 3.0e4 + 0.1])

    def test_marching_grid_refuses_degenerate_inputs(self):  # each would never end, or quit
        degenerate = {
            "t_hi <= t_lo": {"t_hi": 0.0},
            "a <= 0": {"a": 0.0},
            "dq_min <= 0": {"dq_min": 0.0},
            "cap <= 0": {"cap": 0.0},
            "grow < 1": {"grow": 0.5},
        }
        for name, kwargs in degenerate.items():
            with self.subTest(name), self.assertRaisesRegex(ValueError, "marching_grid needs"):
                marching_grid(self.freq, self.amp, **{"t_lo": 0.0, "t_hi": T, **kwargs})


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
        cases = {"given grid": (ChirpTracks, {}), "refined grid": (_DippingChirps, REFINED)}
        for name, (cls, settings) in cases.items():
            with self.subTest(name):
                ref = _chirps([0, 0, 0], cls=cls)
                with np.errstate(divide="raise", invalid="raise"), warnings.catch_warnings():
                    warnings.simplefilter("error")
                    four = _with_reference(_dense(**settings), ref)
                    dh = _delta(four, _chirps(self.near.offsets, cls=cls))
                self.assertTrue(np.isfinite(dh).all())
                # the same nodes without the zero component: bit for bit the same correction
                three = _dense(node_grid=lambda _: four.nodes, **settings)
                three = _with_reference(three, _chirps([0, 0, 0], 3, cls=cls))
                np.testing.assert_array_equal(three.nodes, four.nodes)
                np.testing.assert_array_equal(
                    dh, _delta(three, _chirps(self.near.offsets, 3, cls=cls))
                )

    def test_single_precision_adds_little(self):
        d32 = _delta(self.dense, self.near)
        d64 = _delta(_with_reference(_dense("double"), self.ref), self.near)
        self.assertEqual((d32.dtype, d64.dtype), (np.float32, np.float64))
        self.assertLess(_relative_error(d32, d64), 1e-5)

    def test_span_rule(self):  # need (300 s, T - 300 s), limit (-300 s, T + 300 s)
        cases = {
            "shifted by +100 s": (100.0, T + 100.0, True),
            "shifted by -100 s": (-100.0, T - 100.0, True),
            "shifted by +1000 s": (1000.0, T + 1000.0, False),
            "shifted by -1000 s": (-1000.0, T - 1000.0, False),
            "200 s longer at both ends": (-200.0, T + 200.0, True),
            "starts 400 s early (limit only)": (-400.0, T, False),
            "ends 400 s late (limit only)": (0.0, T + 400.0, False),
        }
        for name, (t_lo, t_hi, ok) in cases.items():
            with self.subTest(name):
                tracks = _chirps([0.0, 0.0, 0.0], t_lo=t_lo, t_hi=t_hi)
                self.assertEqual(self.dense.relative_envelope(tracks).ok[0], ok)

    def test_reference_not_finite_at_a_sample_is_refused(self):  # 0 x NaN would poison every row
        ref = _chirps([0.0, 0.0, 0.0])
        envelope = ref.envelope
        ref.envelope = lambda t: np.where(np.asarray(t) == 5.0, np.nan, envelope(t))  # no node
        with self.assertRaisesRegex(ValueError, "finite"):
            _with_reference(_dense(), ref)

    def test_degenerate_node_grids_are_refused(self):
        grids = {"one node": [0.0], "not increasing": [0.0, 2e4, 1e4, T], "2-D": [[0.0, T]]}
        for name, nodes in grids.items():
            with self.subTest(name), self.assertRaisesRegex(ValueError, "node grid"):
                _with_reference(_dense(node_grid=lambda _: np.array(nodes)), self.ref)
        natives = {"not increasing": NATIVE[::-1], "one per component": np.stack([NATIVE] * 4)}
        for name, native in natives.items():
            ref = _chirps([0.0, 0.0, 0.0], cls=_FadingChirps, native_nodes=native)
            with self.subTest(name), self.assertRaisesRegex(ValueError, "native_nodes"):
                _with_reference(_dense(), ref)

    def test_rows_are_independent(self):  # bit for bit, as a row alone
        offsets = [[1e-3, self.df, 0.0], [-2e-3, 0.0, 0.3], [5e-4, -self.df, -0.2]]
        for precision in ("single", "double"):
            dense = _with_reference(_dense(precision), self.ref)
            batch = _delta(dense, _chirps(offsets), rows=[2, 0])
            for k, row in enumerate([2, 0]):
                with self.subTest(precision=precision, row=row):
                    np.testing.assert_array_equal(batch[k], _delta(dense, _chirps(offsets[row]))[0])

    def test_refused_reference_leaves_no_state(self):  # nor the previous reference's
        state = ("nodes", "E0", "times", "usable", "frozen", "_track0", "_phase0", "_terms")
        dense = _with_reference(_dense(), self.ref)
        not_ok = _chirps([0.0, 0.0, 0.0], ok=[False])
        refusals = {
            "by the backend": (lambda _: np.array([0.0]), lambda nodes: self.ref, "node grid"),
            "by the base, tracks stored": (_node_grid, lambda nodes: not_ok, "validity rule"),
        }
        for name, (node_grid, at_nodes, message) in refusals.items():
            with self.subTest(name):
                dense.node_grid = node_grid
                with self.assertRaisesRegex(ValueError, message):
                    dense.set_reference(self.ref, at_nodes)
                for attribute in state:
                    self.assertIsNone(getattr(dense, attribute), attribute)
        np.testing.assert_array_equal(
            _delta(_with_reference(dense, self.ref), self.near), _delta(self.dense, self.near)
        )

    def test_component_without_a_carrier_falls_back(self):
        """A reference component of zero amplitude and constant phase (a mode that vanishes) has
        no carrier for its difference: a proposal that carries it would be heterodyned with an
        error of about its own size, so it falls back ("limit"); one that keeps it zero does not."""

        cases = {"given grid": (ChirpTracks, {}), "refined grid": (_DippingChirps, REFINED)}
        for name, (cls, settings) in cases.items():
            with self.subTest(name):

                def fallback(*params, **kwargs):
                    return (_with_mode(params, cls).exact_channels(0, TIMES)[None],)

                tracks_of = lambda params, nodes: _with_mode(params, cls)  # noqa: E731
                het = HeterodynedTemplate(fallback, tracks_of, _dense(**settings))
                het.set_reference(0.0, 0.0, 0.0, 0.0)
                np.testing.assert_array_equal(het.correction.frozen.all(axis=1), [0, 0, 0, 1])
                carried = (1e-3, self.df, 0.0, 1e-3)
                np.testing.assert_array_equal(het(*carried)[0], fallback(*carried)[0])
                np.testing.assert_array_equal(het.last_reason, ["limit"])
                kept, h0 = (1e-3, self.df, 0.0, 0.0), fallback(0.0, 0.0, 0.0, 0.0)[0]
                dh = het(*kept)[0] - h0
                self.assertTrue(het.last_heterodyned[0])
                self.assertLess(_relative_error(dh, fallback(*kept)[0] - h0), 1e-5)  # 5.8e-7

    def test_nodes_where_the_reference_vanishes_are_left_out(self):  # else 0 / 0 at node 0
        for name, native_nodes in (("node grid", None), ("native nodes", NATIVE)):
            with self.subTest(name), np.errstate(divide="raise", invalid="raise"):
                ref = _chirps([0.0, 0.0, 0.0], cls=_FadingChirps, native_nodes=native_nodes)
                near = _chirps(self.near.offsets, cls=_FadingChirps)
                dense = _with_reference(_dense(), ref)
                # of the components that carry signal, only node 0 of component 0 is left out
                left_out = np.argwhere(~dense.usable[:3]).tolist()
                self.assertEqual(left_out, [[0, 0, 0], [0, 1, 0], [0, 2, 0]])
                dh = _delta(dense, near)[0]
                self.assertLess(_relative_error(dh, _truth(near, ref)), 1e-3)

    def test_local_maximum_is_taken_over_native_nodes(self):
        """``lo = 0.3`` on the fading component: +-16 grid nodes see the whole fade (peak 1),
        +-16 native nodes only +-9600 s of it, so nodes 1 and 2 count only with the latter."""
        left_out = {}
        for name, native_nodes in (("node grid", None), ("native nodes", NATIVE)):
            ref = _chirps([0.0, 0.0, 0.0], cls=_FadingChirps, native_nodes=native_nodes)
            left_out[name] = np.flatnonzero(~_with_reference(_dense(lo=0.3), ref).usable[0, 0])
        self.assertEqual(
            {k: v.tolist() for k, v in left_out.items()},
            {"node grid": [0, 1, 2], "native nodes": [0]},
        )


class EnvelopeRefinementTest(unittest.TestCase):
    """``refine``: nodes where the reference's envelope dips. The reference has a near-null at
    day 1 (``|E0|`` down to 5 % over ~300 s in every channel, the carriers smooth); the proposal
    arrives 1 s later, so its ratio to the reference carries ``-dt E0'/E0``, a bump at the dip that
    the marching grid (nodes ~1e4 s apart, blind to the envelope) cannot follow."""

    def setUp(self):
        self.ref = _chirps([0.0, 0.0, 0.0], cls=_DippingChirps)
        self.late = _chirps([0.0, 0.0, 0.0], cls=_DippingChirps, shift=1.0)
        self.truth = _truth(self.late, self.ref)

    def _error_near_the_dip(self, dense):
        values = dense.relative_envelope(self.late)
        dh = dense.delta(values, self.late, np.arange(1))[0]
        return (
            _relative_error(dh[:, NEAR_DIP], self.truth[:, NEAR_DIP]),
            values,
            dense.drift(values),
        )

    def test_off_is_the_given_grid(self):
        given = _with_reference(_dense(), self.ref)
        np.testing.assert_array_equal(given.nodes, _node_grid(self.ref))
        # a reference without a dip asks for nothing: the same nodes, bit for bit the same dh
        smooth, near = _chirps([0.0, 0.0, 0.0]), _chirps([1e-3, 1e-6, 0.1])
        plain, refined = (_with_reference(_dense(**s), smooth) for s in ({}, {"refine": 0.1}))
        np.testing.assert_array_equal(refined.nodes, plain.nodes)
        np.testing.assert_array_equal(_delta(refined, near), _delta(plain, near))

    def test_dip_defect_and_fix(self):
        """Off: the error within 600 s of the dip is a quarter of dh there and the row is
        accepted. On: the nodes follow the dip and the error falls below 1e-4 (3.7e-5)."""
        given = _with_reference(_dense(lo=0.005), self.ref)
        error, values, drift = self._error_near_the_dip(given)
        self.assertGreater(error, 0.2)  # 0.25
        self.assertTrue(values.ok[0] and drift[0] < 0.6)  # 3e-5: the drift does not see it
        refined = _with_reference(_dense(**REFINED), self.ref)
        error, values, drift = self._error_near_the_dip(refined)
        self.assertLess(error, 1e-4)
        self.assertTrue(values.ok[0] and drift[0] < 0.6)
        # the extra nodes are sample times around the dip, a few tens of them
        extra = np.setdiff1d(refined.nodes, given.nodes)
        self.assertTrue(np.isin(extra, TIMES).all())
        self.assertLessEqual(extra.size, 100)  # 70, graded out to 0.22 d from the dip
        self.assertLess(np.abs(extra - DIP).max(), 0.25 * DAY)

    def test_exact_zero_is_bounded(self):
        """An envelope that is exactly zero at a sample (and a component of zero amplitude) asks
        for a bounded number of nodes and gives a finite correction."""
        ref = _chirps([0.0, 0.0, 0.0], 4, cls=_DippingChirps, depth=0.0)
        late = _chirps([0.0, 0.0, 0.0], 4, cls=_DippingChirps, depth=0.0, shift=1.0)
        self.assertEqual(np.abs(ref.envelope(np.array([DIP]))[0, :3]).max(), 0.0)
        with np.errstate(divide="raise", invalid="raise"), warnings.catch_warnings():
            warnings.simplefilter("error")
            dense = _with_reference(_dense(**REFINED), ref)
            dh = _delta(dense, late)
        self.assertLessEqual(dense.nodes.size, 120)  # 89
        self.assertTrue(np.isfinite(dh).all())

    def test_node_cap(self):
        dense = _with_reference(_dense(**REFINED), self.ref)
        with self.assertRaisesRegex(ValueError, "max_nodes = 40"):
            _with_reference(_dense(max_nodes=40, **REFINED), self.ref)
        for refine in (0.0, -1.0):
            with self.subTest(refine=refine), self.assertRaisesRegex(ValueError, "refine"):
                _dense(refine=refine)
        self.assertGreater(dense.nodes.size, 40)

    def test_rows_are_independent(self):  # bit for bit, as a row alone, on the refined grid
        dense = _with_reference(_dense(**REFINED), self.ref)
        offsets = [[1e-3, 1e-6, 0.0], [-2e-3, 0.0, 0.3], [5e-4, -1e-6, -0.2]]
        batch = _delta(dense, _chirps(offsets, cls=_DippingChirps), rows=[2, 0])
        for k, row in enumerate([2, 0]):
            with self.subTest(row=row):
                single = _delta(dense, _chirps(offsets[row], cls=_DippingChirps))[0]
                np.testing.assert_array_equal(batch[k], single)


if __name__ == "__main__":
    unittest.main()

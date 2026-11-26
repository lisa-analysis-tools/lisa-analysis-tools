"""Harmonic tracks of the sparse EMRI response, evaluated from the spline coefficients.

:class:`SplinedTDIOutput` and :class:`ExactPhaseTDIOutput` spline the response's amplitude and
phase with gpubackendtools' ``CubicSplineInterpolant`` and evaluate the splines from their
coefficient arrays, with one search of the response grid per template and call. These tests pin
every evaluator on the CPU to the splines' own ``__call__`` (the implementation before, kept here
as the reference): bit for bit at grid points and generic times, for two templates on different
response grids padded to a common length as :meth:`EMRISparseResponse.tracks` pads them. Just
below a grid point ``__call__``'s search of all rows at once could take the next interval: there
the differences are bounded instead (:class:`NearGridPointTest`, at the size of a production
row). No FEW generator is needed: the response output and the dense-output phases are synthetic.
"""
import unittest
from unittest import mock

import numpy as np

T0 = 2.0e7
DAY = 86400.0


def _knots(lo, hi, K, rng):
    """``K`` uneven trajectory knots over ``[lo, hi]`` [s, FEW clock]."""
    steps = np.exp(0.4 * rng.normal(size=K - 1))
    return lo + (hi - lo) * np.concatenate([[0.0], np.cumsum(steps)]) / steps.sum()


def _phases(t_k, phi0, f0, fdot, t):
    """The three fundamental phases ``phi0 + 2 pi (f0 tau + fdot tau^2 / 2)``, ``tau = t -
    t_k[0]``, at the 1-D times ``t``: ``(len(t), 3)``."""
    tau = (np.asarray(t, dtype=float) - t_k[0])[:, None]
    return phi0[None, :] + 2 * np.pi * (f0[None, :] * tau + 0.5 * fdot[None, :] * tau ** 2)


def _dense_coeffs(t_k, phi0, f0, fdot):
    """DOPR853 nested coefficients ``(K - 1, 3, 8)`` of :func:`_phases` (exact: the nested basis
    spans degree 7), fitted per knot interval as ``tests/test_emri_sparse_response.py`` does."""
    from lisatools.sources.emri.sparse_tracks import _dense_basis

    x = 0.5 * (1 - np.cos(np.pi * (np.arange(16) + 0.5) / 16))
    B = _dense_basis(x)
    C = np.zeros((t_k.size - 1, 3, 8))
    for q in range(t_k.size - 1):
        vals = _phases(t_k, phi0, f0, fdot, t_k[q] + x * (t_k[q + 1] - t_k[q]))
        C[q] = np.linalg.lstsq(B, vals, rcond=None)[0].T
    return C


def build_outputs(t_knots, grids, mkns, nch=3, seed=0):
    """A synthetic raw dense-kernel output and both splined outputs on it.

    Args:
        t_knots (list): Per template, absolute trajectory knots [s].
        grids (list): Per template, absolute response times [s], all of one length.
        mkns (list): Per template, its harmonics' ``(m, k, n)``, ``(S_b, 3)``.
        nch (int): Channels.
        seed (int): Seed of the synthetic phases and response.

    Returns:
        tuple: ``(SplinedTDIOutput, ExactPhaseTDIOutput)`` over the same ``TDTDIOutput``: the
        templates' harmonics in order, ``phase_ref`` the exact carrier plus a slow drift.
    """
    from lisatools.response.tdionfly import TDTDIOutput
    from lisatools.sources.emri.sparse_tracks import ExactPhaseTDIOutput, SplinedTDIOutput

    rng = np.random.default_rng(seed)
    coeffs, carrier = [], []
    for tk, g, mkn in zip(t_knots, grids, mkns):
        phi0 = rng.uniform(0, 2 * np.pi, 3)
        f0 = np.array([3e-3, 4e-4, 6e-4]) * rng.uniform(0.5, 1.5, 3)
        fdot = np.array([2e-10, 1e-12, 3e-11]) * rng.uniform(0.5, 1.5, 3)
        coeffs.append(_dense_coeffs(tk, phi0, f0, fdot))
        carrier.append(np.asarray(mkn, dtype=float) @ _phases(tk, phi0, f0, fdot, g).T)
    sub_temp = np.concatenate([np.full(len(m), b) for b, m in enumerate(mkns)])
    sub_mkn = np.concatenate(mkns)
    x = np.stack(grids)[sub_temp]                                  # (S, N), shared within a template
    S, N = x.shape
    days = (x - T0)[:, None, :] / DAY
    k = np.arange(S)[:, None, None] + np.arange(nch)[None, :, None]
    tdi_amp = 1.0 + 0.3 * np.sin(2 * np.pi * days / 7.0 + k)
    tdi_phase = 0.3 * np.cos(2 * np.pi * days / 9.0 + 0.5 * k)
    phase_ref = np.concatenate(carrier) + 0.02 * np.sin(2 * np.pi * days[:, 0] / 5.0 + np.arange(S)[:, None])
    raw = TDTDIOutput(x, tdi_amp, tdi_phase, phase_ref, fill_splines=False, force_backend="cpu")
    return (SplinedTDIOutput(raw, sub_mkn, sub_temp),
            ExactPhaseTDIOutput(raw, t_knots, coeffs, sub_mkn, sub_temp))


# ----------------------------------------------------------------------
# The evaluators before the change: the gpubackendtools splines' own __call__
# ----------------------------------------------------------------------

def _ref_chan(out, spl, t, subs, derivative=0):
    ind = subs[:, None] * out.nch + np.arange(out.nch)[None, :]
    return spl(np.tile(t, (subs.size, out.nch, 1)), ind_interps=ind, derivative=derivative)


def _ref_carrier(out, t, subs, derivs=False):
    """``carrier`` (``derivs=False``) or ``carrier_derivs``: the parent's carrier spline, or
    the exact dense-output carrier of :class:`ExactPhaseTDIOutput`."""
    if out._car_spl is not None:
        tt = np.tile(t, (subs.size, 1))
        if not derivs:
            return out._car_spl(tt, ind_interps=subs)
        return tuple(out._car_spl(tt, ind_interps=subs, derivative=d) for d in (0, 1, 2))
    outs = [np.empty((subs.size, t.size)) for _ in range(3 if derivs else 1)]
    temp = out._temp[subs]
    for b in np.unique(temp):
        pos = np.flatnonzero(temp == b)
        P = out._P3_derivs(int(b), t) if derivs else (out._P3(int(b), t),)
        for o, Pk in zip(outs, P):
            o[pos] = out._mkn[subs[pos]] @ Pk.T
    return tuple(outs) if derivs else outs[0]


def _ref_eval_spline_vals(out, t, subs):
    return (_ref_chan(out, out._amp_spl, t, subs), _ref_chan(out, out._res_spl, t, subs),
            _ref_carrier(out, t, subs))


def _ref_eval_phase(out, t, subs):
    return _ref_chan(out, out._res_spl, t, subs) + _ref_carrier(out, t, subs)[:, None, :]


def _ref_eval_tdi(out, t, subs):
    amp, res, car = _ref_eval_spline_vals(out, t, subs)
    return np.real(amp * np.exp(-1j * (res + car[:, None, :])))


def ref_eval_tracer(out, t, subs):
    """``SplinedTDIOutput.eval_tracer`` before the change."""
    car, car1, car2 = _ref_carrier(out, t, subs, derivs=True)
    amp = _ref_chan(out, out._amp_spl, t, subs)
    ph = _ref_chan(out, out._res_spl, t, subs) + car[:, None, :]
    f = (_ref_chan(out, out._res_spl, t, subs, derivative=1) + car1[:, None, :]) / (2 * np.pi)
    fdot = (_ref_chan(out, out._res_spl, t, subs, derivative=2) + car2[:, None, :]) / (2 * np.pi)
    neg = f < 0
    return amp, np.where(neg, -ph, ph), np.where(neg, -f, f), np.where(neg, -fdot, fdot)


#: ``(method name, reference)``: every evaluator that reads the splines
_EVALUATORS = (
    ("eval_tracer", ref_eval_tracer),
    ("eval_spline_vals", _ref_eval_spline_vals),
    ("eval_phase", _ref_eval_phase),
    ("eval_tdi", _ref_eval_tdi),
    ("carrier", lambda out, t, subs: _ref_carrier(out, t, subs)),
    ("carrier_derivs", lambda out, t, subs: _ref_carrier(out, t, subs, derivs=True)),
)


def _forbidden_call(self, *args, **kwargs):
    raise AssertionError("CubicSplineInterpolant.__call__ was used")


def year_outputs():
    """One template at the size of a production row: 198 harmonics, 3 channels and a
    1500-point response grid over a year (:func:`sparse_response_grid` of 300 uneven knots,
    padded with :func:`pad_grid`). Returns ``(grid, (SplinedTDIOutput, ExactPhaseTDIOutput))``."""
    from lisatools.sources.emri.sparse_tracks import pad_grid, sparse_response_grid

    rng = np.random.default_rng(5)
    t_k = _knots(0.0, 365 * DAY, 300, rng)
    grid = T0 + pad_grid(sparse_response_grid(t_k, 0.0, 365 * DAY, 43200.0, 600.0), 1500)
    mkn = np.stack([rng.integers(-10, 11, 198), np.zeros(198, dtype=int), rng.integers(-20, 21, 198)], axis=1)
    return grid, build_outputs([T0 + t_k], [grid], [mkn])


class _TrackEvaluationTests:
    """Shared by the splined carrier (:class:`SplinedTDIOutput`) and the exact one
    (:class:`ExactPhaseTDIOutput`); ``self.out`` is set by the subclass."""

    @classmethod
    def setUpClass(cls):
        from lisatools.sources.emri.sparse_tracks import pad_grid, sparse_response_grid

        rng = np.random.default_rng(7)
        # template 1 starts later and plunges earlier, on fewer knots: a shorter grid, padded
        t_k = [_knots(0.0, 20 * DAY, 30, rng), _knots(0.0, 14 * DAY, 22, rng)]
        windows = [(0.0, 20 * DAY), (1.5 * DAY, 14 * DAY)]
        grids = [sparse_response_grid(tk, a, b, 43200.0, 600.0) for tk, (a, b) in zip(t_k, windows)]
        cls.n_unpadded = [g.size for g in grids]
        N = max(cls.n_unpadded)
        cls.grids = [T0 + pad_grid(g, N) for g in grids]
        mkns = [np.array([[2, 0, 0], [3, 0, 1], [-2, 0, -1], [1, 0, -2]]),
                np.array([[2, 0, 1], [-3, 0, 0], [4, 0, 2]])]
        cls.outputs = build_outputs([T0 + tk for tk in t_k], cls.grids, mkns)
        cls.temp = np.concatenate([np.full(len(m), b) for b, m in enumerate(mkns)])

        g0, g1 = cls.grids
        lo, hi = max(g0[0], g1[0]), min(g0[-1], g1[-1])
        # inside both grids, unsorted: random times, the grid points of both and the span's ends
        cls.t_common = rng.permutation(np.concatenate(
            [rng.uniform(lo, hi, 300)] + [g[(g >= lo) & (g <= hi)] for g in (g0, g1)] + [[lo, hi]]))
        # inside one template's grid: random times and every grid point, both ends included
        cls.t_own = [rng.permutation(np.concatenate([rng.uniform(g[0], g[-1], 200), g])) for g in cls.grids]

    def _cases(self):
        """``(label, subs passed, subs of the reference, times)``."""
        mixed = np.array([5, 1, 6, 3, 0])                          # templates 1, 0, 1, 0, 0
        own = [np.flatnonzero(self.temp == b) for b in (0, 1)]
        return [("all", None, np.arange(self.temp.size), self.t_common),
                ("mixed", mixed, mixed, self.t_common)] + [
               (f"template {b}", own[b], own[b], self.t_own[b]) for b in (0, 1)]

    def test_fixture_grids_differ_and_are_padded(self):
        self.assertNotEqual(*self.n_unpadded)
        self.assertNotEqual(self.grids[0][0], self.grids[1][0])
        self.assertNotEqual(self.grids[0][-1], self.grids[1][-1])

    def test_bit_identical_to_the_spline_call(self):
        for name, ref in _EVALUATORS:
            for label, subs, ref_subs, t in self._cases():
                with self.subTest(method=name, subs=label):
                    got = getattr(self.out, name)(t, subs=subs)
                    want = ref(self.out, t, ref_subs)
                    if not isinstance(want, tuple):
                        got, want = (got,), (want,)
                    self.assertEqual(len(got), len(want))
                    for g, w in zip(got, want):
                        self.assertEqual(g.shape, w.shape)
                        np.testing.assert_array_equal(g, w)

    def test_no_spline_call(self):
        from gpubackendtools.interpolate import CubicSplineInterpolant

        with mock.patch.object(CubicSplineInterpolant, "__call__", _forbidden_call):
            for name, _ in _EVALUATORS:
                for label, subs, _, t in self._cases():
                    with self.subTest(method=name, subs=label):
                        getattr(self.out, name)(t, subs=subs)

    def test_time_outside_the_grid_raises(self):
        g0, g1 = self.grids
        sub0 = np.flatnonzero(self.temp == 0)
        cases = [("before template 0", None, g0[0] - 1.0), ("after template 1", None, g1[-1] + 1.0),
                 ("after template 0, its own subs", sub0, g0[-1] + 1.0), ("NaN", sub0, np.nan)]
        for name, _ in _EVALUATORS[:3]:
            for label, subs, bad in cases:
                with self.subTest(method=name, case=label):
                    t = np.append(self.t_common, bad)
                    ref_subs = np.arange(self.temp.size) if subs is None else subs
                    with self.assertRaises(ValueError):       # as before the change
                        _ref_eval_spline_vals(self.out, t, ref_subs)
                    with self.assertRaises(ValueError):
                        getattr(self.out, name)(t, subs=subs)


class SplinedCarrierTest(_TrackEvaluationTests, unittest.TestCase):
    """:class:`SplinedTDIOutput`: the carrier is a spline on the response grid too."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.out = cls.outputs[0]


class ExactCarrierTest(_TrackEvaluationTests, unittest.TestCase):
    """:class:`ExactPhaseTDIOutput`: the carrier is the exact dense output."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.out = cls.outputs[1]


#: Times ``point - j ulp(point)`` just below a response-grid point, for these ``j``.
_ULPS_BELOW = (0, 1, 2, 16, 256, 512, 4096)

#: Accepted ``|new - old|`` just below a grid point, relative to the output's largest ``|old|``:
#: values, phases and first derivatives at rounding level; a second derivative to the spline's
#: continuity at the knot, much looser for the parent's carrier spline of ~1e7 rad.
_REL = 1e-14
_FDOT_REL = {"SplinedTDIOutput": 1e-7, "ExactPhaseTDIOutput": 1e-11}

#: Per evaluator, what each output is: ``"fdot"`` a second time derivative, ``"tdi"`` the
#: channel ``Re[amp exp(-i phase)]``, ``"val"`` anything else.
_KINDS = {"eval_tracer": ("val", "val", "val", "fdot"), "eval_spline_vals": ("val", "val", "val"),
          "eval_phase": ("val",), "eval_tdi": ("tdi",), "carrier": ("val",),
          "carrier_derivs": ("val", "val", "fdot")}


class NearGridPointTest(unittest.TestCase):
    """Times just below a response-grid point, at the size of a production row.

    The evaluators find a time's interval on its template's own grid
    (``searchsorted(x, t, side="right") - 1``). gpubackendtools' ``__call__`` searched all rows
    of a call at once, row ``k`` shifted by ``k (span + 1)``, so a time within about half an ulp
    of that shift below a grid point rounded onto the point and was evaluated on the interval
    after it (here up to 512 ulp below; the reach grows with the rows and the span). The two
    cubics agree there to rounding in value and first derivative and to the spline's
    continuity in the second. Row 0 of the old call is not shifted and stays exact, as does
    every time on a grid point.
    """

    @classmethod
    def setUpClass(cls):
        grid, cls.outputs = year_outputs()
        cls.points = grid[1:]                       # below the first point is outside the grid

    def _below(self, j):
        return self.points - j * np.spacing(self.points)

    def test_against_the_spline_call(self):
        for out in self.outputs:
            cls = type(out).__name__
            subs = np.arange(out.num_sub)          # all rows, so the old call shifts rows k > 0
            for j in _ULPS_BELOW:
                t = self._below(j)
                amp, res, car = _ref_eval_spline_vals(out, t, subs)
                # Re[a exp(-i phi)] moves by at most |da| + |a| |dphi|
                tdi_scale = np.abs(amp).max() * (1.0 + np.abs(res + car[:, None, :]).max())
                del amp, res, car
                for name, ref in _EVALUATORS:
                    got, want = getattr(out, name)(t, subs=subs), ref(out, t, subs)
                    if not isinstance(want, tuple):
                        got, want = (got,), (want,)
                    for k, (g, w, kind) in enumerate(zip(got, want, _KINDS[name])):
                        with self.subTest(output=cls, method=name, k=k, ulps_below=j):
                            if j == 0:
                                np.testing.assert_array_equal(g, w)
                                continue
                            first = (0,) * (w.ndim - 1)        # harmonic 0, channel 0
                            np.testing.assert_array_equal(g[first], w[first])
                            scale = tdi_scale if kind == "tdi" else np.abs(w).max()
                            rel = _FDOT_REL[cls] if kind == "fdot" else _REL
                            np.testing.assert_allclose(g, w, rtol=0, atol=rel * scale)

    def test_the_old_call_used_the_next_interval(self):
        """The premise of the test above: at 16 ulp below the points the two differ."""
        t = self._below(16)
        for out in self.outputs:
            subs = np.arange(out.num_sub)
            with self.subTest(output=type(out).__name__):
                amp, amp_ref = out.eval_tracer(t, subs)[0], ref_eval_tracer(out, t, subs)[0]
                self.assertGreater(int(np.sum(amp != amp_ref)), 0)


if __name__ == "__main__":
    unittest.main()

"""The mode-amplitude cubics of the sparse EMRI front end.

The amplitudes of the FEW holder are splined over the trajectory knots with gpubackendtools'
``CubicSplineInterpolant`` on the response's array module (no scipy, no loop over modes on the
host). These tests pin that to scipy's not-a-knot ``CubicSpline``, which the front end used
before, and check that building a template's kernel inputs never reads the holder's amplitudes
back to the host. No FEW generator is needed: the holder and the integrator are synthetic.
"""
import sys
import unittest
import warnings
from types import SimpleNamespace
from unittest import mock

import numpy as np
from scipy.interpolate import CubicSpline

#: positions inside a knot interval (fractions of its length): four values fix a cubic
_FRACTIONS = (0.0, 0.3, 0.6, 0.95)


def _knots(K, rng):
    """Uneven knots from 0 (FEW's clock): long steps first, short ones towards the end."""
    steps = np.exp(0.5 * rng.normal(size=K - 1)) * np.linspace(3e4, 2e2, K - 1)
    return np.concatenate([[0.0], np.cumsum(steps)])


def _amplitudes(K, nm, rng):
    return (rng.normal(size=(K, nm)) + 1j * rng.normal(size=(K, nm))) * np.linspace(1, 2, K)[:, None] * 1e-3


def _cubic_values(t_k, c):
    """Monomial cubics ``c`` ``(n, K - 1, 4)`` in ``t - t_k[g]`` at ``_FRACTIONS`` of every
    interval: ``(n, K - 1, len(_FRACTIONS))``."""
    dx = np.diff(t_k)[:, None] * np.array(_FRACTIONS)[None, :]
    c = np.asarray(c)[:, :, None, :]
    return c[..., 0] + dx * (c[..., 1] + dx * (c[..., 2] + dx * c[..., 3]))


def _scipy_values(t_k, y):
    """scipy's not-a-knot spline of the columns of ``y`` ``(K, n)`` at the same points:
    ``(n, K - 1, len(_FRACTIONS))``. From scipy's coefficients at the same offsets from the
    knots: evaluating the spline at absolute times instead rounds ``t - t_k[g]`` (1e-11 of an
    interval late in a year-long trajectory), which is not a property of the spline."""
    return _cubic_values(t_k, np.moveaxis(CubicSpline(t_k, y, axis=0).c[::-1], (0, 1, 2), (2, 1, 0)))


def _holder(t_k, nm, rng, *, minus=True, ms=None, wrap=lambda a: a):
    """A synthetic FEW sparse holder; ``wrap`` is applied to the arrays FEW keeps on its device."""
    K = t_k.size
    ms = np.array([2, 1, 0, 3, 2][:nm]) if ms is None else np.asarray(ms)
    ylms = rng.normal(size=(2 if minus else 1) * nm) + 1j * rng.normal(size=(2 if minus else 1) * nm)
    return SimpleNamespace(
        t_arr=t_k.copy(), teuk_modes=wrap(_amplitudes(K, nm, rng)), ylms=wrap(ylms),
        phases=wrap(rng.normal(size=(K, 3))), freqs=wrap(rng.normal(size=(K, 3))),
        ls=np.array([2, 3, 2, 3, 4][:nm]), ms=ms, ks=np.zeros(nm, dtype=int),
        ns=np.array([0, -1, 2, 1, -2][:nm]), integrate_backwards=False)


def _integrator(t_k, rng):
    """What ``dense_inputs_from_holder`` reads from FEW's trajectory integrator (forwards)."""
    return SimpleNamespace(
        integrator_t_cache=t_k.copy(), integrator_spline_coeff=rng.normal(size=(t_k.size - 1, 6, 8)),
        massratio=1e-5, integrate_backwards=False,
        eval_integrator_spline=lambda t: np.zeros((np.size(t), 6)))


def _scipy_reference(H):
    """``(mkn, amp_re, amp_im)`` as the front end built them with scipy and a loop over modes."""
    t_k = np.asarray(H.t_arr, dtype=float)
    teuk = np.asarray(H.teuk_modes)
    nm = teuk.shape[1]
    cr = CubicSpline(t_k, teuk.real, axis=0).c[::-1]         # (4, K - 1, nm), a0..a3
    ci = CubicSpline(t_k, teuk.imag, axis=0).c[::-1]
    ylms = np.asarray(H.ylms)
    mkn, are, aim = [], [], []
    for j in range(nm):
        y = ylms[j]
        are.append((y.real * cr[:, :, j] - y.imag * ci[:, :, j]).T)
        aim.append((y.real * ci[:, :, j] + y.imag * cr[:, :, j]).T)
        mkn.append((H.ms[j], H.ks[j], H.ns[j]))
    if ylms.shape[0] == 2 * nm:
        for j in np.flatnonzero(H.ms != 0):
            y = ((-1.0) ** H.ls[j]) * ylms[nm + j]
            are.append((y.real * cr[:, :, j] + y.imag * ci[:, :, j]).T)
            aim.append((-y.real * ci[:, :, j] + y.imag * cr[:, :, j]).T)
            mkn.append((-H.ms[j], -H.ks[j], -H.ns[j]))
    return np.array(mkn, dtype=np.int32), np.array(are), np.array(aim)


def _assert_cubics_close(t_k, got, ref):
    """``got``, ``ref``: ``(amp_re, amp_im)`` cubics, equal to 1e-12 of the largest amplitude."""
    scale = np.max(np.abs(_cubic_values(t_k, ref[0]) + 1j * _cubic_values(t_k, ref[1])))
    for g, r in zip(got, ref):
        np.testing.assert_allclose(_cubic_values(t_k, g), _cubic_values(t_k, r), rtol=0, atol=1e-12 * scale)


class _OnDevice(np.ndarray):
    """A numpy array standing in for a device array: reading it back to the host fails the test."""

    def get(self):
        raise AssertionError("a device array was read back to the host")


def _on_device(a):
    return np.asarray(a).view(_OnDevice)


class _CudaArray:
    """What the front end sees of a cupy array: the CUDA array interface, ``get()``, and no
    implicit conversion to numpy."""

    __cuda_array_interface__ = {}

    def __init__(self, a):
        self._a = np.asarray(a)
        self.shape = self._a.shape

    def get(self):
        return self._a

    def __array__(self, *args, **kwargs):
        raise TypeError("Implicit conversion to a NumPy array is not allowed.")


class AmplitudeCubicsTest(unittest.TestCase):
    """``amplitude_cubics``: scipy's not-a-knot cubics, as monomials in ``t - t_k[g]``."""

    def _check(self, K, nm=5):
        from lisatools.sources.emri.sparse_tracks import amplitude_cubics

        rng = np.random.default_rng(100 + K)
        t_k = _knots(K, rng)
        teuk = _amplitudes(K, nm, rng)
        cr, ci = amplitude_cubics(t_k, teuk)
        self.assertEqual(cr.shape, (nm, K - 1, 4))
        self.assertEqual(ci.shape, (nm, K - 1, 4))
        ref_re, ref_im = _scipy_values(t_k, teuk.real), _scipy_values(t_k, teuk.imag)
        # the size of the interpolant (on very uneven knots it swings far above the data)
        scale = max(np.max(np.abs(ref_re)), np.max(np.abs(ref_im)))
        np.testing.assert_allclose(_cubic_values(t_k, cr), ref_re, rtol=0, atol=1e-12 * scale)
        np.testing.assert_allclose(_cubic_values(t_k, ci), ref_im, rtol=0, atol=1e-12 * scale)

    def test_match_scipy_on_uneven_knots(self):
        for K in (300, 60, 5, 4):
            with self.subTest(K=K):
                self._check(K)

    def test_match_scipy_on_three_and_two_knots(self):
        # scipy: a parabola through three points, a line through two. The gpubackendtools fit
        # needs four (three knots give wrong values, two give NaN, and on a GPU its solver
        # exits the process below three: MIN_RESPONSE_POINTS), so these never reach it.
        for K in (3, 2):
            with self.subTest(K=K):
                self._check(K)

    def test_no_warning_with_the_first_knot_at_zero(self):
        from lisatools.sources.emri.sparse_tracks import amplitude_cubics

        rng = np.random.default_rng(7)
        t_k = _knots(40, rng)
        self.assertEqual(t_k[0], 0.0)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            amplitude_cubics(t_k, _amplitudes(40, 3, rng))

    def test_a_single_knot_is_refused(self):
        from lisatools.sources.emri.sparse_tracks import amplitude_cubics

        with self.assertRaises(ValueError):
            amplitude_cubics(np.array([0.0]), np.ones((1, 2), dtype=complex))


class DenseInputsAmplitudesTest(unittest.TestCase):
    """``dense_inputs_from_holder``: the kernel's amplitude cubics (times Y_lm, -m partners
    included) and its mode list against the scipy construction."""

    def _check(self, minus, ms=None):
        from lisatools.sources.emri.sparse_tracks import dense_inputs_from_holder

        rng = np.random.default_rng(11)
        t_k = _knots(50, rng)
        H = _holder(t_k, 5, rng, minus=minus, ms=ms)
        t_out, C, mkn, are, aim = dense_inputs_from_holder(
            H, _integrator(t_k, rng), a=0.9, xI0=1.0, backend="cpu")
        mkn_ref, are_ref, aim_ref = _scipy_reference(H)
        np.testing.assert_array_equal(t_out, t_k)
        self.assertEqual(C.shape, (t_k.size - 1, 3, 8))
        self.assertEqual(mkn.dtype, np.int32)
        np.testing.assert_array_equal(mkn, mkn_ref)
        self.assertEqual(are.shape, are_ref.shape)
        self.assertEqual(aim.shape, aim_ref.shape)
        _assert_cubics_close(t_k, (are, aim), (are_ref, aim_ref))
        for a in (are, aim):
            self.assertTrue(a.flags.c_contiguous)
            self.assertEqual(a.dtype, np.float64)

    def test_with_minus_m_partners(self):
        self._check(minus=True)

    def test_without_minus_m_partners(self):
        self._check(minus=False)

    def test_only_m_zero_modes_have_no_partner(self):
        self._check(minus=True, ms=[0, 0, 0, 0, 0])

    def test_a_device_holder_with_a_host_backend_is_copied_to_the_host(self):
        # a GPU FEW generator feeding a CPU response: the one case where the amplitudes must
        # come to the host, as they always did before
        from lisatools.sources.emri.sparse_tracks import dense_inputs_from_holder

        rng = np.random.default_rng(11)
        t_k = _knots(50, rng)
        H = _holder(t_k, 5, rng)
        integ = _integrator(t_k, rng)
        expected = dense_inputs_from_holder(H, integ, a=0.9, xI0=1.0, backend="cpu")
        fields = dict(H.__dict__)
        for name in ("t_arr", "teuk_modes", "ylms", "ls", "ms", "ks", "ns"):
            fields[name] = _CudaArray(fields[name])
        got = dense_inputs_from_holder(SimpleNamespace(**fields), integ, a=0.9, xI0=1.0, backend="cpu")
        for g, e in zip(got, expected):
            self.assertIs(type(g), np.ndarray)
            np.testing.assert_array_equal(g, e)


class HarmonicTracksAmplitudeTest(unittest.TestCase):
    """``harmonic_tracks_from_holder`` evaluates the same amplitude splines as the kernel inputs."""

    def test_track_amplitudes_match_scipy(self):
        from lisatools.sources.emri.sparse_tracks import harmonic_tracks_from_holder

        rng = np.random.default_rng(23)
        t_k = _knots(50, rng)
        H = _holder(t_k, 5, rng)
        t = np.sort(rng.uniform(t_k[0], t_k[-1], 300))
        tracks = harmonic_tracks_from_holder(H, _integrator(t_k, rng), t, a=0.9, xI0=1.0, phase_only=True)
        teuk = np.asarray(H.teuk_modes)
        nm = teuk.shape[1]
        A = CubicSpline(t_k, teuk.real, axis=0)(t) + 1j * CubicSpline(t_k, teuk.imag, axis=0)(t)   # (T, nm)
        ref = [A[:, j] * H.ylms[j] for j in range(nm)]
        ref += [((-1.0) ** H.ls[j]) * H.ylms[nm + j] * np.conj(A[:, j]) for j in np.flatnonzero(H.ms != 0)]
        self.assertEqual(len(tracks), len(ref))
        scale = np.max(np.abs(ref))
        for tr, r in zip(tracks, ref):
            np.testing.assert_allclose(tr.amp, r, rtol=0, atol=1e-12 * scale)


class HolderStaysOnDeviceTest(unittest.TestCase):
    """A template's kernel inputs are built without reading the holder's amplitudes, harmonics,
    phases or frequencies back to the host: only the knots and the mode indices are host data."""

    def test_template_inputs_do_not_read_the_holder_back(self):
        try:
            import few  # noqa: F401  (few_holder reads FEW's viewing-angle helpers)
        except Exception as exc:  # pragma: no cover
            self.skipTest(f"FEW unavailable: {exc}")
        from lisatools.sources.emri.sparse_tracks import EMRISparseResponse

        rng = np.random.default_rng(31)
        t_k = _knots(50, rng)
        H = _holder(t_k, 5, rng, wrap=_on_device)

        def few_gen(*args, **kwargs):
            return H

        few_gen.inspiral_kwargs = {}
        few_gen.inspiral_generator = SimpleNamespace(inspiral_generator=_integrator(t_k, rng))
        response = EMRISparseResponse(few_gen, orbits=None, tdi_config=None, t_start=0.0,
                                      t_window=(0.0, float(t_k[-1])), data_dt=5.0, force_backend="cpu")
        few_args = (1e6, 10.0, 0.9, 10.0, 0.3, 1.0, 1.0, 0.4, 1.1, 0.7, 2.0, 0.1, 0.2, 0.3)
        item, holder = response.template_inputs(few_args, lam=1.1, beta=0.3)

        self.assertIs(holder.teuk_modes, H.teuk_modes)
        self.assertIs(holder.ylms, H.ylms)
        np.testing.assert_array_equal(holder.t_arr, t_k)
        self.assertIs(type(holder.t_arr), np.ndarray)
        (t_out, _C, mkn, are, aim), _angles = item
        mkn_ref, are_ref, aim_ref = _scipy_reference(H)
        np.testing.assert_array_equal(t_out, t_k)
        np.testing.assert_array_equal(mkn, mkn_ref)
        _assert_cubics_close(t_k, (are, aim), (are_ref, aim_ref))


class FreshStepperTest(unittest.TestCase):
    """``few_holder`` calls FEW with DOPR853's step-size controller memory cleared, so that a
    template does not depend on the trajectories integrated before it (alone or inside a batch);
    through ``few.trajectory.pool`` and on a FEW without it."""

    def test_few_finds_no_controller_memory(self):
        try:
            import few  # noqa: F401  (few_holder reads FEW's viewing-angle helpers)
        except Exception as exc:  # pragma: no cover
            self.skipTest(f"FEW unavailable: {exc}")
        from lisatools.sources.emri.sparse_tracks import EMRISparseResponse

        rng = np.random.default_rng(7)
        t_k = _knots(20, rng)
        H = _holder(t_k, 3, rng)
        dopr, found = SimpleNamespace(), []

        def remember():  # what a trajectory leaves on the stepper
            dopr.errOldTemp, dopr.previousRejectTemp = np.array([0.7]), np.array([True])

        def few_gen(*args, **kwargs):
            found.append(sorted(vars(dopr)))
            remember()
            return H

        few_gen.inspiral_kwargs = {}
        few_gen.inspiral_generator = SimpleNamespace(inspiral_generator=SimpleNamespace(dopr=dopr))
        response = EMRISparseResponse(few_gen, orbits=None, tdi_config=None, t_start=0.0,
                                      t_window=(0.0, float(t_k[-1])), data_dt=5.0)
        few_args = (1e6, 10.0, 0.9, 10.0, 0.3, 1.0, 1.0, 0.4, 1.1, 0.7, 2.0, 0.1, 0.2, 0.3)
        for pool in ("importable", "missing"):
            missing = {"few.trajectory.pool": None} if pool == "missing" else {}
            with self.subTest(few_trajectory_pool=pool), mock.patch.dict(sys.modules, missing):
                found.clear()
                remember()
                response.few_holder(few_args)
                response.few_holder(few_args)
                self.assertEqual(found, [[], []])


class TrackSpanTest(unittest.TestCase):
    """``EMRITrackSource``: the time span of every harmonic's track is that of its template's
    response grid, which the host built; the response output is not read back for it."""

    def test_track_span_comes_from_the_host_grids(self):
        from lisatools.sources.emri.sparse_tracks import EMRISparseResponse, EMRITrackSource

        t_start = 2.0e7 + 1.0 / 3.0
        grids = [np.array([700.0, 1900.5, 3000.25, 4500.125]),
                 np.array([650.0, 660.0, 1e3 / 3.0 + 700.0, 8000.0, 90000.0, 123456.789])]
        harmonics = [2, 3]                            # the items: their numbers of harmonics
        made = []

        def tracks(items, t_grid):                    # the grids of a call have one length
            temp = np.repeat(np.arange(len(items)), items)
            made.append((t_start + np.stack(t_grid))[temp])
            return SimpleNamespace(_temp=temp, x=_on_device(made[-1]))

        response = SimpleNamespace(t_start=t_start, xp=np, DELAY_MARGIN=600.0, tracks=tracks,
                                   ends_before_window=lambda H: False, sparse_grid=lambda H: H.grid)
        response.tracks_by_grid_length = lambda items, g: EMRISparseResponse.tracks_by_grid_length(
            response, items, g)
        holders = [SimpleNamespace(t_arr=np.array([0.0, 2e5]), grid=g) for g in grids]
        source = EMRITrackSource(response, harmonics, holders)

        lo, hi = source.track_span()                  # one call per grid length, shortest first
        np.testing.assert_array_equal(lo, np.concatenate([x.min(axis=1) for x in made]))
        np.testing.assert_array_equal(hi, np.concatenate([x.max(axis=1) for x in made]))
        np.testing.assert_array_equal(source.component_row, [0, 0, 1, 1, 1])


if __name__ == "__main__":
    unittest.main()

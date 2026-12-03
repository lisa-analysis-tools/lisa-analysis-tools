"""JAX backend: spline-fed TDI on the fly, against the CPU C++ and against the direct response.

References: the C++ ``TDSplineTDIWaveform`` / ``FDSplineTDIWaveform`` kernels behind
``TDTDIonTheFly`` / ``FDTDIonTheFly`` on the CPU backend, and the direct response
(``pyResponseTDI``) on the CPU and on the JAX backend. Skipped when jax is missing.
"""

import builtins
import sys
import typing
import unittest
import warnings

# eryn-side import shims (see tests/test_quintic_response.py)
sys.modules.setdefault("scienceplots", None)
builtins.typing = typing

import numpy as np

try:
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    HAS_JAX = True
except (ImportError, ModuleNotFoundError):
    HAS_JAX = False

import lisatools  # noqa: F401
from lisatools.detector import EqualArmlengthOrbits, ESAOrbits

warnings.simplefilter("ignore", DeprecationWarning)


_ORBIT_CACHE = {}


def _orbits(orbits_cls=EqualArmlengthOrbits, grid_step=3600.0):
    """CPU-backend orbits on a coarse grid (one hour by default), built once per class and step.

    The default grid (``linear_interp_setup``: 50 s over the whole file) is 3 million rows and
    costs 3 GB to build; both
    backends read the same tables here, so a coarse grid tests the same code for 1/70 of that.
    """
    key = (orbits_cls, grid_step)
    if key not in _ORBIT_CACHE:
        orbits = orbits_cls(force_backend="cpu", linear_interp_setup=False, dt=grid_step)
        orbits.pycppdetector_args  # build the grid once; copies of a configured orbit share it
        _ORBIT_CACHE[key] = orbits
    return _ORBIT_CACHE[key]


def _rel(a, b):
    a = np.asarray(a)
    b = np.asarray(b)
    return float(np.abs(a - b).max() / np.abs(b).max())


# three sources: (inclination, polarization, longitude, latitude)
_INC = np.array([0.4, 1.2, 2.0])
_PSI = np.array([0.2, 1.0, 2.5])
_LAM = np.array([1.0, 3.0, 5.0])
_BETA = np.array([0.3, -0.7, 1.1])
_F0 = np.array([2e-3, 5e-3, 1e-2])
_FDOT = np.array([1e-12, 3e-11, 1e-10])
_AMP = 1e-21 * np.array([1.0, 2.0, 0.5])


def _nodes(n_nodes=4096, t_start=1.0e4, t_end=2.001e7):
    """Amplitude and phase samples of three chirping sources on a shared uniform grid."""
    t = np.linspace(t_start, t_end, n_nodes)
    amp = _AMP[:, None] * (1.0 + 0.2 * np.cos(1e-7 * t))[None, :]
    phase = 2 * np.pi * (_F0[:, None] * t[None, :] + 0.5 * _FDOT[:, None] * t[None, :] ** 2)
    return t, amp, phase


def _cpu_reference(t_eval, orbits_cls=EqualArmlengthOrbits, generation="2nd generation", nodes=None):
    """TDIOutput of the C++ TD on-the-fly kernel for the three sources of :func:`_nodes`."""
    from lisatools.response.tdiconfig import TDIConfig
    from lisatools.response.tdionfly import TDTDIonTheFly

    t, amp, phase = _nodes() if nodes is None else nodes
    gen = TDTDIonTheFly(
        t_eval, amp, phase, 0.1, 3, t_input=t,
        tdi_config=TDIConfig(generation, force_backend="cpu"),
        orbits=_orbits(orbits_cls), force_backend="cpu",
    )
    return gen, gen(_INC, _PSI, _LAM, _BETA)


def _complex_tdi(tdi_amp, tdi_phase, phase_ref):
    tdi_amp, tdi_phase, phase_ref = (np.asarray(a) for a in (tdi_amp, tdi_phase, phase_ref))
    return tdi_amp * np.exp(-1j * (tdi_phase + phase_ref[..., None, :]))


def _jax_handles(orbits_cls=EqualArmlengthOrbits, generation="2nd generation"):
    from lisatools.jax.orbits import OrbitsWrapJAX
    from lisatools.jax.response.tdi_config import TDIConfigWrapJAX
    from lisatools.response.tdiconfig import TDIConfig

    orbits = OrbitsWrapJAX(*_orbits(orbits_cls).pycppdetector_args)
    tdi_config = TDIConfigWrapJAX(*TDIConfig(generation, force_backend="cpu").pytdiconfig_args)
    return orbits, tdi_config


@unittest.skipUnless(HAS_JAX, "jax is not installed")
class TestJaxCubicSpline(unittest.TestCase):
    """The not-a-knot cubic spline fit in JAX against the C++ fit of GPUBackendTools."""

    def _compare(self, x, y):
        from gpubackendtools.interpolate import CubicSplineInterpolant

        from lisatools.jax.response.spline import eval_cubic_spline, fit_cubic_spline

        ref = CubicSplineInterpolant(x[None, :].copy(), y[None, :].copy(), force_backend="cpu")
        c1, c2, c3 = fit_cubic_spline(jnp.asarray(x), jnp.asarray(y))
        n = x.shape[0]
        # Loose on the coefficients: on a grid with very uneven spacing the C++ fit itself is
        # 5e-9 from scipy in c3 (this fit is identical to scipy); the values below agree tightly.
        for ours, theirs in ((c1, ref.c1_flat), (c2, ref.c2_flat), (c3, ref.c3_flat)):
            theirs = np.asarray(theirs)[: n - 1]
            np.testing.assert_allclose(
                np.asarray(ours)[: n - 1], theirs, rtol=0, atol=1e-7 * np.abs(theirs).max()
            )
        x_new = np.linspace(x[0], x[-1], 777)[1:-1]
        out = eval_cubic_spline(jnp.asarray(x), jnp.asarray(y), c1, c2, c3, jnp.asarray(x_new))
        expected = np.asarray(ref(x_new[None, :]))[0]
        np.testing.assert_allclose(np.asarray(out), expected, rtol=0, atol=1e-12 * np.abs(y).max())

    def test_uniform_grid(self):
        x = np.linspace(10.0, 2.0e4, 301)
        self._compare(x, np.sin(1e-3 * x) + 1e-4 * x)

    def test_general_grid(self):
        x = np.sort(np.random.default_rng(3).uniform(0.0, 50.0, 200))
        self._compare(x, np.cos(0.3 * x) * np.exp(-0.01 * x))

    def test_fit_is_differentiable(self):
        from lisatools.jax.response.spline import eval_cubic_spline, fit_cubic_spline

        x = jnp.linspace(0.0, 10.0, 41)
        x_new = jnp.asarray([0.37, 4.2, 9.81])

        def value(scale):
            y = jnp.sin(scale * x)
            return jnp.sum(eval_cubic_spline(x, y, *fit_cubic_spline(x, y), x_new))

        grad = float(jax.grad(value)(1.3))
        fd = float((value(1.3 + 1e-6) - value(1.3 - 1e-6)) / 2e-6)
        self.assertLess(abs(grad - fd), 1e-7 * abs(fd))


@unittest.skipUnless(HAS_JAX, "jax is not installed")
class TestJaxTDSplineKernel(unittest.TestCase):
    """td_spline_tdi against the C++ TDSplineTDIWaveform (through the CPU TDTDIonTheFly)."""

    t_eval = np.linspace(5.0e4, 1.9e7, 1024)

    def _jax(self, t_eval, orbits_cls=EqualArmlengthOrbits, generation="2nd generation", nodes=None):
        from lisatools.jax.response.tdi_on_the_fly import td_spline_tdi

        orbits, tdi_config = _jax_handles(orbits_cls, generation)
        t, amp, phase = _nodes() if nodes is None else nodes

        def one(amp_i, phase_i, inc, psi, lam, beta):
            return td_spline_tdi(
                jnp.asarray(t), amp_i, phase_i, inc, psi, lam, beta, jnp.asarray(t_eval),
                orbits=orbits, tdi_config=tdi_config,
            )

        return jax.jit(jax.vmap(one))(
            jnp.asarray(amp), jnp.asarray(phase),
            jnp.asarray(_INC), jnp.asarray(_PSI), jnp.asarray(_LAM), jnp.asarray(_BETA),
        )

    def _check(self, **kwargs):
        _, ref = _cpu_reference(self.t_eval, **kwargs)
        channels, tdi_amp, tdi_phase, phase_ref = self._jax(self.t_eval, **kwargs)
        self.assertEqual(channels.shape, (3, 3, self.t_eval.size))
        ref_complex = _complex_tdi(ref.tdi_amp, ref.tdi_phase, ref.phase_ref)
        self.assertLess(_rel(channels, ref_complex), 1e-9)
        self.assertLess(_rel(_complex_tdi(tdi_amp, tdi_phase, phase_ref), ref_complex), 1e-9)
        self.assertLess(_rel(tdi_amp, ref.tdi_amp), 1e-9)
        self.assertLess(float(np.abs(np.asarray(phase_ref) - np.asarray(ref.phase_ref)).max()), 1e-8)
        self.assertLess(float(np.abs(np.asarray(tdi_phase) - np.asarray(ref.tdi_phase)).max()), 1e-8)

    def test_second_generation(self):
        self._check()

    def test_first_generation(self):
        self._check(generation="1st generation")

    def test_esa_orbits(self):
        self._check(orbits_cls=ESAOrbits)

    def test_zero_outside_the_orbit_tables(self):
        """Past the end of the orbit tables both the C++ and JAX return zero channels."""
        orbit_end = float(_orbits().t[-1])
        t_eval = np.linspace(orbit_end - 2.0e6, orbit_end + 2.0e6, 64)
        nodes = _nodes(n_nodes=8192, t_start=orbit_end - 3.0e6, t_end=orbit_end + 3.0e6)
        _, ref = _cpu_reference(t_eval, nodes=nodes)
        channels, tdi_amp, _, _ = self._jax(t_eval, nodes=nodes)
        outside = t_eval > orbit_end + 1.0e4
        self.assertTrue(np.all(np.asarray(ref.tdi_amp)[..., outside] == 0.0))
        self.assertTrue(np.all(np.asarray(channels)[..., outside] == 0.0))
        self.assertTrue(np.all(np.asarray(tdi_amp)[..., outside] == 0.0))
        self.assertGreater(np.abs(np.asarray(channels)[..., ~outside]).max(), 0.0)

    def test_source_on_an_arm_axis_stays_finite(self):
        """k parallel to an arm: 1 - k.n = 0; the C++ skips the unit, JAX must not give NaN."""
        from lisatools.jax.orbits import OrbitsWrapJAX
        from lisatools.jax.response.tdi_on_the_fly import td_spline_tdi

        _, tdi_config = _jax_handles(generation="1st generation")
        n_t = 8
        x = np.zeros((n_t, 3, 3))
        x[:, 1, 0] = 2.5e9  # spacecraft 2 on the x axis, spacecraft 1 at the origin
        x[:, 2, 1] = 2.5e9  # spacecraft 3 on the y axis
        ltt = np.full((n_t, 6), 2.5e9 / 299792458.0)
        links = np.array([12, 23, 31, 13, 32, 21], dtype=np.int32)
        sc_r = np.array([1, 2, 3, 1, 3, 2], dtype=np.int32)
        sc_e = np.array([2, 3, 1, 3, 2, 1], dtype=np.int32)
        orbits = OrbitsWrapJAX(
            0.0, 1.0e5, n_t, 0.0, 1.0e5, n_t,
            np.zeros((n_t, 6, 3)).flatten(), ltt.flatten(), x.flatten(), links, sc_r, sc_e, 2.5e9,
        )
        t_nodes = jnp.linspace(0.0, 7.0e5, 2001)
        amp = jnp.full_like(t_nodes, 1e-21)
        phase = 2 * jnp.pi * 3e-3 * t_nodes
        t_eval = jnp.linspace(1.0e5, 6.0e5, 32)

        def channels(lam):
            # link 12 is received on 1 from 2: n = x_1 - x_2 = -x; k = -x needs lam = 0, beta = 0
            return td_spline_tdi(
                t_nodes, amp, phase, 0.3, 0.2, lam, 0.0, t_eval, orbits=orbits, tdi_config=tdi_config
            )[0]

        out = channels(0.0)
        self.assertTrue(bool(jnp.all(jnp.isfinite(out.real) & jnp.isfinite(out.imag))))
        self.assertGreater(float(jnp.abs(out).max()), 0.0)
        # reverse mode: an infinite 1 / (1 - k.n) behind a mask would still give 0 * inf = NaN
        grad = jax.grad(lambda lam: jnp.sum(jnp.abs(channels(lam)) ** 2) * 1e40)(0.0)
        self.assertTrue(bool(jnp.all(jnp.isfinite(grad))))


@unittest.skipUnless(HAS_JAX, "jax is not installed")
class TestJaxFDSplineKernel(unittest.TestCase):
    """fd_spline_tdi against the C++ FDSplineTDIWaveform (through the CPU FDTDIonTheFly)."""

    t_eval = np.linspace(5.0e4, 1.9e7, 1024)

    @staticmethod
    def _freq_nodes():
        t, amp, _ = _nodes()
        freq = _F0[:, None] + _FDOT[:, None] * t[None, :]
        return t, amp, freq

    def test_matches_cpu(self):
        from lisatools.jax.response.tdi_on_the_fly import fd_spline_tdi
        from lisatools.response.tdiconfig import TDIConfig
        from lisatools.response.tdionfly import FDTDIonTheFly

        t, amp, freq = self._freq_nodes()
        gen = FDTDIonTheFly(
            self.t_eval, amp, freq, None, 0.1, 3, t_input=t,
            tdi_config=TDIConfig("2nd generation", force_backend="cpu"),
            orbits=_orbits(), force_backend="cpu",
        )
        ref = gen(_INC, _PSI, _LAM, _BETA)
        orbits, tdi_config = _jax_handles()

        def one(amp_i, freq_i, inc, psi, lam, beta):
            return fd_spline_tdi(
                jnp.asarray(t), amp_i, freq_i, inc, psi, lam, beta, jnp.asarray(self.t_eval),
                orbits=orbits, tdi_config=tdi_config,
            )

        channels, tdi_amp, tdi_phase, phase_ref = jax.vmap(one)(
            jnp.asarray(amp), jnp.asarray(freq),
            jnp.asarray(_INC), jnp.asarray(_PSI), jnp.asarray(_LAM), jnp.asarray(_BETA),
        )
        ref_complex = _complex_tdi(ref.tdi_amp, ref.tdi_phase, ref.phase_ref)
        self.assertGreater(np.abs(ref_complex).max(), 0.0)
        self.assertLess(_rel(channels, ref_complex), 1e-9)
        self.assertLess(_rel(tdi_amp, ref.tdi_amp), 1e-9)
        self.assertLess(float(np.abs(np.asarray(phase_ref) - np.asarray(ref.phase_ref)).max()), 1e-8)
        self.assertLess(float(np.abs(np.asarray(tdi_phase) - np.asarray(ref.tdi_phase)).max()), 1e-8)
        # The C++ returns the response of a unit-amplitude wave: its amplitude spline is unused.
        self.assertGreater(np.abs(np.asarray(ref.tdi_amp)).max(), 1e-3)

    def test_apply_amplitude_scales_by_the_amplitude_spline(self):
        from lisatools.jax.response.spline import eval_cubic_spline, fit_cubic_spline
        from lisatools.jax.response.tdi_on_the_fly import fd_spline_tdi

        t, amp, freq = self._freq_nodes()
        orbits, tdi_config = _jax_handles()
        args = (jnp.asarray(t), jnp.asarray(amp[0]), jnp.asarray(freq[0]),
                _INC[0], _PSI[0], _LAM[0], _BETA[0], jnp.asarray(self.t_eval))
        unit = fd_spline_tdi(*args, orbits=orbits, tdi_config=tdi_config)
        scaled = fd_spline_tdi(*args, orbits=orbits, tdi_config=tdi_config, apply_amplitude=True)
        amp_at = eval_cubic_spline(args[0], args[1], *fit_cubic_spline(args[0], args[1]), args[-1])
        np.testing.assert_allclose(np.asarray(scaled[1]), np.asarray(unit[1] * amp_at), rtol=1e-14)
        np.testing.assert_allclose(np.asarray(scaled[0]), np.asarray(unit[0] * amp_at), rtol=1e-14)
        np.testing.assert_array_equal(np.asarray(scaled[2]), np.asarray(unit[2]))


@unittest.skipUnless(HAS_JAX, "jax is not installed")
class TestJaxTDTDIonTheFlyFrontend(unittest.TestCase):
    """TDTDIonTheFly / FDTDIonTheFly with force_backend="jax" against the CPU ones."""

    t_eval = np.linspace(5.0e4, 1.9e7, 1024)

    def _generator(self, backend, amp_scale=1.0, generation="2nd generation"):
        from lisatools.response.tdiconfig import TDIConfig
        from lisatools.response.tdionfly import TDTDIonTheFly

        t, amp, phase = _nodes()
        to_backend = jnp.asarray if backend == "jax" else np.asarray
        return TDTDIonTheFly(
            to_backend(self.t_eval), amp_scale * to_backend(amp), to_backend(phase), 0.1, 3,
            t_input=to_backend(t), tdi_config=TDIConfig(generation, force_backend=backend),
            orbits=_orbits(), force_backend=backend,
        )

    def test_matches_cpu(self):
        ref = self._generator("cpu")(_INC, _PSI, _LAM, _BETA)
        out = self._generator("jax")(*(jnp.asarray(v) for v in (_INC, _PSI, _LAM, _BETA)))
        self.assertEqual(out.tdi_amp.shape, (3, 3, self.t_eval.size))
        ref_complex = _complex_tdi(ref.tdi_amp, ref.tdi_phase, ref.phase_ref)
        self.assertLess(
            _rel(_complex_tdi(out.tdi_amp, out.tdi_phase, out.phase_ref), ref_complex), 1e-9
        )
        self.assertLess(_rel(out.tdi_amp, ref.tdi_amp), 1e-9)
        self.assertLess(float(np.abs(np.asarray(out.tdi_phase) - np.asarray(ref.tdi_phase)).max()), 1e-8)
        self.assertLess(float(np.abs(np.asarray(out.phase_ref) - np.asarray(ref.phase_ref)).max()), 1e-8)
        self.assertLess(_rel(out.X, ref.X), 1e-9)

    def test_output_splines_match_cpu(self):
        ref = self._generator("cpu")(_INC, _PSI, _LAM, _BETA, return_spline=True)
        out = self._generator("jax")(
            *(jnp.asarray(v) for v in (_INC, _PSI, _LAM, _BETA)), return_spline=True
        )
        t_dense = np.tile(np.linspace(1.0e5, 1.8e7, 5000), (3, 1))
        expected = np.asarray(ref.eval_tdi(t_dense))
        got = np.asarray(out.eval_tdi(jnp.asarray(t_dense)))
        self.assertEqual(got.shape, expected.shape)
        self.assertLess(_rel(got, expected), 1e-8)

    def test_gradients_through_the_frontend(self):
        """Derivatives pass through the frontend, including the spline fit of the input samples."""
        angles = tuple(jnp.asarray(v) for v in (_INC, _PSI, _LAM, _BETA))

        def loss(p):
            out = self._generator("jax", amp_scale=p[0])(
                angles[0], angles[1], angles[2] + p[1], angles[3]
            )
            return jnp.sum(out.tdi_amp**2) * 1e40

        p0 = jnp.asarray([1.0, 0.0])
        grad = np.asarray(jax.grad(loss)(p0))
        # steps large enough to stay above the rounding noise of the loss (the phases are ~1e6 rad)
        for i, eps in enumerate((1e-4, 1e-4)):
            dp = jnp.zeros(2).at[i].set(eps)
            fd = float((loss(p0 + dp) - loss(p0 - dp)) / (2 * eps))
            self.assertNotEqual(fd, 0.0)
            self.assertLess(abs(grad[i] - fd), 1e-5 * abs(fd), msg=f"parameter {i}")

    def test_a_second_generator_reuses_the_compiled_kernel(self):
        from lisatools.jax.response import wrappers

        angles = tuple(jnp.asarray(v) for v in (_INC, _PSI, _LAM, _BETA))
        self._generator("jax")(*angles)
        compiled = wrappers.td_spline_kernel._cache_size()
        self._generator("jax", amp_scale=2.0)(*angles)
        self.assertEqual(wrappers.td_spline_kernel._cache_size(), compiled)

    def test_orbit_and_spline_tables_are_arguments_of_the_kernel(self):
        from lisatools.jax.response import wrappers

        gen = self._generator("jax")
        wave = gen.wave_gen
        traced = jax.make_jaxpr(
            lambda *args: wrappers.td_spline_function(*args, tdi_config=wave.tdi_config)
        )(wave.orbits, wave.first_spline, wave.second_spline, jnp.ones((3, 4)), jnp.asarray(gen.t_arr))
        shapes = [np.shape(c) for c in traced.consts]
        rows = int(wave.orbits.sc_N)
        nodes = _nodes()[0].size
        self.assertFalse(any(rows in s or nodes in s for s in shapes), msg=str(shapes))

    def test_fd_frontend_matches_cpu(self):
        from lisatools.response.tdiconfig import TDIConfig
        from lisatools.response.tdionfly import FDTDIonTheFly

        t, amp, _ = _nodes()
        freq = _F0[:, None] + _FDOT[:, None] * t[None, :]
        out = {}
        for backend in ("cpu", "jax"):
            to_backend = jnp.asarray if backend == "jax" else np.asarray
            gen = FDTDIonTheFly(
                to_backend(self.t_eval), to_backend(amp), to_backend(freq), None, 0.1, 3,
                t_input=to_backend(t), tdi_config=TDIConfig("2nd generation", force_backend=backend),
                orbits=_orbits(), force_backend=backend,
            )
            out[backend] = gen(*(to_backend(v) for v in (_INC, _PSI, _LAM, _BETA)))
        ref, got = out["cpu"], out["jax"]
        ref_complex = _complex_tdi(ref.tdi_amp, ref.tdi_phase, ref.phase_ref)
        self.assertLess(
            _rel(_complex_tdi(got.tdi_amp, got.tdi_phase, got.phase_ref), ref_complex), 1e-9
        )
        np.testing.assert_allclose(np.asarray(got.f_arr), np.asarray(ref.f_arr), rtol=1e-12)


@unittest.skipUnless(HAS_JAX, "jax is not installed")
class TestOnTheFlyAgainstDirectResponse(unittest.TestCase):
    """TDI on the fly (JAX) against the direct response on the CPU (C++) and on JAX.

    The same source both ways: the on-the-fly kernel reads splines of its amplitude and phase
    at the delayed times; the direct response interpolates dense samples of ``h_+ + i h_x``.
    The two differ by how they see the piecewise-linear orbit: the direct response
    interpolates its projections across the kinks at the orbit nodes, the on-the-fly kernel
    evaluates on either side of them. That difference is proportional to the orbit grid step
    (checked below) and does not depend on the interpolation order.
    """

    n = 16384
    dt = 10.0
    t0 = 30000.0
    t_buffer = 10000.0
    angles = (0.7, 0.4, 1.1, 0.35)  # inclination, polarization, longitude, latitude

    @staticmethod
    def _amp(t):
        return 1e-21 * (1.0 + 0.3 * np.sin(2e-6 * t))

    def _phase(self, t, f0):
        return 2 * np.pi * (f0 * (t - self.t0) + 0.5e-11 * (t - self.t0) ** 2)

    def _direct(self, backend, f0, generation, orbits):
        """X, Y, Z of the direct response and the first valid sample index."""
        from lisatools.response.directresponse import pyResponseTDI

        inc, psi, lam, beta = self.angles
        t = self.t0 + np.arange(self.n) * self.dt
        amp, phase, cosi = self._amp(t), self._phase(t, f0), np.cos(inc)
        hSp = -np.cos(phase) * amp * (1.0 + cosi * cosi)
        hSc = -np.sin(phase) * 2.0 * amp * cosi
        h = (hSp * np.cos(2 * psi) - hSc * np.sin(2 * psi)) + 1j * (
            hSp * np.sin(2 * psi) + hSc * np.cos(2 * psi)
        )
        resp = pyResponseTDI(
            1.0 / self.dt, self.n, tdi=generation, orbits=orbits, force_backend=backend
        )
        resp.get_projections(
            jnp.asarray(h) if backend == "jax" else h, lam, beta, t0=self.t0, t_buffer=self.t_buffer
        )
        return np.asarray(resp.get_tdi_delays()), resp.tdi_start_ind

    def _on_the_fly(self, f0, generation, orbits):
        from lisatools.jax.orbits import OrbitsWrapJAX
        from lisatools.jax.response.tdi_config import TDIConfigWrapJAX
        from lisatools.jax.response.tdi_on_the_fly import td_spline_tdi
        from lisatools.response.tdiconfig import TDIConfig

        t = self.t0 + np.arange(self.n) * self.dt
        t_nodes = np.arange(self.t0 - 3000.0, self.t0 + self.n * self.dt + 3000.0, 50.0)
        channels = td_spline_tdi(
            jnp.asarray(t_nodes), jnp.asarray(self._amp(t_nodes)),
            jnp.asarray(self._phase(t_nodes, f0)), *self.angles, jnp.asarray(t),
            orbits=OrbitsWrapJAX(*orbits.pycppdetector_args),
            tdi_config=TDIConfigWrapJAX(*TDIConfig(generation, force_backend="cpu").pytdiconfig_args),
        )[0]
        return np.asarray(channels.real)  # the TDI of the real waveform

    def _differences(self, f0, generation, orbits):
        fly = self._on_the_fly(f0, generation, orbits)
        out = {}
        for backend in ("cpu", "jax"):
            direct, start = self._direct(backend, f0, generation, orbits)
            valid = slice(start, self.n - start)
            out[backend] = _rel(fly[:, valid], direct[:, valid])
        return out

    def test_second_generation_matches_both_direct_responses(self):
        diff = self._differences(3e-3, "2nd generation", _orbits())
        self.assertLess(diff["cpu"], 5e-7)  # measured 1.2e-7 on the one-hour orbit grid
        self.assertLess(diff["jax"], 5e-7)

    def test_first_generation_esa_orbits_matches_both_direct_responses(self):
        diff = self._differences(1e-2, "1st generation", _orbits(ESAOrbits))
        self.assertLess(diff["cpu"], 1e-7)  # measured 1.4e-8
        self.assertLess(diff["jax"], 1e-7)

    def test_difference_is_proportional_to_the_orbit_grid_step(self):
        coarse = self._differences(1e-3, "2nd generation", _orbits(grid_step=3600.0))
        fine = self._differences(1e-3, "2nd generation", _orbits(grid_step=1200.0))
        for backend in ("cpu", "jax"):
            ratio = coarse[backend] / fine[backend]
            self.assertGreater(ratio, 2.5, msg=backend)  # measured 3.0 for a step 3 times smaller
            self.assertLess(ratio, 3.5, msg=backend)


if __name__ == "__main__":
    unittest.main()

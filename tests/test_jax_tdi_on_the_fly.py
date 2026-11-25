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


def _orbits(orbits_cls=EqualArmlengthOrbits):
    """CPU-backend orbits on a one-hour grid, built once per class.

    The default grid (``linear_interp_setup``: 50 s over the whole file) is 3 million rows and
    costs 3 GB to build; both
    backends read the same tables here, so a coarse grid tests the same code for 1/70 of that.
    """
    if orbits_cls not in _ORBIT_CACHE:
        orbits = orbits_cls(force_backend="cpu", linear_interp_setup=False, dt=3600.0)
        orbits.pycppdetector_args  # build the grid once; copies of a configured orbit share it
        _ORBIT_CACHE[orbits_cls] = orbits
    return _ORBIT_CACHE[orbits_cls]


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
        grad = jax.jacfwd(lambda lam: jnp.abs(channels(lam)) ** 2)(0.0)
        self.assertTrue(bool(jnp.all(jnp.isfinite(grad))))


if __name__ == "__main__":
    unittest.main()

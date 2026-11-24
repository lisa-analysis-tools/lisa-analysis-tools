"""JAX backend: construction, orbits and the direct response, against the CPU C++ backend.

The CPU C++ kernels (``lisatools_backend_cpu``) are the reference. Skipped when jax is missing.
"""

import builtins
import dataclasses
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

import lisatools
from lisatools.detector import EqualArmlengthOrbits, ESAOrbits

warnings.simplefilter("ignore", DeprecationWarning)


@unittest.skipUnless(HAS_JAX, "jax is not installed")
class TestJaxBackend(unittest.TestCase):
    def test_backend_builds(self):
        backend = lisatools.get_backend("jax")
        self.assertEqual(backend.name, "lisatools_jax")
        self.assertIs(backend.xp, jnp)

    def test_loader_names_every_slot(self):
        """A slot added to LISAToolsBackendMethods must be named in the JAX loader."""
        import inspect

        from lisatools.cutils import LISAToolsBackendMethods
        from lisatools.jax import backend as jax_backend

        source = inspect.getsource(jax_backend._jax_methods_loader)
        own = {f.name for f in dataclasses.fields(LISAToolsBackendMethods)}
        from gpubackendtools.gpubackendtools import BackendMethods

        inherited = {f.name for f in dataclasses.fields(BackendMethods)}
        missing = sorted(name for name in own - inherited if f"{name}=" not in source)
        self.assertEqual(missing, [])


def _cpu_orbit_tables(orbits_cls):
    orbits = orbits_cls(force_backend="cpu")
    return orbits, orbits.pycppdetector_args


@unittest.skipUnless(HAS_JAX, "jax is not installed")
class TestOrbitsWrapJAX(unittest.TestCase):
    def _compare(self, orbits_cls):
        from lisatools.jax.orbits import OrbitsWrapJAX

        orbits, args = _cpu_orbit_tables(orbits_cls)
        wrap = OrbitsWrapJAX(*args)
        rng = np.random.default_rng(0)
        t_lo = float(orbits.t[1])
        t_hi = float(orbits.t[-2])
        t = np.sort(rng.uniform(t_lo, t_hi, 2000))
        for sc in (1, 2, 3):
            ref = np.asarray(orbits.get_pos(t, sc))
            out = np.asarray(wrap.get_pos(jnp.asarray(t), sc))
            np.testing.assert_allclose(out, ref, rtol=0.0, atol=4e-16 * np.abs(ref).max())
        for link in (12, 23, 31, 13, 32, 21):
            ref = np.asarray(orbits.get_light_travel_times(t, link))
            out = np.asarray(wrap.get_light_travel_time(jnp.asarray(t), link))
            np.testing.assert_allclose(out, ref, rtol=0.0, atol=4e-16 * np.abs(ref).max())

    def test_matches_cpu_equal_arm(self):
        self._compare(EqualArmlengthOrbits)

    def test_matches_cpu_esa(self):
        self._compare(ESAOrbits)

    def test_constructor_takes_the_cpp_argument_order(self):
        """Spacecraft grid first, then the light-travel-time grid (Orbits.pycppdetector_args)."""
        from lisatools.jax.orbits import OrbitsWrapJAX

        sc_t0, sc_dt, sc_N = 100.0, 50.0, 7
        ltt_t0, ltt_dt, ltt_N = 0.0, 20.0, 11
        rng = np.random.default_rng(1)
        n = rng.normal(size=(sc_N, 6, 3))
        ltt = 8.0 + rng.normal(size=(ltt_N, 6))
        x = rng.normal(size=(sc_N, 3, 3))
        links = np.array([12, 23, 31, 13, 32, 21], dtype=np.int32)
        sc_r = np.array([1, 2, 3, 1, 3, 2], dtype=np.int32)
        sc_e = np.array([2, 3, 1, 3, 2, 1], dtype=np.int32)
        wrap = OrbitsWrapJAX(
            sc_t0, sc_dt, sc_N, ltt_t0, ltt_dt, ltt_N,
            n.flatten(), ltt.flatten(), x.flatten(), links, sc_r, sc_e, 2.5e9,
        )
        # exactly on a node of each grid: the tabulated value comes back
        np.testing.assert_allclose(
            np.asarray(wrap.get_pos(jnp.asarray([sc_t0 + 3 * sc_dt]), 2))[0], x[3, 1], rtol=1e-14
        )
        np.testing.assert_allclose(
            np.asarray(wrap.get_light_travel_time(jnp.asarray([ltt_t0 + 4 * ltt_dt]), 31))[0],
            ltt[4, 2],
            rtol=1e-14,
        )


if __name__ == "__main__":
    unittest.main()

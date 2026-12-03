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
    orbits = _orbits(orbits_cls)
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


def _table_sized_values(closed_jaxpr, table_rows):
    """Constants and intermediate values of a traced function that are as long as an orbit table."""
    found = [("const", np.shape(c)) for c in closed_jaxpr.consts if table_rows in np.shape(c)]

    def walk(jaxpr):
        for eqn in jaxpr.eqns:
            for var in eqn.outvars:
                shape = getattr(var.aval, "shape", ())
                if table_rows in shape:
                    found.append((str(eqn.primitive), shape))
            for param in eqn.params.values():
                sub = getattr(param, "jaxpr", param)
                if hasattr(sub, "eqns"):
                    walk(sub)

    walk(closed_jaxpr.jaxpr)
    return found


@unittest.skipUnless(HAS_JAX, "jax is not installed")
class TestJaxOrbitTablesStayOutOfTheKernels(unittest.TestCase):
    """The orbit tables are arguments of the compiled kernels and are read row by row.

    A table closed over by a jitted function is baked into it as a constant, and slicing a
    column of it copies the column: with the stock 3-million-row tables one small response call
    then peaked at 6 GB.
    """

    @classmethod
    def setUpClass(cls):
        from lisatools.response.tdiconfig import TDIConfig

        backend = lisatools.get_backend("jax")
        cls.orbits = backend.OrbitsWrap(*_orbits().pycppdetector_args)
        cls.response = backend.LISAResponseWrap(
            cls.orbits,
            backend.TDIConfigWrap(*TDIConfig("2nd generation", force_backend="cpu").pytdiconfig_args),
        )
        cls.rows = int(cls.orbits.sc_N)
        cls.n = 4096

    def test_orbits_are_a_pytree_of_their_tables(self):
        leaves = jax.tree_util.tree_leaves(self.orbits)
        self.assertEqual(sorted(leaf.shape for leaf in leaves),
                         sorted([(self.rows, 6, 3), (self.rows, 6), (self.rows, 3, 3)]))
        pos = jax.jit(lambda orbits, t: orbits.get_pos(t, 2))(self.orbits, jnp.asarray([1.0e6]))
        np.testing.assert_array_equal(
            np.asarray(pos), np.asarray(self.orbits.get_pos(jnp.asarray([1.0e6]), 2))
        )

    def test_projection_kernel(self):
        fn = self.response.projection_function(order=25, start_ind=700)
        one = jnp.ones(1)
        traced = jax.make_jaxpr(fn)(
            self.orbits, jnp.ones((1, self.n), dtype=jnp.complex128), one, one, one * 3.0e4, one,
            jnp.arange(self.n) * 10.0, 0.1,
        )
        self.assertEqual(_table_sized_values(traced, self.rows), [])

    def test_tdi_kernel(self):
        fn = self.response.tdi_function(order=25, start_ind=1000)
        traced = jax.make_jaxpr(fn)(
            self.orbits, jnp.ones((1, 6, self.n)), jnp.ones(1) * 3.0e4, jnp.arange(self.n) * 10.0, 0.1
        )
        self.assertEqual(_table_sized_values(traced, self.rows), [])


# --------------------------------------------------------------------------------------
# Direct response (h_+ + i h_x  ->  link projections  ->  TDI)
# --------------------------------------------------------------------------------------
_DT = 10.0
_T_BUFFER = 10000.0
_T0 = 30000.0
_SKY = (1.1, 0.35)


def _waveform(n, dt=_DT, amp=1e-21, f0=3e-3, fdot=1e-11):
    t = np.arange(n) * dt
    envelope = 1.0 + 0.3 * np.sin(2e-6 * t)
    return amp * envelope * np.exp(2j * np.pi * (f0 * t + 0.5 * fdot * t * t))


def _index_spacing(n):
    """Spacing of doubles at the sample index: the scale of the worst-sample disagreement.

    A delayed time is rounded to the spacing of doubles at the absolute time, i.e. to about
    ``spacing(n)`` samples. A last-bit difference upstream (``cos`` of the sky angles, a
    position) flips that rounding on a few samples in a thousand, on any two builds. The
    other samples agree at machine precision, which :func:`_bulk` checks.
    """
    return float(np.spacing(float(n)))


def _rel(a, b):
    a = np.asarray(a)
    b = np.asarray(b)
    return float(np.abs(a - b).max() / np.abs(b).max())


def _bulk(a, b):
    """Median absolute difference over the non-zero part of ``b``, relative to ``max|b|``."""
    a = np.asarray(a)
    b = np.asarray(b)
    keep = b != 0.0
    return float(np.median(np.abs(a - b)[keep]) / np.abs(b).max())


def _frontend(backend, n, orbits_cls=EqualArmlengthOrbits, **kwargs):
    from lisatools.response.directresponse import pyResponseTDI

    return pyResponseTDI(
        1.0 / _DT, n, orbits=_orbits(orbits_cls), force_backend=backend, **kwargs
    )


def _both(n, h, lam, beta, t0=_T0, shift=0.0, orbits_cls=EqualArmlengthOrbits, **kwargs):
    """(y_gw, channels) from the CPU and from the JAX frontend."""
    out = {}
    for backend in ("cpu", "jax"):
        resp = _frontend(backend, n, orbits_cls=orbits_cls, **kwargs)
        h_in = jnp.asarray(h) if backend == "jax" else h
        resp.get_projections(h_in, lam, beta, t0=t0, t0_shift_to_data=shift, t_buffer=_T_BUFFER)
        y_gw = np.asarray(resp.y_gw)
        channels = np.asarray(resp.get_tdi_delays())
        out[backend] = (y_gw, channels)
    return out["cpu"], out["jax"]


@unittest.skipUnless(HAS_JAX, "jax is not installed")
class TestJaxDirectResponseFrontend(unittest.TestCase):
    """pyResponseTDI(force_backend="jax") against pyResponseTDI(force_backend="cpu")."""

    def _check(self, n, proj_factor=6.0, tdi_factor=40.0, **kwargs):
        h = _waveform(n)
        (y_cpu, c_cpu), (y_jax, c_jax) = _both(n, h, *_SKY, shift=3.3, **kwargs)
        self.assertEqual(y_jax.shape, y_cpu.shape)
        self.assertEqual(c_jax.shape, c_cpu.shape)
        self.assertGreater(np.abs(c_cpu).max(), 0.0)
        self.assertLess(_rel(y_jax, y_cpu), proj_factor * _index_spacing(n))
        self.assertLess(_rel(c_jax, c_cpu), tdi_factor * _index_spacing(n))
        self.assertLess(_bulk(y_jax, y_cpu), 1e-14)
        self.assertLess(_bulk(c_jax, c_cpu), 2e-13)

    def test_first_generation_short_input(self):
        self._check(4096, tdi="1st generation")

    def test_first_generation(self):
        self._check(32768, tdi="1st generation")

    def test_second_generation(self):
        self._check(32768, tdi="2nd generation")

    def test_second_generation_long_input(self):
        self._check(131072, tdi="2nd generation")

    def test_second_generation_esa_orbits(self):
        self._check(32768, tdi="2nd generation", orbits_cls=ESAOrbits)

    def test_low_order(self):
        self._check(32768, tdi="2nd generation", order=8)

    def test_aet_channels(self):
        self._check(32768, tdi="2nd generation", tdi_chan="AET")

    def test_ae_channels(self):
        n = 32768
        (_, c_cpu), (_, c_jax) = _both(n, _waveform(n), *_SKY, tdi="2nd generation", tdi_chan="AE")
        self.assertEqual(c_jax.shape, (2, n))
        self.assertLess(_rel(c_jax, c_cpu), 40.0 * _index_spacing(n))

    def test_batch_with_per_source_start_and_shift(self):
        n = 32768
        h = np.stack([_waveform(n), _waveform(n, amp=2e-21, f0=5e-3)])
        lam = np.array([1.1, 4.0])
        beta = np.array([0.35, -0.8])
        t0 = np.array([30000.0, 250000.0])
        shift = np.array([3.3, -4.1])
        (y_cpu, c_cpu), (y_jax, c_jax) = _both(
            n, h, lam, beta, t0=t0, shift=shift, tdi="2nd generation"
        )
        self.assertEqual(y_jax.shape, (2, 6, n))
        self.assertEqual(c_jax.shape, (3, 2, n))
        for b in range(2):
            self.assertLess(_rel(y_jax[b], y_cpu[b]), 6.0 * _index_spacing(n))
            self.assertLess(_rel(c_jax[:, b], c_cpu[:, b]), 40.0 * _index_spacing(n))

    def test_output_is_zero_outside_the_valid_range(self):
        n = 32768
        (_, c_cpu), (_, c_jax) = _both(n, _waveform(n), *_SKY, tdi="2nd generation")
        start = int(_T_BUFFER / _DT)
        self.assertTrue(np.all(c_jax[:, :start] == 0.0))
        self.assertTrue(np.all(c_jax[:, n - start :] == 0.0))
        self.assertTrue(np.all(c_cpu[:, :start] == 0.0))

    def test_white_noise_inner_products(self):
        """<h|h> and <d|h> (d = C++, h = JAX), reported against the 1e-12 rule of CLAUDE.md."""
        n = 131072
        (_, c_cpu), (_, c_jax) = _both(n, _waveform(n), *_SKY, tdi="2nd generation")
        hh_cpu = float(np.sum(c_cpu * c_cpu))
        hh_jax = float(np.sum(c_jax * c_jax))
        dh = float(np.sum(c_cpu * c_jax))
        rel_hh = abs(hh_jax - hh_cpu) / hh_cpu
        rel_dh = abs(dh - hh_cpu) / hh_cpu
        print(f"\n[jax direct response] n={n}: <h|h> reldiff {rel_hh:.2e}, <d|h> reldiff {rel_dh:.2e}")
        self.assertLess(rel_hh, 1e-12)
        self.assertLess(rel_dh, 1e-12)

    def test_quintic_projection_is_not_available(self):
        n = 4096
        resp = _frontend("jax", n, tdi="1st generation")
        with self.assertRaises(NotImplementedError):
            resp.get_projections(
                jnp.asarray(_waveform(n)), *_SKY, t0=_T0, t_buffer=_T_BUFFER, use_spline=True
            )

    def test_gradient_through_the_frontend(self):
        n = 8192
        resp = _frontend("jax", n, tdi="1st generation")
        h = jnp.asarray(_waveform(n))

        def loss(lam):
            resp.get_projections(h, lam, _SKY[1], t0=_T0, t_buffer=_T_BUFFER)
            x = resp.get_tdi_delays()[0]
            return jnp.sum(x * x) * 1e40

        grad = float(jax.grad(loss)(_SKY[0]))
        eps = 1e-6
        fd = float((loss(_SKY[0] + eps) - loss(_SKY[0] - eps)) / (2 * eps))
        self.assertNotEqual(fd, 0.0)
        self.assertLess(abs(grad - fd), 1e-6 * abs(fd))


@unittest.skipUnless(HAS_JAX, "jax is not installed")
class TestJaxResponseWrapper(unittest.TestCase):
    """ResponseWrapper(force_backend="jax") against the CPU one."""

    class _Wave:
        def __call__(self, amp, f0, lam, beta, T=None, dt=None):
            from lisatools.utils.constants import YRSID_SI

            n = int(T * YRSID_SI / dt)
            return _waveform(n, dt=dt, amp=amp, f0=f0)

    def _run(self, backend, remove_garbage):
        from lisatools.response.directresponse import ResponseWrapper

        wrapper = ResponseWrapper(
            self._Wave(), 0.01, _DT, 2, 3,
            t0=_T0, t_buffer=_T_BUFFER, remove_garbage=remove_garbage,
            orbits=_orbits(), force_backend=backend,
            tdi="2nd generation", n_overide=32768,
        )
        return [np.asarray(c) for c in wrapper(1e-21, 3e-3, *_SKY)]

    def test_remove_garbage(self):
        cpu = self._run("cpu", True)
        out = self._run("jax", True)
        self.assertEqual(out[0].shape, cpu[0].shape)
        self.assertLess(_rel(np.asarray(out), np.asarray(cpu)), 40.0 * _index_spacing(32768))

    def test_zero_garbage(self):
        cpu = self._run("cpu", "zero")
        out = self._run("jax", "zero")
        self.assertEqual(out[0].shape, (32768,))
        self.assertTrue(np.all(out[0][:1000] == 0.0))
        self.assertLess(_rel(np.asarray(out), np.asarray(cpu)), 40.0 * _index_spacing(32768))


@unittest.skipUnless(HAS_JAX, "jax is not installed")
class TestJaxDirectResponseFunctions(unittest.TestCase):
    """The functional layer: arrays in, arrays out, under jit, vmap and grad."""

    @classmethod
    def setUpClass(cls):
        from lisatools.jax.orbits import OrbitsWrapJAX
        from lisatools.jax.response.tdi_config import TDIConfigWrapJAX
        from lisatools.response.tdiconfig import TDIConfig

        cls.n = 8192
        cls.order = 25
        cls.start = 1000
        cls.proj_start = 700
        cls.orbits = OrbitsWrapJAX(*_orbits().pycppdetector_args)
        cls.tdi_config = TDIConfigWrapJAX(
            *TDIConfig("2nd generation", force_backend="cpu").pytdiconfig_args
        )
        cls.h = jnp.asarray(_waveform(cls.n))

    def _xyz(self, lam, beta, t0, scale=1.0):
        from lisatools.jax.response.direct import get_projections, get_tdi_delays

        y_gw = get_projections(
            scale * self.h, lam, beta, t0, 0.0,
            orbits=self.orbits, dt=_DT, order=self.order, start_ind=self.proj_start,
        )
        return get_tdi_delays(
            y_gw, t0, orbits=self.orbits, tdi_config=self.tdi_config,
            dt=_DT, order=self.order, start_ind=self.start,
        )

    def test_shapes(self):
        xyz = self._xyz(*_SKY, _T0)
        self.assertEqual(xyz.shape, (3, self.n))

    def test_tdi_stage_alone_matches_cpu_everywhere(self):
        """From the same projections the TDI stage has no rounding to flip: every sample agrees."""
        n = 32768
        cpu = _frontend("cpu", n, tdi="2nd generation")
        cpu.get_projections(_waveform(n), *_SKY, t0=_T0, t0_shift_to_data=3.3, t_buffer=_T_BUFFER)
        ref = np.asarray(cpu.get_tdi_delays())
        from lisatools.jax.response.direct import get_tdi_delays

        out = get_tdi_delays(
            jnp.asarray(cpu.y_gw), _T0 + 3.3, orbits=self.orbits, tdi_config=self.tdi_config,
            dt=_DT, order=25, start_ind=cpu.tdi_start_ind,
        )
        self.assertLess(_rel(out, ref), 1e-12)

    def test_fraction_of_a_large_delay_is_exact(self):
        """The fraction is the exactly rounded ``1 + index - delay * fs`` (as a fused multiply-add)."""
        from fractions import Fraction

        from lisatools.jax.response.direct import delay_to_index

        delay, fs = 1234567.891, 0.1
        index, fraction = delay_to_index(jnp.asarray([delay]), fs)
        exact = 1 + int(index[0]) - Fraction(delay) * Fraction(fs)
        self.assertEqual(float(fraction[0]), float(exact))
        # negative control: the two-rounding form is off by more than a thousand spacings here
        naive = 1.0 + float(index[0]) - delay * fs
        self.assertGreater(abs(naive - float(exact)), 1000 * np.spacing(float(exact)))

    def test_lagrange_coefficients_are_those_of_the_frontend(self):
        from lisatools.jax.response.direct import lagrange_coefficients

        for order in (8, 25):
            cpu = _frontend("cpu", 4096, order=order)
            half, coeffs = lagrange_coefficients(order)
            self.assertEqual(half, cpu.half_order)
            np.testing.assert_array_equal(coeffs, np.asarray(cpu.E_in)[: half - 1])

    def test_jit_gives_the_same_arrays(self):
        ref = np.asarray(self._xyz(*_SKY, _T0))
        out = np.asarray(jax.jit(self._xyz)(*_SKY, _T0))
        self.assertLess(_rel(out, ref), 40.0 * _index_spacing(self.n))
        self.assertLess(_bulk(out, ref), 2e-13)

    def test_vmap_over_sky(self):
        lam = jnp.asarray([1.1, 4.0])
        beta = jnp.asarray([0.35, -0.8])
        out = jax.vmap(lambda a, b: self._xyz(a, b, _T0))(lam, beta)
        self.assertEqual(out.shape, (2, 3, self.n))
        ref = self._xyz(4.0, -0.8, _T0)
        self.assertLess(_rel(out[1], ref), 40.0 * _index_spacing(self.n))
        self.assertLess(_bulk(out[1], ref), 2e-13)

    def test_gradients_match_finite_differences(self):
        def loss(p):
            xyz = self._xyz(p[0], p[1], p[2], scale=p[3])
            return jnp.sum(xyz * xyz) * 1e40

        p0 = jnp.asarray([_SKY[0], _SKY[1], _T0, 1.0])
        grad = np.asarray(jax.jit(jax.grad(loss))(p0))
        loss_jit = jax.jit(loss)
        steps = [1e-6, 1e-6, 1e-1, 1e-6]
        for i, eps in enumerate(steps):
            dp = jnp.zeros(4).at[i].set(eps)
            fd = float((loss_jit(p0 + dp) - loss_jit(p0 - dp)) / (2 * eps))
            self.assertNotEqual(fd, 0.0)
            self.assertLess(abs(grad[i] - fd), 2e-5 * abs(fd), msg=f"parameter {i}")


if __name__ == "__main__":
    unittest.main()

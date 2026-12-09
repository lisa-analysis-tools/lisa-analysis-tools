"""Time-domain waveform classes computed on the JAX backend: placement, window, FFT / STFT, the
hand-over of the result to another backend (``output_backend``), and ``PhenomTHMTDIWaveform`` end to end.

The ``cpu`` backend (numpy, C++ response) is the reference. The first part uses a stub whose
``compute_tdi_channels`` returns fixed ``(times, channels)``, so it needs neither phentax nor orbits.
Skipped when jax is missing.
"""

import builtins
import sys
import typing
import unittest
import warnings
from unittest import mock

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

from lisatools.domains import (
    DomainBaseArray,
    FDSettings,
    FDSignal,
    STFTSignal,
    TDSettings,
    TDSignal,
    WDMSettings,
)
from lisatools.sources.waveformbase import TDWaveformBase
from lisatools.utils.utility import tukey

warnings.simplefilter("ignore", DeprecationWarning)

T0 = 97729089.327664  # an awkward, non-integer data start (the mojito reference time)
DT = 5.0
NPERSEG = 64
N = 4096  # 64 segments


class StubWaveform(TDWaveformBase):
    """``compute_tdi_channels`` returns the ``(times, channels)`` it was given."""

    def __init__(self, times, channels, backend="cpu", **kwargs):
        super().__init__(
            waveform_t0=T0,
            data_td_settings=TDSettings(N, DT, t0=T0, force_backend="cpu"),
            orbits="unused",
            force_backend=backend,
            **kwargs,
        )
        self.out = (times, channels)

    def compute_tdi_channels(self, *args, **kwargs):
        return self.out


def source(k0, n, seed=0):
    """A 3-channel source of ``n`` samples starting ``k0`` samples after the data start."""
    times = T0 + (k0 + np.arange(n)) * DT
    return times, np.random.default_rng(seed).standard_normal((3, n))


def batch(k0s, n, seed=0):
    """Sources of ``n`` samples each, starting ``k0s`` samples after the data start."""
    times = T0 + (np.asarray(k0s)[:, None] + np.arange(n)) * DT
    return times, np.random.default_rng(seed).standard_normal((len(k0s), 3, n))


def both(times, channels, **kwargs):
    """The same source on the ``cpu`` backend (numpy) and on the JAX backend (jax arrays)."""
    return (
        StubWaveform(times.copy(), channels.copy(), backend="cpu", **kwargs),
        StubWaveform(jnp.asarray(times), jnp.asarray(channels), backend="jax", **kwargs),
    )


def is_jax(arr):
    return isinstance(arr, jax.Array)


def rel(a, b):
    """Largest difference of two arrays relative to the largest value of the second."""
    a, b = np.asarray(a), np.asarray(b)
    scale = np.abs(b).max()
    return float(np.abs(a - b).max() / scale) if scale else float(np.abs(a - b).max())


FD_KWARGS = dict(freq_min=1e-4, freq_max=0.09)
STFT_KWARGS = dict(stft_dt=NPERSEG * DT, freq_min=1e-4, freq_max=0.09)

# (start sample, length): inside the data, starting before it, ending after it, covering it
SPANS = {"inside": (300, 500), "starts before": (-37, 500), "ends after": (N - 200, 500), "covers": (-10, N + 30)}


@unittest.skipUnless(HAS_JAX, "jax is not installed")
class TukeyTest(unittest.TestCase):
    def test_same_window_as_numpy(self):
        for n in (16, 17, 4096, 4097):
            for alpha in (0.01, 0.3):
                with self.subTest(n=n, alpha=alpha):
                    window = tukey(n, alpha, xp=jnp)
                    reference = tukey(n, alpha, xp=np)
                    self.assertTrue(is_jax(window))
                    self.assertEqual(window.shape, (n,))
                    # the two cosines may differ in the last bit; the layout may not
                    np.testing.assert_allclose(np.asarray(window), reference, rtol=0, atol=4e-16)
                    np.testing.assert_array_equal(np.asarray(window), np.asarray(window)[::-1])
                    np.testing.assert_array_equal(np.asarray(window) == 1.0, reference == 1.0)


@unittest.skipUnless(HAS_JAX, "jax is not installed")
class CommonGridTest(unittest.TestCase):
    """``build_common_grid``: each sample at its place on the grid, as on numpy."""

    def reference(self, waveform, times, channels, left_edges, length):
        """Sample ``j`` of row ``b`` belongs at ``rint((t - left_edge) / dt)`` when that is on the grid."""
        times, channels = np.atleast_2d(times), np.asarray(channels).reshape((-1,) + channels.shape[-2:])
        out = np.zeros(channels.shape[:-1] + (length,))
        for b in range(channels.shape[0]):
            index = np.rint((times[b] - float(left_edges[b])) / DT).astype(int)
            keep = (index >= 0) & (index < length) & (times[b] < T0 + N * DT - DT / 2)
            out[b][:, index[keep]] = channels[b][:, keep]
        return out

    def check(self, times, channels, **kwargs):
        cpu, jx = both(times, channels, **kwargs)
        edges_cpu, _ = cpu.build_common_grid(*cpu.out)
        edges, padded = jx.build_common_grid(*jx.out)
        self.assertTrue(is_jax(padded))
        np.testing.assert_array_equal(np.asarray(edges), edges_cpu)
        expected = self.reference(jx, times, channels, edges_cpu, padded.shape[-1])
        np.testing.assert_array_equal(np.asarray(padded), expected)

    def test_single_source(self):
        for name, (k0, n) in SPANS.items():
            for domain, kwargs in (("FD", FD_KWARGS), ("STFT", STFT_KWARGS)):
                with self.subTest(span=name, domain=domain):
                    self.check(*source(k0, n), **kwargs)

    def test_batch_with_different_starts(self):
        for domain, kwargs in (("FD", FD_KWARGS), ("STFT", STFT_KWARGS)):
            with self.subTest(domain=domain):
                self.check(*batch([0, -1, -70, 900, N - 300], 600), **kwargs)


@unittest.skipUnless(HAS_JAX, "jax is not installed")
class TransformTest(unittest.TestCase):
    """``__call__`` (grid + window + FFT or STFT, raw arrays) against the ``cpu`` backend."""

    def check(self, times, channels, **kwargs):
        cpu, jx = both(times, channels, **kwargs)
        reference = cpu()
        out = jx()
        self.assertEqual(len(out), len(reference))
        for got, want in zip(out, reference):
            self.assertTrue(is_jax(got))
            self.assertEqual(got.shape, want.shape)
        self.assertLess(rel(out[0], reference[0]), 1e-14)
        for got, want in zip(out[1:], reference[1:]):  # start frequencies (and start times for STFT)
            np.testing.assert_array_equal(np.asarray(got), want)

    def test_fd(self):
        for name, (k0, n) in SPANS.items():
            with self.subTest(span=name):
                self.check(*source(k0, n), **FD_KWARGS)

    def test_stft(self):
        for name, (k0, n) in SPANS.items():
            with self.subTest(span=name):
                self.check(*source(k0, n), **STFT_KWARGS)

    def test_batch_in_chunks(self):
        # five sources transformed two at a time
        for domain, kwargs in (("FD", FD_KWARGS), ("STFT", STFT_KWARGS)):
            with self.subTest(domain=domain):
                self.check(*batch([0, -1, -70, 900, N - 300], 600), fft_batch_size=2, **kwargs)


@unittest.skipUnless(HAS_JAX, "jax is not installed")
class TDSignalsTest(unittest.TestCase):
    """``get_td_signals`` on JAX: the same samples at the same place as on numpy."""

    def assertSameSignal(self, got, want, exact=True):
        self.assertIs(type(got), type(want))
        self.assertTrue(is_jax(got.arr))
        self.assertEqual(got.backend_name, "lisatools_jax")
        self.assertEqual(got.settings, want.settings)
        self.assertEqual(got.arr.shape, want.arr.shape)
        if exact:
            np.testing.assert_array_equal(np.asarray(got.arr), want.arr)
        else:
            self.assertLess(rel(got.arr, want.arr), 1e-14)

    def test_native_span(self):
        for name, (k0, n) in {**SPANS, "after the data": (N + 10, 40), "before the data": (-90, 40)}.items():
            with self.subTest(span=name):
                cpu, jx = both(*source(k0, n))
                self.assertSameSignal(jx.get_td_signals(), cpu.get_td_signals())

    def test_on_a_given_grid(self):
        grids = {
            "data grid": TDSettings(N, DT, t0=T0, force_backend="cpu"),
            "sub-span": TDSettings(64, DT, t0=T0 + 380 * DT, force_backend="cpu"),
            "no overlap": TDSettings(64, DT, t0=T0 + 2000 * DT, force_backend="cpu"),
        }
        for name, grid in grids.items():
            with self.subTest(grid=name):
                cpu, jx = both(*source(100, 300))
                self.assertSameSignal(jx.get_td_signals(td_settings=grid), cpu.get_td_signals(td_settings=grid))

    def test_batch(self):
        cpu, jx = both(*batch([10, 200], 30))
        out, reference = jx.get_td_signals(), cpu.get_td_signals()
        self.assertIsInstance(out, DomainBaseArray)
        for got, want in zip(out, reference):
            self.assertSameSignal(got, want)


@unittest.skipUnless(HAS_JAX, "jax is not installed")
class SignalsForResidualsTest(unittest.TestCase):
    """``get_signals_for_residuals`` on JAX: JAX-backed domain objects equal to the numpy ones."""

    def check(self, signal_class, source_args, output_domain=None, **kwargs):
        cpu, jx = both(*source_args, **kwargs)
        want = cpu.get_signals_for_residuals(output_domain=output_domain)
        got = jx.get_signals_for_residuals(output_domain=output_domain)
        self.assertIsInstance(got, signal_class)
        self.assertTrue(is_jax(got.arr))
        self.assertEqual(got.backend_name, "lisatools_jax")
        self.assertEqual(got.settings, want.settings)
        self.assertLess(rel(got.arr, want.arr), 1e-14)

    def test_fd(self):
        # this path takes sources inside the data span only, on any backend (pad_td_signal does not clip)
        for k0, n in ((300, 500), (0, N), (N - 200, 200)):
            with self.subTest(k0=k0):
                self.check(FDSignal, source(k0, n), **FD_KWARGS)

    def test_stft(self):
        for k0, n in ((300, 500), (64, 128), (N - 200, 200)):
            with self.subTest(k0=k0):
                self.check(STFTSignal, source(k0, n), **STFT_KWARGS)

    def test_td(self):
        self.check(TDSignal, source(300, 500), output_domain="TD", **FD_KWARGS)

    def test_no_sample_inside_the_data(self):
        for signal_class, kwargs in ((FDSignal, FD_KWARGS), (STFTSignal, STFT_KWARGS)):
            with self.subTest(signal_class=signal_class.__name__):
                empty = (np.empty(0), np.empty((3, 0)))
                cpu, jx = both(*empty, **kwargs)
                want = cpu.get_signals_for_residuals()
                got = jx.get_signals_for_residuals()
                self.assertTrue(is_jax(got.arr))
                self.assertEqual(got.settings, want.settings)
                self.assertEqual(np.count_nonzero(np.asarray(got.arr)), 0)

    def test_batch(self):
        cpu, jx = both(*batch([10, 200, 900], 300), **FD_KWARGS)
        got, want = jx.get_signals_for_residuals(), cpu.get_signals_for_residuals()
        self.assertIsInstance(got, DomainBaseArray)
        for g, w in zip(got, want):
            self.assertTrue(is_jax(g.arr))
            self.assertLess(rel(g.arr, w.arr), 1e-14)


@unittest.skipUnless(HAS_JAX, "jax is not installed")
class WithBackendTest(unittest.TestCase):
    """``DomainBase.with_backend`` to and from the JAX backend."""

    def setUp(self):
        self.values = np.random.default_rng(4).standard_normal((3, 256))

    def test_cpu_to_jax(self):
        signal = TDSignal(self.values.copy(), TDSettings(256, DT, t0=T0, force_backend="cpu"))
        moved = signal.with_backend("jax")
        self.assertIsInstance(moved, TDSignal)
        self.assertTrue(is_jax(moved.arr))
        self.assertEqual(moved.backend_name, "lisatools_jax")
        self.assertEqual(moved.settings, signal.settings)
        np.testing.assert_array_equal(np.asarray(moved.arr), self.values)

    def test_jax_to_cpu_is_a_writable_numpy_array(self):
        signal = TDSignal(jnp.asarray(self.values), TDSettings(256, DT, t0=T0, force_backend="jax"))
        moved = signal.with_backend("cpu")
        self.assertIsInstance(moved.arr, np.ndarray)
        self.assertTrue(moved.arr.flags.writeable)
        self.assertEqual(moved.backend_name, "lisatools_cpu")
        np.testing.assert_array_equal(moved.arr, self.values)

    def test_fd_signal_keeps_its_band(self):
        settings = FDSettings(129, 1 / (256 * DT), min_freq=1e-3, max_freq=5e-2, force_backend="jax")
        values = jnp.asarray(self.values[:, : settings.N_active] + 1j)
        moved = FDSignal(values, settings).with_backend("cpu")
        self.assertIsInstance(moved.arr, np.ndarray)
        self.assertEqual(moved.settings, settings)
        np.testing.assert_array_equal(moved.arr, np.asarray(values))

    def test_same_backend_returns_the_signal(self):
        signal = TDSignal(jnp.asarray(self.values), TDSettings(256, DT, t0=T0, force_backend="jax"))
        self.assertIs(signal.with_backend("jax"), signal)


@unittest.skipUnless(HAS_JAX, "jax is not installed")
class JaxBaseTest(unittest.TestCase):
    """``JaxBase._to_jax`` / ``_from_jax``: nothing leaves JAX when the owner is on the JAX backend."""

    def owner(self, xp):
        from lisatools.jax.jaxbase import JaxBase

        class Owner(JaxBase):
            pass

        owner = Owner()
        owner.xp = xp
        return owner

    def test_to_jax_keeps_a_jax_array(self):
        owner = self.owner(jnp)
        x = jnp.arange(4.0)
        self.assertIs(owner._to_jax(x), x)
        self.assertTrue(is_jax(owner._to_jax(np.arange(4.0))))
        self.assertTrue(is_jax(owner._to_jax(2.0)))

    def test_to_jax_passes_a_traced_value(self):
        owner = self.owner(jnp)
        self.assertEqual(float(jax.grad(lambda x: owner._to_jax(x) ** 2)(3.0)), 6.0)

    def test_from_jax_stays_in_jax_on_the_jax_backend(self):
        owner = self.owner(jnp)
        x = jnp.arange(4.0)
        self.assertIs(owner._from_jax(x), x)
        self.assertIs(owner._from_jax(x, do_synchronize=True), x)
        host = owner._from_jax(x, to_host=True)
        self.assertIsInstance(host, np.ndarray)
        np.testing.assert_array_equal(host, np.arange(4.0))

    def test_from_jax_leaves_jax_on_the_other_backends(self):
        out = self.owner(np)._from_jax(jnp.arange(4.0))
        self.assertFalse(is_jax(out))
        np.testing.assert_array_equal(np.asarray(out), np.arange(4.0))

    def test_cpu_modes_with_cupy_installed(self):
        from lisatools.jax import jaxbase

        owner = self.owner(np)
        cpu = jax.devices("cpu")[0]
        with mock.patch.object(jaxbase, "cp") as cupy, mock.patch.object(jaxbase, "cupy_available", True):
            cupy.from_dlpack.side_effect = BufferError("CuPy cannot import a CPU buffer")
            for expected in (np.array([[True, False]]), np.array([[[0.25, -1.5]]])):
                modes = jax.device_put(expected, cpu)
                out = owner._from_jax(modes, do_synchronize=True)
                self.assertIsInstance(out, np.ndarray)
                np.testing.assert_array_equal(out, expected, strict=True)
            cupy.from_dlpack.assert_not_called()

    def test_gpu_modes_follow_the_owner(self):
        from lisatools.jax import jaxbase

        if not jaxbase.cupy_available or jax.default_backend() != "gpu":
            self.skipTest("requires CuPy and a JAX GPU")
        cp = jaxbase.cp
        device = cp.cuda.runtime.getDevice()
        expected = np.arange(4.0)
        modes = jax.device_put(expected, jax.local_devices(backend="gpu")[device])
        cpu_owner = self.owner(np)
        for source in (jax.device_put(expected, jax.devices("cpu")[0]), modes):
            host = cpu_owner._from_jax(source)
            self.assertIsInstance(host, np.ndarray)
            np.testing.assert_array_equal(host, expected, strict=True)
        for owner in (self.owner(cp), jaxbase.JaxBase()):
            actual = owner._from_jax(modes)
            self.assertIsInstance(actual, cp.ndarray)
            self.assertEqual(actual.device.id, device)
            self.assertEqual(actual.data.ptr, modes.unsafe_buffer_pointer())
            np.testing.assert_array_equal(owner._from_jax(modes, to_host=True), expected, strict=True)


@unittest.skipUnless(HAS_JAX, "jax is not installed")
class OutputBackendTest(unittest.TestCase):
    """``output_backend``: computed in JAX, returned on another backend, once, at the end."""

    def pair(self, source_args, **kwargs):
        times, channels = source_args
        in_jax = StubWaveform(jnp.asarray(times), jnp.asarray(channels), backend="jax", **kwargs)
        handed = StubWaveform(
            jnp.asarray(times), jnp.asarray(channels), backend="jax", output_backend="cpu", **kwargs
        )
        return in_jax, handed

    def assertHandedOver(self, got, want):
        """``got`` is a writable numpy copy of the JAX result ``want``."""
        self.assertIsInstance(got, np.ndarray)
        self.assertTrue(got.flags.writeable)
        np.testing.assert_array_equal(got, np.asarray(want))

    def test_default_is_the_compute_backend(self):
        cpu, jx = both(*source(300, 500), **FD_KWARGS)
        self.assertIsNone(jx.wrapper_kwargs["output_backend"])
        self.assertTrue(jx.is_jax)
        self.assertFalse(cpu.is_jax)
        self.assertTrue(is_jax(jx()[0]))
        self.assertIsInstance(cpu()[0], np.ndarray)

    def test_call(self):
        for domain, kwargs in (("FD", FD_KWARGS), ("STFT", STFT_KWARGS)):
            with self.subTest(domain=domain):
                in_jax, handed = self.pair(batch([0, -1, 900], 600), **kwargs)
                self.assertEqual(handed.wrapper_kwargs["output_backend"], "cpu")
                want, got = in_jax(), handed()
                self.assertEqual(len(got), len(want))
                for g, w in zip(got, want):
                    self.assertHandedOver(g, w)

    def test_signals_for_residuals(self):
        for domain, kwargs in (("FD", FD_KWARGS), ("STFT", STFT_KWARGS)):
            with self.subTest(domain=domain):
                in_jax, handed = self.pair(source(300, 500), **kwargs)
                want, got = in_jax.get_signals_for_residuals(), handed.get_signals_for_residuals()
                self.assertIs(type(got), type(want))
                self.assertEqual(got.backend_name, "lisatools_cpu")
                self.assertEqual(got.settings, want.settings)
                self.assertHandedOver(got.arr, want.arr)

    def test_signals_for_residuals_of_a_batch(self):
        in_jax, handed = self.pair(batch([10, 200, 900], 300), **FD_KWARGS)
        want, got = in_jax.get_signals_for_residuals(), handed.get_signals_for_residuals()
        self.assertIsInstance(got, DomainBaseArray)
        for g, w in zip(got, want):
            self.assertEqual(g.backend_name, "lisatools_cpu")
            self.assertHandedOver(g.arr, w.arr)

    def test_td_signals(self):
        in_jax, handed = self.pair(source(300, 500))
        want, got = in_jax.get_td_signals(), handed.get_td_signals()
        self.assertIsInstance(got, TDSignal)
        self.assertEqual(got.backend_name, "lisatools_cpu")
        self.assertEqual(got.settings, want.settings)
        self.assertHandedOver(got.arr, want.arr)

    def test_td_signals_of_a_batch(self):
        in_jax, handed = self.pair(batch([10, 200], 30))
        want, got = in_jax.get_td_signals(), handed.get_td_signals()
        self.assertIsInstance(got, DomainBaseArray)
        for g, w in zip(got, want):
            self.assertEqual(g.backend_name, "lisatools_cpu")
            self.assertEqual(g.settings, w.settings)
            self.assertHandedOver(g.arr, w.arr)

    def test_compute_tdi_channels_stays_on_the_compute_backend(self):
        _, handed = self.pair(source(300, 500), **FD_KWARGS)
        times, channels = handed.compute_tdi_channels()
        self.assertTrue(is_jax(times) and is_jax(channels))

    def test_same_backend_named_explicitly(self):
        times, channels = source(300, 500)
        jx = StubWaveform(jnp.asarray(times), jnp.asarray(channels), backend="jax", output_backend="jax", **FD_KWARGS)
        self.assertTrue(is_jax(jx()[0]))
        cpu = StubWaveform(times, channels, backend="cpu", output_backend="cpu", **FD_KWARGS)
        self.assertIsInstance(cpu()[0], np.ndarray)

    def test_only_a_jax_computation_can_be_handed_over(self):
        times, channels = source(300, 500)
        with self.assertRaisesRegex(ValueError, "output_backend"):
            StubWaveform(times, channels, backend="cpu", output_backend="jax")

    def test_wdm_target_on_jax_is_refused(self):
        times, channels = source(300, 500)
        wdm = WDMSettings(64, 64, DT, force_backend="cpu")
        with self.assertRaisesRegex(NotImplementedError, "WDM"):
            StubWaveform(jnp.asarray(times), jnp.asarray(channels), backend="jax", output_domain_settings=wdm)
        StubWaveform(times, channels, backend="cpu", output_domain_settings=wdm)  # unchanged elsewhere


class RebuildFromKwargsTest(unittest.TestCase):
    """The add / remove move rebuilds a generator per device with ``type(gen)(**gen.kwargs)``: every
    constructor of the family must accept every key its ``wrapper_kwargs`` returns. No JAX needed."""

    def test_every_base_constructor_accepts_the_wrapper_kwargs(self):
        import inspect

        from lisatools.sources.waveformbase import TDPyResponseWaveformBase, TDTDIOnFlyWaveformBase

        keys = set(StubWaveform(*source(0, 8)).wrapper_kwargs)
        self.assertIn("output_backend", keys)
        for cls in (TDWaveformBase, TDPyResponseWaveformBase, TDTDIOnFlyWaveformBase):
            with self.subTest(cls=cls.__name__):
                self.assertEqual(keys - set(inspect.signature(cls.__init__).parameters), set())

    def test_on_the_fly_generator_is_rebuilt_from_its_kwargs(self):
        from lisatools.sources.waveformbase import TDTDIOnFlyWaveformBase

        class OnFlyStub(TDTDIOnFlyWaveformBase):
            def compute_tdi_channels(self, *args, **kwargs):
                raise NotImplementedError

        first = OnFlyStub(
            waveform_t0=T0, data_td_settings=TDSettings(N, DT, t0=T0, force_backend="cpu"), orbits="unused"
        )
        rebuilt = OnFlyStub(**first.wrapper_kwargs)
        self.assertEqual(set(rebuilt.wrapper_kwargs), set(first.wrapper_kwargs))
        self.assertIsNone(rebuilt.wrapper_kwargs["output_backend"])


# ---------------------------------------------------------------------------------------------------
# PhenomTHMTDIWaveform end to end: phentax + direct response + FFT / STFT, JAX against the cpu backend
# ---------------------------------------------------------------------------------------------------

try:
    import phentax  # noqa: F401

    HAS_PHENTAX = HAS_JAX
except (ImportError, ModuleNotFoundError):
    HAS_PHENTAX = False

MBH_DT = 10.0
MBH_N = 2**15  # 3.8 days
MBH_T0 = 30 * 86400.0
MBH_NPERSEG = 512
MBH_BAND = dict(freq_min=1e-4, freq_max=0.04)  # below the Nyquist frequency of 0.05 Hz

# m1, m2, s1z, s2z, distance, phi_ref, inclination, psi
SOURCE = (2e6, 1e6, 0.3, -0.2, 1e4, 0.4, 0.9, 0.7)
SKY = dict(ra=1.3, dec=-0.4, merger_time=2.5 * 86400.0)
# two sources of different lengths: the second, heavier, lasts less than the grid from 7e-5 Hz
BATCH = tuple(np.array(pair) for pair in zip(SOURCE, (2e7, 1e7, -0.1, 0.4, 2e4, 1.1, 0.5, 0.2)))
BATCH_SKY = dict(ra=np.array([1.3, 4.0]), dec=np.array([-0.4, 0.6]), merger_time=np.array([2.5, 3.0]) * 86400.0)

_CACHE = {}


def mbh_orbits():
    """CPU-backend orbits on a one-hour grid (the default 50 s grid costs 3 GB to build)."""
    if "orbits" not in _CACHE:
        from lisatools.detector import EqualArmlengthOrbits

        orbits = EqualArmlengthOrbits(force_backend="cpu", linear_interp_setup=False, dt=3600.0)
        orbits.pycppdetector_args  # build the grid once; copies of a configured orbit share it
        _CACHE["orbits"] = orbits
    return _CACHE["orbits"]


def mbh_generator(backend, domain="FD"):
    """One ``PhenomTHMTDIWaveform`` per (backend, target domain), built once for the module."""
    key = (backend, domain)
    if key not in _CACHE:
        from lisatools.sources.bbh.waveform import PhenomTHMTDIWaveform

        _CACHE[key] = PhenomTHMTDIWaveform(
            waveform_kwargs=dict(
                higher_modes=[21, 33, 44], include_negative_modes=True, t_low_fit=True,
                coarse_grain=False, atol=1e-12, rtol=1e-12,
            ),
            Tobs=MBH_N * MBH_DT,
            start_freq=7e-5,
            use_reference_time=True,
            waveform_t0=MBH_T0,
            data_td_settings=TDSettings(N=MBH_N, dt=MBH_DT, t0=MBH_T0, force_backend="cpu"),
            tdi_generation="2nd generation",
            tdi_channels="XYZ",
            sampling_frequency=1 / MBH_DT,
            orbits=mbh_orbits(),
            order=25,
            buffer_time=15000,
            stft_dt=MBH_NPERSEG * MBH_DT if domain == "STFT" else None,
            fft_batch_size=1,
            force_backend=backend,
            **MBH_BAND,
        )
    return _CACHE[key]


def handed_to_cpu(generator):
    """The same generator (same phentax model and response kernels) returning its results on ``cpu``."""
    import copy

    handed = copy.copy(generator)
    handed._set_output_backend("cpu")
    return handed


def tearDownModule():
    _CACHE.clear()


@unittest.skipUnless(HAS_PHENTAX, "jax and phentax are needed")
class PhenomWaveformJaxTest(unittest.TestCase):
    """Every entry point of ``PhenomTHMTDIWaveform`` on the JAX backend against the ``cpu`` backend."""

    def assertSameSamples(self, got, want, median=1e-13, worst=1e-9):
        """Sample-wise bounds of the direct response (round 1): the bulk at rounding level, a few
        samples off by one rounding of the delayed time."""
        got, want = np.asarray(got), np.asarray(want)
        self.assertEqual(got.shape, want.shape)
        diff = np.abs(got - want) / np.abs(want).max()
        self.assertLess(float(np.median(diff)), median)
        self.assertLess(float(diff.max()), worst)

    def assertSameTimes(self, got, want):
        self.assertEqual(got.shape, want.shape)
        np.testing.assert_allclose(np.asarray(got), np.asarray(want), rtol=0, atol=1e-7)

    def test_polarizations_stay_in_jax(self):
        cpu, jx = mbh_generator("cpu"), mbh_generator("jax")
        want, got = cpu.wave_gen(*SOURCE, **SKY), jx.wave_gen(*SOURCE, **SKY)
        for g, w in zip(got, want):
            self.assertTrue(is_jax(g))
            self.assertIsInstance(w, np.ndarray)
            np.testing.assert_array_equal(np.asarray(g), w)  # the same phentax output, same mask

    def test_batched_polarizations_stay_in_jax(self):
        cpu, jx = mbh_generator("cpu"), mbh_generator("jax")
        want, got = cpu.wave_gen_batch(*BATCH, **BATCH_SKY), jx.wave_gen_batch(*BATCH, **BATCH_SKY)
        self.assertEqual(len(got), 4)
        times, hplus, hcross, num_pad = got
        for g in got:
            self.assertTrue(is_jax(g))
        self.assertSameTimes(times, want[0])
        self.assertLess(rel(hplus, want[1]), 1e-14)
        self.assertLess(rel(hcross, want[2]), 1e-14)
        np.testing.assert_array_equal(np.asarray(num_pad), want[3])
        self.assertNotEqual(int(num_pad[0]), int(num_pad[1]))  # the two sources differ in length

    def test_nothing_leaves_jax_before_the_result(self):
        from unittest import mock

        from lisatools.jax import jaxbase

        jx = mbh_generator("jax")
        with mock.patch.object(jaxbase.cp, "from_dlpack", side_effect=AssertionError("DLPack hand-over")):
            signal_out, _ = jx(*SOURCE, **SKY)
        self.assertTrue(is_jax(signal_out))

    def test_tdi_channels(self):
        cpu, jx = mbh_generator("cpu"), mbh_generator("jax")
        for name, args, sky in (("single", SOURCE, SKY), ("batch", BATCH, BATCH_SKY)):
            with self.subTest(name):
                t_want, c_want = cpu.compute_tdi_channels(*args, **sky)
                t_got, c_got = jx.compute_tdi_channels(*args, **sky)
                self.assertTrue(is_jax(t_got) and is_jax(c_got))
                self.assertSameTimes(t_got, t_want)
                self.assertSameSamples(c_got, c_want)

    def test_td_signals(self):
        cpu, jx = mbh_generator("cpu"), mbh_generator("jax")
        want, got = cpu.get_td_signals(*SOURCE, **SKY), jx.get_td_signals(*SOURCE, **SKY)
        self.assertIsInstance(got, TDSignal)
        self.assertTrue(is_jax(got.arr))
        self.assertEqual(got.settings, want.settings)
        self.assertSameSamples(got.arr, want.arr)
        want, got = cpu.get_td_signals(*BATCH, **BATCH_SKY), jx.get_td_signals(*BATCH, **BATCH_SKY)
        self.assertIsInstance(got, DomainBaseArray)
        for g, w in zip(got, want):
            self.assertEqual(g.settings, w.settings)
            self.assertSameSamples(g.arr, w.arr)

    def test_call(self):
        for domain in ("FD", "STFT"):
            cpu, jx = mbh_generator("cpu", domain), mbh_generator("jax", domain)
            for name, args, sky in (("single", SOURCE, SKY), ("batch", BATCH, BATCH_SKY)):
                with self.subTest(domain=domain, source=name):
                    want, got = cpu(*args, **sky), jx(*args, **sky)
                    self.assertEqual(len(got), len(want))
                    for g in got:
                        self.assertTrue(is_jax(g))
                    self.assertEqual(got[0].shape, want[0].shape)
                    self.assertLess(rel(got[0], want[0]), 1e-10)
                    for g, w in zip(got[1:], want[1:]):
                        np.testing.assert_allclose(np.asarray(g), w, rtol=0, atol=1e-7)

    def test_signals_for_residuals(self):
        cases = (("FD", None, FDSignal), ("STFT", None, STFTSignal), ("FD", "TD", TDSignal))
        for domain, output_domain, signal_class in cases:
            cpu, jx = mbh_generator("cpu", domain), mbh_generator("jax", domain)
            with self.subTest(domain=domain, output_domain=output_domain):
                want = cpu.get_signals_for_residuals(*SOURCE, output_domain=output_domain, **SKY)
                got = jx.get_signals_for_residuals(*SOURCE, output_domain=output_domain, **SKY)
                self.assertIsInstance(got, signal_class)
                self.assertTrue(is_jax(got.arr))
                self.assertEqual(got.backend_name, "lisatools_jax")
                self.assertEqual(got.settings, want.settings)
                self.assertLess(rel(got.arr, want.arr), 1e-9)

    def test_inner_products(self):
        """White-noise ``<h|h>`` and ``<d|h>`` with d from the cpu backend and h from JAX."""
        for domain in ("FD", "STFT"):
            cpu, jx = mbh_generator("cpu", domain), mbh_generator("jax", domain)
            with self.subTest(domain=domain):
                d = np.asarray(cpu(*SOURCE, **SKY)[0])
                h = np.asarray(jx(*SOURCE, **SKY)[0])
                d_d = np.sum(np.abs(d) ** 2)
                self.assertLess(abs(np.sum(np.abs(h) ** 2) / d_d - 1.0), 1e-12)
                self.assertLess(abs(np.sum(np.conj(d) * h).real / d_d - 1.0), 1e-12)

    def test_result_handed_to_the_cpu_backend(self):
        for domain in ("FD", "STFT"):
            jx = mbh_generator("jax", domain)
            handed = handed_to_cpu(jx)
            with self.subTest(domain=domain, method="__call__"):
                for g, w in zip(handed(*BATCH, **BATCH_SKY), jx(*BATCH, **BATCH_SKY)):
                    self.assertIsInstance(g, np.ndarray)
                    self.assertTrue(g.flags.writeable)
                    np.testing.assert_array_equal(g, np.asarray(w))
            with self.subTest(domain=domain, method="get_signals_for_residuals"):
                got = handed.get_signals_for_residuals(*SOURCE, **SKY)
                want = jx.get_signals_for_residuals(*SOURCE, **SKY)
                self.assertIsInstance(got.arr, np.ndarray)
                self.assertEqual(got.backend_name, "lisatools_cpu")
                self.assertEqual(got.settings, want.settings)
                np.testing.assert_array_equal(got.arr, np.asarray(want.arr))
        jx = mbh_generator("jax")
        got = handed_to_cpu(jx).get_td_signals(*SOURCE, **SKY)
        self.assertIsInstance(got.arr, np.ndarray)
        self.assertEqual(got.backend_name, "lisatools_cpu")
        np.testing.assert_array_equal(got.arr, np.asarray(jx.get_td_signals(*SOURCE, **SKY).arr))
        # and the handed-over result is the cpu backend's, within the bounds of the response
        reference = mbh_generator("cpu").get_td_signals(*SOURCE, **SKY)
        self.assertSameSamples(got.arr, reference.arr)

    def test_output_backend_is_a_constructor_argument(self):
        from lisatools.sources.bbh.waveform import PhenomTHMTDIWaveform

        jx = mbh_generator("jax")
        self.assertIn("output_backend", jx.kwargs)
        self.assertIsNone(jx.kwargs["output_backend"])
        self.assertEqual(handed_to_cpu(jx).kwargs["output_backend"], "cpu")
        import inspect

        from lisatools.sources.waveformbase import TDPyResponseWaveformBase

        self.assertIn("output_backend", inspect.signature(TDPyResponseWaveformBase.__init__).parameters)
        self.assertTrue(issubclass(PhenomTHMTDIWaveform, TDPyResponseWaveformBase))


if __name__ == "__main__":
    unittest.main()

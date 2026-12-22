"""Sparse mode projection on local epochs and nonuniform detector clocks."""

import unittest
from unittest.mock import patch

import numpy as np

from lisatools.detector import ESAOrbits, copy_orbits
from lisatools.domains import DomainBaseArray, STFTSignal, TDSettings, TDSignal
from lisatools.response.tdiconfig import TDIConfig
from lisatools.response.tdionfly import TDTDIonTheFly, TDTDIOutput
from lisatools.sources.bbh.waveform import PhenomTHMTDIOnFlyWaveform
from lisatools.sources.waveformbase import TDTDIOnFlyWaveformBase


class DenseEvaluationTest(unittest.TestCase):
    def test_summed_response_and_disjoint_queries(self):
        x = 1.3e8 + np.arange(120) ** 1.2
        t = np.linspace(x[0] - 50, x[-1] + 50, 90001)
        rng = np.random.default_rng(42)
        amp, phase = rng.normal(size=(2, 3, 3, len(x)))
        carrier = rng.normal(size=(3, len(x)))
        out = TDTDIOutput(np.tile(x, (3, 1)), amp, phase, carrier, force_backend="cpu")
        expected = np.zeros((3, len(t)))
        live = (x[0] <= t) & (t <= x[-1])
        expected[:, live] = out.eval_tdi(t[live]).sum(axis=0)
        np.testing.assert_allclose(out._sum_on_grid(t), expected, atol=1e-12, rtol=1e-12)
        disjoint = np.vstack((t[:5] - 1e6, x[:5], t[-5:] + 1e6))
        got = out.eval_tdi(disjoint, error_out_of_bounds=False)
        np.testing.assert_array_equal(got[[0, 2]], 0.0)
        np.testing.assert_array_equal(got[1], out.eval_tdi(x[:5])[1])
        with self.assertRaises(ValueError):
            out.eval_tdi(disjoint)

    def _check_dense(self, backend):
        import lisatools

        xp = lisatools.get_backend(backend).xp
        rng = np.random.default_rng(42)
        nodes = 1.3e8 + np.arange(53) ** 1.2
        times = np.r_[nodes, nodes[:-1] + 0.1, nodes[0] - 1, nodes[-1] + 1]
        for modes, channels in [(1, 2), (8, 3)]:
            x = np.tile(nodes, (modes, 1))
            amp, phase = rng.normal(size=(2, modes, channels, len(nodes)))
            ref = rng.normal(size=x.shape)
            cpu = TDTDIOutput(x, amp, phase, ref, force_backend="cpu")
            target = TDTDIOutput(
                *map(xp.asarray, (x, amp, phase, ref)), fill_splines=False, force_backend=backend
            )
            expected = cpu.eval_tdi(times, error_out_of_bounds=False).sum(axis=0)
            got = target._sum_on_grid(xp.asarray(times)[::-1])
            actual = got if xp is np else got.get()
            np.testing.assert_allclose(actual, expected[:, ::-1], atol=2e-12, rtol=2e-12)
            self.assertEqual(target._sum_on_grid(xp.empty(0)).shape, (channels, 0))

    def test_native_dense(self):
        self._check_dense("cpu")

    def test_cuda_dense(self):
        import lisatools

        for version in (13, 12, 11):
            backend = f"cuda{version}x"
            if lisatools.has_backend(backend):
                self._check_dense(backend)
                return
        self.skipTest("CUDA backend unavailable")


class LocalProjectionTest(unittest.TestCase):
    def _project(self, backend, count):
        orbit = ESAOrbits(
            t_arr=np.arange(0.0, 10001.0, 1000.0), linear_interp_setup=False, force_backend=backend
        )
        xp = orbit.xp
        original = list(orbit.pycppdetector_args)
        # Keep the two orbit tables on distinct absolute clocks.
        original[3] -= 200.0
        orbit.pycppdetector_args = original
        knots = xp.arange(0.0, 8193.0, 64.0)
        times = xp.linspace(4200.0, 4600.0, count)
        config = TDIConfig("2nd generation", force_backend=backend)

        def evaluate(epoch):
            shifted = copy_orbits(orbit)
            args = list(original)
            args[0] += epoch
            args[3] += epoch
            shifted.pycppdetector_args = args
            wave = TDTDIonTheFly(
                times,
                xp.ones_like(knots),
                0.03 * knots,
                t_input=knots,
                sampling_frequency=1.0,
                num_sub=1,
                orbits=shifted,
                tdi_config=config,
                force_backend=backend,
                _orbit_epoch=epoch,
            )
            result = wave(0.2, 0.3, 0.4, 0.5)
            self.assertEqual(shifted.pycppdetector_args[0], args[0])
            self.assertEqual(shifted.pycppdetector_args[3], args[3])
            xyz = xp.vstack([result.X, result.Y, result.Z])
            return xyz if backend == "cpu" else xyz.get()

        result = evaluate(132796800.0)
        self.assertTrue(np.isfinite(result).all())
        self.assertGreater(np.linalg.norm(result[:, :10]), 0.0)
        np.testing.assert_allclose(result, evaluate(0.0), rtol=0, atol=1e-13)
        return result

    def test_large_grid(self):
        self._project("cpu", 12001)

    def test_cuda_scratch_sizes(self):
        import lisatools

        backend = next(
            (f"cuda{v}x" for v in (13, 12, 11) if lisatools.has_backend(f"cuda{v}x")), None
        )
        if backend is None:
            self.skipTest("CUDA backend unavailable")
        # Small, close to the default shared limit, and larger than device shared memory.
        for n in (257, 2339, 12001):
            with self.subTest(n=n):
                np.testing.assert_allclose(
                    self._project(backend, n), self._project("cpu", n), rtol=1e-9, atol=2e-12
                )


class SyntheticMBH(PhenomTHMTDIOnFlyWaveform):
    """Use the production response with synthetic modes, independent of Phentax."""

    def __init__(self, backend="cpu"):
        td = TDSettings(7000, 2.5, t0=0.25, force_backend=backend)
        orbit = ESAOrbits(
            t_arr=np.arange(0.0, 30001.0, 500.0), linear_interp_setup=False, force_backend=backend
        )
        TDTDIOnFlyWaveformBase.__init__(
            self,
            waveform_t0=0.0,
            data_td_settings=td,
            orbits=orbit,
            zero_inclination=True,
            stft_dt=500.0,
            force_backend=backend,
        )
        self.order = 30
        self.run_async = False
        self.buffer_time = None
        self.merger_response = "onfly"

    def get_amp_phase(self, m1, m2, *args, **kwargs):
        times = self.xp.arange(-6000.0, 3000.0, 13.0)[None, :]
        phase = times[:, None, :] * self.xp.array([0.004, 0.007])[None, :, None]
        return times, self.xp.ones_like(phase), phase


class MergerGridTest(unittest.TestCase):
    def _check_ragged(self, backend):
        wave = SyntheticMBH(backend)
        xp = wave.xp
        params = xp.asarray([
            [1e5, 2e5, 0.3, 1.2, 0.5, -0.2, 8000.0],
            [4e6, 3e6, 0.5, 0.1, 1.2, 0.7, 12250.0],
        ])
        with patch.object(TDTDIonTheFly, "project_batch", wraps=TDTDIonTheFly.project_batch) as run:
            times, xyz = wave.compute_tdi_channels(*params.T)
            run.assert_called_once()
            requests = run.call_args.args[0]
            self.assertEqual(len(requests), 2)
            self.assertNotEqual(requests[0][0].N, requests[1][0].N)
        for i in range(2):
            t, expected = wave.compute_tdi_channels(*params[i])
            xp.testing.assert_array_equal(times[i, : t.size], t[0])
            xp.testing.assert_allclose(xyz[i, :, : t.size], expected[0], atol=2e-12, rtol=2e-12)
            self.assertFalse(bool(xp.any(xyz[i, :, t.size:])))

    def test_phentax_padding_excluded_before_fitting(self):
        # The shorter source has intentionally unusable leading knots.
        wave = object.__new__(PhenomTHMTDIOnFlyWaveform)
        times = np.arange(16.0).reshape(2, 8)
        times[0, :3] = np.nan
        amp = times[:, None, :] + 1
        phase = -amp
        inputs = (times, amp, phase, np.array([3, 0]))
        with patch.object(PhenomTHMTDIOnFlyWaveform, "get_amp_phase", return_value=inputs) as gen:
            rows = list(wave._mode_rows([np.array([1.0, 2.0])], {}))
            gen.assert_called_once()
            self.assertTrue(gen.call_args.kwargs["_return_padding"])
        for i, first in enumerate((3, 0)):
            for out, source in zip(rows[i], inputs[:3]):
                np.testing.assert_array_equal(out, source[i : i + 1, ..., first:])

    def test_ragged_batch(self):
        self._check_ragged("cpu")

    def test_ragged_cuda(self):
        import lisatools

        for version in (13, 12, 11):
            backend = f"cuda{version}x"
            if lisatools.has_backend(backend):
                self._check_ragged(backend)
                return
        self.skipTest("CUDA backend unavailable")

    def test_scalar_residual_and_explicit_batch_of_one(self):
        wave = SyntheticMBH()
        p = np.array([1e5, 2e5, 0.3, 1.2, 0.5, -0.2, 8000.0])
        for method, cls in (
            (wave.get_signals_for_residuals, STFTSignal),
            (wave.get_td_signals, TDSignal),
        ):
            with self.subTest(method=method.__name__):
                single = method(*p)
                self.assertIsInstance(single, cls)
                batch = method(*p[:, None])
                self.assertIsInstance(batch, DomainBaseArray)
                self.assertEqual(len(batch), 1)
                np.testing.assert_array_equal(single.arr, batch[0].arr)
                residual = batch[0].add_signal(single, sign=-1, copy=True)
                np.testing.assert_array_equal(residual.arr, 0.0)
                residual.add_signal(single)
                np.testing.assert_array_equal(residual.arr, single.arr)
        # Broadcast scalar masses with a vector sky or frequency override.
        sky = dict(inclination=p[2], psi=p[3], ra=p[4], dec=p[5], merger_time=p[6])
        self.assertIsInstance(wave.get_signals_for_residuals(*p[:2], **sky), STFTSignal)
        explicit = wave.get_signals_for_residuals(*p[:2], **sky, start_freq=np.array([5e-5]))
        self.assertIsInstance(explicit, DomainBaseArray)
        sky["ra"] = np.array([0.5, 0.4])
        self.assertEqual(len(wave.get_signals_for_residuals(*p[:2], **sky)), 2)

    def test_detector_sampling_and_batch_support(self):
        wave = SyntheticMBH()
        params = [np.array([v]) for v in (1e5, 2e5, 0.3, 1.2, 0.5, -0.2, 8000.0)]
        t, _, _ = wave.get_amp_phase(*params)
        delay = np.array([412.6])
        nodes, _ = wave._response_grid(t + 8000.0, delay, params)
        self.assertTrue(np.all(np.diff(nodes) > 0))
        expected = np.arange(7500.25, 9300.0, 2.5)
        self.assertTrue(np.isin(expected, nodes[0]).all())
        self.assertEqual(nodes[0, 0], t[0, 0] + 8000.0 + delay[0])
        with patch.object(wave, "_sample_support", return_value=(6000.25, 9000.25)):
            times, xyz = wave.compute_tdi_channels(*params)
            outside = (times[0] < 6000.25) | (times[0] > 9000.25)
            np.testing.assert_array_equal(xyz[0, :, outside], 0.0)
            self.assertGreater(np.linalg.norm(xyz[0, :, ~outside]), 0.0)
            params[-1] = np.array([8000.0, 12000.0])
            batch_t, batch_xyz = wave.compute_tdi_channels(*params)
            np.testing.assert_array_equal(batch_t[0, : times.size], times[0])
            np.testing.assert_allclose(batch_xyz[0, :, : times.size], xyz[0], rtol=0, atol=1e-13)

    def _check_merger_reuse(self, backend):
        from lisatools.sources.bbh.merger_response import _receiver

        wave = SyntheticMBH(backend)
        xp = wave.xp
        wave.buffer_time = 3000.0
        wave.merger_response = "production"
        params = xp.asarray([
            [1e5, 2e5, 0.3, 1.2, 0.5, -0.2, 8000.125],
            [2e5, 3e5, 0.1, 0.7, 0.3, 0.4, 12000.75],
        ])

        def support(values, options):
            merger = values[-1]
            return merger - 3000, merger + values[0] / 100, merger - 6000

        receiver = _receiver(wave)
        with patch.object(wave, "_sample_support", side_effect=support):
            with patch.object(receiver, "_apply_response", wraps=receiver._apply_response) as apply:
                times, xyz = wave.compute_tdi_channels(*params.T)
                apply.assert_called_once()
                self.assertEqual(apply.call_args.args[0].shape[0], 2)
            for i in (1, 0):
                t, ref = wave.compute_tdi_channels(*params[i])
                xp.testing.assert_array_equal(times[i, : t.size], t[0])
                xp.testing.assert_allclose(xyz[i, :, : t.size], ref[0], atol=2e-12, rtol=2e-12)
                self.assertIs(_receiver(wave), receiver)
        self.assertIsNone(receiver._common_grid_hint)
        wave.order = 20
        reordered = _receiver(wave)
        self.assertIsNot(reordered, receiver)
        self.assertEqual(reordered.response.order, 20)
        wave.run_async = True
        receiver = _receiver(wave)
        self.assertIsNot(receiver, reordered)
        self.assertTrue(receiver.run_async)
        response = receiver.response
        with (
            patch.object(wave, "_sample_support", side_effect=support),
            patch.object(response, "get_projections", wraps=response.get_projections) as project,
            patch.object(response, "get_tdi_delays", wraps=response.get_tdi_delays) as delays,
        ):
            signal = wave.get_signals_for_residuals(*params[0])
            self.assertIsInstance(signal, STFTSignal)
            for call in (project, delays):
                call.assert_called_once()
                self.assertIs(call.call_args.kwargs["run_async"], True)
        wave.buffer_time += wave.dt
        changed = _receiver(wave)
        self.assertIsNot(changed, receiver)
        wave.orbits.pycppdetector_args = list(wave.orbits.pycppdetector_args)
        self.assertIsNot(_receiver(wave), changed)

    def test_merger_group_padding(self):
        from lisatools.sources.bbh.merger_response import _Crop, _groups

        wave = SyntheticMBH()
        wave.buffer_time = 3000.0

        def crop(index, size, origin):
            return _Crop(index, 0, 100, 1.0, 0.0, origin, origin, 0, size)

        # The third crop fits individually. Padding it to the longest crop
        # would exceed the 30,000 s orbit coverage.
        crops = [crop(0, 3000, 8000), crop(1, 2000, 9000), crop(2, 1800, 21000), crop(3, 500, 5000)]
        groups = [[c.index for c in group] for group in _groups(wave, crops)]
        self.assertEqual(groups, [[0, 1], [2], [3]])

    def test_merger_reuse(self):
        self._check_merger_reuse("cpu")

    def test_merger_reuse_cuda(self):
        import lisatools

        for version in (13, 12, 11):
            backend = f"cuda{version}x"
            if lisatools.has_backend(backend):
                self._check_merger_reuse(backend)
                return
        self.skipTest("CUDA backend unavailable")

    def test_bounded_merger_matches_incident_polarizations(self):
        from lisatools.sources.waveformbase import TDPyResponseWaveformBase
        from lisatools.utils.constants import MTSUN_SI

        wave = SyntheticMBH()
        wave.merger_response = "production"
        wave.buffer_time = 3000.0
        params = [np.array([v]) for v in (1e5, 2e5, 0.3, 1.2, 0.5, -0.2, 8000.0)]
        ra, dec, merger = params[-3:]
        incident = np.arange(-6000.0, 3000.0, wave.dt)
        # Uniform analytic polarizations, independent of the sparse projection.
        strain = np.exp(2j * params[-4]) * (np.exp(-0.004j * incident) + np.exp(-0.007j * incident))
        opts = wave.wrapper_kwargs
        opts.pop("zero_inclination")
        receiver = TDPyResponseWaveformBase(**opts, order=30, buffer_time=wave.buffer_time)
        grid, ref = receiver._apply_response(incident, strain.real, strain.imag, ra, dec, merger)
        support = (grid[0, 0] + wave.buffer_time, grid[0, -1], incident[0] + merger[0])
        with patch.object(wave, "_sample_support", return_value=support):
            t, xyz = wave.compute_tdi_channels(*params)
            wave.merger_response = "onfly"
            _, sparse = wave.compute_tdi_channels(*params)
        peak = merger + wave.detector_frame_delay(ra, dec, merger)
        mass = (params[0] + params[1]) * MTSUN_SI
        core = np.abs(t[0] - peak) < 256 * mass
        self.assertTrue(core.any())
        indices = np.rint((t[0, core] - grid[0, 0]) / wave.dt).astype(int)
        np.testing.assert_allclose(xyz[0][:, core], ref[0][:, indices], atol=2e-12, rtol=0)
        outside = np.abs(t[0] - peak) > 512 * mass
        np.testing.assert_array_equal(xyz[0][:, outside], sparse[0][:, outside])

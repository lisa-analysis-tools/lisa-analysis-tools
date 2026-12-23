"""TDI on the fly: the on-the-fly wrapper's input conditioning.

Sampling rate follows the data, the evaluation grid is the whole input, the pad has zero
amplitude and linear phase, the phentax adapter runs at zero inclination, the onset
ramp / batch-padding phase are well conditioned, and the support clock is compiled once.
"""

import unittest
from contextlib import contextmanager

import numpy as np

from lisatools.detector import EqualArmlengthOrbits
from lisatools.domains import TDSettings
from lisatools.sources.bbh.waveform import (
    PhenomTHMTDIOnFlyWaveform,
    PhenomTHMWaveformBase,
    phentax_available,
)
from lisatools.sources.waveformbase import TDTDIOnFlyWaveformBase

T0 = 97729089.327664


class _Stub(TDTDIOnFlyWaveformBase):
    def get_amp_phase(self, *args, **kwargs):
        raise NotImplementedError

    def process_amp_phase(self, amp, phase):
        return amp, phase


def _stub(dt=5.0, **kwargs):
    td = TDSettings(1000, dt, t0=T0, force_backend="cpu")
    return _Stub(
        waveform_t0=T0,
        data_td_settings=td,
        orbits=EqualArmlengthOrbits(force_backend="cpu"),
        force_backend="cpu",
        **kwargs,
    )


class OnTheFlyWrapperTest(unittest.TestCase):
    def test_sampling_frequency_follows_the_data(self):
        self.assertEqual(_stub(dt=5.0).sampling_frequency, 0.2)
        self.assertEqual(_stub(dt=5.0, sampling_frequency=0.2).sampling_frequency, 0.2)
        with self.assertRaises(ValueError):
            _stub(dt=5.0, sampling_frequency=0.4)

    def test_evaluation_grid_is_the_whole_input(self):
        wave = _stub()
        t = T0 + np.cumsum(np.r_[0.0, np.full(50, 250.0), np.full(400, 2.0)])[None]
        np.testing.assert_array_equal(wave.get_evaluation_times(t), t)

    def test_pad_covers_the_buffer_with_zero_amplitude_and_linear_phase(self):
        wave = _stub()
        # coarse start (250 s: int(600/250) * 250 = 500 s < the ~585 s maximum delay), fine end
        t = T0 + np.cumsum(np.r_[0.0, np.full(50, 250.0), np.full(400, 2.0)])[None]
        phase = 0.01 * (t - T0) + 1.0
        amp = np.ones_like(t)
        pt, pa, pp = wave.pad(t, amp, phase)
        self.assertGreaterEqual(t[0, 0] - pt[0, 0], wave.tdi_buffer_time)
        self.assertGreaterEqual(pt[0, -1] - t[0, -1], wave.tdi_buffer_time)
        inside = (pt >= t[0, 0]) & (pt <= t[0, -1])
        np.testing.assert_array_equal(pa[~inside], 0.0)
        np.testing.assert_allclose(pp, 0.01 * (pt - T0) + 1.0, rtol=1e-12)

    def test_phentax_adapter_needs_zero_inclination(self):
        td = TDSettings(1000, 5.0, t0=T0, force_backend="cpu")
        with self.assertRaises(ValueError):
            PhenomTHMTDIOnFlyWaveform(
                waveform_kwargs={},
                Tobs=1e6,
                waveform_t0=T0,
                data_td_settings=td,
                zero_inclination=False,
                force_backend="cpu",
            )


class OnsetConditioningTest(unittest.TestCase):
    def test_time_ramp_equals_sample_ramp_on_a_uniform_grid(self):
        dt, n = 5.0, 3000
        num_pad = np.array([0, 700])
        t = T0 + dt * np.arange(n)[None].repeat(2, 0)
        np.testing.assert_array_equal(
            PhenomTHMWaveformBase._leading_onset_ramp_in_time(t, num_pad, 600 * dt, np),
            PhenomTHMWaveformBase._leading_onset_ramp(n, num_pad, 600, np),
        )

    def test_phase_continued_into_batch_padding(self):
        num_pad = np.array([0, 4])
        t = T0 + np.cumsum(np.r_[0.0, np.full(9, 5.0)])[None].repeat(2, 0)
        expected = (0.3 * (t - T0))[:, None, :].repeat(3, 1)  # (Nbatch, num_modes, num_points)
        phase = expected.copy()
        phase[1, :, :4] = np.pi  # phentax's masked values in the second source's padding
        out = PhenomTHMTDIOnFlyWaveform._extend_phase_into_padding(t, phase, num_pad, np)
        np.testing.assert_allclose(out, expected, rtol=0, atol=1e-12)


def _sign_changes(a):
    s = np.sign(a[a != 0])
    return int(np.count_nonzero(np.diff(s)))


class ModeZeroTest(unittest.TestCase):
    """A zero of a mode amplitude reaches the response as a sign change, not as a step of pi."""

    t = 5.0 * np.arange(200)
    phi22 = 0.3 * t
    s = np.tanh((t - 502.5) / 20.0)  # signed amplitude through zero between samples 100 and 101

    def _modes(self, m):
        step = np.pi * (self.s < 0)
        amp = [np.ones_like(self.t)] + [np.abs(self.s)] * (len(m) - 1)
        phase = [self.phi22] + [mi / 2 * self.phi22 + 0.1 + step for mi in m[1:]]
        return np.array(amp)[None], np.array(phase)[None]

    def _check_one_sign_change(self, m):
        amp, phase = self._modes(m)
        a, p = PhenomTHMTDIOnFlyWaveform._sign_through_amplitude_zeros(amp, phase, np.array(m), np)
        np.testing.assert_array_equal(a[0, 0], amp[0, 0])
        np.testing.assert_array_equal(p[0, 0], phase[0, 0])
        for k in range(1, len(m)):
            self.assertEqual(_sign_changes(a[0, k]), 1)
        np.testing.assert_allclose(a * np.exp(1j * p), amp * np.exp(1j * phase), rtol=0, atol=1e-12)

    def test_zero_of_one_mode_becomes_a_sign_change(self):
        self._check_one_sign_change([2.0, 1.0, -1.0])

    def test_without_negative_modes(self):
        self._check_one_sign_change([2.0, 1.0])

    def test_no_zero_is_bit_identical(self):
        m = np.array([2.0, 1.0, 3.0, -1.0])
        amp = (1.0 + 0.3 * np.cos(0.01 * self.t))[None, None].repeat(4, 1)
        phase = m[None, :, None] / 2 * self.phi22 + 0.2 * np.sin(0.01 * self.t)
        a, p = PhenomTHMTDIOnFlyWaveform._sign_through_amplitude_zeros(amp, phase, m, np)
        np.testing.assert_array_equal(a, amp)
        np.testing.assert_array_equal(p, phase)

    def test_batch_padding_stays_zero(self):
        m = np.array([2.0, 1.0])
        phase = (m[None, :, None] / 2 * self.phi22 + 0.1).repeat(
            2, 0
        )  # linear, also in the padding
        amp = np.ones_like(phase)
        amp[1, :, :4] = 0.0  # the second source's batch padding
        a, p = PhenomTHMTDIOnFlyWaveform._sign_through_amplitude_zeros(amp, phase, m, np)
        np.testing.assert_array_equal(a[1, :, :4], 0.0)
        self.assertTrue(np.all(a >= 0.0))

    @unittest.skipUnless(phentax_available, "phentax not available")
    def test_phentax_light_and_heavy(self):
        day = 86400.0
        td = TDSettings(518400, 5.0, t0=T0, force_backend="cpu")
        wave = PhenomTHMTDIOnFlyWaveform(
            waveform_kwargs=dict(
                higher_modes=[21, 33, 44],
                include_negative_modes=True,
                t_low_fit=True,
                coarse_grain=True,
            ),
            Tobs=30 * day,
            waveform_t0=T0,
            data_td_settings=td,
            tdi_generation="2nd generation",
            tdi_channels="XYZ",
            sampling_frequency=0.2,
            orbits=EqualArmlengthOrbits(force_backend="cpu"),
            start_freq=1e-3,
            use_reference_time=True,
            force_backend="cpu",
        )
        self.assertEqual(wave.merger_response, "production")
        self.assertEqual(wave.kwargs["order"], 30)
        self.assertFalse(wave.kwargs["run_async"])
        options = dict(wave.kwargs, order=20, run_async=True)
        replica = type(wave)(**options)
        self.assertEqual(replica.kwargs["order"], 20)
        self.assertTrue(replica.kwargs["run_async"])
        for bad in (dict(order=0), dict(order=41), dict(order=2.5), dict(run_async="false")):
            with self.assertRaises(ValueError):
                type(wave)(**{**options, **bad})
        from lisatools.sources.bbh.merger_response import minimum_receiver_buffer

        minimum = minimum_receiver_buffer(wave.orbits, wave.dt, 20)
        type(wave)(**{**options, "buffer_time": minimum * wave.dt})
        with self.assertRaisesRegex(ValueError, "buffer_time"):
            type(wave)(**{**options, "buffer_time": minimum * wave.dt, "order": 30})
        self.assertEqual(wave.kwargs["buffer_time"], 10000.0)
        self.assertEqual(
            wave.kwargs["waveform_kwargs"]["coarse_graining_scale_factor"],
            wave.waveform.coarse_graining_scale_factor,
        )
        np.testing.assert_array_equal(np.asarray(wave.mode_m), [2, 1, 3, 4, -2, -1, -3, -4])
        p = lambda *x: [np.atleast_1d(float(v)) for v in x]
        light = p(4e5, 3e5, 0.3, -0.2, 3e4, 0.7, np.pi / 2, 1.1, 4.0, 0.9, 20 * day)
        t, amp, _ = wave.get_amp_phase(*light)
        t, amp = np.asarray(t)[0], np.asarray(amp)[0]
        for k in range(amp.shape[0]):
            if k in (1, 5):  # (2, 1) and (2, -1)
                self.assertEqual(_sign_changes(amp[k]), 1)
                nz = amp[k] != 0
                flip = np.flatnonzero(np.diff(np.sign(amp[k][nz])))[0]
                self.assertLess(abs(t[nz][flip]), 100.0)
            else:
                self.assertTrue(np.all(amp[k] >= 0.0), k)
        heavy = p(1e6, 5e5, 0.3, -0.2, 3e4, 0.7, 1.0, 0.4, 1.3, -0.35, 20 * day)
        _, amp, _ = wave.get_amp_phase(*heavy, start_freq=2e-4)
        self.assertTrue(np.all(np.asarray(amp) >= 0.0))


@contextmanager
def _compilations():
    """Names of the functions JAX compiles inside the block."""
    from jax import monitoring

    names = []

    def record(event, duration, fun_name=None, **kwargs):
        if event == "/jax/core/compile/backend_compile_duration":
            names.append(fun_name)

    monitoring.register_event_duration_secs_listener(record)
    try:
        yield names
    finally:
        monitoring.unregister_event_duration_listener(record)


def _phentax_backend():
    """The CUDA backend when there is one (JAX then computes on the card as well), else the CPU."""
    import lisatools

    for version in (13, 12, 11):
        if lisatools.has_backend(f"cuda{version}x"):
            return f"cuda{version}x"
    return "cpu"


@unittest.skipUnless(phentax_available, "phentax not available")
class SupportClockTest(unittest.TestCase):
    """Phentax compiles its methods per waveform object: the uniform clock of the support is one object."""

    @classmethod
    def setUpClass(cls):
        day, backend = 86400.0, _phentax_backend()
        wave = PhenomTHMTDIOnFlyWaveform(
            waveform_kwargs=dict(coarse_grain=True),
            Tobs=30 * day,
            waveform_t0=T0,
            data_td_settings=TDSettings(518400, 5.0, t0=T0, force_backend=backend),
            tdi_generation="2nd generation",
            tdi_channels="XYZ",
            sampling_frequency=0.2,
            orbits=EqualArmlengthOrbits(force_backend=backend),
            start_freq=1e-3,
            use_reference_time=True,
            force_backend=backend,
        )
        p = lambda *x: [wave.xp.atleast_1d(wave.xp.asarray(float(v))) for v in x]
        host = lambda a: a.get() if hasattr(a, "get") else np.asarray(a)
        first = p(4e5, 3e5, 0.3, -0.2, 3e4, 0.7, 1.0, 1.1, 4.0, 0.9, 20 * day)
        sources = (
            first,
            p(5e5, 2e5, 0.1, 0.4, 5e4, 2.0, 0.4, 0.2, 1.3, -0.35, 21 * day),
            p(3e5, 2.5e5, -0.5, 0.0, 1e4, 0.1, 2.0, 2.9, 5.5, 0.2, 19 * day),
            first,
        )
        cls.compiled, cls.supports = [], []
        for source in sources:
            with _compilations() as names:
                support = wave._sample_support(source, {})
            cls.compiled.append(names)
            cls.supports.append([host(v) for v in support])

    def test_only_the_first_call_compiles(self):
        self.assertTrue(self.compiled[0])  # the counter sees the compilations of a new waveform
        self.assertEqual(self.compiled[1:], [[], [], []])

    def test_a_repeated_source_gets_the_same_support(self):
        for first, again in zip(self.supports[0], self.supports[3]):
            np.testing.assert_array_equal(first, again)


if __name__ == "__main__":
    unittest.main()

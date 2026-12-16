"""TDI on the fly: the on-the-fly wrapper's input conditioning.

Sampling rate follows the data, the evaluation grid is the whole input, the pad has zero
amplitude and linear phase and is each row's own, a row of a batch gives its single result, the
phentax adapter runs at zero inclination, and the onset ramp is well conditioned.
"""

import sys as _sys

_sys.modules["scienceplots"] = None

import unittest
from unittest import mock

import numpy as np

from lisatools.detector import EqualArmlengthOrbits
from lisatools.domains import TDSettings
from lisatools.sources.bbh.merger_response import minimum_receiver_buffer
from lisatools.sources.bbh.waveform import (
    PhenomTHMTDIOnFlyWaveform,
    PhenomTHMWaveformBase,
    _check_uniform_step,
    phentax_available,
)
from lisatools.response.directresponse import C_inv
from lisatools.response.tdionfly import TDIonTheFly, TDIOutput, TDTDIonTheFly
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


def _phentax_settings(dt=5.0, **changes):
    """The phentax adapter on its default merger settings, for checks raised before phentax runs."""
    td = TDSettings(1000, dt, t0=T0, force_backend="cpu")
    return PhenomTHMTDIOnFlyWaveform(
        waveform_kwargs={},
        Tobs=1e6,
        waveform_t0=T0,
        data_td_settings=td,
        orbits=EqualArmlengthOrbits(force_backend="cpu"),
        force_backend="cpu",
        **changes,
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

    def test_node_grid_is_checked(self):
        t = T0 + np.cumsum(np.r_[0.0, np.full(50, 250.0)])[None].repeat(2, 0)
        modes = (np.ones_like(t), 1e-3 * (t - T0))
        good = _stub(node_grid=lambda times, f, a: times[::10])
        np.testing.assert_array_equal(good.get_evaluation_times(t, *modes), t[:, ::10])
        for bad in (
            lambda times, f, a: times[:3],
            lambda times, f, a: times[::-10],
            lambda times, f, a: np.r_[times[0] - 1.0, times[1:]],
        ):
            with self.assertRaisesRegex(ValueError, "node_grid"):
                _stub(node_grid=bad).get_evaluation_times(t, *modes)
        short = _stub(node_grid=lambda times, f, a: times[:-1])  # stops before the last sample
        with self.assertRaisesRegex(ValueError, "times\\[-1\\]"):
            short.get_evaluation_times(t, *modes)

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

    def test_each_row_is_padded_with_its_own_steps(self):
        wave = _stub()
        steps = np.r_[np.full(50, 250.0), np.full(400, 2.0)]
        t = T0 + np.cumsum(np.r_[0.0, steps])
        t2 = T0 + np.cumsum(np.r_[0.0, 260.0, steps[1:]])  # 3 pad points of 260 s, not 250 s
        pair = wave.pad(np.stack([t, t2]), np.ones((2, t.size)), np.zeros((2, t.size)))
        for row, times in enumerate((t, t2)):
            alone = wave.pad(times[None], np.ones((1, t.size)), np.zeros((1, t.size)))
            for a, b in zip(pair, alone):
                np.testing.assert_array_equal(a[row], b[0])
        t3 = T0 + np.cumsum(np.r_[0.0, 100.0, steps[1:]])  # needs 6 pad points
        with self.assertRaisesRegex(ValueError, "pad them separately"):
            wave.pad(np.stack([t, t3]), np.ones((2, t.size)), np.zeros((2, t.size)))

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

    def test_default_needs_the_production_buffer(self):
        for changes in ({}, dict(buffer_time=0)):
            with self.subTest(**changes):
                with self.assertRaisesRegex(ValueError, r"buffer_time=.*merger_response='onfly'"):
                    _phentax_settings(**changes)

    def test_receiver_buffer_is_checked_at_construction(self):
        orbits = EqualArmlengthOrbits(force_backend="cpu")
        x_base = orbits.x_base
        light_radius = int(float((np.sum(x_base * x_base, axis=-1) ** (1 / 2)).max()) * C_inv)
        m = minimum_receiver_buffer(orbits, 5.0, 20)
        self.assertEqual(m, (light_radius + 280) * 5.0)
        self.assertEqual(minimum_receiver_buffer(orbits, 5.0, 10), m - 600.0)
        self.assertEqual(minimum_receiver_buffer(orbits, 2.5, 20), (light_radius + 320) * 2.5)
        for dt in (5.0, 2.5):
            minimum = minimum_receiver_buffer(orbits, dt, 20)
            with self.subTest(dt=dt):
                with self.assertRaisesRegex(ValueError, "buffer_time") as raised:
                    _phentax_settings(dt=dt, buffer_time=minimum - dt)
                self.assertIn(str(minimum), str(raised.exception))

    def test_settings_are_validated(self):
        with self.assertRaisesRegex(ValueError, "response_epoch"):
            _phentax_settings(buffer_time=1e4, response_epoch="auto")
        for order in (0, 2.5, True):
            with self.subTest(merger_order=order):
                with self.assertRaisesRegex(ValueError, "merger_order"):
                    _phentax_settings(buffer_time=1e4, merger_order=order)
        with self.assertRaisesRegex(
            ValueError, "merger_backend='jax' requires merger_response='production'"
        ):
            _phentax_settings(merger_response="onfly", merger_backend="jax")

    def test_uniform_step_check(self):
        _check_uniform_step(5.0, 5.0)
        _check_uniform_step(2.5 * (1 + 1e-12), 2.5)
        with self.assertRaisesRegex(ValueError, "uniform step"):
            _check_uniform_step(5.0 * (1 + 1e-6), 5.0)


def _phentax_onfly(dt=5.0):
    """The harness's on-the-fly MBH wrapper (30 days of data, coarse-grained phentax)."""
    td = TDSettings(int(30 * 86400 / dt), dt, t0=T0, force_backend="cpu")
    return PhenomTHMTDIOnFlyWaveform(
        waveform_kwargs=dict(
            higher_modes=[21, 33, 44],
            include_negative_modes=True,
            t_low_fit=True,
            coarse_grain=True,
        ),
        Tobs=30 * 86400.0,
        waveform_t0=T0,
        data_td_settings=td,
        tdi_generation="2nd generation",
        tdi_channels="XYZ",
        sampling_frequency=1.0 / dt,
        orbits=EqualArmlengthOrbits(force_backend="cpu"),
        start_freq=1e-3,
        use_reference_time=True,
        force_backend="cpu",
        merger_response="onfly",  # a track-API fixture: the bounded merger refuses raw tracks
    )


class _Modes(_Stub):
    """Two synthetic modes on a coarse-to-fine grid. Binary ``b`` drops the first ``start[b]``
    samples: in a batch, a shorter row starts by repeating its first time (get_amp_phase)."""

    grid = np.cumsum(np.r_[0.0, np.full(30, 400.0), np.full(200, 20.0), np.full(300, 2.0)]) - 1.6e4

    def get_amp_phase(self, start, inclination, psi, ra, dec, merger_time):
        n = self.grid.size - int(np.min(start))
        rows = [np.r_[np.full(n - self.grid.size + s, self.grid[s]), self.grid[s:]] for s in start]
        t = np.stack(rows)
        phase = 2 * np.pi * (2e-3 * t + 2e-8 * t**2)[:, None] * np.array([1.0, 1.5])[:, None]
        amp = 1e-21 * (1.5 + np.sin(t / 3e3))[:, None] * np.array([1.0, 0.3])[:, None]
        return t, amp, phase


class BatchRowTest(unittest.TestCase):
    """A row of a batch is computed from its own samples: bit for bit its single result."""

    sky = (0.3, 0.4, 1.3, -0.35, 0.0)  # inclination, psi, ra, dec, merger time
    start = np.array([0, 7, 40])

    @classmethod
    def setUpClass(cls):
        td = TDSettings(1000, 5.0, t0=T0, force_backend="cpu")
        cls.wave = _Modes(
            waveform_t0=T0,
            data_td_settings=td,
            orbits=EqualArmlengthOrbits(force_backend="cpu"),
            force_backend="cpu",
        )

    def _params(self, start):
        return np.atleast_1d(start), *(np.full(np.size(start), v) for v in self.sky)

    def test_caller_nodes_give_each_row_its_single_result(self):
        # nodes reaching outside every row: clipped to each row's own span
        nodes = T0 + np.linspace(_Modes.grid[0] - 500.0, _Modes.grid[-1] + 500.0, 60)
        kwargs = dict(evaluation_times=nodes, fill_splines=False)
        batch = self.wave.build_tdi_tracks(*self._params(self.start), **kwargs)
        self.assertEqual(len(batch.parts), 3)
        for b, s in enumerate(self.start):
            with self.subTest(start=s):
                single = self.wave.build_tdi_tracks(*self._params(s), **kwargs)
                rows = slice(2 * b, 2 * b + 2)
                self.assertFalse(single.inside.all())
                np.testing.assert_array_equal(batch.inside[rows], single.inside)
                np.testing.assert_array_equal(batch.eval_times[rows], single.eval_times)
                for field in ("x", "tdi_amp", "tdi_phase", "phase_ref"):
                    own = getattr(batch.output, field)[rows]
                    np.testing.assert_array_equal(own, getattr(single.output, field))
                for edge in (0, -1):  # the row's span
                    own = batch.mode_times[rows, edge]
                    np.testing.assert_array_equal(own, single.mode_times[:, edge])

    def test_a_shorter_row_gives_its_single_result(self):
        wave, start = self.wave, self.start
        batch = wave.build_tdi_tracks(*self._params(start))
        self.assertEqual(len(batch.parts), 3)
        times, channels = wave.evaluate_tdi_tracks(batch)
        for b, s in enumerate(start):
            with self.subTest(start=s):
                single = wave.build_tdi_tracks(*self._params(s))
                (t1,), (x1,) = wave.evaluate_tdi_tracks(single)
                n = single.eval_times.shape[-1]
                rows = slice(2 * b, 2 * b + 2)
                for field in ("eval_times", "mode_times", "mode_amplitudes"):
                    own = getattr(batch, field)[rows, -n:]
                    np.testing.assert_array_equal(own, getattr(single, field))
                for field in ("x", "tdi_amp", "tdi_phase", "phase_ref"):
                    np.testing.assert_array_equal(
                        getattr(batch.output, field)[rows, ..., -n:], getattr(single.output, field)
                    )
                np.testing.assert_array_equal(times[b, : t1.size], t1)
                np.testing.assert_array_equal(channels[b, :, : t1.size], x1)
                np.testing.assert_array_equal(channels[b, :, t1.size :], 0.0)


class _BaseOutput(TDTDIonTheFly):
    """The base class's ``from_tdi_output`` on a runnable generator."""

    from_tdi_output = TDIonTheFly.from_tdi_output


class SplineFitTest(unittest.TestCase):
    """One response call fits only the splines its caller receives (none without
    ``fill_splines``), for the time-domain generator and for the base class."""

    sky = (0.3, 0.4, 1.3, -0.35, 0.0)

    @classmethod
    def setUpClass(cls):
        td = TDSettings(1000, 5.0, t0=T0, force_backend="cpu")
        orbits = EqualArmlengthOrbits(force_backend="cpu")
        cls.wave = _Modes(waveform_t0=T0, data_td_settings=td, orbits=orbits, force_backend="cpu")

    def _fits(self, generator, **kwargs):
        """The tracks of one binary and the number of spline fits their response call made."""
        fits, fit = [], TDIOutput.build_spline

        def counting(output, x, y, **spline_kwargs):
            fits.append(type(output).__name__)
            return fit(output, x, y, **spline_kwargs)

        params = (np.array([0]), *(np.array([v]) for v in self.sky))
        with (
            mock.patch.object(TDIOutput, "build_spline", counting),
            mock.patch("lisatools.sources.waveformbase.TDTDIonTheFly", generator),
        ):
            tracks = self.wave.build_tdi_tracks(*params, **kwargs)
        return tracks, fits

    def test_only_the_returned_splines_are_fitted(self):
        for generator in (TDTDIonTheFly, _BaseOutput):
            with self.subTest(generator=generator.__name__):
                tracks, fits = self._fits(generator, fill_splines=False)
                self.assertEqual(fits, [])
                self.assertFalse(tracks.output.fill_splines)
                tracks, fits = self._fits(generator)
                # tdi_amp, tdi_phase, phase_ref of the returned output, once
                self.assertEqual(fits, [type(tracks.output).__name__] * 3)
                self.assertTrue(tracks.output.fill_splines)
                self.assertTrue(np.all(np.isfinite(tracks.output.phase_ref_spl(tracks.output.x))))

    def test_two_caller_nodes_fit_nothing(self):
        # the fewest nodes build_tdi_tracks takes (fill_splines=False): no fit is attempted
        nodes = T0 + _Modes.grid[[100, 300]]
        tracks, fits = self._fits(TDTDIonTheFly, evaluation_times=nodes, fill_splines=False)
        self.assertEqual(fits, [])
        self.assertEqual(tracks.output.tdi_amp.shape, (2, 3, 2))
        self.assertTrue(np.all(np.isfinite(tracks.output.tdi_amp)))


class OnsetConditioningTest(unittest.TestCase):
    @unittest.skipUnless(phentax_available, "phentax not available")
    def test_onset_taper_time(self):
        # the raised-cosine onset ramp spans 5 * tdi_buffer_time (600 s), on the data dt
        self.assertEqual(_phentax_onfly(dt=5.0).onset_taper_time, 3000.0)
        self.assertEqual(_phentax_onfly(dt=7.0).onset_taper_time, 2996.0)

    def test_padding_holds_the_first_phase(self):
        phase = np.arange(20.0).reshape(2, 1, 10).repeat(3, axis=1)
        phase[1, :, :4] = np.pi  # phentax's values in the second source's padding
        out = PhenomTHMTDIOnFlyWaveform._hold_first_phase(phase, np.array([0, 4]), np)
        np.testing.assert_array_equal(out[0], phase[0])
        np.testing.assert_array_equal(out[1, :, :4], np.broadcast_to(phase[1, :, 4:5], (3, 4)))
        np.testing.assert_array_equal(out[1, :, 4:], phase[1, :, 4:])

    def test_time_ramp_equals_sample_ramp_on_a_uniform_grid(self):
        dt, n = 5.0, 3000
        num_pad = np.array([0, 700])
        t = T0 + dt * np.arange(n)[None].repeat(2, 0)
        np.testing.assert_array_equal(
            PhenomTHMWaveformBase._leading_onset_ramp_in_time(t, num_pad, 600 * dt, np),
            PhenomTHMWaveformBase._leading_onset_ramp(n, num_pad, 600, np),
        )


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
        # linear, also in the padding
        phase = (m[None, :, None] / 2 * self.phi22 + 0.1).repeat(2, 0)
        amp = np.ones_like(phase)
        amp[1, :, :4] = 0.0  # the second source's batch padding
        a, p = PhenomTHMTDIOnFlyWaveform._sign_through_amplitude_zeros(amp, phase, m, np)
        np.testing.assert_array_equal(a[1, :, :4], 0.0)
        self.assertTrue(np.all(a >= 0.0))

    @unittest.skipUnless(phentax_available, "phentax not available")
    def test_phentax_light_and_heavy(self):
        day = 86400.0
        wave = _phentax_onfly()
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


if __name__ == "__main__":
    unittest.main()

"""TDI on the fly: the on-the-fly wrapper's input conditioning.

Sampling rate follows the data, the evaluation grid is the whole input, the pad has zero
amplitude and linear phase, the phentax adapter runs at zero inclination, and the onset
ramp / batch-padding phase are well conditioned.
"""

import sys as _sys

_sys.modules["scienceplots"] = None

import unittest

import numpy as np

from lisatools.detector import EqualArmlengthOrbits
from lisatools.domains import TDSettings
from lisatools.sources.bbh.waveform import PhenomTHMTDIOnFlyWaveform, PhenomTHMWaveformBase
from lisatools.sources.waveformbase import TDTDIOnFlyWaveformBase

T0 = 97729089.327664


class _Stub(TDTDIOnFlyWaveformBase):
    def get_amp_phase(self, *args, **kwargs):
        raise NotImplementedError

    def process_amp_phase(self, amp, phase):
        return amp, phase


def _stub(dt=5.0, **kwargs):
    td = TDSettings(1000, dt, t0=T0, force_backend="cpu")
    return _Stub(waveform_t0=T0, data_td_settings=td, orbits=EqualArmlengthOrbits(force_backend="cpu"),
                 force_backend="cpu", **kwargs)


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
            PhenomTHMTDIOnFlyWaveform(waveform_kwargs={}, Tobs=1e6, waveform_t0=T0, data_td_settings=td,
                                      zero_inclination=False, force_backend="cpu")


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


if __name__ == "__main__":
    unittest.main()

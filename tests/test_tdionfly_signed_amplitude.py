"""signed_amplitude_through_nulls: a pi step of the phase becomes a sign change of the amplitude.

The helper is shared by the EMRI sparse response (nulls of the TDI response) and the MBH on-the-fly
adapter (zeros of a mode amplitude).
"""

import sys as _sys

_sys.modules["scienceplots"] = None

import unittest

import numpy as np

from lisatools.response import tdionfly


class SignedAmplitudeThroughNullsTest(unittest.TestCase):
    def test_zero_crossing_becomes_a_sign_change(self):
        t = np.cumsum(np.r_[0.0, np.full(40, 3.0), np.full(40, 0.5)])
        a = t - t[60] + 0.25  # one zero, between samples 59 and 60
        p = 0.02 * t
        phase_in = p + np.pi * (a < 0)
        amp, phase = tdionfly.signed_amplitude_through_nulls(np.abs(a), phase_in)
        self.assertEqual(np.count_nonzero(np.diff(np.sign(amp))), 1)
        self.assertLess(np.max(np.abs(np.diff(phase))), 0.1)
        np.testing.assert_allclose(
            amp * np.exp(1j * phase), np.abs(a) * np.exp(1j * phase_in), rtol=0, atol=1e-12
        )

    def test_smooth_signal_is_untouched(self):
        t = np.linspace(0.0, 100.0, 201)
        amp_in = 1.0 + 0.5 * np.sin(0.05 * t)
        phase_in = 0.03 * t**1.5  # steps up to ~0.23 rad < pi / 2
        amp, phase = tdionfly.signed_amplitude_through_nulls(amp_in, phase_in)
        np.testing.assert_array_equal(amp, amp_in)
        np.testing.assert_array_equal(phase, phase_in)

    def test_non_finite_phase_stays_local(self):
        amp_in = np.ones(30)
        phase_in = 0.1 * np.arange(30.0)
        phase_in[10] = np.nan
        amp, phase = tdionfly.signed_amplitude_through_nulls(amp_in, phase_in)
        np.testing.assert_array_equal(amp, amp_in)
        np.testing.assert_array_equal(np.isnan(phase), np.isnan(phase_in))

    def test_emri_module_reexports_the_core_helper(self):
        try:
            from lisatools.sources.emri import sparse_tracks
        except Exception as e:  # the EMRI package needs FEW
            self.skipTest(f"sparse_tracks not importable: {e}")
        self.assertIs(sparse_tracks.signed_amplitude_through_nulls, tdionfly.signed_amplitude_through_nulls)


if __name__ == "__main__":
    unittest.main()

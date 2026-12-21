"""TDTDIOutput.eval_tdi stays accurate where a mode's TDI response passes through a null.

TDTDIonTheFly returns, at each evaluation node, a TDI amplitude, a residual phase ``tdi_phase``
and the carrier ``phase_ref``. Their product ``Re(amp * exp(-i (tdi_phase + phase_ref)))`` is exact at
the nodes. Between nodes it used to come from separate cubic splines of ``amp`` and ``tdi_phase``.
Where the instantaneous frequency of a mode crosses a TDI transfer-function null (merger-ringdown
of lighter MBHs, f ~ n / (4 L)), the complex response passes *near* zero: |amp| dips while the
phase swings by ~pi within one node interval. The phase spline then rings and the dense waveform
spikes (7e-2 of the peak in a real (2,2) case, see scripts/mbh). eval_tdi now splines the
smooth complex envelope ``amp * exp(-i tdi_phase)`` instead.
"""

import unittest

import numpy as np

from lisatools.response.tdionfly import TDTDIOutput

_DT_NODE = 2.5  # node spacing [s]
_T0 = 1.0e7  # absolute time of the null [s]
_F_CARRIER = 0.06  # carrier frequency (phase_ref) [Hz]


def _envelope(t):
    """Smooth complex TDI envelope that passes 1e-2 (relative) from zero at t = _T0."""
    tau = (t - _T0) / 40.0
    env = (tau + 0.01j + 0.3j * tau**2) * np.exp(-0.5 * (tau / 3.0) ** 2) * 1e-19
    return np.stack([env, 0.7 * env * np.exp(0.4j), -1.3 * env * np.exp(-1.1j)])  # 3 channels


def _carrier(t):
    return 2.0 * np.pi * _F_CARRIER * (t - _T0) + 0.3


class TDEnvelopeEvalTest(unittest.TestCase):
    def setUp(self):
        # node grid deliberately offset from the null so no node sits on it
        self.x = _T0 - 500.0 + 0.37 + _DT_NODE * np.arange(int(1000.0 / _DT_NODE))
        env = _envelope(self.x)
        # node values in the TDIonTheFly convention: c = amp * exp(-i tdi_phase)
        amp = np.abs(env)
        phase = np.unwrap(-np.angle(env), axis=-1)
        self.out = TDTDIOutput(
            self.x[None, :],
            amp[None],
            phase[None],
            _carrier(self.x)[None, :],
            fill_splines=True,
            force_backend="cpu",
        )

    def test_exact_at_nodes(self):
        got = self.out.eval_tdi(self.x[None, :])[0]
        want = np.real(_envelope(self.x) * np.exp(-1j * _carrier(self.x)))
        np.testing.assert_allclose(got, want, rtol=0, atol=1e-12 * np.abs(want).max())

    def test_through_null_between_nodes(self):
        t = np.linspace(self.x[10], self.x[-10], 20001)
        got = self.out.eval_tdi(t[None, :])[0]
        want = np.real(_envelope(t) * np.exp(-1j * _carrier(t)))
        rel = np.abs(got - want).max() / np.abs(want).max()
        self.assertLess(rel, 1e-4)

    def test_envelope_spline_follows_replaced_arrays(self):
        # replacing tdi_amp (as the STFT edge anchoring does) must invalidate the cached spline
        before = self.out.eval_tdi(self.x[None, :])[0]
        self.out.tdi_amp = 2.0 * self.out.tdi_amp
        after = self.out.eval_tdi(self.x[None, :])[0]
        np.testing.assert_allclose(after, 2.0 * before, rtol=1e-12, atol=1e-40)


if __name__ == "__main__":
    unittest.main()

"""Sign flips in the amplitude and phase extraction (``new_extract_amplitude_and_phase``).

The routine splits a complex envelope ``M = A exp(i p)`` into a signed amplitude and a
smooth phase. Where ``A`` passes through zero it must flip the sign of the amplitude,
starting at the first sample after the zero, and move the phase by pi there. It decides
from three samples around a minimum of ``|M|``.

Two implementations are reached from Python:

* the native one, through ``TDTDIonTheFly``: a made-up amplitude ``A(t)`` on a circularly
  polarised source, whose response has no zero of its own. ``run_wave_tdi_wrap`` returns
  the complex response with the extracted amplitude and phase. One step is 12 hours (the
  step of the SOBBH lookup), so the light travel times move the zero by about 1 per cent
  of a step;
* the JAX port, called directly on any envelope.

Who uses the result: ``TDTDIonTheFly`` and ``GBTDIonTheFly`` (so the SOBBH lookup and the
time-domain templates), and the frequency-domain GB engine of the synthetic injections.
The GB lookup and the current signal-heterodyne kernel turn amplitude and phase back into
real and imaginary parts, where a flip has no effect. The chunked-heterodyne kernels no
longer call the routine.
"""

import importlib.util
import unittest

import numpy as np

STEP, N, T0 = 43200.0, 40, 2.0e7
#: The rule moves the flip one sample late when the zero lies in the last ``LATE`` of a
#: step: 2 e / (1 - e) < 0.1 for a sample at a distance ``e`` after the zero.
LATE = 1.0 / 21.0
#: Shift of the zero by the light travel times, with some room (steps).
SHIFT = 0.015

HAS_JAX = importlib.util.find_spec("jax") is not None


def sign_changes(amplitude):
    """The samples at which the sign of the amplitude differs from the previous one."""
    return (np.nonzero(np.diff(np.sign(np.asarray(amplitude))))[0] + 1).tolist()


def rebuild_error(amplitude, phase, truth, at):
    """Largest error of ``A exp(i p)`` between the samples, both splined, against ``truth``."""
    from scipy.interpolate import CubicSpline

    s = np.arange(len(amplitude))
    got = CubicSpline(s, amplitude)(at) * np.exp(1j * CubicSpline(s, phase)(at))
    return np.abs(got - truth(at)).max()


class NativeZeroCrossingTest(unittest.TestCase):
    """The compiled routine, on the CPU."""

    @classmethod
    def setUpClass(cls):
        from lisatools.detector import EqualArmlengthOrbits
        from lisatools.response.tdiconfig import TDIConfig

        cls.orbits = EqualArmlengthOrbits(
            t_arr=np.arange(T0 - 10 * STEP, T0 + (N + 10) * STEP, 600.0),
            linear_interp_setup=False, force_backend="cpu")
        cls.tdi_config = TDIConfig("2nd generation", force_backend="cpu")

    def extract(self, amplitude, n=N):
        """``(M, amp, phase, phase_ref)`` for an amplitude given as a function of the step."""
        from lisatools.response.tdionfly import TDTDIonTheFly

        nodes = np.arange(-4.0, n + 4.0, 0.25)
        t = T0 + STEP * np.arange(n)
        generator = TDTDIonTheFly(
            t[None].copy(), amplitude(nodes)[None], 2 * np.pi * 3e-3 * STEP * nodes[None],
            sampling_frequency=1.0 / STEP, num_sub=1, t_input=(T0 + STEP * nodes)[None],
            tdi_config=self.tdi_config, orbits=self.orbits, force_backend="cpu")
        M, amp, phase = np.zeros(3 * n, dtype=complex), np.zeros(3 * n), np.zeros(3 * n)
        phase_ref = np.zeros(n)
        generator.wave_gen.run_wave_tdi_wrap(
            M, amp, phase, phase_ref, np.array([0.3, 0.2, 1.0, 0.4]), t.copy(), n, 1,
            generator.n_params, 3)
        return M.reshape(3, n), amp.reshape(3, n), phase.reshape(3, n), phase_ref

    def flips(self, amplitude):
        return [sign_changes(a) for a in self.extract(amplitude)[1]]

    def test_amplitude_and_phase_rebuild_every_sample(self):
        """True for any choice of flips, so it says nothing about the choice itself."""
        for zero in (17.0, 17.3, 17.52, 17.8, 17.98):
            M, amp, phase, phase_ref = self.extract(lambda s: s - zero)
            error = np.abs(amp * np.exp(-1j * (phase + phase_ref)) - M).max()
            self.assertLess(error / np.abs(M).max(), 1e-10)

    def test_the_flip_starts_at_the_first_sample_after_the_zero(self):
        for offset in np.arange(SHIFT, 1.0 - LATE - SHIFT, 0.02):
            with self.subTest(offset=round(offset, 3)):
                self.assertEqual(self.flips(lambda s: s - (17 + offset)), [[18]] * 3)

    @unittest.expectedFailure
    def test_a_zero_just_before_a_sample(self):
        """Known defect: the flip comes one sample late, in 5 per cent of the positions.

        Both ratios pass when the sample after the zero is small, and the rule prefers
        the reading in which the zero has not been reached. That sample keeps the wrong
        sign, and its phase is off by pi from both neighbours. Between the samples the
        rebuilt signal is then wrong by 0.6 of a step's change, against 3e-7 otherwise.
        """
        for offset in (0.965, 0.97, 0.975, 0.98):
            self.assertEqual(self.flips(lambda s: s - (17 + offset)), [[18]] * 3)

    def test_the_late_flip_is_only_one_sample_late(self):
        """What happens instead of the above today, so that a change is noticed."""
        for offset in (0.965, 0.97, 0.975, 0.98):
            self.assertEqual(self.flips(lambda s: s - (17 + offset)), [[19]] * 3)

    def test_a_minimum_that_does_not_reach_zero(self):
        for depth in (0.02, 0.1, 0.5):
            for centre in (17.0, 17.25, 17.5):
                with self.subTest(depth=depth, centre=centre):
                    shallow = lambda s: depth + 0.01 * (s - centre) ** 2
                    self.assertEqual(self.flips(shallow), [[]] * 3)

    def test_two_zeros_with_a_straight_envelope(self):
        """A sine: the envelope is straight where it crosses zero."""
        for first, second in ((12.3, 24.6), (12.3, 19.6)):
            with self.subTest(zeros=(first, second)):
                flips = self.flips(lambda s: np.sin(np.pi * (s - first) / (second - first)))
                self.assertIn(int(first) + 1, flips[0])
                self.assertIn(int(second) + 1, flips[0])

    @unittest.expectedFailure
    def test_two_zeros_with_a_curved_envelope(self):
        """Known limit: neither zero of a parabola is seen when they are close.

        The rule compares the second difference of the signed amplitude with a tenth of
        that of its modulus. For two zeros ``D`` steps apart the ratio is
        ``1 / (D (1 - d))`` with ``d`` the offset inside the step, so ``D`` must exceed 10
        to 20 steps.
        """
        for first, second in ((12.3, 24.6), (15.3, 19.6)):
            flips = self.flips(lambda s: (s - first) * (s - second))
            self.assertEqual(flips, [[int(first) + 1, int(second) + 1]] * 3)

    def test_two_zeros_far_apart(self):
        flips = self.flips(lambda s: (s - 6.3) * (s - 33.4))
        self.assertEqual(flips, [[7, 34]] * 3)

    def test_a_zero_at_either_end(self):
        """The first and last sample have no neighbour on one side.

        A zero in the first interval counts from its first sample, which only changes the
        overall sign. A zero in the last interval is not seen.
        """
        self.assertEqual(self.flips(lambda s: s - 1.3), [[2]] * 3)
        self.assertEqual(self.flips(lambda s: s - (N - 3 + 0.3)), [[N - 2]] * 3)
        self.assertEqual(self.flips(lambda s: s - (N - 2 + 0.7)), [[]] * 3)
        self.assertEqual(self.flips(lambda s: s - (N - 2 + 0.3)), [[]] * 3)

    @unittest.skipUnless(HAS_JAX, "needs jax")
    @unittest.expectedFailure
    def test_a_zero_in_the_last_interval_in_the_jax_port(self):
        """Known difference: the native routine copies the flip of the last sample from its
        neighbour, the JAX port does not and flips it."""
        from lisatools.jax.response.amp_phase_extract import extract_amplitude_and_phase

        M, amp, _, phase_ref = self.extract(lambda s: s - (N - 2 + 0.3))
        signed, _ = extract_amplitude_and_phase(M[0], phase_ref)
        self.assertEqual(sign_changes(signed), sign_changes(amp[0]))

    @unittest.skipUnless(HAS_JAX, "needs jax")
    def test_the_jax_port_flips_where_the_native_routine_does(self):
        from lisatools.jax.response.amp_phase_extract import extract_amplitude_and_phase

        for offset in np.r_[0.02:0.98:0.06, 0.97, 0.98]:
            M, amp, _, phase_ref = self.extract(lambda s: s - (17 + offset))
            for channel in range(3):
                signed, _ = extract_amplitude_and_phase(M[channel], phase_ref)
                self.assertEqual(sign_changes(signed), sign_changes(amp[channel]))


@unittest.skipUnless(HAS_JAX, "needs jax")
class JaxZeroCrossingTest(unittest.TestCase):
    """The same rule on exact made-up envelopes, with a smooth phase and a carrier."""

    def extract(self, amplitude, n=N):
        from lisatools.jax.response.amp_phase_extract import extract_and_unwrap

        s = np.arange(float(n))
        carrier = 2 * np.pi * 3e-3 * STEP * s
        M = amplitude(s) * np.exp(-1j * (carrier + self.smooth(s)))
        amp, phase = extract_and_unwrap(M[None], carrier)
        return np.asarray(amp)[0], np.asarray(phase)[0]

    @staticmethod
    def smooth(s):
        return 0.4 + 0.02 * s + 0.3 * np.sin(s / 9.0)

    def error_near(self, zero):
        """Error of the rebuilt envelope around the zero, in units of one step's change."""
        amp, phase = self.extract(lambda s: s - zero)
        at = np.linspace(zero - 3, zero + 3, 601)
        phase = phase - 2 * np.pi * np.round((phase[0] - self.smooth(0.0)) / (2 * np.pi))
        truth = lambda s: (s - zero) * np.exp(1j * self.smooth(s))
        # the overall sign is free: a pi in the phase and a minus in the amplitude
        return min(rebuild_error(sign * amp, phase + shift, truth, at)
                   for sign, shift in ((1, 0.0), (-1, np.pi), (-1, -np.pi)))

    def test_the_envelope_is_rebuilt_between_the_samples(self):
        for offset in np.arange(0.01, 1.0 - LATE, 0.02):
            with self.subTest(offset=round(offset, 3)):
                self.assertLess(self.error_near(17 + offset), 1e-3)

    @unittest.expectedFailure
    def test_a_zero_just_before_a_sample(self):
        """Known defect, as in the native routine."""
        for offset in (0.96, 0.97, 0.98, 0.99):
            self.assertLess(self.error_near(17 + offset), 1e-3)

    def test_a_shallow_minimum_reports_no_flip(self):
        for depth in (0.02, 0.1, 0.5):
            amp, _ = self.extract(lambda s: depth + 0.01 * (s - 17.25) ** 2)
            self.assertEqual(sign_changes(amp), [])


if __name__ == "__main__":
    unittest.main()

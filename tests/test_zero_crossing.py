"""Sign flips in the amplitude and phase extraction (``new_extract_amplitude_and_phase``).

The routine splits a complex envelope ``M = A exp(i p)`` into a signed amplitude and a
smooth phase. Where ``A`` passes through zero it must flip the sign of the amplitude,
starting at the first sample after the zero, and move the phase by pi there. It decides
from three samples around a minimum of ``|M|``: the reading in which the signed amplitude
is straighter wins, if its second difference is below a tenth of that of ``|M|``.

Two implementations are reached from Python:

* the native one, through ``TDTDIonTheFly``: a made-up amplitude ``A(t)`` on a circularly
  polarised source, whose response has no zero of its own. ``run_wave_tdi_wrap`` returns
  the complex response with the extracted amplitude and phase. One step is 12 hours (the
  step of the SOBBH lookup), so the light travel times move the zero by about 1 per cent
  of a step;
* the JAX port, called directly on any envelope.

Who uses the result: whoever splines the outputs of ``TDTDIonTheFly``, ``GBTDIonTheFly`` and
``TDDenseTDIonTheFly`` (the SOBBH lookup, the EMRI templates, the time-domain templates). The
GB lookup, the signal-heterodyne kernel and the frequency-domain GB engine of the synthetic
injections turn amplitude and phase back into real and imaginary parts at the same samples,
where a flip has no effect. The chunked-heterodyne kernels do not call the routine.

How much it matters, on 400 SOBBH templates of one year (3 to 40 mHz, half of them edge on,
12-hour step) against the response every half hour: the mismatch is below 1e-7 with the old
rule, with this one, and even without any flip.
"""

import importlib.util
import unittest

import numpy as np

STEP, N, T0 = 43200.0, 40, 2.0e7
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

    backend, xp = "cpu", np

    @classmethod
    def setUpClass(cls):
        from lisatools.detector import EqualArmlengthOrbits
        from lisatools.response.tdiconfig import TDIConfig

        cls.orbits = EqualArmlengthOrbits(
            t_arr=np.arange(T0 - 10 * STEP, T0 + (N + 10) * STEP, 600.0),
            linear_interp_setup=False, force_backend=cls.backend)
        cls.tdi_config = TDIConfig("2nd generation", force_backend=cls.backend)

    def extract(self, amplitude, n=N):
        """``(M, amp, phase, phase_ref)`` for an amplitude given as a function of the step."""
        from lisatools.response.tdionfly import TDTDIonTheFly

        xp = self.xp
        nodes = np.arange(-4.0, n + 4.0, 0.25)
        t = T0 + STEP * np.arange(n)
        generator = TDTDIonTheFly(
            *(xp.asarray(a) for a in (
                t[None], amplitude(nodes)[None], 2 * np.pi * 3e-3 * STEP * nodes[None])),
            sampling_frequency=1.0 / STEP, num_sub=1, t_input=xp.asarray((T0 + STEP * nodes)[None]),
            tdi_config=self.tdi_config, orbits=self.orbits, force_backend=self.backend)
        M, amp, phase = xp.zeros(3 * n, dtype=complex), xp.zeros(3 * n), xp.zeros(3 * n)
        phase_ref = xp.zeros(n)
        generator.wave_gen.run_wave_tdi_wrap(
            M, amp, phase, phase_ref, xp.asarray([0.3, 0.2, 1.0, 0.4]), xp.asarray(t), n, 1,
            generator.n_params, 3)
        M, amp, phase, phase_ref = (
            a.get() if hasattr(a, "get") else a for a in (M, amp, phase, phase_ref))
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
        for offset in np.arange(SHIFT, 1.0 - SHIFT, 0.01):
            with self.subTest(offset=round(offset, 3)):
                self.assertEqual(self.flips(lambda s: s - (17 + offset)), [[18]] * 3)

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

        A zero in the first or last interval is seen from the side of its smaller sample,
        if that one has two neighbours. A zero close to the very first or last sample is
        not seen: that sample keeps the sign of its neighbour.
        """
        self.assertEqual(self.flips(lambda s: s - 0.7), [[1]] * 3)
        self.assertEqual(self.flips(lambda s: s - 0.3), [[]] * 3)
        self.assertEqual(self.flips(lambda s: s - 1.3), [[2]] * 3)
        self.assertEqual(self.flips(lambda s: s - (N - 3 + 0.3)), [[N - 2]] * 3)
        self.assertEqual(self.flips(lambda s: s - (N - 2 + 0.3)), [[N - 1]] * 3)
        self.assertEqual(self.flips(lambda s: s - (N - 2 + 0.7)), [[]] * 3)

    @unittest.skipUnless(HAS_JAX, "needs jax")
    def test_the_jax_port_flips_where_the_native_routine_does(self):
        from lisatools.jax.response.amp_phase_extract import extract_amplitude_and_phase

        for zero in np.r_[17.02:17.98:0.06, 17.97, 17.98, 0.3, 0.7, N - 2 + 0.3, N - 2 + 0.7]:
            M, amp, _, phase_ref = self.extract(lambda s: s - zero)
            for channel in range(3):
                signed, _ = extract_amplitude_and_phase(M[channel], phase_ref)
                self.assertEqual(sign_changes(signed), sign_changes(amp[channel]))


def _cupy():
    """CuPy when a GPU can be used, else ``None``."""
    try:
        import cupy

        return cupy if cupy.cuda.runtime.getDeviceCount() > 0 else None
    except Exception:
        return None


@unittest.skipUnless(_cupy(), "needs a GPU")
class GPUZeroCrossingTest(NativeZeroCrossingTest):
    """The same on a GPU, where many threads share the samples of one source."""

    backend, xp = "gpu", _cupy()

    def test_as_on_the_cpu(self):
        """Also with more samples than threads, up to the last sample."""
        other = type("OnTheCPU", (NativeZeroCrossingTest,), {})
        other.setUpClass()
        for n in (N, 200):
            for zero in (17.3, n - 1.7):
                here = self.extract(lambda s: s - zero, n)
                there = other().extract(lambda s: s - zero, n)
                for a, b in zip(here, there):
                    np.testing.assert_allclose(a, b, rtol=0, atol=1e-9 * np.abs(b).max())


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
        # not at 0: a sample that is exactly zero has no phase
        for offset in np.r_[0.001, np.arange(0.01, 1.0, 0.01), 0.999]:
            with self.subTest(offset=round(offset, 3)):
                self.assertLess(self.error_near(17 + offset), 1e-3)

    def test_a_shallow_minimum_reports_no_flip(self):
        for depth in (0.02, 0.1, 0.5):
            amp, _ = self.extract(lambda s: depth + 0.01 * (s - 17.25) ** 2)
            self.assertEqual(sign_changes(amp), [])


if __name__ == "__main__":
    unittest.main()

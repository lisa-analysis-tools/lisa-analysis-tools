"""``sources.utils.mbhb_phase_at_time``: the phentax reference phase moved to another reference time.

The check is on the strain: the waveform the lisatools PhenomTHM wrapper builds from the coalescence phase
(``use_coalescence_time=True``) must equal the one it builds, with ``use_coalescence_time=False``, from the phase
the utility gives at ``waveform_t0``. The numerics run on JAX's CPU device whatever cards are visible (no GPU
memory is preallocated); the test is about the phase, not the card.
"""

import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import unittest

import numpy as np

try:
    import phentax  # noqa: F401

    from lisatools.sources.bbh.waveform import PhenomTHMWaveformBase
except ImportError:
    PhenomTHMWaveformBase = None

from lisatools.sources.utils import mbhb_phase_at_time

# (m1, m2, chi1, chi2, merger_time): unequal and near-equal masses, a light high-ratio one
SOURCES = [
    (2e6, 1e6, 0.3, -0.2, 4e5),
    (8e6, 7.9e6, 0.0, 0.0, 1.2e5),
    (5e5, 6e4, 0.9, 0.5, 9e5),
]
DT = 10.0
WAVEFORM_KWARGS = {"higher_modes": "all", "include_negative_modes": True}


@unittest.skipIf(PhenomTHMWaveformBase is None, "needs phentax")
class MBHBPhaseAtTimeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import jax

        cls.enterClassContext(jax.default_device(jax.devices("cpu")[0]))
        # one wrapper per convention: phentax jits per instance
        cls.waves = {
            coalescence: PhenomTHMWaveformBase(
                WAVEFORM_KWARGS, Tobs=1.0, start_freq=1e-4, use_coalescence_time=coalescence
            )
            for coalescence in (True, False)
        }

    def strain(self, coalescence: bool, m1, m2, chi1, chi2, phi, merger_time):
        """The complex strain ``h+ - i hx`` the wrapper builds, on the grid set by ``start_freq``."""
        wave = self.waves[coalescence]
        reference = wave.get_reference_quantities(merger_time=merger_time)
        _, mask, hp, hc = wave.waveform.compute_polarizations_at_once(
            m1, m2, chi1, chi2, 1e4, phi, 0.7, 0.3, delta_t=DT, **reference
        )
        return (np.asarray(hp) - 1j * np.asarray(hc))[np.asarray(mask)]

    def test_coalescence_phase_to_the_waveform_t0_phase_keeps_the_strain(self):
        phi_c = 1.0
        for m1, m2, chi1, chi2, t_c in SOURCES:
            with self.subTest(m1=m1, m2=m2):
                phi_0 = mbhb_phase_at_time(m1, m2, chi1, chi2, phi_c, t_ref=t_c, t=0.0, merger_time=t_c)
                self.assertIsInstance(phi_0, float)
                self.assertTrue(0.0 <= phi_0 < 2 * np.pi)
                h_c = self.strain(True, m1, m2, chi1, chi2, phi_c, t_c)
                h_0 = self.strain(False, m1, m2, chi1, chi2, phi_0, t_c)
                self.assertLess(np.max(np.abs(h_0 - h_c)) / np.max(np.abs(h_c)), 1e-10)
                # control: the coalescence phase taken as the waveform_t0 phase is another waveform
                h_wrong = self.strain(False, m1, m2, chi1, chi2, phi_c, t_c)
                self.assertGreater(np.max(np.abs(h_wrong - h_c)) / np.max(np.abs(h_c)), 1e-2)

    def test_round_trip_and_merger_time_offset(self):
        m1, m2, chi1, chi2, t_c = SOURCES[0]
        for t in (-3e5, 0.0, 150.0):
            with self.subTest(t=t):
                there = mbhb_phase_at_time(m1, m2, chi1, chi2, 2.0, t_ref=t_c, t=t, merger_time=t_c)
                back = mbhb_phase_at_time(m1, m2, chi1, chi2, there, t_ref=t, t=t_c, merger_time=t_c)
                self.assertLess(abs(np.angle(np.exp(1j * (back - 2.0)))), 1e-10)
                # only t - merger_time and t_ref - merger_time matter
                relative = mbhb_phase_at_time(m1, m2, chi1, chi2, 2.0, t_ref=0.0, t=t - t_c)
                self.assertAlmostEqual(np.exp(1j * relative), np.exp(1j * there), places=10)
        self.assertAlmostEqual(mbhb_phase_at_time(m1, m2, chi1, chi2, 2.0, t_ref=-1e4, t=-1e4), 2.0, places=12)

    def test_arrays_broadcast(self):
        m1 = np.array([[2e6], [5e5]])
        phi_c = np.linspace(0.0, 6.0, 3)
        out = mbhb_phase_at_time(m1, 4e5, 0.1, -0.1, phi_c, t_ref=0.0, t=-2e5)
        self.assertEqual(out.shape, (2, 3))
        for i in range(2):
            for j in range(3):
                one = mbhb_phase_at_time(float(m1[i, 0]), 4e5, 0.1, -0.1, float(phi_c[j]), t_ref=0.0, t=-2e5)
                self.assertAlmostEqual(out[i, j], one, places=12)
        self.assertTrue(np.all((out >= 0.0) & (out < 2 * np.pi)))


if __name__ == "__main__":
    unittest.main()

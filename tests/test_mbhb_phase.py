"""``sources.utils.mbhb_phase_at_time``: the phentax reference phase moved to another reference time.

The check is on the strain: the waveform the lisatools PhenomTHM wrapper builds from the coalescence phase
(``use_coalescence_time=True``) must equal the one it builds, with ``use_coalescence_time=False``, from the phase
the utility gives at ``waveform_t0``. The postprocessing writes that phase for runs that sample the coalescence
phase (``SubmissionWriter._mbh_output_corrections``). The numerics run on JAX's CPU device whatever cards are visible (no GPU
memory is preallocated); the test is about the phase, not the card.
"""

import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import unittest
from types import SimpleNamespace

import numpy as np

try:
    import phentax  # noqa: F401

    from lisatools.sources.bbh.waveform import (
        PhenomTHMTDIOnFlyWaveform, PhenomTHMTDIWaveform, PhenomTHMWaveformBase,
    )
except ImportError:
    PhenomTHMWaveformBase = None

from lisatools.globalfit.postprocessing import (
    PARAMETER_INFO_REGISTRY, SourceMetadata, SubmissionWriter, _build_leaf_samples_dict,
)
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
class _PhenomTHM(unittest.TestCase):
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

    def assertSameStrain(self, h, reference):
        self.assertLess(np.max(np.abs(h - reference)) / np.max(np.abs(reference)), 1e-10)


class MBHBPhaseAtTimeTest(_PhenomTHM):
    def test_coalescence_phase_to_the_waveform_t0_phase_keeps_the_strain(self):
        phi_c = 1.0
        for m1, m2, chi1, chi2, t_c in SOURCES:
            with self.subTest(m1=m1, m2=m2):
                phi_0 = mbhb_phase_at_time(m1, m2, chi1, chi2, phi_c, t_ref=t_c, t=0.0, merger_time=t_c)
                self.assertIsInstance(phi_0, float)
                self.assertTrue(0.0 <= phi_0 < 2 * np.pi)
                h_c = self.strain(True, m1, m2, chi1, chi2, phi_c, t_c)
                h_0 = self.strain(False, m1, m2, chi1, chi2, phi_0, t_c)
                self.assertSameStrain(h_0, h_c)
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


class MBHBPostprocessingPhaseTest(_PhenomTHM):
    """``SubmissionWriter._mbh_output_corrections`` on one leaf, through ``_build_leaf_samples_dict``."""

    NAMES = [info.l3c_name for info in PARAMETER_INFO_REGISTRY["mbh"].values()]
    # the transformed samples as the writer gets them (distance in Mpc), the last one an unused (NaN) sample
    ROWS = np.array([
        [2e6, 1e6, 0.3, -0.2, 1e4, 1.0, 0.7, 0.3, 1.0, 0.2, 4e5],
        [8e6, 7.9e6, 0.0, 0.0, 2e4, 5.5, 1.1, 2.0, 4.0, -0.5, 1.2e5],
        [np.nan] * 11,
    ])

    def written(self, waveform_model="PhenomTHMTDIWaveform", **config):
        writer = object.__new__(SubmissionWriter)
        metadata = SourceMetadata(
            source_type="MBHB", frequency_ranges=[], waveform_model=waveform_model, waveform_model_code_link="",
            waveform_model_config=config, t_0=0.0, t_init=0.0,
        )
        writer._curr = SimpleNamespace(source_metadata={"mbh": metadata})
        return _build_leaf_samples_dict(
            self.ROWS[:, None, :], self.NAMES, leaf=0, branch="mbh", log_prior=np.zeros(3),
            log_likelihood=np.zeros(3), extra_corrections=writer._run_output_corrections("mbh"),
        )

    def test_the_written_phase_is_the_phase_at_t_init(self):
        out = self.written(use_coalescence_time=True)
        phase = out["phase_at_reference_time"]
        self.assertTrue(np.isnan(phase[2]))
        for row, written in zip(self.ROWS[:2], phase[:2]):
            m1, m2, s1, s2, _distance, phi_c, *_sky, t_c = row
            self.assertNotAlmostEqual(written, phi_c)
            # the waveform that takes the phase at waveform_t0 gives the sampled (coalescence-phase) waveform
            self.assertSameStrain(self.strain(False, m1, m2, s1, s2, written, t_c), self.strain(True, m1, m2, s1, s2, phi_c, t_c))
        # the other columns as without the correction (distance to Gpc by the registry)
        unchanged = self.written()
        for name in self.NAMES:
            if name != "phase_at_reference_time":
                np.testing.assert_array_equal(out[name], unchanged[name])
        np.testing.assert_array_equal(out["luminosity_distance"], self.ROWS[:, 4] * 1e-3)

    def test_runs_without_the_coalescence_phase_write_it_as_sampled(self):
        cases = {
            "the class default (False)": ("PhenomTHMTDIWaveform", {}),
            "a reference frequency": ("PhenomTHMTDIWaveform", {"use_coalescence_time": True, "use_reference_time": False}),
            "not a PhenomTHM waveform": ("BBHSNRWaveform", {"use_coalescence_time": True}),
            "an unknown waveform": ("test", {"use_coalescence_time": True}),
        }
        for what, (model, config) in cases.items():
            with self.subTest(what):
                np.testing.assert_array_equal(self.written(model, **config)["phase_at_reference_time"], self.ROWS[:, 5])

    def test_phase_at_coalescence_takes_the_class_defaults(self):
        self.assertFalse(PhenomTHMTDIWaveform.phase_at_coalescence({}))
        self.assertFalse(PhenomTHMTDIOnFlyWaveform.phase_at_coalescence({}))
        self.assertTrue(PhenomTHMWaveformBase.phase_at_coalescence({}))
        self.assertTrue(PhenomTHMTDIWaveform.phase_at_coalescence({"use_coalescence_time": True}))
        self.assertFalse(PhenomTHMTDIWaveform.phase_at_coalescence({"use_coalescence_time": True, "use_reference_time": False}))


if __name__ == "__main__":
    unittest.main()

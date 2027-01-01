"""The EMRI wrappers of a process share one generator of FastEMRIWaveforms (5 GB each)."""

import unittest
from types import SimpleNamespace
from unittest import mock

from lisatools.detector import EqualArmlengthOrbits
from lisatools.response.tdiconfig import TDIConfig
from lisatools.sources.emri import response


class SharedGenerator(unittest.TestCase):
    def setUp(self):
        for name in ("_EMRI_WAVE_GEN_CACHE", "_FEW_GENERATOR_CACHE"):
            patch = mock.patch.dict(getattr(response, name), clear=True)
            patch.start()
            self.addCleanup(patch.stop)
        self.built = []

        def build_generator(**options):
            options["inspiral_kwargs"]["err"] = 1e-11       # FEW 2 does this to its dict
            self.built.append(options)
            return SimpleNamespace(**options)

        patch = mock.patch.object(response, "build_generator", build_generator)
        patch.start()
        self.addCleanup(patch.stop)
        self.orbits = [EqualArmlengthOrbits(force_backend="cpu", frame="icrs", dt=6000.0,
                                            linear_interp_setup=False) for _ in range(2)]

    def wrapper(self, i=0, **kwargs):
        return response.get_emri_response_wrapper(
            Tobs=5e5, dt=10.0, t_start=1e4, tdi_config=TDIConfig("2nd generation", force_backend="cpu"),
            orbits=self.orbits[i], force_backend="cpu", **kwargs)

    def test_one_for_all_orbits(self):
        a, b = self.wrapper(0), self.wrapper(1)
        self.assertIsNot(a, b)
        self.assertIs(a.waveform_gen, b.waveform_gen)
        self.assertEqual(len(self.built), 1)
        self.assertNotIn("err", response.EMRI_INSPIRAL_KWARGS)

    def test_another_one_for_other_options(self):
        self.wrapper(0)
        self.wrapper(1, inspiral_kwargs={**response.EMRI_INSPIRAL_KWARGS, "err": 1e-10})
        self.assertEqual(len(self.built), 2)


if __name__ == "__main__":
    unittest.main()

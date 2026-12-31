"""Orbits of the user, without a second copy for the GPU: ``orbits=`` alone."""

import tempfile
import types
import unittest

import numpy as np

from lisatools.detector import EqualArmlengthOrbits
from lisatools.globalfit.engine import GeneralSetup
from lisatools.globalfit.singlewalker import SingleWalkerTestGlobalFit
from lisatools.globalfit.stock import erebor
from lisatools.globalfit.stock.erebor.injections import UserDataProcessor

DATA = np.random.default_rng(2).normal(size=(3, 64 * 32))


def make_orbits(armlength):
    return EqualArmlengthOrbits(armlength=armlength, force_backend="cpu", linear_interp_setup=False, dt=600.0)


class UserOrbitsTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.orbits = make_orbits(2.4e9)
        self.settings = dict(nf=64, nt=32, dt=5.0, min_freq=3e-3, max_freq=None, make_diagnostic_plots=False,
                             file_store_dir=folder.name, use_gpu=False)

    def check(self, general):
        self.assertEqual(general.orbits.armlength, 2.4e9)
        self.assertIs(general.gpu_orbits, general.orbits)

    def test_as_a_setting(self):
        for make in (erebor.blank, SingleWalkerTestGlobalFit):
            with self.subTest(make):
                self.check(make(orbits=self.orbits, **self.settings).build_general())

    def test_together_with_the_data(self):
        self.check(erebor.blank(
            data_processor_class=UserDataProcessor,
            processor_init_kwargs=dict(data=DATA, dt=5.0, orbits=self.orbits, verbose=False),
            **self.settings).build_general())

    def test_a_second_copy_is_kept(self):
        general = erebor.blank(orbits=self.orbits, gpu_orbits=make_orbits(2.3e9), **self.settings).build_general()
        self.assertEqual((general.orbits.armlength, general.gpu_orbits.armlength), (2.4e9, 2.3e9))

    def test_a_gpu_run_needs_the_second_copy(self):
        run = types.SimpleNamespace(orbits=self.orbits, gpu_orbits=None, gpus=[0])
        with self.assertRaisesRegex(ValueError, "without general.gpu_orbits: set that one too"):
            GeneralSetup.init_orbit_information(run)


if __name__ == "__main__":
    unittest.main()

"""Continuing a run with another number of walkers, temperatures or places is refused, with both numbers."""

import hashlib
import tempfile
import unittest

from eryn.priors import UniformDistribution
from lisatools.globalfit.stock import erebor
from tests._orbits import small_orbits


class StoreShapeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory(prefix="gf_shape_")
        cls.addClassCleanup(folder.cleanup)
        cls.folder = folder.name
        for _ in cls.fit().sample(iterations=1):
            pass

    @classmethod
    def fit(cls, nwalkers=4):
        fit = erebor.noise_only_lite(data_mode="synthetic", nwalkers=nwalkers, file_store_dir=cls.folder,
                                     make_diagnostic_plots=False)
        fit.general.orbits = fit.general.gpu_orbits = small_orbits()
        return fit

    def refused(self, fit):
        fit.build()
        with open(fit.general_info.main_file_path, "rb") as store:
            before = hashlib.sha256(store.read()).hexdigest()
        with self.assertRaises(ValueError) as caught:
            fit.prepare()
        with open(fit.general_info.main_file_path, "rb") as store:
            self.assertEqual(hashlib.sha256(store.read()).hexdigest(), before)
        return str(caught.exception)

    def test_walkers(self):
        for number in (2, 6):
            with self.subTest(number):
                self.assertRegex(self.refused(self.fit(nwalkers=number)),
                                 rf"made with 4 walkers, and this run has {number} .*NWALKERS.*new store")

    def test_temperatures_and_places(self):
        fit = self.fit()
        fit.psd.ntemps, fit.galfor.nleaves_max = 3, 2
        message = self.refused(fit)
        self.assertRegex(message, r"2 temperatures for 'psd', and this run has 3 \(psd\.ntemps\)")
        self.assertRegex(message, r"1 places for sources for 'galfor', and this run has 2 \(galfor\.nleaves_max\)")

    def test_temperatures_of_a_source_of_your_own(self):
        """A blank fit has one ladder for everything."""
        with tempfile.TemporaryDirectory(prefix="gf_shape_") as folder:
            def fit(ntemps):
                fit = erebor.blank(nwalkers=2, ntemps=ntemps, nt=32, file_store_dir=folder,
                                   make_diagnostic_plots=False)
                fit.general.orbits = fit.general.gpu_orbits = small_orbits()
                return fit

            for _ in fit(2).sample(iterations=1):
                pass
            self.assertRegex(self.refused(fit(3)), r"2 temperatures, and this run has 3 \(general\.ntemps")

    def test_kinds_of_sources(self):
        fit = self.fit()
        fit.remove_branch("galfor")
        self.assertRegex(self.refused(fit), "the branch 'galfor', and this run has none.*new store")
        fit = self.fit()
        fit.add_branch("mine", ndim=1, priors={0: UniformDistribution(0.0, 1.0)}, moves=[lambda model, state: state])
        self.assertRegex(self.refused(fit), "no branch 'mine', and this run has one")

    def test_the_same_numbers_go_on(self):
        self.assertEqual(len(list(self.fit().sample(iterations=1))), 1)


if __name__ == "__main__":
    unittest.main()

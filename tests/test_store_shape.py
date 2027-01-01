"""Continuing a run is refused with another number of walkers, temperatures or places, with both numbers,
and with a foreground that the prior does not allow."""

import hashlib
import os
import shutil
import tempfile
import unittest
from unittest import mock

import h5py
import numpy as np

from eryn.priors import UniformDistribution
from lisatools.globalfit.stock import erebor
from tests._orbits import small_orbits
from tests.test_vgb_public_table import invented_table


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

    def test_a_foreground_outside_the_prior(self):
        """The limits are narrower than those of the store. One hot walker is enough."""
        with tempfile.TemporaryDirectory(prefix="gf_shape_") as folder:
            shutil.copytree(self.folder, folder, dirs_exist_ok=True)

            def fit():
                fit = self.fit()
                fit.general.file_store_dir = folder
                return fit

            first = fit()
            first.build()
            with h5py.File(first.general_info.main_file_path, "a") as store:
                store["global_fit/sub_backend/galfor/chain"][-1, :, :, 0, 4] = np.log10(2e-3)
                store["global_fit/sub_backend/galfor/chain"][-1, -1, 2, 0, 4] = np.log10(3.4e-4)
            with mock.patch.dict(os.environ, GALFOR_F2_PRIOR="0.8e-3,1e-2"):
                message = self.refused(fit())
            self.assertRegex(message, r"1 of the 8 positions .* outside the limits of the prior")
            self.assertIn("GALFOR_F2_PRIOR", message)
            fit().prepare()

    def test_kinds_of_sources(self):
        fit = self.fit()
        fit.remove_branch("galfor")
        self.assertRegex(self.refused(fit), "the branch 'galfor', and this run has none.*new store")
        fit = self.fit()
        fit.add_branch("mine", ndim=1, priors={0: UniformDistribution(0.0, 1.0)}, moves=[lambda model, state: state])
        self.assertRegex(self.refused(fit), "no branch 'mine', and this run has one")

    def test_the_reason_comes_before_the_numbers(self):
        """A store of the layout before December 2026 cannot be continued with its old numbers either."""
        with tempfile.TemporaryDirectory(prefix="gf_shape_") as folder:
            def fit():
                fit = self.fit()
                fit.general.file_store_dir = folder
                return fit

            old = fit()
            for _ in old.sample(iterations=1):
                pass
            with h5py.File(old.general_info.main_file_path, "a") as store:
                store["global_fit"].attrs["ntemps"] = 10          # all temperatures in the main chain
                del store["global_fit"].attrs["gf_format_version"]
            message = self.refused(fit())
        self.assertIn("cannot resume old-layout files", message)
        self.assertNotIn("NTEMPS", message)

    def test_another_table_of_verification_binaries(self):
        """It has another number of binaries, and the table is what has to be set back."""
        with tempfile.TemporaryDirectory(prefix="gf_shape_") as folder:
            def fit(table):
                fit = erebor.vgb_lite(data_mode="synthetic", nwalkers=2, file_store_dir=folder,
                                      mojito_data_path=folder, make_diagnostic_plots=False)
                fit.vgb.table = table
                fit.general.orbits = fit.general.gpu_orbits = small_orbits()
                return fit

            invented_table(folder, n=3)
            for _ in fit("mojito").sample(iterations=1):
                pass
            message = self.refused(fit("public"))
        self.assertRegex(message, "made with other verification binaries.*MOJITO_DATA_PATH")
        self.assertNotIn("nleaves_max", message)

    def test_the_same_numbers_go_on(self):
        self.assertEqual(len(list(self.fit().sample(iterations=1))), 1)


if __name__ == "__main__":
    unittest.main()

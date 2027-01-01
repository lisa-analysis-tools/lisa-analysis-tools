"""The ready-made fits move the chirp masses of their galactic binaries.

Distance, chirp mass and the ratio of the frequency derivative change together along
a line on which the template stays the same. The in-model steps leave this direction
to a move of its own, and until January 2027 only the recipe of the long runs had
that move: in a ready-made fit every binary kept the chirp mass it started with, and
the distance was far too certain.
"""

import os
import shutil
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

from lisatools.globalfit import Move, Recipe, Stage
from lisatools.globalfit.recipe import check_ridge_move

WITH_RIDGE = SimpleNamespace(
    fdot_astro_ratio_max=5.0,
    transform=SimpleNamespace(input_basis=["dist", "f0", "Mc", "fdot_astro_ratio"]))
WITHOUT = SimpleNamespace(
    fdot_astro_ratio_max=5.0, transform=SimpleNamespace(input_basis=["lnA", "f0", "fdot"]))


class RecipeTest(unittest.TestCase):

    def test_ready_made_fits_have_the_move(self):
        from lisatools.globalfit.stock import erebor

        for name in ("gb_no_fg", "gb_no_fg_lite", "vgb", "vgb_lite", "all_sources", "all_sources_lite"):
            fit = erebor.get_stock(name, data_mode="synthetic")
            names = fit.recipe.move_names()
            for branch, last in (("gb", "rj_fstat_pe"), ("vgb", "vgb_pe")):
                if branch in fit.branches:
                    with self.subTest(fit=name, branch=branch):
                        self.assertIn(f"{branch}_ridge_gibbs", names)
                        self.assertGreater(names.index(f"{branch}_ridge_gibbs"), names.index(last))

    def _recipe(self, *names):
        return Recipe([Stage("search", kind="search", moves=[Move(n, branch="gb") for n in names]),
                       Stage("gb_pe", kind="pe", moves=[Move(n, branch="gb") for n in names])])

    def test_left_out_where_there_is_no_ridge(self):
        recipe = self._recipe("rj_fstat_pe", "gb_ridge_gibbs")
        check_ridge_move(recipe, WITHOUT, "gb_ridge_gibbs")
        self.assertEqual(recipe.move_names(), ["rj_fstat_pe"] * 2)
        recipe = self._recipe("rj_fstat_pe", "gb_ridge_gibbs")
        with mock.patch.dict(os.environ, GB_RIDGE_GIBBS="0"):
            check_ridge_move(recipe, WITH_RIDGE, "gb_ridge_gibbs")
        self.assertEqual(recipe.move_names(), ["rj_fstat_pe"] * 2)

    def test_a_recipe_without_it_gets_a_warning_and_no_move(self):
        recipe = self._recipe("rj_fstat_pe")
        with self.assertLogs("lisatools.globalfit.recipe", level="WARNING") as log:
            check_ridge_move(recipe, WITH_RIDGE, "gb_ridge_gibbs")
        self.assertIn("gb_ridge_gibbs", log.output[0])
        self.assertEqual(recipe.move_names(), ["rj_fstat_pe"] * 2)


class VerificationBinariesTest(unittest.TestCase):

    def setUp(self):
        self.folder = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.folder, True)

    def test_chirp_masses_leave_their_start(self):
        """All walkers start within 1e-5 of the true chirp mass. Two weeks of data do not measure it."""
        from lisatools.globalfit.stock import erebor

        fit = erebor.vgb_lite(data_mode="synthetic", num_iterations=4, file_store_dir=self.folder,
                              make_diagnostic_plots=False)
        fit.vgb.num_repeat_proposals = 1
        rows = [np.array(state.branches["vgb"].coords[0]) for _, state in fit.sample(store=False)]
        column = list(fit.source_info["vgb"].transform.input_basis).index("Mc")
        spread = np.ptp(np.array(rows)[..., column], axis=(0, 1))      # of iterations and walkers
        self.assertGreater(spread.min(), 1e-3)
        self.assertGreater(np.median(spread), 0.1)


if __name__ == "__main__":
    unittest.main()

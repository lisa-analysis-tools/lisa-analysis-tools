"""Every source of a ready-made fit is sampled, and a recipe that leaves something out says so.

A stage of kind ``pe`` never ends. ``erebor.all_sources`` had the verification binaries in a stage
after one, so they never moved.
"""

import tempfile
import unittest

from lisatools.globalfit import Move, Stage
from lisatools.globalfit.recipe import logger
from lisatools.globalfit.stock import erebor
from tests._orbits import small_orbits


def do_nothing(model, state):
    return state, None


class ReadyMadeFitsTest(unittest.TestCase):
    def test_every_branch_has_a_move_that_runs(self):
        for name in erebor.__stock_globalfit_options__:
            fit = erebor.get_stock(name)
            kinds = [stage.kind for stage in fit.recipe.stages]
            with self.subTest(name):
                self.assertNotIn("pe", kinds[:-1])
                moved = {move.branch for stage in fit.recipe.stages for move in stage.moves}
                self.assertEqual(moved, set(fit.branches))

    def test_the_long_runs_sample_them_in_the_same_stage(self):
        moves = erebor.get_stock("all_sources").recipe.stages[0].move_names()
        self.assertIn("vgb_pe", moves)


class WarningTest(unittest.TestCase):
    """What a fit says when its recipe is set up, before the first step."""

    def warnings(self, change):
        folder = tempfile.TemporaryDirectory(prefix="gf_reach_")
        self.addCleanup(folder.cleanup)
        fit = erebor.noise_only_lite(data_mode="synthetic", nwalkers=2, file_store_dir=folder.name,
                                     make_diagnostic_plots=False)
        fit.general.orbits = fit.general.gpu_orbits = small_orbits()
        change(fit)
        with self.assertLogs(logger, level="WARNING") as caught:
            logger.warning("so that there is one")
            fit.prepare()
        return [record.getMessage() for record in caught.records[1:]]

    def test_a_search_and_then_an_estimation(self):
        def change(fit):
            fit.recipe.add_stage(Stage("search", kind="search", moves=[Move("psd_search", branch="psd")]),
                                 before="noise_pe")

        self.assertEqual(self.warnings(change), [])

    def test_a_stage_after_one_that_never_ends(self):
        def change(fit):
            fit.pop_move("galfor_pe")
            fit.recipe.add_stage(Stage("late", kind="pe", moves=[Move("galfor_pe", branch="galfor")]))

        late, still = self.warnings(change)
        self.assertRegex(late, r"\['late'\] never run.*'noise_pe'.*does not end")
        self.assertRegex(still, r"No operator samples \['galfor'\].*starting point")

    def test_a_branch_without_a_move(self):
        (still,) = self.warnings(lambda fit: fit.pop_move("galfor_pe"))
        self.assertRegex(still, r"No operator samples \['galfor'\]")

    def test_a_move_that_does_not_say_what_it_samples(self):
        def change(fit):
            fit.pop_move("galfor_pe")
            fit.add_move(do_nothing)

        self.assertEqual(self.warnings(change), [])


if __name__ == "__main__":
    unittest.main()

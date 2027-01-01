"""``num_prop_repeats`` of the noise is the number of steps that are made, and the one in the store.

Without a GPU the noise moves used to make 5 steps whatever the setting said.
"""

import tempfile
import unittest
from types import SimpleNamespace

import lisatools
from lisatools.globalfit import Move, Stage
from lisatools.globalfit.moves.globalfitmove import MaxLogLCombineMove
from lisatools.globalfit.run_record import _steps
from lisatools.globalfit.stock import erebor
from tests._orbits import small_orbits

WALKERS, ITERATIONS = 2, 2


class NoiseStepsTest(unittest.TestCase):
    def run_fit(self, change):
        folder = tempfile.TemporaryDirectory(prefix="gf_steps_")
        self.addCleanup(folder.cleanup)
        fit = erebor.noise_only_lite(data_mode="synthetic", nwalkers=WALKERS, file_store_dir=folder.name,
                                     make_diagnostic_plots=False)
        fit.general.orbits = fit.general.gpu_orbits = small_orbits()
        change(fit)
        for _ in fit.sample(iterations=ITERATIONS):
            pass
        store = lisatools.open_store(fit.general_info.main_file_path)
        made = {name: int(store[name].acceptance()["in_model_proposed"].iloc[0]) // (WALKERS * ITERATIONS)
                for name in ("psd", "galfor")}
        return made, store.settings()

    def test_the_setting(self):
        def change(fit):
            fit.psd.num_prop_repeats, fit.galfor.num_prop_repeats = 3, 8

        made, settings = self.run_fit(change)
        self.assertEqual(made, {"psd": 3, "galfor": 8})
        self.assertEqual({name: settings["branches"][name]["num_prop_repeats"] for name in made}, made)
        self.assertEqual(settings["recipe"][0]["steps"], {"psd_pe": 3, "galfor_pe": 8})

    def test_a_number_that_the_stage_declares(self):
        """As in the estimation of the long runs (``PE_INMODEL_REPEATS``)."""
        def change(fit):
            fit.psd.num_prop_repeats = 3
            fit.recipe.stages[0].step_kwargs["pe_repeats"] = {"psd": 7}

        made, settings = self.run_fit(change)
        self.assertEqual(made, {"psd": 7, "galfor": 5})
        self.assertEqual(settings["recipe"][0]["steps"], {"psd_pe": 7, "galfor_pe": 5})

    def test_a_search_repeats_them(self):
        """Until the likelihood does not improve any more: the store has the steps of one repetition."""
        def change(fit):
            fit.psd.num_prop_repeats = 3
            fit.recipe.add_stage(Stage("noise_search", kind="search", moves=[Move("psd_search", branch="psd")]),
                                 before="noise_pe")

        made, settings = self.run_fit(change)
        search, estimation = settings["recipe"]
        self.assertNotIn("steps", search)
        self.assertEqual(search["steps_per_repetition"], {"psd_search": 3})
        self.assertEqual(estimation["steps"], {"psd_pe": 3, "galfor_pe": 5})
        self.assertGreater(made["psd"], 2 * 3)          # many repetitions in one of the two iterations

    def test_a_search_over_several_moves(self):
        """As in the long runs: one search goes round over moves that make one pass each."""
        def move(name):
            return SimpleNamespace(gf_move_name=f"{name}_pe", branch_name=name, num_repeats=10)

        joint = MaxLogLCombineMove.__new__(MaxLogLCombineMove)
        joint.moves = [move("psd"), move("galfor")]
        step = SimpleNamespace(moves=[SimpleNamespace(moves=[move("mbh"), joint])])
        recipe = SimpleNamespace(recipe=[{"name": "source_search", "adjust": step}])
        self.assertEqual(_steps(recipe, SimpleNamespace(name="source_search")), {
            "steps": {"mbh_pe": 10}, "steps_per_repetition": {"psd_pe": 10, "galfor_pe": 10}})


if __name__ == "__main__":
    unittest.main()

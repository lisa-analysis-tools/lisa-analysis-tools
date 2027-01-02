"""Trial, not for merging: branch_view and residual= with the real waveforms of all_sources_lite."""
import os
import tempfile
import time
import unittest

import numpy as np

from lisatools.globalfit import branch_view
from lisatools.globalfit.branchview import _open_work, check_residual
from lisatools.globalfit.stock import erebor

NAMES = ["mbh", "emri", "sobbh"]


def one_after_the_other(model, state):
    for name in NAMES:
        view = branch_view(model, state, name)
        for w in view.walkers:
            for i, old in enumerate(view.coords(w)):
                with view.conditional_residual(w, source=i):
                    now, moved = view.log_like(w, old, source=i), view.log_like(w, old * (1 + 1e-9), source=i)
                    view.commit(w, old * (1 + 1e-9), source=i)
                print(f"{name} walker {w} source {i}: log-likelihood {now:.6f}, moved {moved:.6f}", flush=True)
    return state, None


def together(model, state):
    for name in NAMES:
        own = model.own_sources[name]
        print("together", name, own.tolist(), flush=True)
        state.branches[name].coords[0][own] *= 1 - 1e-9
    return state, None


def deviation(model, state):
    try:
        check_residual(model.analysis_container_arr, state)
        return "no difference"
    except ValueError as error:
        return str(error)


class Trial(unittest.TestCase):
    def make_fit(self, folder):
        fit = erebor.all_sources_lite(data_mode="synthetic", file_store_dir=folder, nwalkers=2,
                                      make_diagnostic_plots=False)
        for name in ("gb", "vgb", "galfor"):
            fit.remove_branch(name)
        print(fit.list_operators(), flush=True)
        return fit

    def test_my_operators(self):
        os.environ["GF_RESIDUAL_CHECK"] = "1"
        self.addCleanup(os.environ.pop, "GF_RESIDUAL_CHECK")
        with tempfile.TemporaryDirectory() as folder:
            fit = self.make_fit(folder)
            stage = fit.recipe.stages[0].name
            for name in list(fit.recipe.operator_names()):
                fit.pop_operator(name)
            fit.add_operator(one_after_the_other, branch="mbh", stage=stage)
            fit.add_operator(together, residual=NAMES, stage=stage)
            run = fit.prepare()
            print("at the start:", run.state.log_like[0], deviation(run.model, run.state), flush=True)
            for model, state in run.sample(iterations=2):
                print("log-likelihood", state.log_like[0], deviation(model, state), flush=True)
                for name in NAMES:
                    state.sub_states[name].check_cold_row(state, name)

    def test_beside_the_ready_made_ones(self):
        with tempfile.TemporaryDirectory() as folder:
            fit = self.make_fit(folder)
            stage = fit.recipe.stages[0].name
            fit.add_operator(together, residual=NAMES, stage=stage)
            run = fit.prepare()
            print("at the start:", run.state.log_like[0], deviation(run.model, run.state), flush=True)
            for model, state in run.sample(iterations=3):
                print(time.strftime("%X"), "log-likelihood", state.log_like[0], deviation(model, state), flush=True)


if __name__ == "__main__":
    unittest.main()

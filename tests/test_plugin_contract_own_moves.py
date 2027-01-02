"""Our own operators keep the rules that we ask of a plug-in: the checks of lisatools.testing on them.

``KNOWN`` holds what the checks found and what is not repaired. Take a line out with the repair.
What the checks find in operators with planted defects is in test_plugin_contract.py, and the operators of galactic
binaries, which take longer, are in test_plugin_contract_binaries.py.
"""

import importlib.util
import pathlib
import unittest

import numpy as np
from eryn.moves import Move as ErynMove
from eryn.moves import StretchMove
from eryn.priors import UniformDistribution
from eryn.utils import TransformContainer

from lisatools.domains import TDSettings, TDSignal
from lisatools.globalfit import Operator, branch_view
from lisatools.globalfit.hdfbackend import PerLeafLadderHDFBackend
from lisatools.globalfit.moves import GlobalFitOperator, SliceMove
from lisatools.globalfit.recipe import SingleSourcePEBuilder
from lisatools.globalfit.state import PerLeafLadderState
from lisatools.globalfit.stock import erebor
from lisatools.testing import ContractError, check_branch, check_operator
from tests._line_fit import PRIORS, TRUTH, blank_fit, line_template

ROOT = pathlib.Path(__file__).resolve().parents[1]
LINE = dict(ndim=2, priors=PRIORS, signal_gen=line_template, injection=TRUTH[None, :])

#: (operator, rule) -> what breaks it. After a restart these chains go on differently from how they would have gone
#: on. Both are samples of the same posterior.
KNOWN = {
    ("line_slice", "restart"): "it measures the width of the prior with 1000 random draws whenever it is set up",
    ("galfor_pe", "restart"): "its table of step sizes is made at every tenth step, and again at the start; with "
                              "eigen_refresh_every=1 the rule holds",
    ("source", "restart"): "the clock that slows the adaptation of its temperatures is not stored, and starts again "
                           "at zero; with the clock set by hand the rule holds",
    ("rj_fstat_pe", "restart"): "its proposals draw random numbers of their own: two starts from the same file "
                                "differ, also with general.random_seed",
    ("vgb_pe", "restart"): "by reading, not tried: the information matrices of its steps are kept in memory and "
                           "made again at the start",
}


class OwnMoves(unittest.TestCase):
    def check(self, operator, branch, not_run, **kwargs):
        """Nothing fails that is not known, and nothing is left out that is not named here."""
        name = operator if isinstance(operator, str) else operator.name if hasattr(operator, "name") else operator.__name__
        try:
            report = check_operator(operator, branch, **kwargs)
        except ContractError as error:
            report = error.report
        print(report, flush=True)
        known = {rule for who, rule in KNOWN if who == name}
        self.assertLessEqual(set(report.failed()), known, str(report))
        self.assertEqual(set(report.not_run()), set(not_run), str(report))


class OwnMovesTest(OwnMoves):
    def test_the_default_operator(self):
        self.check(SliceMove("line"), "line", ["walkers", "ranks"], fit=blank_fit("unused"), reads_other_walkers=True,
                   **LINE)

    def test_the_samplers_of_the_page(self):
        """The function and the full operator of the page "Three ways in", on its grid."""
        spec = importlib.util.spec_from_file_location("run_pages", ROOT / "docs/run_pages.py")
        run_pages = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(run_pages)
        names = {"__name__": "page"}
        for _, code, _ in run_pages.blocks(str(ROOT / "docs/source/howto/three_ways_in.md")):
            if "fit = make_fit(" in code:  # a run; what is above it in the block is a definition
                code = code.split("fit = make_fit(")[0]
            if "make_fit(" not in code or "def make_fit" in code:
                exec(code, names)
            if "MetropolisOperator" in names:
                break
        branch = dict(ndim=2, priors=names["PRIORS"], signal_gen=names["line_template"],
                      injection=names["TRUTH"][None, :])
        self.check(names["metropolis"], "line", ["ranks"], starts=100, **branch)
        self.check(names["MetropolisOperator"]("full", repeats=2), "line", ["ranks"], starts=50, **branch)

    def test_the_move_of_single_sources(self):
        """The operator behind massive black holes, EMRIs and stellar-mass binaries, with our sine wave."""
        class LineState(PerLeafLadderState):
            branch_name, leaf_count_name = "line", "num_lines"
            dim_attr_names = ("num_lines", "ntemps", "nwalkers", "nleaves_max", "ndim")

        class LineBackend(PerLeafLadderHDFBackend):
            state_class = LineState

        class Source(Operator):
            def setup(self, ctx):
                builder = SingleSourcePEBuilder(
                    branch_name="line", wave_gen=line_template, waveform_gen_kwargs={}, num_repeats=2,
                    inner_moves=[(StretchMove(live_dangerously=True), 1.0)], move_name=self.name)
                return builder.build(None, ctx.curr, ctx.acs, ctx.priors, ctx.state)[1][0]

        same = TransformContainer(input_basis=["a", "f"], output_basis=["a", "f"])
        branch = dict(LINE, transform=same, sub_state=LineState, sub_backend=LineBackend, ntemps=3)
        self.assertTrue(check_branch("line", fit=blank_fit("unused"), **branch).ok)
        self.check(Source("source"), "line", ["walkers", "ranks", "data"], fit=blank_fit("unused"),
                   reads_other_walkers=True, own_templates=True, starts=60, steps=3, **branch)

    def test_the_noise_operators(self):
        def silence(operator):
            operator.compute_psd_rows = lambda walkers, *parameters: np.zeros(len(walkers))

        for name in ("psd", "galfor"):
            with self.subTest(name):
                fit = erebor.noise_only_lite(data_mode="synthetic")
                self.assertTrue(check_branch(name, fit=fit).ok)
                self.check(f"{name}_pe", name, ["walkers", "ranks", "data"], fit=fit, reads_other_walkers=True,
                           silence=silence, starts=100)

    def test_signal_and_noise_in_one_step(self):
        """An operator may change them together. It names both branches, and publishes the noise of each walker."""
        fit = erebor.noise_only_lite(data_mode="synthetic", nf=128, nt=64)
        grid = TDSettings(N=128 * 64, dt=5.0, t0=0.0, force_backend="cpu")
        t = np.arange(grid.N) * 5.0

        def line(log10_amp, f_mhz):
            phase = 2 * np.pi * f_mhz * 1e-3 * t
            return TDSignal(np.stack([10**log10_amp * np.sin(phase + k * 2 * np.pi / 3) for k in range(3)]), grid)

        class Both(GlobalFitOperator, ErynMove):
            def __init__(self, ctx, publish):
                GlobalFitOperator.__init__(self, name="both")
                ErynMove.__init__(self)
                self.info, self.transform, self.publish = ctx.curr.general_info, ctx.curr.source_info["psd"].transform, publish
                self.galfor = ctx.curr.source_info["galfor"].transform

            def propose(self, model, state):
                containers, view, accepted = model.analysis_container_arr, branch_view(model, state, "line"), 0
                new = state.sub_states["psd"].coords
                for w in view.walkers:
                    view.commit(w, view.coords(w)[0] + [1e-3, 1e-4] * model.random.randn(2))
                    new[0, w, 0] *= 1 + 1e-3 * model.random.randn(2)
                    levels = self.transform.both_transforms(new[0, w, 0].copy()) if self.transform else new[0, w, 0]
                    galaxy = self.galfor.both_transforms(state.branches["galfor"].coords[0, w, 0].copy())
                    if self.publish:
                        containers[w].sens_mat = self.info.sensitivity_backend(f"w{w}", levels, galfor_params=galaxy)
                containers.reset_linear_psd_arr()
                state.sub_states["psd"].sync_cold_row(state, "psd")
                state.log_like[:] = containers.likelihood(complex=False)
                return state, np.ones(state.log_like.shape)

        class Entry(Operator):
            publish = True

            def setup(self, ctx):
                return Both(ctx, self.publish)

        class Forgets(Entry):
            publish = False

        branch = dict(ndim=2, signal_gen=line, injection=[[-20.5, 3.0]], priors={
            0: UniformDistribution(-22.0, -19.0), 1: UniformDistribution(2.5, 3.5)})
        kwargs = dict(fit=fit, also_changes=["psd"], samples=False, **branch)
        self.check(Entry("both"), "line", ["ranks", "no data", "data"], **kwargs)
        with self.assertRaisesRegex(ContractError, "noise model of walker"):
            check_operator(Forgets("forgets"), "line", **kwargs)


if __name__ == "__main__":
    unittest.main()

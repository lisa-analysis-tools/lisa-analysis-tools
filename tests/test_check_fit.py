"""``fit.check()`` finds what would stop a run or make it wrong, and leaves nothing behind.

Each test plants one defect and looks for the line of the report that names it. The files of the last
class are run by ``mpiexec`` as well: ``python tests/test_check_fit.py rank CASE FOLDER``.
"""

import hashlib
import io
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest import mock

import numpy as np

from lisatools.cmd import globalfit as command
from lisatools.globalfit import FunctionOperator, Operator, Stage, branch_view, check
from lisatools.globalfit.communication.fakecomm import FakeWorld
from lisatools.globalfit.hdfbackend import GFHDFBackend
from lisatools.globalfit.moves.globalfitmove import GFCombineMove
from lisatools.globalfit.staged.moves import JointMaxLogLSearch
from lisatools.globalfit.stock import erebor
from lisatools.utils import stagetimer
from lisatools.utils.env_register import our_names
from tests._line_fit import PRIORS, TRUTH, blank_fit, line_template
from tests._orbits import small_orbits

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUN_GF_SMOKE = os.environ.get("RUN_GF_SMOKE", "") not in ("", "0")


def metropolis(model, state):
    """A sampler that is right."""
    view = branch_view(model, state, "line")
    for w in view.walkers:
        old = view.coords(w)
        new = old + 1e-4 * model.random.randn(*old.shape)
        with view.conditional_residual(w):
            if view.log_like(w, new) - view.log_like(w, old) > np.log(model.random.rand()):
                view.commit(w, new)
    return state, None


def line_fit(folder, operators=(metropolis,), signal_gen=line_template, **settings):
    fit = blank_fit(folder, **settings)
    fit.add_branch("line", ndim=2, priors=PRIORS, signal_gen=signal_gen, injection=TRUTH, operators=list(operators))
    return fit


def noise_fit(folder, **settings):
    fit = erebor.noise_only_lite(
        data_mode="synthetic", file_store_dir=str(folder), make_diagnostic_plots=False, **settings)
    fit.general.orbits = fit.general.gpu_orbits = small_orbits()
    return fit


def files_below(folder):
    return sorted(os.path.join(at, name) for at, folders, files in os.walk(folder) for name in (*folders, *files))


class Checks(unittest.TestCase):
    """Every test has a folder, and looks at what is in it after the check."""

    def setUp(self):
        place = tempfile.TemporaryDirectory(prefix="gf_check_")
        self.addCleanup(place.cleanup)
        self.place, self.folder = place.name, os.path.join(place.name, "my_run")
        # variables that the machine of the test may have
        clean = mock.patch.dict(os.environ)
        clean.start()
        self.addCleanup(clean.stop)
        for name in our_names() & set(os.environ):
            del os.environ[name]

    def check(self, fit, **options):
        """The report of a check that says nothing, after a look at what it has left behind."""
        before = files_below(self.place)
        report = fit.check(**{"show": None, **options})
        self.assertEqual(files_below(self.place), before)
        return report

    def line_of(self, report, name, status="FAILED"):
        """The text of the lines with this name and status. There has to be one."""
        found = [f.text for f in report.findings if f.check == name and f.status == status]
        self.assertTrue(found, str(report))
        return " ".join(found)


class GoodFitsTest(Checks):
    def test_a_small_fit_passes(self):
        fit, numbers, mode = noise_fit(self.folder), np.random.get_state(), stagetimer.get_mode()
        report = self.check(fit)
        self.assertTrue(report.ok, str(report))
        self.assertEqual([f.status for f in report.findings], ["ok"] * len(report.findings), str(report))
        self.assertEqual(list(dict.fromkeys(f.check for f in report.findings)), [
            "settings", "recipe", "ranks", "files", "memory", "build", "start", "operators", "residuals"])
        self.assertEqual(set(report.seconds["noise_pe"]), {"psd_pe", "galfor_pe"})
        self.assertGreater(min(report.seconds["noise_pe"].values()), 0)
        for text in ("This fit can run", "3 iterations at the pace of noise_pe: about", "The store grows by",
                     "Highest memory"):
            self.assertIn(text, str(report))
        # the fit and the process are as they were
        self.assertFalse(fit.built)
        self.assertEqual([op.name for op in fit.recipe.stages[0].operators], ["psd_pe", "galfor_pe"])
        self.assertEqual(stagetimer.get_mode(), mode)
        self.assertTrue(np.array_equal(np.random.get_state()[1], numbers[1]))
        handlers = [h for name in ("lisatools", "GlobalFit", "GeneralSetup", "py.warnings")
                    for h in __import__("logging").getLogger(name).handlers]
        self.assertFalse([h for h in handlers if "lisatools_check_" in getattr(h, "baseFilename", "")])

    def test_the_lines_come_one_after_the_other(self):
        lines = []
        report = self.check(line_fit(self.folder), show=lines.append)
        self.assertEqual("\n".join(lines), str(report))
        with redirect_stdout(io.StringIO()) as screen:
            line_fit(self.folder).check(level="fast")
        self.assertIn("No problem found so far", screen.getvalue())

    def test_a_fit_with_a_source_of_the_user(self):
        report = self.check(line_fit(self.folder))
        self.assertTrue(report.ok, str(report))
        self.line_of(report, "residuals", "ok")

    def test_the_default_operator(self):
        fit = blank_fit(self.folder)
        fit.add_branch("line", ndim=2, priors=PRIORS, signal_gen=line_template, injection=TRUTH)
        report = self.check(fit)
        self.assertTrue(report.ok, str(report))
        self.assertEqual(len(report.seconds["main"]), 1)
        self.assertFalse(fit.recipe.stages[0].operators if fit.recipe.stages else [])

    def test_the_fast_check_loads_nothing(self):
        with mock.patch.object(type(noise_fit(self.folder)), "build", side_effect=AssertionError("it was built")):
            report = self.check(noise_fit(self.folder), level="fast")
        self.assertTrue(report.ok, str(report))
        self.line_of(report, "build, start, operators", "not checked")

    def test_the_files_can_be_kept(self):
        kept = os.path.join(self.place, "kept")
        for number in (1, 2):           # the second does not go on from the first
            report = line_fit(self.folder).check(show=None, keep=kept)
            self.assertTrue(report.ok, str(report))
            self.assertEqual(len(os.listdir(kept)), number)
        folder = self.line_of(report, "files", "ok").split("stay in ")[1].split()[0]
        self.assertFalse(os.path.exists(self.folder))
        self.assertTrue(any(name.endswith("_testing.h5") for name in files_below(folder)))
        with open(os.path.join(folder, "screen.rank0.log")) as screen:
            self.assertIn("[GF_TIMING]", screen.read())

    def test_several_stages(self):
        """A search runs for one round, and not until it has converged. The first stage alone with ``level="first"``."""
        fit = noise_fit(self.folder)
        fit.recipe.add_stage(Stage("search", kind="search", operators=[Operator("psd_search", branch="psd")]),
                             before="noise_pe")
        report = self.check(fit)
        self.assertEqual(list(report.seconds), ["search", "noise_pe"])
        self.assertRegex(str(report), "A row of search takes about .*, or more: a search goes on until nothing")
        self.assertEqual(list(self.check(fit, level="first").seconds), ["search"])

    def test_a_search_of_the_staged_run(self):
        """It takes up to ten rounds for a row, and one in the check."""
        fit = noise_fit(self.folder)
        search = JointMaxLogLSearch("both", ["psd_pe", "galfor_pe"], branch="psd")
        fit.recipe.add_stage(Stage("search", kind="search", operators=[search]), before="noise_pe")
        report = fit.check(show=None, keep=self.place)
        self.assertTrue(report.ok, str(report))
        (screen,) = [name for name in files_below(self.place) if name.endswith("screen.rank0.log")]
        with open(screen) as file:
            self.assertIn("(1/1 this step", file.read())
        self.assertRegex(str(report), r"search +both +10 ")
        self.assertRegex(str(report), "A row of search takes about .*, or less: a search stops when nothing improves")

    def test_the_fit_can_run_afterwards(self):
        fit = line_fit(self.folder)
        fit.check(show=None)
        fit.general.num_iterations = 2
        fit.run()
        self.assertEqual(fit.backend.iteration, 2)
        with open(os.path.join(fit.general.artifacts_file_dir, "globalfit_run.log")) as log:
            self.assertIn("initial log likelihood", log.read())

    def test_another_level(self):
        with self.assertRaisesRegex(ValueError, "all, first, fast"):
            line_fit(self.folder).check(level="quick")


class SettingsTest(Checks):
    def fast(self, fit):
        return self.check(fit, level="fast")

    def test_a_misspelt_variable(self):
        os.environ["GB_NTEMP"] = "12"
        text = self.line_of(self.fast(line_fit(self.folder)), "settings")
        self.assertIn("GB_NTEMP='12' has no effect", text)
        self.assertIn("GB_NTEMPS", text)

    def test_a_removed_variable(self):
        os.environ["MIDIT_CHECKPOINT"] = "1"
        report = self.fast(line_fit(self.folder))
        self.assertIn("the mid-iteration checkpoint was removed", self.line_of(report, "settings", "warning"))
        self.assertTrue(report.ok)

    def test_a_variable_that_does_not_count(self):
        os.environ.update(NWALKERS="8", EMRI_NTEMPS="3", MAX_FREQ="2e-2")
        text = self.line_of(self.fast(line_fit(self.folder)), "settings", "warning")      # 4 walkers, set in Python
        self.assertIn("NWALKERS='8' does not count: fit.general.nwalkers is 4", text)
        self.assertIn("EMRI_NTEMPS does not count: this fit has no such branch", text)
        self.assertNotIn("MAX_FREQ", text)

    def test_a_setting_that_cannot_be_used(self):
        fit = noise_fit(self.folder)
        fit.general.synthetic_injections = "nonsense"
        self.assertIn("synthetic_injections='nonsense'", self.line_of(self.fast(fit), "settings"))

    def test_a_function_that_cannot_make_the_fit(self):
        def make():
            raise ValueError("REMOVE_BRANCHES entry 'line' is not removable here")

        report = check.check_fit(make, show=None)
        self.assertIn("is not removable here", self.line_of(report, "settings"))
        self.line_of(report, "build, start, operators", "not checked")

    def test_what_a_function_prints_about_the_fit(self):
        def make():
            print("[combined] branches: line")
            print("[combined] WARNING: PSD_FIXED_PARAMS is ignored")
            return line_fit(self.folder)

        report = check.check_fit(make, level="fast", show=None)
        self.assertEqual(self.line_of(report, "settings", "warning"), "PSD_FIXED_PARAMS is ignored")


class RecipeTest(Checks):
    def recipe(self, change, status="FAILED"):
        fit = noise_fit(self.folder)
        change(fit)
        return self.line_of(self.check(fit, level="fast"), "recipe", status)

    def test_a_stage_that_is_never_reached(self):
        late = Stage("late", operators=[Operator("psd_pe", branch="psd")])
        text = self.recipe(lambda fit: fit.recipe.add_stage(late), "warning")
        self.assertIn("late never runs: 'noise_pe' comes before", text)

    def test_a_branch_that_nobody_samples(self):
        self.assertIn("no operator samples galfor", self.recipe(lambda fit: fit.pop_operator("galfor_pe"), "warning"))

    def test_it_cannot_tell(self):
        def change(fit):
            fit.pop_operator("galfor_pe")
            fit.add_operator(metropolis)

        self.assertIn("metropolis do not say", self.recipe(change, "not checked"))

    def test_a_branch_that_is_not_there(self):
        self.assertIn("samples 'gb', which this fit does not have",
                      self.recipe(lambda fit: fit.add_operator("gb_pe", branch="gb")))

    def test_a_stage_without_operators(self):
        self.assertIn("'empty' has no operators",
                      self.recipe(lambda fit: fit.recipe.add_stage(Stage("empty"), before="noise_pe")))

    def test_a_source_without_an_operator(self):
        fit = line_fit(self.folder, operators=[])
        fit.add_operator(metropolis, branch="other")
        text = self.line_of(self.check(fit, level="fast"), "recipe")
        self.assertIn("no operator samples 'line'", text)

    def test_how_often_an_operator_runs(self):
        """The time of a row: an operator that runs in every fifth iteration, or is drawn, counts less."""
        names = ["rj_fstat_pe", "rj_prior_pe", "psd_pe"]
        for options, expected in ((dict(), [1, 1, 0.2]), (dict(random_choice=True), [1 / 3] * 3),
                                  (dict(weighted_cycle=True, move_weights=[1, 1, 2]), [0.75, 0.75, 1.5]),
                                  (dict(leg_ends=["rj_prior_pe", "psd_pe"]), [0.5, 0.5, 0.1])):
            stage = Stage("s", operators=[Operator(name, every=5 if name == "psd_pe" else 1) for name in names],
                          combine_kwargs=options)
            with self.subTest(options):
                np.testing.assert_allclose([check._runs_per_row(stage)[name] for name in names], expected)
        os.environ.update(GB_PE_RJ_DRAW_ONE="1", GB_PE_RJ_FSTAT_FRACTION="0.7")
        shares = check._runs_per_row(Stage("s", operators=names))
        np.testing.assert_allclose([shares[name] for name in names], [0.7, 0.3, 1.0])
        self.assertEqual(GFCombineMove.pe_rj_shares(["psd_pe"]), None)


class FilesTest(Checks):
    def test_a_folder_that_cannot_be_made(self):
        with open(os.path.join(self.place, "a_file"), "w"):
            pass
        os.chmod(self.place, 0o500)
        self.addCleanup(os.chmod, self.place, 0o700)
        if os.access(self.place, os.W_OK):
            self.skipTest("this user may write everywhere")
        text = self.line_of(self.check(line_fit(self.folder), level="fast"), "files")
        self.assertIn("cannot be made or written", text)
        self.assertIn("FILE_STORE_DIR", text)

    def test_a_missing_file(self):
        fit = line_fit(self.folder)
        fit.general.past_file_for_start = os.path.join(self.place, "earlier.h5")
        self.assertIn("fit.general.past_file_for_start is", self.line_of(self.check(fit), "files"))
        report = self.check(fit, level="fast")      # perhaps it is on the cluster
        self.assertIn("not there on this machine", self.line_of(report, "files", "warning"))
        self.assertTrue(report.ok)

    def test_data_that_are_not_there(self):
        """The run would take synthetic data instead, with a warning in its log."""
        nowhere = os.path.join(self.place, "no_mojito")
        fit = noise_fit(self.folder, mojito_data_path=nowhere)
        fit.general.data_mode = "mojito"
        text = self.line_of(self.check(fit), "files")
        self.assertIn("the data would be synthetic ones, and not mojito", text)

    def test_a_full_disk(self):
        usage = mock.Mock(free=5e8)
        with mock.patch.object(check.shutil, "disk_usage", return_value=usage):
            text = self.line_of(self.check(line_fit(self.folder), level="fast"), "files")
        self.assertIn("only 500 MB are free", text)

    def test_too_little_memory(self):
        with mock.patch.object(check, "_free_on_the_host", return_value=(1e5, "free")):
            self.assertIn("Use fewer walkers", self.line_of(self.check(line_fit(self.folder)), "memory"))

    def test_the_windows_of_the_binaries(self):
        fit = erebor.gb_no_fg_lite(data_mode="synthetic", file_store_dir=self.folder)
        fit.gb.wdm_band_slab_layers, fit.gb.psd_shared_mirror, fit.gb.n_subbands = 5, True, 100
        # 6 arrays, 5 layers, 297 columns in time, 8 bytes, 100 windows
        self.assertIn("can take another 7.13 MB", self.line_of(self.check(fit, level="fast"), "memory", "ok"))


class EarlierRunTest(Checks):
    """The folder of the run has a store already."""

    def run_it(self, make, rows=2, **settings):
        fit = make(self.folder, **settings)
        fit.general.num_iterations = rows
        fit.run()
        store = fit.general.main_file_path
        with open(store, "rb") as file:
            self.before = store, hashlib.sha256(file.read()).hexdigest()

    def tearDown(self):
        store, before = self.before
        with open(store, "rb") as file:
            self.assertEqual(hashlib.sha256(file.read()).hexdigest(), before, "the store of the run was changed")

    def test_the_run_goes_on(self):
        for make in (noise_fit, line_fit):
            with self.subTest(make.__name__):
                shutil.rmtree(self.folder, ignore_errors=True)
                self.run_it(make)
                report = self.check(make(self.folder))
                self.assertTrue(report.ok, str(report))
                self.assertIn("goes on from row 2", self.line_of(report, "files", "ok"))
                self.assertRegex(self.line_of(report, "start", "ok"), "row 2 of the store gives the same up to [0-9.]")

    def test_it_begins_in_the_stage_where_the_run_is(self):
        def two_stages(folder):
            fit = noise_fit(folder)
            fit.recipe.add_stage(Stage("search", kind="search", operators=[Operator("psd_pe", branch="psd")]),
                                 before="noise_pe")
            return fit

        self.run_it(two_stages)
        self.assertEqual(list(self.check(two_stages(self.folder)).seconds), ["noise_pe"])
        # the stages of the store have to be there
        self.assertIn("carries recipe step(s) ['search']", self.line_of(self.check(noise_fit(self.folder)), "start"))

    def test_another_number_of_walkers(self):
        self.run_it(noise_fit)
        text = self.line_of(self.check(noise_fit(self.folder, nwalkers=6), level="fast"), "files")
        self.assertIn("has 2 rows with 4 walkers, and this run has 6", text)

    def test_other_temperatures(self):
        self.run_it(noise_fit)
        fit = noise_fit(self.folder)
        fit.psd.ntemps = 3
        self.assertIn("2 temperatures for 'psd', and this run has 3", self.line_of(self.check(fit), "start"))

    def test_other_data(self):
        self.run_it(noise_fit)
        fit = noise_fit(self.folder)
        fit.general.max_freq = 2e-2
        self.assertIn("was made with other data or on another grid", self.line_of(self.check(fit), "start"))

    def test_a_damaged_store(self):
        self.run_it(noise_fit)
        store, _ = self.before
        shutil.copyfile(store, store[:-3] + "_running_backup_copy.h5")
        with open(store, "r+b") as file:
            file.truncate(3000)
        with open(store, "rb") as file:
            self.before = store, hashlib.sha256(file.read()).hexdigest()
        report = self.check(noise_fit(self.folder))
        self.assertIn("The run will go on from the copy", self.line_of(report, "files", "warning"))
        self.assertTrue(report.ok, str(report))
        os.remove(store[:-3] + "_running_backup_copy.h5")
        self.assertIn("is damaged", self.line_of(self.check(noise_fit(self.folder)), "files"))


class StartTest(Checks):
    def test_a_template_with_a_nan(self):
        calls = []

        def template(log10_amp, f_mhz):
            out = line_template(log10_amp, f_mhz)
            calls.append(out)
            if len(calls) == 3:
                out.arr[0, 5] = np.nan
            return out

        text = self.line_of(self.check(line_fit(self.folder, signal_gen=template)), "start")
        self.assertIn("the log-likelihood of walker 2 is not a finite number: its residual has such numbers", text)

    def test_a_fit_that_cannot_be_built(self):
        fit = line_fit(self.folder)
        fit.general.fixed_psd_params = [1e-11]
        report = self.check(fit)
        self.assertFalse(report.ok)
        self.assertIn("Traceback", report.details)

    def injected(self, factor):
        """A fit whose data have ``factor`` times the source, as a ready-made fit with synthetic data would have it."""
        fit = line_fit(self.folder)
        build = type(fit).build

        def with_data(trial, force=False):
            new = not trial.built
            build(trial, force)
            if new:
                trial._info_branches.clear()      # as if lisatools had injected it
                data = trial.general_info.input_data_residual_array
                signal = line_template(*TRUTH).transform(data.settings)
                data.add_signal(type(signal)(factor * signal.arr, signal.settings))
            return trial

        with mock.patch.object(type(fit), "build", with_data):
            return self.check(fit)

    def test_synthetic_data_have_the_sources(self):
        self.assertIn("each of them this many times: line 1.000", self.line_of(self.injected(1.0), "start", "ok"))
        text = self.line_of(self.injected(0.5), "start")
        self.assertIn("source 0 of line: the data have 0.50 times the template", text)


def forgets_the_residual(model, state):
    """New parameters, and the residual still has the old template."""
    state.branches["line"].coords[0, -1, 0] += 1e-3
    return state, None


def stops(model, state):
    raise RuntimeError("my sampler has stopped")


def makes_a_nan(model, state):
    model.analysis_container_arr[0].data.arr[0, 0, 0] = np.nan
    return state, None


class OperatorsTest(Checks):
    def operators(self, *operators):
        fit = line_fit(self.folder, operators=[metropolis, *operators, FunctionOperator(metropolis, name="again")])
        report = self.check(fit)
        return self.line_of(report, "operators"), report

    def test_a_residual_that_does_not_match(self):
        text, report = self.operators(forgets_the_residual)
        self.assertIn("stage main, operator forgets_the_residual", text)
        self.assertIn("The residual of walker 3 does not match the parameters", text)
        self.assertIn("FAILED: operators", report.verdict)

    def test_an_operator_that_stops(self):
        text, report = self.operators(stops)
        self.assertIn("stage main, operator stops: RuntimeError: my sampler has stopped", text)
        self.assertIn("in stops", report.details)

    def test_a_likelihood_that_is_lost(self):
        text, _ = self.operators(makes_a_nan)
        self.assertIn("operator makes_a_nan", text)




def fit_of_a_rank(rank, case, folder):
    """The fit of a rank. Something is wrong on rank 1 only."""

    def on_rank_1(function, otherwise=lambda model, state: (state, None)):
        def either(model, state):
            return (function if rank == 1 else otherwise)(model, state)

        either.__name__ = function.__name__
        return either

    def template(log10_amp, f_mhz):
        out = line_template(log10_amp, f_mhz)
        if rank == 1 and case == "template":
            raise OSError("a file for the template is not on this computer")
        if rank == 1 and case == "nan":
            out.arr[:] = np.nan
        return out

    defect = {"residual": [forgets_the_residual], "stops": [stops]}.get(case, [])
    fit = line_fit(folder, operators=[metropolis, *map(on_rank_1, defect)], signal_gen=template)
    if case == "build" and rank == 1:
        fit.general.data_processor_class = None
        fit.make_general_settings = lambda: (_ for _ in ()).throw(OSError("rank 1 cannot read the data"))
    return fit


class RanksTest(Checks):
    """Several ranks, in one process with the stand-in for MPI. The head prints one report, and it names the rank."""

    def run_ranks(self, case, size=3):
        screens = {rank: [] for rank in range(size)}

        def one(rank, comm):
            return fit_of_a_rank(rank, case, self.folder).check(comm, show=screens[rank].append)

        before = files_below(self.place)
        try:
            reports = FakeWorld(size, timeout=100).run(one)
        except RuntimeError:        # Abort: the program has ended
            reports = None
        self.assertEqual(files_below(self.place), before)
        return reports, screens

    def test_good(self):
        reports, screens = self.run_ranks("good")
        self.assertTrue(reports[0].ok, str(reports[0]))
        self.assertEqual(len({str(report) for report in reports.values()}), 1)
        self.assertEqual([bool(screen) for screen in screens.values()], [True, False, False])
        self.assertIn("r1   compute", self.line_of(reports[0], "ranks", "ok"))

    def test_the_noise(self):
        """Operators of lisatools on several ranks. With one walker, two ranks share it, and no function can look."""
        for walkers, status in ((4, "ok"), (1, "not checked")):
            def one(rank, comm, walkers=walkers):
                return noise_fit(self.folder, nwalkers=walkers).check(comm, show=None)

            with self.subTest(walkers):
                report = FakeWorld(3, timeout=100).run(one)[0]
                self.assertTrue(report.ok, str(report))
                self.line_of(report, "residuals", status)

    def test_one_rank_fails(self):
        for case, name, text in (
                ("build", "settings", "rank 1: OSError: rank 1 cannot read the data"),
                ("nan", "start", "the log-likelihood of walkers 2, 3 is not a finite number (rank 1)"),
                ("residual", "operators", "rank 1: stage main, operator forgets_the_residual"),
                ("stops", "operators", "rank 1: stage main, operator stops: RuntimeError: my sampler has stopped")):
            with self.subTest(case):
                reports, screens = self.run_ranks(case)
                self.assertIn(text, self.line_of(reports[0], name))
                self.assertEqual(len({str(report) for report in reports.values()}), 1)
                self.assertFalse(screens[1] or screens[2])

    def test_a_rank_that_fails_while_the_others_wait(self):
        """It cannot wait for them. It completes the report of the head, and ends the program."""
        reports, screens = self.run_ranks("template")
        self.assertIsNone(reports)
        self.assertIn("rank 1: OSError: a file for the template is not on this computer", "\n".join(screens[1]))
        self.assertIn("FAILED: start", screens[1][-1])
        self.assertNotIn("FAILED", "\n".join(screens[0]))
        self.assertFalse(screens[2])

    def test_the_rank_that_saves(self):
        """The head waits for it, so it ends the program, too."""
        screens = {rank: [] for rank in range(3)}

        def save(*args, **kwargs):
            raise OSError("the disk is full")

        with mock.patch("lisatools.globalfit.run.save_to_backend_asynchronously_and_plot", save):
            with self.assertRaises(RuntimeError):
                FakeWorld(3, timeout=100).run(
                    lambda rank, comm: line_fit(self.folder).check(comm, show=screens[rank].append))
        self.assertIn("rank 2: the process that saves has stopped: OSError: the disk is full", "\n".join(screens[2]))
        self.assertEqual(files_below(self.place), [])

    def test_the_run_afterwards(self):
        def one(rank, comm):
            fit = line_fit(self.folder)
            fit.general.num_iterations = 2
            fit.check(comm, show=None)
            fit.run(comm)
            return fit.general.main_file_path

        self.assertEqual(GFHDFBackend(FakeWorld(3, timeout=100).run(one)[0]).iteration, 2)

    def test_other_settings_on_a_rank(self):
        def one(rank, comm):
            fit = line_fit(self.folder)
            fit.general.max_freq = 1.5e-2 if rank == 1 else 2e-2
            return fit.check(comm, show=None)

        text = self.line_of(FakeWorld(3, timeout=60).run(one)[0], "settings")
        self.assertIn("rank 1 has other settings: fit.general.max_freq is 0.015, and 0.02 on rank 0", text)

    def test_what_has_to_differ(self):
        """Every process has a number of its own, and perhaps a GPU."""
        os.environ.update(OMPI_COMM_WORLD_RANK="1", CUDA_VISIBLE_DEVICES="1", GB_MODE="search")
        found = check._all_settings(line_fit(self.folder))
        self.assertEqual((found.get("GB_MODE"), "OMPI_COMM_WORLD_RANK" in found, "CUDA_VISIBLE_DEVICES" in found),
                         ("search", False, False))

    def ranks(self, size, **settings):
        return FakeWorld(size, timeout=60).run(
            lambda rank, comm: line_fit(self.folder, **settings).check(comm, level="fast", show=None))[0]

    def test_walkers_that_cannot_be_divided(self):
        self.assertIn("nwalkers=4 is not divisible by the 3 compute ranks", self.line_of(self.ranks(4), "ranks"))

    def test_ranks_without_walkers(self):
        os.environ["GF_LEGACY_RANK_LAYOUT"] = "1"
        self.assertIn("ranks 1, 2 get no walkers", self.line_of(self.ranks(4), "ranks", "warning"))

    def test_all_on_one_gpu(self):
        text = self.line_of(self.ranks(3, use_gpu=True), "ranks", "warning")
        self.assertIn("GPUS is not set", text)
        os.environ["CUDA_VISIBLE_DEVICES"] = "3"        # the queue gives every process a GPU of its own
        self.assertEqual([f.status for f in self.ranks(3, use_gpu=True).findings if f.check == "ranks"], ["ok"])

    def test_a_folder_that_only_one_computer_has(self):
        is_there = os.path.isdir

        def isdir(path):
            return is_there(path) and not ("lisatools_check_" in path
                                           and "fake-rank-2" in __import__("threading").current_thread().name)

        with mock.patch.object(check.os.path, "isdir", isdir):
            text = self.line_of(self.ranks(3), "files")
        self.assertIn("rank 2: this process does not see the folder", text)


class CommandTest(Checks):
    """``lisatools_globalfit --check``."""

    def test_the_options(self):
        with mock.patch.object(command.os, "execve") as start:
            command.main(["--check"])
            command.main(["--check=fast", "--keep", "here"])
        self.assertEqual([call.args[1][3:] for call in start.call_args_list], [
            ["--check=all"], ["--check=fast", f"--keep={os.path.abspath('here')}"]])
        for wrong in (["--keep", "here"], ["--run", "9mo", "--check"], ["--check", "--describe"], ["--check=some"]):
            with self.subTest(wrong), self.assertRaises(SystemExit), mock.patch("sys.stderr", io.StringIO()):
                command.main(wrong)

    def test_the_staged_run(self):
        """In a process of its own: the staged run reads the environment when it is imported."""
        env = {**os.environ, "FILE_STORE_DIR": self.folder, "USE_GPU": "0", "DATA_MODE": "synthetic"}
        for more, code, text in (({}, 0, "No problem found so far."),
                                 ({"GB_NTEMP": "3"}, 1, "Did you mean GB_NTEMPS")):
            with self.subTest(more):
                done = subprocess.run([sys.executable, "-W", "ignore", "-m", "lisatools.cmd.globalfit", "--check=fast"],
                                      capture_output=True, text=True, timeout=300, cwd=self.place, env={**env, **more})
                screen = " ".join(done.stdout.split())
                self.assertEqual(done.returncode, code, done.stdout + done.stderr)
                self.assertIn(text, screen)
                self.assertIn("gb_search_1", screen)
                self.assertNotIn("[combined]", screen)
                self.assertEqual(files_below(self.place), [])


@unittest.skipUnless(RUN_GF_SMOKE and shutil.which("mpiexec"), "RUN_GF_SMOKE=1 runs it, with mpiexec")
class RealRanksTest(Checks):
    """The same with real processes: what is printed, and the exit code that a job script sees."""

    def run_ranks(self, case):
        env = {**os.environ, "PYTHONPATH": os.pathsep.join([ROOT, *filter(None, [os.environ.get("PYTHONPATH")])])}
        command = ["mpiexec", "--oversubscribe", "-n", "3", sys.executable, "-W", "ignore", os.path.abspath(__file__),
                   "rank", case, self.folder]
        done = subprocess.run(command, capture_output=True, text=True, timeout=300, cwd=self.place, env=env)
        self.assertEqual(files_below(self.place), [])
        return done.returncode, done.stdout

    def test_one_report(self):
        for case, text in (("good", "This fit can run"), ("template", "rank 1: OSError"),
                           ("stops", "rank 1: stage main"), ("nan", "walkers 2, 3"), ("build", "rank 1: OSError")):
            with self.subTest(case):
                code, screen = self.run_ranks(case)
                self.assertIn(text, screen)
                self.assertEqual(code == 0, case == "good", screen)
                self.assertEqual(screen.count("Check of blank"), 1, screen)
                self.assertEqual(screen.count("This fit can run") + screen.count("This run would stop"), 1, screen)


class ReadyMadeFitsTest(Checks):
    """The small fits with galactic binaries. Their residuals are compared with the parameters, too."""

    def passes(self, name, share=None):
        fit = erebor.get_stock(name, data_mode="synthetic", file_store_dir=self.folder)
        report = self.check(fit)
        self.assertTrue(report.ok, str(report))
        self.line_of(report, "residuals", "ok")
        if share:
            self.assertRegex(self.line_of(report, "start", "ok"), share)

    @unittest.skipUnless(RUN_GF_SMOKE, "RUN_GF_SMOKE=1 runs it: half a minute")
    def test_verification_binaries(self):
        self.passes("vgb_lite", r"each of them this many times: vgb (0\.99|1\.0)")

    @unittest.skipUnless(RUN_GF_SMOKE, "RUN_GF_SMOKE=1 runs it: two minutes")
    def test_galactic_binaries(self):
        self.passes("gb_no_fg_lite")

    @unittest.skipUnless(RUN_GF_SMOKE, "RUN_GF_SMOKE=1 runs it: black holes, 3 GB")
    def test_black_holes(self):
        fit = erebor.all_sources_lite(data_mode="synthetic", file_store_dir=self.folder)
        for branch in ("emri", "gb", "vgb"):
            fit.remove_branch(branch)
        report = self.check(fit)
        self.assertTrue(report.ok, str(report))
        self.line_of(report, "residuals", "ok")
        text = self.line_of(report, "start", "ok")
        self.assertRegex(text, r"mbh (0\.99|1\.0)")
        self.assertIn("too faint to find them in the data: sobbh", text)         # a week of data


if __name__ == "__main__":
    if sys.argv[1:2] == ["rank"]:
        from mpi4py import MPI

        sys.exit(not fit_of_a_rank(MPI.COMM_WORLD.Get_rank(), sys.argv[2], sys.argv[3]).check().ok)
    unittest.main()

"""A run that is stopped and continued from its store gives the chain of a run that was not stopped.

One run makes all steps in one go. The other one stops in the middle, and a new fit goes on from the file, in a
process whose random numbers are somewhere else. Both have to end at the same numbers, to rounding: after a restart
the residuals are made again, and not with the same last digits.

The check "restart" of lisatools.testing does this for every operator with new random numbers after the stop, see
test_plugin_contract_own_moves.py. What is kept, and when it may not be used, is tested here too.
"""

import logging
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from types import SimpleNamespace

import h5py
import numpy as np
from eryn.moves import EigenAxisMove, StretchMove
from eryn.moves import Move as ErynMove
from eryn.utils import TransformContainer

from lisatools.globalfit import Operator, SubBand, branch_view
from lisatools.globalfit.branchview import _open_work, had_for_restart, take_back_had
from lisatools.globalfit.communication.fakecomm import FakeWorld
from lisatools.globalfit.communication.ranks import prepare_rank
from lisatools.globalfit.hdfbackend import GFHDFBackend, PerLeafLadderHDFBackend
from lisatools.globalfit.moves import GlobalFitOperator, SliceMove, VGBSpecialStretchMove, eigen_table_persist
from lisatools.globalfit.recipe import SingleSourcePEBuilder
from lisatools.globalfit.restart import RestartValues, _numbers_as_then, _numbers_now, _vgb_after_restart, _vgb_for_restart
from lisatools.globalfit.run import GlobalFit
from lisatools.globalfit.state import PerLeafLadderState
from lisatools.globalfit.stock import erebor
from lisatools.globalfit.store_record import RESTART, read_restart, write_restart
from lisatools.sampling.moves.eigenjumpmix import EigenAxisJumpMixMove
from lisatools.sampling.moves.walkerdiffjump import WalkerDifferenceJumpMove
from tests._line_fit import PRIORS, TRUTH, add_to_data, blank_fit, line_template

LINE = dict(ndim=2, priors=PRIORS, signal_gen=line_template, injection=TRUTH[None, :])
RUN_GF_SMOKE = os.environ.get("RUN_GF_SMOKE", "0") != "0"


class LineState(PerLeafLadderState):
    branch_name, leaf_count_name = "line", "num_lines"
    dim_attr_names = ("num_lines", "ntemps", "nwalkers", "nleaves_max", "ndim")


class LineBackend(PerLeafLadderHDFBackend):
    state_class = LineState


class Source(Operator):
    """The operator behind massive black holes, EMRIs and stellar-mass binaries, with our sine wave."""

    def __init__(self, inner, name="source", every=1, reset=False, table=None, **settings):
        super().__init__(name, every=every)
        self.inner, self.reset, self.table, self.settings = inner, reset, table, settings

    def setup(self, ctx):
        ctx.curr.source_info["line"].ladder_reset_on_resume = self.reset
        builder = SingleSourcePEBuilder(
            branch_name="line", wave_gen=line_template, waveform_gen_kwargs={}, num_repeats=2, inner_moves=self.inner(),
            move_name=self.name, permute_every=3, **self.settings)
        runtime = builder.build(None, ctx.curr, ctx.acs, ctx.priors, ctx.state)[1][0]
        runtime.eigen_table_builder = self.table
        return runtime


def stretch():
    return [(StretchMove(live_dangerously=True), 1.0)]


def eigen():
    return [(EigenAxisMove(mode="axis"), 1.0)]


def mixture():
    """What the long runs take for EMRIs: eigen axes with wide steps now and then, and jumps between walkers."""
    axes = EigenAxisJumpMixMove(mode="axis", jump_mix=0.1)
    return [(axes, 0.8), (WalkerDifferenceJumpMove(fallback=axes), 0.2)]


def small_table(move, leaf, widths):
    """Steps of a tenth of the width of the posterior, so that there is something to adapt."""
    return np.eye(2), np.array([6e-4, 4e-5])


#: All that adapts, in few steps.
ADAPT = dict(table=small_table, eigen_refresh_every=4, eigen_axis_adapt=True, eigen_adapt_min_visits=3,
             eigen_axis_acc_tune=True, eigen_temper_sigmas=True, eigen_adapt_pool=True)


def line_fit(operators):
    """A fit of the sine wave as a single source with temperatures."""
    def make(folder):
        fit = blank_fit(folder)
        fit.add_branch(
            "line", operators=operators(), **LINE, sub_state=LineState, sub_backend=LineBackend, ntemps=3,
            transform=TransformContainer(input_basis=["a", "f"], output_basis=["a", "f"]))
        return fit
    return make


def plain_fit(operator):
    """The same without temperatures, for a simple operator."""
    def make(folder):
        fit = blank_fit(folder)
        fit.add_branch("line", operators=[operator()], **LINE)
        return fit
    return make


def noise_fit(folder):
    fit = erebor.noise_only_lite(data_mode="synthetic", file_store_dir=str(folder), make_diagnostic_plots=False)
    for name in ("psd", "galfor"):
        fit.branches[name].ntemps, fit.branches[name].betas = 4, None  # two temperatures have nothing to adapt
    return fit


def begin(fit, comm=None):
    fit.general.progress = False
    if comm is not None:
        prepare_rank(fit, comm)
    fit.build()
    if "line" in fit.branches:
        add_to_data(fit, line_template(*TRUTH))
    return GlobalFit(fit, comm)


def steps(make, folder, number, seed):
    """Make ``number`` steps, in a process with these random numbers. The fit, the run and the last state."""
    np.random.seed(seed)
    fit = make(folder)
    run = begin(fit)
    for _, state in run.sample(iterations=number):
        pass
    return fit, run, state


def numbers(state):
    out = {name: np.where(b.inds[..., None], b.coords, 0.0) for name, b in state.branches.items()}
    out["log_like"] = np.array(state.log_like)
    for name, sub in state.sub_states.items():
        if sub is not None:
            out.update({f"{name} {key}": np.array(value) for key, value in sub.storage_arrays().items()
                        if key in ("chain", "betas", "betas_all", "log_like")})
    return out


def operator(fit, name):
    return fit.recipe.get_operator(name).runtime


class Runs(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name

    def path(self, name):
        return os.path.join(self.folder, name)

    def store(self, fit):
        return fit.general_info.main_file_path

    def assertSame(self, one, other):
        self.assertEqual(set(one), set(other))
        for name in one:
            np.testing.assert_allclose(other[name], one[name], rtol=1e-9, atol=1e-7, err_msg=name)


class TheSameChainTest(Runs):
    def check(self, make, before, after):
        whole = numbers(steps(make, self.path("whole"), before + after, seed=1)[2])
        first = numbers(steps(make, self.path("parts"), before, seed=1)[2])
        self.fit, _, state = steps(make, self.path("parts"), after, seed=77)
        last = numbers(state)
        self.assertTrue(any(not np.array_equal(first[name], whole[name]) for name in whole))
        self.assertSame(whole, last)

    def test_the_default_operator(self):
        self.check(plain_fit(lambda: SliceMove("line")), 3, 6)

    def test_the_operator_of_single_sources(self):
        # the tables are made every fourth time, the swaps between walkers come every third time, and the two
        # halves of the walkers take turns in the jumps: seven steps are in the middle of all of these
        for name, entry in (("stretch", lambda: [Source(stretch)]),
                            ("tables", lambda: [Source(eigen, eigen_refresh_every=4)]),
                            ("tuned", lambda: [Source(eigen, table=small_table, eigen_refresh_every=4,
                                                      eigen_axis_acc_tune=True)]),
                            ("adapted", lambda: [Source(mixture, **ADAPT)])):
            with self.subTest(name):
                self.folder = os.path.join(self.folder, name)
                self.check(line_fit(entry), 7, 8)
        source = operator(self.fit, "source")
        self.assertGreater((source._eigen_tables[0][1] / source._eigen_fisher_sigmas[0]).max(), 2.0)  # it has adapted

    def test_an_operator_that_does_not_run_every_time(self):
        self.check(line_fit(lambda: [Source(stretch), Source(eigen, "rare", every=3, eigen_refresh_every=2)]), 4, 6)

    def test_the_noise_and_the_foreground(self):
        self.check(noise_fit, 6, 6)  # the tables are made every tenth time


class WhatIsKeptTest(Runs):
    def continued(self, change=lambda file: None, make=None, seed=1):
        """A run of three steps whose store is changed, and the operator after a restart."""
        make = make or line_fit(lambda: [Source(eigen)])
        fit, _, _ = steps(make, self.path("run"), 3, seed)
        with h5py.File(self.store(fit), "a") as file:
            change(file["global_fit"])
        with self.assertLogs("lisatools", "INFO") as logs:
            fit = make(self.path("run"))
            begin(fit).prepare()
        return operator(fit, "source"), [line for line in logs.output if "[RESTART]" in line]

    def test_the_counters_come_back(self):
        source, log = self.continued()
        self.assertEqual((source._fancy_swap_clock, source._eigen_visit_count), (3, {0: 3}))
        self.assertEqual([tc.time for tc in source.temperature_controls], [6])
        self.assertEqual(len(log), 1)
        self.assertIn("go on from where they were", log[0])

    def test_a_store_of_an_older_version(self):
        """It has nothing of this. The run goes on as it did before, and says so in one line."""
        def remove(group):
            del group[RESTART]

        source, log = self.continued(remove)
        self.assertEqual([tc.time for tc in source.temperature_controls], [0])
        self.assertFalse(hasattr(source, "_fancy_swap_clock"))
        self.assertEqual(len(log), 1)
        self.assertIn("begin as in a new run", log[0])
        _, _, state = steps(line_fit(lambda: [Source(eigen)]), self.path("run"), 2, 1)
        self.assertTrue(np.all(np.isfinite(state.log_like)))

    def test_it_belongs_to_one_row(self):
        """A store that was brought back to an earlier row, or that an older version went on with."""
        def older(group):
            group[RESTART].attrs["rows"] = 2

        source, log = self.continued(older)
        self.assertEqual([tc.time for tc in source.temperature_controls], [0])
        self.assertEqual(len(log), 1)

    def test_something_that_does_not_fit(self):
        """A run goes on in any case."""
        def damage(group):
            values = group[f"{RESTART}/values/shared/source"]
            del values["ladder_clocks"]

        source, log = self.continued(damage)
        self.assertEqual([tc.time for tc in source.temperature_controls], [0])
        self.assertIn("source cannot use what the store has of it", log[0])

    def test_ladders_that_are_set_anew(self):
        steps(line_fit(lambda: [Source(eigen)]), self.path("run"), 3, 1)
        fit = line_fit(lambda: [Source(eigen, reset=True)])(self.path("run"))
        begin(fit).prepare()
        source = operator(fit, "source")
        self.assertEqual([tc.time for tc in source.temperature_controls], [0])
        self.assertEqual(source._fancy_swap_clock, 3)

    def test_other_settings_of_the_tables(self):
        """A table with other settings is not taken from the store."""
        fit, _, _ = steps(line_fit(lambda: [Source(eigen)]), self.path("run"), 3, 1)
        fit = line_fit(lambda: [Source(eigen, eigen_axis_adapt=True)])(self.path("run"))
        begin(fit).prepare()
        self.assertFalse(getattr(operator(fit, "source"), "_eigen_tables", {}))

    def test_another_ladder_for_the_noise(self):
        _, run, _ = steps(noise_fit, self.path("run"), 1, 1)

        def other(folder):
            fit = noise_fit(folder)
            fit.branches["psd"].betas = np.array([1.0, 0.4, 0.2, 0.0])
            return fit

        fit = other(self.path("run"))
        begin(fit).prepare()
        control = operator(fit, "psd_pe").temperature_control
        self.assertEqual(control.time, 0)
        np.testing.assert_array_equal(control.betas, [1.0, 0.4, 0.2, 0.0])
        self.assertGreater(operator(fit, "galfor_pe").temperature_control.time, 0)

    def test_a_failure_does_not_stop_a_row(self):
        fit = line_fit(lambda: [Source(eigen), Source(stretch, "other")])(self.path("run"))
        run = begin(fit).prepare()
        operator(fit, "source").for_restart = lambda: 1 / 0
        with self.assertLogs("lisatools", "WARNING") as logs:
            for _ in run.sample(iterations=2):
                pass
        self.assertEqual(len([line for line in logs.output if "[RESTART]" in line]), 1)
        self.assertEqual(run.run_backend.iteration, 2)
        self.assertEqual(set(run.run_backend.read_restart()["shared"]), {"other"})


class RecordTest(Runs):
    def test_written_and_read(self):
        values = {"number": 3, "text": "axis", "nothing": None, "yes": True, "share": 0.5, "array": np.eye(3),
                  "flags": np.array([True, False]), "deeper": {"words": np.arange(4, dtype=np.uint64), "empty": {}}}
        with h5py.File(self.path("a.h5"), "w") as file:
            self.assertIsNone(read_restart(file, 1))
            write_restart(file, 1, values)
            back = read_restart(file, 1)
            self.assertIsNone(read_restart(file, 2))
            self.assertEqual(set(back), set(values))
            for name in ("number", "text", "nothing", "yes", "share"):
                self.assertEqual((back[name], type(back[name])), (values[name], type(values[name])))
            for one, other in ((back, values), (back["deeper"], values["deeper"])):
                for name, array in other.items():
                    if isinstance(array, np.ndarray):
                        np.testing.assert_array_equal(one[name], array)
                        self.assertEqual(one[name].dtype, array.dtype)
            # the same names with other kinds of values, and some names less
            write_restart(file, 2, {"number": np.ones(2), "array": 4, "deeper": None, "text": {"a": 1}, "yes": 1,
                                    "nothing": 2.5, "share": 0.25})
            back = read_restart(file, 2)
            np.testing.assert_array_equal(back.pop("number"), [1, 1])
            self.assertEqual(back, {"array": 4, "deeper": None, "text": {"a": 1}, "yes": 1, "nothing": 2.5,
                                    "share": 0.25})
            self.assertIs(type(back["yes"]), int)

    def test_the_file_does_not_grow(self):
        """Each row replaces what was there. HDF5 does not give back the space of what is made anew."""
        sizes = []
        for row in range(1, 200):
            with h5py.File(self.path("a.h5"), "a") as file:
                write_restart(file, row, {"table": np.full((50, 50), row), "count": row, "share": row / 7,
                                          "kind": "axis", "nothing": None, "deeper": {"odd": row % 2 == 1}})
            sizes.append(os.path.getsize(self.path("a.h5")))
        self.assertEqual(sizes[1], sizes[-1])

    def test_random_numbers(self):
        mine = np.random.RandomState(4)
        mine.randn(3)  # one normal number is left over, and has to come back too
        state = np.random.get_state()
        self.addCleanup(np.random.set_state, state)
        then = _numbers_now(5, mine)
        there = np.random.rand(3), mine.randn(3)
        for seed, same in ((5, True), (6, False), (None, False)):  # another seed asks for other numbers
            np.random.seed(0)
            mine.seed(0)
            _numbers_as_then(then, seed, mine)
            np.testing.assert_equal((np.random.rand(3) == there[0]).all(), same)
            np.testing.assert_equal((mine.randn(3) == there[1]).all(), same)


class SourcesThatWereHandedOverTest(unittest.TestCase):
    """What an operator with ``stay_open`` has had. test_plugin_contract.py restarts one."""

    def test_there_and_back(self):
        one, other = SimpleNamespace(), SimpleNamespace()
        slots, mask = np.array([[0, -1, 2]] * 2), np.array([[True, True, False]] * 2)
        band = SubBand("line", 3.0, 3.1)
        first, second = (lambda state: None for _ in range(2))  # with one name
        _open_work(one).had.update({("a", band): {"line": (slots, mask)}, ("b", first): {"line": (slots, mask)},
                                    ("c", first): {"line": (slots, mask)}, ("c", second): {"line": (slots, ~mask)}})
        take_back_had(other, had_for_restart(one))
        then = _open_work(other).had_then
        self.assertEqual({name for name, _ in then}, {"a", "b"})  # the two of "c" cannot be told apart
        who, had = then["a", repr(SubBand("line", 3.0, 3.1))]["line"]
        np.testing.assert_array_equal(had, [[True, False, False]] * 2)  # the second one was dead
        np.testing.assert_array_equal(who, [[0, 1, 2]] * 2)


class VerificationBinariesTest(unittest.TestCase):
    """What is kept of their operator. test_plugin_contract_binaries.py runs it in a fit."""

    class Binaries(VGBSpecialStretchMove):
        xp = np

        def __init__(self):
            self.time, self.num_proposals, self.accepted = 0, 0, np.zeros((2, 3))

    def test_there_and_back(self):
        one, other = self.Binaries(), self.Binaries()
        counts = dict(VGBSpecialStretchMove._branch_propose_counts)
        self.addCleanup(VGBSpecialStretchMove._branch_propose_counts.update, {"vgb": counts.get("vgb", 0)})
        one.time, one.num_proposals, one.accepted[:] = 7, 8, 2.0
        one._branch_propose_counts["vgb"] = 9
        one._kept = {"stage": "vgb_pe", "taken": np.ones(6, int), "steps": np.arange(6), "rho": np.arange(6.0),
                     "chol": np.random.rand(6, 5, 5), "table": None}
        one._proposal_param_scales = np.ones(5)
        one._temper_rng = np.random.default_rng(3)
        one._temper_rng.random(5)
        shared, own = _vgb_for_restart(one)
        one._branch_propose_counts["vgb"] = 0
        with h5py.File("values", "w", driver="core", backing_store=False) as file:
            write_restart(file, 1, {"shared": shared, "own": own})
            back = read_restart(file, 1)
        _vgb_after_restart(other, back["shared"], back["own"])
        self.assertEqual((other.time, other.num_proposals, other._branch_propose_counts["vgb"]), (7, 8, 9))
        np.testing.assert_array_equal(other.accepted, one.accepted)
        for name, value in one._kept.items():
            np.testing.assert_array_equal(other._kept[name], value)
        np.testing.assert_array_equal(other._temper_rng.random(4), one._temper_rng.random(4))


@unittest.skipUnless(RUN_GF_SMOKE, "RUN_GF_SMOKE=1 runs it")
class RanksTest(Runs):
    """Each rank gets back what it had itself. Before, all took the tables that the head had saved."""

    def run_ranks(self, make, iterations):
        """A run on two computation ranks and one that saves: what each rank remembers at the start and the end."""
        number, parts, lock = 3, {}, threading.Lock()
        hand_back = RestartValues.hand_back

        def and_look(remembered, values):
            hand_back(remembered, values)
            with lock:
                parts[remembered.place] = remembered.collect_here()

        fits = [make(self.path("run")) for _ in range(number)]
        for fit in fits:
            fit.general.num_iterations = iterations

        def one_rank(rank, comm):
            begin(fits[rank], comm).run_global_fit()

        RestartValues.hand_back = and_look
        try:
            FakeWorld(number, timeout=300.0).run(one_rank)
        finally:
            RestartValues.hand_back = hand_back
        info = fits[0].engine_info
        backend = GFHDFBackend(self.store(fits[0]), sub_backend=info.branch_backends, sub_state_bases=info.branch_states)
        return parts, backend.read_restart()

    def assertEqualParts(self, one, other, name=""):
        self.assertEqual(type(one), type(other), name)
        if isinstance(one, dict):
            self.assertEqual(set(one), set(other), name)
            for key in one:
                self.assertEqualParts(one[key], other[key], f"{name}/{key}")
        else:
            np.testing.assert_array_equal(one, other, err_msg=name)

    def test_tables_of_every_rank(self):
        for make, name, path in (
                (noise_fit, "galfor_pe", ("tables", "galfor", "axes")),
                (line_fit(lambda: [Source(eigen, eigen_adapt_pool=True, eigen_axis_adapt=True)]), "source",
                 ("tables", "0", "axes"))):
            with self.subTest(name):
                self.folder = os.path.join(self.folder, name)
                _, stored = self.run_ranks(make, 3)
                self.assertEqual(stored["walkers"], "0-2 2-4")
                tables = [stored["ranks"][rank][name] for rank in "01"]
                for key in path:
                    tables = [table[key] for table in tables]
                self.assertFalse(np.array_equal(*tables))  # each has its own walkers
                parts, _ = self.run_ranks(make, 1)
                self.assertEqual(set(parts), {"0", "1"})
                for rank, (shared, own) in parts.items():
                    self.assertEqualParts(own[name], stored["ranks"][rank][name])
                    self.assertEqualParts(shared[name], stored["shared"][name])

    def test_a_new_run_does_not_depend_on_who_is_faster(self):
        """The head writes its tables into a file. The other ranks may find it or not, and must not look."""
        make = line_fit(lambda: [Source(eigen)])
        fit = make(self.path("run"))
        fit.build()
        eigen_table_persist.save_entry(
            eigen_table_persist.sidecar_path(self.store(fit)), "line", 0, eigen_table_persist.make_entry(
                np.eye(2), np.ones(2), 3, scope="walker_max", ndim=2, ntemps=3, nwalkers=2))
        _, stored = self.run_ranks(make, 1)
        self.assertEqual(stored["ranks"]["0"]["source"]["tables"]["0"]["visits"], 4)  # the head has taken it
        self.assertEqual(stored["ranks"]["1"]["source"]["tables"]["0"]["visits"], 1)

    def test_walkers_that_are_divided_in_another_way(self):
        """One process goes on with the store of two ranks: the ladders and clocks are there, the tables not."""
        self.run_ranks(noise_fit, 3)
        fit = noise_fit(self.path("run"))
        with self.assertLogs("lisatools", "INFO") as logs:
            begin(fit).prepare()
        self.assertIn("divided over the ranks in another way (0-2 2-4; now 0-4)", "".join(logs.output))
        galfor = operator(fit, "galfor_pe")
        self.assertEqual((galfor._eigen_visits, galfor._eigen_tables), (0, {}))
        self.assertEqual(galfor.temperature_control.time, 3)


@unittest.skipUnless(RUN_GF_SMOKE and shutil.which("mpiexec"), "RUN_GF_SMOKE=1 runs it, with mpiexec")
class RealRanksTest(Runs):
    """The same chain with two computation ranks and a rank that saves, each a process with its own numbers."""

    def test_the_same_chain(self):
        for name in RANK_FITS:
            with self.subTest(name):
                last, root = [], os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
                env = {**os.environ, "PYTHONPATH": os.pathsep.join(
                    [root, *filter(None, [os.environ.get("PYTHONPATH")])])}
                for folder, parts in (("whole", ((12, 1),)), ("parts", ((6, 1), (6, 77)))):
                    folder = self.path(f"{name}_{folder}")
                    for iterations, seed in parts:
                        command = ["mpiexec", "--oversubscribe", "-n", "3", sys.executable, "-W", "ignore",
                                   os.path.abspath(__file__), "rank", name, folder, str(iterations), str(seed)]
                        done = subprocess.run(command, capture_output=True, text=True, timeout=600, cwd=root, env=env)
                        self.assertEqual(done.returncode, 0, done.stdout[-3000:] + done.stderr[-3000:])
                    fit = RANK_FITS[name](folder)
                    fit.build()
                    info = fit.engine_info
                    last.append(numbers(GFHDFBackend(
                        self.store(fit), sub_backend=info.branch_backends,
                        sub_state_bases=info.branch_states).get_last_sample()))
                self.assertSame(*last)


class Shrinking(GlobalFitOperator, ErynMove):
    """A class of a user for one process. On several ranks lisatools calls it on each, inside an operator of its own."""

    def __init__(self):
        GlobalFitOperator.__init__(self, name="shrinking")
        ErynMove.__init__(self)
        self.step = np.array([8e-3, 2e-3])

    def propose(self, model, state):
        view, self.step = branch_view(model, state, "line"), 0.9 * self.step
        for w in view.walkers:
            new = view.coords(w)[0] + self.step * model.random.randn(2)
            with view.conditional_residual(w):
                if np.log(model.random.rand()) < view.log_like(w, new) - view.log_like(w, view.coords(w)[0]):
                    view.commit(w, new)
        return state, np.zeros(state.log_like.shape)

    def for_restart(self):
        return {"step": self.step}, {}

    def after_restart(self, shared, own):
        self.step = shared["step"]


class OfAUser(Operator):
    def setup(self, ctx):
        return Shrinking()


RANK_FITS = {"noise": noise_fit, "source": line_fit(lambda: [Source(mixture, **ADAPT)]),
             "default": plain_fit(lambda: SliceMove("line")), "of a user": plain_fit(lambda: OfAUser("shrinking"))}


def one_rank(name, folder, iterations, seed):
    """One process of a run with several ranks."""
    from mpi4py import MPI

    from lisatools.globalfit.communication.ranks import install_mpi_abort_on_error

    install_mpi_abort_on_error(MPI.COMM_WORLD)
    np.random.seed(int(seed) + MPI.COMM_WORLD.Get_rank())
    fit = RANK_FITS[name](folder)
    fit.general.num_iterations, fit.general.random_seed = int(iterations), 5
    begin(fit, MPI.COMM_WORLD).run_global_fit()


if __name__ == "__main__":
    if sys.argv[1:2] == ["rank"]:
        one_rank(*sys.argv[2:])
    else:
        unittest.main()

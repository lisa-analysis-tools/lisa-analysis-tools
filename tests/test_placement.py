"""Where an operator is (``placement``), and the work that it shares out between the ranks (``run_on_ranks``).

``FakeWorld`` runs the ranks as threads; the last test starts real ones.
"""

import functools
import os
import pathlib
import re
import shutil
import subprocess
import sys
import threading
import typing
import unittest
from types import SimpleNamespace

import numpy as np

from lisatools.analysiscontainer import AnalysisContainerArray
from lisatools.globalfit import Operator, OperatorBuildContext, branch_view
from lisatools.globalfit.communication.fakecomm import FakeWorld
from lisatools.globalfit.communication.fanout import RemoteWorkerError, WalkerFanout
from lisatools.globalfit.communication.ranks import (
    RankPlacement,
    RankRole,
    WalkerBlockLayout,
    build_layout,
    placement_here,
)
from lisatools.globalfit.engine import GlobalFitEngine
from lisatools.globalfit.state import GFState
from tests._line_fit import PRIORS
from tests.test_branch_view import EveryRankMove
from tests.test_function_on_every_rank import START, OnRanks, downhill
from tests.test_light_import import run_child


def thread():
    """The name of this rank in a ``FakeWorld``."""
    return threading.current_thread().name


class Looks(Operator):
    """Notes its placement at the start and at every step."""

    def __init__(self, seen):
        super().__init__("looks", branch="line")
        self.seen = seen

    def __deepcopy__(self, memo):  # one list for all ranks, which are threads
        return Looks(self.seen)

    def setup(self, ctx):
        self.seen.append((thread(), "setup", ctx.placement, ctx.acs.device_of(0)))

    def propose(self, model, state):
        w0, w1 = model.placement.w0, model.placement.w1
        np.testing.assert_array_equal(state.branches["line"].coords[0, :, 0], START[w0:w1])
        self.seen.append((thread(), "propose", model.placement, None))
        return state, np.zeros(state.log_like.shape)


class PlacementTest(OnRanks):
    def test_on_every_rank_and_in_every_call(self):
        for ranks, on in ((1, "every_rank"), (2, "every_rank"), (4, "every_rank"), (1, "head"), (4, "head")):
            seen = []

            def look(model, state):
                seen.append((thread(), "function", model.placement, None))

            def add(fit):
                if on == "head":
                    fit.add_operator(look, on="head")
                    fit.add_operator(lambda model, state: None, name="nothing", branch="line")
                else:
                    fit.add_operator(Looks(seen))
                    fit.add_operator(look)

            with self.subTest(ranks=ranks, on=on):
                self.run_on(ranks, add, iterations=2)
                self.assertTrue(all(isinstance(there, RankPlacement) for _, _, there, _ in seen))
                by_rank = {}
                for name, when, there, device in seen:
                    self.assertIsNone(device)
                    by_rank.setdefault(there.rank, []).append((when, there))
                    self.assertTrue(name.endswith(f"-{there.rank}"), (name, there.rank))
                here = range(1 if on == "head" else ranks)
                self.assertEqual(sorted(by_rank), list(here))
                for rank in here:
                    calls = by_rank[rank]
                    self.assertEqual(sorted(when for when, _ in calls), sorted(
                        ["function"] * 2 + (["propose"] * 2 + ["setup"] if on == "every_rank" else [])))
                    self.assertEqual(len({there for _, there in calls}), 1)  # the same in setup and in every call
                    there = calls[0][1]
                    step = 4 // ranks
                    self.assertEqual((there.w0, there.w1, there.n_compute, there.devices),
                                     (step * rank, step * (rank + 1), ranks, ()))
                    self.assertEqual(there.role, RankRole.COMPUTE if rank else RankRole.HEAD)

    def test_the_numbers_of_the_gpus_are_those_of_this_process(self):
        """Each rank sees its own GPU only, and calls it 0."""
        layout = FakeWorld(3).run(lambda rank, comm: build_layout(comm, 4, [0, 1]))[1]
        self.assertEqual(layout.placements[1].devices, (1,))
        here = placement_here(layout, 1, nwalkers=4, gpus=[0])
        self.assertEqual((here.devices, here.rank, here.w0, here.w1, here.n_compute), ((0,), 1, 2, 4, 2))
        self.assertEqual({p.n_compute for p in layout.placements.values()}, {2})  # the saver knows it, too

    def test_without_a_run(self):
        """There always is a placement: one rank, all walkers, the devices of the containers."""
        containers = SimpleNamespace(gpus=[2, 5], __len__=None)
        ctx = OperatorBuildContext(recipe=None, engine_info=None, curr=None, acs=containers, priors={}, state=None,
                                   nwalkers=6)
        engine = GlobalFitEngine(containers, 6, 2, lambda x: np.zeros(len(x)), {"model_0": PRIORS})
        for there in (ctx.placement, engine.get_model().placement):
            self.assertEqual((there.rank, there.role, there.w0, there.w1, there.n_compute, there.devices),
                             (0, RankRole.HEAD, 0, 6, 1, (2, 5)))
        ctx = OperatorBuildContext(recipe=None, engine_info=None, curr=None, acs=None, priors={}, state=None)
        self.assertEqual((ctx.placement.w0, ctx.placement.w1), (0, 0))

    def test_on_which_device_a_walker_is(self):
        several = SimpleNamespace(gpus=[3, 1], gpu_map=np.array([3, 3, 1, 1]))
        self.assertEqual([AnalysisContainerArray.device_of(several, w) for w in range(4)], [3, 3, 1, 1])
        self.assertIsNone(AnalysisContainerArray.device_of(SimpleNamespace(gpus=None, gpu_map=np.zeros(4)), 2))

    def test_the_fields_have_types(self):
        hints = typing.get_type_hints(OperatorBuildContext)
        self.assertEqual([hints[name] for name in ("placement", "layout", "fanout", "rank", "state_local")],
                         [RankPlacement, *(typing.Optional[x] for x in (WalkerBlockLayout, WalkerFanout, int,
                                                                        GFState))])
        run_child("""
            import typing, lisatools.globalfit
            typing.get_type_hints(lisatools.globalfit.OperatorBuildContext)
            check("mpi4py")
            assert "mpi4py" not in sys.modules
        """)


def how_far(steps, model):
    """Something for a rank to work out, at the top level of a file."""
    return thread(), model.placement.rank, [float(np.abs(x).sum()) for x in steps]


class Table:
    """All ranks make a table together, and every rank uses the whole of it."""

    steps = np.array([[0.02, 0.0], [-0.02, 0.0], [0.0, 2e-3], [0.0, -2e-3], [0.01, 1e-3]])

    def __init__(self, seen):
        self.table, self.seen = None, seen

    def __deepcopy__(self, memo):
        return Table(self.seen)

    def make(self, model, state):
        n = model.placement.n_compute
        parts = model.run_on_ranks(self.part, np.array_split(self.steps, n))
        self.seen.append([len(x) for x in parts])
        self.seen.append(model.run_on_ranks(self.keep, [np.concatenate(parts)] * n))

    def part(self, steps, model):
        return 0.5 * steps

    def keep(self, table, model):
        self.table = table
        return thread(), model.placement.rank, len(model.analysis_container_arr)

    def step(self, model, state):
        view = branch_view(model, state, "line")
        for w in view.walkers:
            old = view.coords(w)[0]
            with view.conditional_residual(w):
                values = [view.log_like(w, old + step) for step in self.table]
                if max(values) > view.log_like(w, old):
                    view.commit(w, old + self.table[int(np.argmax(values))])


class FullTable(EveryRankMove):
    """The same in a full operator: it shares out work before the ranks begin."""

    def __init__(self, ctx, branch, table):
        super().__init__(ctx, branch)
        self.table = table

    def fanout_prepare_state(self, model, state):
        self.table.seen.append(model.run_on_ranks(self.count, [10] * model.placement.n_compute))

    def count(self, number, model):
        return number * len(model.analysis_container_arr)


class FullEntry(Operator):
    def __init__(self, table):
        super().__init__("full", branch="line")
        self.table = table

    def setup(self, ctx):
        runtime = FullTable(ctx, self.branch, self.table)
        runtime.fanout_branches = []
        runtime.install_walker_fanout(ctx.curr)
        return runtime


class RunOnRanksTest(OnRanks):
    def on_the_head(self, ranks, function, **keywords):
        """A run in which the head calls ``function(model, state)``, and the others serve."""
        def add(fit):
            fit.add_operator(function, name="shares", on="head")
            fit.add_operator(downhill, branch="line")

        return self.run_on(ranks, add, **{"iterations": 2, **keywords})

    def test_one_process_and_several_ranks(self):
        """A table that is made together, and a step on every rank that uses it."""
        stores = []
        for ranks, parts in ((1, [5]), (2, [3, 2]), (4, [2, 1, 1, 1])):
            seen = []

            def add(fit):
                table = Table(seen)
                fit.add_operator(table.make, on="head").every = 2
                fit.add_operator(table.step, branch="line")

            with self.subTest(ranks=ranks):
                _, store = self.run_on(ranks, add, iterations=4)
                stores.append(store)
                self.assertEqual(seen[::2], [parts] * 2)
                for kept in seen[1::2]:
                    self.assertEqual([x[1:] for x in kept], [(rank, 4 // ranks) for rank in range(ranks)])
                    self.assertEqual(len({name for name, _, _ in kept}), ranks)
                self.assertTrue(np.all(np.any(store.get_chain()["line"][-1, 0, :, 0] != START, axis=-1)))
                self.check_same(stores[0], store)

    def test_a_function_of_a_file(self):
        for ranks in (1, 4):
            seen = []

            def shares(model, state):
                seen.append(model.run_on_ranks(how_far, np.split(START, model.placement.n_compute)))

            with self.subTest(ranks=ranks):
                self.on_the_head(ranks, shares)
                for results in seen:
                    self.assertEqual([rank for _, rank, _ in results], list(range(ranks)))
                    np.testing.assert_allclose(sum((x for _, _, x in results), []), np.abs(START).sum(axis=1))
                self.assertEqual(len(seen), 2)

    def test_in_a_full_operator(self):
        for ranks in (1, 2):
            seen = []
            with self.subTest(ranks=ranks):
                self.run_on(ranks, lambda fit: fit.add_operator(FullEntry(Table(seen))), iterations=2)
                self.assertEqual(seen, [[40 // ranks] * ranks] * 2)

    def test_ranks_that_share_a_walker(self):
        seen = []

        def shares(model, state):
            seen.append(model.run_on_ranks(where, [None] * model.placement.n_compute))

        def add(fit):
            fit.add_operator(shares, on="head")
            fit.add_operator(lambda model, state: None, name="nothing", branch="line", on="head")

        self.run_on(2, add, nwalkers=1, iterations=1)
        self.assertEqual(seen, [[(0, 0, 1, 2), (1, 0, 1, 2)]])

    def test_after_an_error_the_run_can_go_on(self):
        """No rank hangs, and the answers of the others are not taken for those of the next step."""
        class Fails:
            def __init__(self, bad, result=None):
                self.bad, self.result, self.errors = bad, result, []

            def __deepcopy__(self, memo):
                return self

            def shares(self, model, state):
                try:
                    model.run_on_ranks(self.part, [None] * model.placement.n_compute)
                except RemoteWorkerError as error:
                    self.errors.append((error.rank, model.run_on_ranks(self.fine, range(4))))

            def fine(self, payload, model):
                return payload

            def part(self, payload, model):
                if model.placement.rank in self.bad:
                    raise KeyError("the user's code")
                return self.result

        _, without = self.run_on(4, lambda fit: fit.add_operator(downhill, branch="line"), iterations=3)
        cannot_be_sent = Fails((), threading.Lock())
        for fails, rank in ((Fails((2,)), 2), (Fails((0,)), 0), (Fails((1, 3)), 1), (cannot_be_sent, 1)):
            with self.subTest(bad=fails.bad):
                _, store = self.on_the_head(4, fails.shares, iterations=3)
                self.assertEqual(fails.errors, [(rank, [0, 1, 2, 3])] * 3)
                self.check_same(without, store)

    def test_the_rank_is_in_the_error(self):
        def part_of(rank):
            def shares(model, state):
                model.run_on_ranks(fails_on, [rank] * model.placement.n_compute)
            return shares

        for rank in (0, 2):
            with self.subTest(rank=rank):
                with self.assertRaisesRegex(RuntimeError, f"rank {rank} failed op='run_on_ranks' move='fails_on': "
                                                          "KeyError: .the user's code"):
                    self.on_the_head(4, part_of(rank))
        with self.assertRaisesRegex(RuntimeError, "KeyError.*the user's code"):
            self.on_the_head(1, part_of(0))

    def test_an_operator_that_runs_on_every_rank_cannot(self):
        def shares(model, state):
            model.run_on_ranks(how_far, [START] * model.placement.n_compute)

        with self.assertRaisesRegex(RuntimeError, 'while all ranks are at work.*on="head"'):
            self.run_on(2, lambda fit: fit.add_operator(shares, branch="line"))

    def test_what_cannot_be_found_on_the_other_ranks(self):
        other = Table([])
        wrong = ((lambda payload, model: None, "the top level of a file"),
                 (functools.partial(how_far, None), "and this is a partial"),
                 (other.part, "Table is no operator of this fit"))
        for ranks in (1, 2):
            for function, text in wrong[:3 if ranks > 1 else 2]:
                def shares(model, state):
                    model.run_on_ranks(function, [None] * model.placement.n_compute)

                with self.subTest(ranks=ranks, text=text), self.assertRaisesRegex(RuntimeError, text):
                    self.on_the_head(ranks, shares)

            def too_many(model, state):
                model.run_on_ranks(how_far, [START] * 3)

            with self.subTest(ranks=ranks), self.assertRaisesRegex(RuntimeError, f"There are {ranks} .*and 3 payloads"):
                self.on_the_head(ranks, too_many)

    def test_it_may_not_change_a_residual(self):
        """On another rank nobody would notice."""
        for ranks in (1, 2):
            def shares(model, state):
                model.run_on_ranks(changes_a_residual, [model.placement.n_compute - 1] * model.placement.n_compute)

            with self.subTest(ranks=ranks), self.assertRaisesRegex(
                    RuntimeError, ("rank 1 failed op.*" if ranks > 1 else "") + "changes_a_residual changed a residual"):
                self.on_the_head(ranks, shares)


def where(payload, model):
    there = model.placement
    return there.rank, there.w0, there.w1, there.n_compute


def fails_on(rank, model):
    if model.placement.rank == rank:
        raise KeyError("the user's code")


def changes_a_residual(rank, model):
    if model.placement.rank == rank:
        residual = model.analysis_container_arr[0].data.arr
        residual[0, 3, 4] += 1e-6 * np.abs(residual).max()


SCRIPT = '''
"""mpiexec -n 3 python this_file.py FOLDER"""
import os
import sys

import numpy as np

from tests._line_fit import PRIORS, TRUTH, add_to_data, blank_fit, line_template


class Shares:
    def look(self, model, state):
        n = model.placement.n_compute
        for rank, results in enumerate(model.run_on_ranks(self.part, np.array_split(np.arange(5.0), n))):
            print("PART", rank, *results, flush=True)
        try:
            model.run_on_ranks(self.fails, [n - 1] * n)
        except Exception as error:
            print("ERROR", type(error).__name__, str(error).splitlines()[0], flush=True)

    def part(self, numbers, model):
        return os.getpid(), model.placement.rank, model.placement.w0, model.placement.w1, numbers.sum()

    def fails(self, rank, model):
        if model.placement.rank == rank:
            raise KeyError("the user's code")


fit = blank_fit(sys.argv[1], nwalkers=4)
fit.general.num_iterations = 2
fit.add_branch("line", ndim=2, priors=PRIORS, signal_gen=line_template, injection=TRUTH[None, :])
fit.add_operator(Shares().look, on="head")
fit.build()
add_to_data(fit, line_template(*TRUTH))
fit.run()
'''


@unittest.skipUnless(shutil.which("mpiexec"), "needs mpiexec")
class RealRanksTest(OnRanks):
    def test_three_real_ranks(self):
        """Two ranks compute and one saves."""
        root = str(pathlib.Path(__file__).resolve().parents[1])
        script = os.path.join(self._dir.name, "fit.py")
        pathlib.Path(script).write_text(SCRIPT)
        env = {**os.environ, "PYTHONPATH": os.pathsep.join([root, os.environ.get("PYTHONPATH", "")]),
               "OMPI_MCA_rmaps_base_oversubscribe": "1", "PRTE_MCA_rmaps_default_mapping_policy": ":oversubscribe",
               "OMPI_ALLOW_RUN_AS_ROOT": "1", "OMPI_ALLOW_RUN_AS_ROOT_CONFIRM": "1", "LINE_START_FACTOR": "2e-3"}
        out = subprocess.run(["mpiexec", "-n", "3", sys.executable, "-W", "ignore", script, self._dir.name], env=env,
                             cwd=root, capture_output=True, text=True, timeout=300)
        self.assertEqual(out.returncode, 0, (out.stdout + out.stderr)[-4000:])
        parts = [line.split() for line in re.findall(r"PART (.*)", out.stdout)]
        self.assertEqual([x[:1] + x[2:] for x in parts],
                         [["0", "0", "0", "2", "3.0"], ["1", "1", "2", "4", "7.0"]] * 2)
        self.assertEqual(len({x[1] for x in parts}), 2)  # two processes
        errors = re.findall(r"ERROR (.*)", out.stdout)
        self.assertEqual(len(errors), 2)
        self.assertRegex(errors[0], "RemoteWorkerError rank 1 failed op='run_on_ranks' move='Shares.fails': KeyError")


if __name__ == "__main__":
    unittest.main()

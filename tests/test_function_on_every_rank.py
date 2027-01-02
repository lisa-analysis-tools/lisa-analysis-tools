"""A function in a fit on several MPI ranks: it is called on every rank, for the walkers of this rank.

It is written once and gives what it gives in one process. ``FakeWorld`` runs the ranks as threads; the last
test starts real ones.
"""

import copy
import logging
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
from eryn.moves import Move as ErynMove
from eryn.moves import StretchMove
from eryn.priors import Normal, UniformDistribution

from lisatools.domains import WDMSignal
from lisatools.globalfit import FunctionOperator, Operator, branch_view
from lisatools.globalfit.communication.fakecomm import FakeWorld
from lisatools.globalfit.communication.ranks import prepare_rank
from lisatools.globalfit.hdfbackend import GFHDFBackend, MBHHDFBackend
from lisatools.globalfit.moves import GlobalFitOperator
from lisatools.globalfit.run import GlobalFit
from lisatools.globalfit.state import GBState, GFState, MBHState
from tests._line_fit import PRIORS, TRUTH, add_to_data, blank_fit, in_domain, line_template, log_like_by_hand
from tests.test_branch_view import EveryRankMove
from tests.test_slice_move import check_moments

START = np.array([[-21.52, 3.004], [-21.47, 2.998], [-21.5, 3.001], [-21.55, 2.995]])
LOUD = np.array([[-21.0, 7.0], [-21.2, 9.0]])
STEPS = np.array([[0.02, 0.0], [-0.02, 0.0], [0.0, 2e-3], [0.0, -2e-3]])


def downhill(model, state):
    """Goes to the best of four neighbours. Needs no random numbers."""
    view = branch_view(model, state, "line")
    accepted = np.zeros(state.log_like.shape)
    for w in view.walkers:
        old = view.coords(w)[0]
        with view.conditional_residual(w):
            values = [view.log_like(w, old + step) for step in STEPS]
            if max(values) > view.log_like(w, old):
                view.commit(w, old + STEPS[int(np.argmax(values))])
                accepted[0, w] = 1
    return state, accepted


def downhill_own(model, state):
    """The same where the line is in the residual already."""
    x = state.branches["line"].coords[0]
    accepted = np.zeros(state.log_like.shape)
    for w, walker in enumerate(model.analysis_container_arr):
        if not model.own_sources["line"][w, 0]:
            continue
        old = x[w, 0].copy()
        values = [walker.calculate_signal_likelihood({"line": old + step}) for step in STEPS]
        if max(values) > walker.calculate_signal_likelihood({"line": old}):
            x[w, 0] = old + STEPS[int(np.argmax(values))]
            accepted[0, w] = 1
    return state, accepted


def low(state):
    return state.branches["line"].coords[..., 1] < 3.0005


def halve_the_ladder(model, state):
    """Moves the sources of a branch with temperatures."""
    view = branch_view(model, state, "mbh")
    for w in view.walkers:
        view.commit(w, view.coords(w) + [1e-3, 1e-4])


class OnRanks(unittest.TestCase):
    """Runs the same fit in one process and on several ranks."""

    def setUp(self):
        self._dir = tempfile.TemporaryDirectory(prefix="gf_every_rank_")
        self.addCleanup(self._dir.cleanup)
        self.count = 0

    def run_on(self, ranks, add, nwalkers=4, iterations=4, ladder=False, change=None, start=START):
        """A run with ``ranks`` ranks that compute, and one that saves. ``add(fit)`` adds the operators on every
        rank, and ``change(fit, rank)`` does something on one of them. Returns the fits of the ranks and the last
        sample of the store."""
        self.count += 1
        folder = os.path.join(self._dir.name, f"run_{self.count}")

        def one_rank(rank, comm):
            fit = blank_fit(folder, nwalkers=nwalkers)
            fit.general.num_iterations, fit.general.random_seed = iterations, 5
            fit.add_branch("line", ndim=2, priors=PRIORS, signal_gen=line_template, injection=TRUTH[None, :],
                           operators=[])
            if ladder:
                fit.add_branch("mbh", ndim=2, nleaves_max=2, signal_gen=line_template, ntemps=3, injection=LOUD,
                               priors={0: UniformDistribution(-23.0, -20.0), 1: UniformDistribution(6.0, 10.0)},
                               operators=[], sub_state=MBHState, sub_backend=MBHHDFBackend)
                fit.add_operator(lambda model, state: None, name="nothing", branch="mbh")
            add(fit)
            if change is not None:
                change(fit, rank)
            if comm is not None:
                prepare_rank(fit, comm)
            fit.build()
            add_to_data(fit, line_template(*TRUTH), *([line_template(*x) for x in LOUD] if ladder else []))
            run = GlobalFit(fit, comm)
            load = run.load_info

            def load_info(priors):
                state = load(priors)
                state.branches["line"].coords[0, :, 0] = start[:nwalkers]
                if ladder:
                    sub = state.sub_states["mbh"]  # every temperature and walker at a place of its own
                    sub.coords[:] = LOUD + 1e-3 * np.arange(sub.inds.size).reshape(*sub.inds.shape, 1)
                    sub.sync_cold_row(state, "mbh")
                return state

            run.load_info = load_info
            run.run_global_fit()
            return fit

        size = 1 if ranks == 1 else ranks + 1
        fits = FakeWorld(size, timeout=120.0).run(one_rank)
        store = GFHDFBackend(fits[0].general_info.main_file_path,
                             sub_backend=fits[0].engine_info.branch_backends,
                             sub_state_bases=fits[0].engine_info.branch_states)
        return fits, store

    def check_same(self, one, other):
        """Two stores: parameters, likelihoods, priors and the accepted steps."""
        self.assertEqual(one.iteration, other.iteration)
        for name, chain in one.get_chain().items():
            np.testing.assert_allclose(other.get_chain()[name], chain, rtol=1e-10, err_msg=name)
            np.testing.assert_array_equal(other.get_inds()[name], one.get_inds()[name])
        np.testing.assert_allclose(other.get_log_like(), one.get_log_like(), rtol=1e-7, atol=1e-9)
        np.testing.assert_allclose(other.get_log_prior(), one.get_log_prior(), rtol=1e-12)
        np.testing.assert_array_equal(other.accepted, one.accepted)


class SameResultTest(OnRanks):
    def test_without_random_numbers_it_gives_what_one_process_gives(self):
        for name, function, keywords in (
            ("full", downhill, {}),
            ("own", downhill_own, dict(residual="own")),
            ("list", downhill_own, dict(residual=["line"])),
            ("choose", downhill_own, dict(residual=low, stay_open=True)),
            ("undo", downhill_own, dict(residual=low, drift="undo")),
        ):
            def add(fit):
                fit.add_operator(function, branch="line", **keywords)

            with self.subTest(name=name), mock.patch.dict(os.environ, GF_RESIDUAL_CHECK="1"):
                _, one = self.run_on(1, add)
                chain = one.get_chain()["line"][:, 0, :, 0]
                moved = np.any(chain[-1] != START, axis=-1)
                self.assertTrue(np.all(moved) if name != "choose" and name != "undo" else 0 < moved.sum(), moved)
                for ranks in (2, 4):
                    fits, several = self.run_on(ranks, add)
                    self.check_same(one, several)
                own = fits[0].recipe.get_operator(function.__name__).own_sources  # of all walkers
                self.assertEqual({k: v.shape for k, v in own.items()}, {} if name == "full" else {"line": (4, 1)})

    def test_the_log_likelihood_is_that_of_the_parameters(self):
        fits, store = self.run_on(4, lambda fit: fit.add_operator(downhill, branch="line"))
        data, last = fits[0].general_info.input_data_residual_array, store.get_last_sample()
        noise = fits[0].general_info.sensitivity_backend("test", **fits[0].general_info.fixed_psd_kwargs)
        for w in range(4):
            residual = data.arr - in_domain(line_template(*last.branches["line"].coords[0, w, 0]), data.settings)
            np.testing.assert_allclose(last.log_like[0, w], log_like_by_hand(residual, noise), rtol=1e-8, atol=1e-9)

    def test_where_it_runs(self):
        """Every rank has its own walkers."""
        seen = {}

        def look(model, state):
            walkers = state.branches["line"].coords.shape[1]
            self.assertEqual(len(model.analysis_container_arr), walkers)
            self.assertEqual(state.log_like.shape, (1, walkers))
            seen.setdefault(threading.current_thread().name, []).append(walkers)

        self.run_on(2, lambda fit: fit.add_operator(look, branch="line"), iterations=3)
        self.assertEqual(list(seen.values()), [[2, 2, 2]] * 2)

    def test_a_branch_with_temperatures(self):
        def add(fit):
            fit.add_operator(halve_the_ladder, branch="line")  # its branch is another one, on purpose
            fit.add_operator(downhill, name="other", branch="line")

        (_, one), (fits, several) = self.run_on(1, add, ladder=True), self.run_on(4, add, ladder=True)
        self.check_same(one, several)
        a, b = one.get_last_sample(), several.get_last_sample()
        b.sub_states["mbh"].check_cold_row(b, "mbh")
        np.testing.assert_allclose(b.sub_states["mbh"].coords, a.sub_states["mbh"].coords, rtol=1e-12)
        self.assertFalse(np.allclose(a.sub_states["mbh"].coords[0], a.sub_states["mbh"].coords[1]))

    def test_every_second_iteration(self):
        def add(fit):
            fit.add_operator(downhill, branch="line").every = 2

        self.check_same(self.run_on(1, add)[1], self.run_on(4, add)[1])


class InAClass(GlobalFitOperator, ErynMove):
    """A class of the user that knows nothing of ranks."""

    def __init__(self, function):
        GlobalFitOperator.__init__(self, name="class")
        ErynMove.__init__(self)
        self.function, self.calls = function, 0

    def propose(self, model, state):
        self.calls += 1
        return self.function(model, state)


class Entry(Operator):
    def __init__(self, function, **keywords):
        super().__init__("class", **keywords)
        self.function = function

    def setup(self, ctx):
        return InAClass(self.function)


class ClassTest(OnRanks):
    def test_a_class_works_like_a_function(self):
        for function, keywords in ((downhill, {}), (downhill_own, dict(residual="own"))):
            with self.subTest(function=function.__name__):
                _, one = self.run_on(1, lambda fit: fit.add_operator(function, branch="line", **keywords))
                for make in (InAClass, Entry):
                    _, several = self.run_on(
                        4, lambda fit: fit.add_operator(make(function), branch="line", **keywords))
                    self.check_same(one, several)


class DistributionTest(OnRanks):
    def test_the_default_operator_on_four_ranks(self):
        """One walker on each rank, against the exact posterior of a linear source."""
        made = []

        class Template:
            """Two shapes that overlap, in the domain of the data of its fit."""

            def __init__(self, fit):
                self.fit = fit

            def shapes(self):
                settings = self.fit.general_info.domain_settings
                return [in_domain(line_template(-21.5, f), settings) for f in (3.0, 3.1)], settings

            def __call__(self, x0, x1):
                (a, b), settings = self.shapes()
                return WDMSignal(x0 * a + x1 * b, settings)

            def __deepcopy__(self, memo):
                return self

        sigma = np.array([0.02, 0.03])

        def add(fit):
            template = Template(fit)
            made.append((fit, template))
            fit.add_branch("mine", ndim=2, signal_gen=template, injection=[[1.0, 2.0]],
                           priors={i: Normal(float(i + 1), sigma[i]) for i in range(2)})
            fit.add_operator(lambda model, state: None, name="nothing", branch="line")

        def add_source(fit, rank):
            build = fit.build

            def with_source(*args, **kwargs):
                build(*args, **kwargs)
                template = next(t for f, t in made if f is fit)
                fit.general_info.input_data_residual_array.add_signal(template(1.02, 1.96))

            fit.build = with_source

        fits, store = self.run_on(4, add, iterations=350, change=add_source, start=np.tile(TRUTH, (4, 1)))
        template = next(t for f, t in made if f is fits[0])
        shapes = np.array(template.shapes()[0])
        noise = fits[0].general_info.sensitivity_backend("test", **fits[0].general_info.fixed_psd_kwargs).invC
        weighted = np.einsum("niab,ijab->njab", shapes, noise)
        precision = np.einsum("niab,miab->nm", weighted, shapes)
        cov = np.linalg.inv(precision + np.diag(sigma**-2.0))
        mean = cov @ (precision @ [1.02, 1.96] + np.array([1.0, 2.0]) / sigma**2)
        check_moments(self, store.get_chain()["mine"][20:, 0, :, 0], mean, cov)


class OnTheHeadTest(OnRanks):
    """``on="head"``: an operator that looks at the fit."""

    def test_it_sees_all_parameters(self):
        seen = []

        def look(model, state):
            r = model.analysis_container_arr
            x = state.branches["line"].coords[0, 0, 0]
            r[0].add_signal_to_data({"line": x})  # and puts everything back, with rounding errors
            r[0].subtract_signal_from_data({"line": x})
            seen.append((state.branches["line"].coords.shape[1], len(r), state.log_like.copy()))

        def add(fit):
            fit.add_operator(downhill, branch="line")
            fit.add_operator(look, on="head")

        def without(fit):
            fit.add_operator(downhill, branch="line")

        _, store = self.run_on(4, add, iterations=3)
        self.assertEqual([x[:2] for x in seen], [(4, 1)] * 3)
        np.testing.assert_allclose(np.array([x[2] for x in seen])[:, 0], store.get_log_like()[:, 0], rtol=1e-12)
        self.check_same(self.run_on(4, without, iterations=3)[1], store)

    def test_it_may_not_change_anything(self):
        def parameters(model, state):
            state.branches["line"].coords[0, 3, 0, 0] += 1e-3

        def residual(model, state):
            model.analysis_container_arr[0].data.arr[0, 3, 4] *= 1 + 1e-6

        for function, text in ((parameters, "the parameters of 'line'"), (residual, "a residual")):
            with self.subTest(function=function.__name__):
                with self.assertRaisesRegex(RuntimeError, f'{function.__name__}.*on="head".*{text}.*first rank only'):
                    self.run_on(2, lambda fit: fit.add_operator(function, branch="line", on="head"))
                self.run_on(1, lambda fit: fit.add_operator(function, branch="line", on="head"))  # as always

        with self.assertRaisesRegex(RuntimeError, 'on="head".*residual= does not work here'):
            self.run_on(2, lambda fit: fit.add_operator(downhill, branch="line", on="head", residual="own"))
        with self.assertRaisesRegex(RuntimeError, "2 of 4 walkers.*on=\"head\""):
            self.run_on(2, lambda fit: fit.add_operator(downhill, branch="line", on="head"))

    def test_the_argument(self):
        fit = blank_fit(self._dir.name)
        with self.assertRaisesRegex(ValueError, '"every_rank".*"head"'):
            fit.add_operator(downhill, on="rank 0")
        self.assertEqual(fit.add_operator(downhill).on, "every_rank")
        self.assertEqual(fit.add_operator(Entry(downhill), on="head").on, "head")
        with self.assertRaisesRegex(ValueError, "'psd_pe' is a ready-made operator.*on="):
            fit.add_operator("psd_pe", on="head")
        ctx = SimpleNamespace(layout=None, curr=None)
        for runtime in (StretchMove(), EveryRankMove(SimpleNamespace(ntemps=1, nwalkers=4), "line")):
            entry = fit.add_operator(runtime, name=type(runtime).__name__, on="head")
            with self.assertRaisesRegex(ValueError, f"{type(runtime).__name__}.*decides itself"):
                entry.materialize(ctx)


class ErrorsTest(OnRanks):
    def test_an_operator_that_is_not_on_every_rank(self):
        def add(fit):
            fit.add_operator(downhill, branch="line")

        def only_on(there):
            def change(fit, rank):
                if rank in there:
                    fit.add_operator(lambda model, state: None, name="extra")
            return change

        for there, text in (((0,), "not on rank 1: 'extra'"), ((1,), "on rank 1 and not on the first one: 'extra'")):
            with self.subTest(there=there), self.assertRaisesRegex(RuntimeError, f"{text}.*same script"):
                self.run_on(2, add, change=only_on(there))

    def test_an_error_on_a_rank(self):
        def fails(model, state):
            if state.branches["line"].coords[0, 0, 0, 0] == START[2, 0]:
                raise KeyError("the user's code")

        with self.assertRaisesRegex(Exception, r"rank 1 failed.*'fails'.*the user's code"):
            self.run_on(2, lambda fit: fit.add_operator(fails, branch="line"))

        def other_source(model, state):
            state.branches["line"].coords[0] += 1e-3

        with self.assertRaisesRegex(Exception, "did not ask for: branch 'line'"):
            self.run_on(2, lambda fit: (fit.add_operator(downhill, branch="line"),
                                        fit.add_operator(other_source, branch="mbh", residual="own")), ladder=True)

    def test_ranks_that_share_a_walker(self):
        with self.assertRaisesRegex(RuntimeError, "'downhill' cannot run when several ranks share a walker"):
            self.run_on(2, lambda fit: fit.add_operator(downhill, branch="line"), nwalkers=1)
        self.run_on(2, lambda fit: fit.add_operator(lambda model, state: None, name="look", branch="line", on="head"),
                    nwalkers=1)

    def test_the_temperatures_of_galactic_binaries_stay_on_the_head(self):
        """They are large. A function that changes their parameters has to say so."""
        def one_branch(sub_state):
            return SimpleNamespace(tempered_initialized=True) if sub_state is None else sub_state

        gb = GBState(None)
        gb.initialize_tempered(2, 2, 3, 4)
        sub_states = {"gb": gb, "mbh": one_branch(None), "line": None}
        layout = SimpleNamespace(is_single=lambda: False, replica_mode=False)
        ctx = SimpleNamespace(layout=layout, state=SimpleNamespace(sub_states=sub_states),
                              curr=SimpleNamespace(fanout=None, rank=0))
        for keywords, travel, behind in ((dict(branch="line"), ["mbh"], ["gb"]), (dict(branch="gb"), ["gb", "mbh"], []),
                                         (dict(residual=["gb"]), ["gb", "mbh"], [])):
            operator = FunctionOperator(lambda model, state: None, **keywords)
            operator._choose_the_ranks(ctx)
            self.assertEqual((operator.fanout_branches, operator._left_behind), (travel, behind))

        def moves_a_binary(model, state):
            state.branches["gb"].coords[0, 1, 2, 0] += 1.0
            return state, None

        operator = FunctionOperator(moves_a_binary, branch="line", sync_log_like=False)
        operator._choose_the_ranks(ctx)
        state = GFState({"gb": np.zeros((1, 2, 3, 4)), "line": np.zeros((1, 2, 1, 2))},
                        sub_state_bases={"gb": None, "line": None}, log_like=np.zeros((1, 2)))
        with self.assertRaisesRegex(ValueError, "'moves_a_binary' changed the parameters of 'gb'.*branch='gb'"):
            operator.propose(SimpleNamespace(analysis_container_arr=None), state)

        state.sub_states["gb"], state.sub_state_bases = None, {"gb": GBState, "line": None}
        with self.assertRaisesRegex(ValueError, "galactic binaries"):
            branch_view(SimpleNamespace(analysis_container_arr=[SimpleNamespace(model_names=["gb"])] * 2), state, "gb")

    def test_the_log_says_who_runs_on_the_head(self):
        def add(fit):
            fit.add_operator(downhill, branch="line")
            fit.add_operator(lambda model, state: None, name="look", on="head")

        with self.assertLogs("GlobalFit", logging.WARNING) as logs:
            self.run_on(2, add, iterations=1)
        lines = [line for line in logs.output if "HEAD ALONE" in line]
        self.assertTrue(lines)
        self.assertRegex(lines[0], r"\['look'\]")


SCRIPT = '''
"""One function, for any number of ranks: mpiexec -n 3 python this_file.py FOLDER"""
import sys

import numpy as np
from mpi4py import MPI

from tests._line_fit import PRIORS, TRUTH, add_to_data, blank_fit, line_template
from tests.test_function_on_every_rank import downhill


def draw(model, state):
    print("DRAW", state.log_like.shape[1], model.random.rand(), flush=True)


fit = blank_fit(sys.argv[1], nwalkers=4)
fit.general.num_iterations, fit.general.random_seed = 4, 5
fit.add_branch("line", ndim=2, priors=PRIORS, signal_gen=line_template, injection=TRUTH[None, :],
               operators=[downhill, draw])
fit.build()
add_to_data(fit, line_template(*TRUTH))
np.random.seed(3)  # the same starting points
fit.run()
if MPI.COMM_WORLD.Get_rank() == 0:
    print("STORE", fit.general_info.main_file_path)
'''


@unittest.skipUnless(shutil.which("mpiexec"), "needs mpiexec")
class RealRanksTest(OnRanks):
    def test_three_real_ranks(self):
        """Two ranks compute and one saves."""
        stores = []
        root = str(pathlib.Path(__file__).resolve().parents[1])
        script = os.path.join(self._dir.name, "fit.py")
        pathlib.Path(script).write_text(SCRIPT)
        env = {**os.environ, "PYTHONPATH": os.pathsep.join([root, os.environ.get("PYTHONPATH", "")]),
               "OMPI_MCA_rmaps_base_oversubscribe": "1", "PRTE_MCA_rmaps_default_mapping_policy": ":oversubscribe",
               "OMPI_ALLOW_RUN_AS_ROOT": "1", "OMPI_ALLOW_RUN_AS_ROOT_CONFIRM": "1", "LINE_START_FACTOR": "2e-3"}
        for n in (1, 3):
            folder = os.path.join(self._dir.name, f"real_{n}")
            out = subprocess.run(["mpiexec", "-n", str(n), sys.executable, "-W", "ignore", script, folder], env=env,
                                 cwd=root, capture_output=True, text=True, timeout=300)
            self.assertEqual(out.returncode, 0, (out.stdout + out.stderr)[-4000:])
            stores.append(GFHDFBackend(*re.findall(r"STORE (\S+)", out.stdout)))
            draws = re.findall(r"DRAW (\d+) (\S+)", out.stdout)
            self.assertEqual([walkers for walkers, _ in draws], ["4"] * 4 if n == 1 else ["2"] * 8)
            self.assertEqual(len({u for _, u in draws}), len(draws))  # other random numbers on each rank
        self.assertEqual(stores[0].iteration, 4)
        self.assertGreater(stores[0].accepted.sum(), 3)
        self.check_same(*stores)


if __name__ == "__main__":
    unittest.main()

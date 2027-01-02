"""What an operator of the user is handed: the data minus everything, or a residual with its own sources back in it.

With ``residual=``, lisatools puts the templates of these sources back before the operator runs, and computes the
residual again from the parameters that it returns. Otherwise the operator puts back one source at a time.
"""

import copy
import logging
import os
import pickle
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
from eryn.moves import Move as ErynMove
from eryn.moves import StretchMove
from eryn.priors import UniformDistribution

from lisatools.globalfit import FunctionOperator, Operator, Recipe, SubBand, SubBands, branch_view
from lisatools.globalfit.branchview import settle
from lisatools.globalfit.communication.fakecomm import FakeWorld
from lisatools.globalfit.communication.ranks import prepare_rank
from lisatools.globalfit.hdfbackend import (
    EMRIHDFBackend,
    GFHDFBackend,
    MBHHDFBackend,
    SOBBHHDFBackend,
)
from lisatools.globalfit.moves import (
    GBSpecialStretchMove,
    GlobalFitOperator,
    PSDMove,
    ResidualAddOneRemoveOneMove,
    SliceMove,
)
from lisatools.globalfit.moves.globalfitmove import _does_its_own_bookkeeping, run_operator
from lisatools.globalfit.moves.walkerfanout import WalkerFanoutMixin
from lisatools.globalfit.run import GlobalFit
from lisatools.globalfit.state import EMRIState, GBState, GFState, MBHState, SOBBHState
from lisatools.sampling.ridge_fiber import RidgeGibbsMove
from tests._line_fit import (
    PRIORS,
    TRUTH,
    add_to_data,
    blank_fit,
    in_domain,
    line_template,
    log_like_by_hand,
)
from tests.test_slice_move import LIMIT, check_moments, errors_off

WIDE = {0: UniformDistribution(-23.0, -20.0), 1: UniformDistribution(6.0, 10.0)}
OTHER = np.array([[-21.0, 7.0], [-21.2, 9.0]])
STILL = np.array([-21.1, 12.0])
NAMES = ("line", "pair", "still")


def do_nothing(model, state):
    return state, None


CALLS = []


def counted(log10_amp, f_mhz):
    """The template function, which notes its calls in ``CALLS``."""
    CALLS.append(f_mhz)
    if f_mhz > 19.0:
        raise ValueError("outside the model")
    return line_template(log10_amp, f_mhz)


class InAFit(unittest.TestCase):
    """Three branches: "line" (one source), "pair" (none to two sources), "still" (one source)."""

    NWALKERS = 3

    def setUp(self):
        self._dir = tempfile.TemporaryDirectory(prefix="gf_own_")
        self.addCleanup(self._dir.cleanup)
        np.random.seed(3)

    def prepared(self, *moves):
        """A run with these operators, each ``(operator, keywords of add_operator)``. Those with a branch ask for
        ``residual="own"`` here, if they say nothing else."""
        fit = self.fit = blank_fit(self._dir.name, nwalkers=self.NWALKERS)
        fit.add_branch("line", ndim=2, priors=PRIORS, signal_gen=counted,
                       injection=TRUTH[None, :], operators=[])
        fit.add_branch("pair", ndim=2, nleaves_max=2, nleaves_min=0, priors=WIDE,
                       signal_gen=counted, operators=[])
        fit.add_branch("still", ndim=2, priors={0: WIDE[0], 1: UniformDistribution(11.0, 13.0)},
                       signal_gen=counted, injection=STILL[None, :], operators=[])
        for name in NAMES:
            fit.add_operator(do_nothing, name=f"nothing_{name}", branch=name)
        for function, keywords in moves:
            fit.add_operator(function, **{"residual": "own" if "branch" in keywords else None, **keywords})
        fit.build()
        self.data = add_to_data(fit, line_template(*TRUTH), line_template(*STILL),
                                *[line_template(*p) for p in OTHER])
        self.run_ = fit.prepare()
        self.model, self.state = self.run_.model, self.run_.state
        return self.run_

    def set_pair(self, coords, inds=True):
        """Give every walker these sources in "pair", residual included."""
        self.state.branches["pair"].coords[0], self.state.branches["pair"].inds[0] = coords, inds
        for w in range(self.NWALKERS):
            self.live(w)[:] = self.by_hand(w)
        self.state.log_like[0] = self.model.analysis_container_arr.likelihood(complex=False)

    def call(self, name):
        """One call of the move ``name``, as the fit does it."""
        self.state, accepted = self.fit.recipe.get_operator(name).propose(self.model, self.state)
        return accepted

    def sources(self, state, w, name):
        branch = state.branches[name]
        return branch.coords[0, w][branch.inds[0, w]]

    def by_hand(self, w, state=None, without=()):
        """The data minus the templates of all sources, except those of the branches ``without``."""
        out = self.data.arr.copy()
        for name in NAMES:
            if name not in without:
                for x in self.sources(state or self.state, w, name):
                    out -= in_domain(line_template(*x), self.data.settings)
        return out

    def live(self, w):
        return self.model.analysis_container_arr[w].data.arr

    def check(self, array, expected):
        np.testing.assert_allclose(array, expected, rtol=0, atol=1e-12 * np.abs(self.data.arr).max())

    def check_residuals(self):
        for w in range(self.NWALKERS):
            self.check(self.live(w), self.by_hand(w))

    def check_all(self, state=None):
        state = state or self.state
        for w in range(self.NWALKERS):
            self.check(self.live(w), self.by_hand(w, state))
            expected = log_like_by_hand(self.by_hand(w, state), self.model.analysis_container_arr[w].sens_mat)
            np.testing.assert_allclose(state.log_like[0, w], expected, rtol=1e-8)


def walk(names, size=(1e-3, 1e-4)):
    """A function that gives every source of the branches ``names`` other parameters."""

    def random_walk(model, state):
        for name in names:
            branch = state.branches[name]
            branch.coords[0] += size * model.random.randn(*branch.coords[0].shape)
        return state, None

    return random_walk


def births_and_deaths(model, state):
    """Draws the number of sources of "pair", their slots and parameters."""
    pair = state.branches["pair"]
    pair.inds[0] = model.random.rand(*pair.inds[0].shape) < 0.5
    pair.coords[0] = np.stack([model.random.uniform(-22, -21, pair.inds[0].shape),
                               model.random.uniform(6, 10, pair.inds[0].shape)], axis=-1)
    return state, None


def second_slot(state):
    """Picks the source in the second slot of "pair"."""
    mask = np.zeros(state.branches["pair"].inds.shape, dtype=bool)
    mask[:, :, 1] = True
    return mask


def move_second(model, state):
    state.branches["pair"].coords[0, :, 1] += 1e-3
    return state, None


class ResidualTest(InAFit):
    # -- the residual matches the parameters -----------------------------------------------

    def test_after_functions_that_only_change_parameters(self):
        def another_one(model, state):  # changes "line", with a view and with its own bookkeeping
            view = branch_view(model, state, "line")
            for w in view.walkers:
                view.commit(w, view.coords(w) + [1e-3, 1e-4])
                r, old = model.analysis_container_arr[w], view.coords(w)[0]
                r.add_signal_to_data({"line": old})
                r.subtract_signal_from_data({"line": old - 1e-4})
                state.branches["line"].coords[0, w, 0] = old - 1e-4
            return state, None

        run = self.prepared(
            (walk(["line"]), dict(name="default", branch="line")),
            (births_and_deaths, dict(branch="pair")),
            (another_one, dict(branch="line", residual="full")),
            (walk(["line", "pair"]), dict(name="joint", residual=["line", "pair"])),
            (move_second, dict(name="chosen", branch="pair", residual=second_slot)),
        )
        start, numbers = copy.deepcopy(self.state), set()
        with mock.patch.dict(os.environ, GF_RESIDUAL_CHECK="1"):  # the check by numbers agrees
            for _, state in run.sample(iterations=25, store=False):
                self.check_all(state)
                numbers |= {tuple(x) for x in state.branches["pair"].inds[0].tolist()}
        self.assertEqual(len(numbers), 4)  # no source, one in either slot, two
        self.assertFalse(np.any(state.branches["line"].coords == start.branches["line"].coords))
        np.testing.assert_array_equal(state.branches["still"].coords, start.branches["still"].coords)

    def test_what_the_function_sees(self):
        seen = {}

        def look(name):
            def function(model, state):
                seen[name] = [c.data.arr.copy() for c in model.analysis_container_arr], model.own_sources
            return function

        everything = np.ones((3, 2), dtype=bool)
        self.assertEqual(FunctionOperator(do_nothing, branch="line").residual, "full")
        self.prepared(
            (look("default"), dict(name="default", branch="line", residual=None)),
            (look("own"), dict(name="own", branch="line", residual="own")),
            (look("joint"), dict(name="joint", branch="line", residual=["line", "pair"])),
            (look("full"), dict(name="full", branch="line", residual="full")),
            (look("free"), dict(name="free")),  # no branch: nothing of its own
            (look("array"), dict(name="array", branch="pair", residual=second_slot)),
            (look("cold row"), dict(name="cold row", branch="pair", residual=lambda s: second_slot(s)[0])),
            (look("dict"), dict(name="dict", residual=lambda s: {"pair": second_slot(s), "line": everything[:, :1]})),
        )
        self.set_pair(OTHER, [[True, True], [True, True], [True, False]])
        second = [[False, True], [False, True], [False, False]]
        for name, without, own in (
            ("default", [], {}),
            ("own", ["line"], {"line": [[True]] * 3}),
            ("joint", ["line", "pair"], {"line": [[True]] * 3, "pair": [[True, True], [True, True], [True, False]]}),
            ("full", [], {}),
            ("free", [], {}),
            ("array", [], {"pair": second}),
            ("cold row", [], {"pair": second}),
            ("dict", ["line"], {"pair": second, "line": [[True]] * 3}),
        ):
            self.call(name)
            self.check_all()
            residuals, sources = seen[name]
            with self.subTest(name=name):
                self.assertEqual({key: mask.tolist() for key, mask in sources.items()}, own)
                for w in range(3):
                    expected = self.by_hand(w, without=without)
                    if name in ("array", "cold row", "dict") and w < 2:
                        expected += in_domain(line_template(*OTHER[1]), self.data.settings)
                    self.check(residuals[w], expected)
        self.assertEqual(self.model.own_sources, {})  # as in the loop over fit.sample()

    def test_what_the_function_leaves_in_the_residual_does_not_count(self):
        def subtracts_its_template(model, state):
            for w, c in enumerate(model.analysis_container_arr):
                state.branches["line"].coords[0, w, 0] += 1e-3
                c.subtract_signal_from_data({"line": state.branches["line"].coords[0, w, 0]})
            return state, None

        def leaves_rubbish(model, state):
            walk(["line"])(model, state)
            containers = model.analysis_container_arr
            containers[0].data.arr[:] = np.nan
            containers[1].data = line_template(-20.0, 5.0).transform(containers.settings)
            containers[2].data.arr = np.ones_like(containers[2].data.arr)
            return state, None

        def adds_and_subtracts(model, state):
            x = state.branches["line"].coords[0]
            accepted = np.zeros(state.log_like.shape)
            for w, c in enumerate(model.analysis_container_arr):
                def log_like(y):
                    c.subtract_signal_from_data({"line": y})
                    value = float(c.likelihood(complex=False))
                    c.add_signal_to_data({"line": y})
                    return value

                for _ in range(10):
                    new = x[w, 0] + [4e-3, 3e-4] * model.random.randn(2)
                    if np.log(model.random.rand()) < log_like(new) - log_like(x[w, 0]):
                        x[w, 0] = new
                        accepted[0, w] += 1
                c.subtract_signal_from_data({"line": new})  # and forgets what it has accepted
            return state, accepted

        functions = [subtracts_its_template, leaves_rubbish, adds_and_subtracts]
        self.prepared(*[(f, dict(branch="line")) for f in functions])
        for _ in range(3):
            for f in functions:
                with self.subTest(f=f.__name__):
                    signals = [c.data for c in self.model.analysis_container_arr]
                    before = self.state.branches["line"].coords.copy()
                    accepted = self.call(f.__name__)
                    self.assertTrue(np.any(self.state.branches["line"].coords != before))
                    self.check_all()
                    for w, c in enumerate(self.model.analysis_container_arr):
                        self.assertIs(c.data, signals[w])
                        self.assertTrue(np.shares_memory(
                            c.data.arr, self.model.analysis_container_arr.linear_data_arr[0]))
        self.assertTrue(np.any(accepted > 0))

    def test_a_function_that_puts_its_source_back_by_hand_is_warned(self):
        """It has the source in the residual twice, so its steps are wrong."""
        from tests.test_prepare_adjust_loop import random_walk

        def puts_back(model, state):
            x = state.branches["line"].coords[0, 1, 0]
            containers = model.analysis_container_arr
            containers.remove_signal_from_residual([line_template(*x).transform(containers.settings)], data_index=[1])

        def from_parameters(model, state):
            model.analysis_container_arr.apply_signal_from_params(
                +1, {"line": state.branches["line"].coords[0, :, 0]}, apply_transform=None)

        def subtracts_first(model, state):
            x = state.branches["line"].coords[0, 1, 0]
            view = branch_view(model, state, "line")
            view.log_like(1, x)  # does not count
            for w, c in enumerate(model.analysis_container_arr):
                c.subtract_signal_from_data({"line": x})
                c.add_signal_to_data({"line": x})
            with branch_view(model, state, "pair").conditional_residual(0):
                view.commit(0, x)

        def only_parameters(model, state):
            return walk(["line"])(model, state)

        bad, good = (random_walk, puts_back, from_parameters), (subtracts_first, do_nothing, only_parameters)
        self.prepared(*[(f, dict(branch="line")) for f in bad + good],
                      (random_walk, dict(name="full", branch="line", residual="full")),
                      (births_and_deaths, dict(branch="pair")))
        name = "lisatools.globalfit.branchview"
        for f in bad:
            with self.subTest(f=f.__name__), self.assertLogs(name, logging.WARNING) as logs:
                for _ in range(3):
                    self.call(f.__name__)
                    self.check_all()
            self.assertEqual(len(logs.output), 1)  # once
            self.assertRegex(logs.output[0], f"'{f.__name__}' adds.*there twice.*Delete the line.*residual=")
        with self.assertNoLogs(name, logging.WARNING):
            for f in good:
                self.call(f.__name__)
            self.call("full")
            self.check_all()
            self.call("births_and_deaths")
            branch_view(self.model, self.state, "line").commit(0, TRUTH)
            c = self.model.analysis_container_arr[0]
            c.add_signal_to_data({"line": TRUTH})  # outside of a function nobody looks

    def test_full_keeps_what_the_function_leaves(self):
        known = line_template(-21.3, 15.0)

        def removes_a_glitch(model, state):
            containers = model.analysis_container_arr
            containers.add_signal_to_residual([known.transform(containers.settings)] * len(containers))

        self.prepared((removes_a_glitch, dict(branch="line", residual="full")),
                      (walk(["line"]), dict(name="later", branch="line")))
        self.call("removes_a_glitch")
        self.call("later")  # does not bring it back
        for w in range(3):
            self.check(self.live(w), self.by_hand(w) - in_domain(known, self.data.settings))
        with mock.patch.dict(os.environ, GF_RESIDUAL_CHECK="1"):
            for name in ("later", "removes_a_glitch"):
                with self.assertRaisesRegex(ValueError, "walker 0 .*by hand"):
                    self.call(name)
        with mock.patch.dict(os.environ, GF_RESIDUAL_CHECK="0.999"):  # so much is allowed
            self.call("later")

    def test_a_new_state_may_come_back(self):
        def copies(model, state):
            new = GFState(state, copy=True)
            new.branches["line"].coords[0] += 1e-3
            return new, np.ones(state.log_like.shape)

        self.prepared((copies, dict(branch="line")))
        before = self.state
        np.testing.assert_array_equal(self.call("copies"), np.ones((1, 3)))
        self.assertIsNot(self.state, before)
        self.check_all()

    # -- the function raises ---------------------------------------------------------------

    def test_an_error_leaves_everything_as_it_was(self):
        def fails(model, state):
            births_and_deaths(model, state)
            walk(["line"])(model, state)
            model.analysis_container_arr[1].data.arr[:] = 0.0
            state.log_like[:] = 7.0
            raise KeyError("the user's code")

        def no_template(model, state):
            walk(["line"])(model, state)
            state.branches["line"].coords[0, 1, 0, 1] = 20.0  # the template function raises
            return state, None

        def other_branch(model, state):
            return walk(["line", "still"])(model, state)

        def first_slot(model, state):
            state.branches["pair"].coords[0, 2, 0] += 1e-3

        def first_slot_dies(model, state):
            state.branches["pair"].inds[0, 0, 0] = False

        def other_birth(model, state):
            state.branches["pair"].inds[0] = True

        self.prepared(
            (births_and_deaths, dict(branch="pair")),
            (fails, dict(residual=["line", "pair"])),
            (no_template, dict(branch="line")),
            (other_branch, dict(residual=["line", "pair"])),
            (first_slot, dict(branch="pair", residual=second_slot)),
            (first_slot_dies, dict(branch="pair", residual=second_slot)),
            (other_birth, dict(branch="line")),
        )
        self.set_pair(OTHER, [[True, False], [False, True], [True, True]])
        before = copy.deepcopy(self.state)
        ask = '.*residual="full"'
        for name, error, text in (
            ("fails", KeyError, "the user's code"),
            ("no_template", ValueError, "outside the model"),
            ("other_branch", ValueError, r"'still', walker 0, slot\(s\) \[0\]" + ask),
            ("first_slot", ValueError, r"'pair', walker 2, slot\(s\) \[0\]"),
            ("first_slot_dies", ValueError, r"'pair', walker 0, slot\(s\) \[0\]"),
            ("other_birth", ValueError, "'pair'.*did not ask for" + ask),
        ):
            with self.subTest(name=name):
                with self.assertRaisesRegex(error, text):
                    self.call(name)
                for branch in NAMES:
                    for what in ("coords", "inds"):
                        np.testing.assert_array_equal(getattr(self.state.branches[branch], what),
                                                      getattr(before.branches[branch], what))
                np.testing.assert_array_equal(self.state.log_like, before.log_like)
                self.check_all()
        self.call("births_and_deaths")  # nothing is left open
        self.check_all()

    def test_an_error_before_the_function_runs(self):
        self.prepared((walk(["line"]), dict(name="joint", residual=["line", "still"])))
        before = [self.live(w).copy() for w in range(3)]
        self.state.branches["still"].coords[0, 2, 0, 1] = 20.0  # somebody left nonsense in the last one
        with self.assertRaisesRegex(ValueError, "outside the model"):
            self.call("joint")
        for w in range(3):
            self.check(self.live(w), before[w])
        self.state.branches["still"].coords[0, 2, 0, 1] = 12.0
        self.call("joint")

    # -- a choice that depends on the parameters -------------------------------------------

    def test_sources_that_enter_and_leave_the_selection(self):
        """Every source is subtracted once, with its new parameters, wherever it is at the end."""
        def below_8(state):
            return state.branches["pair"].coords[..., 1] < 8.0

        def sets(coords, inds=((True, True),) * 3, touch=True):
            def function(model, state):
                own, pair = model.own_sources["pair"], state.branches["pair"]
                np.testing.assert_array_equal(own, pair.inds[0] & (pair.coords[0, ..., 1] < 8.0))
                if touch:  # out of the selection and back
                    pair.coords[0][own] = [-21.0, 9.7]
                    branch_view(model, state, "pair").log_like(0, pair.coords[0, 0][pair.inds[0, 0]])
                pair.coords[0], pair.inds[0] = coords, inds
                return state, np.ones(state.log_like.shape)
            return function

        a, b = [-21.0, 7.0], [-21.2, 9.0]
        one, none = [True, False], [False, False]
        steps = {
            "drifts out": sets([[[-21.1, 8.5], b]] * 3),
            "in the meantime only": sets([[[-21.1, 7.5], b]] * 3),
            "has died": sets([[a, b]] * 3, [[False, True]] * 3),
            "born inside and outside": sets([[[-21.3, 6.5], b], [[-21.3, 9.5], b], [[-21.3, 7.9], b]]),
        }
        self.prepared(*[(f, dict(name=name, branch="pair", residual=below_8)) for name, f in steps.items()])
        for name, start in (("drifts out", [[True, True]] * 3), ("in the meantime only", [[True, True]] * 3),
                            ("has died", [[True, True]] * 3), ("born inside and outside", [[False, True]] * 3)):
            with self.subTest(name=name):
                self.set_pair([a, b], start)
                np.testing.assert_array_equal(self.call(name), np.ones((1, 3)))  # nothing is undone
                self.check_all()
        self.set_pair([a, b], [one, none, one])  # the slot of a source that died gets a new one
        fit_sets = sets([[[-21.3, 9.9], b]] * 3, [one, one, one])
        self.fit.recipe.get_operator("has died").fn = fit_sets
        self.call("has died")
        self.check_all()

    def test_picked_because_another_source_moved(self):
        def lowest(state):  # one source: the one with the lowest frequency
            pair = state.branches["pair"]
            return pair.coords[..., 1] == pair.coords[..., 1].min(axis=-1, keepdims=True)

        def overtakes(model, state):
            state.branches["pair"].coords[0, :, 0, 1] = 9.5

        def moves_the_wrong_one(model, state):
            overtakes(model, state)
            state.branches["pair"].coords[0][lowest(state)[0]] += 1e-3  # asks again by itself

        self.prepared(*[(f, dict(branch="pair", residual=lowest)) for f in (overtakes, moves_the_wrong_one)])
        self.set_pair(OTHER)
        self.call("overtakes")
        np.testing.assert_array_equal(self.state.branches["pair"].coords[0], [[[-21.0, 9.5], OTHER[1]]] * 3)
        self.check_all()
        self.set_pair(OTHER)
        with self.assertRaisesRegex(ValueError, r"walker 0, slot\(s\) \[1\].*in your selection now.*own_sources"):
            self.call("moves_the_wrong_one")
        self.check_all()

    def test_stay_open(self):
        """A source that the operator has had is handed over again, until it dies."""
        had = []

        def loud(state):
            return state.branches["pair"].coords[..., 0] > -21.1

        def step(model, state):
            had.append(model.own_sources["pair"].tolist())
            own = model.own_sources["pair"]
            if fainter:
                state.branches["pair"].coords[0][own] -= [0.5, 0.0]
            return state, None

        keywords = dict(branch="pair", residual=loud)
        self.prepared((step, dict(name="stays", stay_open=True, **keywords)), (step, dict(name="forgets", **keywords)),
                      (step, dict(name="by attribute", branch="pair", residual=SubBand("pair", 6.5, 7.5))))
        pair, both, first, none = self.state.branches["pair"], [True, True], [True, False], [False, False]
        operator = self.fit.recipe.get_operator("stays")

        fainter = True  # both operators make the first source fainter than what they pick
        for name, second_time in (("stays", first), ("forgets", none)):
            had.clear()
            self.set_pair(OTHER)
            self.call(name)
            self.call(name)
            with self.subTest(name=name):
                self.assertEqual(had, [[first] * 3, [second_time] * 3])
                self.check_all()
        fainter = False
        self.set_pair(OTHER - [1.0, 0.0])
        had.clear()
        self.call("stays")  # somebody else has made it faint
        self.assertEqual(had, [[first] * 3])
        np.testing.assert_array_equal(operator.own_sources["pair"], [first] * 3)
        self.set_pair(OTHER - [1.0, 0.0], [[False, True]] * 3)
        self.call("stays")  # it is dead
        self.set_pair(OTHER - [1.0, 0.0])
        self.call("stays")  # a faint new one in its slot
        self.assertEqual(had[1:], [[none] * 3, [none] * 3])
        self.check_all()

        had.clear()
        self.set_pair(OTHER)
        self.call("by attribute")
        pair.coords[0, 1, 0, 1] = 9.5  # moved out of the sub-band by somebody else
        self.set_pair(pair.coords[0].copy())
        self.call("by attribute")
        self.assertEqual(had, [[first] * 3, [first] * 3])
        self.set_pair([[-21.0, 9.5], OTHER[1]])
        for w in range(3):
            self.live(w)[:] = self.by_hand(w)
        again = self.fit.prepare()  # a new run: the memory is empty
        had.clear()
        again.state.branches["pair"].coords[0], again.state.branches["pair"].inds[0] = [[-21.0, 9.5], OTHER[1]], both
        self.model, self.state = again.model, again.state
        for w in range(3):
            self.live(w)[:] = self.by_hand(w)
        self.call("by attribute")
        self.assertEqual(had, [[none] * 3])

    def test_sub_bands(self):
        bands = SubBands("pair", [6.0, 7.5, 8.5])
        seen = []

        def step(model, state):
            own = model.own_sources["pair"]
            seen.append((own.tolist(), bands.numbers(state, own).tolist()))
            state.branches["pair"].coords[0][own] = np.array([[-21.0, 8.9]] * 6)[own.ravel()]
            return state, None

        self.prepared((step, dict(branch="pair", residual=bands)))
        x = np.array([[[-21.0, 7.0], [-21.0, 8.0]],       # one in each sub-band
                      [[-21.0, 7.5], [-21.0, 8.5]],       # an edge belongs to the upper one
                      [[-21.0, 5.0], [-21.0, 8.8]]])      # both are outside
        self.set_pair(x)
        self.call("step")
        own = self.fit.recipe.get_operator("step").own_sources["pair"]
        self.assertEqual(seen, [([[True, True], [True, False], [False, False]], [[0, 1], [1, -1], [-1, -1]])])
        np.testing.assert_array_equal(own, seen[0][0])
        # both have left for 8.9 in walker 0. A neighbour that lies inside the wider range is not handed over
        np.testing.assert_array_equal(bands.actual_edges(self.state, own), [
            [[6.0, 7.5], [7.5, 8.9]], [[6.0, 7.5], [7.5, 8.9]], [[6.0, 7.5], [7.5, 8.5]]])
        self.call("step")
        self.assertEqual(seen[1], (seen[0][0], [[1, 1], [1, -1], [-1, -1]]))
        self.check_all()

        self.assertEqual(repr(pickle.loads(pickle.dumps(bands))), "SubBands('pair', [6.0, 7.5, 8.5], parameter=1)")
        self.assertEqual(repr(SubBand("gb", 3, np.inf, parameter=0)), "SubBand('gb', 3.0, inf, parameter=0)")
        for edges in ([1.0], [1.0, 1.0], [2.0, 1.0]):
            with self.assertRaisesRegex(ValueError, "increase"):
                SubBands("gb", edges)

    def test_a_step_that_changes_the_choice_can_be_undone(self):
        def above_8(state):
            return state.branches["pair"].coords[..., 1] > 8.0

        new = np.array([[[-21.0, 7.0], [-21.3, 8.5]],    # still picked
                        [[-21.0, 7.0], [-21.3, 7.5]],    # not any more
                        [[-21.0, 7.0], [-21.3, 9.5]]])

        def jump(model, state):
            picked = model.own_sources["pair"]
            np.testing.assert_array_equal(picked, [[False, True]] * 3)
            state.branches["pair"].coords[0][picked] = new[picked]
            return state, np.ones(state.log_like.shape)

        def dies(model, state):
            state.branches["pair"].inds[0, [0, 2], 1] = False  # fine: a birth is the way back
            return state, np.ones(state.log_like.shape)

        def is_born(model, state):
            pair = state.branches["pair"]
            pair.inds[0, [0, 2], 1] = True
            pair.coords[0, [0, 2], 1] = [[-21.0, 8.8], [-21.0, 6.5]]  # picked, and not picked
            return state, np.ones(state.log_like.shape, dtype=bool)

        self.prepared(*[(f, dict(branch="pair", residual=above_8, drift="undo")) for f in (jump, dies, is_born)])
        self.set_pair(OTHER)
        pair = self.state.branches["pair"]
        np.testing.assert_array_equal(self.call("jump"), [[1, 0, 1]])
        np.testing.assert_array_equal(pair.coords[0], [new[0], OTHER, new[2]])
        self.check_all()
        np.testing.assert_array_equal(self.call("dies"), [[1, 1, 1]])
        self.check_all()
        np.testing.assert_array_equal(self.call("is_born"), [[True, True, False]])
        np.testing.assert_array_equal(pair.inds[0], [[True, True], [True, True], [True, False]])
        self.check_all()

    def test_many_undone_steps_are_reported(self):
        def above_8(state):
            return state.branches["pair"].coords[..., 1] > 8.0

        def leaves(model, state):
            state.branches["pair"].coords[0, :number, 1, 1] = 7.0

        def report():
            for _ in range(40):  # 120 steps
                self.call("leaves")
            return [line for line in logs.output if "undone" in line]

        self.prepared((leaves, dict(branch="pair", residual=above_8, drift="undo")),
                      (leaves, dict(name="keeps", branch="pair", residual=above_8)))
        self.set_pair(OTHER)
        with self.assertLogs("lisatools.globalfit.branchview", logging.INFO) as logs:
            number = 1
            self.assertRegex(*report(), r"'leaves': 34 of 102 steps were undone.*Reject every inner step")
        self.model.analysis_container_arr._open_work.undone.clear()
        with self.assertNoLogs("lisatools.globalfit.branchview", logging.INFO):
            number = 0
            for _ in range(40):
                self.call("leaves")
            number = 3
            for _ in range(40):
                self.set_pair(OTHER)
                self.call("keeps")

    # -- views inside ------------------------------------------------------------------------

    def test_views_inside(self):
        """A view gives the residual without exactly its branch, whatever was put back already."""
        done = []

        def look(model, state):
            views = {name: branch_view(model, state, name) for name in NAMES}
            for w in range(3):
                live = self.live(w).copy()
                for name, view in views.items():
                    new = view.coords(w) + 1e-4
                    with view.conditional_residual(w) as residual:
                        self.assertIs(residual, model.analysis_container_arr[w].data)
                        self.check(residual.arr, self.by_hand(w, state, without=[name]))
                        inside = view.log_like(w, new)
                        for other, second in views.items():  # a block in a block: both are out
                            with second.conditional_residual(w):
                                self.check(self.live(w), self.by_hand(w, state, without=[name, other]))
                        self.check(residual.arr, self.by_hand(w, state, without=[name]))
                    self.check(self.live(w), live)
                    outside = view.log_like(w, new)
                    self.assertAlmostEqual(inside, outside, delta=1e-9 * abs(outside))
                    by_hand = self.by_hand(w, state, without=[name])
                    for x in new:
                        by_hand -= in_domain(line_template(*x), self.data.settings)
                    expected = log_like_by_hand(by_hand, view.noise(w))
                    self.assertAlmostEqual(outside, expected, delta=1e-8 * abs(expected))
                last = {name: views[name].coords(w) + [1e-3, 1e-4] for name in writes}
                if writes == ["pair"]:
                    last["pair"][:-1] -= [1e-3, 1e-4]  # the first one was not picked
                templates = sum(in_domain(line_template(*x), self.data.settings)
                                - in_domain(line_template(*y), self.data.settings)
                                for name in writes for x, y in zip(views[name].coords(w), last[name]))
                for name in writes:
                    for inside in (True, False):
                        view, new = views[name], last[name] + (0 if inside else 0 * last[name])
                        if inside:
                            with view.conditional_residual(w):
                                view.commit(w, new)
                                self.check(self.live(w), self.by_hand(w, state, without=[name]))
                        else:
                            view.commit(w, new)
                        np.testing.assert_array_equal(view.coords(w), new)
                self.check(self.live(w), live)  # its sources are still in the residual
                self.assertTrue(np.any(templates != 0))
                if len(writes) == 2:  # a commit in the inner one of two blocks
                    with views["line"].conditional_residual(w), views["pair"].conditional_residual(w):
                        views["pair"].commit(w, last["pair"] + 1e-4)
                        views["line"].commit(w, last["line"] + 1e-4)
                    self.check(self.live(w), live)
            done.append(w)
            return state, None

        self.prepared(
            (look, dict(name="own", branch="line")),
            (look, dict(name="joint", residual=["line", "pair"])),
            (look, dict(name="chosen", branch="pair", residual=second_slot)),
        )
        self.set_pair(OTHER)
        for name, writes in (("own", ["line"]), ("joint", ["line", "pair"]), ("chosen", ["pair"])):
            with self.subTest(name=name):
                before = copy.deepcopy(self.state)
                self.call(name)
                for branch in writes:
                    self.assertTrue(np.any(self.state.branches[branch].coords != before.branches[branch].coords))
                self.check_all()
        self.assertEqual(len(done), 3)

    # -- what is kept between two calls ------------------------------------------------------

    def test_a_template_is_built_again_only_for_new_parameters(self):
        self.prepared(
            (walk(["line"]), dict(name="moves", branch="line")),
            (do_nothing, dict(branch="line")),
            (FunctionOperator(walk(["line"]), name="forgets", branch="line", residual="own", keep_templates=False), {}),
        )
        self.call("forgets")
        templates = self.model.analysis_container_arr._open_work.templates
        self.assertEqual(len(templates), 0)
        for name, calls in (("forgets", 6), ("moves", 6), ("moves", 3), ("do_nothing", 0), ("moves", 3)):
            CALLS.clear()
            self.call(name)
            self.assertEqual(len(CALLS), calls, name)
            self.check_all()
        self.assertEqual(len(templates), 3)  # one for each walker and branch
        CALLS.clear()
        view = branch_view(self.model, self.state, "line")
        view.commit(0, view.coords(0) + 1e-3)  # somebody else changes the source
        self.call("do_nothing")
        self.check_all()
        self.assertEqual(len(CALLS), 1)


class OneSourceTest(InAFit):
    """The recommended way: under the full residual, put back one source at a time."""

    def test_two_templates_for_each_source(self):
        """Not one for every source of the branch."""
        def one_after_the_other(model, state):
            view = branch_view(model, state, "pair")
            accepted = np.zeros(state.log_like.shape)
            for w in view.walkers:
                for i, old in enumerate(view.coords(w)):
                    new = old + [2e-3, 2e-4] * model.random.randn(2)
                    with view.conditional_residual(w, source=i) as residual:
                        seen.append((w, i, residual.arr.copy()))
                        change = view.log_like(w, new, source=i) - view.log_like(w, old, source=i)
                        if np.log(model.random.rand()) < change:
                            view.commit(w, new, source=i)
                            accepted[0, w] += 1
            return state, accepted

        self.prepared((one_after_the_other, dict(branch="pair", residual=None)))
        inds = np.array([[True, True], [False, True], [False, False]])
        self.set_pair(OTHER, inds)
        total = 0
        for _ in range(6):
            seen, before = [], self.state.branches["pair"].coords.copy()
            CALLS.clear()
            accepted = self.call("one_after_the_other")
            total += accepted.sum()
            self.assertEqual(len(CALLS), 2 * 3)  # three sources
            self.check_all()
            np.testing.assert_array_equal(self.state.branches["pair"].inds[0], inds)
            self.assertEqual([(w, i) for w, i, _ in seen], [(0, 0), (0, 1), (1, 0)])
            for w, i, residual in seen:  # the data minus everything but this one. The first has its new parameters
                expected = self.by_hand(w, without=["pair"])
                if (w, i) != (1, 0):
                    other = self.state.branches["pair"].coords[0, 0, 0] if i else before[0, 0, 1]
                    expected -= in_domain(line_template(*other), self.data.settings)
                self.check(residual, expected)
        self.assertGreater(total, 3)

    def test_the_numbers_of_one_source_are_those_of_the_branch(self):
        self.prepared()
        self.set_pair(OTHER)
        view = branch_view(self.model, self.state, "pair")
        live = self.live(1).copy()
        new = OTHER[1] + [1e-2, 1e-3]
        expected = view.log_like(1, [OTHER[0], new])
        self.assertAlmostEqual(view.log_like(1, new, source=1), expected, delta=1e-9 * abs(expected))
        self.check(self.live(1), live)
        with view.conditional_residual(1, source=0):  # a block in a block: both are out
            with view.conditional_residual(1, source=1):
                self.check(self.live(1), self.by_hand(1, without=["pair"]))
            with view.conditional_residual(1):
                self.check(self.live(1), self.by_hand(1, without=["pair"]))
                view.commit(1, new, source=1)
                self.check(self.live(1), self.by_hand(1, without=["pair"]))
            view.commit(1, OTHER[0] + 1e-3, source=0)
        np.testing.assert_array_equal(view.coords(1), [OTHER[0] + 1e-3, new])
        self.check(self.live(1), self.by_hand(1))
        copied = None
        with view.conditional_residual(1, source=1, copy=True) as copied:
            self.check(self.live(1), self.by_hand(1))
        self.check(copied.arr, self.by_hand(1) + in_domain(line_template(*new), self.data.settings))
        with self.assertRaisesRegex(KeyError, "the user's code"):
            with view.conditional_residual(1, source=1):
                raise KeyError("the user's code")
        self.check(self.live(1), self.by_hand(1))

        for call, error, text in ((lambda: view.log_like(1, new, source=2), IndexError, r"2 source\(s\) in 'pair'.*no source 2"),
                                  (lambda: view.commit(1, [new, new], source=1), ValueError, "at most 1 source"),
                                  (lambda: view.commit(1, [], source=1), ValueError, "at most 1 source")):
            with self.assertRaisesRegex(error, text):
                call()
        self.check(self.live(1), self.by_hand(1))

    def test_in_a_branch_with_a_ladder(self):
        """The cold row of the sub-state follows, and only the inner products of this source are forgotten."""
        with tempfile.TemporaryDirectory(prefix="gf_own_") as folder:
            ready_made = ReadyMadeSourcesTest()
            _, run = ready_made.prepared("mbh", do_nothing, folder, residual=None)
            sub = run.state.sub_states["mbh"]
            sub.d_h[:] = 5.0
            view = branch_view(run.model, run.state, "mbh")
            view.commit(2, view.coords(2)[1] + 1e-3, source=1)
            ready_made.check(run, run.state, "mbh")
            np.testing.assert_array_equal(np.isnan(sub.d_h), [[False, False], [False, False], [False, True]])


class SettleTest(unittest.TestCase):
    """Every source that is alive at the end is subtracted once: either it has never been taken out
    of the model, and is as before, or it is in the list of those to subtract."""

    def settle(self, **slots):
        """``slots``: what happens to one source, ``(old, picked, new, again)``. ``old`` and ``new``
        are its parameter, or ``None`` for an empty slot."""
        old, picked, new, again = (np.array([x], dtype=object) for x in zip(*slots.values()))

        def cold(values):
            alive = np.array([[x is not None for x in values[0]]])
            return np.array([[[0.0 if x is None else x] for x in values[0]]]), alive

        subtract, differs = settle("gb", cold(old), cold(new), picked.astype(bool), again.astype(bool))
        alive = cold(new)[1]
        untouched = cold(old)[1] & ~picked.astype(bool)
        np.testing.assert_array_equal(subtract ^ untouched, alive)  # exactly once
        self.assertFalse(np.any(subtract & untouched))
        return dict(zip(slots, subtract[0].tolist())), bool(differs[0])

    def test_each_case(self):
        for text, what, subtract, way_back in (
            ("picked, and still is", (1.0, True, 2.0, True), True, True),
            ("picked, not moved", (1.0, True, 1.0, True), True, True),
            ("picked, has left the selection", (1.0, True, 2.0, False), True, False),
            ("picked, and has died", (1.0, True, None, True), False, True),
            ("born in the selection", (None, False, 2.0, True), True, True),
            ("born outside", (None, False, 2.0, False), True, False),
            ("an empty slot that was picked, now used", (None, True, 2.0, True), True, True),
            ("never picked", (1.0, False, 1.0, False), False, True),
            ("picked at the end only, because of another source", (1.0, False, 1.0, True), False, False),
            ("empty", (None, True, None, False), False, True),
        ):
            with self.subTest(text):
                self.assertEqual(self.settle(x=what, other=(5.0, False, 5.0, False)),
                                 ({"x": subtract, "other": False}, not way_back))
        # picked and died, and the slot is used for a new one
        self.assertEqual(self.settle(x=(1.0, True, 9.0, True)), ({"x": True}, False))

    def test_a_source_that_was_not_asked_for(self):
        for text, what in (("moved", (1.0, False, 2.0, False)), ("moved into the selection", (1.0, False, 2.0, True)),
                           ("died", (1.0, False, None, False)), ("replaced", (1.0, False, 9.0, True))):
            with self.subTest(text), self.assertRaisesRegex(
                    ValueError, r"did not ask for: branch 'gb', walker 0, slot\(s\) \[1\]"):
                self.settle(fine=(3.0, True, 4.0, True), x=what)


class SameBody(GlobalFitOperator, ErynMove):
    """A class of the user: its ``propose`` does what a function does."""

    def __init__(self, function, name="class"):
        GlobalFitOperator.__init__(self, name=name)
        ErynMove.__init__(self)
        self.function, self.seen = function, []

    def propose(self, model, state):
        self.seen.append((model.own_sources, [c.data.arr.copy() for c in model.analysis_container_arr]))
        state, accepted = self.function(model, state)
        return state, np.zeros(state.log_like.shape) if accepted is None else accepted


class PicksItself(SameBody):
    stay_open = True

    def residual(self, state):
        return state.branches["pair"].coords[..., 1] > 8.0


class EntryAndRuntime(Operator):
    """One object that is the entry of the recipe and runs."""

    residual = ["line", "still"]

    def setup(self, ctx):
        return None

    def propose(self, model, state):
        self.seen = model.own_sources
        return walk(["line", "still"])(model, state)


class ClassTest(InAFit):
    """``propose`` of a class is called with its own sources in the residual, as a function is."""

    @staticmethod
    def metropolis(model, state):
        x, accepted = state.branches["line"].coords[0], np.zeros(state.log_like.shape)
        for w, walker in enumerate(model.analysis_container_arr):
            old, new = x[w, 0].copy(), x[w, 0] + [4e-3, 3e-4] * model.random.randn(2)
            change = (walker.calculate_signal_likelihood({"line": new})
                      - walker.calculate_signal_likelihood({"line": old}))
            if np.log(model.random.rand()) < change:
                x[w, 0], accepted[0, w] = new, 1
        return state, accepted

    def test_the_same_chain_as_with_a_function(self):
        chains = []
        for operator in (self.metropolis, SameBody(self.metropolis)):
            np.random.seed(8)
            with tempfile.TemporaryDirectory(prefix="gf_own_") as folder:
                self._dir = SimpleNamespace(name=folder)
                run = self.prepared((operator, dict(branch="line")))
                chain = [np.concatenate([state.branches["line"].coords[0, :, 0].ravel(), state.log_like[0],
                                         state.log_prior[0]])
                         for _, state in run.sample(iterations=15, store=False) for _ in [self.check_all(state)]]
            chains.append(np.array(chain))
        np.testing.assert_array_equal(*chains)
        self.assertGreater(len(np.unique(chains[0][:, 0])), 3)  # it moves
        self.assertTrue(np.all(chains[0][:, -3:] != 0))  # the log-prior

    def test_what_is_there_when_propose_is_called(self):
        operators = {
            "own": (SameBody(walk(["line"])), dict(branch="line"), ["line"]),
            "default": (SameBody(do_nothing), dict(branch="line", residual=None), []),
            "list": (SameBody(walk(["line", "pair"])), dict(residual=["line", "pair"]), ["line", "pair"]),
            "choose": (SameBody(move_second), dict(branch="pair", residual=second_slot), []),
            "itself": (PicksItself(move_second), dict(branch="pair", residual=None), []),
        }
        both = EntryAndRuntime("both")
        self.prepared(*[(o, dict(name=name, **keywords)) for name, (o, keywords, _) in operators.items()], (both, {}))
        self.set_pair(OTHER)
        second = [[False, True]] * 3
        for name, own in (("own", {"line": [[True]] * 3}), ("list", {"line": [[True]] * 3, "pair": [[True, True]] * 3}),
                          ("choose", {"pair": second}), ("itself", {"pair": second}), ("default", {})):
            operator, _, without = operators[name]
            expected = [self.by_hand(w, without=without) for w in range(3)]
            if own == {"pair": second}:
                for w in range(3):
                    x = self.sources(self.state, w, "pair")[1]
                    expected[w] += in_domain(line_template(*x), self.data.settings)
            self.state, _ = run_operator(operator, self.model, self.state)
            self.state.log_like[0] = self.model.analysis_container_arr.likelihood(complex=False)
            with self.subTest(name=name):
                sources, residuals = operator.seen[-1]
                self.assertEqual({key: mask.tolist() for key, mask in sources.items()}, own)
                for w in range(3):
                    self.check(residuals[w], expected[w])
                self.check_all()
        self.assertFalse(hasattr(operators["default"][0], "gf_service"))
        for _, state in self.run_.sample(iterations=3):  # all of them in a run that is stored
            self.check_all(state)
        self.assertEqual(sorted(both.seen), ["line", "still"])
        pickle.loads(pickle.dumps(both))

    def test_ready_made_operators_do_their_own_bookkeeping(self):
        class Inherits(SliceMove):
            pass

        for operator, ready_made in ((SameBody(do_nothing), False), (LocalStep(SimpleNamespace(ntemps=1, nwalkers=3), "line"), False),
                                     (SliceMove("line"), True), (Inherits("line"), True), (StretchMove(), True),
                                     (RidgeGibbsMove.__new__(RidgeGibbsMove), True), (PSDMove.__new__(PSDMove), True),
                                     (ResidualAddOneRemoveOneMove.__new__(ResidualAddOneRemoveOneMove), True),
                                     (GBSpecialStretchMove.__new__(GBSpecialStretchMove), True)):
            with self.subTest(operator=type(operator).__name__):
                self.assertEqual(_does_its_own_bookkeeping(operator), ready_made)
        with self.assertRaisesRegex(ValueError, "'stretch' is a ready-made one.*StretchMove"):
            self.prepared((StretchMove(), dict(name="stretch", branch="line", residual="own")))

    def test_own_residual_inside(self):
        """Where lisatools has done it already, the block does nothing."""
        inside = []

        class OpensItself(SameBody):
            def propose(self, model, state):
                before = model.analysis_container_arr[0].data.arr.copy()
                with self.own_residual(model, state, ["line"]) as own:
                    inside.append(np.array_equal(before, model.analysis_container_arr[0].data.arr))
                    return self.function(own.model, state)

        self.prepared((OpensItself(walk(["line"])), dict(name="same", branch="line")),
                      (OpensItself(walk(["line"])), dict(name="full", branch="line", residual="full")),
                      (OpensItself(walk(["line"])), dict(name="other", branch="pair")))
        for name, same in (("same", True), ("full", False)):
            self.state, _ = run_operator(self.fit.recipe.get_operator(name).runtime, self.model, self.state)
            self.state.log_like[0] = self.model.analysis_container_arr.likelihood(complex=False)
            self.assertEqual(inside.pop(), same)
            self.check_all()
        with self.assertRaisesRegex(RuntimeError, r"'class' opens own_residual.*\['pair'\].*Delete the block"):
            run_operator(self.fit.recipe.get_operator("other").runtime, self.model, self.state)
        self.check_all()


class FullMove(GlobalFitOperator, ErynMove):
    """A class of the user that opens the block itself."""

    def __init__(self, sources):
        GlobalFitOperator.__init__(self, name="full_move")
        ErynMove.__init__(self)
        self.sources = sources

    def propose(self, model, state):
        with self.own_residual(model, state, self.sources):
            self.seen = model.analysis_container_arr[0].data.arr.copy()
            walk(["line"])(model, state)
        state.log_like[:] = model.analysis_container_arr.likelihood(complex=False)
        return state, np.ones(state.log_like.shape)


class HelperTest(InAFit):
    def test_a_joint_function_samples_all_its_branches(self):
        """They need no other move, and nobody warns that they stay where they are."""
        fit = blank_fit(self._dir.name)
        for name in ("line", "second"):
            fit.add_branch(name, ndim=2, priors=PRIORS, signal_gen=line_template, operators=[])
        fit.add_operator(walk(["line", "second"]), name="both", residual=["line", "second"])
        with self.assertNoLogs("lisatools.globalfit.recipe", logging.WARNING):
            for _ in fit.sample(iterations=2, store=False):
                pass

    def test_in_a_class_of_ones_own(self):
        move = FullMove(["line"])
        self.prepared((move, dict(branch="line", residual="full")))
        for _ in range(3):
            expected = self.by_hand(0, without=["line"])
            self.state, _ = move.propose(self.model, self.state)
            self.check(move.seen, expected)
            self.check_all()

        move.sources = "own"
        with self.assertRaisesRegex(ValueError, "'full_move' has no branch.*names of the branches"):
            move.propose(self.model, self.state)
        move.branch_name = "line"  # as the classes of lisatools have it
        move.propose(self.model, self.state)
        self.check_all()

        move.sources = ["still"]
        with self.assertRaisesRegex(ValueError, "'line'"):
            move.propose(self.model, self.state)
        self.check_all()

    def test_one_group_of_sources_after_the_other(self):
        """Several blocks in one ``propose``, as the operator of the galactic binaries works."""
        groups = [SubBand("pair", 6.0, 8.0), SubBand("pair", 8.0, 10.0)]
        seen = []

        class Groups(SameBody):
            def propose(self, model, state):
                for group in groups:
                    with self.own_residual(model, state, group, keep_templates=False) as own:
                        mine = own.model.own_sources["pair"]
                        seen.append(mine.tolist())
                        state.branches["pair"].coords[0][mine] += shift
                return state, np.ones(state.log_like.shape)

        operator = Groups(None)
        self.prepared((operator, dict(branch="pair", residual="full")))
        self.set_pair(OTHER, [[True, True], [True, False], [True, True]])
        first, second = [[True, False]] * 3, [[False, True], [False, False], [False, True]]
        shift = [0.0, 0.5]
        CALLS.clear()
        run_operator(operator, self.model, self.state)
        self.assertEqual(seen, [first, second])
        self.assertEqual(len(CALLS), 2 * 5)  # only the templates of the group, before and after
        self.check_residuals()
        shift = [0.0, 1.0]  # 7.5 -> 8.5 and 9.5 -> 10.5: each group keeps what it has had, and takes what comes
        run_operator(operator, self.model, self.state)
        self.assertEqual(seen[2:], [first, [[True, True], [True, False], [True, True]]])
        run_operator(operator, self.model, self.state)
        self.assertEqual(seen[4:], [first, [[True, True], [True, False], [True, True]]])
        self.check_residuals()

    def test_undone_walkers(self):
        """Without a function around it, the class reads the acceptance after the block."""
        move = FullMove(None)
        self.prepared((move, dict(branch="line", residual="full")))
        edge = self.state.branches["line"].coords[0, :, 0, 1].max()
        with move.own_residual(self.model, self.state, lambda state: {
                "line": state.branches["line"].coords[0, ..., 1] <= edge}, drift="undo") as own:
            self.assertEqual(own.model.own_sources["line"].tolist(), [[True]] * 3)
            self.state.branches["line"].coords[0, 1, 0, 1] = edge + 0.1
            own.accepted = np.ones((1, 3), dtype=bool)
        np.testing.assert_array_equal(own.accepted, [[True, False, True]])
        self.assertIs(own.state, self.state)

    def test_one_at_a_time(self):
        def nested(model, state):
            return self.fit.recipe.get_operator("do_nothing").propose(model, state)

        self.prepared((nested, dict(branch="line")), (do_nothing, dict(branch="pair")))
        with self.assertRaisesRegex(RuntimeError, "inside another"):
            self.call("nested")
        self.call("do_nothing")


class ErrorsTest(InAFit):
    def test_at_add_operator(self):
        fit = blank_fit(self._dir.name)
        for value, text in (
            ("line", r'residual=\["line"\]'),
            ("all", r'"full".*"own"'),
            ([], r'"full"'),
            (["line", 3], "names of branches"),
            (3, "names of branches"),
        ):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, text):
                fit.add_operator(do_nothing, name="x", residual=value)
        self.assertEqual(fit.add_operator(do_nothing, branch="line").residual, "full")
        with self.assertRaisesRegex(ValueError, '"keep" or "undo"'):
            fit.add_operator(do_nothing, name="x", drift="forget")
        with self.assertRaisesRegex(ValueError, "'psd_pe' is a ready-made operator"):
            Recipe().add_operator("psd_pe", residual="own")
        Recipe().add_operator("psd_pe", residual="full")  # what it does anyway
        given = FunctionOperator(do_nothing, name="given")
        self.assertIs(fit.add_operator(given, residual=["line"], drift="undo", stay_open=True), given)
        self.assertEqual((given.residual, given.drift, given.stay_open), (["line"], "undo", True))

    def test_when_the_run_is_prepared(self):
        for keywords, text in (
            (dict(residual=["line", "pear"]), "'pear'.*'line', 'pair'"),
            (dict(residual=lambda state: {"pear": None}), "'pear'"),
            (dict(residual=lambda state: np.ones((3, 1), bool)), "{branch: boolean array}"),
            (dict(branch="line", residual=lambda state: [True, False]), r"\(1, 3, 1\) or \(3, 1\).*shape \(2,\)"),
            (dict(branch="pair", residual=lambda state: np.zeros((3, 2))), "True and False.*float"),
        ):
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, text):
                self.prepared((do_nothing, keywords))

    def test_branches_without_templates(self):
        for name, sub_state, text in (
            ("psd", None, 'noise.*residual="full"'),
            ("sgwb", None, 'noise.*residual="full"'),
            ("gb", GBState(None), 'galactic binaries.*residual="full"'),
            ("vgb", GBState(None), 'galactic binaries.*residual="full"'),
            ("other", None, 'signal_gen.*residual="full"'),
        ):
            state = SimpleNamespace(
                branches={name: SimpleNamespace(coords=np.zeros((1, 2, 1, 1)), inds=np.ones((1, 2, 1), bool))},
                sub_states={name: sub_state})
            containers = [SimpleNamespace(model_names=["line"])] * 2
            ctx = SimpleNamespace(acs=containers, state=state, ntemps=1, nwalkers=2, layout=None,
                                  curr=SimpleNamespace(_info_branches=[], engine_info=SimpleNamespace(
                                      branch_names=[name])))
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, text):
                FunctionOperator(do_nothing, branch=name, residual="own").setup(ctx)
            FunctionOperator(do_nothing, branch=name).setup(ctx)

    def test_a_branch_that_was_added_without_signal_gen(self):
        for residual in ("own", ["mine"]):
            fit = blank_fit(self._dir.name)
            fit.add_branch("mine", ndim=1, priors={0: PRIORS[0]}, operators=[])
            fit.add_operator(do_nothing, branch="mine", residual=residual)
            with self.assertRaisesRegex(ValueError, "signal_gen"):
                fit.prepare()
        fit = blank_fit(self._dir.name)
        fit.add_operator(do_nothing, residual="own")
        with self.assertRaisesRegex(ValueError, "no branch"):
            fit.prepare()

    def test_one_line_says_what_each_function_gets(self):
        with self.assertLogs("lisatools.globalfit.moves.functionmove", logging.INFO) as logs:
            self.prepared((do_nothing, dict(name="a", branch="line")),
                          (do_nothing, dict(name="b", residual=["line", "pair"])),
                          (do_nothing, dict(name="c", branch="pair", residual=second_slot)),
                          (do_nothing, dict(name="d", branch="line", residual="full")))
        lines = [line for line in logs.output if "nothing_" not in line]
        self.assertEqual(len(lines), 4)
        for line, text in zip(lines, ("Operator 'a'.*of line", "'b'.*of line, pair", "'c'.*second_slot", "'d'.*everything")):
            self.assertRegex(line, text)

    def test_pickle(self):
        move = FunctionOperator(do_nothing, branch="line", residual=second_slot, keep_templates=False)
        clone = pickle.loads(pickle.dumps(copy.deepcopy(move)))
        self.assertIs(clone.residual, second_slot)
        self.assertFalse(clone.keep_templates)


class ReadyMadeSourcesTest(unittest.TestCase):
    """The black holes, EMRIs and stellar-mass binaries: a sub-state with a ladder for each source."""

    STATES = {"mbh": (MBHState, MBHHDFBackend), "emri": (EMRIState, EMRIHDFBackend),
              "sobbh": (SOBBHState, SOBBHHDFBackend)}

    def prepared(self, name, function, folder, **keywords):
        fit = blank_fit(folder, nwalkers=3)
        fit.add_branch(name, ndim=2, nleaves_max=2, priors=WIDE, signal_gen=line_template, ntemps=3,
                       injection=OTHER, operators=[], sub_state=self.STATES[name][0],
                       sub_backend=self.STATES[name][1])
        fit.add_operator(function, **{"branch": name, "residual": "own", **keywords})
        fit.build()
        self.data = add_to_data(fit, *[line_template(*p) for p in OTHER])
        return fit, fit.prepare()

    def check(self, run, state, name):
        main, sub = state.branches[name], state.sub_states[name]
        sub.check_cold_row(state, name)
        for w in range(3):
            expected = self.data.arr.copy()
            for x in main.coords[0, w][main.inds[0, w]]:
                expected -= in_domain(line_template(*x), self.data.settings)
            np.testing.assert_allclose(run.model.analysis_container_arr[w].data.arr, expected, rtol=0,
                                       atol=1e-12 * np.abs(self.data.arr).max())

    def test_the_cold_row_of_the_sub_state_follows(self):
        for name, (sub_state, _) in self.STATES.items():
            def with_a_view(model, state):
                view = branch_view(model, state, name)
                for w in view.walkers:
                    view.commit(w, view.coords(w) + 1e-4)

            def in_the_sub_state(model, state):
                state.sub_states[name].coords[0] += 1e-3
                state.sub_states[name].sync_cold_row(state, name)

            for function in (walk([name]), with_a_view, in_the_sub_state):
                with self.subTest(name=name, function=function.__name__), \
                        tempfile.TemporaryDirectory(prefix="gf_own_") as folder:
                    np.random.seed(3)
                    fit, run = self.prepared(name, function, folder)
                    sub = run.state.sub_states[name]
                    self.assertIsInstance(sub, sub_state)
                    hot, cold = sub.coords[1:].copy(), sub.coords[0].copy()
                    sub.d_h[:] = sub.h_h[:] = 5.0
                    for _, state in run.sample(iterations=3):  # GF_SUBSTATE_CHECK looks at every start
                        self.check(run, state, name)
                    sub = state.sub_states[name]
                    self.assertTrue(np.all(sub.coords[0] != cold))
                    np.testing.assert_array_equal(sub.coords[1:], hot)
                    self.assertTrue(np.all(np.isnan(sub.d_h)))  # they belong to the old parameters
                    stored = GFHDFBackend(fit.general_info.main_file_path).get_last_sample()
                    np.testing.assert_array_equal(stored.branches[name].coords[0], sub.coords[0])

    def test_only_one_of_the_two_was_changed(self):
        def only_the_sub_state(model, state):
            state.sub_states["mbh"].coords[0] += 1e-3

        def hot_ones_and_an_error(model, state):
            state.sub_states["mbh"].coords[:] += 1e-3
            raise KeyError("the user's code")

        for function, error, text in ((only_the_sub_state, ValueError, "sub-state"),
                                      (hot_ones_and_an_error, KeyError, "the user's code")):
            with tempfile.TemporaryDirectory(prefix="gf_own_") as folder:
                fit, run = self.prepared("mbh", function, folder)
                before = run.state.sub_states["mbh"].coords.copy()
                with self.assertRaisesRegex(error, text):
                    fit.recipe.get_operator(function.__name__).propose(run.model, run.state)
                np.testing.assert_array_equal(run.state.sub_states["mbh"].coords, before)
                self.check(run, run.state, "mbh")

    def test_an_undone_walker_gets_all_its_temperatures_back(self):
        def below_8(state):
            return state.branches["mbh"].coords[..., 1] < 8.0

        def swap(model, state):
            sub = state.sub_states["mbh"]
            sub.coords[1, :, 0] = sub.coords[0, :, 0]
            sub.coords[0, :, 0] = [[-21.0, 7.5], [-21.0, 8.5], [-21.0, 7.2]]
            sub.sync_cold_row(state, "mbh")
            return state, np.ones(state.log_like.shape)

        with tempfile.TemporaryDirectory(prefix="gf_own_") as folder:
            fit, run = self.prepared("mbh", swap, folder, residual=below_8, drift="undo")
            before = run.state.sub_states["mbh"].coords.copy()
            _, accepted = fit.recipe.get_operator("swap").propose(run.model, run.state)
            after = run.state.sub_states["mbh"].coords
            np.testing.assert_array_equal(accepted, [[1, 0, 1]])
            np.testing.assert_array_equal(after[:, 1], before[:, 1])
            np.testing.assert_array_equal(after[1, [0, 2], 0], before[0, [0, 2], 0])
            self.check(run, run.state, "mbh")

    def test_values_that_are_fixed_for_each_source(self):
        """A transform with one set of fixed values per source has to know which source it is."""
        fixed = np.array([7.0, 9.0])

        class Transform:
            n_leaf_fills = 2

            def both_transforms(self, rows, leaf_inds=None):
                rows = np.atleast_2d(rows)
                return np.column_stack([rows[:, 0], fixed[np.asarray(leaf_inds)] + rows[:, 1]])

        class Generator:
            transform = Transform()

            def __call__(self, *x, apply_transform=True):
                if apply_transform:
                    raise AssertionError("which source is it?")
                return line_template(*x)

        folder = tempfile.TemporaryDirectory(prefix="gf_own_")
        self.addCleanup(folder.cleanup)
        fit = blank_fit(folder.name, nwalkers=2)
        fit.add_branch("other", ndim=2, nleaves_max=2, nleaves_min=0, signal_gen=Generator(), operators=[],
                       priors={0: WIDE[0], 1: UniformDistribution(-0.1, 0.1)})
        fit.add_operator(walk(["other"]), name="walk", branch="other", residual="own")
        fit.build()
        data = add_to_data(fit, *[line_template(*p) for p in OTHER])
        run = fit.prepare()
        state, other = run.state, run.state.branches["other"]
        other.inds[0], other.coords[0] = [[True, True], [False, True]], [-21.0, 0.01]

        def by_hand(w):
            return data.arr - sum(
                in_domain(line_template(amp, fixed[leaf] + shift), data.settings)
                for leaf, (amp, shift) in enumerate(other.coords[0, w]) if other.inds[0, w, leaf])

        for w, c in enumerate(run.model.analysis_container_arr):
            c.data.arr[:] = by_hand(w)
        for _ in range(3):
            fit.recipe.get_operator("walk").propose(run.model, state)
        view = branch_view(run.model, state, "other")
        view.commit(1, view.coords(1) + 1e-3)
        self.assertTrue(np.all(other.coords[0][other.inds[0]] != [-21.0, 0.01]))
        for w, c in enumerate(run.model.analysis_container_arr):
            np.testing.assert_allclose(c.data.arr, by_hand(w), rtol=0, atol=1e-12 * np.abs(data.arr).max())


class LocalStep(WalkerFanoutMixin, GlobalFitOperator, ErynMove):
    """An operator that runs on every rank, on the walkers of the rank."""

    residual = "own"

    def __init__(self, ctx, branch):
        GlobalFitOperator.__init__(self, name="every_rank")
        ErynMove.__init__(self)
        self.branch, self.accepted = branch, np.zeros((ctx.ntemps, ctx.nwalkers))

    def fanout_temperature_controls(self):
        return []

    def propose_local(self, model, state):
        new = GFState(state, copy=True)
        LocalStep.seen.append(model.own_sources["line"].tolist())
        walk(["line"], size=(0.01, 0.001))(model, new)
        return new, np.ones(new.log_like.shape)


class EveryRank(Operator):
    def setup(self, ctx):
        runtime = LocalStep(ctx, self.branch)
        runtime.fanout_branches = [self.branch]
        runtime.install_walker_fanout(ctx.curr)
        return runtime


class SeveralRanksTest(unittest.TestCase):
    def run_on_three_ranks(self, move):
        """Head, one compute rank and the saver, as threads; returns the fit of the head."""
        with tempfile.TemporaryDirectory(prefix="gf_own_ranks_") as folder:
            def one_rank(rank, comm):
                fit = blank_fit(folder)
                fit.general.num_iterations = 3
                fit.add_branch("line", ndim=2, priors=PRIORS, signal_gen=line_template,
                               injection=TRUTH[None, :], operators=[move()])
                prepare_rank(fit, comm)
                fit.build()
                add_to_data(fit, line_template(*TRUTH))
                GlobalFit(fit, comm).run_global_fit()
                return fit

            fit = FakeWorld(3, timeout=60.0).run(one_rank)[0]
            return fit, GFHDFBackend(fit.general_info.main_file_path).get_last_sample()

    def test_every_rank_has_the_sources_of_its_walkers(self):
        LocalStep.seen = []
        fit, last = self.run_on_three_ranks(lambda: EveryRank("every_rank"))
        data = fit.general_info.input_data_residual_array
        noise = fit.general_info.sensitivity_backend("test", **fit.general_info.fixed_psd_kwargs)
        coords = last.branches["line"].coords[0, :, 0]
        self.assertEqual(len(coords), 4)
        self.assertEqual(LocalStep.seen, [[[True]] * 2] * 6)  # two ranks with two walkers each, three times
        self.assertTrue(np.all(np.abs(coords - TRUTH) > 1e-5))  # every walker has moved
        expected = [log_like_by_hand(data.arr - in_domain(line_template(*x), data.settings), noise)
                    for x in coords]
        np.testing.assert_allclose(last.log_like[0], expected, rtol=1e-8)

    def test_a_function_says_what_to_do(self):
        with self.assertRaisesRegex(RuntimeError, 'every rank.*residual="full"'):
            self.run_on_three_ranks(lambda: FunctionOperator(do_nothing, residual="own"))
        self.run_on_three_ranks(lambda: FunctionOperator(do_nothing))


# -- does it sample the right distribution? --------------------------------------------------


class Containers(list):
    """Stands in for the containers of a run: data of a few numbers with unit noise, and templates
    that are linear in the parameter. Fast enough for long chains."""

    xp, gpus = np, None

    def __init__(self, data, shapes, state):
        super().__init__()
        x = state.branches["mine"].coords[0, :, :, 0]
        self.linear = (data - x @ shapes)[:, None]
        for w in range(len(x)):
            self.append(SimpleNamespace(
                model_names=["mine"], data=SimpleNamespace(arr=self.linear[w]),
                build_template=lambda params: params["mine"][:, 0] @ shapes[:len(params["mine"])]))

    def signal_operation(self, sign, templates, data_index):
        self[data_index[0]].data.arr += sign * templates[0]

    def snapshot_linear_data_arr(self):
        return self.linear.copy()

    def restore_linear_data_arr(self, snapshot):
        self.linear[:] = snapshot


SHAPE = np.array([0.6, 0.8, 0.0])
DATA = np.array([0.5, 1.0, -0.3])


class PosteriorTest(unittest.TestCase):
    """Two sources of the same shape with the amplitudes x0 and x1, as two sources of one kind in a
    real fit. The data constrain their sum, and the prior of each is a standard normal distribution."""

    cov = np.linalg.inv(np.full((2, 2), SHAPE @ SHAPE) + np.eye(2))
    mean = cov @ np.full(2, SHAPE @ DATA)

    def chain(self, operators, iterations, nwalkers=4, seed=0):
        """Runs ``[(function, residual), ...]`` in turn."""
        np.random.seed(seed)
        state = GFState({"mine": np.random.randn(1, nwalkers, 2, 1)}, sub_state_bases={"mine": None})
        state.log_like = np.zeros((1, nwalkers))
        containers = Containers(DATA, np.array([SHAPE, SHAPE]), state)
        model = SimpleNamespace(analysis_container_arr=containers, random=np.random.RandomState(seed + 1))
        moves = [FunctionOperator(f, name=f"operator {i}", branch="mine", residual=residual, sync_log_like=False,
                                  drift=(*more, "keep")[0]) for i, (f, residual, *more) in enumerate(operators)]
        out = []
        for _ in range(iterations):
            for move in moves:
                state, _ = move.propose(model, state)
            out.append(state.branches["mine"].coords[0, :, :, 0].copy())
        for w, c in enumerate(containers):  # the residual matches at the end
            np.testing.assert_allclose(c.data.arr[0], DATA - out[-1][w].sum() * SHAPE, atol=1e-9)
        return np.array(out)

    @staticmethod
    def metropolis(size, steps=1, stay_inside=None):
        """Steps of the sources that are in the residual."""

        def step(model, state):
            x = state.branches["mine"].coords[0, :, :, 0]
            for w, c in enumerate(model.analysis_container_arr):
                mine, r = model.own_sources["mine"][w], c.data.arr[0]

                def log_post(y):
                    d = r - y[mine].sum() * SHAPE
                    return -0.5 * (d @ d + y @ y)

                for _ in range(steps):
                    new = x[w] + size * mine * model.random.randn(2)
                    if stay_inside is not None and not np.all(stay_inside(new[mine])):
                        continue
                    if np.log(model.random.rand()) < log_post(new) - log_post(x[w]):
                        x[w] = new
            return state, None

        return step

    def test_a_joint_step_gives_the_exact_posterior(self):
        for residual in ("own", ["mine"], lambda state: state.branches["mine"].inds):
            check_moments(self, self.chain([(self.metropolis(1.2, steps=3), residual)], 2000)[20:],
                          self.mean, self.cov)

    def test_a_choice_that_depends_on_the_parameters(self):
        """Operator 1 moves the positive amplitudes, operator 2 moves both. Operator 1 takes amplitudes
        below zero and never back, so the result depends on who does more work. Three remedies."""
        positive = lambda state: state.branches["mine"].coords[..., 0] > 0
        a_little, a_lot = (self.metropolis(0.3), "own"), (self.metropolis(1.2, steps=25), "own")
        some = self.metropolis(1.0, steps=5)
        check_moments(self, self.chain([(some, positive, "undo"), a_little], 6000)[100:], self.mean, self.cov)
        check_moments(self, self.chain([(some, positive, "keep"), a_lot], 1500)[20:], self.mean, self.cov)

        # the function may reject the inner steps that leave the selection: then there is nothing to undo
        inside = self.metropolis(1.0, steps=3, stay_inside=lambda x: x > 0)
        check_moments(self, self.chain([(inside, positive), a_little], 6000)[100:], self.mean, self.cov)

        # an operator that keeps what it has had does not need anybody else to bring it back
        stays = SubBand("mine", 0.0, np.inf, parameter=0)
        check_moments(self, self.chain([(some, stays), a_little], 6000)[100:], self.mean, self.cov)

        wrong = self.chain([(some, positive, "keep"), a_little], 6000)[100:]
        self.assertGreater(errors_off(wrong[..., 0], self.mean[0]), LIMIT)
        self.assertLess(wrong[..., 0].mean(), self.mean[0] - 0.3)


#: Last coordinates and log-likelihoods of test_the_default_move_gives_the_numbers_of_before,
#: computed on 1 January 2027 with the code as it was before functions were handed their own sources. In it
#: SliceMove measured the width of the prior with the same draws every time, as it does now.
SLICE_BEFORE = np.array([[-21.486462321999724 ,   3.000307391857766 ],
                         [-21.506173183548807 ,   2.9992912212124803],
                         [-21.502876392519646 ,   3.0000986846901956],
                         [-21.50774195041017  ,   3.0005108700176772]])
SLICE_LOG_LIKE_BEFORE = np.array([-2.6013318858219066 , -2.0164917857086664 , -0.12812145139698305,
                                  -1.494327106330239  ])


class DefaultMoveTest(unittest.TestCase):
    def test_the_default_move_gives_the_numbers_of_before(self):
        with tempfile.TemporaryDirectory(prefix="gf_own_") as folder:
            np.random.seed(11)
            fit = blank_fit(folder)
            fit.add_branch("line", ndim=2, priors=PRIORS, signal_gen=line_template, injection=TRUTH[None, :])
            fit.build()
            add_to_data(fit, line_template(*TRUTH))
            for _, state in fit.sample(iterations=20, store=False):
                pass
        np.testing.assert_allclose(state.branches["line"].coords[0, :, 0], SLICE_BEFORE, rtol=1e-9)
        np.testing.assert_allclose(state.log_like[0], SLICE_LOG_LIKE_BEFORE, rtol=1e-6)


if __name__ == "__main__":
    unittest.main()

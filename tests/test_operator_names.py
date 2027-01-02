"""Operators were called moves before 2.0.0b1. Both names mean the same, without a warning."""

import doctest
import pickle
import tempfile
import unittest
import warnings

from eryn.moves import StretchMove
from eryn.priors import UniformDistribution

import lisatools.globalfit as gf
from lisatools.globalfit import (
    FunctionMove,
    FunctionOperator,
    Move,
    MoveBuildContext,
    Operator,
    OperatorBuildContext,
    Recipe,
    Stage,
    _oldnames,
    moves,
    recipe,
)
from lisatools.globalfit.moves import functionmove, globalfitmove
from lisatools.globalfit.stock import erebor
from lisatools.globalfit.stock.base import StockGlobalFit
from tests._orbits import small_orbits

CLASSES = {
    "Operator": "Move",
    "FunctionOperator": "FunctionMove",
    "OperatorBuildContext": "MoveBuildContext",
    "GlobalFitOperator": "GlobalFitMove",
}
METHODS = {
    Recipe: {
        "add_operator": "add_move",
        "pop_operator": "pop_move",
        "get_operator": "get_move",
        "operator_names": "move_names",
        "list_operators": "list_moves",
        "set_operator_debug": "set_move_debug",
    },
    Stage: {"operator_names": "move_names"},
    StockGlobalFit: {
        "add_operator": "add_move",
        "pop_operator": "pop_move",
        "list_operators": "list_moves",
        "set_operator_debug": "set_move_debug",
    },
}

#: ``Recipe([Stage("gb_pe", kind="pe", moves=[Move("rj_fstat_pe", branch="gb", every=2)])])``,
#: pickled by the last version before the new names (d7221053).
OLD_PICKLE = (
    b"ccopy_reg\n_reconstructor\np0\n(clisatools.globalfit.recipe\nRecipe\np1\nc__builtin__\n"
    b"object\np2\nNtp3\nRp4\n(dp5\nVstages\np6\n(lp7\ng0\n(clisatools.globalfit.recipe\nStage\n"
    b"p8\ng2\nNtp9\nRp10\n(dp11\nVname\np12\nVgb_pe\np13\nsVkind\np14\nVpe\np15\nsVmoves\np16\n"
    b"(lp17\ng0\n(clisatools.globalfit.moves.globalfitmove\nMove\np18\ng2\nNtp19\nRp20\n(dp21\n"
    b"g12\nVrj_fstat_pe\np22\nsVbranch\np23\nVgb\np24\nsVdebug\np25\nNsVevery\np26\nI2\n"
    b"sV_runtime\np27\nNsbasVstep_kwargs\np28\n(dp29\nsVcombine_kwargs\np30\n(dp31\nsg25\n"
    b"NsbasV_fanout_digest_enabled\np32\nI00\nsb."
)


def nudge(model, state):
    nudge.calls += 1
    return state, None


class ClassesTest(unittest.TestCase):
    def test_the_old_name_is_the_same_class(self):
        for new, old in CLASSES.items():
            with self.subTest(new):
                self.assertIs(getattr(moves, new), getattr(moves, old))
                self.assertEqual(getattr(moves, old).__name__, new)
                self.assertIn(new, moves.__all__)
                self.assertIn(old, moves.__all__)
        for module in (gf, recipe):  # the launchers import ``Move`` from ``recipe``
            self.assertIs(module.Move, Operator)
            self.assertIs(module.FunctionMove, FunctionOperator)
            self.assertIs(module.MoveBuildContext, OperatorBuildContext)
        self.assertIs(globalfitmove.Move, Operator)
        self.assertIs(functionmove.FunctionMove, FunctionOperator)

    def test_repr(self):
        self.assertEqual(repr(Move("psd_pe", branch="psd")), "Operator('psd_pe', branch='psd')")
        self.assertEqual(repr(FunctionMove(nudge)), "FunctionOperator('nudge')")
        self.assertEqual(repr(Stage("a", moves=["psd_pe"])),
                         "Stage('a', kind='pe', operators=['psd_pe'])")

    def test_the_build_context(self):
        given = dict(recipe=None, engine_info=None, curr=None, acs=None, priors={}, state=None)
        built = {"mine": object()}
        for key in ("stock_operators", "stock_moves"):
            ctx = MoveBuildContext(**given, **{key: built})
            self.assertIs(ctx.stock_operators, built)
            self.assertIs(ctx.stock_moves, built)
            self.assertIs(Operator("mine").materialize(ctx), built["mine"])
        self.assertEqual(OperatorBuildContext(**given).stock_moves, {})
        with self.assertRaisesRegex(TypeError, "not both"):
            OperatorBuildContext(**given, stock_operators={}, stock_moves={})

    def test_the_helpers_of_the_old_names(self):
        self.assertEqual(doctest.testmod(_oldnames).failed, 0)


class RecipeTest(unittest.TestCase):
    def test_the_old_name_is_the_same_method(self):
        for cls, names in METHODS.items():
            for new, old in names.items():
                with self.subTest(cls=cls.__name__, name=new):
                    self.assertIs(getattr(cls, new), getattr(cls, old))

    def test_arguments(self):
        for key in ("operators", "moves"):
            self.assertEqual(Stage("a", **{key: ["x", "y"]}).operator_names(), ["x", "y"])
        for key in ("operator", "move"):
            there = Recipe([Stage("a")])
            self.assertEqual(there.add_operator(**{key: "x"}).name, "x")
        for call in (lambda: Stage("a", operators=["x"], moves=["y"]),
                     lambda: Recipe([Stage("a")]).add_operator(operator="x", move="y")):
            with self.assertRaisesRegex(TypeError, "not both"):
                call()
        with self.assertRaises(TypeError):
            Stage("a", "pe", ["x"], moves=["y"])

    def test_stage_has_one_list(self):
        stage = Stage("a", operators=["x"])
        self.assertIs(stage.moves, stage.operators)
        stage.moves.append(Operator("y"))
        self.assertEqual(stage.operator_names(), ["x", "y"])
        stage.moves = [Operator("z")]
        self.assertEqual(stage.move_names(), ["z"])
        self.assertIs(stage.moves, stage.operators)

    def test_stock_operators_of_a_recipe(self):
        there = Recipe([])
        there.stock_moves = built = {"a": object()}
        self.assertIs(there.stock_operators, built)
        self.assertEqual(pickle.loads(pickle.dumps(there)).stock_moves, {})

    def test_a_constructed_move(self):
        there = Recipe([Stage("a")])
        there.add_operator(StretchMove(), name="stretch", branch="line")
        self.assertEqual(there.list_operators(),
                         "[pe] a:\n    stretch  <- _RuntimeOperator branch=line")
        self.assertIs(globalfitmove._RuntimeMove, globalfitmove._RuntimeOperator)

    def test_an_old_pickle(self):
        for there in (pickle.loads(OLD_PICKLE), pickle.loads(pickle.dumps(pickle.loads(OLD_PICKLE)))):
            (stage,) = there.stages
            self.assertEqual(repr(stage.operators),
                             "[Operator('rj_fstat_pe', branch='gb', every=2)]")
            self.assertIs(stage.moves, stage.operators)
            self.assertNotIn("moves", vars(stage))
            there.add_operator("rj_prior_pe", branch="gb")
            self.assertEqual(there.move_names(), ["rj_fstat_pe", "rj_prior_pe"])


class SubclassTest(unittest.TestCase):
    """The package finds a method of a subclass, whichever name either of them uses."""

    def test_a_custom_operator(self):
        for base in (Move, Operator):
            class Mine(base):
                def setup(self, ctx):
                    return "built"

                def stock_dependencies(self):
                    return ["psd_pe"]

            mine = Mine("mine", branch="psd")
            self.assertFalse(mine.is_stock)
            self.assertEqual(mine.materialize(None), "built")
            self.assertEqual(Recipe([Stage("a", operators=[mine])]).stock_names(), ["psd_pe"])
            self.assertEqual(repr(mine), "Mine('mine', branch='psd')")

    def test_a_method_under_either_name(self):
        for cls, names in METHODS.items():
            for pair in names.items():
                for defined, other in (pair, pair[::-1]):
                    with self.subTest(cls=cls.__name__, defined=defined):
                        sub = type("Sub", (cls,), {defined: lambda self: "mine"})
                        self.assertIs(getattr(sub, other), getattr(sub, defined))
                        again = type("SubSub", (sub,), {other: lambda self: "again"})
                        self.assertIs(getattr(again, other), getattr(again, defined))
                        self.assertIsNot(getattr(again, other), getattr(sub, other))

    def test_an_old_override_that_calls_its_base_class(self):
        class Counting(Recipe):
            calls = 0

            def add_move(self, *args, **kwargs):
                type(self).calls += 1
                return super().add_move(*args, **kwargs)

        there = Counting([Stage("a")])
        there.add_operator("x")
        there.add_move("y")
        self.assertEqual((there.operator_names(), Counting.calls), (["x", "y"], 2))


class SmallFitTest(unittest.TestCase):
    def blank(self):
        folder = tempfile.TemporaryDirectory(prefix="gf_names_")
        self.addCleanup(folder.cleanup)
        fit = erebor.blank(nwalkers=2, ntemps=1, nt=32, file_store_dir=folder.name,
                           make_diagnostic_plots=False)
        fit.general.orbits = fit.general.gpu_orbits = small_orbits()
        return fit

    def run_it(self, add, key):
        """One iteration: an operator from ``add_branch``, and one from ``add``."""
        fit, nudge.calls = self.blank(), 0
        fit.add_branch("line", ndim=1, priors={0: UniformDistribution(0.0, 1.0)}, **{key: [nudge]})
        getattr(fit, add)(nudge, name="again", branch="line")
        states = [state for _, state in fit.sample(iterations=1, store=False, progress=False)]
        self.assertEqual((len(states), nudge.calls), (1, 2))
        return fit

    def test_each_spelling_runs(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            new = self.run_it("add_operator", "operators")
            old = self.run_it("add_move", "moves")
        self.assertEqual(new.list_operators(), old.list_moves())
        self.assertEqual(new.list_operators(),
                         "[pe] main:\n    nudge  <- FunctionOperator branch=line\n"
                         "    again  <- FunctionOperator branch=line")
        self.assertEqual(new.all_settings()["recipe"],
                         [{"stage": "main", "kind": "pe", "operators": ["nudge", "again"]}])

    def test_both_arguments_of_add_branch(self):
        with self.assertRaisesRegex(TypeError, "give operators= or moves=, not both"):
            self.blank().add_branch("line", ndim=1, priors={0: UniformDistribution(0.0, 1.0)},
                                    operators=[nudge], moves=[nudge])

    def test_an_empty_list_turns_the_default_operator_off(self):
        for key in ("operators", "moves"):
            fit = self.blank()
            fit.add_branch("line", ndim=1, priors={0: UniformDistribution(0.0, 1.0)}, **{key: []})
            self.assertEqual(fit._default_move_branches, set())


if __name__ == "__main__":
    unittest.main()

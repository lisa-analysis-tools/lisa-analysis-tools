"""The checks of lisatools.testing find planted defects, one for each rule, and pass what is right.

Our own operators are checked in test_plugin_contract_own_moves.py.
"""

import contextlib
import io
import tempfile
import unittest

import numpy as np
from eryn.moves import Move as ErynMove
from eryn.priors import Normal, UniformDistribution

from scipy import stats

from lisatools import testing
from lisatools.domains import TDSettings, TDSignal
from lisatools.globalfit import Operator, api, branch_view
from lisatools.globalfit.hdfbackend import ModuleSubBackend
from lisatools.globalfit.moves import FunctionOperator, GlobalFitOperator
from lisatools.globalfit.moves.walkerfanout import WalkerFanoutMixin
from lisatools.globalfit.state import GFState, ModuleSubState
from lisatools.testing import ContractError, check_branch, check_operator, check_signal_gen
from lisatools.utils.exceptions import WaveformDomainError
from tests._line_fit import DT, GRID, PRIORS, TRUTH, T, blank_fit, line_template

LINE = dict(ndim=2, priors=PRIORS, signal_gen=line_template, injection=TRUTH[None, :])


def log_prior(x, priors=PRIORS):
    return sum(float(priors[i].logpdf(x[i])) for i in range(len(x)))


def words(report):
    """The report without its line breaks."""
    return " ".join(str(report).split())


class Metropolis:
    """A correct sampler, one step for each walker. The defects are in the classes below."""

    __name__ = "metropolis"
    step = np.array([8e-3, 2e-3])

    def __init__(self, priors=PRIORS):
        self.priors = priors

    def draw(self, old, random):
        """The new point, and the logarithm of (step back) / (step there)."""
        return old + self.step * random.randn(len(old)), 0.0

    def log_ratio(self, view, w, old, new):
        return view.log_like(w, new) - view.log_like(w, old)

    def prior_ratio(self, old, new):
        return log_prior(new, self.priors) - log_prior(old, self.priors)

    def __call__(self, model, state):
        view = branch_view(model, state, "line")
        accepted = np.zeros(state.log_like.shape)
        for w in view.walkers:
            old = view.coords(w)[0]
            new, back = self.draw(old, model.random)
            if not np.isfinite(log_prior(new, self.priors)):
                continue
            with view.conditional_residual(w):
                change = self.log_ratio(view, w, old, new) + self.prior_ratio(old, new) + back
                if np.log(model.random.rand()) < change:
                    self.accept(view, state, w, new)
                    accepted[0, w] = 1
        return state, accepted

    def accept(self, view, state, w, new):
        view.commit(w, new)


class Wide(Metropolis):
    """Steps as large as the prior, for the checks of the distribution."""

    step = np.array([0.8, 0.25])


class Handed(Metropolis):
    """The same sampler for ``residual=``: its source is in the residual, and it changes nothing but parameters."""

    def log_ratio(self, walker, old, new):
        return walker.calculate_signal_likelihood({"line": new}) - walker.calculate_signal_likelihood({"line": old})

    def __call__(self, model, state):
        accepted, x = np.zeros(state.log_like.shape), state.branches["line"].coords[0]
        for w, walker in enumerate(model.analysis_container_arr):
            if not model.own_sources["line"][w, 0]:
                continue
            old = x[w, 0].copy()
            new, _ = self.draw(old, model.random)
            if np.isfinite(log_prior(new)) and np.log(model.random.rand()) < self.log_ratio(walker, old, new):
                x[w, 0] = new
                accepted[0, w] = 1
        return state, accepted


class FullOperator(WalkerFanoutMixin, GlobalFitOperator, ErynMove):
    """The same sampler as a full operator that runs on every rank."""

    def __init__(self, sampler, nwalkers):
        GlobalFitOperator.__init__(self, name="full")
        ErynMove.__init__(self)
        self.sampler, self.accepted = sampler, np.zeros((1, nwalkers))

    def fanout_temperature_controls(self):
        return []

    def propose_local(self, model, state):
        new, accepted = self.sampler(model, GFState(state, copy=True))
        new.log_like[:] = model.analysis_container_arr.likelihood(complex=False)
        return new, accepted


class Full(Operator):
    def __init__(self, sampler, kind=FullOperator):
        super().__init__("full")
        self.sampler, self.kind = sampler, kind

    def setup(self, ctx):
        runtime = self.kind(self.sampler, ctx.nwalkers)
        runtime.fanout_branches = [self.branch]
        runtime.install_walker_fanout(ctx.curr)
        return runtime


class Checks(unittest.TestCase):
    def setUp(self):
        self.fit = blank_fit("unused")

    def broken(self, rules, check, *args, **kwargs):
        """The check finds this defect, and says so; the other rules hold."""
        with self.assertRaises(ContractError) as caught:
            check(*args, fit=self.fit, **{**LINE, **kwargs})
        report = caught.exception.report
        self.assertEqual(report.failed(), [rules] if isinstance(rules, str) else rules, str(report))
        self.assertIn(api.RULES[report.failed()[0]], words(caught.exception))
        return words(report)


class TemplateTest(Checks):
    def find(self, text, signal_gen, **kwargs):
        self.assertIn(text, self.broken("template", check_signal_gen, **{"signal_gen": signal_gen, **kwargs}))

    def test_a_correct_one(self):
        state = np.random.get_state()[1].copy()
        report = check_signal_gen(fit=self.fit, **LINE)
        self.assertTrue(report.ok)
        self.assertIn("SNR 67.4 at the injection", words(report))
        np.testing.assert_array_equal(np.random.get_state()[1], state)  # the caller's numbers are untouched

        def sometimes(a, f):
            if f > 3.0:
                raise WaveformDomainError("not there")
            return line_template(a, f)

        self.assertIn("without a template", words(check_signal_gen(**{**LINE, "signal_gen": sometimes}, fit=self.fit)))

    def test_what_comes_back(self):
        self.find("It returned a ndarray", lambda a, f: line_template(a, f).arr)
        self.find("It returned 2 channel(s)", lambda a, f: TDSignal(line_template(a, f).arr[:2], GRID))
        half = TDSettings(N=T.size // 2, dt=DT, t0=0.0, force_backend="cpu")
        self.find("does not fit the data", lambda a, f: TDSignal(line_template(a, f).arr[:, ::2], half))
        self.find("not finite", lambda a, f: TDSignal(line_template(a, f).arr * np.nan, GRID))

    def test_an_error_in_a_part_of_the_prior(self):
        def fails(a, f):
            if f > 3.0:
                raise ValueError("no such source")
            return line_template(a, f)

        self.find("raise lisatools.utils.exceptions.WaveformDomainError", fails)

    def test_one_array_for_all_templates(self):
        memory = np.zeros((3, T.size))

        def reuses(a, f):
            memory[:] = line_template(a, f).arr
            return TDSignal(memory, GRID)

        self.find("gives out the same array", reuses)

    def test_another_template_for_the_same_parameters(self):
        self.find("gave different templates", lambda a, f: line_template(a + 0.01 * np.random.rand(), f))

    def test_units(self):
        self.find("Are the units right", lambda a, f: line_template(a, 0.0 * f))

    def test_a_parameter_without_effect_is_a_note(self):
        report = check_signal_gen(**{**LINE, "signal_gen": lambda a, f: line_template(a, 3.0)}, fit=self.fit)
        self.assertIn("parameter 1 changes nothing", words(report))
        self.assertNotIn("parameter 0", words(report))


class BranchTest(Checks):
    def test_a_correct_one(self):
        for more in ({}, dict(injection=None), dict(ntemps=3, sub_state=ModuleSubState, sub_backend=ModuleSubBackend),
                     dict(nleaves_max=2, nleaves_min=0, injection=None)):
            with self.subTest(**more):
                report = check_branch("line", fit=self.fit, **{**LINE, **more})
                self.assertEqual([f.check for f in report.findings if f.status == "ok"], ["template", "prior", "stored"])

    def test_a_fit_with_another_source(self):
        self.fit.add_branch("second", ndim=2, priors=PRIORS, signal_gen=line_template, injection=[[-22.0, 3.3]],
                            operators=[])
        self.assertTrue(check_branch("line", fit=self.fit, **LINE).ok)

    def test_the_starting_point(self):
        text = self.broken("prior", check_branch, "line", injection=TRUTH[None, ::-1])
        self.assertIn("is outside the prior", text)

    def test_a_prior_that_refuses_its_own_draws(self):
        class Shifted(UniformDistribution):
            def rvs(self, size=1):
                return super().rvs(size) + 0.5

        text = self.broken("prior", check_branch, "line", priors={**PRIORS, 1: Shifted(2.5, 3.5)})
        self.assertIn("values that are not finite", text)

    def test_a_sub_state_that_is_not_stored(self):
        text = self.broken("stored", check_branch, "line", sub_state=ModuleSubState, ntemps=2)
        self.assertIn("sub_backend", text)

    def test_arguments(self):
        with self.assertRaisesRegex(TypeError, "settings of erebor.blank"):
            check_branch("line", fit="blank", **LINE)
        self.fit.add_branch("line", **LINE)
        with self.assertRaisesRegex(TypeError, "has a branch 'line' already"):
            check_branch("line", fit=self.fit, **LINE)
        self.assertTrue(check_branch("line", fit=self.fit).ok)


class MoveTest(Checks):
    """The rules of one step. Each of these takes a few seconds."""

    def find(self, rule, text, operator, **kwargs):
        self.assertIn(text, self.broken(rule, check_operator, operator, "line", **{"samples": False, **kwargs}))

    def test_a_correct_one(self):
        report = check_operator(Full(Metropolis()), "line", fit=self.fit, **LINE)
        self.assertEqual({f.check for f in report.findings if f.status == "ok"},
                         set(api.RULES) - {"template", "prior", "stored"}, str(report))
        self.assertEqual(report.not_run(), [])

    def test_an_error_in_the_operator(self):
        self.find("residual", "stopped with ZeroDivisionError", lambda model, state: 1 / 0)

    def test_an_operator_that_does_not_move(self):
        self.find("residual", "No walker moved", lambda model, state: None)

    # -- residual and numbers ------------------------------------------------------------

    def test_coordinates_without_the_residual(self):
        class Defect(Metropolis):
            def accept(self, view, state, w, new):
                state.branches["line"].coords[0, w, 0] = new

        self.find("residual", "signal of SNR", Defect())

    def test_the_old_template_is_not_put_back(self):
        def defect(model, state):
            containers = model.analysis_container_arr
            for w in range(len(containers)):
                new = state.branches["line"].coords[0, w, 0] + [1e-3, 0.0]
                containers.add_signal_to_residual([line_template(*new).transform(containers.settings)], data_index=[w])
                state.branches["line"].coords[0, w, 0] = new

        self.find("residual", "is not the data minus the templates", defect)

    def test_a_log_likelihood_that_is_not_brought_up_to_date(self):
        class Defect(FullOperator):
            def propose_local(self, model, state):
                return self.sampler(model, GFState(state, copy=True))

        self.find("numbers", "state.log_like of walker", Full(Metropolis(), Defect))

    def test_the_first_row_of_a_sub_state(self):
        class Defect(Metropolis):
            def __call__(self, model, state):
                state, accepted = super().__call__(model, state)
                state.sub_states["line"].coords[0, accepted[0] > 0] += 1e-3
                return state, accepted

        self.find("numbers", "sync_cold_row", Defect(), ntemps=2, sub_state=ModuleSubState, sub_backend=ModuleSubBackend)

    def test_another_branch(self):
        class Defect(Metropolis):
            def accept(self, view, state, w, new):
                super().accept(view, state, w, new)
                other = branch_view(self.model, state, "check_neighbour")
                other.commit(w, other.coords(w) + 0.1)

            def __call__(self, model, state):
                self.model = model
                return super().__call__(model, state)

        self.find("own branches", "changed the branch 'check_neighbour'", Defect())
        report = check_operator(Defect(), "line", fit=self.fit, also_changes=["check_neighbour"], samples=False, **LINE)
        self.assertTrue(report.ok)

    # -- restart -------------------------------------------------------------------------

    def test_a_step_size_that_only_the_operator_knows(self):
        class Defect(Metropolis):
            def __call__(self, model, state):
                self.step = 0.9 * self.step
                return super().__call__(model, state)

        self.find("restart", "remembers something from one step to the next", Defect())

    def test_a_step_size_that_the_store_keeps(self):
        class Keeps(FullOperator):
            def propose_local(self, model, state):
                self.sampler.step = 0.9 * self.sampler.step
                return super().propose_local(model, state)

            def for_restart(self):
                return {"step": self.sampler.step}, {}

            def after_restart(self, shared, own):
                self.sampler.step = shared["step"]

        class Shrinks(Metropolis):  # the same as a callable, without a full operator
            def __call__(self, model, state):
                self.step = 0.9 * self.step
                return super().__call__(model, state)

            def for_restart(self):
                return {"step": self.step}, {}

            def after_restart(self, shared, own):
                self.step = shared["step"]

        for operator in (Full(Metropolis(), Keeps), Shrinks()):
            report = check_operator(operator, "line", fit=self.fit, samples=False, **LINE)
            self.assertNotIn("restart", report.failed())
            self.assertNotIn("restart", report.not_run())

    def test_random_numbers_of_its_own(self):
        own = np.random.default_rng(3)

        class Defect(Metropolis):
            def draw(self, old, random):
                return old + self.step * own.standard_normal(2), 0.0

        self.find("restart", "random numbers of its own", Defect())

    # -- walkers and ranks ---------------------------------------------------------------

    def test_the_residual_of_another_walker(self):
        class Defect(Metropolis):
            def log_ratio(self, view, w, old, new):
                with view.conditional_residual(0):
                    return super().log_ratio(view, 0, old, new)

        for operator in (Defect(), Full(Defect())):
            self.find(["walkers", "ranks"], "in another order", operator)

    def test_a_number_from_all_walkers(self):
        # the mean over the walkers does not depend on their order, but on a rank there is one
        class Defect(Metropolis):
            def __call__(self, model, state):
                self.step = Metropolis.step * (1 + np.ptp(state.branches["line"].coords[0, :, 0, 0]) / 1e-2)
                return super().__call__(model, state)

        for operator in (Defect(), Full(Defect())):
            self.find("ranks", "4 ranks with one walker each do not give", operator)

    def test_what_cannot_be_checked_says_so(self):
        def report(operator, **kwargs):
            return check_operator(operator, "line", fit=self.fit, samples=False, **{**LINE, **kwargs})

        class Numpys(Metropolis):
            def draw(self, old, random):
                return old + self.step * np.random.randn(2), 0.0

        class Until(Metropolis):
            def draw(self, old, random):
                while random.rand() > 0.2:
                    pass
                return super().draw(old, random)

        self.assertEqual(report(Metropolis()).not_run(), ["no data", "data"])
        looks = report(FunctionOperator(Metropolis(), name="looks", on="head"))
        self.assertIn("ranks", looks.not_run())
        self.assertIn("somewhere else than model.random", words(report(Numpys())))
        self.assertIn("draws again and again", words(report(Until())))
        self.assertIn("parameters of other walkers", words(report(Metropolis(), reads_other_walkers=True)))


class FalseAlarmTest(unittest.TestCase):
    def test_a_right_sampler_is_as_far_off_as_chance_allows(self):
        """Many short chains with a right sampler: the numbers that the check looks at follow Student's law."""
        random, number = np.random.default_rng(1), 200
        draws = random.random((20000, 1, 2))
        table = np.sort(draws[:, 0], axis=0)

        def features(x):
            return testing._features(x, np.ones(x.shape[:2], dtype=bool), table)[1][:-1]

        for width in (0.01, 0.3):
            errors = []
            for _ in range(500):
                x = first = random.random((number, 1, 2))
                for _ in range(5):
                    new = x + width * random.standard_normal(x.shape)
                    x = np.where(((new > 0) & (new < 1)).all(-1, keepdims=True), new, x)
                errors.append(testing._errors_off(features(first), features(x), features(draws).mean(axis=1)))
            errors = np.abs(errors)
            self.assertLess(errors.max(), testing.ERRORS_ALLOWED)
            self.assertAlmostEqual(np.mean(errors > 3), 2 * stats.t.sf(3, number - 2), delta=0.002)


class DistributionTest(Checks):
    """The prior and the posterior come back. Each of these takes 5 to 15 seconds."""

    def find(self, rule, text, operator, **kwargs):
        text = text if isinstance(text, list) else [text]
        found = self.broken(rule, check_operator, operator, "line", **{"reads_other_walkers": True, **kwargs})
        for part in text:
            self.assertIn(part, found)

    def test_correct_ones(self):
        normal = {0: Normal(-21.5, 0.5), 1: PRIORS[1]}
        for priors in (PRIORS, normal):
            report = check_operator(Wide(priors), "line", fit=self.fit, reads_other_walkers=True, **{**LINE, "priors": priors})
            self.assertEqual(report.not_run(), ["walkers", "ranks"])
            self.assertNotIn("stays unseen", words(report))

    def test_small_steps_are_noted(self):
        report = check_operator(Metropolis(), "line", fit=self.fit, reads_other_walkers=True, **LINE)
        self.assertIn("stays unseen", words(report))

    def test_steps_that_are_not_as_likely_as_the_step_back(self):
        class Defect(Wide):
            def draw(self, old, random):
                low, width = -23.0, 3.0  # a relative step above the lower edge of the prior
                return np.array([low + (old[0] - low) * np.exp(0.5 * random.randn()),
                                 old[1] + self.step[1] * random.randn()]), 0.0

        self.find("no data", ["parameter 0", "the ratio of the two"], Defect())

        class Right(Defect):
            def draw(self, old, random):
                new, _ = super().draw(old, random)
                return new, np.log((new[0] + 23.0) / (old[0] + 23.0))

        self.assertTrue(check_operator(Right(), "line", fit=self.fit, reads_other_walkers=True, **LINE).ok)

    def test_a_step_that_is_drawn_again_at_the_edge(self):
        class Defect(Wide):
            def draw(self, old, random):
                while True:
                    new, back = super().draw(old, random)
                    if np.isfinite(log_prior(new)):
                        return new, back

        # a small effect, which needs more starts
        self.find("no data", "the edge of the prior", Defect(), starts=500, own_templates=True)

    def test_a_prior_that_is_left_out(self):
        priors = {0: Normal(-21.5, 0.5), 1: PRIORS[1]}

        class Defect(Wide):
            def prior_ratio(self, old, new):
                return 0.0

        self.find("no data", "parameter 0", Defect(priors), priors=priors)

    def test_a_step_out_of_the_prior(self):
        class Defect(Wide):
            def __call__(self, model, state):
                view = branch_view(model, state, "line")
                for w in view.walkers:
                    view.commit(w, self.draw(view.coords(w)[0], model.random)[0])
                return state

        self.find("no data", "outside the prior", Defect())

    def test_an_operator_that_only_climbs(self):
        class Defect(Wide):
            def log_ratio(self, view, w, old, new):
                change = super().log_ratio(view, w, old, new)
                return 0.0 if change > 1e-6 else -np.inf

        self.find("no data", "No walker moved", Defect())

    def test_a_wrong_factor_in_the_likelihood(self):
        for factor in (2.0, 0.5):
            class Defect(Wide):
                def log_ratio(self, view, w, old, new):
                    return factor * super().log_ratio(view, w, old, new)

            self.find("data", ["spread", "factor 1/2"], Defect())

    def test_the_residual_of_another_walker(self):
        class Defect(Wide):
            def log_ratio(self, view, w, old, new):
                with view.conditional_residual(0):
                    return super().log_ratio(view, 0, old, new)

        self.find("data", "walker", Defect())

    def test_a_number_of_sources_that_changes(self):
        """Births from the prior, and deaths; with one source or none."""
        class BirthAndDeath:
            __name__, death = "birth_and_death", 1.0

            def __call__(self, model, state):
                view = branch_view(model, state, "line")
                for w in view.walkers:
                    there = view.coords(w)
                    new = [] if len(there) else [[PRIORS[i].rvs(size=1)[0] for i in (0, 1)]]
                    chance = self.death if len(there) else 1.0
                    with view.conditional_residual(w):
                        change = view.log_like(w, new) - view.log_like(w, there)
                        if np.log(model.random.rand()) < change + np.log(chance):
                            view.commit(w, new)
                return state

        class Defect(BirthAndDeath):
            death = 0.5

        kwargs = dict(nleaves_max=1, nleaves_min=0, injection=None, own_templates=True)
        report = check_operator(BirthAndDeath(), "line", fit=self.fit, reads_other_walkers=True, **{**LINE, **kwargs})
        self.assertEqual(report.not_run(), ["walkers", "ranks", "data"])
        self.find("no data", "the number of sources has changed", Defect(), **kwargs)


class HandedTest(Checks):
    """Operators that are added with ``residual=``."""

    def find(self, rule, text, operator, **kwargs):
        found = self.broken(rule, check_operator, operator, "line", **{"reads_other_walkers": True, **kwargs})
        for part in text:
            self.assertIn(part, found)

    def test_correct_ones(self):
        report = check_operator(Full(Handed()), "line", residual="own", fit=self.fit, **LINE)
        self.assertEqual(report.not_run(), [])
        self.assertIn("residual='own'", report.title)
        self.assertNotIn("twice", words(report))
        report = check_operator(FunctionOperator(Handed(), residual=["line"]), "line", fit=self.fit, samples=False, **LINE)
        self.assertEqual(report.not_run(), ["no data", "data"])
        self.assertIn("residual=['line']", report.title)

    def test_two_branches_in_one_step(self):
        def both(model, state):
            names = "line", "second"
            for w, walker in enumerate(model.analysis_container_arr):
                old = {name: state.branches[name].coords[0, w, 0].copy() for name in names}
                new = {name: x + Metropolis.step * model.random.randn(2) for name, x in old.items()}
                change = walker.calculate_signal_likelihood(new) - walker.calculate_signal_likelihood(old)
                if all(np.isfinite(log_prior(x)) for x in new.values()) and np.log(model.random.rand()) < change:
                    for name, x in new.items():
                        state.branches[name].coords[0, w, 0] = x
            return state

        kwargs = dict(residual=["line", "second"], starts=50, **LINE)
        with self.assertRaisesRegex(ValueError, r"not \['second'\]. Give one that has them"):
            check_operator(both, "line", fit=self.fit, **kwargs)
        self.fit.add_branch("second", ndim=2, priors=PRIORS, signal_gen=line_template, injection=[[-22.0, 3.3]],
                            operators=[])
        report = check_operator(both, "line", fit=self.fit, **kwargs)
        self.assertEqual(report.not_run(), ["data"])
        self.assertIn("only 'line', 'second' changed", words(report))

    def test_a_source_that_it_was_not_handed(self):
        class Defect(Handed):
            def __call__(self, model, state):
                state.branches["check_neighbour"].coords[0, :, 0] += 0.1
                return super().__call__(model, state)

        self.find("own branches", ["did not ask for: branch 'check_neighbour', walker 0"], Defect(), residual="own")

        def strong(state):
            return state.branches["line"].coords[..., 0] > TRUTH[0]

        def all_of_them(model, state):
            state.branches["line"].coords[0, :, 0, 1] += 1e-3

        self.find("own branches", ["did not ask for: branch 'line'"], all_of_them, residual=strong)

    def test_its_source_put_back_a_second_time(self):
        class Defect(Handed):
            def __call__(self, model, state):
                for w, walker in enumerate(model.analysis_container_arr):
                    walker.add_signal_to_data({"line": state.branches["line"].coords[0, w, 0].copy()})
                return super().__call__(model, state)

        self.find("data", ["it is there twice", "puts back what the fit has put back already"], Defect(), residual="own")

    def test_a_selection_that_loses_its_sources(self):
        class Steps(Handed):
            step = Wide.step

        def strong(state):
            return state.branches["line"].coords[..., 0] > -22.0

        self.find("no data", ["brings it back", "stay_open="], Steps(), residual=strong)
        report = check_operator(Steps(), "line", fit=self.fit, residual=strong, drift="undo", reads_other_walkers=True, **LINE)
        self.assertIn("residual=strong", report.title)

    def test_a_selection_that_remembers_its_sources(self):
        def bright(state):  # about half of the walkers start with such a source
            return state.branches["line"].coords[..., 0] > TRUTH[0]

        report = check_operator(Handed(), "line", fit=self.fit, residual=bright, stay_open=True, samples=False, **LINE)
        self.assertEqual(report.failed(), [])
        self.assertNotIn("restart", report.not_run())

    def test_a_wrong_value(self):
        with self.assertRaisesRegex(ValueError, "For the sources of one branch write"):
            check_operator(Handed(), "line", residual="line", fit=self.fit, **LINE)


class ContractTest(unittest.TestCase):
    def test_our_classes_have_the_parts_that_the_contract_names(self):
        fit = blank_fit(tempfile.mkdtemp())
        fit.add_branch("line", **LINE)
        run = fit.prepare()
        self.assertIsInstance(run.model, api.Model)
        self.assertIsInstance(run.state, api.State)
        self.assertIsInstance(fit.line.priors["line"], api.Prior)
        for entry in fit.recipe.stages[0].operators:
            self.assertIsInstance(entry, api.OperatorEntry)
            self.assertIsInstance(entry.runtime, api.RuntimeOperator)
            self.assertIsInstance(entry.runtime, api.RememberingOperator)
        self.assertIsInstance(FullOperator(Metropolis(), 4), api.EveryRankOperator)
        self.assertIsInstance(line_template, api.SignalGen)
        for name in ("likelihood", "add_signal_to_residual", "remove_signal_from_residual", "__len__", "__getitem__"):
            self.assertTrue(callable(getattr(run.model.analysis_container_arr, name)), name)
        declared = set(api.BranchDeclaration.__annotations__)
        fields = set(type(fit.line).__dataclass_fields__) | {"operators", "sub_state", "sub_backend"}
        self.assertLessEqual(declared, fields)

    def test_nothing_is_printed_or_left(self):
        text = io.StringIO()
        with contextlib.redirect_stdout(text), contextlib.redirect_stderr(text):
            check_branch("line", fit=blank_fit("unused"), **LINE)
        self.assertEqual(text.getvalue(), "")


if __name__ == "__main__":
    unittest.main()

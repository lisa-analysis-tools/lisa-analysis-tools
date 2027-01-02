"""Check a plug-in of the global fit on a laptop, before it meets real data.

The contract is in :mod:`lisatools.globalfit.api`. These functions take a plug-in, put it into small
fits made by ``erebor.blank`` with a synthetic signal, and look whether the rules hold:

* :func:`check_signal_gen`: a template function;
* :func:`check_branch`: a branch, with its prior, its starting point and what it stores;
* :func:`check_operator`: a sampler, a few steps at a time.

Each returns a :class:`Report`, which can be printed. If a rule is broken, it raises a
:class:`ContractError` that says what the contract asks, what happened, and where to look::

    LINE = dict(ndim=2, priors=PRIORS, signal_gen=line_template, injection=[[-22.0, 3.0]])

    print(check_signal_gen(**LINE))
    print(check_branch("line", **LINE))
    print(check_operator(my_sampler, "line", **LINE))

A check that could not run says so in the report ("not run"). It has not been passed.

**Experimental**: it may change in any release. Nothing is written outside of a temporary folder, and
the random numbers of NumPy are put back.
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import logging
import os
import tempfile
import textwrap
import time
import typing
from copy import deepcopy

import numpy as np

__all__ = ["ContractError", "Finding", "Report", "check_branch", "check_operator", "check_signal_gen"]

#: A residual may be off by a signal of this SNR, and a log-likelihood by this much.
TOLERANCE = 1e-3
#: How many statistical errors a mean may be off. By chance this happens once in a million times, and a check
#: looks at about fifty numbers for two parameters.
ERRORS_ALLOWED = 5.0
#: Name of the second source that the fits of this module have. Each walker has another strength of it.
NEIGHBOUR = "check_neighbour"


# ----------------------------------------------------------------------
# The report
# ----------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Finding:
    """One line of a report.

    Attributes:
        check: A name of :data:`lisatools.globalfit.api.RULES`.
        status: ``"ok"``, ``"FAILED"``, ``"not run"`` or ``"note"``.
        text: What was found, in words.
    """

    check: str
    status: str
    text: str


class Report:
    """What the checks found. ``print(report)`` shows it, ``report.ok`` is false if a rule is broken.

    Attributes:
        title (str): What was checked.
        findings (list): The :class:`Finding` lines.
    """

    def __init__(self, title: str):
        self.title = title
        self.findings: typing.List[Finding] = []
        self._cause: typing.Optional[BaseException] = None
        self._start = time.perf_counter()
        self._seconds = 0.0

    @property
    def ok(self) -> bool:
        """Whether no rule is broken."""
        return not self.failed()

    def failed(self) -> typing.List[str]:
        """Names of the rules that are broken."""
        return list(dict.fromkeys(f.check for f in self.findings if f.status == "FAILED"))

    def not_run(self) -> typing.List[str]:
        """Names of the checks that could not run."""
        return list(dict.fromkeys(f.check for f in self.findings if f.status == "not run"))

    def __str__(self) -> str:
        from .globalfit.api import CONTRACT_VERSION, RULES

        lines = [f"{self.title} (contract {CONTRACT_VERSION}, {self._seconds:.0f} s)"]
        for f in self.findings:
            broken = f.status == "FAILED" and f.check in RULES
            lines.append(self._show(f, "\nThe contract: " + RULES[f.check] if broken else ""))
        return "\n".join(lines)

    #: Width of the column with the status.
    _width = 8

    def _show(self, finding: Finding, more: str = "") -> str:
        """One finding as text: the status, the check, and what was found beside them."""
        lines, start = [], f"  {finding.status:<{self._width}} {finding.check:<13} "
        beside = " " * len(start)
        for part in (finding.text + more).split("\n"):
            lines += textwrap.wrap(part, 115, initial_indent=start, subsequent_indent=beside,
                                   break_long_words=False, break_on_hyphens=False)     # paths stay whole
            start = beside
        return "\n".join(lines)

    __repr__ = __str__

    def _add(self, check: str, status: str, text: str) -> None:
        self.findings.append(Finding(check, status, text))

    def _finish(self) -> "Report":
        """Raise if something failed."""
        self._seconds = time.perf_counter() - self._start
        if not self.ok:
            raise ContractError(self) from self._cause
        return self


class ContractError(AssertionError):
    """A plug-in breaks the contract. The message is the report.

    Attributes:
        report (Report): Everything that was found.
    """

    def __init__(self, report: Report):
        super().__init__(f"the plug-in breaks: {', '.join(report.failed())}\n{report}")
        self.report = report


class _Stop(Exception):
    """A check ends here; what it found is in the report already."""


class _NotFixed(Exception):
    """The operator asked for random numbers that cannot be fixed."""


@contextlib.contextmanager
def _workshop():
    """A temporary folder, a silent log, and the random numbers of NumPy as they were afterwards."""
    from .globalfit import run_record

    numbers, disabled, versions = np.random.get_state(), logging.root.manager.disable, run_record.versions
    logging.disable(logging.CRITICAL)
    run_record.versions = functools.lru_cache(maxsize=1)(versions)  # a second for each of twenty small fits
    try:
        with tempfile.TemporaryDirectory(prefix="lisatools_check_") as folder:
            yield folder
    finally:
        run_record.versions = versions
        logging.disable(disabled)
        np.random.set_state(numbers)


@contextlib.contextmanager
def _user_code(report, check, what):
    """Turns an error in the code of the plug-in into a line of the report."""
    from .globalfit.branchview import NotAskedFor

    try:
        yield
    except (_Stop, _NotFixed):
        raise
    except NotAskedFor as error:
        report._cause = report._cause or error
        report._add("own branches", "FAILED", f"{what} stopped. {error}")
        raise _Stop from error
    except Exception as error:
        report._cause = report._cause or error
        report._add(check, "FAILED", f"{what} stopped with {type(error).__name__}: {error}")
        raise _Stop from error


# ----------------------------------------------------------------------
# Small fits with the plug-in in them
# ----------------------------------------------------------------------


def _blank(**settings):
    """``erebor.blank`` with orbits that take 0.1 GB and not 0.9. Without settings, the one of the how-to pages."""
    from .detector import EqualArmlengthOrbits
    from .globalfit.stock import erebor

    fit = erebor.blank(**{"nwalkers": 4, "ntemps": 1, **settings})
    if "orbits" in settings:
        return fit
    fit.general.orbits = fit.general.gpu_orbits = EqualArmlengthOrbits(
        force_backend="cpu", linear_interp_setup=False, dt=600.0)
    return fit


def _stay(model, state):
    """An operator that does nothing."""
    return state, None


def _host(array):
    from .utils.utility import asnumpy

    return np.asarray(asnumpy(array))


def _snr(signal, noise) -> float:
    """Signal-to-noise ratio of ``signal``."""
    from .analysiscontainer import AnalysisContainer

    value = np.real(AnalysisContainer(signal, noise).likelihood(source_only=True))
    return float(np.sqrt(max(0.0, -2 * float(value))))


class _Lab:
    """Makes the small fits: the branch under test, and a second source beside it.

    The fits are copies of ``fit``. If that has the branch already, as a ready-made fit has, the
    branch is taken as it is, and there is no second source.
    """

    def __init__(self, folder, branch, fit, declaration, operators, asked=None):
        from .globalfit.stock import StockGlobalFit

        self.folder, self.branch, self.declaration = folder, branch, dict(declaration)
        self.template = _blank(**(fit or {})) if fit is None or isinstance(fit, dict) else fit
        if not isinstance(self.template, StockGlobalFit):
            raise TypeError("fit must be a fit of lisatools.globalfit.stock that has not been built, or a dictionary "
                            f"with settings of erebor.blank, for example dict(nf=64, nt=32); got {type(fit).__name__}.")
        self.ready_made = branch in self.template.branches
        if self.ready_made and self.declaration:
            raise TypeError(f"the fit has a branch {branch!r} already, so {sorted(self.declaration)} "
                            "cannot be given.")
        self.operators, self.asked = operators, asked or {}  # and what fit.add_operator gets with them
        for key in ("operators", "moves"):
            self.declaration.pop(key, None)
        self.single = None  # a declaration to use in place of the branch's own, see _Problem
        self.shared = {}  # what the second source needs; a function may read it after a deepcopy
        self.count, self.truth = 0, None
        self.nwalkers = int(self.template.general.nwalkers)
        probe = self.fit(os.path.join(folder, "probe"))
        # a ready-made fit completes its settings when it is built
        self.settings = probe.build().source_info[branch] if self.ready_made else probe.branches[branch]
        self.branches = set(probe.branches)
        self.ndim = int(self.settings.ndim)
        self.nleaves = int(self.settings.nleaves_max)
        self.nleaves_min = int(self.settings.nleaves_min)
        self.prior = self.settings.priors[branch]
        self.signal_gen = getattr(self.settings, "signal_gen", None)
        self.truth = self._truth()
        self.louder, self.snr = 1.0, None

    def raise_noise(self) -> bool:
        """Make the noise of all further fits so strong that the source has an SNR of 1, if that can be done."""
        levels = getattr(self.template.general, "fixed_psd_params", None)
        if levels is None or self.snr is None or self.snr <= 1.0:
            return False
        self.louder = self.snr
        self.template = self.template(fixed_psd_params=[self.louder * x for x in levels])
        return True

    def _truth(self):
        """One row for each source that the data contain: the injection, or a draw of the prior."""
        given = self.declaration.get("injection")
        if given is None:
            state = np.random.get_state()
            np.random.seed(11)
            rows = _host(self.prior.rvs(size=(self.nleaves,)))
            np.random.set_state(state)
            return rows.reshape(self.nleaves, self.ndim)
        rows = np.atleast_2d(np.asarray(given, dtype=float))
        return np.broadcast_to(rows, (self.nleaves, self.ndim)) if len(rows) == 1 else rows

    def fit(self, folder, **general):
        """A new fit, not built, in which the operators under test are the only ones that change something."""
        from .globalfit import FunctionOperator

        fit = self.template(file_store_dir=str(folder), make_diagnostic_plots=False, **general)
        fit.general.progress, fit.general.random_seed = False, 5
        operators = deepcopy(list(self.operators))
        names = {operator for operator in operators if isinstance(operator, str)}  # those of a ready-made fit
        for stage in fit.recipe.stages:
            stage.operators[:] = [operator for operator in stage.operators if operator.name in names]
            names -= {operator.name for operator in stage.operators}
        operators = [operator for operator in operators if not isinstance(operator, str) or operator in names]
        others = [name for name in fit._info_branches if name != self.branch]
        last = fit.recipe.stages[-1].name if fit.recipe.stages else None
        if not self.ready_made:
            declaration = {**self.declaration, **(self.single or {})}
            if declaration.get("injection") is None and self.truth is not None and self.single is None:
                declaration["injection"] = self.truth
            fit.add_branch(self.branch, operators=[], **declaration)
            if declaration.get("signal_gen") is not None:
                from eryn.priors import UniformDistribution

                shared = self.shared
                number = shared.get("ndim", 1)
                fit.add_branch(NEIGHBOUR, ndim=number, operators=[],
                               priors={i: UniformDistribution(-50.0, 50.0) for i in range(number)},
                               signal_gen=lambda *x: shared["neighbour"](*x))
                others.append(NEIGHBOUR)
        for operator in operators:
            fit.add_operator(operator, branch=self.branch, stage=last, **self.asked)
        for name in others:
            # without sync_log_like: what the operator under test leaves in the state has to stay there
            stay = FunctionOperator(_stay, name=f"{name}_stays", sync_log_like=False)
            fit.add_operator(stay, branch=name, stage=last)
        fit.recipe.stages[:] = [stage for stage in fit.recipe.stages if stage.operators]
        for stage in fit.recipe.stages:
            for operator in stage.operators:
                operator.every = 1  # a step of the check is a step of the operator
        return fit

    def add_data(self, fit):
        """Put the source into the data of a fit that was built, and prepare the second source."""
        if self.ready_made or self.signal_gen is None:
            return
        data = fit.general_info.input_data_residual_array
        if self.single is not None:
            self.shared["prepare"](fit)
            return
        signals = [self.signal_gen(*row).transform(data.settings) for row in self.truth]
        for signal in signals:
            data.add_signal(signal)
        first = signals[0]
        self.snr = strength = max(_snr(first, self.noise(fit)), 1e-300)

        def neighbour(strengths):
            return type(first)(first.arr * (strengths / strength), first.settings)

        self.shared["neighbour"] = neighbour

    @staticmethod
    def noise(fit):
        """The noise model of a fit without noise branches."""
        general = fit.general_info
        return general.sensitivity_backend("check", **general.fixed_psd_kwargs)

    def spread_neighbours(self, state):
        """Give the second source another strength in each walker: 2 sigma down to -2 sigma."""
        if NEIGHBOUR in state.branches:
            strengths = np.linspace(2.0, -2.0, self.nwalkers) if self.nwalkers > 1 else [1.0]
            state.branches[NEIGHBOUR].coords[:, :, 0, 0] = strengths
        return state

    def start(self, folder=None, state=None, fixed=None, iterations=None, comm=None, fit=None):
        """A run that is ready for its first step. ``state`` is where it starts, instead of the usual place.

        With ``fixed`` the operator gets these numbers in place of random ones.
        """
        from .globalfit.run import GlobalFit

        if folder is None:
            self.count += 1
            folder = os.path.join(self.folder, f"run_{self.count}")
        if fit is None:
            fit = self.fit(folder)
        if iterations is not None:
            fit.general.num_iterations = iterations
        if fixed is not None:
            _hand_out(fit, fixed)
        if comm is not None:
            from .globalfit.communication.ranks import prepare_rank

            prepare_rank(fit, comm)
        fit.build()
        self.add_data(fit)
        run = GlobalFit(fit, comm)
        load = run.load_info
        fresh = not os.path.exists(fit.general_info.main_file_path)

        def load_info(priors):
            loaded = load(priors)
            if state is not None:
                return deepcopy(state)
            return self.spread_neighbours(loaded) if fresh else loaded

        run.load_info = load_info
        return run if comm is not None else run.prepare()

    def runtime(self, run):
        """The object that samples the branch."""
        operators = [operator for stage in run.curr.recipe.stages for operator in stage.operators]
        return next(operator.runtime for operator in operators if operator.branch == self.branch)


def _hand_out(fit, fixed):
    """Let the operators of ``fit`` get ``fixed`` as their ``model.random``."""
    from .globalfit.moves.walkerfanout import WalkerFanoutMixin

    def wrap(entry):
        materialize = entry.materialize

        def with_fixed_numbers(ctx):
            runtime = materialize(ctx)
            service = getattr(runtime, "gf_service", None)  # it calls the operator, with residual=
            target = runtime if service is None else service
            name = "fn" if service is not None else (
                "propose_local" if isinstance(runtime, WalkerFanoutMixin) else "propose")
            body = getattr(target, name)
            setattr(target, name, lambda model, state: body(model._replace(random=fixed), state))
            return runtime

        entry.materialize = with_fixed_numbers

    for stage in fit.recipe.stages:
        for entry in stage.operators:
            wrap(entry)


class _FixedNumbers:
    """Takes the place of ``model.random``: every draw of one kind gives the same number.

    So an operator has no random draws any more, and every walker gets the same numbers, in any order.

    Args:
        u: The number that a uniform draw between 0 and 1 gives.
        z: The number that a normal draw gives.
    """

    def __init__(self, u: float, z: float):
        self.u, self.z, self.calls = u, z, 0

    def _full(self, value, size):
        self.calls += 1
        if self.calls > 20000:
            raise _NotFixed("the operator draws again and again until something is fulfilled")
        return value if size is None else np.full(size, value)

    def random_sample(self, size=None):
        return self._full(self.u, size)

    random = random_sample

    def rand(self, *shape):
        return self._full(self.u, shape or None)

    def randn(self, *shape):
        return self._full(self.z, shape or None)

    def standard_normal(self, size=None):
        return self._full(self.z, size)

    def _broadcast(self, size, *numbers):
        return np.broadcast_shapes(*map(np.shape, numbers)) or None if size is None else size

    def normal(self, loc=0.0, scale=1.0, size=None):
        return loc + np.multiply(scale, self._full(self.z, self._broadcast(size, loc, scale)))

    def uniform(self, low=0.0, high=1.0, size=None):
        return low + np.subtract(high, low) * self._full(self.u, self._broadcast(size, low, high))

    def standard_exponential(self, size=None):
        return self._full(-np.log(self.u), size)

    def exponential(self, scale=1.0, size=None):
        return np.multiply(scale, self._full(-np.log(self.u), self._broadcast(size, scale)))

    def multivariate_normal(self, mean, cov, size=None, **_):
        step = np.linalg.cholesky(np.atleast_2d(cov)) @ np.full(len(mean), self.z)
        shape = () if size is None else tuple(np.atleast_1d(size))
        self._full(0.0, None)
        return np.broadcast_to(mean + step, shape + (len(mean),)).copy()

    def randint(self, low, high=None, size=None, dtype=int):
        low, high = (0, low) if high is None else (low, high)
        number = np.asarray(low + np.floor(self.u * np.subtract(high, low)), dtype=dtype)
        return self._full(number[()], self._broadcast(size, low, high))

    def choice(self, a, size=None, replace=True, p=None):
        a = np.arange(a) if np.ndim(a) == 0 else np.asarray(a)
        p = np.full(len(a), 1 / len(a)) if p is None else np.asarray(p)
        first = min(int(np.searchsorted(np.cumsum(p), self.u)), len(a) - 1)
        number = 1 if size is None else int(np.prod(size))
        index = np.full(number, first) if replace else (first + np.arange(number)) % len(a)
        self._full(0.0, None)
        return a[first] if size is None else a[index].reshape(size)

    def permutation(self, x):
        self._full(0.0, None)
        return np.arange(x) if np.ndim(x) == 0 else np.array(x)

    def shuffle(self, x):
        self._full(0.0, None)

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        raise _NotFixed(f"the operator uses model.random.{name}, which this check cannot fix")


# ----------------------------------------------------------------------
# The numbers in a state
# ----------------------------------------------------------------------


def _numbers(state, everything=True):
    """``{name: (array, axis of the walkers or None)}`` of a state, with zeros where there is no source."""
    out = {}
    for name, branch in state.branches.items():
        there = np.array(branch.inds, dtype=bool)
        out[f"the parameters of {name!r}"] = np.where(there[..., None], branch.coords, 0.0), 1
        out[f"the places in use of {name!r}"] = there, 1
    out["state.log_like"] = np.array(state.log_like), 1
    for name, sub in (getattr(state, "sub_states", None) or {}).items():
        if sub is None or not getattr(sub, "tempered_initialized", False):
            continue
        sub = deepcopy(sub)
        sub.reset_delta_counters()  # counters of one step are zero after a save, and not after a load
        there = np.array(sub.inds, dtype=bool)
        arrays = {"chain": np.where(there[..., None], sub.coords, 0.0), "inds": there}
        axes = {"chain": 1, "inds": 1}
        if everything:
            # an array that the operator makes when it is set up may not be there yet
            arrays = {**{k: v for k, v in sub.storage_arrays().items() if v is not None}, **arrays}
            axes = {**sub.walker_axes, **axes}
        for key, value in arrays.items():
            out[f"{key!r} in the sub-state of {name!r}"] = np.array(_host(value)), axes.get(key)
    return out


def _difference(one, other, tolerance=1e-7):
    """What differs between two results of :func:`_numbers`, in words; empty if nothing does."""
    out = []
    for name, (a, axis) in one.items():
        if name not in other:
            out.append(f"{name} are missing")
            continue
        b = other[name][0]
        if a.shape != b.shape:
            out.append(f"{name} have the shape {b.shape} and not {a.shape}")
            continue
        a, b = a.astype(float), b.astype(float)
        scale = np.nanmax(np.abs(a), axis=None, initial=0.0)
        allowed = tolerance * np.maximum(np.abs(a), 1e-3 * scale) + (TOLERANCE if "log_like" in name else 0)
        bad = ~((np.abs(a - b) <= allowed) | (np.isnan(a) & np.isnan(b)) | (a == b))
        if bad.any():
            where = np.unravel_index(np.nanargmax(np.where(bad, np.abs(a - b), -1)), a.shape)
            walker = "" if axis is None else f" in walker {where[axis]}"
            out.append(f"{name} differ{walker}: {a[where]:.10g} and {b[where]:.10g}")
    return out


def _permuted(state, order):
    """A copy of ``state`` in which walker ``w`` is walker ``order[w]`` of the old one."""
    from .globalfit.communication.walkerslice import merge_state, slice_state

    out = deepcopy(state)
    for w, old in enumerate(order):
        merge_state(out, slice_state(state, old, old + 1), w, w + 1)
    return out


# ----------------------------------------------------------------------
# The template function
# ----------------------------------------------------------------------


def check_signal_gen(signal_gen, *, ndim, priors, injection=None, fit=None, points=8, seed=1, **other):
    """Check a template function: ``signal_gen(*parameters)`` returns a signal on the grid of the data.

    It is called at ``injection`` and at ``points`` draws of the prior, and twice at the first one.

    Args:
        signal_gen: The function.
        ndim, priors, injection: As for ``fit.add_branch``.
        fit: What the data grid is taken from: settings of ``erebor.blank``, as a dictionary, or a fit of
            :mod:`lisatools.globalfit.stock` that has not been built. Default: ``erebor.blank()``.
        points: Number of draws of the prior.
        seed: Seed of these draws.
        **other: The other arguments of ``fit.add_branch`` are accepted and not used, so that one
            dictionary serves all checks.

    Returns:
        Report: What was found.

    Raises:
        ContractError: The function breaks the contract.
    """
    name = getattr(signal_gen, "__name__", type(signal_gen).__name__)
    report = Report(f"check_signal_gen: {name}")
    with _workshop() as folder, contextlib.suppress(_Stop):
        lab = _Lab(folder, "source", fit, dict(ndim=ndim, priors=priors, signal_gen=signal_gen,
                                               injection=injection), [_stay])
        np.random.seed(seed)
        _check_templates(report, lab, folder, points)
    return report._finish()


def _check_templates(report, lab, folder, points):
    """The lines of :func:`check_signal_gen`."""
    fit = lab.fit(folder)
    with _user_code(report, "template", "Making a fit with this branch"):
        fit.build()
    data, noise = fit.general_info.input_data_residual_array, lab.noise(fit)
    given = lab.declaration.get("injection") is not None
    rows = _host(lab.prior.rvs(size=(points,))).reshape(points, lab.ndim)
    if given:
        rows = np.concatenate([lab.truth, rows])

    def fail(text):
        report._add("template", "FAILED", text)

    start = time.perf_counter()
    made = [(row, *_template(report, lab, fit, row)) for row in rows]
    seconds = (time.perf_counter() - start) / len(rows)
    made = [(row, signal, moved, _host(signal.arr).copy()) for row, signal, moved in made if signal is not None]
    if not made:
        fail(f"There is no template at any of the {len(rows)} points: every call raised WaveformDomainError.")
        raise _Stop
    changed = [row for row, signal, _, was in made if not np.array_equal(_host(signal.arr), was)]
    if len(made) > 1 and made[0][1].arr is made[1][1].arr or changed:
        fail("A template changes when the function is called for other parameters: it gives out the same array "
             "again and\nagain. Return a new array, or a copy.")
        raise _Stop

    row, _, moved, _ = made[0]
    here = _host(moved.arr)
    again = _template(report, lab, fit, row)[1]
    if again is None or np.abs(_host(again.arr) - here).max() > 1e-9 * np.abs(here).max():
        fail(f"Two calls with the same parameters {row.tolist()} gave different templates. The residual is wrong as "
             "soon as\nthe template is made again: the fit adds what it did not subtract. Is there a random number in "
             "the function, or\nsomething that it remembers?")
    strengths = [_snr(moved, noise) for _, _, moved, _ in made]
    if max(strengths) == 0.0:
        fail(f"The template is zero between {data.settings.min_freq:.3g} and {data.settings.max_freq:.3g} Hz, which is "
             f"the band of the data, at all {len(made)} points.\nAre the units right, for example mHz and Hz?")
    for i in range(lab.ndim) if report.ok else ():
        other = row.copy()
        other[i] = next((r[i] for r in rows if r[i] != row[i]), row[i])
        moved = _template(report, lab, fit, other)[1]
        if other[i] != row[i] and moved is not None and np.array_equal(_host(moved.arr), here):
            report._add("template", "note", f"parameter {i} changes nothing: the template is the same at {row[i]:g} and "
                                            f"at {other[i]:g}. Is this meant?")
    if report.ok:
        report._add("template", "ok", (
            f"{len(rows)} points" + (f", {len(rows) - len(made)} without a template" * (len(made) < len(rows)))
            + f"; SNR {strengths[0]:.3g} {'at the injection' if given else 'at the first one'}\n{1e3 * seconds:.3g} ms "
            f"for one, with its transformation to the data; {made[0][1].arr.nbytes / 1e6:.3g} MB"))


def _template(report, lab, fit, row):
    """The signal for the parameters ``row``, and the same in the domain of the data; or ``None`` twice."""
    from .domains import DomainBase
    from .utils.exceptions import WaveformDomainError

    data, general = fit.general_info.input_data_residual_array, fit.general_info

    def fail(text, error=None):
        report._cause = report._cause or error
        report._add("template", "FAILED", text)
        raise _Stop

    try:
        signal = lab.signal_gen(*row)
    except WaveformDomainError:
        return None, None
    except Exception as error:
        fail(f"At the parameters {row.tolist()} it stopped with {type(error).__name__}: {error}\n"
             "If the source does not exist there, raise lisatools.utils.exceptions.WaveformDomainError: the point is "
             "refused\nthen. Any other error ends the run.", error)
    if not isinstance(signal, DomainBase):
        fail(f"It returned a {type(signal).__name__}.\nPut the array into a signal of lisatools.domains, for example "
             "TDSignal(array, TDSettings(N=..., dt=..., t0=...)).")
    if signal.arr.shape[0] != data.arr.shape[0]:
        fail(f"It returned {signal.arr.shape[0]} channel(s), and the data have {data.arr.shape[0]}: X, Y and Z, in "
             "this order.")
    try:
        moved = type(data)(data.xp.zeros_like(data.arr), data.settings)
        moved.add_signal(signal.transform(data.settings))
    except Exception as error:
        fail(f"Its signal does not fit the data: {type(error).__name__}: {error}\n"
             f"The data have {round(general.Tobs / general.dt)} samples, {general.dt:g} s apart, and start at "
             f"{data.settings.t0:g} s. All three must be the same.", error)
    if not np.isfinite(_host(moved.arr)).all():
        fail(f"At the parameters {row.tolist()} the template has values that are not finite.")
    return signal, moved


# ----------------------------------------------------------------------
# The branch
# ----------------------------------------------------------------------


def check_branch(branch, *, fit=None, seed=1, **declaration):
    """Check what ``fit.add_branch(branch, **declaration)`` declares. Its operators are not run.

    The template function is checked as in :func:`check_signal_gen`. Then a small fit with the
    branch is made, stored and loaded again.

    Args:
        branch: Name of the branch.
        fit: In which fit the branch is tried: settings of ``erebor.blank``, as a dictionary, or a fit of
            :mod:`lisatools.globalfit.stock` that has not been built. Default: ``erebor.blank()``. A fit that has
            the branch already is taken as it is.
        seed: Seed of the random numbers.
        **declaration: The arguments of ``fit.add_branch``.

    Returns:
        Report: What was found.

    Raises:
        ContractError: The branch breaks the contract.

    Example:
        .. code-block:: python

            LINE = dict(ndim=2, priors=PRIORS, signal_gen=line_template, injection=[[-22.0, 3.0]])
            print(check_branch("line", **LINE))
    """
    report = Report(f"check_branch: {branch}")
    with _workshop() as folder, contextlib.suppress(_Stop):
        np.random.seed(seed)
        lab = _Lab(folder, branch, fit, declaration, [_stay])
        if lab.signal_gen is not None and not lab.ready_made:
            _check_templates(report, lab, os.path.join(folder, "template"), 8)
        _check_prior(report, lab)
        _check_stored(report, lab)
        report._add("operators", "note", "the operators of the branch are not part of this check: use check_operator")
    return report._finish()


def _check_prior(report, lab):
    """The prior and the starting point."""
    with _user_code(report, "prior", "The prior"):
        draws = _host(lab.prior.rvs(size=(1000,)))
        if draws.shape != (1000, lab.ndim):
            report._add("prior", "FAILED", f"rvs(size=(1000,)) gives the shape {draws.shape}, and not "
                                           f"(1000, {lab.ndim}).")
            raise _Stop
        density = _host(lab.prior.logpdf(draws))
    if density.shape != (1000,) or not np.isfinite(density).all():
        report._add("prior", "FAILED", (
            f"logpdf of 1000 draws of the prior itself has the shape {density.shape} and "
            f"{int(np.sum(~np.isfinite(density)))} values that are not finite. A chain that starts at "
            "such a draw can never move."))
    given = lab.declaration.get("injection")
    if given is not None and not np.isfinite(_host(lab.prior.logpdf(lab.truth))).all():
        report._add("prior", "FAILED", f"The starting point (injection) {lab.truth.tolist()} is outside the "
                                       "prior.\nAre the parameters in the order of the prior?")
    if "prior" not in report.failed():
        report._add("prior", "ok", "1000 draws" + ("" if given is None else "; the injection is inside"))


def _check_stored(report, lab):
    """A fit with the branch is made, stored and loaded."""
    folder = os.path.join(lab.folder, "stored")
    with _user_code(report, "stored", "A small fit with this branch"):
        run = lab.start(folder)
        for model, state in run.sample(iterations=1):
            stored = deepcopy(state)
        if lab.signal_gen is not None and not lab.ready_made:
            _compare_by_hand(report, lab, run, stored)
        again = lab.start(folder)
    wrong = _difference(_numbers(stored), _numbers(again.state))
    for name, sub in (getattr(stored, "sub_states", None) or {}).items():
        loaded = (getattr(again.state, "sub_states", None) or {}).get(name)
        if getattr(sub, "tempered_initialized", False) and lab.declaration.get("sub_backend") is None \
                and not lab.ready_made:
            wrong.append(f"the sub-state of {name!r} is not in the file: give add_branch(..., "
                         "sub_backend=...) too, for example ModuleSubBackend")
        elif type(loaded) is not type(sub):
            wrong.append(f"the sub-state of {name!r} comes back as a {type(loaded).__name__}")
    if wrong:
        report._add("stored", "FAILED", "After the fit was loaded from its file, " + "; ".join(wrong) + ".")
    elif "stored" not in report.failed():
        size = os.path.getsize(run.curr.general_info.main_file_path) / 1e6
        report._add("stored", "ok", "the fit was loaded from its file with the same residuals and the same "
                                    f"numbers ({size:.1f} MB)")


def _compare_by_hand(report, lab, run, state):
    """The residual that the fit has made, against the data minus the templates, made here."""
    data = run.curr.general_info.input_data_residual_array
    for w in range(lab.nwalkers):
        left = type(data)(data.arr.copy(), data.settings)
        for name, branch in state.branches.items():
            generator = getattr(run.curr.source_info[name], "signal_gen", None)
            for row in branch.coords[0, w][branch.inds[0, w]] if generator is not None else ():
                left.add_signal(generator(*row).transform(data.settings), sign=-1)
        container = run.model.analysis_container_arr[w]
        left.arr[:] -= container.data.arr
        off = _snr(left, container.sens_mat)
        if off > TOLERANCE:
            report._add("stored", "FAILED", (
                f"The residual that the fit made for walker {w} is not the data minus the templates: a "
                f"signal of SNR {off:.3g} is left. Does the function change its template after it has "
                "returned it?"))
            return


# ----------------------------------------------------------------------
# The operator
# ----------------------------------------------------------------------


def check_operator(operator, branch, *, residual=None, drift="keep", stay_open=None, fit=None, also_changes=(),
                   reads_other_walkers=False, own_templates=False, samples=True, silence=None, steps=5,
                   starts=200, seed=1, **declaration):
    """Check an operator: what ``fit.add_operator`` or ``operators=[...]`` of ``fit.add_branch`` takes.

    In this order, by the names of :data:`lisatools.globalfit.api.RULES`:

    * ``residual``, ``numbers``, ``own branches``: after each of ``steps`` steps, the residuals are made
      again from the state and compared;
    * ``restart``: the fit goes on, once in memory and once loaded from its file, with the same random
      numbers, and has to arrive at the same numbers;
    * ``walkers``: with fixed numbers in place of random ones, the walkers in another order have to
      give the same result in that order;
    * ``ranks``: with fixed numbers, four ranks with one walker each have to agree with one process;
    * ``no data``: the noise is made so strong that the data say nothing. Walkers start at draws of the
      prior, make a few steps, and have to be distributed like the prior afterwards. This is done
      ``starts`` times;
    * ``data``: the same with data, for which the posterior is known. The steps of the operator, as
      measured before, set its width.

    The fit has a second source, which the operator must leave alone. It differs from walker to walker, so
    their residuals do.

    Args:
        operator: A function ``fn(model, state)``, an :class:`~lisatools.globalfit.Operator`, a move of eryn, or
            the name of an operator of a ready-made ``fit``.
        branch: Name of the branch that it samples.
        residual, drift, stay_open: As for ``fit.add_operator``: which sources are back in the residual when the
            operator is called. Default: none. The branches in a list count as its own. If they are not in the
            small fit, give a ``fit`` that has them.
        fit: In which fit the operator is tried: settings of ``erebor.blank``, as a dictionary, or a fit of
            :mod:`lisatools.globalfit.stock` that has not been built. Default: ``erebor.blank()``. Take a small
            grid, ``dict(nf=64, nt=32)``, if the template allows. A fit that has the branch already is taken as
            it is.
        also_changes: Names of other branches that the operator changes. Then ``data`` is left out, which knows
            the posterior of one branch alone.
        reads_other_walkers: The operator uses the parameters of other walkers, as a stretch move does. Then
            ``walkers`` and ``ranks`` cannot be checked with fixed numbers, and are left out.
        own_templates: The operator makes its templates itself and does not use the ``signal_gen`` of the
            fit. Then ``data`` is left out, which puts a template of its own into the fit.
        samples: ``False`` for an operator of a search, which need not leave the posterior unchanged. Then
            ``no data`` and ``data`` are left out.
        silence: Only for an operator that changes the noise. A function that is called with the object that
            samples, before ``no data``, and makes every likelihood in it the same number. Without it that
            check is left out: for other operators the check makes the noise strong, and here that is not
            possible.
        steps: Number of steps between two looks.
        starts: How many times the walkers start from new draws in the last two checks.
        seed: Seed of the random numbers. The result is the same each time.
        **declaration: The arguments of ``fit.add_branch`` for the branch. ``operators`` is not used.

    Returns:
        Report: What was found.

    Raises:
        ContractError: The operator breaks the contract.

    Example:
        .. code-block:: python

            LINE = dict(ndim=2, priors=PRIORS, signal_gen=line_template, injection=[[-22.0, 3.0]])
            print(check_operator(my_sampler, "line", **LINE))
            print(check_operator(my_joint_step, "line", residual="own", **LINE))
    """
    name = operator if isinstance(operator, str) else getattr(operator, "name", None) or getattr(
        operator, "__name__", type(operator).__name__)
    handed = residual if residual is not None else getattr(operator, "residual", None)
    title = f"check_operator: {name}, on the branch {branch!r}"
    if handed not in (None, "full"):
        title += f", residual={getattr(handed, '__name__', None) or repr(handed)}"
    report = Report(title)
    with _workshop() as folder:
        lab = _Lab(folder, branch, fit, declaration, [operator],
                   dict(residual=residual, drift=drift, stay_open=stay_open))
        lab.steps, lab.seed, lab.silence = int(steps), int(seed), silence
        lab.own = {branch, *also_changes, *(handed if isinstance(handed, (list, tuple)) else ())}
        if missing := lab.own - lab.branches:
            raise ValueError(
                f"The small fit has the branches {sorted(lab.branches)}, and not {sorted(missing)}. Give one that has "
                "them: fit = erebor.blank(...), fit.add_branch(..., operators=[]), and then fit=fit here.")
        lab.picks = callable(handed)
        lab.handed = handed not in (None, "full")
        end = None
        with contextlib.suppress(_Stop):
            end = _check_steps(report, lab)
        if end is not None:
            if reads_other_walkers:
                for check in ("walkers", "ranks"):
                    report._add(check, "not run", "the operator reads the parameters of other walkers")
            else:
                _check_fixed(report, lab, end)
            if samples:
                step = None
                with contextlib.suppress(_Stop):
                    step = _check_no_data(report, lab, int(starts))
                if own_templates:
                    report._add("data", "not run", "the operator makes its templates itself")
                elif len(lab.own) > 1:
                    report._add("data", "not run", "the operator changes several branches, and the check knows the "
                                                   "posterior of one alone")
                elif lab.ready_made or lab.signal_gen is None:
                    report._add("data", "not run", "the check needs a branch with a signal_gen that it can replace")
                elif step is None:
                    report._add("data", "not run", "the check without data comes first")
                else:
                    with contextlib.suppress(_Stop):
                        _check_data(report, lab, int(starts), step)
            else:
                report._add("no data", "not run", "the operator is for a search")
                report._add("data", "not run", "the operator is for a search")
    return report._finish()


def _check_steps(report, lab):
    """``residual``, ``numbers``, ``own branches`` and ``restart``. Returns the last state."""
    from .globalfit.branchview import _open_work

    with _user_code(report, "residual", "The run"):
        run, folder, before, worst, moved = _some_steps(report, lab, "steps")
        if not moved and lab.raise_noise():
            run, folder, before, worst, moved = _some_steps(report, lab, "steps_again")
            if moved:
                report._add("residual", "note", (
                    f"no walker moved, so the noise was made {lab.louder:.2g} times stronger: the steps are "
                    "large for this source"))
        if not moved:
            report._add("residual", "FAILED", (
                f"No walker moved in {lab.steps} steps, so nothing could be checked.\n"
                "Are the steps too large? Does the operator start near the source (injection=...)? Or give more "
                "steps=."))
            raise _Stop
        report._add("residual", "ok", f"after each of {lab.steps} steps, to an SNR of {worst:.1g}")
        if _open_work(run.model.analysis_container_arr).warned:
            report._add("residual", "note", (
                "the first thing that the operator does to a residual is to add a template. Its own sources are in "
                "there already: the fit has put them back. If this is one of them, it is there twice"))
        report._add("numbers", "ok", f"after each of {lab.steps} steps")
        report._add("own branches", "ok", f"only {', '.join(map(repr, sorted(lab.own)))} changed"
                    + ", and there only the sources that were handed over" * lab.handed)

        end = deepcopy(before)
        in_memory = _go_on(lab, run, lab.seed + 1)
        loaded = lab.start(folder)
        wrong = _difference(_numbers(end), _numbers(loaded.state))
        if wrong:
            report._add("restart", "FAILED", "After the fit was loaded from its file, " + "; ".join(wrong) + ".")
            return end
        from_file = _go_on(lab, loaded, lab.seed + 1)
    wrong = _difference(in_memory, from_file)
    if wrong:
        with _user_code(report, "restart", "The run"):
            twice = _go_on(lab, lab.start(folder), lab.seed + 1)
        if _difference(from_file, twice):
            reason = ("Two fits that were loaded from the same file, with the same random numbers, differ as "
                      "well. So the operator has random numbers of its own, or remembers something in a "
                      "global variable.\nDraw from model.random.")
        else:
            reason = ("The operator remembers something from one step to the next that is not in the state, for "
                      "example a counter, a step size or a log-likelihood.\nPut it into a sub-state "
                      "(add_branch(..., sub_state=..., sub_backend=...)), return it from for_restart(), or do "
                      "without.")
        report._add("restart", "FAILED", (
            f"{lab.steps} steps in memory and {lab.steps} steps from the file end at different places: "
            + "; ".join(wrong[:3]) + f".\n{reason}"))
    else:
        report._add("restart", "ok", f"{lab.steps} steps in memory and from the file give the same")
    return end


def _some_steps(report, lab, name):
    """Make the steps, and look at the state after each. Returns the run, its folder, the last state, the
    largest SNR that a residual was off, and whether a walker moved."""
    folder, moved, worst = os.path.join(lab.folder, name), False, 0.0
    np.random.seed(lab.seed)
    run = lab.start(folder)
    run.model.random.seed(lab.seed)
    before = deepcopy(run.state)
    for step, (model, state) in enumerate(run.sample(iterations=lab.steps), 1):
        worst = max(worst, _look(report, lab, run, state, before, step))
        moved |= any(not np.array_equal(before.branches[b].coords, state.branches[b].coords)
                     or not np.array_equal(before.branches[b].inds, state.branches[b].inds) for b in lab.own)
        if not report.ok:
            raise _Stop
        before = deepcopy(state)
    return run, folder, before, worst, moved


def _go_on(lab, run, seed):
    """The numbers after some more steps, which are not stored."""
    np.random.seed(seed)
    run.model.random.seed(seed)
    for _, state in run.sample(iterations=lab.steps, store=False):
        pass
    return _numbers(state)


def _look(report, lab, run, state, before, step):
    """Make the containers again from the state and compare. Returns the largest SNR that is off."""
    live = run.model.analysis_container_arr
    again = run.setup_acs(state, rebuild_residuals=True)
    log_like = _host(again.likelihood(complex=False))
    noise_off = [w for w in range(len(live)) if not np.allclose(
        _host(live[w].sens_mat.invC), _host(again[w].sens_mat.invC), rtol=1e-6, atol=0.0, equal_nan=True)]
    for w in range(len(live)):
        again[w].data.arr[:] = live[w].data.arr - again[w].data.arr
    off = lab.louder * np.sqrt(np.maximum(0.0, -2 * _host(again.likelihood(source_only=True, complex=False))))
    wrong = [w for w in range(len(live)) if not off[w] <= TOLERANCE]
    if wrong:
        w = max(wrong, key=lambda w: np.nan_to_num(off[w], nan=np.inf))
        report._add("residual", "FAILED", (
            f"After step {step}, the residual of walker(s) {wrong} is not the data minus the templates of the "
            f"state. In walker {w} a signal of SNR {off[w]:.3g} is too much or missing.\n"
            "Was a template subtracted and not the old one put back, or were coordinates written without "
            "the residual? branch_view(...).commit(w, x) does both."))
    if noise_off:
        report._add("residual", "FAILED", (
            f"After step {step}, the noise model of walker(s) {noise_off} is not the one of the noise "
            "parameters in the state."))
    for b in state.branches:
        same = np.array_equal(before.branches[b].coords, state.branches[b].coords) and np.array_equal(
            before.branches[b].inds, state.branches[b].inds)
        if b not in lab.own and not same:
            report._add("own branches", "FAILED", (
                f"In step {step} the operator changed the branch {b!r}.\nIf this is meant, name it: "
                f"check_operator(..., also_changes=[{b!r}])."))
    mine = state.branches[lab.branch]
    _inside(report, lab, np.array(mine.coords[0]), np.array(mine.inds[0], dtype=bool))
    stored = np.array(state.log_like[0], dtype=float)
    bad = [w for w in range(len(live)) if not abs(stored[w] - log_like[w]) <= TOLERANCE + 1e-9 * abs(log_like[w])]
    if bad and not wrong and not noise_off:
        w = bad[0]
        report._add("numbers", "FAILED", (
            f"After step {step}, state.log_like of walker {w} is {stored[w]:.8g}, and the log-likelihood of its "
            f"residual is {log_like[w]:.8g}.\nA full operator ends with\n"
            "state.log_like[:] = asnumpy(model.analysis_container_arr.likelihood(complex=False))"))
    for name, sub in (getattr(state, "sub_states", None) or {}).items():
        if sub is None or not getattr(sub, "tempered_initialized", False):
            continue
        row = state.branches[name]
        there = np.array(row.inds[0], dtype=bool)
        if not np.array_equal(there, sub.inds[0]) or not np.array_equal(row.coords[0][there], sub.coords[0][there]):
            report._add("numbers", "FAILED", (
                f"After step {step}, row 0 of the sub-state of {name!r} is not the row of the state.\n"
                "Write the sub-state and call sub_state.sync_cold_row(state, branch)."))
    return float(np.nanmax(off, initial=0.0))


#: Numbers for :class:`_FixedNumbers`: one that accepts most steps, one that refuses most, and steps both ways.
ROUNDS = ((0.5, 0.7), (0.05, -0.7), (0.93, 0.3), (1e-3, -1.5), (0.3, 1.5), (0.7, -0.2))


def _check_fixed(report, lab, end):
    """``walkers`` and ``ranks``."""

    def result(state, fixed, seed, steps=1):
        np.random.seed(seed)
        run = lab.start(state=state, fixed=_FixedNumbers(*fixed))
        for _, after in run.sample(iterations=steps, store=False):
            pass
        return deepcopy(after)

    order = np.roll(np.arange(lab.nwalkers), 1)
    wrong, moved = [], 0
    try:
        with _user_code(report, "walkers", "The run"):
            one, two = (_numbers(result(end, ROUNDS[0], seed), False) for seed in (1, 2))
            if _difference(one, two):
                reason = "the operator draws random numbers from somewhere else than model.random"
                report._add("walkers", "not run", reason)
                report._add("ranks", "not run", reason)
                return
            for fixed in ROUNDS:
                straight = result(end, fixed, 1)
                turned = result(_permuted(end, order), fixed, 1)
                moved += int(np.sum(np.any(straight.branches[lab.branch].coords[0]
                                           != end.branches[lab.branch].coords[0], axis=(-2, -1))))
                wrong += _difference(_numbers(_permuted(straight, order), False), _numbers(turned, False))
    except _NotFixed as error:
        for check in ("walkers", "ranks"):
            report._add(check, "not run", str(error))
        return
    except _Stop:
        return
    if lab.nwalkers < 2 or not moved:
        report._add("walkers", "not run", "the fit has one walker" if lab.nwalkers < 2 else
                    f"no walker moved in {len(ROUNDS)} steps with fixed numbers")
    elif wrong:
        report._add("walkers", "FAILED", (
            "With the walkers in another order, the same step gives another result: " + "; ".join(wrong[:3])
            + ".\nDoes a walker use the residual, the noise or the log-likelihood of another one? If the operator "
            "reads the parameters of other walkers on purpose, say so: check_operator(..., "
            "reads_other_walkers=True)."))
    else:
        report._add("walkers", "ok", f"{len(ROUNDS)} steps with the walkers in two orders; "
                                     f"{moved} of {len(ROUNDS) * lab.nwalkers} were accepted")
    with contextlib.suppress(_Stop), _user_code(report, "ranks", "The run on several ranks"):
        _check_ranks(report, lab, end, result)


def _check_ranks(report, lab, end, result):
    """One process with all walkers against one rank for each walker."""
    from .globalfit.communication.fakecomm import FakeWorld
    from .globalfit.hdfbackend import GFHDFBackend
    from .globalfit.moves import GlobalFitOperator
    from .globalfit.moves.globalfitmove import _does_its_own_bookkeeping

    runtime = lab.runtime(lab.start(state=end))
    if any(getattr(operator, "on", None) == "head" for operator in (*lab.operators, runtime)):
        report._add("ranks", "not run", 'it runs on the first rank only (on="head")')
        return
    serves = isinstance(runtime, GlobalFitOperator) and type(runtime).gf_serve is not GlobalFitOperator.gf_serve
    if not serves and _does_its_own_bookkeeping(runtime):
        report._add("ranks", "not run", (
            "the operator inherits from one that works in one process. For several ranks, write a full operator with\n"
            "WalkerFanoutMixin, see the page \"Ranks and GPUs in an operator\""))
        return
    steps, wrong = 2, []
    for fixed in ROUNDS[1:5]:
        folder = os.path.join(lab.folder, f"ranks_{fixed[0]}")
        fits = [lab.fit(folder) for _ in range(lab.nwalkers + 1)]

        def one_rank(rank, comm):
            run = lab.start(state=end, fixed=_FixedNumbers(*fixed), iterations=steps, comm=comm, fit=fits[rank])
            run.run_global_fit()
            return run.curr.general_info.main_file_path

        path = FakeWorld(lab.nwalkers + 1, timeout=120.0).run(one_rank)[0]
        last = GFHDFBackend(path, sub_backend=fits[0].engine_info.branch_backends,
                            sub_state_bases=fits[0].engine_info.branch_states).get_last_sample()
        wrong += _difference(_numbers(result(end, fixed, 1, steps), False), _numbers(last, False))
    if wrong:
        report._add("ranks", "FAILED", (
            f"{lab.nwalkers} ranks with one walker each do not give what one process gives: "
            + "; ".join(wrong[:3]) + ".\nDoes the operator take a mean or a spread over the walkers, or count them? "
            "On a rank it sees only some of them."))
    else:
        report._add("ranks", "ok", f"{lab.nwalkers} ranks with one walker each give what one process gives")


# ----------------------------------------------------------------------
# The distribution that an operator leaves
# ----------------------------------------------------------------------


class _Problem:
    """A posterior that is known: the prior times a Gaussian in the parameters, different for each walker.

    The template is ``sum_i (x_i - centre_i) / width_i * pattern_i``, and the patterns are orthogonal and have
    an SNR of one. The data are zero, and the second source has the strength ``shift[w, i]`` in pattern ``i``. So
    for walker ``w`` the log-likelihood is ``-1/2 sum_i ((x_i - centre_i) / width_i + shift[w, i])^2``.
    """

    def __init__(self, lab, centre=None, width=None, shift=None):
        self.lab, self.flat = lab, centre is None
        self.centre, self.width, self.shift = centre, width, shift

    def signal_gen(self, *x):
        settings, kind = self.settings
        if self.flat:
            return kind(self.patterns[0], settings)
        strength = (np.asarray(x) - self.centre) / self.width
        return kind(np.tensordot(strength, self.patterns, 1), settings)

    def neighbour(self, *strength):
        settings, kind = self.settings
        return kind(np.tensordot(np.asarray(strength), self.patterns, 1), settings)

    def prepare(self, fit):
        """Called when the data of a fit are there: make the patterns."""
        data = fit.general_info.input_data_residual_array
        data.arr[:] = 0.0
        self.settings = data.settings, type(data)
        shape = (self.lab.ndim,) + data.arr.shape
        patterns = np.zeros(shape, dtype=data.arr.dtype)
        if not self.flat:
            pixels, noise = data.arr[0].size, self.lab.noise(fit)
            for i, p in enumerate(np.linspace(0.3, 0.7, self.lab.ndim)):
                patterns[i][0].flat[int(p * pixels)] = 1.0
                patterns[i] /= _snr(type(data)(patterns[i] * 1e-20, data.settings), noise) / 1e-20
        self.patterns = patterns

    def draw(self, w, beta, size):
        """Independent draws for walker ``w`` at the inverse temperature ``beta``, ``(size, ndim)``."""
        prior = self.lab.prior
        if self.flat or beta == 0:
            return _host(prior.rvs(size=(size,)))
        middle, width = self.centre - self.width * self.shift[w], self.width / np.sqrt(beta)
        out, got = [], 0
        while got < size:
            x = middle + width * np.random.standard_normal((20000, self.lab.ndim))
            density = _host(prior.logpdf(x))
            keep = np.log(np.random.random(len(x))) < density - density.max()
            out.append(x[keep])
            got += int(keep.sum())
        return np.concatenate(out)[:size]

    def log_like(self, x, w):
        """Of the parameters ``x`` ``(..., ndim)`` of one source."""
        return 0.0 if self.flat else -0.5 * np.sum(((x - self.centre) / self.width + self.shift[w]) ** 2, -1)


def _check_no_data(report, lab, starts):
    """The prior comes back. Returns the typical size of one step in each parameter."""
    levels, strong = getattr(lab.template.general, "fixed_psd_params", None), {}
    if lab.silence is None:
        if levels is None or {"psd", "galfor", "sgwb"} & set(lab.template.branches):
            report._add("no data", "not run", "the noise of this fit is not fixed, so the data cannot be made "
                                              "silent: see silence= of check_operator")
            return None
        strong["fixed_psd_params"] = [1e15 * x for x in levels]
    problem = _Problem(lab)
    with _user_code(report, "no data", "The run"):
        chain, there = _chains(lab, problem, starts, **strong)
    return _judge(report, lab, "no data", problem, chain, there, "the prior")


def _check_data(report, lab, starts, step):
    """A known posterior comes back, a different one for each walker."""
    spread = _host(lab.prior.rvs(size=(4000,))).std(axis=0)
    width = np.clip(1.5 * step, 1e-9 * spread, 0.4 * spread)
    for _ in range(1000):  # a place where no walker has its posterior outside the prior
        centre = _host(lab.prior.rvs(size=(1,)))[0]
        shift = np.random.uniform(-2.0, 2.0, size=(lab.nwalkers, lab.ndim))
        if np.isfinite(_host(lab.prior.logpdf(centre - width * shift))).all():
            break
    problem = _Problem(lab, centre, width, shift)
    with _user_code(report, "data", "The run"):
        chain, there = _chains(lab, problem, starts)
    _judge(report, lab, "data", problem, chain, there, "the posterior")


def _chains(lab, problem, starts, **general):
    """``(coords, inds)`` of the coldest temperature, axes: start, step, walker, source, parameter."""
    name = lab.branch
    lab.shared.update(neighbour=problem.neighbour, prepare=problem.prepare, ndim=lab.ndim)
    # a function and not the method: a fit copies its settings, and the method with its problem
    lab.single = dict(signal_gen=lambda *x, **kwargs: problem.signal_gen(*x), injection=None)
    if not problem.flat:
        lab.single.update(nleaves_max=1, nleaves_min=1)
    template, lab.template = lab.template, lab.template(**general)
    try:
        run = lab.start()
    finally:
        lab.template, lab.single = template, None
        lab.shared.pop("ndim")
    if problem.flat and lab.silence is not None:
        lab.silence(lab.runtime(run))
    state = run.state
    if not problem.flat:
        state.branches[NEIGHBOUR].coords[:, :, 0] = problem.shift
        for w in range(lab.nwalkers):
            live = run.model.analysis_container_arr[w].data
            live.arr[:] = -problem.neighbour(*problem.shift[w]).arr
    nleaves = state.branches[name].coords.shape[2]
    fewest = min(lab.nleaves_min, nleaves)

    def draw_all(state):
        """New, independent starting points on every temperature."""
        sub = (getattr(state, "sub_states", None) or {}).get(name)
        own = sub if getattr(sub, "tempered_initialized", False) else None
        for target in filter(None, (state.branches[name], own)):
            for t in range(len(target.coords)):
                beta = _beta(state if target is not own else own, t, own is target)
                for w in range(lab.nwalkers):
                    target.coords[t, w] = problem.draw(w, beta, nleaves)
                    target.inds[t, w] = np.arange(nleaves) < np.random.randint(fewest, nleaves + 1)
        if own is not None:
            x = own.coords
            log_prior = _host(lab.prior.logpdf(x.reshape(-1, lab.ndim))).reshape(x.shape[:-1]) * own.inds
            log_like = np.stack([problem.log_like(x[:, w], w) * np.ones(x[:, w].shape[:2]) for w in
                                 range(lab.nwalkers)], axis=1) * own.inds
            for mine, value in ((own.log_prior, log_prior), (own.log_like, log_like)):
                mine[:] = np.moveaxis(value, -1, 0) if mine.ndim == 3 else value.sum(-1)
            own.sync_cold_row(state, name)
        if not problem.flat:  # with a silent likelihood the residual does not matter
            for w in range(lab.nwalkers):
                live = run.model.analysis_container_arr[w].data
                row = state.branches[name].coords[0, w, 0]
                live.arr[:] = -problem.neighbour(*problem.shift[w]).arr - problem.signal_gen(*row).arr
                state.log_like[:, w] = problem.log_like(row, w)

    coords, inds = [], []
    draw_all(state)
    look = state.branches[name]
    here = [[look.coords[0].copy()], [look.inds[0].copy()]]
    for _, state in run.sample(iterations=starts * lab.steps, store=False, sync_log_like=problem.flat):
        look = state.branches[name]
        here[0].append(look.coords[0].copy())
        here[1].append(look.inds[0].copy())
        if len(here[0]) == lab.steps + 1:
            coords.append(here[0])
            inds.append(here[1])
            draw_all(state)
            here = [[look.coords[0].copy()], [look.inds[0].copy()]]
    return np.array(coords), np.array(inds, dtype=bool)


def _percent(x) -> str:
    return f"{100 * x:.0f} %" if x > 0.1 else f"{100 * x:.1g} %"


def _beta(holder, t, own):
    """Inverse temperature of row ``t``; the first source stands for all of them."""
    betas = getattr(holder, "betas_all", None) if own else None
    betas = betas[0] if betas is not None else getattr(holder, "betas", None)
    return 1.0 if betas is None else float(np.asarray(betas)[t])


def _features(rows, inds, table):
    """Functions of the parameters whose means say what the distribution is, and their names.

    ``u`` is the rank of a parameter among the draws in ``table``: between 0 and 1, and uniform if all is
    well. The functions are cosines of it: ``cos(pi u)`` shows the mean, ``cos(2 pi u)`` the spread, and so on.

    Args:
        rows: Parameters, ``(n, sources, ndim)``.
        inds: Where there is a source, ``(n, sources)``.
        table: Draws, sorted in each column.

    Returns:
        ``(names, values)``; the values are summed over the sources, ``(functions, n)``.
    """
    ndim, names, values = rows.shape[-1], [], []
    grid = np.linspace(0.0, 1.0, len(table))
    u = np.stack([np.interp(rows[..., i], table[:, i], grid) for i in range(ndim)], axis=-1)
    for i in range(ndim):
        for k, word in enumerate(("mean", "spread", "shape", "shape"), 1):
            names.append((f"the {word} of parameter {i}", i))
            values.append(np.cos(k * np.pi * u[..., i]))
        for j in range(i):
            names.append((f"the correlation of the parameters {j} and {i}", i))
            values.append(np.cos(np.pi * u[..., i]) * np.cos(np.pi * u[..., j]))
    names.append(("the number of sources", None))
    values.append(np.ones(inds.shape))
    return names, np.sum(np.array(values) * inds, axis=-1)


def _errors_off(first, last, expected):
    """How many statistical errors the mean of ``last`` is off ``expected``, for each row.

    ``first`` are the values before the steps. Their mean is ``expected`` by construction, and ``last`` follows
    them, the more the smaller the steps are. So what ``first`` is off by chance is taken out with a straight
    line. This makes small steps and large ones testable alike.
    """
    number = first.shape[1]
    x, y = first - first.mean(axis=1, keepdims=True), last - last.mean(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        slope = np.nan_to_num(np.sum(x * y, axis=1) / np.sum(x * x, axis=1))
    scatter = np.sqrt(np.sum((y - slope[:, None] * x) ** 2, axis=1) / (number - 2) / number)
    off = last.mean(axis=1) + slope * (expected - first.mean(axis=1)) - expected
    return np.divide(off, scatter, out=np.zeros(len(off)), where=scatter > 1e-12)


def _inside(report, lab, coords, inds):
    """Stop if a source is outside the prior. ``coords`` ``(..., ndim)``, and ``inds`` where there is one."""
    rows = coords[inds]
    outside = rows[~np.isfinite(_host(lab.prior.logpdf(rows)))] if len(rows) else rows
    if len(outside):
        report._add("no data", "FAILED", f"A walker went to {outside[0].tolist()}, which is outside the prior.\n"
                                         "Refuse a step to a point where the log-prior is -inf.")
        raise _Stop


def _judge(report, lab, check, problem, chain, there, what):
    """Are the walkers after the steps distributed like the draws at which they started?

    Returns the typical size of one step.
    """
    _inside(report, lab, chain, there)
    starts, _, nwalkers, nleaves, ndim = chain.shape
    steps = np.diff(chain, axis=1)[there[:, 1:] & there[:, :-1]]
    step = np.sqrt(np.mean(steps**2, axis=0)) if len(steps) else np.zeros(ndim)
    if not np.any(step) and np.array_equal(there[:, 0], there[:, -1]):
        report._add(check, "FAILED", f"No walker moved in {starts} x {lab.steps} steps.\nWithout a difference in "
                                     "likelihood, a step inside the prior has to be accepted.")
        raise _Stop

    fewest, first, last, expected, spread = min(lab.nleaves_min, nleaves), [], [], [], []
    for w in range(nwalkers):
        draws = problem.draw(w, 1.0, 20000)
        table = np.sort(draws, axis=0)
        draws = draws[:20000 // nleaves * nleaves].reshape(-1, nleaves, ndim)
        number = np.linspace(fewest, nleaves + 1, len(draws), endpoint=False).astype(int)
        names, values = _features(draws, np.arange(nleaves) < number[:, None], table)
        expected.append(values.mean(axis=1))
        first.append(_features(chain[:, 0, w], there[:, 0, w], table)[1])
        last.append(_features(chain[:, -1, w], there[:, -1, w], table)[1])
        spread.append(table.std(axis=0))
    for each in (first, last, expected):
        each.append(np.mean(each, axis=0))  # all walkers together
    errors = np.array([_errors_off(*three) for three in zip(first, last, expected)])
    walker, which = np.unravel_index(np.argmax(np.abs(errors)), errors.shape)
    largest, spread = abs(errors[walker, which]), np.mean(spread, axis=0)
    if largest > ERRORS_ALLOWED:
        label, i = names[which]
        text = (f"{starts} times, {nwalkers} walkers started at draws of {what} and made {lab.steps} step(s). They "
                f"are not distributed like {what} any more: {label} has changed, by {largest:.0f} times its "
                "statistical error.")
        if i is not None:
            pick, who = (slice(None), "all walkers") if walker == nwalkers else (walker, f"walker {walker}")
            old, new = (chain[:, s, pick, :, i][there[:, s, pick]] for s in (0, -1))
            text += (f"\nParameter {i}, {who}: mean {old.mean():.6g} before and {new.mean():.6g} after, spread "
                     f"{old.std():.3g} before and {new.std():.3g} after.")
        hints = {
            "no data": "Is the step as likely as the step back? If not, the ratio of the two belongs into the "
                       "acceptance, and so does the ratio of the priors. What happens at the edge of the prior?"
                       + "\nDoes a source leave the selection of residual= during a step? Here no other operator "
                         "brings it back. See stay_open= and drift= of fit.add_operator." * lab.picks,
            "data": "Is the log-likelihood the one of view.log_like, with its factor 1/2? Is it the one of this "
                    "walker?" + "\nIs a source in the residual twice, because the operator puts back what the fit has "
                                "put back already?" * lab.handed,
        }
        report._add(check, "FAILED", f"{text}\n{hints[check]}")
        raise _Stop
    report._add(check, "ok", (
        f"{starts} x {nwalkers} walkers still follow {what} after {lab.steps} step(s); largest difference "
        f"{largest:.1f} errors\none step is {', '.join(map(_percent, step / spread))} of the width, for each parameter"))
    distance = (np.sqrt(np.mean((chain[:, -1] - chain[:, 0]) ** 2, axis=(0, 1, 2)) / 2) / spread)[step > 0]
    if check == "no data" and len(distance) and np.min(distance) < 0.1:
        report._add(check, "note", (
            f"in {lab.steps} steps a walker went only {_percent(np.min(distance))} of the width of the prior. What goes "
            "wrong over a\nlonger way stays unseen, for example at the edges. Check again with larger steps or a "
            "narrower prior"))
    return step

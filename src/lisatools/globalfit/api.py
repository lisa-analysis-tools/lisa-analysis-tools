"""The contract between the global fit and a plug-in: what each side may rely on.

A plug-in is a *branch* (a kind of source, or a part of the noise), a *move* (a sampler), or both.
It is plugged in inside the ``propose`` of a move. Anything may be called there: another sampler,
another package, a GPU. Three things are declared outside, because the fit needs them when the move
does not run: how to build a template from stored parameters, the prior, and the numbers that have
to survive a restart. This module writes that down:

* :data:`RULES`, the rules in words. :mod:`lisatools.testing` checks them one by one.
* the shapes of the arrays, below, and the types :class:`SignalGen`, :class:`Prior`, :class:`Model`,
  :class:`Containers`, :class:`State`, :class:`RuntimeMove`, :class:`EveryRankMove`,
  :class:`MoveEntry` and :class:`BranchDeclaration`. They are for reading and for a type checker.
  There is nothing to inherit from: any object with these parts will do.
* :data:`CONTRACT_VERSION`.

**Experimental**, like the rest of the global fit: it may change in any release.

**Walkers.** A walker is a complete version of the fit, with parameters of every source, a residual
and a noise model of its own. All branches have the same walkers, and walker ``w`` of one branch
belongs to walker ``w`` of every other. So every array has an axis for the walkers, also when there
is one. One walker is allowed. Under several MPI ranks a move is handed the walkers of its rank
alone, so their number is read from the state and never assumed.

========================================  ===================================================
Array                                     Shape
========================================  ===================================================
``state.branches[name].coords``           ``(ntemps, nwalkers, nleaves_max, ndim)``
``state.branches[name].inds``             ``(ntemps, nwalkers, nleaves_max)``, true where there
                                          is a source
``state.log_like``, ``state.log_prior``   ``(ntemps, nwalkers)``
``model.analysis_container_arr``          ``nwalkers`` containers: a residual and a noise model
                                          for each walker
``accepted``, returned by a move          ``(ntemps, nwalkers)``, numbers
========================================  ===================================================

Temperature 0 is the result, and the only one that is subtracted from the data. A branch with
temperatures of its own keeps them in its sub-state, where row 0 repeats the row of the state.

**What a move may read and write.**

=============================================  ======  ======================================
Part                                           Read    Write
=============================================  ======  ======================================
``coords`` and ``inds`` of its own branches    yes     yes
the sub-states of its own branches             yes     yes
``state.log_like``, ``state.log_prior``        yes     yes; a function move need not
residual and noise of its walkers              yes     so that they match the state again
``model.random``                               yes     by drawing from it
the other branches and their sub-states        yes     no
the prior, the data, the settings of the run   yes     no
=============================================  ======  ======================================

A move may have several branches of its own, and of any kind: signal and noise may change together
in one step. The names of the branches with sub-states are in ``fanout_branches`` of a move that
runs on every rank.

**Memory.** With many sources and walkers, the arrays of full size decide whether a run fits on its
GPU. So for each walker the fit keeps one residual and one noise model, and not the template of each
source. A plug-in does the same:

1. Build a template from the parameters when it is needed, and keep none for each source. An array
   of full size for each source and walker is fine for one or two sources on a small grid.
2. A source with a narrow band returns a signal on a narrow band.
3. What does not depend on the walker (the data, a table on the grid) is stored once.
4. Large objects are built in ``setup``, on the device of the containers, and not in ``propose``.

Example:
    The same declaration goes into the fit and into the checks::

        LINE: BranchDeclaration = dict(ndim=2, priors=PRIORS, signal_gen=line_template)

        lisatools.testing.check_branch("line", **LINE)
        fit.add_branch("line", **LINE)
"""

from __future__ import annotations

import typing

import numpy as np

from ..domains import DomainBase

__all__ = [
    "CONTRACT_VERSION",
    "RULES",
    "BranchDeclaration",
    "Containers",
    "EveryRankMove",
    "Model",
    "MoveEntry",
    "MoveFunction",
    "Prior",
    "Residual",
    "RuntimeMove",
    "SignalGen",
    "State",
    "Template",
]

#: Version of this contract, not of the package. The first number changes when a plug-in that kept
#: the rules may have to change, the second when something is added. While the first one is 0, the
#: contract is a proposal, and the second number changes for both.
CONTRACT_VERSION = "0.1"

#: The rules, by the names that the checks of :mod:`lisatools.testing` use.
RULES: typing.Dict[str, str] = {
    "template": "The template function takes the sampled parameters of one source, as numbers, and "
                "returns a signal of lisatools.domains on the grid of the data. The same parameters "
                "give the same template. Where there is none, it raises WaveformDomainError.",
    "prior": "The prior gives a finite density for its own draws, and the starting point is inside.",
    "stored": "The fit can rebuild the branch from its file: the residual from the parameters, and "
              "a sub-state from the arrays that it declares.",
    "residual": "After a step, the residual of every walker is the data minus the templates of the "
                "parameters in the state, and its noise is the one of the noise parameters there.",
    "numbers": "After a step, state.log_like is the log-likelihood of the residuals, and row 0 of a "
               "sub-state is the row of the state.",
    "own branches": "A move changes the branches that it names as its own, and no other.",
    "restart": "What a move needs for its next step is in the state, and its random numbers come from "
               "model.random. So a run that is loaded from its file goes on as if it had not stopped.",
    "walkers": "A walker is updated with its own residual and its own noise. So the order of the "
               "walkers makes no difference.",
    "ranks": "A move works on the walkers that it is handed, be it one. So four ranks with one walker "
             "each do what one process does with four.",
    "no data": "When the data say nothing, the move samples the prior.",
    "data": "With data, the move samples the posterior: it leaves a walker that is distributed like "
            "the posterior distributed like the posterior.",
}

#: The data minus what is subtracted at the moment. One for each walker, with noise in it, on the whole
#: band, changed in place. At run time it is a plain :class:`~lisatools.domains.DomainBase`.
Residual = typing.NewType("Residual", DomainBase)

#: The signal of some parameters. Free of noise, short-lived, never changed after it was made, and
#: often on a narrow band. At run time it is a plain :class:`~lisatools.domains.DomainBase`.
Template = typing.NewType("Template", DomainBase)

#: What the method ``propose`` or a function returns.
Proposed = typing.Tuple["State", np.ndarray]


# ----------------------------------------------------------------------
# What the plug-in provides
# ----------------------------------------------------------------------


@typing.runtime_checkable
class SignalGen(typing.Protocol):
    """The template function of a branch: ``signal_gen(*parameters)``."""

    def __call__(self, *parameters: float) -> DomainBase:
        """The template of one source, from its sampled parameters.

        Returns a :class:`~lisatools.domains.TDSignal`, ``FDSignal``, ``STFTSignal`` or
        ``WDMSignal`` with the channels, the sampling and the start time of the data. The fit
        transforms it to the domain of the data.

        Raises:
            WaveformDomainError: There is no template for these parameters. The point is then
                refused, as one outside the prior. Every other error stops the run.
        """


@typing.runtime_checkable
class Prior(typing.Protocol):
    """The prior of the parameters of one source; eryn's ``ProbDistContainer`` is one."""

    def rvs(self, size: typing.Any = 1) -> np.ndarray:
        """Draws, shape ``(size, ndim)``."""

    def logpdf(self, x: np.ndarray) -> np.ndarray:
        """Log-density of ``x`` ``(n, ndim)``, shape ``(n,)``; ``-inf`` outside."""


class BranchDeclaration(typing.TypedDict, total=False):
    """What ``fit.add_branch(name, **declaration)`` needs to know of a branch.

    ``ndim`` and ``priors`` are required. :meth:`add_branch
    <lisatools.globalfit.stock.base.StockGlobalFit.add_branch>` describes all of them.
    """

    ndim: typing.Required[int]
    #: :class:`Prior`, or one distribution for each parameter
    priors: typing.Required[typing.Any]
    #: how to build a template from stored parameters; without it the branch has no templates
    signal_gen: SignalGen
    #: starting points, one row for each source
    injection: typing.Any
    nleaves_max: int
    nleaves_min: int
    moves: typing.Sequence[typing.Any]
    #: class of the numbers that survive a restart (:class:`~lisatools.globalfit.state.ModuleSubState`),
    #: and the class that stores them (:class:`~lisatools.globalfit.hdfbackend.ModuleSubBackend`)
    sub_state: typing.Any
    sub_backend: typing.Any
    periodic: typing.Any
    transform: typing.Any
    ntemps: int


class MoveFunction(typing.Protocol):
    """The simplest move: ``fn(model, state)``.

    It returns ``(state, accepted)``, or the state alone, or ``None`` for the state that it was given.
    The log-likelihood and the log-prior in the state are brought up to date after it. It runs in
    one process; under several MPI ranks it would see the walkers of the first rank alone.
    """

    def __call__(
        self, model: "Model", state: "State"
    ) -> typing.Union["State", typing.Tuple["State", typing.Optional[np.ndarray]], None]: ...


@typing.runtime_checkable
class RuntimeMove(typing.Protocol):
    """The object that samples. Derive from ``GlobalFitMove`` and eryn's ``Move`` to get the rest."""

    def propose(self, model: "Model", state: "State") -> Proposed:
        """One step: the new state, and how often each walker accepted.

        When it starts, the residuals match the state, and when it returns, they match the state
        that it returns. That may be the state that it got, changed in place, or a copy
        (``GFState(state, copy=True)``).
        """


@typing.runtime_checkable
class EveryRankMove(typing.Protocol):
    """What a move with ``WalkerFanoutMixin`` provides in place of ``propose``."""

    #: the branches whose sub-states the move reads or writes
    fanout_branches: typing.Optional[typing.Sequence[str]]

    def propose_local(self, model: "Model", state: "State") -> Proposed:
        """:meth:`RuntimeMove.propose` for the walkers of this rank."""

    def fanout_temperature_controls(self) -> typing.Sequence[typing.Any]:
        """The temperature ladders that the move adapts; an empty list without any."""


@typing.runtime_checkable
class MoveEntry(typing.Protocol):
    """The entry of a full move in the recipe: a :class:`~lisatools.globalfit.Move`.

    It is made with the fit, on every rank, and is small: it has to survive ``copy.deepcopy``.
    """

    name: str
    branch: typing.Optional[str]

    def setup(self, ctx: typing.Any) -> typing.Optional[RuntimeMove]:
        """Build the runtime move, once, when the run is prepared; ``None`` means the entry itself.

        ``ctx`` is a :class:`~lisatools.globalfit.MoveBuildContext`. Heavy work belongs here.
        """


# ----------------------------------------------------------------------
# What the fit provides
# ----------------------------------------------------------------------


class Containers(typing.Protocol):
    """One container for each walker: the part of ``AnalysisContainerArray`` that is for plug-ins.

    ``containers[w].data`` is the :data:`Residual` of walker ``w`` and ``containers[w].sens_mat`` its
    noise. For a branch with a template function, :func:`~lisatools.globalfit.branch_view` is easier
    and keeps the residual right.
    """

    def __len__(self) -> int: ...

    def __getitem__(self, w: typing.Any) -> typing.Any: ...

    def likelihood(self, *, complex: bool) -> np.ndarray:
        """Log-likelihood of every residual, shape ``(nwalkers,)``; on a GPU an array there."""

    def add_signal_to_residual(
        self, templates: typing.Sequence[Template], data_index: typing.Any = None
    ) -> None:
        """Add templates to the model, so subtract them from the residuals of walkers ``data_index``."""

    def remove_signal_from_residual(
        self, templates: typing.Sequence[Template], data_index: typing.Any = None
    ) -> None:
        """Take templates out of the model: put them back into the residuals."""


@typing.runtime_checkable
class Model(typing.Protocol):
    """What a move receives beside the state, and what ``fit.sample()`` yields."""

    @property
    def analysis_container_arr(self) -> Containers:
        """Residual and noise of the walkers of this process."""

    @property
    def random(self) -> np.random.RandomState:
        """The random numbers of this rank."""


@typing.runtime_checkable
class State(typing.Protocol):
    """The part of a :class:`~lisatools.globalfit.state.GFState` that is for plug-ins."""

    log_like: np.ndarray
    log_prior: np.ndarray
    #: the sub-state of each branch, or ``None``
    sub_states: typing.Dict[str, typing.Any]

    @property
    def branches(self) -> typing.Mapping[str, typing.Any]:
        """``{name: branch}``, with the arrays ``coords`` and ``inds``."""

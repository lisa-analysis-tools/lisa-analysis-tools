"""Plain-function global-fit operator: ``fn(model, state)`` wrapped as an Operator.

The simplest way to put your own operator inside a global fit: write a
function with the signature of an eryn move. It gets the state and the residuals, the data minus the
templates of all sources. To work on one source, put this one back, with its newest parameters, and subtract
it again with the new ones: :func:`~lisatools.globalfit.branchview.branch_view` does it. The framework owns the
rest of the bookkeeping: acceptance normalization, and a ``state.log_like`` and ``state.log_prior`` that match the
residual, so that what is stored is correct. For a step that changes several sources together,
``residual=`` has them all put back before the call.

Entry point: :class:`FunctionOperator`. It is created for you whenever a plain
callable is passed to :meth:`Recipe.add_operator <lisatools.globalfit.recipe.Recipe.add_operator>`
or :meth:`StockGlobalFit.add_operator <lisatools.globalfit.stock.base.StockGlobalFit.add_operator>`
(see ``docs/stock-stages-and-moves.md``). The 9mo / 12mo production driver adds
no function operators; this is user-facing API.

``FunctionMove``, the name before 2.0.0b1, is the same class and still works.
"""

import copy
import logging
from types import SimpleNamespace

import numpy as np
from eryn.moves import Move as ErynMove

from ...utils.device import device_context
from ...utils.utility import asnumpy
from ..branchview import OwnResidual, check_residual_option
from ..state import GBState
from .globalfitmove import GlobalFitOperator, Operator, OperatorBuildContext
from .walkerfanout import WalkerFanoutMixin

__all__ = ["FunctionMove", "FunctionOperator"]

logger = logging.getLogger(__name__)


def check_on(on):
    """Check the argument ``on`` of ``fit.add_operator``, and return it."""
    if on not in ("every_rank", "head"):
        raise ValueError(f'on={on!r} is not known. It is "every_rank" (the default) or "head".')
    return on


def _several(ctx) -> bool:
    """Whether several ranks share the walkers of this run."""
    layout = getattr(ctx, "layout", None)
    return layout is not None and not layout.is_single()


def _cold(state, name):
    """The sources of a branch in the cold chain: ``(inds, parameters of those in use)``."""
    branch = state.branches[name]
    return branch.inds, branch.coords[branch.inds]


def _differ(containers, residuals) -> bool:
    """Whether the residuals are others than ``residuals``, by more than rounding errors."""
    xp, gpus = containers.xp, containers.gpus
    for i, (now, before) in enumerate(zip(containers.linear_data_arr, residuals)):
        with device_context(xp, None if gpus is None else int(gpus[i])):
            if now.size and not bool(xp.abs(now - before).max() <= 1e-9 * xp.abs(before).max()):
                return True
    return False


class FunctionOperator(WalkerFanoutMixin, Operator, GlobalFitOperator, ErynMove):
    """Wraps ``fn(model, state) -> (new_state, accepted)`` as a global-fit operator.

    One class, two lives: it is the declarative recipe entry (cheap,
    picklable) AND the runtime operator (its :meth:`setup` captures the live
    run objects onto itself and returns ``None``, so the stage wraps the
    object itself in its :class:`~lisatools.globalfit.moves.globalfitmove.GFCombineMove`).

    The user contract for ``fn``::

        def my_operator(model, state):
            view = branch_view(model, state, "line")
            for w in view.walkers:
                for i, old in enumerate(view.coords(w)):          # one source at a time
                    with view.conditional_residual(w, source=i):  # only this one is put back
                        ...
                        view.commit(w, new, source=i)
            return state, None                                    # or (new_state, accepted)

    ``fn`` may return ``(state, accepted)``, a bare state, or ``None`` (keep
    the input state); a missing/None ``accepted`` becomes zeros.

    **What the residual is** (``residual``). ``model.analysis_container_arr`` has the residual of every walker.
    What is stored and shared between the operators is the data minus *all* templates, and that is what ``fn``
    gets by default, ``"full"``. The parameters are the record of a source: another operator may have changed them, so a
    template has to be computed from those in the state. Templates of black holes and EMRIs are
    expensive. For one source of ``N`` you need two: to put this one back, and to subtract the new one. The
    other ``N-1`` are not touched. So for sources that you change one after the other, ``"full"`` is right.

    The other values are for a step that changes several sources *together*. lisatools puts them all back before the
    call, for the whole call, so every likelihood in ``fn`` has to contain the templates of all of them:

    - ``"own"``: all sources of ``branch``;
    - ``["line", "mbh"]``: all sources of these branches;
    - ``choose``, a function of the state: the sources that it picks. It returns an
      array like ``state.branches[branch].inds``, ``True`` for a source that you want to
      have, or ``{branch: array}`` for several branches.

    Then you change parameters, and nothing else. lisatools builds the templates
    from the parameters in the state and adds them to the residual. While your function runs, the
    residual is yours to change. When it returns, lisatools computes it again from the parameters,
    also for sources that were born or have died (``inds``). When your function raises, residual and
    parameters are as before. ``model.own_sources`` is ``{branch: boolean array (walkers,
    sources)}``, the sources that were put back (empty with ``"full"``). A change of any other source is an error.

    **All of this is the same for a class of your own with** ``propose(self, model, state)``. Everything that
    is said here about the function is true for ``propose``: ``fit.add_operator(MyOperator(...), branch="line",
    residual=...)``. The class may also set the values itself, as attributes ``residual``, ``drift`` and ``stay_open``,
    or pick its sources in a method ``residual(self, state)``. In an operator that runs on every rank it is true for
    ``propose_local``. An operator that inherits from a ready-made one of lisatools or eryn does its
    own bookkeeping, and cannot be given ``residual=``.

    The answer of ``choose`` at the start is a list of sources, and lisatools goes by this list. It does not
    need to know why they were picked. While your function runs, a source may change so that ``choose`` would not pick it
    any more, or be born like that. That is fine: everything that was handed over and is still alive, and everything
    that was born, is subtracted again, whatever its parameters are then. But your function will not get this source at the
    next call, so it alone cannot bring it back, and that shifts the posterior. There are four remedies:

    - keep an operator in the stage that changes all sources, and does as much work as this one. Then the
      shift is negligible;
    - reject every inner step after which ``choose`` would pick other sources. Then there is none;
    - ``stay_open=True``: a source that your function has had once is handed over again at every call, until it
      dies. There is no shift either. It is for an operator that always wants the same kind of
      sources. One that goes through different ones from call to call would collect them all. The store keeps
      which ones they are, so a restart changes nothing;
    - ``drift="undo"``: when ``choose`` picks other sources after the step, the step of this walker is undone. No
      shift.

    ``choose`` must not draw random numbers. :class:`~lisatools.globalfit.subbands.SubBand` is a ready-made one for a
    range of one parameter.

    Under ``"full"`` what your function leaves in the residual stays there, and it has to match the
    parameters. ``branch_view`` takes care of it, or you add and subtract the templates yourself. **Such a function goes
    wrong in the other modes:** if it puts a source back that lisatools has put back already, the source is in the residual
    twice, and what it accepts is wrong, although the residual is right afterwards. A warning in the log says so when the
    first change of a residual is a template that is added (``add_signal_to_data``,
    ``remove_signal_from_residual``, ``signal_operation``). What is written into the array directly is not seen.

    After each call ``state.log_like`` is computed from the residual
    (``acs.likelihood()``, the run convention) unless ``sync_log_like=False``, and
    ``state.log_prior`` from the
    priors when every branch of the fit was added with plain branch info; in
    the other fits that number belongs to the noise operator, which stores the
    prior of the noise there. Your function reads and writes the cold chain. The cold
    row of a branch's sub-state (black holes, EMRIs) follows. Only under ``"full"`` a function
    that edits a tempered branch without ``branch_view`` must keep the sub-state's row 0 equal to the
    main state's cold row itself, or the next stage-entry check
    (``GF_SUBSTATE_CHECK``) raises.

    Memory, except with ``"full"``: during the call a copy of every walker's residual, and between the calls
    one template per walker and branch (``keep_templates``). Each is channels x
    pixels x 8 bytes in the wavelet domain. ``GF_RESIDUAL_CHECK=1`` compares the residual with
    the parameters after every call, which is slow.

    Picklability: the pre-build fit stays picklable when ``fn`` is a named
    module-level callable (same config rule as everywhere else); the
    setup-attached runtime objects (``acs``, ``fanout``) are dropped on pickle.

    Args:
        fn (callable): The proposal function ``fn(model, state)``.
        name (str, optional): Recipe name; defaults to ``fn.__name__`` (then
            ``"function_move"``).
        branch (str, optional): Branch this operator samples. An info-appended
            branch (``fit.add_branch``) must be targeted by at least one operator.
        debug (bool or dict, optional): Debug override (see
            :class:`~lisatools.globalfit.moves.globalfitmove.Operator`).
        sync_log_like: Re-sync ``state.log_like`` from the residual after
            each call. Default ``True``.
        residual (str, list or callable): Which sources are put back into the residual for the whole call,
            see above. Default ``"full"``: none.
        drift (str): For a function that picks sources, see above: ``"keep"`` (default) or ``"undo"``.
        stay_open (bool): For a function that picks sources, see above. Default: the attribute ``stay_open``
            of that function, if it has one, else ``False``.
        keep_templates (bool): Keep the last template of each walker and branch between
            the calls, and use it again when the parameters are bitwise the same. Saves one
            template per walker and call. Default ``True``.
        on (str): ``"every_rank"`` (default), or ``"head"`` for a function that only looks at the fit. Then it runs
            once, on the first rank. It sees the parameters of all walkers and the residuals of the walkers of this rank,
            and must not change either. Without several ranks this makes no difference.
        **move_kwargs: Forwarded to :class:`eryn.moves.Move` (e.g.
            ``periodic``, ``temperature_control``).

    Raises:
        TypeError: ``fn`` is not callable.
        ValueError: ``residual`` is none of the four values.

    Attributes:
        fn (callable): The wrapped function.
        sync_log_like (bool): See ``sync_log_like``.
        residual, drift, stay_open, keep_templates: See there.
        own_sources (dict): ``{branch: boolean array (walkers, sources)}``: the sources that the function had at
            the end of its last call.
        acs: The run's :class:`~lisatools.analysiscontainer.AnalysisContainerArray`,
            set by :meth:`setup` (``None`` before).
        fanout: The run's walker fan-out (``None`` in one process, and with ``on="head"``).
        priors (dict): ``{branch: prior}`` when ``state.log_prior`` is computed here,
            else ``None``. Set by :meth:`setup`.

    Note:
        The ACS is per-walker and shared across temperatures, so the log-like
        sync broadcasts one likelihood per walker over all temperature rungs
        (exactly what the stock run does at startup). Function operators therefore
        see/adjust the cold-chain residual set.

        Under several compute ranks ``fn`` is called on every rank. ``model`` and ``state`` are about the walkers of this
        rank and no others, and the head merges what comes back
        (:class:`~lisatools.globalfit.moves.walkerfanout.WalkerFanoutMixin`). Every rank has to add the same function
        under the same name before ``fit.run()``: nothing sends it. ``model.random`` is another stream on every rank.
        All parameters travel, and the sub-states with the temperatures, except those of galactic binaries: these
        only for an operator whose ``branch`` they are. Ranks that share a walker are refused.

    Example:
        >>> from lisatools.globalfit import FunctionOperator, Recipe
        >>> def nudge(model, state):
        ...     return state, None
        >>> recipe = Recipe()
        >>> recipe.add_operator(nudge, branch="line")
        FunctionOperator('nudge', branch='line')
        >>> recipe.operator_names()
        ['nudge']

        On a stock fit the same call goes through ``fit.add_operator``, which
        also starts a live add on the next iteration:

        .. code-block:: python

            from eryn.priors import UniformDistribution
            from lisatools.globalfit.stock import erebor

            fit = erebor.blank(nwalkers=4, ntemps=1)
            fit.add_branch("line", ndim=2,
                           priors={0: UniformDistribution(0.0, 1.0), 1: UniformDistribution(0.0, 1.0)},
                           operators=[nudge])
            fit.add_operator(nudge, name="both", residual=["line", "other"])   # a joint step
            fit.add_operator(FunctionOperator(nudge, name="nudge_again", sync_log_like=False),
                         branch="line")
            fit.run()
    """

    def __init__(
        self,
        fn,
        *,
        name=None,
        branch=None,
        debug=None,
        sync_log_like: bool = True,
        residual="full",
        drift: str = "keep",
        stay_open: bool = None,
        keep_templates: bool = True,
        on: str = "every_rank",
        **move_kwargs,
    ):
        if not callable(fn):
            raise TypeError(f"FunctionOperator expects a callable, got {type(fn).__name__}.")
        resolved = name or getattr(fn, "__name__", None) or "function_move"
        Operator.__init__(self, resolved, branch=branch, debug=debug)
        GlobalFitOperator.__init__(self, name=resolved)
        ErynMove.__init__(self, **move_kwargs)
        self.fn = fn
        self.sync_log_like = sync_log_like
        self.residual, self.drift = check_residual_option(residual, drift), drift
        self.stay_open, self.keep_templates = stay_open, keep_templates
        self.own_sources = {}
        self.on = check_on(on)
        self.every_rank = False  # it is around propose_local of an operator that runs on every rank
        self.gf_head_only = False  # whether there are several ranks, and it runs on the first one only
        self._left_behind = []  # the branches whose temperatures do not travel to the ranks
        self.acs = None
        self.priors = None

    def setup(self, ctx: OperatorBuildContext):
        """Capture the live run objects onto ``self``; ``self`` is the runtime operator.

        Stores ``ctx.acs``, ``ctx.ntemps``, ``ctx.nwalkers`` and ``ctx.fanout``
        and, when the sampler shape is known, zeroes ``accepted`` at
        ``(ntemps, nwalkers)``. Checks that lisatools can serve ``residual``, and logs what
        the function will get.

        Args:
            ctx: The recipe build context.

        Returns:
            None: always (the base :meth:`Operator.materialize` then uses ``self``).

        Raises:
            ValueError: lisatools cannot build the templates of the sources that ``residual``
                asks for.
            RuntimeError: Several compute ranks share a walker; or there are several, and an operator that runs on the
                first one only asks for sources.
        """
        self.acs = ctx.acs
        self.ntemps = ctx.ntemps
        self.nwalkers = ctx.nwalkers
        self._choose_the_ranks(ctx)
        if ctx.ntemps is not None and ctx.nwalkers is not None:
            self.accepted = np.zeros((ctx.ntemps, ctx.nwalkers))
        curr = getattr(ctx, "curr", None)
        simple = set(getattr(curr, "_info_branches", None) or ())
        if simple and simple >= set(curr.engine_info.branch_names):
            self.priors = ctx.priors
        self._check_residual_option(ctx)
        return None  # self IS the runtime operator

    def _check_residual_option(self, ctx):
        """Say what the operator gets, or why it cannot get it."""
        own = self.residual
        if isinstance(own, str) and own == "full":
            logger.info("Operator %r gets the data minus everything.", self.name)
            return
        containers, state = ctx.acs, getattr(ctx, "state", None)
        if self.gf_head_only:
            raise RuntimeError(
                f'Operator {self.name!r} runs on the first rank only (on="head"), which does not hold the residuals of '
                "all walkers. So residual= does not work here. Leave on= out, and it runs on every rank.")
        if _several(ctx):
            # the walkers of this rank, and the kinds of the sub-states
            state, whole = copy.copy(ctx.state_local), state
            state.sub_states = getattr(whole, "sub_states", None)
        sources = OwnResidual(SimpleNamespace(analysis_container_arr=containers), state, own,
                              branch=self.branch, name=self.name)
        if containers is not None and state is not None:
            sources.check()
        text = (f"that {getattr(own, '__name__', own)} picks" if callable(own) else
                f"of {', '.join(own if isinstance(own, list) else [self.branch])}")
        logger.info("Operator %r gets the residual with the sources %s put back.", self.name, text)

    # -- several ranks ------------------------------------------------------------

    def _choose_the_ranks(self, ctx):
        """Bind the fan-out of the run, so that ``fn`` runs on every rank for the walkers of this rank."""
        self.fanout, self.fanout_branches, self._left_behind = None, [], []
        self.gf_head_only = False
        if not _several(ctx) or self.every_rank:  # every_rank: the operator around which it is does it
            return
        if self.on == "head":
            self.gf_head_only = True
            return
        if ctx.layout.replica_mode:
            raise RuntimeError(
                f"Operator {self.name!r} cannot run when several ranks share a walker (ranks_per_block, "
                "GF_GPU_ROUTING): the residuals of the others would not follow. Use one rank for each group of "
                'walkers, or on="head" if it only looks at the fit.')
        named = {self.branch, *(self.residual if isinstance(self.residual, list) else ())}
        for name, sub_state in (getattr(ctx.state, "sub_states", None) or {}).items():
            if getattr(sub_state, "tempered_initialized", False):
                # those of the galactic binaries are large
                stays = isinstance(sub_state, GBState) and name not in named
                (self._left_behind if stays else self.fanout_branches).append(name)
        self.install_walker_fanout(ctx.curr)

    def fanout_temperature_controls(self):
        """None: a function has no ladder that the fit adapts."""
        return []

    def fanout_reply_extra(self, part):
        """:attr:`own_sources` of this rank."""
        return self.own_sources

    def fanout_merge_extra(self, replies, new_state):
        """:attr:`own_sources` of all walkers."""
        self.own_sources = {}
        for rank, sources in replies.items():
            for name, mask in sources.items():
                everybody = self.own_sources.setdefault(
                    name, np.zeros(new_state.branches[name].inds.shape[1:], dtype=bool))
                everybody[slice(*self.fanout.layout.block_of(rank))] = mask

    def _look(self, model, state):
        """Call ``fn`` on the first of several ranks. It must not change anything: the others would not know."""
        containers = getattr(model, "analysis_container_arr", None)
        residuals = None if containers is None else containers.snapshot_linear_data_arr()
        before = copy.deepcopy({name: _cold(state, name) for name in state.branches})
        out = self.fn(model, state)
        new_state = out[0] if isinstance(out, tuple) and out else out
        new_state = state if new_state is None or isinstance(new_state, tuple) else new_state
        changed = [name for name, old in before.items()
                   if not all(np.array_equal(a, b) for a, b in zip(old, _cold(new_state, name)))]
        what = [f"the parameters of {', '.join(map(repr, changed))}"] if changed else []
        if residuals is not None:
            if _differ(containers, residuals):
                what.append("a residual")
            containers.restore_linear_data_arr(residuals)  # log_like of a view leaves rounding errors
        if what:
            raise ValueError(
                f"Operator {self.name!r} was added with on=\"head\" and changed {' and '.join(what)}. It runs on the "
                "first rank only, and the other ranks would not know. Leave on= out, and it runs on every rank, for "
                "the walkers of that rank.")
        return state, np.zeros(np.shape(state.log_like))

    # -- restart ------------------------------------------------------------------

    def _remembers(self):
        """The object with ``for_restart`` behind ``fn``: a callable of yours, or your class around which this is."""
        behind = getattr(self.fn, "__self__", self.fn)
        return None if behind is self or not hasattr(behind, "for_restart") else behind

    def for_restart(self):
        """What the object behind ``fn`` remembers, see :meth:`GlobalFitOperator.for_restart`."""
        behind = self._remembers()
        return ({}, {}) if behind is None else behind.for_restart()

    def after_restart(self, shared, own):
        """See :meth:`for_restart`."""
        behind = self._remembers()
        if behind is not None:
            behind.after_restart(shared, own)

    # -- one call -----------------------------------------------------------------

    def propose_local(self, model, state):
        """Call ``fn`` and normalize its output to eryn's ``(state, accepted)``.

        The ``propose(model, state)`` contract: one call per iteration of the
        owning stage (from its ``GFCombineMove``), on every rank for the walkers of this
        rank. ``fn`` runs inside
        :meth:`own_residual`, which gives it the residual and makes the one that
        matches the returned parameters. ``fn``'s return is
        normalized (see the class docstring), then, with ``sync_log_like``,
        ``new_state.log_like[:]`` is overwritten with the per-walker
        likelihood of the current residual, broadcast over every rung. With
        ``priors`` known, ``new_state.log_prior`` is computed too.

        Args:
            model (eryn.model.Model): The eryn model; ``model.analysis_container_arr``
                is the residual (falls back to the ACS captured in :meth:`setup`).
            state (GFState): The current global-fit state.

        Returns:
            tuple: ``(new_state, accepted)``; ``accepted`` is ``np.ndarray``
            (zeros shaped like ``state.log_like`` when ``fn`` gave none).

        Raises:
            RuntimeError: ``sync_log_like`` is on and no
                ``AnalysisContainerArray`` is available.
        """
        if self.gf_head_only:
            return self._look(model, state)
        behind = copy.deepcopy({name: _cold(state, name) for name in self._left_behind})
        with self.own_residual(model, state, self.residual, drift=self.drift, stay_open=self.stay_open,
                               keep_templates=self.keep_templates) as own:
            out = self.fn(own.model, state)
            if isinstance(out, tuple):
                new_state = out[0] if len(out) > 0 else None
                accepted = out[1] if len(out) > 1 else None
            else:
                new_state, accepted = out, None
            own.state = state if new_state is None else new_state
            own.accepted = np.zeros_like(np.asarray(state.log_like)) if accepted is None else accepted
        new_state, accepted, self.own_sources = own.state, own.accepted, own.sources
        for name, old in behind.items():
            if not all(np.array_equal(a, b) for a, b in zip(old, _cold(new_state, name))):
                raise ValueError(
                    f"Operator {self.name!r} changed the parameters of {name!r} on a rank where the temperatures of this "
                    f"branch are not. Say that it works on this branch: fit.add_operator(..., branch={name!r}).")
        if self.sync_log_like:
            acs = getattr(model, "analysis_container_arr", None)
            if acs is None:
                acs = self.acs
            if acs is None:
                raise RuntimeError(
                    f"FunctionOperator {self.name!r}: no AnalysisContainerArray available "
                    "to sync log_like from (run setup(ctx) first, or pass "
                    "sync_log_like=False)."
                )
            new_state.log_like[:] = asnumpy(acs.likelihood(complex=False))[None, :]
        if self.priors is not None:
            new_state.log_prior = self._log_prior(new_state)
        return new_state, np.asarray(accepted)

    def _log_prior(self, state) -> np.ndarray:
        """Log-prior of every walker, summed over the sources of all branches."""
        out = np.zeros(np.shape(state.log_like))
        for name, branch in state.branches.items():
            temp, walker, source = np.nonzero(branch.inds)
            if len(source):
                values = self.priors[name].logpdf(branch.coords[temp, walker, source])
                np.add.at(out, (temp, walker), asnumpy(values))
        return out

    def __getstate__(self):
        state = super().__getstate__()
        state["acs"] = None
        state["fanout"] = None
        state["own_sources"] = {}
        state["priors"] = None
        return state


#: The name of :class:`FunctionOperator` before 2.0.0b1.
FunctionMove = FunctionOperator

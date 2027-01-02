"""Plain-function global-fit operator: ``fn(model, state)`` wrapped as an Operator.

The simplest way to put your own proposal inside a global fit: write a
function with the signature of an eryn move that changes the parameters of your
sources in ``state``. lisatools hands it the residual in which these sources
are still present, and computes the residual again from the parameters that the
function returns (:class:`~lisatools.globalfit.branchview.OwnResidual`). It also
owns the rest of the bookkeeping: acceptance normalization, and a
``state.log_like`` and ``state.log_prior`` that match, so that what is stored is
correct. With ``residual="full"`` the function gets the data minus everything, and
does the bookkeeping of the residual itself.

Entry point: :class:`FunctionOperator`. It is created for you whenever a plain
callable is passed to :meth:`Recipe.add_operator <lisatools.globalfit.recipe.Recipe.add_operator>`
or :meth:`StockGlobalFit.add_operator <lisatools.globalfit.stock.base.StockGlobalFit.add_operator>`
(see ``docs/stock-stages-and-moves.md``). The 9mo / 12mo production driver adds
no function operators; this is user-facing API.

``FunctionMove``, the name before 2.0.0b1, is the same class and still works.
"""

import logging
from types import SimpleNamespace

import numpy as np
from eryn.moves import Move as ErynMove

from ...utils.utility import asnumpy
from ..branchview import OwnResidual, check_residual_option
from .globalfitmove import GlobalFitOperator, Operator, OperatorBuildContext

__all__ = ["FunctionMove", "FunctionOperator"]

logger = logging.getLogger(__name__)


class FunctionOperator(Operator, GlobalFitOperator, ErynMove):
    """Wraps ``fn(model, state) -> (new_state, accepted)`` as a global-fit operator.

    One class, two lives: it is the declarative recipe entry (cheap,
    picklable) AND the runtime operator (its :meth:`setup` captures the live
    run objects onto itself and returns ``None``, so the stage wraps the
    object itself in its :class:`~lisatools.globalfit.moves.globalfitmove.GFCombineMove`).

    The user contract for ``fn``::

        def my_operator(model, state):
            x = state.branches["line"].coords[0]     # [walker, source, parameter]
            for w, container in enumerate(model.analysis_container_arr):
                ...                                  # the residual of walker w still has your source
                x[w, 0] = new                        # change the parameters, and nothing else
            return state, None                       # or (new_state, accepted)

    ``fn`` may return ``(state, accepted)``, a bare state, or ``None`` (keep
    the input state); a missing/None ``accepted`` becomes zeros.

    **What the residual is** (``residual``). ``fn`` is called with the residual of every
    walker in ``model.analysis_container_arr``: the data minus the templates of

    - ``"own"`` (default): all sources except those of ``branch``. Without a ``branch`` nothing
      is its own, and the residual is the full one;
    - ``["line", "mbh"]``: all sources except those of these branches, for a joint step;
    - ``choose``, a function of the state: all sources except those that it picks. It returns an
      array like ``state.branches[branch].inds``, ``True`` for a source that you want to
      have, or ``{branch: array}`` for several branches;
    - ``"full"``: all sources.

    Except for ``"full"``, lisatools does the bookkeeping. It builds the templates of your sources
    from the parameters in the state and adds them to the residual. While your function runs, the
    residual is yours to change. When it returns, lisatools computes it again from the parameters,
    also for sources that were born or have died (``inds``). When your function raises, residual and
    parameters are as before. ``model.own_sources`` is ``{branch: boolean array (walkers,
    sources)}``, the sources that are in the residual.
    A change of any other source is an error.

    A source may leave the selection of ``choose`` while your function runs, or be born outside of
    it. That is fine (``drift="keep"``): everything that was handed over and everything that was born
    is subtracted again, wherever it is then. But your function will not get this source at the
    next call, so it alone cannot bring it back. Keep at least one operator in the stage that
    changes all sources, and does more than this one: then the posterior is right to a very good
    approximation. It is exact if your function rejects every inner step that leaves the selection, or with
    ``drift="undo"``: when ``choose`` picks other sources after the step, the step of
    this walker is undone. ``choose`` must not draw random numbers.

    Under ``"full"`` what your function leaves in the residual stays there, and it has to match the
    parameters. Use it for something that no parameters describe, such as a glitch that you
    subtract by hand, for a branch that lisatools has no template for (galactic binaries,
    noise), and for a function that adds and subtracts its templates itself. **Such a function goes wrong in
    the other modes:** if it puts its own source back by hand, the source is in the residual twice, and what
    it accepts is wrong, although the residual is right afterwards. A warning in the log says so when the
    first change of a residual is a template that is added (``add_signal_to_data``,
    ``remove_signal_from_residual``, ``signal_operation``). What is written into the array directly is not seen.

    After each call ``state.log_like`` is computed from the residual
    (``acs.likelihood()``, the run convention) unless ``sync_log_like=False``, and
    ``state.log_prior`` from the
    priors when every branch of the fit was added with plain branch info; in
    the other fits that number belongs to the noise operator, which stores the
    prior of the noise there. Your function reads and writes the cold chain. The cold
    row of a branch's sub-state (black holes, EMRIs) follows. Only under ``"full"`` a function
    that edits a tempered branch must keep the sub-state's row 0 equal to the
    main state's cold row itself (``branch_view`` does), or the next stage-entry check
    (``GF_SUBSTATE_CHECK``) raises.

    Memory: during the call a copy of every walker's residual, and between the calls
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
        residual (str, list or callable): Which sources are still in the residual,
            see above. Default ``"own"``.
        drift (str): For a function that picks sources, see above: ``"keep"`` (default) or ``"undo"``.
        keep_templates (bool): Keep the last template of each walker and branch between
            the calls, and use it again when the parameters are bitwise the same. Saves one
            template per walker and call. Default ``True``.
        **move_kwargs: Forwarded to :class:`eryn.moves.Move` (e.g.
            ``periodic``, ``temperature_control``).

    Raises:
        TypeError: ``fn`` is not callable.
        ValueError: ``residual`` is none of the four values.

    Attributes:
        fn (callable): The wrapped function.
        sync_log_like (bool): See ``sync_log_like``.
        residual, drift, keep_templates: See there.
        acs: The run's :class:`~lisatools.analysiscontainer.AnalysisContainerArray`,
            set by :meth:`setup` (``None`` before).
        fanout: The run's walker fan-out (``ctx.fanout``; ``None`` single-process).
        priors (dict): ``{branch: prior}`` when ``state.log_prior`` is computed here,
            else ``None``. Set by :meth:`setup`.

    Note:
        The ACS is per-walker and shared across temperatures, so the log-like
        sync broadcasts one likelihood per walker over all temperature rungs
        (exactly what the stock run does at startup). Function operators therefore
        see/adjust the cold-chain residual set.

        Under several compute ranks a function operator runs on the HEAD only
        (``run.py`` lists it in its head-only warning), where the residuals of the other
        walkers are not. So only ``"full"`` works there, and the others raise when the run is
        prepared: ``fn`` sees the head's
        walker-block ACA, and the log-like re-sync gathers every rank's
        block through ``fanout.gather_likelihood``.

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
        residual="own",
        drift: str = "keep",
        keep_templates: bool = True,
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
        self.keep_templates = keep_templates
        self._without_template = False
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
            RuntimeError: There are several compute ranks, and ``residual`` is not ``"full"``.
        """
        self.acs = ctx.acs
        self.ntemps = ctx.ntemps
        self.nwalkers = ctx.nwalkers
        # multi-rank: the head's ACA holds only its walker block, so the
        # log_like re-sync must gather every rank's block (None single-process)
        self.fanout = getattr(ctx, "fanout", None)
        if ctx.ntemps is not None and ctx.nwalkers is not None:
            self.accepted = np.zeros((ctx.ntemps, ctx.nwalkers))
        curr = getattr(ctx, "curr", None)
        simple = set(getattr(curr, "_info_branches", None) or ())
        if simple and simple >= set(curr.engine_info.branch_names):
            self.priors = ctx.priors
        self._check_residual_option(ctx, simple)
        return None  # self IS the runtime operator

    def _asks_for(self):
        """``residual``, or ``"full"`` for a function without sources that lisatools knows."""
        nothing = self.residual == "own" and (self.branch is None or self._without_template)
        return "full" if nothing else self.residual

    def _check_residual_option(self, ctx, simple):
        """Say what the function gets, or why it cannot get it. ``simple``: branches with plain info."""
        branch, containers, state = self.branch, ctx.acs, getattr(ctx, "state", None)
        self._without_template = False
        if self.residual == "own" and branch in simple and containers is not None and \
                branch not in containers[0].model_names:
            self._without_template = True
            logger.info(
                "Function %r: the branch %r has no signal_gen, so lisatools never subtracts its templates. The "
                "function gets the data minus everything that lisatools knows, and does the bookkeeping of its own "
                "sources itself.", self.name, branch)
            return
        own = self._asks_for()
        if own == "full":
            logger.info("Function %r gets the data minus everything, and does its own bookkeeping.", self.name)
            return
        layout = getattr(ctx, "layout", None)
        if layout is not None and not layout.is_single():
            raise RuntimeError(
                f"Function {self.name!r}: a function runs in one process only, which does not hold the "
                "residuals of all walkers. Use one process and fit.sample(), or an operator that runs on every rank "
                '(WalkerFanoutMixin, with self.own_residual(...) in propose_local), or pass residual="full" '
                "and do the bookkeeping for the walkers of the first rank.")
        if containers is not None and state is not None:
            model = SimpleNamespace(analysis_container_arr=containers)
            OwnResidual(model, state, own, branch=branch, name=self.name).check()
        names = own if isinstance(own, list) else [branch]
        text = (f"that {getattr(own, '__name__', own)} picks" if callable(own) else
                f"of {', '.join(names)}")
        logger.info("Function %r gets the residual in which the sources %s are still present.", self.name, text)

    def propose(self, model, state):
        """Call ``fn`` and normalize its output to eryn's ``(state, accepted)``.

        The ``propose(model, state)`` contract: one call per iteration of the
        owning stage (from its ``GFCombineMove``). ``fn`` runs inside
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
        with self.own_residual(model, state, self._asks_for(), drift=self.drift,
                               keep_templates=self.keep_templates) as own:
            out = self.fn(own.model, state)
            if isinstance(out, tuple):
                new_state = out[0] if len(out) > 0 else None
                accepted = out[1] if len(out) > 1 else None
            else:
                new_state, accepted = out, None
            own.state = state if new_state is None else new_state
            own.accepted = np.zeros_like(np.asarray(state.log_like)) if accepted is None else accepted
        new_state, accepted = own.state, own.accepted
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
            fanout = getattr(self, "fanout", None)
            if fanout is not None and not fanout.single:
                # head-only operator under several compute ranks: ``fn`` ran on the
                # head's block; every rank reports its block's current likelihood
                new_state.log_like[:] = fanout.gather_likelihood(acs)[None, :]
            else:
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
        state["priors"] = None
        return state


#: The name of :class:`FunctionOperator` before 2.0.0b1.
FunctionMove = FunctionOperator

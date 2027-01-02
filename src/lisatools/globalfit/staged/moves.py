"""The operators and the stop rule that only the staged run has."""
from __future__ import annotations

from lisatools.globalfit.moves.globalfitmove import Operator
from lisatools.utils.env_register import read_env


class JointMaxLogLSearch(Operator):
    """A set of stock operators converging under ONE max-logl criterion.

    ``PSDMove(max_logl_mode=True)`` converges each noise branch separately,
    to its own plateau. psd and galfor are two parameterizations of the same
    noise model -- galfor operators change the residual the psd operator is fitting
    and vice versa -- so maximizing them independently can stall each where
    the pair could still climb together. This promotes the criterion to span
    both.

    Wraps the ``*_pe`` operators DELIBERATELY: ``max_logl_mode`` is consulted in
    exactly one place (``psdmove.py:918``), choosing between the plateau loop
    and a single ``run_move_for_loop``. So the pe operator IS the search operator
    minus its private loop -- the right inner behaviour here. Wrapping the
    ``*_search`` operators would nest two plateau loops.

    This is also what makes ``Stage(kind="search")`` correct for these
    stages: ``SearchRecipeStep`` reports done on its FIRST check, because the
    stopping criterion is supposed to live INSIDE the operator. A stage that
    listed the operators side by side would run one pass and advance -- the
    criterion has to span the whole stage, which is what this object is.

    Module level, not a closure: the pre-build fit must pickle/deepcopy
    (LISA Analysis Tools-wide rule), so a local class would break it.
    """

    def __init__(self, name, inner_names, iters_per_step=None,
                 num_checks=None, restart_each_propose=False, tol=None,
                 max_rounds=None, **kwargs):
        super().__init__(name, **kwargs)
        self.inner_names = list(inner_names)
        # Per-propose inner-iteration cap and plateau length handed to
        # MaxLogLCombineMove. None = the global knobs (MAXLOGL_ITERS_PER_STEP
        # / NOISE_SEARCH_CHECKS, the standalone noise stages); the gb_search
        # rider overrides both (2026-09-11).
        self.iters_per_step = iters_per_step
        self.num_checks = num_checks
        # True = every propose runs the plateau rule AFRESH (the cycle-end
        # noise convergence, GB_SEARCH_{N}_NOISE_MODE=cycle_end): without it a
        # plateaued instance takes one round per call, the rider behaviour.
        self.restart_each_propose = bool(restart_each_propose)
        # This instance's OWN plateau tolerance (nats) and round ceiling (rounds
        # over the instance's life, MaxLogLCombineMove.max_iter). None = the
        # globals MAXLOGL_TOL / MAXLOGL_MAX_ITER, as before. Set on the built
        # operator AFTER construction, because its __init__ lets those globals
        # override its constructor arguments (the source_search stage's
        # SOURCE_SEARCH_TOL / SOURCE_SEARCH_MAX_ROUNDS, 2026-10-08).
        self.tol = None if tol is None else float(tol)
        self.max_rounds = None if max_rounds is None else int(max_rounds)

    def stock_dependencies(self):
        """The stock operators this wraps -- without this they are never BUILT.

        Variant setup functions construct only the stock operators the recipe
        asks for (``recipe.stock_names()``). This operator resolves by its own
        ``setup``, so its name tells the builder nothing about the operators it
        composes; under STAGE_NOISE_ONLY, where these are the only operators in
        the recipe, that left ``ctx.stock_operators`` completely empty.
        """
        return list(self.inner_names)

    def setup(self, ctx):
        from lisatools.globalfit.moves.globalfitmove import MaxLogLCombineMove

        missing = [n for n in self.inner_names if n not in ctx.stock_operators]
        if missing:
            raise ValueError(
                f"{self.name}: no stock operator(s) {missing} (available: "
                f"{sorted(ctx.stock_operators)})."
            )
        # only passed when set, so every other instance is built exactly as before
        _restart = ({"restart_each_propose": True}
                    if getattr(self, "restart_each_propose", False) else {})
        mv = MaxLogLCombineMove(
            [ctx.stock_operators[n] for n in self.inner_names],
            num_checks=(
                int(read_env("NOISE_SEARCH_CHECKS"))
                if self.num_checks is None else int(self.num_checks)
            ),
            share_temperature_control=False,
            iters_per_step=self.iters_per_step,
            **_restart,
        )
        # per-instance tolerance / ceiling, only when set (getattr: a descriptor
        # pickled before these existed builds exactly as before)
        apply_release_tol(mv, getattr(self, "tol", None))
        if getattr(self, "max_rounds", None) is not None:
            mv.max_iter = int(self.max_rounds)
        mv.gf_move_name = self.name
        return mv


def apply_release_tol(inner, tol):
    """Give a built max-logL search ITS OWN plateau tolerance.

    ``MaxLogLCombineMove.__init__`` reads ``MAXLOGL_TOL`` and lets it override
    the ``tol`` it was constructed with, so a per-operator tolerance has to be set
    on the instance afterwards. ``tol`` None = keep whatever the operator has.
    """
    if tol is None:
        return inner
    tol = float(tol)
    if not tol > 0:
        raise ValueError(f"release tol={tol} must be > 0 nats.")
    inner.tol = tol
    return inner


class GatedNoiseSearch(JointMaxLogLSearch):
    """The ONE noise proposal of a ratcheted search stage (GALFOR_RATCHET=1).

    Wraps the same psd+galfor joint max-logL search as :class:`JointMaxLogLSearch`
    in a :class:`~lisatools.globalfit.noise_ratchet.NoiseRatchetGate`, whose
    per-iteration mode the stage's ``SearchStageProfileStep`` drives from the
    stage-local iteration: NUDGE (force the galfor coordinates down by
    ``delta`` on every rung and walker, then one GB in-model pass), HOLD
    (nothing runs) or RELEASE (the ordinary search, then the same in-model
    pass). User design 2026-09-30: "take out the noise_search modules from gb
    search 3, only put one in there, at the beginning of an iteration, then
    gate that one proposal so that it does the schedule we want"; the in-model
    follow-up "should run anytime the noise is changing whether forced or
    free, just not when it is held fixed."

    Module level, not a closure: the pre-build fit must pickle/deepcopy.
    """

    def __init__(self, name, inner_names, delta, in_model_name="in_model",
                 release_to_convergence=True, release_tol=None, **kwargs):
        super().__init__(name, inner_names, **kwargs)
        self.delta = [float(x) for x in delta]
        self.in_model_name = in_model_name
        # The release's own plateau tolerance in nats (user ruling 2026-10-02:
        # "change tol = 20 to 5. I just want to see it converged"). Applied to
        # the built MaxLogLCombineMove AFTER construction because its __init__
        # lets the process-global MAXLOGL_TOL override the constructor value;
        # None leaves the global in charge.
        self.release_tol = None if release_tol is None else float(release_tol)
        # User ruling 2026-10-02: on a release the psd and galfor branches run
        # in SEARCH mode until the log-likelihood converges -- the wrapped
        # max-logL search starts afresh on every release instead of taking
        # the one round per call a plateaued rider takes (job 675's second
        # release: one round, 2 s). See NoiseRatchetGate.release_to_convergence.
        self.release_to_convergence = bool(release_to_convergence)

    def stock_dependencies(self):
        """The wrapped noise operators PLUS the in-model follow-up, so all are built."""
        deps = list(self.inner_names)
        if self.in_model_name and self.in_model_name not in deps:
            deps.append(self.in_model_name)
        return deps

    def setup(self, ctx):
        from lisatools.globalfit.noise_ratchet import NoiseRatchetGate

        inner = super().setup(ctx)
        apply_release_tol(inner, self.release_tol)
        galfor = ctx.stock_operators.get("galfor_pe")
        if galfor is None:
            raise ValueError(
                f"{self.name}: the galfor ratchet needs the stock 'galfor_pe' "
                f"operator to perform the forced step (available: "
                f"{sorted(ctx.stock_operators)}).")
        in_model = None
        if self.in_model_name:
            in_model = ctx.stock_operators.get(self.in_model_name)
            if in_model is None:
                raise ValueError(
                    f"{self.name}: the in-model follow-up operator "
                    f"{self.in_model_name!r} is not built (GB_SEARCH_IN_MODEL=0?). "
                    "The ratchet requires it: the GB sources must settle to a "
                    "changed noise before any RJ operator scores against it.")
        gate = NoiseRatchetGate(inner, galfor, self.delta, in_model_move=in_model,
                                release_to_convergence=self.release_to_convergence)
        gate.gf_move_name = self.name
        return gate


class FixedIterationStop:
    """Stop a recipe stage after exactly ``n`` sampler iterations.

    ``RJRecipeStep`` takes a ``convergence_fn`` that fully overrides its
    leaf-plateau test, which is what lets ``gb_search_seed`` run a FIXED
    length instead of waiting for convergence (user ruling 2026-09-26:
    "I do not want to wait too long or wait for convergence").

    A module-level CLASS, not a closure: the pre-build fit has to survive
    ``pickle``/``deepcopy`` (the sprint-wide rule in CLAUDE.md), and a
    lambda or a factory-returned closure would not. State is one int plus
    one optional int.

    The start iteration is latched on the first call rather than read from
    the step, because ``convergence_fn`` is invoked as
    ``fn(i, sample, sampler)`` with no access to ``self._stage_start_iter``.
    """

    def __init__(self, n: int):
        if int(n) < 1:
            raise ValueError(f"FixedIterationStop needs n >= 1, got {n}.")
        self.n = int(n)
        self._start = None

    def __call__(self, i, sample, sampler) -> bool:
        cur = int(sampler.backend.iteration)
        if self._start is None:
            self._start = cur
        return (cur - self._start) >= self.n

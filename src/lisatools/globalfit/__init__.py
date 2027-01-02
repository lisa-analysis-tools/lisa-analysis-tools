"""The LISA global-fit pipeline (experimental: its interface may change in any release).

User-facing recipe-layer API (one concept per level, each with a required
``setup(ctx)`` hook run at materialization):

* :class:`Operator` — receives the state and the residuals, and generates the
  next statistical state. The base class resolves its name against the
  variant's stock operators; subclass it and override ``setup(ctx)`` to build a
  custom operator.
* :class:`FunctionOperator` — wraps a plain ``fn(model, state) -> (new_state,
  accepted)`` function (created automatically when you ``add_operator`` a
  callable).
* :func:`branch_view` — what a function needs to sample one branch: the residual
  without it, the noise, the parameters, and ``commit`` for the new ones.
* :class:`SubBand`, :class:`SubBands` — pick the sources in a range of one parameter for an
  operator.
* :class:`Stage` — one phase of the recipe (its operators run together).
* :class:`Recipe` — the declarative stage list AND the runtime step engine,
  one object (``fit.recipe`` is literally what runs).
* :class:`OperatorBuildContext` — what every ``setup(ctx)`` receives.

A *move* is one proposal of a sampler inside an operator. Before 2.0.0b1 the
operators themselves were called moves; ``Move``, ``FunctionMove`` and
``MoveBuildContext`` are the same classes and still work.

Stock (installed, ready-to-adjust) run configurations live under
:mod:`lisatools.globalfit.stock`. The pipeline below them: a stock fit IS a
:class:`~lisatools.globalfit.run.GlobalFitSetup` (``fit.build()`` loads the
data and builds every branch through :mod:`lisatools.globalfit.engine`);
``fit.run()`` hands it to :class:`~lisatools.globalfit.run.GlobalFit`, whose
:meth:`~lisatools.globalfit.run.GlobalFit.run_global_fit` gives each MPI rank
its role (head / compute / saver) and drives the eryn sampler
(:class:`~lisatools.globalfit.engine.GlobalFitEngine`) through the recipe.
The run state is a :class:`~lisatools.globalfit.state.GFState` (cold-chain
main state plus one tempered sub-state per branch), stored by
:class:`~lisatools.globalfit.hdfbackend.GFHDFBackend`.

Example:
    .. code-block:: python

        from lisatools.globalfit.stock import erebor

        fit = erebor.all_sources(nwalkers=4)   # the 9mo/12mo production variant
        fit.general.num_iterations = 50        # knobs are plain attributes
        fit.build()                            # heavy: data load, branch setup
        fit.run()                              # MPI run (GlobalFit.run_global_fit)
"""

from .branchview import branch_view
from .moves import (
    FunctionMove,
    FunctionOperator,
    Move,
    MoveBuildContext,
    Operator,
    OperatorBuildContext,
)
from .recipe import Recipe, Stage
from .subbands import SubBand, SubBands

__all__ = [
    "FunctionMove",
    "FunctionOperator",
    "Move",
    "MoveBuildContext",
    "Operator",
    "OperatorBuildContext",
    "Recipe",
    "Stage",
    "SubBand",
    "SubBands",
    "branch_view",
]

from ._experimental import warn_experimental  # noqa: E402

warn_experimental()

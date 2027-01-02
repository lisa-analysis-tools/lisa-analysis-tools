"""The operator of a branch that was added without one: :class:`SliceMove`.

``fit.add_branch(name, ndim=..., priors=..., signal_gen=...)`` without ``operators=`` gets it when
the run is prepared (:meth:`Recipe.setup <lisatools.globalfit.recipe.Recipe.setup>`).
"""

import threading

import numpy as np

from ...utils.utility import asnumpy
from ..branchview import branch_view
from .functionmove import FunctionOperator

__all__ = ["SliceMove"]

#: The random numbers belong to the process, and ranks can be threads of it (``communication.fakecomm``).
_ONE_AT_A_TIME = threading.Lock()


class SliceMove(FunctionOperator):
    """Samples a simple branch with slice sampling (Neal 2003, Annals of Statistics 31, 705).

    Each call updates every source of every walker ``ndim`` times. One update goes along a
    straight line through the present parameters: it draws a level below the present
    posterior and then a point of the line above that level. The line is the difference of
    two other walkers, or one parameter over the width of its prior.

    It is meant for a smooth posterior with a handful of parameters and one or a few
    sources, started near the source (``injection=``). It is a sampler and not a search. An
    update takes about six templates, and 50 to 250 templates give one independent sample of
    two to six correlated parameters.

    The branch needs a ``signal_gen`` and a fixed number of sources. A phase needs nothing
    special: give it a uniform prior over one period. Only the cold chain is sampled; with
    ``ntemps`` above 1 the other temperatures stay where they started. Under several MPI
    ranks the lines follow the walkers of the same rank. With one walker on each there are
    none, and it changes one parameter at a time, which is slower if they are correlated.

    Args:
        branch: The branch to sample.
        name: Name of the operator. Default ``"<branch>_slice"``.

    Example:
        .. code-block:: python

            fit = erebor.blank(nwalkers=4, ntemps=1)
            fit.add_branch("line", ndim=2, priors=PRIORS, signal_gen=line_template,
                           injection=[[-22.0, 3.0]])       # no operators=
            for model, state in fit.sample(iterations=100):
                ...
    """

    # Slice sampling is exact with any number of walkers (a stretch move needs two per parameter), and its
    # step sizes come from the prior and the other walkers: nothing to tune, to adapt, or to lose at a restart.

    def __init__(self, branch: str, name: str = None):
        super().__init__(self._update_all, name=name or f"{branch}_slice", branch=branch)

    def setup(self, ctx):
        """Check that the branch can be sampled this way, and measure the width of its prior.

        Raises:
            ValueError: The branch has no ``signal_gen``, a varying number of sources, or a
                sub-state.
            RuntimeError: Several compute ranks share a walker.
        """
        info, why = ctx.curr.source_info[self.branch], None
        if info.signal_gen is None:
            why = "it has no signal_gen to build its templates"
        elif info.nleaves_min != info.nleaves_max:
            why = "its number of sources may change (nleaves_min differs from nleaves_max)"
        elif info.branch_state is not None:
            why = "it has a sub-state of its own"
        if why is not None:
            raise ValueError(
                f"Branch {self.branch!r} was added without an operator, and the default one cannot "
                f"sample it: {why}. Give it an operator: fit.add_branch(..., operators=[...])."
            )
        super().setup(ctx)
        self.prior = ctx.priors[self.branch]
        self.prior_width = self._prior_width()

    def _prior_width(self):
        """The range of 1000 draws, the same ones after a restart and on every rank."""
        with _ONE_AT_A_TIME:
            numbers = np.random.get_state()
            np.random.seed(0)
            try:
                return np.ptp(asnumpy(self.prior.rvs(size=(1000,))), axis=0)
            finally:
                np.random.set_state(numbers)  # the run goes on with its own

    def _update_all(self, model, state):
        """One call of the operator: ``ndim`` updates of every source of every walker."""
        view, random = branch_view(model, state, self.branch), model.random
        for w in view.walkers:
            others = [view.coords(v) for v in view.walkers if v != w]
            with view.conditional_residual(w):
                coords = view.coords(w)
                value = self._log_posterior(view, w, coords)
                if not np.isfinite(value):
                    raise ValueError(
                        f"Branch {self.branch!r}, walker {w}: the posterior is {value} at the "
                        f"parameters {coords.tolist()}. Start inside the prior, and where the "
                        "template function works."
                    )
                for source in range(len(coords)):
                    for _ in range(self.prior_width.size):
                        step = np.zeros_like(coords)
                        step[source], stretches = self._line(source, others, random)
                        coords, value = self._update(view, w, coords, value, step, stretches, random)
                view.commit(w, coords)
        accepted = np.zeros(state.log_like.shape)
        accepted[0] = 1  # a slice update always ends at a new point
        return state, accepted

    def _line(self, source, others, random):
        """Direction and first length of the line, and how many times it may grow.

        Neither may depend on the parameters that are being updated.
        """
        if len(others) > 1 and random.rand() < 0.9:
            i, j = random.permutation(len(others))[:2]
            difference = others[i][source] - others[j][source]
            if np.any(difference):
                return difference, 8
        width = np.zeros(self.prior_width.size)
        k = random.randint(width.size)
        width[k] = self.prior_width[k]
        return width, 1

    def _update(self, view, w, coords, value, step, stretches, random):
        """A new point on the line ``coords + t * step``: Neal's figures 3 and 5."""

        def at(t):
            new = coords + t * step
            return new, self._log_posterior(view, w, new)

        level = value - random.exponential()
        low = -random.rand()
        high = low + 1.0
        left = random.randint(stretches)
        right = stretches - 1 - left
        while left > 0 and at(low)[1] > level:
            low, left = low - 1.0, left - 1
        while right > 0 and at(high)[1] > level:
            high, right = high + 1.0, right - 1
        for _ in range(500):
            t = random.uniform(low, high)
            new, new_value = at(t)
            if new_value > level:
                return new, new_value
            if t < 0:
                low = t
            else:
                high = t
        raise RuntimeError(
            f"Branch {self.branch!r}: no acceptable point next to {coords.tolist()}. Does the "
            "template function give the same template for the same parameters every time?"
        )

    def _log_posterior(self, view, w, coords) -> float:
        log_prior = float(np.sum(asnumpy(self.prior.logpdf(coords))))
        return log_prior + view.log_like(w, coords) if np.isfinite(log_prior) else -np.inf

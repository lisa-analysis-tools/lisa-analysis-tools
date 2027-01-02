"""One branch of a running fit, as its sampler needs it: :func:`branch_view`.

Every walker has a residual: the data minus the templates of all sources. A sampler of one
branch works on the residual without that branch, and has to leave behind a residual that
matches the parameters it returns. The view does this bookkeeping, so that the sampler can be
any code::

    def my_sampler(model, state):
        view = branch_view(model, state, "mine")
        for w in view.walkers:
            with view.conditional_residual(w) as residual:
                x = other_code.step(residual, view.noise(w), view.coords(w))
            view.commit(w, x)
        return state, None

The same lines work in a move and in the loop over ``fit.sample()``.
"""

from __future__ import annotations

from contextlib import contextmanager

import numpy as np

from ..utils.device import device_context
from ..utils.exceptions import WaveformDomainError
from .state import EMRIState, ExternalBlockState, GBState, MBHState, SOBBHState

__all__ = ["BranchView", "branch_view"]


def branch_view(model, state, branch: str) -> "BranchView":
    """The view of one branch, for the length of one call of your sampler.

    It works for a branch with a ``signal_gen`` that takes the sampled parameters of one
    source, as in ``fit.add_branch(name, ndim=..., priors=..., signal_gen=...)``, with or
    without a sub-state of your own. In a run on one process it works everywhere. Under
    several MPI ranks it works in a move that runs on every rank
    (:class:`~lisatools.globalfit.moves.walkerfanout.WalkerFanoutMixin`), on the walkers of
    that rank.

    Args:
        model: What a move receives and ``fit.sample()`` yields.
        state (GFState): The state that comes with it. :meth:`BranchView.commit` changes it.
        branch: Name of the branch.

    Raises:
        KeyError: The fit has no such branch.
        ValueError: The view cannot serve the branch: it has no ``signal_gen`` (the noise
            branches, for example), or it is a stock branch that keeps more in its
            sub-state than the view writes.
        RuntimeError: The state has more walkers than this process has residuals: a
            function move under several MPI ranks.
    """
    if branch not in state.branches:
        raise KeyError(f"No branch {branch!r} in this fit. Its branches: {list(state.branches)}.")
    containers = model.analysis_container_arr
    if branch not in containers[0].model_names:
        raise ValueError(
            f"Branch {branch!r} has no signal_gen, so its templates cannot be built here. Give "
            "one to fit.add_branch(..., signal_gen=...). Noise branches have no template."
        )
    sub_state = (getattr(state, "sub_states", None) or {}).get(branch)
    if isinstance(sub_state, ExternalBlockState):
        raise ValueError(
            f"Branch {branch!r} is sampled by a block of another package, which keeps the template "
            "that it has subtracted. A view would subtract another one."
        )
    if isinstance(sub_state, (GBState, MBHState, EMRIState, SOBBHState)):
        raise ValueError(
            f"Branch {branch!r} is a stock branch with a {type(sub_state).__name__}, which holds "
            "more than a view writes. Sample it with its own moves."
        )
    nwalkers = state.branches[branch].coords.shape[1]
    if len(containers) != nwalkers:
        raise RuntimeError(
            f"This process holds the residuals of {len(containers)} of {nwalkers} walkers. "
            "Under several MPI ranks a view needs a move that runs on every rank "
            "(WalkerFanoutMixin). A function works in one process, with fit.sample()."
        )
    return BranchView(containers, state, branch)


class BranchView:
    """See :func:`branch_view`, which makes one.

    A view reads and writes the cold chain. Parameters are in the basis that the branch
    samples, one row per source.
    """

    def __init__(self, containers, state, branch: str):
        self.branch = branch
        self._containers = containers
        self._state = state
        self._added_back = {}  # walker -> the branch's template, while it is out of the model
        self._built = None, None  # the last template that was built, and what it was built for

    @property
    def walkers(self) -> range:
        """The walkers to go through."""
        return range(len(self._containers))

    def coords(self, w: int) -> np.ndarray:
        """A copy of the parameters of walker ``w``, shape ``(sources, ndim)``."""
        branch = self._state.branches[self.branch]
        return branch.coords[0, w][branch.inds[0, w]]

    def noise(self, w: int):
        """The noise model of walker ``w``: a :class:`~lisatools.sensitivity.SensitivityMatrixBase`."""
        return self._containers[w].sens_mat

    @contextmanager
    def conditional_residual(self, w: int, copy: bool = False):
        """The data minus every source except this branch: what this branch has to explain.

        For the ``with`` block, the branch's templates are added back to the live residual of
        walker ``w``, which is a :class:`~lisatools.domains.DomainBase` signal. They are
        subtracted again at the end of the block, also when your code raises. Do not change
        the live residual yourself.

        Args:
            w: Walker.
            copy: Give a copy in host memory instead, which you may keep and change.
        """
        if copy:
            with self.conditional_residual(w) as live:
                own = live.with_backend("cpu")
                if own is live:
                    own = type(live)(live.arr.copy(), live.settings)
            yield own
            return
        opened_here = w not in self._added_back
        if opened_here:
            template = self._template(w, self.coords(w))
            self._change_residual(+1, w, template)
            self._added_back[w] = template
        try:
            yield self._containers[w].data
        finally:
            if opened_here and w in self._added_back:  # not after a commit
                self._change_residual(-1, w, self._added_back.pop(w))

    def log_like(self, w: int, coords) -> float:
        """The log-likelihood that walker ``w`` would have with ``coords``; changes nothing.

        Faster inside ``with view.conditional_residual(w)``, which spares the rebuilding of
        the present template. ``-inf`` where the template function raises
        :class:`~lisatools.utils.exceptions.WaveformDomainError`.
        """
        with self.conditional_residual(w):
            try:
                template = self._template(w, self._rows(coords))
            except WaveformDomainError:
                return -np.inf
            self._change_residual(-1, w, template)
            try:
                with self._device(w):
                    return float(self._containers[w].likelihood(complex=False))
            finally:
                self._change_residual(+1, w, template)

    def commit(self, w: int, new_coords) -> None:
        """Give walker ``w`` new parameters and subtract the new templates from its residual.

        Writes the coordinates and the ``inds`` of the cold chain, also in the branch's
        sub-state when it has one. The log-likelihood follows from the residual after the
        move, or at the next iteration of the loop.

        Args:
            w: Walker.
            new_coords: One row per source, shape ``(sources, ndim)``, or ``(ndim,)`` for a
                single one. The number of sources may differ from before.
        """
        rows = self._rows(new_coords)
        template = self._template(w, rows)  # before any change, because it may raise
        with self.conditional_residual(w):
            self._change_residual(-1, w, template)
            del self._added_back[w]  # the new templates have taken the place of the old ones

        sub_state = (getattr(self._state, "sub_states", None) or {}).get(self.branch)
        tempered = getattr(sub_state, "tempered_initialized", False)
        target = sub_state if tempered else self._state.branches[self.branch]
        slots = np.flatnonzero(target.inds[0, w])
        if len(slots) != len(rows):
            slots = np.arange(len(rows))
        target.inds[0, w] = False
        target.inds[0, w, slots] = True
        target.coords[0, w, slots] = rows
        if tempered:
            sub_state.sync_cold_row(self._state, self.branch)

    # -- inside -----------------------------------------------------------------

    def _rows(self, coords) -> np.ndarray:
        """``coords`` as ``(sources, ndim)``; raises ``ValueError`` when they do not fit."""
        nleaves_max, ndim = self._state.branches[self.branch].coords.shape[-2:]
        rows = np.atleast_2d(np.array(coords, dtype=float))
        if rows.size == 0:
            rows = rows.reshape(0, ndim)
        if rows.ndim != 2 or rows.shape[1] != ndim or len(rows) > nleaves_max:
            raise ValueError(
                f"Branch {self.branch!r} takes at most {nleaves_max} source(s) of {ndim} "
                f"parameter(s); got an array of shape {np.shape(coords)}."
            )
        return rows

    def _device(self, w: int):
        """Context in which the arrays of walker ``w`` are made."""
        c = self._containers
        return device_context(c.xp, None if c.gpus is None else c.gpu_map[w])

    def _template(self, w: int, rows: np.ndarray):
        """Sum of the templates of ``rows`` in the domain of the data (``None`` without rows)."""
        if len(rows) == 0:
            return None
        made_for = w, rows.tobytes()
        if self._built[0] != made_for:
            with self._device(w):
                template = self._containers[w].build_template({self.branch: rows})
            self._built = made_for, template
        return self._built[1]

    def _change_residual(self, sign: int, w: int, template) -> None:
        if template is not None:
            self._containers.signal_operation(sign, [template], data_index=[w])

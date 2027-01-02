"""Your own sources in a running fit: :func:`branch_view` and :class:`OwnResidual`.

Every walker has a residual: the data minus the templates of all sources. Whoever samples some of
the sources works on the residual in which these sources are still present, and has to leave
behind a residual that matches the new parameters. There are two tools for this bookkeeping.

A function that is given to ``fit.add_operator(function, branch="mine")`` needs neither of them.
It is called inside an :class:`OwnResidual`, which puts its sources back before the call and computes the
residual again afterwards, from the parameters that it finds. A class does the same with
:meth:`GlobalFitOperator.own_residual <lisatools.globalfit.moves.globalfitmove.GlobalFitOperator.own_residual>`.

:func:`branch_view` is for one branch and one walker at a time, and it also works in the loop over
``fit.sample()``, where the residual is the full one::

    view = branch_view(model, state, "mine")
    for w in view.walkers:
        with view.conditional_residual(w) as residual:
            x = other_code.step(residual, view.noise(w), view.coords(w))
        view.commit(w, x)

Both build every template from the parameters in the state, which are the only record of a source.
So several operators may change the same source, and one operator several kinds of sources.
"""

from __future__ import annotations

import copy as _copy
import logging
import os
from collections.abc import Mapping
from contextlib import contextmanager
from functools import partial
from types import SimpleNamespace

import numpy as np

from ..utils.device import device_context, to_current_device
from ..utils.exceptions import WaveformDomainError
from ..utils.utility import asnumpy
from .state import GBState, PerLeafLadderState

__all__ = ["BranchView", "OwnResidual", "branch_view"]

logger = logging.getLogger(__name__)

NOISE_BRANCHES = ("psd", "galfor", "sgwb")


def _sub_state(state, branch):
    """The sub-state of ``branch`` that holds its temperatures, or ``None``."""
    sub_state = (getattr(state, "sub_states", None) or {}).get(branch)
    return sub_state if getattr(sub_state, "tempered_initialized", False) else None


def _why_not(containers, state, branch):
    """Why the templates of ``branch`` cannot be built here (``None``: they can)."""
    sub_state = (getattr(state, "sub_states", None) or {}).get(branch)
    if isinstance(sub_state, GBState):
        return (f"holds galactic binaries ({type(sub_state).__name__}), which only their own operators "
                "can change so far")
    if branch in NOISE_BRANCHES:
        return "describes the noise and has no template"
    if branch not in containers[0].model_names:
        return ("has no signal_gen, so its templates cannot be built here. Give one to "
                "fit.add_branch(..., signal_gen=...)")
    if isinstance(sub_state, PerLeafLadderState) and not sub_state.tempered_initialized:
        return f"has a {type(sub_state).__name__} without parameters"
    return None


def _check_walkers(containers, state, branch):
    nwalkers = state.branches[branch].coords.shape[1]
    if len(containers) != nwalkers:
        raise RuntimeError(
            f"This process holds the residuals of {len(containers)} of {nwalkers} walkers. "
            "Under several MPI ranks a view needs an operator that runs on every rank "
            "(WalkerFanoutMixin). A function works in one process, with fit.sample()."
        )


def _open_work(containers):
    """What is out of the model of the walkers at this moment, noted on their container array.

    ``own``: the :class:`OwnResidual` that is open. ``views``: for each walker the branches with an
    open view, and what the view did to the residual. ``templates``: ``{(branch, walker): (what it
    was built for, template)}``, the last ones that an :class:`OwnResidual` used. ``undone``:
    ``{operator: (undone steps, steps, when to speak about it)}``. ``warned``: the operators that
    have been told of sources that are in the residual twice.
    """
    return vars(containers).setdefault(
        "_open_work", SimpleNamespace(own=None, views={}, templates={}, undone={}, warned=set()))


def branch_view(model, state, branch: str) -> "BranchView":
    """The view of one branch, for the length of one call of your sampler.

    It works for a branch with a ``signal_gen`` that takes the sampled parameters of one
    source, as in ``fit.add_branch(name, ndim=..., priors=..., signal_gen=...)``, with or
    without a sub-state of your own, and for the ready-made massive black holes, EMRIs and
    stellar-mass binaries. In a run on one process it works everywhere. Under
    several MPI ranks it works in an operator that runs on every rank
    (:class:`~lisatools.globalfit.moves.walkerfanout.WalkerFanoutMixin`), on the walkers of
    that rank.

    Inside a function that lisatools hands its own sources (:class:`OwnResidual`) the view knows
    what is in the residual already.

    Args:
        model: What an operator receives and ``fit.sample()`` yields.
        state (GFState): The state that comes with it. :meth:`BranchView.commit` changes it.
        branch: Name of the branch.

    Raises:
        KeyError: The fit has no such branch.
        ValueError: The view cannot serve the branch: it has no ``signal_gen`` (the noise
            branches, for example), or it holds galactic binaries.
        RuntimeError: The state has more walkers than this process has residuals: a
            function operator under several MPI ranks.
    """
    if branch not in state.branches:
        raise KeyError(f"No branch {branch!r} in this fit. Its branches: {list(state.branches)}.")
    containers = model.analysis_container_arr
    why = _why_not(containers, state, branch)
    if why is not None:
        raise ValueError(f"A view cannot serve the branch {branch!r}: it {why}.")
    _check_walkers(containers, state, branch)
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
        walker ``w``, which is a :class:`~lisatools.domains.DomainBase` signal. At the end of the
        block, also when your code raises, they are subtracted again: the old ones, or those of
        the last :meth:`commit`. Do not change the live residual yourself.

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
        views = _open_work(self._containers).views.setdefault(w, {})
        if self.branch in views:  # a block inside a block
            yield self._containers[w].data
            return
        changes = self._what_leaves_this_branch_out(w, first=not views)
        for sign, _, template in changes:
            self._change_residual(sign, w, template)
        views[self.branch] = changes
        try:
            yield self._containers[w].data
        finally:
            del views[self.branch]
            for sign, _, template in reversed(changes):
                self._change_residual(-sign, w, template)

    def log_like(self, w: int, coords) -> float:
        """The log-likelihood that walker ``w`` would have with ``coords``; changes nothing.

        Faster inside ``with view.conditional_residual(w)``, which spares the rebuilding of
        the present template. ``-inf`` where the template function raises
        :class:`~lisatools.utils.exceptions.WaveformDomainError`.
        """
        with self.conditional_residual(w):
            rows = self._rows(coords)
            try:
                template = self._template(w, self._slots(w, len(rows)), rows)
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
        sub-state when it has one. Inside ``with view.conditional_residual(w)`` the residual stays
        without this branch until the end of the block. The log-likelihood follows from the
        residual after the operator, or at the next iteration of the loop.

        Args:
            w: Walker.
            new_coords: One row per source, shape ``(sources, ndim)``, or ``(ndim,)`` for a
                single one. The number of sources may differ from before.
        """
        rows = self._rows(new_coords)
        slots = self._slots(w, len(rows))
        work = _open_work(self._containers)
        new = self._find(w, slots, rows)  # before any change, because it may raise
        with self.conditional_residual(w):
            self._built = new
            if (self.branch, w) in work.templates:
                work.templates[self.branch, w] = new
            sub_state = _sub_state(self._state, self.branch)
            target = self._state.branches[self.branch] if sub_state is None else sub_state
            target.inds[0, w] = False
            target.inds[0, w, slots] = True
            target.coords[0, w, slots] = rows
            if sub_state is not None:
                sub_state.sync_cold_row(self._state, self.branch)
                _forget_inner_products(sub_state, (w, slots))
            for changes in work.views[w].values():
                for change in changes:
                    if change[1] == self.branch:  # the new ones are subtracted at the end of the block
                        change[2] = self._template(w, self._split(w)[0])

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

    def _slots(self, w: int, number: int) -> np.ndarray:
        """The slots that ``number`` sources get: those in use, if it is their number."""
        slots = np.flatnonzero(self._state.branches[self.branch].inds[0, w])
        return slots if len(slots) == number else np.arange(number)

    def _split(self, w: int):
        """The slots in use: those that may change, and those that an operator has not asked for."""
        alive = self._state.branches[self.branch].inds[0, w]
        own = _open_work(self._containers).own
        others = np.zeros_like(alive) if own is None else own._others[self.branch][w]
        return np.flatnonzero(alive & ~others), np.flatnonzero(alive & others)

    def _what_leaves_this_branch_out(self, w: int, first: bool) -> list:
        """What to do with the residual, so that exactly the branches with an open view are out.

        ``[[sign, branch, template], ...]``. The branch is ``None`` where the template cannot change.
        ``first``: there is no other open view.
        """
        own, (mine, others) = _open_work(self._containers).own, self._split(w)
        if own is None:
            return [[+1, self.branch, self._template(w, mine)]]
        changes = [[+1, None, self._template(w, others)]]
        if not first:  # the first view has taken the operator's sources into the model
            return changes + [[+1, self.branch, self._template(w, mine)]]
        for name in own.sources:
            if name != self.branch:
                view = BranchView(self._containers, self._state, name)
                changes.append([-1, name, view._template(w, view._split(w)[0])])
        return changes

    def _device(self, w: int):
        """Context in which the arrays of walker ``w`` are made."""
        c = self._containers
        return device_context(c.xp, None if c.gpus is None else c.gpu_map[w])

    def _template(self, w: int, slots: np.ndarray, rows: np.ndarray = None):
        """Sum of the templates of the sources in ``slots``, in the domain of the data.

        ``rows`` are their parameters, by default those of the state. ``None`` without sources.
        """
        return self._find(w, slots, rows)[1]

    def _find(self, w: int, slots: np.ndarray, rows: np.ndarray = None):
        """``(what it was built for, template)``, built only if there is none for these parameters."""
        if rows is None:
            rows = self._state.branches[self.branch].coords[0, w][slots]
        made_for = w, slots.tobytes(), rows.tobytes()
        kept = _open_work(self._containers).templates.get((self.branch, w), (None, None))
        for found in (self._built, kept):
            if found[0] == made_for:
                return found
        if len(rows) == 0:
            return made_for, None
        with self._device(w):
            self._built = made_for, self._build(w, slots, rows)
        return self._built

    def _build(self, w: int, slots: np.ndarray, rows: np.ndarray):
        container, more = self._containers[w], {}
        generator = (getattr(container, "signal_gen", None) or {}).get(self.branch)
        transform = getattr(generator, "transform", None)
        if getattr(transform, "n_leaf_fills", None) is not None:
            # Some parameters are fixed, with other values for every source: the slot says which.
            # The residuals are made like this at the start of the run, too (GlobalFit.setup_acs).
            rows, more = transform.both_transforms(rows, leaf_inds=slots), {"apply_transform": False}
        return container.build_template({self.branch: rows}, **more)

    def _change_residual(self, sign: int, w: int, template) -> None:
        if template is not None:
            with _not_watched(self._containers):
                self._containers.signal_operation(sign, [template], data_index=[w])


@contextmanager
def _not_watched(containers):
    """For changes of the residual that lisatools makes, see ``OwnResidual._watch``."""
    watch, containers.on_change = getattr(containers, "on_change", None), None
    try:
        yield
    finally:
        containers.on_change = watch


def _forget_inner_products(sub_state, sources) -> None:
    """Mark ``<d|h>`` and ``<h|h>`` of ``sources`` (an index ``[walker, slot]``) as not computed."""
    for name in ("d_h", "h_h"):
        if getattr(sub_state, name, None) is not None:
            getattr(sub_state, name)[sources] = np.nan


def check_residual_option(residual, drift="keep"):
    """Check the arguments ``residual`` and ``drift`` of ``fit.add_operator``, and return ``residual``.

    Raises:
        ValueError: It is none of the four values. The message says what to write.
    """
    if drift not in ("keep", "undo"):
        raise ValueError(f'drift={drift!r} is not known. It is "keep" or "undo".')
    if callable(residual) or residual in ("own", "full"):
        return residual
    if isinstance(residual, str):
        raise ValueError(
            f'residual={residual!r} is not known. For the sources of one branch write residual=["{residual}"]. '
            'The other values are "own", "full" (data minus everything), or a function of the state.')
    names = list(residual) if isinstance(residual, (list, tuple, set)) else []
    if not names or not all(isinstance(name, str) for name in names):
        raise ValueError(
            f"residual={residual!r} is not a list of names of branches. Write \"own\", a list like "
            '["line", "mbh"], a function of the state that picks the sources, or "full" (data minus everything).')
    return list(dict.fromkeys(names))


class _NotAskedFor(ValueError):
    """An operator changed a source that it had not asked for."""


def settle(branch, start, end, picked, again):
    """Which sources have to be subtracted at the end of a call, so that each one is subtracted once.

    Every source that is alive at the end is exactly one of these two:

    - *never taken out of the model*: it was alive at the start and was not picked. Then it must be
      as it was, also if it is picked at the end;
    - *to be subtracted*: it was picked at the start, or it was born during the call. Where the
      parameters are now does not matter: a source that has left the selection is subtracted, too.

    The second result is about the chain, not about the residual. An operator that starts from the
    end picks the sources ``again``. It could make the step back only if the sources that it does
    *not* pick are the same.

    Args:
        branch (str): Name, for the error.
        start (tuple): ``(coords, inds)`` of the cold chain before the call, ``[walker, slot]``.
        end (tuple): The same after it.
        picked (np.ndarray): What the operator has asked for at the start, ``[walker, slot]``.
        again (np.ndarray): What it asks for at the end.

    Returns:
        tuple: The sources to subtract ``[walker, slot]``, and the walkers without a way back.

    Raises:
        ValueError: A source that was not picked has changed.
    """
    (old_coords, old_inds), (coords, inds) = start, end
    others = old_inds & ~picked
    changed = others & ~(inds & np.all(coords == old_coords, axis=-1))
    if np.any(changed):
        walker = int(np.flatnonzero(changed.any(axis=-1))[0])
        text = (f"your operator changed a source that it did not ask for: branch {branch!r}, walker {walker}, "
                f"slot(s) {np.flatnonzero(changed[walker]).tolist()}.")
        if np.any(changed & again):
            text += (" It is in your selection now, and was not when the call began. Change only the sources "
                     "in model.own_sources.")
        raise _NotAskedFor(text)
    return inds & ~others, np.any((inds & ~again) != others, axis=-1)


class OwnResidual:
    """The residuals with an operator's own sources still in them, for the length of one call.

    ``with OwnResidual(...)``: lisatools adds the templates of these sources to the residual of every
    walker. Inside the block the residual is yours to change. At the end of the block it is computed
    again: what it was at the start of the block, minus the templates of the parameters that are in
    :attr:`state` then. So you change parameters, and nothing else has to be right.

    You need this class only through
    :meth:`GlobalFitOperator.own_residual <lisatools.globalfit.moves.globalfitmove.GlobalFitOperator.own_residual>`,
    and a function does not need it at all: :class:`~lisatools.globalfit.moves.functionmove.FunctionOperator`
    calls it inside such a block.

    When your code raises, the residuals and the parameters are as before. An error follows if you
    changed a source that you had not asked for.

    Args:
        model: What an operator receives.
        state (GFState): The state that comes with it.
        residual: Which sources stay in: ``"own"``, a list of branches, a function of the state, or
            ``"full"`` for none. With ``"full"`` nothing is done, neither before nor after.
        branch (str, optional): The operator's branch, for ``"own"`` and for a function that
            returns one array.
        drift (str): What happens when sources have left or entered the selection that a function
            of the state has made. ``"keep"``: nothing, the step is kept. ``"undo"``: the step of that
            walker is undone, see :class:`~lisatools.globalfit.moves.functionmove.FunctionOperator`.
        keep_templates (bool): Keep the last template of each walker and branch for the next call.
            It saves one template per walker when no one else has changed the parameters, and costs
            the memory of one residual per walker and branch.
        name (str): Name of the operator, for messages.

    Attributes:
        model: The model to use inside: a copy whose ``own_sources`` is :attr:`sources`.
        sources (dict): ``{branch: boolean array (walkers, sources)}``: what was left in.
        state: The state that the block leaves behind. Set it if your step returns another object.
        accepted (np.ndarray): Set it ``[temperature, walker]``, if you have it. Walkers whose step is
            undone get 0.

    Warns:
        In the log, once per operator, if the first thing that your code does to the residual of a walker is to
        add a template (``add_signal_to_data``, ``signal_operation`` and their relatives). Then a source is
        probably there twice. Changes that are written into the array directly are not seen.

    Note:
        During the block there is a copy of the residual of every walker, on its GPU: channels x
        pixels x 8 bytes each in the wavelet domain.
    """

    def __init__(self, model, state, residual, *, branch=None, drift="keep", keep_templates=True,
                 name="operator"):
        residual = check_residual_option(residual, drift)
        if isinstance(residual, str) and residual == "own":
            if branch is None:
                raise ValueError(
                    f'{name!r} has no branch, so own_residual(..., "own") does not know its sources. '
                    "Give the names of the branches: own_residual(model, state, [...]).")
            residual = [branch]
        self.model, self.state, self.accepted, self.sources = model, state, None, {}
        self._residual, self._branch, self._name = residual, branch, name
        self._drift, self._keep = drift, keep_templates
        self._containers = getattr(model, "analysis_container_arr", None)

    def check(self):
        """Raise the error that the block would raise at its start, without touching anything."""
        if self._residual != "full":
            self._ask(self.state)

    def __enter__(self):
        if self._residual == "full":
            return self
        containers, state = self._containers, self.state
        work = _open_work(containers)
        if work.own is not None or any(work.views.values()):
            raise RuntimeError(
                f"{self._name!r} was called inside another operator, or inside a view, that has its "
                "sources in the residual. Call them one after the other.")
        picked = self._ask(state)
        self._start = state
        self._old = {name: (b.coords.copy(), b.inds.copy()) for name, b in state.branches.items()}
        self._old_values = {name: np.array(getattr(state, name)) for name in ("log_like", "log_prior")
                            if getattr(state, name, None) is not None}
        self._old_sub_states = {name: _copy.deepcopy(_sub_state(state, name)) for name in picked}
        self._picked = picked
        self.sources = {name: state.branches[name].inds[0] & mask for name, mask in picked.items()}
        self._others = {name: inds[0] & ~self._mask(picked, name) for name, (_, inds) in self._old.items()}
        self._live = [(c, c.data, c.data.arr) for c in containers]

        done = []
        try:
            for w, name in self._each(self.sources):
                self._change(+1, w, name, state, self.sources)
                done.append((w, name))
            self._base = containers.snapshot_linear_data_arr()
        except BaseException:
            for w, name in done:
                self._change(-1, w, name, state, self.sources)
            raise
        work.own = self
        self._untouched = {w for w in range(len(containers)) if any(mask[w].any() for mask in self.sources.values())}
        containers.on_change = self._watch
        for w, container in enumerate(containers):
            container.on_change = partial(self._watch, w)
        self.model = _with_own_sources(self.model, {name: mask.copy() for name, mask in self.sources.items()})
        return self

    def __exit__(self, kind, error, traceback):
        if self._residual == "full":
            if kind is None and residual_check_enabled():
                check_residual(self._containers, self.state)
            return
        self._containers.on_change = None
        for container, _, _ in self._live:
            container.on_change = None
        try:
            if kind is None:
                self._finish()
            else:
                self._restore()
        finally:
            _open_work(self._containers).own = None
            self._base = self._live = self._old = self._old_sub_states = None
        if kind is None and residual_check_enabled():
            check_residual(self._containers, self.state)

    # -- inside -----------------------------------------------------------------

    def _watch(self, w, sign):
        """Called before your code adds or subtracts a signal: does it put back what is there already?

        At the start of the block all sources of the operator are in the residual. So if the first
        thing that happens to the residual of a walker is that something is added, nothing had been
        taken out before, and that source is in it twice.
        """
        warned = _open_work(self._containers).warned
        if w in self._untouched and sign > 0 and self._name not in warned:
            warned.add(self._name)
            logger.warning(
                "%r adds a template to the residual before it has subtracted one. Its own sources are in the "
                "residual already: lisatools has put them back. If this is one of them, it is there twice now, and "
                "the operator accepts and rejects the wrong steps, although the residual is right afterwards. "
                'Delete the line that puts it back, or pass residual="full".', self._name)
        self._untouched.discard(w)

    def _ask(self, state) -> dict:
        """``{branch: boolean array [walker, slot]}``: the sources that the operator wants to have."""
        residual = self._residual
        if not callable(residual):
            answer = {name: None for name in residual}
        else:
            answer = residual(state)
            if not isinstance(answer, Mapping):
                if self._branch is None:
                    raise ValueError(
                        f"{self._name!r}: the function that picks the sources has to return "
                        "{branch: boolean array}, because the operator has no branch of its own.")
                answer = {self._branch: answer}
        out = {}
        for name, mask in answer.items():
            if name not in state.branches:
                raise ValueError(f"{self._name!r} asks for the sources of {name!r}. This fit has the "
                                 f"branches {list(state.branches)}.")
            why = _why_not(self._containers, state, name)
            if why is not None:
                raise ValueError(
                    f"{self._name!r} cannot be handed the sources of {name!r}: this branch {why}. Pass "
                    'residual="full" and subtract and add its templates in your function.')
            _check_walkers(self._containers, state, name)
            inds = state.branches[name].inds
            if mask is None:
                out[name] = np.ones(inds.shape[1:], dtype=bool)
                continue
            mask = np.asarray(asnumpy(mask))
            if mask.shape == inds.shape:
                mask = mask[0]  # the residual belongs to the cold chain
            if mask.shape != inds.shape[1:] or mask.dtype != bool:
                raise ValueError(
                    f"{self._name!r}: the function that picks the sources has to return True and False for "
                    f"every walker and source of {name!r}, an array like state.branches[{name!r}].inds "
                    f"with the shape {inds.shape} or {inds.shape[1:]}. It returned {mask.dtype} with the "
                    f"shape {mask.shape}.")
            out[name] = mask.copy()
        return out

    def _mask(self, masks, name):
        """``masks[name]``, or all ``False`` for a branch that is not in it."""
        return masks[name] if name in masks else np.zeros(self._old[name][1].shape[1:], dtype=bool)

    def _each(self, sources):
        return [(w, name) for w in range(len(self._containers)) for name in sources]

    def _change(self, sign, w, name, state, sources):
        """Add the templates of ``sources`` with the parameters in ``state`` to a residual."""
        view = BranchView(self._containers, state, name)
        found = view._find(w, np.flatnonzero(sources[name][w]))
        if self._keep:
            _open_work(self._containers).templates[name, w] = found
        view._change_residual(sign, w, found[1])

    def _write(self, state, sources):
        """The residuals: those of the start of the block, minus the templates of ``sources``."""
        for container, signal, arr in self._live:  # your code may have put other objects there
            container.data, signal.arr = signal, arr
        self._containers.restore_linear_data_arr(self._base)
        for w, name in self._each(sources):
            self._change(-1, w, name, state, sources)

    def _restore(self):
        """Residuals and parameters as they were before the block."""
        self._put_back(self._start, slice(None))
        self._write(self._start, self.sources)

    def _finish(self):
        """Check what comes out of the block, and make the residuals that match it."""
        try:
            self._let_the_sub_states_follow()
            again = self._ask(self.state)
            sources, drifted = {}, np.zeros(len(self._containers), dtype=bool)
            for name, branch in self.state.branches.items():
                start = tuple(a[0] for a in self._old[name])
                subtract, differs = settle(name, start, (branch.coords[0], branch.inds[0]),
                                           self._mask(self._picked, name), self._mask(again, name))
                if name in self._picked:
                    sources[name] = subtract
                elif subtract.any():
                    raise _NotAskedFor(f"your operator added a source to {name!r}, which it did not ask for.")
                drifted |= differs
            if callable(self._residual) and self._drift == "undo":
                self._undo(np.flatnonzero(drifted), sources)
            self._write(self.state, sources)
        except _NotAskedFor as error:
            self._restore()
            raise ValueError(
                f"{self._name!r}: {error} The residual would not match the parameters. Ask for this source, "
                'too (residual=["line", ...], or in your function that picks the sources), or pass '
                'residual="full" and do the bookkeeping in your operator.') from None
        except BaseException:
            self._restore()
            raise

    def _undo(self, walkers, sources):
        """Undo the step of ``walkers``: from where they are now, other sources would be picked."""
        self._put_back(self.state, walkers)
        for name in sources:
            sources[name][walkers] = self.sources[name][walkers]
        if self.accepted is not None and len(walkers):
            self.accepted = np.array(self.accepted)
            self.accepted[:, walkers] = 0
        tallies = _open_work(self._containers).undone
        undone, steps, report = tallies.get(self._name, (0, 0, 100))
        undone, steps = undone + len(walkers), steps + len(self._containers)
        if steps >= report:
            report = 2 * steps
            if undone > 0.03 * steps:
                logger.info(
                    "%r: %d of %d steps were undone, because another selection of sources would be made "
                    "where they ended. Reject every inner step that takes a source out of your "
                    "selection or another one into it. Then none is undone.", self._name, undone, steps)
        tallies[self._name] = undone, steps, report

    def _put_back(self, state, walkers):
        """The old parameters of ``walkers`` at every temperature."""
        for name, (coords, inds) in self._old.items():
            branch = state.branches[name]
            branch.coords[:, walkers], branch.inds[:, walkers] = coords[:, walkers], inds[:, walkers]
        for name, values in self._old_values.items():
            getattr(state, name)[:, walkers] = values[:, walkers]
        for name, old in self._old_sub_states.items():
            if old is not None and _sub_state(state, name) is not None:
                for what, axis in old.walker_axes.items():
                    if getattr(old, what, None) is not None:
                        now = getattr(_sub_state(state, name), what)
                        np.moveaxis(now, axis, 0)[walkers] = np.moveaxis(getattr(old, what), axis, 0)[walkers]

    def _let_the_sub_states_follow(self):
        """Write changed parameters into the cold row of the sub-state, which has to be the same."""
        for name, old in self._old_sub_states.items():
            sub_state, branch = _sub_state(self.state, name), self.state.branches[name]
            if old is None or sub_state is None:
                continue
            if np.array_equal(sub_state.inds[0], old.inds[0]) and np.array_equal(
                    sub_state.coords[0][old.inds[0]], old.coords[0][old.inds[0]]):
                sub_state.pull_cold_row(self.state, name)
            else:  # it was changed, too
                sub_state.check_cold_row(self.state, name)
            (coords, inds) = self._old[name]
            _forget_inner_products(sub_state, (branch.inds[0] != inds[0])
                                   | np.any(branch.coords[0] != coords[0], axis=-1))


def _with_own_sources(model, sources):
    """A copy of ``model`` with the field ``own_sources``."""
    if hasattr(model, "_replace"):
        return model._replace(own_sources=sources)
    model = _copy.copy(model)
    model.own_sources = sources
    return model


def residual_check_enabled() -> bool:
    """Whether the residuals are computed again after every function operator, to compare (``GF_RESIDUAL_CHECK=1``)."""
    return os.environ.get("GF_RESIDUAL_CHECK", "0") == "1"


def check_residual(containers, state) -> None:
    """Compare every residual with the data minus the templates of all sources in ``state``.

    Slow: it builds every template. ``GF_RESIDUAL_CHECK=1`` calls it after every function
    operator. It says nothing when the templates of a branch cannot be built here, and a signal that
    you have subtracted by hand counts as a difference.

    Raises:
        ValueError: A residual differs by more than 1e-8 of the largest number in the data.
    """
    names = [name for name, b in state.branches.items() if name not in NOISE_BRANCHES and b.inds[0].any()]
    unknown = [name for name in names if _why_not(containers, state, name) is not None]
    if unknown:
        logger.warning("The residuals cannot be checked: the templates of %s cannot be built here.",
                       ", ".join(unknown))
        return
    xp, data = containers.xp, containers.input_data_residual_array
    for w in range(len(containers)):
        views = [BranchView(containers, state, name) for name in names]
        with views[0]._device(w) if views else device_context(xp, None):
            live = containers[w].data
            expected = type(live)(to_current_device(xp, data.arr).copy(), live.settings)
            largest = float(xp.max(xp.abs(expected.arr)))
            for view in views:
                slots = np.flatnonzero(state.branches[view.branch].inds[0, w])
                if len(slots):
                    expected.add_signal(view._template(w, slots), sign=-1)
            off = float(xp.max(xp.abs(live.arr - expected.arr)))
        if not off <= 1e-8 * largest:
            raise ValueError(
                f"The residual of walker {w} does not match the parameters: it differs from the data minus "
                f"all templates by {off:.3g}, and the largest number in the data is {largest:.3g}. "
                "A signal that was subtracted by hand counts, too (GF_RESIDUAL_CHECK=1).")

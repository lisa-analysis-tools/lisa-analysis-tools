"""Your own sources in a running fit: :func:`branch_view` and :class:`OwnResidual`.

Every walker has a residual: the data minus the templates of all sources. It is what the operators share, and
the parameters in the state are the only record of a source. Whoever samples a source works on
the residual in which this source is still present, and has to leave behind a residual that matches the new
parameters. So its template is built from the newest parameters, put back, and the new one is subtracted. There are two
tools for this bookkeeping.

:func:`branch_view` puts back one source, or one branch, of one walker at a time. All others stay subtracted, and
their templates are not needed. It works in an operator and in the loop over ``fit.sample()``::

    def my_operator(model, state):
        view = branch_view(model, state, "mine")
        for w in view.walkers:
            for i, old in enumerate(view.coords(w)):
                with view.conditional_residual(w, source=i) as residual:
                    new = other_code.step(residual, view.noise(w), old)
                    view.commit(w, new, source=i)
        return state, None

:class:`OwnResidual` puts back several sources at the same time, for the whole call of an operator that changes
them together: ``fit.add_operator(my_operator, residual=["mine", "other"])``, and
:meth:`GlobalFitOperator.own_residual <lisatools.globalfit.moves.globalfitmove.GlobalFitOperator.own_residual>`.
"""

from __future__ import annotations

import copy as _copy
import logging
from collections.abc import Mapping
from contextlib import contextmanager
from functools import partial
from types import SimpleNamespace

import numpy as np

from ..utils.device import device_context, to_current_device
from ..utils.env_register import read_env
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
    kind = (getattr(state, "sub_state_bases", None) or {}).get(branch) if sub_state is None else type(sub_state)
    if isinstance(kind, type) and issubclass(kind, GBState):  # on a rank the sub-state itself may not be there
        return (f"holds galactic binaries ({kind.__name__}), which only their own operators "
                "can change so far")
    if branch in NOISE_BRANCHES:
        return "describes the noise and has no template"
    if branch not in containers[0].model_names:
        return ("has no signal_gen, so its templates cannot be built here. Give one to "
                "fit.add_branch(..., signal_gen=...)")
    if isinstance(sub_state, PerLeafLadderState) and not sub_state.tempered_initialized:
        return f"has a {type(sub_state).__name__} without parameters"
    return None


def can_be_built(containers, branch) -> bool:
    """Whether this process can make the templates of ``branch`` from its parameters.

    It is enough to compare a residual with the parameters. Not for a view, which also changes them: those of
    galactic binaries belong to their own operators (:func:`_why_not`).
    """
    return branch in containers[0].model_names


def _check_walkers(containers, state, branch):
    nwalkers = state.branches[branch].coords.shape[1]
    if len(containers) != nwalkers:
        raise RuntimeError(
            f"This process holds the residuals of {len(containers)} of {nwalkers} walkers. "
            "Under several MPI ranks a view needs an operator that runs on every rank, as a function "
            'does unless it was added with on="head".'
        )


def _open_work(containers):
    """What is out of the model of the walkers at this moment, noted on their container array.

    ``own``: the :class:`OwnResidual` that is open. ``out``: ``{walker: {branch: boolean array over the
    slots}}``, what open views have left out. ``changes``: what they did to the residual for it. ``templates``: ``{(branch, walker): (what it
    was built for, template)}``, the last ones that an :class:`OwnResidual` used. ``undone``:
    ``{operator: (undone steps, steps, when to speak about it)}``. ``warned``: the operators that
    have been told of sources that are in the residual twice. ``had``: ``{(operator,
    function that picks): {branch: (who, boolean array)}}``, the sources that each operator had at the end
    of its last call (``stay_open``). ``had_then``: the same from before a restart, see :func:`take_back_had`.
    """
    return vars(containers).setdefault("_open_work", SimpleNamespace(
        own=None, out={}, changes={}, templates={}, undone={}, warned=set(), had={}, had_then={}))


def _in_words(picks):
    """A name for a function that picks sources, the same one in the next process."""
    words = repr(picks)
    return getattr(picks, "__qualname__", type(picks).__qualname__) if " at 0x" in words else words


def had_for_restart(containers):
    """The sources that the operators with ``stay_open`` have had, for the store.

    Returns:
        dict: ``{number: {"operator", "picks", "sources": {branch: boolean array [walker, slot]}}}``. Two functions
        of one operator with the same name are left out: after a restart nobody could tell which is which.
    """
    had = [(name, _in_words(picks), sources) for (name, picks), sources in _open_work(containers).had.items()]
    names = [entry[:2] for entry in had]
    return {str(i): {"operator": name, "picks": words,
                     "sources": {branch: mask & (who >= 0) for branch, (who, mask) in sources.items()}}
            for i, (name, words, sources) in enumerate(had) if names.count((name, words)) == 1}


def take_back_had(containers, kept):
    """The counterpart of :func:`had_for_restart`, before the first step."""
    _open_work(containers).had_then = {
        (entry["operator"], entry["picks"]): {
            branch: (np.broadcast_to(np.arange(mask.shape[1]), mask.shape), mask)
            for branch, mask in entry["sources"].items()} for entry in kept.values()}


def _who(state, branch):
    """``[walker, slot]``: a number that stays with a source of the cold chain, -1 where there is none.

    It is the slot, as long as the slot is in use at every call. Galactic binaries change their slots and
    have a number of their own.
    """
    alive = state.branches[branch].inds[0]
    sub_state = (getattr(state, "sub_states", None) or {}).get(branch)
    if isinstance(sub_state, GBState):
        return np.where(alive, sub_state.ensure_source_uid()[0], -1)
    return np.where(alive, np.arange(alive.shape[1]), -1)


def branch_view(model, state, branch: str) -> "BranchView":
    """The view of one branch, for the length of one call of your sampler.

    It works for a branch with a ``signal_gen`` that takes the sampled parameters of one
    source, as in ``fit.add_branch(name, ndim=..., priors=..., signal_gen=...)``, with or
    without a sub-state of your own, and for the ready-made massive black holes, EMRIs and
    stellar-mass binaries. In a run on one process it works everywhere. Under
    several MPI ranks it works in an operator that runs on every rank, as functions do, on the
    walkers of that rank.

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
        RuntimeError: The state has more walkers than this process has residuals: an
            operator that runs on the first of several MPI ranks only.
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
    def conditional_residual(self, w: int, source: int = None, copy: bool = False):
        """The data minus every source except this branch, or except one source of it.

        It is what this branch, or this source, has to explain. For the ``with`` block, the templates
        are added back to the live residual of walker ``w``, which is a
        :class:`~lisatools.domains.DomainBase` signal. At the end of the
        block, also when your code raises, they are subtracted again: the old ones, or those of
        the last :meth:`commit`. Do not change the live residual yourself.

        For a branch with several sources that you change one after the other, name the ``source``.
        Then only its own template is built and put back, and the others stay subtracted.

        Args:
            w: Walker.
            source: Which source, a row of :meth:`coords`. Default: all sources of the branch.
            copy: Give a copy in host memory instead, which you may keep and change.
        """
        if copy:
            with self.conditional_residual(w, source) as live:
                own = live.with_backend("cpu")
                if own is live:
                    own = type(live)(live.arr.copy(), live.settings)
            yield own
            return
        work = _open_work(self._containers)
        before = work.out.get(w)
        out, changes = self._leave_out(w, self._scope(w, source), before)
        for change in changes:
            self._change_residual(change.sign, w, change.built[1])
        work.out[w] = out
        work.changes[w] = work.changes.get(w, []) + changes
        try:
            yield self._containers[w].data
        finally:
            if before is None:
                del work.out[w], work.changes[w]
            else:
                work.out[w], work.changes[w] = before, work.changes[w][:-len(changes)]
            for change in reversed(changes):
                self._change_residual(-change.sign, w, change.built[1])

    def log_like(self, w: int, coords, source: int = None) -> float:
        """The log-likelihood that walker ``w`` would have with ``coords``; changes nothing.

        Faster inside ``with view.conditional_residual(w)``, which spares the rebuilding of
        the present template. ``-inf`` where the template function raises
        :class:`~lisatools.utils.exceptions.WaveformDomainError`.

        Args:
            w: Walker.
            coords: The parameters of all sources of the branch, one row per source, or those of
                the one ``source``.
            source: Which source, a row of :meth:`coords`. Default: all sources of the branch.
        """
        with self.conditional_residual(w, source):
            rows = self._rows(coords, source)
            try:
                template = self._find(w, self._slots(w, len(rows), source), rows)[1]
            except WaveformDomainError:
                return -np.inf
            self._change_residual(-1, w, template)
            try:
                with self._device(w):
                    return float(self._containers[w].likelihood(complex=False))
            finally:
                self._change_residual(+1, w, template)

    def commit(self, w: int, new_coords, source: int = None) -> None:
        """Give walker ``w`` new parameters and subtract the new templates from its residual.

        Writes the coordinates and the ``inds`` of the cold chain, also in the branch's
        sub-state when it has one. Inside ``with view.conditional_residual(w)`` the residual stays
        without these sources until the end of the block. The log-likelihood follows from the
        residual after the operator, or at the next iteration of the loop.

        Args:
            w: Walker.
            new_coords: One row per source, shape ``(sources, ndim)``, or ``(ndim,)`` for a
                single one. The number of sources may differ from before.
            source: Change this source only, a row of :meth:`coords`. Default: all sources of the branch.
        """
        rows = self._rows(new_coords, source)
        slots = self._slots(w, len(rows), source)
        work = _open_work(self._containers)
        new = self._find(w, slots, rows)  # before any change, because it may raise
        with self.conditional_residual(w, source):
            self._built = new
            if source is None and (self.branch, w) in work.templates:
                work.templates[self.branch, w] = new
            sub_state = _sub_state(self._state, self.branch)
            target = self._state.branches[self.branch] if sub_state is None else sub_state
            if source is None:
                target.inds[0, w] = False
                target.inds[0, w, slots] = True
            target.coords[0, w, slots] = rows
            if sub_state is not None:
                sub_state.sync_cold_row(self._state, self.branch)
                _forget_inner_products(sub_state, (w, slots))
            for change in work.changes[w]:
                if change.branch == self.branch:  # the new ones are subtracted at the end of the block
                    change.built = self._find(w, self._alive(w, change.scope))

    # -- inside -----------------------------------------------------------------

    def _rows(self, coords, source=None) -> np.ndarray:
        """``coords`` as ``(sources, ndim)``; raises ``ValueError`` when they do not fit."""
        nleaves_max, ndim = self._state.branches[self.branch].coords.shape[-2:]
        rows = np.atleast_2d(np.array(coords, dtype=float))
        if rows.size == 0:
            rows = rows.reshape(0, ndim)
        most = nleaves_max if source is None else 1
        if rows.ndim != 2 or rows.shape[1] != ndim or len(rows) > most or (source is not None and len(rows) == 0):
            raise ValueError(
                f"Branch {self.branch!r} takes at most {most} source(s) of {ndim} "
                f"parameter(s)" + (" here" if source is not None else "")
                + f"; got an array of shape {np.shape(coords)}."
            )
        return rows

    def _alive(self, w: int, scope=True) -> np.ndarray:
        """The slots that are in use, of those in ``scope`` (a boolean array over the slots)."""
        return np.flatnonzero(self._state.branches[self.branch].inds[0, w] & scope)

    def _slots(self, w: int, number: int, source=None) -> np.ndarray:
        """The slots that ``number`` sources get (those in use, if it is their number), or that of ``source``."""
        slots = self._alive(w)
        if source is None:
            return slots if len(slots) == number else np.arange(number)
        if not 0 <= source < len(slots):
            raise IndexError(f"Walker {w} has {len(slots)} source(s) in {self.branch!r}, so there is no source {source}.")
        return slots[source:source + 1]

    def _scope(self, w: int, source=None) -> np.ndarray:
        """The slots of the branch, or of one ``source``, as a boolean array."""
        scope = np.ones(self._state.branches[self.branch].inds.shape[-1], dtype=bool)
        if source is not None:
            slot = self._slots(w, 1, source)
            scope[:] = False
            scope[slot] = True
        return scope

    def _leave_out(self, w: int, scope: np.ndarray, out):
        """What to do with the residual, so that the sources in ``scope`` are out of the model.

        ``out`` is what is out of it already, by views that are open: ``{branch: scope}``, or ``None`` if there
        are none. Those stay out, and everything else is in the model: also the sources that an operator
        has been handed (:class:`OwnResidual`), for as long as the first view is open. Returns the new
        ``out`` and the changes.
        """
        work, changes = _open_work(self._containers), []
        if out is None:
            out = {}
            for name in (() if work.own is None else work.own.sources):
                mine = ~work.own._others[name][w]
                if name == self.branch:
                    out[name] = mine & scope
                    changes.append(self._change(-1, w, mine & ~scope))
                else:
                    changes.append(BranchView(self._containers, self._state, name)._change(-1, w, mine))
        before = out.get(self.branch, np.zeros_like(scope))
        changes.append(self._change(+1, w, scope & ~before))
        return {**out, self.branch: scope | before}, changes

    def _change(self, sign: int, w: int, scope: np.ndarray):
        return SimpleNamespace(sign=sign, branch=self.branch, scope=scope, built=self._find(w, self._alive(w, scope)))

    def _device(self, w: int):
        """Context in which the arrays of walker ``w`` are made."""
        c = self._containers
        return device_context(c.xp, None if c.gpus is None else c.gpu_map[w])

    def _find(self, w: int, slots: np.ndarray, rows: np.ndarray = None):
        """Sum of the templates of the sources in ``slots``, in the domain of the data.

        ``rows`` are their parameters, by default those of the state. Returns ``(what it was built for,
        template)``, the template ``None`` without sources. It is built only if there is none for these parameters.
        """
        if rows is None:
            rows = self._state.branches[self.branch].coords[0, w][slots]
        made_for = self.branch, w, slots.tobytes(), rows.tobytes()
        if len(rows) == 0:
            return made_for, None
        work = _open_work(self._containers)
        for found in (self._built, work.templates.get((self.branch, w)), *(c.built for c in work.changes.get(w, []))):
            if found is not None and found[0] == made_for:
                return found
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
            'The other values are "full" (data minus everything, the default), "own", or a function of the state.')
    names = list(residual) if isinstance(residual, (list, tuple, set)) else []
    if not names or not all(isinstance(name, str) for name in names):
        raise ValueError(
            f"residual={residual!r} is not a list of names of branches. Write \"full\" (data minus everything, the "
            'default), "own", a list like ["line", "mbh"], or a function of the state that picks the sources.')
    return list(dict.fromkeys(names))


class NotAskedFor(ValueError):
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
            text += " It is in your selection now, and was not when the call began."
        raise NotAskedFor(text)
    return inds & ~others, np.any((inds & ~again) != others, axis=-1)


class OwnResidual:
    """The residuals with several of an operator's sources back in them, for the length of one call.

    It is for an operator that changes these sources together. For one source at a time use
    :func:`branch_view`, which builds no template of the others.

    ``with OwnResidual(...)``: lisatools adds the templates of these sources to the residual of every
    walker. Inside the block the residual is yours to change. At the end of the block it is computed
    again: what it was at the start of the block, minus the templates of the parameters that are in
    :attr:`state` then. So you change parameters, and nothing else has to be right.

    You rarely write this block yourself. ``fit.add_operator(my_operator, residual=...)`` calls your function or class
    inside of it (:class:`~lisatools.globalfit.moves.functionmove.FunctionOperator`), and
    :meth:`GlobalFitOperator.own_residual <lisatools.globalfit.moves.globalfitmove.GlobalFitOperator.own_residual>`
    opens one for a part of ``propose``.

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
        stay_open (bool): For a function that picks sources: hand over again every source that the operator
            has had with this function, wherever it is now. So pass the same function object every time. Default:
            what the attribute ``stay_open`` of the function says, else ``False``.
        keep_templates (bool): Keep the last template of each walker and branch for the next call.
            It saves one template per walker when no one else has changed the parameters, and costs
            the memory of one residual per walker and branch.
        name (str): Name of the operator, for messages.
        owner: The operator.

    Attributes:
        model: The model to use inside: a copy whose ``own_sources`` is :attr:`sources`.
        sources (dict): ``{branch: boolean array (walkers, sources)}``: what was left in. After the block:
            the operator's sources then, those that were born included.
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

    def __init__(self, model, state, residual, *, branch=None, drift="keep", stay_open=None,
                 keep_templates=True, name="operator", owner=None):
        residual = check_residual_option(residual, drift)
        if isinstance(residual, str) and residual == "own":
            if branch is None:
                raise ValueError(
                    f'{name!r} has no branch, so residual="own" does not know its sources. Give a branch=, or the '
                    "names of the branches: residual=[...].")
            residual = [branch]
        self.model, self.state, self.accepted, self.sources = model, state, None, {}
        self._residual, self._branch, self._name, self._owner = residual, branch, name, owner
        self._drift, self._keep = drift, keep_templates
        self._stay_open = callable(residual) and (
            getattr(residual, "stay_open", False) if stay_open is None else stay_open)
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
        self._same = None
        if work.own is not None and work.own._owner is getattr(self._owner, "gf_service", self):
            self._check_the_same(work.own, state)
            self._same = work.own
            return work.own
        if work.own is not None or work.out:
            raise RuntimeError(
                f"{self._name!r} was called inside another operator, or inside a view, that has its "
                "sources in the residual. Call them one after the other.")
        picked = self._with_those_of_before(self._ask(state), state)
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
            if kind is None:
                self._check_numbers()
            return
        if self._same is not None:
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
        if kind is None:
            self._check_numbers()

    # -- inside -----------------------------------------------------------------

    def _check_numbers(self):
        allowed = allowed_difference()
        if allowed is not None:
            check_residual(self._containers, self.state, allowed)

    def _check_the_same(self, outer, state):
        """An operator opens the block itself, and lisatools has done it before the call."""
        mine = self._ask(state)
        if self._residual is not outer._residual and (
                set(mine) != set(outer._picked)
                or not all(np.array_equal(mask, outer._picked[name]) for name, mask in mine.items())):
            raise RuntimeError(
                f"{self._name!r} opens own_residual(...) for other sources than those that lisatools has put into the "
                f"residual before the call: {outer._residual}. Delete the block, or leave residual= out of "
                "fit.add_operator and keep the block.")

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
                "Delete the line that puts it back, or leave residual= out of fit.add_operator.", self._name)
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
                    'residual="full" (the default), and add and subtract its templates in your operator.')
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

    def _with_those_of_before(self, picked, state):
        """Add the sources that the operator had at the end of its last call, with ``stay_open``."""
        if self._stay_open:
            work, key = _open_work(self._containers), (self._name, self._residual)
            had_before = work.had[key] if key in work.had else work.had_then.get(
                (self._name, _in_words(self._residual)), {})
            for name, (before, had) in had_before.items():
                now = _who(state, name)
                mask = picked.setdefault(name, np.zeros(now.shape, dtype=bool))
                for w in range(len(now)):
                    mask[w] |= (now[w] >= 0) & np.isin(now[w], before[w][had[w]])
        return picked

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
            again = self._with_those_of_before(self._ask(self.state), self.state)
            sources, drifted = {}, np.zeros(len(self._containers), dtype=bool)
            for name, branch in self.state.branches.items():
                start = tuple(a[0] for a in self._old[name])
                subtract, differs = settle(name, start, (branch.coords[0], branch.inds[0]),
                                           self._mask(self._picked, name), self._mask(again, name))
                if name in self._picked:
                    sources[name] = subtract
                elif subtract.any():
                    raise NotAskedFor(f"your operator added a source to {name!r}, which it did not ask for.")
                drifted |= differs
            if callable(self._residual) and self._drift == "undo":
                self._undo(np.flatnonzero(drifted), sources)
            self._write(self.state, sources)
            self.sources = sources
            if self._stay_open:
                _open_work(self._containers).had[self._name, self._residual] = {
                    name: (_who(self.state, name), mask) for name, mask in sources.items()}
        except NotAskedFor as error:
            self._restore()
            raise NotAskedFor(
                f"{self._name!r}: {error} model.own_sources says which ones are yours. The residual would not "
                'match the parameters. Ask for this source, too (residual=["line", ...], or in your function that '
                'picks the sources), or pass residual="full" and do the bookkeeping in your operator.') from None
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


def residuals_differ(containers, residuals) -> bool:
    """Whether the residuals are others than ``residuals``, a snapshot, by more than rounding errors."""
    xp, gpus = containers.xp, containers.gpus
    for i, (now, before) in enumerate(zip(containers.linear_data_arr, residuals)):
        with device_context(xp, None if gpus is None else int(gpus[i])):
            if now.size and not bool(xp.abs(now - before).max() <= 1e-9 * xp.abs(before).max()):
                return True
    return False


def allowed_difference():
    """How much a residual may differ from the parameters (``GF_RESIDUAL_CHECK``), ``None`` for no check.

    ``0``, the default: no check. ``1``: 1e-8 of the largest number in the data. Another number: this fraction.
    """
    allowed = float(read_env("GF_RESIDUAL_CHECK") or 0)
    return None if allowed <= 0 else 1e-8 if allowed == 1 else allowed


def check_residual(containers, state, allowed: float = 1e-8, first_walker: int = 0) -> None:
    """Compare every residual with the data minus the templates of all sources in ``state``.

    Slow: it builds every template. ``GF_RESIDUAL_CHECK=1`` calls it after every function
    operator, and :mod:`lisatools.globalfit.check` after every operator. It says nothing when the templates of a
    branch cannot be built here (galactic binaries in ``all_sources``), and a signal that
    you have subtracted by hand counts as a difference.

    The ready-made operators of black holes subtract templates that are made in a faster way, and slightly
    different. Beside them, allow for it: ``GF_RESIDUAL_CHECK=1e-5``.

    Args:
        containers: The containers of a run.
        state (GFState): The state.
        allowed: The difference that is allowed, as a fraction of the largest number in the data or a template.
        first_walker: The number of the first walker of this process, for the message.

    Raises:
        ValueError: A residual differs by more.
    """
    names = [name for name, b in state.branches.items() if name not in NOISE_BRANCHES and b.inds[0].any()]
    unknown = [name for name in names if not can_be_built(containers, name)]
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
                template = view._find(w, view._alive(w))[1]
                if template is not None:
                    expected.add_signal(template, sign=-1)
                    largest = max(largest, float(xp.max(xp.abs(template.arr))))  # the data of a test may be zero
            off = float(xp.max(xp.abs(live.arr - expected.arr)))
        if not off <= allowed * largest:
            raise ValueError(
                f"The residual of walker {first_walker + w} does not match the parameters: it differs from the data "
                f"minus all templates by {off:.3g}, and the largest number in them is {largest:.3g}. "
                "A signal that was subtracted by hand counts, too. To allow more: GF_RESIDUAL_CHECK=1e-5.")

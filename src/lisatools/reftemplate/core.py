"""Templates rebuilt as "reference template + correction", with the fallback always at hand.

A proposal's tracks enter only through ``zeta = E exp(i (Psi - Psi0))``, its envelope relative to
the reference's carrier, at nodes the correction backend chooses once per reference. A row is
heterodyned when its tracks are complete, finite and cover what the backend needs, when
``zeta / zeta0`` turns slowly between nodes (the drift) and when its template comes out finite;
every other row comes from the fallback.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..utils.utility import asnumpy, get_array_module

__all__ = ["NodeValues", "Correction", "HeterodynedTemplate"]


@dataclass
class NodeValues:
    """A proposal's tracks relative to the reference, at the nodes (double precision).

    Rows that are not ``ok`` hold zeros, so nothing that is not finite reaches a backend.
    """

    #: ``(R, C, nch, K)`` complex128: ``zeta - zeta0``.
    dz: Any
    #: ``(R, C, nch or 1, K)`` float64: ``Psi - Psi0``.
    dpsi: Any
    #: ``(R,)`` host bool: the row can be heterodyned (before the drift test).
    ok: np.ndarray
    #: ``(R,)`` host str: the first rule the row fails (``"tracks"``, ``"components"``,
    #: ``"span"``, ``"limit"``, ``"not finite"``), ``""`` where ``ok``.
    reason: Any = None


class Correction(ABC):
    """Shared base of the correction backends: reference values at the nodes, and the validity
    rule of a proposal (:meth:`relative_envelope`, :meth:`drift`).

    A backend implements :meth:`_prepare` and :meth:`delta`, and may implement :meth:`_anchor`.
    ``_prepare`` returns the host nodes ``(K,)`` and sets ``self._pairs`` ``(P, 2)`` int (node
    pairs over which the drift is measured), ``self._need`` (an interval the proposal's tracks
    must cover) and ``self._limit`` (an interval the proposal's signal must stay in), each
    ``(t_lo, t_hi)``. A backend that holds reference state of its own extends
    :meth:`_forget_reference`.

    Args:
        precision: ``"single"`` or ``"double"``, for what the backend builds from the reference
            (tables, coefficients); the correction it returns may stay double
            (:class:`SegmentTables`).
        signal_floor: An entry counts in the drift where ``|E0|`` exceeds this fraction of the
            largest ``|E0|`` at the two nodes of a pair.
        xp: Array module (``numpy`` or ``cupy``).
    """

    def __init__(self, precision: str = "single", signal_floor: float = 1e-2, xp=np):
        if precision not in ("single", "double"):
            raise ValueError(f"precision must be 'single' or 'double', got {precision!r}.")
        self.precision = precision
        self.signal_floor = float(signal_floor)
        self.xp = xp
        self.nodes = None  # (K,) host float64, set by set_reference
        self.E0 = None  # (C, nch, K) complex128: the reference's envelope at the nodes
        self.Psi0 = None  # (C, nch or 1, K) float64: the reference's carrier at the nodes
        self._pairs = self._need = self._limit = None  # set by _prepare

    def set_reference(self, tracks0, at_nodes) -> None:
        """Prepare the backend for the reference ``tracks0`` (answers at any time).

        ``at_nodes(nodes)`` returns the reference's tracks as a proposal's are made, so that
        ``zeta - zeta0`` is exactly zero at the reference.

        Raises:
            NotImplementedError: if ``_prepare`` did not set one of its hooks.
            ValueError: if the reference fails its own validity rule (not ok, not finite at the
                nodes, or outside the spans).

        On any error the backend is left without a reference (:meth:`_forget_reference`).
        """
        xp = self.xp
        self._forget_reference()  # a stale hook must not pass the check below
        try:
            nodes = np.asarray(self._prepare(tracks0), dtype=np.float64)
            hooks = ("_pairs", "_need", "_limit")
            missing = [name for name in hooks if getattr(self, name) is None]
            if missing:
                raise NotImplementedError(f"{type(self).__name__}._prepare did not set {missing}.")
            ref = at_nodes(nodes)
            self.nodes = nodes
            self.E0 = xp.asarray(ref.envelope(nodes)[0], dtype=xp.complex128)
            self.Psi0 = xp.asarray(ref.carrier(nodes)[0], dtype=xp.float64)
            reason = self.relative_envelope(ref).reason[0]  # its dz is exactly zero
            if reason:
                raise ValueError(
                    f"The reference fails its own validity rule ({reason}): its tracks are not "
                    "ok, not finite at the nodes, short of the span the backend needs or outside "
                    "its limit."
                )
            self._anchor(ref)
        except Exception:
            self._forget_reference()
            raise

    def _forget_reference(self) -> None:
        """Drop the reference: nodes, ``E0``, ``Psi0`` and the hooks. A backend that holds
        reference state extends it (calling ``super()``)."""
        self.nodes = self.E0 = self.Psi0 = None
        self._pairs = self._need = self._limit = None

    def relative_envelope(self, tracks) -> NodeValues:
        """``zeta - zeta0`` and ``Psi - Psi0`` of every row at the nodes, and which rows are ok."""
        xp = self.xp
        num = tracks.num_rows
        t_lo, t_hi = tracks.span()
        s_lo, s_hi = tracks.signal_span()
        same_components = tracks.num_components == self.E0.shape[0]
        rules = [  # in this order: a row's reason is the first rule it fails
            ("tracks", tracks.ok),
            ("components", np.full(num, same_components)),
            ("span", (t_lo <= self._need[0]) & (t_hi >= self._need[1])),
            ("limit", (s_lo >= self._limit[0]) & (s_hi <= self._limit[1])),
        ]
        if not same_components:  # cannot be compared with the reference at all
            reason = _first_failure(rules, num)
            return NodeValues(
                dz=xp.zeros((num, *self.E0.shape), dtype=xp.complex128),
                dpsi=xp.zeros((num, *self.Psi0.shape), dtype=xp.float64),
                ok=reason == "",
                reason=reason,
            )
        envelope = xp.asarray(tracks.envelope(self.nodes), dtype=xp.complex128)
        carrier = xp.asarray(tracks.carrier(self.nodes), dtype=xp.float64)
        finite = xp.isfinite(envelope).all(axis=(1, 2, 3))
        finite &= xp.isfinite(carrier).all(axis=(1, 2, 3))
        rules.append(("not finite", asnumpy(finite)))
        reason = _first_failure(rules, num)
        ok = reason == ""
        dpsi = carrier - self.Psi0
        dz = envelope * xp.exp(1j * dpsi) - self.E0
        keep = xp.asarray(ok)[:, None, None, None]
        return NodeValues(
            dz=xp.where(keep, dz, 0.0), dpsi=xp.where(keep, dpsi, 0.0), ok=ok, reason=reason
        )

    def drift(self, values: NodeValues) -> np.ndarray:
        """Largest change of ``arg(zeta / zeta0)`` over the node pairs, ``(R,)`` host [rad].

        The phase is the unwrapped carrier difference plus the wrapped phase of ``E conj(E0)``,
        so a whole number of cycles between two nodes is not mistaken for none. Only the
        (component, channel, pair) entries where both the reference and the proposal carry
        signal at both nodes count; rows not ok get ``inf``.
        """
        xp = self.xp
        first, second = (xp.asarray(self._pairs[:, k]) for k in (0, 1))
        envelope = (values.dz + self.E0) * xp.exp(-1j * values.dpsi)  # E
        phase = values.dpsi + xp.angle(envelope * xp.conj(self.E0))
        step = xp.abs(phase[..., second] - phase[..., first])  # (R, C, nch, P)
        level0, level = xp.abs(self.E0), xp.abs(envelope)
        peak = xp.maximum(level0[..., first], level0[..., second]).max(axis=(0, 1))  # (P,)
        floor = self.signal_floor * peak
        # a (near-)zero envelope has no phase; an amplitude going to zero is carried by dz
        carries = (xp.minimum(level0[..., first], level0[..., second]) > floor) & (
            xp.minimum(level[..., first], level[..., second]) > floor
        )  # (R, C, nch, P)
        largest = asnumpy(xp.where(carries, step, 0.0).max(axis=(1, 2, 3)))
        return np.where(values.ok, largest, np.inf)

    @abstractmethod
    def delta(self, values: NodeValues, tracks, rows):
        """``dh = h - h0`` of the rows ``rows``, ``(len(rows), nch, ...)`` with the tail of ``h0``.

        ``values`` and ``tracks`` hold all ``R`` rows of the call; ``rows`` (host int) selects
        the heterodyned ones. A row whose ``values.dz`` is zero must get an exact zero, so that
        the reference returns ``h0`` bit for bit.
        """

    @abstractmethod
    def _prepare(self, tracks0) -> np.ndarray:
        """Build what the backend needs from the reference; return the host nodes ``(K,)`` and
        set ``self._pairs``, ``self._need`` and ``self._limit``."""

    def _anchor(self, ref) -> None:
        """Called by :meth:`set_reference` once ``E0`` and ``Psi0`` are stored and the reference
        passed its rule; ``ref = at_nodes(nodes)``, the reference's tracks as a proposal's are
        made."""


class HeterodynedTemplate:
    """A template generator that answers as ``fallback`` does, heterodyning where it can.

    A row is heterodyned when its tracks are ok, its drift is at most ``max_drift`` and its
    template ``h0 + delta`` is finite: its other outputs are then the reference's. Every other row
    comes from ``fallback``, called once on those rows only; rows keep the caller's order.

    Args:
        fallback: ``fallback(*params, **kwargs) -> (template (B, nch, ...), *extras)``, each
            parameter a scalar or ``(B,)`` and each extra ``(B, ...)`` (start frequencies,
            times). It must put every batch on one fixed grid: the same template tail whatever
            the rows, and extras that do not depend on the row (heterodyned rows take the
            reference's). In a mixed batch it is called on the other rows only.
        tracks_of: ``tracks_of(params, nodes, **kwargs) -> CarrierTracks`` of the rows of
            ``params`` (a tuple); ``nodes=None`` asks for tracks that answer at any time.
        correction: A :class:`Correction` backend.
        max_drift: Largest drift of a heterodyned row [rad].
        row_keywords: Names of keyword parameters that follow the same row selection as
            positional parameters. All other keyword arguments are shared across rows.
    """

    def __init__(
        self, fallback, tracks_of, correction: Correction, max_drift: float = 0.6, *, row_keywords=()
    ):
        self._generator = fallback
        self.tracks_of = tracks_of
        self.correction = correction
        self.max_drift = float(max_drift)
        self._row_keywords = frozenset(row_keywords)
        self._reference = None  # fallback output of the reference: (h0, *extras), one row
        self.last_heterodyned = np.zeros(0, dtype=bool)
        self.last_drift = np.zeros(0)
        #: (B,) host str of the last call: "heterodyned", or why the row fell back ("tracks",
        #: "components", "span", "limit", "not finite" -- see NodeValues.reason -- or "drift";
        #: "not finite" also for a template h0 + delta that is not finite)
        self.last_reason = np.zeros(0, dtype=object)
        self.num_heterodyned = 0
        self.num_fallback = 0

    def set_reference(self, *params, **kwargs) -> None:
        """Make ``params`` (one row) the reference of every later call."""
        self._reference = None
        reference = tuple(self._generator(*params, **kwargs))
        if reference[0].shape[0] != 1:
            raise ValueError(f"The reference is one template, got {reference[0].shape[0]} rows.")
        self.correction.set_reference(
            self._reference_tracks(params, kwargs),
            lambda nodes: self.tracks_of(params, nodes, **kwargs),
        )
        self._reference = reference

    def _reference_tracks(self, params: tuple, kwargs: dict):
        """The reference's tracks at any time, ``tracks_of(params, None, **kwargs)``, asked once
        per :meth:`set_reference` before its tracks at the nodes. A subclass that reads what it
        needs of the reference from them extends it."""
        return self.tracks_of(params, None, **kwargs)

    def __call__(self, *params, **kwargs):
        """The templates of ``params``: the same tuple as ``fallback(*params, **kwargs)``."""
        if self._reference is None:
            raise RuntimeError("HeterodynedTemplate: call set_reference before asking templates.")
        row_keys = self._row_keywords.intersection(kwargs)
        num = max((int(np.size(p)) for p in params), default=1)
        tracks = self.tracks_of(params, self.correction.nodes, **kwargs)
        # A keyword can supply the batch when all positional arguments are shared.
        # An inactive keyword (e.g. MBHB ref_freq with a time reference) adds no rows.
        if num == 1 and tracks.num_rows != 1 and row_keys:
            num = max(int(np.size(kwargs[k])) for k in row_keys)
        values = self.correction.relative_envelope(tracks)
        drift = self.correction.drift(values)
        if drift.size != num:
            raise ValueError(f"tracks_of returned {drift.size} rows for a batch of {num}.")
        use = values.ok & (drift <= self.max_drift)
        reason = np.where(use, "heterodyned", np.where(values.ok, "drift", values.reason))
        rows = np.flatnonzero(use)
        if rows.size:
            heterodyned = self._heterodyned(values, tracks, rows)
            finite = _finite_rows(heterodyned[0])  # off the nodes, e.g. an exact segment
            if not finite.all():
                use[rows[~finite]], reason[rows[~finite]] = False, "not finite"
                rows, keep = rows[finite], np.flatnonzero(finite)
                heterodyned = tuple(a[get_array_module(a).asarray(keep)] for a in heterodyned)
        others = np.flatnonzero(~use)
        self.last_heterodyned, self.last_drift, self.last_reason = use, drift, reason
        self.num_heterodyned += rows.size
        self.num_fallback += others.size
        if rows.size == 0:
            return self._generator(*params, **kwargs)
        if others.size == 0:
            return heterodyned
        for key in row_keys:
            kwargs[key] = _take(kwargs[key], others, num)
        fallback = self._generator(*(_take(p, others, num) for p in params), **kwargs)
        return tuple(_merge(a, b, rows, others) for a, b in zip(heterodyned, fallback))

    def fallback(self, *params, **kwargs):
        """The fallback's templates of ``params``, always available."""
        return self._generator(*params, **kwargs)

    def _heterodyned(self, values: NodeValues, tracks, rows: np.ndarray) -> tuple:
        """``(h0 + delta, *extras of the reference)`` of the rows ``rows``."""
        h0, *extras = self._reference
        delta = self.correction.delta(values, tracks, rows)
        if delta.shape[1:] != h0.shape[1:]:
            raise ValueError(f"delta has shape {delta.shape[1:]} per row, h0 {h0.shape[1:]}.")
        repeated = (get_array_module(e).repeat(e, rows.size, axis=0) for e in extras)
        return (h0 + delta, *repeated)


def _finite_rows(x) -> np.ndarray:
    """``(R,)`` host bool: every value of row ``r`` of ``x`` ``(R, ...)`` is finite."""
    xp = get_array_module(x)
    return asnumpy(xp.isfinite(x).reshape(x.shape[0], -1).all(axis=1))


def _first_failure(rules, num: int) -> np.ndarray:
    """``(num,)`` host str: the name of the first rule each row fails, ``""`` where none.

    ``rules`` is a sequence of ``(name, passed)``, ``passed`` ``(num,)`` host bool.
    """
    reason = np.full(num, "", dtype=object)
    for name, passed in reversed(rules):  # the first rule is written last, so it wins
        reason[~np.asarray(passed, dtype=bool)] = name
    return reason


def _take(p, rows: np.ndarray, num: int):
    """Parameter ``p`` (a scalar, a list or ``(num,)``) on the batch rows ``rows``."""
    if isinstance(p, (list, tuple)):
        p = np.asarray(p)
    if np.ndim(p) == 0:  # the same for every row
        return p
    xp = get_array_module(p)
    return xp.broadcast_to(p, (num,))[xp.asarray(rows)]


def _merge(a, b, rows: np.ndarray, others: np.ndarray):
    """One output of the batch: ``a`` on the rows ``rows`` and ``b`` on the rows ``others``."""
    if a.shape[1:] != b.shape[1:]:  # assigning one into the other could broadcast silently
        raise ValueError(
            f"The fallback's rows have shape {b.shape[1:]}, the heterodyned rows {a.shape[1:]}: "
            "the fallback must put every batch on the same grid."
        )
    xp = get_array_module(b)
    out = xp.empty((rows.size + others.size, *b.shape[1:]), dtype=xp.result_type(a, b))
    out[xp.asarray(rows)] = a
    out[xp.asarray(others)] = b
    return out

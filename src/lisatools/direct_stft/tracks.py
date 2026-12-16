"""Tracks as piecewise cubics: the container, a flat evaluation, and what the planner reads.

Component ``k`` of a batch is ``z = c(t) exp(-1j phi(t))``: a slow complex envelope ``c`` (one per
channel) on a fast real carrier ``phi``, both cubic between knots and zero outside them; a row's
real channels are ``sum_k Re z``. Components of one row with the same family label share a track
(a mode and its negative-m partner) and are transformed together, each replaced by the one of
``z, conj z`` that sits at positive frequency (``Re z = Re conj z``).

Array-module code (NumPy or CuPy, from the arrays); only :func:`cubic_tracks` fits on the host.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import Any

import numpy as np

from ..utils.utility import asnumpy, get_array_module

__all__ = [
    "CubicTracks",
    "KnotSummary",
    "cubic_tracks",
    "evaluate",
    "knot_summary",
    "range_max",
    "range_min",
]

#: The envelope rotation counts in a frequency range where ``|c|`` exceeds this fraction of its
#: largest value.
ROTATION_FLOOR = 1e-3
#: An interval of a track is part of its active span where a term of its envelope cubic exceeds
#: this fraction of the component's largest ``|c|``.
SPAN_FLOOR = 1e-18


@dataclass(frozen=True, eq=False)  # array fields: equality is identity
class SampleReplacements:
    """Absolute summed channel samples on the fitted observation clock, one block per row.

    Each row is None or (first detector index, float64 channels by samples).
    """

    t0: float
    dt: float
    size: int
    rows: tuple

    def segments(self, grid):
        offset = round((grid.t0 - self.t0) / self.dt)
        starts = offset + grid.start
        if (grid.dt != self.dt or self.t0 + offset * self.dt != grid.t0
                or np.any(starts < 0) or np.any(starts + grid.nperseg > self.size)):
            raise ValueError("Summed samples require windows on their original detector clock")
        mask = np.zeros((len(self.rows), len(starts)), dtype=bool)
        for i, block in enumerate(self.rows):
            if block is not None:
                first, xyz = block
                mask[i] = (starts < first + xyz.shape[1]) & (starts + grid.nperseg > first)
        return starts, mask


@dataclass(frozen=True, eq=False)
class CubicTracks:
    """``K`` components as piecewise cubics on their knots, grouped in rows and families.

    On the interval after knot ``i``, with ``dx = t - knots[k, i]``, a cubic is
    ``y[i] + c1[i] dx + c2[i] dx^2 + c3[i] dx^3``: the layout of ``gpubackendtools``'
    ``CubicSplineInterpolant``, whose last column of ``c1, c2, c3`` is not used. The rows of a batch
    share ``n``: a shorter row is left-padded with knots of zero envelope.

    Attributes:
        knots: (K, n) float64 [s], increasing per component, except that a component may begin
            with repeats of its first knot (the left padding of a shorter part) with zero
            envelope coefficients and finite phase coefficients there; nothing reads them, and
            results are bitwise those of the unpadded component (the sign ``conj`` up to the
            grouping of a sum, which cannot flip for a carrier that keeps its direction).
        envelope: ``(y, c1, c2, c3)``, each (K, nch, n) complex128: the envelope ``c``.
        phase: ``(y, c1, c2, c3)``, each (K, n) float64: the carrier ``phi`` [rad].
        row: (K,) int64, the row of each component, in ``[0, num_rows)``.
        family: (K,) int64, family label; it only groups components of the same row.
        num_rows: Number of rows ``R``.
        sample_support: Optional (K, 2) inclusive detector-time bounds on the output
            samples, shared by members of a family. The fitted cubics retain their history.
        replacements: Optional absolute summed-channel samples that supersede the
            cubics on a bounded part of each row's original detector clock.
    """

    knots: Any
    envelope: tuple
    phase: tuple
    row: Any
    family: Any
    num_rows: int
    sample_support: Any = None
    replacements: SampleReplacements | None = None

    def __post_init__(self):
        if self.knots.ndim != 2 or self.knots.shape[1] < 2:
            raise ValueError(f"knots must be (K, n) with n >= 2, got {self.knots.shape}.")
        num, n = self.knots.shape
        if self.sample_support is not None and self.sample_support.shape != (num, 2):
            raise ValueError(f"sample_support must have shape ({num}, 2)")
        if len(self.envelope) != 4 or len(self.phase) != 4:
            raise ValueError("envelope and phase hold 4 coefficient arrays each (y, c1, c2, c3).")
        nch = self.envelope[0].shape[1] if self.envelope[0].ndim == 3 else -1
        if any(a.shape != (num, nch, n) for a in self.envelope):
            raise ValueError(f"envelope arrays must be (K, nch, n) = ({num}, nch, {n}).")
        if any(a.shape != (num, n) for a in self.phase):
            raise ValueError(f"phase arrays must be (K, n) = ({num}, {n}).")
        if self.row.shape != (num,) or self.family.shape != (num,):
            raise ValueError(f"row and family must be ({num},).")
        if self.replacements is not None:
            xp = self.xp
            if xp is not np and xp.__name__ != "cupy":
                raise ValueError("Summed samples require NumPy or CuPy tracks")
            if len(self.replacements.rows) != self.num_rows:
                raise ValueError("Summed sample replacements need one block per row")
            for block in self.replacements.rows:
                if block is not None:
                    first, xyz = block
                    if not isinstance(xyz, xp.ndarray) or (
                        xp is not np and xyz.device != self.knots.device
                    ):
                        raise ValueError("Summed samples must be on the tracks' device")
                    if (xyz.ndim != 2 or xyz.shape[0] != nch or xyz.dtype != np.float64
                            or first < 0 or first + xyz.shape[1] > self.replacements.size):
                        raise ValueError("Invalid summed channel samples on the detector grid")

    @property
    def xp(self):
        """NumPy or CuPy: the module of the arrays."""
        return get_array_module(self.knots)

    @property
    def num_components(self) -> int:
        return self.knots.shape[0]

    @property
    def num_channels(self) -> int:
        return self.envelope[0].shape[1]

    @cached_property
    def _search_keys(self):
        """The keys of :func:`_locate` for the components' knots, built once."""
        return _offset_keys(self.knots)


def cubic_tracks(knots, envelope, phase, row, family, num_rows=None, xp=None) -> CubicTracks:
    """:class:`CubicTracks` through node values: not-a-knot cubic splines, fitted on the host by
    ``gpubackendtools``' ``CubicSplineInterpolant`` (the class of the on-the-fly splines, so a track
    and its dense evaluation share the interpolant).

    Args:
        knots: (K, n) [s], strictly increasing, ``n >= 4`` (the spline class is wrong below).
        envelope: (K, nch, n) complex node values of ``c``.
        phase: (K, n) node values of ``phi`` [rad].
        row, family: (K,) ints, as in :class:`CubicTracks`.
        num_rows: Default: the largest row + 1.
        xp: Array module of the result. Default: that of ``knots``.
    """
    from gpubackendtools.interpolate import CubicSplineInterpolant

    xp = get_array_module(knots) if xp is None else xp
    x = asnumpy(knots).astype(np.float64)
    values = asnumpy(envelope).astype(np.complex128)
    carrier = asnumpy(phase).astype(np.float64)
    num, n = x.shape
    if n < 4:
        raise ValueError(f"cubic_tracks needs at least 4 knots per component, got {n}.")
    if not np.all(np.diff(x, axis=-1) > 0):
        raise ValueError("The knots of every component must be strictly increasing.")
    nch = values.shape[1]
    curves = np.concatenate([values.real, values.imag, carrier[:, None]], axis=1)  # (K, 2nch+1, n)
    with np.errstate(divide="ignore", invalid="ignore"):  # its spacing probe takes log10(knots)
        spline = CubicSplineInterpolant(
            np.repeat(x[:, None], curves.shape[1], axis=1), curves, force_backend="cpu"
        )
    coefficients = [curves] + [np.array(getattr(spline, name)) for name in ("c1", "c2", "c3")]
    for a in coefficients[1:]:
        a[..., -1] = 0.0  # not used; zero rather than what the solver left there
    row = asnumpy(row).astype(np.int64)
    return CubicTracks(
        knots=xp.asarray(x),
        envelope=tuple(xp.asarray(a[:, :nch] + 1j * a[:, nch : 2 * nch]) for a in coefficients),
        phase=tuple(xp.asarray(a[:, 2 * nch]) for a in coefficients),
        row=xp.asarray(row),
        family=xp.asarray(asnumpy(family).astype(np.int64)),
        num_rows=int(row.max()) + 1 if num_rows is None else int(num_rows),
    )


def evaluate(tracks: CubicTracks, component, t):
    """Envelope and carrier of any components at any times, in one pass.

    One ``searchsorted`` serves all queries: component ``k``'s knots, relative to its first one,
    are put at ``k * width`` so that their concatenation increases. Those keys are rounded, so the
    interval found is then corrected by one comparison on each side with the knots themselves:
    the interval, hence the result, of a query depends on its own component only. One step is
    exact while the rounding of the keys, about ``ulp(K x span)``, stays below the smallest knot
    spacing (a year of 4000 components: 1.5e-5 s, against spacings of 1 s or more).

    Args:
        tracks: The components.
        component: (M,) int, the component of each query.
        t: (M,) float64 times [s].

    Returns:
        ``(c, phi)``: (M, nch) complex128 envelope, zero outside the component's knots, and (M,)
        float64 carrier [rad], held at its end value outside them.
    """
    xp = tracks.xp
    knots = tracks.knots
    component = xp.asarray(component, dtype=xp.int64)
    first, last = knots[component, 0], knots[component, -1]
    t = xp.asarray(t, dtype=xp.float64)
    inside = (t >= first) & (t <= last)
    if tracks.sample_support is not None:
        lo, hi = tracks.sample_support[component].T
        inside &= (t >= lo) & (t <= hi)
    t = xp.clip(t, first, last)
    i = _locate(knots, tracks._search_keys, component, t)
    dx = t - knots[component, i]
    c = _horner(tracks.envelope, (component, slice(None), i), dx[:, None])
    phi = _horner(tracks.phase, (component, i), dx)
    return xp.where(inside[:, None], c, 0.0), phi


def _offset_keys(knots):
    """``(width, keys (K n,))`` for :func:`_locate`: row ``k`` of the (K, n) ``knots`` relative to
    its first knot, plus ``k * width``, so that the concatenation increases."""
    xp = get_array_module(knots)
    width = (knots[:, -1] - knots[:, 0]).max() + 1.0
    offset = xp.arange(knots.shape[0]) * width
    return width, ((knots - knots[:, :1]) + offset[:, None]).ravel()


def _locate(knots, search_keys, which, t):
    """The interval ``i`` in ``[0, n - 2]`` with ``knots[which, i] <= t < knots[which, i + 1]``
    (the last one also holds its end knot), for times ``t`` inside their row's knots.

    One ``searchsorted`` over :func:`_offset_keys`, then one correcting comparison on each side
    with the knots themselves (see :func:`evaluate`): exact, and independent of the other rows.
    Leading repeats of a row's first knot are exact: their keys equal the row offset, and the
    search takes the last equal key. ``which`` and ``t``: arrays of one shape (any).
    """
    xp = get_array_module(knots)
    n = knots.shape[1]
    width, keys = search_keys
    i = xp.searchsorted(keys, which * width + (t - knots[which, 0]), side="right") - 1
    i = xp.clip(i - which * n, 0, n - 2)
    i = i - (t < knots[which, i])
    return i + ((t >= knots[which, i + 1]) & (i < n - 2))


def _horner(coefficients, index, dx):
    y, c1, c2, c3 = (a[index] for a in coefficients)
    return y + dx * (c1 + dx * (c2 + dx * c3))


@dataclass(frozen=True, eq=False)  # array fields: equality is identity
class KnotSummary:
    """What the planner reads of the tracks: per family ``F`` (a row and a label), at its knots.

    A family's track is the sum of its members, each taken as the one of ``z, conj z`` at positive
    frequency. Frequencies are first derivatives of the cubics at the knots (``c1``), no spline
    evaluation.

    Attributes:
        conj: (K,) bool, the component's ``z`` sits at negative frequency (``-phi'`` weighted by
            the largest ``|c|`` at each knot sums below zero): its family takes ``conj z``.
        component_family: (K,) int64, the family of each component.
        row, label: (F,) int64, row and label of each family; families are sorted by both.
        members: (F, max members) int64, the components of each family in their order, -1 after.
        knots: (F, n) [s], the knots of each family (its members share them).
        nu_lo, nu_hi: (F, n) [Hz], lowest and highest frequency of the family's track: carrier
            ``-phi' / 2 pi`` plus the envelope rotation ``Im(c' conj c) / |c|^2 / 2 pi`` over the
            channels where ``|c| > ROTATION_FLOOR max |c|`` (0 elsewhere), over the members.
        amp, damp: (F, n), largest ``|c|`` and ``|dc/dt|`` [1/s] over members and channels. At
            a padding knot ``amp`` is 0 while ``damp`` need not be (the cubic rings between zero
            values): guard ``amp = 0`` when forming ``damp / amp``.
        knot_lo, knot_hi: (F,) int64, the active span ``[knots[knot_lo], knots[knot_hi]]``: from
            the first to the last interval where the envelope cubic of a member is not negligible
            (a term ``|y|, |c1| h, |c2| h^2, |c3| h^3`` above ``SPAN_FLOOR`` times the member's
            largest ``|c|``). It holds the ringing of a track that starts with a jump into its zero
            padding. ``knot_lo > knot_hi`` for a family without signal.
        edge_lo, edge_hi: (F,) int64, first and last knot with a non-zero envelope value: where
            the track starts and stops, possibly with a jump (``n - 1`` and 0 without signal).
        nu_lo_min, nu_hi_max, amp_max, damp_max: (L, F, n) sparse tables of the four arrays above
            for :func:`range_min` / :func:`range_max`: level ``j`` holds the minimum (maximum) over
            the knots ``[i, i + 2^j)``. ``L = floor(log2 n) + 1``, or fewer when
            :func:`knot_summary` was given ``max_span``: then only queries over at most that time
            range are allowed.
        num_rows, num_channels: Those of the tracks (the planner's costs need the channels).
    """

    conj: Any
    component_family: Any
    row: Any
    label: Any
    members: Any
    knots: Any
    nu_lo: Any
    nu_hi: Any
    amp: Any
    damp: Any
    knot_lo: Any
    knot_hi: Any
    edge_lo: Any
    edge_hi: Any
    nu_lo_min: Any
    nu_hi_max: Any
    amp_max: Any
    damp_max: Any
    num_rows: int
    num_channels: int
    sample_support: Any = None  # (families, 2), inclusive detector seconds

    @property
    def num_members(self):
        """(F,) int64, the members of each family."""
        return get_array_module(self.members).sum(self.members >= 0, axis=1)

    @cached_property
    def _search_keys(self):
        """The keys of :func:`_locate` for the families' knots, built once."""
        return _offset_keys(self.knots)

    def interval(self, family, t):
        """The knot interval ``i`` of each family that holds each time: ``knots[family, i] <= t
        < knots[family, i + 1]``, in ``[0, n - 2]``; a time outside the family's knots gets the
        first or the last interval. Exact, and independent of the other families.

        Args:
            family, t: int and float64 arrays of one shape (any).
        """
        knots = self.knots
        t = get_array_module(knots).clip(t, knots[family, 0], knots[family, -1])
        return _locate(knots, self._search_keys, family, t)

    @property
    def live(self):
        """(F,) bool, the family has signal."""
        active = self.knot_lo <= self.knot_hi
        return active if self.sample_support is None else active & (self.t_lo <= self.t_hi)

    @property
    def t_lo(self):
        """(F,) [s] start of the active span."""
        xp = get_array_module(self.knots)
        t = self.knots[xp.arange(self.knots.shape[0]), self.knot_lo]
        return t if self.sample_support is None else xp.maximum(t, self.sample_support[:, 0])

    @property
    def t_hi(self):
        """(F,) [s] end of the active span."""
        xp = get_array_module(self.knots)
        t = self.knots[xp.arange(self.knots.shape[0]), self.knot_hi]
        return t if self.sample_support is None else xp.minimum(t, self.sample_support[:, 1])


def knot_summary(tracks: CubicTracks, max_span=None) -> KnotSummary:
    """Signs, families, frequency ranges, sizes, active spans and range tables of the tracks.

    Args:
        tracks: The components.
        max_span: The longest time range [s] the range tables will be queried over (the
            planner's: one segment), or None for any. The tables then stop at the level such a
            range needs (:func:`_knots_within`, one read-back), which bounds their memory, ``4 L F
            n`` float64, by the knots of one segment rather than of the whole track. A row's
            query results do not depend on it (minima and maxima are exact).

    Raises:
        ValueError: if the members of a family do not share their knots.
    """
    xp = tracks.xp
    n = tracks.knots.shape[1]
    component_family, row, label, members = _families(tracks.row, tracks.family)
    knots = tracks.knots[members[:, 0]]
    if not bool(xp.all(tracks.knots == knots[component_family])):
        raise ValueError("The components of a family must share their knots.")

    support = None
    if tracks.sample_support is not None:
        support = tracks.sample_support[members[:, 0]]
        if not bool(xp.all(tracks.sample_support == support[component_family])):
            raise ValueError("The components of a family must share their output sample support.")
    step = xp.diff(tracks.knots, axis=-1)
    # a padding with constant phase rings down to subnormal slopes: their underflow is harmless
    with np.errstate(under="ignore"):  # NumPy's flag only; device arithmetic raises nothing
        carrier = -_slopes(tracks.phase, step) / (2 * np.pi)  # (K, n) frequency of exp(-1j phi)
    c, dc = tracks.envelope[0], _slopes(tracks.envelope, step[:, None])  # (K, nch, n)
    size = xp.abs(c)
    # the sign is read where there is signal: padding and anchors may hold any phase
    conj = xp.sum(size.max(axis=1) * carrier, axis=-1) < 0
    big = size > ROTATION_FLOOR * size.max(axis=-1, keepdims=True)
    # Im(dc conj c) in real arithmetic: NumPy's complex product rounds differently in and out of
    # its vector loop, which would tie a row's result to its place in the batch
    turn = dc.imag * c.real - dc.real * c.imag
    rotation = xp.where(big, turn / xp.where(big, size**2, 1.0), 0.0) / (2 * np.pi)
    lo, hi = carrier + rotation.min(axis=1), carrier + rotation.max(axis=1)
    flip = conj[:, None]
    # the duplicates of a family's first member that fill its row of the table change no extremum
    pick = xp.where(members >= 0, members, members[:, :1])
    nu_lo = xp.where(flip, -hi, lo)[pick].min(axis=1)
    nu_hi = xp.where(flip, -lo, hi)[pick].max(axis=1)
    amp = size.max(axis=1)[pick].max(axis=1)
    damp = xp.abs(dc).max(axis=1)[pick].max(axis=1)

    # active span: the intervals where a term of the cubic, in units of c, is not negligible
    h = step[:, None, :]
    y, c1, c2, c3 = (xp.abs(a[..., :-1]) for a in tracks.envelope)
    terms = xp.maximum(xp.maximum(y, c1 * h), xp.maximum(c2 * h**2, c3 * h**3)).max(axis=1)
    counts = terms > SPAN_FLOOR * size.max(axis=(1, 2))[:, None]  # (K, n - 1)
    alive, first, last = _first_last(counts[pick].any(axis=1))
    has_edge, edge_lo, edge_hi = _first_last(amp > 0)
    longest = None if max_span is None else _knots_within(knots, max_span)
    return KnotSummary(
        conj=conj,
        component_family=component_family,
        row=row,
        label=label,
        members=members,
        knots=knots,
        nu_lo=nu_lo,
        nu_hi=nu_hi,
        amp=amp,
        damp=damp,
        knot_lo=xp.where(alive, first, n - 1),
        knot_hi=xp.where(alive, last + 1, 0),
        edge_lo=xp.where(has_edge, edge_lo, n - 1),
        edge_hi=xp.where(has_edge, edge_hi, 0),
        nu_lo_min=_sparse_table(nu_lo, xp.minimum, longest),
        nu_hi_max=_sparse_table(nu_hi, xp.maximum, longest),
        amp_max=_sparse_table(amp, xp.maximum, longest),
        damp_max=_sparse_table(damp, xp.maximum, longest),
        num_rows=tracks.num_rows,
        num_channels=tracks.num_channels,
        sample_support=support,
    )


def _families(row, label):
    """Families as the distinct (row, label) pairs.

    Returns ``(component_family (K,), row (F,), label (F,), members (F, max members))``.
    """
    xp = get_array_module(row)
    num = row.shape[0]
    low, high = int(label.min()), int(label.max())  # host scalars, to build the keys
    span = high - low + 1
    keys, component_family = xp.unique(row * span + (label - low), return_inverse=True)
    component_family = component_family.reshape(num)
    # members in component order: the sort key is unique, so any sort gives the same order
    order = xp.argsort(component_family * num + xp.arange(num))
    family_of = component_family[order]
    rank = xp.arange(num) - xp.searchsorted(family_of, family_of, side="left")
    members = xp.full((keys.shape[0], int(rank.max()) + 1), -1, dtype=xp.int64)
    members[family_of, rank] = order
    return component_family, keys // span, keys % span + low, members


def _first_last(mask):
    """``(any, first, last)`` along the last axis of a (F, m) bool mask."""
    xp = get_array_module(mask)
    last = mask.shape[-1] - 1 - xp.argmax(mask[:, ::-1], axis=-1)
    return mask.any(axis=-1), xp.argmax(mask, axis=-1), last


def _slopes(coefficients, step):
    """First derivative at every knot: ``c1``, and at the last knot that of the last interval."""
    _, c1, c2, c3 = coefficients
    h = step[..., -1]
    end = c1[..., -2] + h * (2 * c2[..., -2] + 3 * h * c3[..., -2])
    return get_array_module(c1).concatenate([c1[..., :-1], end[..., None]], axis=-1)


def _knots_within(knots, span):
    """The longest knot range ``[i0, i1)`` a query over at most ``span`` seconds can bracket.

    A query ``[ta, tb]`` reads ``i0 = interval(ta)``, ``i1 = interval(tb) + 2``; with ``ta <
    knots[i0 + 1]`` and ``tb <= ta + span``, ``i1 - i0 <= c(i0 + 1) + 3``, ``c(i) =
    interval(knots[i] + span) - i``. One ``searchsorted`` over all families, one read-back.

    Args:
        knots: (F, n) [s] the families' knots.
        span: [s], >= 0.
    """
    xp = get_array_module(knots)
    family = xp.broadcast_to(xp.arange(knots.shape[0])[:, None], knots.shape)
    t = xp.minimum(knots + span, knots[:, -1:])
    within = _locate(knots, _offset_keys(knots), family, t) - xp.arange(knots.shape[1])
    return int(within.max()) + 3 if within.size else 1


def _sparse_table(values, op, longest=None):
    """(L, F, n) table of ``op`` over the knots ``[i, i + 2^j)`` of (F, n) ``values``.

    ``L = floor(log2 min(n, longest)) + 1`` levels (``longest``: the longest range queried, in
    knots; None: ``n``), built by a host loop over them.

    Windows that run past the last knot hold ``op`` over what is left; queries never use them.
    """
    n = values.shape[-1]
    reach = n if longest is None else min(n, longest)
    levels, width = [values], 1
    while 2 * width <= reach:  # host loop over the levels
        prev = levels[-1]
        level = prev.copy()
        level[:, : n - width] = op(prev[:, : n - width], prev[:, width:])
        levels.append(level)
        width *= 2
    return get_array_module(values).stack(levels)


def range_min(table, family, i0, i1):
    """Minimum over the knots ``[i0, i1)`` of a family, from a min table (``nu_lo_min``).

    ``family``, ``i0``, ``i1``: integer arrays that broadcast together, ``0 <= i0, i1 <= n``. Two
    gathers per query, whatever its length. An empty range (``i1 <= i0``) gives ``+inf``.
    """
    return _range(table, family, i0, i1, get_array_module(table).minimum, np.inf)


def range_max(table, family, i0, i1):
    """Maximum over the knots ``[i0, i1)`` of a family, from a max table (``nu_hi_max``,
    ``amp_max``, ``damp_max``). Arguments as :func:`range_min`; an empty range gives ``-inf``."""
    return _range(table, family, i0, i1, get_array_module(table).maximum, -np.inf)


def _range(table, family, i0, i1, op, empty):
    xp = get_array_module(table)
    i0, i1 = xp.asarray(i0), xp.asarray(i1)
    length = i1 - i0
    # the two windows of 2^level cover the range; indices clamped so an empty range reads in bounds
    level = xp.floor(xp.log2(xp.maximum(length, 1))).astype(xp.int64)
    left = table[level, family, xp.minimum(i0, table.shape[-1] - 1)]
    right = table[level, family, xp.maximum(i1 - 2**level, 0)]
    return xp.where(length > 0, op(left, right), empty)

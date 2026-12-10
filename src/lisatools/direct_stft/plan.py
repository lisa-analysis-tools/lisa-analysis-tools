"""Planning of the direct STFT: how each piece of a segment is transformed.

A segment of ``N = nperseg`` samples is cut into *cells*, each weighted by ``window * crossfade``
(the crossfades of neighbouring cells add to one, so the cells sum to the windowed segment). A cell
is heterodyned to a bin ``j_c``, sampled every ``D``-th sample and transformed with an FFT of
``M = N / D`` points, whose outputs are the segment's bins ``j_c + m``; or, when no decimation
holds its band, it is done at full cadence (``D = 1``).

This module holds the table of cells (:class:`CellTable`), the planner (:func:`plan_cells`: the
cells of every live (row, family, segment), with their band, crossfades, ``D`` and ``j_c``) and
:func:`escalate`, the new ``D`` of a cell that failed the executor's check. The constants of a
(grid, tol) they use (margins, crossfades, ladder) are in :mod:`.margins`.

**The partition.** The cells of a live (row, family, segment) are the leaves of a dyadic tree over
its *span* (the segment's samples inside the family's active span): level 0 is the span, every node
of level ``l`` is halved into two nodes of level ``l + 1``, down to ``max_depth``. Every node of
every span is costed at once, level by level (:func:`_node_costs`); the cheapest set of leaves is
found bottom-up and read off top-down (:func:`_select`); leaves are then halved until neighbours
are within one level, so within a factor two in length (:func:`_balance`). Depth 0 is one cell
per span.

Array code with no loop over rows, families, segments, nodes or cells (host loops over the tree
levels only). A cell's plan depends on its own row only.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from typing import Any

import numpy as np

from ..utils.utility import get_array_module
from ._tiling import ordered_add_at
from .margins import KAPPA, _grid_arrays, crossfade_margin, pick, plan_constants
from .tracks import SPAN_FLOOR, KnotSummary, range_max, range_min

__all__ = [
    "CellTable",
    "DEFAULT_DEPTH",
    "FFT_WEIGHT",
    "FULL",
    "MIN_CELL",
    "plan_cells",
    "escalate",
    "full_cadence_pairs",
    "full_depth",
    "live_pairs",
]

#: ``max_depth`` asking for the full depth of :func:`full_depth`.
FULL = "full"
#: By default the planner can keep a span whole or split it into two cells.
DEFAULT_DEPTH = 1
#: The cost of one complex FFT point in evaluations, for the planner: the prototype's guess, not a
#: measurement.
FFT_WEIGHT = 0.5
#: A cell's band is given at least this many bins (the ladder's shortest FFT).
MIN_BINS = 16
#: The shortest node of the partition of a whole segment [samples] (the prototype's smallest
#: block); it sets the full depth.
MIN_CELL = 64


def _halfwidth(length, xp):
    """A transition spans half the shorter leaf. Keep one sample per side when it fits."""
    return xp.maximum(length // 4, xp.minimum(length // 2, 1))


@dataclass(frozen=True, eq=False)  # array fields: equality is identity
class CellTable:
    """Cells as flat int64 ``xp`` arrays of equal length. ``row`` must be an array (it sets
    ``xp`` and the length); the other fields may be scalars, broadcast to it.

    A cell weighs the samples ``[a - h_l, e + h_r)`` of its segment by ``window * crossfades``.

    Attributes:
        row: The template row.
        family: Index into the families of the :class:`KnotSummary` (of that row).
        segment: Index into the grid's segments.
        a, e: The cell's samples ``[a, e)`` of its segment.
        h_l, h_r: Crossfade half-widths at ``a`` and ``e`` [samples]; 0: no crossfade there.
        D: Decimation, a divisor of ``nperseg``; 1 is full cadence.
        j_c: Heterodyne bin of a decimated cell (ignored at ``D = 1``).
    """

    row: Any
    family: Any
    segment: Any
    a: Any
    e: Any
    h_l: Any
    h_r: Any
    D: Any
    j_c: Any

    def __post_init__(self):
        xp = get_array_module(self.row)
        size = self.row.shape[0] if self.row.ndim else None
        for field in fields(self):
            value = xp.asarray(getattr(self, field.name), dtype=xp.int64)
            if value.ndim == 0 and size is not None:
                value = xp.zeros(size, dtype=xp.int64) + value
            if value.shape != (size,):
                raise ValueError("The fields of a CellTable are 1-D arrays of the same length.")
            object.__setattr__(self, field.name, value)

    @property
    def size(self) -> int:
        return self.row.shape[0]

    @property
    def xp(self):
        """NumPy or CuPy: the module of the arrays."""
        return get_array_module(self.row)

    def take(self, index) -> CellTable:
        """The cells at ``index`` (a bool mask or integer indices), in that order."""
        return CellTable(*(getattr(self, field.name)[index] for field in fields(self)))

    @staticmethod
    def concatenate(tables) -> CellTable:
        """The cells of a non-empty sequence of tables, in order."""
        xp = tables[0].xp
        columns = ([getattr(t, field.name) for t in tables] for field in fields(CellTable))
        return CellTable(*(xp.concatenate(column) for column in columns))


def live_pairs(summary: KnotSummary, grid, xp):
    """``(family, segment)``: the families with signal and the segments that overlap their active
    spans, family-major (so row-major). One read-back (their number)."""
    _, start = _grid_arrays(grid, xp)
    first = grid.t0 + start * grid.dt
    last = grid.t0 + (start + (grid.nperseg - 1)) * grid.dt
    overlap = (first <= summary.t_hi[:, None]) & (last >= summary.t_lo[:, None])
    return xp.nonzero(summary.live[:, None] & overlap)


def full_depth(nperseg, min_cell=MIN_CELL) -> int:
    """``floor(log2(nperseg / min_cell))``, at least 0: the depth whose nodes of a whole segment
    are ``min_cell`` to ``2 min_cell`` samples long (8 for 17280 samples, 10 for 120960)."""
    return max(int(nperseg) // int(min_cell), 1).bit_length() - 1


def _depth(max_depth, nperseg, min_cell) -> int:
    """The depth ``max_depth`` asks for: None for :data:`DEFAULT_DEPTH`, :data:`FULL` for
    :func:`full_depth`, an integer >= 0 clamped to it."""
    depth = DEFAULT_DEPTH if max_depth is None else max_depth
    top = full_depth(nperseg, min_cell)
    if isinstance(depth, str) and depth == FULL:
        return top
    if isinstance(depth, str) or depth < 0:
        raise ValueError(f"max_depth must be None, {FULL!r} or an integer >= 0, got {depth!r}.")
    return min(int(depth), top)


def plan_cells(
    summary: KnotSummary,
    grid,
    tol,
    *,
    max_depth=None,
    min_cell=MIN_CELL,
    fft_weight=FFT_WEIGHT,
    info: dict | None = None,
) -> CellTable:
    """The cells of every live (row, family, segment) and how each is transformed.

    The span of a (row, family, segment) whose segment overlaps the family's active span (the
    segment's samples inside it, one more on each side) is partitioned into cells: one cell at
    depth 0, the leaves of its dyadic tree otherwise (:func:`_partition`), with a crossfade spanning half
    the shorter neighbouring leaf. Then each cell gets its band with its own extent and crossfades
    (:func:`_fit`), ``(D, M)`` from the ladder and ``j_c`` the band's centre. It is done at full
    cadence (``D = 1``) when it has no usable band: only ``D <= 2`` holds it (:func:`_ladder_fit`),
    it overlaps a hard edge of the track, or its envelope is zero at all its knots (the spline's
    ringing between zero knots, inside the span); or when full cadence is the cheaper
    (:func:`_full_cadence_rule`). A cell that could be decimated is dropped when its band with
    margins lies wholly outside the grid's band (both sides of the fold): what it would add there
    is its leakage tail, below ``tol`` of its own norm by construction of the margins (the one
    exemption from the tolerance on the kept bins).

    Args:
        summary: ``knot_summary(tracks)``, or with ``max_span`` at least the grid's segment
            duration (no query reaches beyond a segment).
        grid: The STFT grid.
        tol: Tolerance (> 0) of the margins.
        max_depth: Levels of the partition below the span: :data:`FULL` (``"full"``) for the
            full depth, :func:`full_depth` of ``nperseg`` and ``min_cell``; an integer is clamped
            to it; 0 is one cell per span; None is :data:`DEFAULT_DEPTH`.
        min_cell: Shortest node of a whole segment's tree [samples]: sets the full depth.
        fft_weight: Cost of one complex FFT point in evaluations.
        info: When a dict, it receives ``dropped``: ``(row, segment)`` int ``xp`` arrays, the
            distinct pairs that had a cell dropped by the band rule (one more read-back); and
            ``tree_levels``, the host iterations over tree levels (1 at depth 0).

    Returns:
        The cells, family-major (so row-major), segments ascending within a family, samples
        ascending within a segment. Each row's cells depend on that row only. Read-backs: the
        number of live pairs, of leaves (at depth > 0) and of kept cells.
    """
    xp = get_array_module(summary.knots)
    depth = _depth(max_depth, grid.nperseg, min_cell)
    constants = plan_constants(grid, tol, xp)
    spans = _spans(summary, grid, xp)
    if depth == 0:
        cells, levels = spans, 1
    else:
        cells, levels = _partition(summary, grid, tol, constants, spans, depth, fft_weight)
    first = _first_time(grid, cells.segment, xp)
    ta = first + (cells.a - cells.h_l) * grid.dt
    tb = first + (cells.e + cells.h_r - 1) * grid.dt
    ranges = _ranges(summary, cells.family, ta, tb)
    lo, hi, D, M, decimable, dropped = _fit(
        summary, grid, tol, constants, cells.family, ta, tb, ranges, cells
    )
    if info is not None:
        NT = grid.start.size
        pair = xp.unique((cells.row * NT + cells.segment)[dropped])
        info["dropped"] = (pair // NT, pair % NT)
        info["tree_levels"] = levels
    keep = xp.nonzero(~dropped)[0]  # read-back: the kept cells
    cells = cells.take(keep)
    lo, hi, D, M, decimable = (x[keep] for x in (lo, hi, D, M, decimable))
    full, _ = _full_cadence_rule(cells, D, M, ~decimable, summary, grid, fft_weight)
    # j_c from finite bands only (a full-cadence cell's band may be infinite); the offsets of an
    # FFT of M points are [-M/2, M/2), so the upper middle covers [lo, hi] when M = hi - lo + 1
    j_c = (xp.where(full, 0.0, lo) + xp.where(full, 0.0, hi) + 1) // 2
    if cells.size and constants.guard is not None:
        D = _window_fit(
            grid,
            cells,
            summary,
            tuple(x[keep] for x in ranges),
            constants,
            tol,
            D,
            j_c,
            full,
            ta[keep],
            tb[keep],
        )
    return replace(cells, D=xp.where(full, 1, D), j_c=xp.where(D == 1, 0, j_c).astype(xp.int64))


def _window_fit(grid, cells, summary, ranges, constants, tol, D, center, full, ta, tb):
    """Choose the first FFT length for uninterrupted, in-band, multi-family segments.

    Estimate the fraction of pair energy in each cell from its envelope and duration.
    Search the measured window leakage over the family's intrinsic bandwidth. The
    estimate schedules the first transform only. Dropping, hard edges, the measured
    leakage check and the retry rule are independent of this estimate.
    """
    xp = cells.xp
    N = grid.nperseg
    low, high = _intrinsic_band(ranges, grid.duration, tol, xp)
    amp = ranges[2]
    radius = xp.maximum(center - low, high - center)
    radius = xp.clip(xp.ceil(radius), 0, N).astype(xp.int64)
    folded = xp.minimum(center % N, (-center) % N)
    in_band = (folded - radius >= grid.bin_lo) & (folded + radius < grid.bin_lo + grid.num_freqs)

    pair = cells.row * grid.start.size + cells.segment
    power = amp**2 * ((cells.e - cells.a) / N)
    totals = xp.zeros(summary.num_rows * grid.start.size)
    ordered_add_at(totals, pair, xp.where(~full & in_band, power, 0.0))
    counts = xp.bincount(pair[~full], minlength=totals.size)
    denom = counts[pair] * power
    budget = KAPPA * tol**2 * totals[pair] / xp.where(denom > 0, denom, 1.0)

    starts, last, guard_power, aliased_error = constants.guard
    offset = xp.minimum(radius[:, None], last)
    index = starts + offset
    shared = counts[pair] > 1
    fits = (
        (radius[:, None] <= last)
        & (KAPPA * aliased_error[index] <= budget[:, None])
        & (~shared[:, None] | (guard_power[index] <= budget[:, None]))
    )
    # Require the full segment to be inside the unpadded track, away from its onset
    # and termination. A clipped or tapered subcell needs its own window model.
    knots = summary.knots
    eligible = (
        ~full
        & in_band
        & (denom > 0)
        & (cells.a == 0)
        & (cells.e == N)
        & (ta > knots[cells.family, summary.edge_lo[cells.family]])
        & (tb < knots[cells.family, summary.edge_hi[cells.family]])
    )
    chosen = xp.where(fits.any(axis=1), constants.ladder[0][xp.argmax(fits, axis=1)], 1)
    # A lone family keeps its nominal band unless the true window error requires more.
    return xp.where(eligible, xp.where(shared, chosen, xp.minimum(D, chosen)), D)


def escalate(
    cells: CellTable, summary: KnotSummary, grid, tol, buffered, forced=None, fft_weight=FFT_WEIGHT
):
    """New ``D`` for decimated cells that failed the executor's check: the shortest ladder FFT
    with at least twice their bins (same ``j_c``), or full cadence when that ``D`` would be 2 or
    less, when ``forced``, or when full cadence is then the cheaper (:func:`_full_cadence_rule`).
    A failed cell containing the track onset goes straight to full cadence. On a
    partial ramp the folded low-frequency leakage can survive a second outer-bin check.
    Their extent and crossfades are kept: their neighbours are not touched.

    Args:
        cells: The failed cells.
        buffered: From :func:`full_cadence_pairs`: the (row, segment) pairs that have a
            full-cadence buffer already.
        forced: (C,) bool, cells to put at full cadence whatever their band (default none).

    Returns:
        ``(cells, buffered)``: the cells with their new ``D`` (``j_c = 0`` at ``D = 1``), and the
        pairs with a buffer once these cells are placed.
    """
    xp = cells.xp
    ladder = plan_constants(grid, tol, xp).ladder
    D, M, wide = _ladder_fit(ladder, 2 * (grid.nperseg // cells.D), xp)
    first = _first_time(grid, cells.segment, xp)
    onset = summary.knots[cells.family, summary.edge_lo[cells.family]]
    left = first + (cells.a - cells.h_l) * grid.dt
    right = first + (cells.e + cells.h_r) * grid.dt
    wide |= (left <= onset) & (onset < right)
    wide = wide if forced is None else wide | forced
    full, buffered = _full_cadence_rule(cells, D, M, wide, summary, grid, fft_weight, buffered)
    return replace(cells, D=xp.where(full, 1, D), j_c=xp.where(full, 0, cells.j_c)), buffered


def _ladder_fit(ladder, need, xp):
    """``(D, M, wide)``: the ladder's FFT for ``need`` bins (:func:`pick`), and whether only
    ``D <= 2`` holds them. Such a cell goes to full cadence, in the plan as when it is redone:
    where a cell needs more than half the segment's bins its a-priori band is not to be trusted,
    and one real FFT of the (row, segment) buffer per channel is cheaper than a complex FFT of
    ``N / 2`` points per family."""
    D, M = pick(ladder, need, xp)
    return D, M, D <= 2


def full_cadence_pairs(cells: CellTable, num_rows, num_segments, full=None, buffered=None):
    """``(num_rows * num_segments + 1,)`` bool: the (row, segment) pairs (``row * num_segments +
    segment``) with a full-cadence buffer, i.e. a cell at ``D = 1``.

    Args:
        full: (C,) bool, the cells at full cadence; default ``cells.D == 1``.
        buffered: Pairs to start from (copied); default none.

    The last entry is a dump for the other cells: one indexed write, no read-back.
    """
    xp = cells.xp
    size = num_rows * num_segments + 1
    buffered = xp.zeros(size, dtype=bool) if buffered is None else buffered.copy()
    full = cells.D == 1 if full is None else full
    buffered[xp.where(full, cells.row * num_segments + cells.segment, size - 1)] = True
    return buffered


def _first_time(grid, segment, xp):
    """Time [s] of sample 0 of the segments ``segment`` (any shape)."""
    _, start = _grid_arrays(grid, xp)
    return grid.t0 + start[segment] * grid.dt


def _spans(summary, grid, xp) -> CellTable:
    """Level 0: per live (family, segment), the samples ``[a, e)`` of the segment inside the
    family's active span, one more on each side (the executor's sample times ``t0 + (start + n)
    dt`` may round across a knot; a sample outside the knots evaluates to exactly zero)."""
    N, dt = grid.nperseg, grid.dt
    family, segment = live_pairs(summary, grid, xp)
    first = _first_time(grid, segment, xp)
    # indices clamped in floating point before the integer cast
    a = xp.clip(xp.ceil((summary.t_lo[family] - first) / dt) - 1, 0, N).astype(xp.int64)
    e = xp.clip(xp.floor((summary.t_hi[family] - first) / dt) + 2, 0, N).astype(xp.int64)
    return CellTable(summary.row[family], family, segment, a, e, 0, 0, 1, 0)


def _ranges(summary, family, ta, tb):
    """``(nu_lo, nu_hi, amp, damp)``: the family's lowest and highest frequency [Hz], largest
    ``|c|`` and ``|dc/dt|`` over the knots that bracket the times ``[ta, tb]`` (two gathers of
    the range tables each). ``family``, ``ta``, ``tb``: arrays of one shape."""
    i0, i1 = summary.interval(family, ta), summary.interval(family, tb) + 2
    return (
        range_min(summary.nu_lo_min, family, i0, i1),
        range_max(summary.nu_hi_max, family, i0, i1),
        range_max(summary.amp_max, family, i0, i1),
        range_max(summary.damp_max, family, i0, i1),
    )


def _intrinsic_band(ranges, duration, tol, xp):
    """Carrier interval in bins, widened for the envelope's rate of change."""
    nu_lo, nu_hi, amp, damp = ranges
    rate = damp / xp.where(amp > 0, amp, 1.0)
    dnu = np.log(1.0 / tol) / (2 * np.pi) * rate
    return (nu_lo - dnu) * duration, (nu_hi + dnu) * duration


def _fit(summary, grid, tol, constants, family, ta, tb, ranges, piece):
    """The band of pieces of a segment (cells or tree nodes) and how they can be transformed.

    Band ``[floor((nu_lo - dnu) T - K), ceil((nu_hi + dnu) T + K)]`` [bins], ``T`` the segment's
    duration: ``nu_lo, nu_hi`` the family's frequency range, ``dnu = ln(1 / tol) max |dc/dt| /
    max |c| / 2 pi`` for the envelope, ``K`` the largest leakage margin of the piece's edges: the
    window's where it touches the segment's edge, the crossfades' elsewhere. The FFT is the
    shortest of the ladder with at least as many bins.

    Args:
        family, ta, tb: Arrays of one shape: the family, and the times [s] its range quantities
            and hard edges are read over.
        ranges: :func:`_ranges` over ``[ta, tb]`` (or a combination of such).
        piece: Has ``a, e, h_l, h_r`` (arrays of the shape of ``ta``): the samples and the
            crossfade half-widths whose margins apply.

    Returns:
        ``(lo, hi, D, M, decimable, dropped)``: ``lo, hi`` float64 band edges [bins] (unbounded
        where the envelope varies too fast for any decimation); ``D, M`` the ladder's FFT;
        ``decimable`` the band is believed and a decimated FFT holds it (not only ``D <= 2``, no
        hard edge, some envelope at the knots); ``dropped`` decimable and wholly outside the
        grid's band.
    """
    xp = get_array_module(ta)
    N = grid.nperseg
    amp = ranges[2]
    low, high = _intrinsic_band(ranges, grid.duration, tol, xp)
    sides = xp.maximum(
        crossfade_margin(constants.g, N, piece.h_l, xp),
        crossfade_margin(constants.g, N, piece.h_r, xp),
    )
    touches = (piece.a == 0) | (piece.e == N)
    K = xp.maximum(sides, xp.where(touches, constants.margin, 0))
    lo = xp.floor(low - K)
    hi = xp.ceil(high + K)
    # the width as a float clamped before the int cast: a band may be infinite
    need = xp.maximum(xp.minimum(hi - lo + 1, N + 1), MIN_BINS).astype(xp.int64)
    D, M, wide = _ladder_fit(constants.ladder, need, xp)
    hard = _hard_edge(summary, family, ta, tb, amp, tol)
    if summary.sample_support is not None:
        # A physical output cut inside a smooth spline produces a broadband step.
        # Extend by a sample for grid-label rounding at either end of a crossfade.
        start = summary.sample_support[family, 0]
        stop = summary.sample_support[family, 1]
        hard |= ((ta - grid.dt <= start) & (start <= tb + grid.dt)) | (
            (ta - grid.dt <= stop) & (stop <= tb + grid.dt)
        )
    decimable = ~wide & ~hard & (amp > 0)
    top = grid.bin_lo + grid.num_freqs - 1
    below = xp.maximum(xp.abs(lo), xp.abs(hi)) < grid.bin_lo  # j and -j below the band
    above = (lo > top) & (hi < N - top)  # j above the band, -j = N - j too
    return lo, hi, D, M, decimable, decimable & (below | above)


def _hard_edge(summary, family, ta, tb, amp, tol):
    """Bool, the piece ``[ta, tb]`` [s] overlaps a hard edge zone of its family (arrays that
    broadcast together).

    An end of the track is hard when the envelope at its edge knot (``edge_lo`` / ``edge_hi``)
    exceeds ``tol`` times the piece's largest envelope ``amp``. A not-a-knot spline rings around
    such a jump (about 0.27 per knot), so the knot summaries are wrong near it. The zone runs from
    the span's end to ``n_in`` knots inside the track. Outside, the ringing reaches ``reach``
    knots (``edge_lo - knot_lo``; ``knot_hi - edge_hi`` at the other end) before it falls below
    ``SPAN_FLOOR``; inside it only has to fall below ``tol``, so at the same decay per knot
    ``n_in = max(2, ceil(2 reach ln(tol) / ln(SPAN_FLOOR)))``, the factor 2 a margin for knot
    spacings that differ on the two sides (14 knots for a reach of 31 at 1e-4). A heuristic: the
    decay per knot depends on the spacings; the a-posteriori check guards the cells just inside.
    """
    xp = get_array_module(amp)
    knots, last = summary.knots, summary.knots.shape[1] - 1
    lo, hi = summary.knot_lo[family], summary.knot_hi[family]
    edge_lo, edge_hi = summary.edge_lo[family], summary.edge_hi[family]
    ratio = 2.0 * np.log(tol) / np.log(SPAN_FLOOR)  # host scalar

    def inward(reach):
        return xp.maximum(2, xp.ceil(ratio * xp.maximum(reach, 0))).astype(xp.int64)

    lo_end = knots[family, xp.minimum(edge_lo + inward(edge_lo - lo), last)]
    hi_start = knots[family, xp.maximum(edge_hi - inward(hi - edge_hi), 0)]
    in_lo = (ta <= lo_end) & (tb >= knots[family, lo])
    in_hi = (tb >= hi_start) & (ta <= knots[family, hi])
    jump_lo = summary.amp[family, edge_lo] > tol * amp
    jump_hi = summary.amp[family, edge_hi] > tol * amp
    return (jump_lo & in_lo) | (jump_hi & in_hi)


def _full_cadence_rule(cells, D, M, forced, summary, grid, fft_weight, buffered=None):
    """Which cells to do at full cadence: the ``forced`` ones, and those for which it is cheaper,
    ``ext * members + fee <= ceil(ext / D) * members + fft_weight * nch * M`` with ``ext = e + h_r
    - a + h_l`` and ``fee = fft_weight * nch * N / 2``, the real FFT of a (row, segment) buffer.
    ``D, M`` are the candidate decimation; ``cells.D`` is not read.

    The fee is charged on a first pass, and not on a second one for the (row, segment) pairs that
    have a buffer anyway: ``buffered`` ones, and those the first pass gives one. A cell's decision
    depends only on the cells of its own (row, segment).

    Returns:
        ``(full (C,) bool, buffered)``, ``buffered`` as :func:`full_cadence_pairs` after the
        decision.
    """
    xp = cells.xp
    nch, NT = summary.num_channels, grid.start.size
    members = summary.num_members[cells.family]
    ext = cells.e + cells.h_r - cells.a + cells.h_l
    decimated = -(-ext // D) * members + fft_weight * nch * M
    pair = cells.row * NT + cells.segment
    fee = fft_weight * nch * grid.nperseg / 2
    if buffered is None:
        buffered = xp.zeros(summary.num_rows * NT + 1, dtype=bool)
    for _ in range(2):  # the two passes
        full = forced | (ext * members + xp.where(buffered[pair], 0.0, fee) <= decimated)
        buffered = full_cadence_pairs(cells, summary.num_rows, NT, full, buffered)
    return full, buffered


# ------------------------------------------------------------------------------------------------
# the partition
# ------------------------------------------------------------------------------------------------
@dataclass(frozen=True, eq=False)  # array fields: equality is identity
class _Tree:
    """The spans being partitioned, as ``(P, 1)`` columns, and the bounds of their nodes.

    Node ``i`` of level ``l`` of a span ``[a0, a0 + size)`` is the samples ``[bound(i, l),
    bound(i + 1, l))``, ``bound(i, l) = a0 + round(i size / 2^l)``: the two nodes of level
    ``l + 1`` under it tile it exactly.
    """

    family: Any
    first: Any  # time of the segment's sample 0 [s]
    a0: Any
    size: Any
    members: Any

    def bound(self, index, level):
        """``a0 + round(index size / 2^level)``, halves rounded up, in integers; ``index`` and
        ``level`` broadcast against ``(P, 1)``."""
        return self.a0 + (2 * index * self.size + 2**level) // 2 ** (level + 1)


def _partition(summary, grid, tol, constants, spans, depth, fft_weight):
    """The leaves of the tree of every span, down to ``depth`` levels below it.

    Costs of every node (:func:`_node_costs`), the cheapest leaves (:func:`_select`) on two
    passes: the real FFT of a (row, segment)'s full-cadence buffer is charged to each node at full
    cadence on the first, and not charged on the second where the first gives that (row, segment)
    a node at full cadence anyway; then the 2:1 balance (:func:`_balance`). Crossfade half-widths:
    a quarter of the shorter of two neighbouring leaves.

    Returns:
        ``(cells, levels)``: the leaves as cells, pair-major and in sample order (``D = 1``,
        ``j_c = 0`` until :func:`plan_cells` settles them), empty leaves left out; and the host
        iterations over tree levels.
    """
    xp = spans.xp
    N, NT = grid.nperseg, grid.start.size

    def column(x):
        return x[:, None]

    tree = _Tree(
        family=column(spans.family),
        first=column(_first_time(grid, spans.segment, xp)),
        a0=column(spans.a),
        size=column(spans.e - spans.a),
        members=column(summary.num_members[spans.family]),
    )
    costs = [_node_costs(summary, grid, tol, constants, tree, level) for level in range(depth + 1)]
    weight = fft_weight * summary.num_channels
    fee = weight * N / 2
    leaf, full = _select(costs, xp.full((spans.size, 1), fee), weight)
    size = summary.num_rows * NT + 1
    pair = spans.row * NT + spans.segment
    buffered = xp.zeros(size, dtype=bool)
    buffered[xp.where(full.any(axis=1), pair, size - 1)] = True
    leaf, _ = _select(costs, column(xp.where(buffered[pair], 0.0, fee)), weight)
    leaf = _balance(leaf, depth)
    levels = (depth + 1) + 2 * 2 * (depth + 1) + depth  # the loops above, _select's, _balance's
    return _leaves(spans, tree, leaf, depth), levels


def _node_costs(summary, grid, tol, constants, tree, level):
    """The cost terms of the nodes of one level, each ``(P, 2^level)``.

    Query the knot and hard-edge ranges over the samples the node could evaluate,
    including a crossfade on each internal boundary. A shorter selected neighbour
    can narrow the final crossfade, so the final leaves are fitted again.

    Returns:
        ``(decimated, full, decimable, M, skip)``: the evaluations decimated and at full cadence;
        :func:`_fit`'s ``decimable`` and FFT length ``M`` (its points are weighed by
        :func:`_select`); ``skip``, empty or dropped (no cost).
    """
    xp = get_array_module(tree.a0)
    dt = grid.dt
    index = xp.arange(2**level + 1)
    bounds = tree.bound(index, level)
    a, e = bounds[:, :-1], bounds[:, 1:]
    length = e - a
    half = _halfwidth(length, xp)
    h_l = xp.where(a > tree.a0, half, 0)
    h_r = xp.where(e < tree.a0 + tree.size, half, 0)
    ta = tree.first + (a - h_l) * dt
    tb = tree.first + (e + h_r - 1) * dt
    ranges = _ranges(summary, tree.family, ta, xp.maximum(ta, tb))
    piece = _Piece(a, e, h_l, h_r)
    _, _, D, M, decimable, dropped = _fit(
        summary, grid, tol, constants, tree.family, ta, tb, ranges, piece
    )
    ext = length + h_l + h_r
    return -(-ext // D) * tree.members, ext * tree.members, decimable, M, (length == 0) | dropped


@dataclass(frozen=True, eq=False)
class _Piece:
    """Samples ``[a, e)`` of a segment with crossfade half-widths ``h_l, h_r`` (arrays): what
    :func:`_fit` reads of a tree node (a :class:`CellTable` has the same fields)."""

    a: Any
    e: Any
    h_l: Any
    h_r: Any


def _select(costs, fee, weight):
    """The cheapest leaves of every tree.

    Bottom-up: a node's cost is ``0`` when skipped, else its evaluations decimated plus ``weight
    * M`` (``weight = fft_weight * nch``: its complex FFT points) or at full cadence plus ``fee``,
    the cheaper (full cadence alone when it is not decimable); ``best = min(cost, best of its two
    halves)``, the node kept on a tie. Top-down, the leaf of a finest node is its first kept
    ancestor.

    Args:
        costs: Per level, :func:`_node_costs`.
        fee: ``(P, 1)``, the real FFT of each span's (row, segment) buffer.

    Returns:
        ``(leaf, full)``, each ``(P, 2^depth)`` per finest node: the level of its leaf, and
        whether that leaf is at full cadence.
    """
    depth = len(costs) - 1
    xp = get_array_module(fee)
    keep, best, total = [None] * (depth + 1), None, []
    for level in range(depth, -1, -1):  # host loop over tree levels (bottom-up)
        decimated, full, decimable, M, skip = costs[level]
        decimated, full = decimated + weight * M, full + fee
        at_full = ~skip & (~decimable | (full <= decimated))
        cost = xp.where(skip, 0.0, xp.where(at_full, full, decimated))
        total.append(at_full)
        if best is None:
            keep[level], best = xp.ones(cost.shape, dtype=bool), cost
        else:
            halves = best[:, 0::2] + best[:, 1::2]
            keep[level] = cost <= halves
            best = xp.where(keep[level], cost, halves)
    total = total[::-1]
    index = xp.arange(2**depth)
    leaf = xp.full(keep[depth].shape, depth, dtype=xp.int64)
    full = xp.zeros(leaf.shape, dtype=bool)
    done = xp.zeros(leaf.shape, dtype=bool)
    for level in range(depth + 1):  # host loop over tree levels (top-down)
        node = index >> (depth - level)
        here = keep[level][:, node] & ~done
        leaf = xp.where(here, level, leaf)
        full = full | (here & total[level][:, node])
        done = done | here
    return leaf, full


def _balance(leaf, depth):
    """Halve leaves until neighbouring leaves are within one level (their lengths within a factor
    two, up to rounding): a leaf more than one level coarser than a neighbour is replaced by its
    two halves, ``depth`` passes (enough: each pass settles one more level of difference).

    Args:
        leaf: ``(P, 2^depth)``, the level of the leaf of each finest node.
    """
    xp = get_array_module(leaf)
    P = leaf.shape[0]
    index = xp.arange(2**depth)
    heap = 2 ** (depth + 1)
    owner = xp.arange(P)[:, None] * heap
    for _ in range(depth):  # host loop over tree levels (at most depth passes)
        width = 2 ** (depth - leaf)
        before = xp.concatenate([leaf[:, :1], leaf[:, :-1]], axis=1)
        after = xp.concatenate([leaf[:, 1:], leaf[:, -1:]], axis=1)
        coarse = ((index % width == 0) & (before > leaf + 1)) | (
            ((index + 1) % width == 0) & (after > leaf + 1)
        )
        # a leaf is halved when any of its finest nodes asks for it: one flag per tree node
        key = owner + 2**leaf + (index >> (depth - leaf))
        flag = xp.zeros(P * heap + 1, dtype=bool)
        flag[xp.where(coarse, key, P * heap)] = True
        leaf = leaf + flag[key]
    return leaf


def _leaves(spans, tree, leaf, depth) -> CellTable:
    """The cells of the leaves: pair-major, in sample order, empty leaves left out (one
    read-back: their number); crossfade widths from the shorter neighbour."""
    xp = spans.xp
    index = xp.arange(2**depth)
    node = index >> (depth - leaf)
    a, e = tree.bound(node, leaf), tree.bound(node + 1, leaf)
    p, j = xp.nonzero((index % 2 ** (depth - leaf) == 0) & (e > a))  # read-back: the cells
    a, e = a[p, j], e[p, j]
    count = p.shape[0]
    length = e - a
    h = xp.where(p[1:] == p[:-1], _halfwidth(xp.minimum(length[1:], length[:-1]), xp), 0)
    zero = xp.zeros(1, dtype=xp.int64)
    h_l = xp.concatenate([zero, h])[:count]
    h_r = xp.concatenate([h, zero])[:count]
    return CellTable(spans.row[p], spans.family[p], spans.segment[p], a, e, h_l, h_r, 1, 0)

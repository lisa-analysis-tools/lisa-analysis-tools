"""Planning of the direct STFT: how each piece of a segment is transformed.

A segment of ``N = nperseg`` samples is cut into *cells*, each weighted by ``window * crossfade``
(the crossfades of neighbouring cells add to one, so the cells sum to the windowed segment). A cell
is heterodyned to a bin ``j_c``, sampled every ``D``-th sample and transformed with an FFT of
``M = N / D`` points, whose outputs are the segment's bins ``j_c + m``; or, when no decimation
holds its band, it is done at full cadence (``D = 1``).

This module holds the table of cells (:class:`CellTable`), the planner (:func:`plan_cells`: the
cells of every live (row, family, segment), with their band, crossfades, ``D`` and ``j_c``) and
:func:`escalate`, the new ``D`` of a cell that failed the executor's check. The constants of a
(grid, tol) they use (margins, crossfades, ladder) are in :mod:`.margins`. The planner is array
code with no loop over rows, families, segments or cells; a cell's plan depends on its own row
only.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from typing import Any

import numpy as np

from ..utils.utility import get_array_module
from .margins import _grid_arrays, crossfade_margin, pick, plan_constants
from .tracks import SPAN_FLOOR, KnotSummary, range_max, range_min

__all__ = [
    "CellTable",
    "DEFAULT_DEPTH",
    "FFT_WEIGHT",
    "plan_cells",
    "escalate",
    "full_cadence_pairs",
    "live_pairs",
]

#: ``max_depth`` of :func:`plan_cells` when none is given: one cell per live (row, family,
#: segment) (the partition of a segment into finer cells is not implemented yet).
DEFAULT_DEPTH = 0
#: The cost of one complex FFT point in evaluations, for the planner: the prototype's guess, not a
#: measurement.
FFT_WEIGHT = 0.5
#: A cell's band is given at least this many bins (the ladder's shortest FFT).
MIN_BINS = 16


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
    last = first + (grid.nperseg - 1) * grid.dt
    overlap = (first <= summary.t_hi[:, None]) & (last >= summary.t_lo[:, None])
    return xp.nonzero(summary.live[:, None] & overlap)


def plan_cells(
    summary: KnotSummary,
    grid,
    tol,
    *,
    max_depth=0,
    min_cell=64,
    fft_weight=FFT_WEIGHT,
    info: dict | None = None,
) -> CellTable:
    """The cells of every live (row, family, segment) and how each is transformed.

    Depth 0 (the only depth implemented): one cell per (row, family, segment) whose segment
    overlaps the family's active span: the segment's samples inside the span, no crossfade. Each
    cell then gets its band (:func:`_cell_band`), ``(D, M)`` from the ladder, ``j_c`` the band's
    centre. It is done at full cadence (``D = 1``) when it has no usable band: only ``D <= 2``
    holds it (:func:`_ladder_fit`), it overlaps a hard edge of the track, or its envelope is zero
    at all its knots (the spline's ringing between zero knots, inside the span); or when full
    cadence is the cheaper (:func:`_full_cadence_rule`). A cell that could be decimated is dropped
    when its band with margins lies wholly outside the grid's band (both sides of the fold): what
    it would add there is its leakage tail, below ``tol`` of its own norm by construction of the
    margins (the one exemption from the tolerance on the kept bins).

    Args:
        summary: ``knot_summary(tracks)``.
        grid: The STFT grid.
        tol: Tolerance (> 0) of the margins.
        max_depth: Levels of the partition of a segment; only 0 so far.
        min_cell: Shortest cell [samples] of the partition (not used at depth 0).
        fft_weight: Cost of one complex FFT point in evaluations.
        info: When a dict, it receives ``dropped``: ``(row, segment)`` int ``xp`` arrays, the
            distinct pairs that had a cell dropped by the band rule (one more read-back); and
            ``tree_levels``, the levels of the partition visited (1 at depth 0).

    Returns:
        The cells, family-major (so row-major), segments ascending within a family. Each row's
        cells depend on that row only. Read-backs: the number of live pairs and of kept cells.
    """
    if max_depth != 0:
        raise NotImplementedError("plan_cells: only max_depth = 0 is implemented so far.")
    xp = get_array_module(summary.knots)
    N, NT = grid.nperseg, grid.start.size
    constants = plan_constants(grid, tol, xp)
    cells = _spans(summary, grid, xp)
    lo, hi, amp, hard = _cell_band(summary, grid, tol, constants, cells)
    # the width as a float clamped before the int cast: a band may be infinite
    need = xp.maximum(xp.minimum(hi - lo + 1, N + 1), MIN_BINS).astype(xp.int64)
    D, M, wide = _ladder_fit(constants.ladder, need, xp)
    decimable = ~wide & ~hard & (amp > 0)  # the band is believed and a decimated FFT holds it
    top = grid.bin_lo + grid.num_freqs - 1
    below = xp.maximum(xp.abs(lo), xp.abs(hi)) < grid.bin_lo  # j and -j below the band
    above = (lo > top) & (hi < N - top)  # j above the band, -j = N - j too
    dropped = decimable & (below | above)
    if info is not None:
        pair = xp.unique((cells.row * NT + cells.segment)[dropped])
        info["dropped"] = (pair // NT, pair % NT)
        info["tree_levels"] = 1  # depth 0: the whole segment only
    keep = xp.nonzero(~dropped)[0]  # read-back: the kept cells
    cells = cells.take(keep)
    lo, hi, D, M, decimable = (x[keep] for x in (lo, hi, D, M, decimable))
    full, _ = _full_cadence_rule(cells, D, M, ~decimable, summary, grid, fft_weight)
    # j_c from finite bands only (a full-cadence cell's band may be infinite); the offsets of an
    # FFT of M points are [-M/2, M/2), so the upper middle covers [lo, hi] when M = hi - lo + 1
    j_c = (xp.where(full, 0.0, lo) + xp.where(full, 0.0, hi) + 1) // 2
    return replace(cells, D=xp.where(full, 1, D), j_c=j_c.astype(xp.int64))


def escalate(
    cells: CellTable, summary: KnotSummary, grid, tol, buffered, forced=None, fft_weight=FFT_WEIGHT
):
    """New ``D`` for decimated cells that failed the executor's check: the shortest ladder FFT
    with at least twice their bins (same ``j_c``), or full cadence when that ``D`` would be 2 or
    less, when ``forced``, or when full cadence is then the cheaper (:func:`_full_cadence_rule`).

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


def _spans(summary, grid, xp) -> CellTable:
    """Level 0: per live (family, segment), the samples ``[a, e)`` of the segment inside the
    family's active span, one more on each side (the executor's sample times ``t0 + (start + n)
    dt`` may round across a knot; a sample outside the knots evaluates to exactly zero)."""
    N, dt = grid.nperseg, grid.dt
    _, start = _grid_arrays(grid, xp)
    family, segment = live_pairs(summary, grid, xp)
    first = grid.t0 + start[segment] * dt
    # indices clamped in floating point before the integer cast
    a = xp.clip(xp.ceil((summary.t_lo[family] - first) / dt) - 1, 0, N).astype(xp.int64)
    e = xp.clip(xp.floor((summary.t_hi[family] - first) / dt) + 2, 0, N).astype(xp.int64)
    return CellTable(summary.row[family], family, segment, a, e, 0, 0, 1, 0)


def _cell_band(summary, grid, tol, constants, cells):
    """The band of arbitrary cells (any ``[a, e)``, any crossfades), from the knots that bracket
    the samples ``[a - h_l, e + h_r)``.

    Band ``[floor((nu_lo - dnu) T - K), ceil((nu_hi + dnu) T + K)]`` [bins], ``T`` the segment's
    duration: ``nu_lo, nu_hi`` the family's frequency range over those knots, ``dnu = ln(1 / tol)
    max |dc/dt| / max |c| / 2 pi`` for the envelope, ``K`` the largest leakage margin of the cell's
    edges: the window's where the cell touches the segment's edge, the crossfades' elsewhere.

    Returns:
        ``(lo, hi, amp, hard)``, each (C,): ``lo, hi`` float64 band edges [bins] (unbounded where
        the envelope varies too fast for any decimation), ``amp`` the largest ``|c|`` over the
        knots (0: only the spline's ringing between zero knots), ``hard`` the cell overlaps a hard
        edge (:func:`_hard_edge`).
    """
    xp = cells.xp
    N, dt = grid.nperseg, grid.dt
    _, start = _grid_arrays(grid, xp)
    family = cells.family
    first = grid.t0 + start[cells.segment] * dt
    ta = first + (cells.a - cells.h_l) * dt
    tb = first + (cells.e + cells.h_r - 1) * dt
    i0, i1 = summary.interval(family, ta), summary.interval(family, tb) + 2
    amp = range_max(summary.amp_max, family, i0, i1)
    rate = range_max(summary.damp_max, family, i0, i1) / xp.where(amp > 0, amp, 1.0)
    dnu = np.log(1.0 / tol) / (2 * np.pi) * rate
    sides = xp.maximum(
        crossfade_margin(constants.g, N, cells.h_l, xp),
        crossfade_margin(constants.g, N, cells.h_r, xp),
    )
    touches = (cells.a == 0) | (cells.e == N)
    K = xp.maximum(sides, xp.where(touches, constants.margin, 0))
    T = grid.duration
    lo = xp.floor((range_min(summary.nu_lo_min, family, i0, i1) - dnu) * T - K)
    hi = xp.ceil((range_max(summary.nu_hi_max, family, i0, i1) + dnu) * T + K)
    return lo, hi, amp, _hard_edge(summary, family, ta, tb, amp, tol)


def _hard_edge(summary, family, ta, tb, amp, tol):
    """(C,) bool: the cell ``[ta, tb]`` [s] overlaps a hard edge zone of its family.

    An end of the track is hard when the envelope at its edge knot (``edge_lo`` / ``edge_hi``)
    exceeds ``tol`` times the cell's largest envelope ``amp``. A not-a-knot spline rings around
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

"""The direct STFT (:func:`direct_stft`) and its executor, which transforms a given table of cells.

:func:`direct_stft` plans the cells (:func:`~lisatools.direct_stft.plan.plan_cells`), transforms
them, checks every decimated cell a posteriori and redoes the failed ones with a wider band or at
full cadence, round after round, until none fails. :func:`dense_stft` is its reference.

A *cell* (:class:`CellTable`) is a stretch ``[a, e)`` of a segment's samples for one family of
one row, with crossfades of half-widths ``h_l, h_r`` centred on ``a`` and ``e`` (the crossfades
of neighbouring cells add to one), transformed in one of two ways:

* **Decimated** (``D > 1``, ``M = nperseg // D``): heterodyned to the bin ``j_c``, sampled at
  ``n = D k'`` and transformed with an FFT of ``M`` points whose outputs are the segment's bins
  ``j_c + m``, ``m`` in ``[-M/2, M/2)``. Its only error is the alias of what lies outside them.
* **Full cadence** (``D = 1``): ``crossfade * Re zt`` at every sample into one real buffer per
  (row, segment), transformed once as :meth:`SegmentGrid.transform` does, as the dense template is.

Batched array code (NumPy or CuPy, from the tracks): host loops only over the distinct FFT
lengths, workspace tiles, check rounds and (in the planner) tree levels, and array sizes read back to
allocate. The grid's window and segment starts are copied to the device once per grid
(``margins._grid_arrays``). A row's result
does not depend on the other rows of the batch: bitwise on NumPy, where complex products are
written in real arithmetic (every step one correctly rounded operation, whatever loop NumPy picks
for an element). Repeated indexed adds run in table order on both backends.
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import replace

import numpy as np

from ..reftemplate.grid import SegmentGrid
from ..utils.utility import asnumpy, get_array_module
from ._family import prepare_family_track
from ._tiling import DEFAULT_MAX_PAIRS, Workspace, ordered_add_at as _add_at
from .margins import KAPPA, _grid_arrays, crossfade, plan_constants
from .plan import CellTable, escalate, full_cadence_pairs, live_pairs, plan_cells
from .tracks import CubicTracks, KnotSummary, evaluate, knot_summary

__all__ = [
    "CellTable",
    "DEFAULT_MAX_PAIRS",
    "KAPPA",
    "TOL_FLOOR",
    "direct_stft",
    "transform_cells",
    "dense_stft",
]

#: Below this tolerance :func:`direct_stft` returns :func:`dense_stft`: the band and check
#: heuristics are calibrated for ``TOL_FLOOR <= tol <= 1e-2``, and the spline tracks' own spectral
#: tail sits near 1e-7.
TOL_FLOOR = 1e-6

#: The stages timed in ``stats["seconds"]``. ``decimated`` and ``full_cadence`` are the sums of
#: their two parts: ``*_evaluate`` (samples, weights, track evaluation, writing the FFT input) and
#: ``decimated_fft`` (the batched FFTs and what reads them: energies, fold) / ``full_cadence_rfft``
#: (the batched real FFTs, added to the template).
_STAGES = (
    "plan",
    "decimated",
    "decimated_evaluate",
    "decimated_fft",
    "check",
    "accumulate",
    "full_cadence",
    "full_cadence_evaluate",
    "full_cadence_rfft",
)


def direct_stft(
    tracks: CubicTracks,
    grid: SegmentGrid,
    tol=1e-5,
    *,
    max_depth=None,
    max_pairs=DEFAULT_MAX_PAIRS,
    family_backend="array",
    stats: dict | None = None,
):
    """The STFT template of the tracks on the grid, built from short decimated FFTs to ``tol``.

    Plans the cells (:func:`~lisatools.direct_stft.plan.plan_cells`), transforms the decimated
    ones and checks them: a cell fails when the energy in the outer eighth of its bins exceeds
    ``KAPPA * tol**2 * E / n``, with ``E`` what its (row, segment)'s decimated cells (all
    families) put on the grid's kept bins after the conjugate fold (``band_energy``) and ``n``
    their number, both fixed after the first pass; where ``E = 0`` every cell with outer energy
    fails and goes straight to full cadence. Failed cells are redone with at least twice the band,
    or at full cadence (:func:`~lisatools.direct_stft.plan.escalate`), until none fails: a host
    loop over check rounds, one scalar read-back each. The spectra that pass are added round by
    round, in table order (failed ones zeroed); then the full-cadence buffers are transformed. A row's
    result depends on that row only. Finally compare accepted outer energies to
    the combined power of each completed segment, including full-cadence cells.
    Recompute a segment at full cadence when destructive interference invalidates
    its earlier energy budget.

    The accuracy target is a relative L2 difference of at most ``tol`` from :func:`dense_stft`,
    per row and segment over channels and retained bins. The leakage checks are empirical.
    Rows with summed sample replacements use an exact windowed transform for every
    intersecting segment, including segments outside the fitted cubic span.
    Modulation of the track envelope can alias into the carrier under decimation. Cells whose
    estimated band and margins lie wholly outside the grid also omit their leakage tails
    (``dropped_pairs``). Use :func:`dense_stft` to validate new track or window families.

    Args:
        tracks: The components (they set ``xp``).
        grid: The STFT grid.
        tol: That tolerance. The heuristics are calibrated for ``TOL_FLOOR <= tol <= 1e-2``;
            ``tol < TOL_FLOOR`` (zero included) returns :func:`dense_stft`. Default ``1e-5``
            (since 2026-12-16; ``1e-4`` before): at ``1e-4``, Run 2 sources 7, 10 and 13 lose
            9.64, 1.01 and 0.023 log-likelihood units against the dense template of the same
            tracks; at ``1e-5`` the weighted residuals of all three fall below 0.007 (a loss
            below 2e-5; ``docs/direct_stft/weighted-fac6446c.md``).
        max_depth: Levels of the partition of a (row, family, segment)'s span into cells
            (:func:`~lisatools.direct_stft.plan.plan_cells`): ``"full"`` for the full depth
            (``plan.full_depth``); an integer, clamped to it; 0, one cell per span; None,
            ``plan.DEFAULT_DEPTH``.
        family_backend: Ordered family sampler. ``"array"`` uses NumPy/CuPy, ``"native"``
            requires the compiled CPU/CUDA kernel, and ``"jax"`` uses JAX. Compiled
            samplers pack one copy of the cubics per execution, shared across tiles and retries.
        max_pairs: Positive limit on member slots per spline evaluation (including padding).
            None uses whole batches. FFT batches hold at most this many time samples per
            channel, or one complete transform if longer. The first check must retain the
            folded spectra of at least one (row, segment) to avoid recomputing its FFTs.
            Output, tracks, planner tables, per-cell metadata and FFT-library scratch are
            additional. Scale the limit down for more channels or less free device memory.
        stats: When a dict, it receives (the same keys at every ``tol``): ``cells`` (planned),
            ``redone`` (cells redone, over all rounds), ``check_rounds``, ``evaluations`` and
            ``evaluations_full`` (member-sample pairs, redone ones included), ``fft_points``
            (``{M: complex points}`` over all rounds), ``full_buffers`` ((row, segment) pairs with
            a full-cadence buffer), ``coherent_rechecks`` (segments rebuilt after cancellation),
            ``repeated_full_buffers`` (rebuilt segments with an earlier full buffer), ``rfft_points``, ``seconds`` per stage (``plan``,
            ``decimated``, ``check``, ``accumulate``, ``full_cadence``, and the two parts of
            ``decimated`` and of ``full_cadence``, see ``_STAGES``; the device synchronised
            around each), ``host_steps`` (``fft_lengths``: distinct FFT lengths summed over rounds;
            ``chunks``: actual spline-evaluation tiles;
            ``check_rounds``; ``tree_levels``: the planner's host
            iterations over tree levels, 1 at depth 0, 0 on the dense path) and
            ``dropped_pairs`` (``(row, segment)`` ``xp`` arrays: the pairs with a cell dropped by
            the band rule).

    Returns:
        ``(R, nch, NT, NF)`` complex128 template.
    """
    xp = tracks.xp
    work = Workspace(max_pairs, family_backend)
    seconds = None if stats is None else dict.fromkeys(_STAGES, 0.0)
    if tol < TOL_FLOOR:
        return _dense(tracks, grid, seconds, stats, work)
    with _stage(seconds, "plan", xp):
        # the planner reads ranges of knots within one segment: tables capped there
        summary = knot_summary(tracks, max_span=grid.duration)
        planned = None if stats is None else {}
        cells = plan_cells(summary, grid, tol, max_depth=max_depth, info=planned)
        windows = tracks.replacements.segments(grid) if tracks.replacements is not None else None
        if windows is not None:
            mask = xp.asarray(windows[1])
            cells = cells.take(~mask[cells.row, cells.segment])
            if planned is not None:
                row, seg = planned["dropped"]
                keep = ~mask[row, seg]
                planned["dropped"] = row[keep], seg[keep]
        table = plan_constants(grid, tol, xp).table
    R, NT = tracks.num_rows, grid.start.size
    out = xp.zeros((R, tracks.num_channels, NT, grid.num_freqs), dtype=xp.complex128)
    buffered = full_cadence_pairs(cells, R, NT)
    full, todo = [cells.take(cells.D == 1)], cells.take(cells.D > 1)
    fft_points, redone, rounds, lengths = {}, 0, 0, 0
    total, number = xp.zeros(R * NT), xp.zeros(R * NT)
    decimated = 0  # member-sample pairs of the decimated rounds (0-d on the device)
    indices = xp.flatnonzero(cells.D > 1)
    accepted = xp.full(cells.size, -1.0)
    while todo.size:  # host loop over the check rounds
        rounds += 1
        measured, points = _checked_round(
            tracks, summary, grid, todo, table, out, work, rounds == 1, total, number, tol, seconds
        )
        with _stage(seconds, "check", xp):
            accepted[indices] = measured
            fail = measured < 0
            pair = todo.row * NT + todo.segment
            failed = int(xp.count_nonzero(fail))  # the round's read-back
        decimated = decimated + _evaluations(summary, todo)[0]
        lengths += len(points)
        for length, count in points.items():
            fft_points[length] = fft_points.get(length, 0) + count
        if not failed:
            break
        redone += failed
        with _stage(seconds, "check", xp):
            forced = total[pair[fail]] == 0
            again, buffered = escalate(todo.take(fail), summary, grid, tol, buffered, forced)
            full.append(again.take(again.D == 1))
            keep = again.D > 1
            todo = again.take(keep)
            indices = indices[fail][keep]
    with _stage(seconds, "full_cadence_evaluate", xp):
        full = _join_full_cells(CellTable.concatenate(full))
    buffers = _full_cadence(tracks, summary, grid, full, table, out, work, seconds)
    with _stage(seconds, "check", xp):
        rejected = _coherent_rechecks(out, cells, accepted, number, buffered, tol, work)
    extra = None
    repeated = 0
    if rejected.size:
        with _stage(seconds, "full_cadence_evaluate", xp):
            repair = xp.zeros(R * NT, dtype=bool)
            repair[rejected] = True
            dense = _dense_cells(summary, grid, xp)
            extra = dense.take(repair[dense.row * NT + dense.segment])
            out[rejected // NT, :, rejected % NT, :] = 0
        _full_cadence(tracks, summary, grid, extra, None, out, work, seconds)
        if stats is not None:
            repeated = int(xp.count_nonzero(buffered[rejected]))
            buffers += rejected.size - repeated
            redone += int(
                xp.count_nonzero((accepted >= 0) & repair[cells.row * NT + cells.segment])
            )
            row, seg = planned["dropped"]
            keep = ~repair[row * NT + seg]
            planned["dropped"] = (row[keep], seg[keep])
    merged_buffers, merged_evals = _replace_windows(tracks, summary, grid, windows, out, work, seconds)
    buffers += merged_buffers
    if stats is not None:
        evaluations, at_full = _evaluations(summary, full)
        if windows is not None:
            stats["replacement_segments"] = merged_buffers
        if extra is not None:
            dense_evals = _evaluations(summary, extra)[0]
            evaluations += dense_evals
            at_full += dense_evals
        stats.update(
            cells=cells.size,
            redone=redone,
            check_rounds=rounds,
            evaluations=int(decimated + evaluations) + merged_evals,
            evaluations_full=int(at_full) + merged_evals,
            fft_points=fft_points,
            dropped_pairs=planned["dropped"],
        )
        _finish(
            stats,
            tracks,
            grid,
            seconds,
            buffers,
            lengths,
            planned["tree_levels"],
            work,
            rechecks=rejected.size,
            repeated=repeated,
        )
    return out


def _dense(tracks, grid, seconds, stats, work, summary=None):
    """:func:`dense_stft` (the same operations), with ``stats`` filled with the keys
    :func:`direct_stft` fills: the knot summary and the table timed as ``plan``."""
    xp = tracks.xp
    with _stage(seconds, "plan", xp):
        summary = knot_summary(tracks) if summary is None else summary
        cells = _dense_cells(summary, grid, xp)
        windows = tracks.replacements.segments(grid) if tracks.replacements is not None else None
        if windows is not None:
            cells = cells.take(~xp.asarray(windows[1])[cells.row, cells.segment])
    shape = (tracks.num_rows, tracks.num_channels, grid.start.size, grid.num_freqs)
    out = xp.zeros(shape, dtype=xp.complex128)
    buffers = _full_cadence(tracks, summary, grid, cells, None, out, work, seconds)
    merged_buffers, merged_evals = _replace_windows(tracks, summary, grid, windows, out, work, seconds)
    buffers += merged_buffers
    if stats is not None:
        evaluations, at_full = _evaluations(summary, cells)
        if windows is not None:
            stats["replacement_segments"] = merged_buffers
        none = xp.zeros(0, dtype=xp.int64)
        stats.update(
            cells=cells.size,
            redone=0,
            check_rounds=0,
            evaluations=int(evaluations) + merged_evals,
            evaluations_full=int(at_full) + merged_evals,
            fft_points={},
            dropped_pairs=(none, none),
        )
        _finish(stats, tracks, grid, seconds, buffers, 0, 0, work)
    return out


def _finish(
    stats, tracks, grid, seconds, buffers, lengths, levels, work, *, rechecks=0, repeated=0
):
    """The keys of ``stats`` that both paths of :func:`direct_stft` fill alike."""
    seconds["decimated"] = seconds["decimated_evaluate"] + seconds["decimated_fft"]
    seconds["full_cadence"] = seconds["full_cadence_evaluate"] + seconds["full_cadence_rfft"]
    stats.update(
        full_buffers=buffers,
        rfft_points=(buffers + repeated) * tracks.num_channels * grid.nperseg,
        coherent_rechecks=rechecks,
        repeated_full_buffers=repeated,
        seconds=seconds,
        host_steps=dict(
            fft_lengths=lengths,
            check_rounds=stats["check_rounds"],
            tree_levels=levels,
            chunks=work.chunks,
        ),
    )


def transform_cells(
    tracks: CubicTracks,
    summary: KnotSummary,
    grid: SegmentGrid,
    cells: CellTable,
    crossfade_table,
    out=None,
    *,
    validate=True,
    max_pairs=DEFAULT_MAX_PAIRS,
    family_backend="array",
):
    """Transform the cells of a table and add them to a template.

    The decimated cells first (:func:`_transform_decimated`, then :func:`_accumulate`), then the
    full-cadence ones (:func:`_full_cadence`); the steps can be called apart, e.g. to check the
    decimated spectra before adding them.

    Args:
        tracks: The components (they set ``xp``).
        summary: ``knot_summary(tracks)``: families, members and their signs.
        grid: The STFT grid.
        cells: The cells.
        crossfade_table: From :func:`~lisatools.direct_stft.margins.design_crossfade`, best passed
            already on ``xp`` (then it is not copied); None for a table without crossfades.
        out: ``(R, nch, NT, NF)`` complex128 template to add to; default zeros.
        validate: Check the table (one read-back; ``ValueError`` naming the rules broken).
            False for tables that hold the rules by construction (the planner's).
        family_backend: Family sampler as in :func:`direct_stft`.
        max_pairs: Workspace limit as in :func:`direct_stft`.

    Returns:
        ``(out, info)``, ``info`` a dict:

        * ``evaluations``: member-sample pairs evaluated; ``evaluations_full``: those at full
          cadence. 0-d ``xp`` integers, left on the device.
        * ``fft_points``: ``{M: complex FFT points (cells x nch x M)}`` per decimated length.
        * ``full_buffers``: the (row, segment) buffers at full cadence; ``rfft_points``: their
          real FFT points.
        * ``energy``, ``outer_energy``: ``(cells,)`` ``xp`` float64, ``sum |Z|^2`` over the
          channels and all ``M`` bins of a cell / over its outer eighth, ``|m| >= 7 M // 16``;
          0 at ``D = 1``. What the a-posteriori check reads.
        * ``band_energy``: ``(cells,)``, what a cell puts on the grid's kept bins after the
          conjugate fold, in the units of ``energy`` (:func:`_fold`); 0 at ``D = 1``.
    """
    xp = tracks.xp
    work = Workspace(max_pairs, family_backend)
    if validate:
        _check(cells, summary, grid, crossfade_table is not None)
    if tracks.replacements is not None:
        raise ValueError("Summed sample replacements require complete windows via direct_stft or dense_stft")
    shape = (tracks.num_rows, tracks.num_channels, grid.start.size, grid.num_freqs)
    if out is None:
        out = xp.zeros(shape, dtype=xp.complex128)
    elif out.shape != shape or out.dtype != xp.complex128:
        raise ValueError(f"out must be complex128 of shape {shape}, got {out.dtype} {out.shape}.")
    table = None if crossfade_table is None else xp.asarray(crossfade_table)
    energy, outer, band = (xp.zeros(cells.size) for _ in range(3))
    points = {}
    for index, values, bins in _transform_decimated(
        tracks, summary, grid, cells, table, work, energy, outer, band
    ):
        _accumulate(out, cells, index, values, bins)
        length = values.shape[-1]
        points[length] = points.get(length, 0) + values.size
        del values, bins
    buffers = _full_cadence(tracks, summary, grid, cells, table, out, work)
    evaluations, full = _evaluations(summary, cells)
    info = dict(
        evaluations=evaluations,
        evaluations_full=full,
        fft_points=points,
        host_steps=dict(chunks=work.chunks),
        full_buffers=buffers,
        rfft_points=buffers * tracks.num_channels * grid.nperseg,
        energy=energy,
        outer_energy=outer,
        band_energy=band,
    )
    return out, info


def dense_stft(
    tracks: CubicTracks,
    grid: SegmentGrid,
    summary: KnotSummary | None = None,
    *,
    max_pairs=DEFAULT_MAX_PAIRS,
    family_backend="array",
    stats: dict | None = None,
):
    """The dense template, through the code of :func:`transform_cells`: one full-cadence cell per
    (row, family, segment) whose segment overlaps the family's active span, over the whole
    segment. The reference of the direct construction (what ``tol = 0`` gives).
    With sample replacements this uses the same full-cadence path and statistics as
    ``direct_stft(tol=0)``, including the number of replacement segments.

    Args:
        family_backend: Family sampler as in :func:`direct_stft`.
        max_pairs: Workspace limit as in :func:`direct_stft`. A full-cadence FFT needs at
            least one complete real segment per channel, regardless of the evaluation tile.
        stats: When a dict, it receives the ``info`` of :func:`transform_cells`, the counters
            read back to host ints, and ``cells``, the number of cells.

    Returns:
        ``(R, nch, NT, NF)`` complex128 template.
    """
    xp = tracks.xp
    if tracks.replacements is not None:
        seconds = None if stats is None else dict.fromkeys(_STAGES, 0.0)
        return _dense(tracks, grid, seconds, stats, Workspace(max_pairs, family_backend), summary)
    summary = knot_summary(tracks) if summary is None else summary
    cells = _dense_cells(summary, grid, xp)
    out, info = transform_cells(
        tracks, summary, grid, cells, None, validate=False, max_pairs=max_pairs,
        family_backend=family_backend,
    )
    if stats is not None:
        counters = {key: int(info[key]) for key in ("evaluations", "evaluations_full")}
        stats.update(info, cells=cells.size, **counters)
    return out


def _dense_cells(summary, grid, xp) -> CellTable:
    """The table of the dense template: one full-cadence cell over the whole segment per (row,
    family, segment) whose segment overlaps the family's active span. One read-back (its size)."""
    family, segment = live_pairs(summary, grid, xp)
    return CellTable(summary.row[family], family, segment, 0, grid.nperseg, 0, 0, 1, 0)


#: The rules of a valid cell; ``_check`` names those that fail.
_RULES = (
    "family indexes a family of the summary",
    "row is the row of the family",
    "segment indexes a segment of the grid",
    "a - h_l >= 0",
    "e + h_r <= nperseg",
    "a < e",
    "h_l, h_r >= 0",
    "D >= 1 divides nperseg",
    "no crossfade without a crossfade table",
)


def _check(cells, summary, grid, has_table):
    """Raise ``ValueError`` naming the rules some cell breaks (one read-back of 9 bools)."""
    if cells.size == 0:
        return
    xp = cells.xp
    N, num_families = grid.nperseg, summary.row.shape[0]
    family = xp.clip(cells.family, 0, num_families - 1)
    holds = (
        (cells.family >= 0) & (cells.family < num_families),
        cells.row == summary.row[family],
        (cells.segment >= 0) & (cells.segment < grid.start.size),
        cells.a - cells.h_l >= 0,
        cells.e + cells.h_r <= N,
        cells.a < cells.e,
        (cells.h_l >= 0) & (cells.h_r >= 0),
        (cells.D >= 1) & (N % xp.maximum(cells.D, 1) == 0),
        xp.asarray(has_table) | ((cells.h_l == 0) & (cells.h_r == 0)),
    )
    ok = xp.stack([xp.all(rule) for rule in holds]).tolist()
    broken = [rule for rule, good in zip(_RULES, ok) if not good]
    if broken:
        raise ValueError("Invalid cell table: " + "; ".join(broken) + ".")


def _checked_round(
    tracks, summary, grid, cells, table, out, work, first, total, number, tol, seconds
):
    """Check all cells against the first pass, without retaining a whole batch of spectra."""
    xp = tracks.xp
    with _stage(seconds, "check", xp):
        measured = xp.empty(cells.size)
        tiles = list(work.check_tiles(cells, grid)) if first else (slice(None),)
    points = {}
    for tile in tiles:
        with _stage(seconds, "check", xp):
            part = cells.take(tile)
            pair = part.row * grid.start.size + part.segment
            outer = xp.empty(part.size)
            band = xp.empty(part.size) if first else None
        spectra = _transform_decimated(
            tracks, summary, grid, part, table, work, None, outer, band, seconds
        )
        if first:
            # One complete reference per key. A single oversized key sets the storage floor.
            spectra = list(spectra)
            with _stage(seconds, "check", xp):
                _add_at(total, pair, band)
                _add_at(number, pair, 1.0)
        checked = xp.empty(part.size)
        for index, values, bins in spectra:
            with _stage(seconds, "check", xp):
                key = pair[index]
                bad = outer[index] > KAPPA * tol**2 * total[key] / number[key]
                checked[index] = xp.where(bad, -1.0, outer[index])
            with _stage(seconds, "accumulate", xp):
                _accumulate(out, part, index, xp.where(bad[:, None, None], 0, values), bins)
            length = values.shape[-1]
            points[length] = points.get(length, 0) + values.size
            del values, bins
        measured[tile] = checked
        del spectra
    return measured, points


def _coherent_rechecks(out, cells, accepted, number, buffered, tol, work):
    """Pairs whose accepted outer energy exceeds its share of the final coherent power.

    Include full-cadence contributions after all retries. A lone decimated cell
    already used its own folded energy, independent of all other rows in its tile.
    Only affected pairs are recomputed. A complete segment sets the scratch floor.
    """
    xp = cells.xp
    NT = out.shape[2]
    pair = cells.row * NT + cells.segment
    check = (accepted > 0) & ((number[pair] > 1) | buffered[pair])
    pair, outer = pair[check], accepted[check]
    keys = xp.unique(pair)
    if not keys.size:
        return keys
    energy = xp.empty_like(number)
    for tile in work.slices(keys.size, out.shape[-1]):
        k = keys[tile]
        h = out[k // NT, :, k % NT, :]
        energy[k] = 4 * (h.real**2 + h.imag**2).sum(axis=(1, 2))
    return xp.unique(pair[outer > KAPPA * tol**2 * energy[pair] / number[pair]])


def _transform_decimated(
    tracks, summary, grid, cells, table, work, energy, outer, band, seconds=None
):
    """Yield folded FFT tiles in decimation and table order. Fill the requested cell energies."""
    xp = tracks.xp
    N, nch = grid.nperseg, tracks.num_channels
    with _stage(seconds, "decimated_evaluate", xp):
        window, start = _grid_arrays(grid, xp)
        groups = _by_decimation(cells.D)
    for D, group in groups:
        if D == 1:
            continue
        M = N // D
        for tile in work.slices(group.size, M):
            index = group[tile]
            with _stage(seconds, "decimated_evaluate", xp):
                part = cells.take(index)
                u = xp.zeros((part.size, nch, M), dtype=xp.complex128)
                for cell, n in _sample_tiles(part, summary, work):
                    t = grid.t0 + (start[part.segment[cell]] + n) * grid.dt
                    het = (2 * np.pi / N) * ((part.j_c[cell] % N) * n % N)
                    re, im = _family_track(tracks, summary, part.family[cell], t, het, work)
                    q = (window[n] * _fade(part, cell, n, table))[:, None]
                    u[cell, :, n // D] = q * re + 1j * (q * im)
            with _stage(seconds, "decimated_fft", xp):
                Z = (grid.dt * D) * xp.fft.fft(u, axis=-1)
                power = Z.real**2 + Z.imag**2
                if energy is not None:
                    energy[index] = power.sum(axis=(1, 2))
                edge = xp.abs(_offsets(M, xp)) >= (7 * M) // 16
                outer[index] = xp.where(edge, power, 0.0).sum(axis=(1, 2))
                values, bins = _fold(Z, part.j_c, grid)
                if band is not None:
                    band[index] = 4.0 * (values.real**2 + values.imag**2).sum(axis=(1, 2))
                del u, Z, power
            yield index, values, bins


def _fold(Z, j_c, grid):
    """What decimated cells add to their segment's kept bins, one entry per FFT output.

    ``Re zt`` puts ``Z / 2`` at bin ``j`` and ``conj(Z) / 2`` at bin ``-j`` (mod ``N``). A kept
    bin ``k`` thus receives ``(Z[k] + conj(Z[-k])) / 2`` from the outputs of a cell that hold
    ``k`` and ``-k``: output ``i`` (bin ``j``) carries that sum when ``j`` is kept (``Z`` of its
    partner, the output at ``-j``, included when the cell holds it: near 0 and ``N / 2``, where
    ``Re z`` may cancel), or ``conj(Z) / 2`` alone when ``-j`` is kept and the cell does not hold
    ``j``; otherwise 0, weighted at the first kept bin (adding zero changes no bit).

    Args:
        Z: (C, nch, M) complex spectra; output ``i`` is bin ``j_c + m``, ``m`` the offsets.
        j_c: (C,) int heterodyne bins.

    Returns:
        ``(values (C, nch, M) complex, bins (C, M) int64)``: add ``values`` at the template bins
        ``bins`` (``0 .. num_freqs - 1``).
    """
    xp = get_array_module(Z)
    N, lo, num = grid.nperseg, grid.bin_lo, grid.num_freqs
    M = Z.shape[-1]
    m = _offsets(M, xp)
    j = j_c[:, None] + m  # (C, M)
    upper = M - M // 2  # the offsets are [-(M // 2), upper)
    d = (-2 * j_c[:, None] - m) % N  # the partner's offset, mod N
    partner = xp.where(d < upper, d, d - N)
    has = (partner >= -(M // 2)) & (partner < upper)
    index = xp.broadcast_to((partner % M)[:, None, :], Z.shape)  # output i holds offset i mod M
    summed = Z + xp.where(has[:, None, :], xp.conj(xp.take_along_axis(Z, index, axis=-1)), 0)
    plain, folded = j % N, -j % N
    kept = (plain >= lo) & (plain < lo + num)
    alone = (folded >= lo) & (folded < lo + num) & ~has
    values = 0.5 * xp.where(kept[:, None], summed, xp.where(alone[:, None], xp.conj(Z), 0))
    bins = xp.where(kept, plain, xp.where(alone, folded, lo)) - lo
    return values, bins


def _accumulate(out, cells, index, values, bins):
    """Add one tile of folded spectra in table order."""
    xp = get_array_module(out)
    cell = index[:, None, None]
    channel = xp.arange(out.shape[1])[None, :, None]
    target = (cells.row[cell], channel, cells.segment[cell], bins[:, None, :])
    _add_at(out, target, values)


def _join_full_cells(cells):
    """Cancel complementary internal tapers before sampling adjacent full-cadence leaves.

    The planner gives each boundary two identical half-widths. The left and right
    weights sum to one throughout that overlap. Preserve both external tapers,
    including any next to a decimated leaf. Families have globally unique indices.
    """
    if cells.size < 2:
        return cells
    xp = cells.xp
    cells = cells.take(xp.lexsort(xp.stack((cells.a, cells.segment, cells.family))))
    join = (
        (cells.family[1:] == cells.family[:-1])
        & (cells.segment[1:] == cells.segment[:-1])
        & (cells.a[1:] == cells.e[:-1])
        & (cells.h_l[1:] == cells.h_r[:-1])
    )
    starts = xp.flatnonzero(xp.concatenate((xp.ones(1, dtype=bool), ~join)))
    ends = xp.concatenate((starts[1:] - 1, xp.asarray([cells.size - 1])))
    return replace(cells.take(starts), e=cells.e[ends], h_r=cells.h_r[ends])


def _full_cadence(tracks, summary, grid, cells, table, out, work, seconds=None):
    """Accumulate each live (row, segment) once, in table order, with tiled real FFT buffers."""
    xp = tracks.xp
    NT, nch = grid.start.size, tracks.num_channels
    with _stage(seconds, "full_cadence_evaluate", xp):
        index = xp.nonzero(cells.D == 1)[0]
        if index.size == 0:
            return 0
        window, start = _grid_arrays(grid, xp)
        key = cells.row[index] * NT + cells.segment[index]
        order = xp.lexsort(xp.stack((index, key)))
        keys, counts = xp.unique(key, return_counts=True)
        index = index[order]
        # Only tile boundaries leave the device; no scan of all cells in each buffer tile.
        tiles = list(work.slices(keys.size, grid.nperseg))
        ends = xp.cumsum(counts)[xp.asarray([tile.stop - 1 for tile in tiles])].tolist()
    begin = 0
    for tile, end in zip(tiles, ends):
        with _stage(seconds, "full_cadence_evaluate", xp):
            part = cells.take(index[begin:end])
            local_keys = keys[tile]
            pair = xp.searchsorted(local_keys, part.row * NT + part.segment)
            buffer = xp.zeros((local_keys.size, nch, grid.nperseg))
            for cell, n in _sample_tiles(part, summary, work):
                t = grid.t0 + (start[part.segment[cell]] + n) * grid.dt
                (re,) = _family_track(tracks, summary, part.family[cell], t, None, work, real=True)
                target = (pair[cell, None], xp.arange(nch), n[:, None])
                _add_at(buffer, target, _fade(part, cell, n, table)[:, None] * re)
        with _stage(seconds, "full_cadence_rfft", xp):
            out[local_keys // NT, :, local_keys % NT, :] += _rfft_band(grid, window, buffer)
            del buffer
        begin = end
    return int(keys.size)


def _replace_windows(tracks, summary, grid, windows, out, work, seconds):
    """Assemble disjoint stretches of corrected detector samples once, then window each view."""
    if windows is None:
        return 0, 0
    starts, mask = windows
    data, xp = tracks.replacements, tracks.xp
    # Row/family membership and the short window schedule drive the host loop.
    family_rows = asnumpy(summary.row)
    member_counts = np.bincount(asnumpy(tracks.row), minlength=tracks.num_rows)
    window, _ = _grid_arrays(grid, xp)
    evaluations = 0
    for row, block in enumerate(data.rows):
        segments = np.flatnonzero(mask[row])
        if not segments.size:
            continue
        patch_first, patch = block
        patch_stop = patch_first + patch.shape[1]
        families = np.flatnonzero(family_rows == row)
        member_count = member_counts[row]
        segments = segments[np.argsort(starts[segments])]
        gaps = np.flatnonzero(np.diff(starts[segments]) > grid.nperseg) + 1
        for group in np.split(segments, gaps):
            first, stop = starts[group[0]], starts[group[-1]] + grid.nperseg
            with _stage(seconds, "full_cadence_evaluate", xp):
                samples = xp.zeros((tracks.num_channels, stop - first))
                lo, hi = max(first, patch_first), min(stop, patch_stop)
                samples[:, lo - first : hi - first] = patch[:, lo - patch_first : hi - patch_first]
                # The replacement already contains the tapered sum of all the modes.
                # Only its two exteriors require the original, support-gated families.
                for a, b in ((first, lo), (hi, stop)):
                    evaluations += (b - a) * member_count
                    for sl in work.slices(b - a, summary.members.shape[1]):
                        left, right = a + sl.start, a + sl.stop
                        times = data.t0 + xp.arange(left, right) * data.dt
                        target = samples[:, left - first : right - first]
                        for family in families:
                            (signal,) = _family_track(tracks, summary, xp.full(times.size, family),
                                                      times, None, work, real=True)
                            target += signal.T
            with _stage(seconds, "full_cadence_rfft", xp):
                for seg in group:
                    pos = starts[seg] - first
                    out[row, :, seg] = _rfft_band(grid, window, samples[:, pos:pos + grid.nperseg])
    return int(mask.sum()), int(evaluations)


def _rfft_band(grid, window, x):
    """:meth:`SegmentGrid.transform` with the window already on the device: ``(..., nperseg)``
    real segments -> ``(..., num_freqs)`` pixels ``dt * rfft(window x)`` (the same operations, so
    the same bits on NumPy)."""
    spectrum = grid.dt * get_array_module(x).fft.rfft(window * x, axis=-1)
    return spectrum[..., grid.bin_lo : grid.bin_lo + grid.num_freqs]


@contextmanager
def _stage(seconds, name, xp):
    """Add the wall time of the block to ``seconds[name]`` (nothing when ``seconds`` is None),
    the device synchronised before and after."""
    if seconds is None:
        yield
        return
    _synchronize(xp)
    start = time.perf_counter()
    try:
        yield
    finally:
        _synchronize(xp)
        seconds[name] += time.perf_counter() - start


def _synchronize(xp):
    """Wait for the device (CuPy); nothing on NumPy."""
    if xp is not np:
        xp.cuda.get_current_stream().synchronize()


def _by_decimation(D):
    """``[(D, index)]`` per distinct ``D``, ascending; ``index`` the cells with that ``D`` in
    table order. One read-back (the distinct values and their counts)."""
    xp = get_array_module(D)
    if D.size == 0:
        return []
    values, counts = xp.unique(D, return_counts=True)
    order = xp.argsort(D * D.size + xp.arange(D.size))  # unique keys: any sort keeps table order
    values, counts = xp.stack([values, counts]).tolist()
    ends = np.cumsum(counts)  # host ints
    return [(d, order[end - count : end]) for d, count, end in zip(values, counts, ends)]


def _extent(cells):
    """``(first, count)``: per cell the first ``k'`` and the number of samples ``n = D k'`` with
    ``a - h_l <= n < e + h_r``."""
    first = -(-(cells.a - cells.h_l) // cells.D)
    return first, -(-(cells.e + cells.h_r) // cells.D) - first


def _sample_tiles(cells, summary, work):
    """Expand only the current tile of siblings' sample extents, even within a single cell."""
    xp = cells.xp
    first, count = _extent(cells)
    end = xp.cumsum(count)
    total = int(end[-1]) if cells.size else 0
    for tile in work.slices(total, summary.members.shape[1]):
        yield _sample_indices(cells, first, count, end, xp.arange(tile.start, tile.stop))


def _sample_indices(cells, first, count, end, pair):
    cell = cells.xp.searchsorted(end, pair, side="right")
    return cell, cells.D[cell] * (first[cell] + pair - (end[cell] - count[cell]))


def _samples(cells):
    """All (cell, sample) indices of a table, for inspecting a plan."""
    first, count = _extent(cells)
    end = cells.xp.cumsum(count)
    return _sample_indices(
        cells, first, count, end, cells.xp.arange(int(end[-1]) if cells.size else 0)
    )


def _fade(cells, cell, n, table):
    """``crossfade_left * (1 - crossfade_right)`` at the samples ``n`` of the cells ``cell``,
    with the prototype's arguments; no factor on a side of half-width 0."""
    xp = cells.xp
    if table is None:  # checked: the table has no crossfades
        return xp.ones(n.shape)
    a, e, h_l, h_r = cells.a[cell], cells.e[cell], cells.h_l[cell], cells.h_r[cell]
    left = crossfade(table, (n - (a - h_l) + 0.5) / (2 * xp.maximum(h_l, 1)), xp)
    right = 1.0 - crossfade(table, (n - (e - h_r) + 0.5) / (2 * xp.maximum(h_r, 1)), xp)
    return xp.where(h_l > 0, left, 1.0) * xp.where(h_r > 0, right, 1.0)


def _family_track(tracks, summary, family, t, het, work, real=False):
    """Sum members in component order. A family wider than the budget spans evaluation tiles."""
    xp = tracks.xp
    num, nch = family.size, tracks.num_channels
    if work.family_backend != "array":
        sums = xp.zeros((1 if real else 2, num, nch), dtype=xp.float64)
        if num == 0:
            return sums
        if work.family_evaluator is None:
            work.family_evaluator = prepare_family_track(tracks, summary, work.family_backend)
        family = xp.ascontiguousarray(family, dtype=xp.int64)
        t = xp.ascontiguousarray(t, dtype=xp.float64)
        if het is not None:
            het = xp.ascontiguousarray(het, dtype=xp.float64)
        for slots in work.slices(summary.members.shape[1], num):
            sums = work.family_evaluator(sums, family, t, het, slots.start, slots.stop)
            work.chunks += 1
        if summary.sample_support is not None:
            lo, hi = summary.sample_support[family].T
            sums = xp.where(((t >= lo) & (t <= hi))[None, :, None], sums, 0.0)
        return sums
    sums = [xp.zeros((num, nch)) for _ in range(1 if real else 2)]
    for slots in work.slices(summary.members.shape[1], num):
        members = summary.members[family, slots]
        valid = members >= 0
        component = xp.where(valid, members, summary.members[family, 0, None]).ravel()
        width = members.shape[1]
        c, phi = evaluate(tracks, component, xp.repeat(t, width))
        work.chunks += 1
        conj = summary.conj[component]
        if het is not None:
            angle = xp.repeat(het, width)
            phi = xp.where(conj, phi - angle, phi + angle)
        angle = xp.where(conj, phi, -phi)
        cos, sin = xp.cos(angle)[:, None], xp.sin(angle)[:, None]
        re_c, im_c = c.real, xp.where(conj[:, None], -c.imag, c.imag)
        parts = [re_c * cos - im_c * sin]
        if not real:
            parts.append(re_c * sin + im_c * cos)
        for i, part in enumerate(parts):
            terms = xp.where(valid.reshape(-1, 1), part, 0.0).reshape(num, width, nch)
            if width == 1:
                sums[i] += terms[:, 0]
            elif xp is np:
                terms[:, 0] += sums[i]
                np.add.accumulate(terms, axis=1, out=terms)
                sums[i][...] = terms[:, -1]
            else:
                from ._cupy import sum_members

                sum_members(terms, width, nch, sums[i], sums[i])
    return sums


def _offsets(M, xp):
    """``(M,)`` int64: the bin offset ``m`` in ``[-M/2, M/2)`` of each FFT output."""
    return (xp.arange(M) + M // 2) % M - M // 2


def _evaluations(summary, cells):
    """Member-sample pairs of the table: all, and at full cadence (0-d ``xp``, no read-back)."""
    xp = cells.xp
    pairs = summary.num_members[cells.family] * _extent(cells)[1]
    return xp.sum(pairs), xp.sum(xp.where(cells.D == 1, pairs, 0))

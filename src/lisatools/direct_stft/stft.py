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
lengths, over check rounds and (in the planner) over tree levels, and array sizes read back to
allocate. The grid's window and segment starts are copied to the device once per grid
(``margins._grid_arrays``). A row's result
does not depend on the other rows of the batch: bitwise on NumPy, where complex products are
written in real arithmetic (every step one correctly rounded operation, whatever loop NumPy picks
for an element) and repeated indexed adds run in the order of the table; on a GPU the order of
repeated adds is not defined, so there a row equals itself alone to rounding only.
"""

from __future__ import annotations

import time
from contextlib import contextmanager

import numpy as np

from ..reftemplate.grid import SegmentGrid
from ..utils.utility import get_array_module
from .margins import _grid_arrays, crossfade, plan_constants
from .plan import CellTable, escalate, full_cadence_pairs, live_pairs, plan_cells
from .tracks import CubicTracks, KnotSummary, evaluate, knot_summary

__all__ = ["CellTable", "KAPPA", "TOL_FLOOR", "direct_stft", "transform_cells", "dense_stft"]

#: The a-posteriori check: a decimated cell fails when the energy in the outer eighth of its bins
#: exceeds ``KAPPA * tol**2`` times its share of what its (row, segment)'s decimated cells put on
#: the grid's kept bins (``band_energy`` summed over that pair's decimated cells, divided by their
#: number, both after the first pass).
#:
#: Known limit: what aliases into a cell is everything outside its M bins, not its outer eighth.
#: For a spectrum flat beyond the edge that is ``8 (D - 1)`` times the outer eighth, so a cell
#: with such a floor just under the threshold can be wrong by up to ``sqrt(8 KAPPA (D - 1))``
#: times its share of ``tol`` (about 1.1 at D = 8, 3.6 at D = 80); steeply falling tails (window
#: leakage, the usual case) alias far less. ``KAPPA`` is calibrated on the cases below, not a bound.
#:
#: Calibration: lowered from the prototype's 10 (through 1, 0.3, 0.15, 0.1, 0.03) to 0.02, where
#: two time-shifted smooth onsets on Hann hop 4 that 0.03 left at 1.05 and 1.51 tol come within
#: tol. Verified on: the synthetic fixtures (4 x 3 grids x tol 1e-3 to 1e-5), smooth onsets, a
#: narrow band, tones at f = 0 and Nyquist, tol 1e-6, the cached MBHB tracks (3 systems x the
#: prototype's 3 grids x tol 1e-4 and 1e-5), and one cached system and one fixture shifted in
#: time by 10 fractions of a segment.
KAPPA = 0.02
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
    tol=1e-4,
    *,
    max_depth=None,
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
    round, in table order (failed ones zeroed); then all full-cadence cells in one batch. A row's
    result depends on that row only.

    The accuracy aimed at: per (row, segment), the relative L2 difference from :func:`dense_stft`
    over channels and kept bins within ``tol``. The one exemption: a cell whose band with margins
    lies wholly outside the grid's band is dropped, so its leakage tail into the band (below
    ``tol`` of its own norm, by construction of the margins) is missing (``dropped_pairs``).

    Args:
        tracks: The components (they set ``xp``).
        grid: The STFT grid.
        tol: That tolerance. The heuristics are calibrated for ``TOL_FLOOR <= tol <= 1e-2``;
            ``tol < TOL_FLOOR`` (zero included) returns :func:`dense_stft`.
        max_depth: Levels of the partition of a (row, family, segment)'s span into cells
            (:func:`~lisatools.direct_stft.plan.plan_cells`): ``"full"`` for the full depth
            (``plan.full_depth``); an integer, clamped to it; 0, one cell per span; None,
            ``plan.DEFAULT_DEPTH``.
        stats: When a dict, it receives (the same keys at every ``tol``): ``cells`` (planned),
            ``redone`` (cells redone, over all rounds), ``check_rounds``, ``evaluations`` and
            ``evaluations_full`` (member-sample pairs, redone ones included), ``fft_points``
            (``{M: complex points}`` over all rounds), ``full_buffers`` ((row, segment) pairs with
            a full-cadence buffer), ``rfft_points``, ``seconds`` per stage (``plan``,
            ``decimated``, ``check``, ``accumulate``, ``full_cadence``, and the two parts of
            ``decimated`` and of ``full_cadence``, see ``_STAGES``; the device synchronised
            around each), ``host_steps`` (``fft_lengths``: iterations of the loops over FFT
            lengths, over all rounds; ``check_rounds``; ``tree_levels``: the planner's host
            iterations over tree levels, 1 at depth 0, 0 on the dense path) and
            ``dropped_pairs`` (``(row, segment)`` ``xp`` arrays: the pairs with a cell dropped by
            the band rule).

    Returns:
        ``(R, nch, NT, NF)`` complex128 template.
    """
    xp = tracks.xp
    seconds = None if stats is None else dict.fromkeys(_STAGES, 0.0)
    if tol < TOL_FLOOR:
        return _dense(tracks, grid, seconds, stats)
    with _stage(seconds, "plan", xp):
        # the planner reads ranges of knots within one segment: tables capped there
        summary = knot_summary(tracks, max_span=grid.duration)
        planned = None if stats is None else {}
        cells = plan_cells(summary, grid, tol, max_depth=max_depth, info=planned)
        table = plan_constants(grid, tol, xp).table
    R, NT = tracks.num_rows, grid.start.size
    out = xp.zeros((R, tracks.num_channels, NT, grid.num_freqs), dtype=xp.complex128)
    buffered = full_cadence_pairs(cells, R, NT)
    full, todo = [cells.take(cells.D == 1)], cells.take(cells.D > 1)
    fft_points, reference, redone, rounds, lengths = {}, None, 0, 0, 0
    decimated = 0  # member-sample pairs of the decimated rounds (0-d on the device)
    while todo.size:  # host loop over the check rounds
        rounds += 1
        spectra, _, outer, band = _transform_decimated(tracks, summary, grid, todo, table, seconds)
        with _stage(seconds, "check", xp):
            pair = todo.row * NT + todo.segment
            if reference is None:  # E / n per (row, segment), fixed after the first pass
                total, number = xp.zeros(R * NT), xp.zeros(R * NT)
                _add_at(total, pair, band)
                _add_at(number, pair, 1.0)
                reference = KAPPA * tol**2 * total / xp.maximum(number, 1.0)
                nothing = total == 0  # nothing on the kept bins: no reference to check against
            fail = outer > reference[pair]
            failed = int(xp.count_nonzero(fail))  # the round's read-back
        with _stage(seconds, "accumulate", xp):
            _accumulate(out, todo, _passed(spectra, fail) if failed else spectra)
        decimated = decimated + _evaluations(summary, todo)[0]
        lengths += len(spectra)
        for _, values, _ in spectra:
            fft_points[values.shape[-1]] = fft_points.get(values.shape[-1], 0) + values.size
        if not failed:
            break
        redone += failed
        with _stage(seconds, "check", xp):
            forced = nothing[pair][fail]
            again, buffered = escalate(todo.take(fail), summary, grid, tol, buffered, forced)
            full.append(again.take(again.D == 1))
            todo = again.take(again.D > 1)
    with _stage(seconds, "full_cadence_evaluate", xp):
        full = CellTable.concatenate(full)
    buffers = _full_cadence(tracks, summary, grid, full, table, out, seconds)
    if stats is not None:
        evaluations, at_full = _evaluations(summary, full)
        stats.update(
            cells=cells.size,
            redone=redone,
            check_rounds=rounds,
            evaluations=int(decimated + evaluations),
            evaluations_full=int(at_full),
            fft_points=fft_points,
            dropped_pairs=planned["dropped"],
        )
        _finish(stats, tracks, grid, seconds, buffers, lengths, planned["tree_levels"])
    return out


def _dense(tracks, grid, seconds, stats):
    """:func:`dense_stft` (the same operations), with ``stats`` filled with the keys
    :func:`direct_stft` fills: the knot summary and the table timed as ``plan``."""
    xp = tracks.xp
    with _stage(seconds, "plan", xp):
        summary = knot_summary(tracks)
        cells = _dense_cells(summary, grid, xp)
    shape = (tracks.num_rows, tracks.num_channels, grid.start.size, grid.num_freqs)
    out = xp.zeros(shape, dtype=xp.complex128)
    buffers = _full_cadence(tracks, summary, grid, cells, None, out, seconds)
    if stats is not None:
        evaluations, at_full = _evaluations(summary, cells)
        none = xp.zeros(0, dtype=xp.int64)
        stats.update(
            cells=cells.size,
            redone=0,
            check_rounds=0,
            evaluations=int(evaluations),
            evaluations_full=int(at_full),
            fft_points={},
            dropped_pairs=(none, none),
        )
        _finish(stats, tracks, grid, seconds, buffers, 0, 0)
    return out


def _finish(stats, tracks, grid, seconds, buffers, lengths, levels):
    """The keys of ``stats`` that both paths of :func:`direct_stft` fill alike."""
    seconds["decimated"] = seconds["decimated_evaluate"] + seconds["decimated_fft"]
    seconds["full_cadence"] = seconds["full_cadence_evaluate"] + seconds["full_cadence_rfft"]
    stats.update(
        full_buffers=buffers,
        rfft_points=buffers * tracks.num_channels * grid.nperseg,
        seconds=seconds,
        host_steps=dict(
            fft_lengths=lengths, check_rounds=stats["check_rounds"], tree_levels=levels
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
    if validate:
        _check(cells, summary, grid, crossfade_table is not None)
    shape = (tracks.num_rows, tracks.num_channels, grid.start.size, grid.num_freqs)
    if out is None:
        out = xp.zeros(shape, dtype=xp.complex128)
    elif out.shape != shape or out.dtype != xp.complex128:
        raise ValueError(f"out must be complex128 of shape {shape}, got {out.dtype} {out.shape}.")
    table = None if crossfade_table is None else xp.asarray(crossfade_table)
    spectra, energy, outer, band = _transform_decimated(tracks, summary, grid, cells, table)
    _accumulate(out, cells, spectra)
    buffers = _full_cadence(tracks, summary, grid, cells, table, out)
    evaluations, full = _evaluations(summary, cells)
    info = dict(
        evaluations=evaluations,
        evaluations_full=full,
        fft_points={values.shape[-1]: values.size for _, values, _ in spectra},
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
    stats: dict | None = None,
):
    """The dense template, through the code of :func:`transform_cells`: one full-cadence cell per
    (row, family, segment) whose segment overlaps the family's active span, over the whole
    segment. The reference of the direct construction (what ``tol = 0`` gives).

    No ``batch_size`` yet (Task 6): memory goes as the member-sample pairs (about 365 B each at
    3 channels, 2.5 GB for one row of 50 one-day segments), so it will bound those, not rows.

    Args:
        stats: When a dict, it receives the ``info`` of :func:`transform_cells`, the counters
            read back to host ints, and ``cells``, the number of cells.

    Returns:
        ``(R, nch, NT, NF)`` complex128 template.
    """
    xp = tracks.xp
    summary = knot_summary(tracks) if summary is None else summary
    cells = _dense_cells(summary, grid, xp)
    out, info = transform_cells(tracks, summary, grid, cells, None, validate=False)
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


def _transform_decimated(tracks, summary, grid, cells, table, seconds=None):
    """The spectra of the cells with ``D > 1``, one batch per FFT length.

    Per length ``M``: the flat (cell, sample) pairs, ``q = window * crossfades`` and the
    heterodyned family track at them, scattered into ``u (cells, nch, M)``, one batched FFT.
    ``seconds``: when a dict, the time up to ``u`` is added to ``decimated_evaluate``, the rest
    (FFT, energies, fold) to ``decimated_fft`` (:func:`_stage`).

    Returns:
        ``(spectra, energy, outer, band)``: ``spectra`` a list of ``(index, values, bins)`` per
        length, ``index`` ``(C,)`` into the table (table order) and ``(values, bins)`` what the
        cells add to their segment's kept bins (:func:`_fold` of ``Z (C, nch, M) = dt D fft(u)``,
        whose output ``i`` is the bin ``j_c + m``, ``m = (i + M // 2) % M - M // 2``); ``energy``,
        ``outer`` ``(cells,)``: ``sum |Z|^2`` over channels and all bins / the bins with
        ``|m| >= 7 M // 16`` (the outer eighth); ``band``, the same on the kept bins after the
        fold, ``4 sum |values|^2``. All 0 for full-cadence cells.
    """
    xp = tracks.xp
    N, nch = grid.nperseg, tracks.num_channels
    with _stage(seconds, "decimated_evaluate", xp):
        window, start = _grid_arrays(grid, xp)
        energy, outer, band = xp.zeros(cells.size), xp.zeros(cells.size), xp.zeros(cells.size)
        groups = _by_decimation(cells.D)
    spectra = []
    for D, index in groups:  # host loop over the distinct FFT lengths
        if D == 1:
            continue
        M = N // D
        with _stage(seconds, "decimated_evaluate", xp):
            part = cells.take(index)
            cell, n = _samples(part)
            t = grid.t0 + (start[part.segment[cell]] + n) * grid.dt
            # (j_c mod N) n < N^2 in int64: exact for N < 3e9, non-negative for any sign of j_c
            het = (2 * np.pi / N) * ((part.j_c[cell] % N) * n % N)
            re, im = _family_track(tracks, summary, part.family[cell], t, het)
            q = (window[n] * _fade(part, cell, n, table))[:, None]
            u = xp.zeros((part.size, nch, M), dtype=xp.complex128)
            u[cell, :, n // D] = q * re + 1j * (q * im)
        with _stage(seconds, "decimated_fft", xp):
            Z = (grid.dt * D) * xp.fft.fft(u, axis=-1)
            power = Z.real**2 + Z.imag**2
            energy[index] = power.sum(axis=(1, 2))
            edge = xp.abs(_offsets(M, xp)) >= (7 * M) // 16
            outer[index] = xp.where(edge, power, 0.0).sum(axis=(1, 2))
            values, bins = _fold(Z, part.j_c, grid)
            band[index] = 4.0 * (values.real**2 + values.imag**2).sum(axis=(1, 2))
        spectra.append((index, values, bins))
    return spectra, energy, outer, band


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


def _accumulate(out, cells, spectra):
    """Add the folded spectra of :func:`_transform_decimated` to the template: ``values`` at
    ``out[row, :, segment, bins]``. One indexed add per FFT length, in the order of the table;
    no read-back (entries with nothing to add carry zeros)."""
    xp = get_array_module(out)
    channel = xp.arange(out.shape[1])[None, :, None]
    for index, values, bins in spectra:  # host loop over the distinct FFT lengths
        cell = index[:, None, None]
        target = (cells.row[cell], channel, cells.segment[cell], bins[:, None, :])
        _add_at(out, target, values)


def _full_cadence(tracks, summary, grid, cells, table, out, seconds=None):
    """Add the cells with ``D = 1``: ``crossfades * Re zt`` at every sample of ``[a - h_l,
    e + h_r)`` into one real buffer per distinct (row, segment), then one batched transform
    (:func:`_rfft_band`, which applies the window) added to ``out[row, :, segment]``.

    ``seconds``: when a dict, the time up to the filled buffers is added to
    ``full_cadence_evaluate``, the transform and its addition to ``full_cadence_rfft``.

    Returns:
        The number of buffers.
    """
    xp = tracks.xp
    with _stage(seconds, "full_cadence_evaluate", xp):
        index = xp.nonzero(cells.D == 1)[0]  # read-back
        if index.size == 0:
            return 0
        window, start = _grid_arrays(grid, xp)
        part = cells.take(index)
        NT, nch = grid.start.size, tracks.num_channels
        keys, pair = xp.unique(part.row * NT + part.segment, return_inverse=True)  # read-back
        cell, n = _samples(part)
        t = grid.t0 + (start[part.segment[cell]] + n) * grid.dt
        (re,) = _family_track(tracks, summary, part.family[cell], t, None, real=True)
        buffer = xp.zeros((keys.size, nch, grid.nperseg))
        target = (pair.reshape(-1)[cell][:, None], xp.arange(nch), n[:, None])
        _add_at(buffer, target, _fade(part, cell, n, table)[:, None] * re)
    with _stage(seconds, "full_cadence_rfft", xp):
        out[keys // NT, :, keys % NT, :] += _rfft_band(grid, window, buffer)
    return int(keys.size)


def _rfft_band(grid, window, x):
    """:meth:`SegmentGrid.transform` with the window already on the device: ``(..., nperseg)``
    real segments -> ``(..., num_freqs)`` pixels ``dt * rfft(window x)`` (the same operations, so
    the same bits on NumPy)."""
    spectrum = grid.dt * get_array_module(x).fft.rfft(window * x, axis=-1)
    return spectrum[..., grid.bin_lo : grid.bin_lo + grid.num_freqs]


def _passed(spectra, fail):
    """The spectra of :func:`_transform_decimated` with those of the failed cells zeroed (adding
    zero changes no bit; no read-back)."""
    xp = get_array_module(fail)
    return [
        (index, xp.where(fail[index][:, None, None], 0, values), bins)
        for index, values, bins in spectra
    ]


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


def _samples(cells):
    """The samples of every cell as flat pairs ``(cell (P,), n (P,))``: cells in table order,
    ``n`` increasing within a cell. One read-back (``P``, to allocate)."""
    xp = cells.xp
    first, count = _extent(cells)
    end = xp.cumsum(count)
    pair = xp.arange(int(end[-1]) if cells.size else 0)
    cell = xp.searchsorted(end, pair, side="right")
    return cell, cells.D[cell] * (first[cell] + pair - (end[cell] - count[cell]))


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


def _family_track(tracks, summary, family, t, het, real=False):
    """The positive-frequency track ``zt`` of families at times, heterodyned by ``het``.

    ``zt`` sums the members' ``z = c exp(-1j phi)``, or ``conj z`` for a member at negative
    frequency, times ``exp(-1j het)``, folded into ONE angle per member and time: ``-(phi + het)``
    for a plain member, ``phi - het`` for a conjugated one (with ``conj c``). One
    :func:`evaluate` call for all member slots: the empty slots of a smaller family evaluate its
    first member, dropped after.

    Args:
        family: (P,) int, index into the summary's families.
        t: (P,) float64 times [s].
        het: (P,) float64 heterodyne angle [rad], or None.
        real: Return ``Re zt`` only.

    Returns:
        ``(Re zt, Im zt)``, each (P, nch) float64; ``(Re zt,)`` when ``real``.
    """
    xp = tracks.xp
    members = summary.members[family]  # (P, S), -1 after the last member
    num, slots = members.shape
    valid = members >= 0
    component = xp.where(valid, members, members[:, :1]).reshape(-1)
    c, phi = evaluate(tracks, component, xp.repeat(t, slots))
    conj = summary.conj[component]
    if het is not None:
        het = xp.repeat(het, slots)
        phi = xp.where(conj, phi - het, phi + het)
    angle = xp.where(conj, phi, -phi)
    cos, sin = xp.cos(angle)[:, None], xp.sin(angle)[:, None]
    re_c, im_c = c.real, xp.where(conj[:, None], -c.imag, c.imag)
    parts = [re_c * cos - im_c * sin] + ([] if real else [re_c * sin + im_c * cos])
    keep = valid.reshape(-1, 1)
    shape = (num, slots, tracks.num_channels)  # explicit: num may be 0
    return tuple(xp.where(keep, p, 0.0).reshape(shape).sum(axis=1) for p in parts)


def _offsets(M, xp):
    """``(M,)`` int64: the bin offset ``m`` in ``[-M/2, M/2)`` of each FFT output."""
    return (xp.arange(M) + M // 2) % M - M // 2


def _evaluations(summary, cells):
    """Member-sample pairs of the table: all, and at full cadence (0-d ``xp``, no read-back)."""
    xp = cells.xp
    pairs = summary.num_members[cells.family] * _extent(cells)[1]
    return xp.sum(pairs), xp.sum(xp.where(cells.D == 1, pairs, 0))


def _add_at(out, index, values):
    """``out[index] += values``, repeated indices summed: ``np.add.at`` on NumPy,
    ``cupyx.scatter_add`` on CuPy.

    NumPy adds in the order of the index arrays, so the result of a row does not depend on the
    rest of the batch when the caller keeps its cells in table order. On a GPU the order of
    repeated adds is not defined: equal to rounding only.
    """
    if get_array_module(out) is np:
        np.add.at(out, index, values)
    else:
        import cupyx  # only present alongside cupy

        cupyx.scatter_add(out, index, values)

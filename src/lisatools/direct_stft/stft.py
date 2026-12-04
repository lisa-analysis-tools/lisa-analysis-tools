"""The executor of the direct STFT: it transforms a given table of cells, without planning.

A *cell* (:class:`CellTable`) is a stretch ``[a, e)`` of a segment's samples for one family of
one row, with crossfades of half-widths ``h_l, h_r`` centred on ``a`` and ``e`` (the crossfades
of neighbouring cells add to one), transformed in one of two ways:

* **Decimated** (``D > 1``, ``M = nperseg // D``): heterodyned to the bin ``j_c``, sampled at
  ``n = D k'`` and transformed with an FFT of ``M`` points whose outputs are the segment's bins
  ``j_c + m``, ``m`` in ``[-M/2, M/2)``. Its only error is the alias of what lies outside them.
* **Full cadence** (``D = 1``): ``crossfade * Re zt`` at every sample into one real buffer per
  (row, segment), transformed once as :meth:`SegmentGrid.transform` does, as the dense template is.

Batched array code (NumPy or CuPy, from the tracks): host loops only over the distinct FFT
lengths, and array sizes read back to allocate. The grid's window and segment starts are copied
to the device once per grid (:func:`_grid_arrays`). A row's result does not depend on the other rows
of the batch: bitwise on NumPy, where complex products are written in real arithmetic (every
step one correctly rounded operation, whatever loop NumPy picks for an element) and repeated
indexed adds run in the order of the table; on a GPU the order of repeated adds is not defined,
so there a row equals itself alone to rounding only.
"""

from __future__ import annotations

import weakref
from dataclasses import dataclass, fields
from typing import Any

import numpy as np

from ..reftemplate.grid import SegmentGrid
from ..utils.utility import get_array_module
from .plan import crossfade
from .tracks import CubicTracks, KnotSummary, evaluate, knot_summary

__all__ = ["CellTable", "transform_cells", "dense_stft"]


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
        crossfade_table: From :func:`~lisatools.direct_stft.plan.design_crossfade`, best passed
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
    spectra, energy, outer = _transform_decimated(tracks, summary, grid, cells, table)
    _accumulate(out, grid, cells, spectra)
    buffers = _full_cadence(tracks, summary, grid, cells, table, out)
    evaluations, full = _evaluations(summary, cells)
    info = dict(
        evaluations=evaluations,
        evaluations_full=full,
        fft_points={Z.shape[-1]: Z.size for _, Z in spectra},
        full_buffers=buffers,
        rfft_points=buffers * tracks.num_channels * grid.nperseg,
        energy=energy,
        outer_energy=outer,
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
            read back to host ints.

    Returns:
        ``(R, nch, NT, NF)`` complex128 template.
    """
    xp = tracks.xp
    summary = knot_summary(tracks) if summary is None else summary
    first = grid.t0 + _grid_arrays(grid, xp)[1] * grid.dt
    last = first + (grid.nperseg - 1) * grid.dt
    overlap = (first <= summary.t_hi[:, None]) & (last >= summary.t_lo[:, None])
    family, segment = xp.nonzero(summary.live[:, None] & overlap)  # read-back: the table size
    cells = CellTable(summary.row[family], family, segment, 0, grid.nperseg, 0, 0, 1, 0)
    out, info = transform_cells(tracks, summary, grid, cells, None, validate=False)
    if stats is not None:
        counters = {key: int(info[key]) for key in ("evaluations", "evaluations_full")}
        stats.update(info, **counters)
    return out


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


def _transform_decimated(tracks, summary, grid, cells, table):
    """The spectra of the cells with ``D > 1``, one batch per FFT length.

    Per length ``M``: the flat (cell, sample) pairs, ``q = window * crossfades`` and the
    heterodyned family track at them, scattered into ``u (cells, nch, M)``, one batched FFT.

    Returns:
        ``(spectra, energy, outer)``: ``spectra`` a list of ``(index, Z)`` per length, ``index``
        ``(C,)`` into the table (table order) and ``Z (C, nch, M) = dt D fft(u)``, whose output
        ``i`` is the bin ``j_c + m``, ``m = (i + M // 2) % M - M // 2``; ``energy``, ``outer``
        ``(cells,)``: ``sum |Z|^2`` over channels and all bins / the bins with
        ``|m| >= 7 M // 16`` (the outer eighth), 0 for full-cadence cells.
    """
    xp = tracks.xp
    N, nch = grid.nperseg, tracks.num_channels
    window, start = _grid_arrays(grid, xp)
    energy, outer = xp.zeros(cells.size), xp.zeros(cells.size)
    spectra = []
    for D, index in _by_decimation(cells.D):  # host loop over the distinct FFT lengths
        if D == 1:
            continue
        M = N // D
        part = cells.take(index)
        cell, n = _samples(part)
        t = grid.t0 + (start[part.segment[cell]] + n) * grid.dt
        # (j_c mod N) n < N^2 in int64: exact for N < 3e9, and non-negative for any sign of j_c
        het = (2 * np.pi / N) * ((part.j_c[cell] % N) * n % N)
        re, im = _family_track(tracks, summary, part.family[cell], t, het)
        q = (window[n] * _fade(part, cell, n, table))[:, None]
        u = xp.zeros((part.size, nch, M), dtype=xp.complex128)
        u[cell, :, n // D] = q * re + 1j * (q * im)
        Z = (grid.dt * D) * xp.fft.fft(u, axis=-1)
        power = Z.real**2 + Z.imag**2
        energy[index] = power.sum(axis=(1, 2))
        edge = xp.abs(_offsets(M, xp)) >= (7 * M) // 16
        outer[index] = xp.where(edge, power, 0.0).sum(axis=(1, 2))
        spectra.append((index, Z))
    return spectra, energy, outer


def _accumulate(out, grid, cells, spectra):
    """Add decimated spectra to the template: ``Z / 2`` at bin ``j`` and ``conj(Z) / 2`` at bin
    ``-j`` (mod ``nperseg``), each where it falls in ``[bin_lo, bin_lo + num_freqs)``; at
    ``j = 0`` and ``N / 2`` both. One indexed add per FFT length, in the order of the table."""
    xp = get_array_module(out)
    N, lo, num = grid.nperseg, grid.bin_lo, grid.num_freqs
    channel = xp.arange(out.shape[1])
    for index, Z in spectra:  # host loop over the distinct FFT lengths
        j = cells.j_c[index][:, None] + _offsets(Z.shape[-1], xp)  # (C, M)
        bins = xp.stack([j % N, -j % N], axis=1)  # (C, 2, M): Z, conj Z
        c, side, i = xp.nonzero((bins >= lo) & (bins < lo + num))  # read-back: the add's size
        values = Z[c, :, i]  # (K, nch)
        values = 0.5 * xp.where((side == 1)[:, None], xp.conj(values), values)
        cell = index[c][:, None]
        target = (cells.row[cell], channel, cells.segment[cell], (bins[c, side, i] - lo)[:, None])
        _add_at(out, target, values)


def _full_cadence(tracks, summary, grid, cells, table, out):
    """Add the cells with ``D = 1``: ``crossfades * Re zt`` at every sample of ``[a - h_l,
    e + h_r)`` into one real buffer per distinct (row, segment), then one batched transform
    (:func:`_rfft_band`, which applies the window) added to ``out[row, :, segment]``.

    Returns:
        The number of buffers.
    """
    xp = tracks.xp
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
    out[keys // NT, :, keys % NT, :] += _rfft_band(grid, window, buffer)
    return int(keys.size)


def _rfft_band(grid, window, x):
    """:meth:`SegmentGrid.transform` with the window already on the device: ``(..., nperseg)``
    real segments -> ``(..., num_freqs)`` pixels ``dt * rfft(window x)`` (the same operations, so
    the same bits on NumPy)."""
    spectrum = grid.dt * get_array_module(x).fft.rfft(window * x, axis=-1)
    return spectrum[..., grid.bin_lo : grid.bin_lo + grid.num_freqs]


#: Device copies of a grid's ``(window, start)``, per array module and device, for as long as
#: the grid lives (a ``SegmentGrid`` hashes by identity).
_ON_DEVICE: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def _grid_arrays(grid, xp):
    """``(window (N,) float64, start (NT,) int64)`` of the grid on ``xp``, copied once per grid
    (and per GPU)."""
    copies = _ON_DEVICE.setdefault(grid, {})
    key = (xp, None if xp is np else xp.cuda.runtime.getDevice())
    if key not in copies:
        copies[key] = (xp.asarray(grid.window), xp.asarray(grid.start))
    return copies[key]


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
    pairs = xp.sum(summary.members >= 0, axis=1)[cells.family] * _extent(cells)[1]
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

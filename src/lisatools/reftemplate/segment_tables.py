"""Backend 1: spectra of the reference's phase factor per segment ("tables"), for signals with many
components over long data (EMRIs).

On a segment, a proposal's ``dz = zeta - zeta0`` is replaced by the quadratic through its values
at the segment's start, centre and end, ``q0 + q1 u + q2 u^2`` with ``u`` from -1 to 1. Since
``h - h0 = Re[dz exp(i Psi0)]``, the positive-frequency half of the segment's transform is then
``0.5 sum_p q_p M_p``, with ``M_p = dt FT[w u^p exp(i Psi0)]`` spectra of the reference alone,
built once. Segments near the end of the reference's tracks or outside them are transformed
exactly from the source's ``exact_channels``.
"""

from __future__ import annotations

import numpy as np

from ..utils.utility import asnumpy
from .core import Correction, NodeValues
from .grid import SegmentGrid

__all__ = ["SegmentTables"]

#: Values of :attr:`SegmentTables.segment_mode`.
_ZERO, _TABLES, _EXACT = 0, 1, 2


class SegmentTables(Correction):
    """``dh`` from three complex numbers per (component, channel, segment) and tables of the
    reference.

    :meth:`set_reference` sets :attr:`segment_mode` ``(NT,)`` int8 (host):

    - 1, tables: inside the reference's track span and ending at least ``tail`` before it does.
      The nodes are the start, centre and end of these segments.
    - 2, exact: the other segments within ``tail`` of the reference's signal, and those whose
      band is wider than ``max_width``. Both the reference and the proposals must then provide
      ``exact_channels``.
    - 0, zero: the rest; a proposal whose signal reaches one of them is not ok.

    It also sets :attr:`tables` ``(NT_tab, C, nch or 1, 3, W)`` (the channel axis is the
    carrier's), :attr:`band_lo` ``(NT_tab, C)`` host int, the rfft bin of the first of the ``W``
    columns, and :attr:`X_ref` ``(nch, NE, NF)``, the reference's exact segments.

    Args:
        grid: STFT segment grid of the templates.
        tail: Duration kept exact before the end of the reference's tracks and around its
            signal [s].
        n_side: Bins kept on each side of a component's frequency range over a segment.
        max_width: Widest band kept in the tables [bins] (``None``: no limit).
        max_elements: Complex numbers in one temporary of ``segments x C x nch x nperseg``; the
            segments per pass over the reference follow from it (at least one), and the peak of
            :meth:`set_reference` is about six such temporaries. Exact segments are transformed
            in blocks of ``segments x nch x nperseg`` within the same budget.
        precision, signal_floor, xp: As for :class:`Correction`; ``"single"`` keeps the tables
            and the coefficients in ``complex64``, exact segments and ``dh`` stay double.
    """

    def __init__(
        self,
        grid: SegmentGrid,
        *,
        tail: float = 43200.0,
        n_side: int = 30,
        max_width: int | None = None,
        max_elements: int = 2**24,
        precision="single",
        signal_floor=1e-2,
        xp=np,
    ):
        super().__init__(precision=precision, signal_floor=signal_floor, xp=xp)
        self.grid = grid
        self.tail = float(tail)
        self.n_side = int(n_side)
        self.max_width = max_width
        self.max_elements = int(max_elements)
        self._begin = grid.t0 + grid.start * grid.dt  # (NT,) first sample of each segment [s]
        self._end = self._begin + grid.duration  # its end node, one sample past its last sample
        self.segment_mode = self.tables = self.band_lo = self.X_ref = None
        self._tabled = self._exact = None  # host int: the segments of modes 1 and 2
        # on xp: (NT_tab, 3) node of each u = -1, 0, 1; (C, NT_tab, W) template column of each
        # table column, NF (a scratch column) for those outside the template band
        self._node_index = self._columns = None

    def delta(self, values: NodeValues, tracks, rows):
        """``(len(rows), nch, NT, NF)`` complex128: tables on mode-1 segments, the exact
        difference ``X(proposal) - X_ref`` on mode-2 segments, zero elsewhere."""
        xp, grid = self.xp, self.grid
        rows = np.asarray(rows, dtype=np.int64)
        nch = values.dz.shape[2]
        out = xp.zeros((rows.size, nch, grid.start.size, grid.num_freqs + 1), dtype=xp.complex128)
        self._add_tables(out, values.dz[xp.asarray(rows)])
        if self._exact.size:
            if not _has_exact_channels(tracks):
                raise ValueError(
                    f"{self._exact.size} segments are exact; the proposal's tracks lack "
                    "exact_channels."
                )
            exact = xp.asarray(self._exact)
            for i, row in enumerate(rows):  # out[i, :, exact] would put the segments first
                x = self._exact_transform(tracks, int(row), self._exact, nch)
                out[i][:, exact, : grid.num_freqs] = x - self.X_ref
        return out[..., : grid.num_freqs]  # without the scratch column

    def _prepare(self, tracks0) -> np.ndarray:
        """Classify the segments, build the tables and ``X_ref``; return the nodes."""
        grid, xp = self.grid, self.xp
        num_comp, nch = tracks0.envelope(self._begin[:1]).shape[1:3]  # one time: C and nch
        per_segment = num_comp * nch * grid.nperseg  # elements of a segment's temporaries
        mode, band_lo, width = self._classify(tracks0, per_segment)
        tabled, exact = np.flatnonzero(mode == _TABLES), np.flatnonzero(mode == _EXACT)
        tables = self._tables(tracks0, tabled, band_lo, width, per_segment)
        x_ref = None
        if exact.size:
            x_ref = self._exact_transform(tracks0, 0, exact, nch)
            if not bool(xp.isfinite(x_ref).all()):
                raise ValueError("The reference's exact_channels are not finite on exact segments.")

        # nodes in half samples, so that the end of a segment and the start of the next are one
        halves = 2 * grid.start[tabled, None] + np.arange(3) * grid.nperseg  # start, centre, end
        unique, node_index = np.unique(halves.ravel(), return_inverse=True)
        node_index = node_index.reshape(halves.shape)
        pairs = np.concatenate([node_index[:, :2], node_index[:, 1:]])
        columns = band_lo.T[:, :, None] - grid.bin_lo + np.arange(width)  # (C, NT_tab, W)
        columns[(columns < 0) | (columns >= grid.num_freqs)] = grid.num_freqs
        # _limit: a signal must not reach a zero segment (on a contiguous grid, the extent of the
        # other segments); every zero segment lies wholly before or after the reference's signal
        s_lo, s_hi = _row0(tracks0.signal_span())
        zero = mode == _ZERO
        before, after = zero & (self._end <= s_lo), zero & (self._begin >= s_hi)

        self.segment_mode, self.tables, self.band_lo, self.X_ref = mode, tables, band_lo, x_ref
        self._tabled, self._exact = tabled, exact
        self._node_index, self._columns = xp.asarray(node_index), xp.asarray(columns)
        self._pairs = np.unique(pairs, axis=0)  # overlapping segments share pairs
        self._need = (float(self._begin[tabled[0]]), float(self._end[tabled[-1]]))
        self._limit = (
            float(self._end[before].max()) if before.any() else -np.inf,
            float(self._begin[after].min()) if after.any() else np.inf,
        )
        return grid.t0 + unique * (grid.dt / 2)

    def _classify(self, tracks0, per_segment: int):
        """``(segment_mode, band_lo, W)``: modes from the reference's spans, segments whose band
        is wider than ``max_width`` made exact, ``band_lo`` of the mode-1 segments and their
        widest band ``W``. Raises ``ValueError`` if no segment is left for the tables or the
        exact ones cannot be made."""
        t_lo, t_hi = _row0(tracks0.span())
        s_lo, s_hi = _row0(tracks0.signal_span())
        inside = (self._begin >= t_lo) & (self._end <= t_hi - self.tail)
        near_signal = (self._begin < s_hi + self.tail) & (self._end > s_lo - self.tail)
        mode = np.where(inside, _TABLES, np.where(near_signal, _EXACT, _ZERO)).astype(np.int8)

        tabled = np.flatnonzero(mode == _TABLES)
        band_lo, width = self._bands(tracks0, tabled, per_segment)
        if self.max_width is not None:
            narrow = width.max(axis=1) <= self.max_width
            mode[tabled[~narrow]] = _EXACT
            band_lo, width = band_lo[narrow], width[narrow]
        num_exact = int(np.count_nonzero(mode == _EXACT))
        if width.size == 0:
            raise ValueError(
                "No segment can use tables (inside the reference's tracks, ending tail before "
                "them, with a band within max_width)."
            )
        if num_exact and not _has_exact_channels(tracks0):
            raise ValueError(f"{num_exact} segments must be exact; the tracks lack exact_channels.")
        return mode, band_lo, int(width.max())

    def _add_tables(self, out, dz) -> None:
        """Add ``0.5 sum_c sum_p q_p M_p`` from ``dz`` ``(R, C, nch, K)`` to the mode-1 segments of
        ``out`` ``(R, nch, NT, NF + 1)``, one component at a time."""
        xp = self.xp
        v = dz[..., self._node_index]  # (R, C, nch, NT_tab, 3): at u = -1, 0, 1
        lo, mid, hi = v[..., 0], v[..., 1], v[..., 2]
        # the quadratic through the three nodes, times the 1/2 of the positive-frequency half
        q = 0.5 * xp.stack([mid, (hi - lo) / 2, (hi + lo - 2 * mid) / 2], axis=2)
        q = q.astype(self.tables.dtype)[..., None]  # (R, C, 3, nch, NT_tab, 1)
        tables = self.tables.transpose(1, 3, 2, 0, 4)  # (C, 3, nch or 1, NT_tab, W)
        segment = xp.asarray(self._tabled)[:, None]
        for c in range(tables.shape[0]):  # within a component only the scratch column repeats
            qc, mc = q[:, c], tables[c]
            term = qc[:, 0] * mc[0] + qc[:, 1] * mc[1] + qc[:, 2] * mc[2]
            out[:, :, segment, self._columns[c]] += term

    def _bands(self, tracks0, segments, per_segment: int):
        """``(band_lo, width)``, ``(len(segments), C)`` host int each: the reference's frequency
        range over each segment and every channel, in rfft bins, plus ``n_side`` on each side."""
        grid, xp = self.grid, self.xp
        freq = np.empty((2, segments.size, tracks0.num_components))
        for part in self._blocks(segments.size, per_segment):
            rate = xp.diff(self._carrier(tracks0, segments[part]), axis=-1) / (2 * np.pi * grid.dt)
            freq[0, part] = asnumpy(rate.min(axis=(1, 3))).T
            freq[1, part] = asnumpy(rate.max(axis=(1, 3))).T
        if not np.isfinite(freq).all():
            raise ValueError("The reference's carrier is not finite on the segments of the tables.")
        band_lo = np.floor(freq[0] * grid.duration).astype(np.int64) - self.n_side
        band_hi = np.ceil(freq[1] * grid.duration).astype(np.int64) + self.n_side
        return band_lo, band_hi - band_lo + 1

    def _tables(self, tracks0, segments, band_lo, width: int, per_segment: int):
        """``(len(segments), C, nch or 1, 3, width)``: ``M_p = dt fft(w u^p exp(i Psi0))`` on the
        ``width`` bins from ``band_lo``, zero outside the template band."""
        grid, xp = self.grid, self.xp
        n = grid.nperseg
        u = (2.0 * np.arange(n) - n) / n  # (t - centre) / (duration / 2) at the samples
        weights = xp.asarray(grid.window * u ** np.arange(3)[:, None])  # (3, n): w u^p
        dtype = xp.complex64 if self.precision == "single" else xp.complex128
        tables = None
        for part in self._blocks(segments.size, per_segment):
            phase = xp.exp(1j * self._carrier(tracks0, segments[part]))  # (C, nch or 1, nb, n)
            if tables is None:
                tables = xp.zeros((segments.size, *phase.shape[:2], 3, width), dtype=dtype)
            bins = band_lo[part, :, None] + np.arange(width)  # (nb, C, W) rfft bins
            in_band = (bins >= grid.bin_lo) & (bins < grid.bin_lo + grid.num_freqs)
            in_band = xp.asarray(in_band)[:, :, None]  # (nb, C, 1, W)
            index = xp.asarray(np.clip(bins, 0, n - 1).transpose(1, 0, 2)[:, None])  # (C,1,nb,W)
            for p in range(3):
                spectrum = grid.dt * xp.fft.fft(weights[p] * phase, axis=-1)
                picked = xp.take_along_axis(spectrum, index, axis=-1).transpose(2, 0, 1, 3)
                tables[part, :, :, p] = xp.where(in_band, picked, 0.0)
        return tables

    def _exact_transform(self, tracks, row: int, segments, nch: int):
        """``(nch, len(segments), NF)`` complex128: ``grid.transform`` of the row's exact series.
        The reference and the proposals go through this same code and the same blocks, so that
        ``X - X_ref`` is exactly zero at the reference."""
        grid, xp = self.grid, self.xp
        parts = []
        for part in self._blocks(segments.size, nch * grid.nperseg):
            times = grid.times(segments[part])
            series = xp.asarray(tracks.exact_channels(row, times.ravel()), dtype=xp.float64)
            parts.append(grid.transform(series.reshape(-1, *times.shape), xp=xp))
        return xp.concatenate(parts, axis=1)

    def _carrier(self, tracks0, segments):
        """``(C, nch or 1, len(segments), nperseg)`` float64: the reference's carrier at the
        samples of ``segments``."""
        times = self.grid.times(segments)
        carrier = self.xp.asarray(tracks0.carrier(times.ravel())[0], dtype=self.xp.float64)
        return carrier.reshape(*carrier.shape[:2], *times.shape)

    def _blocks(self, num: int, per_segment: int):
        """Slices of consecutive entries of ``range(num)``, as many per slice as fit
        ``max_elements`` at ``per_segment`` elements each (at least one)."""
        step = max(1, self.max_elements // per_segment)
        return (slice(i, i + step) for i in range(0, num, step))


def _row0(interval) -> tuple[float, float]:
    """``(lo, hi)`` of row 0 of an interval ``(t_lo, t_hi)`` of ``(R,)`` arrays."""
    lo, hi = interval
    return float(lo[0]), float(hi[0])


def _has_exact_channels(tracks) -> bool:
    return getattr(tracks, "exact_channels", None) is not None

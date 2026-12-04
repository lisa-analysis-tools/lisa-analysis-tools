"""The STFT segment grid of a waveform, in one place.

:func:`segment_grid` is the only code that decides whether segments are contiguous or overlap.
Everything else takes any :attr:`SegmentGrid.start` and loops over the segments it lists, except
:meth:`SegmentGrid.place`, which is for contiguous grids and refuses others. A pixel is
``dt * rfft(w * x)`` of a segment, on the band :meth:`TDWaveformBase.fft` keeps, Fourier origin
at the segment start.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..utils.utility import tukey

__all__ = ["SegmentGrid", "segment_grid"]


@dataclass(frozen=True, eq=False)  # array fields: equality is identity
class SegmentGrid:
    """Segments of a sampled series and the band of their transforms.

    Attributes:
        t0, dt: Time of sample 0 and the sampling interval [s].
        start: ``(NT,)`` int64, first sample of each segment.
        nperseg: Samples per segment.
        window: ``(nperseg,)`` host float64.
        bin_lo, num_freqs: Template bin ``k`` is rfft bin ``bin_lo + k``.
    """

    t0: float
    dt: float
    start: np.ndarray
    nperseg: int
    window: np.ndarray
    bin_lo: int
    num_freqs: int

    @property
    def duration(self) -> float:
        """Length of one segment [s]."""
        return self.nperseg * self.dt

    def times(self, segments) -> np.ndarray:
        """``(len(segments), nperseg)`` sample times of the given segments (host)."""
        first = self.start[np.asarray(segments, dtype=np.int64)]
        return self.t0 + (first[:, None] + np.arange(self.nperseg)) * self.dt

    def transform(self, x, xp=np):
        """``(..., nperseg)`` real segments -> ``(..., num_freqs)`` pixels ``dt * rfft(w x)``."""
        spectrum = self.dt * xp.fft.rfft(xp.asarray(self.window) * x, axis=-1)
        return spectrum[..., self.bin_lo : self.bin_lo + self.num_freqs]

    def place(self, template, start_times, xp=np):
        """Put ``(B, nch, NT_loc, NF)`` templates starting at ``start_times`` ``(B,)`` on the grid.

        Contiguous grids only. Returns ``(B, nch, NT, NF)``, zero outside each template; the
        segments of a template that fall outside the grid are dropped.
        """
        num_seg = self.start.size
        if np.any(np.diff(self.start) != self.nperseg):
            raise ValueError("SegmentGrid.place needs contiguous segments.")
        num_rows, nch, num_local, num_freqs = template.shape
        offset = xp.rint((xp.asarray(start_times) - self.t0) / self.duration).astype(xp.int64)
        segment = offset[:, None] + xp.arange(num_local)  # (B, NT_loc) grid segment of each
        row, local = xp.nonzero((segment >= 0) & (segment < num_seg))
        out = xp.zeros((num_rows, nch, num_seg, num_freqs), dtype=template.dtype)
        out[row, :, segment[row, local]] = template[row, :, local]
        return out


def segment_grid(waveform, overlap: int = 1, window=None) -> SegmentGrid:
    """The STFT grid of ``waveform`` (a ``TDWaveformBase`` or anything with its attributes).

    Segments of ``waveform.nperseg`` samples every ``nperseg // overlap`` samples over the data;
    ``overlap = 1`` is the contiguous grid of the waveform's own STFT. The default window is the
    waveform's Tukey window and the band is the one ``TDWaveformBase.fft`` keeps.

    Raises:
        ValueError: if the waveform does not analyse in the STFT domain, ``overlap`` does not
            divide ``nperseg``, or (default window) ``tukey_alpha`` is not in ``(0, 1)``.
    """
    if waveform.analysis_domain != "STFT":
        raise ValueError(f"segment_grid needs an STFT waveform, got {waveform.analysis_domain}.")
    nperseg = int(waveform.nperseg)
    if overlap < 1 or nperseg % overlap:
        raise ValueError(f"overlap={overlap} does not divide nperseg={nperseg}.")
    hop = nperseg // overlap
    num_samples = int(waveform.domain_settings.N)
    dt = float(waveform.dt)
    if window is None:
        # TDWaveformBase.fft always windows with tukey, which refuses alpha outside (0, 1)
        alpha = waveform.tukey_alpha
        if not 0.0 < alpha < 1.0:
            raise ValueError(f"tukey_alpha={alpha}: the waveform's Tukey window needs (0, 1).")
        window = tukey(nperseg, alpha, xp=np)
    # same arithmetic as TDWaveformBase.fft, so the band holds the same bins
    freqs = np.arange(0, nperseg // 2 + 1, dtype=np.float64) / (nperseg * dt)
    bin_lo = int(np.searchsorted(freqs, waveform.freq_min))
    bin_hi = int(np.searchsorted(freqs, waveform.freq_max, side="right"))
    return SegmentGrid(
        t0=float(waveform.data_t0),
        dt=dt,
        start=np.arange((num_samples - nperseg) // hop + 1, dtype=np.int64) * hop,
        nperseg=nperseg,
        window=np.asarray(window, dtype=np.float64),
        bin_lo=bin_lo,
        num_freqs=bin_hi - bin_lo,
    )

"""Bounded batches of windowed FFTs for native corrections."""

import weakref

import numpy as np


class ExactSegmentFFT:
    """Keep the geometry of the exact segments beside the native waveform arrays."""

    def __init__(self, grid, segments, step, channels, max_elements, xp):
        self.grid = grid
        self.start = xp.asarray(grid.start[segments])
        self.sample = xp.arange(grid.nperseg)
        self.window = xp.asarray(grid.window)
        self.channels = channels
        self.step = step
        self.max_elements = max_elements
        self.xp = xp

    def blocks(self, tracks, rows):
        """Yield row and exact-segment slices with their complex128 spectra.

        Each source callback sees the same blocks as the singleton reference.
        Copy its channels into the workspace before asking for the next row:
        source generators may return a view of their reusable output.
        """
        g, xp = self.grid, self.xp
        for s in range(0, self.start.size, self.step):
            ss = slice(s, min(s + self.step, self.start.size))
            samples = self.start[ss, None] + self.sample
            times = (g.t0 + samples * g.dt).ravel()
            nseg = samples.shape[0]
            row_step = max(1, self.max_elements // (self.channels * times.size))
            for r in range(0, len(rows), row_step):
                rr = slice(r, min(r + row_step, len(rows)))
                series = xp.empty((rr.stop - r, self.channels, nseg, g.nperseg), dtype=xp.float64)
                for j, row in enumerate(rows[rr]):
                    channels = xp.asarray(tracks.exact_channels(int(row), times))
                    series[j] = channels.reshape(self.channels, nseg, g.nperseg)
                series *= self.window
                spectrum = g.dt * xp.fft.rfft(series, axis=-1)
                yield rr, ss, spectrum[..., g.bin_lo : g.bin_lo + g.num_freqs]


def aligned_stft(grid, xp, max_elements=2**20):
    """Project complete, regularly sampled data segments directly onto the grid.

    The reference fixes the sample times for all subsequent proposals. Cache their
    intersection with the data on first use. Return None for a different geometry
    so a caller can use its ordinary waveform transform.
    """
    window = xp.asarray(grid.window)
    nt, ns, nf = len(grid.start), grid.nperseg, grid.num_freqs
    contiguous = np.array_equal(grid.start, np.arange(nt) * ns)
    last_times, placement = None, None

    def project(times, channels):
        nonlocal last_times, placement
        if last_times is None or times is not last_times():
            last_times, placement = weakref.ref(times), None
            if contiguous and len(times) and len(times) % ns == 0:
                indices = np.rint((times - grid.t0) / grid.dt)
                offset = int(indices[0])
                if offset % ns == 0 and np.array_equal(indices, offset + np.arange(len(times))):
                    source = offset // ns
                    placement = source, max(source, 0), min(source + len(times) // ns, nt)
        if placement is None:
            return None

        source, first, end = placement
        rows, nch, _ = channels.shape
        out = xp.zeros((rows, nch, nt, nf), dtype=xp.complex128)
        if first >= end:
            return out
        data = channels.reshape(rows, nch, -1, ns)
        transforms = max(1, max_elements // (nch * ns))
        for row in range(0, rows, transforms):
            rr = slice(row, min(row + transforms, rows))
            step = max(1, transforms // (rr.stop - row))
            for s in range(first, end, step):
                stop = min(s + step, end)
                tile = data[rr, :, s-source : stop-source].copy()
                # TDWaveformBase.fft windows in the precision of the time series.
                tile *= window
                spectrum = xp.fft.rfft(tile, axis=-1) * grid.dt
                out[rr, :, s:stop] = spectrum[..., grid.bin_lo : grid.bin_lo + nf]
        return out

    return project

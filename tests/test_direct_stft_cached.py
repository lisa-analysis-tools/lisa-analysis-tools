"""``direct_stft`` on the prototype's cached MBHB tracks and grids, against ``dense_stft`` (NumPy).

The three systems of ``scripts/mbh/direct_stft_spike.py`` (track knots cached in
``scripts/mbh/direct_stft_out/cache/``; skipped when the cache is absent) on its three grids, at
``tol = 1e-4``: every segment within ``tol``. Each file holds the knots ``x (8, n)``, the complex
envelopes ``c (8, 3, n)`` and the carrier phases ``phi (8, n)`` of 8 sub-sources; sub-sources
``s`` and ``s + 4`` are a mode and its negative-m partner (the prototype's ``Tracks.families``).
The cached tracks have no zero anchors (made in the TD domain): their start is a jump.

About 30 s on an idle machine; the dense reference is built a few segments at a time.
"""

from __future__ import annotations

import os
import unittest

import numpy as np
from scipy.signal.windows import hann, tukey

from lisatools.direct_stft import cubic_tracks, dense_stft, direct_stft
from lisatools.reftemplate.grid import SegmentGrid

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, os.pardir, "scripts", "mbh", "direct_stft_out", "cache")
SYSTEMS = (
    "tracks_mbh_1e6_5e5_tm20_30d.npz",
    "tracks_mbh_1e6_5e5_tm19.6_30d.npz",
    "tracks_mbh_3e5_1.5e5_tm20_30d.npz",
)
DAY, DT, T0 = 86400.0, 5.0, 97729089.327664  # the prototype's
N_DATA = int(round(30 * DAY / DT))
F_MIN, F_MAX = 5e-5, 5e-2
TOL = 1e-4
#: Member-sample pairs of the dense reference per call (memory: about 365 B each), at least one
#: segment: one 7-day segment of the 8 members is 0.97 million.
DENSE_PAIRS = 1_000_000


def prototype_grids():
    """The prototype's ``make_grids``: contiguous Tukey 0.1 segments of 1 and 7 days (from sample
    0 to past the end of the data), Hann segments of 1 day every quarter day."""

    def grid(nper, start, window):
        T = nper * DT
        bin_lo = int(np.ceil(F_MIN * T - 1e-9))
        bin_hi = min(int(np.floor(F_MAX * T + 1e-9)), nper // 2)
        return SegmentGrid(T0, DT, start, nper, window, bin_lo, bin_hi - bin_lo + 1)

    day, week = int(round(DAY / DT)), int(round(7 * DAY / DT))
    hop = day // 4
    return {
        "tukey0.1_1d_contig": grid(day, np.arange(0, N_DATA, day), tukey(day, 0.1)),
        "tukey0.1_7d_contig": grid(week, np.arange(0, N_DATA, week), tukey(week, 0.1)),
        "hann_1d_hop4": grid(day, np.arange(0, N_DATA - day + hop, hop), hann(day, sym=False)),
    }


def load(name):
    """``CubicTracks`` of a cached system: one row, families ``s % 4``."""
    data = np.load(os.path.join(CACHE, name))
    num = data["x"].shape[0]
    return cubic_tracks(data["x"], data["c"], data["phi"], np.zeros(num, int), np.arange(num) % 4)


def dense_by_parts(tracks, grid):
    """``dense_stft`` a few segments at a time (bounded memory); also returns its evaluations."""
    per_call = max(1, DENSE_PAIRS // (tracks.num_components * grid.nperseg))
    parts, evaluations = [], 0
    for i in range(0, grid.start.size, per_call):  # test code: a loop over chunks of segments
        sub = SegmentGrid(
            grid.t0, grid.dt, grid.start[i : i + per_call], grid.nperseg, grid.window,
            grid.bin_lo, grid.num_freqs,
        )  # fmt: skip
        stats = {}
        parts.append(dense_stft(tracks, sub, stats=stats))
        evaluations += stats["evaluations"]
    return np.concatenate(parts, axis=2), evaluations


def segment_errors(got, want):
    """(NT,) relative L2 per live segment over channels and bins (row 0); NaN where dead."""
    err = np.sqrt(np.sum(np.abs(got[0] - want[0]) ** 2, axis=(0, 2)))
    norm = np.sqrt(np.sum(np.abs(want[0]) ** 2, axis=(0, 2)))
    return np.where(norm > 0, err / np.where(norm > 0, norm, 1.0), np.nan)


@unittest.skipUnless(
    os.path.isdir(CACHE) and os.listdir(CACHE), "no cached tracks in scripts/mbh/direct_stft_out"
)
class CachedSystemsTest(unittest.TestCase):
    def test_worst_segment_within_tol(self):
        grids = prototype_grids()
        for name in SYSTEMS:
            tracks = load(name)
            for key, grid in grids.items():
                with self.subTest(system=name, grid=key):
                    dense, _ = dense_by_parts(tracks, grid)
                    got = direct_stft(tracks, grid, TOL)
                    err = segment_errors(got, dense)
                    self.assertGreater(np.sum(np.isfinite(err)), 0)
                    self.assertLessEqual(np.nanmax(err), TOL)
                    # dead segments stay exactly zero
                    np.testing.assert_array_equal(got[:, :, np.isnan(err)], 0.0)


if __name__ == "__main__":
    unittest.main()

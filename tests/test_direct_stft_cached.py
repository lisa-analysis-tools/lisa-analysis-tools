"""``direct_stft`` on the prototype's cached MBHB tracks and grids, against ``dense_stft`` (NumPy).

The three systems of ``scripts/mbh/direct_stft_spike.py`` (track knots cached in
``scripts/mbh/direct_stft_out/cache/``; skipped when the cache is absent) on its three grids, at
``tol`` 1e-4 and 1e-5, check every segment at depths 0, 1 and full. Check absolute costs against
the accurate 9a5b2bf7 baseline. At full depth keep the original prototype cost gate, and for its
nine misses also compare against replay at matching accuracy. Each file holds the knots
``x (8, n)``, the complex envelopes ``c (8, 3, n)`` and the carrier phases ``phi (8, n)`` of
8 sub-sources. Sub-sources ``s`` and ``s + 4`` are a mode and
its negative-m partner (the prototype's ``Tracks.families``). The cached tracks have no zero
anchors (made in the TD domain): their start is a jump.

Evaluations are compared as ABSOLUTE counts of member-sample pairs (one member's track at one
sample), which is what the prototype's ``evals`` counted too, over the samples of its cells
(inside the span, crossfades included, redone cells included). Fractions are not compared: the
prototype's are of its own dense count (each sample inside a span once), ours of ``dense_stft``'s
(every sample of every segment that overlaps a span, overlapping segments counting a sample
again).

About 60 s on an idle machine; the dense reference is built a few segments at a time.
"""

from __future__ import annotations

import itertools
import os
import unittest

import numpy as np
from scipy.signal.windows import hann, tukey

from lisatools.direct_stft import cubic_tracks, dense_stft, direct_stft
from lisatools.direct_stft.plan import FULL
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
TOLS = (1e-4, 1e-5)
#: The unsplit plan, the shipped default depth, and the full partition.
DEPTHS = (0, 1, FULL)
#: Member-sample pairs of the dense reference per call (memory: about 365 B each), at least one
#: segment: one 7-day segment of the 8 members is 0.97 million.
DENSE_PAIRS = 1_000_000
#: The gate of Task 5: full-depth evaluations at most this many times the prototype's.
GATE = 1.5
#: The prototype's dense evaluations (each sample inside a span once, all members): the systems
#: of 1e6 + 5e5 and of 3e5 + 1.5e5 solar masses.
_DENSE_1E6, _DENSE_3E5 = 1772360, 2765872
#: The prototype's "split + refine" evaluations [member-sample pairs] per (system, grid), at 1e-4
#: and 1e-5, from ``scripts/mbh/direct_stft_out/<system>__<grid>.txt``: at 1e-4 the row "all" of
#: its table "WHERE THE COST GOES" (exact); at 1e-5 its "evals" column (a fraction of its dense
#: count, 4 digits) times that count.
PROTOTYPE = {
    ("tracks_mbh_1e6_5e5_tm20_30d.npz", "tukey0.1_1d_contig"): (44014, 0.0464 * _DENSE_1E6),
    ("tracks_mbh_1e6_5e5_tm20_30d.npz", "tukey0.1_7d_contig"): (72196, 0.0415 * _DENSE_1E6),
    ("tracks_mbh_1e6_5e5_tm20_30d.npz", "hann_1d_hop4"): (134632, 0.1051 * _DENSE_1E6),
    ("tracks_mbh_1e6_5e5_tm19.6_30d.npz", "tukey0.1_1d_contig"): (63738, 0.0708 * _DENSE_1E6),
    ("tracks_mbh_1e6_5e5_tm19.6_30d.npz", "tukey0.1_7d_contig"): (65400, 0.0397 * _DENSE_1E6),
    ("tracks_mbh_1e6_5e5_tm19.6_30d.npz", "hann_1d_hop4"): (145434, 0.1108 * _DENSE_1E6),
    ("tracks_mbh_3e5_1.5e5_tm20_30d.npz", "tukey0.1_1d_contig"): (45262, 0.0348 * _DENSE_3E5),
    ("tracks_mbh_3e5_1.5e5_tm20_30d.npz", "tukey0.1_7d_contig"): (33148, 0.0159 * _DENSE_3E5),
    ("tracks_mbh_3e5_1.5e5_tm20_30d.npz", "hann_1d_hop4"): (79552, 0.0414 * _DENSE_3E5),
}


# Frozen before the onset fix. Each tolerance entry holds (evaluations at depth 0/1,
# evaluations at full depth, worst prototype segment / tol). Depth 1 independently
# reproduced the depth-0 counts in all 18 cases. The weekly 1e-4 prototype errors
# printed as 1.0 in the tables were rescored on the original knots without rounding.
BASELINE = {
    (SYSTEMS[0], "tukey0.1_1d_contig"): ((326668, 89160, 1.5), (385100, 151710, 1.8)),
    (SYSTEMS[0], "tukey0.1_7d_contig"): ((1925350, 76918, 1.048068), (1953172, 74622, 1.3)),
    (SYSTEMS[0], "hann_1d_hop4"): ((625466, 207564, 1.3), (710208, 249492, 1.8)),
    (SYSTEMS[1], "tukey0.1_1d_contig"): ((182530, 102934, 1.8), (255514, 174366, 1.6)),
    (SYSTEMS[1], "tukey0.1_7d_contig"): ((956350, 75508, 0.85), (986110, 74540, 1.3)),
    (SYSTEMS[1], "hann_1d_hop4"): ((676812, 201916, 1.4), (726460, 258880, 1.8)),
    (SYSTEMS[2], "tukey0.1_1d_contig"): ((222480, 103186, 1.4), (291672, 174072, 1.4)),
    (SYSTEMS[2], "tukey0.1_7d_contig"): ((844912, 59220, 1.049675), (849224, 57928, 1.3)),
    (SYSTEMS[2], "hann_1d_hop4"): ((405556, 128372, 1.6), (468780, 193514, 1.7)),
}


# First prototype run reaching the nominal worst-segment accuracy when tightened in
# steps of 0.9. Counts include every retry. Regenerate with direct_stft_cost_replay.py.
MATCHED_COST = {
    (SYSTEMS[0], "tukey0.1_1d_contig", 1e-4): 53502,
    (SYSTEMS[0], "tukey0.1_1d_contig", 1e-5): 139350,
    (SYSTEMS[0], "hann_1d_hop4", 1e-4): 139292,
    (SYSTEMS[1], "tukey0.1_1d_contig", 1e-4): 74870,
    (SYSTEMS[2], "tukey0.1_1d_contig", 1e-4): 53212,
    (SYSTEMS[2], "tukey0.1_1d_contig", 1e-5): 111308,
    (SYSTEMS[2], "tukey0.1_7d_contig", 1e-4): 33524,
    (SYSTEMS[2], "hann_1d_hop4", 1e-4): 83040,
    (SYSTEMS[2], "hann_1d_hop4", 1e-5): 130752,
}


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
        parts.append(dense_stft(tracks, sub, max_pairs=32768, stats=stats))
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
    def test_worst_segment_within_tol_and_the_gate(self):
        """Accuracy and counted work on exactly the same tracks and active bins."""
        grids = prototype_grids()
        for name in SYSTEMS:
            tracks = load(name)
            for key, grid in grids.items():
                dense, _ = dense_by_parts(tracks, grid)
                costs = {}
                for tol, depth in itertools.product(TOLS, DEPTHS):
                    stats = {}
                    got = direct_stft(
                        tracks, grid, tol, max_depth=depth, max_pairs=32768, stats=stats
                    )
                    case = dict(system=name, grid=key, tol=tol, depth=depth)
                    with self.subTest(check="accuracy", **case):
                        err = segment_errors(got, dense)
                        self.assertGreater(np.sum(np.isfinite(err)), 0)
                        self.assertLessEqual(np.nanmax(err), tol)
                        # dead segments stay exactly zero
                        np.testing.assert_array_equal(got[:, :, np.isnan(err)], 0.0)
                    i = TOLS.index(tol)
                    unsplit, full, prototype_error = BASELINE[name, key][i]
                    costs[tol, depth] = count = stats["evaluations"]
                    expected = full if depth == FULL else unsplit
                    with self.subTest(check="accurate-cost-regression", **case):
                        self.assertLessEqual(count, 1.15 * expected)
                    if depth == FULL:
                        with self.subTest(check="partition-cost", **case):
                            self.assertLessEqual(count, costs[tol, 0])
                        prototype = PROTOTYPE[name, key][i]
                        ratio = count / prototype
                        print(
                            f"{name} {key} {tol:g}: depth 0/1/full evaluations "
                            f"{costs[tol, 0]}/{costs[tol, 1]}/{count}, full/prototype "
                            f"{ratio:.3f}, prototype worst/tol {prototype_error:.6g}, "
                            f"legacy 1.5x gate {'PASS' if ratio <= GATE else 'FAIL'}"
                        )
                        with self.subTest(check="prototype-cost-original", ratio=ratio, **case):
                            self.assertLessEqual(count, GATE * prototype)
                        matched = MATCHED_COST.get((name, key, tol))
                        if matched is not None:
                            with self.subTest(check="prototype-cost-matched", **case):
                                self.assertLessEqual(count, GATE * matched)


if __name__ == "__main__":
    unittest.main()

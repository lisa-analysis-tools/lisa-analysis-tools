"""Executor of ``lisatools.direct_stft.stft`` on hand-made cell tables (NumPy only).

Synthetic MBHB-like tracks and the three grids of ``tests/_direct_stft_synthetic.py``. Checked:
the dense template against scipy's splines; partitions of segments into full-cadence cells and
mixtures of decimated and full-cadence cells against the dense template; decimated cells of any
band (too narrow ones included) against an independent transcription of the prototype's
``transform``; the fold at f = 0 and at Nyquist; the band; the counters; batch independence
(bitwise); the validation of a table.
"""

from __future__ import annotations

import re
import unittest

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.signal.windows import kaiser

from lisatools.direct_stft import (  # margins, stft: the modules
    CellTable,
    CubicTracks,
    cubic_tracks,
    dense_stft,
    knot_summary,
    margins,
    range_max,
    range_min,
    stft,
    transform_cells,
)
from lisatools.reftemplate.grid import SegmentGrid

try:
    from tests._direct_stft_synthetic import DAY, T0, dense_by_scipy, grids, merger_tracks
except ImportError:  # direct invocation from inside tests/
    from _direct_stft_synthetic import DAY, T0, dense_by_scipy, grids, merger_tracks

#: Three rows of different duration: the longest in the middle, the others left-padded.
T_MERGE, T_START = (5.3 * DAY, 6.1 * DAY, 4.2 * DAY), (1.5 * DAY, 0.4 * DAY, 3.1 * DAY)
#: Hand-made tables: crossfades and bands are designed for this tolerance ("generous").
TOL = 1e-12
#: Cuts of a segment, as fractions of it: full cadence, two decimated cells, full cadence. The
#: decimated cells and their crossfades stay clear of the Tukey taper.
CUTS = (0.15, 0.45, 0.8)
#: Added on both sides of every band of a hand-made decimated cell [Hz]: the cubic-spline tracks
#: have a power-law spectral tail (jumps of the third derivative at the knots) that the knot
#: frequencies do not see, ~1e-14 of a cell's energy 1e-3 Hz out and below 1e-16 at 2e-3 Hz.
EXTRA_HZ = 2.5e-3
GRIDS = grids()


def _fit(nodes, family=None):
    family = nodes.family if family is None else family
    return cubic_tracks(nodes.knots, nodes.envelope, nodes.phase, nodes.row, family)


def _uneven(nodes):
    """Family labels with row 1's (member 1, family 1) moved to family 0: families of 3 and 1
    members in row 1, of 2 in the other rows (so families have empty member slots)."""
    family = nodes.family.copy()
    family[7] = 0
    return family


def _select(tracks, rows):
    """The components of ``rows`` as rows ``0, 1, ...`` in that order: one row alone, or the
    batch reordered. Coefficients are copied as they are."""
    keep = np.concatenate([np.flatnonzero(tracks.row == r) for r in rows])
    return CubicTracks(
        knots=tracks.knots[keep],
        envelope=tuple(a[keep] for a in tracks.envelope),
        phase=tuple(a[keep] for a in tracks.phase),
        row=np.array([list(rows).index(r) for r in tracks.row[keep]]),
        family=tracks.family[keep],
        num_rows=len(rows),
    )


def _renumber(cells, rows):
    """The cells of ``rows`` (two families per row) for :func:`_select` of those rows."""
    keep = np.concatenate([np.flatnonzero(cells.row == r) for r in rows])
    part = cells.take(keep)
    new_row = np.array([list(rows).index(r) for r in part.row])
    fields = {name: getattr(part, name) for name in CellTable.__dataclass_fields__}
    label = part.family - 2 * part.row
    return CellTable(**{**fields, "row": new_row, "family": 2 * new_row + label})


def _concat(*tables):
    names = CellTable.__dataclass_fields__
    return CellTable(**{k: np.concatenate([getattr(t, k) for t in tables]) for k in names})


def _live_pairs(summary, grid):
    """(family, segment) pairs whose segment overlaps the family's active span."""
    first = grid.t0 + grid.start * grid.dt
    last = first + (grid.nperseg - 1) * grid.dt
    overlap = (first <= summary.t_hi[:, None]) & (last >= summary.t_lo[:, None])
    return np.nonzero(summary.live[:, None] & overlap)


def _band(summary, grid, family, segment, lo, hi):
    """Bins ``[b_lo, b_hi]`` of a family's track over the samples ``[lo, hi)`` of a segment: its
    frequency range at the knots that bracket them and the envelope term at ``TOL``. None when
    the envelope is zero at all those knots (padding: left at full cadence)."""
    knots = summary.knots[family]
    t_lo, t_hi = grid.t0 + (grid.start[segment] + np.array([lo, hi - 1])) * grid.dt
    i0 = max(int(np.searchsorted(knots, t_lo, "right")) - 1, 0)
    i1 = min(int(np.searchsorted(knots, t_hi, "left")), knots.size - 1) + 1
    amp = range_max(summary.amp_max, family, i0, i1)
    if amp == 0:
        return None
    dnu = np.log(1 / TOL) * range_max(summary.damp_max, family, i0, i1) / amp / (2 * np.pi)
    nu_lo = range_min(summary.nu_lo_min, family, i0, i1) - dnu
    nu_hi = range_max(summary.nu_hi_max, family, i0, i1) + dnu
    return int(np.floor(nu_lo * grid.duration)), int(np.ceil(nu_hi * grid.duration))


def _cuts_cells(summary, grid, cuts, decimate):
    """Every live (family, segment) cut at ``cuts`` (fractions); crossfade half-widths half the
    shorter neighbour (the prototype's rule). ``decimate``: the two middle cells get generous
    bands, the second one a strictly longer FFT than the first; else all are full cadence."""
    N, T = grid.nperseg, grid.duration
    bounds = np.round(np.concatenate([[0.0], cuts, [1.0]]) * N).astype(int)
    length = np.diff(bounds)
    half = np.minimum(length[:-1], length[1:]) // 2
    h_l, h_r = np.concatenate([[0], half]), np.concatenate([half, [0]])
    ladder = margins.decimation_ladder(N)
    g = margins.design_crossfade(TOL)[0]
    rows = []
    for family, segment in zip(*_live_pairs(summary, grid)):
        shortest = 0
        for i in range(length.size):
            a, e, D, j_c = bounds[i], bounds[i + 1], 1, 0
            band = _band(summary, grid, family, segment, a - h_l[i], e + h_r[i])
            if decimate and 0 < i < length.size - 1 and band is not None:
                sides = np.array([h_l[i], h_r[i]])  # the shorter crossfade leaks further
                margin = int(margins.crossfade_margin(g, N, sides, np).max() + EXTRA_HZ * T)
                b_lo, b_hi = band[0] - margin, band[1] + margin
                fits = ladder[1][(ladder[1] >= b_hi - b_lo + 1) & (ladder[1] > shortest)]
                if fits.size and fits[0] < N:
                    D, j_c, shortest = N // fits[0], (b_lo + b_hi) // 2, fits[0]
            rows.append((summary.row[family], family, segment, a, e, h_l[i], h_r[i], D, j_c))
    return CellTable(*np.array(rows, dtype=np.int64).T)


def _max_rel(got, want):
    return np.abs(got - want).max() / np.abs(want).max()


def _prototype(nodes, grid, cells, table):
    """Independent transcription of the prototype's ``transform`` and accumulation for decimated
    cells, with scipy's splines on the node values. Returns the template and per cell
    ``(energy, outer energy)``."""
    N, lo, NF = grid.nperseg, grid.bin_lo, grid.num_freqs
    out = np.zeros((nodes.num_rows, 3, grid.start.size, NF), complex)
    energies = []
    for row, family, segment, a, e, h_l, h_r, D, j_c in zip(
        *(getattr(cells, k) for k in CellTable.__dataclass_fields__)
    ):
        M = N // D
        n = np.arange(-(-(a - h_l) // D) * D, e + h_r, D)
        q = grid.window[n].astype(float)
        if h_l:
            q = q * margins.crossfade(table, (n - (a - h_l) + 0.5) / (2 * h_l), np)
        if h_r:
            q = q * (1.0 - margins.crossfade(table, (n - (e - h_r) + 0.5) / (2 * h_r), np))
        t = grid.t0 + (grid.start[segment] + n) * grid.dt
        zt = 0.0
        label = family - 2 * row
        for k in (4 * row + label, 4 * row + label + 2):  # the fixture's layout
            x = nodes.knots[k]
            inside = (t >= x[0]) & (t <= x[-1])
            c = np.where(inside, CubicSpline(x, nodes.envelope[k], axis=-1)(t), 0.0)
            z = c * np.exp(-1j * CubicSpline(x, nodes.phase[k])(t))
            zt = zt + (np.conj(z) if nodes.conj[k] else z)
        u = np.zeros((3, M), complex)
        u[:, n // D] = q * zt * np.exp(-2j * np.pi * ((j_c * n) % N) / N)
        Z = np.fft.fft(u, axis=-1) * (grid.dt * D)
        j = j_c + (np.arange(M) + M // 2) % M - M // 2
        for jj, val in ((j % N, Z), ((-j) % N, np.conj(Z))):
            keep = (jj >= lo) & (jj < lo + NF)
            out[row, :, segment, jj[keep] - lo] += 0.5 * val[:, keep].T  # bins distinct per side
        power = np.abs(Z) ** 2
        energies.append((power.sum(), power[:, np.abs(j - j_c) >= (7 * M) // 16].sum()))
    return out, np.array(energies)


class CellTableTest(unittest.TestCase):
    def test_fields_size_take(self):
        cells = CellTable(
            row=np.array([0, 1, 1], dtype=np.int32),
            family=np.array([0, 2, 3]),
            segment=np.array([4, 5, 6]),
            a=np.array([0, 10, 20]),
            e=100,
            h_l=0,
            h_r=np.array([0, 5, 5]),
            D=np.array([1, 4, 8]),
            j_c=0,
        )
        self.assertEqual(cells.size, 3)
        self.assertIs(cells.xp, np)
        for name in CellTable.__dataclass_fields__:
            value = getattr(cells, name)
            self.assertEqual((value.dtype, value.shape), (np.int64, (3,)), name)
        np.testing.assert_array_equal(cells.e, 100)
        part = cells.take(np.array([True, False, True]))
        self.assertEqual(part.size, 2)
        np.testing.assert_array_equal(part.segment, [4, 6])
        np.testing.assert_array_equal(cells.take(np.array([2, 0])).D, [8, 1])
        self.assertEqual(cells.take(np.zeros(3, bool)).size, 0)
        with self.assertRaisesRegex(ValueError, "same length"):
            CellTable(*([np.zeros(3, int)] * 8 + [np.zeros(2, int)]))

    def test_validation(self):
        tracks = _fit(merger_tracks(T_MERGE[:1], T_START[:1]))
        summary, grid = knot_summary(tracks), GRIDS["tukey"]
        N = grid.nperseg
        good = dict(row=0, family=1, segment=2, a=100, e=200, h_l=50, h_r=50, D=4, j_c=10)
        bad = {  # the rule broken -> the change that breaks it
            "row is the row of the family": dict(row=1),
            "family indexes": dict(family=2),
            "segment indexes": dict(segment=grid.start.size),
            "a - h_l >= 0": dict(h_l=101),
            "e + h_r <= nperseg": dict(e=N - 10, h_r=11),
            "a < e": dict(e=100),
            "h_l, h_r >= 0": dict(h_r=-1),
            "D >= 1 divides nperseg": dict(D=7),
        }
        table = margins.design_crossfade(1e-4)[1]
        one = CellTable(**{k: np.array([v]) for k, v in good.items()})
        transform_cells(tracks, summary, grid, one, table)
        for rule, change in bad.items():
            cells = CellTable(**{k: np.array([v, change.get(k, v)]) for k, v in good.items()})
            with self.assertRaisesRegex(ValueError, "table: " + re.escape(rule) + r"[^;]*\.$"):
                transform_cells(tracks, summary, grid, cells, table)
        with self.assertRaisesRegex(ValueError, "no crossfade without a crossfade table"):
            transform_cells(tracks, summary, grid, one, None)
        # the planner's own tables skip the check (and its read-back)
        cells = CellTable(**{k: np.array([v, bad["a < e"].get(k, v)]) for k, v in good.items()})
        transform_cells(tracks, summary, grid, cells, table, validate=False)


class DenseTest(unittest.TestCase):
    def test_equals_scipy(self):
        hard = merger_tracks(T_MERGE, T_START)
        fixtures = {  # name -> (nodes, family labels)
            "hard start": (hard, None),
            "families of 1, 2 and 3 members": (hard, _uneven(hard)),
            "heavily padded": (merger_tracks(T_MERGE, T_START, pad_fraction=0.9), None),
            "onset and null": (
                merger_tracks(T_MERGE, T_START, onset=0.2 * DAY, null=3 * DAY),
                None,
            ),
        }
        for name, (nodes, family) in fixtures.items():
            tracks = _fit(nodes, family)
            for key, grid in GRIDS.items():
                with self.subTest(fixture=name, grid=key):
                    stats = {}
                    got = dense_stft(tracks, grid, stats=stats)
                    want = dense_by_scipy(nodes, grid)
                    self.assertEqual(got.shape, want.shape)
                    self.assertLess(_max_rel(got, want), 1e-11)
                    self.assertEqual(stats["fft_points"], {})

    def test_rows_alone_and_in_both_orders_are_bitwise_equal(self):
        tracks = _fit(merger_tracks(T_MERGE, T_START))
        for key in ("tukey", "hann_hop4"):
            grid = GRIDS[key]
            batch = dense_stft(tracks, grid)
            reverse = dense_stft(_select(tracks, [2, 1, 0]), grid)
            for r in range(3):
                alone = dense_stft(_select(tracks, [r]), grid)
                np.testing.assert_array_equal(alone[0], batch[r], err_msg=f"{key} row {r}")
                np.testing.assert_array_equal(reverse[2 - r], batch[r], err_msg=f"{key} row {r}")

    def test_counters(self):
        tracks = _fit(merger_tracks(T_MERGE, T_START))
        grid = GRIDS["tukey"]
        summary = knot_summary(tracks)
        stats = {}
        dense_stft(tracks, grid, summary, stats=stats)
        family, segment = _live_pairs(summary, grid)
        buffers = np.unique(summary.row[family] * grid.start.size + segment).size
        self.assertIs(type(stats["evaluations"]), int)  # read back on request
        self.assertEqual(stats["evaluations"], 2 * family.size * grid.nperseg)  # two members each
        self.assertEqual(stats["evaluations_full"], stats["evaluations"])
        self.assertEqual(stats["full_buffers"], buffers)
        self.assertEqual(stats["rfft_points"], buffers * 3 * grid.nperseg)


class FullCadenceTest(unittest.TestCase):
    def test_band_transform_is_the_grid_transform(self):
        x = np.random.default_rng(2).normal(size=(4, 3, 1))
        for key, grid in GRIDS.items():
            window, _ = stft._grid_arrays(grid, np)
            self.assertIs(stft._grid_arrays(grid, np)[0], window)  # copied once per grid
            series = x * np.random.default_rng(3).normal(size=grid.nperseg)
            np.testing.assert_array_equal(
                stft._rfft_band(grid, window, series), grid.transform(series), err_msg=key
            )

    def test_partitions_equal_dense(self):
        """The crossfades of neighbouring cells add to one: any partition into full-cadence
        cells is the dense template."""
        tracks = _fit(merger_tracks(T_MERGE, T_START))
        summary = knot_summary(tracks)
        table = margins.design_crossfade(TOL)[1]
        for key, grid in GRIDS.items():
            dense = dense_stft(tracks, grid, summary)
            for cuts in (CUTS, (0.3, 0.30625, 0.9)):
                with self.subTest(grid=key, cuts=cuts):
                    cells = _cuts_cells(summary, grid, cuts, decimate=False)
                    self.assertTrue(np.all(cells.D == 1) and np.any(cells.h_l > 0))
                    got, info = transform_cells(tracks, summary, grid, cells, table)
                    self.assertLess(_max_rel(got, dense), 1e-12)
                    np.testing.assert_array_equal(info["energy"], 0.0)


class DecimatedTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.nodes = merger_tracks(T_MERGE, T_START)
        cls.tracks = _fit(cls.nodes)
        cls.summary = knot_summary(cls.tracks)
        cls.table = margins.design_crossfade(TOL)[1]

    def _mixed(self, grid):
        cells = _cuts_cells(self.summary, grid, CUTS, decimate=True)
        return cells, transform_cells(self.tracks, self.summary, grid, cells, self.table)

    def test_mixed_tables_equal_dense(self):
        """Full-cadence cells and decimated cells of two FFT lengths in one segment (on the 4-day
        segments, nearly every cell holds an onset or a merger: one length at most)."""
        lengths = []
        for key, grid in GRIDS.items():
            with self.subTest(grid=key):
                cells, (got, info) = self._mixed(grid)
                dense = dense_stft(self.tracks, grid, self.summary)
                self.assertLess(_max_rel(got, dense), 1e-10)
                self.assertTrue(np.any(cells.D == 1) and np.any(cells.D > 1))
                self.assertEqual(len(info["fft_points"]), np.unique(cells.D[cells.D > 1]).size)
                for r, s in np.ndindex(3, grid.start.size):  # per (row, segment)
                    mine = (cells.row == r) & (cells.segment == s) & (cells.D > 1)
                    lengths.append(np.unique(cells.D[mine]).size)
        self.assertGreaterEqual(max(lengths), 2)

    def test_counters_and_energies(self):
        grid = GRIDS["tukey"]
        cells, (_, info) = self._mixed(grid)
        count = -(-(cells.e + cells.h_r) // cells.D) - (-(-(cells.a - cells.h_l) // cells.D))
        self.assertEqual(info["evaluations"], 2 * count.sum())
        self.assertEqual(info["evaluations_full"], 2 * count[cells.D == 1].sum())
        for M, points in info["fft_points"].items():
            self.assertEqual(points, np.sum(cells.D == grid.nperseg // M) * 3 * M)
        full = cells.D == 1
        np.testing.assert_array_equal(info["energy"][full], 0.0)
        self.assertTrue(np.all(info["energy"][~full] > 0))
        # generous bands: nearly nothing in the outer eighth
        self.assertTrue(np.all(info["outer_energy"][~full] < 1e-16 * info["energy"][~full]))

    def test_any_band_equals_the_prototype(self):
        """Decimated cells, generous or far too narrow, against the prototype's arithmetic:
        crossfades on one side or both, starts that are not multiples of D, negative bins and
        bins past Nyquist, two cells in one segment, a cell with one sample and one with none."""
        grid = GRIDS["tukey"]
        N = grid.nperseg
        rows = [  # row, family, segment, a, e, h_l, h_r, D, j_c
            (0, 0, 2, 1000, 6001, 500, 1234, 96, 40),
            (0, 1, 2, 3000, 9000, 700, 300, 45, 62),
            (0, 1, 3, 7777, 12000, 0, 999, 45, -150),
            (1, 2, 4, 3, 17000, 3, 280, 1080, 8635),
            (2, 5, 4, N - 500, N, 400, 0, 2, 70),
            (1, 3, 1, 5000, 5100, 50, 50, 720, 0),
            (2, 4, 3, 4960, 5000, 10, 30, 720, 3),
        ]
        cells = CellTable(*np.array(rows).T)
        got, info = transform_cells(self.tracks, self.summary, grid, cells, self.table)
        want, energies = _prototype(self.nodes, grid, cells, self.table)
        self.assertLess(_max_rel(got, want), 1e-11)
        np.testing.assert_allclose(info["energy"], energies[:, 0], rtol=1e-11)
        np.testing.assert_allclose(
            info["outer_energy"], energies[:, 1], rtol=1e-9, atol=1e-11 * energies[:, 0].max()
        )
        self.assertGreater(energies[3, 1], 1e-3 * energies[3, 0])  # M = 16 is far too narrow
        self.assertEqual(info["energy"][-1], 0.0)  # no multiple of D in [4950, 5030)

    def test_a_length_without_samples(self):
        """Every cell of an FFT length without a sample (no multiple of D in [a - h_l, e + h_r)):
        zeros, alone and beside a cell of the same length."""
        grid = GRIDS["tukey"]
        empty = (0, 0, 2, 5003, 5067, 0, 0, 1080, 4)  # multiples of 1080: 4320, 5400
        normal = (0, 1, 2, 1000, 9000, 300, 300, 1080, 60)

        def run(*rows):
            cells = CellTable(*np.array(rows).T)
            return transform_cells(self.tracks, self.summary, grid, cells, self.table)

        out, info = run(empty)
        np.testing.assert_array_equal(out, 0.0)
        np.testing.assert_array_equal(info["energy"], 0.0)
        self.assertEqual(info["evaluations"], 0)
        both, info = run(empty, normal)
        np.testing.assert_array_equal(both, run(normal)[0])
        self.assertEqual(info["energy"][0], 0.0)
        self.assertGreater(info["energy"][1], 0.0)

    def test_only_one_kind_and_empty(self):
        grid = GRIDS["hann_hop4"]
        cells, (mixed, info) = self._mixed(grid)
        decimated, info_d = transform_cells(
            self.tracks, self.summary, grid, cells.take(cells.D > 1), self.table
        )
        full, info_f = transform_cells(
            self.tracks, self.summary, grid, cells.take(cells.D == 1), self.table
        )
        np.testing.assert_array_equal(decimated + full, mixed)
        self.assertEqual(info_d["full_buffers"], 0)
        self.assertEqual(info_f["fft_points"], {})
        self.assertEqual(info_d["evaluations"] + info_f["evaluations"], info["evaluations"])
        empty, info_e = transform_cells(
            self.tracks, self.summary, grid, cells.take(np.zeros(cells.size, bool)), None
        )
        self.assertEqual(empty.shape, mixed.shape)
        np.testing.assert_array_equal(empty, 0.0)
        self.assertEqual(
            (info_e["evaluations"], info_e["full_buffers"], info_e["fft_points"]), (0, 0, {})
        )
        # accumulation into a given template
        out = full.copy()
        again, _ = transform_cells(
            self.tracks, self.summary, grid, cells.take(cells.D > 1), self.table, out=out
        )
        self.assertIs(again, out)
        np.testing.assert_allclose(again, mixed, rtol=0, atol=1e-14 * np.abs(mixed).max())

    def test_rows_alone_and_in_both_orders_are_bitwise_equal(self):
        """Mixed tables with families of 1, 2 and 3 members (empty member slots): each row alone,
        the rows reversed in the tracks, and reversed in the table only."""
        tracks = _fit(self.nodes, _uneven(self.nodes))
        summary = knot_summary(tracks)
        self.assertEqual(summary.members.shape[1], 3)
        for key in ("tukey", "hann_hop4"):
            grid = GRIDS[key]
            cells = _cuts_cells(summary, grid, CUTS, decimate=True)
            self.assertTrue(np.any(cells.D > 1))
            batch, info = transform_cells(tracks, summary, grid, cells, self.table)
            runs = {f"row {r} alone": [r] for r in range(3)}
            runs.update({"tracks reversed": [2, 1, 0], "table reversed": [0, 1, 2]})
            for name, rows in runs.items():
                part = _renumber(cells, rows)
                if name == "table reversed":
                    part = _concat(*(part.take(part.row == i) for i in (2, 1, 0)))
                mine = _select(tracks, rows)
                got, got_info = transform_cells(mine, knot_summary(mine), grid, part, self.table)
                for i, r in enumerate(rows):
                    message = f"{key}, {name}, row {r}"
                    np.testing.assert_array_equal(got[i], batch[r], err_msg=message)
                    for field in ("energy", "outer_energy"):
                        np.testing.assert_array_equal(
                            got_info[field][part.row == i], info[field][cells.row == r], message
                        )


class FoldTest(unittest.TestCase):
    """A track within the leakage of f = 0 and one within that of Nyquist, on a long segment
    (``j_c n`` beyond 2^31) with a Kaiser window (side lobes ~1e-14) and the whole rfft range."""

    N = 4 * 17280
    #: Frequencies [bins]: the window's main lobe (~10 bins) reaches past 0 and past N / 2.
    BINS = (1.3, 4 * 17280 / 2 - 1.7)

    @classmethod
    def setUpClass(cls):
        N, dt = cls.N, 5.0
        T = N * dt
        knots = T0 + np.linspace(-0.5 * T, 2.5 * T, 400)
        rel = (knots - T0) / T
        modulation = (1 + 0.2 * np.sin(2 * np.pi * rel / 3)) * np.exp(0.3j * rel)
        envelope = np.stack([np.outer([1.0, 0.7, -1.2], modulation) * size for size in (0.5, 1.5)])
        # family 0: z at positive frequency; family 1: z at negative frequency (conjugated)
        phase = np.stack([-2 * np.pi * cls.BINS[0] * rel, 2 * np.pi * cls.BINS[1] * rel])
        cls.tracks = cubic_tracks(
            np.stack([knots, knots]), envelope, phase, np.zeros(2, int), np.arange(2)
        )
        cls.summary = knot_summary(cls.tracks)
        start = np.array([0, N])
        cls.grid = SegmentGrid(T0, dt, start, N, kaiser(N, 30.0), 0, N // 2 + 1)
        # whole segments, M = 54; j_c = -3 (negative) and N / 2 - 2 (bins past Nyquist)
        cls.cells = CellTable(
            row=np.zeros(4, int),
            family=np.array([0, 0, 1, 1]),
            segment=np.array([0, 1, 0, 1]),
            a=0,
            e=N,
            h_l=0,
            h_r=0,
            D=N // 54,
            j_c=np.array([-3, -3, N // 2 - 2, N // 2 - 2]),
        )

    def test_equals_dense(self):
        self.assertTrue(np.all(self.summary.conj == [False, True]))
        dense = dense_stft(self.tracks, self.grid, self.summary)
        got = transform_cells(self.tracks, self.summary, self.grid, self.cells, None)[0]
        self.assertLess(_max_rel(got, dense), 1e-10)
        # a main lobe at both ends: there the folded half conj(Z) / 2 is not negligible
        for bins in (slice(0, 12), slice(self.N // 2 - 12, self.N // 2 + 1)):
            self.assertGreater(np.abs(dense[..., bins]).max(), 0.1 * np.abs(dense).max())

    def test_bins_outside_the_band_are_not_written(self):
        wide = transform_cells(self.tracks, self.summary, self.grid, self.cells, None)[0]
        for bin_lo, num in ((0, 20), (5, 9), (self.N // 2 - 10, 11), (1000, 50)):
            grid = SegmentGrid(
                self.grid.t0, self.grid.dt, self.grid.start, self.N, self.grid.window, bin_lo, num
            )
            got = transform_cells(self.tracks, self.summary, grid, self.cells, None)[0]
            np.testing.assert_array_equal(got, wide[..., bin_lo : bin_lo + num])
        np.testing.assert_array_equal(wide[..., 1000:1050], 0.0)


if __name__ == "__main__":
    unittest.main()

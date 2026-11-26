"""A template row of the sparse EMRI front end does not depend on the other rows of its batch.

``EMRITrackSource`` runs the sparse response once per length of response grid, on the rows' own
grids: no row's grid is padded to another's, so a row's response splines, tracks and template
are those of the row alone (a sampler's likelihood is then a function of the parameters only).
The source that padded every grid to the batch's longest is kept here as the reference
(:class:`_PaddedTrackSource`). These tests pin, on the CPU through the real response kernel,
every row of batches in several orders to the same row alone, bit for bit, and a row alone to
the reference. No FEW generator is needed: the template items are synthetic, as in
``tests/test_emri_sparse_driver.py``.
"""
import unittest
from types import SimpleNamespace

import numpy as np

from tests.test_emri_sparse_driver import DAY, T_START, _driver, _quadratic_coeffs

T_SEG = 14400.0
DT = 10.0
ALPHA = 0.3
W_LO = T_START + 1 * DAY
SEG = W_LO + np.arange(12) * T_SEG


def _item(t_k, sky, f0, seed):
    """A template item on the knots ``t_k`` [s, FEW clock]: three harmonics (a -m partner among
    them) with slowly varying complex amplitudes, exact quadratic phases."""
    rng = np.random.default_rng(seed)
    C = _quadratic_coeffs(t_k, np.array([0.1, 0.0, 0.2]), np.array([f0, 0.0, 4e-4]),
                          np.array([1e-10, 0.0, 0.0]))
    are = np.zeros((3, t_k.size - 1, 4))
    aim = np.zeros((3, t_k.size - 1, 4))
    are[:, :, 0] = 1.0 + 0.1 * rng.normal(size=(3, 1))
    aim[:, :, 0] = 0.2 * rng.normal(size=(3, 1))
    are[:, :, 1] = 1e-7 * rng.normal(size=(3, 1))
    return (t_k, C, np.array([[2, 0, 0], [3, 0, 1], [-2, 0, -1]]), are, aim), sky


#: rows 0 and 2 have response grids of one length on different knots (9 and 11), row 3 a
#: shorter grid (it stops inside the window), row 1 ends before the window and row 4 is too
#: short for the response splines
ROWS = (
    _item(np.linspace(0.0, 4 * DAY, 9), (0.3, 1.0, 0.2), 2e-3, 1),
    _item(np.linspace(0.0, 0.5 * DAY, 9), (0.3, 1.0, 0.2), 2e-3, 2),
    _item(np.linspace(1000.0, 5 * DAY + 1000.0, 11), (0.6, 2.0, -0.4), 2.2e-3, 3),
    _item(np.linspace(0.0, 2.3 * DAY, 9), (1.1, 0.4, 0.5), 1.8e-3, 4),
    _item(np.linspace(85000.0, 86000.0, 9), (0.3, 1.0, 0.2), 2e-3, 5),
)
TRACKED = (0, 2, 3)


def _response():
    return _driver(t_window=(W_LO, W_LO + 2 * DAY), data_dt=DT, sparse_dt=7200.0)


def _holder(item):
    return SimpleNamespace(t_arr=item[0][0])


class _PaddedTrackSource:
    """``EMRITrackSource`` before the change (the reference): ONE response call for all tracked
    rows, every grid padded to the longest (``EMRISparseResponse.tracks``)."""

    def __init__(self, response, items, holders, stop_taper=120.0):
        from lisatools.sources.emri.sparse_tracks import MIN_RESPONSE_POINTS

        self.response = response
        self.items = list(items)
        self.stop_taper = float(stop_taper)
        self.num_rows = len(self.items)
        t0 = response.t_start
        sig_lo = np.full(self.num_rows, np.inf)
        sig_hi = np.full(self.num_rows, -np.inf)
        tracked, grids = [], []
        for b, H in enumerate(holders):
            if response.ends_before_window(H):
                continue
            t_arr = np.asarray(H.t_arr, dtype=float)
            sig_lo[b], sig_hi[b] = t0 + t_arr[0], t0 + t_arr[-1] + response.DELAY_MARGIN
            g = response.sparse_grid(H)
            if np.size(g) >= MIN_RESPONSE_POINTS:
                tracked.append(b)
                grids.append(g)
        self._signal_span = (sig_lo, sig_hi)
        self._tracked = np.array(tracked, dtype=np.int64)
        self._out = response.tracks([self.items[b] for b in tracked], grids)
        temp = np.asarray(self._out._temp)
        self.component_row = self._tracked[temp]
        g_lo = np.array([t0 + np.min(g) for g in grids])
        g_hi = np.array([t0 + np.max(g) for g in grids])
        self._track_span = (g_lo[temp], g_hi[temp])
        self._temp = temp
        self.xp = response.xp

    def track_span(self):
        return self._track_span

    def signal_span(self):
        return self._signal_span

    def eval_tracks(self, t_anchor):
        xp = self.xp
        t = xp.asarray(t_anchor, dtype=float)
        nch = self.response.tdi_config.nchannels
        outs = [xp.zeros((self._temp.size, nch, int(t.size))) for _ in range(4)]
        lo, hi = self._track_span
        for b in np.unique(self._temp):
            subs = np.flatnonzero(self._temp == b)
            vals = self._out.eval_tracer(xp.clip(t, float(lo[subs[0]]), float(hi[subs[0]])), subs)
            for o, v in zip(outs, vals):
                o[xp.asarray(subs)] = v
        return tuple(outs)

    def td_channels(self, row, t):
        return self.response.td_channels(self.items[int(row)], t, sum_subs=True, stop_taper=self.stop_taper)


def _times(response):
    """Evaluation times: the segment midpoints, every response-grid point of every row and
    random times reaching past the grids on both sides (clipped to a row's span)."""
    rng = np.random.default_rng(17)
    grids = [response.t_start + response.sparse_grid(_holder(ROWS[r])) for r in TRACKED]
    return np.concatenate([SEG + 0.5 * T_SEG, *grids, rng.uniform(W_LO - DAY, W_LO + 4 * DAY, 300)])


def _template(source):
    from lisatools.stft_tracks import STFTTrackAccumulator, stft_templates_from_tracks

    nper = int(T_SEG / DT)
    acc = STFTTrackAccumulator(T_SEG, 0.0, nper // 2 + 1, ALPHA)
    return stft_templates_from_tracks(source, acc, SEG, DT, n_side=40, return_info=True)


class BatchIndependenceTest(unittest.TestCase):
    """Every row of a batch equals the same row alone: tracks, spans, component rows and STFT
    template, whatever the other rows and their order."""

    @classmethod
    def setUpClass(cls):
        from lisatools.sources.emri.sparse_tracks import EMRITrackSource

        cls.response = _response()
        cls.t = _times(cls.response)
        cls.alone = [EMRITrackSource(cls.response, [it], [_holder(it)]) for it in ROWS]
        cls.alone_tracks = [src.eval_tracks(cls.t) for src in cls.alone]
        cls.alone_template = [_template(src) for src in cls.alone]

    def test_fixture(self):
        from lisatools.sources.emri.sparse_tracks import MIN_RESPONSE_POINTS

        d = self.response
        n = [d.sparse_grid(_holder(it)).size for it in ROWS]
        knots = [it[0][0].size for it in ROWS]
        self.assertEqual(n[0], n[2])                              # one grid length ...
        self.assertNotEqual(knots[0], knots[2])                   # ... on different knots
        self.assertLess(n[3], n[0])                               # a shorter grid
        self.assertTrue(d.ends_before_window(_holder(ROWS[1])))
        self.assertFalse(d.ends_before_window(_holder(ROWS[4])))
        self.assertLess(n[4], MIN_RESPONSE_POINTS)

    def check_batch(self, order):
        from lisatools.sources.emri.sparse_tracks import EMRITrackSource

        batch = EMRITrackSource(self.response, [ROWS[r] for r in order], [_holder(ROWS[r]) for r in order])
        self.assertTrue(np.all(np.diff(batch.component_row) >= 0))   # the components in row order
        tracks = batch.eval_tracks(self.t)
        template, info = _template(batch)
        lo, hi = batch.track_span()
        s_lo, s_hi = batch.signal_span()
        for pos, r in enumerate(order):
            with self.subTest(order=order, row=r):
                alone = self.alone[r]
                comps = np.flatnonzero(batch.component_row == pos)
                np.testing.assert_array_equal(batch.component_row[comps], pos + alone.component_row)
                for got, want in zip((lo[comps], hi[comps]), alone.track_span()):
                    np.testing.assert_array_equal(got, want)
                for got, want in zip((s_lo[pos:pos + 1], s_hi[pos:pos + 1]), alone.signal_span()):
                    np.testing.assert_array_equal(got, want)
                for got, want in zip(tracks, self.alone_tracks[r]):
                    np.testing.assert_array_equal(np.asarray(got)[comps], want)
                np.testing.assert_array_equal(info["mode"][pos], self.alone_template[r][1]["mode"][0])
                np.testing.assert_array_equal(template[pos], self.alone_template[r][0][0])

    def test_rows_of_different_grid_lengths(self):
        for order in ((0, 3), (3, 0), (2, 3, 0)):
            self.check_batch(order)

    def test_rows_of_one_grid_length_on_different_knots(self):
        for order in ((0, 2), (2, 0)):
            self.check_batch(order)

    def test_every_row_in_any_order(self):
        for order in ((0, 1, 2, 3, 4), (4, 3, 2, 1, 0), (3, 1, 4, 0, 2)):
            self.check_batch(order)

    def test_a_row_alone_is_the_padded_source_alone(self):
        for r in TRACKED:
            with self.subTest(row=r):
                ref = _PaddedTrackSource(self.response, [ROWS[r]], [_holder(ROWS[r])])
                alone = self.alone[r]
                np.testing.assert_array_equal(alone.component_row, ref.component_row)
                for got, want in zip(alone.track_span() + alone.signal_span(),
                                     ref.track_span() + ref.signal_span()):
                    np.testing.assert_array_equal(got, want)
                for got, want in zip(self.alone_tracks[r], ref.eval_tracks(self.t)):
                    np.testing.assert_array_equal(got, want)

    def test_one_response_per_grid_length_on_the_rows_own_grids(self):
        d = self.response
        order = (3, 0, 2)
        items = [ROWS[r] for r in order]
        grids = [d.sparse_grid(_holder(it)) for it in items]
        groups = d.tracks_by_grid_length(items, grids)
        self.assertEqual([m.tolist() for m, _ in groups], [[0], [1, 2]])      # shortest first
        for members, out in groups:
            x = np.asarray(out.x)
            temp = np.asarray(out._temp)
            for j, i in enumerate(members):
                rows = x[temp == j]
                np.testing.assert_array_equal(rows, np.broadcast_to(d.t_start + grids[i], rows.shape))
        with self.assertRaises(ValueError):
            d.tracks_by_grid_length(items, grids[:2])

    def test_rows_without_tracks_keep_their_handling(self):
        """A row that ends before the window (zero) and one too short for the response (dense
        wherever its signal is) are filled as the padded batch filled them."""
        from lisatools.sources.emri.sparse_tracks import EMRITrackSource

        items, holders = list(ROWS), [_holder(it) for it in ROWS]
        batch = EMRITrackSource(self.response, items, holders)
        ref = _PaddedTrackSource(self.response, items, holders)
        np.testing.assert_array_equal(np.unique(batch.component_row), TRACKED)
        for got, want in zip(batch.signal_span(), ref.signal_span()):
            np.testing.assert_array_equal(got, want)
        template, info = _template(batch)
        ref_template, ref_info = _template(ref)
        np.testing.assert_array_equal(info["mode"][[1, 4]], ref_info["mode"][[1, 4]])
        np.testing.assert_array_equal(template[[1, 4]], ref_template[[1, 4]])
        self.assertTrue(np.all(info["mode"][1] == 0) and np.all(template[1] == 0))
        self.assertTrue(np.any(info["mode"][4] == 2))
        self.assertTrue(set(info["mode"][4].tolist()) <= {0, 2})


if __name__ == "__main__":
    unittest.main()

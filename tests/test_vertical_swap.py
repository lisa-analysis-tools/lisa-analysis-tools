"""Per-repeat VERTICAL band-temperature swaps in the in-model loop.

Fake-based (same style as ``test_inmodel_repeats``): the swap is pure
bookkeeping -- a relabel plus a closed-form acceptance ratio -- so fakes
exercise every branch of it in milliseconds, with no waveform, no buffer
and no GPU.

Why fakes rather than an end-to-end fixture: the CPU flow fixture
(``test_gbspecial_flow.build_fixture``) carries an all-zero data array, so
its templates contribute ~2e-4 to lnL and its swap pairs are almost all
EMPTY cells. An empty-vs-empty pair has ``paccept == 0``, which passes the
Metropolis test unconditionally and moves nothing -- so it inflates the
"accepted swaps" counter while exercising none of the bookkeeping. That was
measured, not assumed (2026-08-18). End-to-end coverage belongs on the GPU
probe, where cells are genuinely occupied.

Covered here:

* pair selection (same walker, same sub-band, adjacent temperatures);
* the closed-form ratio ``(b_cold - b_hot) * (L_hot - L_cold)``;
* the relabel: block ``t_i``/``beta``, sorter labels, per-cell ledgers;
* the hoisted-array staleness hazard -- after a swap the per-half
  ``beta_s`` must still equal ``band_temps[b_i, t_i]``;
* the block-boundary barrier (``special_index_check``);
* default OFF, and no template buffer ever touched.
"""

from __future__ import annotations

import os
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

from lisatools.globalfit.moves.gbspecialstretch import (
    GBSpecialStretchMove,
    _resolve_temper_vertical,
)
from lisatools.globalfit.moves.gbbands import (
    BandSorter,
    pack_special_index,
    unpack_special_index,
)

NTEMPS, NWALKERS, NBANDS = 4, 2, 3


class _FakeSorter:
    """Minimal BandSorter with the real special-index semantics."""

    # The deferred-relabel machinery is carried REAL (not faked), so the
    # repeat-block window that _run_in_model_repeats opens under
    # GB_CELL_LABEL_DEFERRED runs end-to-end here -- this suite is the
    # sweep-level integration coverage for it. See
    # tests/test_cell_label_deferred.py for the unit-level composition.
    xp = np
    _deferred_labels = None
    begin_cell_label_window = BandSorter.begin_cell_label_window
    flush_cell_labels = BandSorter.flush_cell_labels
    _defer_exchange = BandSorter._defer_exchange
    _assert_cell_labels_flushed = BandSorter._assert_cell_labels_flushed

    def __init__(self, temp_inds, walker_inds, band_inds, nwalkers):
        self.temp_inds = np.asarray(temp_inds).copy()
        self.walker_inds = np.asarray(walker_inds).copy()
        self.band_inds = np.asarray(band_inds).copy()
        self.nwalkers = nwalkers
        self.special_band_inds = self.get_special_band_index(
            self.temp_inds, self.walker_inds, self.band_inds
        )
        self.touched_template_buffer = False

    def get_special_band_index(self, t, w, b):
        return pack_special_index(t, w, b, self.nwalkers)

    @property
    def special_index_check(self):
        # mirrors the real property: the alarm must judge FLUSHED state
        self._assert_cell_labels_flushed("special_index_check")
        return np.all(
            self.special_band_inds
            == self.get_special_band_index(
                self.temp_inds, self.walker_inds, self.band_inds
            )
        )

    def exchange_cell_labels(self, sa, ta, wa, sb, tb, wb, bands=None):
        """Real semantics: both membership maps computed before mutation."""
        if self._deferred_labels is not None:
            self._defer_exchange(sa, ta, wa, sb, tb, wb)
            return
        keep_a = np.isin(self.special_band_inds, np.atleast_1d(sa))
        keep_b = np.isin(self.special_band_inds, np.atleast_1d(sb))
        self.special_band_inds[keep_a] = np.atleast_1d(sb)[0]
        self.temp_inds[keep_a] = tb
        self.special_band_inds[keep_b] = np.atleast_1d(sa)[0]
        self.temp_inds[keep_b] = ta

    def exchange_cell_labels_batch(self, sa, ta, wa, sb, tb, wb,
                                   bands=None):
        """Batch = pairwise loop over this fake's own exchange (the real
        primitive's equivalence is pinned by
        BatchExchangeEquivalenceTest against the REAL BandSorter)."""
        if self._deferred_labels is not None:
            self._defer_exchange(sa, ta, wa, sb, tb, wb)
            return
        sa, sb = np.atleast_1d(sa), np.atleast_1d(sb)
        ta, tb = np.atleast_1d(ta), np.atleast_1d(tb)
        wa, wb = np.atleast_1d(wa), np.atleast_1d(wb)
        for k in range(sa.size):
            self.exchange_cell_labels(
                sa[k:k + 1], int(ta[k]), wa[k:k + 1],
                sb[k:k + 1], int(tb[k]), wb[k:k + 1],
                bands=None if bands is None
                else np.atleast_1d(bands)[k:k + 1])

    # a vertical swap must never reach for the template twin: the in-model
    # buffer has none (use_template_arr is True only inside run_tempering)
    def swap_template_slots(self, *a, **k):  # pragma: no cover - must not run
        self.touched_template_buffer = True
        raise AssertionError(
            "vertical swap must not touch the template buffer"
        )


class _Move(GBSpecialStretchMove):
    def __init__(self):  # bypass the production ctor
        pass


def _make_move(seed=3):
    m = _Move()
    m._backend_name = "lisatools_cpu"
    m.use_gpu = False
    m.branch_name = "gb"
    m.name = "fake_vert"
    m.ntemps = NTEMPS
    m.nwalkers = NWALKERS
    m.num_bands = NBANDS
    m.temper_vertical = True
    m._temper_rng = np.random.default_rng(seed)
    return m


def _ladder():
    """(num_bands, ntemps) betas, strictly decreasing along the ladder."""
    return np.tile(
        (1.0 / 2.0 ** np.arange(NTEMPS))[None, :], (NBANDS, 1)
    )


def _rows(band=1, walker=0):
    """One picked row per temperature of a single (walker, band) column."""
    t = np.arange(NTEMPS)
    w = np.full(NTEMPS, walker)
    b = np.full(NTEMPS, band)
    return t, w, b


class VerticalKnobTest(unittest.TestCase):
    def test_default_off(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("GB_TEMPER_VERTICAL", None)
            self.assertFalse(_resolve_temper_vertical("gb", None))

    def test_env_on(self):
        with mock.patch.dict(os.environ, {"GB_TEMPER_VERTICAL": "1"}):
            self.assertTrue(_resolve_temper_vertical("gb", None))

    def test_kwarg_wins_over_env(self):
        with mock.patch.dict(os.environ, {"GB_TEMPER_VERTICAL": "1"}):
            self.assertFalse(_resolve_temper_vertical("gb", False))

    def test_branch_prefix_isolated(self):
        with mock.patch.dict(os.environ, {"GB_TEMPER_VERTICAL": "1"}):
            self.assertFalse(_resolve_temper_vertical("vgb", None))

    def test_bad_value_rejected(self):
        with mock.patch.dict(os.environ, {"GB_TEMPER_VERTICAL": "yes-please"}):
            with self.assertRaises(ValueError):
                _resolve_temper_vertical("gb", None)


class VerticalPairsTest(unittest.TestCase):
    def test_pairs_are_same_walker_same_band_adjacent_temps(self):
        mv = _make_move()
        t, w, b = _rows()
        hot, cold = mv._vertical_pairs(t, w, b)
        self.assertEqual(len(hot), NTEMPS - 1)
        for h, c in zip(hot, cold):
            self.assertEqual(t[h], t[c] + 1)
            self.assertEqual(w[h], w[c])
            self.assertEqual(b[h], b[c])

    def test_no_pair_across_different_walkers(self):
        """Different walkers means different data slabs -- never a pair."""
        mv = _make_move()
        t = np.array([0, 1])
        w = np.array([0, 1])          # <- differs
        b = np.array([1, 1])
        hot, cold = mv._vertical_pairs(t, w, b)
        self.assertEqual(len(hot), 0)

    def test_no_pair_across_different_bands(self):
        mv = _make_move()
        t = np.array([0, 1])
        w = np.array([0, 0])
        b = np.array([1, 2])          # <- differs
        hot, cold = mv._vertical_pairs(t, w, b)
        self.assertEqual(len(hot), 0)

    def test_non_adjacent_temps_are_not_paired(self):
        mv = _make_move()
        t = np.array([0, 2])
        w = np.array([0, 0])
        b = np.array([1, 1])
        hot, cold = mv._vertical_pairs(t, w, b)
        self.assertEqual(len(hot), 0)


class _SweepFixture:
    """A single (walker, band) column with one picked row per temperature."""

    def __init__(self, ll, seed=3, base=None):
        # ``ll`` = per-row add-delta ll_ref; ``base`` = per-row source-free
        # slab likelihood L_free = -<r|r>/2 (zeros by default, so L_with ==
        # ll_ref and the ratio tests read directly in ``ll``).
        self.mv = _make_move(seed)
        self.base = (
            np.zeros(NTEMPS) if base is None else np.asarray(base, dtype=float)
        )
        self.t, self.w, self.b = _rows()
        self.slots = np.arange(NTEMPS, dtype=int)
        self.band_temps = _ladder()
        self.beta = self.band_temps[self.b, self.t].copy()
        self.ll_ref = np.asarray(ll, dtype=float)
        self.sorter = _FakeSorter(self.t, self.w, self.b, NWALKERS)
        self.ll_change = np.zeros((NTEMPS, NWALKERS, NBANDS))
        self.prop = np.zeros((2, NTEMPS, NWALKERS, NBANDS), dtype=int)
        self.acc = np.zeros_like(self.prop)
        self.cell_ll = {
            "spec": self.sorter.special_band_inds.copy(),
            "ll0": self.ll_ref.copy(),
            "led0": np.zeros(NTEMPS),
            "rep0": np.zeros(NTEMPS, dtype=int),
        }

    def sweep(self, parity=0):
        return self.mv._vertical_swap_sweep(
            self.sorter, self.band_temps, self.t, self.w, self.b,
            self.slots, self.beta, self.ll_ref, self.ll_change,
            self.prop, self.acc, self.cell_ll, parity,
            cell_ll_base=self.base,
        )


class VerticalSweepTest(unittest.TestCase):
    def test_favourable_swap_is_always_accepted(self):
        """A hotter rung holding the BETTER model always swaps down.

        paccept = (b_cold - b_hot) * (L_hot - L_cold) > 0 when the hot rung
        has the higher likelihood and b_cold > b_hot, and any positive
        exponent beats log(u) for u in (0, 1).
        """
        # temps 0..3, betas 1, .5, .25, .125; give t=1 a much better ll
        fx = _SweepFixture(ll=[-100.0, -10.0, -100.0, -100.0])
        n = fx.sweep(parity=0)          # pairs with cold rung even: (1,0),(3,2)
        self.assertGreaterEqual(n, 1)
        # the good model moved DOWN to the cold rung
        self.assertEqual(fx.t[1], 0)
        self.assertEqual(fx.t[0], 1)
        self.assertAlmostEqual(fx.beta[1], fx.band_temps[fx.b[1], 0])
        self.assertAlmostEqual(fx.beta[0], fx.band_temps[fx.b[0], 1])

    def test_strongly_unfavourable_swap_is_rejected(self):
        """Cold rung already far better -> exponent very negative."""
        fx = _SweepFixture(ll=[-10.0, -1e6, -10.0, -1e6])
        n = fx.sweep(parity=0)
        self.assertEqual(n, 0)
        np.testing.assert_array_equal(fx.t, np.arange(NTEMPS))

    def test_no_likelihood_and_no_template_buffer_touched(self):
        fx = _SweepFixture(ll=[-100.0, -10.0, -100.0, -100.0])
        ll_before = fx.ll_ref.copy()
        fx.sweep(parity=0)
        # the ratio is closed form: lls are READ, never recomputed
        np.testing.assert_array_equal(fx.ll_ref, ll_before)
        self.assertFalse(fx.sorter.touched_template_buffer)

    def test_sorter_labels_stay_self_consistent(self):
        """The block-boundary barrier's invariant."""
        fx = _SweepFixture(ll=[-100.0, -10.0, -100.0, -100.0])
        fx.sweep(parity=0)
        self.assertTrue(bool(fx.sorter.special_index_check))
        t_unpacked, _, _ = unpack_special_index(
            fx.sorter.special_band_inds, NWALKERS
        )
        np.testing.assert_array_equal(t_unpacked, fx.sorter.temp_inds)

    def test_sorter_sources_actually_change_temperature(self):
        """The SORTER must move, not merely stay self-consistent.

        Self-consistency alone is satisfied trivially by doing nothing --
        that exact gap let a `run_tempering` mutation (deleting the
        ``exchange_cell_labels`` call) survive an earlier version of this
        suite. Assert the observable change itself.
        """
        fx = _SweepFixture(ll=[-100.0, -10.0, -100.0, -100.0])
        before = fx.sorter.temp_inds.copy()
        n = fx.sweep(parity=0)
        self.assertGreaterEqual(n, 1)
        after = fx.sorter.temp_inds
        self.assertTrue(
            bool((before != after).any()),
            "accepted vertical swaps did not relabel a single source in the "
            "sorter -- exchange_cell_labels never took effect",
        )
        # rows 0 and 1 are the accepted pair: their temps must have traded
        self.assertEqual(int(after[0]), int(before[1]))
        self.assertEqual(int(after[1]), int(before[0]))
        # and the count of sources per rung is conserved by a swap
        np.testing.assert_array_equal(
            np.bincount(before, minlength=NTEMPS),
            np.bincount(after, minlength=NTEMPS),
        )

    def test_per_cell_ledgers_follow_the_model(self):
        """ll_change_log / counters are keyed by cell and must trade too."""
        fx = _SweepFixture(ll=[-100.0, -10.0, -100.0, -100.0])
        w0, b0 = fx.w[0], fx.b[0]
        fx.ll_change[0, w0, b0] = 7.0     # cold cell's credit
        fx.ll_change[1, w0, b0] = 9.0     # hot cell's credit
        fx.prop[1][0, w0, b0] = 3
        fx.prop[1][1, w0, b0] = 5
        n = fx.sweep(parity=0)
        self.assertGreaterEqual(n, 1)
        self.assertEqual(fx.ll_change[0, w0, b0], 9.0)
        self.assertEqual(fx.ll_change[1, w0, b0], 7.0)
        self.assertEqual(fx.prop[1][0, w0, b0], 5)
        self.assertEqual(fx.prop[1][1, w0, b0], 3)

    def test_cell_ll_slot_state_follows_the_model(self):
        """`spec` staleness (hazard 3) -- slot->cell label must move."""
        fx = _SweepFixture(ll=[-100.0, -10.0, -100.0, -100.0])
        spec_before = fx.cell_ll["spec"].copy()
        ll0_before = fx.cell_ll["ll0"].copy()
        n = fx.sweep(parity=0)
        self.assertGreaterEqual(n, 1)
        self.assertEqual(fx.cell_ll["spec"][0], spec_before[1])
        self.assertEqual(fx.cell_ll["spec"][1], spec_before[0])
        self.assertEqual(fx.cell_ll["ll0"][0], ll0_before[1])
        self.assertEqual(fx.cell_ll["ll0"][1], ll0_before[0])

    def test_beta_matches_the_new_temperature(self):
        """Hazard 2: a stale beta would score later repeats wrongly."""
        fx = _SweepFixture(ll=[-100.0, -10.0, -100.0, -100.0])
        fx.sweep(parity=0)
        np.testing.assert_allclose(
            fx.beta, fx.band_temps[fx.b, fx.t],
            err_msg="beta must be re-derived from the post-swap temperature",
        )

    def test_parity_keeps_each_row_in_at_most_one_pair(self):
        """Adjacent pairs overlap; parity is what makes the sweep disjoint."""
        mv = _make_move()
        t, w, b = _rows()
        hot, cold = mv._vertical_pairs(t, w, b)
        for parity in (0, 1):
            sel = (t[cold] % 2) == parity
            rows = np.concatenate([hot[sel], cold[sel]])
            self.assertEqual(len(rows), len(set(rows.tolist())),
                             f"parity {parity} reused a row")

    def test_ladder_is_never_modified(self):
        """_adapt_band_temps stays exclusive to run_tempering."""
        fx = _SweepFixture(ll=[-100.0, -10.0, -100.0, -100.0])
        before = fx.band_temps.copy()
        fx.sweep(parity=0)
        np.testing.assert_array_equal(fx.band_temps, before)


class CellOrderTest(unittest.TestCase):
    """``BandScheduler`` cell ordering, and why vertical swaps need it.

    A vertical pair requires ``(t, w, b)`` and ``(t-1, w, b)`` to be
    resident in the buffer at the SAME time. Under the historical
    count-ordering that is coincidence; ``cell_order="band"`` makes a
    sub-band's whole column contiguous so partners land together.
    """

    NT, NW, NB, SLOTS = 8, 6, 40, 200

    def _cells(self, seed=2, lam=4.0):
        """Synthetic per-cell source counts -> a flat special-index array."""
        rng = np.random.default_rng(seed)
        cnt = rng.poisson(lam, size=(self.NT, self.NW, self.NB))
        t, w, b = np.meshgrid(
            np.arange(self.NT), np.arange(self.NW), np.arange(self.NB),
            indexing="ij",
        )
        spec = pack_special_index(t.ravel(), w.ravel(), b.ravel(), self.NW)
        return np.repeat(spec, cnt.ravel())

    def _resident(self, order):
        from lisatools.globalfit.moves.gbbands import BandScheduler

        sch = BandScheduler(self._cells(), self.SLOTS, xp=np,
                            cell_order=order, nwalkers=self.NW)
        return sch, set(sch.slot_specials.tolist())

    def _pair_fraction(self, resident):
        step = self.NW * 1000000          # one temperature rung
        n = sum(1 for s in resident if (s - step) in resident)
        return n / max(len(resident), 1)

    def test_default_is_count_and_unchanged(self):
        from lisatools.globalfit.moves.gbbands import BandScheduler

        cells = self._cells()
        a = BandScheduler(cells, self.SLOTS, xp=np)
        b = BandScheduler(cells, self.SLOTS, xp=np, cell_order="count")
        np.testing.assert_array_equal(a.cell_specials, b.cell_specials)
        np.testing.assert_array_equal(a.cell_counts, b.cell_counts)
        self.assertEqual(a.cell_order, "count")

    def test_count_order_is_ascending(self):
        sch, _ = self._resident("count")
        self.assertTrue(np.all(np.diff(sch.cell_counts) >= 0))

    def test_band_order_groups_each_band_contiguously(self):
        sch, _ = self._resident("band")
        bands = sch.cell_specials % 1000000
        # a band's entries must form ONE contiguous run
        self.assertTrue(np.all(np.diff(bands) >= 0), "bands not sorted")
        self.assertEqual(len(np.unique(bands)), self.NB)

    def test_band_order_puts_temperature_partners_adjacent(self):
        """Temperature LAST is what survives a buffer smaller than a column.

        A vertical pair is (t, w, b) / (t-1, w, b). Ordering by
        (band, walker, temp) makes those neighbours in the slot sequence, so
        they stay co-resident even when slots < ntemps*nwalkers.
        """
        sch, _ = self._resident("band")
        spec = sch.cell_specials
        tw = spec // 1000000
        walker, temp = tw % self.NW, tw // self.NW
        band = spec % 1000000
        # Within a (band, walker) group temperatures must run in ascending
        # order with no other group interleaved. They need not be
        # CONSECUTIVE: an empty cell has no sources, so it never enters the
        # scheduler and its rung is simply absent.
        step = np.diff(temp)
        same_group = (np.diff(band) == 0) & (np.diff(walker) == 0)
        self.assertTrue(
            np.all(step[same_group] > 0),
            "temperatures within a (band, walker) group must ascend",
        )
        # and every present partner pair IS adjacent in the slot sequence
        adjacent_pairs = int(np.sum(same_group & (step == 1)))
        self.assertGreater(
            adjacent_pairs, 0,
            "no vertical partner pair ended up adjacent -- the ordering is "
            "not delivering the property it exists for",
        )

    def test_band_order_needs_nwalkers(self):
        from lisatools.globalfit.moves.gbbands import BandScheduler

        with self.assertRaises(ValueError):
            BandScheduler(self._cells(), self.SLOTS, xp=np, cell_order="band")

    def test_band_order_preserves_the_cell_set(self):
        """Ordering only -- no cell may be added, dropped or duplicated."""
        sa, _ = self._resident("count")
        sb, _ = self._resident("band")
        np.testing.assert_array_equal(
            np.sort(sa.cell_specials), np.sort(sb.cell_specials))
        self.assertEqual(sa.n_cells, sb.n_cells)
        # counts must travel with their own cell
        ma = dict(zip(sa.cell_specials.tolist(), sa.cell_counts.tolist()))
        mb = dict(zip(sb.cell_specials.tolist(), sb.cell_counts.tolist()))
        self.assertEqual(ma, mb)

    def test_band_order_raises_vertical_partner_availability(self):
        """The measurement that motivates the knob."""
        _, res_count = self._resident("count")
        _, res_band = self._resident("band")
        f_count = self._pair_fraction(res_count)
        f_band = self._pair_fraction(res_band)
        self.assertGreater(
            f_band, 3.0 * f_count,
            f"band ordering must materially raise vertical partner "
            f"availability (count={f_count:.3f}, band={f_band:.3f})",
        )

    def test_bad_order_rejected(self):
        from lisatools.globalfit.moves.gbbands import BandScheduler

        with self.assertRaises(ValueError):
            BandScheduler(self._cells(), self.SLOTS, xp=np,
                          cell_order="sideways", nwalkers=self.NW)


class VerticalWiringTest(unittest.TestCase):
    """The sweep as wired INTO ``_run_in_model_repeats``.

    The unit tests above call ``_vertical_swap_sweep`` directly; this
    exercises the wiring around it -- the per-repeat call, the ``_half_pre``
    rebuild after an accepted swap, and the block-boundary barrier.
    """

    @staticmethod
    def _harness():
        """The in-model fakes, importable as ``tests.x`` or bare ``x``."""
        try:
            from tests import test_inmodel_repeats as h
        except ImportError:  # discovered from inside tests/
            import test_inmodel_repeats as h
        return h

    def _deferrable_harness(self):
        """Declare the harness's fake proposal label-safe.

        ``test_inmodel_repeats._HarnessMove`` overrides
        ``in_model_proposal``, and ``_inmodel_labels_deferrable`` treats an
        unknown override as label-reading (the conservative default). The
        fake proposal touches no sorter labels, so say so explicitly --
        otherwise the deferred window can never open under this harness and
        the tests below would pass vacuously.
        """
        h = self._harness()
        return mock.patch.object(
            h._HarnessMove, "inmodel_proposal_reads_labels", False,
            create=True)

    def _problem(self, n_rep, vertical, seed=11):
        h = self._harness()
        _FakeBuffer, _make_move = h._FakeBuffer, h._make_move

        n_src = NTEMPS        # one source per rung, so that the sorter's arrays have one length
        # ONE (walker, band) column, one picked row per temperature: the
        # only shape in which vertical partners exist at all.
        t = np.arange(NTEMPS)
        w = np.zeros(NTEMPS, dtype=int)
        b = np.ones(NTEMPS, dtype=int)
        ids = np.arange(NTEMPS)
        rng = np.random.RandomState(seed)
        coords = np.zeros((n_src, 4))
        coords[:, 0] = rng.uniform(-0.5, 0.5, n_src)
        coords[:, 1] = rng.uniform(2.95, 3.05, n_src)
        coords[:, 2] = rng.uniform(-1, 1, n_src)
        coords[:, 3] = rng.uniform(-1, 1, n_src)

        picked = {
            "ids": ids, "specials": pack_special_index(t, w, b, NWALKERS),
            "slot_index": np.arange(NTEMPS, dtype=np.int32),
            "temp_inds": t.copy(), "walker_inds": w.copy(),
            "band_inds": b.copy(), "N_vals": np.full(NTEMPS, 64),
        }
        sorter = _FakeSorter(t, w, b, NWALKERS)
        sorter.inds = np.ones(n_src, dtype=bool)
        sorter.coords = coords.copy()
        sorter.leaf_inds = np.arange(n_src)

        mv = _make_move(n_rep)
        mv.ntemps, mv.nwalkers, mv.num_bands = NTEMPS, NWALKERS, NBANDS
        mv.temper_vertical = vertical
        mv._temper_rng = np.random.default_rng(5)
        mv.sequential_parity_repeats = False

        band_temps = _ladder()
        ll_change = np.zeros((NTEMPS, NWALKERS, NBANDS))
        prop = np.zeros((2, NTEMPS, NWALKERS, NBANDS), dtype=int)
        acc = np.zeros_like(prop)
        cell_ll = {
            "spec": sorter.special_band_inds.copy(),
            "ll0": np.zeros(NTEMPS), "led0": np.zeros(NTEMPS),
            "rep0": np.zeros(NTEMPS, dtype=int),
        }
        np.random.seed(seed)
        mv._run_in_model_repeats(
            None, sorter, _FakeBuffer(NTEMPS), band_temps, picked,
            ll_change, prop, acc, num_repeats=n_rep, cell_ll_state=cell_ll,
        )
        return mv, sorter, band_temps, picked

    def test_off_by_default_leaves_temperatures_alone(self):
        _, sorter, _, picked = self._problem(6, vertical=False)
        np.testing.assert_array_equal(
            sorter.temp_inds, picked["temp_inds"],
            err_msg="vertical swaps must be OFF unless asked for",
        )

    def test_on_swaps_and_leaves_state_consistent(self):
        mv, sorter, band_temps, picked = self._problem(6, vertical=True)
        # the barrier inside _run_in_model_repeats would have raised on an
        # inconsistent relabel; assert the invariant here too
        self.assertTrue(bool(sorter.special_index_check))
        # rungs are a permutation of the originals (a swap conserves them)
        np.testing.assert_array_equal(
            np.sort(sorter.temp_inds), np.sort(picked["temp_inds"]),
        )
        self.assertFalse(sorter.touched_template_buffer)

    def test_ladder_untouched_by_the_in_model_loop(self):
        _, _, band_temps, _ = self._problem(6, vertical=True)
        np.testing.assert_array_equal(band_temps, _ladder())

    # ---- deferred cell relabels (GB_CELL_LABEL_DEFERRED) ----

    def test_deferred_relabel_matches_immediate_over_the_block(self):
        """Knob ON == knob OFF for a whole repeat block.

        The block runs one sweep per repeat step; with the knob ON they
        compose into a single window flushed at the block boundary. Six
        repeats of chained relabels is exactly the case a wrong
        composition would get wrong.
        """
        with mock.patch.dict(os.environ, {"GB_CELL_LABEL_DEFERRED": "0"}):
            _, s_off, _, picked = self._problem(6, vertical=True)
        with mock.patch.dict(os.environ, {"GB_CELL_LABEL_DEFERRED": "1"}), \
                self._deferrable_harness():
            _, s_on, _, _ = self._problem(6, vertical=True)

        np.testing.assert_array_equal(s_on.temp_inds, s_off.temp_inds)
        np.testing.assert_array_equal(s_on.walker_inds, s_off.walker_inds)
        np.testing.assert_array_equal(
            s_on.special_band_inds, s_off.special_band_inds)
        # the comparison is only worth anything if the block moved rows
        self.assertFalse(
            np.array_equal(s_off.temp_inds, picked["temp_inds"]),
            "no swap was accepted -- the equivalence proves nothing",
        )
        # window closed behind it
        self.assertIsNone(s_on._deferred_labels)

    def test_one_window_per_block_not_per_repeat_step(self):
        """The saving, pinned: ONE full-table relabel for the block.

        Six repeat steps means six vertical sweeps; before this rework each
        accepted sweep paid its own full-table isin + syncing boolean
        getitem + 3 scatters.
        """
        opened, flushed = [], []
        real_open = _FakeSorter.begin_cell_label_window
        real_flush = _FakeSorter.flush_cell_labels

        def spy_open(self, cells):
            out = real_open(self, cells)
            opened.append(int(np.asarray(cells).size))
            return out

        def spy_flush(self, close=False):
            out = real_flush(self, close=close)
            if out:
                flushed.append(bool(close))
            return out

        with mock.patch.dict(os.environ, {"GB_CELL_LABEL_DEFERRED": "1"}), \
                self._deferrable_harness(), \
                mock.patch.object(
                    _FakeSorter, "begin_cell_label_window", spy_open), \
                mock.patch.object(
                    _FakeSorter, "flush_cell_labels", spy_flush):
            self._problem(6, vertical=True)

        self.assertEqual(len(opened), 1, "one window per repeat BLOCK")
        self.assertEqual(
            flushed, [True], "exactly one closing flush at the block boundary")

    def test_no_window_when_vertical_swaps_are_off(self):
        """Nothing to defer without sweeps -- do not open a window."""
        opened = []
        real_open = _FakeSorter.begin_cell_label_window

        def spy_open(self, cells):
            opened.append(1)
            return real_open(self, cells)

        with mock.patch.dict(os.environ, {"GB_CELL_LABEL_DEFERRED": "1"}), \
                self._deferrable_harness(), \
                mock.patch.object(
                    _FakeSorter, "begin_cell_label_window", spy_open):
            self._problem(6, vertical=False)
        self.assertEqual(opened, [])

    def test_label_reading_proposal_override_opts_out(self):
        """VGB reads sorter labels INSIDE the loop, so it must not defer.

        ``VGBSpecialStretchMove.in_model_proposal`` looks up
        ``band_sorter.temp_inds[source_ids]`` per repeat step; a window
        spanning the block would hand it pre-swap labels. Any override is
        treated as label-live.
        """
        from lisatools.globalfit.moves.gbspecialstretch import (
            GBSpecialBase,
            VGBSpecialStretchMove,
        )

        # the base move defers
        self.assertTrue(_make_move()._inmodel_labels_deferrable)

        # an UNKNOWN override does not (pessimistic inference)
        class _Override(GBSpecialBase):
            def in_model_proposal(self, *a, **k):  # pragma: no cover
                raise NotImplementedError

        self.assertFalse(
            _Override.__new__(_Override)._inmodel_labels_deferrable)

        # VGB says so explicitly, at the class that carries the hazard
        self.assertIs(
            VGBSpecialStretchMove.inmodel_proposal_reads_labels, True)
        self.assertFalse(
            VGBSpecialStretchMove.__new__(
                VGBSpecialStretchMove)._inmodel_labels_deferrable)

        # ... and an override that KNOWS it is label-safe can opt back in
        class _SafeOverride(GBSpecialBase):
            inmodel_proposal_reads_labels = False

            def in_model_proposal(self, *a, **k):  # pragma: no cover
                raise NotImplementedError

        self.assertTrue(
            _SafeOverride.__new__(_SafeOverride)._inmodel_labels_deferrable)


class EveryPairIsTriedTest(unittest.TestCase):
    """A block as short as those of parameter estimation tries every neighbouring pair of rungs.

    With swaps tied to the refit, a block of 25 repeats sweeps only when it opens. That sweep
    used to take the pairs (0,1), (2,3), ... alone.
    """

    def _block(self, n_rep, all_rungs):
        wiring = VerticalWiringTest()
        h = wiring._harness()
        make_move, seen = h._make_move, []

        def move_with_refits(*args, **kwargs):
            mv = make_move(*args, **kwargs)
            mv.sighet_refresh_every = 25
            mv.sighet_refresh_dphase, mv.sighet_refresh_min_beta = np.inf, 0.0
            mv.sighet_trust_dlna = 0.0
            mv._sighet_drift_metrics = lambda curr, ref, leaf: (np.zeros(len(curr)),) * 2
            for name in ("_vertical_swap_sweep", "_vertical_swap_sweep_all_rungs"):
                sweep = getattr(mv, name)

                def record(*a, _sweep=sweep, **k):
                    seen.append(int(a[12]))     # the parity of the colder rung
                    return _sweep(*a, **k)

                setattr(mv, name, record)
            return mv

        env = {"GB_TEMPER_VERTICAL_AT_REFIT": "1", "GB_TEMPER_ALL_RUNGS": str(int(all_rungs))}
        with mock.patch.dict("os.environ", env), \
                mock.patch.object(h, "_make_move", move_with_refits), \
                mock.patch.object(h._FakeBuffer, "setup_in_model_likelihood", lambda *a, **k: True):
            _, sorter, _, picked = wiring._problem(n_rep, vertical=True)
        self.assertTrue(bool(sorter.special_index_check))
        np.testing.assert_array_equal(np.sort(sorter.temp_inds), np.sort(picked["temp_inds"]))
        return seen

    def test_a_block_of_25_repeats(self):
        for all_rungs in (False, True):
            with self.subTest(all_rungs=all_rungs):
                self.assertEqual(self._block(25, all_rungs), [0, 1])

    def test_a_longer_block_goes_on_at_its_refits(self):
        self.assertEqual(self._block(60, False), [0, 1, 0, 1])


class _RealMethodSorter:
    """Duck-typed state carrying ONLY what the real BandSorter label
    methods touch, so the real (unbound) exchange methods can run against
    it on CPU: xp, special_band_inds, temp_inds, walker_inds, band_inds."""

    xp = np
    # the exchange primitives check for an open deferred window first
    # (GB_CELL_LABEL_DEFERRED); None keeps this fixture on the immediate
    # path, which is what this suite pins
    _deferred_labels = None

    def __init__(self, t, w, b, nwalkers):
        self.temp_inds = np.asarray(t).copy()
        self.walker_inds = np.asarray(w).copy()
        self.band_inds = np.asarray(b).copy()
        self.nwalkers = nwalkers
        self.special_band_inds = pack_special_index(
            self.temp_inds, self.walker_inds, self.band_inds, nwalkers)


class BatchExchangeEquivalenceTest(unittest.TestCase):
    """exchange_cell_labels_batch == K sequential pairwise calls.

    The orchestration audit (2026-08-27): the vertical sweep called
    exchange_cell_labels once PER ACCEPTED SWAP -- 2 full-table isin + 2
    int() syncs + 2 assert syncs each, ~51 ms/step of the 70 ms repeat
    cost. The batch primitive does ONE membership pass for all K disjoint
    pairs. Equivalence requires the 2K cells to be pairwise disjoint,
    which the sweep's parity selection guarantees.
    """

    def _states(self):
        # 3 pairs across distinct (temp, walker) cells of band 1, walkers
        # 0/1, temps 0..3; several sources per cell + bystander rows.
        t = np.array([0, 0, 1, 1, 2, 2, 3, 3, 0, 1, 2])
        w = np.array([0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1])
        b = np.array([1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2])
        return (_RealMethodSorter(t, w, b, NWALKERS),
                _RealMethodSorter(t, w, b, NWALKERS))

    def test_batch_matches_sequential(self):
        from lisatools.globalfit.moves.gbbands import BandSorter

        s_seq, s_bat = self._states()
        # pairs: (t=0,w=0,b=1)<->(t=1,w=0,b=1), (t=2,w=0,b=1)<->(t=3,w=0,b=1),
        #        (t=0,w=1,b=2)<->(t=2,w=1,b=2)  -- disjoint cells
        t_h = np.array([1, 3, 2])
        t_c = np.array([0, 2, 0])
        w_p = np.array([0, 0, 1])
        b_p = np.array([1, 1, 2])
        sp_h = pack_special_index(t_h, w_p, b_p, NWALKERS)
        sp_c = pack_special_index(t_c, w_p, b_p, NWALKERS)

        for k in range(3):
            BandSorter.exchange_cell_labels(
                s_seq, sp_h[k:k + 1], int(t_h[k]), w_p[k:k + 1],
                sp_c[k:k + 1], int(t_c[k]), w_p[k:k + 1],
                bands=b_p[k:k + 1])
        BandSorter.exchange_cell_labels_batch(
            s_bat, sp_h, t_h, w_p, sp_c, t_c, w_p, bands=b_p)

        np.testing.assert_array_equal(
            s_seq.special_band_inds, s_bat.special_band_inds)
        np.testing.assert_array_equal(s_seq.temp_inds, s_bat.temp_inds)
        np.testing.assert_array_equal(s_seq.walker_inds, s_bat.walker_inds)
        np.testing.assert_array_equal(s_seq.band_inds, s_bat.band_inds)
        # sanity: something actually moved, and bystanders did not
        self.assertFalse(np.array_equal(
            s_bat.temp_inds, self._states()[0].temp_inds))
        self.assertEqual(int(s_bat.temp_inds[9]), 1)  # untouched bystander

    def test_batch_empty_is_noop(self):
        from lisatools.globalfit.moves.gbbands import BandSorter

        s, ref = self._states()
        e = np.array([], dtype=np.int64)
        BandSorter.exchange_cell_labels_batch(
            s, e, e, e, e, e, e, bands=None)
        np.testing.assert_array_equal(s.temp_inds, ref.temp_inds)
        np.testing.assert_array_equal(
            s.special_band_inds, ref.special_band_inds)


class VerticalCensusDeSyncTest(unittest.TestCase):
    """Rung counters accumulate DEVICE-side per sweep and flush ONCE at the
    block-end log (orchestration audit 2026-08-27 candidate 6): the two
    per-sweep host bincount pulls were 2 forced syncs x one sweep per
    repeat step, spent purely on a log line."""

    def _swept_census(self):
        fx = _SweepFixture(ll=[-100.0, -10.0, -100.0, -100.0])
        cn = fx.mv._vertical_census_new(NTEMPS)
        n_acc = fx.mv._vertical_swap_sweep(
            fx.sorter, fx.band_temps, fx.t, fx.w, fx.b,
            fx.slots, fx.beta, fx.ll_ref, fx.ll_change,
            fx.prop, fx.acc, fx.cell_ll, 0, census=cn,
            cell_ll_base=fx.base,
        )
        return fx, cn, n_acc

    def test_host_rung_arrays_untouched_per_sweep(self):
        _, cn, _ = self._swept_census()
        self.assertGreater(cn["proposed"], 0)
        self.assertEqual(int(cn["prop_by_rung"].sum()), 0)
        self.assertIsNotNone(cn.get("prop_by_rung_dev"))
        self.assertGreater(int(np.asarray(cn["prop_by_rung_dev"]).sum()), 0)

    def test_flush_merges_exactly_once_and_matches_totals(self):
        fx, cn, n_acc = self._swept_census()
        fx.mv._vertical_census_flush(cn)
        self.assertEqual(int(cn["prop_by_rung"].sum()), cn["proposed"])
        self.assertEqual(int(cn["acc_by_rung"].sum()), cn["accepted"])
        self.assertEqual(cn["accepted"], n_acc)
        self.assertIsNone(cn.get("prop_by_rung_dev"))
        self.assertIsNone(cn.get("acc_by_rung_dev"))
        # idempotent: flushing again changes nothing
        before = cn["prop_by_rung"].copy()
        fx.mv._vertical_census_flush(cn)
        np.testing.assert_array_equal(cn["prop_by_rung"], before)


class VerticalLWithTest(unittest.TestCase):
    """The ratio compares WHOLE-cell likelihoods, L_with = L_free + ll_ref.

    ``ll_ref`` is the picked source's add-delta ``<r|h> - <h|h>/2`` against
    the cell's SOURCE-FREE residual ``r``; ``L_free = -<r|r>/2`` is the
    slab term the block measures once after the removal. Inside a cell
    L_free cancels; between two cells it does not (2026-09-10 correction).
    """

    def test_missing_base_is_refused(self):
        fx = _SweepFixture(ll=[-100.0, -10.0, -100.0, -100.0])
        fx.base = None
        with self.assertRaises(ValueError):
            fx.sweep(parity=0)

    def test_equal_deltas_do_not_mean_equal_cells(self):
        """Cold cell {A, B} (picked A) vs hot cell {A'} (picked A').

        Both cells see the SAME add-delta for A (A improves each cell by
        SNR_A^2/2 = 800), so the 2026-08-18 statistic was 0 and the swap
        was accepted at every draw. The source-free residual of the hot
        cell still contains B (L_free = -SNR_B^2/2 = -450); the cold
        cell's is clean (L_free = 0). L_with: cold 800, hot 350 -> the
        cold model is better by 450 and the swap must be rejected.
        """
        ll = [800.0, 800.0, -10.0, -1e6]         # rows: t0 (cold), t1 (hot), ...
        base = [0.0, -450.0, 0.0, 0.0]
        fx = _SweepFixture(ll=ll, base=base)
        n = fx.sweep(parity=0)                  # pair (t1, t0)
        self.assertEqual(n, 0)
        np.testing.assert_array_equal(fx.t, np.arange(NTEMPS))

    def test_equal_deltas_swap_when_the_hot_residual_is_cleaner(self):
        """Mirror image: the hot cell holds the extra (good) companion."""
        ll = [800.0, 800.0, -10.0, -1e6]
        base = [-450.0, 0.0, 0.0, 0.0]          # cold residual still has B
        fx = _SweepFixture(ll=ll, base=base)
        n = fx.sweep(parity=0)
        self.assertEqual(n, 1)
        self.assertEqual(fx.t[1], 0)
        self.assertEqual(fx.t[0], 1)

    def test_base_and_ll_ref_stay_with_their_rows(self):
        """Rows keep their slots, so neither per-row array is swapped."""
        ll = [800.0, 800.0, -10.0, -1e6]
        base = [-450.0, 0.0, 0.0, 0.0]
        fx = _SweepFixture(ll=ll, base=base)
        ll_before, base_before = fx.ll_ref.copy(), fx.base.copy()
        self.assertEqual(fx.sweep(parity=0), 1)
        np.testing.assert_array_equal(fx.ll_ref, ll_before)
        np.testing.assert_array_equal(fx.base, base_before)

    def test_sole_occupants_reduce_to_the_delta_form(self):
        """Two sole-occupant cells share the bare data slab: equal bases, so
        the decision is the 2026-08-18 one (exact there)."""
        ll = [-100.0, -10.0, -100.0, -100.0]
        fx_a = _SweepFixture(ll=ll, base=[-5.0, -5.0, -5.0, -5.0], seed=3)
        fx_b = _SweepFixture(ll=ll, base=None, seed=3)
        self.assertEqual(fx_a.sweep(parity=0), fx_b.sweep(parity=0))
        np.testing.assert_array_equal(fx_a.t, fx_b.t)


class ColumnStagingTest(unittest.TestCase):
    """Every rung of a (walker, band) column is staged together
    (user requirement 2026-09-10)."""

    @staticmethod
    def _pool(t, w, b):
        t, w, b = (np.asarray(x, dtype=int) for x in (t, w, b))
        n = t.size
        return {
            "ids": np.arange(n), "temp_inds": t, "walker_inds": w,
            "band_inds": b, "slot_index": np.arange(n, dtype=np.int32),
            "specials": pack_special_index(t, w, b, NWALKERS),
        }

    def test_order_is_band_walker_temp(self):
        from lisatools.globalfit.moves.gbspecialstretch import (
            _order_pool_by_column,
        )
        # pick order: scrambled rungs of two columns
        pool = self._pool(t=[2, 0, 1, 3, 1, 0], w=[1, 0, 1, 0, 0, 1],
                          b=[2, 2, 2, 2, 2, 2])
        out = _order_pool_by_column(pool, np, NBANDS)
        key = out["walker_inds"] * NBANDS + out["band_inds"]
        # columns contiguous, temperature ascending inside each
        self.assertEqual(key.tolist(), [2, 2, 2, 5, 5, 5])
        self.assertEqual(out["temp_inds"].tolist(), [0, 1, 3, 0, 1, 2])
        # identity when already ordered (same object)
        self.assertIs(_order_pool_by_column(out, np, NBANDS), out)
        # every parallel array permuted together
        np.testing.assert_array_equal(
            out["specials"],
            pack_special_index(out["temp_inds"], out["walker_inds"],
                               out["band_inds"], NWALKERS))

    def test_chunks_never_split_a_column(self):
        from lisatools.globalfit.moves.gbspecialstretch import (
            _column_chunks, _order_pool_by_column,
        )
        # three columns of 4, 3, 4 rows; width 6 -> [4], [3], [4]
        t = [0, 1, 2, 3, 0, 1, 2, 0, 1, 2, 3]
        w = [0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0]
        b = [0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1]
        pool = _order_pool_by_column(self._pool(t, w, b), np, NBANDS)
        chunks = list(_column_chunks(pool, 6, NBANDS))
        sizes = [int(c["ids"].size) for c in chunks]
        self.assertEqual(sizes, [4, 3, 4])
        for c in chunks:
            key = c["walker_inds"] * NBANDS + c["band_inds"]
            self.assertEqual(len(np.unique(key)), 1)
        # rows are conserved and in order
        np.testing.assert_array_equal(
            np.concatenate([c["ids"] for c in chunks]), pool["ids"])
        # width >= pool -> the same object back
        self.assertIs(next(_column_chunks(pool, 11, NBANDS)), pool)

    def test_newborn_class_is_lifted_to_the_column(self):
        from lisatools.globalfit.moves.gbspecialstretch import (
            _column_atomic_newborn,
        )
        pool = self._pool(t=[0, 1, 2, 0, 1], w=[0, 0, 0, 1, 1],
                          b=[1, 1, 1, 1, 1])
        pool["newborn"] = np.array([False, True, False, False, False])
        out = _column_atomic_newborn(pool, np, NBANDS)
        self.assertEqual(out["newborn"].tolist(),
                         [True, True, True, False, False])

    def test_capacity_is_a_multiple_of_ntemps_with_swaps_on(self):
        mv = _make_move()
        mv.num_band_preload = 1000
        mv.gb = SimpleNamespace(gpus=None)      # CPU backend: gpus unused
        mv.temper_vertical = True          # NTEMPS = 4 -> 1000
        self.assertEqual(mv.num_band_preload_total, 1000)
        mv.ntemps = 3                      # -> 999
        self.assertEqual(mv.num_band_preload_total, 999)
        mv.num_band_preload = 2            # never below one column
        self.assertEqual(mv.num_band_preload_total, 3)
        mv.temper_vertical = False         # untouched with swaps off
        self.assertEqual(mv.num_band_preload_total, 2)

    def test_band_order_is_the_default_with_swaps_on(self):
        from lisatools.globalfit.moves.gbspecialstretch import (
            _resolve_temper_cell_order,
        )
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("GB_TEMPER_CELL_ORDER", None)
            self.assertEqual(
                _resolve_temper_cell_order("gb", None, default="band"), "band")
            self.assertEqual(
                _resolve_temper_cell_order("gb", None, default="count"),
                "count")
        with mock.patch.dict(os.environ, {"GB_TEMPER_CELL_ORDER": "count"}):
            self.assertEqual(
                _resolve_temper_cell_order("gb", None, default="band"),
                "count")


class SchedulerRelabelTest(unittest.TestCase):
    """``BandScheduler.relabel_slots``: counters and slot->cell follow the
    model through a vertical relabel."""

    def _sched(self):
        from lisatools.globalfit.moves.gbbands import BandScheduler
        # one column, 3 rungs; cell t0 has 3 sources, t1 has 1, t2 has 2
        t = np.array([0, 0, 0, 1, 2, 2])
        w = np.zeros(6, dtype=int)
        b = np.ones(6, dtype=int)
        spec = pack_special_index(t, w, b, NWALKERS)
        return BandScheduler(spec, 3, xp=np, cell_order="band",
                             nwalkers=NWALKERS), spec

    def test_counters_and_slots_follow_the_model(self):
        sch, spec = self._sched()
        s0 = pack_special_index(0, 0, 1, NWALKERS)
        s1 = pack_special_index(1, 0, 1, NWALKERS)
        sch.record_picks(np.array([s0, s1]))     # one pick each
        slot0 = int(np.flatnonzero(sch.slot_specials == s0)[0])
        slot1 = int(np.flatnonzero(sch.slot_specials == s1)[0])
        # swap t0 <-> t1: slot0's model is now labelled s1, slot1's s0
        sch.relabel_slots(np.array([slot0, slot1]), np.array([s1, s0]))
        self.assertEqual(int(sch.slot_specials[slot0]), s1)
        self.assertEqual(int(sch.slot_specials[slot1]), s0)
        # the 3-source model (now labelled s1) keeps its budget 3 / run 1
        p1 = int(sch._cells_of(np.array([s1]))[0])
        p0 = int(sch._cells_of(np.array([s0]))[0])
        self.assertEqual(int(sch.cell_counts[p1]), 3)
        self.assertEqual(int(sch.cell_run[p1]), 1)
        self.assertEqual(int(sch.cell_counts[p0]), 1)
        self.assertEqual(int(sch.cell_run[p0]), 1)
        # advance retires exactly the finished (1-source) model's slot
        fin = sch.slot_active & (
            sch.cell_run[sch.slot_cell] >= sch.cell_counts[sch.slot_cell])
        self.assertEqual(np.flatnonzero(fin).tolist(), [slot1])

    def test_unchanged_labels_are_a_noop(self):
        sch, spec = self._sched()
        before = (sch.slot_cell.copy(), sch.cell_run.copy(),
                  sch.cell_counts.copy())
        sch.relabel_slots(np.arange(3), sch.slot_specials.copy())
        np.testing.assert_array_equal(sch.slot_cell, before[0])
        np.testing.assert_array_equal(sch.cell_run, before[1])
        np.testing.assert_array_equal(sch.cell_counts, before[2])


if __name__ == "__main__":
    unittest.main()


class ColumnAtomicStagingTest(unittest.TestCase):
    """``advance()`` must stage and retire a (walker, band) COLUMN whole.

    User ruling 2026-09-25: "advance() retires per cell: this has to change
    it must work on a band,walker as a unit. This is a must."

    WHY IT IS NOT COSMETIC. A vertical swap pairs adjacent rungs of one
    column and needs both cells RESIDENT SIMULTANEOUSLY. ``cell_order=
    "band"`` exists to put a column's cells in adjacent slots, but
    per-cell retirement then lets a column half-retire -- some rungs swap
    out while the rest stay -- which destroys the very adjacency the
    ordering was introduced to create.
    """

    NT, NW, NB = 4, 2, 5

    def _sched(self, n_subbands, order="band"):
        from lisatools.globalfit.moves.gbbands import (
            BandScheduler, _SPECIAL_INDEX_BASE as B)
        sp = []
        for b in range(self.NB):
            for w in range(self.NW):
                for t in range(self.NT):
                    # UNEVEN source counts per cell: the failure mode is a
                    # short cell finishing first and retiring alone.
                    sp += [(t * self.NW + w) * B + b] * (1 + (b + w) % 3)
        return BandScheduler(np.asarray(sp), n_subbands=n_subbands, xp=np,
                             cell_order=order, nwalkers=self.NW), B

    def _resident_columns(self, sc, B):
        a = sc.slot_specials[sc.slot_active]
        cols = (a // B % self.NW) * B + (a % B)
        uni, cnt = np.unique(cols, return_counts=True)
        return dict(zip(uni.tolist(), cnt.tolist()))

    def test_every_resident_column_stays_whole(self):
        sc, B = self._sched(12)
        self.assertTrue(sc.column_atomic)
        self.assertEqual(sc.n_slots, 12, "slots must be whole columns")
        for rnd in range(60):
            if not sc.any_active():
                break
            sc.record_picks(sc.active_slot_specials)
            sc.advance()
            partial = {c: n for c, n in self._resident_columns(sc, B).items()
                       if n != self.NT}
            self.assertEqual(partial, {},
                             f"round {rnd}: half-retired column(s) {partial}")

    def test_nothing_is_stranded(self):
        """Column staging must still consume every source exactly once --
        the correctness check on any reordering."""
        sc, _ = self._sched(12)
        while sc.any_active():
            sc.record_picks(sc.active_slot_specials)
            sc.advance()
        self.assertEqual(int(sc.cell_run.sum()), int(sc.cell_counts.sum()))

    def test_a_frozen_cell_pins_its_WHOLE_column(self):
        """The pool freezes cells; under column staging the freeze has to
        hold the whole column resident or its partners leave without it."""
        sc, B = self._sched(12)
        frozen = sc.active_slot_specials[:1]
        before = self._resident_columns(sc, B)
        fcol = int((frozen[0] // B % self.NW) * B + (frozen[0] % B))
        for _ in range(10):
            sc.record_picks(sc.active_slot_specials)
            sc.advance(frozen_specials=frozen)
        after = self._resident_columns(sc, B)
        self.assertIn(fcol, after, "the frozen cell's column was evicted")
        self.assertEqual(after[fcol], self.NT,
                         "the frozen column is only partly resident")
        self.assertIn(fcol, before)

    def test_count_ordering_keeps_the_old_per_cell_behaviour(self):
        """Columns are not contiguous under 'count', so the mode must be
        off -- and the legacy path must still drain."""
        sc, _ = self._sched(12, order="count")
        self.assertFalse(sc.column_atomic)
        while sc.any_active():
            sc.record_picks(sc.active_slot_specials)
            sc.advance()
        self.assertEqual(int(sc.cell_run.sum()), int(sc.cell_counts.sum()))

    def test_a_buffer_narrower_than_one_column_falls_back(self):
        """Such a buffer cannot host a vertical pair at all; staging
        nothing would deadlock, so it reverts to per-cell packing."""
        sc, _ = self._sched(3)          # one column is NT=4 cells
        self.assertFalse(sc.column_atomic)
        self.assertEqual(sc.n_slots, 3)

    def test_no_cells_at_all_falls_back_instead_of_raising(self):
        """``n_cells == 0`` makes the boolean mask shorter than
        ``_is_new``; the per-cell path already stages zero slots."""
        from lisatools.globalfit.moves.gbbands import BandScheduler

        sc = BandScheduler(np.zeros(0, dtype=int), n_subbands=8, xp=np,
                           cell_order="band", nwalkers=self.NW)
        self.assertFalse(sc.column_atomic)
        self.assertEqual(sc.n_slots, 0)


class _DeviceLike(np.ndarray):
    """Stands in for a device array: REFUSES host operands, as CuPy does.

    Plain numpy happily adds a host array to anything, so without these
    operators the tests below pass with OR without the coercion -- which
    is precisely how this bug reached production.
    """

    @staticmethod
    def _check(other):
        if isinstance(other, np.ndarray) and not isinstance(other, _DeviceLike):
            raise TypeError("Unsupported type <class 'numpy.ndarray'>")

    def __add__(self, other):
        self._check(other)
        return np.ndarray.__add__(self, other)

    def __iadd__(self, other):
        self._check(other)
        return np.ndarray.__iadd__(self, other)


class _StrictModule:
    """numpy, except every ufunc REFUSES a host array, as CuPy does.

    CuPy raises ``TypeError: Unsupported type <class 'numpy.ndarray'>``
    for an implicit host operand. Plain numpy does not, so a numpy-only
    test of ``_adapt_band_temps`` passes with OR without the coercion --
    the same blind spot that let the bug reach production.
    """

    def asarray(self, x, *a, **k):
        return np.asarray(x, *a, **k).view(_DeviceLike)

    def __getattr__(self, name):
        real = getattr(np, name)

        def guarded(*args, **kwargs):
            for x in args:
                if isinstance(x, np.ndarray) and not isinstance(x, _DeviceLike):
                    raise TypeError(
                        "Unsupported type <class 'numpy.ndarray'>")
            out = real(*args, **kwargs)
            return out.view(_DeviceLike) if isinstance(out, np.ndarray) else out

        return guarded


class LadderAdaptHostCountsTest(unittest.TestCase):
    """REGRESSION (job 627, the first rj_replace any job ever reached).

        cp.maximum(band_swaps_proposed, 1)
        TypeError: Unsupported type <class 'numpy.ndarray'>

    BOTH orchestrated callers pool their per-(band, rung) swap counts on
    the HOST -- the ranks ship them over MPI, so ``_propose_orchestrated``
    builds ``np.zeros(...)`` and accumulates ``np.asarray(rep[...])`` into
    it, for the permuted swaps at one call site and the vertical ones at
    another. ``_adapt_band_temps`` was written in ``cp``, which is real
    CuPy on a GPU run.

    The vertical route fired first only because GB_RUN_FANCY_TEMPERING=0
    keeps the permuted one dormant; the defect was identical there and
    would have surfaced the moment fancy tempering was re-armed.
    """

    NB, NT = 6, 4

    def _fake_move(self):
        return SimpleNamespace(
            time=5,
            temperature_control=SimpleNamespace(
                adaptation_lag=1e4, adaptation_time=100),
            xp=np,
        )

    def _band_temps(self):
        return np.linspace(
            1.0, 0.1, self.NB * self.NT
        ).reshape(self.NB, self.NT).view(_DeviceLike)

    def _counts(self):
        """Host counts with a VARYING ratio, so the ladder must move."""
        prop = np.full((self.NB, self.NT - 1), 8, dtype=np.int64)
        acc = np.tile(
            np.arange(1, self.NT, dtype=np.int64), (self.NB, 1))
        return acc, prop

    def test_host_counts_are_accepted_and_the_ladder_moves(self):
        from lisatools.globalfit.moves.gbspecialstretch import GBSpecialBase

        bt = self._band_temps()
        before = np.array(bt, copy=True)
        acc, prop = self._counts()
        self.assertNotIsInstance(acc, _DeviceLike, "counts must be HOST")
        with mock.patch(
            "lisatools.globalfit.moves.gbspecialstretch.get_array_module",
            lambda a: _StrictModule(),
        ), mock.patch(
            "lisatools.globalfit.moves.gbspecialstretch.cp", _StrictModule()
        ):
            GBSpecialBase._adapt_band_temps(self._fake_move(), bt, acc, prop)
        self.assertFalse(np.allclose(before, bt), "ladder did not adapt")

    def test_the_strict_module_really_does_reject_host_arrays(self):
        """Without this the test above could pass for the wrong reason."""
        m = _StrictModule()
        with self.assertRaises(TypeError) as cm:
            m.maximum(np.ones(3), 1)
        self.assertIn("Unsupported type", str(cm.exception))
        m.maximum(m.asarray(np.ones(3)), 1)      # coerced: fine

    def test_edge_rungs_stay_pinned(self):
        from lisatools.globalfit.moves.gbspecialstretch import GBSpecialBase

        bt = self._band_temps()
        before = np.array(bt, copy=True)
        acc, prop = self._counts()
        with mock.patch(
            "lisatools.globalfit.moves.gbspecialstretch.get_array_module",
            lambda a: _StrictModule(),
        ), mock.patch(
            "lisatools.globalfit.moves.gbspecialstretch.cp", _StrictModule()
        ):
            GBSpecialBase._adapt_band_temps(self._fake_move(), bt, acc, prop)
        np.testing.assert_allclose(before[:, 0], np.asarray(bt)[:, 0])
        np.testing.assert_allclose(before[:, -1], np.asarray(bt)[:, -1])

    def test_device_counts_still_work(self):
        """run_tempering passes DEVICE counts; coercion must be a no-op."""
        from lisatools.globalfit.moves.gbspecialstretch import GBSpecialBase

        bt = self._band_temps()
        before = np.array(bt, copy=True)
        acc, prop = (x.view(_DeviceLike) for x in self._counts())
        with mock.patch(
            "lisatools.globalfit.moves.gbspecialstretch.get_array_module",
            lambda a: _StrictModule(),
        ), mock.patch(
            "lisatools.globalfit.moves.gbspecialstretch.cp", _StrictModule()
        ):
            GBSpecialBase._adapt_band_temps(self._fake_move(), bt, acc, prop)
        self.assertFalse(np.allclose(before, bt))


class AccumulateHostCountsTest(unittest.TestCase):
    """The same host/device mismatch, three lines further on.

    ``accumulate_proposals`` / ``accumulate_swaps`` do
    ``band_info[key] += value`` with the SAME host-pooled arrays. They sit
    just past the ladder adaptation on the same propose, so they had never
    executed either -- the crash always came first.
    """

    def test_accumulators_coerce_to_the_destination_module(self):
        from lisatools.globalfit.state import GBState

        holder = object.__new__(GBState)
        holder._band_info = {
                "band_num_proposed_rj": np.zeros((3, 2)).view(_DeviceLike),
                "band_num_accepted_rj": np.zeros((3, 2)).view(_DeviceLike),
                "band_swaps_proposed": np.zeros((3, 2)).view(_DeviceLike),
                "band_swaps_accepted": np.zeros((3, 2)).view(_DeviceLike),
        }
        host = np.ones((3, 2))
        with mock.patch(
            "lisatools.utils.utility.get_array_module",
            lambda a: _StrictModule(),
        ):
            holder.accumulate_proposals(host, host, is_rj=True)
            holder.accumulate_swaps(host, host)
        np.testing.assert_allclose(
            np.asarray(holder.band_info["band_swaps_proposed"]), 1.0)
        np.testing.assert_allclose(
            np.asarray(holder.band_info["band_num_proposed_rj"]), 1.0)


class AllRungPairsTest(unittest.TestCase):
    """Vertical pairs over EVERY rung, not just the picked rows.

    User ruling 2026-09-25: "swapping across all rungs at each 25 repeat
    batch regardless of how many sources are in each sub-band and
    regardless if a source/band is picked or not". ``_vertical_pairs``
    keys on the block's picked rows, so an unpicked or empty rung can
    never be a partner; ``_vert_all_rung_pairs`` enumerates the ladder.

    Design + audit: docs/superpowers/specs/
    2026-09-25-vertical-swap-all-rungs-design.md
    """

    NT = 8

    def _tables(self, occ_rows, carrier_rows):
        occ = np.asarray(occ_rows, dtype=bool)
        car = np.asarray(carrier_rows, dtype=np.int64)
        return car, occ

    def _pairs(self, occ_rows, carrier_rows, parity):
        from lisatools.globalfit.moves.gbspecialstretch import (
            _vert_all_rung_pairs)
        car, occ = self._tables(occ_rows, carrier_rows)
        ci, tc, th = _vert_all_rung_pairs(car, occ, parity, self.NT, np)
        return list(zip(ci.tolist(), tc.tolist(), th.tolist()))

    def test_occupied_against_EMPTY_is_kept(self):
        """The whole point: a lone source can now swap with the empty
        rung above it, which is the eviction route that does not exist
        today."""
        occ = [[True] + [False] * 7]
        car = [[0] + [-1] * 7]
        self.assertIn((0, 0, 1), self._pairs(occ, car, 0))

    def test_empty_against_empty_is_DROPPED(self):
        occ = [[True] + [False] * 7]
        car = [[0] + [-1] * 7]
        got = self._pairs(occ, car, 0)
        self.assertEqual(got, [(0, 0, 1)],
                         "only the occupied-vs-empty pair may survive")

    def test_why_dropping_empty_pairs_is_load_bearing(self):
        """THE CONTROL for hazard 2. Two empty rungs have identical L, so
        paccept is exactly 0.0 -- and the sweep's accept test is
        ``paccept >= log(u)`` with log(u) <= 0, i.e. ALWAYS TRUE. Left in,
        every such pair is counted proposed AND accepted into the arrays
        _adapt_band_temps consumes, so a sparse column at ntemps=24 would
        contribute ~20 always-accept pairs against 1-3 real ones and
        collapse the band's ladder."""
        L_empty_a = L_empty_b = -1234.5
        b_cold, b_hot = 1.0, 0.5
        paccept = (b_cold - b_hot) * (L_empty_a - L_empty_b)
        self.assertEqual(paccept, 0.0)
        rng = np.random.default_rng(0)
        u = rng.random(4096)
        self.assertTrue(np.all(paccept >= np.log(u)),
                        "an empty-vs-empty pair is unconditionally accepted")

    def test_pairs_are_disjoint(self):
        """``exchange_cell_labels_batch`` requires each cell in at most
        one pair; a duplicate silently half-applies the relabel because
        GB_INDEX_ASSERTS is off in production."""
        rng = np.random.default_rng(3)
        occ = rng.random((5, self.NT)) < 0.5
        car = np.full((5, self.NT), -1, dtype=np.int64)
        for parity in (0, 1):
            seen = set()
            for ci, tc, th in self._pairs(occ, car, parity):
                for t in (tc, th):
                    self.assertNotIn((ci, t), seen, "rung in two pairs")
                    seen.add((ci, t))

    def test_two_parities_cover_every_adjacent_rung(self):
        occ = [[True] * self.NT]
        car = [[-1] * self.NT]
        got = set(self._pairs(occ, car, 0)) | set(self._pairs(occ, car, 1))
        self.assertEqual(
            got, {(0, t, t + 1) for t in range(self.NT - 1)})

    def test_a_fully_empty_column_yields_nothing(self):
        occ = [[False] * self.NT]
        car = [[-1] * self.NT]
        self.assertEqual(self._pairs(occ, car, 0), [])
        self.assertEqual(self._pairs(occ, car, 1), [])

    def test_tables_see_UNPICKED_alive_sources(self):
        """``occupied`` must come from the sorter, not from the block:
        the whole point is to see rungs the block never picked."""
        from lisatools.globalfit.moves.gbspecialstretch import (
            _vert_all_rung_tables)
        NT, NW, NB = 4, 2, 5
        # one picked row: (t=0, w=1, b=3). Rung 2 of the same column holds
        # an ALIVE but UNPICKED source; rungs 1 and 3 are empty.
        t_i = np.array([0]); w_i = np.array([1]); b_i = np.array([3])
        live = {pack_special_index(0, 1, 3, NW): 1,
                pack_special_index(2, 1, 3, NW): 1}

        def alive_counts(spec):
            return np.vectorize(lambda s: live.get(int(s), 0))(spec)

        # 4-tuple since 2026-09-26: n_alive came out alongside
        # occupied so _vert_all_rung_cached can tell a SOLE-occupant
        # picked cell (whose post-removal slab is the bare slab, and
        # therefore the column's free empty-rung total) from a
        # multi-leaf one (whose is not).
        cols, carrier, occupied, n_alive = _vert_all_rung_tables(
            t_i, w_i, b_i, NT, NW, NB, alive_counts, np)
        self.assertEqual(cols.tolist(), [1 * NB + 3])
        self.assertEqual(carrier.tolist(), [[0, -1, -1, -1]])
        self.assertEqual(occupied.tolist(), [[True, False, True, False]],
                         "rung 2 is alive-but-unpicked and must show up")

    def test_tables_keep_carrier_and_occupied_independent(self):
        """A rung can be occupied with no carrier. If the builder ever
        derived one from the other, the empty<->empty hazard returns."""
        from lisatools.globalfit.moves.gbspecialstretch import (
            _vert_all_rung_tables)
        NT, NW, NB = 4, 2, 5
        t_i = np.array([0]); w_i = np.array([0]); b_i = np.array([1])
        # 4-tuple since 2026-09-26: n_alive came out alongside
        # occupied so _vert_all_rung_cached can tell a SOLE-occupant
        # picked cell (whose post-removal slab is the bare slab, and
        # therefore the column's free empty-rung total) from a
        # multi-leaf one (whose is not).
        cols, carrier, occupied, n_alive = _vert_all_rung_tables(
            t_i, w_i, b_i, NT, NW, NB,
            lambda spec: np.ones_like(np.asarray(spec)), np)
        self.assertEqual(carrier.tolist(), [[0, -1, -1, -1]])
        self.assertTrue(np.all(occupied), "all rungs alive in this fixture")

    def test_L_uses_live_values_for_carriers_and_cache_otherwise(self):
        from lisatools.globalfit.moves.gbspecialstretch import (
            _vert_all_rung_L)
        car = np.array([[0, -1, 1, -1]], dtype=np.int64)
        cached = np.array([[np.nan, -10.0, np.nan, -20.0]])
        base = np.array([100.0, 200.0])
        ll_ref = np.array([1.0, 2.0])
        ci = np.array([0, 0, 0, 0])
        t = np.array([0, 1, 2, 3])
        got = _vert_all_rung_L(car, cached, base, ll_ref, ci, t, np)
        np.testing.assert_allclose(got, [101.0, -10.0, 202.0, -20.0])

    def test_L_never_reads_the_cache_where_a_carrier_exists(self):
        """Cache entries under a carrier are deliberately NaN in the test
        above; if the selection were inverted the result would be NaN."""
        from lisatools.globalfit.moves.gbspecialstretch import (
            _vert_all_rung_L)
        car = np.array([[0]], dtype=np.int64)
        got = _vert_all_rung_L(car, np.array([[np.nan]]), np.array([5.0]),
                               np.array([0.5]), np.array([0]),
                               np.array([0]), np)
        self.assertFalse(np.isnan(got).any())
        np.testing.assert_allclose(got, [5.5])

    def test_the_eviction_sign_is_right(self):
        """Occupied cold rung vs empty hot rung reduces to
        paccept = -(b_cold - b_hot) * ll_ref, so a HARMFUL leaf is pushed
        hot and a good one stays cold."""
        b_cold, b_hot = 1.0, 0.4
        base = -500.0
        for ll_ref, expect_evict in ((-3.0, True), (+3.0, False)):
            L_cold = base + ll_ref
            L_hot = base                      # empty rung: same bare slab
            paccept = (b_cold - b_hot) * (L_hot - L_cold)
            self.assertEqual(paccept > 0, expect_evict,
                             f"ll_ref={ll_ref} evicted={paccept > 0}")


def _cupy_like_bincount(x, weights=None, minlength=0):
    """``numpy.bincount`` with CuPy's zero-size behaviour.

    CuPy evaluates ``int(cupy.max(x)) + 1`` before it consults
    ``minlength``, so an empty input raises there while NumPy returns the
    all-zero histogram of length ``minlength``.
    """
    if np.asarray(x).shape[0] == 0:
        raise ValueError("zero-size array to reduction operation "
                         "CUPY_CUB_MAX which has no identity")
    return _REAL_BINCOUNT(x, weights=weights, minlength=minlength)


_REAL_BINCOUNT = np.bincount


class ColumnCensusEmptyBincountTest(ColumnAtomicStagingTest):
    """The column census must survive a zero-size selection (job 625).

    The column-atomic census takes two ``bincount``s over boolean
    selections of the slot table, and BOTH go empty in ordinary
    operation. On GPU that is fatal::

        ValueError: zero-size array to reduction operation
                    CUPY_CUB_MAX which has no identity

    WHY A PLAIN NUMPY TEST CANNOT BE THE CONTROL: ``numpy.bincount([])``
    returns zeros quite happily, so the suite above passes with OR
    without the guard -- it has no teeth against this bug, which is
    exactly how the defect reached production. This class re-runs every
    staging assertion of its parent with ``numpy.bincount`` patched to
    CuPy's semantics, and ``test_the_control_is_armed`` proves the patch
    really does reproduce the production error.

    Zeros are the right answer for an empty selection: ``_col_ready`` is
    then all-False and ``advance()`` takes its ``n_finished == 0`` early
    return.
    """

    def setUp(self):
        p = mock.patch("numpy.bincount", _cupy_like_bincount)
        p.start()
        self.addCleanup(p.stop)

    def test_the_control_is_armed(self):
        """Without this, every other test here is vacuous."""
        with self.assertRaises(ValueError) as cm:
            np.bincount(np.zeros(0, dtype=int), minlength=4)
        self.assertIn("CUPY_CUB_MAX", str(cm.exception))
        # ...and a NON-empty bincount is still the real thing.
        np.testing.assert_array_equal(
            np.bincount(np.asarray([0, 2, 2]), minlength=4), [1, 0, 2, 0])

    def test_nothing_finished_yet(self):
        """Call site two: ``_act & finished`` is empty on any pass where
        no slot finished -- the normal state early in a round."""
        sc, _ = self._sched(12)
        self.assertTrue(sc.column_atomic)
        fill, spec = sc.advance()          # no record_picks first
        self.assertEqual(int(fill.shape[0]), 0)
        self.assertEqual(int(spec.shape[0]), 0)
        self.assertTrue(sc.any_active(), "nothing should have retired")

    def test_drained_scheduler(self):
        """Call site one, the shape job 625 actually hit: every column
        retired with nothing left to stage, so ``_act`` itself is empty."""
        sc, _ = self._sched(12)
        for _ in range(500):
            if not sc.any_active():
                break
            sc.record_picks(sc.active_slot_specials)
            sc.advance()
        self.assertFalse(sc.any_active())
        fill, spec = sc.advance()          # the call that raised
        self.assertEqual(int(fill.shape[0]), 0)
        self.assertEqual(int(spec.shape[0]), 0)
        self.assertEqual(int(sc.cell_run.sum()), int(sc.cell_counts.sum()),
                         "the guard must not cost us any staged work")

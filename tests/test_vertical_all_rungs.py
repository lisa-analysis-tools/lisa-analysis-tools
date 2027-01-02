"""The all-rungs vertical swap: every rung of a (walker, band) column.

Implements ``docs/superpowers/specs/2026-09-25-vertical-swap-all-rungs-design.md``
(user 2026-09-25: "swapping across all rungs ... regardless if a
source/band is picked or not"; "even if it does not have a source in that
band it has a total likelihood ... and should get swapped accordingly").

With picked rows alone a rung holding an unpicked source -- or nothing -- was
never a swap partner and a cold cell whose whole model is net-harmful had no
eviction route.

This file has the parts: which rungs have a total, what a frozen row costs,
how a bracket is handed over. The pass itself is in
tests/test_vertical_ladder_pass.py, when it runs in
tests/test_vertical_swap.py. Two ways in which this goes silently wrong:

1. **empty<->empty pairs must never be proposed.** Identical totals give
   ``paccept == 0.0`` and ``acc = paccept >= log u`` accepts that
   unconditionally; at ntemps=24 a sparse column would contribute ~20
   always-accept pairs against 1-3 real ones. The measured acceptance of the
   band would go to ~1 whatever the real swaps do, and its ladder would hardly
   adapt any more (``_adapt_band_temps``).
2. **a rung without a known total must be dropped, not guessed.** A wrong
   total is a silently mis-weighted swap. But an empty rung always has one:
   nothing can pass a rung that is dropped.
"""

from __future__ import annotations

import os
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

import lisatools.globalfit.moves.gbspecialstretch as g
from lisatools.globalfit.moves.gbbands import BandScheduler, pack_special_index


class KnobTest(unittest.TestCase):
    def test_it_is_OFF_by_default(self):
        """The spec's own instruction: both silent-corruption routes are
        invisible in aggregate logs, so this ships off."""
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("GB_TEMPER_ALL_RUNGS", None)
            self.assertFalse(g._vert_all_rungs_on())

    def test_it_turns_on(self):
        for v in ("1", "true", "yes", "on"):
            with mock.patch.dict(os.environ, {"GB_TEMPER_ALL_RUNGS": v}):
                self.assertTrue(g._vert_all_rungs_on(), v)

    def test_junk_does_not_turn_it_on(self):
        for v in ("0", "", "off", "no", "maybe"):
            with mock.patch.dict(os.environ, {"GB_TEMPER_ALL_RUNGS": v}):
                self.assertFalse(g._vert_all_rungs_on(), v)


class PairEnumerationTest(unittest.TestCase):
    """Which pairs of a ladder a pass proposes (:func:`_vert_ladder_pass`)."""

    def _pairs(self, occupied, scorable=None):
        """The proposed pairs of a pass in which none is accepted."""
        occupied = np.asarray(occupied, dtype=bool)
        n, nt = occupied.shape
        proposed, _, self.unpriced, self.empty = g._vert_ladder_pass(
            np.zeros((n, nt)), occupied,
            np.ones(occupied.shape, dtype=bool) if scorable is None else scorable,
            np.ones((n, nt - 1)), np.ones((n, nt - 1)), np)[1:]
        return [(int(c), int(t), int(t) + 1) for c, t in np.argwhere(proposed)]

    def test_an_EMPTY_rung_is_a_partner_when_the_other_side_is_not(self):
        """A sole-occupant cold cell vs an empty hot rung is the eviction
        route that was missing."""
        self.assertEqual(self._pairs([[True, False]]), [(0, 0, 1)])

    def test_EMPTY_vs_EMPTY_is_never_proposed(self):
        """Hazard 2. paccept == 0.0 is accepted unconditionally and would
        drive the band's measured acceptance to ~1."""
        self.assertEqual(self._pairs([[False] * 6]), [])
        # counted, but as what they are
        self.assertTrue(self.empty.all())
        self.assertFalse(self.unpriced.any())

    def test_only_the_empty_empty_pairs_are_dropped(self):
        self.assertEqual(self._pairs([[True, False, False, False, True, False]]),
                         [(0, 0, 1), (0, 3, 4), (0, 4, 5)])
        self.assertEqual(self.empty.tolist(), [[False, True, True, False, False]])

    def test_the_whole_ladder_is_covered(self):
        nt = 8
        self.assertEqual(self._pairs([[True] * nt]), [(0, t, t + 1) for t in range(nt - 1)])

    def test_a_rung_without_a_total_is_dropped_not_guessed(self):
        known = np.array([[True, True, False, True, True]])
        self.assertEqual(self._pairs([[True] * 5], known), [(0, 0, 1), (0, 3, 4)])
        self.assertEqual(self.unpriced.tolist(), [[False, True, True, False]])


class ScoringTest(unittest.TestCase):
    """:func:`_vert_all_rung_L` -- live rows vs the cached total."""

    def test_a_carrier_rung_is_scored_LIVE(self):
        carrier = np.array([[0, -1]])
        cached = np.array([[111.0, 222.0]])
        L = g._vert_all_rung_L(carrier, cached, np.array([10.0]),
                               np.array([3.0]), np.array([0]),
                               np.array([0]), np)
        self.assertAlmostEqual(float(L[0]), 13.0)   # base + ll_ref, not 111

    def test_a_non_carrier_rung_is_scored_from_the_cache(self):
        carrier = np.array([[0, -1]])
        cached = np.array([[111.0, 222.0]])
        L = g._vert_all_rung_L(carrier, cached, np.array([10.0]),
                               np.array([3.0]), np.array([0]),
                               np.array([1]), np)
        self.assertAlmostEqual(float(L[0]), 222.0)

    def test_mixed_rungs_in_one_call(self):
        carrier = np.array([[0, -1, 1]])
        cached = np.array([[0.0, 5.0, 0.0]])
        L = g._vert_all_rung_L(
            carrier, cached, np.array([10.0, 20.0]), np.array([1.0, 2.0]),
            np.array([0, 0, 0]), np.array([0, 1, 2]), np)
        self.assertEqual([float(x) for x in L], [11.0, 5.0, 22.0])


class TablesTest(unittest.TestCase):
    """:func:`_vert_all_rung_tables` -- carrier vs occupied are independent."""

    def test_carrier_and_occupied_are_independent(self):
        t_i = np.array([0]); w_i = np.array([0]); b_i = np.array([2])

        def alive(spec):
            # rung 1 holds an alive-but-unpicked source
            out = np.zeros(spec.shape, dtype=np.int64)
            out[..., 0] = 1
            out[..., 1] = 4
            return out

        cols, carrier, occ = g._vert_all_rung_tables(
            t_i, w_i, b_i, 3, 4, 8, alive, np)
        self.assertEqual(carrier[0].tolist(), [0, -1, -1])
        self.assertEqual(occ[0].tolist(), [True, True, False])

    def test_columns_are_the_distinct_walker_band_of_the_picked_rows(self):
        cols, carrier, occ = g._vert_all_rung_tables(
            np.array([0, 1, 0]), np.array([0, 0, 1]), np.array([2, 2, 3]),
            2, 4, 8, lambda s: np.ones(s.shape, dtype=np.int64), np)
        self.assertEqual(int(cols.shape[0]), 2)     # (0,2) and (1,3)


class WhichRungsTakePartTest(unittest.TestCase):
    """``GB_TEMPER_ALL_RUNGS`` decides which rungs have a total; the pass is the same.

    One column of four rungs: rung 0 is picked, rung 1 holds a source that was
    not picked, rungs 2 and 3 are empty. Rung 3 has no buffer slot.
    """

    NT, NW, NB = 4, 2, 3

    def _table(self, knob):
        move = g.GBSpecialStretchMove.__new__(g.GBSpecialStretchMove)
        move.__dict__.update(_backend_name="lisatools_cpu", use_gpu=False, ntemps=self.NT,
                             nwalkers=self.NW, num_bands=self.NB)
        labels = pack_special_index(np.arange(self.NT), 1, 2, self.NW)
        sorter = SimpleNamespace(special_band_inds=labels[:2], inds=np.ones(2, bool), nwalkers=self.NW)
        buffer = _FakeBuffer(-np.arange(1.0, 4.0), bare=[-9.0] * 3)
        with mock.patch.dict(os.environ, {"GB_TEMPER_ALL_RUNGS": knob}):
            table = move._vertical_block_table(
                sorter, buffer, BandScheduler(labels[:3], 4, cell_order="band", nwalkers=self.NW),
                np.array([0]), np.array([0]), np.array([1]), np.array([2]))
        return table, buffer

    def test_on_every_rung_has_a_total(self):
        (cols, carrier, occupied, cached, scorable, frozen, slot, bare), buffer = self._table("1")
        self.assertEqual(cols.tolist(), [1 * self.NB + 2])
        self.assertEqual(carrier.tolist(), [[0, -1, -1, -1]])
        self.assertEqual(occupied.tolist(), [[True, True, False, False]])
        self.assertTrue(scorable.all())
        self.assertFalse(frozen.any())
        self.assertEqual(cached.tolist(), [[0.0, -2.0, -3.0, -9.0]])
        self.assertEqual(slot.tolist(), [[0, 1, 2, -1]])
        self.assertEqual(bare.tolist(), [-9.0])
        self.assertEqual(buffer.calls, 1)

    def test_a_state_reaches_the_cold_chain_through_empty_rungs_without_a_slot(self):
        """One pass, from rung 3 to rung 0. The unit has staged the one cell
        that holds a source, as in the in-model moves of the long runs."""
        labels = pack_special_index(np.arange(self.NT), 1, 2, self.NW)
        move = g.GBSpecialStretchMove.__new__(g.GBSpecialStretchMove)
        move.__dict__.update(_backend_name="lisatools_cpu", use_gpu=False, ntemps=self.NT,
                             nwalkers=self.NW, num_bands=self.NB,
                             _temper_rng=np.random.default_rng(3))
        moved = []
        sorter = SimpleNamespace(
            special_band_inds=labels[3:], inds=np.ones(1, bool), nwalkers=self.NW,
            get_special_band_index=lambda t, w, b: pack_special_index(t, w, b, self.NW),
            relabel_cells_batch=lambda old, new, t, w, bands: moved.append((old, new)))
        rows = [np.array([k]) for k in (3, 1, 2)]                    # temperature, walker, band
        shape = (self.NT, self.NW, self.NB)
        ledger, prop, acc = np.zeros(shape), np.zeros((2, *shape)), np.zeros((2, *shape))
        # in slot 0, credited 5 when it opened with a total of -20
        opened = {"spec": labels[3:].copy(), "ll0": np.array([-20.0]), "led0": np.array([5.0]),
                  "rep0": np.array([0])}
        census = move._vertical_census_new(self.NT)
        with mock.patch.dict(os.environ, {"GB_TEMPER_ALL_RUNGS": "1"}):
            table = move._vertical_block_table(
                sorter, _FakeBuffer([-15.0], bare=[-90.0]),
                BandScheduler(labels[3:], 4, cell_order="band", nwalkers=self.NW), np.array([0]), *rows)
        move._vertical_swap_sweep(
            sorter, np.broadcast_to([1.0, 0.5, 0.2, 0.0], (self.NB, self.NT)), *rows, np.array([0]),
            np.array([0.0]), np.array([80.0]), ledger, prop, acc, opened, table, census=census,
            cell_ll_base=np.array([-90.0]))
        self.assertEqual(rows[0].tolist(), [0])
        self.assertEqual((census["accepted"], census["unscorable"], census["empty_pairs"]), (3, 0, 0))
        self.assertEqual(dict(zip(*(a.tolist() for a in moved[0])))[int(labels[3])], int(labels[0]))
        # the slot now opened with the empty cell and with nothing credited; rung 3
        # has fallen from -20 to the empty cell
        self.assertEqual({k: v.tolist() for k, v in opened.items()},
                         {"spec": [int(labels[0])], "ll0": [-90.0], "led0": [0.0], "rep0": [0]})
        self.assertEqual(ledger[1:, 1, 2].tolist(), [0.0, 0.0, 5.0 - 70.0])

    def test_off_only_the_picked_rung_counts(self):
        (_, carrier, occupied, _, scorable, _, _, _), buffer = self._table("0")
        self.assertEqual(occupied.tolist(), [[True, False, False, False]])
        self.assertEqual(scorable.tolist(), (carrier >= 0).tolist())
        self.assertEqual(buffer.calls, 0)


class _FakeBuffer:
    """A slot-scored ll and the noted totals of the empty slots, NOTHING ELSE.

    ⚠ DELIBERATELY has no ``slot_specials`` / ``slot_active``. The real
    :class:`SubBandBuffer` has never had either -- they are
    :class:`BandScheduler` properties -- and the first version of this
    fake carried them anyway. Every test here passed while production
    raised ``AttributeError`` on its first call and left out the
    measurement for 4,532 consecutive blocks on 6mo v9 job 654. A fake that
    is more capable than the real object tests nothing.
    """

    def __init__(self, lls, bare=None):
        self._lls = np.asarray(lls, dtype=float)
        self.bare_ll = None if bare is None else np.asarray(bare, dtype=float)
        self.calls = 0

    def band_likelihoods(self, source_only=False, slots=None):
        assert source_only, "the gate's unit is -1/2<r|r>, i.e. source_only"
        self.calls += 1
        return self._lls[np.asarray(slots, dtype=np.int64)]


class WhichRungsHaveATotalTest(unittest.TestCase):
    """:func:`_vert_all_rung_cached` with the real scheduler.

    USER RULING 2026-09-27: "all of the rungs should perform vertical
    tempering swaps everywhere that happens. The likelihood for non-active
    rows does not change so it does not need to persist, just needs one
    compute." Two ladders of four rungs, (walker 0, band 1) and (walker 1,
    band 2). ``cells`` are the ones the unit has staged, ``occupied`` the ones
    that hold a source, ``picked`` the ones with a row of the block.
    """

    NT, NW, NB = 4, 2, 3
    COLS = np.array([0 * 3 + 1, 1 * 3 + 2])

    def _run(self, cells, occupied, picked, bare=(-50.0, -60.0), n_slots=16, order="band",
             before=None):
        def grid(where):
            out = np.zeros((2, self.NT), dtype=bool)
            for c, t in where:
                out[c, t] = True
            return out

        def label(c, t):
            return pack_special_index(t, self.COLS[c] // self.NB, self.COLS[c] % self.NB, self.NW)

        scheduler = BandScheduler(np.array([label(c, t) for c, t in cells]), n_slots,
                                  cell_order=order, nwalkers=self.NW)
        if before is not None:
            before(scheduler)
        slot_of = {int(s): k for k, s in enumerate(scheduler.slot_specials)}
        slots = np.array([slot_of[int(label(c, t))] for c, t in picked])
        carrier = np.full((2, self.NT), -1)
        for k, (c, t) in enumerate(picked):
            carrier[c, t] = k
        n = scheduler.n_slots
        walker = (scheduler.slot_specials // 1000000) % self.NW
        self.buffer = _FakeBuffer(-np.arange(1.0, n + 1),
                                  None if bare is None else np.asarray(bare)[walker])
        cached, scorable, slot, total = g._vert_all_rung_cached(
            self.COLS, carrier, grid(occupied), slots, self.NB, self.NW, self.buffer, scheduler, np)
        for (c, t), k in np.ndenumerate(slot):
            here = slot_of.get(int(label(c, t)), -1)
            self.assertEqual(k, here if here >= 0 and scheduler.slot_active[here] else -1)
        return cached, scorable, slot, total

    def test_every_staged_rung_is_measured_in_one_call(self):
        """Picked or not, with a source or without."""
        cells = [(c, t) for c in range(2) for t in range(self.NT)]
        cached, scorable, slot, _ = self._run(cells, [(0, 0), (0, 2), (1, 1)], [(0, 0), (1, 1)])
        self.assertTrue(scorable.all())
        self.assertEqual(self.buffer.calls, 1)
        off = np.ones((2, self.NT), dtype=bool)
        off[0, 0] = off[1, 1] = False
        np.testing.assert_array_equal(cached[off], -(slot[off] + 1.0))
        # the picked rows are priced elsewhere, from their own running value
        self.assertTrue((cached[~off] == 0.0).all())

    def test_an_empty_rung_without_a_slot_is_worth_the_empty_window(self):
        """The in-model moves stage only cells with a source. Each ladder has
        its own window, and every empty rung of it the same total."""
        filled = [(0, 0), (0, 2), (1, 1)]
        cached, scorable, slot, bare = self._run(filled, filled, filled)
        self.assertTrue(scorable.all())
        self.assertEqual(slot.tolist(), [[0, -1, 1, -1], [-1, 2, -1, -1]])
        self.assertEqual(cached.tolist(), [[0.0, -50.0, 0.0, -50.0], [-60.0, 0.0, -60.0, -60.0]])
        self.assertEqual(bare.tolist(), [-50.0, -60.0])

    def test_an_occupied_cell_without_a_slot_is_not_guessed(self):
        _, scorable, _, _ = self._run([(0, 0), (1, 1)], [(0, 0), (0, 2), (1, 1)], [(0, 0), (1, 1)])
        self.assertEqual(scorable.tolist(), [[True, True, False, True], [True] * 4])

    def test_an_empty_cell_that_waits_for_its_slot_is_left_out(self):
        """Its label is its place in the queue: after a swap the turn of the
        waiting cell would go to the one that has got the label."""
        cells = [(0, 0), (0, 0), (0, 3), (1, 1), (1, 1)]           # (0, 3) comes first, by count
        _, scorable, _, _ = self._run(cells, [(0, 0), (1, 1)], [(0, 0), (1, 1)], order="count",
                                      n_slots=3)
        self.assertTrue(scorable.all())
        cells = [(0, 0), (0, 3), (0, 3), (1, 1)]
        _, scorable, _, _ = self._run(cells, [(0, 0), (1, 1)], [(0, 0), (1, 1)], order="count",
                                      n_slots=2)
        self.assertEqual(scorable.tolist(), [[True, True, True, False], [True] * 4])

    def test_a_retired_slot_is_not_trusted(self):
        def retire(scheduler):
            scheduler.slot_active[-1] = False

        cells = [(0, 0), (1, 1), (1, 3)]
        for occupied in ([(0, 0), (1, 1), (1, 3)], [(0, 0), (1, 1)]):
            _, scorable, _, _ = self._run(cells, occupied, [(0, 0), (1, 1)], before=retire)
            self.assertEqual(scorable.tolist(), [[True] * 4, [True, True, True, False]])

    def test_without_the_noted_total_an_empty_rung_is_left_out(self):
        for bare in (None, (np.nan, -60.0)):
            with self.subTest(bare):
                _, scorable, _, _ = self._run([(0, 0), (1, 1)], [(0, 0), (1, 1)], [(0, 0), (1, 1)],
                                              bare=bare)
                self.assertEqual(scorable[0].tolist(), [True, False, False, False])

    def test_when_the_measurement_fails_only_the_picked_rows_take_part(self):
        """And the move says so. Job 654 ran 4,532 blocks without it because the
        slot labels were looked for on the buffer, which has none."""
        g._vert_all_rung_cached._failures = 0
        carrier = np.array([[0, -1, -1, -1]])
        with self.assertLogs(g.logger, level="WARNING") as cm:
            _, scorable, slot, bare = g._vert_all_rung_cached(
                self.COLS[:1], carrier, np.ones((1, self.NT), dtype=bool), np.array([0]), self.NB,
                self.NW, _FakeBuffer([-1.0], bare=[-5.0]), None, np)
        self.assertIn("measurement unavailable", cm.output[0])
        self.assertEqual(scorable.tolist(), [[True, False, False, False]])
        self.assertTrue((slot == -1).all() and np.isnan(bare).all())


class SlotLabelsComeFromTheSchedulerTest(unittest.TestCase):
    """The contract the fake got wrong, checked against the REAL classes.

    Job 654 (2026-09-27) ran 4,532 blocks with the all-rungs measurement
    disabled because ``_vert_all_rung_cached`` read ``slot_specials`` off
    ``buffer_obj``. Every unit test passed: the fake buffer carried the
    attribute the real one does not. These assertions are cheap, need no
    instantiation, and are the ones that would have caught it.
    """

    def test_slot_specials_is_a_BandScheduler_property(self):
        from lisatools.globalfit.moves.gbbands import BandScheduler
        self.assertIsInstance(
            getattr(BandScheduler, "slot_specials", None), property)

    def test_SubBandBuffer_does_NOT_carry_the_slot_labels(self):
        from lisatools.globalfit.moves.gbbands import SubBandBuffer
        for name in ("slot_specials", "slot_active"):
            self.assertFalse(
                hasattr(SubBandBuffer, name),
                f"SubBandBuffer grew {name!r}: if that is deliberate, the "
                "docstring warning in _vert_all_rung_cached and this test "
                "both need revisiting -- but two sources of slot labels "
                "is the ambiguity that caused the job 654 regression.")


class FrozenRungsArePricedFromCacheTest(unittest.TestCase):
    """A converged row keeps swapping; it just stops being re-priced.

    USER RULING 2026-09-27: "you still swap the converged rows even if
    they are turned off since their likelihood is frozen and just a label
    switch."

    Numerically neutral by construction -- a frozen row is out of
    ``_half_pre`` so no proposal is ever accepted for it and its
    ``ll_ref`` cannot move. What this pins is the REPRESENTATION: the
    sweep must stop reading a frozen row's live arrays, which is the
    prerequisite for evicting frozen rows from the buffer (1-yr TODO 7/8).
    """

    NB = 4

    def _ar(self, n_cols=2, ntemps=3):
        cols = np.array([0 * self.NB + 1, 1 * self.NB + 2], dtype=np.int64)
        carrier = np.full((n_cols, ntemps), -1, dtype=np.int64)
        carrier[0, 0] = 0          # row 0 lives on column 0, rung 0
        carrier[1, 1] = 1          # row 1 lives on column 1, rung 1
        occupied = np.ones((n_cols, ntemps), bool)
        cached = np.zeros((n_cols, ntemps))
        scorable = np.ones((n_cols, ntemps), bool)
        frozen = np.zeros((n_cols, ntemps), bool)
        # rung -> slot: identity, every cell resident (the case the
        # two-sided re-point exists for).
        ar_slot = np.arange(n_cols * ntemps, dtype=np.int64).reshape(
            n_cols, ntemps)
        return [cols, carrier, occupied, cached, scorable, frozen,
                ar_slot, np.full(n_cols, np.nan)]

    def _rows(self):
        t_i = np.array([0, 1]); w_i = np.array([0, 1]); b_i = np.array([1, 2])
        base = np.array([-10.0, -20.0]); ll = np.array([1.0, 2.0])
        return t_i, w_i, b_i, base, ll

    def test_a_frozen_carrier_is_priced_at_its_freeze_time_value(self):
        ar = self._ar(); t_i, w_i, b_i, base, ll = self._rows()
        n = g._ar_freeze_rows(ar, np.array([0]), t_i, w_i, b_i, base, ll,
                              self.NB, np)
        self.assertEqual(n, 1)
        cols, carrier, occ, cached, scor, frozen, *_ = ar
        ll[0] += 100.0                      # the live array moves...
        L = g._vert_all_rung_L(carrier, cached, base, ll,
                               np.array([0]), np.array([0]), np,
                               frozen=frozen)
        self.assertAlmostEqual(float(L[0]), -9.0)   # ...the price does not

    def test_NEGATIVE_CONTROL_an_unfrozen_carrier_follows_the_live_value(self):
        ar = self._ar(); t_i, w_i, b_i, base, ll = self._rows()
        cols, carrier, occ, cached, scor, frozen, *_ = ar
        ll[0] += 100.0
        L = g._vert_all_rung_L(carrier, cached, base, ll,
                               np.array([0]), np.array([0]), np,
                               frozen=frozen)
        self.assertAlmostEqual(float(L[0]), 91.0)

    def test_the_freeze_value_equals_the_live_value_at_freeze_time(self):
        """Identity: freezing must not shift the price."""
        ar = self._ar(); t_i, w_i, b_i, base, ll = self._rows()
        cols, carrier, occ, cached, scor, frozen, *_ = ar
        before = float(g._vert_all_rung_L(carrier, cached, base, ll,
                                          np.array([0]), np.array([0]), np,
                                          frozen=frozen)[0])
        g._ar_freeze_rows(ar, np.array([0]), t_i, w_i, b_i, base, ll,
                          self.NB, np)
        after = float(g._vert_all_rung_L(carrier, cached, base, ll,
                                         np.array([0]), np.array([0]), np,
                                         frozen=ar[5])[0])
        self.assertAlmostEqual(before, after)

    def test_freezing_a_row_that_is_not_the_carrier_is_REFUSED(self):
        ar = self._ar(); t_i, w_i, b_i, base, ll = self._rows()
        ar[1][0, 0] = 7                      # some other row is the carrier
        n = g._ar_freeze_rows(ar, np.array([0]), t_i, w_i, b_i, base, ll,
                              self.NB, np)
        self.assertEqual(n, 0)
        self.assertFalse(ar[5].any(), "wrote a cache entry on a bad belief")

    def test_freezing_is_idempotent(self):
        ar = self._ar(); t_i, w_i, b_i, base, ll = self._rows()
        self.assertEqual(g._ar_freeze_rows(ar, np.array([0]), t_i, w_i, b_i,
                                           base, ll, self.NB, np), 1)
        self.assertEqual(g._ar_freeze_rows(ar, np.array([0]), t_i, w_i, b_i,
                                           base, ll, self.NB, np), 0)

    def test_the_frozen_flag_does_NOT_clear_the_carrier(self):
        """t_i / beta must keep following an accepted swap for a frozen
        row: the cold-lnL observe picks cold slots with ``t_i == 0`` and
        ``_converge_gate_mask`` reads t_i at the poll and in absorb."""
        ar = self._ar(); t_i, w_i, b_i, base, ll = self._rows()
        g._ar_freeze_rows(ar, np.array([0]), t_i, w_i, b_i, base, ll,
                          self.NB, np)
        self.assertEqual(int(ar[1][0, 0]), 0,
                         "carrier cleared; t_i would go stale")


class OpeningValuesTest(unittest.TestCase):
    """:func:`_ar_move_cell_ll`: a label keeps what it was worth at the opening.

    Labels X and Y, opened in slots 0 and 1, and label E of an empty rung without
    a slot; the empty cell is worth -500. tests/test_vertical_ladder_pass.py
    checks whole passes.
    """

    X, Y, E, BARE = 1000, 2000, 3000, -500.0

    def _move(self, labels, new, old):
        self.st = {"spec": np.array([self.X, self.Y], dtype=np.int64),
                   "ll0": np.array([-100.0, -300.0]), "led0": np.array([-10.0, -30.0]),
                   "rep0": np.array([7, 9])}
        booked = {self.X: -99.0, self.Y: -98.0, self.E: 4.0}
        # the cell in slot 0 has gone from -100 to -189 by its own steps, the one in slot 1 from -300 to -368
        brought = [booked[self.X if k == 0 else self.Y if k == 1 else self.E] for k in new]
        credit = g._ar_move_cell_ll(
            self.st, np.array(new), np.array(old), np.full(len(labels), self.BARE), np.array(labels),
            np.array([booked[k] for k in labels]), np.array(brought), np)
        return {k: v.tolist() for k, v in self.st.items()}, credit.tolist()

    def test_two_slots_trade_everything(self):
        """With ``spec`` alone the credit is short by the jump of the swap. Each label
        is credited what its new cell is worth, and the repeats are those of the cell."""
        st, credit = self._move([self.X, self.Y], new=[1, 0], old=[0, 1])
        self.assertEqual(st, {"spec": [self.Y, self.X], "ll0": [-300.0, -100.0],
                              "led0": [-30.0, -10.0], "rep0": [7, 9]})
        self.assertEqual(credit, [-10.0 + (-368.0 - -100.0), -30.0 + (-189.0 - -300.0)])

    def test_a_swap_with_an_empty_rung_without_a_slot(self):
        """The cell of slot 0 goes to the empty rung. E opened with the empty
        cell and with what it is credited now; X is left with the empty cell,
        and its credit is settled at once."""
        st, credit = self._move([self.X, self.E], new=[-1, 0], old=[0, -1])
        self.assertEqual(st, {"spec": [self.E, self.Y], "ll0": [self.BARE, -300.0],
                              "led0": [4.0, -30.0], "rep0": [7, 9]})
        self.assertEqual(credit, [-10.0 + (self.BARE - -100.0), 4.0 + (-189.0 - self.BARE)])

    def test_two_empty_rungs_change_nothing(self):
        st, credit = self._move([self.E], new=[-1], old=[-1])
        self.assertEqual(st["spec"], [self.X, self.Y])
        self.assertEqual(credit, [4.0])

class SlotOfARungTest(unittest.TestCase):

    def test_the_slot_of_the_row_wins_over_the_map(self):
        """slots[row] is live per-row bookkeeping; the map is built once per
        block and can go stale across a rebind."""
        slot = g._ar_slot_of_rung(np.array([[0, -1, -1]]), np.array([[5, 6, -1]]), np.array([4]), np)
        self.assertEqual(slot.tolist(), [[4, 6, -1]])


class SwapAndRefitInTheSameRepeatTest(unittest.TestCase):
    """``GB_TEMPER_VERTICAL_AT_REFIT`` -- item 2 of the 2026-09-28 ruling.

    USER RULING, verbatim: "i just want the swap and refit to happen the
    same iteration I guess", with the order WITHIN the repeat left as it
    already is -- "sample -> refit -> swap". Which repeats of a block sweep is
    run in tests/test_vertical_swap.py::WhenASweepRunsTest.
    """

    def setUp(self):
        self.env = mock.patch.dict(os.environ, {}, clear=False)
        self.env.start()
        os.environ.pop("GB_TEMPER_VERTICAL_AT_REFIT", None)
        self.addCleanup(self.env.stop)

    def test_the_knob_is_OFF_by_default(self):
        self.assertFalse(g._vert_at_refit_on())

    def test_the_knob_reads_the_usual_truthy_spellings(self):
        for v in ("1", "true", "True", "yes", "on"):
            os.environ["GB_TEMPER_VERTICAL_AT_REFIT"] = v
            self.assertTrue(g._vert_at_refit_on(), v)
        for v in ("0", "no", "off", ""):
            os.environ["GB_TEMPER_VERTICAL_AT_REFIT"] = v
            self.assertFalse(g._vert_at_refit_on(), v)

    def test_BOTH_launchers_carry_the_new_cadence_and_knob(self):
        import pathlib
        root = pathlib.Path(__file__).resolve().parents[1]
        for name in ("submit_gf_6mo_v9_4gpu.sh", "submit_gf_3mo_v9_2gpu.sh"):
            src = (root / "scripts" / "fstat_proposal" / name).read_text()
            self.assertIn("export GB_SIGHET_REFRESH_EVERY=25", src, name)
            self.assertNotIn("export GB_SIGHET_REFRESH_EVERY=50", src, name)
            self.assertIn("export GB_TEMPER_VERTICAL_AT_REFIT=1", src, name)


if __name__ == "__main__":
    unittest.main()

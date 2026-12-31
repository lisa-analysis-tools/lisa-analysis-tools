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
   always-accept pairs against 1-3 real ones and drive the band's measured
   acceptance to ~1, collapsing its ladder via ``_adapt_band_temps``.
2. **an unpriceable rung must be dropped, not guessed.** A wrong total is
   a silently mis-weighted swap.
"""

from __future__ import annotations

import os
import unittest
from unittest import mock

import numpy as np

import lisatools.globalfit.moves.gbspecialstretch as g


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
        full = np.ones(occupied.shape, dtype=bool)
        n, nt = occupied.shape
        proposed = g._vert_ladder_pass(
            np.zeros((n, nt)), occupied, full if scorable is None else scorable, full,
            np.ones((n, nt - 1)), np.ones((n, nt - 1)), np)[2]
        return [(int(c), int(t), int(t) + 1) for c, t in np.argwhere(proposed)]

    def test_an_EMPTY_rung_is_a_partner_when_the_other_side_is_not(self):
        """A sole-occupant cold cell vs an empty hot rung is the eviction
        route that was missing."""
        self.assertEqual(self._pairs([[True, False]]), [(0, 0, 1)])

    def test_EMPTY_vs_EMPTY_is_never_proposed(self):
        """Hazard 2. paccept == 0.0 is accepted unconditionally and would
        drive the band's measured acceptance to ~1."""
        self.assertEqual(self._pairs([[False] * 6]), [])

    def test_only_the_empty_empty_pairs_are_dropped(self):
        self.assertEqual(self._pairs([[True, False, False, False, True, False]]),
                         [(0, 0, 1), (0, 3, 4), (0, 4, 5)])

    def test_the_whole_ladder_is_covered(self):
        nt = 8
        self.assertEqual(self._pairs([[True] * nt]), [(0, t, t + 1) for t in range(nt - 1)])

    def test_a_rung_without_a_total_is_dropped_not_guessed(self):
        known = np.array([[True, True, False, True, True]])
        self.assertEqual(self._pairs([[True] * 5], known), [(0, 0, 1), (0, 3, 4)])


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


class CachedTotalsTest(unittest.TestCase):
    """:func:`_vert_all_rung_cached` -- the FREE bare-slab measurement."""

    def _call(self, n_alive, carrier, occupied, vert_base, t_i, w_i, b_i,
              nb=4):
        cols = np.array([0], dtype=np.int64)
        # The third return is the rung -> slot map; these cases exercise
        # the inference path, which has none, so drop it here.
        return g._vert_all_rung_cached(
            cols, np.asarray(carrier), np.asarray(occupied),
            np.asarray(n_alive), np.asarray(vert_base, dtype=float),
            np.asarray(t_i), np.asarray(w_i), np.asarray(b_i), nb, np)[:2]

    def test_a_sole_occupant_picked_row_yields_the_column_bare_value(self):
        """After its one source is removed the slab IS bare, and every rung
        of the column reads a bit-identical slab -- one number per column."""
        cached, scor = self._call(
            n_alive=[[1, 0]], carrier=[[0, -1]], occupied=[[True, False]],
            vert_base=[-7.5], t_i=[0], w_i=[0], b_i=[0])
        self.assertAlmostEqual(float(cached[0, 1]), -7.5)
        self.assertTrue(bool(scor[0, 1]))       # empty rung now priceable

    def test_a_MULTI_leaf_picked_row_does_NOT_give_the_bare_value(self):
        """Its other leaves are still subtracted, so _vert_base is not the
        bare slab. Using it would be a wrong total."""
        cached, scor = self._call(
            n_alive=[[3, 0]], carrier=[[0, -1]], occupied=[[True, False]],
            vert_base=[-7.5], t_i=[0], w_i=[0], b_i=[0])
        self.assertFalse(bool(scor[0, 1]),
                         "empty rung priced off a multi-leaf cell's base")

    def test_an_occupied_but_UNPICKED_rung_is_not_scorable(self):
        """Its total is bare + its own sources, which nothing measured.
        Needs the spec's transient pass; must be dropped, not guessed."""
        cached, scor = self._call(
            n_alive=[[1, 2]], carrier=[[0, -1]], occupied=[[True, True]],
            vert_base=[-7.5], t_i=[0], w_i=[0], b_i=[0])
        self.assertFalse(bool(scor[0, 1]))

    def test_a_carrier_rung_is_always_scorable(self):
        cached, scor = self._call(
            n_alive=[[5, 0]], carrier=[[0, -1]], occupied=[[True, False]],
            vert_base=[-7.5], t_i=[0], w_i=[0], b_i=[0])
        self.assertTrue(bool(scor[0, 0]))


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

        cols, carrier, occ, nal = g._vert_all_rung_tables(
            t_i, w_i, b_i, 3, 4, 8, alive, np)
        self.assertEqual(carrier[0].tolist(), [0, -1, -1])
        self.assertEqual(occ[0].tolist(), [True, True, False])
        self.assertEqual(nal[0].tolist(), [1, 4, 0])

    def test_columns_are_the_distinct_walker_band_of_the_picked_rows(self):
        cols, carrier, occ, nal = g._vert_all_rung_tables(
            np.array([0, 1, 0]), np.array([0, 0, 1]), np.array([2, 2, 3]),
            2, 4, 8, lambda s: np.ones(s.shape, dtype=np.int64), np)
        self.assertEqual(int(cols.shape[0]), 2)     # (0,2) and (1,3)


class WhichRungsTakePartTest(unittest.TestCase):
    """``GB_TEMPER_ALL_RUNGS`` decides which rungs have a total; the pass is the same.

    One column of four rungs: rung 0 is picked, rung 1 holds a source that was
    not picked, rungs 2 and 3 are empty. All four have a buffer slot.
    """

    NT, NW, NB = 4, 2, 3

    def _table(self, knob, scheduler=True):
        from types import SimpleNamespace

        from lisatools.globalfit.moves.gbbands import pack_special_index
        move = g.GBSpecialStretchMove.__new__(g.GBSpecialStretchMove)
        move.__dict__.update(_backend_name="lisatools_cpu", use_gpu=False, ntemps=self.NT,
                             nwalkers=self.NW, num_bands=self.NB)
        labels = pack_special_index(np.arange(self.NT), 1, 2, self.NW)
        sorter = SimpleNamespace(special_band_inds=labels[:2], inds=np.ones(2, bool), nwalkers=self.NW)
        buffer = _FakeBuffer(-np.arange(1.0, 5.0))
        with mock.patch.dict(os.environ, {"GB_TEMPER_ALL_RUNGS": knob}):
            table = move._vertical_block_table(
                sorter, buffer, _FakeScheduler(labels) if scheduler else None,
                np.array([-1.0]), np.array([0]), np.array([1]), np.array([2]))
        return table, buffer

    def test_on_every_rung_is_measured_in_one_call(self):
        (cols, carrier, occupied, cached, scorable, frozen, slot), buffer = self._table("1")
        self.assertEqual(cols.tolist(), [1 * self.NB + 2])
        self.assertEqual(carrier.tolist(), [[0, -1, -1, -1]])
        self.assertEqual(occupied.tolist(), [[True, True, False, False]])
        self.assertTrue(scorable.all())
        self.assertFalse(frozen.any())
        self.assertEqual(cached.tolist(), [[0.0, -2.0, -3.0, -4.0]])
        self.assertEqual(slot.tolist(), [[0, 1, 2, 3]])
        self.assertEqual(buffer.calls, 1)

    def test_off_only_the_picked_rung_counts(self):
        (_, carrier, occupied, _, scorable, _, _), buffer = self._table("0")
        self.assertEqual(occupied.tolist(), [[True, False, False, False]])
        self.assertEqual(scorable.tolist(), (carrier >= 0).tolist())
        self.assertEqual(buffer.calls, 0)

    def test_without_the_scheduler_there_are_no_slot_labels_to_measure_by(self):
        """Job 654: every block fell back to the inference. The real fit in
        tests/test_vertical_ladder_pass.py checks that a run passes the scheduler."""
        (_, _, _, _, scorable, _, _), buffer = self._table("1", scheduler=False)
        self.assertEqual(buffer.calls, 0)
        self.assertFalse(scorable[0, 1])


class _FakeBuffer:
    """A slot-scored ll, and NOTHING ELSE.

    ⚠ DELIBERATELY has no ``slot_specials`` / ``slot_active``. The real
    :class:`SubBandBuffer` has never had either -- they are
    :class:`BandScheduler` properties -- and the first version of this
    fake carried them anyway. Every test here passed while production
    raised ``AttributeError`` on its first call and fell back to the
    inference for 4,532 consecutive blocks on 6mo v9 job 654. A fake that
    is more capable than the real object tests nothing.
    """

    def __init__(self, lls):
        self._lls = np.asarray(lls, dtype=float)
        self.calls = 0

    def band_likelihoods(self, source_only=False, slots=None):
        assert source_only, "the gate's unit is -1/2<r|r>, i.e. source_only"
        self.calls += 1
        return self._lls[np.asarray(slots, dtype=np.int64)]


class _FakeScheduler:
    """Slot labels + the active mask -- where the real code reads them."""

    def __init__(self, specials, active=None):
        self.slot_specials = np.asarray(specials, dtype=np.int64)
        self.slot_active = (np.ones(len(specials), bool) if active is None
                            else np.asarray(active, bool))


class AllRungsAreMeasuredNotInferredTest(unittest.TestCase):
    """Every rung is priceable, so every rung can swap.

    USER RULING 2026-09-27: "all of the rungs should perform vertical
    tempering swaps everywhere that happens. The likelihood for non-active
    rows does not change so it does not need to persist, just needs one
    compute."

    The old code refused to measure and inferred the bare slab from a
    sole-occupant picked row, which priced empties only in columns that
    happened to carry one and dropped OCCUPIED-but-unpicked cells
    entirely -- 620.0 M of 875.0 M candidate pairs on 6mo job 650.
    """

    NB, NT, NW = 4, 3, 2

    def _setup(self, carrier, occupied):
        from lisatools.globalfit.moves.gbbands import pack_special_index
        cols = np.array([0 * self.NB + 1, 1 * self.NB + 2], dtype=np.int64)
        n_cols = len(cols)
        w = (cols // self.NB)[:, None]
        b = (cols % self.NB)[:, None]
        t = np.arange(self.NT)[None, :]
        spec = pack_special_index(t, w, b, self.NW).astype(np.int64).ravel()
        lls = -np.arange(1.0, spec.size + 1.0)          # distinct per slot
        return cols, np.asarray(carrier), np.asarray(occupied), spec, lls

    def test_every_resident_rung_becomes_scorable(self):
        from lisatools.globalfit.moves.gbspecialstretch import (
            _vert_all_rung_cached)
        carrier = np.array([[0, -1, -1], [-1, 1, -1]])     # one live each
        occupied = np.array([[True, False, True],          # incl. UNPICKED
                             [False, True, False]])
        cols, carrier, occupied, spec, lls = self._setup(carrier, occupied)
        buf, sch = _FakeBuffer(lls), _FakeScheduler(spec)
        cached, scor, _slotmap = _vert_all_rung_cached(
            cols, carrier, occupied, None, None, np.zeros(0), np.zeros(0),
            np.zeros(0), self.NB, np, buffer_obj=buf, scheduler=sch,
            nwalkers=self.NW)
        self.assertTrue(scor.all(), "a resident rung was left unpriceable")
        self.assertEqual(buf.calls, 1, "must be ONE compute for the block")

    def test_the_occupied_but_UNPICKED_bucket_is_now_priced(self):
        """The bucket that grows as the run converges: a cell holding
        sources whose rows have all frozen has no picked row."""
        from lisatools.globalfit.moves.gbspecialstretch import (
            _vert_all_rung_cached)
        carrier = np.array([[0, -1, -1], [-1, -1, -1]])
        occupied = np.array([[True, True, True], [True, True, True]])
        cols, carrier, occupied, spec, lls = self._setup(carrier, occupied)
        buf, sch = _FakeBuffer(lls), _FakeScheduler(spec)
        cached, scor, _slotmap = _vert_all_rung_cached(
            cols, carrier, occupied, None, None, np.zeros(0), np.zeros(0),
            np.zeros(0), self.NB, np, buffer_obj=buf, scheduler=sch,
            nwalkers=self.NW)
        self.assertTrue(scor.all())
        # the live rung keeps 0 (scored elsewhere from cell_ll_base+ll_ref);
        # every other rung carries its measured slab value
        self.assertTrue((cached[carrier < 0] != 0.0).all())

    def test_a_non_resident_rung_stays_unscorable(self):
        """Residency is required, not assumed."""
        from lisatools.globalfit.moves.gbspecialstretch import (
            _vert_all_rung_cached)
        carrier = np.array([[0, -1, -1], [-1, 1, -1]])
        occupied = np.array([[True, False, False], [False, True, False]])
        cols, carrier, occupied, spec, lls = self._setup(carrier, occupied)
        spec2 = spec.copy(); spec2[-1] = 10**9        # evict the last cell
        buf, sch = _FakeBuffer(lls), _FakeScheduler(spec2)
        cached, scor, _slotmap = _vert_all_rung_cached(
            cols, carrier, occupied, None, None, np.zeros(0), np.zeros(0),
            np.zeros(0), self.NB, np, buffer_obj=buf, scheduler=sch,
            nwalkers=self.NW)
        self.assertFalse(bool(scor.ravel()[-1]))

    def test_a_retired_slot_is_not_trusted(self):
        from lisatools.globalfit.moves.gbspecialstretch import (
            _vert_all_rung_cached)
        carrier = np.array([[0, -1, -1], [-1, 1, -1]])
        occupied = np.array([[True, False, False], [False, True, False]])
        cols, carrier, occupied, spec, lls = self._setup(carrier, occupied)
        act = np.ones(len(spec), bool); act[-1] = False
        buf, sch = _FakeBuffer(lls), _FakeScheduler(spec, active=act)
        cached, scor, _slotmap = _vert_all_rung_cached(
            cols, carrier, occupied, None, None, np.zeros(0), np.zeros(0),
            np.zeros(0), self.NB, np, buffer_obj=buf, scheduler=sch,
            nwalkers=self.NW)
        self.assertFalse(bool(scor.ravel()[-1]))

    def test_without_a_buffer_it_falls_back_to_the_old_inference(self):
        """The pre-2026-09-27 path stays reachable and still tested."""
        from lisatools.globalfit.moves.gbspecialstretch import (
            _vert_all_rung_cached)
        carrier = np.array([[0, -1, -1], [-1, 1, -1]])
        occupied = np.array([[True, False, False], [False, True, False]])
        cols, carrier, occupied, spec, lls = self._setup(carrier, occupied)
        cached, scor, _slotmap = _vert_all_rung_cached(
            cols, carrier, occupied, None, None, np.zeros(0), np.zeros(0),
            np.zeros(0), self.NB, np)
        # no vert_base -> nothing inferable -> only the live rungs score
        np.testing.assert_array_equal(scor, carrier >= 0)

    def test_a_scheduler_is_required_for_the_measured_path(self):
        """buffer_obj alone must NOT be treated as enough.

        Regression for job 654: the measured path was entered on
        ``buffer_obj`` alone, went looking for slot labels that only the
        scheduler has, and the blanket ``except`` converted the
        AttributeError into a silent reversion to the inference.
        """
        from lisatools.globalfit.moves.gbspecialstretch import (
            _vert_all_rung_cached)
        carrier = np.array([[0, -1, -1], [-1, 1, -1]])
        occupied = np.array([[True, True, True], [True, True, True]])
        cols, carrier, occupied, spec, lls = self._setup(carrier, occupied)
        buf = _FakeBuffer(lls)
        cached, scor, _slotmap = _vert_all_rung_cached(
            cols, carrier, occupied, None, None, np.zeros(0), np.zeros(0),
            np.zeros(0), self.NB, np, buffer_obj=buf, nwalkers=self.NW)
        self.assertEqual(buf.calls, 0, "measured without slot labels")
        np.testing.assert_array_equal(scor, carrier >= 0)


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
                ar_slot]

    def _rows(self):
        t_i = np.array([0, 1]); w_i = np.array([0, 1]); b_i = np.array([1, 2])
        base = np.array([-10.0, -20.0]); ll = np.array([1.0, 2.0])
        return t_i, w_i, b_i, base, ll

    def test_a_frozen_carrier_is_priced_at_its_freeze_time_value(self):
        ar = self._ar(); t_i, w_i, b_i, base, ll = self._rows()
        n = g._ar_freeze_rows(ar, np.array([0]), t_i, w_i, b_i, base, ll,
                              self.NB, np)
        self.assertEqual(n, 1)
        cols, carrier, occ, cached, scor, frozen, _slotmap = ar
        ll[0] += 100.0                      # the live array moves...
        L = g._vert_all_rung_L(carrier, cached, base, ll,
                               np.array([0]), np.array([0]), np,
                               frozen=frozen)
        self.assertAlmostEqual(float(L[0]), -9.0)   # ...the price does not

    def test_NEGATIVE_CONTROL_an_unfrozen_carrier_follows_the_live_value(self):
        ar = self._ar(); t_i, w_i, b_i, base, ll = self._rows()
        cols, carrier, occ, cached, scor, frozen, _slotmap = ar
        ll[0] += 100.0
        L = g._vert_all_rung_L(carrier, cached, base, ll,
                               np.array([0]), np.array([0]), np,
                               frozen=frozen)
        self.assertAlmostEqual(float(L[0]), 91.0)

    def test_the_freeze_value_equals_the_live_value_at_freeze_time(self):
        """Identity: freezing must not shift the price."""
        ar = self._ar(); t_i, w_i, b_i, base, ll = self._rows()
        cols, carrier, occ, cached, scor, frozen, _slotmap = ar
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


class BracketHandOverTest(unittest.TestCase):
    """:func:`_ar_move_cell_ll`, on the two cases that have been wrong before.

    Slot 0 holds the cell that opened as label X, slot 1 the one of Y; the two
    cells have swapped. tests/test_vertical_ladder_pass.py checks whole passes.
    """

    X, Y = 1000, 2000

    def _state(self):
        return {"spec": np.array([self.X, self.Y], dtype=np.int64),
                "ll0": np.array([-100.0, -300.0]), "led0": np.array([-10.0, -30.0]),
                "rep0": np.array([7, 9])}

    def _move(self, st, to, frm, relabel, labels):
        g._ar_move_cell_ll(st, np.array(to), np.array(frm), np.array(relabel), np.array(labels), np)
        return {k: v.tolist() for k, v in st.items()}

    def test_two_slots_trade_the_whole_bracket(self):
        """With ``spec`` alone the credit is short by the jump of the swap."""
        self.assertEqual(
            self._move(self._state(), [0, 1], [1, 0], [False, False], [self.Y, self.X]),
            {"spec": [self.Y, self.X], "ll0": [-300.0, -100.0], "led0": [-30.0, -10.0], "rep0": [9, 7]})

    def test_against_a_cell_without_a_slot_only_the_label_changes(self):
        """Its opening value is unknown: the slot keeps its own."""
        self.assertEqual(
            self._move(self._state(), [0], [0], [True], [3000]),
            {"spec": [3000, self.Y], "ll0": [-100.0, -300.0], "led0": [-10.0, -30.0], "rep0": [7, 9]})

    def test_a_missing_field_is_skipped(self):
        st = self._state()
        st.pop("rep0")
        self.assertEqual(self._move(st, [0, 1], [1, 0], [False, False], [self.Y, self.X])["spec"],
                         [self.Y, self.X])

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

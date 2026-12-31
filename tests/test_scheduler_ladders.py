"""``BandScheduler`` loads every ladder of a unit, also when the buffer is small.

A ladder is all rungs of one band of one walker. It is loaded and leaves as a whole, and the ladders
of a unit have different numbers of cells. So the next one may need more slots than one has left.
"""

import types
import unittest
from unittest import mock

import numpy as np

from lisatools.globalfit.moves import gbspecialstretch as gbs
from lisatools.globalfit.moves.gbbands import BandScheduler, pack_special_index, unpack_special_index
from tests import test_free_places


def _labels(rows):
    """One label per row, from the numbers of rows ``(rungs, walkers, bands)``."""
    t, w, b = np.nonzero(rows)
    return np.repeat(pack_special_index(t, w, b, rows.shape[1]), rows[t, w, b])


def _scheduler(rows, slots):
    return BandScheduler(_labels(rows), slots, cell_order="band", nwalkers=rows.shape[1])


def _narrow_first():
    """Three bands of one walker, with sources on 2, 2 and 3 rungs; the first has fewer sources."""
    rows = np.zeros((3, 1, 3), dtype=int)
    rows[:2, 0, 0], rows[:2, 0, 1], rows[:, 0, 2] = 1, 2, 1
    return rows


class EveryLadderTest(unittest.TestCase):

    def _run(self, rows, slots, pooled, rng):
        """The loop of ``_run_band_unit``: one row per free cell and round, then the next ladders.

        A row in ``pooled`` freezes its cell until nothing else can be done, as a source does that
        waits for its in-model block. Returns the scheduler and how often each cell was loaded.
        """
        s = _scheduler(rows, slots)
        frozen, loads = np.zeros(s.n_cells, dtype=bool), np.zeros(s.n_cells, dtype=int)
        loads[s.slot_cell] += 1
        sizes = (rows > 0).sum(axis=0)

        def advance(**kwargs):
            slot, new = s.advance(**kwargs)
            np.add.at(loads, s.slot_cell[slot], 1)
            np.testing.assert_array_equal(s.slot_specials[slot], new)
            self.assertTrue(s.slot_active[slot].all())
            if s.column_atomic:
                _, w, b = unpack_special_index(s.active_slot_specials, rows.shape[1])
                here = np.zeros_like(sizes)
                np.add.at(here, (w, b), 1)
                self.assertTrue(np.all((here == 0) | (here == sizes)), "a part of a ladder")
            return len(slot)

        for _ in range(100_000):
            if not s.any_active():
                break
            cell = s.slot_cell[s.slot_active]
            cell = cell[~frozen[cell] & (s.cell_run[cell] < s.cell_counts[cell])]
            if len(cell):
                s.record_picks(s.cell_specials[cell])
                frozen[cell] = rng.random(len(cell)) < pooled
            elif not advance(frozen_specials=s.cell_specials[frozen]):
                frozen[:] = False
                advance()
        self.assertFalse(s.any_active())
        return s, loads

    def test_every_row_is_tried_once(self):
        """Ladders with 0 to 6 cells; buffers from one ladder to all of them."""
        rng = np.random.default_rng(1)
        for trial in range(40):
            rows = rng.poisson(rng.choice([0.4, 1.0, 2.0]), (6, 2, 12))
            for slots in (6, 7, 11, 12, 18, 30, 6 * 2 * 12):
                s, loads = self._run(rows, slots, rng.choice([0.0, 0.4, 1.0]), rng)
                with self.subTest(trial=trial, slots=slots):
                    np.testing.assert_array_equal(s.cell_run, s.cell_counts)
                    np.testing.assert_array_equal(loads, 1)

    def test_a_ladder_that_does_not_fit_waits_for_more_room(self):
        s = _scheduler(_narrow_first(), 4)
        s.record_picks(s.slot_specials)
        self.assertEqual(len(s.advance()[0]), 0)             # two slots are free, three are needed
        self.assertEqual(s.slot_active.tolist(), [False, False, True, True])
        s.record_picks(s.active_slot_specials)
        slots, new = s.advance()
        self.assertEqual(slots.tolist(), [0, 1, 2])
        self.assertEqual(unpack_special_index(new, 1)[2].tolist(), [2, 2, 2])
        self.assertEqual(s.slot_active.tolist(), [True, True, True, False])

    def test_the_first_ladders_do_not_make_the_buffer_too_small(self):
        """The buffer has as many slots as the first ladders need: here two, and the last needs three."""
        s, loads = self._run(_narrow_first(), 3, 0.0, np.random.default_rng(0))
        np.testing.assert_array_equal(s.cell_run, s.cell_counts)

    def test_nothing_is_loaded_when_everything_fits(self):
        rng = np.random.default_rng(2)
        s = _scheduler(rng.poisson(1.0, (6, 2, 12)), 1000)
        self.assertEqual(s.n_slots, s.n_cells)
        while s.any_active():
            cell = s.slot_cell[s.slot_active]
            s.record_picks(s.cell_specials[cell[s.cell_run[cell] < s.cell_counts[cell]]])
            self.assertEqual(len(s.advance()[0]), 0)
        np.testing.assert_array_equal(s.slot_cell, np.arange(s.n_cells))


class ClosedPairsTest(unittest.TestCase):
    """The search repeats the moves without births and closes pairs of walker and band on the way."""

    def test_they_take_no_slots(self):
        rows = np.ones((3, 2, 6), dtype=int)
        closed = np.zeros((2, 6), dtype=bool)
        closed[:, :4] = True                                 # the bands that would be loaded first
        move = types.SimpleNamespace(
            search_mode=True, xp=np, name="in_model", _rj_band_shutoff_w=None, _group_shutoff_wb=closed)
        staged = gbs.GBSpecialBase._staged_specials(move, _labels(rows), 2)
        _, w, b = unpack_special_index(staged, 2)
        self.assertEqual(sorted(set(zip(w.tolist(), b.tolist()))), [(0, 4), (0, 5), (1, 4), (1, 5)])
        self.assertEqual(len(staged), 12)

    def test_a_unit_without_open_pairs_ends_at_once(self):
        move = types.SimpleNamespace(is_rj_prop=False, xp=np, _staged_specials=lambda labels, nwalkers: labels[:0])
        rows = types.SimpleNamespace(special_band_inds=_labels(np.ones((3, 1, 2), dtype=int)), nwalkers=1)
        with mock.patch.object(gbs, "BandScheduler", side_effect=AssertionError("nothing to load")):
            gbs.GBSpecialBase._run_band_unit(move, None, rows, rows, None, None, None, None)


class SmallBufferFitTest(test_free_places.FitTest):
    """The fit of ``test_free_places`` with many places: up to 40 cells per unit in 14 slots.

    ``test_every_place_is_tried_once`` is the one that matters here.
    """

    PLACES, ROWS = 40, 2


if __name__ == "__main__":
    unittest.main()

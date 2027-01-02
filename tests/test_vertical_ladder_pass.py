"""One vertical pass goes down the whole ladder, the hottest pair first.

The in-model swaps between temperatures used to take every second pair of
neighbouring rungs and to alternate between the two halves. A block of 25
repeats made one such sweep, always of the same half: no state of rung 2 or
hotter could reach the cold chain. Now every sweep takes the pairs
``(T-2, T-1), ..., (1, 2), (0, 1)`` in this order, each with the contents that
the pair before has left, as Eryn's ``temperature_swaps`` does.

``OrderTest``    one pass brings the hottest state to the cold chain; the order
                 of all others is the one of Eryn with the same random numbers.
``BalanceTest``  a pass leaves the joint distribution of the ladder unchanged
                 (all arrangements of a small ladder, enumerated).
``LedgerTest``   labels, ledgers, slots and brackets against a plain model that
                 swaps one pair after the other.
``UntriedPairsTest`` the warning about a pair that was never tried.
``FitTest``      after real blocks the credited likelihood is the one of the
                 residual.
``EmptyRungsFitTest`` the same with galactic binaries, where most rungs are
                 empty and have no place in the buffer.
"""

import itertools
import logging
import os
import re
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

from lisatools.globalfit.moves.gbbands import BandSorter, pack_special_index
from lisatools.globalfit.moves.gbspecialstretch import GBSpecialStretchMove

NW, NB = 2, 4            # walkers and bands of the made-up blocks


class _Sorter:
    """The label arrays of a source table with the real methods of BandSorter."""

    xp = np
    _deferred_labels = None
    begin_cell_label_window = BandSorter.begin_cell_label_window
    flush_cell_labels = BandSorter.flush_cell_labels
    relabel_cells_batch = BandSorter.relabel_cells_batch
    _defer_relabel = BandSorter._defer_relabel
    nwalkers = NW

    def __init__(self, t, w, b):
        self.temp_inds, self.walker_inds, self.band_inds = (np.array(a) for a in (t, w, b))
        self.special_band_inds = self.get_special_band_index(t, w, b)

    def get_special_band_index(self, t, w, b):
        return pack_special_index(t, w, b, self.nwalkers)


class _Rng:
    """Hands out given numbers instead of random ones."""

    def __init__(self, u):
        self.u = u

    def random(self, shape):
        assert self.u.shape == tuple(shape)
        return self.u


class _Block:
    """Up to eight ladders of one block, one per (walker, band).

    ``L`` is the total of every cell, ``(columns, rungs)``. ``picked`` cells
    have a row of the block, ``occupied`` ones hold sources (two each),
    ``resident`` ones have a buffer slot, ``known`` ones have a total, and the
    price of ``frozen`` ones comes from the cache, not from their row. Cells
    with a total but no slot are empty, and in each ladder all worth the same.
    Every ledger entry of a cell starts as a number of its own, so that it can
    be seen afterwards which cell is where.
    """

    def __init__(self, L, betas, picked=None, occupied=None, resident=None, known=None,
                 frozen=None):
        self.L = np.asarray(L, dtype=float)
        n, nt = self.shape = self.L.shape
        full = np.ones(self.shape, dtype=bool)
        self.picked, self.occupied, self.resident, self.known = (
            full.copy() if a is None else np.asarray(a, dtype=bool)
            for a in (picked, occupied, resident, known))
        self.cols = np.arange(n)
        self.w, self.b = self.cols // NB, self.cols % NB
        self.cell = np.arange(n * nt).reshape(self.shape)            # number of each cell
        self.label = pack_special_index(
            np.arange(nt)[None], self.w[:, None], self.b[:, None], NW)
        # the rows and slots in an order that has nothing to do with the rungs
        rng = np.random.default_rng(n * nt)
        c, t = np.argwhere(self.picked)[rng.permutation(int(self.picked.sum()))].T
        self.t_i, self.w_i, self.b_i = t.copy(), self.w[c], self.b[c]
        self.carrier = np.full(self.shape, -1)
        self.carrier[c, t] = np.arange(len(c))
        self.slot = np.full(self.shape, -1)
        self.slot[self.resident] = rng.permutation(int(self.resident.sum()))
        self.slots = self.slot[c, t]
        self.betas = np.broadcast_to(betas, (NB, nt)).copy()
        self.beta = self.betas[self.b_i, self.t_i]
        self.base = rng.normal(size=len(c))
        self.frozen = np.zeros(self.shape, dtype=bool) if frozen is None else frozen & self.picked
        # what is not to be read is far off
        self.ll_ref = self.L[c, t] - self.base + 1e3 * self.frozen[c, t]
        self.row_cell = self.cell[c, t]
        self.cached = np.where(self.picked & ~self.frozen, -1e3, self.L)
        without = self.known & ~self.resident
        assert not (without & self.occupied).any()
        self.bare = np.where(without.any(axis=1), self.L[np.arange(n), without.argmax(axis=1)], np.nan)
        assert (self.L == self.bare[:, None])[without].all()
        self.ledger = np.full((nt, NW, NB), -1.0)
        self.ledger[np.arange(nt)[None], self.w[:, None], self.b[:, None]] = self.cell
        self.prop = np.stack([self.ledger, 10 * self.ledger])
        self.acc = np.stack([self.ledger, 20 * self.ledger])
        n_slot = int(self.resident.sum())
        self.bracket = {k: np.zeros(n_slot) for k in ("ll0", "led0", "rep0")}
        self.bracket["spec"] = np.zeros(n_slot, dtype=np.int64)
        for k, f in (("ll0", 1), ("led0", 2), ("rep0", 3)):
            self.bracket[k][self.slot[self.resident]] = f * self.cell[self.resident]
        self.bracket["spec"][self.slot[self.resident]] = self.label[self.resident]
        c, t = np.argwhere(self.occupied).repeat(2, axis=0).T
        self.sorter = _Sorter(t, self.w[c], self.b[c])
        self.source_cell = self.cell[c, t]
        self.move = GBSpecialStretchMove.__new__(GBSpecialStretchMove)
        self.move.__dict__.update(
            _backend_name="lisatools_cpu", use_gpu=False, name="block", branch_name="gb",
            ntemps=nt, nwalkers=NW, num_bands=NB)
        self.census = self.move._vertical_census_new(nt)
        self.table = (self.cols, self.carrier, self.occupied.copy(), self.cached, self.known.copy(),
                      self.frozen.copy(), self.slot.copy(), self.bare)

    def sweep(self, u, window=False, swap_census=None):
        self.move._temper_rng = _Rng(np.asarray(u, dtype=float))
        if window:
            with mock.patch.dict(os.environ, {"GB_CELL_LABEL_DEFERRED": "1"}):
                self.sorter.begin_cell_label_window(self.label)
        n_acc = self.move._vertical_swap_sweep(
            self.sorter, self.betas, self.t_i, self.w_i, self.b_i, self.slots, self.beta,
            self.ll_ref, self.ledger, self.prop, self.acc, self.bracket, self.table,
            census=self.census, cell_ll_base=self.base, swap_census=swap_census)
        self.sorter.flush_cell_labels(close=True)
        self.move._vertical_census_flush(self.census)
        return n_acc

    def of(self, ledger):
        """The entries of a ledger, ``(columns, rungs)``."""
        return ledger[np.arange(self.shape[1])[None], self.w[:, None], self.b[:, None]]

    def cells(self):
        """The number of the cell that is on each rung now."""
        return (self.of(self.acc[1]) / 20).astype(int)

    def totals(self):
        """What the cell on each rung is worth now."""
        carrier, cached, frozen = (self.table[k] for k in (1, 3, 5))
        live = (carrier >= 0) & ~frozen
        return np.where(live, (self.base + self.ll_ref)[np.maximum(carrier, 0)], cached)

    def credits(self):
        """What each label is credited when the block is over (``_cell_ll_finalize``)."""
        slot = self.slot.ravel()[self.cells()]
        np.testing.assert_array_equal(self.bracket["spec"][slot[slot >= 0]], self.label[slot >= 0])
        return np.where(
            slot >= 0, self.bracket["led0"][slot] + (self.totals() - self.bracket["ll0"][slot]),
            self.of(self.ledger))


def _ladder(nt, ratio=1.7):
    return ratio ** -np.arange(nt)


class OrderTest(unittest.TestCase):

    def test_the_hottest_state_reaches_the_cold_chain_in_one_pass(self):
        """Every pair is accepted: the best state is on the hottest rung."""
        nt = 24
        block = _Block(np.arange(nt)[None], _ladder(nt))
        self.assertEqual(block.sweep(np.full((1, nt - 1), 0.999)), nt - 1)
        self.assertEqual(block.cells()[0].tolist(), [nt - 1, *range(nt - 1)])
        # its sources and its row have come along
        self.assertEqual(
            block.sorter.temp_inds[block.source_cell == nt - 1].tolist(), [0, 0])
        self.assertEqual(int(block.t_i[block.row_cell == nt - 1][0]), 0)

    def test_the_same_order_as_eryn_with_the_same_numbers(self):
        from eryn.moves.tempering import TemperatureControl

        rng = np.random.default_rng(4)
        for trial in range(40):
            nt = int(rng.integers(2, 12))
            betas, L = _ladder(nt), rng.normal(0, 2, (8, nt))
            u = rng.random((8, nt - 1))
            block = _Block(L, betas)
            block.sweep(u)
            # Eryn: one walker per column, the numbers handed out from the hottest pair down
            control = TemperatureControl(1, 8, betas=betas, permute=False)
            x = {"gb": (block.cell.T * 1.0).reshape(nt, 8, 1, 1).copy()}
            draws = [u[None, :, c] for c in range(nt - 2, -1, -1)]
            with mock.patch("numpy.random.uniform", lambda size: draws.pop(0)):
                x = control.temperature_swaps(
                    x, betas[:, None] * L.T, L.T.copy(), np.zeros((nt, 8)))[0]
            np.testing.assert_array_equal(block.cells(), x["gb"][:, :, 0, 0].T)
            np.testing.assert_array_equal(block.census["acc_by_rung"], control.swaps_accepted)

    def test_every_pair_is_proposed_once_per_pass(self):
        nt = 9
        block = _Block(np.random.default_rng(1).normal(size=(6, nt)), _ladder(nt))
        for n_pass in (1, 2, 3):
            block.census = block.move._vertical_census_new(nt)
            for _ in range(n_pass):
                block.sweep(np.random.default_rng(n_pass).random((6, nt - 1)))
            self.assertEqual(block.census["prop_by_rung"].tolist(), [6 * n_pass] * (nt - 1))
            by_band = block.census["prop_by_bandrung_dev"]
            np.testing.assert_array_equal(by_band, n_pass * np.outer([2, 2, 1, 1], np.ones(nt - 1)))
            self.assertEqual(int(block.census["acc_by_bandrung_dev"].sum()), block.census["accepted"])

    def test_the_pass_goes_on_below_a_pair_without_a_total(self):
        """Nothing passes the unknown cell, and below it the pass starts anew."""
        L = np.array([[0.0, 1.0, 2.0, 99.0, 4.0, 5.0]])
        known = np.array([[1, 1, 1, 0, 1, 1]])
        block = _Block(L, _ladder(6), known=known)
        self.assertEqual(block.sweep(np.full((1, 5), 0.999)), 3)
        self.assertEqual(block.cells()[0].tolist(), [2, 0, 1, 3, 5, 4])
        self.assertEqual(block.census["prop_by_rung"].tolist(), [1, 1, 0, 0, 1])
        self.assertEqual(block.census["unscorable"], 2)
        self.assertEqual(block.census["empty_pairs"], 0)

    def test_two_empty_cells_are_not_a_pair_and_do_not_stop_the_pass(self):
        """The state on rung 5 comes down through the empty rungs 4 to 2."""
        L = np.array([[1.0, 0.0, -9.0, -9.0, -9.0, 5.0, -9.0, -9.0]])
        occupied = np.array([[1, 1, 0, 0, 0, 1, 0, 0]])
        block = _Block(L, _ladder(8), occupied=occupied, picked=occupied)
        block.sweep(np.full((1, 7), 0.999))
        self.assertEqual(block.cells()[0].tolist(), [5, 0, 1, 2, 3, 4, 6, 7])
        # (6, 7) is empty against empty: neither proposed nor counted as unknown
        self.assertEqual(block.census["prop_by_rung"].tolist(), [1, 1, 1, 1, 1, 1, 0])
        self.assertEqual(int(block.census["prop_by_bandrung_dev"].sum()), 6)     # the ladder's counts
        self.assertEqual((block.census["unscorable"], block.census["empty_pairs"]), (0, 1))

    def test_the_cap_gate_can_only_refuse(self):
        """It is asked pair by pair and told what was accepted, for its census."""
        block, told = _Block(np.arange(5.0)[None], _ladder(5)), []
        block.move._swap_cap_ok = lambda census, t_h, w_h, t_c, w_c, b: t_c != 1
        block.move._cap_swap_apply = (
            lambda census, t_h, w_h, t_c, w_c, b, accepted: told.append((int(t_c[0]), bool(accepted[0]))))
        self.assertEqual(block.sweep(np.full((1, 4), 0.999), swap_census="census"), 3)
        self.assertEqual(block.cells()[0].tolist(), [1, 0, 4, 2, 3])
        self.assertEqual(told, [(3, True), (2, True), (1, False), (0, True)])
        self.assertEqual(block.census["cap_vetoed"], 1)

    def test_columns_do_not_mix(self):
        rng = np.random.default_rng(8)
        block = _Block(rng.normal(0, 5, (8, 6)), _ladder(6))
        self.assertGreater(block.sweep(rng.random((8, 5))), 10)
        np.testing.assert_array_equal(block.cells() // 6, np.arange(8)[:, None].repeat(6, 1))

    def test_a_sweep_needs_the_total_of_the_whole_cell(self):
        block = _Block(np.zeros((1, 3)), _ladder(3))
        block.base = None
        with self.assertRaisesRegex(ValueError, "cell_ll_base"):
            block.sweep(np.zeros((1, 2)))


class BalanceTest(unittest.TestCase):
    """All arrangements of the cells of one ladder and all ways through a pass."""

    def _transitions(self, L, occupied, betas):
        nt = len(L)
        states = list(itertools.permutations(range(nt)))
        P = np.zeros((len(states), len(states)))
        for i, state in enumerate(states):
            for wanted in itertools.product((False, True), repeat=nt - 1):
                # the textbook probabilities along this way; numbers just below and
                # just above them, so that a wrong threshold shows
                here, prob, u = list(state), 1.0, np.zeros((1, nt - 1))
                for c in range(nt - 2, -1, -1):
                    real = occupied[here[c]] or occupied[here[c + 1]]
                    p = min(1.0, np.exp(
                        (betas[c] - betas[c + 1]) * (L[here[c + 1]] - L[here[c]]))) if real else 0.0
                    prob *= p if wanted[c] else 1.0 - p
                    u[0, c] = min(p * (1 - 1e-9) if wanted[c] else p * (1 + 1e-9), 1.0)
                    if wanted[c]:
                        here[c], here[c + 1] = here[c + 1], here[c]
                if prob == 0.0:
                    continue
                order = list(state)
                block = _Block([[L[k] for k in order]], betas, picked=[[occupied[k] for k in order]],
                               occupied=[[occupied[k] for k in order]])
                block.sweep(np.where(u == 0.0, 1e-300, u))
                after = tuple(order[k] for k in block.cells()[0])
                self.assertEqual(after, tuple(here))
                P[i, states.index(after)] += prob
        weight = np.array([np.exp(sum(b * L[k] for b, k in zip(betas, s))) for s in states])
        return P, weight / weight.sum()

    def test_a_pass_keeps_the_joint_distribution(self):
        cases = {"all occupied": ([0.3, -1.1, 0.9, 2.0], [1, 1, 1, 1]),
                 "two empty": ([0.3, -1.1, -1.1, 2.0], [1, 0, 0, 1])}
        for name, (L, occupied) in cases.items():
            with self.subTest(name):
                P, weight = self._transitions(L, occupied, _ladder(4))
                np.testing.assert_allclose(P.sum(axis=1), 1.0, atol=1e-12)
                np.testing.assert_allclose(weight @ P, weight, atol=1e-12)
                # not a trivial statement: from most arrangements there are several ways
                self.assertGreater((P > 1e-6).sum(axis=1).mean(), 2)

    def test_one_pair_is_in_detailed_balance(self):
        P, weight = self._transitions([0.4, -0.8], [1, 1], _ladder(2))
        flow = weight[:, None] * P
        self.assertGreater(flow[0, 1], 0.0)
        np.testing.assert_allclose(flow, flow.T, atol=1e-14)


class LedgerTest(unittest.TestCase):
    """Random blocks with picked, unpicked, frozen, empty and absent cells."""

    @staticmethod
    def _random_block(rng):
        n, nt = int(rng.integers(1, 9)), int(rng.integers(2, 10))
        occupied = rng.random((n, nt)) < 0.6
        picked = occupied & (rng.random((n, nt)) < 0.7)
        picked[0, 0] = occupied[0, 0] = True
        resident = picked | (rng.random((n, nt)) < np.where(occupied, 0.8, 0.4))
        # without a slot an occupied cell has no total, an empty one mostly
        known = resident | (~occupied & (rng.random((n, nt)) < 0.8))
        L = np.where(occupied, rng.normal(0, 2, (n, nt)), rng.normal(0, 2, (n, 1)))
        return _Block(L, _ladder(nt), picked, occupied, resident, known,
                      frozen=rng.random((n, nt)) < 0.2)

    def _reference(self, block, u):
        """The same pass, pair by pair on lists: the cell on each rung, and how
        often a cell without a slot was swapped."""
        cells, without = block.cell.copy(), 0
        flat = {k: getattr(block, k).ravel() for k in ("L", "occupied", "resident", "known")}
        for col, row in enumerate(cells):
            for c in range(block.shape[1] - 2, -1, -1):
                hot, cold = row[c + 1], row[c]
                if not (flat["occupied"][hot] or flat["occupied"][cold]):
                    continue
                if not (flat["known"][hot] and flat["known"][cold]):
                    continue
                db = block.betas[block.b[col], c] - block.betas[block.b[col], c + 1]
                if db * (flat["L"][hot] - flat["L"][cold]) < np.log(u[col, c]):
                    continue
                row[c], row[c + 1] = hot, cold
                without += not (flat["resident"][hot] and flat["resident"][cold])
        return cells, without

    def test_everything_follows_the_cells(self):
        rng = np.random.default_rng(12)
        accepted = without = 0
        for trial in range(300):
            block = self._random_block(rng)
            n, nt = block.shape
            u, slot = rng.random((n, nt - 1)), block.slot.ravel().copy()
            cells, more = self._reference(block, u)
            accepted += block.sweep(u, window=bool(trial % 2))
            without += more
            t = np.broadcast_to(np.arange(nt), (n, nt))

            np.testing.assert_array_equal(block.of(block.prop[1]), 10 * cells)
            np.testing.assert_array_equal(block.of(block.acc[1]), 20 * cells)
            # the counts of births and deaths stay with the label
            np.testing.assert_array_equal(block.of(block.prop[0]), block.cell)
            # sources and rows: the labels of the rung where their cell is
            where = np.empty(n * nt, dtype=int)
            where[cells.ravel()] = t.ravel()
            np.testing.assert_array_equal(block.sorter.temp_inds, where[block.source_cell])
            np.testing.assert_array_equal(
                block.sorter.special_band_inds,
                block.label.ravel()[block.source_cell // nt * nt + where[block.source_cell]])
            np.testing.assert_array_equal(block.t_i, where[block.row_cell])
            np.testing.assert_array_equal(block.beta, block.betas[block.b_i, block.t_i])
            # the table of the block
            _, carrier, occ, cached, scorable, frozen, ar_slot, _ = block.table
            np.testing.assert_array_equal(carrier >= 0, block.picked.ravel()[cells])
            np.testing.assert_array_equal(block.row_cell[carrier[carrier >= 0]], cells[carrier >= 0])
            np.testing.assert_array_equal(occ, block.occupied.ravel()[cells])
            np.testing.assert_array_equal(scorable, block.known.ravel()[cells])
            np.testing.assert_array_equal(ar_slot, slot[cells])
            np.testing.assert_array_equal(frozen, block.frozen.ravel()[cells])
            off = (carrier < 0) | frozen
            np.testing.assert_array_equal(cached[off], block.L.ravel()[cells][off])
            # every slot claims the label of its cell, with the opening values of that
            # label: its bracket, or the empty cell and the credit if it had no slot
            here, had = slot[cells], block.resident
            opened = {key: np.where(had, factor * block.cell, other) for key, factor, other in (
                ("ll0", 1, block.bare[:, None]), ("led0", 2, block.cell))}
            has = here >= 0
            np.testing.assert_array_equal(block.bracket["spec"][here[has]], block.label[has])
            for key, value in opened.items():
                np.testing.assert_array_equal(block.bracket[key][here[has]], value[has])
            # the count of repeats travels with the cell, and so does its opening value
            np.testing.assert_array_equal(block.bracket["rep0"][here[has]], 3 * cells[has])
            # a label left without a slot is credited at once
            left = ~has & (cells != block.cell)
            np.testing.assert_allclose(
                block.of(block.ledger)[left],
                (opened["led0"] + block.bare[:, None] - opened["ll0"])[left], atol=1e-12)
            # the others what the steps of their new cell add up to (cell + cell - 2 * cell)
            moved = has & (cells != block.cell)
            np.testing.assert_allclose(
                block.of(block.ledger)[moved], (opened["led0"] - opened["ll0"])[moved], atol=1e-12)
            stay = cells == block.cell
            np.testing.assert_array_equal(block.of(block.ledger)[stay], cells[stay])
        self.assertGreater(accepted, 1000)
        self.assertGreater(without, 300)

    def _open(self, block, rng):
        """The brackets as ``_cell_ll_open`` leaves them, with random credits so far."""
        led = rng.normal(size=block.shape)
        block.ledger[np.arange(block.shape[1])[None], block.w[:, None], block.b[:, None]] = led
        for key, value in (("ll0", block.totals()), ("led0", led)):
            block.bracket[key][block.slot[block.resident]] = value[block.resident]
        return led - block.totals()

    def _step(self, block, change):
        """Accepted in-model steps: they change the totals of the rows, and are booked."""
        block.ll_ref += change
        block.ledger[block.t_i, block.w_i, block.b_i] += change

    def _assert_credits(self, block, opened):
        """A label is credited what it is worth now minus what it was worth at the
        opening: the jumps of the swaps, whatever has passed through it, and the
        steps of the rows between the passes. The sum of steps and jumps in the ledger
        is the same, so the comparison of the two (``[GB_CELL_LL]``) is silent."""
        known = block.table[4]
        np.testing.assert_allclose(block.of(block.ledger)[known], block.credits()[known], atol=1e-11)
        np.testing.assert_allclose(block.credits()[known], (opened + block.totals())[known], atol=1e-11)

    def test_the_credit_of_a_label_is_what_the_label_is_worth(self):
        rng, accepted, back = np.random.default_rng(2), 0, 0
        for trial in range(100):
            block = self._random_block(rng)
            opened, empty = self._open(block, rng), ~block.occupied
            for n_pass in range(4):
                accepted += block.sweep(rng.random((block.shape[0], block.shape[1] - 1)))
                self._assert_credits(block, opened)
                was, empty = empty, ~block.table[2]
                back += int((was & ~empty).sum())
                self._step(block, np.where(block.frozen.ravel()[block.row_cell], 0.0,
                                           rng.normal(0, 1, len(block.ll_ref))))
            self._assert_credits(block, opened)
        self.assertGreater(accepted, 1000)
        self.assertGreater(back, 300)              # empty rungs that got a source

    def test_the_ways_past_an_empty_rung_without_a_slot(self):
        """``o`` a picked cell, ``.`` an empty one without a slot; totals from cold to
        hot, the empty cell is worth 0."""
        cases = {
            "occupied above empty": (".o", [0, 3], [1, 0], (1, 0)),
            "empty above occupied": ("o.", [-3, 0], [1, 0], (1, 0)),
            "occupied above empty, a bad fit stays": (".o", [0, -90], [0, 1], (0, 0)),
            "empty with empty": ("o..", [3, 0, 0], [0, 1, 2], (0, 1)),
            "past two empty rungs": ("o..o", [1, 0, 0, 5], [3, 0, 1, 2], (3, 0)),
            "past two empty rungs to the cold chain": ("...o", [0, 0, 0, 5], [3, 0, 1, 2], (3, 0)),
        }
        for name, (ladder, L, after, (accepted, nothing)) in cases.items():
            with self.subTest(name):
                full = np.array([[c == "o" for c in ladder]])
                nt = len(L)
                block = _Block([L], _ladder(nt), full, full, full, np.ones((1, nt), dtype=bool))
                opened = self._open(block, np.random.default_rng(1))
                self.assertEqual(block.sweep(np.full((1, nt - 1), 0.4)), accepted)
                self.assertEqual(block.cells()[0].tolist(), after)
                self.assertEqual((block.census["empty_pairs"], block.census["unscorable"]), (nothing, 0))
                self._assert_credits(block, opened)

    def test_a_rung_that_becomes_empty_and_is_filled_again(self):
        """The state comes from rung 2 to the cold chain, gets worse there in the
        repeats, and goes back up: both labels are credited what they are worth."""
        full = np.array([[False, False, True]])
        block = _Block([[0.0, 0.0, 4.0]], _ladder(3), full, full, full, np.ones((1, 3), dtype=bool))
        opened = self._open(block, np.random.default_rng(1))
        for step, rung in ((0.0, 0), (-9.0, 1), (0.0, 2), (12.0, 0)):
            self._step(block, step)
            block.sweep(np.full((1, 2), 0.5))
            self.assertEqual(int(block.t_i[0]), rung)
            self.assertEqual(block.table[2][0].tolist(), [t == rung for t in range(3)])
            self._assert_credits(block, opened)


class UntriedPairsTest(unittest.TestCase):
    """The move says so when no swap was tried between two temperatures."""

    LOG = "lisatools.globalfit.moves.gbspecialstretch"

    def setUp(self):
        self.move = GBSpecialStretchMove.__new__(GBSpecialStretchMove)
        self.move.__dict__.update(_backend_name="lisatools_cpu", name="in_model",
                                  gf_stage_name="full_pe")

    def _wanted(self, occupied, all_rungs="1"):
        census = self.move._vertical_census_new(5)
        with mock.patch.dict(os.environ, {"GB_TEMPER_ALL_RUNGS": all_rungs}):
            self.move._vertical_note_wanted(census, np.array(occupied, dtype=bool))
        self.move._vertical_ladder_bank(census)
        return self.move._vert_ladder_wanted

    def test_a_pair_has_something_to_swap_with_a_source_on_either_side(self):
        occupied = [[1, 0, 0, 0, 1], [1, 1, 0, 0, 0]]
        self.assertEqual(self._wanted(occupied).tolist(), [2, 1, 0, 1])
        self.assertEqual(self._wanted(occupied).tolist(), [4, 2, 0, 2])      # the next block
        self.move._vertical_ladder_reset()
        self.assertEqual(self._wanted(occupied, all_rungs="0").tolist(), [1, 0, 0, 0])

    def test_a_source_that_has_gone_up_before_leaves_nothing_to_try(self):
        """The bad state of rung 2 goes to rung 3 first. The pair (1, 2) is then
        empty on both sides in the first ladder; in the second, where its
        likelihood is not known, it was left out and is still wanted."""
        occupied = np.array([[0, 0, 1, 0], [0, 0, 1, 0]], dtype=bool)
        known = np.array([[1, 1, 1, 1], [1, 0, 1, 1]], dtype=bool)
        L = np.where(occupied, [[-50.0], [30.0]], 0.0)
        block = _Block(L, _ladder(4), occupied, occupied, occupied, known)
        with mock.patch.dict(os.environ, {"GB_TEMPER_ALL_RUNGS": "1"}):
            block.move._vertical_note_wanted(block.census, block.table[2])
        block.sweep(np.full((2, 3), 0.5))
        self.assertEqual(block.table[2].tolist(), [[False, False, False, True], [False, False, True, False]])
        block.move._vertical_ladder_bank(block.census)
        self.assertEqual(block.move._vert_ladder_wanted.tolist(), [0, 1, 2])
        self.assertEqual(block.census["prop_by_rung"].tolist(), [0, 0, 2])

    def test_the_old_sweep_would_have_been_reported(self):
        tried = np.array([[7, 0, 5, 0], [2, 0, 0, 0]])
        with self.assertLogs(self.LOG, level="WARNING") as cm:
            self.move._warn_untried_pairs(np.array([3, 3, 3, 3]), tried)
        self.assertIn("stage full_pe: no swap was tried in this propose between the "
                      "temperatures 1-2, 3-4, although there were sources to swap in 3/3 ladders",
                      cm.output[0])

    def test_once_per_stage(self):
        wanted, tried = np.array([1]), np.zeros((4, 1))
        with self.assertLogs(self.LOG, level="WARNING") as cm:
            for stage in ("gb_search_1", "gb_search_1", "full_pe", "full_pe"):
                self.move.gf_stage_name = stage
                self.move._warn_untried_pairs(wanted, tried)
        self.assertEqual(["gb_search_1" in m for m in cm.output], [True, False])

    def test_silent_when_there_is_nothing_to_say(self):
        with self.assertNoLogs(self.LOG, level="WARNING"):
            self.move._warn_untried_pairs(np.array([3, 0]), np.array([[1, 0]]))
            self.move._warn_untried_pairs(None, np.zeros((1, 2)))        # no vertical swaps at all


class FitTest(unittest.TestCase):
    """A 2.5 day synthetic fit of four known binaries, two of them in one band.

    Their move swaps by permuted walkers as a rule. Here it takes the vertical
    pass instead, with the settings of the long runs for the galactic binaries.
    """

    NTEMPS = 5

    @classmethod
    def setUpClass(cls):
        import h5py

        from lisatools.globalfit.stock import erebor
        from lisatools.globalfit.stock.erebor.transforms import (
            McDistFdotAstroQuad, gb_amp_from_dist)

        f0 = np.array([1.2, 1.21, 1.5, 1.8]) * 1e-3
        d, mc, n = np.array([0.05, 0.05, 0.08, 0.1]), np.full(4, 0.4), 4
        catalogue = dict(
            Amplitude=gb_amp_from_dist(f0, mc, d), GW22FrequencySSBFrame=f0,
            GW22FrequencyDerivativeSourceFrame=McDistFdotAstroQuad()(d, f0, mc, np.zeros(n))[2],
            ChirpMassSSBFrame=mc, LuminosityDistance=d * 1e-3, TrueAnomaly=np.linspace(1, 4, n),
            InclinationAngle=np.linspace(1, 2, n), PolarisationAngle=np.linspace(0.6, 2.2, n),
            RightAscension=np.linspace(0.5, 5, n), Declination=np.linspace(-0.8, 0.8, n))
        env = dict(
            VGB_START_FACTOR="0", VGB_INMODEL_PROPOSAL="observable", VGB_INMODEL_OBSERVABLE_EIGEN="axis",
            SIGHET_INFOMAT_ENGINE="lookup", VGB_TEMPER_VERTICAL="1", VGB_RUN_FANCY_TEMPERING="0",
            GB_TEMPER_ALL_RUNGS="1", GB_TEMPER_VERTICAL_AT_REFIT="1", GB_SIGHET_REFRESH_EVERY="25",
            VGB_TEMPER_CELL_ORDER="band")
        cls.lines, handler = [], logging.Handler(level=logging.INFO)
        handler.emit = lambda record: cls.lines.append((record.levelname, record.getMessage()))
        name = "lisatools.globalfit.moves.gbspecialstretch"
        with tempfile.TemporaryDirectory() as root, mock.patch.dict(os.environ, env), \
                mock.patch("lisatools.detector.LINEAR_INTERP_TIMESTEP", 600.0):        # memory
            os.makedirs(os.path.join(root, "catalogues"))
            with h5py.File(os.path.join(
                    root, "catalogues", "vgb_cat_mojito_lite_processed.hdf5"), "w") as f:
                for key, value in catalogue.items():
                    f[f"Binaries/{key}"] = value
            fit = erebor.vgb_lite(data_mode="synthetic", mojito_data_path=root,
                                  file_store_dir=os.path.join(root, "out") + os.sep)
            g, vgb = fit.general, fit.vgb
            g.nf, g.nt, g.dt, g.min_freq, g.max_freq = 720, 60, 5.0, 7e-4, 2.4e-3
            g.nwalkers, g.num_iterations, g.random_seed = 2, 6, 3
            vgb.chirp_mass_basis, vgb.ntemps = True, cls.NTEMPS
            vgb.betas = 0.8 ** np.arange(cls.NTEMPS)
            vgb.num_repeat_proposals, vgb.fdot_astro_ratio_max = 60, 6.0e4
            vgb.sighet_ref_build = vgb.sighet_anchor_engine = "lookup"
            fit.build()
            log = logging.getLogger(name)
            log.addHandler(handler)
            cls.addClassCleanup(log.removeHandler, handler)
            cls.addClassCleanup(log.setLevel, log.level)
            log.setLevel(logging.INFO)
            cls.credited, cls.direct = [], []
            for model, state in fit.sample(store=False):
                cls.credited.append(np.array(state.log_like).ravel())
                cls.direct.append(np.array(model.analysis_container_arr.likelihood()).ravel())
            cls.band_info = {k: np.array(v) for k, v in state.sub_states["vgb"].band_info.items()
                             if k.startswith("band_swaps")}

    def test_the_credited_likelihood_is_the_one_of_the_residual(self):
        """A state that is credited to the wrong rung, or without the jump of its
        swap, shows up as a difference; from 1e-4 on the move warns and starts
        again from the residual."""
        for sign in ("drift", "measurement unavailable", "no swap was tried"):
            self.assertEqual([m for level, m in self.lines if level == "WARNING" and sign in m], [])
        np.testing.assert_allclose(self.credited, self.direct, rtol=0, atol=1e-6)
        self.assertGreater(np.ptp(np.array(self.credited)), 1.0)

    def test_every_pair_was_tried_in_every_block(self):
        census = [m for _, m in self.lines if m.startswith("[GB_VERT")]
        self.assertGreater(len(census), 6)
        for line in census:
            self.assertIn("(3 sweep(s))", line)              # at opening and after 25 and 50 repeats
            self.assertIn("ALL-RUNGS on, 0 pair(s) dropped as unpriceable", line)
            pairs = [p.split(": ") for p in line.split("per rung pair -- ")[1].split("; ")]
            self.assertEqual([p[0] for p in pairs], [f"T{i}-T{i + 1}" for i in range(self.NTEMPS - 1)])
            self.assertEqual(len({p[1].split("/")[1] for p in pairs}), 1, line)
        total = [sum(int(m.split(f"{word} ")[1].split()[0]) for m in census)
                 for word in ("proposed", "accepted")]
        self.assertGreater(total[1], 50)
        # and the store has them all
        self.assertEqual([int(self.band_info[f"band_swaps_{word}"].sum())
                          for word in ("proposed", "accepted")], total)


class EmptyRungsFitTest(unittest.TestCase):
    """Four days of galactic binaries with the in-model move and the one that
    proposes deaths and then runs its in-model blocks in batches; no births.
    The wrong binary dies in it, and the batch then has other buffer slots than
    the cells of the unit.

    Two walkers and six temperatures. Only some rungs start with a source, and
    the move gives a buffer slot only to those. The others are empty and have
    none, as everywhere in the search of the long runs. After three iterations
    the run is started again from its store.
    """

    NTEMPS, F0 = 6, (7.42, 7.425, 7.62)            # mHz; the first two share a band

    #: rungs with each of the three binaries, and with one that is not in the data,
    #: at the start, per walker
    START = ([(), (), (4,), (0,)],                 # the cold chain lacks the third, and holds the wrong one
             [(3, 4), (0, 3, 4), (0,), ()])        # and here it lacks the first one
    WRONG = 7.46

    @classmethod
    def setUpClass(cls):
        from lisatools.globalfit import run
        from lisatools.globalfit.moves import gbspecialstretch as gbs
        from lisatools.globalfit.stock.erebor.transforms import make_gb_transform_container

        env = dict(
            GB_TEMPER_VERTICAL="1", GB_TEMPER_ALL_RUNGS="1", GB_TEMPER_VERTICAL_AT_REFIT="1",
            GB_SIGHET_REFRESH_EVERY="25", GB_TEMPER_CELL_ORDER="band", GB_RUN_FANCY_TEMPERING="0",
            GB_START_FACTOR="0", GB_INMODEL_PROPOSAL="observable", GB_INMODEL_OBSERVABLE_EIGEN="axis",
            GB_CHOL_CACHE="1", SIGHET_INFOMAT="1", SIGHET_INFOMAT_ENGINE="lookup",
            GB_RJ_FLIP_FRACTION="1")                                   # every death is proposed
        cls.transform = make_gb_transform_container(
            use_chirp_mass=True, use_fdot_astro=True, use_distance=True)
        x = dict(dist=[1.0, 1.2, 1.1, 1.0], f0=[*cls.F0, cls.WRONG], Mc=[0.3] * 4, phi0=[1.0, 2.0, 3.0, 4.0],
                 cos_iota=[0.5, -0.3, 0.8, 0.0], psi=[0.7, 1.4, 2.1, 0.3], alpha=[2.1, 4.0, 5.5, 1.0],
                 sin_delta=[0.3, -0.5, 0.1, 0.6], fdot_astro_ratio=[0.0] * 4)
        cls.x = np.array([x[name] for name in cls.transform.input_basis]).T
        cls.cold, cls.windows, cls.lines, handler = [], [], [], logging.Handler(level=logging.INFO)
        handler.emit = lambda record: cls.lines.append((record.levelname, record.getMessage()))
        log = logging.getLogger("lisatools.globalfit.moves.gbspecialstretch")
        log.addHandler(handler)
        cls.addClassCleanup(log.removeHandler, handler)
        cls.addClassCleanup(log.setLevel, log.level)
        head = next(c for c in vars(run).values() if isinstance(c, type) and "load_info" in vars(c))
        load, sweep = head.load_info, gbs.GBSpecialBase._vertical_swap_sweep

        def load_info(self, *args, **kwargs):
            state = load(self, *args, **kwargs)
            if cls.began:                              # the second start
                return state
            branch = state.sub_states["gb"].branch
            branch.inds[:] = False
            for w, rungs in enumerate(cls.START):
                for leaf, where in enumerate(rungs):
                    branch.coords[:, w, leaf] = cls.x[leaf]
                    branch.inds[list(where), w, leaf] = True
            state.branches["gb"].coords[0], state.branches["gb"].inds[0] = branch.coords[0], branch.inds[0]
            return state

        def checked_sweep(self, *args, **kwargs):
            """What the buffer noted when it filled a slot, against the residual of the walker now."""
            buffer, table = sys._getframe(2).f_locals["buffer_obj"], args[-1]
            slots, parent = args[5][table[1].max(axis=1)], buffer.parent_acs
            window = parent.data_shaped_view()[buffer._get_fill_buffer_ind_map(parent, slots)]
            n, nc = window.shape[:2]
            window, weight = window.reshape(n, nc, -1), np.asarray(buffer.psd_buffer)[slots]
            cls.windows += zip(table[7], -2.0 * buffer.settings.differential_component * np.einsum(
                "bik,bijk,bjk->b", window, weight.reshape(n, nc, nc, -1), window))
            return sweep(self, *args, **kwargs)

        def first_ladder(self, model, state):
            """Notes the ladder that a process begins with."""
            iterations = 1 if cls.began.get(3, {}).get("end") else 3
            cls.began.setdefault(iterations, {}).setdefault("start", cls._ladder(state))
            return dispatch(self, model, state)

        dispatch = gbs.GBSpecialBase._propose_dispatch
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        with mock.patch.dict(os.environ, env), \
                mock.patch("lisatools.detector.LINEAR_INTERP_TIMESTEP", 600.0), \
                mock.patch.object(head, "load_info", load_info), \
                mock.patch.object(gbs.GBSpecialBase, "_vertical_swap_sweep", checked_sweep):
            cls.began = {}
            with mock.patch.object(gbs.GBSpecialBase, "_propose_dispatch", first_ladder):
                for iterations in (3, 1):
                    fit = cls._fit(folder.name)
                    log.setLevel(logging.INFO)
                    for model, state in fit.sample(iterations=iterations, store=True):
                        if not cls.cold:               # with three binaries it can stay as it is, by chance
                            state.sub_states["gb"].band_info["band_temps"][:, 1:] *= 0.99
                        branch = state.branches["gb"]
                        cls.cold.append([np.sort(np.array(f0[alive])) for f0, alive in zip(
                            branch.coords[0][..., 1], branch.inds[0])])
                    cls.began[iterations]["end"] = cls._ladder(state)

    @staticmethod
    def _ladder(state):
        info = state.sub_states["gb"].band_info
        return np.array(info["band_temps"]), np.array(info["band_ladder_clock"])

    @classmethod
    def _fit(cls, folder):
        from lisatools.globalfit.moves import Move
        from lisatools.globalfit.recipe import Recipe, Stage
        from lisatools.globalfit.stock import erebor
        from lisatools.globalfit.stock.erebor.gb import build_gb_wdm_comp, build_sighet_engine

        fit = erebor.gb_no_fg(data_mode="synthetic", file_store_dir=folder + os.sep, make_diagnostic_plots=False)
        g, gb = fit.general, fit.gb
        g.nf, g.nt, g.dt = 180, 96, 20.0
        layer = 1 / (2 * g.nf * g.dt)
        g.min_freq, g.max_freq = 50 * layer * 1.0001, 58 * layer * 0.9999
        gb.min_freq, gb.max_freq = 52 * layer, 56 * layer
        g.gb_injection_params = np.asarray(cls.transform.both_transforms(cls.x[:-1]))
        g.fixed_psd_params, g.edge_crop_wavelets = [15e-12, 3e-15], 10
        g.nwalkers, g.random_seed = 2, 1
        gb.mode, gb.search_in_model, gb.search_prior_removal, gb.search_rj_replace = "search", True, True, False
        gb.ntemps, gb.betas = cls.NTEMPS, 0.6 ** np.arange(cls.NTEMPS)
        gb.nleaves_max, gb.num_repeat_proposals, gb.n_subbands = 4, 60, 256
        gb.likelihood = gb.sighet_ref_build = gb.sighet_anchor_engine = "lookup"
        gb.sighet_inmodel = True
        fit.recipe = Recipe([Stage(name="gb_pe", kind="pe", moves=[
            Move("in_model", branch="gb"), Move("rj_prior_removal", branch="gb")])])
        fit.build()
        info = fit.source_info["gb"]
        info.gb_wdm_comp = build_sighet_engine(
            info, build_gb_wdm_comp(info, fit.general_info, branch="gb"), branch="gb")
        return fit

    def test_sources_get_past_empty_rungs_to_the_cold_chain(self):
        """The first walker's cold chain gets the binary that began on rung 4, the
        second one's that from rung 3, past three and two empty rungs. The wrong
        one goes up at once: the empty cell of rung 1, without a slot, is better."""
        np.testing.assert_allclose(self.cold[0][0], self.F0[2:], atol=1.5e-3)
        self.assertLess(np.abs(self.cold[-1][0] - self.F0[2]).min(), 1.5e-3)
        np.testing.assert_allclose(self.cold[-1][1], self.F0, atol=1.5e-3)
        census = [m for _, m in self.lines if m.startswith("[GB_VERT")]
        for move in ("in_model", "rj_prior_removal"):
            self.assertGreater(sum(m.startswith(f"[GB_VERT {move}]") for m in census), 6)
        for line in census:
            self.assertIn("ALL-RUNGS on, 0 pair(s) dropped as unpriceable", line)
        self.assertGreater(sum(int(re.search(r"(\d+) of two empty cells", m)[1]) for m in census), 20)

    def test_what_is_credited_is_the_change_of_the_residual(self):
        """Per band unit, summed over the cold chains. A label that is left with an
        empty cell without a slot would otherwise keep the credit of its source."""
        gaps = [float(re.search(r"discrepancy mean \S+ max (\S+)", m)[1])
                for _, m in self.lines if "[GB_ORTHO_LL" in m]
        self.assertGreater(len(gaps), 6)
        self.assertLess(max(gaps), 1e-7)
        self.assertEqual([m for level, m in self.lines if level == "WARNING" and (
            "drift" in m or "unavailable" in m or "no swap was tried" in m)], [])

    def test_the_second_start_goes_on_with_the_adapted_ladder(self):
        """tests/test_band_ladder_restart.py has the exceptions."""
        first, second = self.began[3], self.began[1]
        configured = 0.6 ** np.arange(self.NTEMPS)
        np.testing.assert_array_equal(first["start"][0], np.tile(configured, (len(first["start"][0]), 1)))
        temps, clock = first["end"]
        self.assertGreater(np.abs(temps - configured).max(), 1e-4)
        self.assertEqual(clock.max(), 6)                      # two moves, three iterations
        np.testing.assert_array_equal(second["start"][0], temps)
        np.testing.assert_array_equal(second["start"][1], clock)
        self.assertEqual(second["end"][1].max(), 8)

    def test_an_empty_cell_is_worth_the_window_of_its_walker(self):
        """At every pass of a unit, also after sources in other bands have moved."""
        noted, now = np.array(self.windows).T
        self.assertGreater(len(noted), 40)
        np.testing.assert_allclose(noted, now, rtol=1e-12)


if __name__ == "__main__":
    unittest.main()

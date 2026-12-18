"""GB cells on their walker's card (``GBSpecialBase.CELLS_ON_WALKER_CARD``), the parts that run on the CPU.

The band scheduler with one queue per card, and the noise rows that the band buffer gives its cells. The tests on
cards (likelihood equality, seeded propose, memory) live in global_fit_dev/scripts/gb_walker_cells.
"""

import unittest

import numpy as np

from lisatools.globalfit.moves.gbbands import BandScheduler, SubBandBuffer, pack_special_index, unpack_special_index


def make_sources(num_walkers, num_temps, num_bands, max_sources, seed):
    """Special index of every source of random cells, with 0 to ``max_sources`` sources per cell."""
    rng = np.random.default_rng(seed)
    temps, walkers, bands = np.meshgrid(
        np.arange(num_temps), np.arange(num_walkers), np.arange(num_bands), indexing="ij"
    )
    counts = rng.integers(0, max_sources + 1, size=temps.size)
    specials = pack_special_index(temps.ravel(), walkers.ravel(), bands.ravel(), num_walkers)
    return rng.permutation(np.repeat(specials, counts))


def card_of_walkers(num_walkers, num_cards):
    """Card index of each walker, in the contiguous blocks of ``AnalysisContainerArray.contiguous_splits``."""
    block = int(np.ceil(num_walkers / num_cards))
    return np.arange(num_walkers) // block


def run_pass(scheduler):
    """One pass as the move drives it: every active slot picks one source per round.

    Returns the rounds, the picks per cell and the cell of every slot after each round.
    """
    picks = {}
    slot_cells = [scheduler.slot_specials.copy()]
    rounds = 0
    while scheduler.any_active():
        active = scheduler.active_slot_specials
        for special in active.tolist():
            picks[special] = picks.get(special, 0) + 1
        scheduler.record_picks(active)
        scheduler.advance()
        slot_cells.append(np.where(scheduler.slot_active, scheduler.slot_specials, -1))
        rounds += 1
    return rounds, picks, slot_cells


class ReferenceScheduler:
    """The one-queue scheduler as it was before the card queues, for the regression test."""

    def __init__(self, special_band_inds, n_subbands):
        uni, counts = np.unique(special_band_inds, return_counts=True)
        order = np.argsort(counts)[::-1]
        self.cell_specials = uni[order]
        self.cell_counts = counts[order]
        self.cell_run = np.zeros_like(self.cell_counts)
        self.n_cells = int(len(uni))
        self._lookup_order = np.argsort(self.cell_specials)
        self._specials_sorted = self.cell_specials[self._lookup_order]
        n_slots = min(int(n_subbands), self.n_cells)
        self.slot_cell = np.arange(n_slots)
        self.slot_active = np.ones(n_slots, dtype=bool)
        self._next_cell = n_slots

    def advance(self):
        finished = self.slot_active & (self.cell_run[self.slot_cell] >= self.cell_counts[self.slot_cell])
        if int(finished.sum()) == 0:
            return np.zeros(0, dtype=int), np.zeros(0, dtype=int)
        n_replace = min(int(finished.sum()), self.n_cells - self._next_cell)
        finished_slots = np.arange(len(self.slot_cell))[finished]
        inds_fill = finished_slots[:n_replace]
        new_cells = self._next_cell + np.arange(n_replace)
        self.slot_cell[inds_fill] = new_cells
        self._next_cell += n_replace
        self.slot_active[finished_slots[n_replace:]] = False
        return inds_fill, self.cell_specials[new_cells]

    def record_picks(self, picked_specials):
        pos = np.searchsorted(self._specials_sorted, picked_specials, side="left")
        self.cell_run[self._lookup_order[pos]] += 1


class OneQueueTest(unittest.TestCase):
    def test_same_slots_and_fills_as_before(self):
        sources = make_sources(num_walkers=6, num_temps=3, num_bands=9, max_sources=7, seed=1)
        scheduler, reference = BandScheduler(sources, 11), ReferenceScheduler(sources, 11)
        np.testing.assert_array_equal(scheduler.slot_specials, reference.cell_specials[reference.slot_cell])
        self.assertIsNone(scheduler.slot_group)
        while scheduler.any_active():
            active = scheduler.active_slot_specials
            np.testing.assert_array_equal(
                active, reference.cell_specials[reference.slot_cell][reference.slot_active]
            )
            scheduler.record_picks(active)
            reference.record_picks(active)
            for got, expected in zip(scheduler.advance(), reference.advance()):
                np.testing.assert_array_equal(got, expected)
        self.assertFalse(reference.slot_active.any())


class CardQueueTest(unittest.TestCase):
    num_walkers, num_temps, num_bands, num_cards = 8, 4, 12, 3

    def make(self, n_subbands, seed=2, max_sources=9):
        sources = make_sources(self.num_walkers, self.num_temps, self.num_bands, max_sources, seed)
        cards = card_of_walkers(self.num_walkers, self.num_cards)
        scheduler = BandScheduler(sources, n_subbands, group_of_walker=cards, nwalkers=self.num_walkers)
        return sources, cards, scheduler

    def test_slots_only_hold_cells_of_their_card(self):
        _, cards, scheduler = self.make(n_subbands=15)
        _, _, slot_cells = run_pass(scheduler)
        for cells in slot_cells:
            held = cells >= 0
            _, walkers, _ = unpack_special_index(cells[held], self.num_walkers)
            np.testing.assert_array_equal(cards[walkers], scheduler.slot_group[held])

    def test_every_source_is_picked_once(self):
        sources, _, scheduler = self.make(n_subbands=15)
        _, picks, _ = run_pass(scheduler)
        cells, counts = np.unique(sources, return_counts=True)
        self.assertEqual(picks, dict(zip(cells.tolist(), counts.tolist())))

    def test_equal_slots_per_card(self):
        _, _, scheduler = self.make(n_subbands=16)
        np.testing.assert_array_equal(np.bincount(scheduler.slot_group, minlength=self.num_cards), [5, 5, 5])
        # Slot blocks follow the card order, as the buffer's splits do.
        self.assertTrue(np.all(np.diff(scheduler.slot_group) >= 0))

    def test_a_card_with_few_cells_takes_only_those(self):
        sources = make_sources(self.num_walkers, self.num_temps, self.num_bands, 9, seed=3)
        cards = card_of_walkers(self.num_walkers, self.num_cards)
        _, walkers, _ = unpack_special_index(sources, self.num_walkers)
        # Card 2 keeps the sources of one cell only.
        keep = cards[walkers] != 2
        keep |= sources == sources[np.flatnonzero(cards[walkers] == 2)[0]]
        scheduler = BandScheduler(sources[keep], 30, group_of_walker=cards, nwalkers=self.num_walkers)
        np.testing.assert_array_equal(np.bincount(scheduler.slot_group, minlength=3), [10, 10, 1])

    def test_a_card_without_cells_gets_no_slot(self):
        sources = make_sources(self.num_walkers, self.num_temps, self.num_bands, 9, seed=4)
        cards = card_of_walkers(self.num_walkers, self.num_cards)
        _, walkers, _ = unpack_special_index(sources, self.num_walkers)
        scheduler = BandScheduler(sources[cards[walkers] != 1], 12, group_of_walker=cards, nwalkers=self.num_walkers)
        np.testing.assert_array_equal(np.bincount(scheduler.slot_group, minlength=3), [4, 0, 4])
        _, picks, _ = run_pass(scheduler)
        self.assertEqual(sum(picks.values()), int(np.sum(cards[walkers] != 1)))

    def test_rounds_are_those_of_the_slowest_card_alone(self):
        # * With one host loop a pass lasts as long as the card whose own queue needs the most rounds.
        for n_subbands in (3, 9, 15, 40, 400):
            sources, cards, scheduler = self.make(n_subbands=n_subbands, seed=5)
            rounds, _, _ = run_pass(scheduler)
            _, walkers, _ = unpack_special_index(sources, self.num_walkers)
            rounds_alone = [
                run_pass(BandScheduler(sources[cards[walkers] == card], max(1, n_subbands // self.num_cards)))[0]
                for card in range(self.num_cards)
            ]
            self.assertEqual(rounds, max(rounds_alone), msg=f"{n_subbands} slots")


class StubParent:
    """The parts of a parent ``AnalysisContainerArray`` that the buffer's noise rows read: walkers in contiguous
    splits over ``devices``, one noise row per walker of a split."""

    def __init__(self, num_walkers, devices, num_bins=40):
        splits = np.array_split(np.arange(num_walkers), len(devices))
        self.gpus = list(devices)
        self.gpu_splits = splits
        self.linear_psd_arr = [np.zeros(len(split)) for split in splits]
        self.gpu_map = np.concatenate([np.full(len(split), device) for split, device in zip(splits, devices)])
        self.ac_to_intra = np.concatenate([np.arange(len(split)) for split in splits]).astype(np.int32)
        self.end_shape = (5, num_bins)


def stub_buffer(parent, walkers, slot_devices):
    """A band buffer with only the attributes that its noise rows read."""
    buffer = SubBandBuffer.__new__(SubBandBuffer)
    buffer.parent_acs = parent
    buffer.slot_devices = None if slot_devices is None else np.asarray(slot_devices, dtype=np.int64)
    buffer.unique_band_combos = np.stack(
        [np.zeros(len(walkers), dtype=int), np.asarray(walkers), np.zeros(len(walkers), dtype=int)], axis=1
    )
    buffer.num_bands_now = len(walkers)
    return buffer


class NoiseRowTest(unittest.TestCase):
    def setUp(self):
        # Walkers 0-2 on card 5, 3-5 on card 7, 6-7 on card 9.
        self.parent = StubParent(8, devices=[5, 7, 9])

    def test_rows_are_walker_rows_on_their_card(self):
        walkers = [4, 0, 7, 3, 2, 6]
        buffer = stub_buffer(self.parent, walkers, self.parent.gpu_map[walkers])
        self.assertTrue(buffer._cells_on_walker_cards)
        np.testing.assert_array_equal(buffer._noise_rows_of_slots(np.arange(6)), [1, 0, 1, 0, 2, 0])
        self.assertEqual(SubBandBuffer._parent_split_of_device(self.parent, 9), 2)

    def test_a_cell_on_another_card_raises(self):
        walkers = [4, 0, 7]
        buffer = stub_buffer(self.parent, walkers, [7, 7, 9])
        with self.assertRaisesRegex(ValueError, "another card than their walker"):
            buffer._noise_rows_of_slots(np.arange(3))

    def test_striped_cells_read_copies_in_walker_order(self):
        walkers = [4, 0, 7]
        buffer = stub_buffer(self.parent, walkers, None)
        self.assertFalse(buffer._cells_on_walker_cards)
        np.testing.assert_array_equal(buffer._noise_rows_of_slots(np.arange(3)), walkers)

    def test_in_place_rows_keep_the_full_grid(self):
        class StoreWindows:
            noise_bins = 25

        self.assertEqual(SubBandBuffer.parent_noise_bins(self.parent, StoreWindows(), in_place=True), 40)
        self.assertEqual(SubBandBuffer.parent_noise_bins(self.parent, StoreWindows()), 25)


if __name__ == "__main__":
    unittest.main()

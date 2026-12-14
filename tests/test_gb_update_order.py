"""The update order of the GB move: one joint pass per band unit, or an RJ pass and then an in-model pass.

``GBSpecialBase.RJ_SWEEP_FIRST`` chooses the order (``docs/gb/update_order``). The tests run the prior RJ move on
the small STFT fixture of ``test_gbspecial_flow_stft`` (CPU, one cell width) and record what each pass visits.
"""

import logging
import unittest
from unittest import mock

import numpy as np

from . import test_gbspecial_flow_stft as fixture_module
from .test_gbspecial_flow_stft import NLEAVES_MAX, NTEMPS, NWALKERS, _have_gbgpu_stft, build_fixture

# In-model repeats per block in the fixture's move (``num_repeat_proposals``)
NUM_REPEATS = 3
# * Scale of the fixture's inverse covariance at which its sources have an SNR of about 0.5 to 10 (its own
# * scale gives 9 to 180): the split and merge move then accepts a split in the first propose.
WEAK_SOURCES_INVC_SCALE = 1.0e41 / 18.0**2


def make_move(fixture, stretch_probability=0.0, split_merge=False):
    """The prior RJ move of ``gbspecialmove`` on the fixture (``split_merge``: the F-statistic split and merge
    move without a search part), with the fixture's store windows if it has them."""
    from lisatools.globalfit.moves.gbspecialmove import GBFStatSplitMergeRJMove, GBSpecialRJPriorMove

    windows = {"stft_store_windows": fixture["windows"]} if "windows" in fixture else {}
    move_class = GBFStatSplitMergeRJMove if split_merge else GBSpecialRJPriorMove
    move = move_class(
        *fixture["move_args"], is_rj_prop=True, name="rj_update_order",
        **{**fixture["move_kwargs"], "rj_proposal_distribution": fixture["priors"],
           "stretch_probability": stretch_probability, **windows},
    )
    move.temperature_control = fixture["temperature_control"]
    move.time = 0
    return move


def build_dffr_fixture(seed=42):
    """The fixture with the DFFR response and its store windows, so that the move runs its width classes."""
    import gbgpu.gbcomps as gbcomps

    from lisatools.globalfit.moves.gbbandstructure import GBBandStructure, stft_store_window_layout

    computations = gbcomps.STFTGBComputations

    def dffr_computations(*args, **kwargs):
        return computations(*args, **{**kwargs, "response": "dffr"})

    # ? The fixture builds its computations with TDI on the fly; only the response is replaced.
    with mock.patch.object(gbcomps, "STFTGBComputations", dffr_computations):
        fixture = build_fixture(seed=seed)
    settings, comp = fixture["settings"], fixture["gb_stft_comp"]
    structure = GBBandStructure(
        domain="stft", edges_hz=np.asarray(fixture["band_edges"]),
        tobs_s=settings.NT * settings.dt, grid_df_hz=settings.df,
    )
    fixture["windows"] = stft_store_window_layout(
        structure, settings, n_side_bins=comp.n_side_bins,
        epoch_offset_s=comp.t_ref - settings.t0, tier_split_hz=0.0,
    )
    return fixture


def flat_likelihood(fixture):
    """Set every band temperature to beta = 0: births and deaths are then accepted by the count prior alone, so
    the alive set changes in every RJ pass."""
    fixture["state"].sub_states["gb"].band_info["band_temps"][:] = 0.0


class PassRecorder:
    """Records, for one propose, the phase of every pass and the sorter rows that each kernel visited."""

    def __init__(self, move):
        self.move = move
        self.phases, self.rj_rows, self.in_model_rows = [], [], []
        # (phase of the pass, rows alive at its start), for every pass
        self.alive_at_start = []
        # ! The methods of the move's own class: the split and merge move has its own RJ step.
        cls = type(move)
        self._pass, self._rj_step, self._repeats = cls._run_band_unit_pass, cls._run_rj_step, cls._run_in_model_repeats

    def patches(self):
        recorder = self

        def run_pass(move, model, band_sorter, subset, *args, phase="joint", **kwargs):
            recorder.phases.append(phase)
            rows = np.asarray(subset.inds_main_band_sorter)
            recorder.alive_at_start.append((phase, set(rows[np.asarray(band_sorter.inds)[rows]].tolist())))
            return recorder._pass(move, model, band_sorter, subset, *args, phase=phase, **kwargs)

        def run_rj_step(move, model, band_sorter, buffer_obj, band_temps, picked, *args):
            recorder.rj_rows.extend(np.asarray(picked["ids"]).tolist())
            return recorder._rj_step(move, model, band_sorter, buffer_obj, band_temps, picked, *args)

        def run_repeats(move, model, band_sorter, buffer_obj, band_temps, picked, *args):
            # ? The halves of the exact stretch call the method again with the friend tables set: the outer call counts.
            if getattr(move, "_friend_tables", None) is None:
                ids = np.asarray(picked["ids"])
                recorder.in_model_rows.extend(ids[np.asarray(band_sorter.inds)[ids]].tolist())
            return recorder._repeats(move, model, band_sorter, buffer_obj, band_temps, picked, *args)

        cls = type(self.move)
        return [
            mock.patch.object(cls, "_run_band_unit_pass", run_pass),
            mock.patch.object(cls, "_run_rj_step", run_rj_step),
            mock.patch.object(cls, "_run_in_model_repeats", run_repeats),
        ]

    def propose(self, model, state):
        patches = self.patches()
        for patch in patches:
            patch.start()
        try:
            return self.move.propose(model, state)
        finally:
            for patch in patches:
                patch.stop()


@unittest.skipUnless(_have_gbgpu_stft(), "requires gbgpu.gbcomps.STFTGBComputations")
class UpdateOrderFlowTest(unittest.TestCase):
    NUM_LEAVES = NTEMPS * NWALKERS * NLEAVES_MAX

    def run_propose(self, rj_sweep_first, stretch_probability=0.0, num_proposes=1, dffr=False, min_width=0):
        from lisatools.globalfit.moves.gbspecialmove import GBSpecialBase

        fixture = build_dffr_fixture() if dffr else build_fixture()
        flat_likelihood(fixture)
        move = make_move(fixture, stretch_probability)
        state, records = fixture["state"], []
        with mock.patch.object(GBSpecialBase, "RJ_SWEEP_FIRST", rj_sweep_first), \
                mock.patch.object(GBSpecialBase, "RJ_SWEEP_FIRST_MIN_WIDTH", min_width):
            for _ in range(num_proposes):
                recorder = PassRecorder(move)
                with self.assertLogs("lisatools.globalfit.moves", level=logging.INFO) as captured:
                    state, _ = recorder.propose(fixture["model"], state)
                records.append((recorder, state, captured.output))
        return records

    def check_two_passes(self, recorder, state, log_lines, rj_visits_every_leaf=True):
        self.assertTrue(np.all(np.isfinite(state.log_like)))
        self.assertFalse([line for line in log_lines if "incremental ll drift" in line])
        # * Each band unit runs its RJ pass and then its in-model pass.
        self.assertGreater(len(recorder.phases), 0)
        self.assertEqual(recorder.phases[0::2], ["rj"] * (len(recorder.phases) // 2))
        self.assertEqual(recorder.phases[1::2], ["in_model"] * (len(recorder.phases) // 2))
        # * RJ pass: every leaf once (the fixture's prior puts every leaf in an interior band), or for the split and
        # * merge move, which skips the leaves that are not members, each picked leaf once.
        self.assertEqual(len(recorder.rj_rows), len(set(recorder.rj_rows)))
        if rj_visits_every_leaf:
            self.assertEqual(len(recorder.rj_rows), self.NUM_LEAVES)
        # * In-model pass: the leaves alive at its start, once each, and no other.
        alive_after_rj = set()
        for phase, rows in recorder.alive_at_start:
            if phase == "in_model":
                alive_after_rj |= rows
        self.assertEqual(len(recorder.in_model_rows), len(set(recorder.in_model_rows)))
        self.assertEqual(set(recorder.in_model_rows), alive_after_rj)
        # * The repeats do not change the alive set, so the stored state holds the same count (no tempering here).
        num_alive = int(state.branches["gb"].inds.sum())
        self.assertEqual(num_alive, len(alive_after_rj))
        return num_alive

    def test_two_passes_visit_the_right_leaves(self):
        recorder, state, log_lines = self.run_propose(rj_sweep_first=True)[0]
        num_alive = self.check_two_passes(recorder, state, log_lines)
        band_info = state.sub_states["gb"].band_info
        # ! With a flat likelihood the RJ pass must have flipped leaves, or the test shows nothing.
        self.assertGreater(int(band_info["band_num_accepted_rj"].sum()), 0)
        self.assertEqual(int(band_info["band_num_proposed_rj"].sum()), self.NUM_LEAVES)
        self.assertEqual(int(band_info["band_num_proposed"].sum()), NUM_REPEATS * num_alive)
        self.assertTrue(any("RJ pick rounds" in line for line in log_lines))
        self.assertTrue(any("in-model pick rounds" in line for line in log_lines))

    def test_two_passes_with_the_exact_stretch(self):
        records = self.run_propose(rj_sweep_first=True, stretch_probability=0.5, num_proposes=2)
        proposed_before = 0
        for recorder, state, log_lines in records:
            num_alive = self.check_two_passes(recorder, state, log_lines)
            proposed = int(state.sub_states["gb"].band_info["band_num_proposed"].sum())
            self.assertEqual(proposed - proposed_before, NUM_REPEATS * num_alive)
            proposed_before = proposed

    def test_two_passes_on_the_width_class_path(self):
        """DFFR response with store windows: the unit runs through its width classes, with windowed cells."""
        recorder, state, log_lines = self.run_propose(rj_sweep_first=True, dffr=True)[0]
        # ! The move must have taken the class path, or this test repeats the one-width test.
        self.assertTrue(any("proposal cells of" in line for line in log_lines))
        num_alive = self.check_two_passes(recorder, state, log_lines)
        band_info = state.sub_states["gb"].band_info
        self.assertGreater(int(band_info["band_num_accepted_rj"].sum()), 0)
        self.assertEqual(int(band_info["band_num_proposed"].sum()), NUM_REPEATS * num_alive)

    def test_minimum_width_on_the_width_class_path(self):
        """A class narrower than ``RJ_SWEEP_FIRST_MIN_WIDTH`` keeps the joint pass."""
        recorder, state, log_lines = self.run_propose(rj_sweep_first=True, dffr=True, min_width=10**6)[0]
        self.assertTrue(any("proposal cells of" in line for line in log_lines))
        self.assertTrue(np.all(np.isfinite(state.log_like)))
        self.assertEqual(set(recorder.phases), {"joint"})

    def split_merge_fixture(self):
        with mock.patch.object(fixture_module, "INVC_SCALE", WEAK_SOURCES_INVC_SCALE):
            fixture = build_dffr_fixture()
        return fixture, make_move(fixture, split_merge=True)

    def test_two_passes_of_the_split_and_merge_move(self):
        """The split and merge move has its own RJ step; its pick rounds follow the same two passes, and its RJ pass
        picks only the leaves that are members of their cell at their turn, using up the others."""
        from lisatools.globalfit.moves.gbspecialmove import GBFStatSplitMergeRJMove, GBSpecialBase

        fixture, move = self.split_merge_fixture()
        state = fixture["state"]
        pick_members = GBFStatSplitMergeRJMove._pick_members
        # Per call of the picker: the rows it used up, those it picked, and which rows were members before the call
        calls = []

        def recording_pick(picking_move, band_sorter, buffer_obj, scheduler, eligible):
            visited_before = np.array(band_sorter.has_run_rj, copy=True)
            is_member = np.asarray(band_sorter.inds) & np.asarray(picking_move._inside_band(
                band_sorter.coords[:, 1], band_sorter.band_inds))
            picked = pick_members(picking_move, band_sorter, buffer_obj, scheduler, eligible)
            used = np.flatnonzero(np.asarray(band_sorter.has_run_rj) & ~visited_before)
            calls.append((used, np.asarray(picked["ids"]) if picked is not None else np.zeros(0, int), is_member))
            return picked

        no_primary = GBFStatSplitMergeRJMove.COUNTER_NAMES.index("no primary")
        with mock.patch.object(GBSpecialBase, "RJ_SWEEP_FIRST", True), \
                mock.patch.object(GBFStatSplitMergeRJMove, "_pick_members", recording_pick):
            for _ in range(2):
                calls.clear()
                recorder = PassRecorder(move)
                with self.assertLogs("lisatools.globalfit.moves", level=logging.INFO) as captured:
                    state, _ = recorder.propose(fixture["model"], state)
                self.check_two_passes(recorder, state, captured.output, rj_visits_every_leaf=False)
                # * Every leaf is used up once per propose; the picks are the members at their turn, the rest not.
                used = np.concatenate([call_used for call_used, _, _ in calls])
                self.assertEqual(len(used), self.NUM_LEAVES)
                self.assertEqual(len(np.unique(used)), self.NUM_LEAVES)
                for call_used, call_picked, is_member in calls:
                    self.assertTrue(np.all(is_member[call_picked]))
                    self.assertFalse(np.any(is_member[np.setdiff1d(call_used, call_picked)]))
                # ! Some leaves must have been skipped, or the test shows nothing about the skip.
                self.assertGreater(len(used) - sum(len(call_picked) for _, call_picked, _ in calls), 0)
                self.assertEqual(sorted(recorder.rj_rows), sorted(np.concatenate([picks for _, picks, _ in calls])))
                # ! Every RJ step had its primary: no pick of the RJ pass falls on a leaf that cannot split or merge.
                self.assertEqual(int(np.asarray(move._move_counts)[no_primary].sum()), 0)
        # ! A split or a merge must have been accepted, or the alive set never changed in an RJ pass.
        self.assertGreater(int(state.sub_states["gb"].band_info["band_num_accepted_rj"].sum()), 0)

    def test_joint_pass_of_the_split_and_merge_move_picks_every_leaf(self):
        """In the joint pass an alive leaf outside the members still gets its in-model repeats, so every leaf is
        picked, as before."""
        from lisatools.globalfit.moves.gbspecialmove import GBSpecialBase

        fixture, move = self.split_merge_fixture()
        with mock.patch.object(GBSpecialBase, "RJ_SWEEP_FIRST", False):
            recorder = PassRecorder(move)
            with self.assertLogs("lisatools.globalfit.moves", level=logging.INFO):
                state, _ = recorder.propose(fixture["model"], fixture["state"])
        self.assertEqual(set(recorder.phases), {"joint"})
        self.assertEqual(len(recorder.rj_rows), self.NUM_LEAVES)
        self.assertEqual(len(set(recorder.rj_rows)), self.NUM_LEAVES)
        self.assertTrue(np.all(np.isfinite(state.log_like)))

    def test_constant_off_keeps_the_joint_pass(self):
        recorder, state, log_lines = self.run_propose(rj_sweep_first=False)[0]
        self.assertTrue(np.all(np.isfinite(state.log_like)))
        self.assertEqual(set(recorder.phases), {"joint"})
        self.assertEqual(len(set(recorder.rj_rows)), self.NUM_LEAVES)
        # * In a joint pass a leaf gets its repeats in the round of its own RJ step, when it is alive after it.
        self.assertEqual(len(recorder.in_model_rows), len(set(recorder.in_model_rows)))
        self.assertEqual(len(recorder.in_model_rows), int(state.branches["gb"].inds.sum()))
        self.assertFalse(any("RJ pick rounds" in line for line in log_lines))


@unittest.skipUnless(_have_gbgpu_stft(), "requires gbgpu.gbcomps.STFTGBComputations")
class UpdateOrderDispatchTest(unittest.TestCase):
    """Which cell widths take the two passes, without a likelihood call."""

    # Slots handed to the unit, and the slots the move reads from the free memory before its second buffer
    GIVEN_SLOTS, READ_SLOTS = 1, 7

    def passes_of(self, move, cell_width):
        """Phase and slot count of every pass of one unit of ``cell_width``."""
        passes = []

        def record_pass(*args, phase="joint", num_slots=None, **kwargs):
            passes.append((phase, num_slots))

        with mock.patch.object(move, "_run_band_unit_pass", record_pass), \
                mock.patch.object(move, "_proposal_num_slots", lambda width=None: self.READ_SLOTS):
            move._run_band_unit(None, None, None, None, None, None, None, cell_width=cell_width,
                                num_slots=self.GIVEN_SLOTS)
        return passes

    def phases_of(self, move, cell_width):
        return [phase for phase, _ in self.passes_of(move, cell_width)]

    def test_minimum_width_and_switch(self):
        from lisatools.globalfit.moves.gbspecialmove import GBSpecialBase

        move = make_move(build_fixture())
        with mock.patch.object(GBSpecialBase, "RJ_SWEEP_FIRST", False):
            self.assertEqual(self.phases_of(move, 4096), ["joint"])
        with mock.patch.object(GBSpecialBase, "RJ_SWEEP_FIRST", True):
            for cell_width in (None, 64, 4096):
                self.assertEqual(self.phases_of(move, cell_width), ["rj", "in_model"])
            with mock.patch.object(GBSpecialBase, "RJ_SWEEP_FIRST_MIN_WIDTH", 128):
                self.assertEqual(self.phases_of(move, 64), ["joint"])
                self.assertEqual(self.phases_of(move, 128), ["rj", "in_model"])
                self.assertEqual(self.phases_of(move, 4096), ["rj", "in_model"])
                # A move with one cell width follows the switch alone
                self.assertEqual(self.phases_of(move, None), ["rj", "in_model"])
            # * A pure in-model move has no RJ pass to split off.
            move.is_rj_prop = False
            self.assertEqual(self.phases_of(move, 4096), ["joint"])

    def test_second_buffer_takes_its_slots_from_the_free_memory(self):
        """The in-model buffer is sized anew, as the buffer of a new class: on several devices the slots of the RJ
        buffer are only right once its memory is back on every device."""
        from lisatools.globalfit.moves.gbspecialmove import GBSpecialBase

        move = make_move(build_fixture())
        with mock.patch.object(GBSpecialBase, "RJ_SWEEP_FIRST", False):
            self.assertEqual(self.passes_of(move, 4096), [("joint", self.GIVEN_SLOTS)])
        with mock.patch.object(GBSpecialBase, "RJ_SWEEP_FIRST", True), \
                mock.patch.object(move, "_free_device_pools") as free_pools:
            self.assertEqual(self.passes_of(move, 4096), [("rj", self.GIVEN_SLOTS), ("in_model", self.READ_SLOTS)])
            free_pools.assert_called_once()

    def test_default_is_two_passes_in_every_class(self):
        """The default chosen on the timing of the comparison runs (``docs/gb/update_order/results.md``)."""
        from lisatools.globalfit.moves.gbspecialmove import GBSpecialBase

        self.assertTrue(GBSpecialBase.RJ_SWEEP_FIRST)
        self.assertEqual(GBSpecialBase.RJ_SWEEP_FIRST_MIN_WIDTH, 0)
        move = make_move(build_fixture())
        for cell_width in (None, 64, 4096):
            self.assertEqual(self.phases_of(move, cell_width), ["rj", "in_model"])


class BandSchedulerCountsTest(unittest.TestCase):
    """A pick that uses up several rows of its cell, as in the split and merge move's RJ pass, retires the cell when
    all its rows are used up."""

    def test_record_picks_with_counts(self):
        from lisatools.globalfit.moves.gbbands import BandScheduler

        # Cells 7, 4 and 9 with 5, 3 and 1 rows; two slots, which take the two largest cells first
        specials = np.array([7] * 5 + [4] * 3 + [9])
        scheduler = BandScheduler(specials, 2)
        self.assertEqual(scheduler.active_slot_specials.tolist(), [7, 4])
        scheduler.record_picks(np.array([7, 4]), np.array([2, 3]))
        slots_filled, new_specials = scheduler.advance()
        self.assertEqual((slots_filled.tolist(), new_specials.tolist()), ([1], [9]))
        scheduler.record_picks(np.array([7, 9]), np.array([3, 1]))
        scheduler.advance()
        self.assertFalse(scheduler.any_active())


if __name__ == "__main__":
    unittest.main()

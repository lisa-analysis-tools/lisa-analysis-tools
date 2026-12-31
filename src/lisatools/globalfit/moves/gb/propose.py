"""One update, from the state before to the state after: with several processes, or in one.
"""

from __future__ import annotations

from typing import TYPE_CHECKING
import os
import time
import logging
import numpy as np
from ....utils.device import pin_main_device
from ...communication.ranks import derive_rank_seed
from ...communication.walkerslice import slice_state
from ...state import GFState, ensure_cap_cell_fields, ensure_leaf_cap_fields
from .bands import BandSorter

try:
    import cupy as cp
    import cupy
    gpu_available = True
except ModuleNotFoundError:
    import numpy as cp

    gpu_available = False

from ..common import _to_numpy
from .ranks import gb_rank_live_attrs, replica_band_ranges
from .search_control import cold_band_lnl
from .timing import _ProposeTimer, _prop_timer_sync_fn
from .workspace import _assert_labels_flushed, _draw_unit_scan_schedule, _format_unit_scan_schedule

if TYPE_CHECKING:
    from .move import GBSpecialBase

logger = logging.getLogger("lisatools.globalfit.moves.gbspecialstretch")


class ProposeMixin:
    """One update of all walkers."""

    def _write_back_state(self, new_state, band_sorter):
        """Repack the sorter's live sources; return ``(inds_new, alive)``.

        The repack writes into the move's WORK branch of ``new_state``
        (:meth:`_work_branch`: the branch sub-state's tempered ensemble,
        sharing memory with the sub-state arrays; the main state's cold row
        is mirrored afterwards by :meth:`_sync_cold_row`); the return is
        the written ``(temp, walker, leaf)`` index triple plus the sorter's
        alive mask (both branches return it). Note the multi-rank rank body
        does NOT consume that return: it ships its whole branch block back
        to the head (``_gb_serve_finish``), because a ``keep_all_inds``
        sorter also leaves its rejected-birth fill in the DEAD slots of this
        very array and the head has to carry that too.

        Leaves are re-indexed densely per (temp, walker) in frequency order:
        live sources are ranked by the composite key
        ``(temp * nwalkers + walker) * 1e6 + f0`` and numbered ``0..n-1``
        within each (temp, walker) block. ``inds`` is rebuilt from scratch
        (all ``False``, then ``True`` at the repacked leaves), so RJ
        births/deaths and tempering walker reassignments all land here.

        Per-leaf info moves with its source: the GB_CHOL_CACHE source IDs
        (``_write_back_uids``) and the cold-chain ``d_h``/``h_h``
        (``_scatter_leaf_products``, from ``inds_old``). The GB branch carries
        no eryn ``branch_supplemental``.

        With ``preserve_leaf_identity`` (fixed-dimensional branches whose
        leaf i IS a specific physical source, e.g. VGBs), sources go back
        to their ORIGINAL leaf index at their CURRENT (temp, walker) labels
        (tempering only relabels temp/walker; leaves never move), so the
        per-leaf transform fills stay attached to the right source.

        Requires every deferred cell relabel to be flushed (asserted), and
        ends with :meth:`_sync_cold_row`. Called by the rank finish
        (:meth:`_gb_serve_finish`) and by :meth:`_propose_legacy`.

        Args:
            new_state (GFState): The state being written.
            band_sorter (BandSorter): The propose's sorter (final labels and
                coordinates).

        Returns:
            tuple[tuple[np.ndarray, np.ndarray, np.ndarray], xp.ndarray]:
            ``inds_new`` (host temp / walker / leaf index arrays of the
            written leaves) and the sorter's alive mask.
        """
        # The FINAL repack: leaves are placed at the sources' CURRENT
        # (temp, walker), so a deferred relabel still in flight here would
        # write the ensemble back at pre-swap labels. Hard requirement.
        _assert_labels_flushed(band_sorter, "_write_back_state")
        alive = band_sorter.inds
        # the working branch (the sub-state's tempered ensemble; writes land
        # on the sub-state arrays through the shared-memory view)
        work = self._work_branch(new_state)

        if self.preserve_leaf_identity:
            inds_new = (
                _to_numpy(band_sorter.temp_inds[alive]),
                _to_numpy(band_sorter.walker_inds[alive]),
                _to_numpy(band_sorter.leaf_inds[alive]),
            )
            work.coords[inds_new] = _to_numpy(band_sorter.coords[alive])
            work.inds[:] = False
            work.inds[inds_new] = True
            self._write_back_uids(new_state, band_sorter, alive, inds_new)
            # identity preserved: old positions == new positions
            self._scatter_leaf_products(new_state, alive, inds_new, inds_new)
            self._sync_cold_row(new_state)
            return inds_new, alive
        special_indices_finish = (
            band_sorter.temp_inds[alive] * self.nwalkers
            + band_sorter.walker_inds[alive]
        ) * int(1e6) + band_sorter.coords[alive, 1]
        special_inds_temp_walker = (
            band_sorter.temp_inds[alive] * self.nwalkers
            + band_sorter.walker_inds[alive]
        )
        sorted_inds = cp.argsort(special_indices_finish)

        uni, uni_inds, uni_inverse, uni_counts = cp.unique(
            special_inds_temp_walker[sorted_inds],
            return_index=True,
            return_counts=True,
            return_inverse=True,
        )

        leaf_inds_new_tmp = cp.arange(special_indices_finish.shape[0]) - uni_inds[uni_inverse]
        leaf_inds_new = cp.zeros_like(leaf_inds_new_tmp)
        leaf_inds_new[sorted_inds] = leaf_inds_new_tmp

        inds_new = (
            _to_numpy(band_sorter.temp_inds[alive]),
            _to_numpy(band_sorter.walker_inds[alive]),
            _to_numpy(leaf_inds_new),
        )
        inds_old = (
            _to_numpy(band_sorter.orig_temp_inds[alive]),
            _to_numpy(band_sorter.orig_walker_inds[alive]),
            _to_numpy(band_sorter.orig_leaf_inds[alive]),
        )
        work.coords[inds_new] = _to_numpy(band_sorter.coords[alive])
        work.inds[:] = False
        # turn on all the ones that are there
        work.inds[inds_new] = True
        # Per-leaf info follows its source here: the GB_CHOL_CACHE source IDs
        # (the sorter's row column, placed at the row's CURRENT -- post-swap --
        # labels) and the cold-chain d_h/h_h (gathered from ``inds_old``).
        self._write_back_uids(new_state, band_sorter, alive, inds_new)
        self._scatter_leaf_products(new_state, alive, inds_new, inds_old)
        self._sync_cold_row(new_state)
        return inds_new, alive

    def _scatter_leaf_products(self, new_state, alive, inds_new,
                               inds_old=None) -> None:
        """Write the captured cold-chain per-leaf ``<d|h>``/``<h|h>`` into the sub-state.

        The capture lives on the sorter's flat source storage
        (``self._sorter_dh``/``_hh``, filled in ``_run_in_model_repeats``);
        here — after the leaf repack — the alive sources' values land at
        their FINAL (walker, leaf) positions, cold chain only.

        AT-CAP PERSISTENCE (2026-08-26 cap-freeze root-cause fix): a cold
        source with NO fresh capture this iteration (it never entered the
        in-model pool) keeps its PREVIOUS per-leaf values, gathered from
        its OLD position (``inds_old``) before the wipe — instead of being
        NaN-wiped, which starved the cap gate's source-attributed
        statistic to zero for exactly the at-cap cells it exists to
        judge. The carried value is the source's last scoring (its params
        cannot have moved without a capture); the surrounding residual
        may have shifted, so it is "last known", which is what a gate
        heuristic needs. Without ``inds_old`` the old wipe semantics are
        kept.

        Called by :meth:`_write_back_state` (both branches). No-op when the
        move holds no capture or the sub-state carries no ``d_h`` array.

        Args:
            new_state (GFState): The state being written (its branch
                sub-state's ``d_h`` / ``h_h``, shape ``(nwalkers, nleaves_max)``,
                are overwritten).
            alive (xp.ndarray): Sorter alive mask.
            inds_new (tuple): Host ``(temp, walker, leaf)`` arrays of the
                written leaves.
            inds_old (tuple, optional): The same rows' pre-repack positions.
                Default ``None``.
        """
        sub_states = getattr(new_state, "sub_states", None) or {}
        sub = sub_states.get(self.branch_name)
        if (
            getattr(self, "_sorter_dh", None) is None
            or sub is None
            or getattr(sub, "d_h", None) is None
        ):
            return
        t_new, w_new, leaf_new = inds_new
        cold = t_new == 0
        dh_alive = _to_numpy(self._sorter_dh[alive])
        hh_alive = _to_numpy(self._sorter_hh[alive])
        dh_c = dh_alive[cold]
        hh_c = hh_alive[cold]
        if inds_old is not None:
            _, w_old, leaf_old = inds_old
            _prev_dh = np.array(sub.d_h[w_old[cold], leaf_old[cold]])
            _prev_hh = np.array(sub.h_h[w_old[cold], leaf_old[cold]])
            dh_c = np.where(np.isnan(dh_c), _prev_dh, dh_c)
            hh_c = np.where(np.isnan(hh_c), _prev_hh, hh_c)
        sub.d_h[:] = np.nan
        sub.h_h[:] = np.nan
        sub.d_h[w_new[cold], leaf_new[cold]] = dh_c
        sub.h_h[w_new[cold], leaf_new[cold]] = hh_c
        # A source with a fixed f0 is in every propose, so one without a value
        # here was never reached by any in-model step: it does not move.
        if getattr(self, "_f0_col", 0) is None and np.isnan(hh_c).any():
            never = tuple(np.unique(leaf_new[cold][np.isnan(hh_c)]).tolist())
            if never != getattr(self, "_never_scored_warned", ()):
                self._never_scored_warned = never
                logger.warning(
                    "%s: %d fixed source(s) have never been scored, no in-model "
                    "step reaches them and they do not move: leaves %s.",
                    self.name, len(never), list(never))

    def propose(self, model, state):
        """Generate a proposal: orchestrate the walker blocks, or run locally.

        Single process (no fan-out installed, or one compute rank) takes
        :meth:`_propose_legacy`, which is this move's pre-port ``propose``
        unchanged. ``GB_PROPOSE_ORCHESTRATE=1`` forces the orchestrator even
        at one compute rank -- where ``WalkerFanout.run`` is a direct call
        with no communicator and the single block IS the whole ensemble --
        which is the parity lever: the two paths must agree there. The 9mo /
        12mo runs are multi-rank, so every GB / VGB propose there takes
        :meth:`_propose_orchestrated`.

        Before dispatching: clears ``gf_skip_partner_once``, runs the
        warm-start self-refit hook (:meth:`_warm_self_begin`) and, for a
        replace move with more than one candidate source
        (:meth:`_replace_passes`), runs one complete sweep per source
        (:meth:`_propose_replace_passes`) instead of one dispatch.

        Args:
            model (eryn.model.Model): Carrier of sampler information.
            state (GFState): Current state of the sampler.

        Returns:
            tuple[GFState, np.ndarray]: The state after the proposal and the
            bool ``(ntemps, nwalkers)`` accepted mask.
        """
        # only THIS propose's zero-peak skip may ask the leg runner to skip
        # the in-model partner; an earlier one's request is stale
        self.gf_skip_partner_once = False
        # warm-start self refit: adopt a newer epoch + choose this propose's
        # container (ONCE per propose, whatever the pass count)
        self._warm_self_begin()
        passes = self._replace_passes()
        if len(passes) > 1:
            return self._propose_replace_passes(model, state, passes)
        return self._propose_dispatch(model, state)

    def _propose_dispatch(self, model, state):
        """The single-pass propose: orchestrated when fanned out, else local.

        :meth:`_propose_orchestrated` when :attr:`fanout_active`, or when a
        fan-out is bound and ``GB_PROPOSE_ORCHESTRATE=1`` (default 0; unset
        in the 9mo / 12mo launchers); otherwise :meth:`_propose_legacy`.

        Args:
            model (eryn.model.Model): Carrier of sampler information.
            state (GFState): Current state of the sampler.

        Returns:
            tuple[GFState, np.ndarray]: As :meth:`propose`.
        """
        if self.fanout_active or (
            self.fanout is not None
            and os.environ.get("GB_PROPOSE_ORCHESTRATE", "0") == "1"
        ):
            return self._propose_orchestrated(model, state)
        return self._propose_legacy(model, state)

    # ---- zero-peak F-stat epoch: bookkeeping only (ruling 2026-10-10) ------

    def _band_counts_from_state(self, state) -> np.ndarray:
        """``(ntemps, nwalkers, num_bands)`` source census of ``state``.

        What ``BandSorter.get_band_info()["band_counts"]`` reports at the end
        of a normal propose -- alive leaves of the working branch, binned by
        their own f0 (coords column 1, mHz) with the sorter's
        ``searchsorted(..., side="right") - 1`` convention -- for a propose
        that builds no sorter. Leaves outside the band grid are not counted.
        Used only by :meth:`_propose_zero_peak_skip`.

        Args:
            state (GFState): The state to census.

        Returns:
            np.ndarray: int ``(ntemps, nwalkers, num_bands)``.
        """
        work_b = self._work_branch(state)
        inds = np.asarray(_to_numpy(work_b.inds), dtype=bool)
        f0_hz = np.asarray(_to_numpy(work_b.coords[..., 1]), dtype=float) / 1e3
        edges = np.asarray(_to_numpy(self.band_edges), dtype=float)
        nb = int(self.num_bands)
        b = np.searchsorted(edges, f0_hz, side="right") - 1
        valid = inds & (b >= 0) & (b < nb)
        out = np.zeros(inds.shape[:2] + (nb,), dtype=int)
        t_idx, w_idx, _l = np.nonzero(valid)
        np.add.at(out, (t_idx, w_idx, b[valid]), 1)
        return out

    def _propose_zero_peak_skip(self, model, state, engine_ntemps, nwalkers):
        """An F-stat RJ propose on a ZERO-PEAK epoch: bookkeeping only.

        USER RULING 2026-10-10: "when the F-stat literally has zero peaks,
        skip the F-stat RJ proposal and its in-model partner." 9mo job 753,
        gb_search_1: epochs 10-14 found 0 peaks, ``rj_fstat_search`` spent
        ~10 min a cycle proposing PRIOR births that accepted nothing and
        ``in_model_fstat`` then polished nothing new.

        Both propose bodies call this right after ``setup()``, so everything
        before it has run exactly as on a normal propose: the tempering-census
        tick, the leaf-cap arming, the per-walker valve bind
        (``_arm_search_stage``), the early valve adopt, and ``setup()``
        itself -- which ADVANCES THE REFIT CLOCK and FITS when the cadence is
        due (an epoch with peaks clears the skip there, and the same propose
        then runs normally).

        SKIPPED: births and deaths, the in-model repeats, the tempering
        swaps, the residual open/close, every fan-out command -- and, through
        ``gf_skip_partner_once``, the in-model partner that follows this move
        in its leg (``GFCombineMove._propose_leg``).

        KEPT, in the order the normal propose END runs them:

        * the per-band empty-band valve tick (``_update_band_shutoff``, the
          ``[GB_BAND_SHUTOFF status ...]`` line) on the designated move;
        * the designated updater's block (``leaf_cap_update``): the leaf
          caps, the per-(walker, band) search stage, the block-peak fold and
          the per-walker valve JUDGE (``_update_search_band_shutoff``) --
          gb_search_1 ends on that judge's ``_shutoff_w_pending``, so a skip
          that silenced it would hang the stage.

        Nothing changed the GB model, so ``state`` IS the post-propose state:
        it is judged and returned as it is.

        ⚠ FAN-OUT. A normal propose hands the judge the N-walker per-band
        cold lnL its ranks computed in ``gb_finish``; the head alone holds one
        walker block of the residual, so a head-local statistic would be the
        wrong shape (the RuntimeError ``_update_search_band_shutoff`` raises
        for it). No rank runs here, so there is no new measurement and the
        judge is told exactly that -- an all-NaN stash, i.e. this move
        observed nothing -- and judges on the peak the rest of the cycle
        accumulated, its own rule for an unobserved cell. The leaf caps need
        the real statistic, so under the fan-out they are NOT advanced on a
        skipped propose (warned once; caps are off in the v9 launchers).

        The skip itself is armed by
        :meth:`GBSpecialRJFStatGridMove._adopt_epoch_container`
        (``_fstat_zero_peak_epoch``) and gated by
        :meth:`GBSpecialRJFStatGridMove._fstat_zero_peak_skips`.

        Args:
            model: The engine model.
            state (GFState): The incoming state (also the returned one).
            engine_ntemps (int): Rung count of the engine's state.
            nwalkers (int): Walker count.

        Returns:
            tuple[GFState, np.ndarray]: ``state`` and an all-False
            ``(engine_ntemps, nwalkers)`` accepted mask.
        """
        k = getattr(self, "_fstat_zero_peak_epoch", None)
        if getattr(self, "gf_stage_kind", None) == "pe":
            logger.info(
                "[GB_FSTAT %s] epoch %s has 0 peaks: F-stat RJ births/deaths "
                "skipped this propose (bookkeeping only; a PE stage has no "
                "in-model partner to skip)", self.name, k)
        else:
            logger.info(
                "[GB_FSTAT %s] epoch %s has 0 peaks: F-stat RJ births/deaths "
                "and the in_model_fstat partner skipped this cycle "
                "(bookkeeping only)", self.name, k)
        self.gf_skip_partner_once = True
        fanned = bool(self.fanout_active)
        if fanned:
            # setup() may have just written this epoch; keep the head's
            # flush-before-the-ranks-read contract for the next directive
            self._flush_epoch_artifacts(getattr(self, "_fstat_epoch", None))
        try:
            if self._band_shutoff_enabled():
                self._update_band_shutoff(
                    self._band_occupancy_cold_max(state), state)
        except Exception:
            logger.warning(
                "%s: band-shutoff tick failed this propose; the valve is "
                "NOT running (streaks are frozen wherever they stood)",
                self.name, exc_info=True)
        if self.leaf_cap_update:
            band_counts = self._band_counts_from_state(state)
            if self._band_leaf_cap is not None:
                if not fanned:
                    self._update_band_leaf_caps(model, state, band_counts)
                elif not getattr(self, "_zero_peak_caps_warned", False):
                    self._zero_peak_caps_warned = True
                    logger.warning(
                        "[GB_FSTAT %s] zero-peak skip under the multi-rank "
                        "fan-out: the leaf caps are NOT advanced on a skipped "
                        "propose (their statistic needs the ranks' residual "
                        "blocks).", self.name)
            if fanned:
                self._stage_band_lls = np.full(
                    (int(nwalkers), int(self.num_bands)), np.nan)
                self._stage_band_gain = np.array(self._stage_band_lls)
                self._stage_band_lls_stamp = int(
                    getattr(self, "num_proposals", 0))
            self._update_search_stages(state, band_counts)
            self._fold_local_cold_peak(state)
            self._update_search_band_shutoff(model, state, band_counts)
        return state, np.zeros((engine_ntemps, nwalkers), dtype=bool)

    def _fanout_cmd(self, op, per_rank_payload, model):
        """Run ONE fan-out command; return ``({rank: reply}, token)``.

        EVERY compute rank -- the head included -- executes
        ``gf_serve(op, payload, clock, model)`` over its own walker block.
        ``merge`` is the identity here: the orchestrator merges the replies
        by hand, because each of the three commands merges differently.

        ``model`` is ``propose``'s own argument, closed over for the head's
        LOCAL body. ``WalkerFanout.run`` hands ``local_body`` its
        ``fanout.model``, which ``run_global_fit`` binds ONCE at setup and
        never refreshes -- the object eryn passes ``propose`` is the only
        one guaranteed to be this iteration's (the whole prologue, and
        ``_bind_parent_acs`` in particular, already works off it).

        The ``finally`` puts ``self.nwalkers`` / ``self.ntemps`` back to the
        head's N. ``gf_serve``'s own ``_exit_rank_block`` already restores
        them (together with ``time``, ``num_proposals``, ``_reseed_firing``,
        ``temper_vertical`` and the cap / shut-off tables), so this is belt
        and braces for the one attribute every flat ``(temp, walker, band)``
        index depends on -- a head-side read at B would silently address the
        wrong cells (site map risk 8). ``_prop_timer`` is restored for a
        different reason: a body BINDS it to its rank session's timer and
        ``_exit_rank_block`` deliberately does not put it back, so without
        this the head's ``[GB_TIMING]`` line (and any later head-side span)
        would land on a closed session's timer instead of the head's own
        whole-propose one.

        ``token`` is ``(seq, call_index)`` of THIS command as the ranks saw
        it: ``WalkerFanout.run`` publishes the command clock on
        ``fanout.clock`` BEFORE any body runs, so the head's read afterwards
        is the same pair the workers were sent. ``call_index`` is counted
        per ``(move, op)``, so only the token captured right after the
        OPENING ``gb_run_proposal`` identifies the session -- it cannot be
        re-derived from a later command's clock.

        Args:
            op (str): The command name (one of :data:`GB_OPS`, or
                :data:`GB_PARA_SEARCH_OP`).
            per_rank_payload (callable): ``fn(rank, w0, w1) -> payload`` for
                each compute rank's walker block.
            model: ``propose``'s model, used by the head's local body.

        Returns:
            tuple[dict, tuple]: ``({rank: reply}, (seq, call_index))``.
        """
        n_walkers = getattr(self, "nwalkers", None)
        n_temps = getattr(self, "ntemps", None)
        prop_timer = getattr(self, "_prop_timer", None)
        try:
            replies = self.fanout.run(
                op,
                move=getattr(self, "gf_move_name", None),
                per_rank_payload=per_rank_payload,
                # ``_m`` is ``fanout.model``; the head's body takes the model
                # ``propose`` was called with (see the docstring)
                local_body=lambda p, _m: self.gf_serve(
                    op, p, self.fanout.clock, model),
                merge=lambda r: r,
            )
        finally:
            self.nwalkers = n_walkers
            self.ntemps = n_temps
            self._prop_timer = prop_timer
        return replies, self._gb_session_token(self.fanout.clock)

    @staticmethod
    def _ro_table(arr):
        """A host COPY of a head-owned table, for shipping read-only.

        Args:
            arr (xp.ndarray or None): The table.

        Returns:
            np.ndarray or None: A numpy copy, or None.
        """
        return None if arr is None else np.array(_to_numpy(arr), copy=True)

    def _propose_orchestrated(self, model, state):
        """Head orchestrator: three commands over the walker blocks (four in
        one-walker replica mode).

        The prologue is ``_propose_legacy``'s, verbatim and head-only: the
        tempering-cadence census tick, the propose timer, the device
        pin/bind, the cold-row consistency check, the three early returns,
        ``self.nwalkers = N``, the reseed on the FULL sub-state, the cap
        arming and the REAL ``setup()`` (the F-stat fit, ``DONE.json`` and
        the eigen sidecar happen once, here). Then:
        ``gb_run_proposal`` -> ``gb_run_tempering`` (only when the head's
        gate fires) -> ``gb_finish``, each served by every compute rank over
        its own block, with the head merging in ``propose``'s own order.

        What stays here and can never move to a rank: the periodic wrap of
        the full branch (before the slices are cut), the scan-schedule and
        ``tmp_start`` draws (ONE stream for the whole ensemble),
        ``_temper_cadence_fire`` (it mutates a shared class census, so it
        fires exactly once), ``_adapt_band_temps`` (ONE ladder, from the
        SUMMED swap counters), ``_update_band_shutoff`` (a MAX over all N walkers),
        ``self.time += 1``, the band-info writes and
        ``_update_band_leaf_caps``.

        NEUTRAL BLOCKS. A block the head marks ``neutral`` runs nothing on
        its rank and replies with zeros; those zeros mean "nothing
        happened", NOT the block's state. Every merge below therefore skips
        a neutral block: its walkers keep the ``log_like`` they came in
        with, their band counts stay zero and their ``inds`` stay all-False
        (which is what "no alive sources" means -- exactly the condition
        that made the block neutral). The ONE exception is ``cap_stats``,
        which a neutral block computes too: those rows are the residual-
        window values the legacy computes for an empty walker, so the cap
        gate's walker-axis concatenation is always N rows and the caps never
        freeze because some block had nothing to do.

        ONE-WALKER REPLICA MODE (Plan 2). With N = 1 there are no walker
        blocks to split: every rank replicates the same walker and owns a
        static BAND range instead, so the finish merge is by owned physical
        SOURCE rather than by walker column (``_replica_merge_finish`` ->
        :func:`merge_owned_sources`; leaf SLOTS are not stable across the
        ranks, because ``_write_back_state`` renumbers them densely in
        frequency order), and a FOURTH command ``gb_sync`` ships the merged
        branch back to every rank for the authoritative residual rebuild that
        ``gb_finish`` skipped. See the merge loop and the ``gb_sync`` block
        below.

        THE PRODUCTION PROPOSE: every GB / VGB move of the multi-rank 9mo /
        12mo runs comes here through :meth:`_propose_dispatch`. After
        ``setup()`` the head also returns early on a zero-peak F-stat epoch
        (:meth:`_propose_zero_peak_skip`) and on an RJ move with no birth
        distribution; it checks the head's ACA width
        (:meth:`_check_block_aca_width`) and flushes the epoch artifacts
        (:meth:`_flush_epoch_artifacts`) before the first command. The
        per-rank payloads carry the epoch directive, the read-only tables
        (per-band and per-walker shut tables, caps, stage tables, sliced per
        block), the scan schedule, the clock values with the live
        per-propose knobs (:func:`gb_rank_live_attrs`), the warm-self /
        para-search / replace-pass choices and ``want_cap_stats``. After the
        merges the head adapts the band ladder once (permuted-swap counts,
        or the pooled vertical-swap census through the vertical-ladder
        adaptation), runs the empty-band valve tick
        (:meth:`_update_band_shutoff`), and on the designated
        ``leaf_cap_update`` move the cap gate (caps armed) or the valve-stash
        hand-over (caps off, the 9mo / 12mo case), the stage latch and the
        per-walker valve judge (:meth:`_update_search_band_shutoff`). Env
        knobs read here: ``GB_PROP_TIMING_SYNC`` (default 0),
        ``GB_BUFFER_PERSIST`` (default 1) and ``GB_COLD_RESEED_EVERY``
        (unset = off).

        Args:
            model (eryn.model.Model): Carrier of sampler information (its
                ACA is the head's own walker block).
            state (GFState): Current state of the sampler (all N walkers).

        Returns:
            tuple[GFState, np.ndarray]: The new state and the bool
            ``(ntemps, nwalkers)`` accepted mask.
        """
        # ---- prologue: ``_propose_legacy``'s, VERBATIM --------------------
        st_all = time.perf_counter()
        # LADDER DEBUG: one [GB_LADDER] line per propose (reset the latch).
        self._ladder_dbg_fired = False

        # Per-propose stage timing (GPU-efficiency diagnosis): one INFO line
        # per propose with the sorted stage breakdown. GB_PROP_TIMING_SYNC=1
        # synchronizes the CURRENT device at every span boundary so device
        # work is attributed to the launching stage; =all drains every run
        # device, which is what a multi-GPU box needs before any sub-stage
        # number can be trusted (see _prop_timer_sync_fn and the
        # _FSTAT_CTR_SUBSTAGES note). =0 (default) adds no sync at all.
        _tm_sync = None
        if self.backend.uses_cupy:
            _tm_sync = _prop_timer_sync_fn(
                self.xp,
                getattr(model.analysis_container_arr, "gpus", None),
                os.environ.get("GB_PROP_TIMING_SYNC", "0"),
            )
        self._prop_timer = tm = _ProposeTimer(sync_fn=_tm_sync)
        # PER-PROPOSE TRANSIENT, not move state. The cold-band-lnL arrays
        # are owned by the GB SUB-STATE (band_info); this is only a view
        # over them, resolved once per propose and dropped at the end,
        # exactly like ``_prop_timer`` above. Stashing it here rather than
        # threading ``state`` through _run_band_unit -> _run_in_model_repeats
        # keeps the plumbing to one line while leaving ownership with the
        # sub-state -- which is what makes the PURE in-model moves able to
        # observe at all (the valve is not live on them, so they have no
        # other route to the arrays).
        self._cold_lnl_view = cold_band_lnl(state, self.branch_name)
        # SINGLE-PROCESS block peak. Under the fan-out every rank (the head
        # included) re-allocates this per session from its own slice, and
        # the head folds the blocks back from the replies; without the
        # fan-out there is no serve and no reply, so the whole ensemble is
        # one block starting at w0 = 0 and the fold below is local.
        # Sized from ``state``, NOT ``self.nwalkers`` -- that attribute is
        # first assigned further down this method and does not exist on a
        # first propose (the 2026-09-27 VGB relaunch crash).
        self._cold_lnl_block_peak = self._alloc_cold_peak_from_state(state)
        # the valve's data term is recomputed once in every propose
        self._valve_dd = None
        # Tempering-cadence census: every propose of this branch ticks the
        # shared counter (see _temper_cadence_fire).
        GBSpecialBase._branch_propose_counts[self.branch_name] = (
            GBSpecialBase._branch_propose_counts.get(self.branch_name, 0) + 1
        )
        # [GB_ACCEPT rj-split] per-propose class counters + the per-band
        # birth-accept tally feeding the high-f barren-band shutoff
        # (user requests 2026-08-14). Both consumed in the propose-end
        # summary block.
        self._rj_split = {} if self.is_rj_prop else None
        # [FSTAT_CTR] per-propose census of lookup-miss fallback rows (the
        # live-cap reserve rows computed per round instead of at unit open);
        # bumped in _fstat_ctr_lookup, reported in the propose-end summary.
        self._fstat_ctr_fallback_rows = 0
        # (Band-shutoff bookkeeping is occupancy-based as of 2026-08-15 —
        # measured at propose end from the cold-chain state; no per-round
        # accumulator needed.)
        # SubBandBuffer cache: one allocation per signature, units rebind in
        # place. GB_BUFFER_PERSIST=1 (default) keeps the cached buffers
        # ACROSS proposals -- construction (thousands of per-cell container
        # builds, ~16 s at full band) happens once per signature per RUN and
        # later proposals only refill/rebind. GB_BUFFER_PERSIST=0 restores
        # the July proposal-scoped contract (drop + pool sweep at every
        # proposal exit) for memory-tight multi-branch runs where the other
        # modules need the buffers' GPU memory between GB proposals.
        if (os.environ.get("GB_BUFFER_PERSIST", "1") != "1"
                or getattr(self, "_prop_buffer_cache", None) is None):
            self._prop_buffer_cache = {}
        self._prop_buffer_builds = 0

        pin_main_device(self.xp, model.analysis_container_arr.gpus)
        # Run-time source of truth is the ACA that arrives with the model:
        # refresh the domain quantities and re-bind the parent engine (FD
        # prototype comp + move-level engine) if this ACA differs from the
        # one currently bound. All fills / likelihoods below go through
        # model.analysis_container_arr.
        self._configure_domain(model.analysis_container_arr)
        self._bind_parent_acs(model.analysis_container_arr)
        self.current_state = state
        # np.random.seed(10)
        # print("start stretch")

        # cold-row agreement between the main state and this branch's
        # sub-state (GF_SUBSTATE_CHECK=0 disables)
        self._check_substate_consistency(state, [self.branch_name])

        # The working ensemble is the SUB-STATE's tempered branch (module
        # ladder); the main state carries only the engine's cold chain, so
        # eryn-facing ``accepted`` arrays use the engine shape.
        work_in = self._work_branch(state)
        ntemps, nwalkers, nleaves_max, ndim = work_in.coords.shape
        engine_ntemps = state.log_like.shape[0]

        if not self.is_rj_prop and not np.any(work_in.inds):
            return state, np.zeros((engine_ntemps, nwalkers), dtype=bool)

        # Alive-only RJ variants (replace / removal-only) are no-ops on an
        # empty model -- their alive-only BandSorter cannot be built from
        # zero sources -- so return before constructing it. The gate is
        # rj_removal_only, NOT use_prior_removal: the search BIRTH move
        # carries use_prior_removal=True (prior-judged deaths) but births
        # from dead slots, so it MUST run on the zero-leaf search start.
        # (use_prior_removal in this gate silently no-opped rj_fstat_search
        # forever on GB_MODE=search -- the 3-month run's gb_search completed
        # with 0 sources, found 2026-08-13.)
        if (
            (self.rj_replace or self.rj_removal_only)
            and not np.any(work_in.inds)
        ):
            return state, np.zeros((engine_ntemps, nwalkers), dtype=bool)

        self.nwalkers = nwalkers
        self.ntemps = ntemps

        # --- reseed+replace combined proposal (v9 run, GB_COLD_RESEED_EVERY) --
        # Hosted on the SEARCH replace move. When armed it fires only 1-in-N
        # iterations; on the other N-1 the replace move is a COMPLETE no-op.
        # On the firing iteration this move does (see the run_proposal /
        # tempering sites below): multi-pass replace on temps < hottest, a
        # grandfathered cold->hot reseed on the hottest rung, in-model +
        # vertical swaps, then a forced fancy (permuted) swap round. Motivation
        # = the measured #2 sampling trap: a weak source's hot rungs go EMPTY
        # (RJ-killed at high beta) so tempering has nothing to transport down,
        # even though the ladder mixes freely (~83% swaps) and the true mode is
        # the global max. Deterministic injection -> SEARCH-ONLY (search-waiver
        # policy). GB_COLD_RESEED_EVERY<=0 (default) -> _reseed_host_armed False
        # -> this whole block is inert and v8 is bit-identical.
        self._reseed_firing = False
        if self._reseed_host_armed():
            if not self._cold_reseed_fire():
                # non-firing iteration: the replace host proposes nothing.
                return state, np.zeros(
                    (engine_ntemps, nwalkers), dtype=bool)
            self._reseed_firing = True
            # Reseed the hottest rung NOW -- BEFORE new_state=GFState(state,
            # copy=True) below, so ``work`` and ``band_sorter`` (built from
            # that copy) carry the reseed. Grandfathered: a direct clone, no
            # MH test. Replace then runs on temps < hottest only (the eligible
            # mask in run_proposal drops the hottest temp), so the hottest rung
            # keeps exactly this reseed. d_h/h_h are cold-only, so untouched;
            # a cloned cold column already satisfies the per-band caps.
            _sub = (getattr(state, "sub_states", None) or {}).get(
                self.branch_name)
            if _sub is not None and getattr(_sub, "tempered_initialized", False):
                _sub.reseed_cold_into_hottest(
                    perm=np.random.permutation(int(_sub.nwalkers)))
                logger.info(
                    "[GB_COLD_RESEED] %s: FIRING -- reseeded hottest rung "
                    "(%d walkers, permuted); replace passes=%d; every %s iters",
                    self.name, int(_sub.nwalkers),
                    self._cold_reseed_replace_passes(),
                    os.environ.get("GB_COLD_RESEED_EVERY"),
                )

        # Arm the per-band progressive leaf cap (search mode). The cap array
        # lives in ``state.band_info`` (HDF5-persisted); a fresh state
        # carries the -1 sentinel and is armed to ``leaf_cap_start`` here.
        # ``self._band_leaf_cap`` is a live numpy reference: the birth gate
        # in ``_run_rj_step`` reads it and ``_update_band_leaf_caps``
        # mutates it in place.
        self._band_leaf_cap = None
        self._cap_leaf_cap = None
        if self._leaf_cap_enabled and self.is_rj_prop:
            bi = state.sub_states[self.branch_name].band_info
            # The state's cap grid and the move's divisor must agree, or the
            # per-cell arrays and the per-cell indices mean different things.
            # (The resume guard in GBState catches a MISMATCHED STORE; this
            # catches a mis-wired move against a correct state.)
            _stored_cells = len(np.asarray(bi["cap_edges"])) - 1 if (
                "cap_edges" in bi) else self.num_bands
            if int(_stored_cells) != int(self.num_cap_cells):
                raise ValueError(
                    f"{self.name}: cap grid mismatch -- the move is built "
                    f"with cap_divisor={self.cap_divisor} "
                    f"({self.num_cap_cells} cap cells over "
                    f"{self.num_bands} sub-bands) but the state carries "
                    f"{_stored_cells} cap cells. Pass the SAME "
                    f"GBSettings.cap_divisor to the move builder and to "
                    f"GBState.initialize_band_information(cap_edges=...)."
                )
            # Same COUNT does not mean same GRID: a nested and a staggered
            # grid at the same divisor have identical lengths but shifted
            # edge values (GB_CAP_STAGGER). Compare values, not just size.
            # NOTE (overlap, 2026-08-23): cap_overlap_frac widens cell
            # SPANS only -- the stored edge array is identical at any
            # overlap, so resumes across an overlap change pass BY DESIGN
            # (that is the intended rewind workflow), and neither the
            # store nor band_info records a cell width or overlap value
            # that could mismatch. Enforcement semantics change from the
            # next propose on; the stored cap/iters/best arrays keep their
            # per-cell meaning unchanged.
            if "cap_edges" in bi and not np.allclose(
                np.asarray(bi["cap_edges"], dtype=float),
                _to_numpy(self.cap_edges), rtol=0.0, atol=1e-12,
            ):
                raise ValueError(
                    f"{self.name}: cap grid mismatch -- the move's cap "
                    f"edges (cap_stagger={self.cap_stagger}) differ in "
                    f"VALUE from the state's stored cap_edges at the same "
                    f"cell count. Pass the SAME GBSettings.cap_stagger "
                    f"(GB_CAP_STAGGER) to the move builder and to the "
                    f"state initialization; changing it on an existing "
                    f"store requires a fresh store."
                )
            _pw_arm = self._cap_per_walker
            ensure_leaf_cap_fields(bi, self.num_bands, per_walker=_pw_arm)
            ensure_cap_cell_fields(bi, self.num_cap_cells,
                               staggered=self.cap_stagger,
                               per_walker=_pw_arm)
            cap_arr = self._cap_state_arrays(bi)[0]
            if np.all(cap_arr < 0):
                cap_arr[:] = int(self.leaf_cap_start)
                # PER-WALKER: ``band_leaf_cap`` is a mirror at EVERY
                # divisor now (the gate reads the ``_w`` family), so it has
                # to be armed here too -- including on the band grid, where
                # the shared code leaves it to the gate array that no
                # longer exists.
                if _pw_arm or not self._cap_is_band_grid:
                    bi["band_leaf_cap"][:] = int(self.leaf_cap_start)
                # Overlap echo: geometry in FD bins (w = s/(1-p), core =
                # s - 2x; s = the median cap-cell stride -- uniform grids
                # have one stride, get_n grids vary per band).
                _ov_txt = ""
                if self.cap_overlap_frac > 0.0:
                    _p = self.cap_overlap_frac
                    _s_bins = float(np.median(
                        _to_numpy(self._cap_band_step))) / float(self.df)
                    _w_bins = _s_bins / (1.0 - _p)
                    _core_bins = 2.0 * _s_bins - _w_bins
                    _ov_txt = (
                        f", overlap {_p:g}: width {_w_bins:g} bins, "
                        f"core {_core_bins:g}"
                    )
                logger.info(
                    f"{self.name}: armed leaf cap at "
                    f"{int(self.leaf_cap_start)} for "
                    f"{cap_arr.shape[-1]} "
                    + ("cap cells " if (not self._cap_is_band_grid or _pw_arm)
                       else "bands ")
                    + f"(divisor {self.cap_divisor} over "
                    f"{self.num_bands} sub-bands"
                    + (", STAGGERED grid" if self.cap_stagger else "")
                    + (f", PER-WALKER x{cap_arr.shape[0]} walkers"
                       if _pw_arm else "")
                    + _ov_txt
                    + ")."
                )
            self._cap_leaf_cap = cap_arr
            # ``_band_leaf_cap`` stays the ARMED flag + the band-resolution
            # mirror the shutoff rule and the monitor read; every cap
            # decision reads ``_cap_leaf_cap``.
            self._band_leaf_cap = bi["band_leaf_cap"]
            self._mirror_band_leaf_cap(bi)
            self._log_per_walker_arm(cap_arr)
        elif self._leaf_cap_enabled and (
            self._cap_per_walker
            or not self._cap_is_band_grid
            or float(getattr(self, "cap_overlap_frac", 0.0) or 0.0) > 0.0
        ):
            # READ-ONLY cap reference for non-RJ moves: they never arm or
            # advance caps (the RJ branch above owns that), but their
            # in-model repeats move f0 and must respect the same occupancy
            # constraint through the CAP DRIFT GATE. Reference only -- no
            # arming, no mirroring, no counter updates here. At divisor 1
            # (+overlap) the band arrays ARE the cell arrays.
            bi = state.sub_states[self.branch_name].band_info
            if self._cap_per_walker:
                # Non-RJ moves read the SAME per-walker array the RJ move
                # arms; falling back to the 1-D mirror here would let an
                # in-model drift gate admit an entry against the ensemble
                # MAXIMUM allowance instead of the mover's own.
                if bi.get("cap_cell_leaf_cap_w") is not None:
                    self._cap_leaf_cap = bi["cap_cell_leaf_cap_w"]
            elif self._cap_is_band_grid:
                if bi.get("band_leaf_cap") is not None:
                    self._cap_leaf_cap = bi["band_leaf_cap"]
            elif bi.get("cap_cell_leaf_cap") is not None:
                self._cap_leaf_cap = bi["cap_cell_leaf_cap"]

        # Arm the per-(walker, band) search stage. Like the cap above this
        # is a LIVE reference into ``state.band_info`` -- the latch mutates
        # it in place and the store persists it -- plus the derived floor
        # table every enforcement site gathers from. Both are ``None`` with
        # the feature off, which is exactly what keeps the scalar path
        # bit-identical.
        self._arm_search_stage(state)

        # The persisted barren-band valve, adopted BEFORE anything reads it
        # (the RJ subset filter, the head's table ship) and before setup()'s
        # epoch install syncs against it. Designated move only; a no-op
        # after the first propose of the process.
        self._band_shutoff_adopt_early(state)

        # Run any move-specific setup.
        self.setup(model, state.branches)
        self.num_proposals += 1

        # ZERO-PEAK F-stat epoch (user ruling 2026-10-10): bookkeeping only.
        # AFTER setup() (the refit clock has advanced and a due fit has run --
        # one that found peaks clears this) and BEFORE the no-distribution
        # return below, which would silence the valve judge.
        if getattr(self, "_fstat_zero_peak_epoch", None) is not None:
            return self._propose_zero_peak_skip(
                model, state, engine_ntemps, nwalkers)

        # An RJ move without a proposal distribution (e.g. search/refit
        # variants whose setup() has not produced one yet) cannot run. Pure
        # in-model moves don't need one.
        if self.is_rj_prop and self.rj_proposal_distribution is None:
            return state, np.zeros((engine_ntemps, nwalkers), dtype=bool)

        # ---- end of the verbatim prologue ---------------------------------
        fanout = self.fanout
        layout = fanout.layout
        branch = self.branch_name
        N = int(nwalkers)
        num_bands = len(self.band_edges) - 1

        if self.fanout_active:
            # the head's ACA must carry exactly its own walker block: every
            # flat (temp, walker, band) index below is computed against N
            # while the fills run against these rows (spec, ACA-width rule)
            self._check_block_aca_width(model.analysis_container_arr)
            # ``setup()`` above may have written a NEW epoch; the ranks open
            # those files from the shared filesystem on the very next message
            self._flush_epoch_artifacts(getattr(self, "_fstat_epoch", None))

        new_state = GFState(state, copy=True)
        assert new_state.log_like is not None

        # the copy's working branch: a view over new_state's sub-state arrays
        work = self._work_branch(new_state)
        band_temps_host = np.array(
            state.sub_states[branch].band_info["band_temps"], copy=True)
        self._ladder_clock = np.array(
            state.sub_states[branch].band_info["band_ladder_clock"], copy=True)

        self.mempool.free_all_blocks()

        # make sure all periodic parameters have been put into their range.
        # The FULL branch, ONCE, and BEFORE the slices are cut -- a rank
        # never wraps (it would wrap only its own block, and the head's
        # merge target would then hold unwrapped coordinates).
        work.coords[:] = self.periodic.wrap(
            {branch: work.coords[:].reshape(ntemps * nwalkers, nleaves_max, ndim)}
        )[branch].reshape(ntemps, nwalkers, nleaves_max, ndim)

        if self.use_prior_removal or self.rj_replace:
            keep_all_inds = False
        else:
            keep_all_inds = True

        # The rank stand-in for ``setup()``: the epoch THIS head just
        # installed (``_install`` sets ``_fstat_epoch``), which every rank
        # loads from the epoch directory -- never a fit.
        directive = {
            "epoch": getattr(self, "_fstat_epoch", None),
            "ctr_table": self._fstat_ctr_table_active() is not None,
        }

        # ONE scan schedule for the whole ensemble, drawn HERE on
        # ``model.random`` with N walkers and shipped per block. The draw is
        # the first ``model.random`` consumer inside ``run_proposal``, so a
        # rank that receives one consumes nothing for it.
        units = self.band_units if self.num_bands > 1 else 1
        _per_walker_start = bool(self.band_unit_start_per_walker) and units > 1
        _per_walker_dir = bool(self.band_unit_dir_per_walker) and units > 2
        _unit_starts, _unit_dirs = _draw_unit_scan_schedule(
            model.random, N, units, _per_walker_start, _per_walker_dir,
        )
        # The FULL N-walker schedule. Every rank ALSO logs its own block's
        # slice from inside ``run_proposal`` (rank-tagged there), so the head
        # prints TWO [GB_UNIT_SCAN] lines per propose -- this ensemble-wide
        # one, which is the one to read, and its own block's. Suppressing the
        # second would mean a new flag through ``run_proposal``'s Task 2
        # signature; the duplicate is the smaller cost.
        logger.info(
            _format_unit_scan_schedule(
                _unit_starts, _unit_dirs, units, name=self.name
            )
        )

        def _sched_block(w0, w1):
            """This block's slice of the ensemble scan schedule ``(starts, dirs)``."""
            starts = (_unit_starts if np.ndim(_unit_starts) == 0
                      else _unit_starts[w0:w1])
            dirs = (_unit_dirs if np.ndim(_unit_dirs) == 0
                    else _unit_dirs[w0:w1])
            return (starts, dirs)

        clock_vals = {
            "time": int(self.time),
            "num_proposals": int(self.num_proposals),
            "reseed_firing": bool(getattr(self, "_reseed_firing", False)),
            "temper_vertical": bool(getattr(self, "temper_vertical", False)),
            "branch_propose_count": int(
                type(self)._branch_propose_counts.get(branch, 0)),
            # The stage combine stamps gf_iteration on the HEAD's move only;
            # ranks never see a combine, so the F-stat refit clock would stop
            # advancing on them without this. Shipped as the raw stamp so a
            # rank's own _fstat_clock does the same change-detection the head
            # does, rather than trusting a pre-counted total.
            "gf_iteration": (None if getattr(self, "gf_iteration", None) is None
                             else int(self.gf_iteration)),
            # The stage profile / PE declarations live on the HEAD's move
            # object only; the ranks run their bodies under these values
            # (see GB_RANK_LIVE_ATTRS -- jobs 675-695 ran stage 3's
            # opt_snr 5 and prior births on one walker in four).
            "live_attrs": gb_rank_live_attrs(self),
        }
        # READ-ONLY copies: the head arms, advances and persists these, and
        # a rank must never see them move under it mid-propose.
        #
        # ``band_leaf_cap`` and ``rj_band_shutoff`` stay PER BAND and so are
        # shared by every rank verbatim. ``cap_leaf_cap`` is per band too --
        # UNTIL the per-walker mode gives it a walker axis, and then it must
        # be SLICED to the rank's block: a rank runs with
        # ``self.nwalkers = B`` and every cap lookup indexes with a
        # BLOCK-LOCAL walker index, so shipping the full N-row table would
        # score block-local walker 0 against global walker 0's allowance on
        # every rank. Silent -- the indices stay in range on every rank --
        # which is why the slice lives with the payload and not in the gate.
        # Same rule, same place, as ``_sched_block`` for the per-walker scan
        # schedule.
        _cap_table_full = self._cap_leaf_cap
        _cap_is_pw = np.ndim(_cap_table_full) == 2
        tables = {
            "band_leaf_cap": self._ro_table(self._band_leaf_cap),
            "rj_band_shutoff": self._ro_table(
                getattr(self, "_rj_band_shutoff", None)),
        }
        if not _cap_is_pw:
            tables["cap_leaf_cap"] = self._ro_table(_cap_table_full)
        _seed_base = int(fanout.clock.get("seed_base") or 0)
        # The head owns the "does this block run at all" decision: a rank
        # can never return early on its own without desynchronizing the
        # command count (and ``_temper_cadence_fire``'s shared census).
        #
        # THE GATE IS THE LEGACY'S OWN ``keep_all_inds`` GATE VARIABLES
        # (``use_prior_removal or rj_replace`` == ``not keep_all_inds``
        # above, verbatim from ``_propose_legacy``), applied per BLOCK.
        # Those moves act on ALIVE leaves only, so their ``BandSorter`` is
        # built ``coords[inds]`` (gbbands) -- a block with no alive source
        # gives a ZERO-SOURCE sorter, with nothing to propose on and nothing
        # to accept, which is exactly what a neutral reply reports (see the
        # NEUTRAL BLOCKS paragraph of this method's docstring).
        #
        # NOT the same set as the legacy's whole-ensemble early return
        # (``rj_replace or rj_removal_only``, see the empty-model early
        # returns above): that gate asks
        # "can this move run at all" and deliberately EXCLUDES
        # ``use_prior_removal``, because the search BIRTH move carries it
        # and must still run on a zero-leaf start (the 2026-08-13 defect).
        # Here the question is the narrower "does this block's alive-only
        # sorter have anything to act on", which is why the two differ.
        neutral = {}
        for _r in layout.compute_ranks:
            _w0, _w1 = layout.block_of(_r)
            neutral[_r] = bool(
                (self.use_prior_removal or self.rj_replace)
                and not np.any(work.inds[:, _w0:_w1]))

        # one-walker replica mode: every rank replicates the SAME walker but
        # statically owns a band range, so the head computes ONE static
        # split (by band count, or by the subclass's per-band weights) and
        # ships each rank its own range plus its replica identity.
        _replica = self._replica_active()
        _band_ranges = None
        if _replica:
            # SOURCE-WEIGHTED only under the opt-in routing knob. The weights
            # are the difference between ~50% and ~100% dispersal efficiency
            # (the galaxy is not uniform in frequency, so an equal-BAND-COUNT
            # split hands the low-f rank most of the load) -- but they also
            # change WHICH rank owns which band, and therefore which stream
            # proposes it. That is the only behaviour on this branch that
            # differs at a shape the legacy layout already accepted, namely
            # one-walker replica mode. Gating it here is what makes a
            # one-walker run bit-identical to ``dev`` with the knob unset.
            # TODO(gpu-routing): drop the conditional and always weight, when
            # GF_GPU_ROUTING's default flips (see ranks.GPU_ROUTING_ENV).
            _weights = (
                self._replica_band_weights(work)
                if bool(getattr(layout, "gpu_routing", False))
                else None
            )
            _band_ranges = replica_band_ranges(
                self.num_bands, layout.n_replicas, weights=_weights
            )
            # The band-range assignment, logged whenever it changes (the
            # source-weighted cut moves with births and deaths): the line
            # that shows the within-walker split is live, and the per-range
            # load it balances -- the G5 imbalance readout.
            if tuple(_band_ranges) != getattr(self, "_replica_ranges_logged", None):
                self._replica_ranges_logged = tuple(_band_ranges)
                _loads = ("" if _weights is None else
                          "; alive cold sources per range " + " / ".join(
                              str(int(np.sum(np.asarray(_weights)[a:b])))
                              for a, b in _band_ranges))
                logger.info(
                    "[GB_REPLICA %s] band split over R=%d replica(s) per walker "
                    "block (%s): %s%s", self.name, int(layout.n_replicas),
                    "source-weighted" if _weights is not None
                    else "equal band count",
                    ", ".join(f"replica {i} -> bands [{a}, {b})"
                              for i, (a, b) in enumerate(_band_ranges)),
                    _loads)

        def _common(rank, w0, w1):
            """Payload keys EVERY command needs (``_enter_rank_block``)."""
            # The shared tables plus THIS block's cap slice (per-walker
            # mode only; shared caps stay in ``tables`` untouched).
            _tab = tables if not _cap_is_pw else {
                **tables,
                "cap_leaf_cap": self._cap_table_for_block(
                    _cap_table_full, w0, w1),
            }
            # The per-(walker, band) stage family: SLICED to this block for
            # the same reason the cap is (see the comment above). Absent
            # keys simply mean the feature is off on this move, and the
            # rank's ``tables.get`` then installs None -- the scalar path.
            for _k, _t in (("snr_lim_table", self._snr_lim_table),
                           ("stage_table", getattr(self, "_stage_table", None)),
                           ("rj_band_shutoff_w",
                            getattr(self, "_rj_band_shutoff_w", None))):
                if _t is not None:
                    if _tab is tables:
                        _tab = dict(tables)
                    _tab[_k] = self._ro_table(
                        self._snr_lim_table_for_block(_t, w0, w1))
            return {
                "ntemps": int(ntemps),
                "nwalkers": int(w1 - w0),
                "keep_all_inds": keep_all_inds,
                "clock_vals": clock_vals,
                "tables": _tab,
                # distinct per rank AND per propose: a constant seed would
                # restart every rank's _temper_rng on the same stream every
                # iteration.
                #
                # ``None`` AT ONE COMPUTE RANK (fix round 5). There is no
                # rank to separate from there, and stamping a derived seed
                # made ``_make_temper_rng`` take a different branch than the
                # one ``_propose_legacy`` takes in the same configuration --
                # a live legacy-vs-orchestrator divergence on every run with
                # ``temper_vertical`` on. ``None`` falls the rank body
                # through to the SHARED ``gf_temper_seed_base`` derivation.
                "rank_seed": (
                    None if layout.is_single()
                    else int(derive_rank_seed(_seed_base, layout, rank))
                    + 1000003 * int(self.num_proposals)
                ),
                # one-walker replica mode: this rank's static band-range
                # ownership and its (index, count) identity; None otherwise.
                "band_range": (
                    None if _band_ranges is None
                    else _band_ranges[layout.replica_index(rank)]
                ),
                "replica": (
                    (layout.replica_index(rank), layout.n_replicas)
                    if _replica else None
                ),
            }

        # ---- command 1: gb_run_proposal (opens the session) ---------------
        def _payload_proposal(rank, w0, w1):
            """The ``gb_run_proposal`` payload of one rank's walker block."""
            payload = _common(rank, w0, w1)
            payload.update({
                "neutral": neutral[rank],
                # shipped for EVERY block, neutral included: the slice is
                # what sizes a neutral reply's d_h/h_h
                "state": slice_state(new_state, w0, w1, sub_states=[branch]),
                "directive": directive,
                "band_temps": band_temps_host,
                "ladder_clock": self._ladder_clock,
                "scan_schedule": _sched_block(w0, w1),
                "engine_ntemps": int(engine_ntemps),
                # Multi-pass replace: which candidate container THIS command
                # draws from. None for every other move and for a
                # single-pass replace, so the payload is unchanged there.
                "replace_pass_source": getattr(
                    self, "_replace_pass_source", None),
                # warm-start self refit: the head's epoch + container choice
                # for THIS propose (None off the warm moves / with it off)
                "warm_self": getattr(self, "_warm_self_directive", None),
                # GB parallel residual search: the head's adopted epoch
                # (None off rj_para_search_pe)
                "para_search": getattr(self, "_para_search_directive", None),
            })
            return payload

        replies_p, session = self._fanout_cmd(
            "gb_run_proposal", _payload_proposal, model)

        prop_counts_sum = np.zeros((2, ntemps, num_bands), dtype=np.int64)
        acc_counts_sum = np.zeros((2, ntemps, num_bands), dtype=np.int64)
        # the COLD rows kept per walker for the [GB_ACCEPT] decomposition:
        # (2, N, num_bands), row 0 = RJ, row 1 = in-model
        cold_prop = np.zeros((2, N, num_bands), dtype=np.int64)
        cold_acc = np.zeros((2, N, num_bands), dtype=np.int64)
        alive_per_temp = np.zeros(ntemps, dtype=np.int64)
        drift_max, at_cap_total = 0.0, 0
        # ``block_of`` IS NO LONGER A PARTITION (2026-09-23). At R > 1 the R
        # replicas of a block return the SAME ``[w0, w1)``, so which of these
        # reductions is correct depends on what the quantity means:
        #
        #   * BAND-DISJOINT per-rank counters (the propose/accept counts, the
        #     per-walker cold rows) must ACCUMULATE -- each replica reports
        #     only its own owned bands, so the sum over a group is the union.
        #     ``=`` would keep whichever rank came last and silently drop the
        #     rest of the band grid.
        #   * PER-WALKER quantities (the cold log-likelihood, the alive
        #     census) must come from ONE representative per block; summing
        #     them over replicas multiplies by R.
        for rank in layout.compute_ranks:
            w0, w1 = layout.block_of(rank)
            rep = replies_p[rank]
            _is_lead = layout.is_block_lead(rank) if hasattr(
                layout, "is_block_lead") else True
            # a neutral block replies with ZERO counters, so the sums and
            # the per-walker cold rows below are correct for it as they are
            prop_counts_sum += np.asarray(rep["prop_counts"], dtype=np.int64)
            acc_counts_sum += np.asarray(rep["acc_counts"], dtype=np.int64)
            _cold = np.asarray(rep["cold_counts"], dtype=np.int64)
            # ``+=``, not ``=``: band-disjoint across a block's replicas.
            # Identical to ``=`` at R == 1, where the array starts zeroed and
            # each slice is written exactly once.
            cold_prop[:, w0:w1] += _cold[0]
            cold_acc[:, w0:w1] += _cold[1]
            if _is_lead:
                # Each replica's sorter still carries the head's stale copies
                # of its group-mates' bands, so every replica reports the
                # WHOLE block's alive count -- summing them inflated this log
                # line by exactly R in one-walker replica mode.
                alive_per_temp += np.asarray(rep["alive_per_temp"], dtype=np.int64)
            drift_max = max(drift_max, float(rep["drift"] or 0.0))
            at_cap_total += int(rep["rj_at_cap"] or 0)
            if neutral[rank] or not _is_lead:
                continue  # zeros are "nothing happened", not this block's ll
            new_state.log_like[0, w0:w1] = np.asarray(rep["log_like_cold"])
        logger.info(
            "Alive sources per temp after run_proposal (all blocks): %s; "
            "max block drift %.3e; rj rows at cap %d",
            alive_per_temp.tolist(), drift_max, at_cap_total,
        )

        # ---- VERTICAL-SWAP LADDER CENSUS, POOLED OVER THE BLOCKS ---------
        # Each rank banked its own (num_bands, ntemps - 1) counts per repeat
        # inside its in-model loop (``_vertical_ladder_bank``) and shipped
        # them in the propose reply. They are summed HERE and nowhere else.
        #
        # ⚠ WHY THE HEAD AND NOT THE RANK. ``band_temps`` has a band axis
        # and NO walker axis -- one ladder per band, shared by every walker.
        # Four ranks each adapting from their own single walker would write
        # four different ladders for the same band and the merge would
        # silently keep one. That is the rule the permuted path already
        # states at its own ``_adapt_band_temps`` call, and it is what the
        # user asked for: "adapt the temperature rungs based on the swaps
        # accepted across the 4 walkers" (2026-09-25).
        #
        # A block that ran no vertical sweep replies None -> treat as zeros.
        _vert_acc = np.zeros((num_bands, ntemps - 1), dtype=np.int64)
        _vert_prop = np.zeros((num_bands, ntemps - 1), dtype=np.int64)
        _vert_wanted = np.zeros(ntemps - 1, dtype=np.int64)
        for rank in layout.compute_ranks:
            rep = replies_p[rank]
            if rep.get("vert_ladder_wanted") is not None:
                _vert_wanted += np.asarray(rep["vert_ladder_wanted"], dtype=np.int64)
            _vp, _va = rep.get("vert_ladder_prop"), rep.get("vert_ladder_acc")
            if _vp is None or _va is None:
                continue
            # Band-disjoint across a block's replicas, walker-summed across
            # blocks: SUM is right in both layouts, exactly as it is for the
            # permuted band_swaps_* counters below.
            _vert_prop += np.asarray(_vp, dtype=np.int64)
            _vert_acc += np.asarray(_va, dtype=np.int64)

        # TEMPERING
        self.temperature_control.swaps_accepted = np.zeros(ntemps - 1)
        self.temperature_control.swaps_proposed = np.zeros(ntemps - 1)

        # Zero counters when the gate does not fire: ``accumulate_swaps``
        # still runs below, exactly as it does in ``_propose_legacy``.
        band_swaps_accepted = np.zeros((num_bands, ntemps - 1), dtype=np.int64)
        band_swaps_proposed = np.zeros((num_bands, ntemps - 1), dtype=np.int64)

        # Safety for the temper relocation (user ruling 2026-08-14: swaps
        # run inside rj_prior_removal, not the fstat-birth move): a move
        # designated as the swap carrier whose gate can never fire must
        # SAY so -- a silently frozen temperature ladder is a correctness
        # bug, not a tuning choice.
        if (
            self.run_swaps
            and (self.temperature_control is None or self.ntemps <= 1)
            and not getattr(self, "_run_swaps_skip_warned", False)
        ):
            self._run_swaps_skip_warned = True
            logger.warning(
                "%s: run_swaps=True but tempering cannot run "
                "(temperature_control=%s, ntemps=%d) -- band-temperature "
                "swaps are NOT happening through this move.",
                self.name,
                "set" if self.temperature_control is not None else "None",
                self.ntemps,
            )
        # ---- command 2: gb_run_tempering (head decides, once) -------------
        if (
            self.temperature_control is not None
            and self.ntemps > 1
            and (
                (
                    self.time % 1 == 0
                    and (self.is_rj_prop or self.swap_on_in_model)
                    and self.run_swaps
                    # cadence LAST: only consumes the per-branch budget when
                    # every other gate already passed (see _temper_cadence_fire).
                    and self._temper_cadence_fire()
                )
                # reseed+replace combined proposal (v9): the firing iteration
                # ALWAYS ends on a fancy (permuted) swap round -- "make sure it
                # does this" -- regardless of the move's normal run_swaps /
                # cadence gate. run_swaps False short-circuits before
                # _temper_cadence_fire, so its counter is not touched here.
                or getattr(self, "_reseed_firing", False)
            )
        ):
            st_temp = time.perf_counter()
            # the per-propose start class, drawn on the head so every block
            # sweeps the same band classes in the same order
            _units_t = self.band_units if self.num_bands > 1 else 2
            tmp_start = int(np.random.randint(_units_t))

            def _payload_temper(rank, w0, w1):
                """The ``gb_run_tempering`` payload of one rank's walker block."""
                payload = _common(rank, w0, w1)
                payload.update({
                    "session": session,
                    "band_temps": band_temps_host,
                    "tmp_start": tmp_start,
                })
                return payload

            replies_t, _ = self._fanout_cmd(
                "gb_run_tempering", _payload_temper, model)
            _t_drift = 0.0
            for rank in layout.compute_ranks:
                w0, w1 = layout.block_of(rank)
                rep = replies_t[rank]
                # Band-disjoint across a block's replicas -> SUM is the union
                # (the swap counters have a band axis, not a walker axis).
                band_swaps_accepted += np.asarray(
                    rep["band_swaps_accepted"], dtype=np.int64)
                band_swaps_proposed += np.asarray(
                    rep["band_swaps_proposed"], dtype=np.int64)
                _t_drift = max(_t_drift, float(rep["drift"] or 0.0))
                # ...but the cold lnL is PER WALKER, so take one
                # representative per block rather than letting the last
                # replica win (see the reduction note in the propose merge).
                _is_lead = layout.is_block_lead(rank) if hasattr(
                    layout, "is_block_lead") else True
                if neutral[rank] or not _is_lead:
                    continue
                new_state.log_like[0, w0:w1] = np.asarray(rep["log_like_cold"])
            # TODO(Task 3 fix round): ``census`` is None in every reply today
            # (run_tempering's GB_TEMPER_SKIP_EMPTY census is a local), so
            # the pooled [GB_TEMPER_SKIP] line cannot be built here yet.

            # ONE ladder, adapted ONCE from the POOLED swap counters --
            # exactly the in-process call at the end of ``run_tempering``. A rank
            # never adapts (it passes adapt_band_temps=False): the band ladder
            # has no walker axis, so per-rank adaptation would diverge silently.
            # THE MODULE-LEVEL ``cp``, which is what ``_adapt_band_temps``
            # itself uses (``cp.maximum`` / ``cp.diff`` / ``cp.exp`` on these
            # very arrays): on a cupy box the ladder step must run on the
            # device the legacy ran it on, and mixing a ``self.xp`` (numpy)
            # array into those calls is the module-cp-vs-force_backend trap.
            _band_temps = cp.asarray(band_temps_host)
            self._adapt_band_temps(
                _band_temps,
                cp.asarray(band_swaps_accepted),
                cp.asarray(band_swaps_proposed),
            )
            band_temps_host = np.array(_to_numpy(_band_temps), copy=True)
            _ladder_adapted = True
            logger.info(
                "Runtime of %s tempering is %s seconds (max block drift "
                "%.3e).", self.name,
                round(time.perf_counter() - st_temp, 3), _t_drift,
            )
        else:
            _ladder_adapted = False

        # ---- LADDER ADAPTATION FROM THE VERTICAL SWAPS -------------------
        # THE HOLE THIS CLOSES. ``_adapt_band_temps`` is reachable from
        # exactly one place, the permuted-swap block above, so
        # GB_RUN_FANCY_TEMPERING=0 does not merely stop those swaps -- it
        # FREEZES THE LADDER for the whole run, silently. Measured on the
        # job-621 checkpoint: all 1232 bands still carried one identical
        # 1.2-geometric ladder after a full in-model block, and every
        # band_swaps_* counter was zero.
        #
        # ``_vertical_adapt_ladder`` already existed for this and was wired
        # into ``_propose_legacy`` only -- the same fan-out gap the in-model
        # GROUP rule had. Here it runs on the POOLED counts, so the ladder
        # is steered by the swaps accepted across all four walkers.
        #
        # Only when the permuted path did NOT already adapt this propose:
        # both routes call the same ``_adapt_band_temps`` on the same array,
        # and adapting twice in one propose would take two ladder steps for
        # one measurement.
        self._warn_untried_pairs(_vert_wanted, _vert_prop + band_swaps_proposed)
        if not _ladder_adapted and int(_vert_prop.sum()) > 0:
            self._vert_ladder_prop = _vert_prop
            self._vert_ladder_acc = _vert_acc
            _bt = cp.asarray(band_temps_host)
            if self._vertical_adapt_ladder(_bt):
                band_temps_host = np.array(_to_numpy(_bt), copy=True)
            self._vertical_ladder_reset()

        # ---- command 3: gb_finish (write back, rebuild, close) ------------
        # ⚠ THE PER-WALKER VALVE NEEDS THIS TOO, EVEN WITH CAPS OFF.
        # ``cap_stats`` is the only place a (nwalkers, nbands) cold lnL is
        # assembled on the head -- every block ships its rows and they are
        # concatenated on the walker axis below. The per-(walker, band) RJ
        # shutoff valve consumes exactly that array.
        #
        # Gating the request on ``_band_leaf_cap is not None`` meant that
        # with LEAF CAPS OFF -- this run, GB_LEAF_CAP_START empty -- the
        # ranks were never asked, nothing was stashed, and
        # ``_shutoff_band_lls`` fell through to ``_cap_stats_local`` ON THE
        # HEAD. That routine is rank-LOCAL (its docstring: "compute the
        # block and hand the head the pieces"), so on the head it returns
        # ONE block: a (1, nbands) statistic against a (nwalkers, nbands)
        # valve, which is the shape check that killed the run:
        #
        #   RuntimeError: rj_fstat_search: the per-walker RJ valve received
        #   a (4, 1232) cold census and a (1, 1232) lnL statistic
        #
        # Only reachable once rj_fstat_search -- the single designated
        # ``leaf_cap_update`` move -- completes a propose, which is why it
        # survived several runs that died earlier in the cycle.
        want_cap_stats = bool(
            self.leaf_cap_update
            and (self._band_leaf_cap is not None
                 or self._search_shutoff_per_walker))

        def _payload_finish(rank, w0, w1):
            """The ``gb_finish`` payload of one rank's walker block."""
            payload = _common(rank, w0, w1)
            payload.update({
                "session": session,
                "want_cap_stats": want_cap_stats,
            })
            return payload

        replies_f, _ = self._fanout_cmd("gb_finish", _payload_finish, model)

        sub = new_state.sub_states[branch]
        band_counts = np.zeros((ntemps, N, num_bands), dtype=int)
        # neutral blocks keep the log_like they came in with
        log_like_final = np.array(new_state.log_like[0], copy=True)
        cap_rows, fallback_rows = [], 0
        # Each block's WHOLE branch slice is rewritten from its reply (a
        # block owns its walkers' coords and inds outright -- there is no
        # cross-walker coupling in either array), so the head ends the
        # propose with exactly what ``_propose_legacy`` would hold: the
        # repacked alive leaves AND the sorter's rejected-birth fill in the
        # dead slots (fix round 4; see the copy site in ``_gb_serve_finish``).
        # A NEUTRAL block writes nothing: it ran nothing, so the coords the
        # head sliced for it are already its state and its ``inds`` are
        # all-False -- which is exactly what made it neutral.
        #
        # ONE-WALKER REPLICA MODE. Every rank replicates the SAME walker
        # column, so there are no blocks to concatenate: each rank's reply is
        # authoritative only for the sources in ITS bands, and the four column
        # writes below would have each rank overwrite the others' work with its
        # own stale copy. The branch merge is by owned PHYSICAL SOURCE
        # (``_replica_merge_finish`` after the loop, ``d_h``/``h_h`` carried
        # along with it), ``band_counts`` / ``log_like_final`` come from the
        # ``gb_sync`` round below (the only place the merged branch exists),
        # and ``cap_stats`` takes the HEAD's row alone -- every rank computed
        # that statistic for the same single walker, so concatenating R of them
        # would hand the cap gate R rows for N = 1.
        _peak_cells_folded = 0
        for rank in layout.compute_ranks:
            w0, w1 = layout.block_of(rank)
            rep = replies_f[rank]
            fallback_rows += int(rep.get("fstat_ctr_fallback_rows") or 0)
            # Cap statistics come back for EVERY block, a neutral one
            # included (with no sources its rows are the residual-window
            # values, which is what the legacy computes for an empty
            # walker), so the walker-axis concatenation is always N rows.
            _stats = rep.get("cap_stats")
            # Replica mode: ONE row set per walker BLOCK, from its lead (the
            # R replicas computed the same statistic for the same walkers).
            # ``rank == head_rank`` was the same thing at one block and kept
            # a single block's rows at several -- a (1, nbands) statistic
            # against the per-walker valve's (N, nbands) census.
            if _stats is not None and not (
                    _replica and not self._replica_is_lead(layout, rank)):
                cap_rows.append(_stats)
            if neutral[rank]:
                continue
            if not _replica:
                work.coords[:, w0:w1] = np.asarray(rep["block_coords"])
                work.inds[:, w0:w1] = np.asarray(rep["block_inds"])
                # GB_CHOL_CACHE source IDs ride with the block; a reply
                # without them leaves the block without IDs, never stale ones
                if getattr(sub, "source_uid", None) is not None:
                    _uid = rep.get("block_source_uid")
                    sub.source_uid[:, w0:w1] = (
                        -1 if _uid is None else np.asarray(_uid))
                if getattr(sub, "d_h", None) is not None:
                    sub.d_h[w0:w1] = np.asarray(rep["d_h"])
                    sub.h_h[w0:w1] = np.asarray(rep["h_h"])
                band_counts[:, w0:w1] = np.asarray(rep["band_counts"])
                log_like_final[w0:w1] = np.asarray(rep["log_like_final"])
            if rep.get("band_dof") is not None:
                self._band_dof = rep["band_dof"]
            # ---- fold this block's cold-lnL peak into the global one ----
            # Every compute rank runs its own walker block, so without
            # this only the head's walkers ever reached the peak and the
            # rest fell back to the single mid-cycle cap_stats sample --
            # which is cause 3 of the 9c80faf7 defect, unfixed for them.
            # Folded here, BEFORE _update_search_band_shutoff consumes the
            # peak below. A neutral block ships -inf and the maximum is a
            # no-op, so it needs no special case.
            _rp = rep.get("cold_lnl_peak")
            if _rp is not None:
                _rp = np.asarray(_rp, dtype=np.float64)
                _gv = cold_band_lnl(new_state, self.branch_name)
                if _gv is not None and _rp.shape == (w1 - w0,
                                                     _gv.peak.shape[1]):
                    np.maximum(_gv.peak[w0:w1], _rp, out=_gv.peak[w0:w1])
                    _peak_cells_folded += int(np.isfinite(_rp).sum())
                elif _gv is not None:
                    logger.warning(
                        "[GB_GATE %s] block %d:%d shipped a %s cold-lnL "
                        "peak against a %s global one; NOT folded, so "
                        "those walkers fall back to the single "
                        "per-iteration sample.", self.name, w0, w1,
                        _rp.shape, _gv.peak.shape)
        if _replica:
            self._replica_merge_finish(
                work, sub, replies_f, layout, _band_ranges)
        self._fstat_ctr_fallback_rows = fallback_rows
        # NOTE: ``rj_split`` / ``replace_census`` now ride back in the
        # replies (each rank stashes its census before the report site
        # clears it). Pooling them into one head line is a follow-up; each
        # rank already logs its own.

        # the alive writes above moved the sub-state's cold row; the main
        # (engine) state mirrors it (``_write_back_state`` does this per
        # block on a rank, over its own slice)
        self._sync_cold_row(new_state)

        # ---- command 4: gb_sync (replica mode only) -----------------------
        # The merged branch above exists ONLY here, and no replica's residual
        # reflects it yet (each rank reconciled per unit against what the
        # others told it, and ``gb_finish`` skipped the authoritative
        # rebuild). Ship it back to every rank: each one rebuilds its residual
        # from it and reports the one-walker ``log_like`` / ``band_counts``
        # and a hash of the rebuilt residual. The HEAD's reply is the one the
        # state takes -- every rank computes the same thing from the same
        # branch, and the hashes are the cross-check that says so.
        #
        # A NEUTRAL block is told so and answers without a rebuild: a neutral
        # ``gb_run_proposal`` returns before taking the propose's non-GB
        # residual snapshot, so there is nothing to rebuild against (and
        # nothing ran). The command still goes to EVERY rank (the fan-out
        # addresses all of them); it is skipped only when every block is
        # neutral. Before 2026-10-15 ONE neutral block skipped it for all of
        # them, which at several blocks left the live blocks' log_like and
        # band counts unset.
        if _replica and not all(neutral[r] for r in layout.compute_ranks):
            def _payload_sync(rank, w0, w1):
                """The ``gb_sync`` payload of one rank (the merged block slice)."""
                payload = _common(rank, w0, w1)
                payload.update({
                    "neutral": bool(neutral[rank]),
                    "merged_state": slice_state(
                        new_state, w0, w1, sub_states=[branch]),
                })
                return payload

            replies_s, _ = self._fanout_cmd("gb_sync", _payload_sync, model)
            self._replica_apply_sync(
                replies_s, layout, log_like_final, band_counts, neutral=neutral)

        # The cap gate's statistic is an N-walker max, so it needs a row per
        # walker: concatenate the blocks on the walker axis.
        cap_stats = None
        if cap_rows:
            # ``dof`` / ``band_dof`` / ``is_cells`` describe the band (or cap
            # cell) GRID, not the walkers -- ``_cap_stats_local`` derives them
            # from the residual-window geometry, which is identical on every
            # block -- so taking them from the first row is exact. Checked
            # rather than trusted: a walker-dependent value here would gate
            # every band on ONE block's geometry, silently.
            _ref = cap_rows[0]
            for _s in cap_rows[1:]:
                if (bool(_s["is_cells"]) != bool(_ref["is_cells"])
                        or np.shape(_s["dof"]) != np.shape(_ref["dof"])
                        or np.shape(_s["band_dof"]) != np.shape(
                            _ref["band_dof"])):
                    raise RuntimeError(
                        f"{self.name}: the blocks disagree on the cap "
                        "statistic's grid (is_cells / dof shapes); those "
                        "fields are walker-free by construction, so this is "
                        "a per-rank geometry mismatch, not a merge choice."
                    )
            cap_stats = {
                "band_lls": np.concatenate(
                    [np.asarray(s["band_lls"]) for s in cap_rows], axis=0),
                # the per-walker valve's GAIN (user ruling 2026-10-10): each
                # block formed it from ITS OWN data term and residual, so the
                # rows concatenate like ``band_lls``; one block without it
                # (no data term there) leaves no N-walker gain -> valve inert
                "band_gain": (
                    np.concatenate(
                        [np.asarray(s["band_gain"]) for s in cap_rows], axis=0)
                    if all(s.get("band_gain") is not None for s in cap_rows)
                    else None),
                "lls": np.concatenate(
                    [np.asarray(s["lls"]) for s in cap_rows], axis=0),
                "dof": cap_rows[0]["dof"],
                "band_dof": cap_rows[0]["band_dof"],
                "is_cells": bool(cap_rows[0]["is_cells"]),
            }

        # High-f band shutoff tick — OCCUPANCY-based (user key change
        # 2026-08-15), once per iteration on the designated move.
        #
        # POSITION IS LOAD-BEARING: immediately after the write-back merge,
        # which is the first moment ``new_state``'s branch reflects THIS
        # propose's births and deaths. Ticking any earlier reads the
        # PRE-propose occupancy and can shut off — and, under the full RJ
        # freeze, trap a source in — a band on the very iteration it stopped
        # being barren. The MAX is over ALL N walkers, which is why this is
        # head work and not a per-block reduction.
        #
        # Guarded, because a diagnostic must not kill a propose — but the
        # guard LOGS. A silent one is what made the original defect survive
        # 57 iterations and 26 job launches without a single line of evidence.
        try:
            if self._band_shutoff_enabled():
                self._update_band_shutoff(
                    self._band_occupancy_cold_max(new_state), new_state)
        except Exception:
            logger.warning(
                "%s: band-shutoff tick failed this propose; the valve is "
                "NOT running (streaks are frozen wherever they stood)",
                self.name, exc_info=True)

        et_all = time.perf_counter()
        logger.info(f"Full runtime of {self.name} is {round(et_all - st_all, 3)} seconds.")
        num_active_leaves = work.inds[0].sum(axis=-1)
        logger.info(f"Number of active leaves in cold chain after proposal: {num_active_leaves}")

        self.time += 1

        # prop/acc counts: row 0 = RJ, row 1 = in-model; band_info wants
        # (num_bands, ntemps). The replies are ALREADY summed over each
        # block's walkers, so the head's sum over ranks is the N-walker
        # total and only the transpose is left.
        sub.band_info["band_temps"][:] = band_temps_host
        sub.advance_ladder_clock(_vert_prop + band_swaps_proposed)
        sub.band_info["band_num_binaries"][:] = band_counts
        sub.accumulate_proposals(
            prop_counts_sum[0].T,
            acc_counts_sum[0].T,
            is_rj=True,
        )
        sub.accumulate_proposals(
            prop_counts_sum[1].T,
            acc_counts_sum[1].T,
            is_rj=False,
        )
        # permuted swaps (run_tempering) and vertical ones: the store holds
        # what was tried between two rungs, by whichever move
        sub.accumulate_swaps(
            band_swaps_proposed + _vert_prop, band_swaps_accepted + _vert_acc)

        # the final residual rebuild happened per block inside gb_finish;
        # every engine rung carries the cold-chain value
        new_state.log_like[:] = log_like_final[None, :]

        # Per-band progressive leaf caps advance AFTER the final residual
        # rebuild so the convergence metric sees the accepted state. Only
        # the designated updater move (one RJ move per iteration) advances
        # the counters; every cap-enabled RJ move enforces the gate.
        if self._band_leaf_cap is not None and self.leaf_cap_update:
            # EVERY block ships its cap rows (a neutral one included), so
            # ``cap_stats`` is the full N-walker statistic and the gate runs
            # on every propose -- there is no neutral-block skip any more.
            self._update_band_leaf_caps(
                model, new_state, band_counts, precomputed=cap_stats)
        elif cap_stats is not None and self.leaf_cap_update:
            # CAPS OFF: the gate above is the usual writer of the valve's
            # stash, so with no caps nothing stamps it and the valve would
            # re-derive the statistic head-locally and get one block. Stash
            # the assembled N-walker array here instead. The cap gate
            # itself stays OFF -- this only hands over a number that was
            # already computed and shipped.
            self._stage_band_lls = np.array(cap_stats["band_lls"], copy=True)
            self._stage_band_gain = (
                None if cap_stats["band_gain"] is None
                else np.array(cap_stats["band_gain"], copy=True))
            self._stage_band_lls_stamp = int(
                getattr(self, "num_proposals", 0))

        # The per-(walker, band) search stage rides the SAME ownership rule
        # as the caps (``leaf_cap_update`` = the one designated updater per
        # iteration): a second updater would double-advance the streak and
        # promote every occupied band in half the intended patience.
        if self.leaf_cap_update:
            self._update_search_stages(new_state, band_counts)
            self._fold_local_cold_peak(new_state)
            self._update_search_band_shutoff(model, new_state, band_counts)

        accepted = np.zeros((engine_ntemps, N), dtype=bool)

        num_active_sources = work.inds.sum(axis=-1)[0]
        logger.info(f"Current number of active sources in cold chain is {num_active_sources}")

        # ACCEPTANCE RATES for this propose, split RJ vs in-model, cold chain
        # (temp 0) and all-temperature, from the POOLED counters.
        try:
            _pc, _ac = prop_counts_sum, acc_counts_sum

            def _rate(row, cold_only):
                """``(acceptance rate, proposals)`` of count row 0 (RJ) or 1 (in-model)."""
                pr = _pc[row][0] if cold_only else _pc[row]
                ac = _ac[row][0] if cold_only else _ac[row]
                tot = float(pr.sum())
                return (float(ac.sum()) / tot if tot > 0 else float("nan"), tot)

            (rj_c, rj_cn), (rj_a, rj_an) = _rate(0, True), _rate(0, False)
            (im_c, im_cn), (im_a, im_an) = _rate(1, True), _rate(1, False)
            logger.info(
                "[GB_ACCEPT %s] rj cold %.4f (n=%.0f) all %.4f (n=%.0f) | "
                "in-model cold %.4f (n=%.0f) all %.4f (n=%.0f)",
                self.name, rj_c, rj_cn, rj_a, rj_an, im_c, im_cn, im_a, im_an,
            )
            # PER-WALKER cold in-model decomposition (shard-bug hunt
            # 2026-08-12), now also the walker-BLOCK readout: a rate that
            # collapses on one block's columns convicts that rank.
            with np.errstate(invalid="ignore", divide="ignore"):
                _im_w = cold_acc[1].sum(axis=-1) / cold_prop[1].sum(axis=-1)
            logger.info(
                "[GB_ACCEPT %s] in-model cold PER WALKER: %s",
                self.name, np.array2string(_im_w, precision=3),
            )
        except Exception as exc:  # never break a propose for a log line
            logger.debug("[GB_ACCEPT %s] skipped: %r", self.name, exc)

        # [FSTAT_CTR] propose-end total of lookup-miss fallback rows, summed
        # over the blocks.
        if (self.is_rj_prop and getattr(self, "rj_fstat_dist_birth", False)
                and not self.rj_replace):
            _tbl = self._fstat_ctr_table_active()
            logger.info(
                "[FSTAT_CTR %s] propose total: mode=%s (%s), "
                "fallback-computed rows %d", self.name,
                (("perrow (unit-cache)" if self._perrow_unit_cache()
                  else "perrow (table bypassed, per-round)")
                 if self._rj_birth_perrow()
                 else self._fstat_ctr_mode()),
                f"{int(_tbl['f0_mHz'].shape[0])}-node table"
                if _tbl is not None else "per-unit hoist",
                int(getattr(self, "_fstat_ctr_fallback_rows", 0)),
            )

        # Stage-timing breakdown. The head's line is the PROLOGUE's timer
        # against the head's propose wall clock -- its legacy meaning -- and
        # ``_fanout_cmd`` restores it after every command precisely so this
        # stays true (a body binds ``_prop_timer`` to its rank session's
        # timer). Under fan-out the head's own stage spans therefore live on
        # the session timer and land in the per-rank line below, which
        # leaves ``untracked`` here carrying the worker wait and transport;
        # fanout.py's [FANOUT] line carries the load balance.
        logger.info(
            "[GB_TIMING %s] %s",
            self.name,
            tm.report(time.perf_counter() - st_all),
        )
        for rank in layout.compute_ranks:
            _snap = (replies_f.get(rank) or {}).get("timing") or {}
            _stages = _snap.get("stages") or {}
            if not _stages:
                continue
            _text = " ".join(f"{k}={v:.3f}s" for k, v in
                             sorted(_stages.items(), key=lambda kv: -kv[1]))
            # The HEAD's own block is the only per-rank line the head's log
            # file can carry, and under fan-out it is where the head's real
            # stage breakdown went (the INFO line above degenerates to
            # ``untracked``). Promote it so the [GB_TIMING] parsers keep a
            # meaningful line at default verbosity. The workers' rows stay
            # DEBUG: a worker prints no [GB_TIMING] line of its own (see the
            # note in ``_gb_serve_finish``), so these are the only copies --
            # promoting all of them would multiply the head's line by
            # n_compute every propose for no new head-side signal.
            if self.fanout_active and rank == fanout.rank:
                logger.info("[GB_TIMING %s head r%s] %s",
                            self.name, rank, _text)
            else:
                logger.debug("[GB_TIMING %s r%s] %s", self.name, rank, _text)

        return new_state, accepted

    def _propose_legacy(self, model, state):
        """The single-process propose: the whole ensemble in this process.

        This move's pre-port ``propose``, kept byte-identical as the parity
        reference for :meth:`_propose_orchestrated` (whose prologue is this
        one's). Taken with no fan-out installed or at one compute rank
        (``fit.sample()``, tests, tutorials); the multi-rank 9mo / 12mo runs
        never take it. In order: the per-propose timer and stashes, the
        tempering-cadence tick, the early returns (no sources to act on),
        the cap arming, the per-walker valve bind (:meth:`_arm_search_stage`),
        the early valve adopt, ``setup()`` (the F-stat fit or epoch load), the
        zero-peak skip and the no-distribution return; then the
        :class:`BandSorter` build, :meth:`run_proposal` (plus the in-model
        group passes or the cold-reseed passes), the permuted tempering
        swaps (:meth:`run_tempering`) when the gate fires, the write-back,
        the empty-band valve tick, the residual rebuild, and the propose-end
        bookkeeping (vertical-swap ladder adaptation, cap gate / stage latch
        / per-walker valve judge on the designated move, census lines).

        Args:
            model (eryn.model.Model): Carrier of sampler information.
            state (GFState): Current state of the sampler.

        Returns:
            tuple[GFState, np.ndarray]: The new state and the bool
            ``(ntemps, nwalkers)`` accepted mask.
        """

        st_all = time.perf_counter()
        # LADDER DEBUG: one [GB_LADDER] line per propose (reset the latch).
        self._ladder_dbg_fired = False

        # Per-propose stage timing (GPU-efficiency diagnosis): one INFO line
        # per propose with the sorted stage breakdown. GB_PROP_TIMING_SYNC=1
        # synchronizes the CURRENT device at every span boundary so device
        # work is attributed to the launching stage; =all drains every run
        # device, which is what a multi-GPU box needs before any sub-stage
        # number can be trusted (see _prop_timer_sync_fn and the
        # _FSTAT_CTR_SUBSTAGES note). =0 (default) adds no sync at all.
        _tm_sync = None
        if self.backend.uses_cupy:
            _tm_sync = _prop_timer_sync_fn(
                self.xp,
                getattr(model.analysis_container_arr, "gpus", None),
                os.environ.get("GB_PROP_TIMING_SYNC", "0"),
            )
        self._prop_timer = tm = _ProposeTimer(sync_fn=_tm_sync)
        # PER-PROPOSE TRANSIENT, not move state. The cold-band-lnL arrays
        # are owned by the GB SUB-STATE (band_info); this is only a view
        # over them, resolved once per propose and dropped at the end,
        # exactly like ``_prop_timer`` above. Stashing it here rather than
        # threading ``state`` through _run_band_unit -> _run_in_model_repeats
        # keeps the plumbing to one line while leaving ownership with the
        # sub-state -- which is what makes the PURE in-model moves able to
        # observe at all (the valve is not live on them, so they have no
        # other route to the arrays).
        self._cold_lnl_view = cold_band_lnl(state, self.branch_name)
        # SINGLE-PROCESS block peak. Under the fan-out every rank (the head
        # included) re-allocates this per session from its own slice, and
        # the head folds the blocks back from the replies; without the
        # fan-out there is no serve and no reply, so the whole ensemble is
        # one block starting at w0 = 0 and the fold below is local.
        # Sized from ``state``, NOT ``self.nwalkers`` -- that attribute is
        # first assigned further down this method and does not exist on a
        # first propose (the 2026-09-27 VGB relaunch crash).
        self._cold_lnl_block_peak = self._alloc_cold_peak_from_state(state)
        # the valve's data term is recomputed once in every propose
        self._valve_dd = None
        # Tempering-cadence census: every propose of this branch ticks the
        # shared counter (see _temper_cadence_fire).
        GBSpecialBase._branch_propose_counts[self.branch_name] = (
            GBSpecialBase._branch_propose_counts.get(self.branch_name, 0) + 1
        )
        # [GB_ACCEPT rj-split] per-propose class counters + the per-band
        # birth-accept tally feeding the high-f barren-band shutoff
        # (user requests 2026-08-14). Both consumed in the propose-end
        # summary block.
        self._rj_split = {} if self.is_rj_prop else None
        # [FSTAT_CTR] per-propose census of lookup-miss fallback rows (the
        # live-cap reserve rows computed per round instead of at unit open);
        # bumped in _fstat_ctr_lookup, reported in the propose-end summary.
        self._fstat_ctr_fallback_rows = 0
        # (Band-shutoff bookkeeping is occupancy-based as of 2026-08-15 —
        # measured at propose end from the cold-chain state; no per-round
        # accumulator needed.)
        # SubBandBuffer cache: one allocation per signature, units rebind in
        # place. GB_BUFFER_PERSIST=1 (default) keeps the cached buffers
        # ACROSS proposals -- construction (thousands of per-cell container
        # builds, ~16 s at full band) happens once per signature per RUN and
        # later proposals only refill/rebind. GB_BUFFER_PERSIST=0 restores
        # the July proposal-scoped contract (drop + pool sweep at every
        # proposal exit) for memory-tight multi-branch runs where the other
        # modules need the buffers' GPU memory between GB proposals.
        if (os.environ.get("GB_BUFFER_PERSIST", "1") != "1"
                or getattr(self, "_prop_buffer_cache", None) is None):
            self._prop_buffer_cache = {}
        self._prop_buffer_builds = 0

        pin_main_device(self.xp, model.analysis_container_arr.gpus)
        # Run-time source of truth is the ACA that arrives with the model:
        # refresh the domain quantities and re-bind the parent engine (FD
        # prototype comp + move-level engine) if this ACA differs from the
        # one currently bound. All fills / likelihoods below go through
        # model.analysis_container_arr.
        self._configure_domain(model.analysis_container_arr)
        self._bind_parent_acs(model.analysis_container_arr)
        self.current_state = state
        # np.random.seed(10)
        # print("start stretch")

        # cold-row agreement between the main state and this branch's
        # sub-state (GF_SUBSTATE_CHECK=0 disables)
        self._check_substate_consistency(state, [self.branch_name])

        # The working ensemble is the SUB-STATE's tempered branch (module
        # ladder); the main state carries only the engine's cold chain, so
        # eryn-facing ``accepted`` arrays use the engine shape.
        work_in = self._work_branch(state)
        ntemps, nwalkers, nleaves_max, ndim = work_in.coords.shape
        engine_ntemps = state.log_like.shape[0]

        if not self.is_rj_prop and not np.any(work_in.inds):
            return state, np.zeros((engine_ntemps, nwalkers), dtype=bool)

        # Alive-only RJ variants (replace / removal-only) are no-ops on an
        # empty model -- their alive-only BandSorter cannot be built from
        # zero sources -- so return before constructing it. The gate is
        # rj_removal_only, NOT use_prior_removal: the search BIRTH move
        # carries use_prior_removal=True (prior-judged deaths) but births
        # from dead slots, so it MUST run on the zero-leaf search start.
        # (use_prior_removal in this gate silently no-opped rj_fstat_search
        # forever on GB_MODE=search -- the 3-month run's gb_search completed
        # with 0 sources, found 2026-08-13.)
        if (
            (self.rj_replace or self.rj_removal_only)
            and not np.any(work_in.inds)
        ):
            return state, np.zeros((engine_ntemps, nwalkers), dtype=bool)

        self.nwalkers = nwalkers
        self.ntemps = ntemps

        # --- reseed+replace combined proposal (v9 run, GB_COLD_RESEED_EVERY) --
        # Hosted on the SEARCH replace move. When armed it fires only 1-in-N
        # iterations; on the other N-1 the replace move is a COMPLETE no-op.
        # On the firing iteration this move does (see the run_proposal /
        # tempering sites below): multi-pass replace on temps < hottest, a
        # grandfathered cold->hot reseed on the hottest rung, in-model +
        # vertical swaps, then a forced fancy (permuted) swap round. Motivation
        # = the measured #2 sampling trap: a weak source's hot rungs go EMPTY
        # (RJ-killed at high beta) so tempering has nothing to transport down,
        # even though the ladder mixes freely (~83% swaps) and the true mode is
        # the global max. Deterministic injection -> SEARCH-ONLY (search-waiver
        # policy). GB_COLD_RESEED_EVERY<=0 (default) -> _reseed_host_armed False
        # -> this whole block is inert and v8 is bit-identical.
        self._reseed_firing = False
        if self._reseed_host_armed():
            if not self._cold_reseed_fire():
                # non-firing iteration: the replace host proposes nothing.
                return state, np.zeros(
                    (engine_ntemps, nwalkers), dtype=bool)
            self._reseed_firing = True
            # Reseed the hottest rung NOW -- BEFORE new_state=GFState(state,
            # copy=True) below, so ``work`` and ``band_sorter`` (built from
            # that copy) carry the reseed. Grandfathered: a direct clone, no
            # MH test. Replace then runs on temps < hottest only (the eligible
            # mask in run_proposal drops the hottest temp), so the hottest rung
            # keeps exactly this reseed. d_h/h_h are cold-only, so untouched;
            # a cloned cold column already satisfies the per-band caps.
            _sub = (getattr(state, "sub_states", None) or {}).get(
                self.branch_name)
            if _sub is not None and getattr(_sub, "tempered_initialized", False):
                _sub.reseed_cold_into_hottest(
                    perm=np.random.permutation(int(_sub.nwalkers)))
                logger.info(
                    "[GB_COLD_RESEED] %s: FIRING -- reseeded hottest rung "
                    "(%d walkers, permuted); replace passes=%d; every %s iters",
                    self.name, int(_sub.nwalkers),
                    self._cold_reseed_replace_passes(),
                    os.environ.get("GB_COLD_RESEED_EVERY"),
                )

        # Arm the per-band progressive leaf cap (search mode). The cap array
        # lives in ``state.band_info`` (HDF5-persisted); a fresh state
        # carries the -1 sentinel and is armed to ``leaf_cap_start`` here.
        # ``self._band_leaf_cap`` is a live numpy reference: the birth gate
        # in ``_run_rj_step`` reads it and ``_update_band_leaf_caps``
        # mutates it in place.
        self._band_leaf_cap = None
        self._cap_leaf_cap = None
        if self._leaf_cap_enabled and self.is_rj_prop:
            bi = state.sub_states[self.branch_name].band_info
            # The state's cap grid and the move's divisor must agree, or the
            # per-cell arrays and the per-cell indices mean different things.
            # (The resume guard in GBState catches a MISMATCHED STORE; this
            # catches a mis-wired move against a correct state.)
            _stored_cells = len(np.asarray(bi["cap_edges"])) - 1 if (
                "cap_edges" in bi) else self.num_bands
            if int(_stored_cells) != int(self.num_cap_cells):
                raise ValueError(
                    f"{self.name}: cap grid mismatch -- the move is built "
                    f"with cap_divisor={self.cap_divisor} "
                    f"({self.num_cap_cells} cap cells over "
                    f"{self.num_bands} sub-bands) but the state carries "
                    f"{_stored_cells} cap cells. Pass the SAME "
                    f"GBSettings.cap_divisor to the move builder and to "
                    f"GBState.initialize_band_information(cap_edges=...)."
                )
            # Same COUNT does not mean same GRID: a nested and a staggered
            # grid at the same divisor have identical lengths but shifted
            # edge values (GB_CAP_STAGGER). Compare values, not just size.
            # NOTE (overlap, 2026-08-23): cap_overlap_frac widens cell
            # SPANS only -- the stored edge array is identical at any
            # overlap, so resumes across an overlap change pass BY DESIGN
            # (that is the intended rewind workflow), and neither the
            # store nor band_info records a cell width or overlap value
            # that could mismatch. Enforcement semantics change from the
            # next propose on; the stored cap/iters/best arrays keep their
            # per-cell meaning unchanged.
            if "cap_edges" in bi and not np.allclose(
                np.asarray(bi["cap_edges"], dtype=float),
                _to_numpy(self.cap_edges), rtol=0.0, atol=1e-12,
            ):
                raise ValueError(
                    f"{self.name}: cap grid mismatch -- the move's cap "
                    f"edges (cap_stagger={self.cap_stagger}) differ in "
                    f"VALUE from the state's stored cap_edges at the same "
                    f"cell count. Pass the SAME GBSettings.cap_stagger "
                    f"(GB_CAP_STAGGER) to the move builder and to the "
                    f"state initialization; changing it on an existing "
                    f"store requires a fresh store."
                )
            _pw_arm = self._cap_per_walker
            ensure_leaf_cap_fields(bi, self.num_bands, per_walker=_pw_arm)
            ensure_cap_cell_fields(bi, self.num_cap_cells,
                               staggered=self.cap_stagger,
                               per_walker=_pw_arm)
            cap_arr = self._cap_state_arrays(bi)[0]
            if np.all(cap_arr < 0):
                cap_arr[:] = int(self.leaf_cap_start)
                # PER-WALKER: ``band_leaf_cap`` is a mirror at EVERY
                # divisor now (the gate reads the ``_w`` family), so it has
                # to be armed here too -- including on the band grid, where
                # the shared code leaves it to the gate array that no
                # longer exists.
                if _pw_arm or not self._cap_is_band_grid:
                    bi["band_leaf_cap"][:] = int(self.leaf_cap_start)
                # Overlap echo: geometry in FD bins (w = s/(1-p), core =
                # s - 2x; s = the median cap-cell stride -- uniform grids
                # have one stride, get_n grids vary per band).
                _ov_txt = ""
                if self.cap_overlap_frac > 0.0:
                    _p = self.cap_overlap_frac
                    _s_bins = float(np.median(
                        _to_numpy(self._cap_band_step))) / float(self.df)
                    _w_bins = _s_bins / (1.0 - _p)
                    _core_bins = 2.0 * _s_bins - _w_bins
                    _ov_txt = (
                        f", overlap {_p:g}: width {_w_bins:g} bins, "
                        f"core {_core_bins:g}"
                    )
                logger.info(
                    f"{self.name}: armed leaf cap at "
                    f"{int(self.leaf_cap_start)} for "
                    f"{cap_arr.shape[-1]} "
                    + ("cap cells " if (not self._cap_is_band_grid or _pw_arm)
                       else "bands ")
                    + f"(divisor {self.cap_divisor} over "
                    f"{self.num_bands} sub-bands"
                    + (", STAGGERED grid" if self.cap_stagger else "")
                    + (f", PER-WALKER x{cap_arr.shape[0]} walkers"
                       if _pw_arm else "")
                    + _ov_txt
                    + ")."
                )
            self._cap_leaf_cap = cap_arr
            # ``_band_leaf_cap`` stays the ARMED flag + the band-resolution
            # mirror the shutoff rule and the monitor read; every cap
            # decision reads ``_cap_leaf_cap``.
            self._band_leaf_cap = bi["band_leaf_cap"]
            self._mirror_band_leaf_cap(bi)
            self._log_per_walker_arm(cap_arr)
        elif self._leaf_cap_enabled and (
            self._cap_per_walker
            or not self._cap_is_band_grid
            or float(getattr(self, "cap_overlap_frac", 0.0) or 0.0) > 0.0
        ):
            # READ-ONLY cap reference for non-RJ moves: they never arm or
            # advance caps (the RJ branch above owns that), but their
            # in-model repeats move f0 and must respect the same occupancy
            # constraint through the CAP DRIFT GATE. Reference only -- no
            # arming, no mirroring, no counter updates here. At divisor 1
            # (+overlap) the band arrays ARE the cell arrays.
            bi = state.sub_states[self.branch_name].band_info
            if self._cap_per_walker:
                # Non-RJ moves read the SAME per-walker array the RJ move
                # arms; falling back to the 1-D mirror here would let an
                # in-model drift gate admit an entry against the ensemble
                # MAXIMUM allowance instead of the mover's own.
                if bi.get("cap_cell_leaf_cap_w") is not None:
                    self._cap_leaf_cap = bi["cap_cell_leaf_cap_w"]
            elif self._cap_is_band_grid:
                if bi.get("band_leaf_cap") is not None:
                    self._cap_leaf_cap = bi["band_leaf_cap"]
            elif bi.get("cap_cell_leaf_cap") is not None:
                self._cap_leaf_cap = bi["cap_cell_leaf_cap"]

        # Arm the per-(walker, band) search stage. Like the cap above this
        # is a LIVE reference into ``state.band_info`` -- the latch mutates
        # it in place and the store persists it -- plus the derived floor
        # table every enforcement site gathers from. Both are ``None`` with
        # the feature off, which is exactly what keeps the scalar path
        # bit-identical.
        self._arm_search_stage(state)

        # The persisted barren-band valve, adopted BEFORE anything reads it
        # (the RJ subset filter, the head's table ship) and before setup()'s
        # epoch install syncs against it. Designated move only; a no-op
        # after the first propose of the process.
        self._band_shutoff_adopt_early(state)

        # Run any move-specific setup.
        self.setup(model, state.branches)
        self.num_proposals += 1

        # ZERO-PEAK F-stat epoch (user ruling 2026-10-10): bookkeeping only.
        # AFTER setup() (the refit clock has advanced and a due fit has run --
        # one that found peaks clears this) and BEFORE the no-distribution
        # return below, which would silence the valve judge.
        if getattr(self, "_fstat_zero_peak_epoch", None) is not None:
            return self._propose_zero_peak_skip(
                model, state, engine_ntemps, nwalkers)

        # An RJ move without a proposal distribution (e.g. search/refit
        # variants whose setup() has not produced one yet) cannot run. Pure
        # in-model moves don't need one.
        if self.is_rj_prop and self.rj_proposal_distribution is None:
            return state, np.zeros((engine_ntemps, nwalkers), dtype=bool)

        new_state = GFState(state, copy=True)
        assert new_state.log_like is not None

        # the copy's working branch: a view over new_state's sub-state arrays
        work = self._work_branch(new_state)

        band_temps = cp.asarray(state.sub_states[self.branch_name].band_info["band_temps"].copy())
        self._ladder_clock = _to_numpy(
            state.sub_states[self.branch_name].band_info["band_ladder_clock"]).copy()

        if self.is_rj_prop:
            orig_store = new_state.log_like[0].copy()

        gb_coords = cp.asarray(work.coords)

        self.mempool.free_all_blocks()

        waveform_kwargs_now = self.waveform_kwargs.copy()
        if "N" in waveform_kwargs_now:
            waveform_kwargs_now.pop("N")

        rj_prop = None if not self.is_rj_prop else self.rj_proposal_distribution[self.branch_name]
        rj_prop = self._replace_pass_container(rj_prop)

        # make sure all periodic parameters have been put into their range
        work.coords[:] = self.periodic.wrap(
            {self.branch_name: work.coords[:].reshape(ntemps * nwalkers, nleaves_max, ndim)}
        )[self.branch_name].reshape(ntemps, nwalkers, nleaves_max, ndim)

        # TODO Ask Michael about this print("is this okay for rj? I do not think so, check with below use of gb_inds_in")
        # rj_replace joins use_prior_removal here: both act only on ALIVE
        # leaves, so the sorter carries just the alive sources (no dead-slot
        # pre-draws; the replacement draw happens per pick in
        # _run_replace_step). The sorter's +logpdf factors then carry the
        # removed/replaced source's death-side proposal term.
        if self.use_prior_removal or self.rj_replace:  # TODO: make this stronger?
            keep_all_inds = False
        else:
            keep_all_inds = True

        with tm.span("sorter_build"):
            self._sorter_dh = None
            self._sorter_hh = None
            band_sorter = BandSorter(
                work,
                self.band_edges,
                self.band_N_vals,
                force_backend=self.force_backend,
                transform_fn=self.parameter_transforms,
                max_data_store_size=self.max_data_store_size,
                gb=self.gb,
                gb_wdm_comp=self.gb_wdm_comp,
                gb_fd_comp=self.gb_fd_comp,
                wdm_band_slab_layers=self.wdm_band_slab_layers,
                wdm_slab_guard_layers=self.wdm_slab_guard_layers,
                psd_shared_mirror=self.psd_shared_mirror,
                psd_mirror_parity_proposes=self.psd_mirror_parity_proposes,
                psd_mirror_parity_rows=self.psd_mirror_parity_rows,
                waveform_kwargs=self.waveform_kwargs,
                rj_prop=rj_prop,
                keep_all_inds=keep_all_inds,
                opt_snr_rej_samp_limit=self._live_snr_lim(),
                snr_rej_detected=self.snr_rej_detected,
                source_uid=self._state_source_uid(new_state),
            )
            self._issue_missing_uids(band_sorter)

        # Cold-chain friend table for the group-stretch half of the in-model
        # mix (rebuilt every proposal; cheap sort of the cold-chain f0s).
        self._infomat_wdm_logged = False
        # The cold-chain friend / info-matrix tables are NOT built here: they
        # are built lazily at the first in-model block of the proposal, which
        # is after that iteration's first RJ step, so they see the post-RJ
        # source population (see _ensure_proposal_tables). This flag makes the
        # per-proposal indexing happen exactly once per sorter.
        self._tables_indexed = False

        do_synchronize = False
        device = self.xp.cuda.runtime.getDevice() if self.backend.uses_cupy else -1

        # get non-gb contribution
        with tm.span("resid_open_close"):
            self.remove_cold_chain_sources_from_residual(model, band_sorter, apply_inds=True)
            # Multi-GPU: snapshot every per-GPU shard of linear_data_arr inside its
            # owning device context so the copies live on the right device. Restored
            # in check_ll_inject() symmetrically.
            self.reset_non_gb_linear_data_arr = self._snapshot_linear_data_arr(
                model.analysis_container_arr
            )
            self.add_cold_chain_sources_to_residual(model, band_sorter, apply_inds=True)
        # NOTE: no explicit source_only here — follow the run-level container
        # default so this baseline stays in the same convention as the
        # incremental checks below and check_ll_inject().
        with tm.span("ll_checks"):
            ll_after = model.analysis_container_arr.likelihood()  #  - cp.sum(cp.log(cp.asarray(psd[:2])), axis=(0, 2))).get()

        # print(np.abs(new_state.log_like - ll_after).max())        
        # store_max_diff = np.abs(new_state.log_like[0] - ll_after).max()
        start_diffs = np.abs(new_state.log_like[0] - ll_after)

        check = ll_after - new_state.log_like[0] - start_diffs

        logger.debug(f"Start check: {start_diffs=}, {check=}")
        above = float((ll_after - new_state.log_like[0]).max())
        if above > 1.0:  # not repaired below, which looks at the other sign only
            logger.warning("%s: the residual's log-likelihood is up to %.3g above the stored one "
                           "at the start of the proposal", self.name, above)
        if not np.abs(check).max() < 1e-4:
            # assert np.abs(check).max() < 1.0
            new_state.log_like[0] = self.check_ll_inject(model, band_sorter)
            #? update start diffs
            start_diffs = np.abs(new_state.log_like[0] - ll_after)
        else:
            self._warn_start_excess(start_diffs)

        # print("CHECKING 0:", store_max_diff, self.is_rj_prop)
        # self.check_ll_inject(new_state, verbose=True)
        # assert np.all(start_diffs < 2.0)
        num_active_leaves = work.inds[0].sum(axis=-1) # cold chain only
        logger.info(f"Number of active leaves before proposal: {num_active_leaves}")
        # TODO: make sure band temps transfers out
        st_prop = time.perf_counter()
        # Drift forensics (2026-08-27): collect this propose's accepted
        # replace swaps so a drift rebuild can name the walkers/bands
        # involved (two rj_replace drifts at 1.5-1.9e3 -- 3 orders above
        # every other move -- prompted this).
        self._replace_accept_forensics = []
        # Per-propose vertical-swap ladder census (see _vertical_adapt_ladder).
        self._vertical_ladder_reset()
        # reseed+replace combined proposal (v9): on the firing iteration go
        # around the alive-source group GB_COLD_RESEED_REPLACE_PASSES times
        # (default 3), and force vertical swaps ON for the in-model phase of
        # every pass. Each extra pass applies its own cold-chain ll delta; the
        # final pass's delta is applied by the existing update just below, so
        # a single pass (_passes==1, the not-firing path) is bit-identical.
        # temper_vertical is saved/restored so the flag change is scoped to
        # this propose only.
        _reseed_firing = getattr(self, "_reseed_firing", False)
        _passes = self._cold_reseed_replace_passes() if _reseed_firing else 1
        _saved_temper_vertical = getattr(self, "temper_vertical", False)
        if _reseed_firing:
            self.temper_vertical = True
        # IN-MODEL GROUP CONVERGENCE (user design 2026-09-24): a pure
        # in-model move repeats its whole pass until every (walker, band)
        # sub-band's cold-chain logL has converged. Rides the SAME
        # multi-pass shape the reseed path established above -- each pass's
        # cold delta is banked into log_like before the next one, and the
        # final pass's is banked by the update after this block -- so the
        # two differ only in how the pass count is decided.
        _grp_state = self._group_state_or_none()
        try:
            with tm.span("run_proposal"):
                ll_change_log, prop_counts, acc_counts = self.run_proposal(
                    model, new_state, band_sorter, band_temps
                )
                if _grp_state is not None:
                    _passes = self._run_group_passes(
                        _grp_state, model, new_state, band_sorter,
                        band_temps, ll_change_log, prop_counts, acc_counts,
                    )
                    ll_change_log, prop_counts, acc_counts = _passes
                else:
                    for _p in range(1, _passes):
                        new_state.log_like[0] += _to_numpy(
                            ll_change_log.sum(axis=-1)[0])
                        ll_change_log, prop_counts, acc_counts = self.run_proposal(
                            model, new_state, band_sorter, band_temps
                        )
        finally:
            self.temper_vertical = _saved_temper_vertical
            self._group_shutoff_wb = None
        et_prop = time.perf_counter()
        # Diagnostic: per-temperature alive source counts after run_proposal
        _alive_per_temp_post_prop = [
            int(band_sorter.inds[band_sorter.temp_inds == _t].sum()) for _t in range(ntemps)
        ]
        logger.info(f"Alive sources per temp after run_proposal: {_alive_per_temp_post_prop}")
        logger.info(f"Runtime of {self.name} proposal is {round(et_prop - st_prop,3)} seconds.")

        # TODO ask michael about this print("NEED TO FIX ANALYSIS CONTAINER extra factor")
        ll_change_sum = ll_change_log.sum(axis=-1)
        new_state.log_like[0] += _to_numpy(ll_change_sum[0])

        self._debug_sync_all_devices(model)
        with tm.span("ll_checks"):
            ll_after = model.analysis_container_arr.likelihood()
        check = ll_after - new_state.log_like[0] - start_diffs

        logger.debug(f"After proposal check: {start_diffs=}, {check=}")
        drift = float(np.abs(check).max())
        if drift >= 1e-4:
            # Incremental per-accept bookkeeping drifted from the true
            # residual likelihood (the narrow-band inner product reads a few
            # layers beyond the central band, whose context differs between
            # the cell buffer and the closed parent). The rebuild below is
            # exact, so the sampler stays correct; the warning tracks how
            # large the incremental drift got.
            logger.warning(
                f"{self.name}: incremental ll drift {drift:.3e} after "
                "proposal; rebuilding log_like from the residual."
            )
            try:
                # FORENSICS (2026-08-27): name the drifting walkers and,
                # for rj_replace, cross-reference this propose's accepted
                # swaps -- the 1.5-1.9e3 replace drifts need attribution
                # (which walker, which bands, does the drift match the
                # accepted-swap dll?). Diagnostics never kill a propose.
                _chk = _to_numpy(check)
                _off = np.argsort(np.abs(_chk))[::-1][:5]
                logger.warning(
                    f"{self.name}: drift by walker (top5): "
                    + ", ".join(f"w{int(i)}: {float(_chk[int(i)]):+.3e}"
                                for i in _off))
                _raf = getattr(self, "_replace_accept_forensics", None)
                if _raf:
                    _t = np.concatenate([x[0] for x in _raf])
                    _w = np.concatenate([x[1] for x in _raf])
                    _b = np.concatenate([x[2] for x in _raf])
                    _d = np.concatenate([x[3] for x in _raf])
                    _c = _t == 0
                    for i in _off[:3]:
                        m = _c & (_w == int(i))
                        logger.warning(
                            f"{self.name}: drift forensics w{int(i)}: "
                            f"{int(m.sum())} cold replace accepts this "
                            f"propose (bands "
                            f"{sorted(set(_b[m].tolist()))[:8]}), "
                            f"sum accepted dll {float(_d[m].sum()):+.1f} "
                            f"vs walker drift {float(_chk[int(i)]):+.3e}")
            except Exception:
                pass
            with tm.span("ll_inject_drift"):
                new_state.log_like[0] = self.check_ll_inject(model, band_sorter)
        # breakpoint()

        # TEMPERING
        self.temperature_control.swaps_accepted = np.zeros(ntemps - 1)
        self.temperature_control.swaps_proposed = np.zeros(ntemps - 1)

        # TODO: move this and check if it is needed
        # self.nchannels = model.analysis_container_arr.nchannels

        band_swaps_accepted = cp.zeros((len(self.band_edges) - 1, self.ntemps - 1), dtype=int)
        band_swaps_proposed = cp.zeros((len(self.band_edges) - 1, self.ntemps - 1), dtype=int)

        # Safety for the temper relocation (user ruling 2026-08-14: swaps
        # run inside rj_prior_removal, not the fstat-birth move): a move
        # designated as the swap carrier whose gate can never fire must
        # SAY so -- a silently frozen temperature ladder is a correctness
        # bug, not a tuning choice.
        if (
            self.run_swaps
            and (self.temperature_control is None or self.ntemps <= 1)
            and not getattr(self, "_run_swaps_skip_warned", False)
        ):
            self._run_swaps_skip_warned = True
            logger.warning(
                "%s: run_swaps=True but tempering cannot run "
                "(temperature_control=%s, ntemps=%d) -- band-temperature "
                "swaps are NOT happening through this move.",
                self.name,
                "set" if self.temperature_control is not None else "None",
                self.ntemps,
            )
        if (
            self.temperature_control is not None
            and self.ntemps > 1
            and (
                (
                    self.time % 1 == 0
                    and (self.is_rj_prop or self.swap_on_in_model)
                    and self.run_swaps
                    # cadence LAST: only consumes the per-branch budget when
                    # every other gate already passed (see _temper_cadence_fire).
                    and self._temper_cadence_fire()
                )
                # reseed+replace combined proposal (v9): the firing iteration
                # ALWAYS ends on a fancy (permuted) swap round -- "make sure it
                # does this" -- regardless of the move's normal run_swaps /
                # cadence gate. run_swaps False short-circuits before
                # _temper_cadence_fire, so its counter is not touched here.
                or getattr(self, "_reseed_firing", False)
            )
        ):
            st_temp = time.perf_counter()
            with tm.span("ll_checks"):
                ll_before1 = model.analysis_container_arr.likelihood()

            with tm.span("run_tempering"):
                ll_change_sum_temp, band_swaps_accepted, band_swaps_proposed = self.run_tempering(
                    model, new_state, band_sorter, band_temps
                )

            new_state.log_like[0] += _to_numpy(ll_change_sum_temp[0])

            self._debug_sync_all_devices(model)
            with tm.span("ll_checks"):
                ll_after = model.analysis_container_arr.likelihood()
            check = ll_after - new_state.log_like[0] - start_diffs

            logger.debug(f"After tempering check: {start_diffs=}, {check=}")
            drift = float(np.abs(check).max())
            if drift >= 1e-4:
                logger.warning(
                    f"{self.name}: incremental ll drift {drift:.3e} after "
                    "tempering; rebuilding log_like from the residual."
                )
                try:
                    _chk = _to_numpy(check)
                    _off = np.argsort(np.abs(_chk))[::-1][:5]
                    logger.warning(
                        f"{self.name}: tempering drift by walker (top5): "
                        + ", ".join(f"w{int(i)}: {float(_chk[int(i)]):+.3e}"
                                    for i in _off))
                except Exception:
                    pass
                with tm.span("ll_inject_drift"):
                    new_state.log_like[0] = self.check_ll_inject(model, band_sorter)

            with tm.span("mempool_free"):
                self.mempool.free_all_blocks()
            et_temp = time.perf_counter()
            logger.info(f"Runtime of {self.name} tempering is {round(et_temp - st_temp,3)} seconds.")
            # Diagnostic: per-temperature alive source counts after run_tempering
            # _alive_per_temp_post_temp = [
            #     int(band_sorter.inds[band_sorter.temp_inds == _t].sum()) for _t in range(ntemps)
            # ]
            # logger.info(f"Alive sources per temp after run_tempering: {_alive_per_temp_post_temp}")

        # TODO ask michael about this print("make sure this works for rj")
        with tm.span("write_back"):
            self._write_back_state(new_state, band_sorter)

        # High-f band shutoff tick — OCCUPANCY-based (user key change
        # 2026-08-15), once per iteration on the designated move.
        #
        # POSITION IS LOAD-BEARING: immediately after ``_write_back_state``,
        # which is the first moment ``new_state``'s branch reflects THIS
        # propose's births and deaths (until it runs they live only in
        # ``band_sorter``). Ticking any earlier reads the PRE-propose
        # occupancy and can shut off — and, under the full RJ freeze, trap a
        # source in — a band on the very iteration it stopped being barren.
        # It sat at the tail of ``run_proposal`` from 2026-08-15 to
        # 2026-08-28 reading an out-of-scope ``new_state``, raising NameError
        # into a silent guard on every propose; the valve never fired once.
        #
        # Guarded, because a diagnostic must not kill a propose — but the
        # guard LOGS. A silent one is what made the original defect survive
        # 57 iterations and 26 job launches without a single line of evidence.
        try:
            if self._band_shutoff_enabled():
                self._update_band_shutoff(
                    self._band_occupancy_cold_max(new_state), new_state)
        except Exception:
            logger.warning(
                "%s: band-shutoff tick failed this propose; the valve is "
                "NOT running (streaks are frozen wherever they stood)",
                self.name, exc_info=True)

        et_all = time.perf_counter()
        logger.info(f"Full runtime of {self.name} is {round(et_all - st_all, 3)} seconds.")
        num_active_leaves = work.inds[0].sum(axis=-1)
        logger.info(f"Number of active leaves in cold chain after proposal: {num_active_leaves}")

        new_inds = cp.asarray(work.inds)
        del band_sorter
        with tm.span("mempool_free"):
            self.mempool.free_all_blocks()
        with tm.span("sorter_rebuild"):
            new_band_sorter = BandSorter(
                work,
                self.band_edges,
                self.band_N_vals,
                force_backend=self.force_backend,
                transform_fn=self.parameter_transforms,
                max_data_store_size=self.max_data_store_size,
                gb=self.gb,
                gb_wdm_comp=self.gb_wdm_comp,
                gb_fd_comp=self.gb_fd_comp,
                wdm_band_slab_layers=self.wdm_band_slab_layers,
                wdm_slab_guard_layers=self.wdm_slab_guard_layers,
                psd_shared_mirror=self.psd_shared_mirror,
                psd_mirror_parity_proposes=self.psd_mirror_parity_proposes,
                psd_mirror_parity_rows=self.psd_mirror_parity_rows,
                waveform_kwargs=self.waveform_kwargs,
            )

        # in-model inds will not change
        tmp_freqs_find_bands = cp.asarray(work.coords[:, :, :, 1])

        # calculate current band counts
        band_here = (
            cp.searchsorted(self.band_edges, tmp_freqs_find_bands.flatten() / 1e3, side="right") - 1
        ).reshape(tmp_freqs_find_bands.shape)

        group_temp_finder = [
            cp.repeat(cp.arange(ntemps), nwalkers * nleaves_max).reshape(
                ntemps, nwalkers, nleaves_max
            ),
            cp.tile(cp.arange(nwalkers), (ntemps, nleaves_max, 1)).transpose((0, 2, 1)),
            cp.tile(cp.arange(nleaves_max), ((ntemps, nwalkers, 1))),
        ]

        # TEMPERING
        self.temperature_control.swaps_accepted = np.zeros(ntemps - 1)
        self.temperature_control.swaps_proposed = np.zeros(ntemps - 1)

        with tm.span("mempool_free"):
            self.mempool.free_all_blocks()

        self.time += 1
        # self.xp.cuda.runtime.deviceSynchronize()

        with tm.span("band_info"):
            band_info = new_band_sorter.get_band_info()

        # prop/acc counts: row 0 = RJ, row 1 = in-model; band_info wants
        # (num_bands, ntemps) summed over walkers. The two families are
        # recorded separately (one propose produces both kinds).
        sub = new_state.sub_states[self.branch_name]
        # LADDER ADAPTATION WHEN THE PERMUTED SWAPS ARE OFF. Must land
        # BEFORE the write-back on the next line, which is what persists
        # band_temps into the state.
        #
        # AUTO by default, and deliberately so: _adapt_band_temps is called
        # from run_tempering and nowhere else, so
        # {BRANCH}_RUN_FANCY_TEMPERING=0 silently FREEZES the ladder for the
        # whole run. Making the operator remember a second knob to avoid
        # that is how a run quietly samples a fixed ladder for 2000
        # iterations. "off"/"on" force it either way.
        _vadapt = os.environ.get(
            f"{str(self.branch_name).upper()}_VERTICAL_ADAPT_LADDER", "auto"
        ).strip().lower()
        if _vadapt == "auto":
            _vadapt_on = (not self.run_swaps) and bool(
                getattr(self, "temper_vertical", False))
        else:
            _vadapt_on = _vadapt in ("1", "true", "on")
        if _vadapt_on:
            self._vertical_adapt_ladder(band_temps)
        _vp = getattr(self, "_vert_ladder_prop", None)
        _tried = _to_numpy(band_swaps_proposed) + (0 if _vp is None else _to_numpy(_vp))
        self._warn_untried_pairs(getattr(self, "_vert_ladder_wanted", None), _tried)
        sub.advance_ladder_clock(_tried)
        sub.band_info["band_temps"][:] = _to_numpy(band_temps)
        sub.band_info["band_num_binaries"][:] = band_info["band_counts"]
        sub.accumulate_proposals(
            _to_numpy(prop_counts[0].sum(axis=1).T),
            _to_numpy(acc_counts[0].sum(axis=1).T),
            is_rj=True,
        )
        sub.accumulate_proposals(
            _to_numpy(prop_counts[1].sum(axis=1).T),
            _to_numpy(acc_counts[1].sum(axis=1).T),
            is_rj=False,
        )
        sub.accumulate_swaps(
            _to_numpy(band_swaps_proposed), _to_numpy(band_swaps_accepted)
        )
        if _vp is not None:        # the vertical ones, see _propose_orchestrated
            sub.accumulate_swaps(
                _to_numpy(_vp), _to_numpy(self._vert_ladder_acc))
        # TODO: check rj numbers

        # new_state.log_like[:] = self.check_ll_inject(new_state)

        with tm.span("mempool_free"):
            self.mempool.free_all_blocks()
        with tm.span("ll_inject_final"):
            new_state.log_like[:] = self.check_ll_inject(model, new_band_sorter)

        # Per-band progressive leaf caps advance AFTER the final residual
        # rebuild so the convergence metric sees the accepted state. Only
        # the designated updater move (one RJ move per iteration) advances
        # the counters; every cap-enabled RJ move enforces the gate.
        if self._band_leaf_cap is not None and self.leaf_cap_update:
            self._update_band_leaf_caps(model, new_state, band_info["band_counts"])

        # Same ownership rule as the caps above -- see the twin call site in
        # the orchestrated propose.
        if self.leaf_cap_update:
            self._update_search_stages(new_state, band_info["band_counts"])
            self._fold_local_cold_peak(new_state)
            self._update_search_band_shutoff(
                model, new_state, band_info["band_counts"])

        # if self.is_rj_prop:
        #     pass  # print(self.name, "2nd count check:", new_state.branches[self.branch_name].inds.sum(axis=-1).mean(axis=-1), "\nll:", new_state.log_like[0] - orig_store, new_state.log_like[0])

        # new_state.log_prior[:] = model.compute_log_prior_fn(new_state.branches_coords, inds=new_state.branches_inds, supps=new_state.supplemental)
        accepted = np.zeros((engine_ntemps, nwalkers), dtype=bool)

        num_active_sources = work.inds.sum(axis=-1)[0]
        logger.info(f"Current number of active sources in cold chain is {num_active_sources}")

        # ACCEPTANCE RATES for this propose, split RJ vs in-model, cold chain
        # (temp 0) and all-temperature. Nothing logged them before, which made
        # every proposal-machinery A/B unjudgeable -- exact-vs-borrowed info
        # matrices, whether the pure in_model move still earns its place, a
        # changed jump scale. Pure logging; counters already exist.
        try:
            _pc, _ac = _to_numpy(prop_counts), _to_numpy(acc_counts)

            def _rate(row, cold_only):
                """``(acceptance rate, proposals)`` of count row 0 (RJ) or 1 (in-model)."""
                pr = _pc[row][0] if cold_only else _pc[row]
                ac = _ac[row][0] if cold_only else _ac[row]
                tot = float(pr.sum())
                return (float(ac.sum()) / tot if tot > 0 else float("nan"), tot)

            (rj_c, rj_cn), (rj_a, rj_an) = _rate(0, True), _rate(0, False)
            (im_c, im_cn), (im_a, im_an) = _rate(1, True), _rate(1, False)
            logger.info(
                "[GB_ACCEPT %s] rj cold %.4f (n=%.0f) all %.4f (n=%.0f) | "
                "in-model cold %.4f (n=%.0f) all %.4f (n=%.0f)",
                self.name, rj_c, rj_cn, rj_a, rj_an, im_c, im_cn, im_a, im_an,
            )
            # PER-WALKER cold in-model decomposition (shard-bug hunt
            # 2026-08-12): on 2 GPUs the aggregate cold rate halves vs
            # 1 GPU. (a, a, ~0, ~0) convicts the WALKER-sharded parent
            # side (shard-1 residual rows); a uniform a/2 convicts the
            # BAND-sharded cell scoring side (device-1 band cells).
            with np.errstate(invalid="ignore", divide="ignore"):
                _im_w = _ac[1][0].sum(axis=-1) / _pc[1][0].sum(axis=-1)
            logger.info(
                "[GB_ACCEPT %s] in-model cold PER WALKER: %s",
                self.name, np.array2string(_im_w, precision=3),
            )
        except Exception as exc:  # never break a propose for a log line
            logger.debug("[GB_ACCEPT %s] skipped: %r", self.name, exc)

        # [FSTAT_CTR] propose-end total of lookup-miss fallback rows (the
        # per-unit precompute lines carry the running count; this is the
        # per-propose sum for the job-195 rj_fstat_centers growth hunt).
        if (self.is_rj_prop and getattr(self, "rj_fstat_dist_birth", False)
                and not self.rj_replace):
            _tbl = self._fstat_ctr_table_active()
            # Report the PER-ROW bypass when active (2026-08-26): this
            # line previously printed the table's mere existence and
            # actively misled a forensics pass into thinking per-row
            # centers never engaged.
            logger.info(
                "[FSTAT_CTR %s] propose total: mode=%s (%s), "
                "fallback-computed rows %d", self.name,
                (("perrow (unit-cache)" if self._perrow_unit_cache()
                  else "perrow (table bypassed, per-round)")
                 if self._rj_birth_perrow()
                 else self._fstat_ctr_mode()),
                f"{int(_tbl['f0_mHz'].shape[0])}-node table"
                if _tbl is not None else "per-unit hoist",
                int(getattr(self, "_fstat_ctr_fallback_rows", 0)),
            )

        # Stage-timing breakdown for this propose (see _ProposeTimer).
        logger.info(
            "[GB_TIMING %s] %s",
            self.name,
            tm.report(time.perf_counter() - st_all),
        )

        self._buffer_cache_teardown()
        # Drop the per-unit F-stat NM lane adapter: its closure pins the
        # reference walker's rows on EVERY device, and the pool sweep in
        # the teardown above can only reclaim them once released.
        self._fstat_nm_lanes = None

        return new_state, accepted

    def _warn_start_excess(self, start_diffs):
        """Warn when a proposal starts with a residual that fits better than stored.

        The check at the start of a proposal rebuilds the residual when its
        log-likelihood is BELOW the stored one by 5e-5 or more (the check doubles
        a negative difference and compares it with 1e-4). A positive difference
        cancels in that check: it goes into ``start_diffs``, which the later
        drift checks subtract. Nothing is changed here, it is only made visible.

        Args:
            start_diffs (np.ndarray): ``(nwalkers,)`` absolute differences of a
                start that was not rebuilt, so all that are not tiny are positive.
        """
        diffs = _to_numpy(start_diffs)
        worst = int(np.argmax(diffs))
        if diffs[worst] >= 5e-5:
            logger.warning(
                "%s%s: at the start of the proposal the log-likelihood of the residual is "
                "above the stored one by up to %.3e (walker %d). The stored value is kept, "
                "and the drift checks of this proposal leave the difference out.",
                self._rank_tag(), self.name, float(diffs[worst]), worst)

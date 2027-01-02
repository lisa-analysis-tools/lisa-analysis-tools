"""One pass over all frequency bands: the groups of bands in turn, the pick of a binary in
each, and the bookkeeping of the log-likelihood.
"""

from __future__ import annotations

import os
import logging
import numpy as np
from ....utils.utility import get_array_module
from .bands import BandScheduler, _RoutedBandEngine, open_band_range, unpack_special_index

try:
    import cupy as cp
    import cupy
    gpu_available = True
except ModuleNotFoundError:
    import numpy as cp

    gpu_available = False

from ..common import _to_numpy
from .diagnostics import _ortho_ll_summary
from .in_model import (
    _column_atomic_newborn,
    _column_chunks,
    _converge_stage_allows,
    _grouped_flush_classes,
    _order_pool_by_column,
    _split_by_newborn,
)
from .timing import _tspan
from .workspace import (
    _assert_labels_flushed,
    _assert_unit_scan_partition,
    _draw_unit_scan_schedule,
    _format_unit_scan_schedule,
    _unit_class_label,
    _unit_pass_remainder,
    _unit_residue_mask,
)

logger = logging.getLogger("lisatools.globalfit.moves.gbspecialstretch")


class PassesMixin:
    """One pass over all frequency bands."""

    def run_proposal(self, model, state, band_sorter, band_temps, *,
                     scan_schedule=None):
        """One full pass of per-band proposals.

        Bands are partitioned into ``self.band_units`` units by
        ``band_index % band_units`` (stride-k generalization of the
        historical odd/even parity, which is stride 2; ``GB_BAND_UNIT_STRIDE``,
        stock default 9). A unit's bands run CONCURRENTLY in
        independent buffer cells -- valid because same-unit bands keep
        ``band_units - 1`` closed bands of separation, sized against the
        edge-source FD supports (``check_band_support_separation``; the
        get_n 2*get_N width rule guarantees stride 2), so cross-cell
        template overlaps ``<h_i|h_j>`` are ~0 and likelihood deltas add
        by bilinearity (the orthogonality physics ruling; monitors:
        GB_ORTHO_CHECK / GB_ORTHO_LL_CHECK).

        For each band-parity unit: *open* the parity class (cold-chain
        templates restored into the parent residual so every central-band
        window holds coordinate-independent raw data), load the
        (temp, walker, band) cells into the sub-band buffer, then repeatedly
        pick one not-yet-visited source per active cell (random order,
        without replacement) and run the RJ step plus the in-model repeats
        on it. Finished cells are swapped out for pending ones. *Closing*
        the parity class re-subtracts the cold-chain templates with the
        possibly-updated coordinates -- that is what propagates accepted
        cold-chain changes into the parent residual for the next unit and
        for the tempering stage.

        SCAN SCHEDULE. The classes are visited IN ORDER from a start
        class drawn once per propose. Two default-OFF knobs shape that
        sweep without touching stride or membership:
        ``{BRANCH}_BAND_UNIT_START_PER_WALKER`` gives each walker its own
        start and ``{BRANCH}_BAND_UNIT_DIR_PER_WALKER`` its own +/-1
        rotation direction. Each class is visited exactly ONCE per sweep
        (see TODO(band-unit-repeats) in submit_gf_3mo_v7.sh for why the
        N-consecutive-passes variant was removed). The order draws are uniform
        and state-independent (detailed balance -- see
        :func:`_draw_unit_scan_schedule`); the schedule is logged once
        per propose as ``[GB_UNIT_SCAN]``.

        ``scan_schedule`` (default ``None`` = draw here, today's
        behaviour) accepts a ready ``(unit_starts, unit_dirs)`` pair and
        SKIPS the draw entirely -- no ``model.random`` consumption. Under
        the multi-rank fan-out the head draws the whole N-walker schedule
        once and ships each rank its own walker block, so the sweep order
        is the single-process one no matter how the walkers are split.
        Whatever is used is still checked by
        :func:`_assert_unit_scan_partition` and logged.

        ORTHOGONALITY UNDER A PER-WALKER ORDER. The concurrency argument
        is already a PER-WALKER property and survives unchanged:
        concurrently-scored cells credit their deltas additively into the
        same PARENT ROW, and parent rows are per-walker, so cells of
        different walkers write to disjoint rows and cannot interfere.
        Each walker still keeps ``band_units - 1`` closed bands of
        separation within its own open set. GB_ORTHO_LL_CHECK compares
        credited vs realized lnL per walker and stays valid as is.

        CROSS-WALKER AGGREGATION (checked, not assumed). Nothing inside
        this loop aggregates across walkers: the at-cap census is per
        ``(temp, walker, cap cell)``. The two aggregators that DO pool
        cold walkers per band -- ``_update_band_leaf_caps`` and
        ``_update_band_shutoff`` -- both run once per propose at the END
        of ``propose``, by which time every walker has visited every
        class exactly once, so they see the same fully-refreshed
        population as under the global order. ⚠ If a cross-walker
        aggregation is ever moved INSIDE this loop, a per-walker order
        would hand it a partially-refreshed population within the
        iteration; re-derive it per walker or hoist it back out.

        Called for every GB / VGB move: by ``_gb_serve_run_proposal`` on each
        compute rank (fan-out) and by ``_propose_legacy`` (single process), and
        once per pass by ``_run_group_passes`` under the level-2 group rule.
        Knobs read here include ``GB_ORTHO_LL_CHECK`` (default 1, v9: 1),
        ``GB_ORTHO_CHECK`` (premise check, v9: 0), the band-unit schedule knobs
        above, ``GB_RJ_LIVE_CAP_PICK`` / ``GB_RJ_SKIP_CAPPED`` (leaf caps only;
        off in v9) and the barren-band freeze of
        ``GB_RJ_BAND_SHUTOFF_*`` / per-walker valve.

        Args:
            model (eryn.model.Model): Carries ``analysis_container_arr`` (the
                parent residual, edited in place) and ``random``.
            state (GFState): The working state (this rank's walker block).
            band_sorter (BandSorter): The propose's source table (RJ sorters
                include dead slots).
            band_temps (xp.ndarray): Per-band temperature ladder.
            scan_schedule (tuple, optional): ``(unit_starts, unit_dirs)`` drawn by
                the head; ``None`` draws it here.

        Returns:
            tuple[xp.ndarray, xp.ndarray, xp.ndarray]: ``(ll_change_log,
            prop_counts, acc_counts)``; ``ll_change_log`` is ``(ntemps,
            nwalkers, num_bands)`` accepted lnL change, the count arrays are
            ``(2, ntemps, nwalkers, num_bands)`` with row 0 = RJ proposals and
            row 1 = in-model proposals.
        """
        ll_change_log = cp.zeros((self.ntemps, self.nwalkers, self.num_bands))
        prop_counts = cp.zeros((2, self.ntemps, self.nwalkers, self.num_bands), dtype=int)
        acc_counts = cp.zeros_like(prop_counts)

        # One debug figure per STAGE per run_proposal call (i.e. per sampler
        # step): _debug_plot_band consumes this set. The band-null log fires
        # once per step too.
        self._dbg_plotted_stages = set()
        self._dbg_null_logged = False
        self._dbg_seq_done = False
        self._dbg_rj_done = False

        # Reference walker for the F-stat distance-birth proposal center
        # (computed once per proposal; see _fstat_reference_walker).
        self._fstat_walker_ref = (
            self._fstat_reference_walker(model)
            if self.rj_fstat_dist_birth else 0
        )

        units = self.band_units if self.num_bands > 1 else 1

        # ================= BAND-CLASS SCAN SCHEDULE =================
        # Historically ONE global rotation: start_unit = randint(units),
        # then classes in order for every walker. Two knobs generalize it
        # (both default OFF = the single global start, direction +1, and
        # exactly one randint(units) drawn, so the RNG stream and the
        # whole propose stay bit-identical):
        #
        #   * per-walker START -- walker w begins at its own start_w;
        #   * per-walker DIRECTION -- walker w rotates by d_w in {+1,-1}
        #     (meaningless at units <= 2, where both directions trace the
        #     same cycle, so the draw is skipped there).
        #
        # The classes are still visited IN ORDER: this is the phase and
        # sign of a cyclic rotation, NOT a scrambled permutation. Since
        # gcd(1, units) == 1, every walker still visits every class
        # exactly once per sweep (the partition property), so every
        # source is opened exactly once.
        #
        # ⚠ DETAILED BALANCE: the draw is uniform and reads NO chain
        # state -- see _draw_unit_scan_schedule, which takes no state
        # argument by design. Never pick a start or direction by a
        # heuristic (stuckness, logL, occupancy): that breaks
        # stationarity even though the sweep still looks like a sweep.
        #
        # WHAT THIS IS AND IS NOT. Cheap decorrelation hygiene at zero DB
        # cost. Reordering never makes two classes concurrent (classes
        # are still opened one at a time, per walker, with units - 1
        # closed bands of separation), and it does not change any
        # conditional. Within one sweep the only difference is whether a
        # neighbouring class's contribution is seen pre- or post-update.
        _per_walker_start = bool(self.band_unit_start_per_walker) and units > 1
        _per_walker_dir = bool(self.band_unit_dir_per_walker) and units > 2
        if scan_schedule is None:
            _unit_starts, _unit_dirs = _draw_unit_scan_schedule(
                model.random, self.nwalkers, units,
                _per_walker_start, _per_walker_dir,
            )
        else:  # head-drawn (multi-rank): this rank's block of the N-walker
            # schedule. The draw is the FIRST model.random consumer in this
            # method, so shipping it consumes nothing here and the rest of
            # the rank's stream is untouched.
            _unit_starts, _unit_dirs = scan_schedule
        _unit_per_walker = _per_walker_start or _per_walker_dir
        # Verify the partition rather than trust it. These knobs run in PE
        # as well as search (user ruling 2026-08-29), so a broken schedule
        # would be a POSTERIOR bug, not just slow mixing -- and it would be
        # invisible. units*nwalkers ints per propose.
        _assert_unit_scan_partition(_unit_starts, _unit_dirs, units)

        # (HISTORICAL -- this variant was REMOVED; every class is visited
        # exactly once per sweep, see the docstring. The reasoning is kept
        # for whoever revisits it.)
        # SEARCH-ONLY unit repeats. N consecutive passes over each class
        # before advancing, the WHOLE block (open -> RJ -> in-model
        # repeats -> close) each time.
        #
        # ⚠ COST IS LINEAR IN N: units*N passes instead of units, so N=2
        # roughly doubles the GB sweep work per iteration and N=3 roughly
        # triples it.
        #
        # WHY THE CLASS IS RE-OPENED EVERY PASS rather than held open
        # across the N passes (which would save the open/close residual
        # fills). Two reasons, and the first is the point of the feature:
        #   1. the refreshed residual context IS the mechanism -- closing
        #      re-subtracts the cold-chain templates at their newly
        #      accepted coordinates, so pass k+1 proposes against
        #      neighbours that have actually moved. Holding the class
        #      open would give N passes against one frozen context.
        #   2. several per-pass caches are (re)built at unit open from
        #      the sorter's unit-open census -- the at-cap mask
        #      (_rj_at_cap_mask), the replace census (_replace_cap_census,
        #      whose docstring records that band_sorter.freqs is a
        #      construction-time snapshot), the RJ flip draw. Reusing
        #      them across passes would score later passes against a
        #      stale census.
        # OBSERVABILITY: one greppable line per propose naming the whole
        # schedule (per-walker start/direction pairs + stride + digest).
        logger.info(
            _format_unit_scan_schedule(
                _unit_starts, _unit_dirs, units, name=self.name
            )
        )

        # [GB_ORTHO_LL] bilinearity bookkeeping check
        # (GB_ORTHO_LL_CHECK, default ON, user ruling 2026-08-15 -- the
        # cost is two extra parent-residual likelihood() evals per unit,
        # ~1.5 s/propose, negligible; =0 disables): per concurrent group
        # (one unit's simultaneously-scored cells), compare the sum of
        # per-buffer lnL deltas (the cold rows of ``ll_change_log``,
        # realized per-slab under the default GB_CELL_LL_CREDIT
        # crediting) against the realized delta on the OVERALL parent
        # residual across the unit's open -> proposals -> close.
        # Orthogonality is what makes the two agree (see
        # _ortho_ll_summary); this is the accuracy monitor for the
        # concurrent sub-band scheduling.
        _ortho_ll_on = os.environ.get("GB_ORTHO_LL_CHECK", "1") == "1"

        # one-walker replica mode: this rank's owned-row mask (alive rows
        # of its owned bands + dead rows of its owned bands in its slot
        # partition; None outside replica mode). Computed once for the
        # whole propose -- the owned band range and this replica's slot
        # partition are static per propose, so it does not change per unit.
        _owned = self._owned_rows_mask(band_sorter)

        for unit_i in range(units):
            remainder = _unit_pass_remainder(
                _unit_starts, _unit_dirs, unit_i, units
            )
            if not _unit_per_walker:
                # scalar path: literally the legacy call signature, so
                # the knob-OFF sweep is bit-identical by construction.
                remainder = int(remainder[0])
                _res_mask = None
                _unit_kw = dict(units=units, remainder=remainder)
            else:
                # PER-WALKER path: the residue test moves into the
                # ``extra_bool`` hook get_subset_bool already ANDs in
                # (shape (num_sources,)), so it stays one vectorized
                # expression -- no loop over walkers, and slot packing
                # (special = (temp*nwalkers + walker)*1e6 + band) keeps
                # cells unique across walkers regardless.
                _res_mask = _unit_residue_mask(
                    band_sorter.band_inds, band_sorter.walker_inds,
                    units, remainder,
                )
                _unit_kw = dict(extra_bool=_res_mask)

            # one-walker replica mode: OPEN/CLOSE (below) touch only this
            # rank's owned bands (+ its slot-partitioned dead rows), so the
            # cold-chain residual passes never move sources outside its
            # static band range.
            if _owned is not None:   # compute _owned once before the unit loop: it does not change per unit
                _unit_kw = dict(_unit_kw)
                _unit_kw["extra_bool"] = (_owned if _unit_kw.get("extra_bool") is None
                                          else (_unit_kw["extra_bool"] & _owned))
            _rem_lbl = _unit_class_label(remainder)

            if _ortho_ll_on:
                _oll_direct0 = _to_numpy(
                    model.analysis_container_arr.likelihood()
                ).copy()
                _oll_credit0 = _to_numpy(ll_change_log[0].sum(axis=-1)).copy()

            if self.debug:
                _dbg_ll_unit_start = _to_numpy(
                    model.analysis_container_arr.likelihood()
                ).copy()
                _dbg_change_start = _to_numpy(ll_change_log[0].sum(axis=-1)).copy()

            # one-walker replica mode: snapshot this unit's owned cold-chain
            # rows before OPEN so the CLOSE-time delta (below) can tell
            # which of them moved/were born/died during the unit -- that
            # delta is what gets exchanged with the other replicas so every
            # copy of the residual agrees after every unit.
            if _owned is not None:
                _unit_residue = (
                    _res_mask if _res_mask is not None
                    else (band_sorter.band_inds % units == remainder)
                )
                _ledger_xp = band_sorter.xp
                _ledger_sel = _ledger_xp.where(
                    _owned & (band_sorter.temp_inds == 0) & _unit_residue
                )[0]
                _ledger_before = self._ledger_snapshot(band_sorter, _ledger_sel)

            # Open this parity class in the parent residual.
            with _tspan(getattr(self, "_prop_timer", None), "unit_open_close"):
                self.remove_cold_chain_sources_from_residual(
                    model, band_sorter, **_unit_kw
                )
            self._debug_cold_chain_residual_loaded(model, _rem_lbl)

            # RJ subsets include the dead (freshly-drawn) slots so births
            # can be proposed — EXCEPT removal-only, where _run_rj_step
            # force-rejects every birth: dead slots would only burn pick
            # rounds and scheduler cell counts on guaranteed -inf rows, so
            # the subset is alive-only, exactly like an in-model move (and
            # a cell with no alive sources never enters the scheduler; zero
            # alive anywhere -> get_subset returns None -> unit skipped).
            apply_inds = (not self.is_rj_prop) or self.rj_removal_only


            _first_band, _stop_band = open_band_range(
                self.num_bands, self.edge_bands_open)
            extra_bool = (
                (band_sorter.band_inds < _stop_band) & (band_sorter.band_inds >= _first_band)
            ) if self.num_bands > 1 else None

            # one-walker replica mode: restrict RJ/in-model proposals to
            # this rank's owned bands (+ slot-partitioned dead rows) --
            # None outside replica mode (see _owned_rows_mask).
            if _owned is not None:
                extra_bool = _owned if extra_bool is None else (extra_bool & _owned)

            # Per-walker residue test rides in with the other row gates
            # (the units/remainder kwargs below go None in that mode).
            if _res_mask is not None:
                extra_bool = (
                    _res_mask if extra_bool is None
                    else (extra_bool & _res_mask)
                )

            # AT-CAP RJ pick skip (2026-08-12, GB_RJ_SKIP_CAPPED=0 disables):
            # a birth into a band already holding cap[b] alive sources is
            # prior-forbidden, and _run_rj_step already keeps it away from
            # the likelihood kernel -- but the SCHEDULER still picked the
            # dead slots, burning pick rounds and diluting the acceptance
            # counters (a cap-saturated verify showed rj cold 0.0000 over
            # n=2104 all-impossible proposals). Exclude dead slots of
            # AT-CAP cells from the pick pool up front: deaths (alive
            # slots) stay proposable, so caps can still shed sources, and
            # a cell freed by a death mid-unit simply waits one unit for
            # its birth slots (the -inf enforcement in _run_rj_step remains
            # the correctness backstop either way). Counts are taken at
            # unit open, mirroring _run_rj_step's bincount arithmetic.
            self._rj_at_cap_mask = None
            if self.is_rj_prop and self._cap_leaf_cap is not None:
                xp_s = get_array_module(band_sorter.band_inds)
                # CAP-CELL occupancy (user design 2026-08-15): the census
                # and the caps live on the cap grid; scheduling below still
                # runs entirely on the band grid. Overlap mode (2026-08-23):
                # multi-membership census + any-covering-cell at-cap test.
                _cap_inds, _cap_nb, _cap_hn = self._sorter_cap_members(
                    band_sorter
                )
                _flat, _cell_counts = self._cap_cell_counts(
                    band_sorter, _cap_inds, _cap_nb, _cap_hn
                )
                _cap = xp_s.asarray(self._cap_leaf_cap)
                _at_cap = self._cap_at_cap_mask(
                    band_sorter, _cell_counts, _cap, _flat, _cap_inds,
                    _cap_nb, _cap_hn,
                )
                # Per-source at-cap mask for the grouped in-model pool gate
                # (user rule 2026-08-13): at-cap cells never FREEZE sources
                # into the in-model pool — only below-cap cells add (birth)
                # then pool. Snapshot at unit open, same arithmetic as the
                # pick skip below.
                self._rj_at_cap_mask = _at_cap
                # LIVE-cap regime (user design 2026-08-14, default): at-cap
                # cells' dead rows STAY STAGED so a cell freed by an
                # accepted death can birth in the SAME unit — the live
                # per-round gate in _pick_sources throws them away while
                # the cell is at capacity, and the scheduler's finish
                # budget excludes them at unit open (countable-row init in
                # _run_band_unit) with cap-transition adjustments keeping
                # the budget exact (BandScheduler.add_counts). The
                # GB_RJ_LIVE_CAP_PICK=0 fallback restores the 2026-08-12
                # unit-open exclusion (one-unit wait for freed cells).
                _live_cap_on = (
                    not self.rj_removal_only
                    and not self.rj_replace
                    and os.environ.get("GB_RJ_LIVE_CAP_PICK", "1") == "1"
                )
                if (
                    not self.rj_removal_only
                    and not _live_cap_on
                    and os.environ.get("GB_RJ_SKIP_CAPPED", "1") == "1"
                ):
                    _rj_ok = band_sorter.inds | ~_at_cap
                    # Verification fingerprint (user request 2026-08-12):
                    # only DEAD slots of at-cap cells leave the pool (birth
                    # proposals); every alive slot in those cells stays
                    # proposable (deaths).
                    _dead_excluded = int((~_rj_ok).sum())
                    if _dead_excluded:
                        _capped_cells = int(xp_s.unique(
                            _flat[_at_cap & band_sorter.inds]).size)
                        _alive_at_cap = int((band_sorter.inds & _at_cap).sum())
                        logger.info(
                            f"{self.name}: rj at-cap skip -- {_dead_excluded} dead"
                            " (birth) slots excluded (their sub-band is"
                            " saturated across all"
                            f" {self.cap_divisor} cap cells); {_capped_cells}"
                            f" at-cap cap cells hold {_alive_at_cap} alive"
                            " slots that stay proposable (deaths)."
                        )
                    extra_bool = _rj_ok if extra_bool is None else (extra_bool & _rj_ok)
                elif _live_cap_on:
                    _n_reserve = int((~band_sorter.inds & _at_cap).sum())
                    if _n_reserve:
                        logger.info(
                            f"{self.name}: rj at-cap -- {_n_reserve} dead"
                            " (birth) slots staged as live-gated re-entry"
                            " reserve across"
                            f" {int(xp_s.unique(_flat[_at_cap & band_sorter.inds]).size)}"
                            " at-cap cap cells (births open the round a death"
                            " frees a cell in the sub-band)."
                        )

            # High-f barren-band shutoff enforcement (user design
            # 2026-08-14): dead rows of shut-off bands never enter the
            # subset — no draws consumed, no rounds, no counters.
            #
            # ==================================================================
            # A SHUT-OFF BAND IS FROZEN FOR RJ AT EVERY TEMPERATURE.
            # (user ruling 2026-08-28, REVERSING the earlier births-only
            # rule — read the history below before changing it back)
            # ==================================================================
            # EVERY row of a shut-off band leaves the subset: dead rows
            # (no births) AND alive rows (no deaths). The mask is indexed
            # by BAND ALONE (``_shut_dev[band_sorter.band_inds]`` — no
            # temperature term), so this holds at every temperature, hot
            # chains included. The band is inert for RJ until revived.
            #
            # WHY THIS REVERSED. The original rule kept alive rows
            # proposable so the band would DRAIN: hot chains sample close
            # to the prior and DO populate barren high-f bands with junk
            # leaves, and under a PERMANENT shutoff freezing them would
            # trap that junk forever — the model would carry sources the
            # cold chain had proven were not real, with no way out.
            #
            # Revival removed that objection. The shutoff is no longer
            # permanent: ``_band_shutoff_revive`` clears the set on a new
            # F-stat epoch fit and, failing that, after
            # GB_RJ_BAND_SHUTOFF_RESET_ITERS iterations. So trapped junk
            # is bounded — it is released at the next revival and can be
            # removed then. Given that, spending removal proposals and
            # swap work on a band the cold chain has proven barren is
            # waste, and freezing it outright is the cheaper choice.
            #
            # THE STANDING INVARIANT, therefore:
            #   shut-off band == no RJ of any kind, at any temperature,
            #   and no tempering swaps, until it is revived.
            # ⚠ If revival is ever removed or disabled
            # (GB_RJ_BAND_SHUTOFF_RESET_ITERS=0 AND no refits), this
            # becomes a PERMANENT freeze and the trapped-junk problem
            # above comes back. The two rules are coupled: do not disable
            # revival without restoring the drain.
            # ==================================================================
            _shut = getattr(self, "_rj_band_shutoff", None)
            if (
                _shut is not None and bool(_shut.any())
                and self._band_shutoff_enabled()
            ):
                xp_s2 = get_array_module(band_sorter.band_inds)
                _shut_dev = xp_s2.asarray(_shut)
                # FULL FREEZE, not a drain (user ruling 2026-08-28,
                # REVERSING the earlier births-only rule). Every row of a
                # shut-off band leaves the RJ subset -- alive as well as
                # dead -- so the band takes no births AND no deaths until
                # it is revived.
                _shut_ok = ~_shut_dev[band_sorter.band_inds]
                extra_bool = (
                    _shut_ok if extra_bool is None
                    else (extra_bool & _shut_ok)
                )

            # PER-(WALKER, BAND) VALVE, composed with OR against the
            # per-band one above (a row is frozen if EITHER says so). Same
            # FULL FREEZE semantics -- alive rows leave the subset too, so
            # the pair takes no births AND no deaths -- and the same
            # release rule, except that this valve's release is the start of
            # the next RECIPE STEP rather than a revival counter.
            _shut_w = getattr(self, "_rj_band_shutoff_w", None)
            if _shut_w is not None and bool(_shut_w.any()):
                xp_s3 = get_array_module(band_sorter.band_inds)
                _shut_w_dev = xp_s3.asarray(_shut_w)
                _shut_w_ok = ~_shut_w_dev[
                    band_sorter.walker_inds, band_sorter.band_inds]
                extra_bool = (
                    _shut_w_ok if extra_bool is None
                    else (extra_bool & _shut_w_ok)
                )

            # EARLY RJ FLIP (user design 2026-08-14): apply the flip
            # fraction where the pre-drawn proposal coordinates/logpdf
            # already live — BEFORE the scheduler is built — by excluding
            # the gated DEAD (birth) slots from the pick pool entirely,
            # exactly like the at-cap skip above. The old in-step gate
            # spent a full pick round + scheduler cell count on every row
            # it then discarded, which is why flip < 1 never saved wall
            # (identical pick census at flip 0.2 and 0.3 in production).
            # Excluded here, gated rows cost nothing: rounds shrink by
            # ~the flip fraction and every birth reaching the kernel is a
            # real proposal. ALIVE slots are NOT gated here — a picked
            # alive source must still pool for its in-model repeats even
            # when its death attempt is flip-gated (user rule 2026-08-12);
            # the death gate stays in _run_rj_step.
            if (
                self.is_rj_prop
                and not self.rj_replace
                and not self.rj_removal_only
                and self.rj_flip_fraction < 1.0
            ):
                xp_s = get_array_module(band_sorter.band_inds)
                dead_ids = xp_s.arange(band_sorter.num_sources)[
                    ~band_sorter.inds
                ]
                n_dead = int(len(dead_ids))
                if n_dead:
                    n_keep = max(
                        1, int(round(self.rj_flip_fraction * n_dead))
                    )
                    birth_ok = xp_s.zeros(
                        band_sorter.num_sources, dtype=bool
                    )
                    birth_ok[
                        dead_ids[xp_s.random.permutation(n_dead)[:n_keep]]
                    ] = True
                    _flip_ok = band_sorter.inds | birth_ok
                    extra_bool = (
                        _flip_ok if extra_bool is None
                        else (extra_bool & _flip_ok)
                    )

            subset = band_sorter.get_subset(
                units=None if _unit_per_walker else units,
                remainder=None if _unit_per_walker else remainder,
                apply_inds=apply_inds,
                extra_bool=extra_bool,
            )
            if subset is not None:
                self._run_band_unit(
                    model, band_sorter, subset, band_temps,
                    ll_change_log, prop_counts, acc_counts,
                )
                # [GB_ORTHO] premise check (default OFF, GB_ORTHO_CHECK=1):
                # sample this unit's closest-frequency cross-band boundary
                # pairs and measure their normalized template overlaps
                # through the installed swap-ll kernels.
                self._run_ortho_premise_check(
                    model, band_sorter, units, remainder
                )

            # Close: re-subtract with (possibly updated) cold-chain coords.
            with _tspan(getattr(self, "_prop_timer", None), "unit_open_close"):
                self.add_cold_chain_sources_to_residual(
                    model, band_sorter, **_unit_kw
                )

            if _ortho_ll_on:
                _oll = _ortho_ll_summary(
                    _to_numpy(model.analysis_container_arr.likelihood())
                    - _oll_direct0,
                    _to_numpy(ll_change_log[0].sum(axis=-1)) - _oll_credit0,
                    float(os.environ.get("GB_ORTHO_LL_TOL", "0.05")),
                )
                logger.info(
                    "[GB_ORTHO_LL %s] unit %d (bands %% %d == %s): "
                    "|direct - credited| cold-walker lnL discrepancy mean "
                    "%.3e max %.3e (walker %d).",
                    self.name, unit_i, units, _rem_lbl,
                    _oll["mean_abs"], _oll["max_abs"], _oll["worst_walker"],
                )
                if _oll["flagged"]:
                    logger.warning(
                        "[GB_ORTHO_LL %s] unit %d: max per-walker "
                        "discrepancy %.3e exceeds GB_ORTHO_LL_TOL=%s -- the "
                        "sum of concurrent per-cell lnL deltas and the "
                        "realized parent-residual delta disagree beyond the "
                        "bilinearity/orthogonality allowance (concurrent "
                        "same-unit windows may be interfering).",
                        self.name, unit_i, _oll["max_abs"],
                        os.environ.get("GB_ORTHO_LL_TOL", "0.05"),
                    )

            if self.debug:
                _dbg_ll_unit_end = _to_numpy(
                    model.analysis_container_arr.likelihood()
                )
                _dbg_change_end = _to_numpy(ll_change_log[0].sum(axis=-1))
                _direct = _dbg_ll_unit_end - _dbg_ll_unit_start
                _tracked = _dbg_change_end - _dbg_change_start
                logger.info(
                    "[GB_DEBUG %s] unit %d (remainder %s) parent-ll reconcile: "
                    "direct per-walker %s vs tracked %s (max abs diff %.3e)",
                    self.name, unit_i, _rem_lbl,
                    np.array2string(_direct, precision=3),
                    np.array2string(_tracked, precision=3),
                    float(np.abs(_direct - _tracked).max()),
                )

            # one-walker replica mode: reconcile the replicas' residual
            # copies for this unit -- diff the owned cold-chain rows
            # against the pre-OPEN snapshot, allgather each rank's changed
            # rows (every rank runs the same head-drawn schedule, so this
            # fires exactly once per unit on every rank), and apply the
            # other ranks' changes to this replica's own residual through
            # the same fill_template engine call used above. Placed AFTER
            # the GB_ORTHO_LL/GB_DEBUG per-unit monitors above (both compare
            # this unit's own credited change against the realized residual
            # change) so a remote rank's accepted moves folded in here never
            # look like an orthogonality violation for THIS unit -- neither
            # block mutates the residual, so moving the ledger past them
            # changes nothing they read. The observed lnL delta the apply
            # itself causes is credited into ``ll_change_log`` (temp 0,
            # this walker, band slot 0 -- any owned band slot works, only
            # the per-walker SUM over bands is read downstream) so it rides
            # along with this rank's own credited change into both the
            # NEXT unit's ortho/debug baseline and the propose-end
            # ``new_part.log_like[0] += ll_change_log.sum(axis=-1)[0]``
            # in ``_gb_serve_run_proposal`` -- otherwise this rank's belief
            # about its own cold lnL would silently fall behind its residual
            # the moment any other replica accepts a move.
            if _owned is not None:
                _ledger_change = self._ledger_delta(_ledger_before, band_sorter)
                _ledger_others = self._ledger_exchange(_ledger_change)
                _ledger_ll_pre = _to_numpy(
                    model.analysis_container_arr.likelihood()
                ).copy()
                self._ledger_apply(model, _ledger_others)
                _ledger_dll = _to_numpy(
                    model.analysis_container_arr.likelihood()
                ) - _ledger_ll_pre
                ll_change_log[0, :, 0] += band_sorter.xp.asarray(_ledger_dll)

            with _tspan(getattr(self, "_prop_timer", None), "mempool_free"):
                if self.backend.uses_cupy:
                    # Debug knob for the 2-GPU incremental-ll-drift hunt:
                    # deviceSynchronize() only syncs the CURRENT device, so
                    # kernels launched inside another shard's device context
                    # (cold-chain fills, per-shard scoring) may still be in
                    # flight when a later step reads their output via peer
                    # access. GB_MULTIGPU_SYNC_DEBUG=1 fences EVERY run
                    # device at each unit boundary: drift gone under the
                    # knob = cross-device stream race confirmed.
                    if os.environ.get("GB_MULTIGPU_SYNC_DEBUG", "0") == "1":
                        for _dev in (
                            getattr(model.analysis_container_arr, "gpus", None)
                            or []
                        ):
                            with self.xp.cuda.Device(int(_dev)):
                                self.xp.cuda.runtime.deviceSynchronize()
                    self.xp.cuda.runtime.deviceSynchronize()
                self.mempool.free_all_blocks()

        # Per-propose acceptance summary (rj = counters[0], in-model =
        # counters[1]; cold = temp index 0) -- the metric the in-model A/Bs
        # and flip-fraction tuning were blocked on.
        try:
            def _sum(a):
                """Host ``int`` sum of a counter array."""
                return int(_to_numpy(a).sum())
            rj_p, rj_a = _sum(prop_counts[0]), _sum(acc_counts[0])
            im_p, im_a = _sum(prop_counts[1]), _sum(acc_counts[1])
            rj_pc, rj_ac = _sum(prop_counts[0][0]), _sum(acc_counts[0][0])
            im_pc, im_ac = _sum(prop_counts[1][0]), _sum(acc_counts[1][0])
            logger.info(
                "[GB_ACCEPT %s] rj cold %d/%d (%.4f) all %d/%d (%.4f) | "
                "in-model cold %d/%d (%.4f) all %d/%d (%.4f)",
                self.name, rj_ac, rj_pc, rj_ac / max(rj_pc, 1),
                rj_a, rj_p, rj_a / max(rj_p, 1),
                im_ac, im_pc, im_ac / max(im_pc, 1),
                im_a, im_p, im_a / max(im_p, 1))
            kc = getattr(self, "_im_kind_counts", None)
            if kc:
                parts = "; ".join(
                    f"{k}: cold {r[3]}/{r[2]} ({r[3] / max(r[2], 1):.4f}) "
                    f"all {r[1]}/{r[0]} ({r[1] / max(r[0], 1):.4f})"
                    for k, r in sorted(kc.items()))
                logger.info("[GB_ACCEPT %s] in-model by proposal type -- %s "
                            "(jump_factor=%.4g)", self.name, parts,
                            self.jump_factor)
                self._im_kind_counts = {}
            self._report_axis_acceptance()
            self._report_obs_motion()
            # GB_JUMP_TRACE: emitted next to [GB_ACCEPT] so the rate and the
            # displacement that produced it are read together.
            self._jump_trace_report()
            self._infomat_warned = False        # re-arm the route indicator
            # Denominator split (user request 2026-08-14): the headline is
            # MH acceptance among VIABLE births -- rows the sampler
            # actually compared -- with the auto-reject classes broken
            # out. With the live cap gate on, "capped" should read ~0.
            sp = getattr(self, "_rj_split", None)
            if sp:
                v, vc = sp.get("viable", 0), sp.get("viable_cold", 0)
                ba, bac = sp.get("birth_acc", 0), sp.get("birth_acc_cold", 0)
                logger.info(
                    "[GB_ACCEPT rj-split %s] births %d: viable %d "
                    "(acc %d = %.4f; cold %d/%d = %.4f) | gated: prior %d "
                    "oob %d capped %d | scored-dropped: snr %d kernel %d | "
                    "deaths %d (acc %d)",
                    self.name, sp.get("births", 0), v,
                    ba, ba / max(v, 1), bac, vc, bac / max(vc, 1),
                    sp.get("prior", 0), sp.get("oob", 0),
                    sp.get("capped", 0), sp.get("snr", 0),
                    sp.get("kernel", 0), sp.get("deaths", 0),
                    sp.get("death_acc", 0))
                _sn = float(sp.get("stale_n", 0.0))
                if _sn > 0:
                    # Geometric-mean detected/F-stat SNR ratio of the scored
                    # births plus the tails; see the accumulation site.
                    logger.info(
                        "[GB_BIRTH_STALE %s] scored births %d: detected/"
                        "optimal SNR of the drawn template, geo-mean %.3f; "
                        "ratio < 0.5 (peak gone from the residual): %.1f%%; "
                        "> 1.5: %.1f%%",
                        self.name, int(_sn),
                        float(np.exp(sp.get("stale_lnr_sum", 0.0) / _sn)),
                        100.0 * sp.get("stale_lo", 0.0) / _sn,
                        100.0 * sp.get("stale_hi", 0.0) / _sn)
                if getattr(self, "fanout_active", False):
                    # multi-rank: the census dies here, before gb_finish can
                    # ship it, so keep a host copy for that command's reply
                    self._rj_split_last = dict(sp)
                # warm-start self refit: credit this census to the container
                # this propose drew from ([GB_WARM_SELF <move>] line)
                self._warm_self_note(sp)
                # GB parallel residual search ([GB_PARA_SEARCH <move>] line)
                self._para_search_note(sp)
                self._rj_split = None
            # ---- GB_CAP_DIAG report (read-only) --------------------------
            # THE DECISIVE LINE. into_at_cap > 0 => the birth gate leaked
            # and births ARE the route; == 0 => births are exonerated and
            # the seam doubles arrive some other way. same_flat_repeat > 0
            # => two births into one (temp, walker, cell) inside a single
            # scored batch, which serial-within-band + the residue stride
            # is supposed to make impossible.
            _cd = getattr(self, "_cap_diag_acc", None)
            if _cd:
                logger.info(
                    "[GB_CAP_DIAG %s] accepted births %d over %d scored "
                    "batches: INTO AN AT-CAP CELL %d (%.4f%%), same-cell "
                    "repeats within a batch %d || COLD: births %d, "
                    "into-at-cap %d, same-cell repeats %d",
                    self.name, _cd.get("births", 0), _cd.get("rounds", 0),
                    _cd.get("into_at_cap", 0),
                    100.0 * _cd.get("into_at_cap", 0)
                    / max(_cd.get("births", 0), 1),
                    _cd.get("same_flat_repeat", 0),
                    _cd.get("cold_births", 0),
                    _cd.get("cold_into_at_cap", 0),
                    _cd.get("cold_same_flat_repeat", 0),
                )
                self._cap_diag_acc = None
                self._diag_gate = None
            # rj_replace's own swap census (populated only by
            # _run_replace_step; no-op for every other move).
            self._replace_census_report()
            # The high-f band shutoff tick USED TO SIT HERE and must not
            # come back (defect 2026-08-28, dead since 02324b2b introduced
            # it on 08-15). Two independent reasons:
            #
            #  1. SCOPE. It read ``new_state`` -- a local of ``propose``,
            #     never a name in ``run_proposal``'s scope, whose state
            #     parameter is plain ``state``. Every propose raised
            #     NameError into the guard below, which swallowed it in
            #     silence, so the valve never ran once in a 57-iteration
            #     production run while 640 of 1232 bands sat barren
            #     against a 5-iteration clock.
            #  2. STALENESS. Even spelled correctly it would read the
            #     WRONG occupancy: this propose's births and deaths live
            #     in ``band_sorter`` until ``_write_back_state`` repacks
            #     them into the branch, and that runs after
            #     ``run_proposal`` RETURNS. Occupancy read here is the
            #     PRE-propose value, so a band could be shut off on the
            #     very iteration it caught its first source -- and the
            #     enforcement is a full RJ freeze, so that source would
            #     then be trapped until revival. That is exactly the
            #     trapped-source hazard the ZERO-ONLY ruling exists to
            #     prevent.
            #
            # The tick now lives in ``propose``, immediately after
            # ``_write_back_state``. See _update_band_shutoff.
        except Exception:  # diagnostics must never kill a propose
            # ...but they must never be SILENT either. A bare ``pass``
            # here is what hid the band-shutoff NameError for a whole
            # run: the only evidence the valve could ever produce was a
            # log line it could not reach. Warn ONCE per move (exc_info
            # so the traceback names the offending line) and stay out of
            # the way after that.
            if not getattr(self, "_diag_tail_warned", False):
                self._diag_tail_warned = True
                logger.warning(
                    "%s: propose diagnostics tail raised; acceptance / "
                    "census reporting may be incomplete for this move "
                    "(reported once per move)", self.name, exc_info=True)
        # Per-propose F-stat peak census: how many birth draws each peak
        # received (settings lever: if peaks are drawn many times with no
        # acceptance, futility-based retirement / flip fraction can shrink
        # rj_step without losing coverage).
        try:
            census = self._stacked_for_census()
            if census is not None:
                c = census.pop_draw_counts()
                tot = int(c.sum())
                if tot:
                    logger.info(
                        "[FSTAT_PEAKS %s] %d draws over %d/%d peaks; "
                        "per-peak mean %.1f median %d max %d (peak #%d); "
                        "never-drawn %d",
                        self.name, tot, int((c > 0).sum()), len(c),
                        tot / max(len(c), 1), int(np.median(c)),
                        int(c.max()), int(c.argmax()), int((c == 0).sum()))
        except Exception:
            pass

        return ll_change_log, prop_counts, acc_counts

    def _stacked_for_census(self):
        """Find the StackedFStatProposal4D inside the rj birth container.

        Cached per install (``_install`` resets it); returns None when the
        births come from the prior (no census surface). Searches the
        ``rj_proposal_distribution`` (or its entry for this branch) up to depth
        5 through ``priors_in`` / ``priors`` / ``components`` / ``base`` /
        ``dist`` / ``distribution`` for an object with ``pop_draw_counts``.
        Feeds the ``[FSTAT_PEAKS]`` census at the end of :meth:`run_proposal`.

        Returns:
            object or None: The first object found with ``pop_draw_counts``.
        """
        obj = getattr(self, "_stacked_census_obj", "unset")
        if obj != "unset":
            return obj
        found = None
        seen = set()

        def walk(o, depth=0):
            """Depth-first search for the census surface (sets ``found``)."""
            nonlocal found
            if o is None or depth > 5 or id(o) in seen or found is not None:
                return
            seen.add(id(o))
            if hasattr(o, "pop_draw_counts"):
                found = o
                return
            for a in ("priors_in", "priors", "components", "base", "dist",
                      "distribution"):
                v = getattr(o, a, None)
                if isinstance(v, dict):
                    for vv in v.values():
                        walk(vv, depth + 1)
                elif isinstance(v, (list, tuple)):
                    for vv in v:
                        walk(vv[-1] if isinstance(vv, tuple) else vv,
                             depth + 1)
                elif v is not None:
                    walk(v, depth + 1)

        cont = self.rj_proposal_distribution
        if isinstance(cont, dict):
            cont = cont.get(self.branch_name)
        walk(cont)
        self._stacked_census_obj = found
        return found

    def _cell_ll_state_init(self, scheduler, band_temps=None):
        """Per-unit state for buffer before/after cell ll crediting.

        Cell-ll crediting (``GB_CELL_LL_CREDIT``, default on; unset in v9)
        credits each slot's realized slab lnL change into ``ll_change_log``
        when the slot switches out (:meth:`_cell_ll_finalize`).

        Args:
            scheduler (BandScheduler): Supplies ``xp``, ``n_slots`` and
                ``slot_specials`` (dtype of the label column).
            band_temps (xp.ndarray, optional): Per-band ladder, kept for the
                temperature-scaled tolerance at finalize.

        Returns:
            dict: Per-slot baselines (``ll0``, ``led0``, ``rep0``, ``rj0``, ``spec``,
            ``open``) plus report accumulators.
        """
        xp = scheduler.xp
        n = scheduler.n_slots
        spec = scheduler.slot_specials
        return {
            "ll0": xp.zeros(n),
            "led0": xp.zeros(n),
            "rep0": xp.zeros(n, dtype=int),
            # RJ-proposal baseline, for the COLD over-credit breakdown
            # below. Without it "did this cell receive birth proposals
            # during its stay" is unanswerable at finalize time.
            "rj0": xp.zeros(n, dtype=int),
            # sum(actual), sum(sampled), n -- COLD cells only, split by
            # whether the cell saw any RJ proposal during its stay.
            "cold": {"rj": [0.0, 0.0, 0], "norj": [0.0, 0.0, 0]},
            "spec": xp.zeros(n, dtype=spec.dtype),
            "open": xp.zeros(n, dtype=bool),
            "band_temps": band_temps,
            "n_done": 0,
            "sum_abs_mm": 0.0,
            "max_mm": 0.0,
            "max_excess": 0.0,
            "worst": None,
        }

    def _cell_ll_open(self, st, buffer_obj, slots, specials,
                      ll_change_log, prop_counts):
        """Snapshot slab ll + ledger/repeat baselines for freshly filled slots.

        Args:
            st (dict): The :meth:`_cell_ll_state_init` state (edited in place).
            buffer_obj (SubBandBuffer): Supplies the source-only ``band_likelihoods``.
            slots (xp.ndarray): Freshly filled slots; no-op when empty.
            specials (xp.ndarray): Their packed cell labels.
            ll_change_log (xp.ndarray): ``(ntemps, nwalkers, num_bands)`` ledger.
            prop_counts (xp.ndarray): ``(2, ntemps, nwalkers, num_bands)`` counts.
        """
        if len(slots) == 0:
            return
        lls = buffer_obj.band_likelihoods(source_only=True)
        t_i, w_i, b_i = unpack_special_index(specials, self.nwalkers)
        st["ll0"][slots] = lls[slots]
        st["led0"][slots] = ll_change_log[t_i, w_i, b_i]
        st["rep0"][slots] = prop_counts[1][t_i, w_i, b_i]
        st["rj0"][slots] = prop_counts[0][t_i, w_i, b_i]
        st["spec"][slots] = specials
        st["open"][slots] = True

    def _cell_ll_finalize(self, st, buffer_obj, slots, ll_change_log,
                          prop_counts):
        """Credit switched-out cells with the realized slab ll difference.

        The smallest running unit (2026-08-12 user design): a cell's stay in
        the buffer is fill -> ll -> rj -> in-model repeats -> ll. The
        before/after slab difference replaces the cell's ACCUMULATED sampled
        lls in ``ll_change_log``, so the ledger tracks the residual the
        buffer actually holds; the sampled-vs-realized difference is checked
        per in-model repeat right here (and only here).

        Knobs: ``GB_CELL_LL_REP_TOL`` (per-repeat tolerance, default 0.05) and
        ``GB_CELL_LL_TEMP_SCALED`` (default 1: allowance ``tol / beta``); both
        unset in v9.

        Args:
            st (dict): The :meth:`_cell_ll_state_init` state (edited in place).
            buffer_obj (SubBandBuffer): Supplies the source-only ``band_likelihoods``.
            slots (xp.ndarray): Slots switching out; no-op when empty.
            ll_change_log (xp.ndarray): ``(ntemps, nwalkers, num_bands)`` ledger,
                overwritten in place for the credited cells.
            prop_counts (xp.ndarray): ``(2, ntemps, nwalkers, num_bands)`` counts.
        """
        if len(slots) == 0:
            return
        xp = get_array_module(st["ll0"])
        lls = buffer_obj.band_likelihoods(source_only=True)
        spec = st["spec"][slots]
        t_i, w_i, b_i = unpack_special_index(spec, self.nwalkers)
        actual = lls[slots] - st["ll0"][slots]
        sampled = ll_change_log[t_i, w_i, b_i] - st["led0"][slots]
        nrep = prop_counts[1][t_i, w_i, b_i] - st["rep0"][slots]
        mm = actual - sampled
        ll_change_log[t_i, w_i, b_i] = st["led0"][slots] + actual
        rate = xp.abs(mm) / xp.maximum(nrep, 1)
        # Temperature-scaled allowance (the tiered-accuracy ruling): hot
        # rungs sample displacements where the sig-het error is ALLOWED to
        # grow -- the trust region is the hard gate out there -- so holding
        # every rung to the cold-chain floor buries real cold offenders in
        # hot-rung noise (a 124.5 at temp 23 is expected; the same number
        # at temp 0 is a bug). allowed ~ tol/beta; beta=1 keeps the floor.
        # GB_CELL_LL_TEMP_SCALED=0 restores the uniform floor.
        tol = float(os.environ.get("GB_CELL_LL_REP_TOL", "0.05"))
        bt = st.get("band_temps")
        if (bt is not None
                and os.environ.get("GB_CELL_LL_TEMP_SCALED", "1") == "1"):
            beta = xp.clip(
                xp.asarray(bt)[b_i, t_i].astype(float), 1e-8, 1.0)
            allowed = tol * xp.maximum(1.0, 1.0 / beta)
        else:
            allowed = xp.full(rate.shape, tol)
        excess = rate / allowed
        k = int(excess.argmax())
        e_k = float(excess[k])
        if e_k > st["max_excess"]:
            st["max_excess"] = e_k
            st["worst"] = (
                int(t_i[k]), int(w_i[k]), int(b_i[k]), int(nrep[k]),
                float(mm[k]), float(rate[k]), float(allowed[k]),
            )
        # ---- COLD OVER-CREDIT BREAKDOWN (6mo v9 job 662) -------------
        # The ledger claims ~1600 lnL more gain than the residual shows,
        # per propose, in rj_warm_search; the error is DIFFUSE (~0.067
        # lnL per credited cell, scaling with cells credited) and does
        # NOT correlate with accepted vertical swaps. The discriminating
        # question is whether it lives in cells that received BIRTH
        # PROPOSALS during their stay -- rj_warm_search >> rj_fstat >>
        # in_model matches that shape -- so split the cold cells on it
        # and report sum(actual) vs sum(sampled) for each side. Cheap:
        # two masked sums per finalize, cold rows only.
        try:
            _cold = _to_numpy(t_i) == 0
            if _cold.any():
                _nrj = _to_numpy(
                    prop_counts[0][t_i, w_i, b_i]) - _to_numpy(st["rj0"][slots])
                _ac, _sa = _to_numpy(actual), _to_numpy(sampled)
                for _key, _m in (("rj", _cold & (_nrj > 0)),
                                 ("norj", _cold & (_nrj <= 0))):
                    if _m.any():
                        _c = st["cold"][_key]
                        _c[0] += float(_ac[_m].sum())
                        _c[1] += float(_sa[_m].sum())
                        _c[2] += int(_m.sum())
        except Exception:          # diagnostic only, never fatal
            pass
        st["max_mm"] = max(st["max_mm"], float(xp.abs(mm).max()))
        st["sum_abs_mm"] += float(xp.abs(mm).sum())
        st["n_done"] += int(len(slots))
        st["open"][slots] = False

    def _cell_ll_report(self, st):
        """One line per unit: sampled-vs-realized stats over finished cells.

        Emits ``[GB_CELL_LL <move>]`` (plus the COLD saw-RJ / no-RJ breakdown and
        a warning when the worst per-repeat rate exceeds its allowance).

        Args:
            st (dict): The unit's :meth:`_cell_ll_state_init` state.
        """
        if st["n_done"] == 0 or st["worst"] is None:
            return
        t_i, w_i, b_i, nrep, mm, rate, allowed = st["worst"]
        logger.info(
            f"[GB_CELL_LL {self.name}] unit: {st['n_done']} cells credited"
            f" from the buffer before/after ll; |sampled-actual| mean"
            f" {st['sum_abs_mm'] / st['n_done']:.3e} max {st['max_mm']:.3e};"
            f" worst per-repeat {rate:.3e}/rep vs allowance {allowed:.3e}"
            f" (temp {t_i}, walker {w_i}, band {b_i}, {nrep} reps,"
            f" diff {mm:.3e})."
        )
        # The cold split. ``credited - realized`` POSITIVE means the
        # ledger claimed more gain than the residual delivered, which is
        # the job-662 signature; per-cell is the number to compare
        # across moves (rj_warm_search measured ~0.067 lnL/cell against
        # in_model's ~0.0001).
        _cold = st.get("cold")
        if _cold:
            _parts = []
            for _k, _lab in (("rj", "saw-RJ"), ("norj", "no-RJ")):
                _a, _s, _n = _cold[_k]
                if _n:
                    _parts.append(
                        f"{_lab} n={_n} realized {_a:+.1f} credited {_s:+.1f}"
                        f" over-credit {(_s - _a):+.1f} ({(_s - _a) / _n:+.4f}"
                        f"/cell)")
            if _parts:
                logger.info(
                    f"[GB_CELL_LL {self.name}] COLD breakdown -- "
                    + "; ".join(_parts))
        if rate > allowed:
            logger.warning(
                f"[GB_CELL_LL {self.name}] per-repeat sampled-vs-actual diff"
                f" {rate:.3e} exceeds its temperature-scaled allowance"
                f" {allowed:.3e} (temp {t_i}, walker {w_i}, band {b_i},"
                f" {nrep} repeats): the sampled lls and the realized buffer"
                " residual disagree beyond the expected floor for this rung."
            )

    def _run_band_unit(self, model, band_sorter, subset, band_temps,
                       ll_change_log, prop_counts, acc_counts):
        """Drive one parity unit's cells through the sub-band buffer.

        Builds the unit's :class:`BandScheduler` (shut pairs removed by
        :meth:`_staged_specials`; the at-cap birth reserve is left out of the
        finish budget under the live-cap pick), binds a shared buffer
        (:meth:`_cached_get_buffer`), opens the cell-ll brackets, applies the
        group / per-walker shut masks to the pick eligibility, and then runs
        one of three schedules:

        - DIRECT batch (RJ moves, ``GB_RJ_GROUPED_INMODEL=1`` and
          ``GB_RJ_DIRECT_BATCH=1``, the code default): rigid cell batches, RJ
          rounds until exhausted, then one in-model phase over the pooled
          survivors (with the convergence refill loop when armed).
        - GROUPED (RJ moves, ``GB_RJ_DIRECT_BATCH=0``, the v9 setting): RJ rounds
          accumulate survivors into a pending pool whose cells are frozen,
          flushed through :meth:`_run_in_model_repeats` per provenance class
          (:func:`_grouped_flush_classes`, level-1 convergence per class).
        - PER-ROUND (pure in-model moves, or ``GB_RJ_GROUPED_INMODEL`` set to 0): each
          pick round runs its RJ step (if any) then the in-model repeats.

        RJ steps go to ``_run_rj_step`` (or ``_run_replace_step`` for
        ``rj_replace``). Other knobs read here: ``GB_RJ_LIVE_CAP_PICK``,
        ``GB_FSTAT_NM_MULTIDEV`` (per-unit lane build, only with >1 GPU per
        rank), ``GB_UNIT_POOL_LOG_EVERY`` (default 25), ``GB_CELL_LL_CREDIT``,
        ``GB_MEMPOOL_FREE_EACH_ROUND``, ``GB_RJ_INMODEL_CHUNK``.

        Args:
            model (eryn.model.Model): Carries the parent ACA.
            band_sorter (BandSorter): The propose's main sorter.
            subset (BandSorter): This unit's subset of ``band_sorter``.
            band_temps (xp.ndarray): Per-band temperature ladder.
            ll_change_log (xp.ndarray): ``(ntemps, nwalkers, num_bands)``, updated
                in place.
            prop_counts (xp.ndarray): ``(2, ntemps, nwalkers, num_bands)``, updated
                in place.
            acc_counts (xp.ndarray): Same shape, updated in place.
        """
        tm = getattr(self, "_prop_timer", None)
        _sched_specials = subset.special_band_inds
        _cap_m = getattr(self, "_rj_at_cap_mask", None)
        if (
            _cap_m is not None
            and self.is_rj_prop
            and not self.rj_removal_only
            and not self.rj_replace
            and os.environ.get("GB_RJ_LIVE_CAP_PICK", "1") == "1"
        ):
            # Countable-row scheduler init (cap-transition invariant,
            # user design 2026-08-14): the finish budget counts alive rows
            # plus dead rows of cells BELOW cap at unit open. At-cap
            # cells' staged birth reserve is excluded here and
            # promoted/demoted by BandScheduler.add_counts at live cap
            # transitions (see _run_rj_step), so every cell finishes —
            # and retires — exactly when its live-pickable work is done.
            # Every staged cell keeps >= 1 countable row (at-cap cells
            # hold >= cap alive rows), so the cell set is unchanged.
            _countable = subset.inds | ~_cap_m[subset.inds_main_band_sorter]
            _sched_specials = subset.special_band_inds[_countable]
        _sched_specials = self._staged_specials(
            _sched_specials, band_sorter.nwalkers)
        if int(_sched_specials.shape[0]) == 0:
            return                          # every pair of the unit is shut
        self._warn_if_columns_are_split()
        scheduler = BandScheduler(
            _sched_specials, self.num_band_preload_total, xp=self.xp,
            cell_order=getattr(self, "temper_cell_order", "count"),
            nwalkers=self.nwalkers,
        )
        with _tspan(tm, "buffer_build"):
            buffer_obj = self._cached_get_buffer(
                subset, model.analysis_container_arr,
                scheduler.slot_specials.copy(), **self._bare_slab_kwargs(),
            )
        if tm is not None:
            tm.count("cells", int(scheduler.n_cells))
        # F-stat distance-center HOIST (2026-08-14; job-187 sync autopsy:
        # the per-round center chain cost 735 s/propose = half the rj
        # black box). Computed once per unit over the unit's COUNTABLE
        # rows (2026-08-15: alive + below-cap dead; the at-cap birth
        # reserve is left to the lookup's inline fallback — see
        # _precompute_fstat_centers) and looked up per round;
        # GB_RJ_FSTAT_CTR_HOIST=0 restores the per-round computation.
        # Reset unconditionally so a unit that skips the precompute can
        # never see a previous unit's cache.
        #
        # SUPERSEDED BY DEFAULT (GB_FSTAT_CTR_MODE=epoch, user ruling
        # 2026-08-15): with a live epoch center table the unit precompute is
        # skipped entirely -- rows look the centers up by f0 from the table
        # built once at fit time (_fstat_ctr_table_lookup). This branch is
        # the "unit" escape hatch (and the automatic fallback for a move
        # with no table).
        self._fstat_ctr = None
        # Per-unit F-stat NM lane adapter (2026-08-27 GPU-imbalance fix):
        # arm the all-device fan-out for this unit's reference walker.
        # Reset unconditionally (same discipline as _fstat_ctr); rebuilt
        # per unit because the parent residual changes at unit boundaries
        # and the adapter snapshots the reference walker's rows.
        # GB_FSTAT_NM_MULTIDEV=0 keeps the pinned single-device route;
        # =check adds the pinned shadow compare (on-cluster parity gate).
        self._fstat_nm_lanes = None
        _nm_mode = os.environ.get("GB_FSTAT_NM_MULTIDEV", "1").strip().lower()
        _wref = getattr(self, "_fstat_walker_ref", None)
        if (
            _nm_mode != "0"
            and _wref is not None
            and self.backend.uses_cupy
            and getattr(model.analysis_container_arr, "gpus", None)
            and len(model.analysis_container_arr.gpus) > 1
        ):
            try:
                _comp, _mname = self._fstat_comp_method()
                # fstat_nm_lane_build: the per-unit adapter copies the
                # reference walker's residual + inverse-PSD rows onto EVERY
                # run device (host-routed, forced D2H then H2D). It runs
                # once per parity unit, immediately BEFORE the
                # rj_fstat_centers span, and had no span of its own inside
                # run_proposal. Cheap to name, and it is the setup half of
                # the multi-device scorer whose per-call half
                # (fstat_nm_lanes) is the thing being decomposed.
                with _tspan(tm, "fstat_nm_lane_build"):
                    _call = _RoutedBandEngine.make_fstat_nm_lanes(
                        _comp, _mname, model.analysis_container_arr,
                        int(_wref), check=(_nm_mode == "check"),
                        timer=tm, convert_to_ra_dec=False)
                if _call is not None:
                    self._fstat_nm_lanes = (int(_wref), _call)
            except Exception:
                logger.exception(
                    "[fstat-NM] lane adapter build failed; keeping the "
                    "pinned single-device route for this unit.")
        if self._fstat_ctr_hoist_wanted():
            # Runs when no epoch table is live (historical unit mode) AND
            # when per-row mode will bypass a live table (2026-08-27:
            # without this the per-row path recomputed identical centers
            # every pick round -- 726 s/row measured on job 349).
            with _tspan(tm, "rj_fstat_centers"):
                self._fstat_ctr = self._precompute_fstat_centers(
                    model, band_sorter, subset
                )
        # Intra-propose memory telemetry: a grouped-RJ propose can run for
        # hours across many units with no lifecycle line until exit, which
        # left the 2026-08-13 OOM (pool 11->40 GB inside one propose)
        # unattributable. Device-wide numbers too: the pool only sees the
        # CURRENT device's cupy arrays -- the 96 GB H100 that OOM'd held
        # ~50 GB the pool stats never showed (other device's pool, raw
        # C++/CUDA allocations). GB_UNIT_POOL_LOG_EVERY=0 disables.
        if self.backend.uses_cupy:
            n_units = self._unit_open_count = getattr(
                self, "_unit_open_count", 0) + 1
            _every = int(os.environ.get("GB_UNIT_POOL_LOG_EVERY", "25"))
            if _every > 0 and n_units % _every == 0:
                logger.info(
                    "%s: unit %d open (%d cells): GPU pool used "
                    "%.2f / total %.2f GB; %s", self.name, n_units,
                    int(scheduler.n_cells),
                    self.mempool.used_bytes() / 1e9,
                    self.mempool.total_bytes() / 1e9,
                    self._device_mem_summary())
        self._debug_log_band_null(buffer_obj)

        # Buffer before/after cell ll crediting (2026-08-12 user design):
        # a cell's stay in a buffer slot is the smallest running unit --
        # fill -> ll -> rj -> in-model repeats -> ll -> diff at switch-out.
        # The diff replaces the cell's accumulated sampled lls in
        # ll_change_log (see _cell_ll_finalize). GB_CELL_LL_CREDIT=0
        # restores the pure sampled-ll ledger.
        cell_ll_state = None
        if os.environ.get("GB_CELL_LL_CREDIT", "1") == "1":
            cell_ll_state = self._cell_ll_state_init(
                scheduler, band_temps=band_temps)
            _slots0 = scheduler.xp.arange(scheduler.n_slots)[
                scheduler.slot_active
            ]
            with _tspan(tm, "cell_ll"):
                self._cell_ll_open(
                    cell_ll_state, buffer_obj, _slots0,
                    scheduler.slot_specials[_slots0],
                    ll_change_log, prop_counts,
                )

        # Pick eligibility lives on the MAIN sorter: only sources inside this
        # unit's subset are candidates (for in-model moves the subset already
        # applied ``inds``; for RJ it includes the freshly-drawn dead ones).
        eligible = self.xp.zeros(band_sorter.num_sources, dtype=bool)
        eligible[subset.inds_main_band_sorter] = True
        if getattr(self, "_reseed_firing", False):
            # reseed+replace combined proposal (v9): the hottest rung is owned
            # by the grandfathered reseed, so the replace sweep must not pick
            # (and thus overwrite) its sources. Drop the top temperature from
            # eligibility -- replace runs on temps < hottest only.
            eligible = eligible & (band_sorter.temp_inds != (self.ntemps - 1))
        # IN-MODEL GROUP SHUTOFF (user design 2026-09-24): a (walker, band)
        # sub-band whose cold-chain logL converged earlier in THIS proposal
        # group stops being sampled for the rest of it. Scoped to one
        # proposal and cleared at group entry -- distinct from the per-band
        # ``band_rj_shutoff`` and from the peer session's stage-scoped
        # per-walker valve. All three compose by OR, and this is the single
        # point where this one is applied.
        _grp = getattr(self, "_group_shutoff_wb", None)
        if _grp is not None:
            eligible = eligible & ~_grp[
                band_sorter.walker_inds, band_sorter.band_inds]
        # LEVEL-3 SHUT PAIRS RUN NOTHING (user ruling 2026-09-28,
        # superseding "skip the survivor windows if cheap"). A
        # (walker, band) whose cold-chain lnL has been converged for
        # ``conv_iter`` iterations runs NOTHING until the recipe step
        # releases it: no births, no deaths, no in-model repeats at any
        # rung, and no vertical swaps.
        #
        # ⚠ THIS IS THE CASCADE POINT, which is why it goes here and not
        # in each consumer. Everything per-(walker, band) downstream --
        # the level-1 newborn/survivor windows and their convergence
        # bookkeeping, the level-2 group-rule passes, the cell-ll
        # brackets, the sig-het reference builds and refits, the
        # information-matrix / Cholesky / eigen tables, the cold-band
        # lnL observe -- operates on PICKED ROWS. A pair that is never
        # picked spends no GPU time in any of them.
        #
        # ⚠ NOT GATED ON ``is_rj_prop``. The RJ subset applies this same
        # valve separately (see the _shut_w block in the subset build),
        # and the pure in-model moves log "valve requested but NOT live
        # (is_rj_prop=False)" -- that is about the RJ STEP, not about
        # the pick mask. Those two moves are ~47% of the iteration, so
        # gating the mask on is_rj_prop would leave most of the saving
        # on the table.
        #
        # Measured on job 662: 1680 of 1904 occupied pairs (88%) shut.
        _shut3 = getattr(self, "_rj_band_shutoff_w", None)
        if (_shut3 is not None and getattr(self, "search_mode", False)
                and bool(np.asarray(_to_numpy(_shut3)).any())):
            _xp3 = get_array_module(band_sorter.band_inds)
            eligible = eligible & ~_xp3.asarray(_shut3)[
                band_sorter.walker_inds, band_sorter.band_inds]
        # Unit-scoped eligibility, consumed by _run_rj_step's cap-transition
        # budget adjustment (counting a freed/re-capped cell's UNPICKED
        # staged birth rows requires knowing which main-sorter rows belong
        # to this unit).
        self._unit_eligible = eligible
        # the (walker, band) pairs of this unit, for the free places in a swap
        self._unit_pairs = self.xp.zeros((int(band_sorter.nwalkers), int(self.num_bands)), dtype=bool)
        self._unit_pairs[band_sorter.walker_inds[eligible], band_sorter.band_inds[eligible]] = True
        # Replace-move cap census (see _replace_cap_state): built lazily at
        # the unit's first replace round from the sorter's unit-open freqs
        # (exact there), then maintained on accepted swaps via the
        # covering-set transition scatter -- reset here so no census ever
        # outlives its unit.
        self._replace_cap_census = None

        def _advance_and_refill(frozen_specials=None):
            """Retire finished cells and refill their slots (with the cell-ll
            credit bracketing the switch-out). Returns the number of slots
            refilled. Cells named in ``frozen_specials`` (grouped RJ pool)
            are never retired: a pending source pins its cell's buffer slot
            until the in-model flush runs."""
            inds_fill, new_specials = scheduler.advance(
                frozen_specials=frozen_specials
            )
            if len(inds_fill):
                # Switch-out: credit the outgoing cells from their slab
                # before/after ll BEFORE the refill overwrites the slots.
                if cell_ll_state is not None:
                    with _tspan(tm, "cell_ll"):
                        self._cell_ll_finalize(
                            cell_ll_state, buffer_obj, inds_fill,
                            ll_change_log, prop_counts,
                        )
                with _tspan(tm, "buffer_build"):
                    subset.get_buffer(
                        model.analysis_container_arr, new_specials,
                        inds_fill=inds_fill, buffer_obj=buffer_obj,
                        timer=tm, **self._bare_slab_kwargs(),
                    )
                self._debug_log_band_null(buffer_obj)
                if cell_ll_state is not None:
                    with _tspan(tm, "cell_ll"):
                        self._cell_ll_open(
                            cell_ll_state, buffer_obj, inds_fill,
                            new_specials, ll_change_log, prop_counts,
                        )
            return int(len(inds_fill))

        def _free_mempool_each_round():
            """Free the cupy pool after a pick round (``GB_MEMPOOL_FREE_EACH_ROUND=1`` only)."""
            # GPU efficiency (parallel-resources plan P1): freeing the WHOLE
            # CuPy pool every pick round forces cudaFree/cudaMalloc churn
            # for every allocation in the next round, so it is now OPT-IN —
            # set GB_MEMPOOL_FREE_EACH_ROUND=1 only when a run is genuinely
            # memory-bound (the per-unit/per-proposal frees remain). The
            # mempool_free stage time quantifies the cost either way.
            if os.environ.get("GB_MEMPOOL_FREE_EACH_ROUND", "0") == "1":
                with _tspan(tm, "mempool_free"):
                    self.mempool.free_all_blocks()

        # GROUPED RJ -> in-model scheduling (2026-08-13 user design,
        # GB_RJ_GROUPED_INMODEL=0 restores the per-round interleave): RJ
        # rounds (one proposal per cell per round, exactly as before) run
        # back-to-back, ACCUMULATING every source that ends the round alive
        # (accepted birth, or survived/skipped death) into a pending pool —
        # its cell is then FROZEN so the pool never holds two same-cell
        # sources. When no unfrozen cell has candidates left, the scheduler
        # first STAGES NEW CELLS into every non-frozen finished slot and the
        # RJ sweep continues (full-width flush rule, 2026-08-14): the pool
        # keeps growing across staging cohorts until nothing more can load,
        # and only then does ONE in-model block — as close to buffer-width
        # as the unit's survivor count allows — evolve the whole pool
        # together; the pool clears, and the
        # sweep continues over the remaining sources. Same proposals, same
        # statistics — the in-model repeat loop just always runs at full
        # batch width instead of on each round's (often tiny) survivor set.
        # At-cap cells: dead slots were excluded from ``eligible`` up front
        # (no birth RJ at all); alive slots still get death proposals but
        # NEVER pool/freeze (user rule 2026-08-13) — only below-cap cells
        # add sources via RJ and then freeze them for the polish flush.
        grouped = (
            self.is_rj_prop
            and os.environ.get("GB_RJ_GROUPED_INMODEL", "1") == "1"
        )
        # The per-round interleave below has NO survivor pool and no
        # provenance split, so _converge_state_for is never consulted on
        # it: every row -- birth, accepted replace, survivor alike -- takes
        # the flat survivor budget. That is the intended legacy behaviour
        # (this path exists as the pre-pooling baseline), but combined with
        # an armed convergence knob it is the silent-no-op shape that has
        # bitten this run four times, so say so once.
        if (
            self.is_rj_prop
            and not grouped
            and getattr(self, "inmodel_converge", "off") != "off"
            and _converge_stage_allows(self)
            and not getattr(self, "_converge_ungrouped_warned", False)
        ):
            self._converge_ungrouped_warned = True
            logger.warning(
                "[GB_IMCONV %s] %s_INMODEL_CONVERGE is armed but "
                "GB_RJ_GROUPED_INMODEL=0 -- the per-round interleave has no "
                "survivor pool and no provenance split, so it runs a FIXED "
                "%d repeats for EVERY row: births, accepted replaces and "
                "survivors alike. Nothing runs to convergence on this path. "
                "Set GB_RJ_GROUPED_INMODEL=1 (the default) to get it.",
                self.name, str(self.branch_name).upper(),
                int(self.inmodel_repeats_survivor),
            )

        round_i = 0
        # DIRECT-BATCH RJ -> in-model (user design 2026-08-14,
        # GB_RJ_DIRECT_BATCH=0 restores the staged-scheduler path): the
        # dynamic scheduler (per-cell retirement, continuous refill, pool
        # freezing, finish budgets) is replaced by RIGID BATCHES — bind
        # the buffer to the next batch of cells, run RJ pick rounds until
        # they exhaust, pool the survivors, move on; when every batch has
        # finished its RJ, ONE in-model phase polishes all the unit's
        # survivors in capacity-width chunks. The fixed, repeating
        # fill -> rounds -> accept shape per batch is what CUDA graph
        # capture needs. Batch termination is simply "_pick_sources
        # returned None": live-cap-filtered rows never pick, a freed
        # cell's rows become pickable in later rounds of the SAME batch
        # (re-entry), and there is no budget bookkeeping to go stale —
        # TODO (user, 2026-08-14): SCRUTINIZE the never-freed tail — if a
        # cell stays at cap for the whole batch, its unvisited (invisible,
        # live-cap-filtered) birth rows are simply never picked and the
        # batch ends without them. That is the intended semantics (same
        # net effect as the old unit-open exclusion, minus the one-unit
        # wait for freed cells), but verify in production that (a) the
        # batch-end round census confirms those rows never leak into
        # picks, (b) cells freed in a LATER batch of the same unit do NOT
        # regain their rows (they were bound in the earlier batch — a
        # cross-batch re-entry gap the scheduler path did not have
        # either), and (c) the [GB_ACCEPT rj-split] "capped" class stays
        # ~0 so no at-cap birth reaches the kernel through this path.
        # no freeze, no advance, no deadlock surface. Survivor slot
        # indices are recomputed at in-model bind time (RJ-time slots are
        # stale after rebinds); ONE pooled survivor per cell (host-side
        # dedup) replaces the freeze as the serial-within-band guarantee.
        direct = grouped and os.environ.get("GB_RJ_DIRECT_BATCH", "1") == "1"
        if direct:
            xp = self.xp

            class _BatchView:
                """Scheduler stand-in: the batch IS the active set.

                No retirement / refill / freezing / finish budgets —
                ``add_counts`` (the live-cap transition budget) is a no-op
                because nothing retires by budget here; cap re-entry works
                through the live pick filter alone.

                The in-model blocks get one too. The buffer is bound to the
                block's own cells then, and the unit's scheduler, which still
                names the cells of the first batch, would send the vertical
                swaps to the slots of other cells.
                """

                def __init__(self, specials):
                    self.active_slot_specials = self.slot_specials = specials
                    self.slot_active = xp.ones(specials.shape, dtype=bool)

                def knows(self, specials):
                    """No cell waits for its turn: births and deaths are done."""
                    return xp.zeros(specials.shape, dtype=bool)

                def add_counts(self, specials, deltas):
                    """No-op (no finish budgets on the direct path)."""
                    return

            pending = []
            _pooled_host = set()
            # FROZEN CELLS, as a device array for the pick gate.
            #
            # ⚠ WHY THIS EXISTS. ``_pooled_host`` alone dedups the POOL, and
            # it does so AFTER ``_run_rj_step`` has already proposed and
            # accepted. That is not the serial-within-band rule: nothing
            # stopped ``_pick_sources`` from picking a DIFFERENT dead slot
            # in a cell that had just birthed (``has_run_rj`` retires each
            # SOURCE, not each cell), so a second birth in the same cell was
            # proposed, accepted, written into the state -- and then dropped
            # by the pool dedup, so it was never polished. It sat at its
            # birth coordinates for the rest of the run.
            #
            # Measured on the job-621 checkpoint: 33 of 96 (rung, walker)
            # cells carried >1 leaf on the SINGLE injected source at
            # 19.66822 mHz, summing to 1.5-3.4x its true amplitude, with the
            # extra leaves at 0.76-0.99x each -- the unpolished signature.
            #
            # The staged-scheduler path (``blocked_specials=pending_specials``
            # at the other call site) always had this. The DIRECT-BATCH path
            # -- GB_RJ_DIRECT_BATCH=1, the code default (then the production
            # setting; the v9 launchers export 0) -- did not, so
            # the freeze was silently absent wherever it actually mattered.
            _pooled_dev = None
            all_cells = scheduler.cell_specials
            n_slots = int(scheduler.n_slots)
            n_cells_total = int(scheduler.n_cells)
            n_batches = max(1, -(-n_cells_total // max(n_slots, 1)))

            def _rebind(specials_new):
                """Finalize the outgoing binding's cell-ll credit, rebind
                THE buffer to the new cell set, open credit brackets."""
                nonlocal buffer_obj
                if cell_ll_state is not None:
                    _open_now = scheduler.xp.arange(scheduler.n_slots)[
                        cell_ll_state["open"]
                    ]
                    with _tspan(tm, "cell_ll"):
                        self._cell_ll_finalize(
                            cell_ll_state, buffer_obj, _open_now,
                            ll_change_log, prop_counts,
                        )
                with _tspan(tm, "buffer_build"):
                    buffer_obj = self._cached_get_buffer(
                        subset, model.analysis_container_arr,
                        specials_new.copy(), **self._bare_slab_kwargs(),
                    )
                if cell_ll_state is not None:
                    with _tspan(tm, "cell_ll"):
                        self._cell_ll_open(
                            cell_ll_state, buffer_obj,
                            xp.arange(int(len(specials_new))),
                            specials_new, ll_change_log, prop_counts,
                        )
                return buffer_obj

            for _b in range(n_batches):
                batch_specials = all_cells[_b * n_slots:(_b + 1) * n_slots]
                if _b > 0:
                    buffer_obj = _rebind(batch_specials)
                bview = _BatchView(batch_specials)
                while True:
                    with _tspan(tm, "pick"):
                        picked = self._pick_sources(
                            band_sorter, buffer_obj, bview, eligible,
                            blocked_specials=_pooled_dev,
                        )
                    if picked is None:
                        break
                    if tm is not None:
                        tm.count(
                            "picked_sources", int(len(picked["specials"])))
                    # Pick-time provenance for the per-class in-model
                    # budgets (user ruling 2026-08-15): a row DEAD here
                    # that is alive after the RJ step is an accepted birth
                    # ("newborn"); a row ALIVE here is a mature survivor.
                    # Captured on the CALLER's pre-flip-gate dict (the RJ
                    # step's own flip-fraction subset never re-aligns with
                    # it). Device-resident -- no host sync.
                    alive_at_pick = band_sorter.inds[picked["ids"]].copy()
                    rj_seq = self._debug_rj_select(buffer_obj, picked)
                    with _tspan(tm, "rj_step"):
                        if self.rj_replace:
                            self._run_replace_step(
                                model, band_sorter, buffer_obj, band_temps,
                                picked, ll_change_log, prop_counts,
                                acc_counts, round_i, bview,
                            )
                        else:
                            self._run_rj_step(
                                model, band_sorter, buffer_obj, band_temps,
                                picked, ll_change_log, prop_counts,
                                acc_counts, round_i, bview,
                            )
                    self._debug_plot_rj_pair(buffer_obj, rj_seq)
                    # Survivor pooling (then host-side one-per-cell dedup):
                    # ALIVE sources pool regardless of cap state —
                    # :meth:`_survivor_pool_mask` (user ruling 2026-08-26,
                    # reversing 2026-08-13's at-cap exclusion).
                    alive_now = self._survivor_pool_mask(
                        band_sorter.inds[picked["ids"]], picked
                    )
                    if bool(alive_now.any()):
                        held = {k: v[alive_now] for k, v in picked.items()}
                        # Provenance rides with the pooled rows: True =
                        # accepted birth (dead at pick), False = mature.
                        # Removal-only / replace steps never revive a dead
                        # row, so their pools are 100% mature here by
                        # construction.
                        # Swapped rows count as NEWBORN: same reasoning as
                        # the flag itself -- a replace installs new
                        # parameters, so the row needs a converged climb,
                        # not the mature budget. A REJECTED replace leaves
                        # the source where it was, so it stays mature.
                        _nb = ~alive_at_pick
                        _ra = getattr(self, "_last_replace_accept", None)
                        if _ra is not None:
                            _nb = _nb | _ra
                        held["newborn"] = _nb[alive_now]
                        _sp_h = np.asarray(_to_numpy(held["specials"]))
                        _keep = np.fromiter(
                            (s not in _pooled_host for s in _sp_h.tolist()),
                            dtype=bool, count=len(_sp_h),
                        )
                        if _keep.any():
                            _pooled_host.update(_sp_h[_keep].tolist())
                            # Refresh the pick gate. Rebuilt only when the
                            # set actually grows, so a round that pools
                            # nothing costs no transfer; the array is small
                            # (one entry per frozen cell) next to the
                            # per-round buffer work.
                            _pooled_dev = xp.asarray(
                                sorted(_pooled_host),
                                dtype=band_sorter.special_band_inds.dtype)
                            _km = xp.asarray(_keep)
                            pending.append(
                                {k: v[_km] for k, v in held.items()})
                    round_i += 1
                    _free_mempool_each_round()

            # IN-MODEL PHASE: every batch's RJ is done — polish ALL the
            # unit's survivors in capacity-width chunks (the full-width
            # rule holds by construction: only the final chunk can be
            # narrower, because fewer survivors remain).
            n_chunks = 0
            n_surv = 0
            _cls_census = {"newborn": 0, "mature": 0}
            _cls_reps = {
                "newborn": self.inmodel_repeats_newborn,
                "mature": self.inmodel_repeats_survivor,
            }
            if pending:
                merged = (
                    pending[0] if len(pending) == 1 else {
                        k: xp.concatenate([p[k] for p in pending])
                        for k in pending[0]
                    }
                )
                n_surv = int(len(merged["specials"]))
                # In-model chunk width cap (2026-08-14, job-194 forensics):
                # a progressive leaf-cap rise (1 -> 2) unlocked the removal
                # move's first big survivor pool and the single 7,532-source
                # in-model block that followed built a sig-het in-model
                # reference large enough to push a 96 GB device to ~84%
                # (the sig-het stash is single-device) -- the restart-era
                # OOM signature. Healthy history is blocks <= ~2,300
                # sources; cap the chunk width independently of the buffer
                # capacity so reference size stays bounded as caps rise.
                _im_w = min(
                    n_slots,
                    max(1, int(os.environ.get("GB_RJ_INMODEL_CHUNK", "4096"))),
                )
                # VERTICAL-LADDER STAGING (user requirement 2026-09-10):
                # with the in-model vertical rung swaps on, one (walker,
                # band) column -- every rung that survived RJ -- is
                # polished in ONE chunk: pool ordered (band, walker, temp),
                # the newborn/mature class lifted to whole columns, the
                # chunk width a multiple of ntemps, and chunk cuts only on
                # column boundaries. Before this the pool sat in pick order
                # and was sliced blind, so a column's rungs landed in
                # different chunks and the sweep found partners only by
                # coincidence (job 465: none at T0-T1).
                # The convergence mode needs the SAME column-atomic staging
                # for its own reason -- it retires and refills whole
                # (walker, band) columns, and a column split across chunks
                # could not be retired as a unit -- so it forces the
                # ordering even where ``temper_vertical`` is off.
                _cv_any = (
                    getattr(self, "inmodel_converge", "off") != "off"
                    and _converge_stage_allows(self)
                )
                _vert_stage = (
                    (bool(getattr(self, "temper_vertical", False)) or _cv_any)
                    and self.ntemps > 1
                )
                if _vert_stage:
                    merged = _order_pool_by_column(merged, xp, self.num_bands)
                    merged = _column_atomic_newborn(merged, xp, self.num_bands)
                    _im_w = max(
                        min(int(self.ntemps), n_slots),
                        (_im_w // int(self.ntemps)) * int(self.ntemps),
                    )

                def _chunk_iter(_cls):
                    """Width-capped chunks of one class (column-atomic when vertical)."""
                    if _vert_stage:
                        return _column_chunks(_cls, _im_w, self.num_bands)
                    return (
                        {k: v[_st:_st + _im_w] for k, v in _cls.items()}
                        for _st in range(0, int(len(_cls["specials"])), _im_w)
                    )
                # PER-CLASS chunk sequences (user ruling 2026-08-15):
                # newborns and mature survivors run separate fixed repeat
                # budgets (search 200 / 25, PE 100 / 100 stock), so the
                # pool splits by pick-time provenance first and each class
                # then chunks under the same width cap. The full-width rule
                # relaxes to per-class: only each class's FINAL chunk can
                # be narrower than the cap. Cell disjointness holds across
                # classes (the host-side dedup above is class-blind).
                for _cls_name, _cls in _split_by_newborn(merged, xp):
                    _cls_census[_cls_name] = int(len(_cls["specials"]))
                    # CONVERGENCE-DRIVEN budget for this class, or None to
                    # keep the fixed one. When it is None the loop below is
                    # the historical fixed-budget loop, unchanged.
                    _cv = self._converge_state_for(_cls_name)
                    _cv_reps = (
                        _cls_reps[_cls_name] if _cv is None
                        else max(_cv.max_repeats, _cls_reps[_cls_name])
                    )

                    def _polish(chunk, _cv=_cv, _cv_reps=_cv_reps,
                                _cls_name=_cls_name):
                        """One in-model block over ``chunk``."""
                        nonlocal buffer_obj
                        buffer_obj = _rebind(chunk["specials"])
                        # RJ-time slot indices are stale after the rebind.
                        chunk["slot_index"] = buffer_obj.get_index(
                            chunk["specials"]).astype(xp.int32)
                        with _tspan(tm, "inmodel_repeats"):
                            self._run_in_model_repeats(
                                model, band_sorter, buffer_obj, band_temps,
                                chunk, ll_change_log, prop_counts,
                                acc_counts,
                                num_repeats=(
                                    _cv_reps if _cv is not None and
                                    not _cv.observe
                                    else _cls_reps[_cls_name]
                                ),
                                cell_ll_state=cell_ll_state,
                                scheduler=_BatchView(chunk["specials"]),
                                converge=_cv,
                            )

                    if _cv is not None and _cv.refill and not _cv.observe:
                        n_chunks += self._converge_refill_loop(
                            _cls, _cv, _polish, _im_w, band_sorter, xp)
                    else:
                        for chunk in _chunk_iter(_cls):
                            _polish(chunk)
                            n_chunks += 1
                    if _cv is not None:
                        _cv.report(
                            self.name, _cls_name,
                            {int(i): int(w) * int(self.num_bands) + int(b)
                             for i, w, b in zip(
                                 _to_numpy(_cls["ids"]).tolist(),
                                 _to_numpy(_cls["walker_inds"]).tolist(),
                                 _to_numpy(_cls["band_inds"]).tolist())},
                            [int(i) for i in _to_numpy(_cls["ids"]).tolist()],
                            _cls_reps[_cls_name], observe=_cv.observe,
                        )
            logger.info(
                f"{self.name}: direct batches — {n_batches} rj batch(es), "
                f"{n_surv} survivors polished in {n_chunks} in-model "
                f"chunk(s) ({n_slots} buffer slots; "
                f"newborn {_cls_census['newborn']}@{_cls_reps['newborn']} "
                f"/ mature {_cls_census['mature']}@{_cls_reps['mature']})."
            )
            if tm is not None:
                tm.count("inmodel_flushes", n_chunks)
        elif grouped:
            pending = []
            pending_specials = self.xp.zeros(
                0, dtype=band_sorter.special_band_inds.dtype
            )
            n_flushes = 0
            flush_sum = 0
            while scheduler.any_active():
                with _tspan(tm, "pick"):
                    picked = self._pick_sources(
                        band_sorter, buffer_obj, scheduler, eligible,
                        blocked_specials=pending_specials,
                    )
                if picked is not None:
                    if tm is not None:
                        tm.count("picked_sources", int(len(picked["specials"])))
                    # PICK-TIME PROVENANCE, as on the direct-batch path: a
                    # row DEAD here that is alive after the RJ step is an
                    # accepted birth. Without it the flush below cannot
                    # split newborn from mature and every pooled row would
                    # take the mature budget -- which is how this path came
                    # to run a flat 50 repeats for everything.
                    alive_at_pick = band_sorter.inds[picked["ids"]].copy()
                    rj_seq = self._debug_rj_select(buffer_obj, picked)
                    with _tspan(tm, "rj_step"):
                        if self.rj_replace:
                            self._run_replace_step(
                                model, band_sorter, buffer_obj, band_temps,
                                picked, ll_change_log, prop_counts,
                                acc_counts, round_i, scheduler,
                            )
                        else:
                            self._run_rj_step(
                                model, band_sorter, buffer_obj, band_temps,
                                picked, ll_change_log, prop_counts,
                                acc_counts, round_i, scheduler,
                            )
                    self._debug_plot_rj_pair(buffer_obj, rj_seq)
                    scheduler.record_picks(picked["specials"])
                    # Post-RJ alive sources join the pool; their cells
                    # freeze until the flush. AT-CAP cells never pool (user
                    # rule 2026-08-13): only below-cap cells add sources via
                    # RJ and then freeze them for the in-model flush — an
                    # at-cap cell keeps proposing deaths round after round
                    # but its survivors skip the polish block. Newborns
                    # always pool: a birth requires a below-cap cell at unit
                    # open (dead slots of at-cap cells never enter the pick
                    # pool), and the mask is that same unit-open snapshot.
                    alive_now = band_sorter.inds[picked["ids"]]
                    # Pool gate on the PRE-accept mask (user ruling
                    # 2026-08-14): "at-cap cells never pool" is judged at
                    # the cell state WHEN THE ROW WAS PROPOSED — a newborn
                    # (its cell was below cap at proposal) pools for its
                    # in-model repeats even though the accept just put the
                    # cell at cap; a death-rejected survivor of an at-cap
                    # cell does not. Post-accept evaluation would block
                    # every newborn in cap-1 bands and gut the grouped
                    # in-model. Live state comes from the round's
                    # _pick_sources stash; fallback = unit-open snapshot.
                    alive_now = self._survivor_pool_mask(alive_now, picked)
                    if bool(alive_now.any()):
                        held = {k: v[alive_now] for k, v in picked.items()}
                        # Swapped rows count as NEWBORN: same reasoning as
                        # the flag itself -- a replace installs new
                        # parameters, so the row needs a converged climb,
                        # not the mature budget. A REJECTED replace leaves
                        # the source where it was, so it stays mature.
                        _nb = ~alive_at_pick
                        _ra = getattr(self, "_last_replace_accept", None)
                        if _ra is not None:
                            _nb = _nb | _ra
                        held["newborn"] = _nb[alive_now]
                        pending.append(held)
                        pending_specials = self.xp.concatenate(
                            [pending_specials, held["specials"]]
                        )
                    round_i += 1
                    _free_mempool_each_round()
                    continue

                # No pickable cell outside the frozen set. FULL-WIDTH FLUSH
                # RULE (user design 2026-08-14): the in-model block must not
                # run below the buffer width unless fewer sources remain, so
                # FIRST try to stage more cells — frozen cells' slots stay
                # pinned (advance skips them), every other finished slot
                # refills, and the RJ sweep continues pooling into the new
                # cohort. Only when nothing more can stage does the pool
                # flush through ONE in-model block; a narrower-than-buffer
                # flush therefore only happens when the unit genuinely has
                # fewer poolable survivors than slots.
                n_refilled = _advance_and_refill(
                    frozen_specials=(
                        pending_specials if len(pending_specials) else None
                    )
                )
                if n_refilled:
                    _free_mempool_each_round()
                    continue
                n_flushed = 0
                if pending:
                    merged = (
                        pending[0]
                        if len(pending) == 1
                        else {
                            k: self.xp.concatenate([p[k] for p in pending])
                            for k in pending[0]
                        }
                    )
                    n_flushed = int(len(merged["specials"]))
                    if int(self.xp.unique(merged["specials"]).size) != n_flushed:
                        # Serial-within-band invariant: the freeze logic
                        # guarantees one pooled source per cell.
                        raise RuntimeError(
                            f"{self.name}: grouped RJ pool holds duplicate "
                            "(temp, walker, band) cells — same-band sources "
                            "must never share an in-model block."
                        )
                    # FLUSH = RJ ROUND -> IN-MODEL TO CONVERGENCE.
                    #
                    # This used to be ONE flat ``inmodel_repeats_survivor``
                    # block for the whole pool -- "per-class partitioning
                    # lives on the direct-batch path only" -- so newborns
                    # got the mature budget and the convergence rule never
                    # ran here at all. That made this path the one with the
                    # right SCHEDULE and the wrong POLISH, while
                    # direct-batch had the right polish and the wrong
                    # schedule (all RJ rounds, then one in-model).
                    #
                    # User ruling 2026-09-25: "RJ 1 round -> in model
                    # converge -> RJ 1 round -> in model converge (PE should
                    # be the same except not the in-model converge)". The
                    # PE half needs no branch: ``_converge_state_for``
                    # already returns None on a PE-stage move, so PE gets
                    # the same schedule with the fixed budget.
                    #
                    # ⚠ The per-row REFILL loop is deliberately NOT ported.
                    # On this path refill is the SCHEDULER's job -- a cell
                    # whose source converged retires in
                    # ``_advance_and_refill`` and a new cell stages into its
                    # slot -- so running ``_converge_refill_loop`` here as
                    # well would have two owners swapping the same slots.
                    _cls_reps = {
                        "newborn": self.inmodel_repeats_newborn,
                        "mature": self.inmodel_repeats_survivor,
                    }
                    # COLUMN-DISJOINT classes under vertical swaps -- see
                    # _grouped_flush_classes (2026-10-04).
                    _col_atomic = (
                        bool(getattr(self, "temper_vertical", False))
                        and self.ntemps > 1
                    )
                    for _cls_name, _cls in _grouped_flush_classes(
                            merged, self.xp, self.num_bands, _col_atomic):
                        _cv = self._converge_state_for(_cls_name)
                        _reps = (
                            _cls_reps[_cls_name] if _cv is None or _cv.observe
                            else max(_cv.max_repeats, _cls_reps[_cls_name])
                        )
                        with _tspan(tm, "inmodel_repeats"):
                            self._run_in_model_repeats(
                                model, band_sorter, buffer_obj, band_temps,
                                _cls, ll_change_log, prop_counts, acc_counts,
                                num_repeats=_reps,
                                cell_ll_state=cell_ll_state,
                                scheduler=scheduler,
                                converge=_cv,
                            )
                        # THE [GB_IMCONV] REPORT -- it existed only on the
                        # direct-batch path, which production does not take
                        # (GB_RJ_DIRECT_BATCH=0). Job 634 emitted 12
                        # [GB_IMCONV] lines and every one of them was
                        # "armed": the richest diagnostic the convergence
                        # rule has -- rows converged vs ceiling vs released,
                        # columns fully retired, work as a multiple of the
                        # fixed budget, and the window/dll/floor actually in
                        # force for THIS class -- was unreachable in every
                        # production run. Same "knob resolves, consuming
                        # path never runs" shape as the defects it was
                        # supposed to help find, in its diagnostic form.
                        #
                        # It is also the only affirmative evidence that the
                        # per-class survivor window is doing anything: the
                        # armed line says what was CONFIGURED, this says
                        # what the rows actually did.
                        if _cv is not None:
                            _cv.report(
                                self.name, _cls_name,
                                {int(i): int(w) * int(self.num_bands) + int(b)
                                 for i, w, b in zip(
                                     _to_numpy(_cls["ids"]).tolist(),
                                     _to_numpy(_cls["walker_inds"]).tolist(),
                                     _to_numpy(_cls["band_inds"]).tolist())},
                                [int(i) for i in
                                 _to_numpy(_cls["ids"]).tolist()],
                                _cls_reps[_cls_name], observe=_cv.observe,
                            )
                    n_flushes += 1
                    flush_sum += n_flushed
                    pending = []
                    pending_specials = pending_specials[:0]
                n_refilled = _advance_and_refill()
                _free_mempool_each_round()
                if n_flushed == 0 and n_refilled == 0:
                    # Nothing pooled and nothing new to load: every active
                    # cell is exhausted (advance() just deactivated them).
                    break
            if n_flushes:
                logger.info(
                    f"{self.name}: grouped in-model — {n_flushes} flushes, "
                    f"mean batch {flush_sum / n_flushes:.1f} sources "
                    f"({scheduler.n_slots} buffer slots)."
                )
            if tm is not None:
                tm.count("inmodel_flushes", n_flushes)
        else:
            while scheduler.any_active():
                with _tspan(tm, "pick"):
                    picked = self._pick_sources(band_sorter, buffer_obj, scheduler, eligible)
                if picked is None:
                    break
                if tm is not None:
                    # Batch size per repeat round: on GPU, small batches mean
                    # the 100-repeat in-model loop is
                    # kernel-launch-overhead-bound.
                    tm.count("picked_sources", int(len(picked["specials"])))

                if self.is_rj_prop:
                    # RJ before/after trace of the chosen cell: snapshots
                    # bracket the RJ step; figures save only when the cell's
                    # RJ proposal was ACCEPTED (buffer changed).
                    # Chronologically BEFORE the in-model sequence figures.
                    rj_seq = self._debug_rj_select(buffer_obj, picked)
                    with _tspan(tm, "rj_step"):
                        if self.rj_replace:
                            # Fixed-dimension replacement instead of
                            # birth/death.
                            self._run_replace_step(
                                model, band_sorter, buffer_obj, band_temps,
                                picked, ll_change_log, prop_counts, acc_counts,
                                round_i, scheduler,
                            )
                        else:
                            self._run_rj_step(
                                model, band_sorter, buffer_obj, band_temps, picked,
                                ll_change_log, prop_counts, acc_counts, round_i, scheduler,
                            )
                    self._debug_plot_rj_pair(buffer_obj, rj_seq)

                with _tspan(tm, "inmodel_repeats"):
                    # Non-grouped per-round interleave: RJ moves use the
                    # single survivor/mature budget; pure in-model moves
                    # (is_rj_prop=False -- the search "in_model" move,
                    # VGB) keep the plain ``num_repeat_proposals``.
                    # Picks are recorded BEFORE the block: a vertical swap
                    # inside it relabels cells, and the scheduler's per-cell
                    # run/finish counters then follow the model through
                    # ``relabel_slots`` (called at the block end). Recording
                    # afterwards with the pre-swap specials would credit the
                    # pick to the label the model no longer carries.
                    scheduler.record_picks(picked["specials"])
                    self._run_in_model_repeats(
                        model, band_sorter, buffer_obj, band_temps, picked,
                        ll_change_log, prop_counts, acc_counts,
                        num_repeats=(
                            self.inmodel_repeats_survivor
                            if self.is_rj_prop else None
                        ),
                        cell_ll_state=cell_ll_state,
                        scheduler=scheduler,
                    )

                _advance_and_refill()
                round_i += 1
                _free_mempool_each_round()
        if cell_ll_state is not None:
            # Unit end: cells still resident (active or retired-in-place)
            # never hit a refill -- finalize them against the final slab.
            _open_slots = scheduler.xp.arange(scheduler.n_slots)[
                cell_ll_state["open"]
            ]
            with _tspan(tm, "cell_ll"):
                self._cell_ll_finalize(
                    cell_ll_state, buffer_obj, _open_slots,
                    ll_change_log, prop_counts,
                )
            self._cell_ll_report(cell_ll_state)

        if tm is not None:
            tm.count("pick_rounds", round_i)

        logger.info(
            f"{self.name}: band unit complete after {round_i} pick rounds "
            f"({scheduler.n_cells} cells)."
        )

    def _pick_sources(self, band_sorter, buffer_obj, scheduler, eligible,
                      blocked_specials=None):
        """One not-yet-visited source per active cell, without replacement.

        Vectorized on ``self.xp``: candidates are gathered through the
        special-index maps, randomly ranked within each cell, and the first
        per cell wins. ``band_sorter.has_run_rj`` marks consumed sources for
        the remainder of this proposal, so every source is visited exactly
        once per pass.

        ``blocked_specials`` (grouped RJ scheduling) removes whole cells from
        the candidate pool: a cell already holding a pending alive source is
        frozen until the accumulated in-model flush runs, so the pool can
        never collect two same-cell sources (serial-within-band rule).

        LIVE at-cap birth gate (user decision table 2026-08-14,
        ``GB_RJ_LIVE_CAP_PICK=0`` disables): as a row comes up —
        ``inds=False`` and its cell at capacity RIGHT NOW → thrown away
        (never a candidate: no round budget, no counters); ``inds=False``
        below capacity → birth attempt; ``inds=True`` → death attempt
        always. Recomputed from live ``band_sorter.inds`` every round, so
        a cell freed by an accepted death regains its births the next
        round and loses them again if re-capped — any number of
        transitions. The pre-accept per-cell counts are stashed on
        ``self._live_cap_state`` for the same round's transition budget
        adjustment and the in-model pool gate (BOTH must see the
        pre-accept state). The live-cap gate needs leaf caps armed, so it is
        inert in v9 (``GB_LEAF_CAP_START`` exported empty).

        Args:
            band_sorter (BandSorter): The main sorter (``has_run_rj`` is set for
                the picked rows).
            buffer_obj (SubBandBuffer): Resolves each pick's slot (``get_index``).
            scheduler (BandScheduler): Supplies ``active_slot_specials``.
            eligible (xp.ndarray): ``(num_sources,)`` bool unit eligibility.
            blocked_specials (xp.ndarray, optional): Cells frozen by the pending pool.

        Returns:
            dict or None: Per-pick arrays ``ids``, ``specials``, ``slot_index``,
            ``temp_inds``, ``walker_inds``, ``band_inds``, ``cap_inds``, ``N_vals``
            (+ ``cap_nb_inds`` / ``cap_has_nb`` in overlap mode); ``None`` when no
            candidate is left.
        """
        # Reads special_band_inds / temp_inds / walker_inds directly (and
        # snapshots them into ``picked``), so it must never run with a
        # deferred cell-label window mid-flight (GB_CELL_LABEL_DEFERRED).
        _assert_labels_flushed(band_sorter, "_pick_sources")
        xp = self.xp
        cand = (
            eligible
            & (~band_sorter.has_run_rj)
            & band_sorter.get_subset_bool(
                special_band_inds=scheduler.active_slot_specials
            )
        )
        if blocked_specials is not None and len(blocked_specials):
            cand = cand & ~xp.isin(
                band_sorter.special_band_inds, blocked_specials
            )
        self._live_cap_state = None
        if (
            self.is_rj_prop
            and not self.rj_removal_only
            and not self.rj_replace
            and self._cap_leaf_cap is not None
            and os.environ.get("GB_RJ_LIVE_CAP_PICK", "1") == "1"
        ):
            # Live census on the CAP-CELL grid (2026-08-15). Dead rows are
            # gated on whether their whole SUB-BAND is saturated (a birth
            # can land in any of its cells); alive rows on their own cell
            # -- in overlap mode, on EVERY covering cell (2026-08-23).
            _cap_inds_all, _nb_all, _hn_all = self._sorter_cap_members(
                band_sorter
            )
            flat_all, _counts = self._cap_cell_counts(
                band_sorter, _cap_inds_all, _nb_all, _hn_all
            )
            _cap = xp.asarray(self._cap_leaf_cap)
            self._live_cap_state = (_counts, _cap)
            _at_cap_row = self._cap_at_cap_mask(
                band_sorter, _counts, _cap, flat_all, _cap_inds_all,
                _nb_all, _hn_all,
            )
            cand = cand & (band_sorter.inds | ~_at_cap_row)
        cand_ids = xp.arange(band_sorter.num_sources)[cand]
        if len(cand_ids) == 0:
            return None

        # Random rank within each cell: specials are integers spaced >= 1,
        # so adding U[0, 0.5) keeps the cell blocks intact while randomizing
        # the within-cell order (robust to non-stable argsort).
        specials = band_sorter.special_band_inds[cand_ids]
        key = specials.astype(xp.float64) + xp.random.rand(len(specials)) * 0.5
        order = xp.argsort(key)
        ids_sorted = cand_ids[order]
        _, first = xp.unique(specials[order], return_index=True)
        ids = ids_sorted[first]

        band_sorter.has_run_rj[ids] = True

        specials_picked = band_sorter.special_band_inds[ids]
        band_inds = band_sorter.band_inds[ids]
        # Cap cell(s) of the row AS IT STANDS. Meaningful for alive rows
        # (deaths / in-model); a BIRTH's cell is recomputed from the
        # drawn frequency at the prior gate in _run_rj_step. Overlap mode
        # also stashes the second covering cell so every downstream at-cap
        # test can run the any-covering-cell semantics.
        _pk_cells, _pk_nb, _pk_hn = self._cap_cell_members(
            band_inds, band_sorter.freqs[ids]
        )
        out = {
            "ids": ids,
            "specials": specials_picked,
            "slot_index": buffer_obj.get_index(specials_picked).astype(xp.int32),
            "temp_inds": band_sorter.temp_inds[ids],
            "walker_inds": band_sorter.walker_inds[ids],
            "band_inds": band_inds,
            "cap_inds": _pk_cells,
            "N_vals": band_sorter.band_N_vals[band_inds].copy(),
        }
        if _pk_nb is not None:
            # keys present ONLY in overlap mode, so the dict-comprehension
            # subsetting in the pool paths stays shape-consistent
            out["cap_nb_inds"] = _pk_nb
            out["cap_has_nb"] = _pk_hn
        return out
    _cold_lnl_view = None
    #: BLOCK-LOCAL (B, num_bands) cold-lnL peak for this propose. Every
    #: compute rank -- the head included -- runs its own walker block
    #: through gf_serve, so ``observe`` must accumulate into a block-local
    #: array with block-local walker indices and the head folds the blocks
    #: back at their offsets. Writing straight into the global
    #: (nwalkers, nbands) peak was correct only for a block starting at
    #: w0 == 0, i.e. the head's, and silently reached no other walker.
    _cold_lnl_block_peak = None

    def _harvest_death_capture(self, ids_death, d_h_raw, h_h_raw,
                               n_src) -> None:
        """Fold the death-side RJ scoring into the sorter d_h/h_h capture.

        USER-APPROVED 2026-08-26 ("harvest them for free"): every RJ
        round scores each picked ALIVE leaf at its OWN params with
        ``phase_maximize=False`` (the death proposal's reference
        evaluation) — the same numbers the in-model capture stores, up
        to the exposed-residual convention: the death kernel returns
        ``d_h_raw = <r|h>`` with the leaf still subtracted from ``r``,
        while the capture convention is ``<r + h|h> = d_h_raw + h_h``.
        Harvesting keeps the cap gate's source-attributed statistic
        FRESH for every picked leaf even when it misses the in-model
        pool; the repack persistence in
        :meth:`_scatter_leaf_products` then only covers leaves that
        were never picked this iteration. The in-model capture runs
        AFTER the RJ rounds in a unit, so pooled leaves still end with
        their post-polish values (later write wins).

        Called by :meth:`_run_rj_step` for the death rows of every RJ move.
        Allocates ``_sorter_dh`` / ``_sorter_hh`` (NaN-filled, length
        ``n_src``) on first use.

        Args:
            ids_death (cupy.ndarray): Sorter row index of each death row.
            d_h_raw (cupy.ndarray): ``<r|h>`` per death row, with the leaf
                still subtracted from ``r``.
            h_h_raw (cupy.ndarray): ``<h|h>`` per death row.
            n_src (int): Number of sorter rows.
        """
        if getattr(self, "_sorter_dh", None) is None:
            self._sorter_dh = cp.full(int(n_src), np.nan)
            self._sorter_hh = cp.full(int(n_src), np.nan)
        self._sorter_dh[ids_death] = cp.asarray(d_h_raw) + cp.asarray(h_h_raw)
        self._sorter_hh[ids_death] = cp.asarray(h_h_raw)

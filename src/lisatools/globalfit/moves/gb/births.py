"""One birth or death step, and the candidates from an earlier run or from this one.
"""

from __future__ import annotations

import os
import logging
import numpy as np

try:
    import cupy as cp
    import cupy
    gpu_available = True
except ModuleNotFoundError:
    import numpy as cp

    gpu_available = False

from ..common import _to_numpy
from .common import _gb_use_distance
from .optional.caps import _cap_diag_on, cap_diag_birth_violations
from .timing import _tmark_end, _tmark_start

logger = logging.getLogger("lisatools.globalfit.moves.gbspecialstretch")


def _resolve_rj_flip_fraction(branch_name, kwarg_value, default=1.0):
    """Resolve ``rj_flip_fraction`` for a move (kwarg > env > ``default``).

    ``default`` is the stock/mode default the builder chose (the recipe
    passes ``_search_rj_flip_default()`` for search-cycle RJ moves and
    ``_pe_rj_flip_default()`` for PE-cycle ones -- the 0.2 code constants
    unless ``GB_SEARCH_RJ_FLIP_FRACTION`` / ``GB_PE_RJ_FLIP_FRACTION`` are
    exported, 2026-09-11; the v9 launchers export 1.0 / 0.1); a user env
    ``{BRANCH}_RJ_FLIP_FRACTION`` overrides it, an explicit kwarg overrides
    both. NOTE the env var is GLOBAL across stages -- one exported value
    lands on every RJ move in every stage, so setting it to force a search
    value also clobbers the PE one. Leave it unset to get both. VGB is
    fixed-leaf (``nleaves_min == nleaves_max``, no RJ), so it gets NO RJ knob
    surface: the fraction is pinned to 1.0 and the env/default are never
    consulted (an explicit kwarg on a vgb move is rejected rather than
    silently ignored). Called once by the :class:`GBSpecialBase` constructor.

    Args:
        branch_name (str): Move branch (``"gb"`` / ``"vgb"``); names the env knob.
        kwarg_value (float or None): The ``rj_flip_fraction`` constructor kwarg.
        default (float): The builder's ``rj_flip_fraction_default``. Default ``1.0``.

    Returns:
        float: Fraction of the RJ-eligible slots that receive a birth/death flip
        attempt per proposal, in ``(0, 1]``.

    Raises:
        ValueError: On a ``vgb`` move given a kwarg, or a value outside ``(0, 1]``.
    """
    if str(branch_name).lower() == "vgb":
        if kwarg_value is not None:
            raise ValueError(
                "rj_flip_fraction is an RJ knob; the vgb branch is "
                "fixed-leaf (no RJ) and does not accept it."
            )
        return 1.0
    value = kwarg_value
    if value is None:
        value = os.environ.get(
            f"{str(branch_name).upper()}_RJ_FLIP_FRACTION", None
        )
    if value is None:
        value = default
    value = float(value)
    if not (0.0 < value <= 1.0):
        raise ValueError(
            f"rj_flip_fraction must be in (0, 1], got {value}."
        )
    return value


def _rj_amp_maximize_on() -> bool:
    """``GB_RJ_AMP_MAXIMIZE=1`` arms the d_h/h_h birth amplitude pin.

    Deliberately INDEPENDENT of ``phase_maximize`` (user ruling
    2026-09-02) and default OFF. A knob that silently follows another is
    how a config change in one place rearms machinery in another with no
    line saying so. Read once by the :class:`GBSpecialBase` constructor; the
    v9 launchers export ``GB_RJ_AMP_MAXIMIZE=0``.

    Returns:
        bool: True when ``GB_RJ_AMP_MAXIMIZE == "1"``.
    """
    return os.environ.get("GB_RJ_AMP_MAXIMIZE", "0").strip() == "1"


class BirthsMixin:
    """The birth and death step."""

    def _apply_rj_flip_fraction(self, band_sorter, picked):
        """Gate the DEATH attempts of picked ALIVE rows to the flip subset.

        Births are thinned EARLY (unit-open subset exclusion, 2026-08-14
        user design): every dead row that reaches a pick already belongs to
        the flip subset, so re-gating it here would square the fraction —
        births therefore pass unconditionally. Alive rows are always
        pickable (they must pool for their in-model repeats regardless of
        the flip; user rule 2026-08-12), so their death attempt is thinned
        HERE instead: a gated alive row drops out of the RJ step while the
        caller's pre-gate ``picked`` dict still pools it. The mask is drawn
        ONCE per proposal (attached to the per-propose ``band_sorter``,
        same lifetime as ``has_run_rj``). Returns the filtered ``picked``
        dict, or ``None`` when nothing survives. Fraction 1.0 is a
        pass-through (bit-identical to the historical behavior).

        Called at the top of every :meth:`_run_rj_step`. The fraction is the
        move's ``rj_flip_fraction`` (search moves: ``GB_SEARCH_RJ_FLIP_FRACTION``,
        launchers 1.0, so a pass-through; PE moves: set to
        ``GB_PE_RJ_FLIP_FRACTION`` = 0.1 at the full_pe entry by the
        recipe). The allowed mask keeps ``max(1, round(fraction * n))``
        sorter rows, drawn by a device permutation.

        Args:
            band_sorter (BandSorter): The per-propose sorter; its
                ``_rj_flip_allowed`` mask is created on the first call.
            picked (dict): Pick-round rows (``ids``, ``slot_index``,
                ``N_vals``, ...; every value indexed along the picked rows).

        Returns:
            dict or None: ``picked`` itself (fraction >= 1, or every row
            kept), a filtered copy, or ``None`` when no row survives.
        """
        fraction = self.rj_flip_fraction
        if self._n_replicas > 1 and not self.rj_removal_only:
            # One-walker replica mode: a birth is tried only in the empty slots of this rank's
            # partition, one of R (:meth:`_owned_rows_mask`). Deaths need the same factor, or
            # every source is R times less likely than its posterior odds.
            fraction /= self._n_replicas
        if fraction >= 1.0:
            return picked
        xp = self.xp
        allowed = getattr(band_sorter, "_rj_flip_allowed", None)
        if allowed is None:
            n = int(band_sorter.num_sources)
            n_keep = max(1, int(round(fraction * n)))
            allowed = xp.zeros(n, dtype=bool)
            allowed[xp.random.permutation(n)[:n_keep]] = True
            band_sorter._rj_flip_allowed = allowed
        keep = allowed[picked["ids"]] | ~band_sorter.inds[picked["ids"]]
        if not bool(keep.any()):
            return None
        if bool(keep.all()):
            return picked
        return {key: value[keep] for key, value in picked.items()}

    def _run_rj_step(self, model, band_sorter, buffer_obj, band_temps, picked,
                     ll_change_log, prop_counts, acc_counts, round_i, scheduler):
        """Birth/death proposal for each picked source (vectorized over cells).

        Births (``inds == False``; coordinates pre-drawn from the RJ proposal
        distribution in the BandSorter) score the add delta
        ``<r|h> - 0.5<h|h>``; deaths (``inds == True``) score the removal
        delta ``-<r|h> - 0.5<h|h>`` (see
        :meth:`SubBandBuffer.get_removal_ll`). Detailed-balance factors are
        the pre-computed ±logpdf of the RJ proposal distribution (the
        sorter's ``factors``), plus the distance-birth density correction
        when that path is on. On accept, ``inds`` flips, the source uid is
        issued / retired (:meth:`_rj_flip_uids`), the (phase-rotated)
        coordinates are written back to the sorter, and the cell residual is
        updated through the buffer's add / remove-sources calls.

        ``rj_flip_fraction`` < 1: births are thinned EARLY (unit-open
        subset exclusion — gated dead rows never enter the pick pool), so
        only the DEATH attempts of picked alive rows are gated here (see
        :meth:`_apply_rj_flip_fraction`); the in-model repeats that follow
        are NOT restricted (gated alive rows still pool).

        Step order: flip-fraction gate; prior gate (global prior, removal-only
        births forced to -inf, births whose drawn f0 leaves the cell window,
        per-cell leaf cap when armed); scoring (distance-birth centres when
        ``rj_fstat_dist_birth``, else phase-maximized births when
        ``phase_maximize``); death-side capture harvest
        (:meth:`_harvest_death_capture`); the opt-SNR prior floor on births
        (:meth:`_snr_lim_for_rows`, detected SNR too when
        ``snr_rej_detected``); the MH test
        ``beta * dll + dlogp + factors >= ln u``, with out-of-prior accepts
        rejected; the [GB_ACCEPT rj-split] census; the accept block (cap
        diagnostics, live cap-transition budget updates of ``scheduler``,
        buffer residual updates). Timed with ``rj_*`` marks of the propose
        timer. Debug env knobs read: ``GB_RJ_BIRTH_DEBUG``, ``GB_RJ_TRACE``,
        ``GB_RJ_SNR_TRUNC_DIST`` (default 1, distance birth only).

        In the 9mo / 12mo runs the distance birth is off
        (``GB_RJ_FSTAT_DIST_BIRTH=0``), leaf caps are off, births are
        phase-maximized when the move's ``phase_maximize`` is set (the
        search stage profiles set it per stage), and ``GB_RJ_AMP_MAXIMIZE=0``
        keeps the legacy amplitude pin off. Called by :meth:`_run_band_unit`
        (all three schedules).

        Args:
            model (eryn.model.Model): Carries the parent ACA (distance-birth
                centre solve only).
            band_sorter (BandSorter): The propose's main sorter; ``inds``,
                ``coords`` and the source uids are updated in place.
            buffer_obj (SubBandBuffer): The bound sub-band buffer that
                scores rows and holds the cell residuals.
            band_temps (xp.ndarray): Inverse temperatures, indexed
                ``[band, temp]``.
            picked (dict): The pick round's rows (``ids``, ``slot_index``,
                ``N_vals``, ``temp_inds``, ``walker_inds``, ``band_inds``,
                ``cap_inds``, ``specials``, ...).
            ll_change_log (xp.ndarray): ``(ntemps, nwalkers, num_bands)``
                accepted-dll accumulator, updated in place.
            prop_counts (xp.ndarray): ``(2, ntemps, nwalkers, num_bands)``;
                row 0 (RJ) is incremented in place.
            acc_counts (xp.ndarray): Same shape; row 0 incremented on accept.
            round_i (int): Pick-round index (debug hooks only).
            scheduler (BandScheduler or None): The unit's scheduler, whose
                finish budget follows live cap transitions; ``None`` skips
                that update.

        Returns:
            None: Everything is written in place.
        """
        picked = self._apply_rj_flip_fraction(band_sorter, picked)
        if picked is None:
            return
        # Checkpoint timing INSIDE the rj step (the 85%-of-propose black
        # box): host wall between marks. Launches are async, so by default
        # device work lands on whichever mark forces the next sync;
        # GF_STAGE_TIMING=exact syncs at EVERY mark so each stage carries
        # exactly its own kernel time (same contract as _ProposeTimer.span).
        _tm_rj = getattr(self, "_prop_timer", None)
        _t_mark = _tmark_start(_tm_rj)

        def _mark(_name):
            """Add the wall time since the previous mark to stage ``_name``."""
            nonlocal _t_mark
            if _tm_rj is not None:
                _t_mark = _tm_rj.stop(_name, _t_mark)

        xp = self.xp
        ids = picked["ids"]
        slots = picked["slot_index"]
        N_vals = picked["N_vals"]
        alive = band_sorter.inds[ids].copy()   # True -> death proposal

        params = band_sorter.coords[ids].copy()
        params[:] = self.periodic.wrap({self.branch_name: params[:, None, :]}, xp=xp)[self.branch_name][:, 0]

        logp = cp.asarray(self.gpu_priors[self.branch_name].logpdf(params))
        prev_logp = cp.zeros_like(logp)
        curr_logp = cp.zeros_like(logp)
        prev_logp[alive] = logp[alive]
        curr_logp[~alive] = logp[~alive]

        # Removal-only mode (search pruning heuristic; see the ctor
        # docstring): force-reject every birth row -- the -inf routes it
        # through the existing ``keep`` machinery, so it never reaches the
        # likelihood kernel and the bad-accept guard rejects it at beta > 0.
        # Deaths run untouched; their factors are this instance's
        # ``rj_proposal_distribution`` logpdf as usual (a prior-removal
        # instance = GBSpecialRJPriorMove with the PRIOR container).
        if self.rj_removal_only:
            curr_logp[~alive] = -np.inf

        # Births outside this cell's frequency window are unphysical.
        f_hz = params[:, 1] / 1e3
        out_of_band = (
            (f_hz < buffer_obj.frequency_lims[0][slots])
            | (f_hz > buffer_obj.frequency_lims[1][slots])
        )
        curr_logp[(~alive) & out_of_band] = -np.inf
        # [GB_ACCEPT rj-split] class stashes (denominator split, user
        # request 2026-08-14): which gate killed each birth before/at
        # scoring. Populated below; consumed just before the accept mark.
        _split_over_cap = None
        _split_snr = None
        _split_kernel_rows = None
        # Birth staleness statistic (see the amplitude-pin block): per birth
        # row, detected/optimal SNR of the DRAWN template, and which rows
        # count. Proposal-independent -- it needs no F-stat centre table.
        _stale_ratio = None
        _stale_mask = None
        # Cap cells of the picked rows AT THE PRIOR GATE (drawn frequency
        # for births); reused by the accept block's cap-transition budget.
        # Overlap mode also carries the second covering cell + membership.
        _gate_cap_cells = None
        _gate_cap_nb = None
        _gate_cap_hn = None

        # Per-band progressive leaf cap (search mode): a birth into a band
        # already holding ``cap[b]`` alive sources is prior-forbidden --
        # a truncation of the prior on the per-band leaf count. The cap is
        # judged on the cold chain (``_update_band_leaf_caps``) but enforced
        # at EVERY temperature so tempering swaps stay within a common prior
        # support. Setting -inf here routes the birth through the existing
        # ``keep`` machinery: it never reaches the likelihood kernel and the
        # bad-accept guard force-rejects it at beta > 0.
        if self._cap_leaf_cap is not None:
            # Reuse THIS round's live-cap census when _pick_sources built
            # one (GB_RJ_LIVE_CAP_PICK path): ``band_sorter.inds`` cannot
            # change between the pick and this gate (only the accept block
            # below flips it), so the (counts, cap) pair is IDENTICAL to
            # the recompute it replaces -- one full-sorter flat-index build
            # + bincount saved per pick round. ``_live_cap_state`` is reset
            # at the top of every _pick_sources call, so it can never be
            # stale across rounds.
            _lcs_gate = getattr(self, "_live_cap_state", None)
            if _lcs_gate is not None:
                cell_counts, cap_xp = _lcs_gate
            else:
                cap_xp = xp.asarray(self._cap_leaf_cap)
                _, cell_counts = self._cap_cell_counts(band_sorter)
            # THE EXACT PER-CELL ENFORCEMENT POINT (2026-08-15). A birth's
            # cap cell is set by its DRAWN frequency, not by the dead
            # slot's stale coords -- the draw covers the whole sub-band, so
            # any of its cells is reachable. The pick-side gates upstream
            # are throughput heuristics on band saturation; THIS is the
            # correctness backstop, and it is per cell.
            _f0_prop = band_sorter.coords_freqs_hz(params)
            if _f0_prop is None:
                cap_cells_gate = picked["cap_inds"]
                gate_nb = picked.get("cap_nb_inds")
                gate_hn = picked.get("cap_has_nb")
            else:
                # Overlap mode (2026-08-23): a birth needs headroom in
                # EVERY cell whose widened span covers the drawn f0
                # (AND-headroom) -- one cell in a core, two in an overlap
                # zone. At overlap 0 members reduce to the single primary
                # cell and this is the historical gate bit-identically.
                cap_cells_gate, gate_nb, gate_hn = self._cap_cell_members(
                    picked["band_inds"], _f0_prop
                )
            over_cap = self._row_at_cap(
                cell_counts, cap_xp,
                picked["temp_inds"], picked["walker_inds"],
                cap_cells_gate, gate_nb, gate_hn,
            )
            _split_over_cap = (~alive) & over_cap
            curr_logp[(~alive) & over_cap] = -np.inf
            # GB_CAP_DIAG reads the gate's OWN census + cap array, so the
            # probe cannot disagree with the thing it is auditing.
            if _cap_diag_on():
                self._diag_gate = (cell_counts, cap_xp)
            # The accept block's cap-transition budget needs the SAME cells.
            _gate_cap_cells = cap_cells_gate
            _gate_cap_nb = gate_nb
            _gate_cap_hn = gate_hn

        _mark("rj_prior_gate")
        # ---- rj_ctr_keep_gate --------------------------------------------
        # NESTED sub-mark inside the rj_fstat_centers window (which opens
        # HERE, at rj_prior_gate, and closes at the _mark below -- that is
        # why the stage is far bigger than any centre arithmetic). This
        # covers the keep gate and the birth/death index formation:
        # ``bool(keep.any())`` plus three boolean fancy indexes, i.e. the
        # FIRST device syncs after the prior gate -- so under SYNC-OFF it
        # can carry the prior gate's / pick's / cap gate's drain rather
        # than its own cost. The whole per-round chain is SMALL: on the v7
        # snapshot the other _run_rj_step marks bound it at <= 3.077 s
        # against a 1,334.874 s stage. These marks exist to keep it
        # separable from the unit-open solve, not because it is the lever.
        # The nested marks use the independent _tmark_* cursor, so the
        # rj_fstat_centers checkpoint chain is UNCHANGED and every earlier
        # log stays comparable.
        _t_kg = _tmark_start(_tm_rj)
        delta_ll = cp.full_like(logp, -1e300)
        d_h = cp.zeros_like(logp)
        h_h = cp.zeros_like(logp)
        keep = ~cp.isinf(curr_logp)

        # Per-row RJ-factor correction from the F-stat distance-birth proposal
        # (replaces the container's uniform slot-0 term with the lognormal
        # proposal density). Stays None when that path is off.
        _fstat_factor_corr = None

        # One-shot birth-funnel diagnostic (GB_RJ_BIRTH_DEBUG=1): report where
        # births die BEFORE the likelihood eval. A birth reaches scoring only
        # if the GLOBAL prior (self.gpu_priors) accepts its drawn coordinate
        # AND it is in-band AND under the per-band leaf cap. If the F-stat
        # birth container draws coordinates the global prior forbids (range
        # mismatch in dist / Mc / fdot_astro_ratio), every birth is -inf here
        # and the amplitude/phase maximisation below never runs.
        if os.environ.get("GB_RJ_BIRTH_DEBUG"):
            births = ~alive
            nb = int(births.sum())
            prior_inf = int((births & cp.isinf(logp)).sum())
            oob_b = int((births & out_of_band).sum())
            kept_b = int((births & keep).sum())
            fac = band_sorter.factors[ids]
            fb = fac[births]
            logger.info(
                "%s [birth-funnel] births=%d killed{global_prior_inf=%d "
                "out_of_band=%d} kept=%d | factors[births] min=%.3g max=%.3g "
                "nonfinite=%d | logp[births] min=%.3g max=%.3g",
                self.name, nb, prior_inf, oob_b, kept_b,
                float(fb.min()) if nb else 0.0,
                float(fb.max()) if nb else 0.0,
                int((~cp.isfinite(fb)).sum()) if nb else 0,
                float(logp[births].min()) if nb else 0.0,
                float(logp[births].max()) if nb else 0.0,
            )
            # One-time per-sub-prior breakdown: which column of the GLOBAL
            # prior forbids the births? Iterate the ProbDistContainer's
            # (inds, dist) pairs and evaluate each on the birth coordinates.
            if nb and prior_inf and not getattr(self, "_birth_prior_broke_down", False):
                self._birth_prior_broke_down = True
                bparams = params[births]
                pc = self.gpu_priors[self.branch_name]
                for inds, prior_i in pc.priors:
                    try:
                        sub = prior_i.logpdf(bparams[:, list(inds)])
                        sub = cp.asarray(sub)
                        ninf = int((~cp.isfinite(sub)).sum())
                        col_lo = [float(bparams[:, j].min()) for j in inds]
                        col_hi = [float(bparams[:, j].max()) for j in inds]
                        logger.info(
                            "%s [birth-prior] cols=%s -inf=%d/%d | drawn range "
                            "min=%s max=%s | %s",
                            self.name, list(inds), ninf, len(sub),
                            col_lo, col_hi, type(prior_i).__name__,
                        )
                    except Exception as e:  # pragma: no cover - diagnostic only
                        logger.info("%s [birth-prior] cols=%s eval FAILED: %r",
                                    self.name, list(inds), e)

        if bool(keep.any()):
            k_ids = xp.arange(len(ids))[keep]
            birth_k = k_ids[~alive[keep]]
            death_k = k_ids[alive[keep]]
            _tmark_end(_tm_rj, "rj_ctr_keep_gate", _t_kg)
            _t_kg = None

            def _eval(rows, phase_maximize):
                """Score ``rows`` into ``d_h`` / ``h_h``; return the rows the kernel dropped."""
                buffer_obj.get_ll(
                    params[rows], slots[rows], slots[rows], N_vals[rows],
                    phase_maximize=phase_maximize,
                )
                # use d_h and h_h to determine birth and death logls by trick with 
                # phase -> -phase
                d_h[rows] = buffer_obj.d_h_out.real
                h_h[rows] = buffer_obj.h_h_out.real
                bad_rows = rows[~buffer_obj.kept_out]
                return bad_rows

            oob_rows = xp.zeros(0, dtype=int)
            if self.rj_fstat_dist_birth and (len(birth_k) or len(death_k)):
                # ---- F-stat distance-birth proposal (step 2) ----
                # Center each birth on the F-stat 4-parameter maximum: draw the
                # distance from a lognormal about ``dist* = amp_from_dist(f0,Mc,
                # 1)/A_max`` (A_max = gbgpu Jaranowski-Krol inversion), and set
                # iota/psi to their F-stat maxima; phi0 is refined against the
                # cell residual by the phase-max in ``_eval``. The proposal
                # density enters the RJ factor (below), so unlike the step-1
                # pin this is detailed-balance-valid. Deaths evaluate the
                # reverse-proposal density at the removed source's own center.
                walker_ref = getattr(self, "_fstat_walker_ref", 0)
                _fstat_factor_corr = cp.zeros(len(ids))
                _log_range = self._log_dist_range(band_sorter)
                # Unit-open center cache (see _precompute_fstat_centers);
                # None = hoist disabled -> per-round computation below.
                # Countable-only cache: the lookup carries the inline
                # reserve-row fallback, so it needs model/band_sorter.
                _ctr = getattr(self, "_fstat_ctr", None)
                # Epoch center TABLE (default; user ruling 2026-08-15): built
                # once per fit epoch over the proposal's drawable f0 support
                # and looked up by f0 -- no per-unit precompute, no fallback
                # machinery, no per-row F-stat eval on either side. Deaths
                # read the SAME table at their current f0, so the forward and
                # reverse densities stay exactly symmetric.
                _tbl = self._fstat_ctr_table_active()
                # Per-row centers for SEARCH births/deaths (user ruling
                # 2026-08-26): bypass the f0-node epoch table. The
                # unit-open cache SURVIVES the bypass by default
                # (2026-08-27, _perrow_unit_cache: same exact per-row
                # values, computed once per unit instead of every round);
                # GB_FSTAT_PERROW_UNIT_CACHE=0 drops it too and every
                # round falls through to _fstat_dist_centers directly.
                _tbl, _ctr = self._resolve_rj_ctr(_tbl, _ctr)
                # SNR-truncated distance proposal (2026-08-15, user-ruled
                # lever; GB_RJ_SNR_TRUNC_DIST=0 restores the untruncated
                # lognormal draw bit-identically): [GB_ACCEPT rj-split]
                # showed 54-62% of scored births dying at the
                # opt_snr < limit clamp. The center's F-stat SNR (ln_snr,
                # from the same cache/fallback interface as the centers)
                # makes the clamp boundary analytic in the draw coordinate
                # -- alpha = ln(snr_center/limit)/sigma -- so the draw is
                # truncated there and the truncated density (including its
                # per-row -log Phi(alpha) normalization) replaces the
                # untruncated one on BOTH the birth and the death side of
                # the RJ factors: detailed balance stays exact.
                _snr_lim = self._snr_trunc_floor(
                    buffer_obj.opt_snr_rej_samp_limit)
                _snr_trunc = (
                    os.environ.get("GB_RJ_SNR_TRUNC_DIST", "1") == "1"
                    and _snr_lim > 0.0
                )
                if len(birth_k):
                    # ---- rj_ctr_birth_lookup ---------------------------
                    # Resolving this round's birth centres, by whichever of
                    # the three routes is live (epoch table searchsorted /
                    # unit-cache gather + inline miss fallback / direct
                    # per-row F-stat solve). Route counters below say which
                    # one actually ran, so a big number can never be
                    # attributed to the wrong machinery.
                    _t_bl = _tmark_start(_tm_rj)
                    if _tm_rj is not None:
                        _tm_rj.count("rj_ctr_birth_rows", int(len(birth_k)))
                        _tm_rj.count(
                            "rj_ctr_route_table" if _tbl is not None
                            else ("rj_ctr_route_cache" if _ctr is not None
                                  else "rj_ctr_route_direct"), 1)
                    if _tbl is not None:
                        (phi0_max, iota_max, psi_max, ln_center, sigma,
                         ln_snr_b) = self._fstat_ctr_table_lookup(
                            params[birth_k])
                    elif _ctr is not None:
                        _bpos = self._fstat_ctr_lookup(
                            ids[birth_k], model=model,
                            band_sorter=band_sorter)
                        phi0_max = _ctr["phi0"][_bpos]
                        iota_max = _ctr["iota"][_bpos]
                        psi_max = _ctr["psi"][_bpos]
                        ln_center = _ctr["ln_center"][_bpos]
                        sigma = _ctr["sigma"][_bpos]
                        ln_snr_b = _ctr["ln_snr"][_bpos]
                    else:
                        # Scores walker_ref's row of the MAIN residual,
                        # which the unit open has ALREADY restored to the
                        # correct per-walker GB-free view for the open
                        # bands (one source, once, at true amplitude) —
                        # a since-removed extra restore window here
                        # double-counted the signal (2026-08-26
                        # forensics: A_max ~2x, cold births -> 0).
                        (A_max, phi0_max, iota_max, psi_max,
                         F) = self._fstat_dist_centers(
                            model, params[birth_k], walker_ref)
                        ln_center, sigma = self._dist_center_and_width(
                            params[birth_k], A_max, F)
                        ln_snr_b = 0.5 * xp.log(xp.clip(2.0 * F, 1.0, None))
                    _tmark_end(_tm_rj, "rj_ctr_birth_lookup", _t_bl)
                    # ---- rj_ctr_birth_draw -----------------------------
                    # Everything the centres are USED for: the SNR
                    # truncation boundary, the truncated lognormal draw,
                    # the slot-0 write, the extrinsic pin/draw and the
                    # forward proposal density. Timing only brackets this
                    # block -- the draw order, the number of uniforms and
                    # the values are untouched.
                    _t_bd = _tmark_start(_tm_rj)
                    if _snr_trunc:
                        alpha_b = self._snr_trunc_alpha(
                            ln_snr_b, sigma, _snr_lim)
                        z = self._truncnorm_std_draw(len(birth_k), alpha_b)
                    else:
                        alpha_b = None
                        z = xp.asarray(cp.random.randn(len(birth_k)))
                    ln_draw = ln_center + sigma * z
                    if _gb_use_distance(self):
                        params[birth_k, 0] = xp.exp(ln_draw)
                    else:
                        params[birth_k, 0] = ln_draw  # slot 0 is lnA already
                    # Extrinsics: PIN at the maximizers (search convention,
                    # correction 0) or PE-mode DRAW about them with the real
                    # density charged (see _pe_or_pin_extrinsics).
                    _extr_corr_b = self._pe_or_pin_extrinsics(
                        params, birth_k, phi0_max, iota_max, psi_max,
                        ln_snr_b)
                    _bl = self._slot0_log_proposal(
                        params[birth_k, 0], ln_center, sigma, alpha=alpha_b)
                    _fstat_factor_corr[birth_k] = -_bl - _log_range + _extr_corr_b
                    _tmark_end(_tm_rj, "rj_ctr_birth_draw", _t_bd)
                    _mark("rj_fstat_centers")
                    # Re-evaluate the global prior at the drawn distance/angles
                    # (the earlier curr_logp used the placeholder draw); f0,
                    # band and leaf-cap gating are unchanged by this overwrite.
                    curr_logp[birth_k] = cp.asarray(
                        self.gpu_priors[self.branch_name].logpdf(params[birth_k]))
                    _mark("rj_birth_prior")
                    # PE-mode draws score the CONCRETE drawn phi0 (no
                    # phase-max, no write-back: a deterministic re-map of
                    # the drawn angle would break the charged density).
                    # Pin mode keeps the historical phase-max refinement.
                    _pin_mode = not self._pe_extr_active()
                    oob_rows = _eval(birth_k, _pin_mode)
                    if _pin_mode and buffer_obj.phase_angle is not None:
                        params[birth_k, 3] = params[birth_k, 3] - buffer_obj.phase_angle
                    _mark("rj_getll")
                if len(death_k):
                    oob_rows = xp.concatenate([oob_rows, _eval(death_k, False)])
                    _mark("rj_getll")
                    # ---- rj_ctr_death_lookup ---------------------------
                    # The reverse-density side: same three routes, same
                    # caveats, separate number (a death round and a birth
                    # round do not cost the same, and the death lookup runs
                    # AFTER a get_ll -- so under SYNC-OFF it inherits that
                    # kernel's drain).
                    _t_dl = _tmark_start(_tm_rj)
                    if _tm_rj is not None:
                        _tm_rj.count("rj_ctr_death_rows", int(len(death_k)))
                    if _tbl is not None:
                        (phi0_d, iota_d, psi_d, ln_center_d, sigma_d,
                         ln_snr_d) = self._fstat_ctr_table_lookup(
                            params[death_k])
                    elif _ctr is not None:
                        _dpos = self._fstat_ctr_lookup(
                            ids[death_k], model=model,
                            band_sorter=band_sorter)
                        phi0_d = _ctr["phi0"][_dpos]
                        iota_d = _ctr["iota"][_dpos]
                        psi_d = _ctr["psi"][_dpos]
                        ln_center_d = _ctr["ln_center"][_dpos]
                        sigma_d = _ctr["sigma"][_dpos]
                        ln_snr_d = _ctr["ln_snr"][_dpos]
                    else:
                        (Ad, phi0_d, iota_d, psi_d,
                         Fd) = self._fstat_dist_centers(
                            model, params[death_k], walker_ref)
                        ln_center_d, sigma_d = self._dist_center_and_width(
                            params[death_k], Ad, Fd)
                        ln_snr_d = 0.5 * xp.log(xp.clip(2.0 * Fd, 1.0, None))
                    _tmark_end(_tm_rj, "rj_ctr_death_lookup", _t_dl)
                    # ---- rj_ctr_death_dens -----------------------------
                    _t_dd = _tmark_start(_tm_rj)
                    # Reverse (birth-direction) density at the removed
                    # source's own center: the SAME per-row truncation
                    # boundary as the birth side, so the pair is exactly
                    # detailed-balance-symmetric.
                    alpha_d = (
                        self._snr_trunc_alpha(ln_snr_d, sigma_d, _snr_lim)
                        if _snr_trunc else None
                    )
                    _dl = self._slot0_log_proposal(
                        params[death_k, 0], ln_center_d, sigma_d,
                        alpha=alpha_d)
                    # PE-mode mirror: + the reverse extrinsic density of the
                    # dead row about ITS OWN maximizers (0 in pin mode; see
                    # _pe_death_extr_corr).
                    _fstat_factor_corr[death_k] = (
                        _dl + _log_range
                        + self._pe_death_extr_corr(
                            params, death_k, phi0_d, iota_d, psi_d,
                            ln_snr_d))
                    _tmark_end(_tm_rj, "rj_ctr_death_dens", _t_dd)
                    _mark("rj_fstat_centers")
            elif self.phase_maximize and len(birth_k):
                # Maximise the birth phase; deaths keep the true phase.
                oob_rows = _eval(birth_k, True)
                if buffer_obj.phase_angle is not None:
                    params[birth_k, 3] = params[birth_k, 3] - buffer_obj.phase_angle
                if len(death_k):
                    oob_rows = xp.concatenate([oob_rows, _eval(death_k, False)])
                _mark("rj_getll")
            else:
                oob_rows = _eval(k_ids, False)
                _mark("rj_getll")

            # Death-side capture harvest (see _harvest_death_capture):
            # every kept death row was just scored at its own params with
            # phase_maximize=False; fold those numbers into the sorter
            # capture (exposed-residual convention) so un-pooled leaves
            # still carry fresh cap-gate evidence. oob rows excluded —
            # their kernel evaluation was rejected.
            if len(death_k):
                _dk = death_k
                if len(oob_rows):
                    _dk = _dk[~xp.isin(_dk, oob_rows)]
                if len(_dk):
                    self._harvest_death_capture(
                        ids[_dk], d_h[_dk], h_h[_dk],
                        band_sorter.inds.shape[0],
                    )

            # BIRTH STALENESS (2026-09-11): per scored birth, ``s = d_h/h_h``
            # = <r|h>/<h|h> = detected/optimal SNR of the DRAWN template,
            # read straight off the engine outputs BEFORE any rescaling. A
            # birth drawn at a peak still in this walker's residual scores
            # s ~ 1 (the peak's amplitude was right); a peak already claimed
            # (found and subtracted) leaves noise under the template and
            # s << 1. Independent of the proposal (no centre table) and of
            # the amplitude pin below (OFF in production: GB_RJ_AMP_MAXIMIZE=0
            # -- production births are PHASE-maximized only, so the opt-SNR
            # floor below tests sqrt(h_h) of the drawn template as is).
            # Folded into the [GB_ACCEPT rj-split] accounting at step end:
            # tells stale peaks from a floor-boundary effect (the peak
            # table's SNR floor and the opt-SNR limit are both 8).
            if len(birth_k):
                _hh_b0 = h_h[birth_k]
                _ok0 = _hh_b0 > 0.0
                _stale_ratio = xp.where(
                    _ok0, d_h[birth_k] / xp.where(_ok0, _hh_b0, 1.0), 1.0)
                _stale_mask = _ok0 & keep[birth_k]

            # Legacy step-1 amplitude pin: scale the drawn amplitude by the
            # empirical residual ratio ``s = d_h/h_h`` (a 1-parameter fit at the
            # drawn iota/psi). Superseded by the F-stat distance proposal above
            # and only runs when that path is OFF (GB_RJ_FSTAT_DIST_BIRTH=0)
            # AND GB_RJ_AMP_MAXIMIZE=1 (production: 0 -> never runs).
            if (not self.rj_fstat_dist_birth) and self.rj_amp_maximize and len(birth_k):
                hh_b = h_h[birth_k]
                good = hh_b > 0.0
                hh_safe = xp.where(good, hh_b, 1.0)
                s = xp.where(good, d_h[birth_k] / hh_safe, 1.0)
                if _gb_use_distance(self):
                    # A propto 1/dist  ->  dist_new = dist / s
                    params[birth_k, 0] = xp.where(
                        good, params[birth_k, 0] / s, params[birth_k, 0]
                    )
                else:
                    params[birth_k, 0] = xp.where(
                        good, params[birth_k, 0] + xp.log(s), params[birth_k, 0]
                    )
                snr2 = xp.where(good, d_h[birth_k] ** 2 / hh_safe, d_h[birth_k])
                d_h[birth_k] = snr2
                h_h[birth_k] = snr2

            delta_all = xp.where(alive, -d_h - 0.5 * h_h, d_h - 0.5 * h_h)
            delta_ll[keep] = delta_all[keep]
            delta_ll[oob_rows] = -1e300

            # SNR prior boundary on births (search AND pe): optimal SNR
            # always; detected d_h/sqrt(h_h) only when snr_rej_detected
            # (default OFF). For amp-maximized rows d_h == h_h == snr^2,
            # so det == opt there and the extra test is a no-op anyway.
            opt_snr = xp.sqrt(xp.maximum(h_h, 0.0))
            # PER-(WALKER, BAND) floor when the stage schedule is live: the
            # row's own walker and its FILED band. Filed, not f0-resolved,
            # is right here because a birth whose drawn f0 leaves its cell
            # window is already -inf'd by ``out_of_band`` above, so for
            # every row that survives to this gate the filed band IS the
            # destination band. Scalar floor -> this is the historical
            # expression, bit-identically.
            _lim = self._snr_lim_for_rows(
                buffer_obj.opt_snr_rej_samp_limit,
                band_sorter.walker_inds[ids], band_sorter.band_inds[ids])
            _bad_snr = opt_snr < _lim
            if getattr(buffer_obj, "snr_rej_detected", False):
                det_snr = d_h / xp.maximum(opt_snr, 1e-300)
                _bad_snr = _bad_snr | (det_snr < _lim)
            reject = (~alive) & keep & _bad_snr
            delta_ll[reject] = -1e300
            _split_snr = reject
            _split_kernel_rows = oob_rows

            if os.environ.get("GB_RJ_BIRTH_DEBUG"):
                kb = (~alive) & keep
                nkb = int(kb.sum())
                if nkb:
                    logger.info(
                        "%s [birth-score] kept_births=%d snr_clamped=%d | "
                        "delta_ll[kept] max=%.3g median=%.3g | opt_snr[kept] "
                        "max=%.3g | snr_rej_limit=%.3g",
                        self.name, nkb,
                        int((reject & kb).sum()),
                        float(delta_ll[kb].max()),
                        float(xp.median(delta_ll[kb])),
                        float(opt_snr[kb].max()),
                        # per-row floor -> report the range the rows
                        # actually saw, not a scalar that does not exist
                        float(xp.min(_lim)) if np.ndim(_lim) else float(_lim),
                    )

            self._debug_verify_rj_step(
                buffer_obj, params, alive, slots, N_vals, delta_ll, keep,
                picked, round_i, scheduler,
            )

        # Logs before 2026-08-15 report everything since rj_prior_gate as one
        # ``rj_kernel`` mark; it now splits into rj_fstat_centers +
        # rj_birth_prior + rj_getll + rj_score_rest (sum the four to compare
        # against old logs). rj_score_rest = delta-ll assembly, SNR gate and
        # debug hooks after the scoring calls.
        # Close rj_ctr_keep_gate when NOTHING was keepable this round (the
        # branch above never ran, so the nested mark is still open). No-op
        # when it was already closed -- _t_kg is None then.
        _tmark_end(_tm_rj, "rj_ctr_keep_gate", _t_kg)
        _t_kg = None
        _mark("rj_score_rest")
        beta = band_temps[picked["band_inds"], picked["temp_inds"]]
        factors = band_sorter.factors[ids]
        if _fstat_factor_corr is not None:
            # Swap the container's uniform slot-0 proposal term for the F-stat
            # lognormal distance proposal density (births: -log g; deaths:
            # +log g; the +/-log_range neutralizes the uniform's constant).
            factors = factors + _fstat_factor_corr
        lnpdiff = beta * delta_ll + (curr_logp - prev_logp) + factors
        accept = lnpdiff >= cp.log(cp.random.rand(*lnpdiff.shape))

        # Coordinates outside the prior can only be accepted at beta == 0;
        # everything else is a bug -> warn and reject.
        bad_mask = (delta_ll <= -1e299) | (curr_logp <= -1e229)
        bad_accepts = accept & bad_mask
        if bool(xp.any(bad_accepts)):
            if bool(xp.any(beta[bad_accepts] != 0.0)) and not (
                "fstat" in self.name or "refit" in self.name
            ):
                logger.warning(
                    f"{self.name}: accepted an out-of-prior RJ coordinate at beta > 0."
                )
            accept[bad_accepts] = False

        rj_seq = getattr(self, "_dbg_rj_seq", None)
        if rj_seq is not None:
            # Look the traced source up by ID: the flip-fraction gate at the
            # top of this method re-subsets ``picked``, so the pick-time
            # positional index is stale (IndexError in smoke 3, 2026-08-12).
            # Excluded from the subset -> its proposal never ran -> rejected.
            _dbg_pos = xp.where(ids == rj_seq["source_id"])[0]
            rj_seq["accepted"] = (
                bool(accept[int(_dbg_pos[0])]) if int(_dbg_pos.size) else False
            )

        t_i, w_i, b_i = picked["temp_inds"], picked["walker_inds"], picked["band_inds"]
        prop_counts[0][t_i, w_i, b_i] += 1

        if os.environ.get("GB_RJ_TRACE"):
            # Trace every cold-chain DEATH proposal (accepted or not) plus
            # every accepted cold-chain move. The death delta is
            # -<r|h> - 0.5<h|h>: for a well-fit bright source it must sit
            # near -0.5*SNR^2 and essentially never be accepted at beta=1,
            # so a cold-chain leaf loss means either h_h came back ~0 from
            # the kernel (template dropped: band-edge layer gating /
            # sub-band slab window / stale device index arrays) or the
            # accept bookkeeping raced the residual update. d_h/h_h at
            # proposal time distinguish the two -- compare GPU vs CPU runs
            # of the same seed/config.
            for _k in range(len(ids)):
                if t_i[_k] != 0:
                    continue
                _acc = bool(accept[_k])
                if not (_acc or bool(alive[_k])):
                    continue
                logger.warning(
                    "RJTRACE %s t=%d w=%d b=%d slot=%d f0=%.9e mHz N=%d "
                    "d_h=%.6e h_h=%.6e delta=%.6e beta=%.3e lnp=%.6e "
                    "factors=%.4e curr_lp=%.4e prev_lp=%.4e accept=%d",
                    "DEATH" if alive[_k] else "BIRTH",
                    int(t_i[_k]), int(w_i[_k]), int(b_i[_k]), int(slots[_k]),
                    float(params[_k, 1]), int(N_vals[_k]),
                    float(d_h[_k]), float(h_h[_k]), float(delta_ll[_k]),
                    float(beta[_k]), float(lnpdiff[_k]), float(factors[_k]),
                    float(curr_logp[_k]), float(prev_logp[_k]), int(_acc),
                )

        # [GB_ACCEPT rj-split] accumulation (one batched host transfer per
        # round): every post-flip picked row lands in exactly one class.
        # Deaths are always MH-compared; births are gated (prior / oob /
        # capped, priority in that order), scored-but-dropped (SNR clamp,
        # kernel kept_out), or VIABLE = actually MH-compared. The headline
        # "MH acceptance among viable births" is printed at propose end.
        _sp = getattr(self, "_rj_split", None)
        if _sp is not None:
            _births = ~alive
            _cold_m = t_i == 0
            _b_prior = _births & xp.isinf(logp)
            _b_oob = _births & out_of_band & ~_b_prior
            if _split_over_cap is not None:
                _b_cap = _split_over_cap & ~_b_prior & ~_b_oob
            else:
                _b_cap = xp.zeros_like(_births)
            if _split_kernel_rows is not None and len(_split_kernel_rows):
                _kr = xp.zeros(len(ids), dtype=bool)
                _kr[_split_kernel_rows] = True
                _b_kernel = _births & keep & _kr
            else:
                _b_kernel = xp.zeros_like(_births)
            _b_snr = (_split_snr if _split_snr is not None
                      else xp.zeros_like(_births))
            _b_viable = _births & keep & ~_b_kernel & ~_b_snr
            _b_acc = accept & _births
            _d_acc = accept & alive
            _vals = _to_numpy(xp.stack([
                _births.sum(), _b_prior.sum(), _b_oob.sum(),
                _b_cap.sum(), _b_snr.sum(), _b_kernel.sum(),
                _b_viable.sum(), (_b_viable & _cold_m).sum(),
                _b_acc.sum(), (_b_acc & _cold_m).sum(),
                alive.sum(), _d_acc.sum(),
            ]))
            for _kname, _v in zip(
                ("births", "prior", "oob", "capped", "snr", "kernel",
                 "viable", "viable_cold", "birth_acc", "birth_acc_cold",
                 "deaths", "death_acc"), _vals,
            ):
                _sp[_kname] = _sp.get(_kname, 0) + int(_v)
            # BIRTH STALENESS (2026-09-11): detected SNR of each SCORED
            # birth against the F-stat SNR of the peak it was drawn from
            # (``ln_snr_b``, the centre-table value the SNR-truncated
            # distance draw already uses). After amplitude maximisation
            # ``h_h`` is the detected SNR^2, so the ratio is "how much of
            # the peak is still in this walker's residual": ~1 = live peak,
            # << 1 = already claimed (found and subtracted) and the scoring
            # was wasted. Job 473 dropped 58% of scored births at the
            # opt-SNR floor (788K of 1.35M per iteration, ~40 s/it): this
            # says whether that is stale peaks (a refit-cadence /
            # claimed-peak question) or an SNR calibration offset. Pure
            # diagnostic, folded into the [GB_ACCEPT rj-split] line.
            try:
                if _stale_ratio is not None and _stale_mask is not None \
                        and bool(_stale_mask.any()):
                    _rat = _stale_ratio[_stale_mask]
                    _lr = xp.log(xp.maximum(_rat, 1e-12))
                    _v3 = _to_numpy(xp.stack([
                        _lr.sum(), _stale_mask.sum(), (_rat < 0.5).sum(),
                        (_rat > 1.5).sum()]))
                    for _kname, _v in zip(
                        ("stale_lnr_sum", "stale_n", "stale_lo",
                         "stale_hi"), _v3):
                        _sp[_kname] = _sp.get(_kname, 0.0) + float(_v)
            except (NameError, TypeError, IndexError) as _e:
                logger.debug("%s: birth staleness stat skipped: %r",
                             self.name, _e)

        _mark("rj_accept")
        if bool(accept.any()):
            acc_ids = ids[accept]
            band_sorter.inds[acc_ids] = ~band_sorter.inds[acc_ids]
            # GB_CHOL_CACHE IDs: a birth is a new source, a death retires one
            self._rj_flip_uids(band_sorter, acc_ids)
            # Phase-maximised births carry the rotated phi0 forward.
            band_sorter.coords[acc_ids] = self.periodic.wrap(
                {self.branch_name: params[accept][:, None, :]}, xp=xp
            )[self.branch_name][:, 0]

            ll_change_log[t_i[accept], w_i[accept], b_i[accept]] += delta_ll[accept]
            acc_counts[0][t_i[accept], w_i[accept], b_i[accept]] += 1

            birth_acc = accept & (~alive)
            death_acc = accept & alive

            # ---- GB_CAP_DIAG: did a birth land in an at-cap cell? --------
            # Counts against the SAME census and cap array the gate scored
            # with (``cell_counts`` / ``cap_xp`` stashed as _diag_gate_*),
            # so a non-zero ``into`` is the gate being bypassed rather than
            # a different opinion about occupancy. See _cap_diag_on.
            _dg = getattr(self, "_diag_gate", None)
            if _cap_diag_on() and _dg is not None and _gate_cap_cells is not None:
                try:
                    _dc, _dcap = _dg
                    _bcells = _gate_cap_cells[birth_acc]
                    _bflat = self._cap_flat_index(
                        t_i[birth_acc], w_i[birth_acc], _bcells)
                    _nb, _into, _rep = cap_diag_birth_violations(
                        _dc, _dcap, _bflat, _bcells)
                    _d = getattr(self, "_cap_diag_acc", None) or {}
                    _d["births"] = _d.get("births", 0) + _nb
                    _d["into_at_cap"] = _d.get("into_at_cap", 0) + _into
                    _d["same_flat_repeat"] = _d.get("same_flat_repeat", 0) + _rep
                    _d["rounds"] = _d.get("rounds", 0) + 1
                    # cold-only twin: the chain the seam doubles were measured on
                    _cm = t_i[birth_acc] == 0
                    if bool(_cm.any()):
                        _cn, _ci, _cr = cap_diag_birth_violations(
                            _dc, _dcap, _bflat[_cm], _bcells[_cm])
                        _d["cold_births"] = _d.get("cold_births", 0) + _cn
                        _d["cold_into_at_cap"] = _d.get("cold_into_at_cap", 0) + _ci
                        _d["cold_same_flat_repeat"] = (
                            _d.get("cold_same_flat_repeat", 0) + _cr)
                    self._cap_diag_acc = _d
                except Exception as _e:  # diagnostic only -- never break a run
                    logger.warning("[GB_CAP_DIAG %s] birth probe skipped: %r",
                                   self.name, _e)

            # Live cap-transition budget adjustment (user design
            # 2026-08-14; invariant: cell_counts == picked + currently
            # pickable). Uses the PRE-accept per-cell alive counts stashed
            # at pick time: an accepted death at pre-count == cap FREES
            # the cell (its unpicked staged birth rows join the finish
            # budget and become pickable next round); an accepted birth
            # at pre-count == cap-1 re-CAPS it (they leave the budget
            # again). Runs synchronously with the accept — before any
            # scheduler.advance() can see a stale "finished" state.
            _lcs = getattr(self, "_live_cap_state", None)
            _uel = getattr(self, "_unit_eligible", None)
            if _lcs is not None and _uel is not None and scheduler is not None:
                _counts_pre, _cap_arr = _lcs
                _cells_acc = (
                    picked["cap_inds"] if _gate_cap_cells is None
                    else _gate_cap_cells
                )[accept]
                _flat_acc = self._cap_flat_index(
                    t_i[accept], w_i[accept], _cells_acc
                )
                # PER-WALKER: the budget's saturation transitions must read
                # the SAME allowance the pick pool gated on -- the accepted
                # row's own walker's -- or the scheduler's finish budget
                # drifts out of step with what the pool will hand out.
                _cap_acc = self._cap_for_rows(
                    _cap_arr, w_i[accept], _cells_acc)
                _alive_acc = alive[accept]
                if True:  # noqa: SIM108 - keeps the block's indentation
                    # OWN-CELL budget transitions at every divisor
                    # (2026-08-29). The pick pool gates a dead row on the
                    # cell its birth LANDS IN, so the finish budget has to
                    # move on the same rule or the scheduler drifts out of
                    # step with what it will actually hand out. See
                    # _cap_budget_transitions for why this reduces exactly
                    # to the old divisor-1 expressions.
                    _delta = xp.where(_alive_acc, -1, 1)
                    _counts_post = _counts_pre.copy()
                    if self.cap_overlap_frac > 0.0:
                        # Overlap mode: an accepted birth/death changes the
                        # occupancy of EVERY covering cell (multi-membership
                        # census). Duplicate-safe scatter -- two accepts in
                        # adjacent bands of one walker can hit the same
                        # straddling/overlap cell in one round.
                        self._cap_gate_scatter_add(
                            _counts_post, _flat_acc, _delta
                        )
                        _nb_acc_src = (
                            picked.get("cap_nb_inds")
                            if _gate_cap_nb is None else _gate_cap_nb
                        )
                        _hn_acc_src = (
                            picked.get("cap_has_nb")
                            if _gate_cap_hn is None else _gate_cap_hn
                        )
                        if _nb_acc_src is not None:
                            _nb_acc = _nb_acc_src[accept]
                            _hn_acc = _hn_acc_src[accept]
                            _flat_nb_acc = self._cap_flat_index(
                                t_i[accept], w_i[accept], _nb_acc
                            )
                            self._cap_gate_scatter_add(
                                _counts_post, _flat_nb_acc,
                                _delta * _hn_acc.astype(_delta.dtype),
                            )
                    else:
                        # serial-within-band scheduling gives at most one
                        # accept per (temp, walker, band) per round, so a
                        # scatter-add is unambiguous
                        _counts_post[_flat_acc] += _delta
                    _freed, _capped = self._cap_budget_transitions(
                        _counts_pre, _counts_post, _flat_acc, _cap_acc,
                        _alive_acc,
                    )
                if bool(_freed.any()) or bool(_capped.any()):
                    _tr_specials = picked["specials"][accept]
                    _avail = (
                        _uel & ~band_sorter.has_run_rj & ~band_sorter.inds
                    )
                    _sb = band_sorter.special_band_inds
                    for _sp_arr, _sign in (
                        (_tr_specials[_freed], 1),
                        (_tr_specials[_capped], -1),
                    ):
                        if int(len(_sp_arr)) == 0:
                            continue
                        _m = _avail & xp.isin(_sb, _sp_arr)
                        _sp_sorted = xp.sort(_sp_arr)
                        if bool(_m.any()):
                            _pos = xp.searchsorted(_sp_sorted, _sb[_m])
                            _cnts = xp.bincount(
                                _pos, minlength=len(_sp_sorted))
                        else:
                            _cnts = xp.zeros(
                                len(_sp_sorted), dtype=xp.int64)
                        scheduler.add_counts(_sp_sorted, _sign * _cnts)

            if bool(birth_acc.any()):
                buffer_obj.add_sources_to_band_buffer(
                    band_sorter.coords[ids[birth_acc]],
                    slots[birth_acc], N_vals[birth_acc],
                    leaf_inds=band_sorter.leaf_inds[ids[birth_acc]],
                )
            if bool(death_acc.any()):
                buffer_obj.remove_sources_from_band_buffer(
                    band_sorter.coords[ids[death_acc]],
                    slots[death_acc], N_vals[death_acc],
                    leaf_inds=band_sorter.leaf_inds[ids[death_acc]],
                )
        _mark("rj_fill")

    # ---- GB warm-start SELF refit (user rulings 2026-10-13) -----------------
    # The warm moves' birth law is a ``warmstart.self_refit.WarmSelfMixer``
    # when GB_WARM_SELF=1: the ORIGINAL parent warm start or the run's own
    # SELF refit, one of the two per propose (3 in 4 self at the default
    # fraction once an epoch exists). The head / single process chooses at
    # propose start (``_warm_self_begin``, which also adopts a newer complete
    # epoch); the choice and the epoch ride to the compute ranks in the
    # ``gb_run_proposal`` payload (``_warm_self_apply``), the F-stat epoch
    # directive pattern. No mixer -> every hook below is a no-op.
    def _warm_self_mixer(self):
        """This move's warm-start self-refit mixer, or None.

        The branch's birth container when it is a
        ``warmstart.self_refit.WarmSelfMixer`` (``is_warm_self_mixer``); the
        ``rj_warm_search`` / ``rj_warm_pe`` moves carry one under
        ``GB_WARM_SELF=1`` (as in the 9mo / 12mo runs).

        Returns:
            WarmSelfMixer or None: The mixer.
        """
        d = getattr(self, "rj_proposal_distribution", None)
        cont = d.get(self.branch_name) if isinstance(d, dict) else None
        return cont if getattr(cont, "is_warm_self_mixer", False) else None

    def _warm_self_rank(self):
        """This process's rank for the mixer (0 single-process)."""
        return 0 if self.gf_rank is None else int(self.gf_rank)

    def _warm_self_begin(self):
        """Pick this propose's warm container on the head (no-op without a mixer).

        Called once per :meth:`propose`. Stores the mixer's
        ``begin_propose`` result (it may build or adopt a newer self-refit
        epoch first) on ``_warm_self_directive``, which the orchestrated
        payload ships as ``warm_self``; None without a mixer.
        """
        # The live stage (re-stamped on this move before every propose by
        # the stage combine): on the head, the registered head builder
        # builds a due self epoch here, at the warm move's entry (user
        # ruling 2026-10-15), before the mixer picks this propose's container.
        mixer = self._warm_self_mixer()
        self._warm_self_directive = (
            None if mixer is None
            else mixer.begin_propose(rank=self._warm_self_rank(),
                                     stage=getattr(self, "gf_stage_name", None)))

    def _warm_self_apply(self, directive):
        """Apply the head's warm-self directive on a compute rank.

        Called by :meth:`_gb_serve_run_proposal` before the sorter is built,
        so the rank draws births from the container (and epoch) the head
        chose. No-op without a mixer.

        Args:
            directive (dict or None): The payload's ``warm_self`` entry.
        """
        mixer = self._warm_self_mixer()
        if mixer is not None:
            mixer.apply_directive(directive, rank=self._warm_self_rank())

    def _warm_self_note(self, sp):
        """Credit this propose's RJ split census to the mixer (no-op without one).

        Called from :meth:`run_proposal` with the per-propose RJ split dict.

        Args:
            sp (dict): The RJ split census.
        """
        mixer = self._warm_self_mixer()
        if mixer is not None:
            mixer.note_census(sp, move_name=self.name,
                              rank=self._warm_self_rank())

    # ---- GB parallel residual search (GB_PARA_SEARCH, 2026-10-16) ----------
    # ``GBParaSearchRJMove`` (rj_para_search_pe) overrides both: the head's
    # epoch choice rides to the ranks in the ``gb_run_proposal`` payload
    # ("para_search") and every rank loads exactly that epoch before its
    # BandSorter is built. No-ops on every other GB move.
    def _para_search_apply(self, directive):
        """No-op hook; :class:`GBParaSearchRJMove` loads the head's epoch here.

        Args:
            directive: The payload's ``para_search`` entry (ignored).
        """
        return None

    def _para_search_note(self, sp):
        """No-op hook; :class:`GBParaSearchRJMove` credits its census here.

        Args:
            sp (dict): The RJ split census (ignored).
        """
        return None

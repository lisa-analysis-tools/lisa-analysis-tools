"""Search control: when a frequency band of a walker is finished, empty bands, SNR
floors.
"""

from __future__ import annotations

import os
import logging
import numpy as np
from ....domains import WDMSettings
from ....utils.device import to_current_device_cached
from ....utils.utility import get_array_module
from ...state import (
    BAND_SHUTOFF_EPOCH_UNSET,
    SEARCH_STAGE_COARSE,
    SEARCH_STAGE_FINE,
    VALVE_WINDOW_RULE,
    VALVE_WINDOW_RULE_FIELD,
    ensure_valve_window_rule,
    ensure_band_shutoff_fields,
)
from .bands import unpack_special_index

from ..common import _compact_index_ranges, _to_numpy
from .in_model import _converge_stage_allows

logger = logging.getLogger("lisatools.globalfit.moves.gbspecialstretch")


def fstat_band_min_F_for(move):
    """Per-band F-stat peak floor for ``move``'s next fit, or ``None``.

    ``None`` -- the flag-off answer -- leaves the fit on the global
    ``FSTAT_PEAK_MIN_SNR`` it has always used.

    MODULE-LEVEL, and taking the move rather than being a method on it,
    deliberately: ``_run_fstat_fit`` is invoked on duck-typed rank stubs in
    the multi-rank tests and (more importantly) on whatever a future
    fan-out stands up in a rank process. A bound method would make every
    such object grow one or crash the fit path; a getattr degrades to "the
    feature is off here", which is the correct answer for anything that
    never armed it.

    ⚠ THE FLOOR IS PART OF WHAT A CACHED EPOCH MEANS -- see
    :func:`fstat_stage_fingerprint_for`.

    The per-walker search-stage table (``move._stage_table``) is bound only
    with ``GB_SEARCH_STAGE_PER_WALKER=1``; the v9 launchers export 0, so every
    production F-stat fit gets ``None`` here.

    Args:
        move (GBSpecialBase): The F-stat move (or a duck-typed rank stub).

    Returns:
        np.ndarray or None: ``(num_bands,)`` F floors from
        :func:`lisatools.sampling.fstat_proposal.fstat_band_min_F`, or ``None``
        when no stage table is bound.
    """
    from lisatools.sampling.fstat_proposal import fstat_band_min_F

    stage = getattr(move, "_stage_table", None)
    if stage is None:
        return None
    return fstat_band_min_F(stage, int(getattr(move, "num_bands", 0)))


def _rj_band_shutoff_live_for(move):
    """The per-BAND empty-band valve's shut set, if it is LIVE on ``move``.

    LIVE is exactly the condition ``run_proposal``'s RJ freeze tests before
    it freezes a band: the move holds ``_rj_band_shutoff`` AND
    ``_band_shutoff_enabled()`` -- the designated (``leaf_cap_update``) RJ
    move, inside ``GB_RJ_BAND_SHUTOFF_SCOPE`` (default ``search``:
    search-named moves only, so never ``rj_fstat_pe``). A stale array on a
    move whose valve is not live freezes nothing, so it must skip nothing
    either. getattr-only, for the duck-typed-stub reason of
    :func:`fstat_band_skip_for`. In v9 the valve is live on ``rj_fstat_search``
    only (``GB_RJ_BAND_SHUTOFF_SCOPE=search``, ``GB_RJ_BAND_SHUTOFF_FMIN_MHZ=10.0``).

    Args:
        move (GBSpecialBase): The F-stat move (or a duck-typed rank stub).

    Returns:
        np.ndarray or None: Host ``(num_bands,)`` bool array (True = births off),
        or ``None`` when the move holds no valve state or the valve is not live on it.

    Raises:
        ValueError: When the valve array does not cover ``move.num_bands`` bands.
    """
    shut = getattr(move, "_rj_band_shutoff", None)
    if shut is None:
        return None
    enabled = getattr(move, "_band_shutoff_enabled", None)
    if not callable(enabled) or not enabled():
        return None
    shut = np.asarray(_to_numpy(shut), dtype=bool).reshape(-1)
    nb = int(getattr(move, "num_bands", 0))
    if shut.shape[0] != nb:
        raise ValueError(
            f"per-band RJ shutoff valve covers {shut.shape[0]} bands but "
            f"the peak grid has {nb}. A mismatched valve would skip the "
            f"WRONG bands in the F-stat fit -- silently, and the symptom "
            f"would be missing sources.")
    return shut


class _ColdBandLnL:
    """Per-(walker, SUB-BAND) cold-chain lnL record for the shutoff gate.

    A VIEW over six arrays that live in ``band_info`` -- i.e. in the GB
    SUB-STATE -- and is itself never stored. That split is forced:
    ``GBState.storage_arrays`` keeps only ``isinstance(dat, np.ndarray)``
    entries, so an object placed in ``band_info`` would be dropped from
    the store silently, with no warning, exactly like the ``save_step``
    skip that lost the whole ``_w`` family in the first place.

    ⚠ NOT HELD BY A MOVE (user ruling 2026-09-27: "it should not be held
    by a specific move"). The reason is structural, not stylistic: the
    two PURE in-model moves are built with ``is_rj_prop=False``, so the
    valve is "requested but NOT live" on them -- and between them they
    run ~2,800 s of the ~7,000 s iteration, the single largest block of
    refinement and precisely the part the gate is currently blind to. A
    tracker owned by an armed RJ move could never observe it. Looked up
    from the state once per propose and threaded down as a parameter,
    the way ``converge`` and ``cell_ll_state`` already are.

    TWO CADENCES, deliberately separated:

    * accumulation -- end of EVERY in-model repeat group, immediately
      after ``add_sources_to_band_buffer`` puts the picked source back,
      when the slab is the complete cold-chain residual for those
      sub-bands. Pure accumulation: one ``maximum`` into a slice, no
      decisions. In production this is done inline in
      ``_run_in_model_repeats`` (``np.maximum.at`` into a BLOCK-LOCAL peak)
      and folded into :attr:`peak` on the head by ``_fold_local_cold_peak``
      and the orchestrator's reply merge. :meth:`observe` implements the
      same fold as a method but has no caller outside the tests.
    * :meth:`judge` -- ONCE per full iteration, at the designated
      updater (``_update_search_band_shutoff``). The only place gate logic
      lives.

    WHY THE PEAK EXISTS AT ALL. The gate used to read the statistic once
    per iteration, at ``rj_fstat_search`` -- move 4 of 6. Everything
    ``in_model_fstat`` and ``rj_prior_removal`` did afterwards was
    invisible to the running max, so the reference was permanently one
    partial cycle stale and ``cur > max + tol`` fired on refinement the
    max had simply never been shown. The peak spans the whole cycle.

    Live in v9 with ``GB_SEARCH_BAND_SHUTOFF_PER_WALKER=1``,
    ``GB_SEARCH_BAND_SHUTOFF_ALL_WALKERS=1``, ``GB_SEARCH_BAND_SHUTOFF_CONV_ITER=3``
    and ``GB_SEARCH_BAND_SHUTOFF_LL_TOL=20``. Build it with
    :func:`cold_band_lnl` (read-only lookup) or
    :func:`cold_band_lnl_from_band_info` (allocating).

    Args:
        band_info (dict): The GB sub-state's ``band_info``; must hold
            ``band_cold_logl_peak_w``, ``band_cold_logl_w``,
            ``band_cold_logl_max_w``, ``band_shutoff_streak_w``,
            ``band_shutoff_reset_w`` and optionally ``band_rj_shutoff_w``.

    Attributes:
        peak (np.ndarray): ``(nwalkers, num_bands)`` float64, best cold band lnL
            this cycle (``-inf`` = not observed); reset by :meth:`judge`.
        value (np.ndarray): ``(nwalkers, num_bands)`` float64, the last judged ``cur``.
        max (np.ndarray): ``(nwalkers, num_bands)`` float64, all-time best; never reset.
        streak (np.ndarray): ``(nwalkers, num_bands)`` int64, consecutive judges
            without an improvement above ``max + tol``.
        resets (np.ndarray): ``(nwalkers, num_bands)`` int64, streak resets.
        shut (np.ndarray or None): ``(nwalkers, num_bands)`` bool, the
            ``band_rj_shutoff_w`` valve (True = RJ shut on that pair).
        held_open (int): Last judge (all-walker rule): occupied pairs converged on
            their own streak but kept open.
        reopened (int): Last judge (all-walker rule): shut pairs reopened.
    """

    __slots__ = ("peak", "value", "max", "streak", "resets", "shut",
                 "held_open", "reopened")

    def __init__(self, band_info):
        self.peak = band_info["band_cold_logl_peak_w"]
        self.value = band_info["band_cold_logl_w"]
        self.max = band_info["band_cold_logl_max_w"]
        self.streak = band_info["band_shutoff_streak_w"]
        self.resets = band_info["band_shutoff_reset_w"]
        self.shut = band_info.get("band_rj_shutoff_w")
        #: telemetry of the last :meth:`judge` under the all-walker rule:
        #: occupied pairs converged on their own streak but kept open because
        #: their band is not converged on every walker, and shut pairs
        #: reopened because their band stopped being converged everywhere
        self.held_open = 0
        self.reopened = 0

    @property
    def shape(self):
        """tuple: ``(nwalkers, num_bands)``, the shape of :attr:`peak`."""
        return self.peak.shape

    # TODO check: keep/remove/document -- no src callers (fold is inline in _run_in_model_repeats); tests only
    def observe(self, w_idx, b_idx, lls) -> int:
        """Fold one repeat group's cold band lnLs into the peak.

        ``w_idx`` / ``b_idx`` / ``lls`` are parallel 1-D arrays over the
        block's COLD cells. Returns how many entries were folded, for the
        diagnostic line.

        ``np.maximum.at`` rather than fancy-index assignment: a block can
        legitimately carry two rows for one (walker, band) after a
        vertical swap relabels rungs, and plain ``peak[w, b] = ...`` would
        keep whichever landed last instead of the larger.
        """
        w_idx = np.asarray(_to_numpy(w_idx), dtype=np.int64).reshape(-1)
        b_idx = np.asarray(_to_numpy(b_idx), dtype=np.int64).reshape(-1)
        lls = np.asarray(_to_numpy(lls), dtype=np.float64).reshape(-1)
        if w_idx.size == 0:
            return 0
        good = np.isfinite(lls)
        if not good.any():
            return 0
        np.maximum.at(self.peak, (w_idx[good], b_idx[good]), lls[good])
        return int(good.sum())

    def judge(self, tol, conv_iter, occ, require_occ=True, all_walkers=True):
        """One iteration's verdict. Returns the newly-converged mask.

        Consumes the peak: ``cur`` is the best this (walker, sub-band)
        reached anywhere in the cycle, compared like-for-like against the
        best it has EVER reached. The peak is reset afterwards so the next
        cycle starts clean; ``max`` is never reset.

        A cell the cycle never observed keeps ``-inf`` and therefore
        cannot improve -- its streak advances, which is correct: nothing
        refined it, so it did not get better.

        **The all-walker rule (Mike 2026-10-17).** The convergence
        criterion stays per (walker, band) -- no improvement of the cold
        band gain by ``tol`` for ``conv_iter`` consecutive judges -- but
        the SHUT decision is per band: "I don't want it to shut off unless
        all 4 walkers have reached shutoff together ... If one walker
        reaches convergence criterion but the others are not, then all
        walkers should be open including the one that might pass the
        convergence criterion ... It can change its status back and forth
        as it determines the current convergence. That sub-band only gets
        shut off when all other walkers are converged together at the
        same instant." So a band shuts on every walker at the judge where
        every walker holding a source in it is converged, and a shut band
        reopens on every walker at the judge where any of its walkers
        stops being converged (its streak reset by a gain above the
        all-time max + tol, which in-model refinement or a noise change can
        still produce in a shut band). A walker holding nothing in the band
        has no criterion to meet and does not vote (``require_occ``); its
        empty pair is never shut, so it may still receive births there.
        ``all_walkers=False`` is the pre-2026-10-17 per-walker valve.

        Why: on the 1yr flagship (job 780, rows 71-104) the per-walker
        valve shut 46 of walker 0's 58 pairs at 1.5-2.5 mHz while the
        other walkers kept adding ~5 sources a row there; a shut pair runs
        no RJ, so walker 0 could never take the 185 leaves it lacked and
        fell 3,750 nats behind, its own foreground absorbing the missing
        power.

        Side effects: updates :attr:`value`, :attr:`max`, :attr:`streak`,
        :attr:`resets`, :attr:`held_open`, :attr:`reopened` in place; under the
        all-walker rule clears :attr:`shut` on reopened pairs; resets
        :attr:`peak` to ``-inf``. Shutting the newly converged pairs is the
        caller's job (``_update_search_band_shutoff``).

        Args:
            tol (float): Improvement threshold (``GB_SEARCH_BAND_SHUTOFF_LL_TOL``,
                v9: 20).
            conv_iter (int): Streak length that counts as converged
                (``GB_SEARCH_BAND_SHUTOFF_CONV_ITER``, v9: 3).
            occ (array-like): ``(nwalkers, num_bands)`` cold occupancy counts.
            require_occ (bool): Empty pairs never converge and do not vote.
                Default True.
            all_walkers (bool): Apply the all-walker rule
                (``GB_SEARCH_BAND_SHUTOFF_ALL_WALKERS``, v9: 1). Default True.

        Returns:
            np.ndarray: ``(nwalkers, num_bands)`` bool, pairs to shut now
            (converged, occupied, and not already shut).
        """
        cur = np.where(np.isfinite(self.peak), self.peak, -np.inf)
        self.value[:] = cur
        improved = cur > (self.max + float(tol))
        np.maximum(self.max, cur, out=self.max)
        # Count the RESET, not the improvement: a pair already at streak 0
        # has no streak to break, and counting that would make a freshly
        # occupied band look like a chronic resetter.
        self.resets[improved & (self.streak > 0)] += 1
        self.streak[improved] = 0
        self.streak[~improved] += 1
        occ_arr = np.asarray(occ)
        pair_conv = self.streak >= int(conv_iter)
        self.held_open = 0
        self.reopened = 0
        if not all_walkers:
            converged = pair_conv
            if self.shut is not None:
                converged = converged & ~self.shut
            if require_occ:
                converged = converged & (occ_arr > 0)
            self.peak[:] = -np.inf
            return converged
        if require_occ:
            occupied = occ_arr > 0
            vote = pair_conv | ~occupied                 # an empty pair does not vote
            band_all = vote.all(axis=0) & occupied.any(axis=0)
        else:
            occupied = np.ones(self.streak.shape, dtype=bool)
            band_all = pair_conv.all(axis=0)
        band_all_w = np.broadcast_to(band_all[None, :], self.streak.shape)
        self.held_open = int((pair_conv & occupied & ~band_all_w).sum())
        if self.shut is not None:
            reopen = self.shut & ~band_all_w
            self.reopened = int(reopen.sum())
            self.shut[reopen] = False
            converged = band_all_w & ~self.shut & occupied
        else:
            converged = band_all_w & occupied
        self.peak[:] = -np.inf
        return converged

    def release(self):
        """Recipe-step release: clear the WINDOW, keep the all-time max.

        ``max`` is deliberately untouched -- it outlives steps, restarts
        and saves by design. Clearing it "for symmetry" would restore the
        resetting-reference behaviour this class exists to remove. Resets
        :attr:`peak` to ``-inf`` and :attr:`streak` / :attr:`resets` to 0 in place;
        :attr:`shut` is not touched here. Called at recipe-step release by
        ``recipe.release_band_shutoff_window`` and
        ``GBSpecialBase._release_search_band_shutoff`` (both clear the shut
        flags themselves).
        """
        self.peak[:] = -np.inf
        self.streak[:] = 0
        self.resets[:] = 0


# TODO check: keep/remove/document -- galfor-ratchet shutoff floor only; GALFOR_RATCHET=0 (dropped 2026-10-03)
def apply_shutoff_floor(converged, shut, streak, exempt):
    """Keep the exempt bands open: clear their verdict, reopen their shut
    pairs, zero their streaks. All arrays are ``(nwalkers, num_bands)``
    except ``exempt`` ``(num_bands,)``; edited in place. Returns how many
    shut pairs were reopened.
    """
    exempt = np.asarray(exempt, dtype=bool).reshape(-1)
    if not exempt.any():
        return 0
    reopened = int(np.asarray(shut)[:, exempt].sum())
    converged[:, exempt] = False
    shut[:, exempt] = False
    if streak is not None:
        streak[:, exempt] = 0
    return reopened


def cold_band_lnl_from_band_info(bi, shape):
    """Ensure the five window arrays exist in ``bi`` at ``shape``, return the view.

    The ALLOCATING twin of :func:`cold_band_lnl`. Writes into ``band_info``
    rather than into locals, because a local array works perfectly for the
    rest of the process and is then silently dropped at the save -- the
    exact failure this whole family exists to remove.

    Any of ``band_cold_logl_peak_w``, ``band_cold_logl_w``,
    ``band_cold_logl_max_w`` (``-inf`` fill, float64) and
    ``band_shutoff_streak_w``, ``band_shutoff_reset_w`` (0 fill, int64) that is
    missing or of the wrong shape is (re)allocated; an array already of the
    right shape is kept as is. In particular ``band_cold_logl_max_w``, the
    ALL-TIME max, survives a window reseat. The optional shut array
    ``band_rj_shutoff_w`` is not allocated here.

    Args:
        bi (dict): The GB sub-state's ``band_info``.
        shape (tuple[int, int]): ``(nwalkers, num_bands)``.

    Returns:
        _ColdBandLnL or None: The view, or ``None`` when ``bi`` is not a dict.
    """
    if not isinstance(bi, dict):
        return None
    shape = tuple(int(x) for x in shape)
    _spec = (("band_cold_logl_peak_w", np.float64, -np.inf, False),
             ("band_cold_logl_w", np.float64, -np.inf, False),
             ("band_cold_logl_max_w", np.float64, -np.inf, True),
             ("band_shutoff_streak_w", np.int64, 0, False),
             ("band_shutoff_reset_w", np.int64, 0, False))
    for name, dt, fill, keep in _spec:
        cur = bi.get(name)
        if (isinstance(cur, np.ndarray) and tuple(cur.shape) == shape
                and (keep or True)):
            continue
        bi[name] = np.full(shape, fill, dtype=dt)
    return _ColdBandLnL(bi)


def cold_band_lnl(state, branch_name="gb"):
    """The :class:`_ColdBandLnL` view for ``state``, or None.

    Built fresh on every call -- it is six attribute bindings, cheaper
    than any cache would be to invalidate, and caching it on a move is
    the exact thing the ruling forbids. Non-allocating: returns ``None``
    unless all five window arrays are already present. Called at the start
    of the orchestrated and legacy propose bodies, and by the head-side peak
    fold (``_fold_local_cold_peak``) and the orchestrator's reply merge.

    Args:
        state (GFState): The global-fit state.
        branch_name (str): Sub-state to read. Default ``"gb"``.

    Returns:
        _ColdBandLnL or None: The view over
        ``state.sub_states[branch_name].band_info``, or ``None``.
    """
    try:
        bi = state.sub_states[branch_name].band_info
    except (AttributeError, KeyError, TypeError):
        return None
    if not isinstance(bi, dict):
        return None
    for _k in ("band_cold_logl_peak_w", "band_cold_logl_w",
               "band_cold_logl_max_w", "band_shutoff_streak_w",
               "band_shutoff_reset_w"):
        if not isinstance(bi.get(_k), np.ndarray):
            return None
    return _ColdBandLnL(bi)


def relearn_valve_window(band_info, current, rule=VALVE_WINDOW_RULE):
    """Re-base the per-(walker, band) valve once under a newer window rule.

    The valve's running maxima -- the all-time running max, the cycle peak
    and the legacy per-step best -- are only comparable with gains formed
    under the window rule they were learned on (``state.VALVE_WINDOW_RULE``).
    Under the CENTRES rule (every store before 2026-10-13) 3 in 4 of the 9mo
    sub-bands owned no window and learned a gain of exactly 0, and half of
    the rest learned on two layers where they now own one. When
    ``band_info``'s stamp is older than ``rule`` this sets those three
    arrays IN PLACE (the arrays the judge's view and the saver hold) to
    ``current`` -- this judge's gain under the new rule, ``(nwalkers,
    num_bands)`` -- wherever ``current`` is finite, leaves the other
    entries as stored, re-stamps ``band_info["band_window_rule"]`` and
    returns ``(stored_rule, n_pairs, n_shut, n_rebased)``.

    What it does NOT touch (user ruling 2026-10-13: "a reset mid stage does
    not adjust anything about convergence/turn over. Even if you want to
    adjust the gate, it should stay in its current state through a
    reset"): the streaks, the reset counts and the shut set. A pair keeps
    its patience count and a shut pair stays shut (the next stage entry
    releases it, ruling 2026-09-28). The caller must not judge on the step
    it re-bases, so the re-basing counts neither as an improvement nor as
    a quiet round; judging resumes at the next step against the re-based
    maxima.

    Returns None when the stamp already reads ``rule``, when ``band_info``
    carries no valve window, or when ``current`` is absent or the wrong
    shape (nothing is stamped then; the next judge retries). The stamp is
    saved with the band info, so a store is re-based exactly once. Called
    at each judge through ``GBSpecialBase._relearn_valve_window_once``; on a
    store already stamped with the covering rule it returns ``None`` at once.

    Args:
        band_info (dict): The GB sub-state's ``band_info`` (edited in place).
        current (np.ndarray or None): ``(nwalkers, num_bands)`` gains under ``rule``.
        rule (int): Target window rule. Default ``state.VALVE_WINDOW_RULE``
            (the covering rule, 2).

    Returns:
        tuple[int, int, int, int] or None: ``(stored_rule, n_pairs, n_shut,
        n_rebased)`` when a re-base happened, else ``None``.
    """
    if not isinstance(band_info, dict) or not isinstance(
            band_info.get("band_cold_logl_max_w"), np.ndarray):
        return None
    stored = ensure_valve_window_rule(band_info)
    if stored == int(rule):
        return None
    ref = band_info["band_cold_logl_max_w"]
    if current is None:
        return None
    cur = np.asarray(current, dtype=float)
    if cur.shape != ref.shape:
        return None
    ok = np.isfinite(cur)
    for name in ("band_cold_logl_max_w", "band_shutoff_best_w",
                 "band_cold_logl_peak_w"):
        arr = band_info.get(name)
        if isinstance(arr, np.ndarray) and arr.shape == cur.shape:
            arr[ok] = cur[ok]
    band_info[VALVE_WINDOW_RULE_FIELD][...] = int(rule)
    shut = band_info.get("band_rj_shutoff_w")
    return (int(stored), int(np.size(ref)),
            0 if shut is None else int(np.count_nonzero(shut)),
            int(np.count_nonzero(ok)))


def wdm_window_layers(edges_hz, layer_df, ind_min_f, n_layers, cover=True,
                      eps=1e-9):
    """``(k0, k1)``: each frequency window's ``[k0, k1)`` in ACTIVE WDM layers.

    THE WDM TILING (``lisatools.domains.WDMSettings``): layer ``m`` is
    CENTRED on ``m * layer_df`` (``f_arr``) and its tile is
    ``[(m - 1/2), (m + 1/2)) * layer_df`` (the boundaries ``get_slice``
    builds a box from). A GB at ``f`` puts its power in layer
    ``round(f / layer_df)``: measured with ``TDSignal.transform`` on a
    tone, 100 % in layer ``n`` at ``f = (n + 1/16) * layer_df``, 100 % in
    layer ``n + 1`` at ``(n + 15/16) * layer_df``, and the two layers
    trade places across the tile edge ``(n + 1/2) * layer_df`` (54/45 %
    at ``n + 0.484``, 36/63 % at ``n + 0.516``).

    ``cover=True`` -- the VALVE rule since 2026-10-13 (user ruling: "Give
    every sub-band its covering layer as the valve window";
    ``state.VALVE_WINDOW_RULE_COVERING``): a window owns every layer whose
    tile it overlaps, so a window of positive width is never empty. A
    sub-band inside one tile owns that one layer (on the 9mo grid the 8
    sub-bands of a tile share it, 4 at the two ends of the grid); one that
    straddles a tile edge owns both. A superset of the centres rule, equal
    to it wherever each edge's nearest centre lies inside the window (every
    window-owning 9mo sub-band keeps its layer; a one-layer-per-band grid
    on centre-aligned edges is unchanged).

    ``cover=False`` -- the CENTRES rule (every store before 2026-10-13,
    ``state.VALVE_WINDOW_RULE_CENTRES``; still the cap-cell grid's): only
    the layers whose centre lies in the closed window. EMPTY for a window
    narrower than a layer that holds no centre -- 924 of the 1232 9mo
    sub-bands -- which is what ``_cap_cells_resolvable`` detects.

    ``eps`` (layer units) keeps an edge on a tile boundary (cover) or on a
    centre (centres) from gaining a layer on float noise. Clipped to
    ``[0, n_layers]``; ``k1 >= k0``. Used by the valve's window geometry
    (``GBSpecialBase._window_bins``) and its one-off re-base diagnostic.

    Args:
        edges_hz (array-like): ``(nwin + 1,)`` window edges in Hz (numpy or cupy).
        layer_df (float): WDM layer spacing in Hz.
        ind_min_f (int): Index of the first ACTIVE layer (subtracted from the
            absolute layer index).
        n_layers (int): Number of active layers (upper clip).
        cover (bool): Covering rule (True, the valve's) or centres rule.
            Default True.
        eps (float): Edge tolerance in layer units. Default ``1e-9``.

    Returns:
        tuple[np.ndarray, np.ndarray]: ``(k0, k1)``, each ``(nwin,)`` int, the
        half-open active-layer range of every window.
    """
    be = np.asarray(_to_numpy(edges_hz), dtype=float)
    x_lo = be[:-1] / float(layer_df)
    x_hi = be[1:] / float(layer_df)
    if cover:
        k0 = np.floor(x_lo + 0.5 + eps).astype(int)
        k1 = np.floor(x_hi + 0.5 - eps).astype(int) + 1
        # a window of positive width always owns its covering layer
        k1 = np.maximum(k1, k0 + (x_hi > x_lo).astype(int))
    else:
        k0 = np.ceil(x_lo - eps).astype(int)
        k1 = np.floor(x_hi + eps).astype(int) + 1
    k0 = np.clip(k0 - int(ind_min_f), 0, int(n_layers))
    k1 = np.clip(k1 - int(ind_min_f), 0, int(n_layers))
    return k0, np.maximum(k1, k0)


def _valve_data_array(acs):
    """The run's DATA array off ``acs``, or None.

    ``acs.input_data_residual_array`` is ``general_info.input_data_residual_array``
    (set by ``setup_acs``): a DataResidualArray -> ``.data_res_arr`` (a
    DomainBase, whose own ``data_res_arr`` is itself) -> ``.arr``, the chain
    ``residual_snapshot`` reads. A bare array is taken as is. Used by
    ``GBSpecialBase._window_data_lls`` for the valve's band gain.

    Args:
        acs (AnalysisContainerArray): The run's analysis containers.

    Returns:
        xp.ndarray or None: The data array, or ``None`` when ``acs`` has no
        ``input_data_residual_array``.
    """
    holder = getattr(acs, "input_data_residual_array", None)
    if holder is None:
        return None
    dom = getattr(holder, "data_res_arr", holder)
    return getattr(dom, "arr", dom)


def _drop_shut_specials(specials, shut_w, nwalkers, xp):
    """Remove cells whose (walker, band) is level-3 SHUT. ``(kept, n)``.

    ⚠ KEYED ON THE SPECIAL, which is the CELL IDENTITY the scheduler
    actually works in, not on a row's ``band_inds``. That distinction is
    the whole point: the subset filter at the RJ path tests each ROW's
    band, and a dead (birth-reserve) row's band need not be the band the
    cell it stages ends up being -- which is why the subset filter left
    rj_warm_search staging ~904 cells per unit and rj_fstat_search
    ~1863, against in_model's 52, with 37911 occupied cells inside shut
    pairs at row 32 of job 663. Filtering the CELL LIST cannot be wrong
    about which band a cell is in, because the band is IN the key.

    ⚠ THIS IS THE ONE CHOKE POINT. ``BandScheduler`` is constructed
    exactly once, from ``_sched_specials``, and ``cell_specials`` is
    assigned exactly once from that input -- so every later cell
    (``advance``/refill, the all-rung swap tables built from picked
    rows) descends from this list. The invariant to hold is "no staged
    cell, on any move, has a shut (walker, band)", not "this builder
    filters".

    The 2026-09-28 pick mask stays as belt-and-braces: it gates
    ``eligible`` AFTER the scheduler exists, so it never prevented
    staging -- only picking. That is why in_model got cheaper (its
    pick-driven work vanished) while buffer_build / cell_ll /
    unit_open_close on shut cells did not.

    Called through ``GBSpecialBase._staged_specials`` (search mode, with the
    per-walker valve on). Any exception is logged and the list is returned
    unfiltered (staging never breaks on it).

    Args:
        specials (xp.ndarray or None): Packed cell labels (``pack_special_index``).
        shut_w (xp.ndarray or None): ``(nwalkers, num_bands)`` bool shut mask.
        nwalkers (int): Walkers (needed to unpack the labels).
        xp (module): Array module.

    Returns:
        tuple: ``(kept_specials, n_dropped)``; ``(specials, 0)`` when nothing is shut.
    """
    if shut_w is None or specials is None:
        return specials, 0
    try:
        if not bool(xp.asarray(shut_w).any()):
            return specials, 0
        _t, _w, _b = unpack_special_index(specials, int(nwalkers))
        _sd = xp.asarray(shut_w)
        keep = ~_sd[_w, _b]
        n = int((~keep).sum())
        return (specials[keep], n) if n else (specials, 0)
    except Exception as e:          # noqa: BLE001 -- never break staging
        logger.warning(
            "[GB_STAGE] shut-cell staging filter unavailable (%r); shut "
            "pairs WILL be staged this unit.", e)
        return specials, 0


class _InModelGroupState:
    """Per-``(walker, band)`` convergence for ONE in-model proposal GROUP.

    USER SPEC 2026-09-24: *"I want to run it until each (band, walker)'s
    cold-chain logL has converged. I want the logL of the whole sub-band
    tracked for each (band, walker). When that logL converges, shutoff that
    band, walker ... this shutoff is within one proposal, whereas the other
    shutoff being worked on is per recipe stage."*

    THREE CONVERGENCE SCOPES EXIST AND THEY ARE EASY TO CONFUSE:

    ======  =========================  ====================  ==================
    unit    statistic                  clock                 lifetime
    ======  =========================  ====================  ==================
    row     accepted ``delta_ll``      one in-model REPEAT   one repeat block,
            (:class:`_InModelConvergeState`)                 newborns only
    (w, b)  sub-band COLD-CHAIN logL   one in-model PASS     one in-model
            (THIS class)                                     proposal GROUP
    (w, b)  sub-band COLD-CHAIN logL   one sampler ITER      one recipe stage
            (``band_shutoff_w_*``, peer session)
    ======  =========================  ====================  ==================

    ⚠ The third scope moved from a converged LEAF COUNT to a converged logL
    (user, 2026-09-24), so scopes 2 and 3 now differ ONLY in clock and
    lifetime -- same unit, same statistic. That makes them very easy to
    mistake for each other in a log or a traceback, which is why everything
    here carries an explicit ``group`` infix (``GB_INMODEL_GROUP_*``,
    ``_group_shutoff_wb``, ``[GB_IMGROUP]``) against the stage-scoped
    ``_w`` family. If the two rules are ever unified, this class is the one
    with the finer clock and the shorter lifetime.

    **The statistic is free.** Do NOT measure the sub-band likelihood: that
    is ``_cap_stats_local``'s full residual reduction, and it would be paid
    once per pass. ``run_proposal`` already returns ``ll_change_log`` with
    shape ``(ntemps, nwalkers, num_bands)`` -- the total ACCEPTED
    ``delta_ll`` per cell for that pass. Row 0 is the COLD rung, so
    ``ll_change_log[0]`` IS the per-``(walker, band)`` cold-chain logL change
    of the pass, already computed, and summing it across passes is that
    sub-band's cold logL trajectory up to an additive constant.

    It is also reference-invariant for the same reason the per-row gain is:
    an absolute sub-band likelihood carries the sig-het offset (1-17 lnL
    cold) and is re-anchored mid-block, which would inject a step far above
    the threshold into the very quantity being tested. A sum of accepted
    deltas carries none of it.

    The rule is the ring-buffer form, per ``(walker, band)``::

        G     = running sum over passes of ll_change_log[0, w, b]
        best  = max(best, G)
        shut when  passes >= W  and  best - best_at(passes - W) <= thresh

    ⚠ THE THRESHOLD IS PER SUB-BAND, NOT PER SOURCE, so time-to-converge
    scales with occupancy: a band holding 50 sources each gaining 0.1 posts
    5.0 and keeps running, while a band holding 2 cannot clear 4.0 even
    while both climb. ``scale="per_source"`` divides the band's gain by its
    live cold source count before the test, making the threshold a per-source
    rate instead. Default ``"flat"`` (the literal reading of the spec); both
    numbers are logged every pass so the choice can be made from data.

    Built fresh per propose by ``GBSpecialBase._group_state_or_none`` for the
    PURE in-model moves (``in_model``, ``in_model_fstat``, ``in_model_removal``)
    when ``GB_INMODEL_GROUP=1`` (v9) and the move is not PE-named. v9 values:
    ``GB_INMODEL_GROUP_ITERS=3`` (``gb_search_2``: 1), ``GB_INMODEL_GROUP_DLL=4.0``,
    ``GB_INMODEL_GROUP_MAX_PASSES=1000``, ``GB_INMODEL_GROUP_SCALE=flat``.
    Imported by the launcher preflight.

    Args:
        window (int): Patience window ``W`` in passes.
        thresh (float): Gain threshold over the window (lnL).
        max_passes (int): Pass ceiling for the group (read by the caller).
        scale (str): ``"flat"`` (default) or ``"per_source"``.

    Attributes:
        passes (int): Passes folded so far.
        shut (xp.ndarray or None): ``(nwalkers, num_bands)`` bool, pairs retired.
        shut_at (xp.ndarray or None): ``(nwalkers, num_bands)`` int64, pass index
            (1-based) at which each pair shut.
        occupied (xp.ndarray or None): ``(nwalkers, num_bands)`` bool, last census.
        occ_count (xp.ndarray or None): ``(nwalkers, num_bands)`` live cold counts.
        static_shut (int): Pairs shut by the one-pass fast path on the last
            :meth:`update` (set there).
    """

    def __init__(self, window, thresh, max_passes, scale="flat"):
        self.window = int(window)
        self.thresh = float(thresh)
        self.max_passes = int(max_passes)
        self.scale = str(scale)
        self.passes = 0
        self._best = None      # (nwalkers, num_bands) running max of G
        self._ring = None      # (window, nwalkers, num_bands)
        self._gain = None      # (nwalkers, num_bands) cumulative cold gain
        self.shut = None       # (nwalkers, num_bands) bool
        self.shut_at = None    # (nwalkers, num_bands) pass index it shut
        self.occupied = None   # (nwalkers, num_bands) bool, last census
        self.occ_count = None  # (nwalkers, num_bands) live cold counts

    def _alloc(self, xp, shape):
        """Allocate the per-pair arrays at ``shape`` on the first :meth:`update`."""
        self._best = xp.full(shape, -xp.inf)
        self._ring = xp.full((self.window,) + tuple(shape), -xp.inf)
        self._gain = xp.zeros(shape)
        self.shut = xp.zeros(shape, dtype=bool)
        self.shut_at = xp.zeros(shape, dtype=xp.int64)

    def update(self, xp, cold_delta, occ_count, all_temp_delta=None):
        """Fold one pass in. Returns the number of NEWLY shut pairs.

        ``cold_delta`` is ``ll_change_log[0]`` for the pass (nwalkers,
        num_bands). ``occ_count`` is the live COLD SOURCE COUNT per pair --
        a count, not a mask, because ``scale="per_source"`` divides by it
        (an early version took the mask and silently divided by 1.0, which
        made the two scales identical; ``test_per_source_scaling_removes_
        that_asymmetry`` pins it).

        An UNOCCUPIED pair is shut immediately and permanently -- it has
        nothing to converge, and leaving it open would hold the group open
        forever (the same trap the peer's stage-scoped valve documents for
        empty pairs, resolved here in the opposite direction because this
        group must terminate inside one propose).

        ``all_temp_delta`` (user ruling 2026-09-26) is the WHOLE
        ``ll_change_log`` for the pass, ``(ntemps, nwalkers, num_bands)``,
        and arms a ONE-PASS fast path: *"track the max logL of a
        band-walker set over all temperatures. If it is the same at the
        beginning of the in-model-only move and the end of 1 iteration,
        then that one gets shut off. Otherwise we use 2 to shut off."*

        THE TEST IS ON THE MAX, NOT ON THE ACTIVITY. Per ``(walker, band)``
        the running gain is tracked on EVERY rung and the pair's statistic
        is the maximum of those across the ladder -- its best rung. If that
        maximum does not reach a new high over the pass, the column's best
        configuration did not improve anywhere and the pair retires at pass
        1 instead of waiting out the window.

        ⚠ A pair may be BUSY and still retire: *"It can have delta_ll, but
        over the course of the 1 iteration beginning to end, the max logL
        did not adjust at all."* Accepted moves that shuffle a cell without
        lifting its best rung are exactly the churn this is meant to stop
        paying for. An earlier draft tested ``delta_ll == 0 everywhere``,
        which only caught the completely dead pairs and missed that case.

        This is the same ``best = max(best, ...)`` idiom the windowed rule
        uses, over the ladder instead of the cold rung alone and with a
        window of one pass.

        WHY THIS MATTERS: the window is a FLOOR. Passes 1..W shut nothing
        because a pair needs W passes of history before the ring test can
        fire, and on job 634 those warm-up passes were 62.6% of ALL pure
        in-model work across the three slots (each runs its own group
        state, so the warm-up is paid once PER SLOT). This is the only
        exit that does not have to pay the floor.

        ⚠ It is deliberately EXACT zero, not a tolerance. The statistic is
        a sum of ACCEPTED deltas, so zero means no proposal was accepted
        anywhere in the column; a tolerance would instead retire pairs that
        ARE moving, just slowly, which is precisely what the windowed rule
        exists to judge. Exact-zero cancellation across all rungs is not a
        real failure mode for float sums of independent accepts.

        ⚠ It can only shut a pair EARLIER, never later, and only when
        nothing moved -- so it cannot change which pairs eventually
        converge, only when the dead ones stop being swept.

        Args:
            xp (module): Array module.
            cold_delta (xp.ndarray): ``(nwalkers, num_bands)`` cold-rung accepted
                ``delta_ll`` of the pass.
            occ_count (xp.ndarray): ``(nwalkers, num_bands)`` live cold counts.
            all_temp_delta (xp.ndarray, optional): ``(ntemps, nwalkers, num_bands)``;
                arms the one-pass fast path (first pass only).

        Returns:
            int: Pairs newly shut by this pass.
        """
        if self._best is None:
            self._alloc(xp, tuple(cold_delta.shape))
            self._gain_all = None      # (ntemps, nw, nb), lazily sized
            self._max_best = None      # (nw, nb) running max over the ladder
        occupied = occ_count > 0
        self.occupied = occupied
        self.occ_count = occ_count
        self._gain = self._gain + cold_delta
        if self.scale == "per_source":
            n = xp.maximum(occ_count.astype(self._gain.dtype), 1.0)
            stat = self._gain / n
        else:
            stat = self._gain
        self._best = xp.maximum(self._best, stat)
        slot = self.passes % self.window
        old = self._ring[slot].copy()
        self._ring[slot] = self._best
        was = self.shut
        flat = (self.passes >= self.window) & (
            (self._best - old) <= self.thresh)
        # ONE-PASS fast path for a pair that moved NOWHERE in the ladder.
        # Counted separately so the log can say how much of the shutoff
        # came from here rather than from the windowed rule.
        self.static_shut = 0
        if all_temp_delta is not None:
            _atd = xp.asarray(all_temp_delta)
            if self._gain_all is None:
                self._gain_all = xp.zeros_like(_atd)
                self._max_best = xp.zeros_like(self._gain_all[0])
            self._gain_all = self._gain_all + _atd
            _m_new = self._gain_all.max(axis=0)
            _improved = _m_new > self._max_best
            self._max_best = xp.maximum(self._max_best, _m_new)
            if self.passes == 0:
                _static = (~_improved) & occupied
                self.static_shut = int(xp.count_nonzero(_static & ~self.shut))
                flat = flat | _static
        self.shut = self.shut | flat | (~occupied)
        self.shut_at = xp.where(self.shut & ~was, self.passes + 1,
                                self.shut_at)
        self.passes += 1
        return int(xp.count_nonzero(self.shut & ~was))

    def all_shut(self, xp):
        """Return True when every pair is shut (False before the first update)."""
        return bool(xp.all(self.shut)) if self.shut is not None else False

    def census(self, xp):
        """``(n_shut, n_open, n_occupied_open)`` -- host ints for the log."""
        if self.shut is None:
            return 0, 0, 0
        n_shut = int(xp.count_nonzero(self.shut))
        n_open = int(self.shut.size) - n_shut
        n_occ_open = int(xp.count_nonzero(~self.shut & self.occupied))
        return n_shut, n_open, n_occ_open


class SearchControlMixin:
    """When a band is finished, and what it may still do."""

    def _staged_specials(self, specials, nwalkers):
        """The cell list the scheduler is built from, shut pairs removed.

        ⚠ ``nwalkers`` COMES FROM THE SORTER, NOT FROM THE MOVE. It is
        the value ``pack_special_index`` packed these specials with, and
        under the walker-block layout the move's own count can differ.
        Taking ``self.nwalkers`` happens to
        agree on a rank today (both are the block width B), but a
        mismatch would decode every special to the wrong (walker, band)
        and the blanket ``except`` in ``_drop_shut_specials`` would turn
        that into a logged "shut pairs WILL be staged this unit" -- the
        silent-no-op shape this run has hit four times in one day.

        LEVEL-3 SHUT CELLS ARE NEVER STAGED (user ruling 2026-09-28: a
        shut pair "runs NOTHING"). A METHOD, not an inline block, so the
        behaviour is testable on its own -- an inline ``if`` here was
        disabled by a one-word mutation and every test still passed,
        because they exercised the helper and the source text rather
        than this step.

        Search mode only; outside it the valve does not exist and this
        is the identity.

        The pairs that :meth:`_run_group_passes` has shut in THIS proposal
        are not staged either. Their rows are not picked, so their cells
        would never finish and would hold their slots until the unit ends:
        with more cells than slots the open pairs behind them got no turn.

        Args:
            specials (xp.ndarray): Packed cell labels.
            nwalkers (int): The sorter's walker count (the packing width).

        Returns:
            xp.ndarray: ``specials`` without the cells of shut ``(walker, band)``
            pairs (the move's ``_rj_band_shutoff_w`` and ``_group_shutoff_wb``).
        """
        specials, _ = _drop_shut_specials(
            specials, getattr(self, "_group_shutoff_wb", None),
            nwalkers, self.xp)
        if not getattr(self, "search_mode", False):
            return specials
        out, n = _drop_shut_specials(
            specials, getattr(self, "_rj_band_shutoff_w", None),
            nwalkers, self.xp)
        if n:
            logger.info(
                "[GB_STAGE %s] %d cell(s) in shut pairs excluded from "
                "staging (%d staged)", self.name, n, int(len(out)))
        return out

    def _band_shutoff_enabled(self) -> bool:
        """High-frequency band birth shutoff: is it on for this move?

        USER KEY CHANGE 2026-08-15: the criterion is OCCUPANCY, not
        acceptance (the acceptance version never fired — hot-chain churn
        kept every band's accept tally nonzero). See
        :meth:`_update_band_shutoff` for the occupancy rules. Bands with
        LOWER edge above ``GB_RJ_BAND_SHUTOFF_FMIN_MHZ`` (default 10 mHz
        — no confusion noise up there, so a real source shows full SNR
        from the first iteration) are eligible. A shut-off band is FROZEN
        FOR RJ AT EVERY TEMPERATURE — no births AND no deaths, alive rows
        and dead rows alike (user ruling 2026-08-28, reversing the
        earlier births-only rule; the enforcement block in
        ``run_proposal`` is the authority). In-model repeats are not
        gated, but a qualifying band is empty by construction, so there
        is nothing resident to repeat on. Tempering swaps continue unless
        ``GB_TEMPER_SKIP_SHUTOFF_BANDS=1``.
        ``GB_RJ_BAND_SHUTOFF_SCOPE``: "search" (default) = only
        moves with "search" in their name; "all" = every fstat birth
        move; "off" = disabled. Exactly ONE enabled move should exist
        per stage (the fstat birth move) — a second would double-count
        iterations. 6-mo TODO: reassess search+pe vs search-only.
        Counters persist through restarts via the stored band record
        (see :meth:`_update_band_shutoff`); only an unstored process
        re-earns from scratch. In v9 (``GB_RJ_BAND_SHUTOFF_SCOPE=search``) it is
        True only on ``rj_fstat_search``, the designated (``leaf_cap_update``)
        search RJ move.

        Returns:
            bool: Whether this move ticks and enforces the per-band valve.
        """
        # DESIGNATION: ``leaf_cap_update`` marks the single per-iteration
        # designated GB move (it is True in exactly one place, the base
        # ``gb_move_kwargs`` in recipe.py, and every other move overrides
        # it to False), which is precisely the "exactly ONE enabled move
        # per stage" this valve requires.
        #
        # ⚠ DO NOT gate this on ``rj_fstat_dist_birth`` again. It was the
        # discriminator until 2026-09-08 and it silently disabled the
        # whole valve: that flag follows ``GB_RJ_FSTAT_DIST_BIRTH``, a
        # knob about how amplitude/distance are drawn AT BIRTH, and every
        # v8 production script exports it as 0. With it falsy this method
        # returned False on every move, so ``_update_band_shutoff`` was
        # never ticked, the streaks never accumulated, and NOTHING was
        # logged — the tick's guard only logs when the tick RAISES, and
        # it never got that far. Measured on job 465 at iteration 80,
        # 646 of 688 eligible bands were empty in every walker with
        # all-walker-zero streaks >= 20 against a threshold of 5: the
        # criterion was amply satisfied the entire time. Two unrelated
        # features must not share one gate.
        if (not self.is_rj_prop or self.rj_removal_only or self.rj_replace
                or not getattr(self, "leaf_cap_update", False)):
            return False
        scope = os.environ.get("GB_RJ_BAND_SHUTOFF_SCOPE", "search")
        if scope == "off":
            return False
        if scope == "search" and "search" not in self.name:
            return False
        return True

    def _band_shutoff_reset_iters(self) -> int:
        """Iterations between revival CHECKS
        (``GB_RJ_BAND_SHUTOFF_RESET_ITERS``, default 10; ``0`` disables).

        USER RULING 2026-09-27, superseding the 2026-08-28 pair of
        triggers. A shut-off band is reconsidered every N iterations, and
        then ONLY IF THE NOISE HAS MOVED -- see
        :meth:`_band_shutoff_noise_changed`. The reasoning is that the one
        thing which can make a band that has held nothing for N iterations
        suddenly worth proposing into again is a change in what
        "detectable" means there, and that is the noise + foreground
        model. With the noise fixed, reviving buys nothing and costs a
        full re-earn of the shutoff window across every high-frequency
        band.

        WHAT THIS REPLACES, and why. The old policy had TWO triggers: this
        counter (default 100) and a revive on every new F-stat epoch
        (:meth:`_band_shutoff_epoch_sync`). Measured on 6mo v9 job 650
        (2026-09-27): once the F-stat refit cadence started firing every
        iteration, the epoch trigger revived the valve every iteration, so
        the 5-iteration streak could never complete again -- 648 bands
        went births-OFF at 06:30, held to 13:48, and were then reopened
        permanently, with the status line reading "1/100 iters since
        revive" forever after. A valve that resets faster than it can arm
        is not a valve. The epoch trigger is now OFF by default
        (``GB_RJ_BAND_SHUTOFF_EPOCH_REVIVE=1`` restores it). The v9 launchers
        export ``GB_RJ_BAND_SHUTOFF_RESET_ITERS=10``.

        Returns:
            int: The check interval (``>= 0``; 10 on an unparseable value).
        """
        try:
            n = int(os.environ.get("GB_RJ_BAND_SHUTOFF_RESET_ITERS", "10"))
        except ValueError:
            return 10
        return max(0, n)

    @staticmethod
    def _band_shutoff_epoch_revive_on() -> bool:
        """Is the legacy "revive on every new F-stat epoch" trigger armed?

        Default OFF (user ruling 2026-09-27). See
        :meth:`_band_shutoff_reset_iters` for the measurement that
        retired it. Unset in the v9 launchers.

        Returns:
            bool: True unless ``GB_RJ_BAND_SHUTOFF_EPOCH_REVIVE`` is ``0`` / ``""`` / ``no``.
        """
        return os.environ.get(
            "GB_RJ_BAND_SHUTOFF_EPOCH_REVIVE", "0") not in ("0", "", "no")

    def _band_shutoff_noise_tol(self) -> float:
        """Fractional noise change that counts as "the noise is moving".

        ``GB_RJ_BAND_SHUTOFF_NOISE_TOL``, default 1e-3 (0.1%). Compared
        against the largest RELATIVE move of any cold-chain instrument or
        foreground parameter since the last revival check. Unset in v9.

        Returns:
            float: ``abs`` of the knob (1e-3 on an unparseable value).
        """
        try:
            return abs(float(os.environ.get(
                "GB_RJ_BAND_SHUTOFF_NOISE_TOL", "1e-3")))
        except ValueError:
            return 1e-3

    @staticmethod
    def _band_shutoff_noise_fingerprint(state):
        """Cold-chain instrument + foreground parameters as one flat vector.

        ``None`` when the state carries neither branch -- a GB-only
        harness or a unit test -- in which case the caller must not claim
        the noise is fixed, because it has no way to know.

        Reads the COLD row of every walker (``coords[0]``), so a change in
        any walker's noise counts. The band-shutoff question is
        "could a source here be detectable now", and that is answered
        against whichever noise realisation the walker carries.

        Args:
            state (GFState): The global-fit state (``branches_coords`` is read).

        Returns:
            np.ndarray or None: Concatenated cold-row ``psd`` then ``galfor`` coords.
        """
        parts = []
        for name in ("psd", "galfor"):
            try:
                arr = state.branches_coords[name]
            except (AttributeError, KeyError, TypeError):
                continue
            if arr is None:
                continue
            a = np.asarray(_to_numpy(arr), dtype=float)
            if a.size:
                parts.append(a[0].reshape(-1))     # cold rung, all walkers
        if not parts:
            return None
        return np.concatenate(parts)

    def _band_shutoff_noise_changed(self, state):
        """``(changed, max_rel)`` against the last recorded fingerprint.

        The reference is refreshed on every CHECK, not only on every
        revival: the question this answers is "has the noise moved since
        the last time we asked", and asking it against a reference that
        only advances on revival would let a slow drift accumulate
        silently until it crossed the tolerance in one step.

        ``changed`` is True when the fingerprint is unavailable or its
        shape moved (both mean "cannot prove the noise is fixed", and the
        permissive direction is to revive -- a band wrongly reopened costs
        proposals, a band wrongly held shut costs sources). In v9 the noise
        is pinned except during ``gb_search_2``'s cycle-end noise search, so
        revivals happen only while the noise moves.

        Args:
            state (GFState): The global-fit state.

        Returns:
            tuple[bool, float]: ``(changed, max_rel)``; ``max_rel`` is NaN when
            there is no comparable baseline.
        """
        cur = self._band_shutoff_noise_fingerprint(state)
        d = self.__dict__
        ref = d.get("_band_shutoff_noise_ref")
        if cur is None:
            return True, float("nan")
        d["_band_shutoff_noise_ref"] = cur
        if ref is None or np.shape(ref) != np.shape(cur):
            # No usable baseline. A shape change means the ladder or the
            # branch set moved, which we cannot interpret -- revive, the
            # permissive direction. A genuinely absent baseline should not
            # happen, because :meth:`_band_shutoff_noise_observe` seeds it
            # on the first iteration the valve runs; if it somehow did,
            # treating it as "no change" would suppress the first real
            # revival for a whole period.
            return ref is not None, float("nan")
        denom = np.maximum(np.abs(ref), 1e-300)
        rel = float(np.max(np.abs(cur - ref) / denom))
        return rel > self._band_shutoff_noise_tol(), rel

    def _band_shutoff_noise_observe(self, state) -> None:
        """Seed the noise baseline on the first iteration, then leave it.

        Called EVERY iteration; does nothing once a baseline exists. The
        baseline then advances only at a revival CHECK, so each check
        compares the noise now against the noise at the previous check --
        a full period of drift, which is the quantity the policy is about.

        Seeding here rather than at the first check is what stops the
        first check of a process being a guaranteed no-op: without it the
        valve would be unable to revive for its first
        ``GB_RJ_BAND_SHUTOFF_RESET_ITERS`` iterations no matter how fast
        the noise was moving.

        Args:
            state (GFState): The global-fit state.
        """
        if self.__dict__.get("_band_shutoff_noise_ref") is None:
            fp = self._band_shutoff_noise_fingerprint(state)
            if fp is not None:
                self.__dict__["_band_shutoff_noise_ref"] = fp

    def _band_shutoff_iters(self) -> int:
        """Consecutive ZERO-occupancy iterations required to shut a band off.

        ``GB_RJ_BAND_SHUTOFF_ITERS`` (default 2). It is a COUNT, not an
        absolute iteration index: the band shuts off ON the Nth consecutive
        iteration at zero cold-chain occupancy, and any occupancy >= 1
        resets the count to zero. ``0`` or any negative value DISABLES the
        valve entirely (and releases anything already shut off).

        DEFAULT 5 -> 2 (user ruling 2026-09-27). The 5 was sized when the
        progressive leaf CAP was the thing being waited on: a band could
        be empty simply because its cap had not yet ramped, so the window
        had to outlast the ramp. There are no caps in this schedule, so an
        empty band is empty on the evidence, and two consecutive
        zero-occupancy iterations are enough to say so. Shorter also
        matters because the window is now competing with a revival check
        every 10 iterations rather than every 100.

        Legacy name ``GB_RJ_BAND_SHUTOFF_AFTER`` is still honoured, with a
        one-time warning. A hard rename would be silently destructive here:
        an unrecognised environment variable is simply ignored, so an old
        runbook exporting the legacy name would quietly fall back to the
        default instead of failing -- the exact downgrade the repo's
        ENV_ALIASES policy exists to prevent. The v9 launchers export
        ``GB_RJ_BAND_SHUTOFF_ITERS=2``.

        Returns:
            int: The streak length (``<= 0`` disables the valve).
        """
        v = os.environ.get("GB_RJ_BAND_SHUTOFF_ITERS")
        if v is None:
            v = os.environ.get("GB_RJ_BAND_SHUTOFF_AFTER")
            if v is not None and not getattr(
                    self, "_band_shutoff_legacy_warned", False):
                self._band_shutoff_legacy_warned = True
                logger.warning(
                    "%s: GB_RJ_BAND_SHUTOFF_AFTER is the legacy name for "
                    "GB_RJ_BAND_SHUTOFF_ITERS and is still honoured "
                    "(value %s); please rename it in the submit script.",
                    self.name, v)
        try:
            return int(v) if v is not None else 2
        except ValueError:
            logger.warning(
                "%s: GB_RJ_BAND_SHUTOFF_ITERS=%r is not an integer; "
                "using the default 2.", self.name, v)
            return 2

    def _band_shutoff_revive(self, reason: str) -> int:
        """Clear the shut-off set + occupancy streaks -> #bands revived.

        USER RULING 2026-08-28, replacing the previous "shutoff is
        PERMANENT for the process" semantics. A shut-off band is a
        statement about evidence ("the cold chain kept this band barren
        under the grid and noise model in force at the time"), not a
        permanent property of the band, so when that evidence goes stale
        the OFF flag has to go with it.

        The triggers live in :meth:`_band_shutoff_epoch_sync` (a new
        F-stat epoch; off by default since 2026-09-27) and
        :meth:`_update_band_shutoff` (every ``GB_RJ_BAND_SHUTOFF_RESET_ITERS``
        iterations, only if the noise moved); the recipe also calls it at a
        stage entry with ``reset_valves``. This method is the shared effect and is deliberately
        ALL-OR-NOTHING: the streaks of bands that were still ON are
        cleared too, because they were accumulated against the same stale
        evidence.

        NOTE the ``_band_occ_last`` reset to -1 rather than to 0: it is
        the "occupancy at the previous update" memory, and the streak
        rule only counts an iteration whose occupancy is UNCHANGED.
        Leaving a stale value there would let the very next update score
        an "unchanged" step against a value measured under the old
        epoch -- the exact evidence this revival is throwing away. -1 is
        unreachable for an occupancy count, so the next update always
        starts a fresh streak at 1.

        Safe before any shutoff state exists (a move whose first propose
        has not run yet, or one for which the valve is disabled): every
        array is looked up through ``__dict__`` and a missing one is
        skipped, with no log line emitted.

        The log prefix is deliberately NOT ``[GB_BAND_SHUTOFF ...]``:
        the monitor's cap-plot overlay parses that prefix
        (``\\[GB_BAND_SHUTOFF[^\\]]*\\] band (\\d+)``) to paint band rows
        red, so a revival must not read to it as one more shutoff.

        Args:
            reason (str): Quoted in the ``[GB_BAND_REVIVE <move>]`` line.

        Returns:
            int: Number of bands whose births came back on.
        """
        d = self.__dict__
        shut = d.get("_rj_band_shutoff")
        streak = d.get("_band_occ_streak")
        last = d.get("_band_occ_last")
        d["_band_shutoff_since_revive"] = 0
        if shut is None and streak is None and last is None:
            # Nothing has ever been shut off on this move -- no-op, and
            # in particular no log line (every fstat move calls the epoch
            # hook, only the designated one carries shutoff state).
            return 0
        revived = [] if shut is None else [int(b) for b in np.where(shut)[0]]
        n = len(revived)
        if shut is not None:
            shut[:] = False
        if streak is not None:
            streak[:] = 0
        if last is not None:
            last[:] = -1
        txt = ""
        if revived:
            edges = getattr(self, "band_edges", None)
            if edges is not None:
                edges = _to_numpy(edges)
                shown = revived[:12]
                txt = " [" + ", ".join(
                    f"{b} ({edges[b] * 1e3:.3f}-{edges[b + 1] * 1e3:.3f} mHz)"
                    for b in shown
                ) + ("" if len(shown) == n
                     else f", +{n - len(shown)} more") + "]"
            else:
                txt = " " + str(revived[:12])
        logger.info(
            "[GB_BAND_REVIVE %s] %s -- %d band(s) births back ON%s; "
            "occupancy streaks reset (0 bands off)",
            self.name, reason, n, txt)
        return n

    def _band_shutoff_epoch_sync(self) -> int:
        """Revive when the F-stat EPOCH this move runs under has advanced.

        HOOK-POINT RATIONALE (user ruling 2026-08-28). The trigger is
        "the epoch in force now differs from the one the shut-off
        evidence was gathered under", NOT "a fit function was called".
        ``_fstat_epoch`` is adopted from three separate places --
        a genuine refit and a complete-epoch load from disk (both land in
        ``GBSpecialRJFStatGridMove._install``) and the cross-move
        registry reuse in its ``setup`` -- while a RESUMED mid-fit epoch
        deliberately keeps its old number and a "skip" decision does not
        touch it at all. Comparing against the epoch stored at the last
        revival covers all of that with one rule.

        It CANNOT double-fire for one epoch: the stored epoch is advanced
        BEFORE the revival runs, so any second call at the same epoch --
        another adoption site, the once-per-iteration poll in
        :meth:`_update_band_shutoff`, or a re-``setup`` that re-adopts an
        unchanged epoch -- compares equal and returns 0.

        ⚠ OFF BY DEFAULT SINCE 2026-09-27. The gate lives HERE rather than
        at the three call sites so a future fourth site cannot reinstate
        the trigger by accident. With the F-stat refit firing every
        iteration this revived the valve every iteration and the shutoff
        window could never complete -- see
        :meth:`_band_shutoff_reset_iters` for the measurement. The epoch
        still advances (the bookkeeping below is unconditional) so that
        turning the trigger back on mid-run cannot fire a spurious
        revival for an epoch that was adopted while it was off.

        Returns:
            int: Bands revived (always 0 with the trigger off, the v9 setting).
        """
        d = self.__dict__
        epoch = d.get("_fstat_epoch")
        if not self._band_shutoff_epoch_revive_on():
            d["_band_shutoff_epoch"] = epoch
            d.setdefault("_band_shutoff_since_revive", 0)
            return 0
        if "_band_shutoff_epoch" not in d:
            # First observation on this move. Nothing can have been shut
            # off under an EARLIER epoch, so adopt silently -- reviving
            # here would only emit a no-op line at every process start.
            d["_band_shutoff_epoch"] = epoch
            d.setdefault("_band_shutoff_since_revive", 0)
            return 0
        if epoch == d["_band_shutoff_epoch"]:
            return 0
        d["_band_shutoff_epoch"] = epoch
        return self._band_shutoff_revive(f"new F-stat epoch {epoch}")

    def _band_shutoff_band_info(self, state):
        """The GB sub-state's ``band_info`` dict, or None.

        None means "no persistence channel on this call" -- a move without
        a tempered sub-state (simple-API branches) or a direct unit-test
        call. The valve then behaves exactly as it did before persistence
        existed: in-memory counters for the life of the process.

        Args:
            state (GFState or None): The global-fit state.

        Returns:
            dict or None: The ``band_info`` of this move's branch sub-state.
        """
        if state is None:
            return None
        sub = (getattr(state, "sub_states", None) or {}).get(self.branch_name)
        bi = getattr(sub, "band_info", None)
        return bi if isinstance(bi, dict) else None

    def _band_shutoff_restore(self, bi) -> str:
        """Adopt the persisted valve record. Returns the origin token.

        Copies OUT of ``band_info`` rather than aliasing it: the update
        rebinds ``_band_occ_streak`` with ``np.where``, so an alias would
        silently stop tracking after the first tick.

        Args:
            bi (dict): The GB ``band_info`` (missing fields are created by
                :func:`~lisatools.globalfit.state.ensure_band_shutoff_fields`).

        Returns:
            str: The origin token ``ensure_band_shutoff_fields`` returns.
        """
        origin = ensure_band_shutoff_fields(bi, self.num_bands)
        self._band_occ_streak = np.array(bi["band_occ_streak"], dtype=np.int64)
        self._band_occ_last = np.array(bi["band_occ_last"], dtype=np.int64)
        self._rj_band_shutoff = np.array(bi["band_rj_shutoff"], dtype=bool)
        d = self.__dict__
        d["_band_shutoff_since_revive"] = int(bi["band_shutoff_since_revive"][0])
        ep = int(bi["band_shutoff_epoch"][0])
        if ep != BAND_SHUTOFF_EPOCH_UNSET:
            # Adopt the epoch the evidence was gathered under, so an epoch
            # that advanced WHILE THIS PROCESS WAS DOWN still triggers the
            # revival on the first tick back. Left unset when the store has
            # none, in which case the epoch hook adopts silently.
            d["_band_shutoff_epoch"] = ep
        return origin

    def _band_shutoff_adopt(self, state) -> bool:
        """Adopt the persisted valve record ONCE per process; True if this
        call did.

        The once-per-process guard (``_band_shutoff_loaded``) is shared by
        both call sites, whichever runs first: the designated move's
        propose-START adopt (:meth:`_band_shutoff_adopt_early`) and the
        propose-END tick (:meth:`_update_band_shutoff`). A ``state`` with no
        GB ``band_info`` (no persistence channel) adopts nothing and leaves
        the guard unset.

        Args:
            state (GFState or None): The global-fit state.

        Returns:
            bool: True when this call restored the record.
        """
        bi = self._band_shutoff_band_info(state)
        if bi is None or getattr(self, "_band_shutoff_loaded", False):
            return False
        self._band_shutoff_loaded = True
        origin = self._band_shutoff_restore(bi)
        self._band_shutoff_origin = origin
        if origin.startswith("reset"):
            logger.warning(
                "[GB_BAND_SHUTOFF %s] persisted valve state NOT restored "
                "(%s); the clock restarts from zero. Bands must re-earn "
                "their shutoff over a full window.", self.name, origin)
        elif origin == "restored":
            logger.info(
                "[GB_BAND_SHUTOFF %s] valve state restored from the "
                "store: %d band(s) already off, %d mid-streak, %d "
                "iters since the last revival", self.name,
                int(self._rj_band_shutoff.sum()),
                int((self._band_occ_streak > 0).sum()),
                int(self.__dict__.get("_band_shutoff_since_revive", 0)))
        return True

    def _band_shutoff_adopt_early(self, state) -> bool:
        """Adopt the persisted valve at propose START; True if this call did.

        WHY. The record was adopted only by the propose-END tick, so the
        first propose of every process read no valve: the RJ subset filter
        froze nothing and the orchestrator head shipped that empty table to
        every compute rank -- one full-width RJ propose per relaunch in the
        search stages (the 6mo log: 648 bands off / 743 mid-streak, restored
        only at propose end).

        Gated like the valve itself. Only the move whose filter and tick are
        live (:meth:`_band_shutoff_enabled`, the designated one) adopts, so
        no other move adopts or ships a valve it does not own. Not with the
        valve disabled (``GB_RJ_BAND_SHUTOFF_ITERS <= 0``): the first
        propose then freezes nothing, as before, and the tick adopts the
        record only to persist its release.

        Both propose bodies call it BEFORE ``setup()``: an F-stat epoch
        installed there runs :meth:`_band_shutoff_epoch_sync` against the
        ADOPTED epoch, so (with the epoch trigger armed) an epoch that
        advanced while the process was down revives the stale valve before
        the first RJ step, not after it.

        Args:
            state (GFState): The global-fit state.

        Returns:
            bool: True when this call restored the record.
        """
        if not self._band_shutoff_enabled() or self._band_shutoff_iters() <= 0:
            return False
        return self._band_shutoff_adopt(state)

    def _band_shutoff_store(self, bi) -> None:
        """Write the valve record back to ``band_info`` (-> sub_backend/gb).

        Plain numpy only -- ``band_info`` is deepcopied and pickled with the
        state, so no device array or array module may land here. Writes
        ``band_occ_streak``, ``band_occ_last``, ``band_rj_shutoff``,
        ``band_shutoff_since_revive`` and ``band_shutoff_epoch``.

        Args:
            bi (dict): The GB ``band_info`` (edited in place).
        """
        d = self.__dict__
        bi["band_occ_streak"] = np.asarray(self._band_occ_streak, dtype=np.int64)
        bi["band_occ_last"] = np.asarray(self._band_occ_last, dtype=np.int64)
        bi["band_rj_shutoff"] = np.asarray(self._rj_band_shutoff, dtype=bool)
        bi["band_shutoff_since_revive"] = np.array(
            [int(d.get("_band_shutoff_since_revive", 0))], dtype=np.int64)
        ep = d.get("_band_shutoff_epoch", None)
        bi["band_shutoff_epoch"] = np.array(
            [int(ep) if isinstance(ep, (int, np.integer))
             else BAND_SHUTOFF_EPOCH_UNSET], dtype=np.int64)

    def _update_band_shutoff(self, occ_max, state=None) -> None:
        """Occupancy-based shutoff update (USER KEY CHANGE 2026-08-15).

        Between walkers: carries decisions, in the search (``group``).

        ``occ_max``: host int array (num_bands,) — COLD-CHAIN occupancy
        per band, MAX over walkers, measured once per iteration at
        propose end of the (single) designated move. Rules, exactly as
        ruled:

        - occupancy == 0 for ``GB_RJ_BAND_SHUTOFF_ITERS`` (default 2 since
          2026-09-27, v9: 2) consecutive iterations -> the band is shut off (nothing ever
          sticks). **This is the ONLY qualifying state.**
        - ANY occupancy >= 1, or ANY occupancy change, resets the streak.
          A band that holds a source is never shut off, whatever its cap
          would have permitted.

        ZERO-ONLY (user ruling 2026-08-28, superseding the earlier
        one-source rule). The old second clause also counted occupancy 1
        whenever the leaf cap allowed a second, on the reasoning that a
        second source had been permitted all along and never arrived.
        In practice that silenced a band the moment it caught its FIRST
        source -- and once the enforcement became a full RJ FREEZE
        (births AND deaths, see the enforcement block in
        ``run_proposal``), that first source was then trapped in the band
        until revival. At small ``AFTER`` values the two rules together
        would have frozen essentially the whole high-frequency model.
        The cap no longer enters this decision at all.

        Shutoff is NO LONGER permanent for the process (USER RULING
        2026-08-28, superseding "revival semantics deliberately not
        implemented"): the shut-off set and the streaks are cleared by
        :meth:`_band_shutoff_revive`. Since 2026-09-27 the triggers are a
        check every ``GB_RJ_BAND_SHUTOFF_RESET_ITERS`` iterations that
        revives only if the noise model moved (:meth:`_band_shutoff_noise_changed`),
        plus the new-F-stat-epoch trigger when ``GB_RJ_BAND_SHUTOFF_EPOCH_REVIVE``
        is armed (off by default). The counters persist across restarts
        through the GB ``band_info`` record (adopted once per process,
        written back every tick).
        Emits the LOG CONTRACT prefix the monitor's cap-plot overlay
        parses (``[GB_BAND_SHUTOFF <move>] band <b> ...``); revivals use
        the distinct ``[GB_BAND_REVIVE <move>] ...`` prefix. Ticked once per
        propose at propose end on ``rj_fstat_search`` in v9
        (``GB_RJ_BAND_SHUTOFF_FMIN_MHZ=10.0``, ``_ITERS=2``, ``_RESET_ITERS=10``).

        Args:
            occ_max (array-like of int): ``(num_bands,)`` cold-chain occupancy,
                max over walkers.
            state (GFState, optional): Supplies the persistence channel; ``None``
                keeps the counters in memory only.
        """
        occ_max = np.asarray(occ_max)
        # ---- PERSISTENCE (user proposal 2026-08-29) ----------------------
        # The counters used to be pure per-process memory, so every restart
        # wiped the clock -- 26 launches of 2-8 iterations against a 5-tick
        # clock meant the valve would barely work even with the call site
        # fixed. Adopt the stored record ONCE per process, then write it
        # back every tick so the clock counts GB proposes across the run.
        # Normally a no-op here: the designated move already adopted at
        # propose START (_band_shutoff_adopt_early). Kept for the paths that
        # do not -- the disabled valve, which adopts here only to persist
        # its release, and a direct call.
        bi = self._band_shutoff_band_info(state)
        self._band_shutoff_adopt(state)
        if not hasattr(self, "_band_occ_streak"):
            self._band_occ_streak = np.zeros(self.num_bands, dtype=np.int64)
            self._band_occ_last = np.full(self.num_bands, -1, dtype=np.int64)
            self._rj_band_shutoff = np.zeros(self.num_bands, dtype=bool)
            self.__dict__.setdefault("_band_shutoff_origin", "memory")
        # ---- KILL-SWITCH (user ruling 2026-08-28) ------------------------
        # ``GB_RJ_BAND_SHUTOFF_ITERS`` is the iteration clock AND the
        # on/off knob: <= 0 (use 0 or -1) disables the valve entirely.
        # Read FIRST, before any streak or revival bookkeeping, so a
        # disabled valve does nothing at all -- and so flipping it off
        # MID-RUN releases whatever is currently shut off rather than
        # stranding it. Without that release, disabling the knob would
        # leave shut-off bands frozen forever, which is exactly the
        # trapped-junk failure the revival design exists to prevent
        # (enforcement is a full RJ freeze, see ``run_proposal``).
        after = self._band_shutoff_iters()
        if after <= 0:
            if self._rj_band_shutoff.any():
                self._band_shutoff_revive(
                    f"GB_RJ_BAND_SHUTOFF_ITERS={after} -- valve disabled")
            self._band_occ_streak[:] = 0
            self._band_occ_last[:] = -1
            # Persist the RELEASE too: a kill-switch that only cleared
            # memory would let the next process restore the shut-off set
            # from the store and re-freeze everything the operator just
            # released.
            if bi is not None:
                self._band_shutoff_store(bi)
            return
        # ---- REVIVAL TRIGGERS (user ruling 2026-08-28) -------------------
        # Checked once per iteration BEFORE the streaks are advanced, so a
        # revival always leaves THIS iteration starting a fresh streak at 1
        # (``_band_occ_last`` is -1 by then, so nothing reads as unchanged)
        # and the band has to earn its shutoff again over a full AFTER
        # window. The epoch poll here is the durable hook -- it observes
        # every path that can move ``_fstat_epoch``, including ones added
        # later -- and is idempotent, so the direct calls at the adoption
        # sites (which revive a step earlier, before the propose that first
        # uses the new grid) cannot make it fire twice for one epoch.
        _d = self.__dict__
        _d["_band_shutoff_since_revive"] = (
            _d.get("_band_shutoff_since_revive", 0) + 1)
        self._band_shutoff_epoch_sync()      # OFF by default; see the method
        self._band_shutoff_noise_observe(state)
        _reset_iters = self._band_shutoff_reset_iters()
        if _reset_iters and _d["_band_shutoff_since_revive"] >= _reset_iters:
            # THE CHECK IS PERIODIC; THE REVIVAL IS CONDITIONAL (user
            # ruling 2026-09-27). Every _reset_iters iterations we ask
            # whether anything could have changed the answer, and the only
            # thing that can is the noise + foreground model: it sets what
            # "detectable" means in a band that has held nothing. With the
            # noise fixed there is nothing to reconsider, so the counter
            # simply restarts and the shut-off set stands.
            _changed, _rel = self._band_shutoff_noise_changed(state)
            if _changed:
                self._band_shutoff_revive(
                    f"{_d['_band_shutoff_since_revive']} iterations and the "
                    f"noise model moved "
                    + (f"by {100.0 * _rel:.3g}% (> "
                       f"{100.0 * self._band_shutoff_noise_tol():.3g}%)"
                       if _rel == _rel else "(fingerprint unavailable)"))
            else:
                _d["_band_shutoff_since_revive"] = 0
                if not _d.get("_band_shutoff_noise_hold_logged"):
                    _d["_band_shutoff_noise_hold_logged"] = True
                    logger.info(
                        "[GB_BAND_SHUTOFF %s] revival check at %d "
                        "iterations: the noise model has moved by %.3g%% "
                        "(tolerance %.3g%%), so the shut-off set STANDS. "
                        "A band that has held nothing can only become "
                        "worth proposing into again if what counts as "
                        "detectable there changes, and that is the noise. "
                        "Logged once per process; the check repeats every "
                        "%d iterations.", self.name, _reset_iters,
                        100.0 * _rel, 100.0 * self._band_shutoff_noise_tol(),
                        _reset_iters)
        fmin_mhz = float(os.environ.get("GB_RJ_BAND_SHUTOFF_FMIN_MHZ", "10.0"))
        # Band SHUTOFF stays a per-BAND rule (user design 2026-08-15: only
        # the caps move to the cell grid). It asks "could this band hold a
        # second source anywhere", so the per-band allowance is the MAX over
        # the band's cap cells -- which is exactly what
        # ``_mirror_band_leaf_cap`` keeps ``band_leaf_cap`` equal to.
        cap = getattr(self, "_band_leaf_cap", None)
        if cap is None:
            # No cap machinery -> a second source is always allowed.
            cap_h = np.full(self.num_bands, np.iinfo(np.int64).max)
        else:
            cap_h = np.asarray(_to_numpy(cap))
        # ZERO SOURCES IS THE ONLY QUALIFYING STATE (user ruling
        # 2026-08-28). The old rule also counted occupancy 1 whenever the
        # cap allowed a second -- which meant a band was silenced the
        # moment it caught its FIRST source, and under the RJ freeze that
        # source was then trapped until revival. A band that holds
        # anything is now never shut off, whatever its cap permits.
        # ``cap_h`` is retained only for the log line below.
        qualifying = (occ_max == 0)
        unchanged = occ_max == self._band_occ_last
        self._band_occ_streak = np.where(
            qualifying & unchanged, self._band_occ_streak + 1,
            np.where(qualifying, 1, 0),
        )
        self._band_occ_last = occ_max.copy()
        edges = _to_numpy(self.band_edges)

        # ---- RE-HOMED LEAVES (2026-08-29) --------------------------------
        # "A band that holds a source is never shut off" was only true at
        # the MOMENT of the shutoff decision, not as a standing property:
        # nothing ever cleared the frozen flag for a band that later
        # acquired a leaf (the only per-band write set it True; the only
        # clear was the all-or-nothing revival). That is a trap, because
        # band membership is NOT pinned at birth -- it is re-derived from
        # f0 by searchsorted on every propose (gbbands), so an IN-MODEL
        # drift can carry a leaf across an edge INTO a frozen band. That
        # entry is not a birth, so the freeze does not gate it; and since
        # the freeze blocks deaths too, no move could then remove it. It
        # would sit there until the next global revival (RESET_ITERS was 100
        # when this was written; the default is 10 since 2026-09-27, and a
        # check revives only if the noise moved).
        #
        # So make the invariant STANDING: any frozen band found holding a
        # cold leaf is released on the spot. Its streak is already 0 (the
        # ZERO-ONLY rule above), so it has to re-earn its shutoff over a
        # full window -- and by then the stray has either been removed
        # (RJ works again) or drifted back out.
        #
        # COLD occupancy specifically, matching the shutoff criterion it
        # inverts. Using all-temperature occupancy would let hot-chain
        # churn un-freeze bands continuously -- the same failure that made
        # the original ACCEPTANCE-based criterion never fire, and the
        # reason the rule is cold-chain occupancy in the first place.
        rehomed = self._rj_band_shutoff & (occ_max > 0)
        n_rehomed = int(rehomed.sum())
        if n_rehomed:
            self._rj_band_shutoff[rehomed] = False
            _rb = [int(b) for b in np.where(rehomed)[0]]
            logger.info(
                "[GB_BAND_REVIVE %s] %d frozen band(s) re-acquired a cold "
                "leaf and were released so it stays removable: %s%s "
                "(%d bands still off)", self.name, n_rehomed,
                ", ".join(
                    f"{b} ({edges[b] * 1e3:.3f}-{edges[b + 1] * 1e3:.3f} "
                    f"mHz, occ {int(occ_max[b])})" for b in _rb[:8]),
                "" if len(_rb) <= 8 else f", +{len(_rb) - 8} more",
                int(self._rj_band_shutoff.sum()))

        hi_f = edges[:-1] * 1e3 >= fmin_mhz
        new_off = hi_f & ~self._rj_band_shutoff & (
            self._band_occ_streak >= after)
        for b in np.where(new_off)[0]:
            self._rj_band_shutoff[b] = True
            logger.info(
                "[GB_BAND_SHUTOFF %s] band %d (%.3f-%.3f mHz) births OFF "
                "after %d iterations at occupancy %d (%d bands off)",
                self.name, int(b), edges[b] * 1e3, edges[b + 1] * 1e3,
                int(self._band_occ_streak[b]), int(occ_max[b]),
                int(self._rj_band_shutoff.sum()))

        # ---- STATUS LINE (2026-08-28) -----------------------------------
        # The valve logged ONLY when it FIRED, so "never fired" and "never
        # ran" were indistinguishable from the log -- which is exactly how
        # a NameError at the call site survived 57 iterations, 26 job
        # launches and a 32 MB run log without one line of evidence. This
        # line makes the valve's state legible when it does nothing: if it
        # is ABSENT, the tick is not running; if it is present with
        # "armed 0", the bands genuinely do not qualify.
        #
        # The tag stays inside the monitor's shutoff family so a single
        # `grep GB_BAND_SHUTOFF` finds fires AND status, but it can never
        # be misread as a fire: the cap-plot overlay regex is
        # ``\[GB_BAND_SHUTOFF[^\]]*\] band (\d+)`` and this line reads
        # "] clock ..." (see test_status_line_is_not_parsed_as_a_shutoff).
        # Cost is one max/median over the eligible slice, once per propose.
        elig = int(hi_f.sum())
        s_el = self._band_occ_streak[hi_f]
        logger.info(
            "[GB_BAND_SHUTOFF status %s] clock %d iters, floor %.3f mHz: "
            "%d/%d bands eligible, %d qualifying now (cold occ 0), "
            "streak max %d median %d, %d armed (streak >= clock); "
            "%d off (+%d this tick, -%d re-homed); %d/%d iters since "
            "revive; persist %s",
            self.name, after, fmin_mhz, elig, int(self.num_bands),
            int((hi_f & qualifying).sum()),
            int(s_el.max()) if elig else 0,
            int(np.median(s_el)) if elig else 0,
            int((s_el >= after).sum()),
            int(self._rj_band_shutoff.sum()), int(new_off.sum()),
            # frozen bands found holding a cold leaf this tick and released
            # for it. Should normally read 0; a persistent nonzero count
            # means in-model drift keeps carrying leaves across a frozen
            # edge, which is worth seeing rather than silently absorbing.
            n_rehomed,
            int(_d["_band_shutoff_since_revive"]), _reset_iters,
            # "restored"/"fresh" = this process adopted the stored record
            # (or found none); "reset(...)" = the store was there but
            # unusable; "memory" = no store channel, counters die with the
            # process. A clock that silently failed to persist would be the
            # same invisible failure this whole investigation was about.
            _d.get("_band_shutoff_origin", "memory"))

        # Write the record back every tick so a process that is killed
        # between ticks loses at most the tick in flight.
        if bi is not None:
            self._band_shutoff_store(bi)

    def _band_occupancy_cold_max(self, state) -> np.ndarray:
        """Cold-chain per-band occupancy, MAX over walkers (host array).

        Leaves are binned by their OWN f0 (searchsorted on band_edges,
        same convention as the BandSorter); alive leaves outside the
        band range are ignored.

        The occupancy input of the high-f barren-band birth shutoff
        (:meth:`_update_band_shutoff`): called by
        :meth:`_propose_orchestrated`, :meth:`_propose_legacy` and
        :meth:`_propose_zero_peak_skip` whenever
        :meth:`_band_shutoff_enabled` holds.

        Args:
            state (GFState): State whose work branch is read (temperature 0
                only; ``coords[..., 1]`` is f0 in mHz).

        Returns:
            np.ndarray: Shape ``(num_bands,)``, int64: for each band, the
            largest number of alive cold-chain leaves any one walker holds
            in it.
        """
        work_b = self._work_branch(state)
        inds0 = np.asarray(_to_numpy(work_b.inds[0]), dtype=bool)
        f0_hz = np.asarray(_to_numpy(work_b.coords[0, :, :, 1])) / 1e3
        edges = _to_numpy(self.band_edges)
        b = np.searchsorted(edges, f0_hz) - 1
        valid = inds0 & (b >= 0) & (b < self.num_bands)
        occ = np.zeros((self.nwalkers, self.num_bands), dtype=np.int64)
        w_idx, l_idx = np.nonzero(valid)
        np.add.at(occ, (w_idx, b[valid]), 1)
        return occ.max(axis=0)

    def _group_state_or_none(self):
        """A fresh :class:`_InModelGroupState`, or ``None`` when off.

        PURE in-model moves only (``is_rj_prop=False``). An RJ move's pass
        births and kills sources, so "the sub-band stopped improving" would
        be a statement about the RJ, not about the polish, and shutting the
        sub-band off would stop the search in it -- which is the
        stage-scoped valve's job, on a much coarser clock, not this one's.

        Also ``None`` in PE stages (:func:`_converge_stage_allows`; warned
        once). In the 9mo / 12mo runs (``GB_INMODEL_GROUP=1``, window
        ``GB_INMODEL_GROUP_ITERS=3`` passes, ``gb_search_2`` 1 via
        ``GB_SEARCH_2_INMODEL_GROUP_ITERS``; ``_DLL`` 4.0, ``_SCALE`` flat,
        ``_MAX_PASSES`` 1000) the search-stage pure in-model moves get a
        state. Called once per propose by :meth:`_gb_serve_run_proposal`
        and :meth:`_propose_legacy`; the ``[GB_IMGROUP] armed`` line is
        re-logged whenever the window or the repeats per pass change.

        Returns:
            _InModelGroupState or None: A fresh group state, or ``None``.
        """
        if not getattr(self, "inmodel_group", False):
            return None
        if not _converge_stage_allows(self):
            # SEARCH ONLY. Two separate reasons, and the second is the one
            # that bites here:
            #  * stopping the passes on a plateau is OPTIONAL STOPPING on
            #    the chain's own lnL, the same licence the row rule needs;
            #  * the per-source effort is NON-UNIFORM by construction -- a
            #    source whose sub-band shuts off early gets fewer sweeps
            #    than one in a band that keeps earning passes. The user
            #    ruled that acceptable IN SEARCH (2026-09-24, "this is okay
            #    in search"), which is exactly the scope of
            #    feedback_search_no_detailed_balance. In PE it is not: the
            #    sweep count would depend on the state in a way the
            #    posterior never sanctioned.
            if not getattr(self, "_group_pe_warned", False):
                self._group_pe_warned = True
                logger.warning(
                    "[GB_IMGROUP %s] %s_INMODEL_GROUP is set but this is a "
                    "PE-stage move -- ignoring it. The group rule stops on a "
                    "plateau and spends non-uniform effort per source; both "
                    "are search-only licences.",
                    self.name, str(self.branch_name).upper())
            return None
        if getattr(self, "is_rj_prop", False):
            if not getattr(self, "_group_rj_warned", False):
                self._group_rj_warned = True
                logger.warning(
                    "[GB_IMGROUP %s] %s_INMODEL_GROUP is set but this is an "
                    "RJ move -- ignoring it. The group rule is for the pure "
                    "in-model move only; on an RJ pass a flat sub-band logL "
                    "means the BIRTHS stopped paying, which is the "
                    "stage-scoped valve's decision to make, not this one's.",
                    self.name, str(self.branch_name).upper())
            return None
        # Logged once per move -- and again whenever a stage profile moves
        # the window or the repeats per pass (``inmodel_budget``, 2026-10-16).
        _group_key = (int(self.inmodel_group_iters), int(self.num_repeat_proposals))
        if (not getattr(self, "_group_armed_logged", False)
                or getattr(self, "_group_armed_key", _group_key) != _group_key):
            self._group_armed_logged = True
            self._group_armed_key = _group_key
            logger.info(
                "[GB_IMGROUP %s] armed: window %d pass(es), dll %.2f "
                "(scale=%s), max %d passes, %d repeats/source/pass.",
                self.name, self.inmodel_group_iters, self.inmodel_group_dll,
                self.inmodel_group_scale, self.inmodel_group_max_passes,
                int(self.num_repeat_proposals),
            )
        return _InModelGroupState(
            window=self.inmodel_group_iters,
            thresh=self.inmodel_group_dll,
            max_passes=self.inmodel_group_max_passes,
            scale=self.inmodel_group_scale,
        )

    def _group_cold_occupancy(self, band_sorter):
        """``(nwalkers, num_bands)`` count of live COLD sources per pair.

        The occupancy input of each group pass (:meth:`_run_group_passes`).

        Args:
            band_sorter (BandSorter): The propose's sorter.

        Returns:
            xp.ndarray: Integer counts, shape ``(nwalkers, num_bands)``.
        """
        xp = self.xp
        cold = (band_sorter.temp_inds == 0) & band_sorter.inds
        idx = (band_sorter.walker_inds[cold].astype(xp.int64)
               * int(self.num_bands)
               + band_sorter.band_inds[cold].astype(xp.int64))
        counts = xp.bincount(
            idx, minlength=int(self.nwalkers) * int(self.num_bands))
        return counts.reshape(int(self.nwalkers), int(self.num_bands))

    def _run_group_passes(self, st, model, new_state, band_sorter,
                          band_temps, ll_change_log, prop_counts, acc_counts,
                          *, scan_schedule=None):
        """Repeat the pass until every ``(walker, band)`` sub-band is shut.

        ``ll_change_log`` / ``prop_counts`` / ``acc_counts`` are the FIRST
        pass's, already run by the caller. Returns the LAST pass's, so the
        caller's existing post-loop bookkeeping banks the final delta
        exactly as it does on the single-pass path.

        ⚠ THE CALLER'S COUNTS ARE THE SEED, and that is load-bearing. This
        used to initialise them to ``None`` and return ``(ll, None, None)``
        when the group converged on the very first pass -- the "nothing
        further ran" case. Both call sites unpack straight into their own
        ``prop_counts`` / ``acc_counts``, and both then index
        ``prop_counts[0]``, so an immediate convergence was a TypeError
        waiting on the one path nobody had run. Seeding with the caller's
        arrays makes the no-extra-pass case return exactly what came in.

        ``scan_schedule`` is forwarded to every subsequent pass and must be
        the one the caller used for the first. It is drawn ONCE on the head
        for the whole ensemble and shipped to the ranks, so a later pass
        that dropped it would have each rank draw its own and diverge from
        both the first pass and the other blocks. ``None`` is correct for
        the single-process caller, which never supplies one.

        Each pass: update the group state from the pass's ledger and the
        cold occupancy, log a ``[GB_IMGROUP] pass`` line, stop when every
        pair is shut or at ``max_passes`` (loud warning), otherwise bank the
        pass's cold delta into ``new_state.log_like``, publish the shut mask
        as ``_group_shutoff_wb`` for the next pass's eligibility, clear
        ``has_run_rj`` and run :meth:`run_proposal` again. Ends with
        :meth:`_group_report`. Called by :meth:`_gb_serve_run_proposal` and
        :meth:`_propose_legacy` after the first pass.

        Args:
            st (_InModelGroupState): The propose's group state.
            model (eryn.model.Model): Forwarded to :meth:`run_proposal`.
            new_state (GFState): The propose's state; cold deltas of the
                non-final passes are added to its ``log_like``.
            band_sorter (BandSorter): The propose's sorter.
            band_temps (xp.ndarray): Inverse temperatures.
            ll_change_log (xp.ndarray): First pass's ledger,
                ``(ntemps, nwalkers, num_bands)``.
            prop_counts (xp.ndarray): First pass's counts,
                ``(2, ntemps, nwalkers, num_bands)``.
            acc_counts (xp.ndarray): First pass's accept counts, same shape.
            scan_schedule (optional): Head-drawn band-unit scan schedule,
                forwarded unchanged to every pass. Default ``None``.

        Returns:
            tuple[xp.ndarray, xp.ndarray, xp.ndarray]: The LAST pass's
            ``(ll_change_log, prop_counts, acc_counts)``.
        """
        xp = self.xp
        while True:
            occ = self._group_cold_occupancy(band_sorter)
            # The WHOLE ladder, not just the cold rung: a pair that moved
            # nowhere on ANY temperature has nothing for a second pass to
            # measure and retires at pass 1 (user ruling 2026-09-26).
            # ll_change_log is already (ntemps, nwalkers, num_bands), so
            # this costs nothing to pass -- the statistic is free, exactly
            # as the cold one is.
            n_new = st.update(xp, ll_change_log[0], occ,
                              all_temp_delta=ll_change_log)
            n_shut, n_open, n_occ_open = st.census(xp)
            _tot = float(_to_numpy(ll_change_log[0].sum()))
            logger.info(
                "[GB_IMGROUP %s] pass %d: cold dlnL %+.3f over %d occupied "
                "sub-band(s); shut %d (+%d this pass%s) / open %d (%d "
                "occupied); mean gain/occupied band %+.3f, per source "
                "%+.4f.",
                self.name, st.passes, _tot,
                int(_to_numpy(xp.count_nonzero(occ > 0))),
                n_shut, n_new,
                # How much of pass 1's shutoff came from the one-pass
                # static path rather than the windowed rule -- without
                # this the fast path is invisible and cannot be judged.
                (f", {st.static_shut} static" if getattr(
                    st, "static_shut", 0) else ""),
                n_open, n_occ_open,
                _tot / max(int(_to_numpy(xp.count_nonzero(occ > 0))), 1),
                _tot / max(float(_to_numpy(occ.sum())), 1.0),
            )
            if st.all_shut(xp):
                logger.info(
                    "[GB_IMGROUP %s] group CONVERGED after %d pass(es): "
                    "every (walker, band) sub-band shut off.",
                    self.name, st.passes)
                break
            if st.passes >= st.max_passes:
                _B = str(self.branch_name).upper()
                logger.warning(
                    "\n"
                    "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!\n"
                    "!!  [GB_IMGROUP %s] GROUP HIT THE %d-PASS CEILING    \n"
                    "!!  %d sub-band(s) STILL OPEN (%d occupied).          \n"
                    "!!                                                    \n"
                    "!!  THE CEILING, NOT THE DATA, ENDED THIS GROUP. Those\n"
                    "!!  sub-bands were still earning more than %s_INMODEL_\n"
                    "!!  GROUP_DLL per pass when they were cut off, so the \n"
                    "!!  in-model polish is being TRUNCATED mid-climb.     \n"
                    "!!                                                    \n"
                    "!!  At a ceiling this high the fix is almost certainly\n"
                    "!!  NOT another raise -- it is the THRESHOLD           \n"
                    "!!  (%s_INMODEL_GROUP_DLL) being too tight for this   \n"
                    "!!  data, or the SCALE (flat vs per_source) making     \n"
                    "!!  crowded bands unable to ever fall below it.        \n"
                    "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!",
                    self.name, st.max_passes, n_open, n_occ_open, _B, _B)
                break
            # Bank this pass's cold delta before the next one, exactly as
            # the reseed multi-pass path does.
            new_state.log_like[0] += _to_numpy(ll_change_log.sum(axis=-1)[0])
            # Publish the shutoff for the next pass's eligibility filter.
            self._group_shutoff_wb = st.shut
            # ⚠ ``has_run_rj`` marks every source consumed "for the
            # remainder of this proposal" and is allocated ONCE per sorter
            # (BandSorter.__init__), not per pass. Without this reset the
            # second pass would pick NOTHING and the group would look
            # instantly converged.
            band_sorter.has_run_rj[:] = False
            ll_change_log, prop_counts, acc_counts = self.run_proposal(
                model, new_state, band_sorter, band_temps,
                **({} if scan_schedule is None
                   else {"scan_schedule": scan_schedule}),
            )
        self._group_report(st, xp)
        return ll_change_log, prop_counts, acc_counts

    def _group_report(self, st, xp):
        """One closing ``[GB_IMGROUP]`` summary for the whole group.

        Percentiles of the pass at which each pair shut (all pairs and
        occupied pairs), the never-shut count, and the pass count relative
        to a fixed 5-pass block. No-op when the state never ran.

        Args:
            st (_InModelGroupState): The finished group state.
            xp (module): numpy or cupy (unused; kept for symmetry).
        """
        if st.shut is None:
            return
        at = _to_numpy(st.shut_at).ravel()
        occ = _to_numpy(st.occupied).ravel() if st.occupied is not None else None
        fired = at[at > 0]
        if occ is not None:
            occ_at = _to_numpy(st.shut_at)[_to_numpy(st.occupied)]
            occ_at = occ_at[occ_at > 0]
        else:
            occ_at = fired
        def _p(a, q):
            """Percentile ``q`` of ``a``, NaN when empty."""
            return float(np.percentile(a, q)) if a.size else float("nan")
        logger.info(
            "[GB_IMGROUP %s] group done: %d pass(es) x %d repeats/source; "
            "shut-off pass p10/p50/p90/max = %.0f/%.0f/%.0f/%.0f over all "
            "pairs, %.0f/%.0f/%.0f/%.0f over OCCUPIED pairs; %d pair(s) "
            "never shut. Compare against a fixed 5-pass block: %.2fx the "
            "passes.",
            self.name, st.passes, int(self.num_repeat_proposals),
            _p(fired, 10), _p(fired, 50), _p(fired, 90),
            float(fired.max()) if fired.size else float("nan"),
            _p(occ_at, 10), _p(occ_at, 50), _p(occ_at, 90),
            float(occ_at.max()) if occ_at.size else float("nan"),
            int((at == 0).sum()), st.passes / 5.0,
        )

    def _band_residual_lls(self, acs):
        """Per-band cold-walker residual ll ``-1/2 <r|r>`` from the parent ACA.

        Thin wrapper over :meth:`_window_residual_lls` on the BAND grid;
        also stores ``self._band_dof`` (per-band real dof, used to scale the
        legacy nsigma convergence tolerance).

        Called by :meth:`_cap_stats_local` on every rank-side propose (the
        valve statistics ship even with leaf caps off).

        Args:
            acs (AnalysisContainerArray): The parent ACA (one AC per cold
                walker).

        Returns:
            np.ndarray: Host ``(nwalkers, num_bands)`` residual lls.
        """
        lls, dof = self._window_residual_lls(acs, self.band_edges)
        self._band_dof = dof
        return lls

    def _window_data_lls(self, acs, edges):
        """Per-window DATA term ``+1/2 <d|d>`` under each walker's inverse PSD.

        ``d`` is the data the residuals were built from -- every source class
        still in it -- which the ACA carries as ``input_data_residual_array``
        (``setup_acs``); the ACA's own buffers hold only residuals. Same
        windows, dof, shard and device handling as the residual term (it IS
        :meth:`_window_residual_lls`, reducing ``d`` in place of ``r``), so
        the gain ``1/2 <d|d> - 1/2 <r|r>`` is formed pixel for pixel.
        Returns a host ``(nwalkers, len(edges) - 1)`` array, or None when the
        ACA does not carry the data.

        Args:
            acs (AnalysisContainerArray): The parent ACA.
            edges (array-like): Window edges in Hz.

        Returns:
            np.ndarray or None: ``+1/2 <d|d>`` per (walker, window).
        """
        data = _valve_data_array(acs)
        if data is None:
            return None
        lls, _ = self._window_residual_lls(acs, edges, data=data)
        return -lls

    def _band_data_term(self, acs):
        """:meth:`_window_data_lls` on the BAND grid, once per propose.

        It changes only when the noise does, and the noise never moves
        inside a GB propose: cached per (ACA, inverse-PSD version) and
        dropped at every propose start (next to the block-peak allocation),
        so the observation site and the judge-time statistic of one propose
        read the SAME data term. None (warned once) when it cannot be formed;
        the valve is then inert, never judged on the residual term.

        Read by :meth:`_band_gain` and :meth:`_observed_band_gain`.

        Args:
            acs (AnalysisContainerArray): The parent ACA (cache key with its
                ``psd_version``).

        Returns:
            np.ndarray or None: Host ``(nwalkers, num_bands)`` data term.
        """
        key = (id(acs), getattr(acs, "psd_version", None))
        hit = getattr(self, "_valve_dd", None)
        if hit is not None and hit[0] == key:
            return hit[1]
        try:
            dd = self._window_data_lls(acs, self.band_edges)
            why = "the ACA carries no input_data_residual_array"
        except Exception as exc:  # noqa: BLE001 -- never break a propose
            dd, why = None, repr(exc)
        if dd is None and not getattr(self, "_valve_dd_warned", False):
            self._valve_dd_warned = True
            logger.warning(
                "[GB_GATE %s] the band DATA term 1/2<d|d> cannot be formed "
                "(%s): the per-(walker, band) valve's gain is unavailable, so "
                "the valve is INERT and the in-model sites observe nothing. It "
                "is never judged on the residual term instead (user ruling "
                "2026-10-10).", self.name, why)
        self._valve_dd = (key, dd)
        return dd

    def _band_gain(self, acs, band_lls):
        """The per-walker valve's statistic, ``1/2 <d|d> - 1/2 <r|r>``.

        ``band_lls`` is the band-grid residual term of the same ACA
        (:meth:`_band_residual_lls`). Positive when the templates explain
        power; exactly 0 for a band no template touches (``r = d`` there),
        under any noise. None when the data term is unavailable.

        Called by :meth:`_cap_stats_local`; the result is what the
        per-(walker, band) valve judge (:meth:`_update_search_band_shutoff`)
        reads.

        Args:
            acs (AnalysisContainerArray): The parent ACA.
            band_lls (np.ndarray): ``(nwalkers, num_bands)`` residual term.

        Returns:
            np.ndarray or None: ``(nwalkers, num_bands)`` gain, or ``None``
            (no data term, or a shape mismatch).
        """
        dd = self._band_data_term(acs)
        if dd is None or np.shape(dd) != np.shape(band_lls):
            return None
        return dd + np.asarray(band_lls, dtype=float)

    def _slot_band_windows(self, acs, buffer_obj, slots, band_inds):
        """Each slot's own band window ``[lo, hi)`` along ITS frequency axis.

        The band's window comes from :meth:`_window_bins` -- the geometry the
        residual and data terms use, i.e. the band's covering layer(s) on a
        WDM grid (``cover=True``, 2026-10-13) -- shifted by the slot's origin in the
        parent (WDM: ``slab_min_f - ind_min_f``, 0 without narrow slabs; FD:
        ``buffer_start_index - start_freq_ind``). Returns ``(lo, hi, ok)``,
        host int arrays aligned with ``slots``; ``ok`` is False where the
        window does not lie whole inside the slot (a slab clamped at the
        active-band edge): the data term covers the whole window, so such a
        row is not observed.

        Called by :meth:`_observed_band_gain`.

        Args:
            acs (AnalysisContainerArray): The parent ACA.
            buffer_obj (SubBandBuffer): The bound buffer (slot origins and
                the per-slot frequency length).
            slots (xp.ndarray): Buffer slots.
            band_inds (array-like): Band of each slot.

        Returns:
            tuple[np.ndarray, np.ndarray, np.ndarray]: ``(lo, hi, ok)`` host
            arrays aligned with ``slots`` (``lo`` / ``hi`` clipped into the
            slot).
        """
        k0, k1, _, _ = self._window_bins(acs, self.band_edges)
        sl = np.asarray(_to_numpy(slots), dtype=np.int64).reshape(-1)
        b = np.asarray(_to_numpy(band_inds), dtype=np.int64).reshape(-1)
        n_freq = int(buffer_obj._per_band_data_shape[1])
        bs = self._basis_settings
        if isinstance(bs, WDMSettings):
            smf = getattr(buffer_obj, "slab_min_f", None)
            origin = (np.zeros(sl.size, dtype=np.int64) if smf is None
                      else np.asarray(_to_numpy(smf), dtype=np.int64)[sl]
                      - int(bs.ind_min_f))
        else:
            origin = (np.asarray(_to_numpy(buffer_obj.buffer_start_index),
                                 dtype=np.int64)[sl]
                      - int(np.asarray(_to_numpy(acs.start_freq_ind)).reshape(-1)[0]))
        bb = np.clip(b, 0, k0.shape[0] - 1)
        lo, hi = k0[bb] - origin, k1[bb] - origin
        ok = (b >= 0) & (b < k0.shape[0]) & (lo >= 0) & (hi <= n_freq)
        return np.clip(lo, 0, n_freq), np.clip(hi, 0, n_freq), ok

    def _observed_band_gain(self, model, buffer_obj, slots, w_loc, b_loc):
        """The valve's gain for cold cells, read straight off the buffer.

        The in-model observation site's statistic (user ruling 2026-10-10):
        ``1/2 <d|d> - 1/2 <r|r>`` over the band's OWN window -- the residual
        term from each slot's current slab restricted to that window
        (``band_likelihoods(..., windows=...)``), the data term from this
        process's ACA (:meth:`_band_data_term`). The same number
        :meth:`_cap_stats_local` hands the judge for the same residual, so a
        rank's block peak and the head's judge-time statistic are one unit.

        ⚠ THE WINDOW, NOT THE SLAB. The whole-slot reading this replaces
        covered the slab (the band plus its support margins: 5 layers
        against the band's 1 on the 9mo grid), so its ``-1/2 <r|r>`` sat
        thousands of nats below the band's and never won the peak's
        maximum. As a gain the slab would carry its NEIGHBOURS' explained
        power instead, and win every time.

        Returns a host float64 array aligned with ``slots``; NaN where the
        gain cannot be formed (no data term, a row outside its rows, a
        clipped window) -- the caller folds only finite entries.

        Called at each in-model block close by :meth:`_run_in_model_repeats`
        for the block's cold rows; the result is folded into the block's
        cold-lnL peak.

        Args:
            model (eryn.model.Model): Its ``analysis_container_arr`` supplies
                the data term.
            buffer_obj (SubBandBuffer): The bound buffer (cold slots whole
                again).
            slots (xp.ndarray): Cold rows' buffer slots.
            w_loc (array-like): Block-local walker index per row.
            b_loc (array-like): Band index per row.

        Returns:
            np.ndarray: Float64 gain per row (NaN where not formed).
        """
        w = np.asarray(_to_numpy(w_loc), dtype=np.int64).reshape(-1)
        b = np.asarray(_to_numpy(b_loc), dtype=np.int64).reshape(-1)
        out = np.full(w.shape[0], np.nan)
        acs = model.analysis_container_arr
        dd = self._band_data_term(acs)
        if dd is None or w.size == 0:
            return out
        lo, hi, ok = self._slot_band_windows(acs, buffer_obj, slots, b)
        ok &= (w >= 0) & (w < dd.shape[0]) & (b < dd.shape[1])
        if not ok.any():
            return out
        idx = np.where(ok)[0]
        lls = buffer_obj.band_likelihoods(
            source_only=True,
            slots=slots[get_array_module(slots).asarray(idx)],
            windows=(lo[idx], hi[idx]))
        out[idx] = dd[w[idx], b[idx]] + np.asarray(_to_numpy(lls),
                                                    dtype=np.float64)
        return out

    def _window_bins(self, acs, edges, cover=True):
        """``(k0, k1, n_bins, window_dof)``: each window's ``[k0, k1)``.

        Indices along the ACA's frequency axis (WDM: active layers; FD:
        stored bins). The ONE place this geometry lives: the residual term,
        the data term and the valve's per-slot window all read it, so the
        three cannot cover different pixels.

        WDM: :func:`wdm_window_layers`. ``cover=True`` (the default, and
        every BAND-grid caller: the valve's gain, its in-model observation,
        the band residual term the leaf-cap gate and ``band_cold_ll``
        record) gives every window its covering layer(s) -- user ruling
        2026-10-13, ``state.VALVE_WINDOW_RULE_COVERING``; until then every
        sub-band narrower than a layer that held no layer centre had an
        empty window and a valve gain of exactly 0 (924 of the 1232 9mo
        sub-bands). ``cover=False`` keeps the CENTRES rule for the cap-cell
        grid, whose resolution test (:meth:`_cap_cells_resolvable`) and
        partition windows depend on sub-layer cells coming back empty. FD
        windows are the stored bins either way.

        Args:
            acs (AnalysisContainerArray): The parent ACA (channels, FD start
                bin and length).
            edges (array-like): Window edges in Hz.
            cover (bool, optional): WDM covering-layer rule. Default ``True``.

        Returns:
            tuple: ``(k0, k1, n_bins, window_dof)``: int window starts /
            ends, the axis length, and the real dof per window
            (``nchannels * Nt`` per WDM layer, ``2 * nchannels`` per FD bin).
        """
        bs = self._basis_settings
        be = _to_numpy(edges)
        nchannels = int(acs.nchannels)
        if isinstance(bs, WDMSettings):
            layer_df = float(bs.layer_df)
            ind_min_f = int(bs.ind_min_f)
            Nf = int(bs.Nf_active)
            Nt = int(bs.Nt_active)
            k0, k1 = wdm_window_layers(be, layer_df, ind_min_f, Nf, cover=cover)
            # real WDM coefficients: 1 dof per (channel, layer, time) pixel
            dof_per_bin = nchannels * Nt
        else:
            df = float(bs.df)
            start_bin = int(acs.start_freq_ind[0])
            Nf = int(acs.data_length)
            k0 = np.clip(np.rint(be[:-1] / df).astype(int) - start_bin, 0, Nf)
            k1 = np.clip(np.rint(be[1:] / df).astype(int) - start_bin, 0, Nf)
            # complex FD bins: 2 real dof per (channel, bin)
            dof_per_bin = 2 * nchannels
        k1 = np.maximum(k1, k0)
        return k0, k1, Nf, (k1 - k0) * dof_per_bin

    def _window_residual_lls(self, acs, edges, data=None, cover=True):
        """Cold-walker residual ll ``-1/2 <r|r>`` per frequency window.

        Returns ``(lls, dof)`` with ``lls`` a host
        ``(nwalkers, len(edges) - 1)`` array and ``dof`` the real-dof count
        per window. The parent ACA holds one AC per COLD-chain walker, so
        this is exactly the per-window null the leaf-cap convergence test
        needs. Shard-aware: each per-GPU (or per-CPU-split) slab is reduced
        on its owning device via a per-bin ll followed by a cumulative-sum
        window reduction (no per-window kernel loop).

        THE WINDOW GRID IS A PARAMETER (2026-08-15). It is called on the
        band grid for the legacy per-band diagnostics AND on the cap-cell
        grid when the cap cells are wide enough to resolve
        (:meth:`_cap_cells_resolvable`). NOTE the domain's frequency
        resolution is the hard floor: in WDM the smallest resolvable window
        is one ``layer_df`` wide, so sub-layer cap cells come back with
        EMPTY (``k1 == k0``) windows and zero dof -- which is precisely what
        :meth:`_cap_cells_resolvable` detects and what pushes the cap gate
        onto the source-attributed statistic instead. That is the CENTRES
        rule, ``cover=False``, which the two cap-grid callers pass; the band
        grid (``cover=True``, default) gives every window its covering
        layer(s), so a sub-layer BAND shares its layer's value with the
        other bands in that layer (:meth:`_window_bins`).

        ``data`` (default None): reduce THIS array -- the run's data, one
        ``(nchannels, *end_shape)`` plane shared by every walker -- in place
        of each walker's residual, still under that walker's own inverse PSD.
        That is the ``-1/2 <d|d>`` :meth:`_window_data_lls` negates. The
        plane is placed on each shard's device once and cached on the ACA
        (shared by every GB move; the ACA is never pickled).

        The inner product is ``4 * differential_component`` times the
        inverse-PSD weighted sum (full channel cross-covariance on XYZ, a
        per-channel diagonal otherwise).

        Args:
            acs (AnalysisContainerArray): The parent ACA.
            edges (array-like): Window edges in Hz.
            data (array-like, optional): Shared data plane to reduce instead
                of the residuals. Default ``None``.
            cover (bool, optional): Forwarded to :meth:`_window_bins`.
                Default ``True``.

        Returns:
            tuple[np.ndarray, np.ndarray]: ``(lls, dof)``.
        """
        xp = self.xp
        bs = self._basis_settings
        num_bands = len(_to_numpy(edges)) - 1
        norm = 4.0 * float(bs.differential_component)
        is_wdm = isinstance(bs, WDMSettings)
        # XYZ runs carry the full cross-channel inverse covariance
        # (shape_sens == (nc, nc)); AET/AE runs a per-channel diagonal.
        is_xyz = len(acs.shape_sens) == 2
        k0, k1, Nf, window_dof = self._window_bins(acs, edges, cover=cover)

        # ``w`` labels the reduced array's walker axis: the residual has a row
        # per walker, the DATA is one plane they all share -- contracted as
        # such, so no walker-fold broadcast copy and the transients stay the
        # residual pass's.
        w = "w" if data is None else ""

        def _rows(r):
            """The shard's residual rows, or the data plane on this device."""
            # the shard's residual rows, or the data plane on this device
            if data is None:
                return r
            (d,) = to_current_device_cached(xp, acs, "valve_data", (data,))
            return xp.asarray(d).reshape(r.shape[1:])

        def _shard_band_lls(r, ic):
            """Per-window ``-1/2 <r|r>`` of one shard, ``(nw, num_windows)``."""
            # r: (nw, nc, Nf[, Nt]), or ONE shared (nc, Nf[, Nt]) data plane;
            # ic: (nw, nc[, nc], Nf[, Nt]) -> (nw, Nf)
            if is_xyz:
                if is_wdm:
                    per_bin = xp.einsum(f"{w}ifk,wijfk,{w}jfk->wf", r, ic.real, r)
                else:
                    per_bin = xp.einsum(
                        f"{w}if,wijf,{w}jf->wf", r.conj(), ic, r
                    ).real
            else:
                if is_wdm:
                    per_bin = xp.einsum(f"{w}ifk,wifk,{w}ifk->wf", r, ic.real, r)
                else:
                    per_bin = ((r.conj() * r).real * ic.real).sum(axis=1)
            cs = xp.zeros((per_bin.shape[0], Nf + 1))
            cs[:, 1:] = xp.cumsum(per_bin, axis=1)
            k0_xp, k1_xp = xp.asarray(k0), xp.asarray(k1)
            return -0.5 * norm * (cs[:, k1_xp] - cs[:, k0_xp])

        out = np.zeros((int(acs.acs_total_entries), num_bands))
        data_shaped, psd_shaped = acs.data_shaped, acs.psd_shaped
        for i, split in enumerate(acs.gpu_splits):
            if acs.gpus is not None:
                with xp.cuda.Device(acs.gpus[i]):
                    out[np.asarray(split)] = _to_numpy(
                        _shard_band_lls(_rows(data_shaped[i]), psd_shaped[i])
                    )
            else:
                out[np.asarray(split)] = _to_numpy(
                    _shard_band_lls(_rows(data_shaped[i]), psd_shaped[i])
                )
        return out, window_dof

    # ------------------------------------------------------------------
    # PER-(WALKER, BAND) SEARCH STAGE
    # ------------------------------------------------------------------

    @property
    def _stage_per_walker(self) -> bool:
        """Does the opt-SNR floor carry a (walker, band) axis?

        The single switch every stage branch tests. Gated on
        ``is_rj_prop`` as well as the flag: the stage exists to move RJ
        BIRTH floors, and a move with no RJ surface has nothing for it to
        gate (the in-model floor still follows the table when the move is
        an RJ move; a pure in-model move keeps the scalar).

        ``search_stage_per_walker`` is the GB settings field of that name
        (``GB_SEARCH_STAGE_PER_WALKER``, default off; the 9mo / 12mo
        launchers export 0), passed by ``build_gb_moves``; so this is False
        in production.
        """
        return bool(getattr(self, "search_stage_per_walker", False)) and bool(
            getattr(self, "is_rj_prop", False)
        )

    # TODO check: keep/remove/document -- per-walker search stage only; GB_SEARCH_STAGE_PER_WALKER off (default, launchers 0)
    @staticmethod
    def _stage_arrays(bi):
        """The ``(stage, occ_last, streak)`` triple, or ``None`` if absent.

        ``None`` means the feature was never armed on this state, which is
        the flag-off path and must stay allocation-free.
        """
        if bi is None or bi.get("band_stage_w") is None:
            return None
        return (bi["band_stage_w"], bi["band_stage_occ_last_w"],
                bi["band_stage_streak_w"])

    @staticmethod
    def _snr_lim_for_rows(lim, walker_inds, bands):
        """Per-row opt-SNR floor: ``lim`` (scalar) or ``lim[walker, band]``.

        THE SINGLE PLACE the two floor layouts are distinguished. Keyed on
        ``np.ndim(lim)`` rather than on the move's flag, for exactly the
        reason :meth:`_cap_for_rows` is: the floor reaches some gates
        through the buffer, which took its copy earlier in the propose, and
        a value that carried its layout in one place and its indexing rule
        in another is how a gate ends up scoring a row against another
        walker's prior while every index stays in range and nothing raises.

        Scalar is the historical expression, bit-identically.

        The array module is taken from the ROWS, not from the table: the
        table is host numpy (it lives in ``band_info``) while the rows are
        very often CuPy, and resolving on the table would return a host
        array into a device expression.

        Called by the RJ prior gate (:meth:`_run_rj_step`), the replace step
        and the in-model SNR clamp. In the 9mo / 12mo runs ``lim`` is the
        scalar floor (the per-walker stage is off).

        Args:
            lim (float or np.ndarray): Scalar floor, or the
                ``(nwalkers, num_bands)`` table.
            walker_inds (xp.ndarray): Walker index per row.
            bands (xp.ndarray): Band index per row.

        Returns:
            float or xp.ndarray: ``lim`` unchanged when scalar, else the
            gathered floor per row.
        """
        if np.ndim(lim) == 0:
            return lim
        xp = get_array_module(bands)
        return xp.asarray(lim)[xp.asarray(walker_inds), xp.asarray(bands)]

    # TODO check: keep/remove/document -- per-walker search stage only; GB_SEARCH_STAGE_PER_WALKER off (default, launchers 0)
    def _stage_snr_limits(self):
        """``(coarse, fine)`` opt-SNR floors, indexed by stage value."""
        return (float(self.opt_snr_limit_search_coarse),
                float(self.opt_snr_limit_search_fine))

    # TODO check: keep/remove/document -- per-walker search stage only; GB_SEARCH_STAGE_PER_WALKER off (default, launchers 0)
    def _build_snr_lim_table(self, new_state):
        """The live ``(nwalkers, num_bands)`` opt-SNR floor, or ``None``.

        ``None`` is the flag-off answer and every consumer then keeps the
        scalar it has always used. Rebuilt once per proposal from the
        persisted stage record so a resume, a mid-run promotion and a
        multi-rank ship all read the same table.
        """
        if not self._stage_per_walker:
            return None
        bi = new_state.sub_states[self.branch_name].band_info
        arrays = self._stage_arrays(bi)
        if arrays is None:
            return None
        stage = np.asarray(arrays[0])
        coarse, fine = self._stage_snr_limits()
        # Indexing a 2-element table by the stage value rather than
        # ``np.where(stage == 1, ...)``: a third stage is then a data
        # change, and an out-of-range stage raises here instead of being
        # silently folded into COARSE.
        lut = np.array([coarse, fine], dtype=float)
        if stage.size and (stage.min() < 0 or stage.max() >= lut.shape[0]):
            raise ValueError(
                f"{self.name}: band_stage_w carries stage values outside "
                f"[0, {lut.shape[0] - 1}] (min {int(stage.min())}, max "
                f"{int(stage.max())}). The stage record does not describe "
                f"this build's floor table, so every row would be scored "
                f"against the wrong prior boundary."
            )
        return lut[stage.astype(int)]

    def _snr_lim_table_for_block(self, table, w0, w1):
        """The read-only floor table one rank's walker block should receive.

        Same rule, same reason, as :meth:`_cap_table_for_block`: a rank runs
        with ``self.nwalkers = B`` and every floor lookup goes through
        ``lim[BLOCK-LOCAL walker, band]``, so an unsliced table would score
        block-local walker 0 against global walker 0's prior.

        Used by the orchestrated head's per-rank payload for the
        ``snr_lim_table``, ``stage_table`` and ``rj_band_shutoff_w``
        tables; :meth:`_check_rank_stage_table` is the receiving-end check.

        Args:
            table (np.ndarray or None): Per-walker table with a leading
                walker axis, a scalar, or None.
            w0 (int): First global walker of the block.
            w1 (int): One past the last global walker of the block.

        Returns:
            np.ndarray or None: ``table[w0:w1]`` for a 2-D-or-more table,
            else ``table`` unchanged.
        """
        if table is None or np.ndim(table) < 2:
            return table
        return table[w0:w1]

    # TODO check: keep/remove/document -- no callers in src, scripts or tests
    def _stage_for_rows(self, stage, walker_inds, bands):
        """Per-row stage index, for the swap gate and the diagnostics."""
        xp = get_array_module(stage)
        return stage[xp.asarray(walker_inds), xp.asarray(bands)]

    def _swap_stage_ok(self, w_a, w_b, bands):
        """Per-pair bool: do both sides of this band swap share a floor?

        A cross-walker band swap moves the band's sources from one walker's
        prior into the other's. When the two walkers sit at different
        stages their opt-SNR floors differ, and a source that is legal in
        the FINE walker is below the COARSE walker's prior boundary -- the
        swap would deposit a state outside the prior it lands in, which the
        in-model gate then force-rejects on every subsequent update rather
        than merely refusing to birth it.

        The gate is on the STAGE, not on the sources' SNRs. Testing the
        actual SNRs would need a per-source inner product per swap pair,
        which this sweep cannot afford; equal stages mean equal floors and
        therefore no possible violation, so stage equality is a SUFFICIENT
        condition that costs one comparison. It is conservative -- it also
        refuses swaps where no source is anywhere near either boundary --
        and that is the right direction for a gate that can only ever
        remove swaps from a sweep that does not need detailed balance.

        Vacuously True with the feature off, and for the vertical sweep
        (which shares a walker, so both sides gather the same row). Only
        reached through :meth:`_swap_cap_ok`.

        Args:
            w_a (xp.ndarray): Walker index of side A per swap pair.
            w_b (xp.ndarray): Walker index of side B per swap pair.
            bands (xp.ndarray): Band index per swap pair.

        Returns:
            xp.ndarray or bool: Bool per pair, or the scalar True when the
            per-walker stage is off or no stage table is bound.
        """
        if not self._stage_per_walker:
            return True
        stage = getattr(self, "_stage_table", None)
        if stage is None:
            return True
        xp = get_array_module(bands)
        b = xp.asarray(bands).astype(xp.int64)
        s = xp.asarray(stage)
        return s[xp.asarray(w_a), b] == s[xp.asarray(w_b), b]

    def _update_search_stages(self, new_state, band_counts) -> None:
        """Advance the per-(walker, band) search stage (once per iteration).

        Runs immediately after :meth:`_update_band_leaf_caps`, from the same
        designated move (``leaf_cap_update``) and for the same reason: a
        second updater would double-advance the streak.

        THE SIGNAL is the cold-chain SOURCE COUNT per (walker, band) --
        ``band_counts[0]``, the census the cap gate already computes, so
        this adds no residual work and no kernel call. A band promotes to
        the FINE floor once that count has been UNCHANGED for
        ``search_stage_min_iters`` consecutive iterations.

        This is deliberately NOT the cap gate's ``converged`` mask. That
        mask means "the lnL has plateaued AND this walker is pressed
        against its allowance", i.e. *the band wants more room* -- close to
        the opposite of settled. The count-plateau signal already has a
        proven implementation in this file: the band-shutoff valve's
        ``band_occ_streak`` / ``band_occ_last`` pair. This is that
        mechanism with a walker axis.

        Three deliberate choices:

        * **An EMPTY band can never promote.** Its count is trivially
          unchanged forever, so without the ``occ > 0`` term every empty
          band would promote itself on a fixed clock -- precisely the
          ghost-increment failure the cap gate's engagement latch exists to
          stop (measured: 920 of 1232 cells incrementing in lockstep at
          iteration 10 on the 3-month run). A band that has found nothing
          has reached no equilibrium.
        * **The streak resets to 0, not 1.** A band that just gained a
          source posts ``min_iters`` FULL quiet iterations, not one fewer.
        * **Promotion is ONE-WAY.** FINE is a strictly larger prior
          support; demoting would tighten the floor under an assembled
          model, and the SNR gate enforces on in-model updates as well as
          births, so the sources below the restored floor would be frozen
          out rather than merely un-birthable.

        Called every propose by the designated move from
        :meth:`_propose_orchestrated`, :meth:`_propose_legacy` and
        :meth:`_propose_zero_peak_skip`. Returns at once unless
        :attr:`_stage_per_walker` (off in the 9mo / 12mo runs).

        Args:
            new_state (GFState): The propose's output state; its GB
                ``band_info`` stage arrays are advanced IN PLACE.
            band_counts (np.ndarray): ``(ntemps, nwalkers, num_bands)``
                alive-source census; row 0 (cold) is read.

        Raises:
            RuntimeError: When the cold census and the stage table are not
                the same shape.
        """
        if not self._stage_per_walker:
            return
        bi = new_state.sub_states[self.branch_name].band_info
        arrays = self._stage_arrays(bi)
        if arrays is None:
            return
        stage, occ_last, streak = arrays
        occ = _to_numpy(band_counts[0]).astype(np.int64)
        if occ.shape != stage.shape:
            # Same class of failure the cap gate's row-alignment guard
            # catches, and the same reason it must raise rather than
            # broadcast: a census that does not line up row-for-row with
            # the stage table would promote walker w on another walker's
            # count, in range and without a word.
            raise RuntimeError(
                f"{self.name}: the search-stage latch received a "
                f"{occ.shape} cold census but the stage table is "
                f"{stage.shape}. With GB_SEARCH_STAGE_PER_WALKER the two "
                f"are matched row by row, so this would promote a walker's "
                f"band on another walker's source count. If the rank layout "
                f"now has several compute ranks sharing one walker block, "
                f"the census merge must reduce over ONE rank per block "
                f"rather than concatenate every compute rank's reply."
            )
        same = (occ == occ_last) & (occ_last >= 0)
        streak[:] = np.where(same, streak + 1, 0)
        occ_last[:] = occ
        promote = (
            (stage == SEARCH_STAGE_COARSE)
            & (streak >= self.search_stage_min_iters)
            & (occ > 0)
        )
        if np.any(promote):
            stage[promote] = SEARCH_STAGE_FINE
            self._log_stage_promotions(promote, occ, streak)
        # The 1-D mirror: min over walkers, so a band reads FINE only once
        # EVERY walker agrees (see ensure_search_stage_fields).
        if bi.get("band_stage") is not None:
            bi["band_stage"][:] = stage.min(axis=0)
        self._log_stage_spread(stage)

    # TODO check: keep/remove/document -- per-walker search stage only; GB_SEARCH_STAGE_PER_WALKER off (default, launchers 0)
    def _log_stage_promotions(self, promote, occ, streak) -> None:
        """Per-(walker, band) promotion breakdown, at decision time.

        ``GB_SEARCH_STAGE_DIAG=1`` (default 0) adds one line per promoted
        pair, up to ``GB_SEARCH_STAGE_DIAG_MAX`` (default 20).
        """
        ws, bs = np.where(promote)
        coarse, fine = self._stage_snr_limits()
        logger.info(
            "[GB_STAGE %s] %d (walker, band) pairs promoted COARSE->FINE "
            "(opt_snr %.2f -> %.2f); walkers %s.",
            self.name, int(ws.size), coarse, fine,
            _compact_index_ranges(np.unique(ws)),
        )
        if os.environ.get("GB_SEARCH_STAGE_DIAG", "0") != "1":
            return
        _max = int(os.environ.get("GB_SEARCH_STAGE_DIAG_MAX", "20"))
        be = _to_numpy(self.band_edges)
        for w, b in list(zip(ws.tolist(), bs.tolist()))[:_max]:
            logger.info(
                "[GB_STAGE %s]   w%d band %d [%.4f,%.4f] mHz: occ=%d "
                "streak=%d -> FINE", self.name, w, b,
                be[b] * 1e3, be[b + 1] * 1e3,
                int(occ[w, b]), int(streak[w, b]),
            )

    # ---- per-(walker, band) RJ shutoff (SEARCH only) -------------------

    @property
    def _search_shutoff_per_walker(self) -> bool:
        """Is the per-(walker, band) RJ valve live?

        Three conditions, and the SEARCH one is explicit rather than
        inferred from the move's name or from ``GB_MODE``: the recipe knows
        which mode it is building and says so through ``search_mode=``. A
        knob that silently follows another is how a config change in one
        place rearms machinery in another with no line saying so -- the
        anti-pattern ``pe_phase_maximize_on`` was written to end.

        ``search_shutoff_per_walker`` is the GB settings field
        (``GB_SEARCH_BAND_SHUTOFF_PER_WALKER``; the 9mo / 12mo launchers
        export 1), so this is True on the search-mode RJ moves there.
        """
        return (
            bool(getattr(self, "search_shutoff_per_walker", False))
            and bool(getattr(self, "search_mode", False))
            and bool(getattr(self, "is_rj_prop", False))
        )

    @property
    def _shutoff_mask_live(self) -> bool:
        """May this move READ the shut table to exclude shut pairs?

        Same as :meth:`_search_shutoff_per_walker` WITHOUT the
        ``is_rj_prop`` condition, and the distinction is load-bearing:

        * OWNING the valve -- running the judge, freezing the RJ subset,
          stamping the step -- is RJ-only, because only an RJ move has
          births and deaths to freeze and only the designated updater
          judges. That stays ``_search_shutoff_per_walker``.
        * READING it to skip shut pairs applies to EVERY gb move in
          search mode (user ruling 2026-09-28: a shut pair "runs
          NOTHING"), and the two pure in-model moves are ~47% of the
          iteration, so they are most of the point.

        ⚠ WHY THIS EXISTS. 98428c32 added the pick mask with a comment
        saying it was "NOT GATED ON is_rj_prop" -- and the EXPRESSION is
        not, but the table it reads was left ``None`` on exactly those
        moves by ``_arm_search_stage``, so the mask was a silent no-op
        on 47% of the iteration. The test written to catch that checked
        the text of the block rather than the binding, and passed.
        """
        return (
            bool(getattr(self, "search_shutoff_per_walker", False))
            and bool(getattr(self, "search_mode", False))
        )

    def begin_recipe_step(self, serial) -> None:
        """Announce a new recipe step: release the per-walker RJ valve.

        Called from the recipe's ``setup_run`` through
        :func:`~lisatools.globalfit.recipe.begin_search_recipe_step`, which
        walks the move tree the same way ``_arm_cap_headroom_grant`` does.

        Releasing here rather than letting the valve decay is the whole
        point of scoping it to a step: the next step changes the moves, the
        caps and the floors, so "this band had nothing left to find" is a
        statement about the configuration that has just been replaced.

        Safe to call on a move with the feature off (it only records the
        serial), and safe to call repeatedly with the SAME serial -- only a
        CHANGE releases, so a recipe that re-runs ``setup_run`` for an
        already-active step does not wipe a valve that step earned. The
        first call of a process (no previous serial) never releases; the
        bind in :meth:`_arm_search_stage` compares the stored stamp instead.

        Args:
            serial (int or None): The recipe step serial; stored as
                ``_recipe_step_serial``.
        """
        prev = self._recipe_step_serial
        self._recipe_step_serial = None if serial is None else int(serial)
        if prev is None or prev == self._recipe_step_serial:
            # ⚠ ``prev is None`` MEANS "FRESH PROCESS", NOT "STEP CHANGED".
            # It used to fall through to the release, which wiped the
            # persisted valve on every restart and defeated the whole
            # ``band_rj_shutoff_w`` / ``band_shutoff_w_step`` channel: the
            # bind path below is written to compare the STORED stamp against
            # the current serial and KEEP a mask earned in the same step, and
            # it never got the chance because setup_run runs first.
            #
            # Measured on the 3mo v9 run: occupied (walker, band) pairs still
            # active went 1387 -> 54 -> 36 over 3.5 h inside job 644, then
            # RESET to 1693 the moment job 645 restarted. Three restarts in
            # 16 h meant the valve re-earned the same convergence three times
            # and gb_search_1 never advanced.
            #
            # A fresh process has no opinion about the previous step, so it
            # defers: the bind path releases if the stored stamp disagrees
            # with the serial, and honours the mask if it matches. A genuine
            # in-process step CHANGE still releases, which is the case this
            # guard exists for.
            return
        self._release_search_band_shutoff("recipe step %s -> %s"
                                          % (prev, self._recipe_step_serial))

    def _release_search_band_shutoff(self, why: str) -> None:
        """Reopen every (walker, band) and restart the within-step window.

        CLEARS THE WINDOW, not only the boolean. A step that inherited the
        previous step's running-best lnL would find nothing able to beat it
        -- the model is already fitted, so the best is already high -- and
        would re-freeze on its first patience window, which looks exactly
        like "converged" and is not. Pinned by a two-consecutive-steps test
        in ``tests/test_gb_search_stage_schedule``.

        ⚠ CLEARED IN PLACE, not rebound to ``None`` (2026-09-27). The
        window arrays are now live references into ``band_info``, so
        dropping the reference here would leave the PERSISTED arrays
        holding the old step's best -- and the next bind would pick them
        straight back up. The release has to be visible to the saver, which
        means writing through it.

        Called by :meth:`begin_recipe_step` on a step change and by
        :meth:`_arm_search_stage` on a stored-stamp mismatch. Also clears
        the pending-count stash and logs the number of pairs reopened.

        Args:
            why: Reason text for the ``[GB_STAGE]`` log line.
        """
        _v = cold_band_lnl_from_band_info(
            getattr(self, "_shutoff_band_info", None),
            np.shape(self._rj_band_shutoff_w)
            if self._rj_band_shutoff_w is not None else (0, 0))
        if _v is not None:
            _v.release()
        # ⚠ ``band_cold_logl_max_w`` IS DELIBERATELY NOT TOUCHED HERE (and
        # ``release()`` does not touch it either). It is the
        # all-time cold-chain maximum per (walker, band) and it outlives
        # recipe steps, restarts and saves by design (user ruling
        # 2026-09-27). Clearing it "for symmetry" with the two above would
        # silently restore the resetting-reference behaviour this whole
        # change exists to remove.
        self._shutoff_w_pending = None
        shut = self._rj_band_shutoff_w
        if shut is None:
            return
        n_was = int(shut.sum())
        shut[:] = False
        if n_was:
            logger.info(
                "[GB_STAGE %s] per-walker RJ valve RELEASED (%s): %d "
                "(walker, band) pairs reopened.", self.name, why, n_was)

    #: Class-level defaults: a move that never reached ``_bind_stage_tables``
    #: (a hand-built unit-test double, an exotic harness) must still answer
    #: these without an AttributeError, the same way ``_deferred_labels``
    #: does on the sorter.
    _shutoff_band_info = None

    def _alloc_cold_peak_from_state(self, state):
        """A fresh ``(nwalkers, num_bands)`` -inf block peak, sized from STATE.

        ⚠ NEVER from ``self.nwalkers``. That attribute is only assigned
        INSIDE the propose paths (``self.nwalkers = nwalkers`` after the
        branch shapes are read), i.e. AFTER the point where this peak is
        allocated, and no constructor sets it. On the first propose of a
        process it does not exist yet -- which is exactly how the 6mo v9
        relaunch died on its very first move (2026-09-27, cluster
        traceback: ``AttributeError: 'VGBSpecialStretchMove' object has no
        attribute 'nwalkers'`` at the head-side allocation in
        ``_propose_orchestrated``). The GB moves only survived the same
        line because something earlier in their cycle had happened to set
        the attribute.

        ``state.log_like`` is ``(ntemps, nwalkers)`` on every ``GFState``
        the two head-side propose paths receive, and it is what the rank
        body already sizes its own block peak from (``new_part.log_like``),
        so both allocations now read the same source of truth. Returns
        ``None`` rather than raising if the shape cannot be read: the peak
        is telemetry for the shutoff gate and must never take a propose
        down; ``observe`` and the folds all skip a ``None`` peak.

        Args:
            state (GFState): The incoming state; ``log_like`` gives the
                walker count.

        Returns:
            np.ndarray or None: float64 ``(nwalkers, num_bands)`` array of
            ``-inf``, or None.
        """
        try:
            n_w = int(np.shape(state.log_like)[1])
            n_b = int(self.num_bands)
        except Exception:      # noqa: BLE001 -- telemetry, never fatal
            return None
        if n_w <= 0 or n_b <= 0:
            return None
        return np.full((n_w, n_b), -np.inf, dtype=np.float64)

    def _bind_shutoff_window(self, bi, shape) -> None:
        """Record the ``band_info`` handle and ensure its arrays exist.

        NOTHING IS CACHED ON THE MOVE (user ruling 2026-09-27). The arrays
        belong to the GB sub-state; this only remembers WHICH dict they
        live in, so ``_release_search_band_shutoff`` can find them, and
        makes sure they are present and correctly shaped.

        Allocation goes through :func:`cold_band_lnl_from_band_info`,
        which writes into ``band_info`` rather than into locals -- a local
        array works perfectly for the rest of the process and is then
        silently dropped at the save, which is the failure this whole
        family exists to remove. It preserves ``band_cold_logl_max_w``
        when the shape already matches, because that one is the ALL-TIME
        max and must survive a window reseat.

        Args:
            bi (dict): The GB ``band_info`` dict.
            shape (tuple): ``(nwalkers, num_bands)``.
        """
        self._shutoff_band_info = bi
        cold_band_lnl_from_band_info(bi, shape)

    def _fold_local_cold_peak(self, new_state) -> None:
        """Fold THIS process's block peak into the global one.

        A no-op under the fan-out: there every rank ships its block peak
        in the ``gb_finish`` reply (:meth:`_gb_serve_finish`, key
        ``cold_lnl_peak``) and the head folds the blocks at their w0
        offsets, so folding again here would be harmless (idempotent
        maximum) but would also mask a missing reply. Guarded so the two
        paths cannot both claim to be the one that works. Called every
        propose by :meth:`_propose_legacy`, :meth:`_propose_orchestrated`
        and :meth:`_propose_zero_peak_skip`; it does work only on the
        single-process path.

        Args:
            new_state (GFState): The propose's output state; its cold-lnL
                peak (``band_info``) is raised IN PLACE.
        """
        if getattr(self, "fanout_active", False):
            return
        pk = getattr(self, "_cold_lnl_block_peak", None)
        if pk is None:
            return
        view = cold_band_lnl(new_state, self.branch_name)
        if view is None or np.shape(pk) != np.shape(view.peak):
            return
        np.maximum(view.peak, pk, out=view.peak)

    def _update_search_band_shutoff(self, model, new_state,
                                    band_counts) -> None:
        """Freeze a (walker, band) whose cold-chain lnL GAIN has converged.

        Between walkers: carries decisions, in the search (``group``).

        USER RULING 2026-09-24, superseding the source-count criterion this
        started as: the quantity that has to converge is the **lnL of the
        (band, walker)**, not its leaf count. A count can sit still for
        many iterations while the sampler is still materially improving the
        fit of the sources it already has -- refining a blend, splitting a
        confused pair -- and freezing RJ there would end the search in a
        band that was still paying.

        THE STATISTIC (user ruling 2026-10-10) is the band's likelihood GAIN
        over the empty model under the walker's CURRENT noise,

            G = 1/2 <d|d> - 1/2 <r|r>   over the band's window,

        positive when the templates explain power and exactly 0 in a band no
        template touches. It replaced the residual term ``-1/2 <r|r>``,
        which a band of ~2,780 pixels puts at ~-1,400 nats: a relative noise
        change ``eps`` moved it by ~-1,400 * eps with no GB change, so when
        the cycle-end noise block LOWERED the foreground (9mo gb_search_2)
        every pair fell below its stale best and shut as "converged" within
        three cycles whatever the GB moves did. At a fixed noise the data
        term is a constant and G has the residual term's increments exactly
        (same decisions); when the noise drops G rises by ``eps * G`` and sets
        a fresh best by itself, no re-baseline needed; when it rises G falls
        and the band may shut, which is accepted. The leaf-cap gate and the
        per-band empty-band valve keep the residual term.

        THE CRITERION is the cap gate's own lnL-plateau test, per
        (walker, band) and scoped to the current recipe step: the band's
        cold-chain gain must fail to beat its running best by more than
        ``_shutoff_ll_tol`` for ``search_shutoff_conv_iter`` CONSECUTIVE
        iterations. Any qualifying improvement zeroes the counter.

        The tolerance defaults to ``leaf_cap_ndim / 2`` -- D/2 = 4.0 for
        GBs, the lnL a genuinely new D-parameter source has to buy. That is
        deliberately the SAME threshold the leaf cap uses, so the two
        features cannot disagree about what counts as an improvement worth
        waiting for. ``GB_SEARCH_BAND_SHUTOFF_LL_TOL`` overrides it.

        OCCUPANCY GUARD (``GB_SEARCH_BAND_SHUTOFF_REQUIRE_OCC``, default
        on): an EMPTY band's gain does not improve either (it is 0), so
        without this every empty band would freeze itself after one
        patience window -- and an empty band is exactly where an
        undiscovered source lives. This is the ghost-increment failure the
        cap gate's engagement latch exists to stop, in its valve form.

        THE GAIN comes from the cap gate's stash (``_stage_band_gain``, next
        to the residual term ``_stage_band_lls`` it is formed from), computed
        once per iteration for both features (see ``_update_band_leaf_caps``).
        If that gate did not run this iteration the statistic is recomputed
        here rather than replayed stale; if it cannot be obtained at all
        the valve does nothing, which is the permissive direction.

        The running best and the streak are PER-STEP and, since
        2026-09-27, PERSISTED: they live in
        ``band_info['band_shutoff_best_w'] / ['band_shutoff_streak_w']``
        and ride the saver's ordinary band-array channel. A restart now
        resumes the window instead of re-earning it.

        That reverses the original ruling, and deliberately. Re-earning is
        the permissive direction and cannot lose a source, but it also made
        the valve unable to close at all on jobs shorter than
        ``search_shutoff_conv_iter + 1`` iterations -- which, on the 6mo
        run's ~1.8 h iteration, is every job under about seven hours. The
        step stamp still releases the whole window whenever the recipe step
        changes, so nothing here can outlive the configuration it was
        measured under.

        THE ALL-WALKER RULE (``GB_SEARCH_BAND_SHUTOFF_ALL_WALKERS``, default
        1): a band shuts on every walker only when every walker holding a
        source in it is converged at the same judge, and a shut band
        reopens on all walkers when one stops being converged
        (:meth:`_ColdBandLnL.judge`). A record learned under an older valve
        window rule is re-based once per store and that step is not judged
        (:meth:`_relearn_valve_window_once`). While the galfor ratchet sets
        ``rj_shutoff_min_freq`` the bands below it are exempt.

        9mo / 12mo launcher values: ``GB_SEARCH_BAND_SHUTOFF_PER_WALKER=1``,
        ``_CONV_ITER=3``, ``_LL_TOL=20``, ``_ALL_WALKERS=1``
        (``_REQUIRE_OCC`` unset, so on). Called once per propose by the
        designated move (``leaf_cap_update``) from the head-side propose
        bodies, after the cap gate. Returns at once unless
        :attr:`_search_shutoff_per_walker`. Writes the shut table and
        window arrays IN PLACE in ``new_state``'s ``band_info``, publishes
        :meth:`_publish_shutoff_w_pending` and logs the ``[GB_GATE]`` /
        ``[GB_STAGE]`` lines (``GB_SEARCH_STAGE_DIAG=1`` adds one line per
        newly shut pair).

        Args:
            model: The engine model (forwarded to :meth:`_shutoff_band_lls`
                when the gain must be recomputed).
            new_state (GFState): The propose's output state; the valve is
                re-bound from its ``band_info`` first.
            band_counts (np.ndarray): ``(ntemps, nwalkers, num_bands)``
                alive-source census; row 0 (cold) is the occupancy.

        Raises:
            RuntimeError: When the cold census, the gain and the shut table
                are not the same shape.
        """
        if not self._search_shutoff_per_walker:
            return
        # ⚠ RESOLVE FROM ``new_state``, NOT FROM THE MOVE'S CACHED REFS.
        #
        # ``_arm_search_stage(state)`` and the ``_cold_lnl_view`` binding
        # both run BEFORE ``new_state = GFState(state, copy=True)``, and
        # ``GBState.__init__`` DEEP-COPIES band_info -- a new dict with
        # new arrays. So every cached reference points into the INCOMING
        # state's dict, which eryn discards the moment it adopts
        # new_state. The valve was reading and writing a throwaway.
        #
        # Measured on 6mo v9 job 659, store row 23 (iteration 1):
        #   band_cold_logl_peak_w   finite 1905 / 4928  <- the head FOLDS
        #                                                  this into
        #                                                  new_state
        #   band_cold_logl_max_w    finite    0 / 4928  <- the judge wrote
        #   band_cold_logl_w        finite    0 / 4928     the OLD dict
        #   streak_w / reset_w all 0, band_rj_shutoff_w all False
        # The judge had run minutes earlier over 1902 occupied cells and
        # by construction sets max = cur and streak += 1 on each. None of
        # it survived; only the peak, which is folded into new_state,
        # did. Same signature on 3mo jobs 653 and 658 over six
        # consecutive within-job iterations: every judge behaves like a
        # first judge, so max stays -inf, every pair "improves", the
        # streak never leaves 0 and nothing can ever shut.
        #
        # Two further consequences of the same bug: the judge saw only
        # the head's own cap_stats sample and never the multi-rank peak,
        # so 65851492's fold landed in an array nobody read; and
        # new_state's peak was never consumed or reset, so it
        # accumulated across iterations.
        _bi_new = self._band_shutoff_band_info(new_state)
        if _bi_new is not None and _bi_new.get("band_rj_shutoff_w") is not None:
            self._shutoff_band_info = _bi_new
            self._rj_band_shutoff_w = _bi_new["band_rj_shutoff_w"]
            _v_new = cold_band_lnl_from_band_info(
                _bi_new, self._rj_band_shutoff_w.shape)
            if _v_new is not None:
                self._cold_lnl_view = _v_new
        shut = self._rj_band_shutoff_w
        if shut is None:
            return
        lls = self._shutoff_band_lls(model, new_state)
        if lls is None:
            return
        occ = _to_numpy(band_counts[0]).astype(np.int64)
        if occ.shape != shut.shape or lls.shape != shut.shape:
            raise RuntimeError(
                f"{self.name}: the per-walker RJ valve received a "
                f"{occ.shape} cold census and a {lls.shape} lnL statistic "
                f"but the valve is {shut.shape}. With "
                f"GB_SEARCH_BAND_SHUTOFF_PER_WALKER all three are matched "
                f"row by row, so this would freeze a walker's band on "
                f"another walker's evidence."
            )
        tol = self._shutoff_ll_tol()
        # ---- THE VERDICT, delegated to the sub-state's tracker ----------
        # All the arithmetic lives in ``_ColdBandLnL.judge`` so there is
        # exactly ONE place the gate's logic exists, and the arrays it
        # touches are owned by ``band_info`` rather than by this move.
        #
        # ``cur`` is the WITHIN-ITERATION PEAK accumulated by every GB
        # move's repeat groups (see the observe at the add-back), not the
        # single mid-cycle sample this used to read. That sample was taken
        # at rj_fstat_search -- move 4 of 6 -- so ~2,200 s of refinement
        # from in_model_fstat and rj_prior_removal never reached the max,
        # leaving the reference permanently one partial cycle stale.
        #
        # FALLBACK: with no tracker (a hand-built state, a unit test) the
        # peak is unavailable, so seed it from this iteration's single
        # reading and judge on that -- the pre-2026-09-27 behaviour,
        # explicitly rather than by accident.
        _view = getattr(self, "_cold_lnl_view", None)
        if _view is None or _view.shape != shut.shape:
            _view = cold_band_lnl_from_band_info(
                self._shutoff_band_info, shut.shape)
        if _view is None:
            # ⚠ PUBLISH ANYWAY, THEN BAIL. ``band_shutoff_w_pending_total``
            # reads 0 both when everything converged and when nothing was
            # ever published, and a bare ``return`` here would leave the
            # counter at None -> 0 -> "stage complete" on the very first
            # check. Report every occupied pair as still pending, which is
            # the only safe reading when the record is unavailable.
            self._publish_shutoff_w_pending(shut, occ)
            if not getattr(self, "_cold_lnl_missing_warned", False):
                self._cold_lnl_missing_warned = True
                logger.warning(
                    "[GB_STAGE %s] the cold-band lnL record is unavailable "
                    "(no band_info arrays); the per-(walker, band) valve is "
                    "INERT and every occupied pair is reported as pending "
                    "so no stage can end on a counter that was never "
                    "measured.", self.name)
            return
        # ``lls`` is the GAIN (``_shutoff_band_lls``), and so is everything
        # the in-model sites folded into the peak (``_observed_band_gain``),
        # so value / max / peak are all in gain units from here on.
        #
        # ⚠ UNITS TRANSITION (2026-10-10, no migration): a store written
        # before the ruling holds ``band_cold_logl_max_w`` in RESIDUAL units
        # (~-1,400 per band, where the gain is >= ~0). The first judge after
        # the change therefore sees every pair "improve" and resets each
        # streak ONCE (one count in ``band_shutoff_reset_w``); judging is
        # normal from the next iteration. gb_search_2's fresh entry resets
        # the max anyway (``reset_valves``).
        #
        _cur_obs = np.where(np.isnan(lls), -np.inf, lls)
        # ⚠ WINDOW-RULE TRANSITION (user rulings 2026-10-13, persisted): a
        # record learned under an older window rule (``band_window_rule``
        # 1, the CENTRES rule: 3 in 4 of the 9mo sub-bands judged a gain of
        # exactly 0 on an empty window) is RE-BASED here, once per store:
        # the running max / best / peak take THIS step's gain under the new
        # geometry so the next judges compare like with like, while the
        # streaks, the reset counts and the shut set stay exactly as stored
        # ("a reset mid stage does not adjust anything about convergence /
        # turn over ... it should stay in its current state through a
        # reset"). The re-basing step itself does not judge: counting it as
        # a quiet round would advance every streak, counting it as an
        # improvement would reset every streak. The pending census is
        # published unchanged -- see :func:`relearn_valve_window`.
        if self._relearn_valve_window_once(self._shutoff_band_info,
                                           _cur_obs) is not None:
            self._publish_shutoff_w_pending(shut, occ)
            return
        np.maximum(_view.peak, _cur_obs, out=_view.peak)
        # THE ALL-WALKER RULE (Mike 2026-10-17): the convergence criterion
        # stays per (walker, band); a band shuts on every walker only at a
        # judge where every walker holding a source in it is converged, and
        # a shut band reopens on every walker as soon as one of them is not.
        # GB_SEARCH_BAND_SHUTOFF_ALL_WALKERS=0 restores the per-walker valve.
        # See _ColdBandLnL.judge for the job-780 case behind it.
        converged = _view.judge(tol, self.search_shutoff_conv_iter, occ,
                                require_occ=self._shutoff_require_occ(),
                                all_walkers=self._shutoff_all_walkers())
        if _view.reopened:
            logger.info(
                "[GB_GATE %s] all-walker rule: %d shut (walker, band) pair(s) "
                "REOPENED -- their band is no longer converged on every walker "
                "(%d occupied pair(s) converged on their own streak are held "
                "open for the same reason).",
                self.name, int(_view.reopened), int(_view.held_open))
        # ---- RATCHET FLOOR (user design 2026-10-02: "maybe don't do RJ
        # shutoff during the ratchet cycles ... you can shut off bands above
        # 7 mHz if their likelihoods converge as usual"). While the galfor
        # ratchet is active the recipe step sets ``rj_shutoff_min_freq`` on
        # the GB moves; bands below it -- where the foreground lives and the
        # nudges act -- are never shut and any shut pair there is reopened
        # with a fresh streak, so that when the floor is lifted at the
        # ratchet's stop every such pair gets its full window again.
        _fmin = float(getattr(self, "rj_shutoff_min_freq", 0.0) or 0.0)
        if _fmin > 0.0:
            _exempt = self._shutoff_exempt_bands(_fmin, shut.shape[1])
            if _exempt is not None:
                _reopened = apply_shutoff_floor(converged, shut, _view.streak, _exempt)
                if _reopened or not getattr(self, "_shutoff_floor_announced", False):
                    self._shutoff_floor_announced = True
                    logger.info(
                        "[GB_GATE %s] RJ shutoff floor %.3g mHz in force (galfor "
                        "ratchet): %d of %d bands exempt from shutting; %d shut "
                        "pair(s) below the floor reopened this judgment.",
                        self.name, 1e3 * _fmin, int(_exempt.sum()), int(_exempt.size),
                        int(_reopened))
        shut[converged] = True
        self._publish_shutoff_w_pending(shut, occ)

        # ---- GATE TELEMETRY, every iteration (user request 2026-09-27:
        # "make sure there is logging info to make sure all of our gates
        # are working properly now"). One line, unconditional, so a run
        # that is NOT converging says why instead of leaving it to be
        # inferred from a shut TOTAL that moves by five a night.
        #
        # Reads only the arrays the gate just wrote, so it cannot disagree
        # with the verdict it is reporting.
        try:
            _occ = np.asarray(occ) > 0
            _n_occ = int(_occ.sum())
            if _n_occ:
                _act = _occ & ~shut
                _n_act = int(_act.sum())
                _st = _view.streak[_act] if _n_act else np.zeros(0)
                _rs = _view.resets[_act] if _n_act else np.zeros(0)
                _gap = ((_view.max - _view.value)[_act]
                        if _n_act else np.zeros(0))
                _gap = _gap[np.isfinite(_gap)]
                # The three populations an unshut pair can belong to.
                _chronic = int(((_rs > 0) & (_st < int(
                    self.search_shutoff_conv_iter))).sum()) if _n_act else 0
                _young = int(((_rs == 0) & (_st > 0)).sum()) if _n_act else 0
                _fresh = int(((_rs == 0) & (_st == 0)).sum()) if _n_act else 0
                logger.info(
                    "[GB_GATE %s] occupied %d | shut %d (%.1f%%) | active %d "
                    "-- streak p50 %.0f p90 %.0f of %d; resets/pair mean "
                    "%.2f max %d; chronic %d young %d fresh %d | "
                    "max-minus-now gain p50 %.2f p90 %.2f (tol %.2f) | "
                    "all-walker rule %s: held open %d reopened %d | "
                    "peak: %d of %d occupied cells observed this cycle "
                    "(%d walker(s) reporting)",
                    self.name, _n_occ, int((_occ & shut).sum()),
                    100.0 * float((_occ & shut).sum()) / max(_n_occ, 1),
                    _n_act,
                    float(np.percentile(_st, 50)) if _n_act else 0.0,
                    float(np.percentile(_st, 90)) if _n_act else 0.0,
                    int(self.search_shutoff_conv_iter),
                    float(_rs.mean()) if _n_act else 0.0,
                    int(_rs.max()) if _n_act else 0,
                    _chronic, _young, _fresh,
                    float(np.percentile(_gap, 50)) if _gap.size else float("nan"),
                    float(np.percentile(_gap, 90)) if _gap.size else float("nan"),
                    float(tol),
                    "on" if self._shutoff_all_walkers() else "off",
                    int(getattr(_view, "held_open", 0)),
                    int(getattr(_view, "reopened", 0)),
                    # OBSERVED, not "finite after the fold". The old count
                    # was isfinite(value) AFTER the single cap_stats fold,
                    # so it read as if every occupied cell had been
                    # observed even when only the head's walker block was
                    # reporting -- the defect could not be seen in its own
                    # telemetry. Count cells the repeat groups actually
                    # reached, and how many walkers contributed any.
                    int((_occ & np.isfinite(_view.value)
                         & (_view.value > -np.inf)).sum()),
                    _n_occ,
                    int(np.count_nonzero(
                        (np.isfinite(_view.value) & _occ).any(axis=1))),
                )
        except Exception as _e:   # telemetry must never break a propose
            logger.debug("[GB_GATE %s] summary skipped: %r", self.name, _e)
        if not np.any(converged):
            self._log_shutoff_w_spread(shut)
            return
        ws, bs = np.where(converged)
        logger.info(
            "[GB_STAGE %s] per-walker RJ shutoff: %d (walker, band) pairs "
            "converged in lnL gain within this recipe step (no improvement > "
            "%.2f for %d consecutive iterations) -- births AND deaths "
            "frozen there until the next step; %d of %d pairs now shut.",
            self.name, int(ws.size), tol, self.search_shutoff_conv_iter,
            int(shut.sum()), int(shut.size),
        )
        if os.environ.get("GB_SEARCH_STAGE_DIAG", "0") == "1":
            _max = int(os.environ.get("GB_SEARCH_STAGE_DIAG_MAX", "20"))
            be = _to_numpy(self.band_edges)
            for w, b in list(zip(ws.tolist(), bs.tolist()))[:_max]:
                logger.info(
                    "[GB_STAGE %s]   w%d band %d [%.4f,%.4f] mHz: "
                    "best=%.3f cur=%.3f occ=%d streak=%d -> SHUT",
                    self.name, w, b, be[b] * 1e3, be[b + 1] * 1e3,
                    float(_view.max[w, b]), float(_view.value[w, b]),
                    int(occ[w, b]), int(_view.streak[w, b]),
                )

    def _relearn_valve_window_once(self, band_info, current):
        """Re-base the valve record once when its window rule is outdated.

        Runs :func:`relearn_valve_window` on the judge's ``band_info`` with
        this step's gain ``current``, plus its one ``[GB_GATE]`` log line
        (with a WDM window census when the basis is WDM). A no-op (None)
        once the stamp reads the current rule, i.e. on every judge after the
        first one under it, on this store; the caller
        (:meth:`_update_search_band_shutoff`) skips the judge on the one step
        this returns a record.

        Args:
            band_info (dict): The GB ``band_info`` holding the valve record.
            current (np.ndarray): This step's ``(nwalkers, num_bands)`` gain,
                NaN folded to ``-inf``.

        Returns:
            tuple or None: ``(stored_rule, n_pairs, n_shut, n_rebased)`` from
            :func:`relearn_valve_window`, or None when nothing was re-based.
        """
        out = relearn_valve_window(band_info, current)
        if out is None:
            return None
        stored, n_pairs, n_shut, n_rebased = out
        census = ""
        try:
            bs = self._basis_settings
            if isinstance(bs, WDMSettings):
                be = _to_numpy(self.band_edges)
                args = (be, float(bs.layer_df), int(bs.ind_min_f),
                        int(bs.Nf_active))
                k0, k1 = wdm_window_layers(*args, cover=False)
                n0, n1 = wdm_window_layers(*args, cover=True)
                census = (
                    f" Under rule {stored} {int(np.sum(k1 == k0))} of "
                    f"{k0.size} sub-bands owned no layer (gain exactly 0); "
                    f"now {int(np.sum(n1 == n0))} do, "
                    f"{int(np.sum((n0 != k0) | (n1 != k1)))} changed window.")
        except Exception as exc:  # noqa: BLE001 -- telemetry only
            census = f" (window census unavailable: {exc!r})"
        logger.info(
            "[GB_GATE %s] window geometry v%d: every sub-band now owns its "
            "covering WDM layer(s) as the valve window (user ruling "
            "2026-10-13); the stored record was learned under rule %d, so "
            "re-basing the per-(walker, band) running max: "
            "band_cold_logl_max_w / band_shutoff_best_w / band_cold_logl_peak_w "
            "take this step's gain on %d of %d pairs (the rest keep their "
            "stored value); streaks, reset counts and the shut set are "
            "untouched (%d pair(s) stay shut until the next stage entry "
            "releases them) and this step is not judged.%s Stamped "
            "band_window_rule=%d (saved with the band info: a resume does "
            "not repeat this).",
            self.name, int(VALVE_WINDOW_RULE), stored, n_rebased, n_pairs,
            n_shut, census, int(VALVE_WINDOW_RULE))
        return out

    # TODO check: keep/remove/document -- galfor-ratchet shutoff floor only (rj_shutoff_min_freq > 0); GALFOR_RATCHET=0 (dropped 2026-10-03)
    def _shutoff_exempt_bands(self, fmin_hz, num_bands):
        """``(num_bands,)`` bool: bands whose CENTRE lies below ``fmin_hz``.

        Built from this move's own ``band_edges``; ``None`` (with one
        warning) when that grid does not match the valve's width, so a
        mismatched grid can never exempt the wrong bands.
        """
        try:
            edges = np.asarray(_to_numpy(self.band_edges), dtype=float).reshape(-1)
        except Exception:  # noqa: BLE001
            edges = None
        if edges is None or edges.size != int(num_bands) + 1:
            if not getattr(self, "_shutoff_floor_warned", False):
                self._shutoff_floor_warned = True
                logger.warning(
                    "[GB_GATE %s] RJ shutoff floor requested but band_edges "
                    "(%s) do not match the valve's %d bands; the floor is "
                    "NOT applied.", self.name,
                    None if edges is None else edges.size, int(num_bands))
            return None
        return (0.5 * (edges[:-1] + edges[1:])) < float(fmin_hz)

    def _shutoff_ll_tol(self) -> float:
        """lnL improvement a band must post to keep its valve open.

        Defaults to the leaf cap's own D/2 hold threshold so the two
        features share one definition of "an improvement worth waiting
        for". Env: ``GB_SEARCH_BAND_SHUTOFF_LL_TOL`` (empty = the D/2
        default, ``0.5 * leaf_cap_ndim`` = 4.0 for GBs; the 9mo / 12mo
        launchers export 20).

        Returns:
            float: The tolerance in nats.
        """
        env = os.environ.get("GB_SEARCH_BAND_SHUTOFF_LL_TOL", "").strip()
        if env:
            return float(env)
        return 0.5 * float(getattr(self, "leaf_cap_ndim", 8.0) or 8.0)

    @staticmethod
    def _shutoff_require_occ() -> bool:
        """Must a band hold a source before its valve can close?

        ``GB_SEARCH_BAND_SHUTOFF_REQUIRE_OCC`` (default 1; unset in the
        9mo / 12mo launchers). Under the all-walker rule an empty pair also
        does not vote.
        """
        return os.environ.get(
            "GB_SEARCH_BAND_SHUTOFF_REQUIRE_OCC", "1") == "1"

    @staticmethod
    def _shutoff_all_walkers() -> bool:
        """The all-walker rule (Mike 2026-10-17): a band shuts only when every
        walker holding a source in it is converged at the same judge, and
        reopens for all of them when one stops being converged. Env:
        ``GB_SEARCH_BAND_SHUTOFF_ALL_WALKERS`` (default 1; 0 = the per-walker
        valve of before; the 9mo / 12mo launchers export 1). Accepts
        ``1`` / ``true`` / ``yes`` / ``on``."""
        return os.environ.get("GB_SEARCH_BAND_SHUTOFF_ALL_WALKERS", "1").strip() in (
            "1", "true", "True", "yes", "on")

    def _shutoff_band_lls(self, model, new_state):
        """This iteration's ``(nwalkers, nbands)`` cold-chain per-band GAIN.

        ``1/2 <d|d> - 1/2 <r|r>`` (user ruling 2026-10-10; see
        :meth:`_update_search_band_shutoff`), never the residual term.
        Prefers the cap gate's stash (``_stage_band_gain``, computed once per
        iteration and stamped with the propose counter, so a stale one is
        detectable); recomputes when the cap gate did not run this
        iteration; returns ``None`` -- valve inert, the permissive direction
        -- when neither is available. A stash stamped THIS propose without a
        gain (no data term on some block) is not recomputed: under the
        fan-out the head alone holds one walker block, so a head-local
        statistic would be the wrong shape.

        Never reads ``band_info['band_cold_ll']`` as a fallback: on a
        sub-layer cap grid that array is the CELL statistic the gate wrote
        over it, and on an iteration where the gate did not run it is last
        iteration's values. Either would look exactly like a converged
        band.

        In the 9mo / 12mo runs (caps off) the stash is written by the
        orchestrated head from the shipped ``cap_stats`` replies.

        Args:
            model: The engine model (for the :meth:`_cap_stats_local`
                recompute).
            new_state (GFState): The propose's output state.

        Returns:
            np.ndarray or None: float ``(nwalkers, num_bands)`` gain, or
            None when no gain is available (each failure mode warns once).
        """
        stamp = getattr(self, "_stage_band_lls_stamp", None)
        gain = getattr(self, "_stage_band_gain", None)
        stashed = (gain is not None
                   or getattr(self, "_stage_band_lls", None) is not None)
        if not (stashed and stamp == int(getattr(self, "num_proposals", 0))):
            try:
                gain = self._cap_stats_local(model, new_state).get("band_gain")
            except Exception as exc:  # never break a propose on the valve
                if not self._shutoff_w_warned_lls:
                    self._shutoff_w_warned_lls = True
                    logger.warning(
                        "[GB_STAGE %s] the per-walker RJ valve could not "
                        "obtain this iteration's per-band cold gain (%r); the "
                        "valve is inert until it can. Nothing is frozen on a "
                        "statistic that was not measured.", self.name, exc)
                return None
        if gain is None:
            if not getattr(self, "_shutoff_w_warned_gain", False):
                self._shutoff_w_warned_gain = True
                logger.warning(
                    "[GB_STAGE %s] no per-band GAIN this iteration (the data "
                    "term 1/2<d|d> is unavailable); the per-walker RJ valve is "
                    "inert rather than judged on the residual term.",
                    self.name)
            return None
        return np.asarray(gain, dtype=float)


    def _publish_shutoff_w_pending(self, shut, occ) -> None:
        """Publish the stage-convergence counter a recipe Stage reads.

        ``_shutoff_w_pending`` is the count of (walker, band) pairs that are
        OCCUPIED on the cold chain and have NOT yet converged. A recipe
        stage that wants "every band and walker is shut off" waits for this
        to reach 0, exactly as the cap-quiescence veto waits for
        ``_cap_ramp_pending``. Read it through
        :func:`~lisatools.globalfit.recipe.band_shutoff_w_pending_total`,
        which sums it over a nested move tree.

        OCCUPIED, not "all", is the load-bearing word. An EMPTY pair can
        never shut -- the judge's occupancy guard
        (:meth:`_shutoff_require_occ`, on by default) excludes it, because
        a band that has found nothing has not plateaued, it has not
        started -- so a plain "all pairs shut" criterion would be
        unreachable in any run with an empty band, which is every run. The
        empty pairs stay the nleaves-plateau gate's business.

        Published on EVERY update, including the ones where nothing
        converged and the ones before the window has filled, so a stage
        reading it can never mistake "not computed yet" for 0. It starts at
        the occupied-pair count and falls to 0. Also sets
        ``_shutoff_w_shut`` (shut pairs) and ``_shutoff_w_total``.

        Args:
            shut (np.ndarray): Bool ``(nwalkers, num_bands)`` shut table.
            occ (np.ndarray): Cold-chain source count per
                ``(walker, band)``.
        """
        self._shutoff_w_pending = int(((occ > 0) & ~shut).sum())
        self._shutoff_w_shut = int(shut.sum())
        self._shutoff_w_total = int(shut.size)

    def _log_shutoff_w_spread(self, shut) -> None:
        """Every-iteration ``[GB_STAGE]`` summary; says so while the valve is still inert.

        Logged by :meth:`_update_search_band_shutoff` on judges where no
        pair newly converged.

        Args:
            shut (np.ndarray): Bool ``(nwalkers, num_bands)`` shut table.
        """
        n = int(shut.sum())
        if n == 0:
            logger.info(
                "[GB_STAGE %s] per-walker RJ valve is currently inert: no "
                "(walker, band) has converged within this recipe step "
                "(window %d).", self.name, self.search_shutoff_conv_iter)
            return
        logger.info(
            "[GB_STAGE %s] per-walker RJ valve: %d of %d (walker, band) "
            "pairs shut; per-walker shut counts %s.",
            self.name, n, int(shut.size), shut.sum(axis=1).tolist())

    def _arm_search_stage(self, state) -> None:
        """Bind the live stage / valve references and derive the floor table.

        Runs once per propose, next to the cap arming and for the same
        reasons: the arrays live in ``state.band_info`` (so the store
        persists them and a resume restores them), the move holds live
        references that the latch mutates in place, and the derived floor
        table is rebuilt from them so a resume, a mid-run promotion and a
        multi-rank ship can never disagree about what the floor is.

        Everything here is ``None`` with both features off, which is what
        keeps the scalar-floor path bit-identical.

        Three binds, by move role:

        * per-walker stage on (off in the 9mo / 12mo runs): the stage table
          and the derived opt-SNR floor table;
        * a search-mode move that may READ the shut table but does not own
          the valve (the pure in-model moves): the shut table only, so shut
          pairs are excluded from its pick pool and subset;
        * the valve OWNERS (:attr:`_search_shutoff_per_walker`, the
          search-mode RJ moves): the shut table, the window arrays
          (:meth:`_bind_shutoff_window`) and the recipe-step stamp check,
          which releases a valve stored under a different step.

        Called once per propose by the head-side propose bodies (before
        ``new_state`` is copied; :meth:`_update_search_band_shutoff`
        re-binds from ``new_state``). Ends with :meth:`_log_stage_arm`.

        Args:
            state (GFState): The incoming state.

        Raises:
            RuntimeError: When this move owns the valve but the state carries
                no ``band_rj_shutoff_w`` array.
        """
        self._stage_table = None
        self._snr_lim_table = None
        self._rj_band_shutoff_w = None
        # Drop the window references too. They point INTO a band_info; if
        # this call is about to bind a different state (or bail out before
        # binding any), keeping them would let the next update write a
        # plateau count into an array nobody is saving any more.
        self._shutoff_band_info = None
        bi = None
        try:
            bi = state.sub_states[self.branch_name].band_info
        except (AttributeError, KeyError):
            return
        if self._stage_per_walker:
            arrays = self._stage_arrays(bi)
            if arrays is not None:
                self._stage_table = arrays[0]
                self._snr_lim_table = self._build_snr_lim_table(state)
        if self._shutoff_mask_live and not self._search_shutoff_per_walker:
            # READ-ONLY BIND for a non-RJ gb move. It gets the table so
            # the shut pairs can be excluded from its pick pool AND from
            # its subset (so shut cells are never staged, never filled,
            # never bracketed), but NONE of the ownership machinery
            # below: no window bind, no step stamp, no judge, no
            # release. Those belong to the RJ moves that own the valve.
            #
            # Without this the whole level-3 "a shut pair runs NOTHING"
            # ruling missed the two pure in-model moves -- ~47% of the
            # iteration, and on job 662 about 50 s per iteration of
            # buffer_build + cell_ll + unit_open_close spent staging
            # cells that were then never picked.
            self._rj_band_shutoff_w = bi.get("band_rj_shutoff_w")
        if self._search_shutoff_per_walker:
            shut = bi.get("band_rj_shutoff_w")
            if shut is None:
                # REQUESTED BUT UNALLOCATED. This is the one way the valve
                # can be fully configured and still do nothing, and since
                # the valve is load-bearing for the search schedule it must
                # not pass quietly: the state was built without
                # ``search_shutoff_per_walker=True``, which happens when the
                # knob reached the move but not
                # ``initialize_band_information`` (a hand-built state, or a
                # settings object the recipe read for one and not the
                # other).
                raise RuntimeError(
                    f"{self.name}: GB_SEARCH_BAND_SHUTOFF_PER_WALKER is on "
                    f"for this move, but the state carries no "
                    f"'band_rj_shutoff_w' array, so the valve would be a "
                    f"silent no-op. The state must be built with "
                    f"initialize_band_information(..., "
                    f"search_shutoff_per_walker=True) -- the same setting "
                    f"that reached the move has to reach the state."
                )
            self._rj_band_shutoff_w = shut
            # The window rides with the boolean: bound from the SAME
            # band_info, in the same breath, so a release or a reseat can
            # never leave the three describing different grids.
            self._bind_shutoff_window(bi, np.shape(shut))
            # STEP STAMP. The move stamps the serial it is running under; a
            # stored valve earned in a DIFFERENT step is released rather
            # than honoured, because the step it was measured under is over
            # (see begin_recipe_step).
            stamp = bi.get("band_shutoff_w_step")
            serial = self._recipe_step_serial
            if serial is None:
                # NOBODY ANNOUNCED A STEP. The valve still works, but it
                # never RELEASES -- and a valve that only ever closes will
                # freeze the whole search. Warn once rather than let that
                # be discovered from a run that stopped finding sources.
                if not self._shutoff_w_warned_mode:
                    self._shutoff_w_warned_mode = True
                    logger.warning(
                        "[GB_STAGE %s] the per-walker RJ valve is live but "
                        "no recipe step has announced itself, so nothing "
                        "will ever RELEASE it and every pair it shuts stays "
                        "shut for the rest of the run. A recipe step's "
                        "setup_run must call "
                        "recipe.begin_search_recipe_step(moves, serial); "
                        "a bare sample() loop should call "
                        "move.begin_recipe_step(n) itself.", self.name)
            elif stamp is not None and int(stamp[0]) != int(serial):
                self._release_search_band_shutoff(
                    f"stored step {int(stamp[0])} != current {int(serial)}")
                stamp[0] = int(serial)
        self._log_stage_arm()

    def _log_stage_arm(self) -> None:
        """Log the once-per-move ``[GB_STAGE]`` arming lines.

        Fires in BOTH modes, so a flag that did not take is impossible to
        miss -- the same rule the cap's arming log follows: the floor line
        (shared scalar or per-(walker, band) table) and, when requested,
        whether the per-walker RJ valve is live.
        """
        if self._stage_armed_logged:
            return
        self._stage_armed_logged = True
        if self._stage_per_walker and self._snr_lim_table is not None:
            coarse, fine = self._stage_snr_limits()
            logger.info(
                "[GB_STAGE %s] opt-SNR floors are PER (WALKER, BAND): "
                "%d walkers x %d bands, COARSE %.2f -> FINE %.2f after %d "
                "unchanged-count iterations.", self.name,
                *np.shape(self._snr_lim_table), coarse, fine,
                self.search_stage_min_iters)
        else:
            logger.info(
                "[GB_STAGE %s] opt-SNR floor is SHARED (scalar %.2f); "
                "GB_SEARCH_STAGE_PER_WALKER is off.",
                self.name, float(self.opt_snr_rej_samp_limit))
        if self._search_shutoff_per_walker and self._rj_band_shutoff_w is not None:
            logger.info(
                "[GB_STAGE %s] per-walker RJ shutoff valve is LIVE "
                "(%d walkers x %d bands, window %d, released at every "
                "recipe step).", self.name,
                *np.shape(self._rj_band_shutoff_w),
                self.search_shutoff_conv_iter)
        elif getattr(self, "search_shutoff_per_walker", False):
            logger.info(
                "[GB_STAGE %s] per-walker RJ shutoff valve requested but "
                "NOT live (search_mode=%s, is_rj_prop=%s). It is a "
                "SEARCH-only, RJ-only valve.", self.name,
                bool(getattr(self, "search_mode", False)),
                bool(getattr(self, "is_rj_prop", False)))

    def _live_snr_lim(self):
        """The opt-SNR floor to hand the sorter/buffer this propose.

        The ``(nwalkers, nbands)`` table when the stage schedule is live,
        otherwise the scalar the move has always passed. ONE accessor, so
        the two construction sites cannot drift apart.

        Returns:
            float or np.ndarray: ``opt_snr_rej_samp_limit`` (the 9mo / 12mo
            case: the per-walker stage is off), or the bound
            ``_snr_lim_table``.
        """
        table = getattr(self, "_snr_lim_table", None)
        if table is None:
            return self.opt_snr_rej_samp_limit
        return table

    # TODO check: keep/remove/document -- per-walker search stage only; GB_SEARCH_STAGE_PER_WALKER off (default, launchers 0)
    def _log_stage_spread(self, stage) -> None:
        """Every-iteration summary; says so when the latch is still inert."""
        n_fine = int((stage == SEARCH_STAGE_FINE).sum())
        if n_fine == 0:
            logger.info(
                "[GB_STAGE %s] search stages are currently inert: every "
                "(walker, band) is COARSE (patience %d unchanged-count "
                "iterations).", self.name, self.search_stage_min_iters)
            return
        per_w = (stage == SEARCH_STAGE_FINE).sum(axis=1)
        logger.info(
            "[GB_STAGE %s] stage spread: %d of %d (walker, band) pairs are "
            "FINE; per-walker FINE band counts %s.",
            self.name, n_fine, int(stage.size), per_w.tolist(),
        )

    def _check_rank_stage_table(self, name, table, block_width) -> None:
        """The RECEIVING end of :meth:`_snr_lim_table_for_block`.

        Exactly :meth:`_check_rank_cap_table`'s job for the stage family,
        and it exists for exactly the same reason: a rank takes the table
        out of its payload and runs, so a head that shipped the full N-row
        table would have every rank score BLOCK-LOCAL walker 0 against
        GLOBAL walker 0's floor -- every index in range, nothing raised,
        nothing logged. This is the one failure mode the multi-rank layout
        can produce invisibly, so it gets a check rather than a comment.

        Called by :meth:`_enter_rank_block` for ``snr_lim_table``,
        ``stage_table`` and ``rj_band_shutoff_w`` (the last is live in the
        9mo / 12mo runs). Logs the received shape once per process.

        Args:
            name (str): Table name, for the messages.
            table (np.ndarray or None): The shipped table.
            block_width (int): This rank's walker block width.

        Raises:
            RuntimeError: When a 2-D table's walker rows differ from
                ``block_width``.
        """
        if table is None or np.ndim(table) < 2:
            return
        _b = int(block_width)
        if int(np.shape(table)[0]) != _b:
            raise RuntimeError(
                f"{self.name}: this rank was shipped a per-walker "
                f"{name} with {int(np.shape(table)[0])} walker rows but "
                f"its walker block is {_b} wide. A rank indexes it with "
                f"BLOCK-LOCAL walker indices, so it would score its "
                f"walkers against another block's floors. The head must "
                f"slice with _snr_lim_table_for_block(table, w0, w1) "
                f"before shipping it."
            )
        if not getattr(self, "_stage_rank_logged", False):
            self._stage_rank_logged = True
            logger.info(
                "[GB_STAGE %s] rank stage tables: %d walkers x %d bands.",
                self.name, *np.shape(table))

    def _cap_stats_local(self, model, new_state):
        """The RESIDUAL-dependent half of :meth:`_update_band_leaf_caps`.

        Everything here reads this process's residual / sub-state and
        nothing else: the per-band cold-walker residual lls, the cap-cell
        statistic that drives the gate, and their dofs. Split out so the
        multi-rank fan-out can run it on each rank over that rank's walker
        block and hand the head the pieces (``band_lls`` / ``lls`` carry a
        walker axis, so the merge is a concat on axis 0 -- the gate's
        ``max(axis=0)`` over the concatenation is the N-walker max).

        Returns the dict :meth:`_update_band_leaf_caps` consumes:
        ``band_lls`` (nwalkers, num_bands), ``lls``/``dof`` (whatever grid
        drives the gate), ``band_dof`` (set as a side effect of
        :meth:`_band_residual_lls`) and ``is_cells`` -- plus ``band_gain``
        (nwalkers, num_bands), ``1/2 <d|d> + band_lls``, the per-walker RJ
        valve's statistic (user ruling 2026-10-10; None without the data
        term). The leaf-cap gate keeps reading ``band_lls`` / ``lls``.

        NO ``band_info`` writes happen here -- the head owns those, in the
        order :meth:`_update_band_leaf_caps` has always written them.

        Callers: :meth:`_gb_serve_finish` on every compute rank when the
        head requests ``cap_stats`` (in the 9mo / 12mo runs the per-walker
        valve requests it on every propose of the designated move, with the
        caps off), :meth:`_update_band_leaf_caps` without a precomputed
        dict, and :meth:`_shutoff_band_lls` as a fallback. With the 9mo /
        12mo staggered grid ``is_cells`` is True, so the cell statistic is
        computed even though no cap gate reads it.

        Args:
            model: The engine model (``analysis_container_arr`` is read).
            new_state (GFState): This process's state (a rank's block).

        Returns:
            dict: ``band_lls``, ``band_gain``, ``lls``, ``dof``,
            ``band_dof``, ``is_cells`` as described above.
        """
        # The CELL statistic drives the gate whenever the cap-cell
        # machinery is live: divisor > 1, OR divisor 1 with overlap
        # (2026-08-26 aligned-cells config -- there the band residual
        # windows can be empty on sub-layer band grids while the
        # source-attributed cell statistic stays defined).
        is_cells = (
            not self._cap_is_band_grid
            or float(getattr(self, "cap_overlap_frac", 0.0) or 0.0) > 0.0
        )

        # The per-band residual lls are computed and stored EVERY step
        # regardless of which grid drives the caps: they are the monitor's
        # series and the auditable trace, and the legacy nsigma gate's
        # tolerance is scaled by ``self._band_dof`` which this sets.
        band_lls = self._band_residual_lls(model.analysis_container_arr)
        if is_cells:
            lls, dof = self._cap_cell_lls(model, new_state, band_lls)
        else:
            lls, dof = band_lls, self._band_dof
        return {
            "band_lls": band_lls,
            "band_gain": self._band_gain(model.analysis_container_arr,
                                         band_lls),
            "lls": lls,
            "dof": dof,
            "band_dof": getattr(self, "_band_dof", None),
            "is_cells": is_cells,
        }

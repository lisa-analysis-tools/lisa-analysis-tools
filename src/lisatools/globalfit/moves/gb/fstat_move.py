"""The birth and death move with candidates from the F-statistic, and its fit.
"""

from __future__ import annotations

from typing import TYPE_CHECKING
import json
import os
import time
import logging
from contextlib import contextmanager
import numpy as np
from ....domains import FDSettings
from ....sampling.gb_two_groups import two_group_prior
from .bands import BandSorter, _RoutedBandEngine

from ..common import _to_numpy
from .common import (
    _FORCED_FSTAT_EPOCH,
    _FSTAT_CTR_TABLE_REGISTRY,
    _FSTAT_GRID_REGISTRY,
    _gb_fdot_astro_ratio_max,
)
from .fstat_births import (
    _claim_env_forced_refit,
    _evict_fstat_epochs,
    fstat_band_skip_for,
    fstat_stage_fingerprint_for,
)
from .move import GBSpecialBase, GBSpecialRJPriorMove
from .search_control import fstat_band_min_F_for

if TYPE_CHECKING:
    from typing import Optional

logger = logging.getLogger("lisatools.globalfit.moves.gbspecialstretch")


class GBSpecialRJFStatGridMove(GBSpecialRJPriorMove):
    """RJ birth move that FITS its own F-stat grid inside ``setup()``.

    Between walkers: carries the residual of one walker as a grid for births (``group``; ``all`` for
    the grid of the whole galaxy, which is fitted once).

    The offline prep (``scripts/fstat_proposal/plot_fstat_proposal_mojito.py``
    -> ``*_comb.npz`` + ``*_peaks_stacked.npz``) becomes unnecessary: on the
    first hit this move runs the full comb scan -> peak selection -> stage-B
    grid build against the **current residual**, installs the result as its
    RJ birth proposal, and then lets ``propose()`` continue normally. The
    compute cores are the library ones
    (:mod:`lisatools.sampling.fstat_gridfit`) -- nothing is reimplemented
    here; this class only decides *when* to fit and wires the result in.

    ``setup()`` runs once per ``propose()`` (``GBSpecialBase.setup`` is
    called immediately before ``rj_proposal_distribution`` is read), so the
    decision logic below is what keeps the expensive path off every hit:

    * ``fstat_refit_every <= 0`` (default): fit exactly once, ever. Only an
      epoch without a peak is followed by another one, after
      :attr:`_FSTAT_EMPTY_REFIT_EVERY` iterations.
    * otherwise: refit when the REFIT CLOCK has advanced that many ticks
      since the last fit. The clock (:meth:`_fstat_clock`) counts ELAPSED
      global-fit ITERATIONS (the ``gf_iteration`` stamp of the stage
      combine; since 2026-09-18/24 -- it was the shared per-branch propose
      census before that, and a per-instance ``num_proposals`` counter
      before that, which starved structurally and never refit), journaled
      to ``<fstat_root>/clock.json`` so it SURVIVES RESTARTS; the last-fit
      tick rides in the epoch's ``DONE.json``. The decision itself is
      :meth:`_fstat_fit_decision`. 9mo / 12mo values:
      ``GB_FSTAT_REFIT_EVERY=2`` for the search move in ``gb_search_1``,
      ``GB_SEARCH_2_FSTAT_REFIT_EVERY=4`` in ``gb_search_2`` (a stage
      profile override, ``recipe.apply_fstat_refit_every``); with
      ``GB_SEARCH_LEGS=1`` a search cycle is three iterations, so these
      refit every cycle and every second cycle. Stock default
      (``gb_no_fg``) 40.

    Each fit gets its own ``epoch_<k>`` cache directory, and the sweep
    checkpoints are salted with the epoch, so a mid-fit death resumes
    exactly where it stopped and a later epoch can never resume an earlier
    epoch's rows. A prebuilt offline grid drops in as ``epoch_0000/``.

    TWO INSTANCES IN ``full_pe`` (user ruling 2026-10-12), splitting the PE
    draw's F-stat share (``GB_PE_RJ_FSTAT_FRACTION`` x
    ``GB_PE_RJ_FSTAT_RESIDUAL_SPLIT``, see ``GFCombineMove``):

    * ``rj_fstat_pe`` -- the GB-FREE residual ("the whole galaxy"), root
      ``shared``, ``fstat_refit_every`` from ``GB_FSTAT_REFIT_EVERY_PE_GB_FREE``
      (default 0 = fit ONCE, at its first visit, never again: "The residual
      fstat will take care of low snr adjustments"), its own peak floor
      ``fstat_peak_min_snr`` from ``GB_FSTAT_PEAK_MIN_SNR_PE_GB_FREE`` (6.5).
    * ``rj_fstat_pe_residual`` -- the LIVE residual, GBs subtracted
      (:attr:`fstat_pe_residual`), root ``shared_pe_residual``, refit every
      ``GB_FSTAT_REFIT_EVERY_PE`` (150) ELAPSED iterations on this refit
      clock, at the stage's declared floor (``fstat_peak_min_snr`` None).

    ``fstat_peak_min_snr`` (``None`` = the floor in force: the stage's
    declared override, else ``FSTAT_PEAK_MIN_SNR``) is applied twice: around
    ``setup()`` (:func:`~lisatools.sampling.fstat_proposal.peak_min_snr_scope`
    -- what a FIT selects and stamps), and on LOAD in :meth:`_install`, where
    an epoch selected at a lower floor is cut to this one
    (:func:`~lisatools.sampling.fstat_gridfit.stacked_cache_at_floor`, no
    refit). The load path consults no floor otherwise, so without the second
    half a resumed store keeps whatever floor its epoch was fitted at.

    BUILT AS (``recipe.build_gb_moves``, when ``gb.fstat_fit_in_move`` /
    ``GB_FSTAT_FIT_IN_MOVE`` is on -- the default and the 9mo / 12mo
    setting; otherwise these slots are :class:`GBSpecialRJPriorMove`):
    ``rj_fstat_search`` (the search birth move: live residual,
    :attr:`fstat_search_residual`, root ``shared_search``, the designated
    ``leaf_cap_update`` move, so it also runs the per-walker valve judge),
    ``rj_fstat_pe`` and ``rj_fstat_pe_residual`` (the two PE instances
    above; ``recipe.pe_fstat_move_config``), and the replace moves
    ``rj_replace`` / ``rj_replace_pe`` when built (not in the 9mo / 12mo
    runs). All share ``fstat_fit_dir`` (``gb.fstat_fit_dir``, default
    ``<main file dir>/gb_fstat_fit``) and their epochs live under
    :attr:`_fstat_root`.

    Other env knobs read by this class (code defaults): ``GB_FSTAT_FORCE_REFIT``
    (0; one forced new epoch per fit dir and process),
    ``GB_FSTAT_FIT_PER_MOVE`` (0; per-move roots), ``GB_FSTAT_FIT_WALKERS``
    (unset = 1), ``GB_FSTAT_CTR_MAX_NODES`` (1000000; centre-table node
    cap), ``GB_FSTAT_BIRTH_RATIO_TIGHT`` (1), ``GB_FSTAT_BIRTH_RATIO_EPS``
    (0.1), ``GB_FSTAT_BIRTH_RATIO_PHASE`` (2 pi) and
    ``GB_FSTAT_BIRTH_RATIO_WMIN`` (0.05) (the birth container's
    ``fdot_astro_ratio`` tightening, :meth:`_install`), ``FSTAT_USE_SIGHET`` (1; the
    sig-het F-stat scorer); through the base class and helpers also
    ``GB_FSTAT_SEARCH_REF`` / ``GB_FSTAT_PE_REF`` (reference walker),
    ``GB_FSTAT_GB_FREE``, ``GB_FSTAT_CTR_MODE`` and ``FSTAT_PEAK_MIN_SNR``.

    Args:
        *args: Forwarded to :class:`GBSpecialRJPriorMove` /
            :class:`GBSpecialBase`.
        fstat_fit_dir: Root of the ``epoch_<k>`` grid caches. Required:
            the default ``""`` raises.
        fstat_refit_every: Refit cadence in refit-clock ticks
            (iterations); ``<= 0`` fits once. Default 0.
        fstat_fit_kwargs: Fit settings read by the fit:
            ``A_lims``, ``mc_lims`` (default ``[0.001, 1.0]`` when empty),
            ``dist_lims``, ``fdot_astro_ratio_max`` and ``build_seed`` (the
            per-rank seed of :meth:`_birth_seed`). Default None (empty).
        fstat_peak_min_snr: This move's own peak floor (SNR); None uses
            the floor in force. Default None.
        **kwargs: Forwarded to :class:`GBSpecialBase`.

    Raises:
        ValueError: When ``fstat_fit_dir`` is empty.
    """

    #: Class-level default ``False``. When True the CADENCE refit is suspended: an installed grid is kept
    #: until a FORCED refit (:meth:`arm_fstat_refit`) asks for a new epoch.
    #: Set per iteration by the galfor ratchet's recipe step (user ruling
    #: 2026-10-02: "let's run it only on the nudge step" -- job 675 refit
    #: once per cycle, ~2 h each, with only the first forced by the nudge),
    #: and cleared again when the ratchet finishes so the ordinary per-band
    #: search phase gets its cadence back. Loading an epoch from disk into a
    #: fresh process is unaffected.
    fstat_refit_only_forced = False

    def __init__(self, *args, fstat_fit_dir: str = "",
                 fstat_refit_every: int = 0,
                 fstat_fit_kwargs: Optional[dict] = None,
                 fstat_peak_min_snr: Optional[float] = None, **kwargs):
        super().__init__(*args, **kwargs)
        if not fstat_fit_dir:
            raise ValueError(
                "GBSpecialRJFStatGridMove needs fstat_fit_dir (the root for "
                "its epoch_<k> grid caches)."
            )
        self.fstat_fit_dir = str(fstat_fit_dir)
        self.fstat_refit_every = int(fstat_refit_every)
        self.fstat_fit_kwargs = dict(fstat_fit_kwargs or {})
        # this move's OWN F-stat peak floor (SNR), or None for the floor in
        # force; see the class docstring (two PE instances, 2026-10-12)
        self.fstat_peak_min_snr = (None if fstat_peak_min_snr is None
                                   else float(fstat_peak_min_snr))
        self._fstat_epoch = None
        self._fstat_last_fit_hit = -1
        # The ZERO-PEAK epoch this move is skipping on (user ruling
        # 2026-10-10), or None. See :meth:`_adopt_epoch_container`.
        self._fstat_zero_peak_epoch = None
        # Epoch F-stat center table (GB_FSTAT_CTR_MODE=epoch); installed
        # alongside the birth grids, see _install_ctr_table.
        self._fstat_ctr_table = None
        # FORCED refit (v9 per-stage profile). ``_force_refit_serial`` is the
        # recipe-step serial a refit has been REQUESTED for;
        # ``_force_refit_done`` the last one actually consumed. They differ
        # for exactly one ``setup()`` call per stage, which is what "on the
        # first F-stat call in the new stage" means.
        self._force_refit_serial = None
        self._force_refit_done = None
        self._force_refit_reason = ""

    # ---- forced refit (per-stage profile) ----------------------------------

    def arm_fstat_refit(self, serial, reason: str = "",
                        ignore_age: bool = False) -> None:
        """Request a fresh-epoch F-stat fit at this move's next ``setup()``.

        Called by the recipe's per-stage profile when the stage changes
        something the FITTED grid depends on -- today only the peak-selection
        floor (``FSTAT_PEAK_MIN_SNR``), which is read while the grid is fitted
        and then stamped into the stage-B cache.

        Why a refit rather than an env change: the stage-B cache is "load and
        return, nothing recomputed", and its loader REFUSES a ``peak_min_F``
        mismatch. A new epoch directory sidesteps both -- the new floor
        selects its peaks, the new stamp matches, and stage 1's epoch stays on
        disk, valid and unread. No file is deleted.

        Idempotent per ``serial``: re-arming the same step (a resume
        re-announces the active step) does not buy a second refit.

        ``ignore_age=True`` is the HARD form (the galfor ratchet, 2026-09-30):
        the NOISE CURVE changed, so an epoch fitted under the previous curve
        selected the wrong peaks whatever its floor or tick age says. The
        soft decline in :meth:`_consume_forced_refit` ("already fitted at the
        floor in force and not stale") is skipped for a hard arm.

        Called through ``recipe.force_fstat_refit`` by the search stage
        profile step on a peak-floor change, and by the galfor ratchet's
        step (hard). Also probed with ``hasattr`` by the launcher preflight.

        Args:
            serial (int or tuple): The recipe-step serial (or the ratchet's
                tuple) the refit is requested for; None is a no-op.
            reason: Text for the log lines. Default ``""``.
            ignore_age: The hard form. Default False.
        """
        if serial is None:
            return
        self._force_refit_serial = serial
        self._force_refit_reason = str(reason or "")
        self._force_refit_hard = bool(ignore_age)

    def _consume_forced_refit(self):
        """The epoch number a forced refit should open now, else ``None``.

        Consumes the request, so the second ``setup()`` of the same stage
        takes the ordinary cadence path. A SOFT request is declined (None)
        when the latest complete epoch was fitted at the peak floor now in
        force AND is younger than ``fstat_refit_every`` refit-clock ticks
        (the restart case); a HARD request (``ignore_age``) never is. Moves
        sharing a fit root agree on ONE new epoch per recipe step through
        ``_FORCED_FSTAT_EPOCH``. Called by :meth:`_setup_at_floor`, after
        :meth:`_fstat_fit_decision`.

        Returns:
            int or None: The epoch to open (``latest + 1``, or the one
            already opened for this step by a sibling move), or None.
        """
        serial = getattr(self, "_force_refit_serial", None)
        if serial is None or serial == getattr(self, "_force_refit_done", None):
            return None
        self._force_refit_done = serial
        # HARD arm (galfor ratchet): the noise curve moved, so the latest
        # epoch's peak list is wrong for the residual now in force whatever
        # its floor stamp and tick age say. Consumed with the request so a
        # later SOFT arm gets the ordinary decline below.
        _hard = bool(getattr(self, "_force_refit_hard", False))
        self._force_refit_hard = False
        _k_latest = self._latest_epoch()
        if _hard and _k_latest is not None:
            logger.info(
                "[V9-STAGE %s] HARD forced refit (%s): epoch %d is not "
                "reused -- its peaks were selected against a different noise "
                "curve.", self.name, self._force_refit_reason or "noise changed",
                _k_latest)
        # ⚠ RESUME. The arming decision is made against a PROCESS-GLOBAL
        # override that is None in a fresh process, so on every restart the
        # stage looks like it has just changed the peak floor and would open
        # yet another epoch -- a full comb scan (~2800 s at 6mo) per resume,
        # forever, plus an unbounded pile of epoch dirs. The authority on
        # whether a refit is actually needed is the DISK: if the latest
        # complete epoch was already fitted at the floor now in force, load
        # it. Only a genuine change refits.
        from lisatools.sampling.fstat_proposal import fstat_peak_min_F

        if _k_latest is not None and not _hard:
            _have = self._epoch_peak_min_F(self._epoch_dir(_k_latest))
            _want = float(fstat_peak_min_F())
            _floor_same = (_have is not None
                           and abs(_have - _want)
                           <= 1e-9 * max(1.0, abs(_want)))
            # ⚠ THE FLOOR IS NOT THE ONLY THING THAT GOES STALE
            # (2026-09-27). This used to decline on the floor alone, which
            # conflates the two reasons the arming fires: a genuine stage
            # change (floor moved -> refit) and a RESTART re-arming a step
            # that never changed (floor identical -> load). The second is
            # what the decline exists for. But an epoch fitted against a
            # residual many iterations old is stale whatever its floor
            # says, and reloading it hands the search a birth grid for a
            # model that has moved on.
            #
            # Staleness is measured with the SAME cadence the ordinary
            # refit uses, so the two cannot disagree about what "old"
            # means: if the cadence would have refit by now, refit.
            _age = None
            # Under the galfor ratchet the cadence is suspended
            # (fstat_refit_only_forced): then age must not turn a SOFT arm
            # (a stage re-entry on resume) into a refit either, or the
            # relaunch would pay a comb scan before its first release. The
            # nudge's HARD arm never reaches this branch.
            if (_floor_same and self.fstat_refit_every > 0
                    and not getattr(self, "fstat_refit_only_forced", False)):
                try:
                    _age = (self._fstat_clock()
                            - int(self._epoch_fit_clock(_k_latest)))
                except Exception:      # noqa: BLE001
                    _age = None
            _stale = (_age is not None and _age >= self.fstat_refit_every)
            if _floor_same and not _stale:
                logger.info(
                    "[V9-STAGE %s] forced refit requested, but epoch %d was "
                    "already fitted at F >= %.4f (SNR %.3f) -- the floor in "
                    "force -- and it is %s old against a cadence of %d. "
                    "Loading it instead of paying for another comb scan.",
                    self.name, _k_latest, _have,
                    float(np.sqrt(2.0 * _want)),
                    f"{_age} tick(s)" if _age is not None else "of unknown age",
                    self.fstat_refit_every)
                return None
            if _floor_same and _stale:
                logger.info(
                    "[V9-STAGE %s] forced refit: epoch %d carries the floor "
                    "in force (F >= %.4f) but was fitted %d tick(s) ago "
                    "against a cadence of %d, so its grid is stale for the "
                    "residual the search is now proposing into. Refitting "
                    "rather than reloading.",
                    self.name, _k_latest, _have, _age,
                    self.fstat_refit_every)
        key = (self._fstat_root, serial)
        k = _FORCED_FSTAT_EPOCH.get(key)
        if k is None:
            k_latest = self._latest_epoch()
            k = 0 if k_latest is None else int(k_latest) + 1
            _FORCED_FSTAT_EPOCH[key] = k
            logger.info(
                "[V9-STAGE %s] FORCED F-stat refit: opening epoch %d in %s "
                "(%s). The previous epoch is kept on disk; nothing is "
                "deleted.", self.name, k, self._fstat_root,
                self._force_refit_reason or "stage profile change")
        else:
            logger.info(
                "[V9-STAGE %s] FORCED F-stat refit: joining epoch %d already "
                "opened for this recipe step by a move sharing %s -- no "
                "second comb scan.", self.name, k, self._fstat_root)
        return k

    # ---- epoch bookkeeping -------------------------------------------------

    @property
    def _fstat_root(self) -> str:
        """Where this move's epochs live.

        SHARED by default (``<fit_dir>/shared``): several moves in one run
        want the SAME birth grid -- originally the search cycle's
        ``rj_prior_search`` and the PE ``rj_prior`` (today's
        ``rj_fstat_search`` / ``rj_fstat_pe``, which now have separate roots,
        below) both scored births against the same residual,
        so making each fit its own copy would pay the (potentially
        hours-scale) sweep once per move for an identical answer. Whichever
        move's ``setup()`` fires first does the fit; the rest pick it up
        from :data:`_FSTAT_GRID_REGISTRY` (same process, no disk round trip)
        or from the epoch's npz caches (fresh process / restart).

        ``GB_FSTAT_FIT_PER_MOVE=1`` restores per-move grids for the case
        where two moves genuinely need different ones.

        SEARCH AND PE DO NOT SHARE A ROOT (2026-09-21). Under
        :attr:`fstat_search_residual` the epochs are fitted to a DIFFERENT
        residual (live, not GB-free) against a DIFFERENT reference walker
        (min lnL, not max, when this was written; today the search rule
        rotates and the PE rule is random, see ``_fstat_fit_ref_rule``),
        so a PE move landing on a search epoch -- which
        the shared root guarantees, since ``full_pe`` follows ``gb_search``
        in the same store and ``_latest_epoch`` simply takes the highest
        number it finds -- would silently inherit grids built under
        semantics it does not want. The epoch FINGERPRINT catches a reused
        *sweep checkpoint*, but ``_epoch_complete`` + ``_latest_epoch`` load
        a finished epoch without ever consulting it, so the fingerprint
        alone does not close this. Separate roots do, and they also give the
        search its own epoch numbering (so an in-flight PE epoch is never
        renumbered underneath it).

        TODO (collapse the split? -- user note 2026-09-21): the exposure
        this guards is the COLD START only. It is the handoff itself that is
        dangerous: ``full_pe`` opens holding whatever the search last
        fitted, and with one root that grid is live for PE until PE's own
        cadence fires. Once PE has taken its FIRST refit under
        ``GB_FSTAT_REFIT_EVERY`` (30 iterations when this was written, so
        shortly after the handoff; the PE moves now have their own cadences,
        see the class docstring) it is back on a grid it fitted itself,
        GB-free and max-lnL, and from then on the two modes never read each
        other's epochs anyway. So the split is only really buying that opening window. If
        the PE TODO in ``recipe.py`` resolves to "PE also fits the live
        residual", this collapses back to one root outright; if PE keeps the
        GB-free grid, decide whether a forced refit at the stage handoff is
        a cheaper guarantee than carrying two roots forever.

        THE PE LIVE-RESIDUAL MOVE HAS A THIRD ROOT, ``shared_pe_residual``
        (2026-10-12; :attr:`fstat_pe_residual`). It must read neither of the
        others: ``shared`` holds the GB-free galaxy grid the ``rj_fstat_pe``
        move fits once and keeps (~43 GB resident per card on the 9mo), and
        ``_latest_epoch`` takes the highest number it finds -- landing there,
        the residual move would load the galaxy epoch as its own and, at its
        first cadence refit, open ``epoch k+1`` in the galaxy's directory and
        evict the galaxy's registry entry. ``shared_search`` holds the search
        stages' live-residual grids. Its own root also gives it its own epoch
        numbering, clock journal and registry keys.

        Returns:
            str: ``<fstat_fit_dir>/shared_pe_residual`` (live-residual PE
            move), ``<fstat_fit_dir>/shared_search`` (search moves) or
            ``<fstat_fit_dir>/shared``; ``<fstat_fit_dir>/<move name>`` under
            ``GB_FSTAT_FIT_PER_MOVE=1`` (default 0).
        """
        if os.environ.get("GB_FSTAT_FIT_PER_MOVE", "0") == "1":
            return os.path.join(self.fstat_fit_dir, self.name)
        if getattr(self, "fstat_pe_residual", False):
            return os.path.join(self.fstat_fit_dir, "shared_pe_residual")
        if self.fstat_search_residual:
            return os.path.join(self.fstat_fit_dir, "shared_search")
        return os.path.join(self.fstat_fit_dir, "shared")

    def _epoch_dir(self, k: int) -> str:
        """``<fstat_root>/epoch_<k:04d>``, the cache directory of epoch ``k``."""
        return os.path.join(self._fstat_root, f"epoch_{k:04d}")

    # TODO check: keep/remove/document -- no src callers (tests/test_fstat_multiwalker_plan.py, test_pe_two_fstat_moves.py only)
    @property
    def fstat_fit_walkers(self) -> int:
        """How many walkers' residuals one F-stat epoch is fitted to.

        ``GB_FSTAT_FIT_WALKERS``, **default 1 in BOTH modes** (user ruling
        2026-09-23): the epoch keeps being fitted to the single reference
        walker of :meth:`_fstat_fit_ref_from` -- rotating with the epoch in
        search (the MIN-lnL cold chain before 2026-10-16), a random cold
        walker per epoch in PE (2026-10-06). The multi-walker union is entirely opt-in, and at
        the default this whole path is dormant and bit-identical.

        ``1`` -- the reference walker only, today's behaviour.
        ``n > 1`` -- the ``n`` best references by :meth:`_fstat_fit_refs_from`,
        swept independently and unioned (planned: no code in the fit reads
        this property yet, so ``n > 1`` currently changes nothing).
        Unset / ``0`` / unparseable -- the default.

        WHY IT IS NOT ON BY DEFAULT. There is NO work shared between
        walkers: the F-stat kernel's ``M_upper`` term uses each walker's own
        inverse-PSD row, so W walkers costs exactly W times the evaluations.
        Fitting W is wall-clock-free only when ``n_compute >= W * R*``, with
        ``R*`` the ranks-per-fit the cadence already tolerates (4 at 6
        months) -- i.e. **W=4 wants 16 GPUs**. At the current 4 GPUs it
        would take the epoch from ~1100 s to ~3534 s, which is a visible
        slowdown bought for a 6-12% gain in distinct support. Turn it on
        when the GPUs are there, not before.
        """
        raw = os.environ.get("GB_FSTAT_FIT_WALKERS")
        if raw is not None and str(raw).strip() not in ("", "0"):
            try:
                return max(1, int(raw))
            except ValueError:
                logger.warning(
                    "%s: GB_FSTAT_FIT_WALKERS=%r is not an integer; fitting "
                    "the single reference walker.", self.name, raw)
        return 1

    # TODO check: keep/remove/document -- no src callers (tests/test_fstat_multiwalker_plan.py only)
    def _fstat_slot_dir(self, k: int, walker: int, n_slots: int) -> str:
        """Cache directory for ONE walker's sweep within epoch ``k``.

        At ``n_slots == 1`` this is the epoch directory itself, unchanged --
        no ``w##`` level appears and every existing cache key, checkpoint
        name and manifest path is byte-identical. That is the filesystem
        half of the W=1 bit-identity gate.

        Named by the GLOBAL WALKER INDEX, not the slot position: a
        mid-epoch restart whose lnL ordering shuffles among the SAME walkers
        then hits all W caches instead of none -- and a mid-epoch restart is
        exactly when the ordering shuffles.
        """
        base = self._epoch_dir(k)
        if int(n_slots) <= 1:
            return base
        return os.path.join(base, f"w{int(walker):02d}")

    # ---- the refit clock (2026-08-24) --------------------------------------
    # One journal file per fit root; seeded/written registries are
    # class-level so the search and pe instances (which share the root)
    # seed once and journal without fighting.
    _FSTAT_CLOCK_BASENAME = "clock.json"
    #: How often the refit clock is journaled to ``clock.json``.
    #:
    #: 10 -> 1 (2026-09-27). The clock is SEEDED from that journal on every
    #: process start, so journaling every 10 ticks meant a job shorter than
    #: 10 iterations contributed NOTHING: the next process re-seeded from
    #: the same stale value. Worse, the last-fit mark rides in the epoch's
    #: DONE.json and does NOT rewind, so the clock could seed BELOW it --
    #: ``clock - last_fit_hit`` goes negative and the cadence can never
    #: elapse again.
    #:
    #: Measured on 6mo v9 job 650: epoch 4 stamped clock=5 at 21:11, and
    #: the next refit did not come for EIGHTEEN HOURS -- jobs 646, 648 and
    #: the first third of 650 were spent climbing back to a value the run
    #: had already reached the previous day. Epochs 5/6/7 only resumed once
    #: one process ran long enough to pass it.
    #:
    #: A json.dump of one integer against a ~1.8 h iteration is free.
    _FSTAT_CLOCK_WRITE_EVERY = 1
    _fstat_clock_seeded: set = set()
    _fstat_clock_written: dict = {}

    def _fstat_clock(self) -> int:
        """The refit clock: **global-fit ITERATIONS**, restart-persistent.

        ``GB_FSTAT_REFIT_EVERY`` counts iterations, so ``=50`` means "refit
        every 50 iterations" in every stage (user ruling 2026-09-18).

        It used to count the shared per-branch PROPOSE census
        (:attr:`GBSpecialBase._branch_propose_counts`), which is a
        stage-dependent multiple of the iteration count and so gave the knob
        a different meaning in each stage. Measured on the two production
        runs: the 3-month run fires exactly **2.00** GB-branch proposes per
        ``gb_search`` iteration (``rj_fstat_search`` + ``rj_prior_removal``)
        and the 6-month run **3.00** (warm start adds ``rj_warm_search``), so
        the same ``=50`` refit every 25 and every 17 iterations respectively
        -- and roughly every 150 in randomized ``full_pe``, where the GB
        branch is proposed about a sixth as often. No fixed divisor can
        reconcile those, which is why this counts iterations directly.

        The iteration number is stamped down the move tree by the stage
        combine (``GFCombineMove.propose`` -> ``_prepare_child``), the only
        object eryn proposes exactly once per iteration. The census is left
        strictly alone: ``_temper_cadence_fire`` still reads it and its
        meaning must not change underneath it.

        Restart persistence is unchanged in shape: seed from
        ``<fstat_root>/clock.json`` on this process's first read, journal
        back every :attr:`_FSTAT_CLOCK_WRITE_EVERY` ticks, and the last-fit
        tick rides in the epoch's ``DONE.json``. Iterations between the last
        journal write and a crash are lost, so the budget stretches by at
        most the journal granularity and never resets.

        Only the sampling rank proposes, so the journal has a single writer;
        both grid moves journaling the same monotone value is benign.

        A move that never receives a stamp (an exotic harness, a direct unit
        -test call) falls back to counting its own visits, which is the old
        behaviour for that move alone and keeps the clock monotone.

        On a compute rank the stamp arrives in the payload's
        ``clock_vals["gf_iteration"]`` (:meth:`GBSpecialBase._enter_rank_block`).
        The seed never lands below the move's last-fit tick (warned and
        clamped), so a lagging journal cannot stall the cadence.

        Returns:
            int: The clock value (a per-branch counter shared by every move
            of the branch, see :attr:`GBSpecialBase._branch_iteration_counts`).
        """
        branch = getattr(self, "branch_name", "gb")
        counts = GBSpecialBase._branch_iteration_counts
        seen = GBSpecialBase._branch_iteration_seen
        it = getattr(self, "gf_iteration", None)
        if it is None:
            counts[branch] = int(counts.get(branch, 0)) + 1
        elif seen.get(branch) != it:
            # ELAPSED iterations, not iterations-this-branch-was-proposed-in
            # (user ruling 2026-09-24, for PE). Advance by the GAP since the
            # last stamp this branch saw, so the clock measures wall-clock
            # sampler progress rather than this move's own firing rate.
            #
            # WHY IT MATTERS, and why it is a PE-only change in practice:
            # in a SEQUENTIAL stage (gb_search) the GB move fires every
            # iteration, so the gap is always 1 and this is bit-identical
            # to the += 1 it replaces. In a RANDOM_CHOICE stage (full_pe)
            # one wrapped move is drawn per step, so the move ran ~1/N of
            # iterations and the old clock ticked ~1/N as fast -- making
            # GB_FSTAT_REFIT_EVERY mean N times more iterations there than
            # the number said. The knob now means the same thing in both.
            #
            # First stamp for a branch advances by 1, not by ``it``: the
            # clock is a cadence counter, not an absolute iteration index,
            # and it is seeded from the journal across restarts.
            _prev = seen.get(branch)
            _gap = 1 if _prev is None else max(int(it) - int(_prev), 1)
            seen[branch] = it
            counts[branch] = int(counts.get(branch, 0)) + _gap
        root = self._fstat_root
        path = os.path.join(root, self._FSTAT_CLOCK_BASENAME)
        if root not in GBSpecialRJFStatGridMove._fstat_clock_seeded:
            GBSpecialRJFStatGridMove._fstat_clock_seeded.add(root)
            stored = 0
            try:
                with open(path) as f:
                    stored = int(json.load(f).get("clock", 0))
            except (OSError, ValueError, TypeError):
                pass
            if stored > counts.get(branch, 0):
                counts[branch] = stored
            # ⚠ NEVER SEED BELOW THE LAST-FIT MARK. That mark lives in the
            # epoch's DONE.json and does not rewind, so a journal that lost
            # ground (a crash between writes, an older file restored) would
            # make ``clock - _fstat_last_fit_hit`` NEGATIVE and the cadence
            # could never elapse again -- silently, with no error and no
            # refit, which is exactly the 18-hour stall measured on job 650.
            # Belt to the WRITE_EVERY=1 brace above.
            _lf = int(getattr(self, "_fstat_last_fit_hit", -1) or -1)
            if _lf > counts.get(branch, 0):
                logger.warning(
                    "[FSTAT_CLOCK] journal said %d but the last fit was "
                    "stamped at %d; clamping the clock up so the cadence "
                    "can elapse. A clock behind its own last-fit mark can "
                    "never refit again.", counts.get(branch, 0), _lf)
                counts[branch] = _lf
        clock = int(counts.get(branch, 0))
        last_written = GBSpecialRJFStatGridMove._fstat_clock_written.get(
            root, -self._FSTAT_CLOCK_WRITE_EVERY)
        if clock - last_written >= self._FSTAT_CLOCK_WRITE_EVERY:
            GBSpecialRJFStatGridMove._fstat_clock_written[root] = clock
            try:
                os.makedirs(root, exist_ok=True)
                with open(path, "w") as f:
                    json.dump(dict(clock=clock), f)
            except OSError as exc:  # journal is bookkeeping, never fatal
                logger.warning("%s: could not journal the refit clock (%r)",
                               self.name, exc)
        return clock

    def _epoch_fit_clock(self, k: int) -> int:
        """The refit-clock value epoch ``k`` was fitted at (its DONE.json).

        Missing manifest / pre-clock manifest (no ``"clock"`` key) -> 0:
        an epoch of unknown age has no budget left, so the first
        ``fstat_refit_every`` ticks of sampling on top of it trigger the
        refit — exactly right for stores fitted before this clock existed.

        Args:
            k: The epoch number.

        Returns:
            int: The stamped clock, or 0.
        """
        try:
            with open(os.path.join(self._epoch_dir(k), "DONE.json")) as f:
                return int(json.load(f).get("clock", 0))
        except (OSError, ValueError, TypeError):
            return 0

    def _epoch_manifest_walker(self, k: int):
        """The GLOBAL walker epoch ``k``'s grid was fitted to (its DONE.json
        ``walker_ref``), or ``None`` when the manifest is missing, unreadable
        or records none (the ``_already_fitted`` short circuit writes None).

        Read by :meth:`_install_ctr_table` to score a loaded epoch's centre
        table through the walker its grid was fitted to.

        Args:
            k: The epoch number.

        Returns:
            int or None: The global walker index.
        """
        try:
            with open(os.path.join(self._epoch_dir(k), "DONE.json")) as f:
                w = json.load(f).get("walker_ref")
            return None if w is None else int(w)
        except (OSError, ValueError, TypeError):
            return None

    def _epoch_n_peaks(self, k: int):
        """How many peaks epoch ``k``'s fit selected (its DONE.json
        ``n_peaks``), or ``None`` when the manifest is missing, unreadable or
        records none. ``None`` is "cannot tell", never "zero".

        Args:
            k: The epoch number.

        Returns:
            int or None: The peak count.
        """
        try:
            with open(os.path.join(self._epoch_dir(k), "DONE.json")) as f:
                n = json.load(f).get("n_peaks")
            return None if n is None else int(n)
        except (OSError, ValueError, TypeError):
            return None

    # ---- zero-peak epochs (user ruling 2026-10-10) -------------------------

    def _fstat_zero_peak_skips(self) -> bool:
        """Does a ZERO-PEAK epoch put this move on bookkeeping only?

        User ruling 2026-10-10: "when the F-stat literally has zero peaks,
        skip the F-stat RJ proposal and its in-model partner." Measured on the
        9mo job 753: gb_search_1 epochs 10-14 found 0 peaks, and
        ``rj_fstat_search`` then spent ~10 min a cycle proposing PRIOR births
        that accepted nothing, followed by an ``in_model_fstat`` pass that had
        nothing new to polish.

        The F-stat BIRTH moves only (``rj_fstat_search`` and its PE twin
        ``rj_fstat_pe``, which share this code path). ``rj_replace`` /
        ``rj_replace_pe`` share the fit dir but are not the F-stat RJ proposal
        the ruling names: they keep the historical prior fallback, unchanged.

        Returns:
            bool: True for an RJ move that is neither a replace nor a
            removal-only move.
        """
        return (bool(getattr(self, "is_rj_prop", False))
                and not bool(getattr(self, "rj_replace", False))
                and not bool(getattr(self, "rj_removal_only", False)))

    def _adopt_epoch_container(self, dist, k, n_peaks=None) -> None:
        """Install epoch ``k``'s birth distribution -- or the lack of one.

        ``dist`` is the branch-keyed ``{branch: container}`` an epoch install
        assembles (what :data:`_FSTAT_GRID_REGISTRY` stores), or ``None`` when
        the epoch produced no birth distribution. The ONE place all three
        adoption paths decide what a missing distribution means -- the
        install, the head's cross-move reuse and the rank's directive reuse --
        so they cannot disagree.

        * a distribution: installed; any zero-peak skip is cleared, so an
          epoch WITH peaks restores normal behaviour with no residue;
        * none, and the epoch has LITERALLY zero peaks (``n_peaks`` from the
          fit, else the epoch's DONE.json) on an F-stat birth move
          (:meth:`_fstat_zero_peak_skips`): ``rj_proposal_distribution`` stays
          ``None`` -- NOT the prior -- and ``_fstat_zero_peak_epoch`` arms the
          bookkeeping-only propose (:meth:`GBSpecialBase._propose_zero_peak_skip`);
        * none otherwise (a peak count that cannot be read, or a replace
          move): the historical PRIOR fallback, so births still happen and
          the epoch stays complete rather than turning into a refit loop.
          ``priors`` / ``gpu_priors`` are ALREADY branch-keyed dicts
          (recipe.py builds them as ``{"gb": ...}`` and hands them to the
          removal move unwrapped), so they are assigned straight through --
          re-wrapping them would nest a dict where a distribution is expected.

        Args:
            dist (dict or None): ``{branch: container}`` or None.
            k (int): The epoch number.
            n_peaks (int, optional): The epoch's peak count; read from its
                ``DONE.json`` when None. Default None.
        """
        if dist is not None:
            self.rj_proposal_distribution = dist
            self._fstat_zero_peak_epoch = None
            return
        if n_peaks is None:
            n_peaks = self._epoch_n_peaks(k)
        if (n_peaks is not None and int(n_peaks) == 0
                and self._fstat_zero_peak_skips()):
            logger.warning(
                "%s: F-stat fit epoch %d has 0 peaks, so there is no birth "
                "distribution; F-stat RJ births/deaths and the in-model "
                "partner are SKIPPED (bookkeeping only) until an epoch with "
                "peaks is installed. NOT falling back to the prior.",
                self.name, k,
            )
            self.rj_proposal_distribution = None
            self._fstat_zero_peak_epoch = int(k)
            return
        logger.warning(
            "%s: F-stat fit epoch %d produced no birth distribution "
            "(%s peaks); falling back to the prior for births.",
            self.name, k, n_peaks,
        )
        self.rj_proposal_distribution = (
            self.priors if not self.backend.uses_cuda else self.gpu_priors
        )
        self._fstat_zero_peak_epoch = None

    @staticmethod
    def _epoch_complete(d: str) -> bool:
        """An epoch is done when its stage-B npz OR its manifest exists.

        The manifest covers the legitimate zero-peak case, where no
        ``*_peaks_stacked.npz`` is ever written but the fit did run and must
        not be repeated forever.

        THIS PROCESS's own decision only (``_fstat_fit_decision``: load vs
        refit). The OR is deliberately permissive -- a half-written epoch of
        THIS process resumes its own checkpoints -- so it is NOT the test a
        rank may apply to another process's directory; that one is
        :meth:`_epoch_missing_for_ranks`.

        Spelled through ``fstat_gridfit``'s own :func:`stacked_grid_path`, the
        single place that names this file -- the same one
        ``run_fstat_grid_fit`` short-circuits on and ``stage_b_complete``
        tests, so this predicate and that one can differ only in the trailing
        ``or DONE.json``, which is the zero-peak case above.

        Args:
            d: An epoch directory.

        Returns:
            bool: True when the stacked npz or ``DONE.json`` exists.
        """
        from lisatools.sampling.fstat_gridfit import stacked_grid_path

        return (os.path.exists(stacked_grid_path(d))
                or os.path.exists(os.path.join(d, "DONE.json")))

    @staticmethod
    def _epoch_missing_for_ranks(d: str):
        """The artifact a RANK is still missing in epoch dir ``d``, or ``None``.

        The rank-side half of the completeness contract, and strictly
        stronger than :meth:`_epoch_complete`. The head writes the stage-B
        npz FIRST (inside ``run_fstat_grid_fit``) and ``DONE.json`` LAST, so
        "npz present, manifest absent" is exactly the mid-write state a rank
        must refuse -- and it is the state ``_epoch_complete``'s OR accepts.
        Both artifacts are therefore required:

        * no ``DONE.json`` -> the head has not finished this epoch;
        * ``DONE.json`` but no ``*_peaks_stacked.npz`` -> refuse UNLESS the
          manifest records ``n_peaks == 0``, the legitimate zero-peak epoch
          for which no npz is ever written (the head then falls back to the
          prior for births and the rank must do the same, not die).

        The manifest is only read in that second case, so the common path is
        two ``os.path.exists`` calls.

        The npz is named through ``fstat_gridfit``'s :func:`stacked_grid_path`
        for the same reason :meth:`_epoch_complete` does: one spelling, so a
        rank can never wait on a file the head does not write.

        Args:
            d: An epoch directory.

        Returns:
            str or None: ``"DONE.json"``, the stacked npz basename, or None
            when nothing is missing.
        """
        from lisatools.sampling.fstat_gridfit import stacked_grid_path

        manifest = os.path.join(d, "DONE.json")
        if not os.path.exists(manifest):
            return "DONE.json"
        stacked_path = stacked_grid_path(d)
        stacked = os.path.basename(stacked_path)
        if os.path.exists(stacked_path):
            return None
        try:
            with open(manifest) as f:
                if int(json.load(f).get("n_peaks", -1)) == 0:
                    return None
        except (OSError, ValueError, TypeError):
            pass
        return stacked

    def _latest_epoch(self):
        """The highest ``epoch_<k>`` number under :attr:`_fstat_root`, or None.

        Any ``epoch_<digits>`` directory counts, complete or not.

        Returns:
            int or None: The epoch number, or None when there is none.
        """
        root = self._fstat_root
        if not os.path.isdir(root):
            return None
        ks = sorted(int(n.split("_")[1]) for n in os.listdir(root)
                    if n.startswith("epoch_") and n[6:].isdigit())
        return ks[-1] if ks else None

    @staticmethod
    def _epoch_peak_min_F(d: str):
        """The peak floor epoch dir ``d`` was FITTED at, or ``None``.

        ``None`` means "cannot tell" -- no stage-B cache yet (a mid-fit or
        zero-peak epoch), or a cache written before the stamp existed. Every
        caller must treat that as "assume it differs", never as a match.

        Args:
            d: An epoch directory.

        Returns:
            float or None: The stacked npz's ``peak_min_F`` (F units).
        """
        from lisatools.sampling.fstat_gridfit import stacked_grid_path

        try:
            path = stacked_grid_path(d)
            if not os.path.exists(path):
                return None
            with np.load(path, allow_pickle=False) as z:
                if "peak_min_F" not in z:
                    return None
                return float(z["peak_min_F"])
        except Exception as exc:  # noqa: BLE001 -- a probe, never a failure
            logger.debug("epoch %s: peak_min_F unreadable (%r)", d, exc)
            return None

    def _epoch_peaks_at_floor(self, k: int, min_F: float):
        """How many of epoch ``k``'s peak boxes reach ``min_F`` (F units), or
        ``None`` when that cannot be read (no stage-B npz, no ``peak_F``).

        The count a LOAD under this move's own floor installs (see
        :meth:`_install`); ``0`` is what arms the zero-peak skip there, the
        same as a fit that selected nothing. ``None`` is "cannot tell", never
        "zero" (the manifest's count is then used, as before).

        Args:
            k: The epoch number.
            min_F: The floor in F units (``SNR**2 / 2``).

        Returns:
            int or None: The count, or None.
        """
        from lisatools.sampling.fstat_gridfit import stacked_grid_path

        try:
            path = stacked_grid_path(self._epoch_dir(k))
            if not os.path.exists(path):
                return None
            with np.load(path, allow_pickle=False) as z:
                if "peak_F" not in z:
                    return None
                return int((np.asarray(z["peak_F"], dtype=float)
                            >= float(min_F)).sum())
        except Exception as exc:  # noqa: BLE001 -- a probe, never a failure
            logger.debug("epoch %d: peak_F unreadable (%r)", int(k), exc)
            return None

    def _epoch_band_grid_stale(self, d: str) -> bool:
        """True when epoch dir ``d`` holds grids fitted on DIFFERENT band edges.

        The stage-B / comb npz caches store the ``band_edges`` the fit ran
        against; per-peak ``band_idx`` labels are indices into that grid, so
        any band-edge change (GB_BAND_EDGES_MODE / GB_BAND_TARGET_COUNT /
        GB_SUBBAND_DIVISOR) invalidates the whole epoch. A cache with no
        band metadata at all also counts as stale (unverifiable). Missing
        caches (e.g. a DONE.json-only zero-peak epoch) are NOT stale -- they
        carry no band-indexed state.

        Args:
            d: An epoch directory.

        Returns:
            bool: True (with a warning) when
            :func:`~lisatools.sampling.fstat_gridfit.check_cached_band_grid`
            refuses it.
        """
        from lisatools.sampling.fstat_gridfit import check_cached_band_grid

        try:
            check_cached_band_grid(d, _to_numpy(self.band_edges))
        except ValueError as exc:
            logger.warning(
                "%s: F-stat epoch cache %s is STALE under the current band "
                "grid (%s); forcing a fresh-epoch refit.", self.name, d, exc)
            return True
        return False

    #: A move that fits once tries again after so many iterations if it found no peak.
    #: In a fit that starts with noise from the prior, the first grid is made before the
    #: noise has come down, and may be empty although the data hold binaries.
    _FSTAT_EMPTY_REFIT_EVERY = 10

    def _fstat_fit_decision(self):
        """Pure decision helper -> ``(action, epoch)``.

        ``action`` is one of ``"skip"`` (keep the installed proposal),
        ``"load"`` (a complete epoch exists on disk) or ``"fit"``.
        Factored out so the state machine is table-testable without a
        sampler.

        A ZERO-PEAK epoch (``_fstat_zero_peak_epoch``, ruling 2026-10-10)
        counts as INSTALLED although ``rj_proposal_distribution`` is None:
        the refit clock must keep advancing and the cadence must still open
        the next epoch (which may find new peaks). Without the second term
        such an epoch would read as "nothing installed" and be re-LOADED on
        every propose, the clock would never be consulted and the move could
        never refit out of it.

        With something installed: ``skip`` for a fit-once move (unless its
        epoch has no peak: then the next one comes after
        ``_FSTAT_EMPTY_REFIT_EVERY`` iterations), under
        ``fstat_refit_only_forced``, or while the refit clock is within
        ``fstat_refit_every`` of the last fit; else ``fit`` of the next
        epoch. With nothing installed: ``fit`` epoch 0 on an empty root, a
        fresh epoch over a band-grid-stale latest one, ``load`` a complete
        latest epoch (a fit-once move loads the newest complete one rather
        than resume an incomplete one), else resume (``fit``) the latest.
        The forced refit (:meth:`_consume_forced_refit`) is applied by the
        caller, :meth:`_setup_at_floor`.

        Returns:
            tuple[str, int or None]: ``(action, epoch)``.
        """
        if (self.rj_proposal_distribution is not None
                or getattr(self, "_fstat_zero_peak_epoch", None) is not None):
            every = self.fstat_refit_every
            if every <= 0:
                if getattr(self, "_fstat_zero_peak_epoch", None) is None:
                    return "skip", self._fstat_epoch
                every = self._FSTAT_EMPTY_REFIT_EVERY
            if getattr(self, "fstat_refit_only_forced", False):
                # the galfor ratchet owns the refit clock: only a nudge's
                # HARD arm (consumed after this decision) opens an epoch
                return "skip", self._fstat_epoch
            # Cadence on the SHARED, restart-persistent refit clock (see
            # _fstat_clock) -- the per-instance num_proposals counter never
            # reached the cadence in production (starved by full_pe
            # random_choice, the short gb_search stage, and per-launch
            # resets).
            if self._fstat_clock() - self._fstat_last_fit_hit < every:
                return "skip", self._fstat_epoch
            return "fit", (self._fstat_epoch or 0) + 1
        k_latest = self._latest_epoch()
        if k_latest is None:
            return "fit", 0
        if self._epoch_band_grid_stale(self._epoch_dir(k_latest)):
            # Fitted against a different band grid (band-edge knobs changed
            # across a resume): NEVER load it, and do NOT resume its sweep
            # checkpoints either (their fingerprint does not cover the band
            # grid) -- start a fresh epoch directory.
            return "fit", k_latest + 1
        if self._epoch_complete(self._epoch_dir(k_latest)):
            return "load", k_latest
        if self.fstat_refit_every <= 0:
            # FIT-ONCE move (the PE galaxy grid, ruling 2026-10-12): an
            # INCOMPLETE latest epoch was opened by an earlier launch that
            # still had a cadence (the 9mo ran cadence 150 between 811cf945
            # and this change). "Fit once, ever" means the complete epoch
            # already on disk IS the one fit: load the newest complete one
            # and leave the half-fitted directory alone, rather than spend
            # hours finishing a sweep this move would never refit.
            for k in range(k_latest - 1, -1, -1):
                d = self._epoch_dir(k)
                if (os.path.isdir(d) and self._epoch_complete(d)
                        and not self._epoch_band_grid_stale(d)):
                    logger.info(
                        "%s: epoch %d is incomplete but this move fits once "
                        "(fstat_refit_every=0); loading the newest complete "
                        "epoch %d instead of resuming the sweep.",
                        self.name, int(k_latest), int(k))
                    return "load", k
        # Mid-fit death: resume the SAME epoch (its checkpoints are live).
        return "fit", k_latest

    # ---- the fit -----------------------------------------------------------

    def _fstat_call(self, model, walker_ref, *, holder=None):
        """The injectable kernel entry the library sweeps drive.

        Default: same routing as :meth:`_fstat_NM` -- the sig-het wrapper
        unwrap and the multi-shard route are both load-bearing, so this
        reuses that method rather than re-deriving the comp.

        ``FSTAT_USE_SIGHET=1`` (the DEFAULT since the 2026-08-12 ruling;
        ``=0`` restores the chunked path) swaps in the signal-het
        shared-reference F-stat: the comb/stage-B
        sweeps score through
        :func:`lisatools.sampling.fstat_gridfit.build_sighet_call_fstat`,
        which builds bucketed heterodyne references against the reference
        walker's residual once and evaluates every candidate through the
        ``gb_signal_het_fstat_get_ll`` kernel. Requires the GB comp to be a
        ``GBSignalHetComputations`` (GB_SIGHET_INMODEL=1 wiring) built with
        ``v4_knots > 0`` and a WDM basis; anything else falls back to the
        chunked path with a warning. Multi-shard holders go through
        :meth:`_RoutedBandEngine.route_sighet_fstat`, which pins the whole
        scorer to the reference walker's shard on a device-local comp
        replica; ``FSTAT_SIGHET_MULTIDEV=1`` (OPT-IN, default off pending
        the on-GPU parity gate; ``=check`` adds a pinned shadow compare;
        the 9mo / 12mo launchers export 1) fans candidate batches out over
        ALL run devices instead. Single-shard holders pass through
        unchanged.

        ``holder`` overrides the ACA the scorer reads. The multi-rank fit
        passes the replicated single-row :class:`FStatRefRowHolder`
        (``gb_fstat_ref_row``), which is scored at ``data_index =
        noise_index = 0`` -- the GLOBAL reference walker's index is NOT an
        ACA row index on any rank but its owner, and the holder removes the
        question entirely. Single-shard by construction
        (``len(linear_data_arr) == 1``), so the router passes it through.
        """
        # Default ON (2026-08-12 user ruling): the sig-het shared-reference
        # F-stat is the production scorer; FSTAT_USE_SIGHET=0 restores the
        # chunked path (and non-WDM / non-sig-het comps fall back with a
        # warning below either way).
        if os.environ.get("FSTAT_USE_SIGHET", "1") == "1":
            sig_comp = self.gb_wdm_comp
            # NOT rebound onto ``holder``: the two fallbacks below return the
            # ``_fstat_NM`` lambda, which reads ``holder is None`` to decide
            # between the walker's ACA row and a shipped one-row pair. Writing
            # the ACA into ``holder`` here would make that lambda score row 0
            # of the live ACA -- a different walker, silently.
            if holder is None:
                sig_holder, _di, _ni = (model.analysis_container_arr,
                                        int(walker_ref), int(walker_ref))
            else:
                sig_holder, _di, _ni = holder, 0, 0
            if not hasattr(sig_comp, "setup_fstat_references"):
                logger.warning(
                    "%s: FSTAT_USE_SIGHET=1 but the GB comp has no sig-het "
                    "F-stat surface (need GB_SIGHET_INMODEL=1 with "
                    "v4_knots set); falling back to the chunked F-stat.",
                    self.name)
            elif isinstance(self._basis_settings, FDSettings):
                logger.warning(
                    "%s: FSTAT_USE_SIGHET=1 is WDM-only; falling back to "
                    "the chunked F-stat.", self.name)
            else:
                band_edges = _to_numpy(self.band_edges)
                return _RoutedBandEngine.route_sighet_fstat(
                    sig_comp, sig_holder, xp=self.xp,
                    Tobs=float(self._basis_settings.Tobs),
                    f0_lims_hz=(float(band_edges[0]),
                                float(band_edges[-1])),
                    data_index=_di,
                    noise_index=_ni)
        return lambda params: self._fstat_NM(
            model, params, walker_ref, holder=holder)

    @contextmanager
    def _gb_free_residual(self, model, branches, walker_ref: int):
        """Put the reference walker's cold GB signals BACK into the residual.

        ``GB_FSTAT_GB_FREE=1`` (default ON) **and PE only**. For the duration
        of the block the
        F-stat sweep sees a residual with everything else subtracted -- MBH,
        VGB, the fitted noise and foreground -- but **no GBs**, so the peaks
        it finds are the full galactic population rather than whatever this
        one walker has not yet found.

        THE TWO MODES, STATED PLAINLY (user ruling 2026-09-21):

        * **PE** (this window OPEN, the pre-existing method): the reference
          walker's GB signals are added BACK, so the sweep sees a residual
          in which all the GBs are still in the data. Peaks = the full
          galactic population.
        * **SEARCH** (:attr:`fstat_search_residual`, window SKIPPED): the
          sweep sees the live residual with the GBs SUBTRACTED -- the model
          templates are already out of it. Peaks = only what the search has
          LEFT to find.

        The search consequence is the point of the change: the peak list
        SHRINKS as sources are found, instead of being pinned at the
        full-galaxy count forever, so each refit gets cheaper and the
        stage-B stacked tables (the 2026-09-21 OOM site,
        ``StackedFStatProposal4D``) shrink with it. The walker-independence
        argument below is what is being traded away; it was bought back by
        taking the MIN-lnL walker as the reference
        (:meth:`_fstat_fit_ref_from`), i.e. the residual that still holds
        the most unfound signal in the ensemble (since 2026-10-16 the search
        default ROTATES the reference walker by epoch, and PE picks a random
        one; see :meth:`_fstat_fit_ref_rule`).

        **Why.** The fit is scored against ONE reference walker (the
        max-likelihood one, :meth:`_fstat_reference_walker`), and its GBs are
        subtracted out. A peak another walker still needs therefore vanishes
        from the shared grid the moment the reference walker happens to find
        it -- and the walkers genuinely disagree: measured on v3 at iteration
        82, only 6 of 121 OCCUPIED bands had all 24 cold walkers agreeing on
        their leaf count (per-band spread mean(max-min) = 4.01 on a mean
        count of 6.63). Fitting the GB-free residual makes the peak list
        walker-INDEPENDENT by construction, which is the actual answer to
        that problem; the loud peaks stay available to every walker and every
        temperature and are DOWNWEIGHTED instead
        (``FSTAT_PEAK_WEIGHT_ALPHA_LATE``, w ~ sqrt(SNR) from epoch 1) rather
        than deleted.

        Costs one add + one remove of a single walker's cold sources through
        ``fill_template`` on the MAIN residual -- no sub-band buffer is
        involved. ``try/finally`` because a sweep that raises must not leave
        the residual holding signals the rest of the run assumes are gone.

        The confusing name is the existing one:
        ``remove_sources_from_residual`` REMOVES the sources from the MODEL,
        i.e. restores their signal TO the residual (``factor=+1``,
        "restoring them to the residual" in
        :meth:`adjust_sources_in_residual_buffer`).

        In the 9mo / 12mo runs the window opens only for ``rj_fstat_pe``
        (the GB-free galaxy grid, fitted once); the search move and the PE
        live-residual move skip it (:meth:`_fstat_gb_free_on`). Under the
        fan-out it runs on the reference walker's OWNER rank, inside
        :meth:`_gb_serve_fstat_ref_row`. Publishes ``_gb_free_opened`` and
        ``_gb_free_n_live``.

        Args:
            model: The engine model whose main residual is edited.
            branches (dict or None): ``{branch_name: Branch}``; without the
                branch the window is not opened.
            walker_ref: The walker (ACA row) whose cold sources are
                restored.

        Yields:
            None: The residual is GB-free for the body of the ``with``.
        """
        if (not self._fstat_gb_free_on()
                or branches is None or self.branch_name not in branches):
            # Published on BOTH paths: the multi-rank fit's head reports the
            # owner's count in its one log line, and "no window was opened"
            # must read as 0 restored signals, never as the previous fit's
            # number (see _gb_serve_fstat_ref_row).
            #
            # ``_gb_free_opened`` is the load-bearing half. A count of 0 is
            # AMBIGUOUS -- it is what GB_FSTAT_GB_FREE=0 looks like, what a
            # walker with no cold GBs looks like, and what a rank that was
            # handed no branch looks like -- so the head cannot tell "the
            # window was disabled" from "the window silently never opened"
            # out of the count alone. The flag can.
            self._gb_free_opened = False
            self._gb_free_n_live = 0
            yield
            return
        sorter = BandSorter(
            branches[self.branch_name], self.band_edges, self.band_N_vals,
            force_backend=self.force_backend,
            transform_fn=self.parameter_transforms,
            max_data_store_size=self.max_data_store_size,
            gb=self.gb, gb_wdm_comp=self.gb_wdm_comp,
            gb_fd_comp=self.gb_fd_comp,
            wdm_band_slab_layers=self.wdm_band_slab_layers,
            wdm_slab_guard_layers=self.wdm_slab_guard_layers,
            psd_shared_mirror=self.psd_shared_mirror,
            psd_mirror_parity_proposes=self.psd_mirror_parity_proposes,
            psd_mirror_parity_rows=self.psd_mirror_parity_rows,
            waveform_kwargs=self.waveform_kwargs,
            # None = no rj proposal (the BandSorter sentinel; its guard is
            # ``rj_prop is not None``, so False would be TREATED AS a
            # proposal object and crash at rj_prop.logpdf -- which it did,
            # first time this path ever executed: every launch since the
            # GB-free redesign (85b59671) hit the epoch-0 grid cache).
            rj_prop=None, keep_all_inds=False,
        )
        sel = dict(temp=0, walker=int(walker_ref), apply_inds=True)
        n_live = int(sorter.get_subset_bool(**sel).sum())
        self._gb_free_opened = True
        self._gb_free_n_live = n_live
        logger.info(
            "%s: F-stat GB-FREE residual: restoring %d cold GB signal(s) "
            "from walker %d for the sweep (GB_FSTAT_GB_FREE=0 disables).",
            self.name, n_live, int(walker_ref))
        self.remove_sources_from_residual(model, sorter, **sel)
        try:
            yield
        finally:
            self.add_sources_to_residual(model, sorter, **sel)
            logger.info("%s: F-stat GB-FREE residual: %d signal(s) removed "
                        "again; residual restored.", self.name, n_live)

    def _fstat_epoch_line(self, model, k, w_global, owner_rank, local_index,
                          lls, n_compute, cache_dir):
        """The epoch's "fit starting" INFO line, with the reference lnL.

        Auditability: the line carries the reference walker's total lnL
        (residual+PSD combination) alongside its GLOBAL index and the rank
        that owns it, so a run log shows WHICH state each epoch's grid was
        fitted against -- "same peaks after a refit" is only diagnosable with
        this visible. Split out of :meth:`_run_fstat_fit` when the global
        gather moved into the fit-only branch: it is the only consumer of
        ``lls``, and inlining it there hid the branch that actually matters.

        Args:
            model: The head's engine model.
            k (int): The epoch.
            w_global (int): Global index of the reference walker.
            owner_rank (int): The rank owning it.
            local_index (int): Its row in that rank's block.
            lls (np.ndarray): The gathered per-walker lnL (or a length-1
                NaN placeholder without a fan-out).
            n_compute (int): Number of compute ranks.
            cache_dir (str): The epoch cache directory.
        """
        try:
            # BRANCH ON THE SOURCE OF ``lls``, NOT ON ITS SIZE.
            # ``_fstat_global_reference`` reports an all-NaN LENGTH-1
            # placeholder when there is no fan-out to gather through
            # (``_propose_legacy``, ``fit.sample()``), so a ``lls.size >
            # w_global`` test first is true exactly when ``w_global == 0``
            # -- an entirely ordinary local argmax -- and the placeholder
            # then wins, dropping both numbers from the line on the path
            # most local runs take.
            if getattr(self, "fanout", None) is None:
                # No gather to do, and this process's ACA holds EVERY walker,
                # so the global index IS the row and the epoch line keeps the
                # lnL it has carried since 2026-08-24. Never attempted under
                # a fan-out: there the ACA is this rank's BLOCK, and
                # ``lls[w_global]`` would silently be another walker's number.
                _lls = _to_numpy(model.analysis_container_arr.likelihood())
                _ll_ref = float(_lls[w_global])
                _ll_spread = float(_lls.max() - _lls.min())
            elif lls.size > w_global:
                _ll_ref = float(lls[w_global])
                _ll_spread = (float(lls.max() - lls.min()) if lls.size > 1
                              else float("nan"))
            else:
                # DEFENSIVE: a placeholder shorter than the global index. No
                # head-side caller produces one today -- the gather's own
                # fallback returns ``w_global = 0`` beside a length-1
                # placeholder, which the ``elif`` above catches and already
                # reports as nan/nan. Kept so a future gather that returns a
                # short vector reports "unknown" instead of IndexError-ing
                # out of an epoch log line.
                _ll_ref = _ll_spread = float("nan")
        except Exception:
            _ll_ref, _ll_spread = float("nan"), float("nan")
        logger.info(
            "%s: F-stat grid fit epoch %d starting (walker_ref=%d GLOBAL on "
            "rank %d row %d, rule=%s, lnL=%.3f, cold-walker lnL spread=%.3f, "
            "n_compute=%d, cache %s)",
            self.name, k, w_global, owner_rank, local_index,
            self._fstat_fit_ref_rule(), _ll_ref,
            _ll_spread, n_compute, cache_dir)

    def _run_fstat_fit(self, model, k: int, branches=None):
        """Fit epoch ``k``'s F-stat grid. HEAD-side; the ranks serve commands.

        Three things differ from the single-process fit, all of them forced
        by the walker-block layout (design spec 2026-09-16):

        1. The reference walker is picked over ALL N walkers
           (:meth:`_fstat_global_reference`: rotating with the epoch in
           search, random per epoch in PE, at the defaults), not from this
           rank's local block.
        2. The whole sweep scores through the REPLICATED reference row
           (``gb_fstat_ref_row``), not the live residual -- so the GB-free
           window is opened once, on the OWNING rank, around the snapshot,
           and no rank's residual stays mutated for the hours the fit runs.
           That is why no ``_gb_free_residual`` wrapper survives here: the
           window now lives inside the op body, on the rank that owns the
           walker, and the head's own residual is never touched.
        3. BOTH sweeps are split over every compute rank: stage A per sky
           level by contiguous node range (``gb_fstat_comb``), stage B per
           Mc group by contiguous box range (``gb_fstat_stage_b``). Nothing
           of the fit runs head-only any more except the host prep, the peak
           selection and the npz writes, which are seconds.

        ORDERING IS LOAD-BEARING, twice over. The row is replicated FIRST,
        and the holder-scored ``call_fstat`` is then built HERE, before
        ``run_fstat_grid_fit`` is entered -- not lazily inside it. That is
        what makes stage A, every rank's stage B and the centre table score
        ONE residual snapshot (spec decision 6), and it is what gives
        :meth:`_fstat_stage_b_runner`'s "is this my cached scorer?" guard
        something real to compare against: with ``_fstat_ref_call`` still
        ``None`` on both sides that check would pass vacuously.

        At ONE compute rank all three collapse: the reference is the same
        walker, the holder is built from this process's own rows with no
        MPI, and ``sweep_runner`` stays ``None`` -- the serial path, whose
        grids are pinned byte-for-byte by
        ``tests/test_fstat_parallel_fit.py``'s goldens.

        The workers' holders go as soon as the last group is assembled and
        this epoch's artifacts are written (:meth:`_fstat_release_fanout`);
        the HEAD's own survives until the centre table has used it, and is
        released by ``setup()``'s ``finally``.

        A "fit" decision that lands on an ALREADY COMPLETE stage-B npz
        (``stage_b_complete``) skips all of it -- no global-reference gather,
        no row on the wire, no scorer built, no runner, no release, i.e. NOT
        ONE fan-out command -- and goes straight to ``run_fstat_grid_fit``'s
        cache short circuit, which is what this path was always going to
        reach. The centre table then replicates (and releases) its own row if
        it still needs one, deriving its own global reference for it.

        The sweep itself is
        :func:`~lisatools.sampling.fstat_gridfit.run_fstat_grid_fit` over
        the interior band span, with the epoch-salted cache fingerprint
        (epoch, GB-free flag, reference walker and the per-band stage
        terms), the per-band peak floors (``fstat_band_min_F_for``) and the
        search-only skip set (``fstat_band_skip_for``: bands shut on every
        walker, or with births off under the empty-band valve); it writes the
        epoch's ``DONE.json`` manifest (the epoch number, the reference
        walker, whether this process swept it, the compute-rank count, the
        peak count, the wall time, the propose count and the refit clock).
        Called by :meth:`_setup_epoch` on a ``fit`` decision.

        Args:
            model: The head's engine model.
            k: The epoch to fit.
            branches (dict, optional): The head's ``{branch_name: Branch}``
                (needed for the GB-free window). Default None.

        Returns:
            tuple: ``(stacked, n_peaks)`` -- the stacked grid and the peak
            count, as :func:`run_fstat_grid_fit` returns them.
        """
        from lisatools.sampling.fstat_gridfit import (
            run_fstat_grid_fit,
            stage_b_complete,
        )

        cache_dir = self._epoch_dir(k)
        os.makedirs(cache_dir, exist_ok=True)
        # BEFORE the row goes on the wire. ``run_fstat_grid_fit`` short-
        # circuits on a finished stage-B npz, and a "fit" decision can
        # legitimately land on one (a DONE.json lost beside it, an offline
        # grid dropped into the epoch dir) -- but the broadcast (~72 MB per
        # rank at 6mo) and the sig-het scorer build beside it would already
        # have been paid, for a row nothing then scores through, and a
        # gb_fstat_release would be issued for it. The completeness test
        # needs no reference row, so it runs first; it is
        # ``fstat_gridfit``'s own predicate, not a second spelling of the
        # cache path.
        _already_fitted = stage_b_complete(cache_dir)
        _fanout = getattr(self, "fanout", None)
        n_compute = 1 if _fanout is None else int(_fanout.layout.n_compute)
        band_edges = _to_numpy(self.band_edges)
        # f0_lims convention (gb.py): the interior span, band_edges[1:-1].
        f0_lims = (float(band_edges[1]), float(band_edges[-2]))
        mc_lims = self.fstat_fit_kwargs.get("mc_lims") or [0.001, 1.0]
        # THE FLAG IS PART OF THE FINGERPRINT. ``GB_FSTAT_GB_FREE`` changes
        # the RESIDUAL the sweep runs against but nothing else about the
        # sweep's inputs, so without this the two modes produce different
        # grids under the SAME cache key: flip the flag, refit at the same
        # epoch, and the checkpoint layer hands back the other mode's grid
        # with no error and no warning. Inert at epoch 0 (nothing to restore
        # when the reference walker holds no GBs) and therefore invisible
        # until the first real refit -- exactly the silent-cache-reuse case
        # the fingerprint exists to prevent.
        _gb_free = self._fstat_gb_free_on()
        t0 = time.perf_counter()
        if _already_fitted:
            # NO GATHER EITHER. ``_fstat_global_reference`` is a fan-out
            # collective, and on this path nothing consumes its answer: no row
            # is replicated, the sweep short-circuits on the finished npz
            # before it looks at a fingerprint, and ``_install_ctr_table``'s
            # fallback -- the only other consumer -- gathers for itself when
            # ``_fstat_epoch_reference`` is absent (and does not run at all
            # when ``fstat_centers.npz`` already exists). So this path issues
            # no F-stat command of any kind.
            w_global = owner_rank = local_index = None
            # THE MANIFEST'S ``walker_ref`` IS NOT THIS PROCESS'S TO INVENT on
            # this path (final review M-3). Keep whatever the process that
            # actually fitted the grid recorded, if its manifest is still
            # there and readable; otherwise ``None``, because a walker
            # gathered HERE would name the process that rewrote the manifest
            # rather than the residual the grid was scored against -- in the
            # one field whose whole job is to name that residual.
            _manifest_walker = None
            try:
                with open(os.path.join(cache_dir, "DONE.json")) as _f:
                    _manifest_walker = json.load(_f).get("walker_ref")
            except (OSError, ValueError, TypeError):
                _manifest_walker = None
            # Nothing will be scored: ``run_fstat_grid_fit`` loads the npz and
            # returns. ``call_fstat`` is a refusal rather than ``None`` so a
            # file that vanished between the two tests says WHY instead of
            # dying as a ``NoneType is not callable`` somewhere inside stage A.
            def call_fstat(*_args, **_kw):
                """Refusing stand-in scorer: the epoch was already fitted."""
                raise RuntimeError(
                    f"{self.name}: epoch {k}'s stage-B grid was complete when "
                    "the fit started, so no reference row was replicated and "
                    "no F-stat scorer was built -- and then something asked "
                    f"to score. {cache_dir} must have lost its "
                    "*_peaks_stacked.npz mid-fit.")
            # Unused by the short circuit; spelled out so a file that vanished
            # between the two tests cannot resume some OTHER walker's
            # checkpoints under this epoch's key.
            fingerprint_extra = (
                f"|epoch={k}|gbfree={int(_gb_free)}|wref=none"
                f"{fstat_stage_fingerprint_for(self)}")
            logger.info(
                "%s: F-stat epoch %d is already fitted; loading it without "
                "replicating a reference row or gathering a global "
                "reference (n_compute=%d, cache %s).",
                self.name, k, n_compute, cache_dir)
        else:
            w_global, owner_rank, local_index, lls = (
                self._fstat_global_reference(model, epoch=k))
            # PUBLISHED FOR THE CENTRE TABLE, keyed by the epoch: it must
            # score through the SAME global reference this fit used (decision
            # 6), and re-deriving it there would be a second, independently
            # gathered argmax -- true only for as long as nothing between the
            # two calls touches the ACA. The epoch key is what stops a later
            # epoch reusing this one. Cleared beside the row in ``setup()``'s
            # ``finally``.
            self._fstat_epoch_reference = (int(k), int(w_global),
                                           int(owner_rank), int(local_index))
            _manifest_walker = int(w_global)
            self._fstat_epoch_line(model, k, w_global, owner_rank,
                                   local_index, lls, n_compute, cache_dir)
            fingerprint_extra = (
                f"|epoch={k}|gbfree={int(_gb_free)}|wref={w_global}"
                f"{fstat_stage_fingerprint_for(self)}")
            self._fstat_ref_row_fanout(model, branches, w_global, owner_rank,
                                       local_index)
            # Built (and cached on ``_fstat_ref_call``) before anything can
            # score -- see ORDERING above.
            call_fstat = self._fstat_holder_call(model)
        stacked, n_peaks = run_fstat_grid_fit(
            call_fstat,
            xp=self.xp,
            # 1.0/self.df, NOT basis_settings.Tobs: the latter is absent
            # on FDSettings, and under FSTAT_FDOT_AXIS this value is no
            # longer only a node-density input -- it sets the f_mid shear
            # coefficient, so a wrong one costs acceptance on every birth.
            Tobs=1.0 / float(self.df),
            band_edges_hz=band_edges,
            f0_lims_hz=f0_lims,
            mc_lims=mc_lims,
            ratio_max=_gb_fdot_astro_ratio_max(self),
            # PER-BAND peak floor from the live stage table (None with the
            # feature off -> the global FSTAT_PEAK_MIN_SNR, unchanged).
            # There is ONE catalog for every walker, so a band takes the
            # LOOSER floor once any walker has promoted there; the
            # per-walker half of the schedule is the opt-SNR boundary,
            # which IS per row. See fstat_band_min_F.
            band_min_F=fstat_band_min_F_for(self),
            # LEVEL-3 SHUT BANDS ARE SKIPPED (user ruling 2026-09-28,
            # "no fstat refit for shutdown bands"). Shut on EVERY walker
            # only: one shared catalog, so a band a single open walker
            # could still use must keep its peaks -- OR births OFF under
            # the per-band empty-band valve (ruling 2026-10-10). Since
            # 2026-10-10 the skip covers stage A's SWEEP as well as peak
            # selection (run_comb_scan / comb_sweep_mask): on 9mo job 753
            # stage A was 22.1 of the 23 fit minutes, every node swept.
            # SEARCH only -- both valves are search-scoped, so PE gets
            # None and sweeps everything.
            band_skip=fstat_band_skip_for(self),
            cache_dir=cache_dir,
            # THE REFERENCE WALKER IS PART OF THE FINGERPRINT TOO, for the
            # same reason ``gbfree`` is: it changes the RESIDUAL the sweep
            # scores against and nothing else about the sweep's inputs.
            # Under the walker-block layout the reference is the GLOBAL
            # argmax, which moves more freely across a restart than the old
            # head-local one did -- a job that died mid-fit and came back to
            # a different best walker would otherwise resume the earlier
            # walker's IN-FLIGHT comb scan and per-rank stage-B checkpoints
            # under an unchanged cache key, silently stitching two residuals'
            # rows into one grid. With ``wref`` in the key those CHECKPOINTS
            # are invalid and each sweep restarts cleanly.
            #
            # IT NOW COVERS THE FINISHED COMB TOO. ``fingerprint_extra``
            # salts ``ckpt_fingerprint``, i.e. the in-flight PROGRESS files
            # -- and a COMPLETED ``*_comb.npz`` is not a checkpoint, so it
            # used to be reloaded on ``os.path.exists`` alone: a restart
            # whose argmax moved chose its peak BOXES from the old walker's
            # comb scan while stage B scored inside them at the new
            # reference (the ruled 2026-09-17 limitation; 6mo epoch 1 hit it
            # when the argmax moved from walker 0 to walker 2).
            # ``run_comb_scan`` now STAMPS this string into the npz and
            # ``comb_cache_usable`` refuses a mismatch, so a moved argmax
            # rescans cleanly instead of stitching two residuals' rows into
            # one fit. Affordable because stage A is split now (~12 min at
            # 6mo, against the 47 it cost serially, which is why the
            # limitation was ruled acceptable at the time).
            # ``DONE.json``'s ``walker_ref`` stays the audit trail; this is
            # the enforcement.
            fingerprint_extra=fingerprint_extra,
            epoch=k,
            # ``fanout_active`` is exactly ``n_compute > 1`` (``single`` IS
            # ``n_compute == 1``), and the runner REFUSES to be built at one
            # rank: there it would rename the group checkpoint from the
            # legacy ``stageb`` to ``stageb_g{gi}_r0`` and round-trip the
            # golden-gated serial sweep through disk for nothing.
            sweep_runner=(self._fstat_stage_b_runner(model)
                          if (self.fanout_active and not _already_fitted)
                          else None),
            # Same gate, same reason, for stage A's comb: ``fanout_active``
            # is exactly ``n_compute > 1``, and the runner REFUSES to be
            # built at one rank, where it would rename the per-level
            # checkpoint from the legacy ``comb_nsky{lv}`` to
            # ``comb_nsky{lv}_r0`` -- throwing away an in-flight comb's
            # resume -- and round-trip the serial sweep through disk for
            # nothing. Measured at 6mo epoch 1: stage A was 2804 s on ONE
            # GPU with three idle, 48% of the 5883 s epoch.
            comb_runner=(self._fstat_comb_runner(model)
                         if (self.fanout_active and not _already_fitted)
                         else None),
        )
        # NOTE: the HEAD's holder is NOT released here. The centre table
        # (``_install_ctr_table``) must score against the SAME reference and
        # the SAME row, so the caller of both (``setup()``) releases it.
        wall = time.perf_counter() - t0
        # Feed the propose timer: this runs outside every other top-level
        # span, so without it the refit lands in [GB_TIMING]'s untracked
        # remainder and reads as an unexplained stall.
        _tm = getattr(self, "_prop_timer", None)
        if _tm is not None:
            _tm.add("fstat_grid_fit", wall)
        logger.info("%s: F-stat grid fit epoch %d done in %.1fs (%d peaks)",
                    self.name, k, wall, n_peaks)
        try:
            with open(os.path.join(cache_dir, "DONE.json"), "w") as f:
                json.dump(dict(epoch=k,
                               # THIS FIT's global reference -- or, on the
                               # ``_already_fitted`` path, whatever the
                               # process that really fitted the grid recorded
                               # (``None`` when that manifest is gone, which
                               # is the usual way onto that path). Never this
                               # process's own argmax there: see the
                               # ``_manifest_walker`` note above.
                               # ``fitted_here`` says which of the two a
                               # reader is looking at, and both keys always
                               # exist so nothing has to special-case them.
                               walker_ref=_manifest_walker,
                               fitted_here=(not _already_fitted),
                               n_peaks=int(n_peaks), wall_seconds=wall,
                               num_proposals=int(self.num_proposals),
                               # how many compute ranks split stage B.
                               # DIAGNOSTIC ONLY -- nothing reads it back.
                               # A resume under a DIFFERENT count restarts
                               # each group cleanly because the per-rank
                               # checkpoint FINGERPRINT hashes the sliced
                               # inputs and node_shape (fstat_gridfit
                               # ckpt_fingerprint), so a different split is a
                               # different key; not because of this field.
                               n_compute=int(n_compute),
                               # the refit clock at fit time -- read back by
                               # _epoch_fit_clock so the cadence budget
                               # survives restarts (2026-08-24)
                               clock=int(self._fstat_clock())), f)
        except OSError as exc:  # manifest is bookkeeping, never fatal
            logger.warning("%s: could not write DONE.json (%r)", self.name, exc)
        # LAST, and only on the success path: every worker's row (and the
        # sig-het scorer cached beside it) is dead weight from here on --
        # stage A and the centre table are head-only. Not in a ``finally``:
        # a fit that died is taking the run down with it, and issuing a
        # fan-out command while THAT exception unwinds would only replace it
        # with a fan-out failure. Skipped entirely when nothing was
        # replicated: no rank holds anything to release, and the centre table
        # will take (and release) its own row.
        if not _already_fitted:
            try:
                self._fstat_release_fanout(model)
            except Exception as exc:  # noqa: BLE001 -- see below
                # A RELEASE MUST NEVER BE THE THING THAT FAILS (the same
                # principle that exempts this op from _FSTAT_OP_REQUIRES;
                # the exemption protected the served body, not the driver).
                # Unguarded, any failure here -- a worker's body raising, a
                # sequence mismatch, a pool free, even a logging error --
                # propagates out of a fit that has ALREADY written its npz
                # and DONE.json, skipping _install, the _fstat_last_fit_hit
                # belt and _install_ctr_table, and takes the run down. That
                # is the cheapest command in the protocol discarding a
                # 1 h 45 min section that succeeded. A worker that kept its
                # row loses it at the next gb_fstat_ref_row anyway, which
                # overwrites it.
                logger.warning(
                    "%s: gb_fstat_release failed after epoch %d was written "
                    "(%r); the workers keep their reference row until the "
                    "next gb_fstat_ref_row overwrites it.",
                    self.name, k, exc, exc_info=True)
        return stacked, n_peaks

    # Fields the propose-time lookup reads; the rest of the npz (node Mc /
    # sky provenance) stays on disk rather than eating device memory.
    _CTR_TABLE_DEVICE_FIELDS = (
        "f0_mHz", "phi0", "iota", "psi", "ln_A_max", "sigma_base", "ln_snr")

    def _install_ctr_table(self, k: int, model=None, branches=None):
        """Load or build epoch ``k``'s F-stat center table and install it.

        The USER RULING's "compute them once" step: ONE batched sweep over
        the birth proposal's drawable f0 support
        (:func:`lisatools.sampling.fstat_gridfit.enumerate_center_nodes` --
        every peak-box f0 node at its own F-stat argmax in (Mc, sky), plus
        the comb nodes at their scan-best sky), scored through the SAME
        ``call_fstat`` object the grids were fitted with, against the SAME
        replicated reference row (spec decision 6 -- literally the same
        :meth:`_fstat_holder_call` scorer, not a rebuilt twin). Persisted as
        ``fstat_centers.npz`` in the epoch dir, so a restart that loads a
        complete epoch loads the centers with it (in milliseconds, and
        WITHOUT building an F-stat scorer); an epoch that predates the table
        (or an offline grid dropped into ``epoch_0000``) rebuilds it here,
        replicating the reference row itself first -- AGAINST THE RESIDUAL AS
        IT STANDS AT THAT MOMENT. The reference walker is the fit's own
        (``_fstat_epoch_reference``) when this process ran the fit, else the
        walker the epoch's ``DONE.json`` records (``walker_ref``,
        :meth:`_epoch_manifest_walker`), else a fresh global reference
        gathered here; the residual itself is the current one, so on a pure
        load path it is generally not the residual the grids were fitted
        against. A row taken here is released here, and the workers' copies
        through :meth:`_fstat_release_fanout`.

        No-ops under ``GB_FSTAT_CTR_MODE=unit`` (the 9mo / 12mo launchers
        export ``epoch``). Leaves ``_fstat_ctr_table`` ``None`` when the
        epoch has no drawable support at all — the move then falls back to
        the per-unit hoist. Node count capped by ``GB_FSTAT_CTR_MAX_NODES``
        (default 1000000). Results are shared through
        ``_FSTAT_CTR_TABLE_REGISTRY``.

        Args:
            k: The epoch.
            model (optional): The head's engine model; ``None`` (the rank
                directive path) loads the npz only and never sweeps.
                Default None.
            branches (dict, optional): The head's ``{branch_name: Branch}``
                for the GB-free window of a sweep. Default None.

        Raises:
            RuntimeError: When a non-head rank would have to sweep.
        """
        if self._fstat_ctr_mode() != "epoch":
            self._fstat_ctr_table = None
            return
        key = self._epoch_dir(k)
        if key in _FSTAT_CTR_TABLE_REGISTRY:
            self._fstat_ctr_table = _FSTAT_CTR_TABLE_REGISTRY[key]
            return

        from lisatools.sampling.fstat_gridfit import (
            CENTER_TABLE_BASENAME,
            build_fstat_center_table,
        )

        # Only build the scorer when a sweep is actually needed: under
        # FSTAT_USE_SIGHET the call is a bucketed shared-reference build, far
        # too expensive to pay on the checkpoint-load path.
        need_sweep = not os.path.exists(
            os.path.join(key, CENTER_TABLE_BASENAME))
        t0 = time.perf_counter()
        _table_kwargs = dict(
            cache_dir=key, xp=self.xp,
            mc_lims=self.fstat_fit_kwargs.get("mc_lims") or [0.001, 1.0],
            max_nodes=int(os.environ.get("GB_FSTAT_CTR_MAX_NODES", "1000000")),
        )
        if need_sweep and model is not None:
            # The center sweep MUST see the SAME residual the epoch's peak
            # grids were fitted against -- the GB-FREE one (2026-08-24 fix:
            # this sweep used to run AFTER the fit's GB-free window closed,
            # so at any real refit the amplitude/SNR centers for exactly the
            # loud already-recovered peaks would have been fitted against
            # noise). Under the walker-block layout that is now literal: the
            # fit's REPLICATED reference row is still live on this rank
            # (``setup()``'s ``finally`` is what finally drops it), so the
            # centre sweep scores through the same holder at the same GLOBAL
            # reference walker, and nothing here re-derives either. A LOCAL
            # argmax would silently pick a different walker -- and its index
            # is not even a valid ACA row off that walker's owner.
            if self._fstat_ref_holder is None:
                # HEAD ONLY. ``model is not None`` is the practical guard (the
                # rank-side ``_setup_from_directive`` load passes ``None``),
                # but the fan-out below is head-only and a non-head that got
                # here would otherwise fail two frames down, inside
                # ``WalkerFanout.run``, with a message about the fan-out
                # rather than about the centre table.
                _fan = getattr(self, "fanout", None)
                if _fan is not None and not _fan.is_head:
                    raise RuntimeError(
                        f"{self.name}: _install_ctr_table's centre sweep is "
                        "HEAD-ONLY -- it replicates the reference row with a "
                        "gb_fstat_ref_row fan-out, and every other compute "
                        "rank is parked in ComputeService.serve(). A rank "
                        "loading an epoch must pass model=None "
                        "(_setup_from_directive).")
                if branches is None:
                    # ``gb_free_requested`` is ``branches is not None``, so
                    # with no branch the owner opens NO GB-free window and
                    # ``_warn_if_gb_free_missed`` stays quiet -- the centres
                    # would be scored against a residual that still has the
                    # reference walker's own GBs subtracted, with nothing
                    # anywhere to say so. No in-tree caller does this (all
                    # four pass ``branches`` whenever they pass a model), but
                    # the keyword default invites it.
                    logger.warning(
                        "%s: epoch %d's centre sweep was given no GB branch, "
                        "so no GB-free window can open for it; the centres "
                        "will be fitted against the reference walker's own "
                        "residual while the grids were not.", self.name, k)
                # A path that never ran a fit (a complete epoch being loaded,
                # a cross-move reuse, or an offline grid dropped in without a
                # centre table): replicate the row now, through exactly the
                # same global reference + ``gb_fstat_ref_row`` the fit uses.
                #
                # REUSE THE FIT'S OWN REFERENCE WHEN IT HAS ONE. When
                # ``_run_fstat_fit`` ran a real fit for THIS epoch in this
                # process it published the global argmax it used, so this
                # branch fires with the answer already in hand. Re-gathering
                # would be a second collective AND a second, independently
                # derived argmax -- decision 6's "the SAME global reference"
                # would then hold only as long as nothing between the two
                # calls touches the ACA, which nothing asserts.
                # ``_fstat_epoch_reference`` is keyed by the epoch so a stale
                # one can never be picked up; it is absent on the paths that
                # ran no fit (a load, a cross-move reuse, an
                # ``_already_fitted`` short circuit -- which deliberately
                # gathers nothing), and there this gathers once, here, for
                # the row it is about to replicate.
                _cached = getattr(self, "_fstat_epoch_reference", None)
                if _cached is not None and int(_cached[0]) == int(k):
                    _k0, w_global, owner_rank, local_index = _cached
                elif self._epoch_manifest_walker(k) is not None:
                    # A loaded epoch: score the centres through the walker
                    # its DONE.json says the grid was fitted to, whatever
                    # rule (random / min / a one-off GB_FSTAT_PE_REF=max)
                    # picked it then.
                    w_global = self._epoch_manifest_walker(k)
                    fan = getattr(self, "fanout", None)
                    owner_rank, local_index = (
                        fan.layout.owner_of(w_global)
                        if fan is not None and fan.is_head else (0, w_global))
                else:
                    # epoch=k: under the PE random rule this re-derives the
                    # walker the epoch was fitted to (the draw is per epoch).
                    w_global, owner_rank, local_index, _lls = (
                        self._fstat_global_reference(model, epoch=k))
                self._fstat_ref_row_fanout(model, branches, w_global,
                                           owner_rank, local_index)
                _release_after = True
            else:
                _release_after = False
            logger.info(
                "[FSTAT_CTR %s] epoch %d centre sweep scores through the "
                "replicated reference row (walker %s, %s)", self.name, k,
                self._fstat_ref_walker,
                "replicated here" if _release_after else "the fit's own")
            try:
                host = build_fstat_center_table(
                    self._fstat_holder_call(model), **_table_kwargs)
                if _release_after:
                    # SUCCESS ONLY, exactly as ``_run_fstat_fit`` releases
                    # its ranks: issuing a fan-out command while an exception
                    # unwinds would only replace the real error with a
                    # fan-out failure. Nothing else would ever drop these --
                    # a rank cannot tell that this was the last command.
                    try:
                        self._fstat_release_fanout(model)
                    except Exception as exc:  # noqa: BLE001
                        # AND A RELEASE MUST NEVER BE THE THING THAT FAILS
                        # (Task 8 C-1, the same guard 800 lines up on the
                        # identical call). By now the epoch's npz, DONE.json
                        # and fstat_centers.npz are ALL on disk and the
                        # stage-B hours are paid; unguarded, a worker body
                        # raising here would propagate out of setup() and
                        # take the run down while ALSO skipping the
                        # _FSTAT_CTR_TABLE_REGISTRY install below -- so the
                        # process that just built the table would fall back
                        # to the per-unit hoist. A worker that kept its row
                        # loses it at the next gb_fstat_ref_row anyway.
                        logger.warning(
                            "%s: gb_fstat_release after epoch %d's centre "
                            "sweep failed (%r); the workers keep their "
                            "reference row until the next gb_fstat_ref_row "
                            "overwrites it.", self.name, k, exc,
                            exc_info=True)
            finally:
                if _release_after:
                    # This rank's own half goes either way: ``setup()``'s
                    # ``finally`` covers the fit's row, but on this path the
                    # row was taken HERE, and it is tens of MB plus a built
                    # sig-het scorer.
                    self._fstat_release_ref_row()
        else:
            host = build_fstat_center_table(None, **_table_kwargs)
        table = None
        if host is not None:
            # Device residency: setup() runs inside the move's own propose,
            # so self.xp lands these on the run's current device (same
            # contract the buffers rely on).
            table = {name: self.xp.asarray(host[name])
                     for name in self._CTR_TABLE_DEVICE_FIELDS}
            logger.info(
                "[FSTAT_CTR %s] epoch %d center table: %d nodes, f0 "
                "%.5f-%.5f mHz, smear %.2f, ready in %.1fs", self.name, k,
                int(host["f0_mHz"].size), float(host["f0_mHz"][0]),
                float(host["f0_mHz"][-1]), self._fstat_ctr_smear(),
                time.perf_counter() - t0)
        else:
            logger.warning(
                "%s: epoch %d has no F-stat center table; the RJ distance "
                "birth falls back to the per-unit hoist.", self.name, k)
        self._fstat_ctr_table = table
        _FSTAT_CTR_TABLE_REGISTRY[key] = table

    def _birth_seed(self, k):
        """Seed for epoch ``k``'s RJ birth container; ``None`` for entropy.

        ``fstat_fit_kwargs["build_seed"]`` is the PER-RANK build seed the
        recipe copies off ``GBSettings.build_seed``
        (``communication.ranks.rank_build_seed`` -> ``stock/base.py
        ::prepare_branch_settings``), so ranks get independent birth streams
        and each epoch's re-``_install`` a fresh one -- while a resume that
        re-installs the SAME epoch on the SAME rank rebuilds the same
        container. ``0x6B62`` tags this as the BIRTH stream so it can never
        collide with ``GBSetup._build_sub_seeds``' prior children, which
        spawn off the same base.

        ``None`` (no ``general.random_seed``) keeps every birth generator on
        OS entropy, exactly as before this existed. NOT a user knob: the base
        is machine-stamped per rank.

        Args:
            k (int): The epoch.

        Returns:
            int or None: A uint32 seed from ``SeedSequence([base, k,
            0x6B62])``, or None.
        """
        base = self.fstat_fit_kwargs.get("build_seed")
        if base is None:
            return None
        return int(np.random.SeedSequence(
            [int(base), int(k), 0x6B62]).generate_state(1, dtype=np.uint32)[0])

    def _install(self, k: int, stacked=None, n_peaks=None, *,
                 sync_shutoff=True):
        """Install epoch ``k``'s birth grid (pure in-memory).

        ``sync_shutoff`` is KEYWORD-ONLY: it silently reverses the band
        shut-off semantics, so it must never be passed by position next to
        ``stacked``/``n_peaks`` (Task 2 review minor).

        ``sync_shutoff=False`` skips the band-shutoff epoch sync: under the
        multi-rank fan-out the head owns the valve and ships its state to
        the ranks, so a rank that re-synced here would silently revive
        bands the head has shut off (``run_tempering`` reads
        ``_rj_band_shutoff`` to drop grid rows). Default True = today.

        Builds the container with
        :func:`~lisatools.sampling.fstat_gridfit.build_gb_birth_distribution`
        from the epoch cache (or the just-fitted ``stacked``), cut on a load
        to this move's own peak floor, with the tightened
        ``fdot_astro_ratio`` birth draw (``GB_FSTAT_BIRTH_RATIO_*``) and the
        per-rank per-epoch seed (:meth:`_birth_seed`); adopts it
        (:meth:`_adopt_epoch_container`), records ``_fstat_epoch`` and the
        last-fit clock, and publishes it in :data:`_FSTAT_GRID_REGISTRY`.
        Called by :meth:`_setup_epoch` (head) and
        :meth:`GBSpecialBase._setup_from_directive` (ranks,
        ``sync_shutoff=False``).

        Args:
            k: The epoch.
            stacked (optional): The stacked grid a fit in this process just
                produced; None loads it from the epoch cache. Default None.
            n_peaks (int, optional): The epoch's peak count. Default None.
            sync_shutoff (bool, optional): Run the band-shutoff epoch sync.
                Default True.
        """
        from lisatools.sampling.fstat_gridfit import build_gb_birth_distribution

        # New epoch container -> re-discover the census surface.
        self._stacked_census_obj = "unset"

        # THIS MOVE'S OWN FLOOR ON A LOAD (2026-10-12): an epoch selected at a
        # lower floor is cut to it -- the 9mo's PE epoch_0000 was selected at
        # SNR 6.25 and the galaxy move now runs at 6.5 with no refit, ever.
        # Not for a grid this process just fitted (``stacked``): that one was
        # selected inside ``setup()``'s floor scope already. Head and ranks
        # (``_setup_from_directive``) build the identical move from the same
        # env, so every process cuts the same boxes.
        _own_snr = getattr(self, "fstat_peak_min_snr", None)
        _own_F = None if _own_snr is None else 0.5 * float(_own_snr) ** 2
        if stacked is None and _own_F is not None and n_peaks is None:
            n_peaks = self._epoch_peaks_at_floor(k, _own_F)

        kw = self.fstat_fit_kwargs
        container = build_gb_birth_distribution(
            cache_dir=self._epoch_dir(k),
            mc_lims=kw.get("mc_lims") or [0.001, 1.0],
            A_lims=kw.get("A_lims"),
            dist_lims=kw.get("dist_lims"),
            fdot_astro_ratio_max=kw.get("fdot_astro_ratio_max"),
            # TIGHT fdot_astro_ratio birth proposal (user ruling 2026-08-20,
            # prior unchanged): the independent U[-M, M] ratio draw scattered
            # the born fdot by +-M x fdot_gr, defeating the Mc information
            # the grids were added to carry -- <1% of 20 mHz births landed
            # within 3 sigma of a usable fdot. GB_FSTAT_BIRTH_RATIO_TIGHT=0
            # reverts; PHASE (rad of carrier-phase drift error, default one
            # cycle) sets the width, EPS the full-prior floor share.
            # Tobs = 1.0/self.df, NEVER basis_settings.Tobs: it is absent
            # on FDSettings, and the getattr default of 0.0 that used to sit
            # here did not raise -- it made RatioTightenedBirth's width
            # 1/(pi*0**2) = inf, which clips to M and SILENTLY restores the
            # untightened U[-M, M] draw the tightening exists to replace.
            tobs=1.0 / float(self.df),
            ratio_tight=(dict(
                tobs=1.0 / float(self.df),
                phase_rad=float(os.environ.get(
                    "GB_FSTAT_BIRTH_RATIO_PHASE", 2.0 * np.pi)),
                eps=float(os.environ.get("GB_FSTAT_BIRTH_RATIO_EPS", "0.1")),
                w_min=float(os.environ.get(
                    "GB_FSTAT_BIRTH_RATIO_WMIN", "0.05")),
            ) if (kw.get("fdot_astro_ratio_max") is not None
                  and float(getattr(self._basis_settings, "Tobs", 0.0)) > 0
                  and os.environ.get("GB_FSTAT_BIRTH_RATIO_TIGHT", "1") == "1")
                else None),
            use_cupy=self.backend.uses_cupy,
            stacked_live=stacked,
            # loud last-line refusal of grids fitted on a different band
            # grid (band_idx labels would silently re-label otherwise)
            expected_band_edges=_to_numpy(self.band_edges),
            # Epoch 0 fits a residual with nothing subtracted, so the loud
            # end is where the birth mass belongs; later epochs fit a
            # residual whose found sources are already gone, so the tilt
            # flattens (see peak_weight_alpha_env).
            epoch=k,
            # Per-rank, per-epoch RJ birth stream (None -> entropy, as before).
            seed=self._birth_seed(k),
            # this move's own floor on a load; None = the cache as fitted
            peak_min_F=(None if stacked is not None else _own_F),
            groups=two_group_prior(self.priors[self.branch_name]),
        )
        # Zero peaks (or a stage that produced nothing): the epoch stays
        # COMPLETE so this does not turn into a refit loop, and
        # _adopt_epoch_container decides between the zero-peak skip (F-stat
        # birth moves, ruling 2026-10-10) and the prior fallback.
        dist = None if container is None else {self.branch_name: container}
        self._adopt_epoch_container(dist, k, n_peaks)
        self._fstat_epoch = k
        # A new epoch means a new proposal grid AND a new noise/foreground
        # profile, so the high-f barren-band evidence is stale: revive here,
        # BEFORE the first propose that uses the new grid (user ruling
        # 2026-08-28). No-op when the epoch is unchanged (a resumed mid-fit
        # epoch keeps its number) or when this move carries no shutoff state.
        if sync_shutoff:
            self._band_shutoff_epoch_sync()
        # Last-fit mark on the refit clock. After a real fit DONE.json holds
        # the clock this process just journaled; on a LOAD of an existing
        # epoch it holds the clock the epoch was actually fitted at (0 for
        # pre-clock epochs -> their budget is treated as spent and the next
        # cadence window refits). Reading it back instead of re-syncing to
        # the fresh in-process counter is what lets the budget carry across
        # restarts.
        self._fstat_last_fit_hit = self._epoch_fit_clock(k)
        # Publish for the other moves sharing this fit dir (see
        # :data:`_FSTAT_GRID_REGISTRY`), so a second move cannot re-run a fit
        # that legitimately found nothing. The ASSEMBLED distribution, or
        # None when there is none: each adopter then applies its OWN rule
        # (_adopt_epoch_container) -- a birth move skips a zero-peak epoch
        # while a replace move sharing the dir takes the prior -- instead of
        # inheriting whichever answer the first installer happened to give.
        _FSTAT_GRID_REGISTRY[self._epoch_dir(k)] = (
            dist, k, n_peaks,
        )

    def setup(self, model, branches):
        """Fit / load / keep this move's F-stat epoch, at this move's floor.

        The whole decision runs inside
        :func:`~lisatools.sampling.fstat_proposal.peak_min_snr_scope` with
        :attr:`fstat_peak_min_snr`: everything below that reads the floor
        (the forced-refit decline, peak selection, the stage-B stamp) sees
        THIS move's, and the stage's override is back the moment it returns.
        ``None`` -- every move but the PE galaxy one -- is a no-op scope.

        Overrides :meth:`GBSpecialBase.setup`. Called once per propose on
        the head (or single process) just before the birth distribution is
        read; compute ranks never call it (they install the head's epoch
        through :meth:`GBSpecialBase._setup_from_directive`).

        Args:
            model: The head's engine model.
            branches (dict): The state's branches (``state.branches``).
        """
        from lisatools.sampling.fstat_proposal import peak_min_snr_scope

        with peak_min_snr_scope(getattr(self, "fstat_peak_min_snr", None)):
            self._setup_at_floor(model, branches)

    def _setup_at_floor(self, model, branches):
        """``setup()``'s body, inside the move's peak-floor scope.

        Takes :meth:`_fstat_fit_decision`, lets a forced refit
        (:meth:`_consume_forced_refit`) override it, and under
        ``GB_FSTAT_FORCE_REFIT=1`` (default 0) turns the first non-fit
        decision of the process into a fit of a NEW epoch (once per fit
        dir, :func:`_claim_env_forced_refit`). Unless the final action is
        ``skip``, runs :meth:`_setup_epoch` and, whatever happens there,
        releases this process's replicated reference row
        (:meth:`_fstat_release_ref_row`) and clears
        ``_fstat_epoch_reference``.

        Args:
            model: The head's engine model.
            branches (dict): The state's branches.
        """
        action, k = self._fstat_fit_decision()
        # A forced refit OVERRIDES every branch of the decision above,
        # including "skip": the whole point is that the cadence has not
        # elapsed but the grid is stale for a reason the cadence cannot see
        # (the stage moved the peak floor). Consumed exactly once per stage.
        _forced = self._consume_forced_refit()
        if _forced is not None:
            action, k = "fit", _forced
        # GB_FSTAT_FORCE_REFIT=1 (manual, 2026-10-07): refit as a NEW epoch
        # at the first setup of this process, instead of loading the latest
        # one -- once per fit dir, so the other moves sharing the dir then
        # load/reuse the new epoch. Leave it off the next launch line, or
        # every restart refits again.
        if (action != "fit"
                and os.environ.get("GB_FSTAT_FORCE_REFIT", "0").strip() == "1"
                and _claim_env_forced_refit(self._fstat_root)):
            k_latest = self._latest_epoch()
            action, k = "fit", (0 if k_latest is None else int(k_latest) + 1)
            logger.info(
                "%s: GB_FSTAT_FORCE_REFIT=1 -- fitting F-stat epoch %d now "
                "instead of loading the latest (once per process; reference "
                "rule %r).", self.name, k, self._fstat_fit_ref_rule())
        if action == "skip":
            return

        try:
            self._setup_epoch(model, branches, action, k)
        finally:
            # The replicated reference row is a per-FIT resource: the grids
            # and the centre table must BOTH score against it (the
            # 2026-08-24 same-residual rule), which is why it cannot be
            # released between them -- and it is tens of MB plus a built
            # sig-het scorer plus that scorer's ~GB of reference blocks on
            # the comp, so it must not survive them either. Every
            # worker's copy is already gone (``_run_fstat_fit`` issues
            # ``gb_fstat_release`` once the epoch's artifacts are written);
            # this is the head's own, and the ``finally`` covers the paths
            # that never took a row at all (load / cross-move reuse), where
            # it is a no-op.
            self._fstat_release_ref_row()
            # The epoch's global reference goes with it: it is published by
            # ``_run_fstat_fit`` purely so ``_install_ctr_table`` can reuse
            # THIS epoch's answer, and a stale one outliving the epoch is
            # exactly what its epoch key exists to make harmless -- belt and
            # braces, so a later reader never has to reason about it.
            self._fstat_epoch_reference = None

    def _setup_epoch(self, model, branches, action, k):
        """``setup()``'s body once the refit decision is made.

        Split out only so the reference-row release can wrap every exit path
        -- including the two early ``return``s -- in one ``finally``.

        In order: reuse an epoch another move sharing the fit dir already
        installed in this process (:data:`_FSTAT_GRID_REGISTRY`); else on
        ``load`` install the epoch from disk; else (``fit``) drop the
        installed grid and the fit dir's older registry entries
        (:func:`_evict_fstat_epochs`), free the in-model batch pools, run
        :meth:`_run_fstat_fit` and install its result. Every path ends with
        the epoch's centre table (:meth:`_install_ctr_table`).

        Args:
            model: The head's engine model.
            branches (dict): The state's branches.
            action (str): ``"load"`` or ``"fit"``.
            k (int): The epoch.
        """
        # Cross-move reuse: another move sharing this fit dir may already
        # have built (or loaded) this exact epoch in THIS process. Take its
        # container verbatim -- no refit, no npz reload.
        if action in ("load", "fit"):
            hit = _FSTAT_GRID_REGISTRY.get(self._epoch_dir(k))
            if hit is not None:
                container, epoch, n_peaks = hit
                logger.info(
                    "%s: reusing the F-stat birth grid already fitted this "
                    "process (epoch %d, %s peaks) -- no refit.",
                    self.name, epoch, n_peaks,
                )
                # None (no distribution) is re-decided by THIS move's own
                # rule: a zero-peak skip or the prior fallback (2026-10-10).
                self._adopt_epoch_container(container, epoch, n_peaks)
                self._fstat_epoch = epoch
                # Same revival rule on the cross-move reuse path: this move
                # adopts an epoch it did not fit itself, and the grid it is
                # now proposing from is just as new to it (2026-08-28).
                self._band_shutoff_epoch_sync()
                self._fstat_last_fit_hit = self._epoch_fit_clock(epoch)
                self._install_ctr_table(epoch, model=model, branches=branches)
                return

        if action == "load":
            logger.info("%s: loading complete F-stat grid epoch %d from %s",
                        self.name, k, self._epoch_dir(k))
            self._install(k)
            self._install_ctr_table(k, model=model, branches=branches)
            return
        # RELEASE THE INSTALLED GRID BEFORE BUILDING THE NEXT (2026-10-05).
        # 6mo job 730, PE refit epoch 2: the stacked proposal build OOMed on
        # rank 0 at 88.4 GB allocated -- epoch 1's resident grid, the run's
        # buffers and the new build's temporaries on one card. The fit never
        # reads the old proposal (_install replaces it), so drop it and
        # return the cached pool blocks first.
        self.rj_proposal_distribution = None
        self._fstat_zero_peak_epoch = None  # nothing installed until _install
        self._stacked_census_obj = "unset"
        # ...and the process-wide registries' copies (2026-10-06, job 738
        # OOM at 88.7 GB): they are keyed by epoch dir and were never
        # evicted, so EVERY earlier epoch's grid and centre table stayed
        # resident and the release above freed nothing. Only epoch k can
        # be reused from here on; a sibling still on an older epoch keeps
        # its own reference until it installs k.
        self._fstat_ctr_table = None
        _evict_fstat_epochs(self._fstat_root, keep=self._epoch_dir(k))
        import gc as _gc
        _gc.collect()
        self._free_inmodel_batch_pools(model, "before the F-stat refit")
        stacked, n_peaks = self._run_fstat_fit(model, k, branches=branches)
        self._install(k, stacked=stacked, n_peaks=n_peaks)
        # Belt for a failed DONE.json write (then _epoch_fit_clock read 0 in
        # _install, which would refit again next window): the fit happened
        # NOW on this process's clock, so mark it from memory.
        self._fstat_last_fit_hit = self._fstat_clock()
        self._install_ctr_table(k, model=model, branches=branches)

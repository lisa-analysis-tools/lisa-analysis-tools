"""The replace move, off in the long runs, and the cold reseed.
"""

from __future__ import annotations

import os
import logging
import numpy as np
from .....utils.utility import asnumpy, get_array_module
from ..chol_cache import new_source_uids

try:
    import cupy as cp
    import cupy
    gpu_available = True
except ModuleNotFoundError:
    import numpy as cp

    gpu_available = False

from ...common import _to_numpy
from ..common import _gb_use_distance

logger = logging.getLogger("lisatools.globalfit.moves.gbspecialstretch")


class ReplaceMixin:
    """Replacing a binary by a candidate."""

    # TODO check: keep/remove/document -- replace dist-birth centre block only (rj_replace + dist birth; off)
    def _replace_slot0_floor_eps(self) -> float:
        """Uniform-floor mixture weight for the REPLACE move's slot-0 proposal.

        2026-08-24 candidate-quality root cause (c): the swap's reverse
        density evaluates the incumbent's slot 0 under the (truncated)
        lognormal about the incumbent's OWN F-stat center at ``sigma ~
        smear/SNR``. A polished incumbent sits a median ~6.6 sigma from
        that center, so even a GOOD swap paid a median ~-22 / p10 ~-125
        reverse bill (and 6+-sigma rows hit the truncation's -1e300).
        Mixing a small uniform floor over the container's slot-0 range into
        BOTH density sides — exactly the ``UniformFloorMixture`` eps device
        the intrinsics already use — bounds that bill at ``~log(eps)``
        (~-3 at the default 0.05) while leaving near-center densities
        essentially unchanged. ``GB_REPLACE_SLOT0_FLOOR_EPS`` (default
        0.05); 0 disables the floor (bit-identical legacy behavior).
        """
        return float(os.environ.get("GB_REPLACE_SLOT0_FLOOR_EPS", "0.05"))

    # TODO check: keep/remove/document -- replace dist-birth centre block only (rj_replace + dist birth; off)
    def _replace_pe_extr_active(self) -> bool:
        """Does the REPLACE move DRAW-and-price its extrinsics?

        USER RULING 2026-08-28 (Adjustment B): the PE replace must get
        *"the pe_extrinsic_draw draw-and-price treatment the PE births
        got"* — phi0/cos_iota/psi sampled from the maximizer-centered
        proposal and charged at their real densities on both sides,
        instead of PINNED at the JKS maximizers. Pinning is a
        maximize-and-keep, which the general rule bans in PE.

        Gated on BOTH the PE stage stamp and the move-level
        :attr:`pe_extrinsic_draw` knob, so:

        * the SEARCH replace (no stamp) keeps the JKS pin +
          maximize-then-pretend path bit-identically — the blessed search
          convention — even if the knob were somehow set on it;
        * ``GB_PE_EXTRINSIC_DRAW=0`` restores the pin for the PE replace
          too, one knob for the whole PE extrinsic story.

        Read by :meth:`_run_replace_step` only; it passes the answer to
        the shared :meth:`_pe_or_pin_extrinsics` /
        :meth:`_pe_death_extr_corr` helpers as their ``active`` override.
        """
        return (bool(getattr(self, "replace_pe_stage", False))
                and self._pe_extr_active())

    # TODO check: keep/remove/document -- replace dist-birth centre block only (rj_replace + dist birth; off)
    def _replace_ctr_mode(self) -> str:
        """Extrinsic-center machinery for the REPLACE move: ``"perrow"``
        (the SEARCH default) or ``"table"`` (the PE default).

        2026-08-24 candidate-quality root cause (a): the epoch center table
        pins phi0/iota/psi/ln_A_max by the NEAREST NODE IN F0 ONLY, so the
        pinned extrinsics belong to that node's own (Mc, sky) argmax — not
        the drawn (Mc, sky). At the flagship 20.38 mHz band the stored
        argmax sat at the Mc grid edge with a wrong-hemisphere sky (F 400
        vs the true 2044), and candidates scored a median match ~0.001.

        ``perrow`` computes the F-stat at the EXACT drawn intrinsics (the
        :meth:`_fstat_dist_centers` path that was already the no-table
        fallback), giving the amplitude-maximizing extrinsics for the
        candidate that is actually scored — the F-stat proposal with
        phase maximization SHAPING the candidate while the acceptance
        stays exact-ll of the concrete parameters. The per-round cost is
        one batched F-stat evaluation per replace round (rows are few:
        one per sub-band cell). Births/deaths are untouched — this knob is
        read ONLY by :meth:`_run_replace_step`.

        STAGE-AWARE DEFAULT (user directive 2026-08-28, "we need a PE
        replace that also uses the same machinery as fstat pe"): the
        pe-named F-stat RJ moves take their extrinsic centers from the
        EPOCH CENTER TABLE (:meth:`_rj_birth_perrow` resolves ``table``
        for every non-search name), so the PE replace must consume the
        SAME source — one center table per epoch, shared through
        ``_FSTAT_CTR_TABLE_REGISTRY``, no second F-stat sweep and no
        per-round solve inside a PE cycle. The recipe's PE install site
        stamps ``replace_pe_stage`` (mirroring the search install's
        ``replace_search_stage``); the move's own name carries no stage
        information, which is why the resolution keys off the stamp
        rather than a name idiom.

        ``GB_REPLACE_CTR_MODE``: ``auto`` (default) = ``table`` for a
        ``replace_pe_stage``-stamped move, ``perrow`` for everything else
        (SEARCH and every unstamped move resolve exactly what they
        resolved before this knob became stage-aware — bit-identical).
        ``perrow`` / ``table`` force either way, so an explicitly set env
        var always wins over the stamp. A PE move whose epoch table is
        missing degrades to the per-row path inside
        :meth:`_run_replace_step` (``_fstat_ctr_table_active`` returns
        ``None``), the same graceful fallback ``GB_FSTAT_CTR_MODE=epoch``
        already relies on.
        """
        mode = os.environ.get("GB_REPLACE_CTR_MODE", "auto").strip().lower()
        if mode in ("perrow", "table"):
            return mode
        if mode != "auto":
            raise ValueError(
                "GB_REPLACE_CTR_MODE must be 'perrow', 'table' or 'auto', "
                f"got {mode!r}")
        if getattr(self, "replace_pe_stage", False):
            return "table"
        return "perrow"

    @staticmethod
    def _replace_incell_mode() -> str:
        """Within-cell law of the REPLACE move's intrinsic grid draw:
        ``"trilinear"`` (default) or ``"uniform"``.

        2026-08-24 candidate-quality root cause (b): the stacked-peak
        grid's Mc axis has 3 nodes over [0.01, 1.0], so a cell spans ~0.5
        in Mc and uniform in-cell jitter almost never lands on the thin
        fdot/sky ridge. ``trilinear`` concentrates the within-cell draw
        toward the high-F corners of the SAME grid (see
        ``StackedFStatProposal4D.in_cell``) with the forward and reverse
        densities evaluated from the same law inside one mode block —
        detailed balance stays exact. ``GB_REPLACE_INCELL=uniform``
        restores the historical draw. Read ONLY by
        :meth:`_run_replace_step`; births/deaths always keep uniform. The
        replace moves are opt-in (``GB_SEARCH_RJ_REPLACE`` /
        ``GB_PE_RJ_REPLACE``, default 0), so no replace move exists by default.

        Returns:
            str: ``"trilinear"`` or ``"uniform"``.

        Raises:
            ValueError: On any other ``GB_REPLACE_INCELL`` value.
        """
        mode = os.environ.get("GB_REPLACE_INCELL", "trilinear").strip().lower()
        if mode not in ("trilinear", "uniform"):
            raise ValueError(
                f"GB_REPLACE_INCELL must be 'trilinear' or 'uniform', "
                f"got {mode!r}")
        return mode

    def _replace_phase_max(self) -> bool:
        """Whether the REPLACE move scores the NEW side phase-maximized
        with ROTATION-ON-ACCEPT (user directive 2026-08-27; default ON).

        The 2026-08-24 drift root cause was maximized CREDIT without the
        maximizing phase ever being written -- the accepted source could
        not reproduce its scored likelihood at any actual phi0. The fix
        is not to renounce maximization but to make it attainable: the
        engine's maximizing rotation ``phase_angle_new`` is SUBTRACTED
        from the accepted candidate's sampling phi0 (the in-model
        repeats' validated write-back convention), so the written
        parameters re-score to exactly the credited delta --
        ``_debug_verify_replace_step`` stage 2b asserts precisely this
        under GB_DEBUG. Equivalently: phase maximization here is a
        smarter DETERMINISTIC phi0 pin (per-row optimum against the
        exposed residual) than the F-stat-center pin it replaces, so the
        established pinned-extrinsics detailed-balance convention
        applies unchanged. The old side is always scored at its ACTUAL
        phase (``delta_old_actual``; exact multi-shard since the router
        assembles ``non_marg_d_h``).

        STAGE SPLIT (USER GENERAL RULE 2026-08-28: *"no maximizing over
        parameters during PE"*). Rotation-on-accept is a maximize-AND-KEEP
        over phi0 -- the written angle IS the per-row maximizer -- so it is
        banned in a PE stage, where it would collapse the phi0 posterior
        onto the maximizer instead of sampling it. The PE replace install
        stamps ``replace_pe_stage`` and therefore resolves False here; the
        search install and every unstamped move resolve True exactly as
        before.

        ``GB_REPLACE_PHASE_MAX``: ``auto`` (default) = OFF for a
        ``replace_pe_stage``-stamped move, ON otherwise (bit-identical for
        every pre-existing caller). ``0`` forces OFF, anything else truthy
        forces ON -- maximization is the usual SEARCH default but not a
        requirement (user, 2026-08-28), so ``=0`` must keep switching it
        off in search, and an explicit ``=1`` still wins over the PE stamp.

        NOTE the scoring-time interlock in
        :meth:`_replace_phase_max_scoring`: this knob's answer is vetoed
        when the extrinsics were DRAWN and priced, because the rotation
        would overwrite an angle whose proposal density is charged in the
        RJ factors. Read ONLY by :meth:`_run_replace_step` (through
        :meth:`_replace_phase_max_scoring`). The v9 launchers export
        ``GB_REPLACE_PHASE_MAX=auto`` but build no replace move.

        Returns:
            bool: Whether the operator asks for phase-maximized replace scoring.
        """
        mode = os.environ.get("GB_REPLACE_PHASE_MAX", "auto").strip().lower()
        if mode in ("0", "off", "false"):
            return False
        if mode != "auto":
            return True
        return not bool(getattr(self, "replace_pe_stage", False))

    def _replace_phase_max_scoring(self, pe_extr_active: bool) -> bool:
        """The phase-max mode :meth:`_run_replace_step` actually scores with.

        :meth:`_replace_phase_max` answers "does the operator want the
        maximized-with-write-back scoring"; this adds the one hard
        interlock that answer cannot override.

        DETAILED-BALANCE INTERLOCK: rotation-on-accept OVERWRITES the
        candidate's sampling phi0. When the extrinsics were DRAWN from the
        PE proposal (:meth:`_replace_pe_extr_active`) that phi0 carries a
        charged forward density in the RJ factors, so re-mapping it
        deterministically would price a value that was never proposed --
        exactly the reason the PE birth path sets
        ``_pin_mode = not self._pe_extr_active()``. The draw wins; the
        rotation is dropped (and the operator told once).

        Args:
            pe_extr_active: Whether this replace round DREW its extrinsics
                (:meth:`_replace_pe_extr_active`).

        Returns:
            bool: The scoring mode (False whenever the draw is active).
        """
        if not self._replace_phase_max():
            return False
        if pe_extr_active:
            if not getattr(self, "_replace_pm_veto_logged", False):
                self._replace_pm_veto_logged = True
                logger.warning(
                    "%s: GB_REPLACE_PHASE_MAX is on but the PE extrinsic "
                    "draw is active -- rotation-on-accept would overwrite a "
                    "phi0 whose proposal density is charged in the RJ "
                    "factors, so phase-maximized scoring is DISABLED for "
                    "this move (detailed balance wins).", self.name,
                )
            return False
        return True

    # TODO check: keep/remove/document -- returns False without rj_fstat_dist_birth (off by default, launchers 0)
    def _replace_fstat_max(self) -> bool:
        """SEARCH-mode maximize-and-pretend-uniform replace candidates?

        USER RULING 2026-08-28: search proposals "maximize parameters
        and pretend they all have uniform distributions" -- detailed
        balance is deliberately NOT preserved in search, so the replace
        move should not pay for it either. When this returns True the
        candidate IS the JKS maximizer at its drawn intrinsics: slot 0
        is pinned AT the per-row F-stat center
        (:meth:`_replace_slot0_pin`; no lognormal draw, no floor mix --
        phi0/iota/psi were already pinned, and under
        :meth:`_replace_phase_max` the scoring refines phi0 to the
        per-row optimum). MAXIMIZE-THEN-PRETEND (user refinement,
        2026-08-28): the RJ factor machinery is kept IDENTICAL to the
        regular exact-DB path -- every proposal density (container
        logpdfs, both slot-0 mixture sides) is still evaluated, at the
        pinned value as if it had been drawn. Only the draw itself is
        replaced by the maximizer, which is what breaks detailed
        balance; nothing else diverges from regular RJ.

        ``GB_REPLACE_FSTAT_MAX``: ``auto`` (default) = ON for moves with
        "search" in the name (the band-shutoff / per-row-centers scoping
        idiom) OR carrying the recipe's ``replace_search_stage`` stamp --
        the production move is named plain "rj_replace", so its
        search-only install site in ``recipe.py`` stamps the stage
        instead. The PE install (``rj_replace_pe``, 2026-08-28) stamps
        ``replace_pe_stage`` and NOT this one, so it resolves False here
        and keeps the exact-DB draw path bit-identically (where
        maximize-and-overwrite would maximization-bias the amplitude
        posterior). ``1`` / ``0`` force either way. Requires the F-stat
        birth container (``rj_fstat_dist_birth``) unconditionally:
        without centers there is nothing to pin. Read ONLY by
        :meth:`_run_replace_step`.
        """
        if not getattr(self, "rj_fstat_dist_birth", False):
            return False
        mode = os.environ.get("GB_REPLACE_FSTAT_MAX", "auto").strip().lower()
        if mode in ("1", "on", "true"):
            return True
        if mode in ("0", "off", "false"):
            return False
        return (
            "search" in str(getattr(self, "name", "")).lower()
            or bool(getattr(self, "replace_search_stage", False))
        )

    # TODO check: keep/remove/document -- only under _replace_fstat_max (needs dist birth; off in v9)
    def _replace_slot0_pin(self, ln_center, xp):
        """Slot-0 value pinned AT the F-stat center, in the sampling basis.

        ``ln_center`` is the log-amplitude-space center from
        :meth:`_dist_center_and_width` / the epoch table; slot 0 of the
        sampling basis is either ``dist`` (kpc) or already-log amplitude
        (``_gb_use_distance``), matching the draw path's own basis
        branch. Used only under :meth:`_replace_fstat_max`.
        """
        if _gb_use_distance(self):
            return xp.exp(ln_center)
        return ln_center

    def _reseed_host_armed(self) -> bool:
        """Is THIS move the armed host of the reseed+replace combined proposal?

        The combined proposal (user design 2026-09-04, the v9 run) is hosted on
        the SEARCH replace move: every ``GB_COLD_RESEED_EVERY`` iterations it
        does multi-pass replace on temps < hottest, a grandfathered cold->hot
        reseed on the hottest rung, in-model + vertical swaps, then a forced
        fancy-swap round; on the other N-1 iterations the replace move is a
        no-op. ``GB_COLD_RESEED_EVERY <= 0`` (default) leaves the replace move
        untouched -- v8 stays bit-identical. Search-only: a PE replace move is
        pe-named (no "search"), so it is never a host (deterministic injection
        stays out of detailed-balance PE, per the search-waiver policy).
        Checked at every propose; False in v9 (``GB_COLD_RESEED_EVERY`` unset and
        no replace move).

        Returns:
            bool: ``GB_COLD_RESEED_EVERY > 0`` and ``rj_replace`` and "search" in
            the move name.
        """
        try:
            n = int(os.environ.get("GB_COLD_RESEED_EVERY", "0"))
        except ValueError:
            n = 0
        return n > 0 and bool(self.rj_replace) and ("search" in self.name)

    # TODO check: keep/remove/document -- needs GB_COLD_RESEED_EVERY>0 + a search rj_replace (neither in the launchers)
    def _cold_reseed_fire(self) -> bool:
        """Firing gate for the reseed+replace host: True on every Nth propose.

        Advances the host move's own propose counter and returns True on every
        ``GB_COLD_RESEED_EVERY``-th call. Only meaningful on the armed host
        (:meth:`_reseed_host_armed`); returns False otherwise. Because the
        replace move is the single host, its propose count IS the search
        iteration count, so "every N iterations" is well-defined.
        """
        if not self._reseed_host_armed():
            return False
        n = int(os.environ.get("GB_COLD_RESEED_EVERY", "0"))
        c = getattr(self, "_cold_reseed_count", 0) + 1
        self._cold_reseed_count = c
        return (c % n) == 0

    # TODO check: keep/remove/document -- only when the reseed host fires (GB_COLD_RESEED_EVERY unset in launchers)
    def _cold_reseed_replace_passes(self) -> int:
        """How many multi-pass replace sweeps per firing (``GB_COLD_RESEED_REPLACE_PASSES``).

        The combined proposal fires only 1-in-N iterations, so it goes around
        the alive-source group several times per firing to keep the replace
        throughput up. Default 3; clamped to >= 1.
        """
        try:
            p = int(os.environ.get("GB_COLD_RESEED_REPLACE_PASSES", "3"))
        except ValueError:
            p = 3
        return max(1, p)

    def _replace_census_add(self, t_i, accept, delta_ll, n_snr_gated,
                            n_nonfinite):
        """Accumulate the per-propose rj_replace acceptance census.

        The ``[GB_ACCEPT rj-split]`` census covers only the birth/death
        path, so replace's own swap acceptance was invisible in
        production (user request 2026-08-27 -- the probe verdicts, cold
        ~0.2%, could never be checked at full band). Device arrays in,
        small host scalars stored; printed + reset by
        :meth:`_replace_census_report` at propose end.

        Called once per round by :meth:`_run_replace_step` (stock default
        ``rj_replace`` / ``rj_replace_pe``; the 9mo / 12mo launchers build
        neither: ``GB_SEARCH_RJ_REPLACE=0``, ``GB_PE_RJ_REPLACE=0``).

        Args:
            t_i (xp.ndarray): Temperature index of each proposed swap.
            accept (xp.ndarray): Bool accept mask, same length.
            delta_ll (xp.ndarray): Swap log-likelihood change, same length
                (summed / maxed over the cold accepts).
            n_snr_gated (int): Candidates rejected by the opt-SNR floor.
            n_nonfinite (int): Other bad-mask rejections (out-of-prior or
                floored score), the SNR-gated rows excluded.
        """
        t_h = np.asarray(asnumpy(t_i))
        a_h = np.asarray(asnumpy(accept), dtype=bool)
        d_h = np.asarray(asnumpy(delta_ll), dtype=float)
        cold = t_h == 0
        sp = getattr(self, "_replace_split", None)
        if sp is None:
            sp = self._replace_split = dict(
                proposals=0, proposals_cold=0, acc=0, acc_cold=0, snr=0,
                nonfinite=0, dll_cold_sum=0.0, dll_cold_max=float("-inf"))
        sp["proposals"] += int(a_h.size)
        sp["proposals_cold"] += int(cold.sum())
        sp["acc"] += int(a_h.sum())
        sp["acc_cold"] += int((a_h & cold).sum())
        sp["snr"] += int(n_snr_gated)
        sp["nonfinite"] += int(n_nonfinite)
        d_acc_cold = d_h[a_h & cold]
        if d_acc_cold.size:
            sp["dll_cold_sum"] += float(d_acc_cold.sum())
            sp["dll_cold_max"] = max(
                sp["dll_cold_max"], float(d_acc_cold.max()))

    def _replace_census_report(self):
        """Print + reset the replace census (one line per propose).

        Called at the end of every :meth:`run_proposal`; returns at once
        when no replace step ran (no census, the 9mo / 12mo case). Emits
        ``[GB_ACCEPT replace-split <move>]``; under the walker fan-out it
        also keeps a copy in ``_replace_split_last`` for the rank finish to
        ship back.
        """
        sp = getattr(self, "_replace_split", None)
        if not sp:
            return
        n, nc = sp["proposals"], sp["proposals_cold"]
        a, ac = sp["acc"], sp["acc_cold"]
        mean_dll = sp["dll_cold_sum"] / max(ac, 1)
        max_dll = sp["dll_cold_max"] if ac else float("nan")
        logger.info(
            f"[GB_ACCEPT replace-split {self.name}] proposals {n}"
            f" (cold {nc}): accepted {a} = {a / max(n, 1):.4f}"
            f" (cold {ac}/{nc} = {ac / max(nc, 1):.4f}) |"
            f" gated: snr {sp['snr']} nonfinite {sp['nonfinite']} |"
            f" cold-accepted dll mean {mean_dll:.1f} max {max_dll:.1f}"
        )
        if getattr(self, "fanout_active", False):
            # multi-rank: same reason as ``_rj_split`` -- this runs inside
            # gb_run_proposal, so gb_finish needs a copy to ship back.
            self._replace_split_last = dict(sp)
        self._replace_split = None

    def _run_replace_step(self, model, band_sorter, buffer_obj, band_temps,
                          picked, ll_change_log, prop_counts, acc_counts,
                          round_i, scheduler):
        """Fixed-dimension REPLACEMENT proposal on the picked ALIVE sources.

        2026-08-24 EXACT-MH REDESIGN (supersedes the 2026-08-01 phase-max
        heuristic, root-caused as the rj_replace propose-level ll drift:
        the phase-maximized value is not attainable at any actual phi0).
        The dimension never changes and ``inds`` is untouched; dead slots
        are never drawn for (the sorter is alive-only, and the pick
        machinery keeps replacement candidates serial-within-band -- one
        per sub-band cell per round).

        PROPOSAL ``q`` (per picked alive leaf):

        * intrinsics -- f0, Mc, sky, and fdot_astro_ratio through the
          container's tightened-width ratio component -- drawn from the
          RJ birth container (``band_sorter.rj_prop``; the F-stat grid
          mixture in search), like a birth but with the stacked
          component's within-cell law switched to TRILINEAR for the
          duration of this step (:meth:`_replace_incell_mode`,
          ``GB_REPLACE_INCELL=trilinear`` default) so draws concentrate
          on the grid's own high-F corners instead of uniform in-cell
          jitter;
        * extrinsics from a PER-ROW F-stat at the exact drawn intrinsics
          (:meth:`_fstat_dist_centers`; the SEARCH default,
          ``GB_REPLACE_CTR_MODE=perrow`` — 2026-08-24 candidate-quality
          fix, see :meth:`_replace_ctr_mode`): phi0/iota/psi pinned to the
          amplitude-maximizing values FOR THE DRAWN (f0, Mc, sky), slot 0
          (distance / lnA) drawn from the (SNR-truncated) lognormal about
          the per-row center, floor-mixed with a small uniform over the
          container's slot-0 range (:meth:`_replace_slot0_floor_eps`).
          The PE install (``rj_replace_pe``, stamped
          ``replace_pe_stage``) instead takes the epoch center-table
          centers (:meth:`_fstat_ctr_table_lookup`, nearest node in f0) —
          the SAME center machinery the pe-named F-stat RJ moves use, so
          one shared table serves the whole PE cycle.
          ``GB_REPLACE_CTR_MODE`` forces either mode explicitly.

        The F-stat centre branch (the extrinsics bullet above, the slot-0
        lognormal and floor mix, the PE extrinsic draw and the
        maximize-then-pretend exception below) runs ONLY when
        ``rj_fstat_dist_birth`` is set (``GB_RJ_FSTAT_DIST_BIRTH``, off by
        default). Without it the whole candidate, extrinsics and slot 0
        included, is the container draw, and the proposal term is the
        container's logpdf difference alone.

        PE EXTRINSICS — DRAW, NEVER PIN (user general rule 2026-08-28,
        *"no maximizing over parameters during PE"*): in a PE stage the
        centers above are only PROPOSAL CENTERS. phi0/cos_iota/psi are
        DRAWN from the maximizer-centered mixture and their real forward
        density is charged, with the matching reverse density of the old
        row about ITS OWN maximizers charged on the other side — the
        identical ``_pe_or_pin_extrinsics`` / ``_pe_death_extr_corr``
        helpers (hence the identical von Mises / doubled-angle / floored
        cos-iota proposal) that the ``pe_extrinsic_draw`` F-stat BIRTHS
        use, called with ``active=``
        :meth:`_replace_pe_extr_active`. SEARCH keeps the concrete PIN at
        the maximizers with a 0.0 correction, bit-identically.

        SCORING (:meth:`SubBandBuffer.get_replace_ll`): both sides are
        add-deltas ``<r'|h> - 0.5<h|h>`` against the old-source-exposed
        residual ``r' = r + h_old``, through the RJ chunked-het / full
        engine. Under :meth:`_replace_phase_max_scoring` (ON for a
        search-stage install, user directive 2026-08-27) the NEW side is
        PHASE-MAXIMIZED and the maximizing rotation is written into the
        accepted candidate's sampling phi0 BEFORE the verifier and the
        accept write-back (rotation-on-accept) -- the scored rows ARE the
        final rows, so the maximized credit is exactly attainable (the
        2026-08-24 drift flaw was credit WITHOUT the write-back). The OLD
        side is always its ACTUAL-phase delta (``delta_old_actual``, exact
        multi-shard via the router's ``non_marg_d_h`` assembly).
        ``GB_REPLACE_PHASE_MAX=0`` restores exact concrete-parameter
        scoring on both sides bit-identically. A PE-stage install
        resolves it OFF (no maximizing over parameters in PE), and the
        interlock forces it off unconditionally whenever the extrinsics
        were drawn-and-priced -- rotating a charged angle would price a
        value that was never proposed. No sig-het in-model
        reference is armed during the RJ phase (references are built and
        torn down inside ``_run_in_model_repeats``), so the sig-het
        trust region never sees -- and can never silently veto or
        mis-score -- these many-bin candidate jumps.

        ACCEPTANCE (detailed balance). For the swap old -> new,

            ln alpha = beta * [add(new) - add(old)]        (both EXACT)
                     + ln p(new) - ln p(old)               (global prior)
                     + ln q(old) - ln q(new)               (reverse/forward)

        with both proposal densities evaluated from the SAME container +
        center table: ``factors = band_sorter.factors[ids]`` (=
        ``+cont.logpdf(old)``, the death-side convention) minus
        ``cont.logpdf(new)``, plus the slot-0 swap corrections
        ``(-log g(new) - log_range)`` and ``(+log g(old) + log_range)``
        where ``g`` is the FLOOR-MIXED (truncated) lognormal about each
        side's OWN per-row center
        (:meth:`_slot0_log_proposal_floored`) -- the birth/death factor
        pair of :meth:`_run_rj_step` applied to one row, with the same
        uniform-floor eps on both sides so the mixture stays exactly the
        density that was drawn from.

        The extrinsic angles enter one of two ways. SEARCH pin: phi0/
        iota/psi are a deterministic function of each side's intrinsics
        and keep the container's uniform constants on BOTH sides (the
        established birth/death bookkeeping convention), so those
        constants cancel in the difference and the correction is exactly
        ``0.0``. PE draw (:meth:`_replace_pe_extr_active`): the same
        ``(-log g_extr(new) - log V_extr)`` / ``(+log g_extr(old) +
        log V_extr)`` pair is added, swapping the container's uniform-wash
        constants for the real densities of the drawn angles -- the
        ``pe_extrinsic_draw`` birth/death pairing, applied to the two
        sides of one swap.

        SEARCH EXCEPTION (:meth:`_replace_fstat_max`, user ruling
        2026-08-28 -- default ON for search-stage installs): slot 0 is
        pinned AT the per-row center instead of drawn (no lognormal
        draw, no floor mix), then treated exactly as if it HAD been
        drawn: every density term above -- container logpdfs and both
        slot-0 mixture sides -- is evaluated unchanged at the pinned
        value (maximize-then-pretend). Only the missing draw breaks
        detailed balance; search does not sample a posterior, so that
        is deliberate. ``GB_REPLACE_FSTAT_MAX=0`` (or an unstamped
        non-search install) restores the exact-DB draw bit-identically.

        CAP CELLS: a replacement is zero-sum in source count but can
        change the leaf's covering set. Newly-entered cells are gated on
        headroom BEFORE scoring (:meth:`_cap_new_entry_veto`: cells the
        leaf already covers never veto, so moves within its own span --
        or into cells occupied only by itself -- stay legal, at
        GB_CAP_OVERLAP_FRAC=0 and >0 alike); accepted swaps update the
        per-unit census through the covering-set transition scatter
        (:meth:`_cap_covering_transition_scatter`, the 04c78c56
        accounting), keeping the gate exact across rounds even though the
        sorter's stored ``freqs`` snapshot goes stale after a swap. The
        scheduler's finish budget needs no adjustment: this move's subset
        is alive-only, so it stages no birth rows for the budget to
        count.

        Cross-band replacements follow the RJ-birth convention: a new draw
        outside this cell's frequency window (band edges widened by N/4 on
        RJ buffers -- the same window the in-model repeats respect) is
        forbidden with ``-inf``.

        New candidates also face the opt-SNR prior floor of births
        (:meth:`_snr_lim_for_rows`; detected SNR too when
        ``snr_rej_detected``). The accept mask, lifted to ``picked``, is left
        in ``_last_replace_accept`` so the in-model pool polishes accepted
        swaps as newborn. Census: :meth:`_replace_census_add`. Debug knobs
        read here: ``GB_REPLACE_DEBUG`` (expose/score/restore and swap
        residual identity checks, default 0), ``GB_REPLACE_FORCE_ACCEPT``
        (smoke tests only, default 0), ``GB_RJ_SNR_TRUNC_DIST`` (default 1,
        centre branch only).

        Called by :meth:`_run_band_unit` in place of :meth:`_run_rj_step` for
        a move built with ``rj_replace`` (stock: ``rj_replace`` /
        ``rj_replace_pe`` under ``GB_SEARCH_RJ_REPLACE`` /
        ``GB_PE_RJ_REPLACE``). Both are off by default, so this step runs
        only where a run asks for it.

        Args:
            model (eryn.model.Model): Carries the parent ACA (per-row F-stat
                centres only).
            band_sorter (BandSorter): The propose's alive-only sorter;
                ``coords`` and source uids of accepted rows are updated in
                place (``inds`` never changes).
            buffer_obj (SubBandBuffer): The bound buffer; scores both sides
                and applies accepted swaps to the cell residuals.
            band_temps (xp.ndarray): Inverse temperatures, indexed
                ``[band, temp]``.
            picked (dict): The pick round's rows (dead rows are skipped).
            ll_change_log (xp.ndarray): ``(ntemps, nwalkers, num_bands)``,
                accepted swap dll added in place.
            prop_counts (xp.ndarray): ``(2, ntemps, nwalkers, num_bands)``;
                row 0 incremented per proposed swap.
            acc_counts (xp.ndarray): Same shape; row 0 incremented on accept.
            round_i (int): Pick-round index (unused here; same signature as
                :meth:`_run_rj_step`).
            scheduler (BandScheduler or None): Unused here (the alive-only
                subset stages no birth rows).

        Returns:
            None: Everything is written in place.
        """
        xp = self.xp
        # PROVENANCE FOR THE IN-MODEL POLISH. A replace writes brand-new
        # parameters onto a row that was ALIVE at pick, so the plain
        # "dead at pick -> newborn" test calls it MATURE and it gets the
        # fixed survivor budget instead of the convergence rule -- even
        # though a swapped source is exactly as unpolished as a birth.
        # User ruling 2026-09-25: "replace should get convergence polish".
        # Aligned with ``picked``, not with ``sel``, so the pooling sites
        # can use it directly; None = this move is not a replace or nothing
        # was accepted.
        self._last_replace_accept = None
        alive = band_sorter.inds[picked["ids"]]
        if not bool(alive.any()):
            return
        sel = xp.where(alive)[0]
        ids = picked["ids"][sel]
        slots = picked["slot_index"][sel]
        N_vals = picked["N_vals"][sel]
        t_i = picked["temp_inds"][sel]
        w_i = picked["walker_inds"][sel]
        b_i = picked["band_inds"][sel]
        l_i = band_sorter.leaf_inds[ids]
        n_prop = len(ids)

        params_old = band_sorter.coords[ids].copy()
        params_old[:] = self.periodic.wrap(
            {self.branch_name: params_old[:, None, :]}, xp=xp
        )[self.branch_name][:, 0]

        # Fresh replacement draw (NaN-repair loop mirrors the BandSorter
        # birth pre-draw). ``rj_prop`` is the resolved per-branch container.
        #
        # RIDGE-AWARE intrinsics (2026-08-24 root cause (b)): the stacked
        # peak grid's Mc axis has 3 nodes over the prior box, so uniform
        # in-cell jitter almost never lands on the thin fdot/sky ridge.
        # Under GB_REPLACE_INCELL=trilinear (the default) the stacked
        # component's WITHIN-CELL law switches to the multilinear
        # interpolant of its own node weights for the duration of this
        # step -- draw AND both density sides inside the ONE `with` block,
        # so forward/reverse are evaluated from exactly the density that
        # was sampled. Cell selection and the per-box normalizers are
        # unchanged (the multilinear integral over a cell IS the
        # corner-averaged cell weight), and births/deaths outside this
        # block keep the uniform in-cell law bit-identically.
        cont = band_sorter.rj_prop
        from .....sampling.fstat_proposal import stacked_in_cell_mode
        with stacked_in_cell_mode(cont, self._replace_incell_mode()) as _tri:
            params_new = xp.full_like(params_old, np.nan)
            fix = xp.full(n_prop, True)
            while bool(xp.any(fix)):
                params_new[fix] = xp.asarray(cont.rvs(size=int(fix.sum().item())))
                fix = xp.any(xp.isnan(params_new), axis=-1)
            params_new[:] = self.periodic.wrap(
                {self.branch_name: params_new[:, None, :]}, xp=xp
            )[self.branch_name][:, 0]

            prev_logp = cp.asarray(self.gpu_priors[self.branch_name].logpdf(params_old))
            curr_logp = cp.asarray(self.gpu_priors[self.branch_name].logpdf(params_new))

            # Cross-band gate (RJ-birth convention; see docstring).
            f_hz = params_new[:, 1] / 1e3
            out_of_band = (
                (f_hz < buffer_obj.frequency_lims[0][slots])
                | (f_hz > buffer_obj.frequency_lims[1][slots])
            )
            curr_logp[out_of_band] = -np.inf

            # Proposal factors, existing-machinery convention: death side
            # for the replaced source is +logpdf(old); birth side for the
            # fresh draw is -logpdf(new). In trilinear mode BOTH sides are
            # evaluated fresh inside the mode block (the sorter's
            # precomputed ``factors`` were evaluated under the uniform
            # in-cell law and would break detailed balance here); in
            # uniform mode the precomputed death-side value is used
            # bit-identically as before. The slot-0 uniform is swapped for
            # the center lognormal below; the remaining extrinsic uniform
            # constants appear identically in both logpdf terms and cancel
            # (the pinned-angle convention).
            if _tri:
                factors = (
                    cp.asarray(cont.logpdf(params_old))
                    - cp.asarray(cont.logpdf(params_new))
                )
            else:
                factors = band_sorter.factors[ids] - cp.asarray(
                    cont.logpdf(params_new))

        keep = ~cp.isinf(curr_logp)
        delta_old = cp.full(n_prop, -1e300)
        delta_new = cp.full(n_prop, -1e300)
        h_h_new = cp.zeros(n_prop)

        # Drawn-and-priced extrinsics exist ONLY on the F-stat center path
        # below; with it off nothing is drawn, so the scoring interlock in
        # _replace_phase_max_scoring stays disarmed.
        _pe_extr = False
        if self.rj_fstat_dist_birth and bool(keep.any()):
            # SELF-CONSISTENT extrinsics (2026-08-24 root cause (a), see
            # :meth:`_replace_ctr_mode`): the DEFAULT is the per-row F-stat
            # computation at the exact drawn (f0, Mc, sky) — the pinned
            # phi0/iota/psi/amplitude-center then maximize the amplitude of
            # THIS candidate, not of the nearest table node's own argmax.
            # The epoch table remains available behind
            # GB_REPLACE_CTR_MODE=table. Detailed balance: the pinned
            # extrinsics are a DETERMINISTIC function of each side's
            # intrinsics (and the shared walker-ref residual), evaluated
            # through the same code path forward and reverse, and the
            # container's uniform extrinsic constants appear identically in
            # both logpdf terms of ``factors`` (the established pinned-angle
            # convention) — so they cancel exactly.
            walker_ref = getattr(self, "_fstat_walker_ref", 0)
            k_idx = xp.arange(n_prop)[keep]
            # SEARCH maximize-then-pretend (user ruling 2026-08-28, see
            # _replace_fstat_max): slot 0 pinned AT the center -- no
            # draw, no floor mix -- then priced through the UNCHANGED RJ
            # density bookkeeping as if it had been drawn. PE replace
            # resolves False and keeps the exact-DB draw bit-identically.
            _fmax = self._replace_fstat_max()
            if _fmax and not getattr(self, "_replace_fmax_logged", False):
                self._replace_fmax_logged = True
                logger.info(
                    "%s [GB_REPLACE_FSTAT_MAX] SEARCH replace candidates: "
                    "slot 0 pinned at the per-row F-stat center; RJ density "
                    "bookkeeping unchanged, evaluated at the pinned value "
                    "(maximize-then-pretend; GB_REPLACE_FSTAT_MAX=0 "
                    "restores the exact-DB draw).",
                    self.name,
                )
            _log_range = self._log_dist_range(band_sorter)
            _tbl = (self._fstat_ctr_table_active()
                    if self._replace_ctr_mode() == "table" else None)
            # SNR-truncated slot-0 draw, same knob + rule as births
            # (GB_RJ_SNR_TRUNC_DIST): the truncation boundary and its
            # -log Phi(alpha) normalization enter BOTH density sides, so
            # detailed balance stays exact.
            _snr_lim = self._snr_trunc_floor(
                buffer_obj.opt_snr_rej_samp_limit)
            _snr_trunc = (
                os.environ.get("GB_RJ_SNR_TRUNC_DIST", "1") == "1"
                and _snr_lim > 0.0
            )
            if _tbl is not None:
                (phi0_max, iota_max, psi_max, ln_center, sigma,
                 ln_snr_b) = self._fstat_ctr_table_lookup(params_new[k_idx])
            else:
                A_max, phi0_max, iota_max, psi_max, F = self._fstat_dist_centers(
                    model, params_new[k_idx], walker_ref)
                ln_center, sigma = self._dist_center_and_width(
                    params_new[k_idx], A_max, F)
                ln_snr_b = 0.5 * xp.log(xp.clip(2.0 * F, 1.0, None))
            if _snr_trunc:
                alpha_b = self._snr_trunc_alpha(ln_snr_b, sigma, _snr_lim)
            else:
                alpha_b = None
            _floor_eps = self._replace_slot0_floor_eps()
            if _fmax:
                # MAXIMIZE-THEN-PRETEND (user ruling 2026-08-28): slot 0
                # goes AT the center (basis-aware) -- nothing is drawn --
                # but the candidate is then treated exactly as if that
                # value HAD been drawn: every density term below (_bl at
                # the pinned value, the reverse side, the container
                # logpdfs) is evaluated unchanged, so the RJ factor
                # machinery stays identical to the regular exact-DB path.
                params_new[k_idx, 0] = self._replace_slot0_pin(ln_center, xp)
            else:
                z = (self._truncnorm_std_draw(len(k_idx), alpha_b)
                     if _snr_trunc
                     else xp.asarray(cp.random.randn(len(k_idx))))
                ln_draw = ln_center + sigma * z
                if _gb_use_distance(self):
                    params_new[k_idx, 0] = xp.exp(ln_draw)
                else:
                    params_new[k_idx, 0] = ln_draw  # slot 0 is lnA already
                # Slot-0 uniform FLOOR component (root cause (c), see
                # _replace_slot0_floor_eps): with prob eps the draw comes from
                # the container's uniform slot-0 range instead of the
                # lognormal; BOTH density sides below use the same mixture, so
                # a polished incumbent 6+ sigma off its center pays a bounded
                # (~log eps) reverse bill instead of -125 / -1e300.
                if _floor_eps > 0.0:
                    _lo0, _hi0 = self._slot0_range(band_sorter)
                    _take_floor = (
                        xp.asarray(cp.random.rand(len(k_idx))) < _floor_eps)
                    _unif = _lo0 + (_hi0 - _lo0) * xp.asarray(
                        cp.random.rand(len(k_idx)))
                    params_new[k_idx, 0] = xp.where(
                        _take_floor, _unif, params_new[k_idx, 0])
            # EXTRINSICS -- one shared helper, two stage conventions
            # (:meth:`_pe_or_pin_extrinsics`, the SAME call the F-stat RJ
            # births make):
            #
            # * SEARCH (``_replace_pe_extr_active`` False): the historical
            #   CONCRETE PIN at the stored maxima, correction exactly 0.0
            #   -- bit-identical to the pre-2026-08-28 lines it replaces
            #   (same three columns, same order, same wrapping). A pinned
            #   phi0 off its optimum only lowers acceptance, and under
            #   _replace_phase_max the scoring below refines it to the
            #   per-row optimum (rotation-on-accept keeps the credit
            #   attainable).
            # * PE (stamped + GB_PE_EXTRINSIC_DRAW): the angles are DRAWN
            #   from the maximizer-centered proposal and the real forward
            #   density is charged here, with the matching reverse density
            #   of the OLD row about ITS OWN maximizers charged below --
            #   the pe_extrinsic_draw birth/death pairing applied to the
            #   two sides of one swap. USER GENERAL RULE 2026-08-28: no
            #   maximizing over parameters during PE, so the pin (a
            #   maximize-and-keep) is not allowed to survive in a PE stage.
            _pe_extr = self._replace_pe_extr_active()
            _extr_corr_b = self._pe_or_pin_extrinsics(
                params_new, k_idx, phi0_max, iota_max, psi_max, ln_snr_b,
                active=_pe_extr)
            # Density bookkeeping runs UNCHANGED in both modes -- under
            # _fmax the pinned slot 0 is priced exactly as if it had been
            # drawn (maximize-then-pretend; _bl is then the mixture density
            # AT the center).
            _bl = self._slot0_log_proposal_floored(
                params_new[k_idx, 0], ln_center, sigma, alpha_b,
                band_sorter, _floor_eps)
            # Reverse side: old's slot-0 density about its OWN table center
            # (death convention; SAME table, SAME truncation rule). The
            # +/- log_range pair cancels but is kept for symmetry with the
            # birth/death bookkeeping.
            if _tbl is not None:
                (phi0_d, iota_d, psi_d, ln_center_d, sigma_d,
                 ln_snr_d) = self._fstat_ctr_table_lookup(params_old[k_idx])
            else:
                Ad, phi0_d, iota_d, psi_d, Fd = self._fstat_dist_centers(
                    model, params_old[k_idx], walker_ref)
                ln_center_d, sigma_d = self._dist_center_and_width(
                    params_old[k_idx], Ad, Fd)
                ln_snr_d = 0.5 * xp.log(xp.clip(2.0 * Fd, 1.0, None))
            alpha_d = (
                self._snr_trunc_alpha(ln_snr_d, sigma_d, _snr_lim)
                if _snr_trunc else None
            )
            _dl = self._slot0_log_proposal_floored(
                params_old[k_idx, 0], ln_center_d, sigma_d, alpha_d,
                band_sorter, _floor_eps)
            # Reverse extrinsic density of the OLD row about ITS OWN
            # maximizers -- the death-side mirror of _extr_corr_b, from the
            # SAME center source (table / per-row) on both sides so the
            # pair is exactly symmetric. Exactly 0.0 in the pin (search)
            # convention, so the factor line below is bit-identical there.
            _extr_corr_d = self._pe_death_extr_corr(
                params_old, k_idx, phi0_d, iota_d, psi_d, ln_snr_d,
                active=_pe_extr)
            # The container's uniform extrinsic constants enter both
            # logpdf terms of ``factors``; under the draw the +/-log V_extr
            # inside these two corrections swaps them for the real
            # -log g(new) / +log g(old) densities (the birth/death
            # convention of _run_rj_step, applied to one swapped row).
            factors[k_idx] = (
                factors[k_idx]
                + (-_bl - _log_range + _extr_corr_b)
                + (_dl + _log_range + _extr_corr_d))
            # Re-evaluate the global prior at the recentered draw (f0 and
            # the band gate are unchanged by the overwrite).
            curr_logp[k_idx] = cp.asarray(
                self.gpu_priors[self.branch_name].logpdf(params_new[k_idx]))
            keep = ~cp.isinf(curr_logp)

        # CAP-CELL destination-headroom gate (see the docstring): veto any
        # candidate whose NEWLY-entered covering cell is armed and at cap.
        # Cells the leaf already covers never veto, so its own (about to be
        # vacated) cells are always legal destinations. State is the
        # per-unit census (built at the unit's first replace round,
        # maintained on accept below).
        _rc_state = None
        _rc_cur = _rc_new = None
        # No cap_divisor gate (2026-08-29): the production config runs
        # GB_CAP_DIVISOR=1 WITH overlap, where covering sets do change
        # across the widened seams, so the destination gate is meaningful
        # at divisor 1 too. The old ``cap_divisor > 1`` guard is what made
        # this whole gate -- and with it GB_CAP_INMODEL_HEADROOM -- dead
        # code in production.
        if (
            self._cap_leaf_cap is not None
            and self._f0_col is not None
        ):
            f_cur_hz = band_sorter.coords_freqs_hz(params_old)
            f_new_hz = band_sorter.coords_freqs_hz(params_new)
            if f_cur_hz is not None and f_new_hz is not None:
                _rc_state = self._replace_cap_state(band_sorter)
                _rc_cur = self._cap_cell_members(b_i, f_cur_hz)
                _rc_new = self._cap_cell_members(b_i, f_new_hz)
                _rc_veto = self._cap_new_entry_veto(
                    _rc_state[0], _rc_state[1], t_i, w_i, _rc_cur, _rc_new,
                )
                curr_logp[_rc_veto] = -np.inf
                keep = ~cp.isinf(curr_logp)

        if bool(keep.any()):
            k_idx = xp.arange(n_prop)[keep]
            # GB_REPLACE_DEBUG=1: assert the wrapper is pure -- the residual
            # rows are BIT-IDENTICAL before the call and after it (which is
            # exactly the rejected-replacement invariant: on reject nothing
            # else touches the buffer).
            _replace_debug = os.environ.get("GB_REPLACE_DEBUG", "0") == "1"
            if _replace_debug:
                _rt_rows = xp.unique(slots[k_idx].astype(xp.int64))
                _rt_snap = buffer_obj.band_buffer[_rt_rows].copy()
            # Scoring mode (user directive 2026-08-27, _replace_phase_max):
            # DEFAULT = phase-maximized NEW side + ROTATION-ON-ACCEPT. The
            # 2026-08-24 flaw was maximized CREDIT with no phi0 write-back
            # (the value was unattainable at the written parameters); the
            # rotation below makes the written phi0 the maximizing one, so
            # the credit and the applied template agree exactly --
            # _debug_verify_replace_step stage 2b asserts it under
            # GB_DEBUG. The OLD side stays at its ACTUAL phase always
            # (d_old_act; exact multi-shard now that the router assembles
            # non_marg_d_h). GB_REPLACE_PHASE_MAX=0 restores the exact
            # concrete-parameter scoring bit-identically, and the PE-stage
            # install resolves it off by the general no-maximizing-in-PE
            # rule; _replace_phase_max_scoring adds the hard interlock
            # against rotating a DRAWN-and-priced phi0.
            _pm = self._replace_phase_max_scoring(_pe_extr)
            if _pm and not getattr(self, "_replace_pm_logged", False):
                self._replace_pm_logged = True
                logger.info(
                    "%s [GB_REPLACE_PHASE_MAX] scoring the NEW side "
                    "phase-maximized with rotation-on-accept "
                    "(GB_REPLACE_PHASE_MAX=0 restores exact scoring).",
                    self.name,
                )
            d_old, d_new, phase_new, d_old_act = buffer_obj.get_replace_ll(
                params_old[k_idx], params_new[k_idx], slots[k_idx],
                slots[k_idx], N_vals[k_idx],
                phase_maximize=_pm, leaf_inds=l_i[k_idx],
            )
            if _replace_debug:
                _rt_after = buffer_obj.band_buffer[_rt_rows]
                assert bool(xp.all(_rt_after == _rt_snap)), (
                    f"{self.name}: get_replace_ll did not restore the "
                    "residual bit-exactly (expose/score/restore leak)."
                )
                logger.info(
                    "%s [GB_REPLACE_DEBUG] expose/score/restore round-trip "
                    "bit-identical on %d cell rows.",
                    self.name, int(_rt_rows.shape[0]),
                )
            # d_old_act is the old side's actual-phase delta on BOTH modes
            # (get_replace_ll contract) -- maximized credit can never
            # attach to the old side.
            delta_old[k_idx] = d_old_act
            delta_new[k_idx] = d_new
            h_h_new[k_idx] = buffer_obj.replace_h_h_new
            # GB_DEBUG stash of the PRE-write-back candidates (the drawn
            # phi0 pin), before any rotation below.
            if self.debug:
                self._dbg_params_new_prewb = params_new.copy()
            # ROTATION-ON-ACCEPT (applied to the candidates now, before
            # the verifier and the accept write-back, so the scored rows
            # ARE the final rows): subtract the engine's maximizing
            # rotation from sampling phi0 -- the in-model repeats'
            # validated write-back convention (gb_phase_max_validate).
            # The accept path re-wraps periodics before writing.
            if _pm and phase_new is not None:
                params_new[k_idx, self._phi0_col] = (
                    params_new[k_idx, self._phi0_col] - phase_new
                )

        # Independently re-verify the scored deltas through get_add_ll, the
        # same way _run_rj_step does via _debug_verify_rj_step. Replace was
        # the ONLY move without this hook -- _debug_verify_replace_swap
        # checks the RESIDUAL identity but never the likelihood, which is
        # why a ledger defect here stays invisible until it shows up as
        # propose-level drift.
        self._debug_verify_replace_step(
            buffer_obj, params_old, params_new, slots, N_vals, l_i,
            delta_old, delta_new, keep,
        )

        delta_ll = cp.full(n_prop, -1e300)
        ok = keep & (delta_new > -1e299) & (delta_old > -1e299)
        delta_ll[ok] = delta_new[ok] - delta_old[ok]

        # SNR rejection-sampling clamp on the NEW side (add-side convention,
        # same ONE limit as births, applied to BOTH statistics -- optimal
        # sqrt(h_h) AND detected d_h/sqrt(h_h); user policy: effectively a
        # prior boundary): a sub-threshold replacement would silently
        # delete the source without death bookkeeping. d_h_new is recovered
        # from the add-convention delta (delta = d_h - 0.5*h_h on the
        # exposed residual). Skipped under the debug force-accept knob
        # (smoke-only residual-identity exercise).
        _force_accept = os.environ.get("GB_REPLACE_FORCE_ACCEPT", "0") == "1"
        _n_snr_gated = 0
        if not _force_accept:
            opt_snr_new = xp.sqrt(xp.maximum(h_h_new, 0.0))
            # Per-(walker, band) floor: the replaced source's own row. A
            # replacement is band-scoped (the NEW draw is clamped to the
            # same cell), so ``b_i`` is both the source's band and the
            # replacement's. Scalar floor -> historical expression.
            _lim = self._snr_lim_for_rows(
                buffer_obj.opt_snr_rej_samp_limit, w_i, b_i)
            _bad_new = opt_snr_new < _lim
            if getattr(buffer_obj, "snr_rej_detected", False):
                det_snr_new = ((delta_new + 0.5 * h_h_new)
                               / xp.maximum(opt_snr_new, 1e-300))
                _bad_new = _bad_new | (det_snr_new < _lim)
            _n_snr_gated = int(np.asarray(asnumpy(ok & _bad_new)).sum())
            delta_ll[ok & _bad_new] = -1e300

        beta = band_temps[b_i, t_i]
        lnpdiff = beta * delta_ll + (curr_logp - prev_logp) + factors
        accept = lnpdiff >= cp.log(cp.random.rand(*lnpdiff.shape))

        bad_mask = (delta_ll <= -1e299) | (curr_logp <= -1e229)
        bad_accepts = accept & bad_mask
        if bool(xp.any(bad_accepts)):
            if bool(xp.any(beta[bad_accepts] != 0.0)) and not (
                "fstat" in self.name or "refit" in self.name
                or "replace" in self.name
            ):
                logger.warning(
                    f"{self.name}: accepted an out-of-prior REPLACE "
                    "coordinate at beta > 0."
                )
            accept[bad_accepts] = False
        if _force_accept:
            # Debug knob (GB_REPLACE_FORCE_ACCEPT=1, smoke only): accept
            # every finite replacement so the accepted-swap residual
            # identity can be asserted deterministically. NEVER for real
            # sampling.
            accept = ~bad_mask & (prev_logp > -1e229)

        # ``accept`` is a mask over ``sel`` (the alive subset); lift it to
        # ``picked`` so the pool can mark swapped rows as newborn.
        _acc_picked = xp.zeros(len(picked["ids"]), dtype=bool)
        _acc_picked[sel[accept]] = True
        self._last_replace_accept = _acc_picked

        try:
            # replace acceptance census (printed at propose end);
            # diagnostics must never kill a propose. SNR-gated rows are
            # ALSO in bad_mask (the gate writes delta_ll=-1e300), so
            # subtract them to keep the two counters disjoint (first
            # production line double-counted: snr+nonfinite > proposals).
            self._replace_census_add(
                t_i, accept, delta_ll, _n_snr_gated,
                max(int(np.asarray(asnumpy(bad_mask)).sum())
                    - _n_snr_gated, 0))
        except Exception:
            pass

        prop_counts[0][t_i, w_i, b_i] += 1

        if bool(accept.any()):
            acc_ids = ids[accept]
            _raf = getattr(self, "_replace_accept_forensics", None)
            if _raf is not None:
                try:
                    _raf.append((
                        np.asarray(asnumpy(t_i[accept])),
                        np.asarray(asnumpy(w_i[accept])),
                        np.asarray(asnumpy(b_i[accept])),
                        np.asarray(asnumpy(delta_ll[accept]), dtype=float),
                    ))
                except Exception:
                    pass
            wrapped_new = self.periodic.wrap(
                {self.branch_name: params_new[accept][:, None, :]}, xp=xp
            )[self.branch_name][:, 0]

            _replace_debug = os.environ.get("GB_REPLACE_DEBUG", "0") == "1"
            _dbg_slot = _dbg_before = None
            if _replace_debug:
                _dbg_slot = int(slots[accept][0])
                _dbg_before = buffer_obj.band_buffer[_dbg_slot].copy()

            # STANDARD accept path applies the swap: subtract old's template
            # (= add it to the residual), add new's (= subtract it).
            buffer_obj.remove_sources_from_band_buffer(
                params_old[accept], slots[accept], N_vals[accept],
                leaf_inds=l_i[accept],
            )
            buffer_obj.add_sources_to_band_buffer(
                wrapped_new, slots[accept], N_vals[accept],
                leaf_inds=l_i[accept],
            )
            band_sorter.coords[acc_ids] = wrapped_new
            # GB_CHOL_CACHE IDs: the replacement is a different source
            self._replace_uids(band_sorter, acc_ids)
            # inds untouched: the dimension never changes.

            if _replace_debug:
                self._debug_verify_replace_swap(
                    buffer_obj, _dbg_slot, _dbg_before,
                    params_old[accept][:1], wrapped_new[:1],
                    slots[accept][:1], N_vals[accept][:1],
                    None if l_i is None else l_i[accept][:1],
                )

            # Covering-set occupancy transition (04c78c56 accounting): +1
            # every cell an accepted swap newly covers, -1 every cell it no
            # longer covers, into the per-unit census the headroom gate
            # reads -- so later rounds of this unit see true occupancy
            # (the sorter's freqs snapshot cannot).
            if _rc_state is not None:
                self._cap_covering_transition_scatter(
                    _rc_state[0], t_i, w_i, _rc_cur, _rc_new, accept,
                )

            # Tracked ll change is exactly the MH-scored delta (both sides
            # actual-phase, actual-parameters): the ledger and the accept
            # probability can no longer disagree.
            ll_change_log[t_i[accept], w_i[accept], b_i[accept]] += delta_ll[accept]
            acc_counts[0][t_i[accept], w_i[accept], b_i[accept]] += 1

    # TODO check: keep/remove/document -- GB_DEBUG replace verifier; no-op unless the move's debug flag is set (GB_DEBUG unset in launchers)
    def _debug_verify_replace_step(self, buffer_obj, params_old, params_new,
                                   slots, N_vals, leaf_inds,
                                   delta_old_actual, delta_new, keep) -> None:
        """At the REPLACE scoring site: re-verify both scored deltas through
        ``get_add_ll`` on the exposed residual, the same way
        :meth:`_debug_verify_rj_step` re-verifies births and deaths.

        Walks the swap one stage at a time and reports the likelihood at
        each, so a mismatch localises itself:

        1. ``ll_expose`` -- add-delta of the OLD source once it is exposed
           (``r' = r + h_old``). Must equal ``delta_old_actual``. A mismatch
           means the old-side bookkeeping, not the swap.
        2. ``ll_new`` -- add-delta of the FINAL new parameters (after the
           phi0 write-back) against that same ``r'``. Must equal
           ``delta_new``, which was scored PHASE-MAXIMISED on the
           pre-write-back parameters. **A mismatch here means the phi0
           write-back does not reproduce the maximising template** -- the
           applied source differs from the scored one, so every accept
           mis-reports its ll change by the difference.

        Uses only ``get_add_ll`` and the buffer's own expose/restore path --
        no likelihood is reimplemented. The residual is restored from a
        snapshot, so this is a pure observation.
        """
        if not self.debug:
            return
        try:
            xp = self.xp
            k = _to_numpy(keep).astype(bool)
            if not k.any():
                return
            idx = xp.asarray(np.where(k)[0])
            di = slots[idx]
            li = None if leaf_inds is None else leaf_inds[idx]
            rows = xp.unique(xp.asarray(di).astype(xp.int64))
            snapshot = buffer_obj.band_buffer[rows].copy()
            try:
                # Stage 1: expose the old source -> r' = r + h_old.
                buffer_obj.remove_sources_from_band_buffer(
                    params_old[idx], di, N_vals[idx], leaf_inds=li)
                d_old_chk = buffer_obj.get_add_ll(
                    params_old[idx], di, di, N_vals[idx], leaf_inds=li)
                # Stage 2: the FINAL new parameters against the same r'.
                d_new_chk = buffer_obj.get_add_ll(
                    params_new[idx], di, di, N_vals[idx], leaf_inds=li)
                # Stage 2b: re-MAXIMISE on the final parameters. Phase
                # maximisation is invariant to phi0, so ``d_new_max`` must
                # reproduce ``delta_new`` exactly; the residual rotation
                # ``phase_angle`` must be ~0 if the write-back landed the
                # template on its maximum. This separates the two causes:
                #   |resid angle| ~ 0 but d_new_chk != delta_new  -> the
                #       maximised value itself is not attainable at ANY phi0
                #       (an amplitude/basis convention issue, not phi0).
                #   |resid angle| >> 0 -> the write-back is wrong.
                d_new_max = buffer_obj.get_add_ll(
                    params_new[idx], di, di, N_vals[idx], leaf_inds=li,
                    phase_maximize=True)
                resid_ang = getattr(buffer_obj, "phase_angle", None)
                resid_ang = None if resid_ang is None else resid_ang.copy()
                # Stage 2c: BATCHING control. The scored value came from a
                # 2n-row call ([old; new] sharing the same slot rows); the
                # re-maximised value above came from an n-row call. Score the
                # new half two more ways to separate "the batch layout" from
                # "the row content":
                #   cat_on:  concat([old, new])  -> new half at rows [n:]
                #   cat_dup: concat([new, new])  -> same 2n layout, no old
                # If cat_on's new half != solo but cat_dup's halves == solo,
                # the OLD rows are corrupting the NEW rows in a shared batch.
                _nn = int(idx.shape[0])
                _di2 = xp.concatenate([di, di])
                _nv2 = xp.concatenate([N_vals[idx], N_vals[idx]])
                _li2 = None if li is None else xp.concatenate([li, li])
                d_cat_on = buffer_obj.get_add_ll(
                    xp.concatenate([params_old[idx], params_new[idx]], axis=0),
                    _di2, _di2, _nv2, leaf_inds=_li2, phase_maximize=True)
                d_cat_dup = buffer_obj.get_add_ll(
                    xp.concatenate([params_new[idx], params_new[idx]], axis=0),
                    _di2, _di2, _nv2, leaf_inds=_li2, phase_maximize=True)
                # Stage 2d: the EXACT pre-write-back rows that were scored.
                # Phase maximisation is invariant to phi0, so this must equal
                # both ``delta_new`` and the post-write-back maximum. If it
                # equals delta_new but the post-write-back value differs, the
                # maximum is NOT phi0-invariant -- the quadrature partner is
                # not h(phi0 + pi/2) in the sampled basis.
                _pre = getattr(self, "_dbg_params_new_prewb", None)
                d_pre_max = None if _pre is None else buffer_obj.get_add_ll(
                    _pre[idx], di, di, N_vals[idx], leaf_inds=li,
                    phase_maximize=True)
                d_pre_act = None if _pre is None else buffer_obj.get_add_ll(
                    _pre[idx], di, di, N_vals[idx], leaf_inds=li)
                # Stage 2e: is the scored maximum ATTAINABLE at all? Scan the
                # actual-phase add-delta over a grid of phi0 and take the best.
                # The two-quadrature |D| is an analytic maximum that assumes
                # <r|h(phi0)> is exactly sinusoidal in phi0; the narrow m-band
                # truncation breaks that, so the true attainable maximum can
                # sit BELOW the analytic one. Uses only get_add_ll.
                _ngrid = 24
                _scan = None
                if _pre is not None:
                    _base = _pre[idx].copy()
                    _best = None
                    for _g in range(_ngrid):
                        _t = _base.copy()
                        _t[:, self._phi0_col] = (
                            _base[:, self._phi0_col] + 2 * np.pi * _g / _ngrid)
                        _v = buffer_obj.get_add_ll(
                            _t, di, di, N_vals[idx], leaf_inds=li)
                        _best = _v if _best is None else xp.maximum(_best, _v)
                    _scan = _best
            finally:
                buffer_obj.band_buffer[rows] = snapshot

            def _rel(a, b):
                fin = xp.isfinite(a) & xp.isfinite(b) & (b > -1e290)
                if not bool(fin.any()):
                    return float("nan")
                return float(xp.max(xp.abs(a[fin] - b[fin])
                                    / xp.maximum(xp.abs(b[fin]), 1.0)))

            r_old = _rel(d_old_chk, delta_old_actual[idx])
            r_new = _rel(d_new_chk, delta_new[idx])
            logger.info(
                "[GB_DEBUG %s] REPLACE old-side delta vs get_add_ll on the "
                "exposed residual: max rel %.3e", self.name, r_old,
            )
            logger.info(
                "[GB_DEBUG %s] REPLACE new-side delta (final phi0) vs "
                "get_add_ll: max rel %.3e  <- large here means the phi0 "
                "write-back does not reproduce the phase-maximised template",
                self.name, r_new,
            )
            # Localise the new-side mismatch: is the maximum reproducible at
            # all, and did the write-back land on it?
            r_max = _rel(d_new_max, delta_new[idx])
            if resid_ang is not None:
                _wr = (xp.abs((resid_ang + np.pi) % (2 * np.pi) - np.pi))
                _fin = xp.isfinite(_wr)
                ang = float(xp.max(_wr[_fin])) if bool(_fin.any()) else float("nan")
            else:
                ang = float("nan")
            if _scan is not None:
                # SIGNED: positive => the analytic maximum sits ABOVE anything
                # actually attainable, i.e. every phase-maximised score is
                # inflated and the ledger drifts up on every accept.
                _ex = delta_new[idx] - _scan
                _fs = xp.isfinite(_ex) & (delta_new[idx] > -1e290)
                logger.info(
                    "[GB_DEBUG %s] REPLACE attainability: scored max MINUS "
                    "best over a %d-point phi0 scan -> max %+.3e, median "
                    "%+.3e (positive => the two-quadrature maximum is NOT "
                    "attainable at any phi0; the ledger is inflated)",
                    self.name, _ngrid,
                    float(xp.max(_ex[_fs])) if bool(_fs.any()) else float("nan"),
                    float(xp.median(_ex[_fs])) if bool(_fs.any()) else float("nan"),
                )
            if d_pre_max is not None:
                logger.info(
                    "[GB_DEBUG %s] REPLACE phi0-invariance: PRE-write-back max "
                    "vs scored %.3e | PRE max vs POST max %.3e | PRE actual-"
                    "phase vs POST max %.3e  (col2 large => the maximum is not "
                    "phi0-invariant, i.e. h(phi0+pi/2) is not the quadrature "
                    "partner in the SAMPLED basis)",
                    self.name,
                    _rel(d_pre_max, delta_new[idx]),
                    _rel(d_pre_max, d_new_max),
                    _rel(d_pre_act, d_new_max),
                )
            logger.info(
                "[GB_DEBUG %s] REPLACE batching control: cat[old;new] new-half "
                "vs solo %.3e | cat[new;new] first-half vs solo %.3e | "
                "cat[new;new] halves self-consistent %.3e  (first large + rest "
                "~0 => old rows corrupt new rows in a shared batch)",
                self.name,
                _rel(d_cat_on[_nn:], d_new_max),
                _rel(d_cat_dup[:_nn], d_new_max),
                _rel(d_cat_dup[_nn:], d_cat_dup[:_nn]),
            )
            logger.info(
                "[GB_DEBUG %s] REPLACE new-side split: remaximised vs scored "
                "max rel %.3e | residual phase angle at final phi0 max |ang| "
                "%.3e rad  (angle~0 + rel>0 => the scored maximum is not "
                "attainable at any phi0; angle>>0 => write-back is wrong)",
                self.name, r_max, ang,
            )
            # Absolute ll scale of the swap, for comparison against the
            # propose-level drift this move reports.
            tracked = (delta_new[idx] - delta_old_actual[idx])
            direct = (d_new_chk - d_old_chk)
            fin = xp.isfinite(tracked) & xp.isfinite(direct)
            if bool(fin.any()):
                logger.info(
                    "[GB_DEBUG %s] REPLACE tracked vs direct swap dll: max "
                    "ABS dev %.3e (tracked |max| %.3e)", self.name,
                    float(xp.max(xp.abs(tracked[fin] - direct[fin]))),
                    float(xp.max(xp.abs(tracked[fin]))),
                )
        except Exception as e:  # debug-only: never break the sampler
            logger.warning(
                "[GB_DEBUG %s] verify_replace_step skipped: %r", self.name, e)

    # TODO check: keep/remove/document -- GB_REPLACE_DEBUG=1 check inside the replace accept path; replace not built by the launchers
    def _debug_verify_replace_swap(self, buffer_obj, slot, r_before,
                                   p_old, p_new, slot_arr, n_arr, l_arr):
        """GB_REPLACE_DEBUG=1: assert an accepted replacement changed the
        residual by exactly ``h_old - h_new`` (direct fill_template
        comparison on one cell). The templates are materialized by filling
        each source into the zeroed slot row; the row is restored to the
        post-swap state afterwards."""
        xp = self.xp
        r_after = buffer_obj.band_buffer[slot].copy()
        try:
            buffer_obj.band_buffer[slot] = xp.zeros_like(r_after)
            # factor=+1 through the standard fill path -> +h_old in the row.
            buffer_obj.remove_sources_from_band_buffer(
                p_old, slot_arr, n_arr, leaf_inds=l_arr)
            h_old = buffer_obj.band_buffer[slot].copy()
            buffer_obj.band_buffer[slot] = xp.zeros_like(r_after)
            buffer_obj.remove_sources_from_band_buffer(
                p_new, slot_arr, n_arr, leaf_inds=l_arr)
            h_new = buffer_obj.band_buffer[slot].copy()
        finally:
            buffer_obj.band_buffer[slot] = r_after
        expected = (r_before + h_old) - h_new
        diff = float(xp.abs(r_after - expected).max())
        scale = float(xp.abs(expected).max()) or 1.0
        assert diff <= 1e-12 * scale, (
            f"{self.name}: accepted replacement residual identity violated: "
            f"max |r_after - (r_before + h_old - h_new)| = {diff:.3e} "
            f"(scale {scale:.3e})"
        )
        logger.info(
            "%s [GB_REPLACE_DEBUG] accepted-swap residual identity OK: "
            "max abs dev = %.3e (scale %.3e, slot %d)",
            self.name, diff, scale, slot,
        )

    @staticmethod
    def _replace_uids(band_sorter, acc_ids):
        """An accepted replacement is a different source: a new ID.

        Called by :meth:`_run_replace_step` on its accepted rows; no-op when
        the sorter carries no IDs or nothing was accepted.

        Args:
            band_sorter (BandSorter): The propose's sorter.
            acc_ids (xp.ndarray): Sorter rows whose replacement was accepted.
        """
        uid = getattr(band_sorter, "source_uid", None)
        n = int(acc_ids.shape[0])
        if uid is None or not n:
            return
        uid[acc_ids] = get_array_module(uid).asarray(new_source_uids(n))

    # ---- rj_replace: multiple candidate SOURCES per propose ----------------

    def _replace_passes(self) -> tuple:
        """Ordered candidate sources this REPLACE move sweeps per ``propose``.

        USER RULING 2026-09-24, reinstating ``rj_replace`` into all three v9
        search stages: *"have the replace move do one internal iteration with
        the refit/warmstart and one internal iteration of the fstat before
        moving on (inside one def propose())"*.

        A "pass" is one complete internal replace sweep -- the same machinery
        that runs today -- with the candidate container swapped. Two passes
        means every alive source is offered a warm-start replacement AND an
        F-stat replacement in the same iteration, each priced against its own
        container on both sides of the MH ratio (the sorter's death-side
        ``factors`` are computed from whichever container the pass installs,
        so the pair never mixes).

        ``()`` or a single entry -> the ordinary one-pass propose,
        bit-identically. The default is two passes only when a warm container
        has actually been installed on this move; ``GB_REPLACE_PASSES``
        (comma list of ``warm`` / ``fstat``) overrides, and
        ``GB_REPLACE_PASSES=fstat`` restores the pre-2026-09-24 behaviour.

        Called every :meth:`propose`. Returns ``()`` on every move without
        ``rj_replace``; the stock fits build no replace move by default
        (``GB_SEARCH_RJ_REPLACE`` / ``GB_PE_RJ_REPLACE``, default 0).

        Returns:
            tuple[str, ...]: Pass names in order (``"warm"``, ``"fstat"``).

        Raises:
            ValueError: When ``GB_REPLACE_PASSES`` holds anything but
                ``warm`` / ``fstat``.
        """
        if not getattr(self, "rj_replace", False):
            return ()
        raw = os.environ.get("GB_REPLACE_PASSES", "").strip()
        if raw:
            names = tuple(v.strip().lower() for v in raw.split(",") if v.strip())
            bad = sorted(set(names) - {"warm", "fstat"})
            if bad or not names:
                raise ValueError(
                    f"GB_REPLACE_PASSES must be a non-empty comma list of "
                    f"warm/fstat, got {raw!r}."
                )
        elif getattr(self, "replace_warm_distribution", None) is not None:
            names = ("warm", "fstat")
        else:
            names = ("fstat",)
        # A warm pass with no warm container installed is a silent no-op, and
        # this knob is exported per run -- say so and drop the pass rather
        # than running the F-stat container twice under two labels.
        if ("warm" in names
                and getattr(self, "replace_warm_distribution", None) is None):
            if not getattr(self, "_warm_pass_warned", False):
                self._warm_pass_warned = True
                logger.warning(
                    "[GB_REPLACE %s] a 'warm' pass was requested but no "
                    "warm-start container is installed on this move "
                    "(GB_WARM_START_COMPONENTS unset, or the recipe did not "
                    "share it). Dropping the warm pass.", self.name)
            names = tuple(n for n in names if n != "warm")
        return names

    def _replace_pass_container(self, rj_prop):
        """Swap in the current pass's candidate container at sorter build.

        Returns ``rj_prop`` unchanged outside a multi-pass replace, which is
        every move and every run that has not asked for one.

        The override is applied HERE rather than by reassigning
        ``self.rj_proposal_distribution`` around the pass deliberately: that
        attribute is what the F-stat grid machinery's refit decision reads and
        writes (``_fstat_fit_decision`` / ``_install``), so borrowing it for a
        pass could make a refit land on the borrowed value, or make the pass
        loop's restore discard a grid that was just fitted.

        Args:
            rj_prop: The move's own birth container for this branch (or None).

        Returns:
            The container the sorter is built with: ``replace_warm_distribution``
            on a ``warm`` pass, else ``rj_prop``.
        """
        src = getattr(self, "_replace_pass_source", None)
        if src is None or src == "fstat":
            return rj_prop
        cont = getattr(self, "replace_warm_distribution", None)
        if cont is None:
            return rj_prop
        return cont[self.branch_name] if isinstance(cont, dict) else cont

    def _propose_replace_passes(self, model, state, passes):
        """Run one complete replace sweep per entry in ``passes``.

        Logging is deliberately heavy. ``rj_replace`` was RETIRED once for a
        propose-level lnL drift of 1.5-1.9e3 -- three orders above every other
        move -- root-caused to a phase-max credit that was not attainable at
        any actual phi0, and it is being reinstated on the hypothesis that the
        old GPU/scoring setup was the cause. So each pass prints its own
        acceptance census and its own measured lnL drift, and the two are
        attributable to a single container rather than pooled.

        Each pass sets ``_replace_pass_source`` (shipped to the ranks as
        ``replace_pass_source``) and runs :meth:`_propose_dispatch`.
        Only reached by a replace move with two or more passes (not built in
        the 9mo / 12mo runs).

        Args:
            model (eryn.model.Model): Carrier of sampler information.
            state (GFState): Current state.
            passes (tuple[str, ...]): From :meth:`_replace_passes`.

        Returns:
            tuple[GFState, np.ndarray]: The final state and the OR of the
            passes' accepted masks.
        """
        accepted = None
        for i, src in enumerate(passes):
            self._replace_pass_source = src
            logger.info(
                "[GB_REPLACE %s] pass %d/%d: candidate source = %s "
                "container.", self.name, i + 1, len(passes), src.upper())
            _ll0 = self._replace_pass_ll(state)
            try:
                state, acc = self._propose_dispatch(model, state)
            finally:
                self._replace_pass_source = None
            _ll1 = self._replace_pass_ll(state)
            if _ll0 is not None and _ll1 is not None:
                _d = float(np.max(np.abs(_ll1 - _ll0)))
                logger.info(
                    "[GB_REPLACE %s] pass %d/%d (%s) done: max |dlnL| over "
                    "the cold chain = %.4g. ⚠ The retirement signature was a "
                    "propose-level drift of 1.5-1.9e3; anything at that scale "
                    "here means the move is misbehaving the way it used to.",
                    self.name, i + 1, len(passes), src, _d)
                if _d > 1.0e3:
                    logger.warning(
                        "[GB_REPLACE %s] pass %s lnL moved by %.4g in ONE "
                        "pass -- this is the recorded rj_replace failure "
                        "signature. Check [GB_ACCEPT replace-split] above and "
                        "consider GB_REPLACE_PHASE_MAX=0 / "
                        "GB_SEARCH_RJ_REPLACE=0.", self.name, src, _d)
            accepted = acc if accepted is None else (accepted | acc)
        return state, accepted

    @staticmethod
    def _replace_pass_ll(state):
        """Cold-chain log-like of ``state`` as a host array, or ``None``.

        Diagnostic only -- it must never be able to break a propose, so every
        shape/attribute assumption is guarded rather than asserted.

        Args:
            state (GFState): The state.

        Returns:
            np.ndarray or None: ``log_like[0]`` copy, or None.
        """
        try:
            ll = getattr(state, "log_like", None)
            if ll is None:
                return None
            arr = np.asarray(_to_numpy(ll), dtype=float)
            return arr[0].copy() if arr.ndim >= 2 else arr.copy()
        except Exception:  # noqa: BLE001 -- a diagnostic, never a failure mode
            return None

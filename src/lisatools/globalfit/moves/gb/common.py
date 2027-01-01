"""What several parts of the galactic-binary moves share: the names of the commands between
processes, the registries of the F-statistic fit, the kinds of in-model steps, and which
coordinates are sampled.
"""

from __future__ import annotations

import collections
from ....sampling.gb_two_groups import two_group_prior


#: One F-stat fit against one walker's residual, and the ranks doing it.
FStatFitSlot = collections.namedtuple(
    "FStatFitSlot",
    "slot walker owner_rank local_index group_ranks needs_bcast",
)


#: In-model proposal when ``GB_INMODEL_PROPOSAL`` is unset.
#:
#: ``"observable"`` since 2026-09-01. The two legacy components it
#: replaces are, in practice, one: GB sets ``stretch_probability = 0.0``
#: (the :class:`GBSpecialBase` constructor default), so ``infomat`` is the
#: only in-model proposal that actually runs -- confirmed in the v7 log,
#: where every GB line reads ``in-model by proposal type -- infomat:`` and
#: only VGB (then on a stretch probability of 1.0; since 2026-09-15 the VGB
#: default ``VGB_INMODEL_PROPOSAL=observable`` sets 0.0, see
#: ``_vgb_inmodel_defaults``) reported ``stretch:``.
#:
#: And ``infomat`` is the measured-broken one. On the real flagship Fisher
#: its joint draw walks an ``f0``-``fdot`` ridge of slope ``-0.898 T``
#: where the chirp geometry demands ``-T/2``; the excess lands as 0.170
#: bins of spurious ``f_mid`` motion per fdot step, against a 0.012-bin
#: posterior width at rho = 46. Every attempt to move ``fdot`` therefore
#: pays ~14 sigma, which is why ``fdot`` does not move.
#:
#: ``GB_INMODEL_PROPOSAL=legacy`` reverts, deliberately: v7 is the
#: baseline and a same-seed revert path is what makes the v8 comparison
#: readable. Do not delete the legacy branches while that comparison is
#: still wanted.
_INMODEL_PROPOSAL_DEFAULT = "observable"

_INMODEL_PROPOSAL_KINDS = ("observable", "legacy")

#: VGB in-model proposal kinds (``VGB_INMODEL_PROPOSAL``). ``observable``
#: is the reduced GB composite step (user ruling 2026-09-15, see
#: :func:`_vgb_inmodel_proposal_kind`); ``eigen`` is the 09-15-morning
#: default it supersedes -- the plain SAMPLING-basis one-axis eigen draw,
#: whose ``fdot_astro_ratio`` axis carries EXACTLY zero curvature in this
#: basis; ``stretch`` is the pure-stretch legacy.
_VGB_INMODEL_PROPOSAL_DEFAULT = "observable"

_VGB_INMODEL_PROPOSAL_KINDS = ("observable", "eigen", "stretch")

#: Cached refusal marker for :meth:`_observable_map` -- distinct from
#: ``None`` so "not built yet" and "ineligible basis" cannot be confused.
_OBS_MAP_INELIGIBLE = object()

#: ``rho`` for a source whose block snapshot is missing. EFFICIENCY ONLY:
#: it sets a step size, not a measure, so a wrong value costs acceptance
#: and never correctness. Deliberately not 0 -- that is an infinite step.
_OBS_RHO_FALLBACK = 10.0

#: Extrinsic step as a fraction of the prior box, used only when no
#: information matrix is available (``chol is None``).
_OBS_PRIOR_STEP_FRAC = 0.1


#: Repeats between host polls of the convergence latch. Detection is exact
#: per repeat (device-side); only ACTING on it -- rebuilding the row sets,
#: ending the block -- costs a sync, so it is amortized. Deliberately a
#: constant and not a knob: it trades at most this many wasted repeats per
#: converged row against one host sync, and there is no regime where a user
#: should be tuning it.
_CONVERGE_POLL_EVERY = 5


#: The fan-out commands ONE GB propose issues, in the order the head issues
#: them (multi-rank walker-block port, Plan 4 / design spec "WP5. GB move
#: fan-out"). Every compute rank -- the head included -- runs them on its own
#: walker block against its own B-row ACA, so the command COUNT is symmetric
#: across ranks even when a block has nothing to do (the head marks such a
#: block ``payload["neutral"]``; a rank never returns early on its own).
#: ``gb_run_proposal`` OPENS the per-propose :class:`GBRankSession` and
#: ``gb_finish`` tears it down.
#:
#: ``gb_sync`` is the ONE-WALKER REPLICA mode's fourth command (Plan 2): there
#: every rank holds a replica of the same walker and owns a static band range,
#: so each rank's finish-time branch is authoritative only for the sources in
#: ITS bands and stale for every other rank's. The head merges by owned
#: physical source (:func:`merge_owned_sources`) and then ships the MERGED branch
#: back with ``gb_sync``, which is where the finish-time authoritative rebuild
#: (``check_ll_inject``) actually happens. It is issued ONLY in replica mode
#: and opens no session (``gb_finish`` has already torn it down).
#: The LAST FOUR are the F-stat epoch fit (parallel-fit spec 2026-09-16), not
#: part of that session: they are issued from the head's ``setup()`` BEFORE
#: any session exists -- harmless, because the session token is captured from
#: the opening ``gb_run_proposal`` and ``call_index`` is counted per
#: ``(move, op)``. They are listed in the order the fit issues them.
#: ``gb_fstat_ref_row`` replicates the reference walker's residual +
#: inverse-PSD rows to every rank; ``gb_fstat_comb`` splits stage A's comb
#: scan by contiguous NODE range, one command per sky level;
#: ``gb_fstat_stage_b`` splits the epoch grid sweep by contiguous box range;
#: ``gb_fstat_release`` drops the replicated row, the sig-het scorer cached
#: beside it AND the scorer's reference blocks on the GB comp -- the
#: expensive half, and the half the closure alone does not own -- on every
#: rank once the fit's last group is assembled, then frees the memory pool.
GB_OPS = ("gb_run_proposal", "gb_run_tempering", "gb_finish", "gb_sync",
          "gb_fstat_ref_row", "gb_fstat_comb", "gb_fstat_stage_b",
          "gb_fstat_release")

#: The GB parallel residual search's build command (``rj_para_search_pe``,
#: issued from the head's ``setup()`` with no session open, like the F-stat
#: fit ops). Kept OUT of :data:`GB_OPS`, whose exact contents three suites
#: pin as the session + F-stat protocol; ``gf_serve`` dispatches it after the
#: four session ops and before the F-stat ops.
GB_PARA_SEARCH_OP = "gb_para_search"

#: Head-set knobs every compute rank must follow PER PROPOSE.
#:
#: A recipe step applies its stage profile and its PE declarations to the
#: HEAD's move objects (``SearchStageProfileStep._apply_profile``,
#: ``apply_inmodel_repeats``, ``apply_rj_flip_fraction`` run from the
#: recipe's announce path, which only the head executes). The compute ranks
#: hold their OWN move objects, built from the same env at construction, and
#: never saw those writes. 6mo jobs 675/685/695 (4 walkers on 4 compute
#: ranks): the log shows ONE ``[V9-STAGE gb_search_3] entering`` line against
#: FOUR construction lines, and the ``[GB_ACCEPT rj-split rj_prior_removal]``
#: lines show births on exactly one block (the head's walker 0) and
#: ``births 0`` on the other three -- the stage-3 ``prior_births`` reached
#: one walker in four, and so did ``opt_snr`` 8 -> 5 and ``phase_maximize``
#: True -> False. Shipped in ``clock_vals`` on every ``gb_run_proposal``,
#: installed by :meth:`GBSpecialBase._enter_rank_block` and restored
#: by :meth:`GBSpecialBase._exit_rank_block`, so the ranks' bodies
#: run under the head's live values and the rank object keeps its own
#: between commands.
GB_RANK_LIVE_ATTRS = (
    "opt_snr_rej_samp_limit",   # stage profile opt_snr (the birth SNR floor)
    "phase_maximize",           # stage profile phase_maximize
    "rj_removal_only",          # stage profile prior_births (rj_prior_removal)
    "rj_flip_fraction",         # PE declaration (GB_PE_RJ_FLIP_FRACTION)
    "num_repeat_proposals",     # PE declaration (in-model repeats)
    # PE declaration, per provenance class (user ruling 2026-10-04: 25 for
    # newborns AND survivors in PE). The RJ moves' in-model polish budgets;
    # without shipping them the head's 25 / 25 would reach one walker in four.
    "inmodel_repeats_newborn",
    "inmodel_repeats_survivor",
    # Stage profile ``inmodel_budget`` (Mike 2026-10-16: gb_search_2 spends
    # less time in the in-model steps, gb_search_1 unchanged): the pure
    # in-model moves' group window (passes) and the RJ moves' newborn
    # convergence window (repeats); ``num_repeat_proposals`` above carries
    # the repeats per pass. Without shipping them the head's values would
    # reach one walker in four (see ``recipe.apply_inmodel_budget``).
    "inmodel_group_iters",
    "inmodel_converge_iters",
)

#: F-stat op -> the ``GBSpecialRJFStatGridMove`` attribute its served body
#: needs. ``gf_serve`` checks this before dispatching, so a command addressed
#: to a GB move that cannot run an F-stat fit fails with a named error on
#: EVERY rank at once, instead of an ``AttributeError`` raised from inside a
#: body -- which for ``gb_fstat_ref_row`` would strand the other ranks in its
#: broadcast.
_FSTAT_OP_REQUIRES = {
    "gb_fstat_ref_row": "_gb_free_residual",
    "gb_fstat_comb": "_fstat_call",
    "gb_fstat_stage_b": "_fstat_call",
}


#: Process-local cache of fitted F-stat birth grids, keyed by epoch cache
#: directory -> ``(container, epoch, n_peaks)``. Lets every move sharing a
#: fit dir reuse the FIRST one's result with no refit and no npz reload.
#: A refit evicts every older epoch of its fit dir (:func:`_evict_fstat_epochs`);
#: the on-disk epoch caches are the cross-process equivalent.
_FSTAT_GRID_REGISTRY: dict = {}

#: Process-local cache of epoch F-stat CENTER tables, keyed by epoch cache
#: directory -> the device-resident table dict (or ``None`` when that epoch
#: has no drawable f0 support). Same sharing contract as
#: :data:`_FSTAT_GRID_REGISTRY`: whichever move installs the epoch first pays
#: the sweep, the rest take the identical table.
_FSTAT_CTR_TABLE_REGISTRY: dict = {}


#: Fit dirs this process has already force-refitted under
#: ``GB_FSTAT_FORCE_REFIT=1`` (one forced epoch per dir per process).
_FSTAT_ENV_FORCED_ROOTS: set = set()


#: Process-local map ``(fstat_root, stage serial) -> epoch number`` for the
#: FORCED refits the v9 per-stage profile arms (see
#: :meth:`GBSpecialRJFStatGridMove.arm_fstat_refit`).
#:
#: ⚠ WHY IT IS SHARED RATHER THAN PER-MOVE. Several moves share one fit dir
#: (``rj_fstat_search`` and ``rj_replace`` at minimum, plus ``rj_warm_search``
#: when armed). Each resolves "the new epoch" as ``latest + 1``, and the first
#: one to fit CREATES that directory -- so a per-move answer would give move A
#: epoch k+1, move B epoch k+2, and the stage would pay for TWO full comb
#: scans (~2800 s each at 6mo) instead of one. Agreeing here means move B
#: lands on the same key and takes the
#: :data:`_FSTAT_GRID_REGISTRY` cross-move reuse path instead.
_FORCED_FSTAT_EPOCH: dict = {}


def _gb_sampling_third_name(move) -> str:
    """Column-2 name of the run's GB sampling basis.

    ``"fdot"`` for the legacy basis, ``"Mc"`` for chirp-mass runs
    (``GBSettings.use_chirp_mass``), read off the move's transform-container
    ``input_basis`` -- so GMM RJ containers assemble in the SAME basis the
    sampler walks in. Used by :class:`GBSpecialRJSerialSearchMCMC` and
    :class:`GBSpecialRJRefitMove`.

    Args:
        move: A GB move (its ``transform_fn`` is read).

    Returns:
        str: ``"Mc"`` or ``"fdot"``.
    """
    ib = list(getattr(getattr(move, "transform_fn", None), "input_basis", None) or [])
    return "Mc" if "Mc" in ib else "fdot"


def _gb_fdot_astro_ratio_max(move):
    """Half-width M of the U[-M, M] fdot_astro_ratio prior, or None.

    Read off the move's own run prior so RJ-birth / GMM-refit containers
    append the 9th column with the SAME bounds the sampler walks in
    (``None`` for the 8-column bases). Independent of the move subclass.
    Used by :meth:`GBSpecialRJFStatGridMove._run_fstat_fit` (the 9mo / 12mo
    fit's ``ratio_max``) and the serial-search, para-search and refit moves.

    Args:
        move: A GB move (``_fdot_astro_col``, ``priors`` and
            ``branch_name`` are read).

    Returns:
        float or None: The prior's maximum, or None.
    """
    if getattr(move, "_fdot_astro_col", None) is None:
        return None
    priors = getattr(move, "priors", None)
    cont = priors.get(move.branch_name) if isinstance(priors, dict) else None
    groups = two_group_prior(cont)
    if groups is not None:
        return groups.ratio_max
    d = getattr(cont, "priors_in", {}).get("fdot_astro_ratio") if cont else None
    return float(d.maximum) if d is not None else None


def _gb_use_distance(move) -> bool:
    """True when slot 0 of the run's GB sampling basis is ``dist`` (kpc).

    Read off the move's transform-container ``input_basis`` so GMM/refit
    containers assemble slot 0 in the SAME basis the sampler walks in
    (``dist`` vs ``A``). Also read by the base class's F-stat distance-birth
    / replace / slot-0 helpers and RJ step, the serial search and the refit
    move.

    Args:
        move: A GB move (its ``transform_fn`` is read).

    Returns:
        bool: True for a distance basis.
    """
    ib = list(getattr(getattr(move, "transform_fn", None), "input_basis", None) or [])
    return len(ib) > 0 and ib[0] == "dist"

"""The settings that the staged run reads from the environment.

The names, their meaning and the defaults: :mod:`lisatools.globalfit.staged`.
"""
from __future__ import annotations

import logging
import os
import sys
from lisatools.utils.env_register import default_of, read_env

logger = logging.getLogger("combined_staged")


def seed_environment() -> None:
    """Set the defaults of this run that differ from those of the stock fits.

    Call it before anything imports ``lisatools.globalfit.stock.erebor``. What is set already stays.
    """
    if "lisatools.globalfit.stock.erebor" in sys.modules and "GB_MODE" not in os.environ:
        logger.warning(
            "lisatools.globalfit.stock.erebor was imported first, and it read the environment without "
            "the defaults of the staged run (GB_MODE=search, ...). For the fit of a launched run, "
            "call lisatools.globalfit.staged.seed_environment() before that import.")
    # GB stage scoping -- MUST be seeded before ANY lisatools.globalfit.stock
    # import: ``erebor``'s module-level default instances snapshot every
    # env-backed field at import time and ``erebor.all_sources(...)`` CLONES
    # that snapshot, so a setdefault placed after the import is invisible.
    # GB_MODE=search arms the SEARCH-stage GB operators (leaf caps from 1, birth
    # phase-max, flip 1.0, zero-leaf start -- injection/SNR seeding skipped);
    # GB_PE_MOVES_STRICT keeps that scoped: the pe-NAMED instances (rj_prior /
    # rj_fstat_mcmc / rj_refit, the full_pe stage) stay strictly PE regardless.
    os.environ.setdefault("GB_MODE", "search")
    os.environ.setdefault("GB_PE_MOVES_STRICT", "1")
    # The gb_search stage lists Operator("rj_prior_removal") -- build_gb_moves only
    # CONSTRUCTS that stock operator when gb.search_prior_removal is on (and mode is
    # search), so the knob must default on here or recipe materialization fails
    # with "no stock operator under this name". Search-stage-only either way: the
    # operator is search-gated and full_pe never references it.
    os.environ.setdefault("GB_SEARCH_PRIOR_REMOVAL", "1")
    # GB_RIDGE_GIBBS (default 1): zero-likelihood fiber resample of the exact
    # Mc-ratio-distance degeneracy after the RJ cycle in both GB stages -- the
    # (Mc, r, dist) marginals are frozen along the curved ridge without it
    # (measured 2026-08-20). Registered by build_gb_moves; =0 removes it.
    # NITER is the name this script's docs (and muscle memory) use; the stock
    # field is general.num_iterations -> env NUM_ITERATIONS (rule 0). Map it
    # HERE, before any stock.erebor import snapshots the env -- a bare NITER
    # was silently ignored (the smoke "NITER=12" never applied; runs ended at
    # whatever NUM_ITERATIONS resolved to, looking like silent deaths).
    if read_env("NITER") and not read_env("NUM_ITERATIONS", None):
        os.environ["NUM_ITERATIONS"] = read_env("NITER")


def _env_flag(name: str) -> bool:
    return read_env(name).strip() in ("1", "true", "True")


#: Operators that must never be dropped, whatever ``GB_SEARCH_DROP_MOVES``
#: says. ``rj_fstat_search`` is the DESIGNATED UPDATER
#: (``leaf_cap_update=True``) and the only operator that runs the level-3
#: judge and the stage-end check, so dropping it would leave the stage
#: silently unable to END -- the failure would look like "the gate never
#: latches", which is exactly the class of bug this run has already spent
#: days on.
_UNDROPPABLE_SEARCH_MOVES = frozenset({"rj_fstat_search"})

_DROP_LOGGED = set()


def _dropped_search_moves() -> frozenset:
    """``GB_SEARCH_DROP_MOVES`` -- comma-separated operator names to omit.

    Cost knob for a long search stage. 6mo v9 job 662 spent 1392 s in
    ``in_model`` plus 1248 s in ``in_model_fstat`` out of a 5564 s
    iteration (47%); the two are the SAME CLASS -- one pure in-model
    polish per RJ operator -- so with cold births at ~1e-4 acceptance a
    single group-rule polish per iteration is enough and the second is
    ~1250 s of duplication.

    Applies to the pure in-model SLOTS only, which is where both stage
    assemblies in this file gate their optional operators. A name this
    cannot honour is reported rather than ignored: a knob that silently
    reaches nothing is the recurring failure mode in this run.
    """
    raw = read_env("GB_SEARCH_DROP_MOVES").strip()
    if not raw:
        return frozenset()
    want = {p.strip() for p in raw.split(",") if p.strip()}
    bad = want & _UNDROPPABLE_SEARCH_MOVES
    if bad:
        raise SystemExit(
            f"GB_SEARCH_DROP_MOVES lists {sorted(bad)}, which cannot be "
            f"dropped: rj_fstat_search is the designated updater "
            f"(leaf_cap_update=True) and the only operator that runs the "
            f"level-3 valve judge and the stage-end check. Dropping it "
            f"leaves gb_search unable to end, and the symptom is "
            f"indistinguishable from a broken gate.")
    return frozenset(want)


def _inmodel_after_removal() -> bool:
    """``GB_SEARCH_INMODEL_AFTER_REMOVAL`` -- default ON.

    ``rj_prior_removal`` is the ONLY RJ operator with no in-model partner,
    so until now the saved state -- and the residual the NEXT
    iteration's births are drawn against -- was the post-death state
    with no group-rule pass over it. The surviving twin of a killed
    double is precisely the cell that needs readjusting after the
    death.

    ⚠ NOT A DOUBLES CURE, and the comment is here so nobody reads it as
    one: deaths are still JUDGED on the unadjusted residual. This is
    correctness of the saved state and better births from it.
    """
    return read_env("GB_SEARCH_INMODEL_AFTER_REMOVAL").strip() in ("1", "true", "True", "yes", "on")


def _drop_slot(slot: str) -> bool:
    """Is this stage slot dropped by the knob? Logs once per slot."""
    if slot not in _dropped_search_moves():
        return False
    if slot not in _DROP_LOGGED:
        _DROP_LOGGED.add(slot)
        logger.info(
            "[V9-STAGE] GB_SEARCH_DROP_MOVES: %r omitted from every search "
            "stage composition. The move is still BUILT (dropping it from "
            "the build would fail materialization for any stage that still "
            "lists it); it simply never runs.", slot)
    return True


def _pe_combine_kwargs() -> dict:
    """Combine kwargs shared by every PE stage.

    PE cycle style (user ruling 2026-08-26): the SEARCH-style single
    propose per iteration -- the backend stores ONE row per iteration,
    fixing the 1-row-per-operator PE storage the random_choice mode produced
    -- but the cycle composition is DRAWN each iteration: ``len(operators)``
    weighted draws WITH replacement, all proposals equal weight by
    default. FULL_PE_WEIGHTED_CYCLE=0 + FULL_PE_RANDOM_CHOICE=1 restores
    the legacy one-operator-per-step mode; search stages pass neither flag
    and are untouched.
    """
    return dict(
        share_temperature_control=False,
        weighted_cycle=_env_flag("FULL_PE_WEIGHTED_CYCLE"),
        random_choice=_env_flag("FULL_PE_RANDOM_CHOICE"),
    )


def _apply_smoke_defaults() -> None:
    """Shrink every cost axis and arm the debug verifications.

    ``setdefault`` throughout: an explicitly-set knob always wins, so the
    same script serves the smoke and the production run and the diff between
    them is exactly this function.
    """
    smoke = {
        # --- shape ---
        # 12, not 3: the chunked noise search (MAXLOGL_ITERS_PER_STEP) now
        # spends real engine iterations per stage -- this is the run-wide
        # total -- and the budget must reach the GB stages. NUM_ITERATIONS
        # is the REAL knob (NITER was a dead name; the module-top shim maps
        # it now).
        "NUM_ITERATIONS": "12",
        "NWALKERS": "8",
        "GB_NTEMPS": "6",
        "VGB_NTEMPS": "4",
        "PSD_NTEMPS": "4",
        # --- band: 5 WDM layers instead of 13 ---
        # _band_klohi snaps INWARD and requires >= 3 whole layers, so the
        # span must clear ~4*layer_df (1.3889e-4 Hz) after snapping. 7.0-7.3
        # mHz gives k_lo=51, k_hi=52 -> ONE layer, and raises.
        # 7.0-7.8 mHz gives k_lo=51, k_hi=56 -> 5 layers, 3 interior.
        "GB_MIN_FREQ": "7.0e-3",
        "GB_MAX_FREQ": "7.8e-3",
        "GB_NUM_REPEAT_PROPOSALS": "20",
        "GB_N_SUBBANDS": "256",
        # --- F-stat fit: every stage still RUNS, each does less work ---
        "FSTAT_N_PER_AXIS": "8",
        "FSTAT_COMB_NSKY_MAX": "32",
        "FSTAT_COMB_NSKY_MIN": "8",
        "FSTAT_PEAKS_PER_BAND": "5",
        "FSTAT_CKPT_SECS": "15",   # so checkpointing actually fires
        # --- verification ---
        "GB_DEBUG": "1",
        # ONE band: unset renders a WDM tile per source per block.
        "GB_DEBUG_PLOT_BAND": "1",
        "GB_DEBUG_PLOT_WALKER": "0",
    }
    for k, v in smoke.items():
        os.environ.setdefault(k, v)


# mbh/emri/sobbh arming (campaign S6): branch -> (env, mojito class), in the
# sobbh -> mbh -> emri BANKING order (user ruling 2026-08-27: the cheap
# branch banks its progress before the minutes-per-leaf MBH/EMRI proposals
# put the iteration at risk; operator order is not a sampling statement).
_SOURCE_BRANCH_ENVS = (
    ("sobbh", "SOBHB_IDS", "SOBHB"),
    ("mbh", "MBHB_IDS", "MBHB"),
    ("emri", "EMRI_IDS", "EMRI"),
)


def _source_ids_from_env() -> dict:
    """Armed source branches: {branch: [ids]} from MBHB_IDS/EMRI_IDS/SOBHB_IDS.

    Absent or empty env = branch NOT armed (it is removed, today's
    behavior). Mirrors source_runtime.default_source_ids' parsing.
    """
    armed = {}
    for branch, env, _cls in _SOURCE_BRANCH_ENVS:
        raw = read_env(env, "")
        ids = [int(x) for x in raw.split(",") if x.strip() != ""]
        if ids:
            armed[branch] = ids
    return armed


#: THE v9 SEARCH STAGE TABLE -- ``(stage name, profile, samples noise)``.
#:
#: User spec 2026-09-24. One ``gb_search`` stage becomes three that differ in
#: exactly four things, and this tuple is the single place all four are
#: stated, so the GB-only composition and the full one cannot drift:
#:
#:   * ``phase_maximize`` -- the RJ BIRTH phase-maximization heuristic.
#:     On in stage 1 (hunting: take the credit), off afterwards.
#:   * ``opt_snr`` -- the GB SNR prior boundary. 8 in stage 1 ("SNR 5 = noise,
#:     keep 8" -- a boundary of 5 measurably ballooned the hot ladder with
#:     noise births), 5 once the loud population is assembled and the faint
#:     tail must become reachable.
#:   * ``peak_min_snr`` -- the F-stat peak-selection floor. Operators with the
#:     opt-SNR boundary; 6.25 is the landed 2026-09-23 knee value.
#:   * samples noise -- whether the psd/galfor operators are in the stage at all.
#:
#: ⚠ ``peak_min_snr`` is consumed when the F-stat grid is FITTED and stamped
#: into the stage-B cache, whose loader refuses a mismatch. The stage entry
#: therefore sets an in-code override AND forces a fresh-epoch refit; see
#: ``recipe.SearchStageProfileStep``. Nothing on disk is deleted.
#: ``full_pe``'s F-stat peak floor, declared for the same reason the search
#: stages declare theirs: the override the search stages install is
#: process-global, so an undeclared full_pe would inherit gb_search_3's value
#: silently. 6.25 is what the design wants here (an assembled model's faint
#: tail must stay reachable) -- this makes choosing it explicit. ``None``
#: would clear the override and hand the stage back to FSTAT_PEAK_MIN_SNR.
#: Since 2026-10-12 it is the floor of the LIVE-residual operator
#: (``rj_fstat_pe_residual``); the GB-free galaxy operator ``rj_fstat_pe`` carries
#: its OWN floor, GB_FSTAT_PEAK_MIN_SNR_PE_GB_FREE (6.5), scoped around its
#: fit and applied to a loaded epoch as a cut on the cached peaks.
_PE_PEAK_MIN_SNR = 6.25


def _pe_rj_flip_fraction() -> float:
    """The GB RJ flip fraction full_pe declares on entry: GB_PE_RJ_FLIP_FRACTION
    (the launcher's 0.1) or the recipe's 0.2 code default.

    Declared per stage because, with the GB branch in search mode, the
    recipe builds the PE-named RJ operators with the SEARCH fraction
    (``_rj_flip_default`` follows ``gb_info.mode``), so the PE knob would
    otherwise reach nothing in a v9 run (user ruling 2026-10-02: "make sure
    for GBs, during full PE all RJ moves sample 0.1 of the available slots").
    """
    from lisatools.globalfit.recipe import _pe_rj_flip_default

    return float(_pe_rj_flip_default())


def _replica_pe_knobs() -> dict:
    """The replica-PE stage's convergence knobs (user design 2026-10-03).

    REPLICA_PE_WINDOW (10): rows the trends are fitted over ("over say 10
    replica pe iterations"); REPLICA_PE_LEAF_TOL (10): the largest total
    change over the window any of min/mean/max cold leaves may show;
    REPLICA_PE_LNL_TOL (100): the same for min/mean/max cold lnL, nats;
    REPLICA_PE_MIN_ITERS (= window): rows in-stage before the check runs.
    """
    window = int(read_env("REPLICA_PE_WINDOW").strip() or default_of("REPLICA_PE_WINDOW"))
    leaf_tol = float(read_env("REPLICA_PE_LEAF_TOL").strip() or default_of("REPLICA_PE_LEAF_TOL"))
    lnl_tol = float(read_env("REPLICA_PE_LNL_TOL").strip() or default_of("REPLICA_PE_LNL_TOL"))
    min_iters = int(read_env("REPLICA_PE_MIN_ITERS", "").strip() or window)
    if window < 3 or leaf_tol <= 0 or lnl_tol <= 0 or min_iters < window:
        raise ValueError(
            f"REPLICA_PE_WINDOW={window} must be >= 3, REPLICA_PE_LEAF_TOL={leaf_tol} and "
            f"REPLICA_PE_LNL_TOL={lnl_tol} > 0, REPLICA_PE_MIN_ITERS={min_iters} >= the window.")
    return dict(window=window, leaf_tol=leaf_tol, lnl_tol=lnl_tol, min_iters=min_iters)


def _pe_inmodel_repeats():
    """``{branch: n}`` full_pe declares for its operators' in-model repeats, or None.

    ``PE_INMODEL_REPEATS`` (int; unset = leave every operator as built) applies to
    the branches in ``PE_INMODEL_REPEATS_BRANCHES`` (comma list; default
    ``gb,vgb,sobbh,mbh,psd,galfor`` -- user ruling 2026-10-02: "in-model
    repeats of 25 for all sources except emris for right now for PE. This
    includes VGBs and GBs ... that way we have a general 'thinning' factor
    of 25", so the noise branches are in the set and EMRI is not). Per
    STAGE, not process-global: the built operators are shared with the search
    stages, whose repeat counts stay what their knobs say.
    """
    raw = read_env("PE_INMODEL_REPEATS", "").strip()
    if not raw:
        return None
    n = int(raw)
    if n < 1:
        raise ValueError(f"PE_INMODEL_REPEATS={n} must be >= 1.")
    branches = [b.strip() for b in read_env("PE_INMODEL_REPEATS_BRANCHES").split(",") if b.strip()]
    if not branches:
        raise ValueError("PE_INMODEL_REPEATS_BRANCHES is empty.")
    return {b: n for b in branches}

V9_SEARCH_STAGE_PROFILES = (
    # prior_births (user ruling 2026-10-02: "set it specifically for gb search
    # 3 ... prior removal only for gb search 1"): what rj_prior_removal
    # proposes in the stage -- False = deaths only (the pruning operator), True =
    # births AND deaths from the prior container. Stated for EVERY stage
    # because the operator object is shared across them (a stage without the key
    # would inherit whatever the previous stage left); GB_SEARCH_{N}_PRIOR_BIRTHS
    # overrides a row. Applied operator-scoped by SearchStageProfileStep, never
    # broadcast (rj_removal_only on rj_fstat_search = no births).
    ("gb_search_1",
     dict(phase_maximize=True, opt_snr=8.0, peak_min_snr=8.0,
          prior_births=default_of("GB_SEARCH_1_PRIOR_BIRTHS")), False),
    # ⚠ STAGE 2 DOES NOT PHASE-MAXIMIZE, and the reason is the row itself.
    # It is the stage that DROPS the floors -- opt SNR 8 -> 5, F-stat peak
    # 8 -> 6.25 -- so it is already reaching for weaker, more marginal
    # sources. Maximizing the phase on top of that would add a second
    # optimistic bias to exactly the population least able to afford one:
    # a maximized delta is an upper bound on what the source can pay, and
    # near the floor that is the difference between a real detection and
    # a noise peak (user ruling 2026-09-25, correcting the same day's
    # "1 and 2" to stage 1 only). Only stage 1 -- the high-floor, high-
    # confidence pass -- maximizes.
    ("gb_search_2",
     dict(phase_maximize=False, opt_snr=default_of("GB_SEARCH_2_OPT_SNR"), peak_min_snr=6.25,
          prior_births=default_of("GB_SEARCH_2_PRIOR_BIRTHS")), False),
    # reset_band_max (user ruling 2026-09-30): stage 3 is the stage whose noise
    # MOVES, so the shutoff valve's per-(walker, band) cold-lnL max carried in
    # from the fixed-noise stages is re-learned from -inf at entry instead of
    # inherited ("instead of starting from the stored value, let's reset
    # that"). Job 672's stage 3 ended on the shutoff rule after three
    # iterations because every band sat below a max earned under the old
    # noise. The galfor ratchet resets it again at every nudge.
    ("gb_search_3",
     dict(phase_maximize=False, opt_snr=default_of("GB_SEARCH_3_OPT_SNR"), peak_min_snr=6.25,
          reset_band_max=True, prior_births=default_of("GB_SEARCH_3_PRIOR_BIRTHS")), True),
)

#: Per-stage override of the profile's ``opt_snr`` -- the OPTIMAL-SNR
#: prior boundary (``opt_snr_rej_samp_limit``), NOT the F-stat peak
#: floor, which stays on ``peak_min_snr`` and is not touched here.
#:
#: Added 2026-09-29 for Mike's "let's test a gb search 3 rerun with snr
#: limit 3 and see what happens". Until now the profile row hard-coded
#: 5.0 and ``SearchStageProfileStep._apply_profile`` writes it onto every
#: GB operator on stage entry, so ``GB_OPT_SNR_LIMIT_SEARCH`` was overridden
#: and there was no per-stage way in.
#:
#: Stage 2 gets the symmetric knob because it costs one table row and
#: because a stage-3-only knob invites the next experiment to hard-edit
#: the row again -- which is what this replaces.
_SEARCH_STAGE_OPT_SNR_KNOBS = {
    "gb_search_2": "GB_SEARCH_2_OPT_SNR",
    "gb_search_3": "GB_SEARCH_3_OPT_SNR",
}

#: Per-stage override of the profile's ``prior_births`` (1/0): what the
#: shared ``rj_prior_removal`` operator proposes in that stage. Resolved by
#: :func:`search_stage_profiles` beside the opt-SNR knobs.
_SEARCH_STAGE_PRIOR_BIRTHS_KNOBS = {
    "gb_search_1": "GB_SEARCH_1_PRIOR_BIRTHS",
    "gb_search_2": "GB_SEARCH_2_PRIOR_BIRTHS",
    "gb_search_3": "GB_SEARCH_3_PRIOR_BIRTHS",
}

# ---- PER-STAGE RECIPE KNOBS (user ruling 2026-10-07, the 9mo / 1yr recipe) --
# "I want to start with 3 iterations of gb search seed ... Then I want to have
# gb search 1 as is currently but with no other source moves ... Then GB search
# 2 with valves reset ... Gb search 2 should include the other sources every
# iteration. And it should allow the PSD and galfor to vary ... After GB search
# 2 will be full pe. No replica pe and no ratcheting." Refined the same day:
# "during gb search 2 the galfor and psd sampling should be required to
# converge before moving on to the other proposals. There should only be one
# noise/galfor proposal though ... at the end of the cycle."
#
# Every knob below unset = today's composition, byte-identical: the running 6mo
# store's recipe is fixed (GFHDFBackend.add_recipe refuses a dropped or
# reordered stage), so the new recipe reaches the 1yr / 9mo launchers only
# through their derive tables.

#: ``GB_SEARCH_{N}_NOISE_MODE`` values. ``interleaved`` = the table's sampled
#: composition (leading psd+galfor+vgb rider + the four noise slots, or the
#: galfor ratchet gate under GALFOR_RATCHET=1); ``cycle_end`` = ONE psd+galfor
#: max-lnL search to convergence at the END of the cycle.
SEARCH_NOISE_MODES = ("fixed", "interleaved", "cycle_end")

#: The cycle-end convergence's round ceiling per propose (``GB_SEARCH_{N}_
#: NOISE_MAX_ROUNDS``). A safety cap, never the stop: the plateau rule ends it.
#: The ratchet release's ceiling, same ruling ("we do not want it to hit that").
_CYCLE_END_MAX_ROUNDS = default_of("GB_SEARCH_{N}_NOISE_MAX_ROUNDS")


def _stage_knob(name: str, knob: str):
    """``knob``, which begins with ``GB_SEARCH_{N}_``, for a numbered search stage, else None."""
    head, _, num = name.rpartition("_")
    if head != "gb_search" or not num.isdigit():
        return None
    return knob.replace("{N}", num)


def _env_bool(knob: str):
    """1/0-style env bool; None when unset or empty; raises on anything else."""
    raw = read_env(knob, None)
    if raw is None or raw.strip() == "":
        return None
    v = raw.strip().lower()
    if v in ("1", "true", "yes", "on"):
        return True
    if v in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"{knob}={raw!r} must be 1/0.")


def _search_stage_numbers():
    """``GB_SEARCH_STAGES`` -> the numbered stages to compose (None = all).

    An ascending comma list of table numbers; refused rather than reordered or
    deduplicated, because a stage list that silently differs from the one typed
    is the failure this whole file guards against.
    """
    raw = read_env("GB_SEARCH_STAGES", "").strip()
    if not raw:
        return None
    table = [int(n.rpartition("_")[2]) for n, _, _ in V9_SEARCH_STAGE_PROFILES]
    try:
        want = [int(p) for p in raw.split(",")]
    except ValueError:
        raise ValueError(f"GB_SEARCH_STAGES={raw!r} must be a comma list of "
                         f"stage numbers from {table}.") from None
    if (not want or any(w not in table for w in want)
            or want != sorted(set(want))):
        raise ValueError(
            f"GB_SEARCH_STAGES={raw!r} must be an ASCENDING list of distinct "
            f"stage numbers from {table} (e.g. 1,2).")
    return tuple(want)


def search_stage_noise_mode(name: str, table_sampled: bool) -> str:
    """The noise composition of one numbered search stage.

    ``GB_SEARCH_{N}_NOISE_MODE`` wins; unset = the table (``interleaved`` for a
    sampled row or under GB_SEARCH_SAMPLE_NOISE_ALL_STAGES=1, else ``fixed``).
    """
    knob = _stage_knob(name, "GB_SEARCH_{N}_NOISE_MODE")
    raw = (read_env(knob, None) or "").strip().lower() if knob else ""
    if not raw:
        return ("interleaved"
                if (table_sampled or _env_flag("GB_SEARCH_SAMPLE_NOISE_ALL_STAGES"))
                else "fixed")
    if raw not in SEARCH_NOISE_MODES:
        raise ValueError(f"{knob}={raw!r} must be one of {SEARCH_NOISE_MODES}.")
    return raw


def search_stage_source_every(name: str):
    """``GB_SEARCH_{N}_SOURCE_EVERY``: the stage's sobbh/mbh/emri cadence.

    None = unset (the global GB_SEARCH_SOURCE_EVERY); 0 = no source operators in
    the stage; N >= 1 = every Nth iteration of the stage (1 = every one).
    """
    knob = _stage_knob(name, "GB_SEARCH_{N}_SOURCE_EVERY")
    raw = (read_env(knob, None) or "").strip() if knob else ""
    if not raw:
        return None
    try:
        n = int(raw)
    except ValueError:
        raise ValueError(f"{knob}={raw!r} must be an integer >= 0.") from None
    if n < 0:
        raise ValueError(f"{knob}={n} must be >= 0 (0 = no source operators).")
    return n


#: the variable -> the stage profile's ``inmodel_budget`` key
#: (``recipe.INMODEL_BUDGET_KEYS``: the first two reach the pure in-model
#: operators, the third the RJ operators' newborn polish).
_INMODEL_BUDGET_KNOBS = (
    ("GB_SEARCH_{N}_NUM_REPEAT_PROPOSALS", "num_repeat_proposals"),
    ("GB_SEARCH_{N}_INMODEL_GROUP_ITERS", "inmodel_group_iters"),
    ("GB_SEARCH_{N}_INMODEL_CONVERGE_ITERS", "inmodel_converge_iters"),
)


def search_stage_inmodel_budget(name: str):
    """``GB_SEARCH_{N}_NUM_REPEAT_PROPOSALS`` / ``_INMODEL_GROUP_ITERS`` /
    ``_INMODEL_CONVERGE_ITERS``: the stage's in-model budget as the profile
    key ``inmodel_budget`` (``{attribute: int}``, only the knobs that are
    set; None when none is). Applied at the stage entry by
    ``recipe.apply_inmodel_budget``: repeats per pass and the group window
    (passes) on the pure in-model operators, the newborn polish window (repeats)
    on the RJ operators. A stage that sets none runs the operators as built, so
    gb_search_1 is untouched by a gb_search_2 budget (Mike 2026-10-16).
    """
    out = {}
    for knob, attr in _INMODEL_BUDGET_KNOBS:
        knob = _stage_knob(name, knob)
        raw = (read_env(knob, None) or "").strip() if knob else ""
        if not raw:
            continue
        try:
            n = int(raw)
        except ValueError:
            raise ValueError(f"{knob}={raw!r} must be an integer >= 1.") from None
        if n < 1:
            raise ValueError(f"{knob}={n} must be >= 1.")
        out[attr] = n
    return out or None


def search_stage_fstat_refit_every(name: str):
    """``GB_SEARCH_{N}_FSTAT_REFIT_EVERY``: the stage's F-stat refit cadence.

    Mike 2026-10-19: "Make the fstat refit every 2 cycles during gb search 2."
    ``GB_FSTAT_REFIT_EVERY`` is one value for every search stage; this gives
    one stage its own, written on the profile as ``fstat_refit_every`` and
    applied at every entry of the stage by ``recipe.apply_fstat_refit_every``
    (a stage without it runs the launcher's ``GB_FSTAT_REFIT_EVERY``). Same
    units as that knob -- refit-clock ticks, one per stored row; under
    ``GB_SEARCH_LEGS=1`` a search cycle is three rows, so 4 refits every
    second cycle. None when unset.
    """
    knob = _stage_knob(name, "GB_SEARCH_{N}_FSTAT_REFIT_EVERY")
    raw = (read_env(knob, None) or "").strip() if knob else ""
    if not raw:
        return None
    try:
        n = int(raw)
    except ValueError:
        raise ValueError(f"{knob}={raw!r} must be an integer >= 1.") from None
    if n < 1:
        raise ValueError(f"{knob}={n} must be >= 1 (0 would make the search grid "
                         f"fit once and never again).")
    return n


def search_stage_noise_max_rounds(name: str) -> int:
    """``GB_SEARCH_{N}_NOISE_MAX_ROUNDS``: the cycle-end convergence's ceiling."""
    knob = _stage_knob(name, "GB_SEARCH_{N}_NOISE_MAX_ROUNDS")
    raw = (read_env(knob, None) or "").strip() if knob else ""
    if not raw:
        return _CYCLE_END_MAX_ROUNDS
    try:
        n = int(raw)
    except ValueError:
        raise ValueError(f"{knob}={raw!r} must be an integer >= 1.") from None
    if n < 1:
        raise ValueError(f"{knob}={n} must be >= 1.")
    return n


# ---- THE FIXED-DIM SOURCE SEED (user ruling 2026-10-08) ----------------------
# "since we are seeing the MBHs move quite a bit towards a better likelihood, I
# want to add a new stage to the 9mo run ... 'fixed-dim source seed'. In this
# stage, the galfor and psd will be fixed just like in gb search seed and gb
# search 1. However, it will only run MBHBs, SOBHBs, and EMRIs, until the
# maximum likelihood of each walker converges ... Over say 10 iterations, make
# sure the logL has not changed by more than 10." That stage is ``source_search``
# (the joint max-lnL search over the armed source PE operators); these give it ITS
# OWN plateau rule and a position. Read only when the stage composes (the 6mo
# exports STAGE_SKIP_SOURCE_SEARCH=1); each unset = today's composition.

#: ``SOURCE_SEARCH_POSITION`` values. ``first`` = before the noise and GB stages
#: (the historical place, the default); ``after_seed`` = between gb_search_seed
#: and gb_search_1 (the 9mo / 1yr, main-session placement decision 2026-10-08:
#: the source maxima are found against a residual with the warm-started galaxy
#: already subtracted, rather than one still holding the whole galaxy that the
#: pinned noise model does not account for).
SOURCE_SEARCH_POSITIONS = ("first", "after_seed")


def source_search_position() -> str:
    """``SOURCE_SEARCH_POSITION`` (first | after_seed; unset = first)."""
    raw = (read_env("SOURCE_SEARCH_POSITION", None) or "").strip().lower()
    if not raw:
        return default_of("SOURCE_SEARCH_POSITION")
    if raw not in SOURCE_SEARCH_POSITIONS:
        raise ValueError(f"SOURCE_SEARCH_POSITION={raw!r} must be one of "
                         f"{SOURCE_SEARCH_POSITIONS}.")
    return raw


def source_search_rule():
    """``(checks, tol, max_rounds)`` of the source_search stage's plateau rule.

    ``SOURCE_SEARCH_CHECKS`` (flat rounds per walker), ``SOURCE_SEARCH_TOL``
    (nats), ``SOURCE_SEARCH_MAX_ROUNDS`` (rounds over the whole stage, a safety
    ceiling). Each unset = None = the global knob the stage has always used
    (NOISE_SEARCH_CHECKS / MAXLOGL_TOL / MAXLOGL_MAX_ITER), so the globals stay
    the gb_search_2 cycle-end noise slot's.
    """
    def _read(knob, cast, ok, what):
        raw = (read_env(knob, None) or "").strip()
        if not raw:
            return None
        try:
            val = cast(raw)
        except ValueError:
            raise ValueError(f"{knob}={raw!r} must be {what}.") from None
        if not ok(val):
            raise ValueError(f"{knob}={raw!r} must be {what}.")
        return val

    checks = _read("SOURCE_SEARCH_CHECKS", int, lambda v: v >= 1,
                   "an integer >= 1 (consecutive flat rounds per walker)")
    # v == v rejects nan; a finite positive number of nats
    tol = _read("SOURCE_SEARCH_TOL", float,
                lambda v: v == v and 0.0 < v < float("inf"), "a number of nats > 0")
    cap = _read("SOURCE_SEARCH_MAX_ROUNDS", int, lambda v: v >= 1,
                "an integer >= 1 (rounds)")
    return checks, tol, cap


def _seed_profile(profiles):
    """gb_search_seed's profile = gb_search_1's, verbatim (ruling 2026-09-26).

    Looked up by NAME: with GB_SEARCH_STAGES dropping stage 1 the first row is
    another stage's, and seeding under gb_search_2's floors would be a silent
    change of the seed stage. Refused instead.
    """
    for n, p, _ in profiles:
        if n == "gb_search_1":
            return dict(p)
    raise ValueError(
        "gb_search_seed takes gb_search_1's profile, but GB_SEARCH_STAGES="
        f"{read_env('GB_SEARCH_STAGES')!r} drops stage 1. Keep 1 in the "
        "list or export GB_SEARCH_SEED_ITERS=0.")


def search_stage_profiles():
    """:data:`V9_SEARCH_STAGE_PROFILES` with the env overrides applied.

    ⚠ CALL THIS, never the constant. Both v9 stage assemblies (the
    GB_ONLY one and the full composition) build from the table, and a
    knob wired into one of them is the "knob resolves, consuming path
    never runs" shape this file has already produced several defects
    in. One resolver, two call sites, and a test that reads the source
    of both.

    Unset knobs leave the table byte-identical, so the default run is
    unchanged. A value <= 0 raises rather than quietly disabling the
    boundary: ``opt_snr_rej_samp_limit = 0`` is a legal "off" elsewhere
    in the tree, so a fat-fingered 0 here would read as a deliberate
    choice and silently admit every birth.

    Also resolved here, for the same two-call-site reason (2026-10-07):
    ``GB_SEARCH_STAGES`` (which rows compose; the third element stays the
    TABLE's sampled flag, which keys the stage-3 warm cadence) and
    ``GB_SEARCH_{N}_RESET_VALVES`` (the ``reset_valves`` profile key).
    """
    keep = _search_stage_numbers()
    if keep is not None:
        _dropped = [n for n, _, _ in V9_SEARCH_STAGE_PROFILES
                    if int(n.rpartition("_")[2]) not in keep]
        _inert = sorted(k for k in os.environ
                        for n in _dropped if k.startswith(_stage_knob(n, "GB_SEARCH_{N}_")))
        print(f"[V9-STAGE] GB_SEARCH_STAGES={','.join(map(str, keep))}: "
              f"{_dropped} NOT composed" + (f"; their knobs {_inert} are inert"
                                            if _inert else ""), flush=True)
    out = []
    for name, prof, sampled in V9_SEARCH_STAGE_PROFILES:
        if keep is not None and int(name.rpartition("_")[2]) not in keep:
            continue
        knob = _SEARCH_STAGE_OPT_SNR_KNOBS.get(name)
        raw = read_env(knob, None) if knob else None
        if raw is not None and raw.strip() != "":
            try:
                val = float(raw)
            except ValueError:
                raise ValueError(
                    f"{knob}={raw!r} is not a number.") from None
            if val <= 0.0:
                raise ValueError(
                    f"{knob}={val} must be > 0. Zero would read as a "
                    f"deliberate 'no optimal-SNR boundary' and admit "
                    f"every birth; unset the knob to keep the default "
                    f"{prof['opt_snr']}.")
            was = prof["opt_snr"]
            prof = dict(prof, opt_snr=val)
            print(f"[V9-STAGE {name}] profile {prof} -- opt_snr={val} "
                  f"from {knob} (default {was}; the F-stat peak floor "
                  f"peak_min_snr={prof['peak_min_snr']} is NOT affected)",
                  flush=True)
        pknob = _SEARCH_STAGE_PRIOR_BIRTHS_KNOBS.get(name)
        praw = read_env(pknob, None) if pknob else None
        if praw is not None and praw.strip() != "":
            _v = praw.strip().lower()
            if _v in ("1", "true", "yes", "on"):
                pb = True
            elif _v in ("0", "false", "no", "off"):
                pb = False
            else:
                raise ValueError(f"{pknob}={praw!r} must be 1/0 (prior births on/off).")
            if pb != prof.get("prior_births"):
                print(f"[V9-STAGE {name}] profile prior_births={pb} from {pknob} "
                      f"(table default {prof.get('prior_births')})", flush=True)
            prof = dict(prof, prior_births=pb)
        # reset_valves (2026-10-07): written only when ON, so every other
        # profile dict stays byte-identical; applied by SearchStageProfileStep
        # at a FRESH stage entry (never on a resume inside the stage).
        vknob = _stage_knob(name, "GB_SEARCH_{N}_RESET_VALVES")
        if _env_bool(vknob):
            print(f"[V9-STAGE {name}] profile reset_valves=True from {vknob}: "
                  f"at the stage's fresh entry the per-(walker, band) cold-lnL max "
                  f"is re-learned and the per-band barren valve revived", flush=True)
            prof = dict(prof, reset_valves=True)
        # inmodel_budget (2026-10-16): written only when a knob is set, so
        # the other profile dicts stay byte-identical; applied at EVERY entry
        # of the stage (a resume included) by SearchStageProfileStep.
        budget = search_stage_inmodel_budget(name)
        if budget:
            _num = name.rpartition("_")[2]
            print(f"[V9-STAGE {name}] profile inmodel_budget={budget} from "
                  f"GB_SEARCH_{_num}_NUM_REPEAT_PROPOSALS / _INMODEL_GROUP_ITERS / "
                  f"_INMODEL_CONVERGE_ITERS (the in-model moves' repeats per pass "
                  f"and group window in passes, the RJ moves' newborn polish window "
                  f"in repeats; the other stages run the moves as built)", flush=True)
            prof = dict(prof, inmodel_budget=budget)
        # fstat_refit_every (2026-10-19): written only when the knob is set,
        # so the other profile dicts stay byte-identical; applied at EVERY
        # entry of the stage by SearchStageProfileStep.
        refit = search_stage_fstat_refit_every(name)
        if refit:
            _num = name.rpartition("_")[2]
            print(f"[V9-STAGE {name}] profile fstat_refit_every={refit} from "
                  f"GB_SEARCH_{_num}_FSTAT_REFIT_EVERY (refit-clock ticks, one per "
                  f"stored row; the other search stages keep GB_FSTAT_REFIT_EVERY)",
                  flush=True)
            prof = dict(prof, fstat_refit_every=refit)
        out.append((name, prof, sampled))
    return tuple(out)


def _seed_iters() -> int:
    """Length of ``gb_search_seed`` in FULL SAMPLER ITERATIONS (default 5).

    ``GB_SEARCH_SEED_ITERS=0`` drops the stage entirely, which is the
    pre-2026-09-26 recipe exactly.
    """
    n = int(read_env("GB_SEARCH_SEED_ITERS"))
    if n < 0:
        raise ValueError(f"GB_SEARCH_SEED_ITERS={n} must be >= 0.")
    return n


def _v9_search_enabled() -> bool:
    """Is the v9 three-stage GB search on? ``STAGE_V9_SEARCH=0`` restores the
    single legacy ``gb_search`` stage, bit-identically."""
    return read_env("STAGE_V9_SEARCH").strip() not in ("0", "false", "False", "off")

"""The stages of the staged run, and the fit that has them.

:func:`build_fit` is the way in: it chooses the branches and the data, and then the stages. There
are two compositions. :func:`gb_only_stages` is for ``GB_ONLY=1``, and :func:`all_stages` for
everything else. In the second, the stages come in this order, each from a function of its own:

1. :func:`source_search_stage`: the massive black holes, EMRIs and stellar-mass black holes settle
   (in the launched runs that start from an earlier one, this comes after the seed).
2. :func:`noise_stages`: a first estimate of the noise, if no earlier run gives one.
3. :func:`seed_stage`: the galactic binaries of an earlier run come in.
4. :func:`search_stage`, two or three times: the search for galactic binaries.
5. :func:`replica_pe_stage` and :func:`full_pe_stage`: the estimation of all parameters.

What the stages share is in :class:`Shared`. A move that remembers how far it has converged is made
anew for every stage.
"""
from __future__ import annotations

import os

from lisatools.globalfit.recipe import Move, Recipe, Stage

from .moves import FixedIterationStop, GatedNoiseSearch, JointMaxLogLSearch
from .settings import (
    SEARCH_NOISE_MODES,
    _CYCLE_END_MAX_ROUNDS,
    _PE_PEAK_MIN_SNR,
    _SOURCE_BRANCH_ENVS,
    _drop_slot,
    _env_flag,
    _inmodel_after_removal,
    _pe_combine_kwargs,
    _pe_inmodel_repeats,
    _pe_rj_flip_fraction,
    _replica_pe_knobs,
    _seed_iters,
    _seed_profile,
    _source_ids_from_env,
    _stage_knob,
    _v9_search_enabled,
    search_stage_noise_max_rounds,
    search_stage_noise_mode,
    search_stage_profiles,
    search_stage_source_every,
    seed_environment,
    source_search_position,
    source_search_rule,
)


def build_fit():
    """The fit of this run with its recipe, as the environment asks for it. Reads no data."""
    seed_environment()
    from lisatools.globalfit.stock import erebor

    nwalkers = int(os.environ.get("NWALKERS", "16"))
    gb_only = _env_flag("GB_ONLY")
    armed_sources = _source_ids_from_env()
    if gb_only and armed_sources:
        raise ValueError(
            f"GB_ONLY=1 is the gb-only composition; source id envs "
            f"{sorted(armed_sources)} cannot be armed with it."
        )
    # GB_ONLY: the gb_no_fg stock variant IS the GB-only design (no psd /
    # galfor / vgb branch anywhere in it; fixed injection PSD via its
    # adjust_general -> fixed_psd_kwargs -> setup_acs no-psd-branch path).
    # all_sources minus psd would NOT be equivalent: it never fills
    # fixed_psd_params, so the engine would silently fall back to the
    # hardcoded stock levels (engine.py fixed_psd_kwargs default).
    fit = erebor.gb_no_fg(nwalkers=nwalkers) if gb_only \
        else erebor.all_sources(nwalkers=nwalkers)

    _free_the_grid(fit)
    remove_branches = _branches_to_remove(fit, gb_only)
    _choose_the_data(fit, remove_branches, armed_sources)
    _choose_the_branches(fit, remove_branches, armed_sources)
    _fix_the_noise(fit)
    fit.recipe = Recipe(gb_only_stages(fit) if gb_only else all_stages(Shared(fit, armed_sources)))
    return fit


# ---- the branches and the data ------------------------------------------------


def _free_the_grid(fit):
    """Let ``TOBS_TARGET`` decide the time and frequency grid."""
    # TOBS_TARGET honored (2026-08-13): all_sources pins a FIXED WDM grid
    # (legacy nf/nt override, mojito-adjusted to 1440x2160 = 90 d) which by
    # the settings contract BEATS general.tobs_target -- so an explicit
    # TOBS_TARGET was silently ignored (the 23-mo shakedown ran 90 d). When
    # the env asks for a Tobs, clear the fixed grid so the build derives
    # (Nf, Nt) from tobs_target + the wavelet-duration bounds -- the same
    # machinery that yields 1440x2160 at the 90-d default. Unset env ->
    # behavior unchanged.
    if os.environ.get("TOBS_TARGET", "").strip():
        fit.general.nf = None
        fit.general.nt = None
        print(
            f"[combined] TOBS_TARGET={fit.general.tobs_target:.6g} s: "
            "cleared any fixed-grid (nf, nt) override (all_sources pins "
            "one; gb_no_fg's is already None -- no-op there).",
            flush=True,
        )


def _branches_to_remove(fit, gb_only):
    """The names in ``REMOVE_BRANCHES``, after a check that the rest can be sampled without them."""
    # REMOVE_BRANCHES (user ask 2026-09-11: "run for everything except the
    # GBs and galfor. We will not inject them."): comma list of whole
    # branches to drop -- from the fit, from every stage's move list, and
    # from the DEFAULT injection streams below. Only the branches the stage
    # lists know how to drop are accepted. With "gb" removed there is no
    # F-stat machinery and no RJ: the gb stages collapse to ONE full_pe over
    # what remains.
    #
    # "psd" became removable 2026-09-14 evening (the TRUTH-INJECTION NULL
    # TEST ruling: "remove the psd fitting, use best fit values for psd and
    # galfor from the 3mo run"). Removing it drops the joint noise criteria
    # (JointMaxLogLSearch branch="psd") and both noise stages, and hands the
    # likelihood to run.py setup_acs's FIXED-sensitivity path
    # (``sensitivity_backend(..., **general.fixed_psd_kwargs)``) -- see the
    # PSD_FIXED_PARAMS / GALFOR_FIXED_PARAMS block below, which is the only
    # way the 3mo best fit reaches that path. Guarded hard: gb and galfor
    # machinery both assume a SAMPLED psd (the GB band engine reads the
    # per-walker linear_psd_arr the psd branch drives; galfor's foreground is
    # a component OF the psd branch's sensitivity), so psd can only go once
    # those are already gone.
    _removable = ("gb", "galfor", "vgb", "psd")
    remove_branches = tuple(
        b.strip().lower()
        for b in os.environ.get("REMOVE_BRANCHES", "").split(",")
        if b.strip()
    )
    for _b in remove_branches:
        if _b not in _removable:
            raise ValueError(
                f"REMOVE_BRANCHES entry {_b!r} is not removable here "
                f"(supported: {', '.join(_removable)})."
            )
    if gb_only and remove_branches:
        raise ValueError(
            "GB_ONLY=1 is already the gb-only composition; "
            "REMOVE_BRANCHES makes no sense with it."
        )
    if "psd" in remove_branches:
        # Both of these are silent-wrongness traps rather than crashes, so
        # refuse at COMPOSITION time (seconds) instead of discovering it
        # from a null that never reaches zero after hours of allocation.
        for _need in ("galfor", "gb"):
            if _need not in remove_branches:
                raise ValueError(
                    f"REMOVE_BRANCHES removes 'psd' but keeps {_need!r}: "
                    f"the {_need} machinery samples against the psd "
                    "branch's sensitivity (galfor's foreground is a "
                    "component of it; the GB band engine reads the "
                    "per-walker linear_psd_arr it drives). Remove "
                    f"{_need!r} too, or keep psd."
                )
        # "NO INJECTED NOISE" (ruling 2026-09-14): with no psd branch there
        # is nothing to fit a noise realization with, so an injected one
        # sits unmodelled in the residual and the truth null cannot reach
        # zero. all_sources defaults add_instrument_noise=True (auto), so
        # this is the easy way to get a quietly-wrong null.
        if fit.general.add_instrument_noise:
            raise ValueError(
                "REMOVE_BRANCHES removes 'psd' but "
                f"add_instrument_noise={fit.general.add_instrument_noise!r}: "
                "an injected noise realization would sit unmodelled in the "
                "residual (no psd branch fits it), so a truth-injection "
                "null could not reach zero. Export ADD_INSTRUMENT_NOISE=0."
            )
        # The noise-stage flags have no stage to act on any more (same
        # reasoning as the GB_ONLY block below).
        for _flag in ("STAGE_NOISE_ONLY", "STAGE_NOISE_VGB_PE",
                      "STAGE_SKIP_NOISE"):
            if _env_flag(_flag):
                raise ValueError(
                    f"REMOVE_BRANCHES removes 'psd', so there are no noise "
                    f"stages; {_flag}=1 makes no sense here."
                )
        # UNEQUAL_ARM swaps the PSD BRANCH's instrument component
        # (all_sources._wire_unequal_arm raises "unequal_arm=1 requires the
        # psd branch"), so the fixed-sensitivity path runs the plain
        # analytic equal-arm model. Caught here rather than at build.
        if fit.general.unequal_arm:
            raise ValueError(
                "REMOVE_BRANCHES removes 'psd' but UNEQUAL_ARM=1: the "
                "unequal-arm model is installed ON the psd branch's "
                "instrument component, which no longer exists. Export "
                "UNEQUAL_ARM=0 (at the null point the residual cancels, so "
                "the PSD weighting only scales small deviations)."
            )
    return remove_branches


def _choose_the_data(fit, remove_branches, armed_sources):
    """Which kinds of signals and noise the data hold: ``SOURCE_TYPES``, or what the fit samples."""
    # Every sampled branch needs a stream: NOISE for psd/galfor, GB, VGB --
    # plus the armed source classes' streams (their data must contain the
    # signals the branches fit). Explicit SOURCE_TYPES always wins.
    # GB_ONLY keeps the same default DELIBERATELY: the data is the SAME full
    # injection (noise + GB galaxy + VGBs) as the production runs -- only the
    # SAMPLED branch set shrinks to gb. Unmodeled content stays in the
    # residual; that is the accepted trade for not waiting on a noise fit.
    # REMOVE_BRANCHES is the opposite contract ("we will not inject them"):
    # a removed gb/vgb also leaves the DEFAULT stream list. A removed PSD
    # takes the NOISE stream with it -- nothing models a noise realization
    # any more, so injecting one would leave it in the residual and the
    # truth-injection null could never reach zero ("NO INJECTED NOISE").
    _default_src = ",".join(
        (["NOISE"] if "psd" not in remove_branches else [])
        + (["GB"] if "gb" not in remove_branches else [])
        + (["VGB"] if "vgb" not in remove_branches else [])
    ) + "".join(
        f",{cls}" for br, _env, cls in _SOURCE_BRANCH_ENVS
        if br in armed_sources
    )
    src = os.environ.get("SOURCE_TYPES", _default_src)
    fit.general.source_types = tuple(
        s.strip().upper() for s in src.split(",") if s.strip()
    )


def _choose_the_branches(fit, remove_branches, armed_sources):
    """Drop the branches that this run does not sample, and name the sources of the others."""
    # gb_no_fg carries ONLY the gb branch; remove_branch raises on absent
    # names, so guard. Unarmed source branches drop (the pre-S6 4-branch
    # behavior); armed ones STAY and get their mojito catalogue id lists
    # (mojito_source_ids gates inclusion; GB/VGB entries preserved).
    for branch in ("mbh", "emri", "sobbh"):
        if branch in fit.branches and branch not in armed_sources:
            fit.remove_branch(branch)
    if armed_sources:
        _ids = dict(fit.general.mojito_source_ids)
        for branch, _env, cls in _SOURCE_BRANCH_ENVS:
            if branch in armed_sources:
                _ids[cls] = list(armed_sources[branch])
        fit.general.mojito_source_ids = _ids
        print(
            f"[combined] source branches armed: "
            + ", ".join(f"{br}={armed_sources[br]}"
                        for br, _e, _c in _SOURCE_BRANCH_ENVS
                        if br in armed_sources),
            flush=True,
        )

    for _b in remove_branches:
        if _b in fit.branches:
            fit.remove_branch(_b)
    if remove_branches:
        print(f"[combined] branches REMOVED (not sampled, not in the "
              f"default injection): {list(remove_branches)}", flush=True)


def _fix_the_noise(fit):
    """Noise levels that stay fixed: ``PSD_FIXED_PARAMS`` and ``GALFOR_FIXED_PARAMS``."""
    # FIXED SENSITIVITY (psd removed): PSD_FIXED_PARAMS / GALFOR_FIXED_PARAMS
    # -> general.fixed_psd_kwargs, the ONE thing run.py setup_acs's
    # no-psd-branch path reads (``sensitivity_backend(f"walker_{w}",
    # **general_info.fixed_psd_kwargs)``, run.py:1515-1517).
    #
    # BASIS -- READ THIS BEFORE SETTING THEM. The fixed path applies NO
    # transform: whatever is in the dict goes straight to the backend as
    # ``psd_params`` / ``galfor_params``, so both must already be in the
    # PHYSICAL basis the backend documents -- psd = [Soms_d, Sa_a] as LINEAR
    # (square-root) values, galfor = the 5-vector (amp, fk, alpha, f_1, f_2)
    # linear. (The SAMPLED path is the one that has to call
    # ``both_transforms`` first, run.py:1472-1486; every stock psd/galfor
    # transform is None at the default PSD_LOG_SAMPLING=0 /
    # GALFOR_LOG_SAMPLING=0, which is why the 3mo store's raw chain
    # coordinates ARE physical and can be used verbatim.)
    #
    # The submit script fills these from the 3mo store's best-logL cold
    # walker via ``lisatools.globalfit.warmstart.opt_snr.best_logl_noise``,
    # which returns exactly those raw chain rows (no transform) -- so the
    # two ends agree by construction. If a future run is launched with
    # PSD_LOG_SAMPLING=1 / GALFOR_LOG_SAMPLING=1, that extraction returns
    # LOG values and this wiring would silently under-weight the noise.
    _psd_fixed = os.environ.get("PSD_FIXED_PARAMS", "").strip()
    _gal_fixed = os.environ.get("GALFOR_FIXED_PARAMS", "").strip()
    if _psd_fixed or _gal_fixed:
        import numpy as np

        def _floats(raw, name):
            try:
                return np.array([float(x) for x in raw.split(",")
                                 if x.strip()])
            except ValueError as exc:
                raise ValueError(
                    f"{name} must be a comma list of floats, got {raw!r}."
                ) from exc

        _kw = dict(fit.general.fixed_psd_kwargs or {})
        if _psd_fixed:
            _kw["psd_params"] = _floats(_psd_fixed, "PSD_FIXED_PARAMS")
        if _gal_fixed:
            _kw["galfor_params"] = _floats(_gal_fixed, "GALFOR_FIXED_PARAMS")
        _kw.setdefault("galfor_params", None)
        fit.general.fixed_psd_kwargs = _kw
        print(f"[combined] FIXED sensitivity (physical basis): "
              f"psd_params={_kw.get('psd_params')} "
              f"galfor_params={_kw.get('galfor_params')}", flush=True)
        # Which of the two actually reaches the likelihood depends on which
        # BRANCHES are sampled, and the two answers differ -- say both out
        # loud rather than leaving a pin to look live when it is not.
        if "psd" in fit.branches and _psd_fixed:
            print("[combined] WARNING: PSD_FIXED_PARAMS set while the psd "
                  "branch is SAMPLED -- setup_acs takes the sampled "
                  "coordinates and IGNORES psd_params.", flush=True)
        if _gal_fixed:
            if "galfor" in fit.branches:
                print("[combined] WARNING: GALFOR_FIXED_PARAMS set while the "
                      "galfor branch is SAMPLED -- setup_acs takes the "
                      "sampled coordinates and IGNORES galfor_params. Add "
                      "galfor to REMOVE_BRANCHES to pin it.", flush=True)
            else:
                print("[combined] galfor branch REMOVED and galfor_params "
                      "PINNED -- the foreground is held at the value above "
                      "while psd stays sampled (run.py setup_acs). This is "
                      "the loop-breaker configuration: galfor can no longer "
                      "absorb unresolved GB and raise the search's own noise "
                      "floor in the band those sources live in.", flush=True)


# ---- moves that several stages have --------------------------------------------


def pe_fstat_moves() -> list:
    """The PE stages' F-stat birth moves, in cycle order (user ruling 2026-10-12).

    "I would like to do two fstat moves that will split their share of the
    total moves": ``rj_fstat_pe`` (the GB-FREE residual, the whole galaxy, fit
    once) and ``rj_fstat_pe_residual`` (the LIVE residual, refit every
    ``GB_FSTAT_REFIT_EVERY_PE`` iterations). ``GB_PE_RJ_FSTAT_RESIDUAL_SPLIT``
    is the residual move's share of ``GB_PE_RJ_FSTAT_FRACTION``; a move with
    NO share (split exactly 0 or 1) is left out of the stage, so the PE stage
    degrades to the one F-stat move it draws (and, with the draw off, the
    weighted cycle cannot run a move the split gave nothing). The same
    resolver feeds the draw (``GFCombineMove._pe_rj_draw_one_config``).
    Used by EVERY PE composition in this file (full_pe and replica_pe, both
    assemblies), so "full_pe" means one thing.
    """
    from lisatools.globalfit.moves.globalfitmove import pe_rj_fstat_residual_split
    from lisatools.globalfit.recipe import PE_FSTAT_RESIDUAL_MOVE, Move

    split = pe_rj_fstat_residual_split()
    out = []
    if split < 1.0:
        out.append(Move("rj_fstat_pe", branch="gb"))
    if split > 0.0:
        out.append(Move(PE_FSTAT_RESIDUAL_MOVE, branch="gb"))
    return out


def warm():
    """The births from the posterior of an earlier run, in the search."""
    # rj_warm_search (workstream B; user ruling 2026-08-24: "BEFORE the
    # fstat proposal"): warm-start births from the previous run's
    # clustered posterior components (GB_WARM_START_COMPONENTS npz;
    # build_gb_moves constructs the stock move only when the knob is
    # set, so the descriptor must be knob-conditional too). Fresh Move
    # descriptor per call (never share one instance across stages).
    return ([Move("rj_warm_search", branch="gb")]
            if os.environ.get("GB_WARM_START_COMPONENTS", "").strip()
            else [])


def warm_pe():
    """The births from the posterior of an earlier run, in the estimation."""
    # rj_warm_pe (user ruling 2026-09-07: the PE twin, mirroring the
    # fstat search <-> pe differences): warm-start births in the PE
    # cycle, IMMEDIATELY BEFORE rj_fstat_pe -- the same relative
    # position the search twin takes vs rj_fstat_search. Same knob
    # arms both twins; fresh Move descriptor per call.
    return ([Move("rj_warm_pe", branch="gb")]
            if os.environ.get("GB_WARM_START_COMPONENTS", "").strip()
            else [])


def replace():
    """The move that replaces a binary by another one, if it is on."""
    # rj_replace (2026-08-24 exact-MH reinstatement, user directive
    # "after the rj move"): the F-stat REPLACEMENT move IMMEDIATELY
    # AFTER rj_fstat_search in the gb_search cycle. Knob-conditional
    # like warm()/ridge() -- build_gb_moves only constructs the stock
    # move when gb.search_rj_replace is on (same env, same default 0),
    # and a listed-but-unbuilt move fails recipe materialization.
    # Listing it here (rather than relying on the setup_gb_moves
    # auto-insertion, which would add it anyway) keeps the composed
    # stage printout truthful. Fresh Move descriptor per call.
    return ([Move("rj_replace", branch="gb")]
            if os.environ.get("GB_SEARCH_RJ_REPLACE", "0").strip()
            in ("1", "true", "True", "yes", "on")
            else [])


def in_model(slot):
    """One pure in-model slot, when the move exists to resolve.

    ``build_gb_moves`` registers the three slots only under
    GB_MODE=search + GB_SEARCH_IN_MODEL=1, and a listed-but-unbuilt move
    fails recipe materialization -- so the descriptor has to be
    knob-conditional exactly like warm()/replace(). Fresh Move descriptor
    per call (never share one instance across stages).
    """
    if _drop_slot(slot):
        return []
    if slot == "in_model_removal" and not _inmodel_after_removal():
        return []
    # in_model_replace retires with rj_replace (user ruling
    # 2026-09-26: "in_model_replace we do not need this anymore").
    # It was the polish slot for rj_replace's survivors; with that move
    # off (GB_SEARCH_RJ_REPLACE=0, six consecutive zero-yield proposes)
    # it is simply a THIRD pure in-model pass over the same rows
    # in_model and in_model_fstat already polished -- 1156 s = 14% of
    # job 634's gb_search_1 iteration 1, reaching IMGROUP pass 14.
    # GB_SEARCH_IN_MODEL_REPLACE=1 restores it; reinstate it alongside
    # rj_replace in gb_search_3, not on its own.
    if slot == "in_model_replace" and os.environ.get(
            "GB_SEARCH_IN_MODEL_REPLACE", "0").strip() not in (
                "1", "true", "True", "yes", "on"):
        return []
    return ([Move(slot, branch="gb")]
            if _env_flag("GB_SEARCH_IN_MODEL", "1") else [])


class Shared:
    """What the stages of one fit have in common: its branches, and moves that several of them use.

    The methods return new move objects at each call. The lists ``noise_pe`` and ``vgb`` hold the
    same objects for every stage that has them.

    Args:
        fit: The fit, with its branches.
        armed_sources: ``{branch: [ids]}`` of the massive black holes, EMRIs and stellar-mass black
            holes that are sampled.
    """

    def __init__(self, fit, armed_sources):
        self.fit, self.armed_sources = fit, armed_sources
        # GB move names (2026-08-12 rename, user ruling):
        #   rj_fstat_search  = F-stat grid births, search config (cap updater)
        #   rj_prior_removal = removal-only prior pruning (search cycle)
        #   rj_fstat_pe      = F-stat grid births, strict-PE config
        #   rj_prior_pe      = pure prior births, strict-PE config
        # NOTE ON NAMING (2026-09-08). The noise/VGB STAGES are called "*_search"
        # but their sub-moves are the "*_pe" ones, and that is deliberate, not a
        # leftover: psd (2 params), galfor (5) and vgb (55 KNOWN sources) are all
        # FIXED-DIMENSIONAL with nothing to search FOR. In this codebase a
        # "_search" proposal means maximize-and-skip-detailed-balance, which is
        # the right tool for finding unknown GBs and the wrong one for a
        # 2-parameter noise level. "search" in the STAGE name refers to the
        # stage's role in the ladder -- a convergence-gated burn-in -- and that
        # is what JointMaxLogLSearch supplies: a joint max-logL criterion
        # spanning all its sub-moves, so the stage advances when they have
        # JOINTLY plateaued. Hence `[GF_TIMING] stage=..._search move=psd_pe`,
        # which reads oddly but is correct.
        #
        # (A `noise_search = [Move("psd_search"), Move("galfor_search")]` list
        # used to sit here and was referenced by no stage -- removed 2026-09-08.
        # `setup_recipe` still BUILDS psd_search/galfor_search stock moves for
        # every present noise branch; this driver simply never requests them.)
        # Branch-aware lists (REMOVE_BRANCHES): a removed galfor/vgb drops out
        # of every move list and joint criterion below with no other change.
        self.has_galfor = _has_galfor = "galfor" in fit.branches
        self.has_vgb = _has_vgb = "vgb" in fit.branches
        # psd too (2026-09-14): with it removed there is no noise move at all and
        # no noise STAGE -- the sensitivity is fixed, so there is nothing to
        # converge. Same branch-aware pattern as galfor/vgb.
        self.has_psd = _has_psd = "psd" in fit.branches
        self.noise_pe = (
            ([Move("psd_pe", branch="psd")] if _has_psd else [])
            + ([Move("galfor_pe", branch="galfor")] if _has_galfor else []))
        # VGBs are KNOWN sources: fixed-dimensional, no RJ, nothing to search
        # for. They sample from the first stage onward so their power is being
        # fitted while the noise converges, rather than sitting in the residual
        # and biasing the PSD.
        self.vgb = [Move("vgb_pe", branch="vgb")] if _has_vgb else []
        # VGB ridge-Gibbs, the GB twin (user ruling 2026-09-16, "VGBs get the
        # ridge-gibbs fiber move too"). ``build_vgb_moves`` registers
        # ``vgb_ridge_gibbs`` ONLY when the vgb basis carries dist/Mc/
        # fdot_astro_ratio -- i.e. under the 6-column VGB_CHIRP_MASS_BASIS=1
        # chirp basis -- so the stage must request it only there, or Move.setup
        # raises on the missing stock name. Same GB_RIDGE_GIBBS kill switch as
        # the GB one, and the same stage placement gb_ridge_gibbs has: BOTH
        # gb_search and the PE stages. It rides gb_search as its own Move (not
        # inside the noise_vgb joint-search CRITERION) because it is exactly
        # likelihood-invariant -- zero likelihood calls, prior x fiber-measure
        # MH only -- so it cannot perturb a max-logL plateau test, while
        # WITHOUT it the VGB chirp masses would sit frozen along the fiber for
        # the whole search stage, which is the disease the move exists to cure.
        self.vgb_ridge_on = (
            _has_vgb
            and _env_flag("VGB_CHIRP_MASS_BASIS", "1")
            and _env_flag("GB_RIDGE_GIBBS", "1")
        )
        self.noise_names = _noise_names = (["psd_pe"] if _has_psd else []) + (
            ["galfor_pe"] if _has_galfor else [])

        # ---- STAGE_NOISE_PSD_ONLY (user spec 2026-09-26, the 3mo v9 run) -------
        # The STANDALONE noise stage samples psd ALONE; the foreground stays FROZEN
        # at GALFOR_START_PARAMS -- a deliberately conservative reference, for a run
        # whose first stage fits the psd against a residual that still contains the
        # whole GB galaxy. Letting galfor move there is the 6mo disease: with GB
        # empty the foreground absorbs the unresolved galaxy (measured at 8.5x the
        # true confusion) and the inflated floor then hides the sources the search
        # exists to find.
        #
        # ⚠ SCOPE IS THE STANDALONE STAGE ONLY. gb_search_3's four interleaved
        # noise_joint_search_1..4 slots and the noise_vgb_joint_search rider keep
        # BOTH moves: stage 3 is the stage that RELEASES the foreground, and taking
        # galfor out of it would leave the run with no foreground fit at all. That
        # is why this filters a separate name list rather than _noise_names itself.
        _noise_psd_only = _env_flag("STAGE_NOISE_PSD_ONLY")
        if _noise_psd_only and _has_galfor and not os.environ.get(
                "GALFOR_START_PARAMS", "").strip():
            # A frozen branch sits at its START coordinates, and with no pin those
            # are a PRIOR DRAW. The run would then hunt GBs against a random
            # foreground for the whole of noise_search, gb_search_1 and
            # gb_search_2 -- the same failure the half-pin guard below prevents,
            # one layer down, and just as silent.
            raise ValueError(
                "STAGE_NOISE_PSD_ONLY=1 freezes the galfor branch through the "
                "noise stage and both fixed-noise GB search stages, but "
                "GALFOR_START_PARAMS is unset -- the foreground would be frozen "
                "at a PRIOR DRAW for three whole stages. Set GALFOR_START_PARAMS "
                "(PHYSICAL/linear: amp, fk, alpha, f_1, f_2), or drop "
                "STAGE_NOISE_PSD_ONLY and let the noise stage fit the foreground."
            )
        self.standalone_noise_names = _standalone_noise_names = (
            [n for n in _noise_names if n != "galfor_pe"] if _noise_psd_only
            else list(_noise_names))
        if _noise_psd_only:
            print("[combined] STAGE_NOISE_PSD_ONLY=1: the standalone noise "
                  f"stage samples {_standalone_noise_names} only; galfor stays "
                  "FROZEN at GALFOR_START_PARAMS until gb_search_3 releases it.",
                  flush=True)

        # The SAME joint move riding inside gb_search, with its OWN plateau rule.
        # It never plateaus for good there -- the GB residual moves every
        # iteration -- so under NOISE_SEARCH_CHECKS=5 it took ~6 rounds of 16 s
        # per GB iteration (93 s, 15% of the iteration, 3mo job 473). The
        # [MAXLOGL] trace shows the re-tracking happens in ROUND 1 (the
        # IMPROVED jumps of hundreds of lnL land there); rounds 2+ add ~5 lnL
        # per round, the tol-level wobble of a stretch ensemble near the mode.
        # GB_SEARCH_NOISE_CHECKS (default 1): keep taking rounds while a round
        # still improves by more than tol, stop at the first flat one -- so
        # after a big residual change the noise gets as many rounds as it
        # needs, and otherwise ~2. GB_SEARCH_NOISE_ITERS_PER_STEP (default 0 =
        # the global MAXLOGL_ITERS_PER_STEP ceiling) is only a hard cap. The
        # standalone noise stages above are untouched.
        self.gb_noise_checks = int(os.environ.get("GB_SEARCH_NOISE_CHECKS", "1"))
        self.gb_noise_cap = int(os.environ.get("GB_SEARCH_NOISE_ITERS_PER_STEP", "0"))

        # ---- GB_SEARCH_SAMPLE_NOISE_ALL_STAGES (user ruling 2026-09-26) -------
        # Every v9 GB search stage samples the noise, not just gb_search_3: the
        # leading joint rider plus a noise convergence after EVERY in-model
        # convergence proposal ("this way the psd and foreground will adjust as
        # it moves").
        #
        # WHY, from the first 3-month run: with the noise FIXED for two whole
        # stages, the four walkers were frozen at psd values that had drifted
        # far apart -- each walker searching against its own noise floor, with
        # no mechanism to reconcile. The standalone stage cannot fix that on its
        # own either: it maximizes against a residual that still holds the ENTIRE
        # GB galaxy, so whatever it converges to is galaxy-contaminated, and
        # freezing it is what makes the contamination permanent. Sampling it
        # throughout lets the noise track back down as the GB model fills in.
        #
        # ⚠ COST, and it is not small. Each JointMaxLogLSearch riding inside
        # gb_search measured ~93 s per GB iteration at 3mo (job 473, ~15% of the
        # iteration) at NOISE_SEARCH_CHECKS=5; GB_SEARCH_NOISE_CHECKS=1 is what
        # keeps it near ~2 rounds. This puts FIVE of them (rider + four slots)
        # into stages 1 and 2 as well, so budget accordingly and watch
        # [GF_TIMING] for the noise moves' share.
        #
        # ⚠ DEFAULT OFF. The 6mo v9 run shares this driver and its stage table is
        # unchanged: noise FIXED in gb_search_1/2, sampled in gb_search_3.
        self.noise_all_stages = _noise_all_stages = _env_flag(
            "GB_SEARCH_SAMPLE_NOISE_ALL_STAGES")
        if _noise_all_stages and not (_has_psd or _has_galfor):
            raise ValueError(
                "GB_SEARCH_SAMPLE_NOISE_ALL_STAGES=1 but neither a psd nor a "
                "galfor branch is present (REMOVE_BRANCHES?), so there is no "
                "noise for the search stages to sample."
            )

        # gb_search source cadence (user ruling 2026-09-15: "run them in
        # gb_search as before, but make them run every 10 iterations"): the
        # mbh/emri dense rows cost minutes per pass at near-zero GPU, so in
        # gb_search they propose on every Nth stage iteration (stage-local —
        # full_pe runs them every iteration). Between cadence hits they stay
        # SUBTRACTED at their current coords exactly as before.
        #
        # SOBBH JOINED THE CADENCE (user ruling 2026-09-18), superseding the
        # 09-15 "sobbh's cheap chunked-het rows ride every iteration". They are
        # not cheap: the 4-GPU run measured sobbh_pe at 250 s per propose over
        # 47 calls (min 246, max 337) against mbh 147 s and emri 164 s on ~1 in
        # 4 iterations, i.e. sobbh alone was 43% of a 9.2-min iteration and the
        # single largest cost in gb_search. Its chunked-het scorer bills a FLAT
        # 1.73 s per CALL whatever the batch shape (see
        # sobbhspecialmove._LL_SPAN_KEYS' header), so the only lever on it is
        # how many calls run: num_repeats (20 -> 10 the same day) and this
        # cadence. full_pe is untouched — all three run every iteration there.
        self.search_source_every = _gb_search_src_every = int(
            os.environ.get("GB_SEARCH_SOURCE_EVERY", "5"))
        if _gb_search_src_every < 1:
            raise ValueError(
                f"GB_SEARCH_SOURCE_EVERY={_gb_search_src_every} must be >= 1.")

        #: Branches the gb_search cadence applies to. All three armed source
        #: branches as of the 2026-09-18 ruling; kept as a named set so the
        #: 09-15 behaviour (mbh/emri only) is one edit away.
        self.cadenced = ("sobbh", "mbh", "emri")

    def vgb_ridge(self):
        """Fresh Move descriptor per stage (never share one instance)."""
        return [Move("vgb_ridge_gibbs", branch="vgb")] if self.vgb_ridge_on else []

    def noise_rider(self):
        """A fresh leading psd+galfor+vgb rider for ONE stage."""
        return [JointMaxLogLSearch(
            "noise_vgb_joint_search",
            self.noise_names + (["vgb_pe"] if self.has_vgb else []),
            branch="psd", num_checks=(self.gb_noise_checks or None),
            iters_per_step=(self.gb_noise_cap or None))]

    # ⚠ ONE OBJECT PER SLOT PER STAGE, NEVER A SHARED INSTANCE.
    # JointMaxLogLSearch carries its own plateau state, so two slots sharing
    # one object pool their convergence and the second inherits the first's
    # already-flat verdict. These used to be four module-level singletons,
    # which was safe only because exactly ONE stage (gb_search_3) sampled the
    # noise. Under GB_SEARCH_SAMPLE_NOISE_ALL_STAGES three stages do, so they
    # are FACTORIES now and every stage builds its own -- the same rule the
    # Move descriptors already follow (`fresh Move descriptor per stage`).
    #
    # Slots _1 / _2 bracket the F-stat birth move; _3 / _4 ride AFTER
    # rj_replace and AFTER rj_prior_removal (user ruling 2026-09-25: "add
    # noise_search (psd and foreground) after each rj proposal to convergence
    # ... as we try to remove the last bit of sources").
    def noise_slot(self, name):
        """A fresh interleaved noise-convergence slot for ONE stage."""
        return [JointMaxLogLSearch(name, list(self.noise_names), branch="psd")]

    def source_pe(self, gb_search_cadence=False, every=None):
        # Fresh Move descriptors per stage (never share one instance):
        # the armed source PE moves, sobbh -> mbh -> emri (banking order).
        # ``gb_search_cadence`` puts them on the 1-in-N schedule; ``every``
        # (a stage's GB_SEARCH_{N}_SOURCE_EVERY >= 1) replaces the global N.
        def _every(br):
            if not (gb_search_cadence and br in self.cadenced):
                return 1
            return self.search_source_every if every is None else int(every)
        return [Move(f"{br}_pe", branch=br, every=_every(br))
                for br, _env, _cls in _SOURCE_BRANCH_ENVS
                if br in self.armed_sources]


# ---- the full composition --------------------------------------------------------


def all_stages(run):
    """The stages of a run that samples more than galactic binaries, in their order.

    ``STAGE_NOISE_ONLY`` and ``STAGE_NOISE_VGB_PE`` stop after the noise, and without galactic
    binaries there is nothing to search for.
    """
    position, source_search = source_search_stage(run)
    _say_where_the_sources_start(run)
    stages = ([source_search] if position == "first" else []) + noise_stages(run)
    if _env_flag("STAGE_NOISE_ONLY"):
        # Stages 1-2 only: watch the joint psd+galfor search converge without
        # paying for the F-stat grid fit (which lives in the gb_search RJ
        # birth move's setup) or any GB work. The noise stages run FIRST in
        # the full recipe too, so nothing here changes their behaviour -- it
        # just stops afterwards.
        if not stages:
            raise ValueError(
                "STAGE_NOISE_ONLY=1 with STAGE_SKIP_NOISE=1 leaves no stages."
            )
        return stages
    if _env_flag("STAGE_NOISE_VGB_PE"):
        return stages + [noise_vgb_pe_stage(run)]
    if "gb" not in run.fit.branches:
        return stages + [pe_stage_without_gb(run)]
    if not _v9_search_enabled():
        return stages + legacy_stages(run)
    return stages + gb_stages(run, source_search if position == "after_seed" else None)


# ---- the noise -------------------------------------------------------------------


def noise_stages(run):
    """A first estimate of the noise, from data that still hold all galactic binaries.

    Two stages: the instrument noise and the foreground alone, and then together with the
    verification binaries. They are left out when an earlier run gives the noise
    (``PSD_START_PARAMS``, ``GALFOR_START_PARAMS``).
    """
    stages = []
    # CONDITIONAL NOISE STAGES (v9, user spec 2026-09-24): "noise_search /
    # noise_vgb_search run ONLY when there is no psd/foreground estimate from
    # a previous run." The estimate IS the start pin -- {PSD,GALFOR}_START_
    # PARAMS, which the submit script fills from the previous run's maxlogL
    # point, the same folder the warm start comes from. With every sampled
    # noise branch pinned there is nothing for a convergence-gated noise
    # burn-in to find; without one they run exactly as before.
    #
    # ⚠ The gate requires a pin for EVERY sampled noise branch. A half-pinned
    # start (psd seeded, galfor prior-drawn) with the noise stages skipped
    # would enter gb_search_1 -- which does not sample noise at all -- with a
    # random foreground, and stay there for two whole stages.
    _noise_pinned = bool(os.environ.get("PSD_START_PARAMS", "").strip()) and (
        not run.has_galfor
        or bool(os.environ.get("GALFOR_START_PARAMS", "").strip()))
    _force_noise = _env_flag("STAGE_FORCE_NOISE_SEARCH")
    if _v9_search_enabled() and _noise_pinned and not _force_noise:
        print(
            "[combined] v9: SKIPPING noise_search / noise_vgb_search -- the "
            "noise model is PINNED at a previous run's estimate "
            "(PSD_START_PARAMS"
            + (" + GALFOR_START_PARAMS" if run.has_galfor else "")
            + "). Search stages without noise moves hold it there; the first "
              "noise-sampling stage releases it (gb_search_3 by default; "
              "GB_SEARCH_{N}_NOISE_MODE). Export STAGE_FORCE_NOISE_SEARCH=1 to "
              "run them anyway.",
            flush=True,
        )
    elif run.has_psd and not _env_flag("STAGE_SKIP_NOISE"):
        if _v9_search_enabled() and not _noise_pinned:
            # Name the branch(es) that are actually unpinned. The old wording
            # said "PSD_START_PARAMS / GALFOR_START_PARAMS unset" whichever of
            # the two was missing, which reads as false on a deliberate
            # half-pin -- e.g. the 3mo v9 run, which pins galfor to an offline
            # reference precisely so the noise stage can SEARCH the psd.
            _unpinned = [
                n for n, v in (("PSD_START_PARAMS", run.has_psd),
                               ("GALFOR_START_PARAMS", run.has_galfor))
                if v and not os.environ.get(n, "").strip()
            ]
            print(
                "[combined] v9: the noise stage(s) are KEPT -- "
                f"{' and '.join(_unpinned)} unset, so that branch starts from "
                "a PRIOR DRAW and must be fitted before the fixed-noise "
                "search stages freeze it.",
                flush=True,
            )
        # Stage 1: noise alone. Stage 2 and the GB search: noise + VGBs, with the
        # max-logl criterion spanning ALL of them -- one object per stage, so the
        # convergence is joint rather than each move plateauing separately.

        # TODO: CLEAN
        noise_only = [JointMaxLogLSearch(
            "noise_joint_search", list(run.standalone_noise_names), branch="psd")]
        stages.append(Stage(
            name="noise_search", kind="search", moves=noise_only,
            combine_kwargs=dict(share_temperature_control=False),
        ))
        # STAGE_SKIP_NOISE_VGB (user ruling 2026-09-26, the 3mo v9 run): drop
        # the vgb burn-in stage. With VGB_START_FACTOR=0 the VGBs start at
        # EXACT truth, so a max-logL stage has nothing to converge -- they sit
        # subtracted at truth through the noise stage (which is what makes
        # "every source removed except the GBs" true for a psd-only fit) and
        # begin sampling in gb_search_1, where vgb_pe already rides the
        # fixed-noise stages. Deliberately its OWN knob rather than a second
        # job for STAGE_NOISE_PSD_ONLY.
        if run.has_vgb and _env_flag("STAGE_SKIP_NOISE_VGB"):
            print("[combined] STAGE_SKIP_NOISE_VGB=1: no noise_vgb_search "
                  "stage; the VGBs stay at their start coords through "
                  "noise_search and begin sampling in the first GB search "
                  "stage.", flush=True)
        elif run.has_vgb:
            # without a vgb branch this stage would duplicate noise_search
            # STANDALONE stage -> the psd-only filter applies here too (the rider of
            # the search stages, noise_rider, deliberately keeps galfor).
            noise_vgb = [JointMaxLogLSearch(
                "noise_vgb_joint_search",
                run.standalone_noise_names + (["vgb_pe"] if run.has_vgb else []),
                branch="psd")]
            stages.append(Stage(
                name="noise_vgb_search", kind="search", moves=noise_vgb,
                combine_kwargs=dict(share_temperature_control=False),
            ))
    return stages


def noise_vgb_pe_stage(run):
    """``STAGE_NOISE_VGB_PE``: the estimation of everything but the galactic binaries, as a check."""
    # Searches, then PE-sample psd+galfor+vgb — the gate between "the
    # noise search converged" and "turn on the GB machinery": posterior
    # sampling of every non-GB branch, no F-stat fit, no RJ. PE never
    # stops on its own, so NUM_ITERATIONS bounds the run.
    return Stage(
        name="noise_vgb_pe", kind="pe",
        moves=run.noise_pe + run.vgb + run.vgb_ridge(),
        combine_kwargs=_pe_combine_kwargs(),
    )


def pe_stage_without_gb(run):
    """The estimation of a run without galactic binaries (``REMOVE_BRANCHES=gb``)."""
    # REMOVE_BRANCHES took gb: no F-stat machinery, no RJ, nothing to
    # search for. Everything that remains PE-samples together in one
    # full_pe -- the same composition as the stage below minus every
    # gb move (name kept so monitor/digests/resume statuses read the
    # same). PE never stops on its own; NUM_ITERATIONS bounds the run.
    return Stage(
        name="full_pe", kind="pe",
        moves=run.noise_pe + run.source_pe() + run.vgb + run.vgb_ridge(),
        combine_kwargs=_pe_combine_kwargs(),
    )


# ---- the massive black holes, EMRIs and stellar-mass black holes ------------------


def source_search_stage(run):
    """The stage in which the sources other than galactic binaries settle, and its position.

    They start near the values of the catalogue or of an earlier run. Their moves run together,
    with the noise fixed, until the likelihood of every walker stays flat.

    Returns:
        ``("first" or "after_seed", Stage)``, or ``(None, None)`` if there is no such stage.
    """
    _skip_src_search = _env_flag("STAGE_SKIP_SOURCE_SEARCH")
    if _skip_src_search and not run.armed_sources:
        raise ValueError(
            "STAGE_SKIP_SOURCE_SEARCH=1 but no source branches are armed "
            "(MBHB_IDS/EMRI_IDS/SOBHB_IDS empty) -- there is no "
            "source_search stage to skip."
        )
    if run.armed_sources and _skip_src_search:
        # User ruling 2026-09-14 late: with exact-truth starts
        # (*_START_FACTOR=0, valid now that the source inner moves are
        # eigen rather than stretch and need no ensemble spread) there is
        # nothing for the joint source search to converge. The sources
        # stay SUBTRACTED the whole time exactly as before -- their
        # templates enter the residual at setup_acs from the state
        # coords -- and their PE proposals run only where they already
        # ride: gb_search and full_pe.
        print("[combined] STAGE_SKIP_SOURCE_SEARCH=1: no source_search "
              "stage; sources subtracted at their start coords through "
              "the noise stages, proposals armed in gb_search + full_pe.",
              flush=True)
        return None, None
    if not run.armed_sources:
        return None, None
    # SOURCE SEARCH FIRST (campaign S6: "MBH search first, full_year
    # pattern"): the armed source branches converge under ONE joint
    # max-lnL criterion before anything else runs, so their (loud)
    # power is out of the residual before the noise stages fit the
    # PSD. They start near truth (*_START_FACTOR seeding), so this is
    # a refinement loop, not a blind search. Afterwards they keep
    # PE-sampling through gb_search and full_pe (live residual); they
    # sit converged-and-subtracted during the noise stages.
    #
    # THE FIXED-DIM SOURCE SEED (user ruling 2026-10-08) is this stage, with
    # its OWN plateau rule (SOURCE_SEARCH_CHECKS / _TOL / _MAX_ROUNDS; each
    # unset = the global knob, as before) and a position: ``first`` (here,
    # the default) or ``after_seed`` (between gb_search_seed and
    # gb_search_1, inserted below). A round = ONE pass of the armed source
    # PE moves, each at its in-model repeats ({BRANCH}_NUM_PROP_REPEATS);
    # MAXLOGL_ITERS_PER_STEP rounds per sampler iteration (stored row), the
    # per-walker plateau count carried across iterations (no
    # restart_each_propose); the stage ends when every walker's cold lnL
    # has gained no more than tol over its baseline for ``checks``
    # consecutive rounds (MAXLOGL_PER_WALKER=1: the laggard decides), or
    # at the ceiling.
    _src_branch = next(br for br, _e, _c in _SOURCE_BRANCH_ENVS
                       if br in run.armed_sources)
    _src_checks, _src_tol, _src_cap = source_search_rule()
    _src_position = source_search_position()
    if _src_position == "after_seed":
        # refuse up front rather than drop or move the stage silently
        _why = ("STAGE_NOISE_ONLY=1" if _env_flag("STAGE_NOISE_ONLY")
                else "STAGE_NOISE_VGB_PE=1" if _env_flag("STAGE_NOISE_VGB_PE")
                else "no gb branch (REMOVE_BRANCHES)" if "gb" not in run.fit.branches
                else "STAGE_V9_SEARCH=0" if not _v9_search_enabled()
                else "GB_SEARCH_SEED_ITERS=0" if _seed_iters() == 0
                else None)
        if _why is not None:
            raise ValueError(
                f"SOURCE_SEARCH_POSITION=after_seed but this composition has no "
                f"gb_search_seed stage ({_why}). Use SOURCE_SEARCH_POSITION=first "
                "or compose the seed.")
    _src_stage = Stage(
        name="source_search", kind="search",
        moves=[JointMaxLogLSearch(
            "source_joint_search",
            [f"{br}_pe" for br, _e, _c in _SOURCE_BRANCH_ENVS
             if br in run.armed_sources],
            branch=_src_branch, num_checks=_src_checks, tol=_src_tol,
            max_rounds=_src_cap)],
        combine_kwargs=dict(share_temperature_control=False),
    )
    print(f"[combined] source_search ({_src_position}): "
          f"{'+'.join(_src_stage.moves[0].inner_names)} ONLY (psd/galfor fixed), "
          f"to a per-walker max-lnL plateau: "
          f"{_src_checks if _src_checks is not None else 'NOISE_SEARCH_CHECKS'} "
          f"consecutive flat round(s) within "
          f"{f'{_src_tol:g} nats' if _src_tol is not None else 'MAXLOGL_TOL'}, "
          f"ceiling "
          f"{f'{_src_cap} rounds' if _src_cap is not None else 'MAXLOGL_MAX_ITER'}.",
          flush=True)
    return _src_position, _src_stage


def _say_where_the_sources_start(run):
    """Print whether the sources start from an earlier run."""
    # SOURCE WARM START (user ruling 2026-10-08): with SOURCE_WARM_START_STORE
    # set, every mbh/emri/sobbh leaf whose catalogue id the seed store holds at
    # SNR_6mo > SOURCE_WARM_START_SNR_MIN starts at the seed's last cold-chain
    # row (lisatools.globalfit.warmstart.sources, applied by run.py load_info on
    # a FRESH start); every other leaf at *_START_FACTOR. Reported here so the
    # recipe printout and the launch log carry it; the decision itself is
    # logged per branch at load ("[SOURCE-WARM] ...").
    if run.armed_sources:
        _sws = os.environ.get("SOURCE_WARM_START_STORE", "").strip()
        if _sws:
            print(f"[combined] source warm start: {_sws} (seed SNR > "
                  f"{os.environ.get('SOURCE_WARM_START_SNR_MIN', '10')}; seed ids "
                  f"mbh={os.environ.get('MBH_SOURCE_WARM_START_IDS', '?')} "
                  f"emri={os.environ.get('EMRI_SOURCE_WARM_START_IDS', '?')} "
                  f"sobbh={os.environ.get('SOBBH_SOURCE_WARM_START_IDS', '?')}); "
                  "other leaves at *_START_FACTOR", flush=True)
        else:
            print("[combined] source warm start: OFF (every source leaf at "
                  "*_START_FACTOR)", flush=True)


# ---- the search for galactic binaries ---------------------------------------------


# ======================================================================
# v9: THREE GB SEARCH STAGES (user spec 2026-09-24)
# ======================================================================
# Design: docs/superpowers/specs/2026-09-24-v9-search-stage-restructure-
# design.md. One ``gb_search`` stage becomes three, differing in exactly
# four things:
#
#   stage           noise     phase max   opt SNR   F-stat peak
#   gb_search_1     FIXED     on          8         8
#   gb_search_2     FIXED     off         5         6.25
#   gb_search_3     sampled   off         5         6.25
#
# and each runs the same per-iteration move cycle:
#
#   1  rj_warm_search      (stage 3: every GB_SEARCH_3_WARM_EVERY iters)
#   2  in_model            (adaptive passes -- see below)
#   3  rj_fstat_search
#   4  in_model_fstat
#   5  rj_replace          (two internal passes: warm, then F-stat)
#   6  in_model_replace
#   7  rj_prior_removal    (removal only) -- THE CYCLE ENDS HERE
#
# The cycle ENDS on the removal judge (user amendment 2026-09-24), so
# every birth and every swap has had a full in-model refinement pass
# before it is judged for death. A source still sitting at its birth or
# swap coordinates looks far more deletable than the same source after it
# has walked onto its peak, and the three in-model slots are each named
# for the RJ move they polish.
#
# THE IN-MODEL SLOTS ARE NOT FIXED-LENGTH. Each is ONE ``propose()`` that
# internally repeats its whole pass -- GB_NUM_REPEAT_PROPOSALS repeats per
# source per pass, a FIXED number -- until every occupied (walker, band)
# sub-band's cold-chain logL has plateaued, or GB_INMODEL_GROUP_MAX_PASSES
# hits. Fixed repeats, adaptive passes (user confirmation 2026-09-24);
# per-source totals are consequently not uniform across the proposal,
# which is accepted in search.
#
# "FIXED noise" is the ABSENCE of the psd/galfor moves, not a pin: an
# unsampled branch does not move, and setup_acs rebuilds each walker's
# sensitivity from the state coords every pass. The VALUE it is fixed at
# is PSD_START_PARAMS / GALFOR_START_PARAMS (run.py's noise start pin),
# which the submit script fills from the SAME previous-run folder the warm
# start comes from, at that run's maxlogL point.
#
# STAGE_V9_SEARCH=0 restores the single legacy ``gb_search`` stage.
def gb_stages(run, source_search=None):
    """The seed, the search stages and the estimation: every stage that samples galactic binaries.

    Args:
        run: The :class:`Shared` parts.
        source_search: The stage of the other sources, if it comes after the seed.
    """
    # Warm start every Nth iteration in stage 3 only (user ruling
    # 2026-09-24). By then the previous run's posterior has been mined;
    # what remains is expensive per hit and rarely productive, so it
    # rides a cadence instead of the every-iteration schedule stages 1-2
    # give it.
    _warm3 = int(os.environ.get("GB_SEARCH_3_WARM_EVERY", "5"))
    if _warm3 < 1:
        raise ValueError(
            f"GB_SEARCH_3_WARM_EVERY={_warm3} must be >= 1.")
    if run.noise_all_stages:
        print("[combined] GB_SEARCH_SAMPLE_NOISE_ALL_STAGES=1: every GB "
              "search stage samples the noise -- leading joint rider + a "
              "noise convergence after every in-model slot, in "
              "gb_search_1/2 as well as gb_search_3.", flush=True)
    # Resolved ONCE per assembly, as in gb_only_stages.
    _profiles = search_stage_profiles()
    # gb_search_seed leads (user ruling 2026-09-26), NOT a renumber of
    # the three that follow: gb_search_1/2/3 keep their names, their
    # knobs (GB_SEARCH_3_WARM_EVERY) and their meaning in every existing
    # log and snapshot. It takes gb_search_1's profile verbatim -- the
    # user's "identical to what is now gb search 2 (e.g. opt snr 8,
    # phase max, etc.)", stage 1 being the one that carries that profile.
    seed = [seed_stage(run, _seed_profile(_profiles))] if _seed_iters() > 0 else []
    # composed before the search stages: the log lines come in this order
    replica = [replica_pe_stage(run)] if _env_flag("STAGE_REPLICA_PE", "1") else []
    # SOURCE_SEARCH_POSITION=after_seed (2026-10-08): the fixed-dim source
    # seed between gb_search_seed and gb_search_1 (refused above when no
    # seed composes, so it can never land anywhere else).
    after_seed = []
    if source_search is not None:
        if not seed:
            raise AssertionError("after_seed with no gb_search_seed composed")
        after_seed = [source_search]
    # Per-stage noise mode / source cadence (2026-10-07). ``_sampled`` is
    # the TABLE's flag: it still keys the warm cadence (a stage-3 property,
    # GB_SEARCH_3_WARM_EVERY), whatever GB_SEARCH_{N}_NOISE_MODE says.
    return seed + after_seed + [
        search_stage(run, _name,
                     noise_mode=search_stage_noise_mode(_name, _sampled),
                     warm_every=(_warm3 if _sampled else 1),
                     source_every=search_stage_source_every(_name),
                     noise_max_rounds=search_stage_noise_max_rounds(_name),
                     **_prof)
        for _name, _prof, _sampled in _profiles
    ] + replica + [full_pe_stage(run)]


def _search_profile(*, phase_maximize, opt_snr, peak_min_snr, reset_band_max=False,
                    prior_births=None, reset_valves=False, inmodel_budget=None,
                    fstat_refit_every=None):
    """The row of a stage in ``V9_SEARCH_STAGE_PROFILES`` as its step gets it: only what is set."""
    # the stage profile as the step sees it; reset_band_max is only
    # written when set so the other stages' dicts stay byte-identical
    _profile = dict(phase_maximize=phase_maximize, opt_snr=opt_snr,
                    peak_min_snr=peak_min_snr)
    if reset_band_max:
        _profile["reset_band_max"] = True
    if inmodel_budget:
        # GB_SEARCH_{N}_NUM_REPEAT_PROPOSALS / _INMODEL_GROUP_ITERS /
        # _INMODEL_CONVERGE_ITERS (2026-10-16): applied by the step at
        # EVERY entry of the stage; written only when set
        _profile["inmodel_budget"] = dict(inmodel_budget)
    if fstat_refit_every:
        # GB_SEARCH_{N}_FSTAT_REFIT_EVERY (2026-10-19): applied by the step
        # at EVERY entry of the stage; written only when set
        _profile["fstat_refit_every"] = int(fstat_refit_every)
    if prior_births is not None:
        # move-scoped: what the shared rj_prior_removal proposes HERE
        _profile["prior_births"] = bool(prior_births)
    if reset_valves:
        # GB_SEARCH_{N}_RESET_VALVES (2026-10-07): applied by the step at
        # a FRESH stage entry; written only when set (byte-identical else)
        _profile["reset_valves"] = True
    return _profile


def seed_stage(run, profile):
    """``gb_search_seed``: bring in the galactic binaries of an earlier run.

    A few iterations of births from the posterior of that run, each followed by moves within the
    model. No F-statistic grid is fitted yet, and there is no test of convergence.
    """
    # ---- gb_search_seed (user ruling 2026-09-26) ----------------
    # "The new GB 1 is just the warmstart RJ + in model to
    # convergence. Run that 5 times (1 per full sampler
    # iteration)." The point is to seed HARD off the warm-start
    # posterior before any F-stat grid is fitted, so this stage
    # deliberately carries NO rj_fstat_search -- which also means
    # GB_FSTAT_REFIT_EVERY=1 cannot trigger a fit here.
    #
    # Everything else is the SAME profile as gb_search_1 (opt_snr
    # 8, phase maximization on, peak floor 8) -- the caller passes
    # that dict verbatim.
    #
    # vgb_pe rides along (~8 s): it keeps the vgb branch sampling
    # and keeps the stage structurally parallel to the others. The
    # source PE moves (sobbh / mbh / emri) are the ones deliberately
    # absent -- they were 2694 s of job 628's first iteration and
    # are exactly the wait this stage exists to avoid.
    #
    # TODO (1-YEAR RUNS): revisit whether the OTHER SOURCES belong
    # in this stage. The 6mo argument for leaving them out is a
    # pure wall-time one -- 2694 s against a seed stage meant to be
    # cheap -- and it assumes the GB warm start is not materially
    # biased by an unconverged MBH/EMRI/SOBBH model sitting in the
    # residual. At 1 yr both halves of that weaken: the source
    # models are dearer AND their residual contribution is larger,
    # so 5 iterations of hard GB seeding against a stale source
    # model could bake in GB leaves that are really mis-subtracted
    # source power. Decide it with a measurement, not by analogy --
    # run the seed stage once with and once without the source
    # moves and compare the GB leaf sets (the 19.668 mHz
    # split-source check and the sub-3-bin pair count above 9 mHz
    # are the discriminators that have worked before). Note the
    # eigen sidecar makes the source moves much cheaper on a
    # resume, which changes the cost side of the trade too.
    return Stage(
        name="gb_search_seed", kind="gb_search",
        moves=(([Move("vgb_pe", branch="vgb")] if run.has_vgb else [])
               + ([Move("rj_warm_search", branch="gb", every=1)] if warm() else [])
               + in_model("in_model")),
        step_kwargs=dict(
            profile=_search_profile(**profile),
            stage_name="gb_search_seed",
            # FIXED length: no plateau test, no convergence wait.
            convergence_fn=FixedIterationStop(_seed_iters()),
            # ⚠ The per-(walker, band) RJ shutoff valve is DISARMED
            # here. It freezes a band's RJ after
            # GB_SEARCH_BAND_SHUTOFF_CONV_ITER (=3) flat iterations
            # WITHIN a step -- on a 5-iteration stage whose whole
            # job is to birth hard from the warm start, that would
            # cut the seeding short in exactly the bands that are
            # slowest to pay off. The later stages keep it.
            search_shutoff_per_walker=False,
        ),
    )


def search_stage(run, name, *, noise_mode, warm_every=1, source_every=None,
                 noise_max_rounds=_CYCLE_END_MAX_ROUNDS, **profile):
    """``gb_search_1`` to ``gb_search_3``: find galactic binaries, and drop those that do not hold.

    One cycle: births from an earlier run, births from the F-statistic grid, deaths, each followed
    by moves within the model. Then the other sources take their turn. The stage ends when no walker
    gains anything in any frequency band.

    Args:
        run: The :class:`Shared` parts.
        name: Name of the stage.
        noise_mode: ``"fixed"``, ``"interleaved"`` (noise moves after each step of the cycle) or
            ``"cycle_end"`` (the noise converges once, at the end of the cycle).
        warm_every: The births from an earlier run come in every so many cycles.
        source_every: The same for the other sources; 0: never; ``None``: the common setting.
        noise_max_rounds: Limit of the convergence at the end of the cycle.
        **profile: The row of the stage in ``V9_SEARCH_STAGE_PROFILES``.
    """
    _profile = _search_profile(**profile)
    if noise_mode not in SEARCH_NOISE_MODES:
        raise ValueError(f"{name}: noise_mode={noise_mode!r} is not one of "
                         f"{SEARCH_NOISE_MODES}.")
    if noise_mode != "fixed" and not (run.has_psd or run.has_galfor):
        raise ValueError(
            f"{name}: noise mode {noise_mode!r} but neither a psd nor a galfor "
            "branch is present (REMOVE_BRANCHES?) -- there is no noise to sample.")
    # "interleaved" is the table's sampled composition (the rider + four
    # slots, or the ratchet gate); everything keyed on ``sample_noise``
    # below is exactly that path. "cycle_end" builds its ONE slot after
    # the source moves (see _noise_end below) and is otherwise "fixed".
    sample_noise = noise_mode == "interleaved"
    if noise_mode == "cycle_end":
        from lisatools.globalfit.noise_ratchet import ratchet_from_env as _rfe

        if _rfe() is not None:
            raise ValueError(
                f"{name}: GALFOR_RATCHET=1 with the cycle-end noise convergence "
                f"({_stage_knob(name, 'NOISE_MODE')}=cycle_end): two different "
                "noise designs for one stage. The ruled 9mo/1yr recipe has no "
                "ratchet; drop one of the two.")
    # SAMPLED noise: the legacy gb_search composition verbatim -- the
    # leading joint psd+galfor+vgb search plus the two extra re-tracking
    # rounds that bracket the F-stat birth move, so the grid is always
    # fitted against a current noise level. FIXED noise: the vgb branch
    # keeps sampling (it is 55 KNOWN sources, nothing to do with the
    # noise model) and the psd/galfor moves are simply absent.
    ratchet_moves, ratchet = galfor_ratchet(run, name) if sample_noise else (None, _NO_RATCHET)
    _slots = sample_noise and ratchet_moves is None
    if ratchet_moves is not None:
        _noise = ratchet_moves
    else:
        _noise = (run.noise_rider() if sample_noise
                  else ([Move("vgb_pe", branch="vgb")] if run.has_vgb else []))
    _noise_pre = run.noise_slot("noise_joint_search_1") if _slots else []
    _noise_post = run.noise_slot("noise_joint_search_2") if _slots else []
    # NOISE TO CONVERGENCE AFTER EVERY RJ PROPOSAL -- specifically,
    # after that proposal's IN-MODEL UPDATE (user ruling 2026-09-25,
    # amended the same day: "move the noise joint searches to after the
    # in model updates"). gb_search_3 only; it is the one stage that
    # SAMPLES the noise.
    #
    # The pattern is uniform, RJ -> in-model -> noise:
    #
    #   rj_warm_search   in_model          _noise_pre
    #   rj_fstat_search  in_model_fstat    _noise_post
    #   rj_replace       in_model_replace  _noise_rep
    #   rj_prior_removal (none)            _noise_rem
    #
    # WHY AFTER THE POLISH RATHER THAN STRAIGHT AFTER THE RJ. A newborn
    # sits at its birth coordinates until its in-model slot walks it
    # onto its peak; converging psd+galfor in between would fit the
    # foreground against a GB model that is known to be half-updated,
    # and then immediately invalidate it. Letting the polish finish
    # first means each noise convergence sees a settled GB model.
    #
    # ⚠ _noise_pre KEEPS ITS POSITION and it is load-bearing: it is
    # already "after in_model", and it also lands immediately before
    # rj_fstat_search, which is where the F-stat grid FIT reads the
    # noise level. The amendment made the other three match IT, not the
    # other way round.
    #
    # WHY, in the user's words: "when we are sampling the
    # noise/foreground it needs to move to convergence after each
    # proposal as we try to remove the last bit of sources." By stage 3
    # what is left is marginal, and a stale foreground is exactly what
    # decides whether a marginal source looks real.
    #
    # ⚠ COST. Each JointMaxLogLSearch riding inside gb_search measured
    # ~6 rounds x 16 s = 93 s per GB iteration at 3mo (job 473, ~15% of
    # the iteration). Going from two interleaved to four roughly doubles
    # that share, and 6mo rounds are dearer than 3mo ones.
    # GB_SEARCH_NOISE_CHECKS=1 is what keeps it affordable -- it stops at
    # the first round that fails to improve by more than tol, so a slot
    # whose residual barely moved pays ~2 rounds, not 6.
    # Stages 1-2 are unaffected: they do not sample the noise, so every
    # one of these lists is empty there.
    _noise_rep = run.noise_slot("noise_joint_search_3") if _slots else []
    _noise_rem = run.noise_slot("noise_joint_search_4") if _slots else []
    # ---- THE CYCLE-END NOISE CONVERGENCE (user ruling 2026-10-07) -------
    # GB_SEARCH_{N}_NOISE_MODE=cycle_end: "during gb search 2 the galfor and
    # psd sampling should be required to converge before moving on to the
    # other proposals. There should only be one noise/galfor proposal
    # though. Not multiple times during the cycle. Just have the galfor/psd
    # convergence proposal at the end of the cycle." ONE psd+galfor joint
    # max-lnL search, LAST in the cycle (after the source moves), run TO
    # CONVERGENCE on every cycle: the standalone noise stage's plateau rule
    # (NOISE_SEARCH_CHECKS flat rounds per walker within MAXLOGL_TOL,
    # MAXLOGL_PER_WALKER), started afresh each propose
    # (restart_each_propose -- a plateaued instance would otherwise take one
    # round per call, the rider behaviour), with a round CEILING that is a
    # safety cap only. vgb_pe keeps leading the cycle as in a fixed-noise
    # stage: the VGBs are 55 known sources, not noise. Under search legs the
    # tail belongs to the last leg, so the row saved after the cycle holds
    # the converged noise.
    _noise_end = ([_noise_at_the_end_of_the_cycle(run, name, noise_max_rounds)]
                  if noise_mode == "cycle_end" else [])
    # GB_SEARCH_{N}_SOURCE_EVERY: 0 = no sobbh/mbh/emri moves in this stage
    # (vgb, the warm start and the ridge moves stay); N = their cadence;
    # None = the global GB_SEARCH_SOURCE_EVERY, as before
    _sources = ([] if source_every == 0
                else run.source_pe(gb_search_cadence=True, every=source_every))
    _warm = ([Move("rj_warm_search", branch="gb", every=warm_every)]
             if warm() else [])
    # ---- search LEGS (user design 2026-09-30) ---------------------------
    # GB_SEARCH_LEGS=1: one stored row per leg of the cycle (after every
    # in_model* move) instead of one per full cycle; the resume position
    # is the leg-ender NAME the last row was saved after. Cadences
    # (warm_every) and the galfor ratchet then count CYCLES. Off = today.
    _legs = _env_flag("GB_SEARCH_LEGS")
    _combine_kwargs = dict(share_temperature_control=False)
    if _legs:
        _combine_kwargs["leg_ends"] = "auto"
    return Stage(
        name=name, kind="gb_search",
        # THE OTHER SOURCES RUN LAST (user ruling 2026-09-25). They used
        # to lead the stage. Three reasons, in order of how much they
        # matter:
        #
        #  1. GIBBS ORDERING. The GB cycle now refines against the
        #     residual the sources left, and the sources are then updated
        #     against the freshly-improved GB model rather than against
        #     one a full iteration old.
        #  2. PREEMPTION COST. Mid-iteration checkpoints sit at every
        #     sub-move boundary, so the block that runs last is the block
        #     a spot kill throws away. Measured on job 620 iteration 1:
        #     sobbh 144 s + mbh 262 s + emri 1266 s = ~28 min, against a
        #     GB cycle that had not started. Losing the sources is much
        #     cheaper than losing the GB cycle plus a comb scan.
        #  3. On the 1-in-10 cadence (GB_SEARCH_SOURCE_EVERY=10) nine
        #     iterations in ten now open on GB work instead of idling
        #     through a source block that is not even scheduled.
        #
        # ⚠ ONLY ``source_pe`` MOVES -- sobbh / mbh / emri. The NOISE
        # slots stay exactly where they are: ``_noise`` leads, and
        # ``_noise_pre`` / ``_noise_post`` BRACKET the F-stat birth move
        # on purpose, so the grid is always fitted against a current
        # noise level. In stages 1-2 ``_noise`` is the lone ``vgb_pe``
        # standing in for the absent psd/galfor moves, which keeps those
        # stages structurally parallel to stage 3's
        # ``noise_vgb_joint_search``. Moving either would be a different
        # and much less safe change.
        moves=(
            _noise
            + _warm + in_model("in_model") + _noise_pre
            + [Move("rj_fstat_search", branch="gb")]
            + in_model("in_model_fstat")
            + _noise_post
            + replace()
            + in_model("in_model_replace")
            + _noise_rep
            + [Move("rj_prior_removal", branch="gb")]
            + in_model("in_model_removal")
            + _noise_rem
            + ([Move("gb_ridge_gibbs", branch="gb")]
               if os.environ.get("GB_RIDGE_GIBBS", "1") == "1" else [])
            + run.vgb_ridge()
            + _sources
            + _noise_end
        ),
        step_kwargs=dict(
            plateau_branch="gb",
            convergence_iter=int(os.environ.get("GB_PLATEAU_ITERS", "5")),
            stage_name=name,
            profile=dict(_profile),
            **ratchet,
            legs=_legs,
        ),
        combine_kwargs=_combine_kwargs,
    )


def _noise_at_the_end_of_the_cycle(run, name, noise_max_rounds):
    """The one noise move of a stage with the noise mode ``cycle_end``."""
    _noise_end = JointMaxLogLSearch(
        "noise_cycle_end_search", list(run.noise_names), branch="psd",
        num_checks=int(os.environ.get("NOISE_SEARCH_CHECKS", "5")),
        iters_per_step=int(noise_max_rounds),
        restart_each_propose=True)
    print(f"[combined] {name}: noise sampled by ONE {'+'.join(run.noise_names)} "
          f"search TO CONVERGENCE at the END of every cycle "
          f"({_noise_end.num_checks} flat round(s) per walker within "
          f"MAXLOGL_TOL={os.environ.get('MAXLOGL_TOL', '5.0 (code default)')} "
          f"nats, afresh each cycle, ceiling {int(noise_max_rounds)} rounds); "
          f"no leading rider, no interleaved slots.", flush=True)
    return _noise_end


#: What the step of a search stage gets without the ratchet: no schedule, no nudge, no stop.
_NO_RATCHET = dict(ratchet=None, ratchet_delta=None, ratchet_min_gain=0.0, ratchet_min_nudges=0,
                   ratchet_stop_rule="gain", ratchet_min_drop=0.0, ratchet_drop_band=None,
                   ratchet_end_stage_on_stop=False)


def galfor_ratchet(run, name):
    """``GALFOR_RATCHET``: push the galactic foreground down step by step while the search goes on.

    Returns:
        The noise moves of the stage, or ``None`` if the ratchet is off, and what the step of the
        stage needs to know about it.
    """
    # ---- the galfor RATCHET (user design 2026-09-30) -------------------
    # GALFOR_RATCHET=1 replaces the leading rider AND the four interleaved
    # noise slots with ONE gated noise proposal at the head of the
    # iteration, with vgb_pe RIGHT AFTER it (user ruling 2026-09-30: the
    # 55 known sources are refined against the noise the gate just set,
    # never against the one it is about to change). The stage step
    # drives the gate -- nudge / hold / release -- from the stage-local
    # iteration; see lisatools.globalfit.noise_ratchet. Unset, the
    # composition below is byte-identical to before.
    from lisatools.globalfit.noise_ratchet import (
        drop_band_from_env, min_drop_from_env, min_gain_from_env,
        nudge_delta_from_env, ratchet_from_env, stop_rule_from_env)

    _ratchet = ratchet_from_env()
    if _ratchet is None:
        return None, _NO_RATCHET
    _ratchet_delta = [float(x) for x in nudge_delta_from_env()]
    # the data-driven stop (user design 2026-10-02): GALFOR_RATCHET_MIN_GAIN
    _ratchet_min_gain = min_gain_from_env()
    # WHICH rule ends the ratchet (user ruling 2026-10-03, "adjust away from
    # the raw lnL gain"): GALFOR_RATCHET_STOP_RULE galfor (default) /
    # gain / off; the galfor rule's threshold GALFOR_RATCHET_MIN_DROP
    # (fraction) over GALFOR_RATCHET_DROP_BAND (Hz). Resolved only when
    # the ratchet is armed so an unratcheted launch reads no new knobs.
    _ratchet_stop_rule = stop_rule_from_env()
    _ratchet_min_drop = min_drop_from_env()
    _ratchet_drop_band = drop_band_from_env()
    # GALFOR_RATCHET_END_STAGE_ON_STOP (user design 2026-10-03: "make gb
    # search 3 only the ratcheting and foreground convergence"): the stage
    # ends when the stop rule ends the ratchet; the replica-PE stage follows.
    _ratchet_end_stage = _env_flag("GALFOR_RATCHET_END_STAGE_ON_STOP", "1")
    # GALFOR_RATCHET_MIN_NUDGES: the stop may not fire before this many
    # nudges have run in the process (user ruling 2026-10-02: "I want to
    # force at least 1 more nudge"); 0 = no floor
    _ratchet_min_nudges = int(os.environ.get("GALFOR_RATCHET_MIN_NUDGES", "0").strip() or 0)
    if _ratchet_min_nudges < 0:
        raise ValueError(f"GALFOR_RATCHET_MIN_NUDGES={_ratchet_min_nudges} must be >= 0.")
    if not _env_flag("GB_SEARCH_IN_MODEL", "1"):
        raise ValueError(
            "GALFOR_RATCHET=1 needs GB_SEARCH_IN_MODEL=1: every noise change "
            "(forced or free) is followed by one GB in-model pass so the "
            "sources settle to the new noise before any RJ move scores "
            "against it, and that pass is the stock 'in_model' move.")
    # RELEASE = SEARCH MODE TO CONVERGENCE (user ruling 2026-10-02).
    # The gate's inner is the same psd+galfor max-logL search, but
    # with the STANDALONE stage's plateau rule, not the rider's:
    # GB_SEARCH_NOISE_CHECKS=1 ends the search at the first round in
    # which no walker gains more than MAXLOGL_TOL, which on job 675's
    # first release fired after 17 rounds while the chain was still
    # climbing 50-100 lnL per round (walker spread 656). The release
    # criterion is GALFOR_RATCHET_RELEASE_CHECKS consecutive flat
    # rounds per walker (default NOISE_SEARCH_CHECKS, 5), capped at
    # GALFOR_RATCHET_RELEASE_ITERS rounds per release (200; a round
    # is PSD_NUM_PROP_REPEATS + GALFOR_NUM_PROP_REPEATS proposals per
    # walker, ~1-5 s). The search starts afresh on every release.
    _rel_checks = int(os.environ.get(
        "GALFOR_RATCHET_RELEASE_CHECKS",
        os.environ.get("NOISE_SEARCH_CHECKS", "5")))
    # the cap exists so a release cannot run unbounded on a broken
    # likelihood; it must never be the thing that ENDS a healthy one
    # (user ruling 2026-10-02: "make this higher. We do not want it
    # to hit that"). 5000 rounds is 1.5-7 h at 1-5 s per round; job
    # 675's release from the pinned start took 17.
    _rel_cap = int(os.environ.get("GALFOR_RATCHET_RELEASE_ITERS", "5000"))
    # the release's OWN tolerance (user ruling 2026-10-02: 5, not the
    # global MAXLOGL_TOL=20 -- "I just want to see it converged")
    _rel_tol = float(os.environ.get("GALFOR_RATCHET_RELEASE_TOL", "5"))
    if _rel_checks < 1 or _rel_cap < 1 or not _rel_tol > 0:
        raise ValueError(
            f"GALFOR_RATCHET_RELEASE_CHECKS={_rel_checks} and "
            f"GALFOR_RATCHET_RELEASE_ITERS={_rel_cap} must both be >= 1 and "
            f"GALFOR_RATCHET_RELEASE_TOL={_rel_tol} > 0.")
    _noise = [
        GatedNoiseSearch(
            "noise_ratchet_search", run.noise_names, _ratchet_delta,
            branch="psd", num_checks=_rel_checks,
            iters_per_step=_rel_cap, release_to_convergence=True,
            release_tol=_rel_tol)
    ] + ([Move("vgb_pe", branch="vgb")] if run.has_vgb else [])
    print(f"[combined] {name}: GALFOR_RATCHET {_ratchet} -- one gated "
          f"noise proposal at the head of the iteration, nudge "
          f"{list(_ratchet_delta)} in the sampled galfor basis; the "
          f"interleaved noise_joint_search_1..4 slots are OUT. A "
          f"RELEASE runs the psd+galfor search afresh to convergence: "
          f"{_rel_checks} consecutive flat round(s) per walker within "
          f"{_rel_tol:g} nats, at most {_rel_cap} rounds per release."
          + (" The schedule opens with a RELEASE before the first nudge."
             if _ratchet.release_first else "")
          + (f" Data-driven stop (GALFOR_RATCHET_STOP_RULE=galfor): after a release "
             f"whose median-walker foreground at "
             f"{1e3 * _ratchet_drop_band[0]:g}-{1e3 * _ratchet_drop_band[1]:g} mHz "
             f"fell by less than {100.0 * _ratchet_min_drop:g}% of the previous "
             f"release's (each walker against itself), no more nudges (the "
             f"{_ratchet.cycles}-cycle count is a ceiling; the lnL gain is logged "
             f"but does not decide)."
             if _ratchet_stop_rule == "galfor" else
             f" Data-driven stop (GALFOR_RATCHET_STOP_RULE=gain): after a release "
             f"whose max cold lnL gains less than {_ratchet_min_gain:.0f} over the "
             f"previous release, no more nudges (the {_ratchet.cycles}-cycle count "
             f"is a ceiling)."
             if _ratchet_stop_rule == "gain" and _ratchet_min_gain > 0 else
             f" No data-driven stop (GALFOR_RATCHET_STOP_RULE={_ratchet_stop_rule}"
             f"{'' if _ratchet_stop_rule == 'off' else ', MIN_GAIN 0'}): the "
             f"{_ratchet.cycles}-cycle count ends the ratchet."),
          flush=True)
    return _noise, dict(
        ratchet=_ratchet, ratchet_delta=_ratchet_delta, ratchet_min_gain=_ratchet_min_gain,
        ratchet_min_nudges=_ratchet_min_nudges, ratchet_stop_rule=_ratchet_stop_rule,
        ratchet_min_drop=_ratchet_min_drop, ratchet_drop_band=_ratchet_drop_band,
        ratchet_end_stage_on_stop=_ratchet_end_stage)


# ---- the estimation ----------------------------------------------------------------


# ONE PE composition, used twice (user design 2026-10-03: "an exact
# replica of pe mode (and I mean exact) ... The only difference between
# replica pe and full pe is that the other sources (emris, mbhs,
# sobhbs) are still only run every five iterations"). The move list,
# the PE declarations and the peak floor are built by these two helpers
# for BOTH stages, so the replica cannot drift from full_pe except in
# the one argument that names the difference.
def _pe_moves(run, source_cadence: bool):
    """One cycle of the estimation: noise, other sources, galactic and verification binaries."""
    # The peak floor is DECLARED rather than inherited: the search
    # stages install a process-global override of it, and the PE
    # stages want the loose 6.25 (an assembled model's faint tail must
    # stay reachable) -- but getting it by accident from gb_search_3 is
    # not the same as choosing it.
    # rj_fstat_pe + rj_fstat_pe_residual (ruling 2026-10-12): the two
    # F-stat moves split the draw's F-stat share (pe_fstat_moves)
    return (run.noise_pe + run.source_pe(gb_search_cadence=source_cadence) + warm_pe()
            + pe_fstat_moves() + [
        Move("rj_prior_pe", branch="gb"),
    ] + ([Move("gb_ridge_gibbs", branch="gb")]
         if os.environ.get("GB_RIDGE_GIBBS", "1") == "1" else [])
        + run.vgb + run.vgb_ridge())


def _pe_step_kwargs(stage_name: str):
    """What the estimation sets when it starts, because the search stages leave other values."""
    return dict(peak_min_snr=_PE_PEAK_MIN_SNR,
                stage_name=stage_name,
                # per-stage in-model repeats (PE_INMODEL_REPEATS)
                pe_repeats=_pe_inmodel_repeats(),
                # GB_PE_RJ_FLIP_FRACTION, applied on entry: in a
                # search-mode run the PE RJ moves are BUILT with the
                # search fraction (1.0)
                pe_rj_flip_fraction=_pe_rj_flip_fraction())


def replica_pe_stage(run):
    """``replica_pe``: the estimation until it is steady, with the slow sources only now and then.

    It is the burn-in of :func:`full_pe_stage`, with the same moves.
    """
    _rk = _replica_pe_knobs()
    # ⚠ weighted_cycle OFF for the replica: the combine refuses a
    # per-move cadence on its drawn-cycle fallback. Under the PE RJ
    # draw-one plan (GB_PE_RJ_DRAW_ONE, the production setting) that
    # fallback is never reached -- full_pe and the replica run the
    # same plan -> cadence filter -> sequential propose -- so the
    # stages are identical there; only with the draw turned off would
    # full_pe draw a weighted cycle while the replica runs the fixed
    # sequence.
    stage = Stage(
        name="replica_pe", kind="replica_pe",
        moves=_pe_moves(run, True),
        step_kwargs=dict(**_pe_step_kwargs("replica_pe"), **_rk),
        combine_kwargs={**_pe_combine_kwargs(), "weighted_cycle": False},
    )
    print(f"[combined] replica_pe: full_pe's moves and declarations with the "
          f"source PE moves on the gb_search cadence (every "
          f"{run.search_source_every}); ENDS when min/mean/max cold leaves and "
          f"min/mean/max cold lnL each trend by less than {_rk['leaf_tol']:g} "
          f"leaves / {_rk['lnl_tol']:g} nats over the last {_rk['window']} rows "
          f"(at least {_rk['min_iters']} rows in-stage); full_pe then begins = "
          f"the start of sample taking (its start_iteration stamp).", flush=True)
    return stage


def full_pe_stage(run):
    """``full_pe``: the posterior samples, of all parameters together. It never ends by itself."""
    return Stage(
        name="full_pe", kind="pe",
        moves=_pe_moves(run, False),
        step_kwargs=_pe_step_kwargs("full_pe"),
        combine_kwargs=_pe_combine_kwargs(),
    )


# ---- STAGE_V9_SEARCH=0 --------------------------------------------------------------


def legacy_stages(run):
    """The search in a single stage and the estimation, as before September 2026."""
    return [
        Stage(
            name="gb_search", kind="rj",
            # Noise stays in SEARCH (joint max-logl) mode through the GB
            # search. Per-stage move-name uniqueness (recipe.py ebd8612) is
            # what lets these recur across stages.
            # rj_fstat_search (ex rj_prior_search), NOT rj_fstat_mcmc_search (2026-08-12): the
            # serial-MCMC move scores gb.get_fstat_ll -- an FD kernel --
            # against the parent ACA, which is WDM here (wrong domain), and
            # carries leaf_cap_update=False. rj_prior_search is the
            # GPU-verified WDM birth engine (sig-het F-stat grids via
            # route_sighet_fstat, epoch refits, D/2 caps as the DESIGNATED
            # updater, at-cap skip) with use_prior_removal built in; the
            # removal-only move follows it per the search-cycle order.
            # Re-wiring the serial MCMC onto the sig-het scorer is a
            # post-run item (its batches are not f0-ordered, so the
            # reference-block stash would thrash every step).
            # rj_warm_search (when armed) runs IMMEDIATELY BEFORE
            # rj_fstat_search -- warm-start births first, then the F-stat
            # grid births (user ruling 2026-08-24); rj_replace (default
            # on) IMMEDIATELY AFTER them -- the exact-MH F-stat
            # replacement pass before the removal judge.
            # Armed source PE moves ride between the noise joint search
            # and the GB RJ cycle (sobbh -> mbh -> emri banking order).
            # mbh/emri ride at the 1-in-N gb_search cadence (see Shared);
            # sobbh every iteration.
            moves=run.noise_rider() + run.source_pe(gb_search_cadence=True) + warm(
            ) + run.noise_slot("noise_joint_search_1") + [
                Move("rj_fstat_search", branch="gb"),
            ] + run.noise_slot("noise_joint_search_2") + replace() + [
                Move("rj_prior_removal", branch="gb"),
            ] + ([Move("gb_ridge_gibbs", branch="gb")]
                 if os.environ.get("GB_RIDGE_GIBBS", "1") == "1" else [])
            + run.vgb_ridge(),
            step_kwargs=dict(
                plateau_branch="gb",
                convergence_iter=int(os.environ.get("GB_PLATEAU_ITERS", "5")),
            ),
            combine_kwargs=dict(share_temperature_control=False),
        ),
        Stage(
            name="full_pe", kind="pe",
            # No rj_fstat_mcmc: the pe-named serial MCMC has the same
            # FD-kernel-on-WDM-data fstat scoring as its search twin.
            # rj_fstat_pe + rj_prior_pe are the GB PE moves. Armed source
            # PE moves follow the noise moves (the full_year composition:
            # noise, then sobbh -> mbh -> emri, then gb).
            # rj_warm_pe (when armed) runs IMMEDIATELY BEFORE rj_fstat_pe
            # -- the PE mirror of the search-stage order.
            moves=run.noise_pe + run.source_pe() + warm_pe() + pe_fstat_moves() + [
                Move("rj_prior_pe", branch="gb"),
            ] + ([Move("gb_ridge_gibbs", branch="gb")]
                 if os.environ.get("GB_RIDGE_GIBBS", "1") == "1" else [])
            + run.vgb + run.vgb_ridge(),
            combine_kwargs=_pe_combine_kwargs(),
        ),
    ]


# ---- GB_ONLY=1 -------------------------------------------------------------------------


def gb_only_stages(fit):
    """The stages of a run that samples galactic binaries alone, with the noise fixed."""
    # Branch-set sanity: gb only, or the composition is not what the
    # header promises (and setup_acs would sample a PSD we said is fixed).
    _extra = [b for b in fit.branches if b != "gb"]
    if _extra:
        raise ValueError(
            f"GB_ONLY=1 but the fit carries extra branches {_extra}."
        )
    if _env_flag("STAGE_NOISE_ONLY") or _env_flag("STAGE_NOISE_VGB_PE"):
        raise ValueError(
            "GB_ONLY=1 has no noise/vgb stages; STAGE_NOISE_ONLY / "
            "STAGE_NOISE_VGB_PE make no sense here."
        )
    # Same stage names / kinds / GB move stacks as the full composition
    # below (monitor + digests + resume statuses stay compatible), minus
    # every psd/galfor/vgb move. Fresh store starts directly at
    # gb_search; nothing in the package gates on the noise stage names.
    if not _v9_search_enabled():
        return _gb_only_legacy_stages()
    # Same three-stage v9 cycle as the full composition below, minus
    # every psd/galfor/vgb move. Keeping the two in step matters: the
    # GB-only variant is what the probe scripts and the search-test
    # runbook drive, so a divergence here would mean the probes stop
    # testing the production cycle.
    _pe_stage = Stage(
        name="full_pe", kind="pe",
        moves=_gb_only_pe_moves(),
        step_kwargs=dict(peak_min_snr=_PE_PEAK_MIN_SNR,
                         stage_name="full_pe"),
        combine_kwargs=_pe_combine_kwargs(),
    )
    # replica_pe here TOO (2026-10-03; the two-assemblies rule above):
    # no source moves in the GB-only variant, so the replica is
    # full_pe's moves plus the convergence stop, nothing else.
    _gb_only_replica = []
    if _env_flag("STAGE_REPLICA_PE", "1"):
        _rk = _replica_pe_knobs()
        _gb_only_replica = [Stage(
            name="replica_pe", kind="replica_pe",
            moves=_gb_only_pe_moves(),
            step_kwargs=dict(peak_min_snr=_PE_PEAK_MIN_SNR,
                             stage_name="replica_pe", **_rk),
            combine_kwargs={**_pe_combine_kwargs(), "weighted_cycle": False},
        )]
    _warm3 = int(os.environ.get("GB_SEARCH_3_WARM_EVERY", "5"))
    if _warm3 < 1:
        raise ValueError(
            f"GB_SEARCH_3_WARM_EVERY={_warm3} must be >= 1.")
    # Resolved ONCE per assembly so the override logs once and
    # the seed row and the loop cannot disagree.
    _profiles = search_stage_profiles()
    # No psd/galfor branch here: a per-stage noise mode that asks for
    # noise sampling would reach nothing, so refuse it (the table's
    # stage-3 default, like GB_SEARCH_SAMPLE_NOISE_ALL_STAGES, is
    # simply moot under GB_ONLY, as before).
    for _name, _p, _s in _profiles:
        _k = _stage_knob(_name, "NOISE_MODE")
        if (os.environ.get(_k) or "").strip() and \
                search_stage_noise_mode(_name, _s) != "fixed":
            raise ValueError(
                f"{_k}={os.environ[_k]!r} under GB_ONLY=1: the gb-only "
                "composition has no psd/galfor branch to sample.")
    _gb_only_stages = []
    # gb_search_seed leads here TOO. There are two v9 stage
    # assemblies in this file -- this GB_ONLY one and the full
    # composition below -- and adding a stage to only one of them
    # is the "knob resolves, consuming path never runs" shape that
    # has produced several defects in this run. Same profile
    # (gb_search_1's), same fixed length, same disarmed valve.
    if _seed_iters() > 0:
        _sp = _seed_profile(_profiles)
        _seed_warm = ([Move("rj_warm_search", branch="gb")]
                      if warm() else [])
        _gb_only_stages.append(Stage(
            name="gb_search_seed", kind="gb_search",
            moves=_seed_warm + gb_only_in_model("in_model"),
            step_kwargs=dict(
                plateau_branch="gb",
                stage_name="gb_search_seed", profile=dict(_sp),
                convergence_fn=FixedIterationStop(_seed_iters()),
                search_shutoff_per_walker=False,
            ),
            combine_kwargs=dict(share_temperature_control=False),
        ))
    for _name, _prof, _sampled in _profiles:
        _every = _warm3 if _sampled else 1
        _warm = ([Move("rj_warm_search", branch="gb", every=_every)]
                 if warm() else [])
        _gb_only_stages.append(Stage(
            name=_name, kind="gb_search",
            moves=(_warm + gb_only_in_model("in_model")
                   + [Move("rj_fstat_search", branch="gb")]
                   + gb_only_in_model("in_model_fstat")
                   + replace()
                   + gb_only_in_model("in_model_replace")
                   + [Move("rj_prior_removal", branch="gb")]
                   + gb_only_in_model("in_model_removal")
                   + ridge()),
            step_kwargs=dict(
                plateau_branch="gb",
                convergence_iter=int(
                    os.environ.get("GB_PLATEAU_ITERS", "5")),
                stage_name=_name, profile=dict(_prof),
            ),
            combine_kwargs=dict(share_temperature_control=False),
        ))
    return _gb_only_stages + _gb_only_replica + [_pe_stage]


def ridge():
    """The move along which mass, frequency change and distance vary but the signal does not."""
    # Fresh Move descriptor per stage (never share one instance).
    return ([Move("gb_ridge_gibbs", branch="gb")]
            if os.environ.get("GB_RIDGE_GIBBS", "1") == "1" else [])


def gb_only_in_model(slot):
    """One pure in-model slot, as :func:`in_model`."""
    if _drop_slot(slot):
        return []
    if slot == "in_model_removal" and not _inmodel_after_removal():
        return []
    # Same in_model_replace retirement as the full composition --
    # there are TWO stage assemblies in this file and gating only
    # one of them is the "knob resolves, consuming path never runs"
    # shape that has produced several defects in this run.
    if slot == "in_model_replace" and os.environ.get(
            "GB_SEARCH_IN_MODEL_REPLACE", "0").strip() not in (
                "1", "true", "True", "yes", "on"):
        return []
    return ([Move(slot, branch="gb")]
            if _env_flag("GB_SEARCH_IN_MODEL", "1") else [])


def _gb_only_pe_moves():
    """The moves of the estimation, in one cycle."""
    return warm_pe() + pe_fstat_moves() + [
        Move("rj_prior_pe", branch="gb"),
    ] + ridge()


def _gb_only_legacy_stages():
    """``STAGE_V9_SEARCH=0``: the search in a single stage, as before September 2026."""
    return [
        Stage(
            name="gb_search", kind="rj",
            # rj_warm_search (when armed) runs IMMEDIATELY BEFORE
            # rj_fstat_search -- warm-start births first, then the
            # F-stat grid births (user ruling 2026-08-24); rj_replace
            # (default on) IMMEDIATELY AFTER them -- the exact-MH
            # F-stat replacement pass before the removal judge.
            moves=warm() + [
                Move("rj_fstat_search", branch="gb"),
            ] + replace() + [
                Move("rj_prior_removal", branch="gb"),
            ] + ridge(),
            step_kwargs=dict(
                plateau_branch="gb",
                convergence_iter=int(
                    os.environ.get("GB_PLATEAU_ITERS", "5")
                ),
            ),
            combine_kwargs=dict(share_temperature_control=False),
        ),
        Stage(
            name="full_pe", kind="pe",
            # rj_warm_pe (when armed) runs IMMEDIATELY BEFORE
            # rj_fstat_pe -- the PE mirror of the search-stage order.
            moves=warm_pe() + pe_fstat_moves() + [
                Move("rj_prior_pe", branch="gb"),
            ] + ridge(),
            combine_kwargs=_pe_combine_kwargs(),
        ),
    ]

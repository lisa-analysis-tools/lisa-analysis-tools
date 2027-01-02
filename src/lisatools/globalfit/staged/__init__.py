"""The staged run: the fit of the long runs, with a recipe of several stages.

:func:`build_fit` returns the composed fit, :func:`describe_recipe` its recipe as text. The
command ``lisatools_globalfit`` and the script ``scripts/fstat_proposal/run_combined_staged.py``,
which the launchers start, run it. The files: ``settings`` reads the environment, ``moves`` has
the operators and the stop rule that only this run needs, ``compose`` makes the stages,
``describe`` prints them, and ``command`` starts the run.

This package is not part of :mod:`lisatools.globalfit.stock.erebor` because an import of that
one reads the environment. :func:`seed_environment` has to come first.

The fit is ``erebor.all_sources`` with another recipe. In the launched runs (``scripts/flagship``)
the stages are::

    gb_search_seed   3 iterations   the galactic binaries of the previous run come in
    source_search    until steady   massive black holes, EMRIs and stellar-mass black holes alone
    gb_search_1      until steady   search for loud galactic binaries, with the noise fixed
    gb_search_2      until steady   search for fainter ones; the noise converges in every cycle
    full_pe          without end    posterior samples of everything

The first run of a chain has no seed, and a stage ``noise_search`` after ``source_search``. Each
stage comes from a function of its own in ``compose``, with the reasons for what it does. To see
the stages for the settings in the environment: ``lisatools_globalfit --print-recipe``.

WHY NOT gb_no_fg (default composition): it loads ``source_types = ("GB",)``
with a FIXED PSD, i.e. there is no instrument-noise realization in the data at
all. Sampling a PSD against it would be fitting noise that is not there. This
script defaults ``source_types`` to NOISE + GB + VGB so every sampled branch
has something to fit.

GB_ONLY=1 (2026-08-24, user ruling: "just do GBs, no PSD/foreground, or VGB
modules ... use the injection psd") flips that reasoning around ON PURPOSE:
the fit becomes ``erebor.gb_no_fg`` -- the stock variant DESIGNED for
GB-only running -- but with ``source_types`` kept at NOISE+GB+VGB, so the
DATA is the same full mojito injection (noise brick + GB galaxy + VGBs)
while only the gb branch is SAMPLED. The likelihood sensitivity is
gb_no_fg's fixed-PSD path: ``adjust_general`` fits the analytic 2-parameter
instrument model [Soms_d, Sa_a] to the mojito NOISE brick's tabulated
estimates (``resolve_noise_file_psd_params``; pin PSD_FROM_NOISE_FILE=1 to
make a missing brick a hard error instead of a silent fallback to the stock
levels) -> ``fixed_psd_kwargs`` -> run.py setup_acs's no-psd-branch path
builds every walker AC from it, and the ACA's ``linear_psd_arr`` (built from
each AC's invC) is the ONLY sensitivity the GB band engine, the sig-het
in-model scorer, the in-operator F-stat grid fit, and the SNR rejection gates
read. Consequences, accepted by the ruling: the unmodeled confusion
foreground and the VGBs simply sit in the residual (unwhitened -- the fixed
PSD carries no galaxy term), and the reported lnL is source-only
(-1/2 <r|r>, gb_no_fg's ``likelihood_source_only=True``). Stages become
gb_search -> full_pe directly: no noise/vgb stages, no waiting on a PSD fit.
The GB machinery is bit-identical to the all_sources composition --
all_sources' GB branch IS the gb_no_fg stack (``AllSourcesGBSettings``
subclasses ``GBNoFgGBSettings``; ``prepare_gb_branch``/``setup_gb_moves``
shared) -- so every band/cap/sig-het/F-stat env knob applies unchanged.

Run (one GPU)::

    export MOJITO_DATA_PATH=/path/to/L1 USE_GPU=1 GPU_BACKEND=cuda12x GPUS=0
    NITER=100 NWALKERS=16 lisatools_globalfit

Smoke mode (COMBINED_SMOKE=1) shrinks every axis and turns the GB debug
verifications on -- see the knob table at the bottom of this docstring.

Key env knobs::

    COMBINED_SMOKE=1     small band / few iterations / debug on
    GB_ONLY=1            erebor.gb_no_fg composition: gb is the ONLY sampled
                         branch (fixed injection PSD, source-only lnL); the
                         data still carries SOURCE_TYPES in full. Stages:
                         gb_search -> full_pe. Incompatible with the
                         STAGE_NOISE_* flags below.
    SOURCE_TYPES         comma list (default "NOISE,GB,VGB")
    NITER, NWALKERS      sampler shape
    GB_NTEMPS, VGB_NTEMPS, PSD_NTEMPS     per-branch ladders
    GB_DEBUG=1           residual round-trip verification
    GB_DEBUG_PLOT_BAND   ONE band index -- unset means EVERY band, which at
                         ~1150 cells renders thousands of figures per proposal
    GB_WARM_START_COMPONENTS  warm-start components npz (workstream B):
                         when set, the gb_search stage runs the
                         ``rj_warm_search`` birth operator IMMEDIATELY BEFORE
                         ``rj_fstat_search`` (user ruling 2026-08-24);
                         unset = stage lists unchanged, bit-identical run.
                         full_pe is NOT touched (the ruling names search;
                         the warm operator is search-configured).
    MBHB_IDS / EMRI_IDS / SOBHB_IDS
                         comma id lists arming the mbh/emri/sobbh branches
                         (campaign gate S6, docs/6mo-campaign.md; user
                         ruling 2026-09-02 "we are adding MBHB EMRI
                         SOBHB"). Absent/empty = branch dropped (today's
                         4-branch behavior, bit-identical). Armed: a
                         ``source_search`` stage (joint max-lnL over the
                         armed source PE operators) runs FIRST -- sources
                         converge and subtract before the noise stages
                         fit the PSD ("MBH search first, full_year
                         pattern") -- and the armed PE operators join
                         gb_search + full_pe in the sobbh -> mbh -> emri
                         banking order. Ids land on
                         ``general.mojito_source_ids``; SOURCE_TYPES
                         defaults gain the armed classes (explicit env
                         still wins). Incompatible with GB_ONLY=1.
    GB_SEARCH_RJ_REPLACE gb_search F-stat REPLACEMENT operator (default 0,
                         2026-08-24 exact-MH reinstatement): ``rj_replace``
                         runs IMMEDIATELY AFTER ``rj_fstat_search`` in the
                         gb_search cycle -- full 9-column candidates from
                         the fitted F-stat grids + epoch center table,
                         scored at their EXACT likelihood (never
                         phase-maximized), so a higher-SNR table draw can
                         relocate a mis-seated leaf in one accepted move.
                         =0 removes it (stage lists bit-identical to the
                         pre-replace runs). full_pe is NOT touched.
    STAGE_SKIP_NOISE=1   start at stage 2 (noise already converged)
    GB_SEARCH_SOURCE_EVERY   sobbh/mbh/emri gb_search cadence (default 5):
                         they propose on every Nth gb_search iteration,
                         staying subtracted in between; full_pe is NEVER
                         cadenced (2026-09-18 ruling; 09-15 was mbh/emri
                         only, every 10)
    STAGE_SKIP_SOURCE_SEARCH=1  no source_search stage: armed sources
                         start (and stay subtracted) at their seeded
                         coords; source proposals only in gb_search +
                         full_pe (exact-truth-start flow, 2026-09-14)
    SOURCE_SEARCH_POSITION   first (default: before the noise and GB
                         stages) | after_seed (between gb_search_seed and
                         gb_search_1; the 9mo / 1yr "fixed-dim source seed",
                         2026-10-08; refused when no seed stage composes)
    SOURCE_SEARCH_CHECKS / SOURCE_SEARCH_TOL / SOURCE_SEARCH_MAX_ROUNDS
                         source_search's OWN per-walker plateau rule: flat
                         rounds, nats, round ceiling over the stage. Unset =
                         NOISE_SEARCH_CHECKS / MAXLOGL_TOL / MAXLOGL_MAX_ITER
                         (the globals, as before). A round = one pass of the
                         armed source PE operators at their in-model repeats;
                         MAXLOGL_ITERS_PER_STEP rounds per stored row
    GB_SEARCH_SAMPLE_NOISE_ALL_STAGES=1  every v9 GB search stage samples
                         the noise, not just gb_search_3: the leading joint
                         psd+galfor+vgb rider plus a noise convergence after
                         EVERY in-model convergence proposal, so the psd and
                         foreground adjust as the GB model fills in. Default
                         OFF -- the 6mo v9 run keeps noise FIXED in
                         gb_search_1/2 (2026-09-26, the 3mo v9 run)
    PER-STAGE RECIPE KNOBS (user ruling 2026-10-07, the 9mo / 1yr recipe:
    seed x3 -> gb_search_1 -> gb_search_2 -> full_pe). Unset = today:
    GB_SEARCH_STAGES     numbered search stages composed, ascending comma
                         list (default 1,2,3); the kept ones keep their names
    GB_SEARCH_{N}_SOURCE_EVERY  sobbh/mbh/emri cadence in stage N: 0 = no
                         source operators there (vgb + warm start stay), 1 =
                         every iteration; unset = GB_SEARCH_SOURCE_EVERY
    GB_SEARCH_{N}_NOISE_MODE  fixed | interleaved | cycle_end. interleaved =
                         the leading rider + 4 noise slots (the table's stage
                         3); cycle_end = ONE psd+galfor max-lnL search run TO
                         CONVERGENCE at the END of every cycle (plateau rule
                         NOISE_SEARCH_CHECKS / MAXLOGL_TOL / MAXLOGL_PER_WALKER,
                         afresh each cycle, at most GB_SEARCH_{N}_NOISE_MAX_ROUNDS
                         rounds, default 5000)
    GB_SEARCH_{N}_RESET_VALVES=1  at a FRESH stage entry (not a resume): the
                         per-(walker, band) cold-lnL max re-learned AND the
                         per-band barren valve revived (the per-walker window
                         is released at every new step anyway)
    GB_SEARCH_{N}_NUM_REPEAT_PROPOSALS / _INMODEL_GROUP_ITERS /
    _INMODEL_CONVERGE_ITERS  the stage's in-model budget (profile key
                         ``inmodel_budget``, 2026-10-16): the pure in-model
                         operators' repeats per pass and group window (passes),
                         the RJ operators' newborn polish window (repeats); set
                         at EVERY entry of the stage, the other stages run
                         the operators as built (gb_search_1 untouched)
    --print-recipe / GF_PRINT_RECIPE=1  print the resolved recipe (stages,
                         stop rules, profiles, noise, source cadence, operators)
                         and exit: no data, no MPI
    STAGE_NOISE_PSD_ONLY=1  the STANDALONE noise stage samples psd ALONE;
                         galfor stays frozen at GALFOR_START_PARAMS (which it
                         REFUSES to run without) until gb_search_3 releases
                         it. gb_search_3's interleaved noise slots are NOT
                         touched (2026-09-26, the 3mo v9 run)
    STAGE_SKIP_NOISE_VGB=1  no noise_vgb_search stage; with
                         VGB_START_FACTOR=0 the VGBs start at exact truth and
                         have nothing to converge, so they sit subtracted
                         through the noise stage and sample from gb_search_1
    STAGE_NOISE_ONLY=1   run only the two noise search stages, then stop
    STAGE_NOISE_VGB_PE=1 searches, then PE-sample psd+galfor+vgb (no GB);
                         bounded by NUM_ITERATIONS
    REMOVE_BRANCHES      comma list of whole branches to drop: gb, galfor,
                         vgb, psd. Removed branches leave the fit, every
                         stage operator list, AND the DEFAULT injection stream
                         list ("we will not inject them"). Removing psd
                         (2026-09-14, the TRUTH-INJECTION NULL TEST) also
                         drops both noise stages and the NOISE stream, and
                         switches the likelihood to the FIXED-sensitivity
                         path -- it REQUIRES gb + galfor removed,
                         ADD_INSTRUMENT_NOISE=0 and UNEQUAL_ARM=0, all
                         enforced here.
    PSD_FIXED_PARAMS     comma floats [Soms_d, Sa_a], PHYSICAL (linear)
    GALFOR_FIXED_PARAMS  comma floats (amp, fk, alpha, f_1, f_2), PHYSICAL
                         -> general.fixed_psd_kwargs, the only sensitivity
                         the no-psd-branch path reads. See the basis note at
                         the wiring below before setting them.
"""
from .compose import build_fit
from .describe import describe_recipe
from .settings import seed_environment

__all__ = ["build_fit", "describe_recipe", "seed_environment"]

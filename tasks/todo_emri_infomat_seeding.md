# EMRI walkers seeded from the information matrix

Asked 2026-12-18: continue the EMRI information-matrix work of session `b408b040` in a worktree of its own, with
the dev script `gf_dev/infomat/dev_infomat_emri.py` next to it. Goal: seed the EMRI walkers with the
information-matrix covariance at the search point, in place of one spread per parameter given to the search
interface.

Worktree `.claude/worktrees/emri-infomat-seeding`, branch `feat-emri-infomat-seeding` (local, not pushed).
Earlier notes: `tasks/todo_infomat_emri_directions.md`.

## Step 0: set-up (done 2026-12-18)

- [x] Branch off the `gmm_search` head `9e5134ef`, not off `d7e00f68`: `d7e00f68` sits on `98249035`, 54 commits
      behind `gmm_search` in `searches.py`, `blocks/base.py` and the EMRI waveform, where the seeding lands. The
      three EMRI commits (`6cb4cc14`, `8fe5f152`, `d7e00f68`) touch only `gf_dev/` and `tasks/` and were
      cherry-picked (`fed1c69e`, `f1245a63`, `e7c72532`).
- [x] `gf_dev/infomat/dev_infomat_emri.py`: verbatim copy of the main checkout's untracked file (`77187e08`). The
      directions runner resolves `dev_infomat_emri` and `infomat_directions` to the worktree copies.
      `samples_emri_backwards.npy` was left behind (it holds plunge-basis samples; the script now builds the
      initial basis).
- [x] `gf_dev/infomat/wt_python.py` (`26bad215`): runs a script against this worktree's `lisatools`.
- [x] `src/lisatools/diagnostic.py` (`713918cf`): the main checkout's uncommitted `_stencil_problem` change (a
      transform that raises drops the step instead of aborting `estimate_eps`).
- [x] CPU baseline, through `wt_python.py`, `CUDA_VISIBLE_DEVICES=` empty:
      - `check_infomat_directions.py`: toy OK, EMRI OK, rehearsal OK (same numbers as on 2026-12-18 in the old
        worktree: plain axes 0.044 of the chain's variance, refined 1.000, the two routes against each other 1.000).
      - 6 test modules (`test_diagnostic_info_matrix`, `test_globalfit_infomatrix`, `test_search_info_matrix`,
        `test_search_multimodal`, `test_l2d_info_matrix`, `test_load_info_seeding`): 234 tests, 4 errors, 1 skipped.
        The 4 errors are outside this branch's changes (it changes `diagnostic.py` only, nothing under `tests/`):
        3 in `test_load_info_seeding.RebuildTest` (`run.py:228` reads `acs.xp`, added by `f2914b9e`; the test's
        `FakeACS` has none) and `test_globalfit_infomatrix.ChirpBasisTest.test_move_keeps_the_wrapped_density_
        with_this_basis` (the constructor of Eryn's `InfoMatrixMove` no longer takes what the test passes).
        Attributed from the tracebacks; not re-run on the bare `gmm_search` head.

## What was read and measured for the plan (CPU only)

- `search.spread: info_matrix` already builds for the EMRI block (`SourceBlock`, `EMRISearchInterface`, search
  types `catalog` and `point_estimate`; `tests/test_l2d_info_matrix.py::test_emri_is_the_same_build`). It takes
  the matrix along the plain axes of the sampling basis (`estimate_eps` then `info_matrix`). It has never met a
  real EMRI waveform. With a sampled PSD block the noise is `fixed_psd_kwargs`, which defaults to
  `psd_params = [15e-12, 3e-15]`: the injection values of the EMRI test run.
- The run that made the chain seeds with `search_type: catalog`, spread 1e-6 on the five intrinsic parameters and
  1e-3 on the other seven.
- The refined matrix can go back to the sampling basis and through the generator's existing steps
  (`gf_dev/infomat/check_directions_roundtrip.py`). On the chain of
  source 7 (unit-diagonal eigenvalue ratio 7.0e-8, raw 2.3e-16), `M = D^-T info_u D^-1` in float64 followed by
  `covariance(beta M, prior_precision)` agrees with the same computation done in the directions' coordinates to
  3e-9 in every direction, at beta 1, 1e-2 and 1e-4, also with 1e-3 noise on `info_u`. 200000 draws from that
  covariance give variance ratios 0.983 to 1.010. So the generator needs another way to obtain `M`; prior
  precision and temperatures can stay as they are (measured). The distance cap also takes `M` and the prior
  precision in the sampling basis (`_cap`, read only): it should not need a change either, which step 3 tests.
- The prior precision is not negligible for every parameter: the narrowest prior is 16 posterior sigmas wide, and
  it lowers one variance by 0.6% at beta 1 (to 0.64 at beta 1e-2, to 0.017 at beta 1e-4, where the prior rules).
- `reg_covar=1e-10` of `9e5134ef` is an argument of the mixture fit of a `samples` search. A point seeding draws
  with `np.random.multivariate_normal` on the covariance as it is. (A mixture fitted on EMRI samples would be
  widened to 1e-5 on parameters whose posterior width is 1e-7; not part of this work.)

## Plan

- [ ] **Step 1, the gate: the directions test on the real waveform (one card).** `dev_infomat_emri_directions.py`
      for source 7, about 525 to 700 waveforms per configuration. Needs a card: the dev script takes card 3 by
      index; under the visible-cards rule the worktree copy gets `CUDA_VISIBLE_DEVICES` set before the imports and
      index 0.
      - [x] The runner takes the run's settings by default (`run`): sensitivity kwargs `tdi_generation 2,
            mask_percentage 0, smoothing_sigma 0, average_transfer_functions, convolve_window` and
            `mode_selection_threshold: 1e-3`. These made the chain, and the seeding of a run calls the waveform
            (`SignalGen`, the block's `runtime_kwargs`) and the noise the same way. The defaults of
            `dev_infomat_emri.py` (mask 0.05, smoothing 1, no averaging, no window convolution, threshold 1e-5)
            are the comparison (`dev`). The user's script is not edited. Compiled and the kwargs checked against
            the class signature on CPU; not run.
      - [ ] `run` first. Read-out, in this order:
            - the two routes against each other and each pass against the previous one (no chain involved):
              proposed pass mark 0.9 to 1.1;
            - the refined matrix against the chain: proposed pass mark 0.7 to 1.4 (the chain resolves 0.84 to 1.13
              between its halves, and is not exactly Gaussian);
            - if the routes disagree or the step change stays at percent level, the waveform is not smooth at the
              one-sigma scale. Two suspects, neither checked so far: the mode set changing between stencil points
              at threshold 1e-3 (compare with `dev`, threshold 1e-5), and the trajectory (`err=1e-10`).
      - [ ] `dev` as the comparison, if `run` leaves a question.
- [ ] **Step 2: the seeds on the real likelihood (same card session, about 120 waveforms).** 60 walkers from the
      refined covariance and 60 from the run's spread, log-likelihood of each below the maximum of the chain.
      This is the number the goal is about; so far there is only the Gaussian distance to the chain (11.8 against
      1.9e5).
- [ ] **Step 3: the refined route in the package** (only if step 1 passes; design depends on its outcome).
      - `lisatools.diagnostic`: the general functions of `gf_dev/infomat/infomat_directions.py`
        (`directions_info_matrix`, `refine`, the unit-distance step), with the toy of
        `check_infomat_directions.py` as unit test (known covariance, plain axes fail, refined recovers it).
      - `InfoMatrixGenerator(refine_passes=0)`: 0 keeps today's route unchanged. With passes, `__call__` takes `M`
        from `refine` and maps it to the sampling basis; prior precision, `betas`, cap and `last` are untouched.
        The directions of a leaf are cached like its steps and are the starting directions of its next call. Not
        offered with `in_proposal_basis` (the proposal stays out of scope).
      - The stencils of `refine` are kept inside the prior through `_PriorSupport`, as the generator's other
        route does. The dev `Directions.inside_prior` asks `prior.logpdf` directly, without wrapping the periodic
        columns: a point near the edge of a periodic parameter would lose its stencils.
      - `InfoMatrixSpec.refine_passes` in `stock/l2d/blocks/base.py`, so the YAML reads
        `info_matrix: {refine_passes: 3, distance_cap: 1.0}`.
      - Tests: the generator on the toy with and without passes, `betas` and prior precision with passes, the cap
        with passes, the EMRI build with `refine_passes`; the existing tests unchanged.
- [ ] **Step 4: the EMRI configuration.** `search: {search_type: catalog, spread: info_matrix, fallback_spread:
      [the present numbers]}` on a scratch copy of the EMRI run's YAML; seeding only (`load_info`), log of the
      covariance time, condition number and resample passes. A full run to judge the sampling rides on a run of
      the user's.

## Open, for the user

1. Step 1 needs a card or its outcome, if it was already run elsewhere.
2. Step 3 as a generator option (`refine_passes`) against the stop-gap of step 1's covariance passed as a 2-D
   `spread` (works today for one source, no code; does not scale to a catalogue).

## Review

(to be filled as the steps are done)

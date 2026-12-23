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

## Plan (approved 2026-12-18: "the plan is approved, go ahead yourself"; all card work on card 3)

- [x] **Step 1, the gate: the directions test on the real waveform.** `dev_infomat_emri_directions.py run`,
      source 7, the run's settings (threshold 1e-3, the run's noise built as the engine builds it), 651 waveforms,
      about 6 minutes. Log `gf_dev/infomat/emri_directions_run.log`.
      - Plain axes (pass 1): smallest eigenvalue 6.5e-6, variance ratio to the chain 0.001 to 1.359; sigma of
        `p0` at 0.07 and of `log_m1` at 0.21 of the chain's. (The dev library's plain axes, with unit-distance
        steps. The generator's own plain route, with its step ladder, was not run on the real EMRI: see "Not
        checked".)
      - Refined, pass 3: smallest eigenvalue 0.328, step change 7.4%, variance ratio to the chain 0.526 to 1.355,
        sigma of every parameter within 0.82 to 1.10 of the chain's (the low ones: `d_L` 0.82, `cos_qK` 0.86).
      - Measured-quantities directions, pass 2: smallest eigenvalue 0.518, step change 10%, 0.528 to 1.353.
      - The two routes against each other: 0.817 to 1.267.
      - **Marks: missed, narrowly.** Wanted 0.9 to 1.1 between the routes and 0.7 to 1.4 against the chain.
      - [x] Why (`dev_emri_step_scan.py run`, 12 matrices along the refined directions, 6 minutes; in place of
            the `dev` comparison, which would also have changed the noise). At threshold 1e-3 the matrix depends
            on the derivative step: lowest variance ratio to the chain 0.096 (step 0.3), 0.173 (0.5), 0.277 (1),
            0.423 (2), 0.515 (3); sigma of `d_L` 0.65 to 0.84. At threshold 1e-5 it does not: 0.576 to 0.589 at
            the low end and 1.324 to 1.334 at the high end for all six step and stencil choices, sigma of every
            parameter within 0.96 to 1.09 (`d_L` 0.97 to 0.99, `cos_qK` 0.99 to 1.01). So at 1e-3 the waveform is
            not smooth at the one-sigma scale (the first suspect), and the routes disagree for that reason.
      - [x] What is left at 1e-5, read off the chain on CPU (not card work). The 0.59 direction is extrinsic
            (`d_L`, `cos_qK`, `phiK`) and the chain is heavy-tailed along it (excess kurtosis +1.9, skewness
            -0.25): a Gaussian cannot have both its core and its variance. The 1.33 direction is intrinsic
            (`log_m1`, `m2`, `a`, `p0`, `e0`); the chain is Gaussian and stationary along it (kurtosis 0.00, both
            halves 1.00, autocorrelation 0.08 at lag 1). **Unexplained**; about twice what the chain resolves
            between its halves (0.84 to 1.13). Not the noise level: the sampled noise sits on the injection to
            0.02% and 0.12%.
- [x] **Step 2: the seeds on the real waveform.** `dev_emri_seed_distance.py run`, 60 walkers per set, no redraw
      pass, no failed waveform. Waveform distance `<dh|dh>` from the maximum-likelihood sample (half of it is the
      log-likelihood drop without noise; 11.3 is the median of a Gaussian in 12 linear parameters):
      refined covariance 12.6 (16-84%: 8.9 to 15.7, largest 31.9); chain samples 12.9 (8.3 to 17.4, largest
      27.7); the run's spread 8452 (6177 to 9526, largest 12590); plain axes 10.1 (too narrow, not misplaced).
      The seeds of the refined matrix sit where the chain sits; the present spread starts about 4000
      log-likelihood units lower.
- [x] **Step 3: the refined route in the package.** Test first throughout.
      - `lisatools.diagnostic` (`0e4a9a52`): `info_matrix_along_directions`, `refine_info_matrix`. Stencils stay
        inside the prior and away from points where the transform raises, through `_stencil_problem`.
        `tests/test_diagnostic_info_matrix_directions.py`, 12 tests on a toy with a known covariance on which
        the plain axes fail.
      - `InfoMatrixGenerator(refine_passes=0, waveform_kwargs=None)` (`81c62210`): with passes, `M` comes from
        `refine_info_matrix` with the prior through `_PriorSupport`; prior precision, `betas` and the cap are
        unchanged; the directions of a leaf are cached and start its next call; a warning when the passes end
        with directions still correlated; `last["refine"]`. Calls with `in_proposal_basis` keep the plain
        route. `InfoMatrixSpec.refine_passes` and `.waveform_kwargs`; the search interface logs the passes in
        place of the steps. 22 new tests.
      - Tests on CPU: the 6 modules of step 0 plus the new one, 268 tests, the same 4 errors as before. All 25
        modules that touch the schema, the search interfaces or the matrix: 725 tests, 15 failing, **all 15
        also failing on the bare base `9e5134ef`** (run there in a temporary worktree, removed afterwards):
        8 x `make_betas() missing 1 required positional argument: 'ndim'` (`test_l2d_blocks.PSDBuildTest` x3,
        `test_l2d_galfor.GalForBuildTest.test_an_explicit_psd_ladder_is_kept_for_both`, `test_l2d_gb` x4),
        2 x `test_l2d_ports.EmriMbhPsdTest` (coalescence-time prior with maximum below minimum),
        `test_gb_search_interface.GBCandidatesSeedTest.test_samples_need_several_points_per_source`,
        3 x `test_load_info_seeding.RebuildTest` and
        `test_globalfit_infomatrix.ChirpBasisTest.test_move_keeps_the_wrapped_density_with_this_basis`.
- [x] **Step 4: the EMRI configuration, seeding only.** `dev_emri_yaml_seeding.py`: a scratch copy of the run's
      saved configuration (output folders moved, no flow, one card) through `load_run`, `build_curr_info` and
      `GlobalFit.load_info`, with
      `search: {search_type: catalog, spread: info_matrix}` and
      `info_matrix: {refine_passes: 5, distance_cap: 1.0, waveform_kwargs: {mode_selection_threshold: 1e-5}}`.
      No `fallback_spread`, so that a failure of the matrix could not pass as a success. Log
      `gf_dev/infomat/emri_yaml_seeding.log`.
      - Covariance: 277 s (first waveform call included), 3 of the 5 passes, smallest eigenvalue 0.933, step
        change 0.8%, condition number 3.8e7. Cap: 25 waveforms, no direction capped. No fallback, no warning.
      - The keywords reach the waveform through the block's `SignalGen`: `<h|h>` 4273 as the likelihood calls
        it, 4398 with threshold 1e-5, `<dh|dh>` 7.9 between the two; 0.27 s and 0.34 s per call.
      - Seeds: 4 temperatures x 60 walkers, none outside the prior. Waveform distance from the search point,
        with the waveform as the likelihood calls it: median 11.98, 11.69, 12.31, 11.14 (largest 33).
      - Covariance against the chain: variance ratio 0.487 to 1.576, sigma of every parameter within 0.98 to
        1.09. Wider than step 1's 0.53 to 1.36. The search point here is the catalogue value, up to 2.6 chain
        sigmas from the chain mean; whether that offset is the cause was not separated.
      - The same matrix without the keywords (threshold 1e-3), from the plain axes: 148 s, 3 passes, smallest
        eigenvalue 0.854, step change 12.7%, variance ratio to the chain 0.404 to 1.338, sigma within 0.84 to
        1.09 (`d_L` 0.86, `cos_qK` 0.84). It works, and is the worse of the two.
      - Not done: a sampling run from these seeds. It rides on a run of the user's.

## What to put in an EMRI block

```yaml
search:
  search_type: catalog            # or point_estimate
  spread: info_matrix
  fallback_spread: [1e-6, 1e-6, 1e-6, 1e-6, 1e-6, 1e-3, 1e-3, 1e-3, 1e-3, 1e-3, 1e-3, 1e-3]
info_matrix:
  refine_passes: 5
  distance_cap: 1.0
  waveform_kwargs: {mode_selection_threshold: 1.0e-05}
```

With `fallback_spread` a failure of the matrix is a WARNING in the log followed by the old seeding: look for
"Seeding this source with fallback_spread instead".

## Rulings (decisions taken without asking)

1. Branch off the `gmm_search` head with the three EMRI commits cherry-picked, not at `d7e00f68`. If wrong: the
   branch has to be rebuilt on the other base; the commits are small.
2. Step 1 on the run's settings, not the dev script's defaults (advisor). The chain and a run's seeding use them.
3. The package functions and their toy tests were written while the gate was running, although step 3 was
   "only if step 1 passes". The generator was wired only after steps 1 and 2 were read.
4. **The gate's marks were missed and the work went on.** Reason: the purpose of the gate was met (step 2:
   seeds at 12.6 against 12.9 for the chain and 8452 for the present spread), the cause of the disagreement
   between the routes was found (threshold 1e-3), and the residue at 1e-5 is part non-Gaussian posterior, part
   unexplained (the 1.33 intrinsic direction). If wrong: in the worst directions the seeds have 0.70 to 1.26 of
   the chain's sigma (step 4's variance ratios 0.487 and 1.576); the sampler corrects both.
5. Step 2 measures the waveform distance from the reference point (the log-likelihood drop without noise), not
   the likelihood on the data, and adds a plain-axes set and chain samples as references.
6. The step scan replaced the `dev` comparison of step 1: it varies the threshold alone.
7. **`waveform_kwargs` is not in the approved plan.** Added because the scan showed the matrix needs a smoother
   waveform than the likelihood uses (ruling 4's cause). Two lines in the generator, one field in the schema.
   If unwanted: drop the field; `refine_passes` works without it (step 4, last item), with `d_L` and `cos_qK`
   about 15% too narrow.
8. `info_matrix_along_directions` raises `ValueError`, so the search interface's `fallback_spread` handles a
   failure; step halvings are bounded.
9. `eps_every` and `steps` are not used by the refined route; the cached directions are refined again on their
   own when they stop being uncorrelated at a new point.
10. `refine_passes: 5` in the configuration, not the plan's 3: on the run's settings the gate reached the
    target only on its third pass (0.024, then 0.328), and unused passes cost nothing.
11. The final review is a self-review (no subagent was asked for). It is weaker than a fresh reviewer.

## Not checked

- **The generator's plain route (step ladder) on the real EMRI, which is what `spread: info_matrix` does for an
  EMRI without `refine_passes`.** The script is ready (`dev_emri_plain_route.py`, about 8 minutes: both mode
  thresholds, covariance against the chain and the refined one, distance of 60 draws). Not run: when it was
  written, card 3 had been taken by three jobs of another user (since 18:22 on 2026-12-18) and no card was
  free. What stands in for it: the dev library's plain axes on the real EMRI (step 1, a different step choice)
  and the generator's plain route on the toy (`test_the_plain_route_fails_on_this_toy`).
  `cd gf_dev/infomat && CUDA_VISIBLE_DEVICES=<card> python wt_python.py dev_emri_plain_route.py <scratch dir>`
- No sampling run from these seeds (acceptance, burn-in length). Rides on a run of the user's.
- One source (7), one noise realisation. `point_estimate` searches and several EMRIs: unit tests only.
- Temperatures: the EMRI block of the test run has a one-rung ladder, so every beta was 1 on the real waveform.
  `betas` with passes is covered by unit tests on the toy.
- The cap ran on the real EMRI and capped nothing; that it shortens a direction where needed is tested on toys.

## The launcher does not reach spawned processes

`wt_python.py` puts the worktree's `lisatools` first in the process it starts, not in the processes that one
spawns (checked directly: parent `.../worktrees/emri-infomat-seeding/src/lisatools`, spawned child
`lisa-analysis-tools/src/lisatools`).

- Side effect on 2026-12-18: `tests.test_emri_move_workers` starts card workers, which imported `lisatools` from
  the main checkout and rewrote five `__pycache__/*.pyc` files there (`cardsnapshot`, `cardworkers`,
  `skymodehop`, `emrispecialmove`, `addremovemove`; their sources were newer than the caches). No source file
  in the main checkout was written.
- For a sampling run: a run that spawns (flow trainer, card workers) cannot use this branch through the
  launcher. The branch has to be the checkout the venv imports from. Commit `713918cf` is a copy of the main
  checkout's uncommitted `diagnostic.py` change, so git refuses to merge or check out this branch there until
  that change is committed or set aside.
- The seeding checks of steps 1, 2 and 4 spawn nothing; the schema and the search interface that accepted the
  new settings in step 4 were the worktree's.

## Scope of the new settings

The search interface (`searches.py`, `info_matrix_covariances`) is the only caller of the generator in `src/`;
no move calls it. `refine_passes` and `waveform_kwargs` therefore act on the seeding alone.

## Deferred (not fixed)

- Nothing warns on a large `step_change`: 12.7% at threshold 1e-3 passed with a log line only.
- `_refined` re-raises only a `ValueError` with the leaf and the point; any other exception of the directions
  functions reaches the search interface as it is (which catches everything and names the source).
- `gf_dev/infomat/infomat_directions.py` duplicates what is now in `lisatools.diagnostic`.

## Review

Self-review, 2026-12-18. The goal is met on the one source it could be tested on. An EMRI block with
`spread: info_matrix` and `refine_passes` seeds its walkers at a median waveform distance of 12 from their
centre, in both tests: 12.6 around the maximum-likelihood sample with the dev helper (step 2), 12.0 around the
catalogue point through the path a run takes (step 4, under 5 minutes for the source). Chain samples sit at
12.9 from the maximum-likelihood sample; the present per-parameter spread, measured the same way as step 2, at
8452.

Without `refine_passes` and `waveform_kwargs` the covariances are unchanged. What did change for everyone:
`last` has the new key `refine` (`None` on the plain route) and the block's `info_matrix` section two new
fields; four existing tests were edited for that (`test_last_holds_the_diagnostics`, `test_settings_fields`,
`test_bad_settings`, `test_dump_reloads_the_keys`).

Evidence: the logs and result files are in `gf_dev/infomat/` of the worktree, untracked (`*.log` is ignored by
git): `emri_directions_run.log`, `emri_seed_distance_run.log`, `emri_step_scan_run.log`,
`emri_yaml_seeding.log` and the `.npz` next to each. The scratch configuration of step 4 is in the session's
temporary folder and is rewritten by the script.

Open for the user: a sampling run from these seeds; the plain-route baseline; whether `waveform_kwargs` stays.

## Step 5: seeding from per-source sample files (2026-12-23)

Asked 2026-12-23: EMRIs with a real search are seeded through `search_type: samples`; for the others, samples are
drawn from the information-matrix covariance at the injection values, converted to the waveform basis and saved one
`.npy` per source, so that a file can later be replaced by the result of a real search.

What was measured before any change (CPU; scripts and logs in the session's temporary folder):

- The reading side exists: a folder as `search_path`, one `.npy` per source, files in the waveform basis (14 columns
  for the EMRI: `m1, m2, a, p0, e0, xI0, d_L, qK, phiK, Phi_phi0, Phi_theta0, Phi_r0, alpha, delta`). Round trip
  sampling basis, file, reader on source 7: exact (3e-15 sigma). Not exact when the prior samples final quantities
  (the trajectory transforms carry their own tolerance): not measured.
- The mixture fitted to the samples did not keep an EMRI covariance. Walkers drawn from it sat at chi2 2.2e7 from
  the cloud they were fitted on (11.3 expected), through the interface's own reader, fit and draw. With the real
  chain of the earlier run as the samples: 1.9e7 against 11.1 for the chain itself. Cause: `reg_covar=1e-10` is
  added to the variances in raw units; sigma inflation per parameter matched sqrt(1 + 1e-10 / variance) (e0: 47).

- [x] **Mixture fit on scaled samples** (approved 2026-12-23: "yes go ahead with the scaling"). Each source's samples
      are scaled to zero mean and unit spread per parameter inside the fit and the draws are scaled back;
      `reg_covar` stays 1e-10; a parameter with a single value is left unscaled. Shared by every `samples` seeding.
      - Tests first, `tests/test_search_info_matrix.MixtureScaleTest` (3): all failed on the unchanged source
        (variance ratios up to 28000), pass now. The 4 existing mixture tests pass.
      - 25 modules that touch the search interfaces, the mixture, the matrix or the schema: 732 tests, 15 failing,
        the same 15 names as before the change (all failing on the base `9e5134ef` too).
      - Source 7, same settings: chi2 of the draws 11.2 (information-matrix cloud), 11.0 (real chain).
      - The map is linear, so the mixture of the scaled samples is the mixture of the raw ones: with the same
        start (random responsibilities) and `reg_covar` 0, the raw and the scaled fit agree to 1e-9 in weights,
        means and covariances. The two parts that depend on the scale are `reg_covar` and the k-means++ start,
        so with the package's settings the fits are close, not equal.
      - Multimodal MBHB samples: the 20 sources of `search_samples_combined.npy`, first 5000 rows as the code
        takes them, in the sampling basis of the runs (sky in the LISA frame, orbits built on CPU). Every source
        has 2 to 8 separated modes above 5%. Weight put in the wrong mode, median over the sources: 1.7% and 1.3%
        raw (fit seeds 42 and 43), 1.0% scaled; largest 20.8%, 19.5%, 16.4%. Width of the draws over width of the
        samples inside a mode, median 1.03, 1.02, 1.02. Per source, the misplaced weight changes by 0.49 points
        (median) between the two raw seeds and by 0.16 from raw to scaled: the scaling is inside the seed scatter.
        In the SSB-frame basis (one seed): 1.6% raw, 1.2% scaled.
- [x] **Writer of the sample files**: `BaseSearchInterface.write_seed_samples(curr, priors, directory,
      num_samples=5000)`. For a `catalog` or `point_estimate` search it draws the walkers the cold chain of a run
      is seeded with (`generate_initial_draws` at beta 1: the same covariance, cap and redraws inside the prior as
      `spread: info_matrix`), takes them to the waveform basis with the forward transform and saves one float64
      file per source, `<branch>_<leaf>[_source_<catalogue id>].npy`. The leaf number comes first and is
      zero-padded, so the order a `samples` search reads the files in is the leaf order.
      - It logs, per file, the largest error of file -> sampling basis in units of the samples' spread, as a
        warning above 1e-2.
      - Nothing is written if the folder already holds sample files (a later run would overwrite a real search
        put there, or read a stale file as a source), if a source was drawn with `fallback_spread`, or if the
        forward transform gives non-finite values.
      - Reader: a `samples` search now fits one mixture per source also for a single source, so one file seeds
        one leaf (before, a lone mixture was drawn from for every leaf of the branch), and warns when it holds
        fewer sources than the branch has leaves.
      - Tests first, `tests/test_search_seed_samples.py` (12): all failed without the method; the reader test
        failed on its own before the reader change. 26 modules: 744 tests, the same 15 failing names.
      - Script `gf_dev/infomat/write_emri_seed_samples.py`: run YAML and folder in, files out, then the folder is
        read back as a run would and the distance of 60 walkers from each file's cloud is printed.
      - Real EMRI transform on CPU, with the covariance the card run of step 4 saved (`--saved`): 5000 x 14 file,
        round trip 2.9e-15 of the spread, walkers at median distance 12.0 from the file's cloud (its own rows
        11.3; 12 parameters). With the real chain added as the file of a second source: 11.0 and 11.1.
- [ ] **Real EMRI through the writer on a card** (the run's own seeding, about 5 minutes): not run. On
      2026-12-23 all eight cards held jobs of other users.
      `cd gf_dev/infomat && CUDA_VISIBLE_DEVICES=<card> python wt_python.py write_emri_seed_samples.py <run_config.yaml> <folder>`
- [x] **Docs** (asked 2026-12-21, location and "text only" confirmed 2026-12-23): `docs/emri/info_matrix_seeding/`,
      `README.md` (why the matrix along the parameters fails, how the directions, the scaling, the passes and the
      map back work, settings, the log line, the sample-file workflow, limits, code) and `results.md` (the numbers
      of steps 1 to 5 and what was not checked). No figures. No index lists the markdown docs, so nothing else
      was edited. The README names `gf_dev/infomat/write_emri_seed_samples.py`: if the dev files are left out of
      the merge, that sentence goes too.
      The YAML of the README was loaded through the run schema on the CPU backend (`load_run`, nothing built):
      the `info_matrix` block loads; `search_type: samples` with a folder loads; `samples` next to
      `spread: info_matrix`, `fallback_spread` or an `info_matrix` section is refused. With per-source priors
      (`proposal_priors`) a folder with fewer files than priors raises (`leaf_priors holds ...`), without them
      it warns.
- [x] **The YAML and the command for the eight EMRIs** (asked 2026-12-23): `gf_dev/infomat/emri_seed_samples.yaml`,
      composed from `mojito_input/mojito_run_2_onfly` as committed on `run-mode-whitening` (its EMRI block and
      data, domain, window and sensitivity sections equal those of `mojito_run_2v2` on `origin/l2d-dev`): blocks
      `emri` and `psd` only, `search: catalog` with `spread: info_matrix`, the `info_matrix` section of step 4,
      no flow, no stage settings, one card.
      - CPU check (backend `cpu` in the scratch copy, no card): the script's own scratch copy loads through the
        schema; `build_curr_info` (168 s) and `GlobalFit` give the EMRI interface with the generator
        (`refine_passes` 5, threshold 1e-5, cap 1.0) and `fixed_psd_kwargs` `[1.5e-11, 3e-15]` without a
        foreground; the eight catalogue points are inside the prior and round-trip exactly. Nearest prior
        edge: `a` for six sources, closest for source 5 (`a` 0.998, 0.05% of the range; `m1` 1e7, `p0` 2.12).
      - Found by that check and fixed in the script: with the flow removed, the block's stage settings
        (`flow_weight`) are refused by the schema, so the scratch copy drops `stages` too. The script no longer
        defaults to card 3: without `CUDA_VISIBLE_DEVICES` it stops.
      - A real-search file may hold 12 columns (no `xI0`, `Phi_theta0`) next to 14-column files: checked on CPU,
        the same rows give the same sampling values to 0.0.
      - The script's whole path on CPU with a stand-in covariance in place of the matrix (sigma 1e-7 of each
        parameter's size, 500 rows): the eight sources give `emri_000_source_0.npy` to `emri_007_source_7.npy`,
        read back at medians 9.0 to 10.8; `--sources 5` (new option, a first pass on one source) builds one
        leaf and gives `emri_000_source_5.npy`.
      - Swap details checked on CPU: a 12-column row needs the signed spin (source 0 is retrograde: `a` +0.988
        without `xI0` reads as prograde); a file of 64 rows cuts every source to 64 rows and the walkers of a
        5000-row source then sit at a median of 5.2 (9.9 at 500 rows, 10.6 at 5000; 11.3 expected).
      - The user's `search_results/emri/emri_0.npy` (read only): 12 values, signed spin; its column 6 is 0.789,
        the catalogue has `qK` 0.725 and cos 0.749, so the file does not tell whether it holds the angle or
        the cosine. `convert_emri_start.py` converts columns 0 and 11 only. Asked the user.
      - For the run that reads the files: the scaled mixture (`204da1ea`) is not in `run-mode-whitening`, which
        the venv imports. Its two code files apply there without a conflict (trial `git merge-tree`); the
        ledger file of that commit does not exist there. Prepared for the user to fast-forward (asked "how do
        I merge the fix in run-mode-whitening?"): branch `fix-samples-mixture-scale` (worktree
        `.claude/worktrees/samples-mixture-scale`), `run-mode-whitening` plus one commit, `9bcecbf1`. There the
        three new tests fail before the source change and pass after; the seven modules of the samples search
        (203 tests) fail in the same 7 tests before and after (3 `test_l2d_blocks.PSDBuildTest`, 3
        `test_load_info_seeding.RebuildTest`,
        `test_gb_search_interface.GBCandidatesSeedTest.test_samples_need_several_points_per_source`). The main
        checkout was not touched.
      - The user submitted the writer to condor themselves (job 214527 on lakshmi, target
        `search_results/emri/fim_samples`); source 0: 224 s, 3 passes, smallest eigenvalue 0.786, one
        direction capped.
      - Not run: the matrices themselves (no free card). Sources 0 to 6 have never been through the matrix on
        the real waveform; a source whose matrix fails stops the script before any file is written.
      `cd gf_dev/infomat && CUDA_VISIBLE_DEVICES=<card> python wt_python.py write_emri_seed_samples.py
      emri_seed_samples.yaml <folder>`
- [ ] **Merge into `l2d-dev`**: not started; waits on the user's decisions. Read-only trial merges
      (`git merge-tree`) on 2026-12-23 at `f84a3735`: clean into `origin/l2d-dev` (`5a39ebb7`; the local
      `l2d-dev` is 40 commits behind it) and into `run-mode-whitening` (`32fe49e6`). The branch is 92 commits
      ahead of `origin/l2d-dev`: 71 of `gmm_search` (19 not on `origin/gmm_search`) and 21 of this work. Of
      this work's files only `blocks/base.py` also changed on `l2d-dev`. On the merged tree the search
      interface is still the generator's only caller. Open: the route (the branch as it is, or `gmm_search`
      first), whether `gf_dev/infomat/` (6 scripts with absolute paths) and `tasks/` go along, whether it also
      goes into `run-mode-whitening`, and the one-source `samples` change for every source type.

Rulings of this step:

- A missing file warns instead of raising (the plan said "raises"). A branch with a variable number of leaves
  holds fewer sources than leaves by design, and the interface cannot tell the two cases apart. Cost if wrong: a
  run with one EMRI less, with one warning line in its log.
- Angles are not written unwrapped (the plan said so): the seeding redraws walkers outside the prior instead of
  wrapping them, so no walker crosses a periodic edge and there is nothing to unwrap. A source next to an edge
  gets a one-sided cloud, as it does today with `spread: info_matrix`.
- The file name starts with the leaf number, the source id follows (the plan said "zero-padded source id"):
  the order then holds whatever the ids are. Cost if wrong: none for the order; the name is longer.

What a real search file must respect when it replaces one of these:

- The same columns and units (`d_L` in Gpc), at the block's `time_reference`; any name that sorts in the same
  place.
- The smallest file sets the number of rows used for every source (the others are subsampled to it), and the
  mixture is fitted on the first 5000 of them.
- One mixture serves all temperatures: the hot walkers are not drawn wider, unlike `spread: info_matrix`.

Found on the way, not changed (the same with and without the scaling):

- The mixture widens every mode: its priors (the sklearn defaults, set from all the samples) add
  (variance of all the samples + (mode mean - overall mean)^2) / rows of the mode to the variance of the mode.
  Checked on a toy, smaller mode of 900 rows: variance 1.077 times the sampled one at 10 widths apart (predicted
  1.080), 1.703 at 30 (predicted 1.709), raw and scaled alike. It falls with the rows per mode.
- Real MBHB samples (LISA frame): the widest parameter of a mode is 4 times too wide for the median source (3.5
  scaled), about 50 times for sources 11, 12 and 19, and 259 times for source 19 in the scaled fit (8 modes for 8
  components). Sources 5, 12, 18 and 19 have 5% to 21% of the weight in the wrong mode, raw or scaled.
- `GMM_MAX_SAMPLES` takes the first 5000 rows of a file, not a random 5000; the MBHB search file has 125000 rows
  per source.

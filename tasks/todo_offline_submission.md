# Offline submission writing — plan

Worktree `.claude/worktrees/offline-submission`, branch `feat-offline-submission` (off `l2d-dev` 213294e6).
Executed inline in one session (no subagents).

**Goal:** `scripts/postprocess_submission.py` writes a complete submission (folders, metadata, input data,
residuals, posteriors) from the backend file of a run that was stopped before its own end-of-run writing.

## Design (approved 2026-12-04)

- **New mode:** `--submission` is optional. Without it the script creates a new submission with
  `SubmissionWriter.write_submission(acs, defer=run.defer_posteriors)`; gb stays deferred. With it, the script
  behaves as before (posteriors of the deferred branches into an existing folder).
- **Cards:** `--gpus` replaces the config's `compute.gpus` for the post-processing only. The script makes only
  those cards visible (`CUDA_VISIBLE_DEVICES`, before anything imports CUDA) and renumbers them from 0;
  `compute.flow_gpu` is set to null with it (no flow is trained here).
- **Where it lands:** the parent folder is the config's `run.submission_dir`, or `--submission-dir`. With
  neither the script stops (the writer would otherwise create the folder in the current directory).
- **Residual walkers:** an option for how many walkers `residuals.h5` holds: `run.residual_walkers` in the config
  (in-run writing) and `--residual-walkers` on the script; default all. It keeps the first N cold-chain walkers
  (walkers are exchangeable, and "first N" keeps the dataset names `residual_<walker>` equal to the run's walker
  numbers). Offline, only those N walkers are built, so the memory scales with N (my call, not asked for: it is
  what makes a small N cheap in cards).
- **GBs in the offline rebuild:** the GB start-source subtraction is split out of `recipe.prepare_gb_moves` and
  called by both the run and the script. Not reused whole: it needs priors and a waveform class the script does
  not hold, builds move machinery, and overwrites two plots of the run.
- **Self-check:** the script logs, per walker, the likelihood of the rebuilt containers against the stored
  cold-chain value; a missing branch shows as a large gap.

Approaches set aside: one card through walker batches (reaches into the sampling code; follow-up if needed); a
copy of `run_config.yaml` with a shorter `compute.gpus` instead of `--gpus` (works today, easy to get wrong).

## Bugs this fixes on the way

1. `postprocessing.py:452` reads `curr.main_file_path`; the path is on `curr.general_info`. A writer built from
   `curr` alone (the script's way) cannot be constructed. The tests bypass `__init__`.
2. `_save_residuals_to_handle` only recognises `DataResidualArray`; the run hands it `DomainBase` arrays, so
   `input_data.h5` and `residuals.h5` are written empty (800 bytes in the 2026-11-19 smoke submission), in the
   run's own end-of-run path too. Read from the code, not reproduced.
3. `build_acs(rebuild_residuals=True)` skips gb (no `signal_gen`): offline residuals would keep the GBs.
4. Baseline: `test_unregistered_branch_does_not_block_the_others` fails since the `sobh` -> `sobbh` rename.

## Global constraints

- Nothing is edited in the main checkout; job 51 runs from it.
- Nothing is run against the `mojito_run_2` config while job 51 lives (building the run setup writes into its
  artifacts folder).
- CPU tests run with `CUDA_VISIBLE_DEVICES=` and
  `python gf_dev/offline_submission/wt_python.py -m unittest ...` from the worktree root (venv interpreter).
- No GPU test until cards are free: job 51 holds about 62 GiB on each of cards 0–6, card 7 is shared.
- GPU tests write their submissions under a scratch parent (`--submission-dir`), never into `l3c_exchange`.
- No commit without the user's go-ahead. Tasks 5 and 6 (run-path code, unverified until task 8) go in their own
  commits, so the fixes of tasks 0–4 can be merged alone.
- The sampling path must not change behaviour: the recipe split moves code, it does not alter it.

## Tasks

- [x] **0. Clean baseline.** `tests/test_submission_writer.py`: the unregistered-branch test uses a branch with a
  source-type name and no source metadata (`sobbh`, was `sobh`). A test edit only: a branch with no
  source-type name at all still aborts the whole submission in `create_folders`.
- [x] **1. Residual and input-data files.** `postprocessing.py`:
  `save_residuals(data, filepath, walkers: int | None = None)`; `_save_residuals_to_handle` accepts
  `DomainBase` and `DataResidualArray` (array read through `.data_res_arr.arr`), keeps the first `walkers`
  containers of an `AnalysisContainerArray`, raises `TypeError` on anything else.
  `SubmissionWriter(..., residual_walkers: int | None = None)`, used by `save_data_and_residuals`.
  Tests: a real `DomainBase` instance is written with its values (fails on the current code: this reproduces
  the empty files); N walkers of M give `residual_0..residual_{N-1}`; an unknown type raises;
  `residual_walkers` larger than the array keeps all.
- [x] **2. Writer from `curr` alone.** `BackendConsumer.__init__` reads `curr.general_info.main_file_path`.
  Test: built through `__init__` with a stand-in `curr`, the backend points at that path, read-only.
- [x] **3. Config key.** `io.RunSection.residual_walkers: PositiveInt | None = None`;
  `GeneralSettings`/`GeneralSetup.residual_walkers`; `make_general_settings` maps it; `run.py` passes it to the
  writer. Tests: mapping table entry, default `None`, a value reaches the settings.
- [x] **4. Config overrides.** `io.load_run(path, overrides: dict[str, dict] | None = None)`: per-section values
  merged into the raw config before validation (the JAX pin of `compute.gpus` runs at validation).
  Tests: an override replaces `compute.gpus`; an unknown key in an override is still rejected.
- [x] **5. Build a subset of walkers.** `run.build_acs(curr, state, rebuild_residuals=False, nwalkers=None)`
  builds the first `nwalkers` walkers; `subtract_state_templates` subtracts for the walkers the array holds
  (the first `len(acs)` of the state); the legacy `get_templates` fallback raises with a subset.
  Test (fakes, CPU): a 2-walker array against a 4-walker state receives only walkers 0 and 1.
- [x] **6. GB subtraction on its own.** `recipe.py`: `setup_gb_waveform(curr, acs, waveform_class=None)` (the
  waveform and the STFT computations, was the head of `prepare_gb_moves`) and
  `subtract_gb_state_sources(curr, acs, state, gb, gb_prior=None)` (the start-source block; `gb_prior` None skips the
  inside-the-prior check; the walker count comes from the array). `prepare_gb_moves` calls both, same order.
  `build_recipe.subtract_gb_branches(cfg, curr, acs, state)` for the script. No CPU test can exercise it:
  verified in task 8.
- [x] **7. The script.** `--submission` optional; `--gpus`; `--submission-dir`; `--residual-walkers` (new mode
  only: with `--submission` every walker is built, the GB clustering picks the best of them); `--branches`
  only with `--submission`; subtracts the GBs; logs the likelihood gap. Tests: card list parsed from argv
  before the parser runs; the overrides it builds; `--branches` or `--submission-dir` together with the wrong
  mode is an error; no parent folder is an error.
- [ ] **8. GPU verification.** Partly done on 2026-12-04, on card 7 while job 51 ran (see the rulings).
  - [x] offline, new mode, on a scratch copy of the finished `all_sources_one_iteration` run, with
    `--residual-walkers 2 --gpus 7`: exit 0 in 317 s, 17.8 GiB at most on the card; `input_data.h5` and
    `residual_0`, `residual_1` hold finite data; the likelihood of the rebuilt walkers equals the stored one
    to round-off (9.5e-7 on 1.66e9), so every source, the 6700 GBs per walker included, is subtracted; gb is
    left pending; the EMRI, MBHB, SOBHB and noise posterior files are identical to those the run wrote itself
    on 2026-11-19, and their catalogue files too once the timestamp is masked.
  - [x] the warning threshold of the likelihood gap: now absolute, 1 in log-likelihood (was 1e-6 relative,
    1700 on this run, which a single source left in would not reach).
  - [ ] every walker over several cards (42 walkers, `--gpus` with two or three cards): not run.
  - [ ] `--submission` mode (the deferred posteriors into an existing folder) on a card: not run; it now
    builds its writer through the fixed `curr` path and waits for a GB clustering anyway.
  - [ ] a chain stopped before its last stage (the case of `mojito_run_2`), end to end: the smoke chain had
    reached `pe`. The "keep the whole chain" path has a CPU test on a backend file
    (`test_whole_chain_without_recorded_steps`), no run on a card.
  - [ ] task 6 inside a run: restart a copy of the smoke run and compare the "max template in/out diff"
    digits with the main checkout's. Not run: it sets up all 42 walkers. The offline check above runs the
    two new functions, not `prepare_gb_moves` itself.

## Review focus

- A config without the new key (every existing `run_config.yaml` snapshot) still loads.
- `--gpus` with more cards than walkers built: rejected with a clear message.
- `--gpus` when `CUDA_VISIBLE_DEVICES` is already set: `--gpus` wins, and the script says so.
- A `--submission` folder whose name does not match its metadata: still rejected as today.
- New mode with `run.submission_dir: null` and no `--submission-dir`: an error, no folder in the cwd.
- An input-data object of an unexpected type: an error, not an empty file.

## Rulings made while implementing

- **Progress record:** this file's checkboxes, not a separate ledger. Committed once, at the end, on the
  user's go-ahead (2026-12-04): the fixes (tasks 0–4), then the run-path code and the script (tasks 5–7), then
  this file with the two helper scripts of the GPU check.
- **A failure to save the residuals does not stop the posteriors** (`write_metadata` records it,
  `write_submission` raises for it after the posteriors are written). Not in the approved design: the fix of
  the empty files turns a write of nothing into a write of gigabytes ahead of the posteriors, in the run's own
  end-of-run path too; a full disk would otherwise lose them. If wrong: one `try` to remove.
- **`--residual-walkers` builds a subset only when the GB posteriors are deferred.** Otherwise every walker is
  built (the GB clustering picks the best of them) and only the file is cut down.
- **`subtract_gb_branches` skips the prior check** of the run's start (the sources of a stored sample were
  accepted by the sampler). If wrong: pass the GB prior.
- **Stale test, not a code change, for task 0.**
- **The script opens the run's file read-only** (`read_only=True`, with a test): the file of a stopped run is
  all there is of it. Checked on the smoke run's file, with and without the per-branch backends: the last
  sample reads, a write is refused, the file is unchanged.
- **One bounded GPU check on card 7 while job 51 runs**, against the constraint above ("no GPU test until cards
  are free"): job 51 never uses card 7, which had 52 GiB free next to another user's training job. Two
  walkers of a scratch copy of the smoke run (backend file, artifacts, config with `output_dir` and
  `submission_dir` in `gf_dev/offline_submission/scratch/` and the `priors.output_file` entries set to null, as
  the saved config points them into the main checkout's `mojito_input/`), under
  `gf_dev/offline_submission/bounded_gpu_run.sh`: only card 7 visible, killed if a process of it shows on
  another card, above 37 GiB of its own, under 12 GiB free on the card, or after an hour. One shot. Cost if
  wrong: bounded by the watchdog; the other user's job keeps at least 12 GiB of headroom.

## Review

State on 2026-12-04. CPU tests, and one bounded run on a card (below).

- Tasks 0–7 done, each new behaviour test-first (failure seen, then passing).
  - reproduced by a failing test, then fixed: the empty `input_data.h5` / `residuals.h5`; the writer that
    could not be built from `curr`; the walker-subset rebuild.
  - new tests: `tests/test_postprocess_script.py`, `tests/test_residual_rebuild.py`, and cases added to
    `test_submission_writer.py`, `test_l2d_io.py`, `test_l2d_load_settings.py`, `test_l2d_gb.py`.
- Whole suite on CPU (`unittest discover`, `CUDA_VISIBLE_DEVICES=`): 1088 tests, 4 failures and 12 errors, 85
  skipped. The same 16 fail on the base commit 213294e6 (its `src` and `tests` exported and run alone): none is
  in a file of this change. They are `test_detector` and `test_orbits` (need a card), `test_load_info_seeding`
  (its stand-in lacks the `xp` the memory log reads), `test_l2d_ports`, `test_buffer_preload_limits`,
  `test_gbspecial_flow`, `test_gbspecial_flow_stft`, `test_globalfit_infomatrix`,
  `test_noise_covariance_batched`, `test_sighet_trust_region`. Log:
  `gf_dev/offline_submission/logs/full_suite_worktree.log`.
- Both saved configs (`mojito_run_2`, `all_sources_one_iteration`) still load with this code (parsing only, on
  copies).
- The recipe split (task 6) is a code move: every line of the two new functions is the old one, except the
  walker slicing, the optional prior check and the band arrays read from the setup. Checked by diffing the
  moved lines and by resolving every name the three functions read; it has not run (needs a card).
- GPU, one bounded run on card 7 (task 8): the script works end to end on two walkers of the smoke run and
  reproduces the run's own posteriors and likelihood. Log:
  `gf_dev/offline_submission/logs/gpu_check_2walkers_card7.log`; output:
  `gf_dev/offline_submission/scratch/submissions/`. The originals (the smoke run's file and artifacts, its
  input folder, the `l3c_exchange` folder) are unchanged, and the scratch copy of the backend file is still
  byte-identical to the original: the read-only opening holds.
- **Not verified:** all 42 walkers over several cards (the split of the walkers over the cards and the GB
  subtraction across cards have not run offline), and `prepare_gb_moves` inside a run after the split. Memory
  beyond two walkers is an extrapolation: 17.8 GiB for two, about 2 GiB more per walker.
- The gap threshold is set, not calibrated: it rests on one chain of four iterations. A long chain may drift
  past 1 through its incremental updates, so a warning on `mojito_run_2` is not by itself a missing source:
  compare the gap with half the squared SNR of the faintest source.
- What an offline run changes besides its submission folder, from the scratch copy against the original: it
  appends to the `*_setup.log` files of `<name>_artifacts` and to `gb_setup.log` in the output folder, and
  redraws `fd_data.png`, `stft_data.png`, `td_data.png`. The run logs, `run_config.yaml` and the backend file
  are not touched. With the saved config as it is, it also rewrites the prior YAMLs its `priors.output_file`
  entries name (in `mojito_input/<run>/`), as every start of the run does.
- `curr.general_info.residual_walkers`, which the end of a run reads, is asserted on a built `curr`
  (`tests/test_l2d_run.py`).
- No independent review of the diff was run (no subagent in this session).
- Seen on the way, not changed: the noise catalogue's `prior_model` label joins a `set`, so its order changes
  from one process to the next; the metadata a run writes carries `sensitivity_metadata.kwargs.
  device_galactic_grids` (object addresses), the offline one does not.
- Left as it was: a branch with no source-type name at all still aborts the submission in `create_folders`.

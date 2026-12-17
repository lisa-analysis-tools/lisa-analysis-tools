# Branch order in the stock recipe + MBHB phase at any time

Plan: `~/.claude/plans/lazy-giggling-breeze.md` (approved 2026-12-16).

- [x] `StockRecipe(branch_order=...)`: default mbh, gb, emri, sobbh, psd; validated at construction; `add_steps`
      orders the moves once (listed first, the rest after in config order)
- [x] `StockRecipeTest`: update the order-dependent expectations; add default / custom / partial / invalid tests;
      load-time rejection in `RecipeSchemaTest`
- [x] docs: `branch_order` in `docs/globalfit/recipe_stages/README.md`
- [x] `sources/utils.py::mbhb_phase_at_time` (phentax internals, lazy imports, cached jit(vmap))
- [x] `tests/test_mbhb_phase.py`: strain equality through `PhenomTHMWaveformBase.get_reference_quantities` in
      both modes, HM on; round trip; broadcasting
- [x] verify: per-file test runs through the finder wrapper (worktree `lisatools`), baseline comparison, real
      folder `load_run` with a good and a misspelled `branch_order`
- [x] commit + push branch

## Review

- **Order:** `StockRecipe.add_steps` orders the moves once (`StockRecipe.ordered`).
  - The search list, `JointPEMoves` and `attribute_targets` all follow that order.
  - The state and backend keep the file-name order.
  - The engine runs eryn with `track_moves=False`, so `branch_order` may change on a restart. A resumed run
    without it takes the default.
- **Tests updated for the new default (mbh before gb):**
  - `test_l2d_recipe` (alternating, several-blocks);
  - `test_l2d_stages::test_turns_and_settings_together`.
  - Each l2d file was run per file, baseline (main checkout) vs worktree.
  - The 10 pre-existing failures are identical on both sides: `make_betas` TypeError in blocks/gb/galfor, and
    ports dry runs.
- **Real folder:** a copy of `mojito_input/mbh_gmm_search`.
  - With `branch_order: [psd, mbh]` it loads.
  - With `[psd, mbhb]` it fails at load with "['mbhb'] are not block types".
- **Phase:** through `PhenomTHMWaveformBase.get_reference_quantities`, both conventions, HM on.
  - The mapped phase gives strain rel. diff 4e-15 – 4e-13 over 3 sources.
  - The control (old phase kept) and a flipped sign both give O(1).
  - 1e5 samples take 0.02 s after compile (CPU).
- `test_mbhb_phase` pins its numerics to JAX's CPU device (lesson 2026-12-02: no work on shared cards).
- **Time frame of `merger_time`:** it is the waveform's value, the `t_c` the prior's transform outputs (SSB).
  - With `frame: ssb` priors that is the raw chain column.
  - With `frame: lisa` priors (`gmm_search` 8d9abda4) the raw column is LISA-frame and only the transform output is
    SSB.
  - The docstring says so.

## Follow-up (2026-12-17): the MBHB phase at t_init in the postprocessing
- [x] `PhenomTHMWaveformBase.phase_at_coalescence(kwargs)`: the one gate (missing kwargs take the class default)
- [x] `SubmissionWriter._mbh_output_corrections`: coalescence phase to the phase at `t_init` (`mbhb_phase_at_time`),
      write-only, NaN samples kept, one call per leaf
- [x] `MBHBlock.metadata_comment`: says the written phase is at `t_init` for coalescence-phase runs
- [x] tests: strain through the written phase, no-op cases, gate defaults, block comment
- [x] trial merge with `gmm_search` (LISA-frame sampling) and the touched tests on the merged tree

Review:
- `coalescence_time` reaches the corrections as the prior's transform output, in both prior frames.
  - It is SSB, seconds from `t_init`: with `frame: lisa`, ereborpriors' `from_lisa_frame` is part of that
    transform.
- The target epoch is `t_init` (`waveform_t0`), what `use_coalescence_time: false` runs write.
- `test_submission_writer::test_unregistered_branch_does_not_block_the_others` fails before and after
  (`KeyError: 'sobh'`), so it is pre-existing.

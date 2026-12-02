# Multi-mode walker seeding Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans (recommended: the user's standing rule is no subagents unless asked) or superpowers:subagent-driven-development to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Let a `point_estimate` search seed each source's walkers around several points (the modes of its
posterior, 1 to 8 for an MBHB) instead of one, with the covariance of each mode built as today (numeric spread
or information matrix).

**Architecture:** The existing "samples" axis of the search array is read as the modes axis:
`(num_leaves, num_modes, num_dim)`, padded with NaN rows where a source has fewer modes. Each walker is assigned
to one mode by a shuffled even split per (temperature, leaf) and drawn from the normal of that mode with the
existing prior-resample loop. The modes axis ends inside `generate_initial_draws`; its output stays
`(num_temps, num_walkers, num_leaves, num_dim)`, so `populate_state`, `subset_inds`, `leaf_priors` and the GB
override are untouched. No mixture object is built (seeding only).

**Tech Stack:** numpy, `unittest`, pydantic (the YAML spec). The logic is all in
`src/lisatools/globalfit/searches.py`; `src/lisatools/globalfit/stock/l2d/blocks/base.py` only passes the new
flag from the YAML `search:` block to the interface.

**Spec:** the design agreed in conversation on 2026-12-02 (no separate design file); this plan restates every
decision it relies on.

## Global Constraints

- Worktree `.claude/worktrees/gmm-mode-seeding`, branch `feat-gmm-mode-seeding` (off `gmm_search` @ `52904662`).
  Never edit the main checkout.
- Run tests from the worktree root with the worktree launcher (the shared venv otherwise imports the main
  checkout): `PY="/data/asantini/globalfit/erebor_org_setup/.venv/bin/python gf_dev/infomat/wt_python.py"`,
  then `$PY -m unittest tests.test_search_multimodal -v`. The launcher is already copied in (untracked; do not
  commit it).
- Every commit step adds only the files its task names (`git add <those paths>`), never `git add -A`: the
  launcher and the Task 7 script stay untracked.
- Baseline before any change: `tests.test_search_info_matrix`, `tests.test_gb_search_interface`,
  `tests.test_load_info_seeding` = 57 tests, 54 pass, 3 errors in `RebuildTest`
  (`'FakeACS' object has no attribute 'xp'`), pre-existing and out of scope. The same 54 must still pass.
- With `multimodal=False` (the default) every existing path is unchanged, including the random stream:
  no extra `np.random` call may be made when a leaf has one mode.
- Write "information matrix" / `info_matrix`, never "Fisher".
- No `sklearn` import in `searches.py`.
- The user's uncommitted diff in the main checkout (`build_gmm`, `max_num_modes`, the 1-D -> 4-D reshape, the
  sklearn import) is superseded by this plan and is not copied into the worktree. Its one harmless hunk
  (`...` in `stack_sources`) is not needed either.

## Decisions (mine unless marked; change before execution if wrong)

1. **Flag name `multimodal: bool = False`** on `BaseSearchInterface.__init__`, replacing the uncommitted
   `build_gmm` (nothing is "built"). Only valid with `search_type="point_estimate"`.
2. **File layout** follows the existing shape rules, with "samples" read as "modes": a directory holds one file
   per source, 2-D `(num_modes, num_dim)` or 1-D `(num_dim,)`; a single file holds all sources, 3-D
   `(num_leaves, num_modes, num_dim)` with all-NaN rows as padding, or 2-D `(num_leaves, num_dim)`.
3. **Padding is the only record of the mode count**: a mode is a row with every entry finite. A row with some
   but not all entries NaN is an error; so is a leaf with no finite row. No `max_num_modes` attribute.
4. **Equal weights** (the search files carry no per-mode likelihood). Agreed with the user.
5. **Shuffled even split** per (temperature, leaf). Agreed with the user. Fewer walkers than modes: warn, the
   modes left out are random.
6. **Covariance forms with modes**: numeric spread -> one per leaf, `(num_leaves, num_dim, num_dim)`, shared by
   the leaf's modes and divided by beta as today; `"info_matrix"` -> one per temperature, leaf and mode,
   `(num_temps, num_leaves, num_modes, num_dim, num_dim)`, used as it is.
7. **Information-matrix derivative steps are re-estimated at every mode.** The generator caches steps per
   `leaf` key and the key must stay the source index (per-leaf priors are indexed by it), so the cache of the
   leaf is dropped (`info_matrix_gen.clear(leaf)`) before each mode after the first. Cost: 75 step estimates
   instead of 20 for the current MBH candidates. **Open to the user:** reuse the first mode's steps instead
   (cheaper). Whether the steps really differ between the modes of a source has not been measured; Task 7
   Step 4 measures it, and the decision can be revisited on that number.
8. **Directory order stays `sorted(os.listdir)`** (lexicographic: `candidate_0_18`, `candidate_10_3`, ...).
   Out of scope; noted because leaf `k` is not candidate `k`.

## Review Focus

1. A partially-NaN row (a corrupted mode) must raise naming the leaf and row, not seed NaN walkers. -> Task 1.
2. NaN padding must never reach the inverse transform (the MBH transform is not NaN-safe by contract). -> Task 1.
3. Fewer walkers than modes must warn and still fill every walker. -> Task 4.
4. A mode on a prior edge: its walkers are redrawn from the same mode, never moved to another. -> Task 4.
5. `multimodal=False` with a multi-row per-source file must still raise, and the message must name the flag.
   -> Task 5.

---

### Task 1: Flag, validation and NaN-padded reading

**Files:**
- Modify: `src/lisatools/globalfit/searches.py` (`__init__` ~75-142, `validate_search_type` ~219-263,
  `read_samples_from_file` ~320-432)
- Create: `tests/test_search_multimodal.py`

**Interfaces:**
- Produces: `BaseSearchInterface(..., multimodal: bool = False)`, attribute `self.multimodal`.
- Produces: `read_samples_from_file(curr)` returns `(num_leaves, max_modes, num_dim)` in the sampling basis,
  NaN rows as padding, when `self.multimodal`; unchanged otherwise.
- Produces: `BaseSearchInterface.mode_mask(points: np.ndarray) -> np.ndarray`, static; `points` is
  `(num_leaves, num_modes, num_dim)`, the result is boolean `(num_leaves, num_modes)`, True where the row is
  all finite. Raises `ValueError` for a row that is partly NaN (message names leaf and row) and for a leaf with
  no mode.

- [ ] **Step 1: Write the failing tests** in `tests/test_search_multimodal.py`. Reuse the toy fixtures by
  import: `from tests.test_search_info_matrix import SearchInfoMatrixCase, BRANCH, NDIM, POINTS`. Module data:

```python
# two leaves in the toy basis (amp, phi): 3 modes and 2 modes
MODES = [np.array([[1.5, 0.4], [1.5, 3.5], [1.6, 5.0]]), np.array([[2.2, 1.0], [2.2, 4.1]])]

class MultimodalCase(SearchInfoMatrixCase):
    def write_directory(self):   # one file per leaf -> returns the directory path
    def write_single_file(self): # (2, 3, 2) array, leaf 1 padded with one NaN row -> returns the file path
```

  Tests (class `ReadTest(MultimodalCase)`):
  - `test_directory_is_padded_not_subsampled`: result shape `(2, 3, NDIM)`; `result[0]` equals `MODES[0]`;
    `result[1, :2]` equals `MODES[1]`; `np.isnan(result[1, 2]).all()`.
  - `test_single_file_with_nan_padding`: same assertions from `write_single_file()`.
  - `test_one_d_file_is_one_mode`: a directory with a 1-D file gives shape `(1, 1, NDIM)`.
  - `test_padding_does_not_reach_the_transform`: interface built with a transform whose
    `both_inverse_transforms` asserts `np.isfinite(params).all()`; reading `write_single_file()` succeeds.
  - `test_mode_mask`: `mode_mask` of the padded array is `[[True, True, True], [True, True, False]]`.
  - `test_partly_nan_row_is_refused`: `assertRaisesRegex(ValueError, "leaf 1.*row 1")`.
  - `test_leaf_without_modes_is_refused`: an all-NaN leaf raises `ValueError`.
  - `test_multimodal_needs_point_estimate`: `multimodal=True`, `spread=0.1` (numeric, so that only the flag
    can be refused) with `search_type` `"samples"` or `"catalog"` raises `ValueError` matching `"multimodal"`.
  - `test_without_the_flag_sources_are_still_subsampled`: `search_type="samples"`, `spread=None`,
    `multimodal=False` on
    `write_directory()` gives shape `(2, 2, NDIM)` (today's behaviour).

- [ ] **Step 2: Run** `$PY -m unittest tests.test_search_multimodal -v` — expected: errors,
  `unexpected keyword argument 'multimodal'`.

- [ ] **Step 3: Implement.**
  - `__init__`: add `multimodal` after `spread`, store it, document it in the docstring (decisions 1-3).
  - `validate_search_type`: `multimodal` with a `search_type` other than `"point_estimate"` -> `ValueError`.
  - `stack_sources`: when `self.multimodal`, pad every source along axis 1 to the largest count with NaN
    instead of subsampling; no warning.
  - `read_from_one_file`: when `self.multimodal`, inverse-transform only the rows that are all finite and
    leave the others NaN (so padding in a single file never reaches the transform).
  - `mode_mask` as specified above.
  - Update the `read_samples_from_file` docstring (the modes reading of the shape rules, decision 2).

- [ ] **Step 4: Run** `$PY -m unittest tests.test_search_multimodal tests.test_search_info_matrix tests.test_gb_search_interface -v`
  — expected: all pass.

- [ ] **Step 5: Commit** `src/lisatools/globalfit/searches.py` and `tests/test_search_multimodal.py` only:
  `feat(searches): read multi-mode point estimates as NaN-padded (leaves, modes, ndim)`.

### Task 2: Walker-to-mode assignment

**Files:**
- Modify: `src/lisatools/globalfit/searches.py` (new static method next to `draw_from_point_value`)
- Test: `tests/test_search_multimodal.py`

**Interfaces:**
- Produces: `BaseSearchInterface.assign_walkers_to_modes(num_walkers: int, num_modes: int) -> np.ndarray`,
  static; integer labels of shape `(num_walkers,)` in `[0, num_modes)`. Uses the `np.random` module state, as
  the rest of the file does. With `num_modes == 1` it returns zeros **without any `np.random` call**.

- [ ] **Step 1: Write the failing tests** (class `AssignmentTest(unittest.TestCase)`):
  - `test_even_split`: `(24, 8)` -> `np.bincount(labels, minlength=8)` is all 3.
  - `test_remainder_goes_to_distinct_modes`: `(20, 8)` -> sorted counts are `[2, 2, 2, 2, 3, 3, 3, 3]`.
  - `test_which_modes_get_the_extra_is_random`: over seeds 0..49 with `(20, 8)`, every mode has count 3 at
    least once.
  - `test_labels_are_shuffled_over_walkers`: with `(24, 8)`, two different seeds give different label arrays.
  - `test_fewer_walkers_than_modes`: `(3, 8)` -> 3 distinct labels.
  - `test_one_mode_leaves_the_random_stream_alone`: seed, call `(10, 1)`, then `np.random.rand()` equals the
    value obtained after seeding alone; labels are all 0.

- [ ] **Step 2: Run** — expected: `AttributeError: ... has no attribute 'assign_walkers_to_modes'`.

- [ ] **Step 3: Implement.** The algorithm (two shuffles, so both the modes receiving the extra walkers and
  the walkers of each mode are random):

```python
if num_modes == 1:
    return np.zeros(num_walkers, dtype=int)
labels = np.random.permutation(num_modes)[np.arange(num_walkers) % num_modes]
return np.random.permutation(labels)
```

- [ ] **Step 4: Run** `$PY -m unittest tests.test_search_multimodal.AssignmentTest -v` — expected: pass.

- [ ] **Step 5: Commit** `src/lisatools/globalfit/searches.py` and `tests/test_search_multimodal.py` only:
  `feat(searches): shuffled even split of walkers over modes`.

### Task 3: Covariances per mode

**Files:**
- Modify: `src/lisatools/globalfit/searches.py` (`info_matrix_covariances` ~492-610,
  `covariances_from_spread` ~612-619)
- Test: `tests/test_search_multimodal.py`

**Interfaces:**
- Consumes: `mode_mask` (Task 1).
- Produces: `covariances_from_spread(curr, starting_points, betas)` accepts `starting_points` of shape
  `(num_leaves, num_dim)` (unchanged results) or `(num_leaves, num_modes, num_dim)`. For the 3-D form it
  returns `(num_leaves, num_dim, num_dim)` for a numeric spread and
  `(num_temps, num_leaves, num_modes, num_dim, num_dim)` for `"info_matrix"`, NaN at padding.
- Produces: `info_matrix_covariances(curr, starting_points, betas)` with the same two input forms.
  `self.fallback_leaves` holds leaf indices for 2-D input (unchanged) and `(leaf, mode)` tuples for 3-D input.

- [ ] **Step 1: Write the failing tests** (class `CovarianceTest(MultimodalCase)`, points = the padded
  `(2, 3, NDIM)` array, `betas = [1.0, 0.25]`):
  - `test_numeric_spread_is_one_per_leaf`: `spread=0.1` -> shape `(2, NDIM, NDIM)`, each `0.01 * eye`.
  - `test_info_matrix_shape_and_padding`: shape `(2, 2, 3, NDIM, NDIM)`; `covs[:, 1, 2]` is all NaN; every
    other entry finite.
  - `test_each_mode_equals_the_single_point_call`: `covs[:, 0, 1]` equals
    `info_matrix_covariances(curr, MODES[0][1][None], betas)[:, 0]` from a fresh interface and generator
    (`np.testing.assert_allclose`, rtol 1e-12).
  - `test_one_generator_call_per_mode_with_the_source_index`: the `RecordingGenerator` saw 5 calls, with
    `leaf` values `[0, 0, 0, 1, 1]`.
  - `test_steps_are_estimated_at_every_mode`: `mock.patch.object(self.gen, "clear", wraps=self.gen.clear)`;
    called with `0` twice and `1` once (before each mode after the first of a leaf); never with no argument.
  - `test_a_failing_mode_takes_the_fallback`: generator failing at one point (as
    `test_a_failing_source_takes_the_fallback_spread` does), `fallback_spread=0.05` ->
    `fallback_leaves == [(0, 1)]`, that entry equals `0.0025 * eye / beta` per temperature, the others are
    the information-matrix ones.
  - `test_two_d_input_is_unchanged`: `info_matrix_covariances(curr, POINTS, betas)` has shape
    `(2, 2, NDIM, NDIM)`, `fallback_leaves == []`, and `clear` is never called.

- [ ] **Step 2: Run** — expected: failures (`too many values to unpack` on the 3-D points).

- [ ] **Step 3: Implement.** Move the body of the per-leaf loop of `info_matrix_covariances` (generator call,
  failure/fallback handling, log line) into a private method called once per point with the source index;
  the public method loops over leaves for 2-D input exactly as today and over the True entries of
  `mode_mask` for 3-D input, calling `info_matrix_gen.clear(leaf)` before every mode but the leaf's first
  (decision 7). The failure message and log line of a multi-mode source also name the mode.
  `covariances_from_spread`: numeric branch takes `(starting_points.shape[0], starting_points.shape[-1])`.
  Update both docstrings.

- [ ] **Step 4: Run** `$PY -m unittest tests.test_search_multimodal tests.test_search_info_matrix -v` —
  expected: all pass (the existing `CovariancesTest` pins the unchanged 2-D behaviour).

- [ ] **Step 5: Commit** `src/lisatools/globalfit/searches.py` and `tests/test_search_multimodal.py` only:
  `feat(searches): information-matrix and numeric covariances per mode`.

### Task 4: Drawing around the modes

**Files:**
- Modify: `src/lisatools/globalfit/searches.py` (`draw_from_point_value` ~631-739)
- Test: `tests/test_search_multimodal.py`

**Interfaces:**
- Consumes: `mode_mask` (Task 1), `assign_walkers_to_modes` (Task 2), covariance forms (Task 3).
- Produces: `draw_from_point_value(starting_points, covariances, num_walkers, priors, betas=None,
  max_resample_tries=50)` accepts `starting_points` 2-D (today's contract, unchanged) or 3-D
  `(num_leaves, num_modes, num_dim)` with NaN padding. With 3-D points, `covariances` is
  `(num_leaves, num_dim, num_dim)` (divided by beta) or
  `(num_temps, num_leaves, num_modes, num_dim, num_dim)` (used as it is); any other shape raises `ValueError`
  stating both accepted shapes. Return shape unchanged: `(num_temps, num_walkers, num_leaves, num_dim)`.
- Produces: `self.resample_passes[t, leaf]` = the largest number of passes over the leaf's modes.
- Produces: `self.mode_labels`, integer `(num_temps, num_walkers, num_leaves)`, the mode each walker was
  drawn from at the last call (all 0 for 2-D points); a diagnostic, and what the tests read.

- [ ] **Step 1: Write the failing tests** (class `DrawTest(MultimodalCase)`; tight covariance `1e-8 * eye`
  per leaf, 12 walkers, `betas=[1.0, 1.0]` unless stated; nearest mode of a draw = argmin of the distance to
  the leaf's finite modes):
  - `test_every_walker_sits_on_its_mode`: for each (t, walker, leaf) the nearest mode equals
    `mode_labels[t, walker, leaf]` and the distance is below `1e-3`.
  - `test_even_split_per_temperature_and_leaf`: counts of `mode_labels[t, :, 0]` are `[4, 4, 4]` and of
    `mode_labels[t, :, 1]` are `[6, 6]`, for both t; no label points at a padding row.
  - `test_assignments_differ_between_temperatures`: `mode_labels[0, :, 0]` differs from `mode_labels[1, :, 0]`
    for at least one of seeds 0..4.
  - `test_per_mode_covariances_are_used_as_they_are`: `(2, 2, 3, NDIM, NDIM)` covariances with a different
    scale per (t, leaf, mode) (`1e-8 * (1 + t + 10 * mode)`), 2000 walkers: the sample variance of the walkers
    of each (t, leaf, mode) matches its scale within 20 %; padding entries are NaN and never used.
  - `test_per_leaf_covariance_is_divided_by_beta`: `betas=[1.0, 0.25]`, 2000 walkers: the variance around the
    mode at t=1 is 4x that at t=0 within 20 %.
  - `test_walkers_cut_by_the_prior_are_redrawn_from_the_same_mode`: a mode at `amp = 0.5 + 1e-4` (prior edge
    0.5) with covariance `1e-6 * eye`: all draws inside the prior, each still nearest to its label's mode,
    `resample_passes[:, 0].max() > 0`.
  - `test_fewer_walkers_than_modes_warns`: 2 walkers -> `assertLogs(SEARCH_LOGGER, "WARNING")` naming leaf 0
    (3 modes); the output has no NaN.
  - `test_wrong_covariance_shape_is_refused`: `(2, 2, NDIM, NDIM)` with 3-D points raises `ValueError`.
  - `test_two_d_points_keep_the_random_stream`: seed 11, call with `POINTS` and a `(2, NDIM, NDIM)`
    covariance; the result equals a reference array hard-coded in the test. Produce the reference by running
    this exact seeded call on the code as it is **before Step 3** and pasting the printed array.
- [ ] **Step 2: Run** — expected: failures on the 3-D points (`too many values to unpack`).

- [ ] **Step 3: Implement.** Treat 2-D points as the one-mode case of the same loop: per (leaf, t), get the
  labels (`assign_walkers_to_modes(num_walkers, number of modes of the leaf)`, mapped to the row indices of
  the leaf's True `mode_mask` entries), then for each mode run the existing draw + prior-resample loop on that
  mode's walkers with that mode's center and covariance. The resample loop moves into a private helper
  (`center, cov, size, leaf_prior, parameters_searched, max_resample_tries, label for the error` ->
  `(draws, tries)`); its `RuntimeError` text is unchanged apart from naming the mode when there are several.
  Order of `np.random` calls for a one-mode leaf must be exactly today's (the last test pins it).
  Update the docstring.

- [ ] **Step 4: Run** `$PY -m unittest tests.test_search_multimodal tests.test_search_info_matrix tests.test_gb_search_interface -v`
  — expected: all pass (`DrawFromPointValueTest`, `LeafPriorsTest` pin the 2-D behaviour).

- [ ] **Step 5: Commit** `src/lisatools/globalfit/searches.py` and `tests/test_search_multimodal.py` only:
  `feat(searches): draw walkers around the modes of each source`.

### Task 5: Wire into `generate_initial_draws`, end to end

**Files:**
- Modify: `src/lisatools/globalfit/searches.py` (`generate_initial_draws` ~849-856, class docstring ~55-70)
- Test: `tests/test_search_multimodal.py`

**Interfaces:**
- Consumes: everything above. No new public name.

- [ ] **Step 1: Write the failing tests** (class `EndToEndTest(MultimodalCase)`):
  - `test_generate_initial_draws_numeric_spread`: `multimodal=True`, `spread=1e-4`, directory input, 12
    walkers, the toy `betas` -> shape `(2, 12, 2, NDIM)`, all finite, inside the prior, and each of the 3 + 2
    modes has at least one walker within `1e-2` at t=0.
  - `test_generate_initial_draws_info_matrix`: same with `spread="info_matrix"`; the generator saw 5 calls.
  - `test_periodic_modes_are_wrapped`: a mode stored at `phi = 2 * np.pi + 0.3` seeds walkers around `0.3`.
  - `test_seeding_fills_the_state`: through `seed_from_search_interfaces` as the existing
    `EndToEndTest.test_seeding_fills_the_state` does; both leaves active, coordinates finite.
  - `test_without_the_flag_several_rows_are_refused`: `multimodal=False` on the directory raises `ValueError`
    whose message contains `multimodal=True`.
  - `test_one_mode_per_source_matches_the_unimodal_path`: `multimodal=True` on the existing one-point file
    (`self.points_file`) gives, for the same seed, exactly the draws of `multimodal=False`.
  - `test_real_candidate_files` (skipped unless
    `/data/asantini/globalfit/erebor_org_setup/search_results/mbh/candidates_with_multimodality` exists):
    `MBHBSearchInterface(search_type="point_estimate", multimodal=True, spread=1e-3, transform=None,
    search_path=...)` (no transform: the rows are read as they are, so the test needs no waveform stack);
    `read_samples_from_file()` has shape `(20, 8, 11)` and
    `mode_mask(...).sum() == 75`.

- [ ] **Step 2: Run** — expected: failures (`point_estimate expects one point per source`).

- [ ] **Step 3: Implement.** In the `point_estimate` branch: with `self.multimodal`, keep the 3-D points
  (`wrap_periodic` already works on any leading shape and leaves NaN as NaN), validate them with `mode_mask`,
  and pass them on; without it, today's code, with the error message extended by
  "pass multimodal=True to seed around several modes per source". Log one line with the number of modes per
  leaf. Extend the class docstring with a short paragraph on `multimodal` (layout, equal weights, even split).

- [ ] **Step 4: Run the whole set** —
  `$PY -m unittest tests.test_search_multimodal tests.test_search_info_matrix tests.test_gb_search_interface tests.test_load_info_seeding`
  — expected: every new test passes and the other three files show exactly the baseline (54 pass, the 3
  `RebuildTest` errors).

- [ ] **Step 5: Commit** `src/lisatools/globalfit/searches.py` and `tests/test_search_multimodal.py` only:
  `feat(searches): multimodal point_estimate seeding end to end`.

### Task 6: `multimodal` in the YAML `search:` block

Real runs never call the interface constructor directly: `make_search_interface`
(`stock/l2d/blocks/base.py` ~862-890) builds it from the block's `SearchSpec` (~277-322), whose fields are an
explicit list. Without this task the flag cannot be set from a run folder.

**Files:**
- Modify: `src/lisatools/globalfit/stock/l2d/blocks/base.py` (`SearchSpec`, `_same_rules_as_the_interface`,
  `make_search_interface`)
- Test: `tests/test_l2d_info_matrix.py` (where `fallback_spread` of the same spec is tested; follow its
  fixtures)

**Interfaces:**
- Consumes: `BaseSearchInterface(..., multimodal=...)` (Task 1).
- Produces: `SearchSpec.multimodal: bool = False`, YAML key `search.multimodal`.

- [ ] **Step 1: Write the failing tests:**
  - `test_multimodal_reaches_the_interface`: a block whose search has `search_type: point_estimate`,
    `multimodal: true` -> `make_search_interface(...).multimodal is True`; without the key, `False`.
  - `test_multimodal_needs_point_estimate`: `multimodal: true` with `search_type: samples` (and with
    `catalog`) fails validation with a message containing `multimodal`.
- [ ] **Step 2: Run** `$PY -m unittest tests.test_l2d_info_matrix -v` — expected: the two new tests fail
  (the spec refuses the unknown key).
- [ ] **Step 3: Implement.** Field with a one-line comment in the style of its neighbours ("several points per
  source, one per posterior mode: walkers are split evenly over them; point_estimate only"); the same rule as
  the interface in `_same_rules_as_the_interface`; `multimodal=spec.multimodal` in `make_search_interface`.
  Update the `SearchSpec` docstring.
- [ ] **Step 4: Run** `$PY -m unittest tests.test_l2d_info_matrix tests.test_l2d_blocks tests.test_l2d_load_settings`
  — expected: pass (record the baseline of these three files before Step 3 and compare).
- [ ] **Step 5: Commit** `src/lisatools/globalfit/stock/l2d/blocks/base.py` and
  `tests/test_l2d_info_matrix.py` only: `feat(l2d): multimodal key of the search block`.

### Task 7: Check on the real MBH candidates

No source change; a script and a figure for the user to judge the seeds.

**Files:**
- Create: `gf_dev/gmm_seeding/check_mbh_modes.py` (untracked dev script, not committed)

- [ ] **Step 1:** Build the MBH interface through the l2d loader from a copy of
  `mojito_input/mojito_run_2/blocks/mbh.yaml` (the block that seeds the MBHs today, from
  `candidates_with_psd/` with `spread: info_matrix`), changed to `search_path: .../candidates_with_multimodality/`,
  `multimodal: true` and `spread:` the block's current `fallback_spread` vector (numeric, no waveform needed);
  draw 80 walkers at beta 1. Do not edit the block in `mojito_run_2` itself.
- [ ] **Step 2:** Print, per source: number of modes, walkers per mode, `resample_passes`. Any source whose
  modes fall outside the prior shows up here as a `RuntimeError` naming leaf and mode — report it, do not
  widen anything.
- [ ] **Step 3:** Save a sky scatter (`alpha`, `sin_delta`) of the seeds of the two 8-mode sources
  (`candidate_0_18`, `candidate_4_12`) with the mode points overlaid; report the path.
- [ ] **Step 4:** `"info_matrix"` spread on the real waveform needs a GPU and the run's noise: run it only
  with the user's go-ahead and on a card they name. When it runs, also print the estimated derivative steps
  (`info_matrix_gen.last["eps"]`) of every mode of one 8-mode source: their spread across modes is the number
  decision 7 rests on.

## Review (to fill in after execution)

- [ ] Results of the full test run and of Task 6
- [ ] Deviations from this plan and why

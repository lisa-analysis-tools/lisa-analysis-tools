# MBHB On-the-Fly Defaults: Direct-Branch Addendum Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Bring the local response clock, the batch-layout fix `df5b5d82`, the `native_hermite` template and the new MBHB on-the-fly defaults onto the direct branch `feat-mbh-direct-stft`, and make `MBHDirectSTFT`, the Run 2 generators and the direct tests follow them.

**Architecture:** The direct branch receives the integration branch by two merges, not by a commit-by-commit series: first the integration tip `9d65b508` (the port: local clock, `df5b5d82`, `native_hermite`, ragged and JAX adapters), then the commit that completes main-plan Task 6 (the defaults). Between the two merges the direct-only fixtures and the Run 2 generators are pinned to their recorded settings, so no commit on the branch is left failing. After the second merge `MBHDirectSTFT` learns to be re-bound to a reference's merger day and gets its default-path tests.

**Tech Stack:** as the main plan (Python 3.12, NumPy / CuPy, the `.venv` CPU extension unchanged, JAX x64 + phentax on heavy paths, pytest).

**Spec:** `docs/specs/2026-12-11-mbhb-onfly-defaults-design.md` (decisions 1-10; this addendum implements 8, 9, 10 and the direct half of 1-7).

**Main plan:** `docs/superpowers/plans/2026-12-11-mbhb-onfly-defaults.md`. This addendum **replaces its Tasks 7, 8 and 9**. Its Tasks 0-6 and 10-11 stand. Its Interfaces blocks for Tasks 1-4 are the interfaces the direct branch receives; they are not repeated here.

**Code map:** `$W/.superpowers/sdd/2026-12-03-reference-heterodyned-templates/defaults-explore-report.md`, section F.

## Paths

As the main plan: `W`, `N = $W/.claude/worktrees/mbhb-onfly-defaults`, `D = $W/.claude/worktrees/mbh-direct-stft`, `DPY = $D/.claude/pyoverlay/py`.

- `INT = 9d65b508` (integration tip; merge base with the direct branch: `8c8d8993`; direct tip: `b7c30178`).
- `N6` = the commit on `feat-mbhb-onfly-defaults` that completes main-plan Task 6 (its Step 5, "Document the MBHB on-the-fly defaults"), or a later commit of that branch if the heavy steps of main-plan Tasks 2, 3 or 5 added fix commits. `N6` must not contain a Task 10 or Task 11 commit. The controller gives the hash.

## Global Constraints

All Global Constraints of the main plan apply (one heavy process at a time, one test file per pytest process, never `pytest tests`, explicit-path `git add`, single plain git commands, no stash, commit trailer, never loosen a tolerance, the never-edit list). Direct-specific:

- The main plan's sentence about two pending items in `$D` is out of date. `git -C $D status --short` must print exactly `?? scripts/mbh/compare_direct_stft_pyresponse.py` before Task D1 and after every commit of this addendum. Never stage, edit or move that file.
- Merges are `git -C $D merge --no-ff --no-commit <hash>` followed by one commit. Never merge into `feat-emri-device-frontend-l2d`, `feat-mbhb-onfly-defaults`, `l2d-dev` or `dev`. No push.
- No native edit by hand. The merge unions the native sources of both branches (Task D1); nothing is rebuilt. The `.venv` extension is the integration build: it has the `mbh_hermite_*`, `mbh_ragged_tdi` and `reftemplate_*` kernels and does not have `mbh_direct_family_track`, as before this change.
- Every test command is run from `$D` with `$DPY`. Heavy commands add `JAX_PLATFORMS=cpu JAX_ENABLE_X64=true`.
- A conflict that this addendum does not list is not resolved by judgement: `git -C $D merge --abort`, report the file and the conflicting hunks.

## Review Focus

1. `MBHDirectSTFT` used as the fallback of a heterodyned template: the fallback must use the reference's merger day, not each row's own (spec decision 3). Task D4, `test_fallback_shares_the_reference_day`.
2. `mbh_heterodyned_template(waveform, fallback=adapter)` with no `method=`: after the defaults it raises "native_hermite requires the same waveform as its reference and fallback". A user of the direct fallback must pass `method="sparse"` and an opted-out waveform. Task D4 pins the error text; open question 2 asks whether this is wanted.
3. A batch of two binaries whose mergers fall on different days, through `MBHDirectSTFT` on the default path: each row must equal its single result bit for bit. Task D4, `test_default_batch_rows_are_bit_identical_across_two_origins`.
4. A batch on the opted-out path with real phentax modes: bit identity holds only once `df5b5d82` is on the branch. Task D2, `test_historical_batch_rows_are_bit_identical_to_alone`.
5. `adapter.last_stats` after a template re-bound the adapter: the bound copy records its own statistics, the caller's adapter does not. Task D4 states it in the docstring and asserts it.
6. The merged `cutils/__init__.py` must keep `mbh_direct_family_track` beside the new kernel slots on every backend loader, or `tests/test_direct_stft_native.py` changes from "kernel absent" to an `AttributeError`. Task D1, Step 5.

---

### Task D1: Merge the integration tip into the direct branch (light merge, HEAVY checks)

This one merge is the port of `3b4d62d2` + `f5d43a9b` (local clock, with no hunk dropped), `df5b5d82` (spec decision 9) and the `native_hermite` machinery (spec decision 8). Why a merge and not a series of cherry-picks: see "Controller calls", item 1.

**Files (in `$D`):** everything `git diff 8c8d8993 9d65b508` touches. Conflicts are expected only in the files of the table below.

**Interfaces:**
- Produces on the direct branch, unchanged from integration at `INT`: `lisatools.response.local_clock` (`fixed_epoch`, `at_epoch`, `orbit_arguments`, `response_at_epoch`), `TDTDIOnFlyWaveformBase.response_epoch` (read-only, default `None`), `_response_at_nodes`, `_prepare_response_rows`, `_finish_response_rows`, the `_batch_responses` hook, `lisatools.response.ragged_tdi.with_ragged_response`, `lisatools.sources.bbh.native_heterodyne.NativeHermiteTemplate`, `mbh_heterodyned_template(..., method="sparse", response_grid=None, correction_backend=...)`, `lisatools.jax.reftemplate` (`mbh.response_waveform`, `native.JaxNativeHermiteTemplate`), `reftemplate._native.resolve_kernel`, and the per-binary phentax mode evaluation of `PhenomTHMTDIOnFlyWaveform.get_amp_phase` (`df5b5d82`).
- Unchanged: the defaults (`merger_response="onfly"`, `response_epoch=None`, sparse template). They move in Task D3.

Conflict rules. "INT" means the file must equal `git show 9d65b508:<path>`; "union" means both sides' additions are kept.

| File | Expected | Resolution must preserve |
|---|---|---|
| `src/lisatools/sources/waveformbase.py` | conflict | INT. The direct branch has no line of its own here: its differences from INT are the missing `989c8e9a`, `6d17a8fc`, `df5b5d82`, `3b4d62d2`, `9f51ec86` and `f5d43a9b` hunks. |
| `src/lisatools/response/tdionfly.py` | conflict or clean | INT (the only difference is the `_orbit_epoch` keyword of `f5d43a9b`). |
| `src/lisatools/sources/bbh/waveform.py` | conflict | INT, except the error raised by `build_tdi_tracks` under the bounded merger (INT `:697-698`), which becomes: `"The production merger response is defined on summed XYZ. Use the waveform, its full native_hermite template or MBHDirectSTFT for corrected output."` |
| `src/lisatools/sources/bbh/merger_response.py`, `src/lisatools/reftemplate/marching.py`, `src/lisatools/jax/jaxbase.py`, `src/lisatools/jax/array_exchange.py`, `src/lisatools/cutils/binding_native_arrays.hpp`, `tests/test_mbh_merger_device.py` | clean (the two tips are equal) | INT. |
| `src/lisatools/cutils/__init__.py`, `src/lisatools/jax/backend.py` | conflict | union: every kernel slot of INT (`mbh_hermite_project`, `mbh_hermite_cells`, `mbh_hermite_signal`, `reftemplate_segment_tables`, `reftemplate_dense_reconstruct`, `reftemplate_emri_nodes`, `mbh_ragged_tdi`) and the direct branch's `mbh_direct_family_track`, in the dataclass and in every loader (CPU, each CUDA, JAX). |
| `src/lisatools/cutils/CMakeLists.txt`, `src/lisatools/cutils/binding_detector.cxx` | conflict | union: the sources, includes and registration calls of `lat_mbh_hermite`, `lat_ragged_tdi`, `lat_reftemplate` (INT) and of `lat_direct_family` / `binding_direct_family.cxx` (direct). Not compiled here: record it as a box step in the report. |
| `tests/test_mbh_onfly_tracks.py` | conflict or clean | INT (it is the direct file plus `test_cupy_preserves_native_and_detector_clocks`). |
| `scripts/validation/mbh_stft_preset.py`, `scripts/validation/mojito_run2_noise.py`, `tests/test_mojito_run2_noise.py` | add/add conflict | INT (`mbh_stft_preset.py` is a superset; `mojito_run2_noise.py` differs in three docstring lines). |
| `tasks/todo.md` | conflict | both sections, the direct branch's first. |

- [ ] **Step 1: Preconditions.** `git -C $D status --short` prints exactly the one untracked line. `git -C $D rev-parse HEAD` is `b7c30178...`. `git -C $D merge-base HEAD 9d65b508` is `8c8d8993...`. `git -C $D ls-tree --name-only 9d65b508 scripts/mbh/compare_direct_stft_pyresponse.py` prints nothing (the merge cannot touch the untracked file). If any differs, stop and report.
- [ ] **Step 2: Baseline (light, before the merge).** One process per file, `$DPY -m pytest <file> -q`, record passed / skipped for: `tests/test_direct_stft_batch.py`, `test_direct_stft_cached.py`, `test_direct_stft_core.py`, `test_direct_stft_executor.py`, `test_direct_stft_native.py`, `test_direct_stft_onset.py`, `test_direct_stft_plan.py`, `test_direct_stft_refinement.py`, `test_direct_stft_run2.py`, `test_direct_stft_support.py`, `test_direct_stft_tracks.py`, `test_direct_stft_benchmark.py`, `test_mbh_direct_merger.py`, `test_mojito_run2_noise.py`, and `tests/test_mbh_direct_stft.py -q -k "not PhentaxTest"`. A file that imports phentax or JAX at collection is moved to Step 8 and named in the report.
- [ ] **Step 3: Dry run.** `git -C $D merge-tree --write-tree --name-only HEAD 9d65b508` (writes no ref and no working file). Compare the conflicted paths it prints with the table. A conflicted path outside the table: stop and report before merging.
- [ ] **Step 4: Merge.** `git -C $D merge --no-ff --no-commit 9d65b508`; resolve by the table; `git -C $D add <each resolved path>` by explicit path.
- [ ] **Step 5: Audit the result before committing.**
  - `git -C $D diff --cached --stat 9d65b508 -- src/lisatools/sources src/lisatools/response src/lisatools/reftemplate src/lisatools/jax src/lisatools/domains.py` lists, as modified, only `sources/bbh/waveform.py` (2 lines: the error text) and `jax/backend.py` (1 line: `mbh_direct_family_track=None`), and as added only `sources/bbh/direct_stft.py`.
  - `git -C $D diff --cached --name-status 9d65b508 -- tests scripts docs` lists no `M` line: every entry is an `A` (a file that exists only on the direct branch).
  - `git -C $D diff --cached --stat b7c30178 -- src/lisatools/direct_stft src/lisatools/sources/bbh/direct_stft.py scripts/mbh/direct_stft_run2.py tests/test_mbh_direct_stft.py tests/test_direct_stft_run2.py tests/test_mbh_direct_merger.py docs/direct_stft` prints nothing (no direct-only file moved).
  - `grep -n "mbh_direct_family_track\|mbh_hermite_signal\|mbh_ragged_tdi" $D/src/lisatools/cutils/__init__.py` shows each name in the dataclass and in each loader.
  - `grep -rn "<<<<<<<\|>>>>>>>" $D/src $D/tests $D/scripts $D/tasks` prints nothing.
- [ ] **Step 6: Commit.** Message: "Merge the integration branch at 9d65b508: local response clock, per-binary MBHB modes, native Hermite templates" with a body listing the conflict files and the rule applied to each, and the trailer. Then the status check.
- [ ] **Step 7: Verify (light), one process per file.** The files of Step 2: same passed / skipped counts as the baseline, except `tests/test_mojito_run2_noise.py`, which now has integration's tests (report its new counts). Then: `$DPY -m pytest tests/test_mbh_response_epoch.py -q -k "fixed_epoch or single or native"` → pass; `$DPY -m pytest tests/test_mbh_native_heterodyne.py -q` → pass (the Mojito case stays skipped); `$DPY -m pytest tests/test_native_knot_grid.py -q` → pass; `$DPY -m pytest tests/test_mbh_ragged_tdi.py -q` → pass; `$DPY -m pytest tests/test_mbh_stft_preset.py -q` → pass; `$DPY -m pytest tests/test_tdionfly_wrapper_conditioning.py -q -k "OnTheFlyWrapperTest or BatchRowTest or SplineFitTest"` → pass. A count that drops is a merge error: fix it by a follow-up commit that restores the table's rule, never by editing a test.
- [ ] **Step 8 [HEAVY], one process each:** `tests/test_mbh_heterodyned_template.py -q -k "batch_mode_samples_equal_single_calls or same_layout_with_shared_sky_keywords"` (the tests `df5b5d82` added: `np.array_equal` of batch rows and single calls) → pass; `tests/test_mbh_direct_stft.py -q -k PhentaxTest` → 2 pass with the unchanged bounds `TOL` and `2 * TOL`; `tests/test_mbh_merger_device.py -q` → pass; `tests/test_response_half_sample.py -q` → pass (`989c8e9a` now on this branch); `tests/test_direct_stft_jax.py -q` → same counts as before the merge (take them from `$D/docs/direct_stft`, read only; if none is recorded, report the new counts as the baseline).

---

### Task D2: Recorded settings in the direct-only fixtures, three generator modes, batch identity on the opted-out path (light, HEAVY test)

Done before the defaults arrive, with keywords that already exist after D1 (`merger_response="onfly"` and `response_epoch=None` are today's defaults), so nothing changes value and the branch stays green across Task D3.

**Files (in `$D`):**
- Modify: `scripts/mbh/direct_stft_run2.py:138-165` (`generators`) and its `--onfly-buffer` argument
- Modify: `scripts/mbh/direct_stft_validation.py:220` and every other direct-only construction that `grep -rn --include='*.py' "PhenomTHMTDIOnFlyWaveform(" $D/scripts/mbh $D/scripts/direct_stft` shows in a file that does not exist at `9d65b508` (files that exist there are pinned by main-plan Task 6 and arrive in D3; do not edit them here)
- Modify: `tests/test_direct_stft_run2.py:180-202`, `tests/test_mbh_direct_stft.py:367-390,412-422`

**Interfaces:**
- Produces: `generators(src, orbit, preset, block, backend, scale, onfly_buffer="historical")` with three values. `"historical"` (default): pops `buffer_time`, passes `merger_response="onfly", response_epoch=None`. `"production"`: keeps `buffer_time`, passes the same two keywords (today this value only keeps the production buffer; `generators` sets no `merger_response`, so the recorded configuration is the on-the-fly merger with the buffer). `"defaults"`: keeps `buffer_time`, passes neither keyword. Any other value: `ValueError("onfly_buffer must be 'historical', 'production' or 'defaults'")`. The `--onfly-buffer` choices gain `"defaults"`; the default stays `"historical"`.
- Produces: `PhentaxTest.wf` built with `merger_response="onfly", response_epoch=None` (the recorded configuration, named `wf` and `adapter` as today).

- [ ] **Step 1: Failing test, generators.** In `tests/test_direct_stft_run2.py::test_run2_block_builds_real_td_settings_and_preserves_physical_parameters` keep every assertion and add:

```python
assert onfly["merger_response"] == "onfly" and onfly["response_epoch"] is None
assert configured["merger_response"] == "onfly" and configured["response_epoch"] is None
assert configured["buffer_time"] == full["buffer_time"]
_, new = run.generators(src, orbit, run.load_stft_preset(), block, "cpu", 12, "defaults")
assert new["buffer_time"] == full["buffer_time"]
assert "merger_response" not in new and "response_epoch" not in new
with pytest.raises(ValueError, match="onfly_buffer"):
    run.generators(src, orbit, run.load_stft_preset(), block, "cpu", 12, "typo")
```

(`onfly`, `configured`, `new` are whatever the test already inspects for the second return value: the keyword dictionary the stubbed class received.) Run `$DPY -m pytest tests/test_direct_stft_run2.py -q` → fails on the first new line.
- [ ] **Step 2: Implement `generators` and the argument choice.** `$DPY -m pytest tests/test_direct_stft_run2.py -q` → pass. `$DPY -m py_compile scripts/mbh/direct_stft_run2.py`.
- [ ] **Step 3: Pin the direct-only constructions** found by the grep with `merger_response="onfly", response_epoch=None`; `$DPY -m py_compile` on each changed script.
- [ ] **Step 4: Batch identity test (spec decision 9).** In `PhentaxTest`: add the two keywords to the constructor call. Leave `test_default_system_against_the_dense_template` and `test_batch_of_two_binaries_against_each_alone` unchanged (their bounds stay; the comment at `:419-420` about phentax's batched modes is replaced by "kept as the tolerance statement; bit identity is asserted in the next test"). Add:

```python
def test_historical_batch_rows_are_bit_identical_to_alone(self):
    thetas = (self.THETA, self.OTHER)
    columns = tuple(np.array(column) for column in zip(*thetas))
    tracks = self.adapter.tracks(*columns)
    batch = self.adapter(*columns)[0]
    for i, theta in enumerate(thetas):
        with self.subTest(binary=i):
            own = self.adapter.tracks(*theta)
            rows = np.flatnonzero(np.asarray(tracks.row) == i)
            n = own.knots.shape[-1]          # a shorter part is padded at its start
            np.testing.assert_array_equal(tracks.knots[rows][..., -n:], own.knots)
            for joined, single in zip((*tracks.envelope, *tracks.phase), (*own.envelope, *own.phase)):
                np.testing.assert_array_equal(joined[rows][..., -single.shape[-1]:], single)
            np.testing.assert_array_equal(batch[i], self.adapter(*theta)[0][0])
```

If the track assertions pass and the template assertion fails, the direct planner depends on the batch: stop and report the largest difference and its segment; do not weaken the assertion.
- [ ] **Step 5 (light):** `$DPY -m pytest tests/test_direct_stft_run2.py -q` → pass; `$DPY -m pytest tests/test_mbh_direct_stft.py -q -k "not PhentaxTest"` → pass.
- [ ] **Step 6: Commit** the changed paths: "Pin the recorded settings in the direct STFT fixtures and assert bit identity of batched rows". Status check.
- [ ] **Step 7 [HEAVY]:** `tests/test_mbh_direct_stft.py -q -k PhentaxTest` → 3 pass.

---

### Task D3: Merge the defaults (main-plan Tasks 1-6) into the direct branch (light merge, HEAVY checks)

**Precondition:** main-plan Task 6 is committed on `feat-mbhb-onfly-defaults` and the controller has named `N6`. Tasks 2 and 5 come with it as well as 1, 3, 4 and 6: after D1 the ragged and JAX adapters and every integration MBHB test file exist on this branch and need their updates.

**Files (in `$D`):** everything `git diff 9d65b508 N6` touches.

**Interfaces:** Consumes Task D1 and D2. Produces on the direct branch every interface of main-plan Tasks 1-4 and the Task 6 pins, including `mojito_sources.mbh_waveform` with `merger_response="onfly", response_epoch=None` in its base keywords (spec decision 10; the file is clean on this branch and equal to integration's after D1, so it merges without conflict).

- [ ] **Step 1:** Status check. `git -C $D log --oneline 9d65b508..N6` lists only the plan/spec commit `f6101c91`, the commits of main-plan Tasks 1-6 and their fix commits. A Task 10 or 11 commit in the list: stop and ask for another hash.
- [ ] **Step 2: Dry run.** `git -C $D merge-tree --write-tree --name-only HEAD N6`. Expected conflicts: none, or `src/lisatools/sources/bbh/waveform.py` if main-plan Task 3 touched the lines around the `build_tdi_tracks` error.
- [ ] **Step 3: Merge.** `git -C $D merge --no-ff --no-commit N6`. If `waveform.py` conflicts: take `N6`'s side and keep D1's error text (the sentence naming `MBHDirectSTFT`). Audit: `git -C $D diff --cached --stat N6 -- src/lisatools/sources src/lisatools/response src/lisatools/reftemplate src/lisatools/jax` lists the same three entries as D1 Step 5 and nothing else.
- [ ] **Step 4: Commit.** "Merge the MBHB on-the-fly defaults (merger-day clock, bounded merger, native_hermite) into the direct branch", trailer, status check.
- [ ] **Step 5: Fix the one direct-only call site that the new template default breaks.** `tests/test_mbh_direct_stft.py::FallbackTest` (`:307,319,336,340`): add `method="sparse"` to the four `mbh_heterodyned_template(` calls (main-plan Task 5's rule for calls written for the sparse default). No other change.
- [ ] **Step 6: Verify (light), one process per file.** The D1 Step 2 list → same counts as after D2. `tests/test_mbh_merger_day_epoch.py -q -k "single or native"` → pass. `tests/test_mbh_response_epoch.py -q -k "fixed_epoch or single or native"` → pass. `tests/test_mbh_native_heterodyne.py -q` → pass. `tests/test_tdionfly_wrapper_conditioning.py -q -k "OnTheFlyWrapperTest or BatchRowTest or SplineFitTest"` → pass. `tests/test_mbh_stft_preset.py -q` → pass. `tests/test_l2d_td.py -q` → pass. `grep -rn --include='*.py' "PhenomTHMTDIOnFlyWaveform(" $D/scripts $D/tests`: every construction either passes `merger_response=` or `buffer_time=`, or is listed in the report as a defect to pin.
- [ ] **Step 7: Commit** the test file: "Keep the direct STFT fallback tests on the sparse template". Status check.
- [ ] **Step 8 [HEAVY], one process each, in this order:** `tests/test_mbh_onfly_defaults.py` → 5 pass, including `test_batch_rows_equal_their_single_result_across_two_origins` for **both** variants (`{}` and `merger_response="onfly"`: this is the spec's batch identity on the default and on the opted-out path); `tests/test_mbh_merger_day_epoch.py`; `tests/test_mbh_response_epoch.py`; `tests/test_mbh_direct_stft.py -k PhentaxTest` → 3 pass, unchanged; `tests/test_mbh_merger_device.py`; `tests/test_mbh_merger_response.py`; `tests/test_mbh_heterodyned_template.py`; `tests/test_mbh_onfly_tracks.py`; `tests/test_tdionfly_wrapper_conditioning.py`. Expected: the counts main-plan Task 5 Step 4 recorded on `$N` for the shared files. A difference from `$N` on a shared file is a merge error; report it with both counts.

---

### Task D4: `MBHDirectSTFT` under the defaults (light interface, HEAVY behaviour)

**Files (in `$D`):**
- Modify: `src/lisatools/sources/bbh/direct_stft.py` (class docstring `:30-40`: the "5 s" sentence; two members)
- Modify: `tests/test_mbh_direct_stft.py` (`FallbackTest`, `PhentaxTest`)
- Modify: `docs/direct_stft/` — one dated paragraph in the document that describes the public entry point (the file `329f1885` edited), stating the defaults, the two opt-outs, that `buffer_time` is required by default, and that `generators(..., "defaults")` builds that configuration. No recorded number or command changes.

**Interfaces:**
- Consumes: `with_response_epoch`, `MERGER_DAY`, `merger_day_origin`, `_ReferenceClock` (main-plan Tasks 1 and 4).
- Produces on `MBHDirectSTFT`:
  - `response_epoch` (read-only property): `getattr(self.waveform, "response_epoch", None)`.
  - `with_response_epoch(self, setting) -> MBHDirectSTFT`: shallow copy whose `waveform` is `self.waveform.with_response_epoch(setting)`; grid, tolerance and every other setting shared; the copy's `last_stats` starts as `None` and is its own.
  - No change to `tracks` or `__call__`: under the bounded merger `tracks` already works one source at a time through `wf._production_tracks`, so each row gets its own merger day from the waveform.

- [ ] **Step 1: Failing light tests** in `FallbackTest`. Give the test's stand-in waveform (a subclass of `FakeWaveform` defined in the test) `response_epoch = "merger_day"`, a list `seen` shared by copies, `with_response_epoch(setting)` returning a `copy` with that `response_epoch`, and an override of the method the adapter calls for tracks that appends `self.response_epoch` to `seen` before delegating.
  - `test_adapter_follows_the_waveform_epoch`: `adapter = MBHDirectSTFT(waveform, TOL)`; `adapter.response_epoch == "merger_day"`; `bound = adapter.with_response_epoch(86400.0)`; `bound is not adapter`; `bound.waveform.response_epoch == 86400.0`; `adapter.waveform is waveform`; `bound.grid is adapter.grid`; `bound.tol == adapter.tol`; after `bound(*theta)`, `bound.last_stats` is what `adapter.stats` implies and `adapter.last_stats is None`; `type(adapter).response_epoch.fset is None`.
  - `test_fallback_shares_the_reference_day`: `het = mbh_heterodyned_template(waveform, method="sparse", fallback=adapter)`; `with mock.patch.object(HeterodynedTemplate, "set_reference"): het.set_reference(*theta)`; `waveform.seen.clear()`; `het.fallback(*other)` where `other` is `theta` with a merger time one day later; `expected = float(merger_day_origin(waveform.waveform_t0, np.array([theta[-1]]))[0])`; `assert waveform.seen and set(waveform.seen) == {expected}`; `adapter.response_epoch == "merger_day"` (the caller's adapter is not changed).
  - `test_default_template_refuses_a_separate_fallback`: `with self.assertRaisesRegex(ValueError, "native_hermite requires the same waveform"): mbh_heterodyned_template(waveform, fallback=adapter)`.
- [ ] **Step 2:** `$DPY -m pytest tests/test_mbh_direct_stft.py -q -k FallbackTest` → the first two fail (`MBHDirectSTFT` has no `with_response_epoch`); the third passes already.
- [ ] **Step 3: Implement** the two members and the docstring.
- [ ] **Step 4:** `$DPY -m pytest tests/test_mbh_direct_stft.py -q -k "not PhentaxTest"` → pass.
- [ ] **Step 5: Heavy tests** in `PhentaxTest`. In `setUpClass` add a second instance: the same call with `buffer_time=15000.0` in place of the two pins (nothing else: the defaults), `cls.default_wf`, `cls.default_adapter = MBHDirectSTFT(cls.default_wf, TOL)`; delete both in `tearDownClass`.
  - `test_constructed_defaults`: `default_wf.merger_response == "production"`, `default_wf.response_epoch == "merger_day"`, `default_adapter.response_epoch == "merger_day"`.
  - `test_defaults_against_the_dense_template`: the assertions of `test_default_system_against_the_dense_template` on `default_adapter` against `default_wf`'s own dense template (`errors.max() <= TOL`, more than 5 non-zero segments, equal `start_freqs`, `start_times == [default_wf.data_t0]`).
  - `test_each_default_changes_the_direct_template`: `gold = default_adapter(*THETA)[0]`; the historical `adapter(*THETA)[0]` differs (`np.abs(a - gold).max() > 0`); an adapter on `type(default_wf)(**{**default_wf.kwargs, "response_epoch": None})` differs; an adapter on `default_wf.with_response_epoch(origin)` with `origin = float(default_wf._response_origins(np.array([THETA[-1]]), 1)[0])` is `assert_array_equal` to `gold`.
  - `test_default_batch_rows_are_bit_identical_across_two_origins`: `day0 = np.floor((T0 + 20 * DAY) / DAY) * DAY`; `half = day0 + 0.5 * DAY - T0`; rows `THETA` with merger time `half - 60.0` and `OTHER` with merger time `half + 60.0`; `default_wf._response_origins(np.array([half - 60.0, half + 60.0]), 2).tolist() == [day0, day0 + 86400.0]`; `batch = default_adapter(*columns)[0]`; for each row `np.testing.assert_array_equal(batch[i], default_adapter(*row)[0][0])`; repeat with the rows in reverse order.
- [ ] **Step 6: Commit** `src/lisatools/sources/bbh/direct_stft.py`, `tests/test_mbh_direct_stft.py`, the doc file: "Let the direct STFT adapter follow the reference's merger day and test it under the new defaults". Status check.
- [ ] **Step 7 [HEAVY]:** `tests/test_mbh_direct_stft.py -q -k PhentaxTest` → 7 pass (30 days at 5 s, two instances; watch memory). If `test_defaults_against_the_dense_template` exceeds `TOL`, or a bit-identity assertion fails, stop and report the numbers. Then `tests/test_mbh_direct_merger.py -q` → pass unchanged.

---

## Controller calls: where this addendum differs from the request, and why

1. **A merge, not a cherry-pick series.** The request preferred cherry-picks of `3b4d62d2`, `f5d43a9b`, `df5b5d82` and "the commits `native_hermite` needs". Read from `git log --name-only 8c8d8993..9d65b508`, those commits are not separable:
   - `sources/bbh/reftemplate.py` (the factory) is changed by 12 integration commits in one line of history (`258568f1`, `5f8c36b4`, `e26a8fc1`, `3ebced88`, `a07ae747`, `98f4160d`, `9f51ec86`, `17c94eba`, `dc5f9ccd`, `cf8d775f`, `01a9e6af`, `23781b04`); `native_heterodyne.py` by 10 (`e26a8fc1`, `a07ae747`, `98f4160d`, `9f51ec86`, `23348266`, `9318c986`, `17c94eba`, `cf8d775f`, `e0371f04`, `23781b04`).
   - Those commits also carry the native kernels (`a505ed1d`, `23348266`, `1301d29f`, `9318c986`), the sparse-correction port that changes `reftemplate/dense_tracks.py`, `segment_tables.py` and two EMRI modules (`98f4160d`), the ragged response (`9f51ec86`, which the factory imports) and the JAX tracks (`d08be293`, `5f366468`, `6e4e7bf0`, `9a323ba1`).
   - The direct branch already holds hand-made equivalents of the `waveform.py` / `waveformbase.py` / `tdionfly.py` / `merger_response.py` / `marching.py` parts of `17c94eba`, `8f766981`, `4d145794`, `dc5f9ccd`, `f1201e0c`, `d71e034e`, `cf8d775f`, `e0371f04`, `f85ebfb8`, `3ebced88` and `6d17a8fc` (its commits `2dd9eb89`, `784f6a56`, `0d8fe5a5`, `cb6b5b97`, `39d6a408`; `git cherry` finds no patch-equivalent pair). Each of those integration commits would conflict when picked, and the only correct resolution is the integration tip's text.
   - Measured end state: at the two tips, `merger_response.py`, `marching.py`, `jaxbase.py`, `array_exchange.py` and `tests/test_mbh_merger_device.py` are already equal; `waveform.py` differs by `df5b5d82`, the `f5d43a9b` lines and one error text; `waveformbase.py` by integration-only hunks; `tdionfly.py` by 6 lines. A merge reaches that state with conflicts in about ten files and one rule per file; a series of about 30 picks reaches the same state with a conflict in most of them.
   Nothing was test-applied while planning (no merge, pick or dry run was allowed): the conflict table is a prediction from the two tips' differences, and D1 Step 3 checks it before anything is changed.
2. **Integration commits not ported: none.** The merge brings all 155 commits of `8c8d8993..9d65b508`. Those that are not MBHB and come along: the EMRI line (for example `6455af52`, `fbf6b2bc`, `6e4e7bf0`, the EMRI half of `98f4160d` and `d08be293`), and the dense-response fix `989c8e9a` (padded production rows aligned on their own first sample), which changes the dense reference on this branch at half-sample ties. D1 Step 8 runs its test; the direct receipts under `docs/direct_stft/` are not re-measured.
3. **Main-plan Tasks 2 and 5 are brought too**, not only 1-4 and 6: after the first merge their targets exist on the direct branch.
4. **`f5d43a9b` loses no hunk and `tests/test_mbh_response_epoch.py` is not trimmed**: `ragged_tdi.py`, `jax/reftemplate/mbh.py` and `tests/test_mbh_ragged_tdi.py` now exist on the direct branch.
5. **`mojito_sources.mbh_waveform`** (spec decision 10) needs no hand edit: the direct file is clean and has no commit since the merge base, so integration's Task 6 pin arrives by the second merge.
6. **`generators`** keeps `"historical"` as the default and gains `"defaults"`, as the main plan's Task 9 decided; the pins are written before the defaults arrive so that the branch has no failing commit.
7. **`MBHDirectSTFT.with_response_epoch`** is new and not in the spec. Without it a template whose fallback is the adapter would run the fallback on each row's own day and the reference and corrections on the reference's day, against decision 3.
8. **The merged native sources are not compiled here.** The CPU extension in `.venv` is integration's build; the union of the two branches' kernels in CMake and in `binding_detector.cxx` is first compiled on the CUDA box. This is recorded, not tested.

## Integration commits that carry the port (all arrive by the D1 merge)

| Commit | What it brings |
|---|---|
| `3b4d62d2` | `_response_at_nodes`: the detector-node response as its own hook |
| `f5d43a9b` | fixed response-local epoch: `local_clock.py`, `_orbit_epoch`, `response_epoch` |
| `df5b5d82` | per-binary phentax modes, per-binary sky broadcast: a source bit-identical alone or in a batch |
| `5f8c36b4` | row keywords selected with the fallback subset (`reftemplate/core.py`) |
| `e26a8fc1` | `native_heterodyne.py`, `method="native_hermite"` |
| `3ebced88`, `6d17a8fc` | `NativeKnotGrid`, device-side `select_times` (already hand-ported in `marching.py`; the `waveformbase.py` half is new here) |
| `a505ed1d`, `23348266`, `1301d29f`, `9318c986` | `lat_mbh_hermite` kernels and bindings (`mbh_hermite_project`, `_cells`, `_signal`) |
| `a07ae747` | device dispatch of the native correction, full reference support |
| `98f4160d` | `reftemplate/_native.py` (`resolve_kernel`), compiled sparse corrections |
| `9f51ec86` | `ragged_tdi.py`, `_prepare_response_rows` / `_finish_response_rows` / `_batch_responses` |
| `d08be293`, `5f366468`, `6e4e7bf0`, `9a323ba1` | `jax/reftemplate` (`mbh.py`, `native.py`: the JAX native template and its cached merger patches) |
| `17c94eba`, `dc5f9ccd`, `cf8d775f`, `01a9e6af`, `e0371f04`, `23781b04`, `f85ebfb8` | output support, bounded merger and merger patches in the factory and in the native template (waveform halves already hand-ported on direct) |
| `258568f1`, `989c8e9a` | windowed-noise reference grids in the factory; dense padded-row alignment |

## Open questions for the user

1. **Method of the port: merge or selective picks.** Options: (a) merge `9d65b508` into `feat-mbh-direct-stft` (planned, recommended: the template code cannot be separated from the rest of the reftemplate line, see controller call 1; the direct branch then also carries the EMRI line and `989c8e9a`, and merges back into the trunk without duplicate commits); (b) a selective series of about 30 cherry-picks ending in the same text for the MBHB files but leaving the EMRI modules at the merge base, which `98f4160d`'s changes to `dense_tracks.py` / `segment_tables.py` may break: not planned in detail, would need its own dry run first. Task D1 waits for this answer.
2. **`MBHDirectSTFT` as the fallback of the default (`native_hermite`) template.** After the defaults, `mbh_heterodyned_template(waveform, fallback=adapter)` raises; the adapter can be a fallback only with `method="sparse"` and an opted-out waveform. Options: (a) leave it so and pin it by a test (planned, recommended for this change: the native template's correction is defined against the waveform's own full-knot reference); (b) allow the adapter as the `native_hermite` fallback when `adapter.waveform is waveform` (a separate change with its own accuracy check against the dense reference).
3. **`989c8e9a` on the direct branch.** It changes the dense production reference at half-sample ties with odd left padding. Options: (a) accept it with the merge and leave the recorded direct receipts as they are (planned, recommended: it is a batch-identity fix of the dense reference); (b) re-measure the direct catalogue receipts after D1 (heavy, about 20 source windows).

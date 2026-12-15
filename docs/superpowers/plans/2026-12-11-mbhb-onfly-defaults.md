# MBHB On-the-Fly Defaults (Local Response Clock + Bounded Merger) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the local delayed-response clock (per-row "merger day" origin) and the bounded production-cadence merger the defaults of `PhenomTHMTDIOnFlyWaveform` on the integration branch and on the direct branch, with the heterodyned template defaulting to full-knot `native_hermite`.

**Architecture:** `response_epoch` gains a mode, `"merger_day"`. `TDTDIOnFlyWaveformBase.build_tdi_tracks` turns the setting into one origin per binary and adds the origin to the existing layout key, so rows are grouped by layout and origin; every response hook receives its group's origin as an explicit argument and no hook reads `waveform.response_epoch` any more. The heterodyned templates re-bind shallow copies of their waveforms to the reference's merger day at every `set_reference`. `PhenomTHMTDIOnFlyWaveform` changes its keyword defaults, raises without `buffer_time`, drops the 5 s guard and always exports its settings in `kwargs`.

**Tech Stack:** Python 3.12, NumPy / CuPy (`xp` pattern), nanobind CPU extension (unchanged, no native edits), JAX x64 + phentax (heavy paths only), pytest.

**Spec:** docs/specs/2026-12-11-mbhb-onfly-defaults-design.md
(absolute: `/Users/alessandrosantini/reps/globalift/erebor_org_setup/wt-emri-l2d-integration/docs/specs/2026-12-11-mbhb-onfly-defaults-design.md`; it is untracked in the integration worktree, so read it there, it is not in the new worktree). Code map with file:line evidence: `.superpowers/sdd/2026-12-03-reference-heterodyned-templates/defaults-explore-report.md` in the same worktree.

## Paths used below

```
W   = /Users/alessandrosantini/reps/globalift/erebor_org_setup/wt-emri-l2d-integration            (integration worktree; READ ONLY for this plan)
N   = $W/.claude/worktrees/mbhb-onfly-defaults                                                    (new worktree, Task 0 DONE by the controller from 9d65b508; all integration edits. Placed under $W/.claude/worktrees/ instead of ../wt-mbhb-onfly-defaults because git commands aimed outside $W are refused here)
D   = $W/.claude/worktrees/mbh-direct-stft                                                        (direct worktree, branch feat-mbh-direct-stft, b7c30178)
PY  = $N/.claude/pyoverlay/py        DPY = $D/.claude/pyoverlay/py
```

Line numbers are those of the integration branch tip `9d65b508` (`04ea049f` plus one EMRI-only commit; no MBHB file differs).

## Global Constraints

- One heavy process (FEW / phentax / JAX) at a time; one test file per pytest process; never `pytest tests`.
- Code changes in worktrees only; local only (no push, no merge to `l2d-dev`/`dev`). Do not fast-forward `feat-emri-device-frontend-l2d`.
- A template must be identical alone or in a batch.
- Commit trailer: `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- Never edit: `mojito_input/` (including `global.yaml`), `global_fit_input/`, `CompositeSensitivityBackend`, the dense `PhenomTHMTDIWaveform`, any EMRI file. In `$W` never touch `docs/reftemplate/run2-validation.md`, `scripts/validation/emri_run2_sweep.py`, `scripts/validation/emri_run2_results/`, `scripts/validation/emri_signed_amplitude_results/`, `HANDOFF.md`. In `$D` never stage or change the two pending items (` M scripts/validation/mojito_sources.py`, `?? scripts/mbh/compare_direct_stft_pyresponse.py`).
- `git add` by explicit path only. Run git as single commands (`git -C <worktree> ...`). No stash, no interactive git.
- No native (C++/CUDA) change in this plan; the `.venv` CPU extension (`720139e9...`) is used as is.
- **Heavy** means: a process that generates real phentax waveforms, JIT-compiles or runs JAX kernels, or runs FEW. Importing `lisatools.sources.bbh.waveform` alone is light. Steps tagged **[HEAVY]** run only after the controller confirms that the EMRI FEW sweep has finished, one at a time, with `JAX_PLATFORMS=cpu JAX_ENABLE_X64=true`. Light work is committed first; a heavy failure is fixed by a follow-up commit on the same branch.
- Never loosen a tolerance or delete an assertion to make a test pass under the new defaults. If a tolerance assertion fails, stop and report the measured number.
- Fixtures that exercise the raw track APIs (`build_tdi_tracks`, `evaluate_tdi_tracks`) or the sparse template pin `merger_response="onfly"` only. Pin `response_epoch=None` as well only where stated below, or where an existing tolerance fails because of the clock alone (report each such pin).

## Review Focus

1. Walkers of one source on both sides of a half-day boundary under a heterodyned template: the reference, the proposals and the fallback must share the reference's day (Task 4, `test_reference_day_is_shared_by_reference_proposals_and_fallback`).
2. Replicas built by `type(gen)(**gen.kwargs)` (`src/lisatools/globalfit/moves/addremovemove.py:1343-1348`) from an opted-out waveform must stay opted out now that the constructor defaults differ (Task 3, `test_rebuild_from_kwargs_is_bit_identical`, three settings).
3. A subclass or test double that overrides `_build_rows` / `_response_at_nodes` with the old signature must keep working when `response_epoch=None` (Task 1, `test_old_hook_signature_still_works_on_the_ordinary_clock`).
4. `merger_time` given as a Python scalar, a 0-d array or a device array must give host origins of the right length (Task 1, `test_origins_from_scalar_and_zero_dimensional_merger_times`).
5. A cadence other than 5 s with a buffer the receiver cannot use must fail at construction with the minimum in seconds, not at the first likelihood call (Task 3, `test_receiver_buffer_is_checked_at_construction`, 2.5 s case).
6. The JAX adapter compiles once per distinct origin (orbit table origins are static pytree data): a repeated origin must not retrace (Task 2, cache-size assertion). A run with many sources pays one trace per source day; this is reported, not fixed here.

---

### Task 0: Workspace

**Files:**
- Create (untracked, never committed): `$N/.claude/pyoverlay/py`, `$N/.claude/pyoverlay/sitecustomize.py`

- [ ] **Step 1:** `git -C $W rev-parse feat-emri-device-frontend-l2d` and record the hash (expected `9d65b508` or later). Then `git -C $W worktree add /Users/alessandrosantini/reps/globalift/erebor_org_setup/wt-mbhb-onfly-defaults -b feat-mbhb-onfly-defaults feat-emri-device-frontend-l2d`.
- [ ] **Step 2:** Copy `$D/.claude/pyoverlay/sitecustomize.py` unchanged and `$D/.claude/pyoverlay/py` with its `N=` line set to `$N` (keep `W`, the BBHx overlay path `/Users/alessandrosantini/.claude/jobs/c75107a3/tmp/bbhx_overlay` and the Phentax path `/Users/alessandrosantini/reps/packages/Phentax/src`; both exist today, check with `ls`). `chmod +x $N/.claude/pyoverlay/py`.
- [ ] **Step 3 (verification, light):** `$PY -c "import lisatools; print(lisatools.__file__)"` prints a path under `$N/src`. `git -C $N status --short` shows no tracked change (if the two launcher files show as untracked, leave them untracked).

---

### Task 1: Merger-day epoch mode and origin grouping in the base hooks (light)

**Files:**
- Modify: `$N/src/lisatools/response/local_clock.py`
- Modify: `$N/src/lisatools/sources/waveformbase.py:1434,1464,1503-1508` (setting), `:1931-1977` (grouping), `:1996-2018` (`_build_rows`), `:2107-2126` (`_response_at_nodes`)
- Modify: `$N/tests/test_mbh_response_epoch.py:9-21,52-59`
- Create: `$N/tests/test_mbh_merger_day_epoch.py`

**Interfaces:**
- Produces, in `lisatools.response.local_clock`:
  - `MERGER_DAY = "merger_day"`
  - `epoch_setting(value) -> float | str | None`: returns `MERGER_DAY` for that string, otherwise `fixed_epoch(value)`. Any other string raises `ValueError("response_epoch must be 'merger_day', a finite scalar in absolute seconds or None")`.
  - `fixed_epoch(value)`: unchanged (numeric or `None` only; it validates origins handed to the hooks).
  - `merger_day_origin(waveform_t0: float, merger_time) -> np.ndarray`: host `float64`, shape `(rows,)`, `np.rint((waveform_t0 + merger_time) / 86400.0) * 86400.0` on a host copy of `merger_time` (scalar, 0-d or 1-d, NumPy or CuPy).
  - `response_at_epoch(waveform, times, knots, amps, phases, sky, fill_splines, epoch: float)`: as today with `epoch` passed in, not read from the waveform.
- Produces, on `TDTDIOnFlyWaveformBase`:
  - `__init__(..., response_epoch: float | str | None = None)`, stored with `epoch_setting`. The base default stays `None` (EMRI and every other user of the base keep the ordinary clock). The read-only property returns the setting (`"merger_day"`, a float or `None`).
  - `with_response_epoch(self, setting) -> Self`: shallow copy whose setting is `epoch_setting(setting)`; everything else shared.
  - `_response_origins(self, merger_time, rows: int) -> np.ndarray | None`: `None` for the setting `None`; `np.full(rows, value)` for a float; `merger_day_origin(self.waveform_t0, merger_time)` broadcast to `(rows,)` for the mode.
  - `_build_rows(self, samples, delay, buffer_time, sky, num_modes, evaluation_times, fill_splines, nodes=None, epoch=None)`
  - `_response_at_nodes(self, evaluation_times, padded_times, padded_amplitudes, padded_phases, sky, fill_splines, epoch=None)`
  - Hook contract for `_batch_responses` (Task 2 implements the two adapters): `batched(self, inputs_list, fill_splines, epochs=[...])`, one entry per element of `inputs_list`, `None` meaning the ordinary clock. The 5-tuple `inputs` is unchanged.
- Rule for every call site in `waveformbase.py`: pass `epoch=` / `epochs=` **by keyword and only when an origin is in use** (origins is not `None`). With `response_epoch=None` the calls are exactly today's.

- [ ] **Step 1: Write the failing tests.**

In `tests/test_mbh_response_epoch.py::test_fixed_epoch` keep every existing assertion and add:

```python
from lisatools.response.local_clock import MERGER_DAY, epoch_setting, merger_day_origin
assert MERGER_DAY == "merger_day" and epoch_setting("merger_day") == "merger_day"
assert epoch_setting(None) is None and epoch_setting(np.int64(-7)) == -7.
for value in (True, np.inf, "auto", "Merger_Day", [1., 2.]):
    with pytest.raises(ValueError, match="response_epoch"):
        epoch_setting(value)
# np.rint: ties go to the even day
np.testing.assert_array_equal(
    merger_day_origin(0.0, np.array([43200.0, 129600.0, 43199.999, 43200.001])),
    [0.0, 172800.0, 0.0, 86400.0])
```

In `check_projection` change only the "single" branch of `project` in this task: `project(waveform, inputs, epoch)` calls `waveform._response_at_nodes(*row, False, epoch=epoch)`; call it with `None` for `wf` and `epoch` for `source`; delete `source.response_epoch = epoch` and the `response_epoch=None` field (the hooks no longer read it).

New file `tests/test_mbh_merger_day_epoch.py` (reuses `T0 = 97729089.327664` and `_Modes` from `tests/test_tdionfly_wrapper_conditioning.py`):

```python
TC = 32510.672336                       # T0 + TC = 97761600 s = 1131.5 days: a half-day boundary
BEFORE, AFTER = 97718400.0, 97804800.0  # 1131 and 1132 days
SKY = (0.3, 0.4, 1.3, -0.35)            # inclination, psi, ra, dec

def wave(setting, adapter="single"):    # 8000 samples at 5 s from T0: holds mergers near T0 + TC
    ...  # _Modes(waveform_t0=T0, data_td_settings=TDSettings(8000, 5.0, t0=T0, force_backend="cpu"),
         #        orbits=EqualArmlengthOrbits(force_backend="cpu"), force_backend="cpu", response_epoch=setting)
         # adapter "native" / "jax" are added in Task 2

def params(*merger_times):              # start = 0 for every row: one layout
    n = len(merger_times)
    return np.zeros(n, int), *(np.full(n, v) for v in SKY), np.array(merger_times)
```

Tests and their assertions:

- `test_base_default_is_the_ordinary_clock`: `wave(None).response_epoch is None`; `_Modes(...)` built without the keyword also gives `None`; `wave("merger_day").response_epoch == "merger_day"`; `wave(5.0).with_response_epoch("merger_day").response_epoch == "merger_day"` and the original still returns `5.0`; `type(wave(None)).response_epoch.fset is None`.
- `test_origins_from_scalar_and_zero_dimensional_merger_times`: for `wf = wave("merger_day")`, `wf._response_origins(TC - 60.0, 1).tolist() == [BEFORE]`, `wf._response_origins(np.array(TC + 60.0), 1).tolist() == [AFTER]`, `wf._response_origins(np.array([TC - 60.0, TC - 30.0, TC + 60.0]), 3).tolist() == [BEFORE, BEFORE, AFTER]`; `wave(7.0)._response_origins(np.zeros(2), 2).tolist() == [7.0, 7.0]`; `wave(None)._response_origins(np.zeros(2), 2) is None`.
- `test_one_response_call_per_distinct_origin`: spy on `TDTDIOnFlyWaveformBase._response_at_nodes` (`mock.patch.object(..., autospec=True, side_effect=<the original>)`), build `params(TC - 60.0, TC - 30.0, TC + 60.0)`: with `"merger_day"` exactly 2 calls whose `epoch` keywords are `{BEFORE, AFTER}`; with `None` exactly 1 call and no `epoch` keyword; with `"merger_day"` and `params(TC - 60.0, TC - 30.0)` exactly 1 call with `epoch == BEFORE`.
- `test_each_row_equals_its_single_result_across_two_origins`: `batch = wf.build_tdi_tracks(*params(TC - 60.0, TC - 30.0, TC + 60.0))`, `wf = wave("merger_day")`; for each row `b`, `single = wf.build_tdi_tracks(*params(that merger time))`; with `rows = slice(2 * b, 2 * b + 2)`: `np.testing.assert_array_equal` on `x`, `tdi_amp`, `tdi_phase`, `phase_ref` of `batch.output[...]` against `single.output`, and on the row of `wf.evaluate_tdi_tracks(batch)` (times and channels) against the single's. Repeat with the rows in reverse order.
- `test_mode_equals_the_fixed_origin`: `wave("merger_day")` and `wave(BEFORE)` on `params(TC - 60.0)` give `assert_array_equal` outputs (`tdi_amp`, `tdi_phase`, `phase_ref`, dense channels).
- `test_origin_after_and_before_the_whole_window` (parametrized on `adapter`, only `"single"` in this task): `ordinary = channels of wave(None)`, on `params(TC - 60.0)`; for `origin in (T0 + 10 * 86400.0, T0 - 10 * 86400.0)` (every shifted time negative, then every shifted time positive): `local = channels of wave(origin)`; assert `np.abs(local - ordinary).max() <= 1e-8 * np.abs(ordinary).max()` and `np.abs(ordinary).max() > 0`. Measure both relative differences once, write the two measured numbers in a comment above the assertion; if either is above `1e-8`, stop and report (do not raise the bound).
- `test_old_hook_signature_still_works_on_the_ordinary_clock`: a `_Modes` subclass whose `_build_rows(self, samples, delay, buffer_time, sky, num_modes, evaluation_times, fill_splines, nodes=None)` (no `epoch`) delegates to `super()`: with `response_epoch=None`, `build_tdi_tracks(*params(TC - 60.0, TC + 60.0))` runs and equals the plain `wave(None)` result bit for bit.

- [ ] **Step 2: Run and see them fail.** `$PY -m pytest tests/test_mbh_merger_day_epoch.py -q` (fails: `response_epoch='merger_day'` rejected) and `$PY -m pytest tests/test_mbh_response_epoch.py -q -k "fixed_epoch or single"` (fails: no `epoch_setting`).

- [ ] **Step 3: Implement the `local_clock.py` interface above.**

- [ ] **Step 4: Implement the base class.** In `build_tdi_tracks`, after `layout` is final (after `:1948`) and before `np.unique(layout, axis=0, ...)` (`:1949`): when `origins = self._response_origins(merger_time, number of binaries)` is not `None`, append the column `np.unique(origins, return_inverse=True)[1]` to `layout`. Each key's origin is `float(origins[first binary of the group])`; it goes to `_build_rows(..., epoch=...)` on the single-key path (`:1955`) and in the parts loop (`:1969`), and to `batched(..., epochs=[...])` at `:1974` and `:2017`. `_response_at_nodes` takes its ordinary branch for `epoch is None` and `response_at_epoch(..., epoch)` otherwise; it no longer calls `getattr(self, "response_epoch", None)`.

- [ ] **Step 5: List every other reader of the setting.** `grep -rn "response_epoch" $N/src $N/scripts $N/tests`. Every use outside this task's files must be a comparison, a keyword pass-through or a record field; any arithmetic on `waveform.response_epoch` is a bug now that it can be a string. Put the classified list in the task report (Task 2 fixes `ragged_tdi.py` and `jax/reftemplate/mbh.py`).

- [ ] **Step 6: Run.** `$PY -m pytest tests/test_mbh_merger_day_epoch.py -q` → all pass. `$PY -m pytest tests/test_mbh_response_epoch.py -q -k "fixed_epoch or single"` → pass. `$PY -m pytest tests/test_native_knot_grid.py -q` → pass unchanged. `$PY -m pytest tests/test_tdionfly_wrapper_conditioning.py -q -k "BatchRowTest or OnTheFlyWrapperTest or SplineFitTest"` → pass unchanged.

- [ ] **Step 7: Commit.** `git -C $N add src/lisatools/response/local_clock.py src/lisatools/sources/waveformbase.py tests/test_mbh_response_epoch.py tests/test_mbh_merger_day_epoch.py`, then commit "Add the per-row merger-day response origin and group rows by origin" with the trailer.

---

### Task 2: Ragged and JAX adapters grouped by origin (native part light, JAX part HEAVY)

**Files:**
- Modify: `$N/src/lisatools/response/ragged_tdi.py` (`_batch_responses`)
- Modify: `$N/src/lisatools/jax/reftemplate/mbh.py` (`response_waveform`: `at_nodes`, `batch_responses`)
- Modify: `$N/tests/test_mbh_response_epoch.py` (native and jax branches of `project`), `$N/tests/test_mbh_merger_day_epoch.py` (adapters), `$N/tests/test_jax_reftemplate.py:257-294` only if its calls need the new keyword (they pass no epoch, so they should not)

**Interfaces:**
- Consumes: Task 1's hook contract and `with_response_epoch`.
- Produces:
  - `ragged_tdi._batch_responses(waveform, inputs, fill_splines, epochs=None)`: inputs grouped by distinct epoch in first-seen order; one `TDIonTheFly(..., _orbit_epoch=e)` and one grouped kernel call per distinct epoch; outputs returned in input order. `epochs=None` is today's single ordinary-clock call. Does not read `waveform.response_epoch`.
  - In `response_waveform(waveform)`: `at_nodes(t, x, amp, phase, sky, fill_splines, epoch=None)` and `batch_responses(wf, inputs, fill_splines, epochs=None)`. One `OrbitsWrapJAX(*orbit_arguments(args, epoch))` per distinct epoch, kept in a dict inside the adapter; the group key becomes `(epoch, x_cap, t_cap)`. Neither closure reads the waveform's setting, so `port.with_response_epoch(origin)` is a valid port.

- [ ] **Step 1: Write the failing tests.**
  - `tests/test_mbh_response_epoch.py::check_projection`: native → `_batch_responses(waveform, inputs, False, epochs=[epoch] * len(inputs))`; jax → `port._batch_responses(port, inputs, False, epochs=[...])`. Add, for both adapters, one call with two origins on the `source` waveform: `inputs = far`, `epochs` alternating `epoch` and `epoch + 2.0**20` over the rows. Each output must equal (`assert_array_equal` on `x`, `tdi_amp`, `tdi_phase`, `phase_ref`) the output of a call made with that row and its epoch alone, with the rows in the original and in the reversed order (grouping by origin changes no row).
  - `tests/test_mbh_merger_day_epoch.py`: `wave(setting, adapter)` returns `with_ragged_response(wf)` for `"native"` and `response_waveform(wf)` for `"jax"` (`pytest.importorskip("jax")`). Parametrize `test_each_row_equals_its_single_result_across_two_origins` and `test_origin_after_and_before_the_whole_window` on `adapter in ("single", "native", "jax")`; in the second, `ordinary` is the same adapter with `response_epoch=None`, bound `1e-8` as in Task 1. Add `test_jax_adapter_traces_once_per_origin`: with `response_rows` from `lisatools.jax.reftemplate.mbh`, build tracks at `params(TC - 60.0)`, record `response_rows._cache_size()`, build `params(TC - 30.0)` (same origin) → size unchanged; build `params(TC + 60.0)` (new origin) → size larger.
- [ ] **Step 2: Run and see them fail (light part).** `$PY -m pytest tests/test_mbh_merger_day_epoch.py -q -k "single or native"` → the native cases fail (`_batch_responses` has no `epochs`).
- [ ] **Step 3: Implement the two adapters.**
- [ ] **Step 4: Run (light).** `$PY -m pytest tests/test_mbh_merger_day_epoch.py -q -k "single or native"` → pass. `$PY -m pytest tests/test_mbh_response_epoch.py -q -k "fixed_epoch or single or native"` → pass. `$PY -m pytest tests/test_mbh_ragged_tdi.py -q` → pass unchanged.
- [ ] **Step 5: Commit** the four files (explicit paths): "Group the ragged and JAX delayed responses by response origin".
- [ ] **Step 6 [HEAVY]:** `JAX_PLATFORMS=cpu JAX_ENABLE_X64=true $PY -m pytest tests/test_mbh_merger_day_epoch.py -q`, then `... $PY -m pytest tests/test_mbh_response_epoch.py -q`, then `... $PY -m pytest tests/test_jax_reftemplate.py -q -k "ragged or padded"` → all pass (CUDA cases skip on this machine).

---

### Task 3: `PhenomTHMTDIOnFlyWaveform` defaults (light guards, HEAVY behaviour)

**Files:**
- Modify: `$N/src/lisatools/sources/bbh/waveform.py:546-565` (docstring), `:569-648` (`__init__`), `:650-685` (`_production_support`), `:747-767` (`kwargs`)
- Modify: `$N/src/lisatools/sources/bbh/merger_response.py` (one new function)
- Modify: `$N/tests/test_tdionfly_wrapper_conditioning.py:104-137` (light constructor tests; `_phentax_onfly`)
- Create: `$N/tests/test_mbh_onfly_defaults.py` (heavy)

**Interfaces:**
- Consumes: Task 1 (`response_epoch` setting, `_response_origins`).
- Produces:
  - `PhenomTHMTDIOnFlyWaveform.__init__(self, waveform_kwargs, Tobs, start_freq=None, ref_freq=None, use_reference_time=True, use_coalescence_time=False, *args, waveform_delta_t=None, buffer_time=None, merger_response="production", merger_backend="array", merger_order=20, response_epoch="merger_day", **kwargs)`; attribute `self.merger_order: int`.
  - Missing buffer (`merger_response == "production"` and `buffer_time` is `None` or `0`), raised before any other initialisation, exact text: `"PhenomTHMTDIOnFlyWaveform defaults to merger_response='production', which needs the production buffer: pass buffer_time=<the pyResponse buffer_time in seconds>, or opt out with merger_response='onfly'."`
  - `merger_order` must be a positive `int` (not `bool`): else `ValueError` containing `"merger_order"`.
  - `merger_response.minimum_receiver_buffer(orbits, dt: float, order: int) -> float` [s]: `(int(R_max * C_inv) + 12 * order + 2 * int(100.0 * (1.0 / dt))) * dt` with `R_max` the largest spacecraft radius of `orbits.x_base` (write the sampling-frequency product as the receiver does, so both truncate alike). It mirrors the receiver's own call-time condition (`src/lisatools/response/directresponse.py:599-617`: `int(t_buffer / dt) - 2 * (int(100 * fs) + 4 * order) >= int(R_max * C_inv) + 4 * order`). The constructor, after `TDTDIOnFlyWaveformBase.__init__` and before the phentax set-up, raises `ValueError` containing `"buffer_time"` and the minimum in seconds when `int(buffer_time / self.dt) * self.dt < minimum`. Do not edit `directresponse.py`.
  - `waveform._check_uniform_step(step_s: float, dt: float) -> None` (module function): raises `ValueError` containing `"uniform step"` when `abs(step_s - dt) > 1e-9 * dt`. `_production_support` calls it per row with `phentax.waveform.mass_to_second(params.Mdelta_t, params.total_mass)`.
  - The `self.dt != 5.0` guard (`:618-619`) is deleted. The receiver is built with `order=self.merger_order` (`:641`).
  - `kwargs` always contains `response_epoch` (the setting), `merger_response`, `merger_backend`, `merger_order`, `waveform_delta_t`, `buffer_time`; and `waveform_kwargs["coarse_graining_scale_factor"]` whenever `self.waveform.coarse_grain`.
  - Unchanged: `build_tdi_tracks` and `evaluate_tdi_tracks` keep raising under the bounded merger; `merger_backend="jax"` still requires `"production"`.

- [ ] **Step 1: Write the failing light tests** in `tests/test_tdionfly_wrapper_conditioning.py::OnTheFlyWrapperTest` (constructor arguments as `test_phentax_adapter_needs_zero_inclination`, `:104-114`, plus `orbits=EqualArmlengthOrbits(force_backend="cpu")`):
  - `test_default_needs_the_production_buffer`: no `buffer_time`, and `buffer_time=0`, each `assertRaisesRegex(ValueError, r"buffer_time=.*merger_response='onfly'")`.
  - `test_receiver_buffer_is_checked_at_construction`: with `m = minimum_receiver_buffer(orbits, dt, 20)`: at `dt=5.0`, `m == (int(R_max * C_inv) + 280) * 5.0` and `minimum_receiver_buffer(orbits, 5.0, 10) == m - 600.0`; at `dt=2.5`, `minimum_receiver_buffer(orbits, 2.5, 20) == (int(R_max * C_inv) + 320) * 2.5`; constructing with `buffer_time=m - dt` raises `ValueError` matching `"buffer_time"` at both cadences (compute `R_max` in the test from `orbits.x_base` as the receiver does).
  - `test_settings_are_validated`: `response_epoch="auto"` → `ValueError` `"response_epoch"`; `merger_order=0`, `2.5`, `True` → `ValueError` `"merger_order"`; `merger_response="onfly", merger_backend="jax"` → the existing error.
  - `test_uniform_step_check`: `_check_uniform_step(5.0, 5.0)` and `_check_uniform_step(2.5 * (1 + 1e-12), 2.5)` return; `_check_uniform_step(5.0 * (1 + 1e-6), 5.0)` raises `ValueError` matching `"uniform step"`.
  - `_phentax_onfly` (`:117-137`) is a track-API fixture: add `merger_response="onfly"`.

- [ ] **Step 2: Write the heavy test file** `tests/test_mbh_onfly_defaults.py`. Builder (the compact configuration of `tests/test_mbh_merger_device.py:22-35`):

```python
EPOCH, DT = 1_000_000.25, 5.0
PARAMS = (4e5, 3e5, 0.1, -0.2, 30000., 0.2, 0.7, 0.31, 1.2, -0.1, 6002.5)
ORIGIN = 1036800.0            # rint((EPOCH + 6002.5) / 86400) = 12 days: after the whole 10240 s window
STRADDLE = 987597.25          # STRADDLE + 6002.75 = 993600 s = 11.5 days

def onfly(t0=EPOCH, dt=DT, **changes):
    settings = dict(
        waveform_kwargs=dict(coarse_grain=True, higher_modes=[33]), Tobs=20000., start_freq=1e-3,
        waveform_t0=t0, data_td_settings=TDSettings(round(10240 / dt), dt, t0=t0, force_backend="cpu"),
        orbits=EqualArmlengthOrbits(force_backend="cpu", linear_interp_setup=False, dt=3600.),
        tdi_generation="2nd generation", stft_dt=640., force_backend="cpu", buffer_time=4500.)
    return PhenomTHMTDIOnFlyWaveform(**{**settings, **changes})

def placed(wf, *params):      # the template on the data grid: comparable alone and in a batch
    template, freqs, starts = wf(*params)
    return segment_grid(wf).place(template, starts), freqs
```

Tests (module skipped unless `phentax_available`):
  - `test_constructor_defaults`: `wf = onfly()`; `wf.merger_response == "production"`, `wf.response_epoch == "merger_day"`, `wf.merger_order == 20`, `wf.merger_backend == "array"`, `wf._merger_receiver.response.order == 20`; `wf.kwargs` contains `response_epoch="merger_day"`, `merger_response="production"`, `merger_backend="array"`, `merger_order=20`, `buffer_time=4500.`; `wf._response_origins(np.array([6002.5]), 1).tolist() == [ORIGIN]`.
  - `test_each_default_changes_the_output`: `gold = placed(onfly(), *PARAMS)[0]`, `np.abs(gold).max() > 0`; for each of `dict(response_epoch=None)`, `dict(merger_response="onfly")`, `dict(merger_order=10)`: `np.abs(placed(onfly(**c), *PARAMS)[0] - gold).max() > 0`; `placed(onfly(response_epoch=ORIGIN), *PARAMS)[0]` is `assert_array_equal` to `gold`. Record the three relative differences in the report.
  - `test_rebuild_from_kwargs_is_bit_identical`: for `c in ({}, dict(response_epoch=None, merger_response="onfly"), dict(response_epoch=ORIGIN, merger_order=10))`: `wf = onfly(**c)`, `twin = type(wf)(**wf.kwargs)`; all three fields of `wf(*PARAMS)` and `twin(*PARAMS)` are `assert_array_equal`; `twin.kwargs[k] == wf.kwargs[k]` for the five setting keys above; `twin.waveform.coarse_graining_scale_factor == wf.waveform.coarse_graining_scale_factor`.
  - `test_batch_rows_equal_their_single_result_across_two_origins`: merger times `(6002.0, 6002.5, 6003.0)` on `t0=STRADDLE`; `wf._response_origins(np.array([6002.0, 6002.5, 6003.0]), 3).tolist() == [950400.0, 950400.0, 1036800.0]`; for `c in ({}, dict(merger_response="onfly"))`: the batch (columns of length 3, other parameters of `PARAMS`) and each row alone are `assert_array_equal` after `placed`, fields and `start_freqs`.
  - `test_second_cadence_builds_the_bounded_merger`: `onfly(dt=2.5)` constructs (it used to raise "requires dt=5 s"), its template is finite and non-zero, and differs from `onfly(dt=2.5, merger_response="onfly")`.

- [ ] **Step 3: Run the light tests and see them fail.** `$PY -m pytest tests/test_tdionfly_wrapper_conditioning.py -q -k OnTheFlyWrapperTest`.
- [ ] **Step 4: Implement** the constructor, the two checks, the receiver order, `kwargs` and the docstring (state the new defaults, both opt-outs `merger_response="onfly"` and `response_epoch=None`, that `buffer_time` is required by default, that the merger cadence is the data `dt`, and `merger_order`).
- [ ] **Step 5: Run (light).** `$PY -m pytest tests/test_tdionfly_wrapper_conditioning.py -q -k "OnTheFlyWrapperTest or BatchRowTest or SplineFitTest"` → pass. `$PY -m pytest tests/test_l2d_td.py -q` → pass (settings-side keyword validation sees the two new keywords).
- [ ] **Step 6: Commit** `src/lisatools/sources/bbh/waveform.py`, `src/lisatools/sources/bbh/merger_response.py`, the two test files: "Default the MBHB on-the-fly waveform to the merger-day clock and the bounded merger".
- [ ] **Step 7 [HEAVY]:** `JAX_PLATFORMS=cpu JAX_ENABLE_X64=true $PY -m pytest tests/test_mbh_onfly_defaults.py -q` → 5 pass. Then `... $PY -m pytest tests/test_mbh_merger_device.py -q` → pass unchanged (`:64-65` already hold). If `test_batch_rows_...` fails for the `"onfly"` variant only, stop and report: it is the spec's batch-identity acceptance.

---

### Task 4: Heterodyned templates: the reference's day, and `native_hermite` by default (light)

**Files:**
- Modify: `$N/src/lisatools/sources/bbh/reftemplate.py:93-104,115-136,165-220,263-290`
- Modify: `$N/src/lisatools/sources/bbh/native_heterodyne.py:442-464` (`__init__`), `:520-522` (`set_reference`)
- Modify: `$N/tests/test_mbh_native_heterodyne.py:87-116` and new tests there

**Interfaces:**
- Consumes: `with_response_epoch`, `MERGER_DAY`, `merger_day_origin` (Task 1); the adapters' origin-free closures (Task 2).
- Produces:
  - `mbh_heterodyned_template(waveform, *, method="native_hermite", response_grid=None, fallback=None, ...)` (other keywords unchanged). `method="sparse"` stays available and still raises for a bounded-merger waveform (`:175-181`, text unchanged).
  - `reftemplate._ReferenceClock(waveform, tracks, full, generator)` with attributes `tracks`, `full`, `generator` (initially the objects given) and `set(self, params, kwargs) -> None`. `set` does nothing unless `getattr(waveform, "response_epoch", None) == MERGER_DAY`. Otherwise it takes the reference merger time from `kwargs["merger_time"]` when present and not `None`, else `params[-1]`; more than one element raises `ValueError("The reference must be one template")`; `origin = float(merger_day_origin(waveform.waveform_t0, merger_time)[0])`; each of the three **original** objects whose own `response_epoch == MERGER_DAY` is replaced by `obj.with_response_epoch(origin)`, any other object (a dense fallback, a plain callable, `None`, a waveform with a float or `None` setting) is kept as given.
  - The factory's `on_grid` calls `clock.generator`; the sparse `tracks_of` calls `clock.tracks.build_tdi_tracks`.
  - `NativeHermiteTemplate.__init__(..., reference_clock=None)`; `set_reference` starts with `if self._reference_clock is not None: self._reference_clock.set(params, kwargs); self.waveform = clock.tracks; self._full_reference_waveform = clock.full`. `JaxNativeHermiteTemplate` inherits it (`jax/reftemplate/native.py:243-246` calls `super().set_reference`).
  - Sparse path: the factory returns a `HeterodynedTemplate` subclass defined in `sources/bbh/reftemplate.py` whose `set_reference(*params, **kwargs)` calls `clock.set(params, kwargs)` then `super().set_reference(*params, **kwargs)`. `lisatools/reftemplate/core.py` is not edited.
  - Before the first `set_reference`, `fallback(...)` uses the waveform's own setting (per-row day).

- [ ] **Step 1: Write the failing tests** in `tests/test_mbh_native_heterodyne.py`:
  - `test_opt_in_and_matching_fallback` (`:87-101`): `:89` becomes `assert isinstance(mbh_heterodyned_template(wf), NativeHermiteTemplate)`; `:90` unchanged.
  - `test_response_grid_only_changes_correction_tracks` (`:109-110`): the raising call becomes `mbh_heterodyned_template(wf, method="sparse", response_grid=policy)`; add `het = mbh_heterodyned_template(wf, response_grid=policy)` is a `NativeHermiteTemplate`.
  - Fake for the clock tests:

```python
class DayWaveform(Waveform):                 # data_t0 = 1000.5, 64 s of data
    waveform_t0 = 43198.0                    # merger_time 0.0 -> day 0; 4.0 -> 43202 s -> day 1
    response_epoch = "merger_day"
    def __init__(self):
        super().__init__(); self.seen = []
    def with_response_epoch(self, setting):
        bound = copy(self); bound.response_epoch = setting; return bound   # shares self.seen
    def build_tdi_tracks(self, intrinsic, **kwargs):
        self.seen.append(self.response_epoch)
        return super().build_tdi_tracks(intrinsic, **kwargs)
```

  - `test_reference_day_is_shared_by_reference_proposals_and_fallback`: `het = mbh_heterodyned_template(wf)`; `het.set_reference(0.0, merger_time=0.0)`; `het(0.0, merger_time=4.0)`; `het.fallback(0.0, merger_time=4.0)`; `assert wf.seen and set(wf.seen) == {0.0}`. Then `het.set_reference(0.0, merger_time=4.0)`; `wf.seen[-1] == 86400.0`; `wf.response_epoch == "merger_day"` (the caller's object is never changed). Then `het.set_reference(0.0, merger_time=0.0)`; `wf.seen[-1] == 0.0` (re-derived from the original objects).
  - `test_fixed_and_ordinary_settings_are_left_alone`: with `wf.response_epoch = 7.0` and with `None`: after `set_reference(0.0, merger_time=4.0)` and one proposal, `set(wf.seen) == {7.0}` and `{None}`. The plain `Waveform()` (no `response_epoch` attribute) passes every existing test unchanged.
  - `test_reference_clock_unit`: `clock = _ReferenceClock(wf, wf, None, other)` with `other = object()`: after `clock.set((0.0,), {"merger_time": 4.0})`, `clock.tracks.response_epoch == 86400.0`, `clock.full is None`, `clock.generator is other`; `clock.set((0.0, 0.0), {})` (last positional) gives `0.0`; `clock.set((0.0,), {"merger_time": np.array([0.0, 4.0])})` raises `ValueError` matching `"one template"`.
  - `test_sparse_template_shares_the_reference_day`: `het = mbh_heterodyned_template(wf, method="sparse")`; `with mock.patch.object(HeterodynedTemplate, "set_reference") as core: het.set_reference(0.0, merger_time=4.0)`; `core.assert_called_once_with(0.0, merger_time=4.0)`; `het.fallback(0.0, merger_time=0.0)`; `wf.seen == [86400.0]`.
- [ ] **Step 2: Run and see them fail.** `$PY -m pytest tests/test_mbh_native_heterodyne.py -q` (the Mojito case in that file stays skipped: do not set its environment variable).
- [ ] **Step 3: Implement** `_ReferenceClock`, the factory wiring (the `native_hermite requires the same waveform` check at `:173-174` keeps comparing the caller's objects), the template hook, the sparse subclass, the default, and the docstring (`:115` default, `:127-130`, plus one sentence on the reference's day).
- [ ] **Step 4: Run.** `$PY -m pytest tests/test_mbh_native_heterodyne.py -q` → pass. `$PY -m pytest tests/test_native_knot_grid.py -q` → pass.
- [ ] **Step 5: Commit** the three files: "Keep the reference's merger day in the MBHB heterodyned templates; default to native_hermite".

---

### Task 5: Existing MBHB tests under the new defaults (HEAVY sweep)

**Files (modify, in `$N/tests/`):** `test_mbh_heterodyned_template.py`, `test_mbh_heterodyned_keywords.py`, `test_mbh_response_support.py`, `test_mbh_merger_response.py`, `test_mbh_onfly_tracks.py`, `test_mbh_native_support.py`, `test_mbh_native_device_dispatch.py`, `test_mbh_hermite_signal.py`, `test_mbh_knot_timing.py`, `test_jax_reftemplate.py`, `test_mbh_onfly_gpu.py`, `test_mbh_stft_preset.py` (expected: no change).

**Interfaces:** Consumes Tasks 1-4. Produces nothing new.

Rules, applied site by site (the sites: `grep -n "PhenomTHMTDIOnFlyWaveform(\|mbh_heterodyned_template(" tests/<file>`):

| Site | Change |
|---|---|
| `PhenomTHMTDIOnFlyWaveform(` with no `merger_response=` and no `buffer_time` (e.g. `test_mbh_heterodyned_template.py:43-66` `_waveform`, `test_mbh_onfly_tracks.py`, `test_mbh_onfly_gpu.py`) | add `merger_response="onfly"` in the fixture (overridable through its `**kwargs`) |
| `PhenomTHMTDIOnFlyWaveform(` that already passes `merger_response=` | none |
| `mbh_heterodyned_template(x)` that relied on the sparse default: `test_mbh_heterodyned_template.py:123,170,245,263` and the three `FactoryInputTest` cases `:92-114`, `test_mbh_response_support.py:137`, `test_mbh_heterodyned_keywords.py:32`, any call in `test_jax_reftemplate.py` without `method=` | add `method="sparse"` |
| assertion on an error text or a default that this plan changes on purpose (`test_mbh_merger_response.py:279-291` "full-knot" / "summed XYZ" texts are kept; a test asserting `"requires dt=5 s"` or `"merger_response" not in kwargs`) | update to the new behaviour, quoting the new value from Task 3 |
| a tolerance that fails only because the clock is now local | pin `response_epoch=None` in that fixture, report file, test and measured value |

- [ ] **Step 1:** Apply the rules. Do not change any tolerance or delete any assertion.
- [ ] **Step 2 (light):** `$PY -m pytest tests/test_mbh_heterodyned_template.py -q -k FactoryInputTest` → pass; `$PY -m pytest tests/test_mbh_stft_preset.py -q` → pass unchanged; `$PY -m pytest tests/test_mbh_heterodyned_keywords.py -q` → pass.
- [ ] **Step 3: Commit** the changed test files (explicit paths): "Pin the historical settings in the MBHB track and sparse-template fixtures".
- [ ] **Step 4 [HEAVY], one process per file, in this order, each with `JAX_PLATFORMS=cpu JAX_ENABLE_X64=true $PY -m pytest <file> -q`:** `tests/test_tdionfly_wrapper_conditioning.py`, `tests/test_mbh_response_support.py`, `tests/test_mbh_onfly_tracks.py`, `tests/test_mbh_merger_response.py`, `tests/test_mbh_native_support.py`, `tests/test_mbh_native_device_dispatch.py`, `tests/test_mbh_hermite_signal.py`, `tests/test_mbh_knot_timing.py`, `tests/test_mbh_heterodyned_template.py`, `tests/test_jax_reftemplate.py`, `tests/test_jax_phenom_waveform.py`, `tests/test_mbh_merger_run2_device.py`. Expected: the same pass / skip counts as on `$W` at the base commit (take the base counts from the last recorded run in `$W/HANDOFF.md`, read only; where none is recorded, report the new counts as the baseline). Fix failures with the table above in a follow-up commit; anything the table does not cover is reported, not patched. `tests/test_mbh_merger_response.py` now runs `native_hermite` with the bounded merger and the reference's day on real waveforms: its existing tolerances are the acceptance of decision 3 beyond the fakes of Task 4.

---

### Task 6: Validation drivers, harness pins and documentation (light)

**Files (modify, in `$N`):**
- Rebuild sites: `scripts/validation/response_parity/mbhb_output_catalogue.py:34`, `scripts/validation/response_parity/mbhb_public_merger.py:32`, `scripts/validation/response_parity/production_merger/measure.py:110`, `scripts/validation/response_parity/production_merger/clocks.py:89`
- Harness: `scripts/validation/mojito_sources.py:438-454`, `scripts/validation/correction_backend_results/mbhb19_response_baseline.py:97`, `scripts/validation/mbh_native_patch.py:157`
- Direct constructions (`grep -rn --include='*.py' "PhenomTHMTDIOnFlyWaveform(" scripts`): `scripts/mbh/direct_stft_spike.py`, `scripts/mbh/mbh_onfly_vs_pyresponse_repro.py`, `scripts/mbh/mbh_ratio_grid_spike.py`, `scripts/mbh/mbh_ratio_spike.py`, `scripts/validation/heterodyned_templates.py:450`, `scripts/validation/mbh_response_prehistory.py:77`, `scripts/validation/response_parity/mbhb_interior.py:113,159`, `scripts/validation/response_parity/mbhb_merger_grid.py`, and any other the grep shows
- Docs: `docs/reftemplate/guide.md:12-14,59,77,138,156-158`, `docs/reftemplate/response-parity.md:32-41,136-142,155-159`, `docs/reftemplate/porting.md:28-31`, `scripts/validation/response_parity/mbhb_output_results/README.md` (one dated note only)

**Interfaces:** Consumes Task 3 (`kwargs` now always carries `merger_response`, `merger_backend`, `merger_order`, `response_epoch`).

- [ ] **Step 1: Rebuild sites.** `type(x)(**settings, merger_response="production")` becomes `type(x)(**{**settings, "merger_response": "production"})` at the four lines (a duplicate keyword is a `TypeError` now). `mbhb_output_catalogue.py:29-31` and `heldout_clock.py:67-73` (`dict(ordinary.kwargs, response_epoch=epoch)`) need no change.
- [ ] **Step 2: Harness pins (the recorded receipts were made with the old defaults).** In `mojito_sources.mbh_waveform` add `merger_response="onfly", response_epoch=None` to the base `kw` dict before `kw.update(overrides)` (callers such as `mbh_knot_timing.prepare:180-186` still override both; `tests/test_mbh_stft_preset.py:117-120` asserts only the forwarded overrides). In `mbhb19_response_baseline.prepare` build the ordinary object as `bbh.PhenomTHMTDIOnFlyWaveform(**kwargs, merger_response="onfly", response_epoch=None)`. In every direct construction listed above that passes no `merger_response=`, add `merger_response="onfly", response_epoch=None`. In script calls of `mbh_heterodyned_template(` without `method=` that were written for the sparse default (`mbh_native_patch.py:157` and any other the grep `mbh_heterodyned_template(` shows), add `method="sparse"`.
- [ ] **Step 3: Verify (light).** `$PY -m py_compile <each changed script>` exits 0. `$PY -m pytest tests/test_mbh_stft_preset.py -q` → pass. `grep -rn --include='*.py' "kwargs, merger_response\|settings, merger_response\|options, merger_response\|opts, merger_response" $N/scripts` → no output.
- [ ] **Step 4: Docs.** Each listed passage states: both options are the default; the two opt-outs; `buffer_time` is required by default and what the error says; the per-row merger-day rule, why `waveform_t0` alone is not the origin (Run 2 sets it to 97729089.327664 s for every source, 92-713 days before the mergers) and that a heterodyned template keeps the reference's day; `native_hermite` with full knots is the template default and `method="sparse"` needs `merger_response="onfly"`; the 5 s restriction is gone (cadence = data `dt`, receiver order `merger_order`). In `mbhb_output_results/README.md` add one line dated 2026-12-11 saying variant d is now the constructor default; change no recorded number or command. Do not edit `docs/reftemplate/run2-validation.md`.
- [ ] **Step 5: Commit** (explicit paths, scripts and docs in two commits): "Keep the validation drivers on their recorded settings under the new MBHB defaults" and "Document the MBHB on-the-fly defaults".

---

### Task 7: Direct branch: port the local clock (light)

**Files (in `$D`):** `src/lisatools/sources/waveformbase.py`, `src/lisatools/response/local_clock.py` (new), `src/lisatools/response/tdionfly.py`, `src/lisatools/sources/bbh/waveform.py`, `tests/test_mbh_response_epoch.py` (new, trimmed)

- [ ] **Step 1:** `git -C $D status --short` shows exactly ` M scripts/validation/mojito_sources.py` and `?? scripts/mbh/compare_direct_stft_pyresponse.py`; repeat this check after every commit of Tasks 7-9.
- [ ] **Step 2:** `git -C $D cherry-pick 3b4d62d2` ("Expose detector-node response evaluation on on-the-fly waveforms", `waveformbase.py` only). Expected clean. A conflict means the branch moved: stop and report. Add the trailer with `git -C $D commit --amend --no-edit --trailer "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"`.
- [ ] **Step 3:** `git -C $D cherry-pick -n f5d43a9b`. Expected: `src/lisatools/response/ragged_tdi.py` and `src/lisatools/jax/reftemplate/mbh.py` have no target on this branch (neither file exists): `git -C $D rm` whatever of the two the pick left in the index or the tree. Resolve `src/lisatools/sources/bbh/waveform.py` by hand if it conflicts (the branch's `kwargs` at `:748` and its `get_amp_phase` differ; take only the epoch lines of the commit). Trim `tests/test_mbh_response_epoch.py` to `test_fixed_epoch` and the `"single"` adapter (CPU and CUDA); `tests/test_mbh_ragged_tdi.py` does not exist here, so copy its `groups(xp)` helper from `$W/tests/test_mbh_ragged_tdi.py` into the trimmed file and drop the `_batch_responses` import.
- [ ] **Step 4:** `$DPY -m pytest tests/test_mbh_response_epoch.py -q` → `test_fixed_epoch` and `test_response_epoch_cpu[single]` pass, CUDA skips.
- [ ] **Step 5: Commit** the five paths: "Allow a fixed response-local epoch for MBHB delayed TDI evaluation (port of f5d43a9b; the ragged and JAX adapters have no target here)".

---

### Task 8: Direct branch: the same defaults (light guards, HEAVY behaviour)

**Files (in `$D`):** `src/lisatools/response/local_clock.py`, `src/lisatools/sources/waveformbase.py` (`build_tdi_tracks` `:1912-1945`, `_build_rows` `:1966`, `_response_at_nodes`), `src/lisatools/sources/bbh/waveform.py`, `src/lisatools/sources/bbh/merger_response.py`, `src/lisatools/sources/bbh/reftemplate.py`, `tests/test_mbh_response_epoch.py`, `tests/test_mbh_merger_day_epoch.py` (new), `tests/test_tdionfly_wrapper_conditioning.py`, `tests/test_mbh_onfly_defaults.py` (new)

**Interfaces:** identical to Tasks 1 and 3 (same names, signatures, texts and values), with these differences:
- No `_batch_responses`, no `_prepare_response_rows`: the origin goes `build_tdi_tracks` → `_build_rows(..., nodes=None, epoch=None)` → `_response_at_nodes(..., fill_splines, epoch=None)`.
- `build_tdi_tracks` keeps this branch's error text under the bounded merger (it names `MBHDirectSTFT`).
- `mbh_heterodyned_template` here has no `method=` and no native Hermite, so decision 7 cannot be applied (see "Controller calls" and open question 1). It gets: (a) `_ReferenceClock` and the `HeterodynedTemplate` subclass exactly as Task 4's sparse path; (b) an early `ValueError` when `getattr(waveform, "merger_response", "onfly") == "production"`, text: `"mbh_heterodyned_template corrects raw mode tracks, which omit the bounded merger: build the waveform with merger_response='onfly', or use MBHDirectSTFT."`

- [ ] **Step 1:** In `$N`, note the hashes of the Task 1 and Task 3 commits. In `$D`: `git -C $D cherry-pick -n <task-1 hash>`; conflicts in `waveformbase.py` are expected (different hook structure): resolve by hand to the interface above; drop the `"native"` / `"jax"` parametrizations and the JAX trace test from `tests/test_mbh_merger_day_epoch.py`. Run `$DPY -m pytest tests/test_mbh_merger_day_epoch.py -q` and `$DPY -m pytest tests/test_mbh_response_epoch.py -q` → pass. Commit by explicit path.
- [ ] **Step 2:** `git -C $D cherry-pick -n <task-3 hash>`; resolve `bbh/waveform.py` by hand. In `tests/test_mbh_onfly_defaults.py` keep the five tests, but in `test_batch_rows_equal_their_single_result_across_two_origins` keep only the default variant: on this branch phentax modes are solved for the whole batch (`df5b5d82` is not here), so the `"onfly"` variant is not bit-identical and is not asserted (open question 2). Run `$DPY -m pytest tests/test_tdionfly_wrapper_conditioning.py -q -k "OnTheFlyWrapperTest or BatchRowTest or SplineFitTest"` → pass. Commit.
- [ ] **Step 3:** Template: write `test_template_refuses_the_bounded_merger` (a stand-in with `analysis_domain="STFT"` and `merger_response="production"` raises `ValueError` matching `"MBHDirectSTFT"`) and port Task 4's `test_reference_clock_unit` and `test_sparse_template_shares_the_reference_day` into `tests/test_mbh_heterodyned_template.py` beside `FactoryInputTest` (they need no phentax; give the fake the attributes `segment_grid` reads, as `_settings()` there does). Implement. `$DPY -m pytest tests/test_mbh_heterodyned_template.py -q -k "FactoryInputTest or refuses or reference_clock or sparse_template"` → pass. Commit.
- [ ] **Step 4 [HEAVY]:** `JAX_PLATFORMS=cpu JAX_ENABLE_X64=true $DPY -m pytest tests/test_mbh_onfly_defaults.py -q` → 5 pass.

---

### Task 9: Direct branch: the direct-STFT tests and the Run 2 generators (light + HEAVY)

**Files (in `$D`):** `scripts/mbh/direct_stft_run2.py:138-165`, `tests/test_direct_stft_run2.py:180-202`, `tests/test_mbh_direct_stft.py:343-422`, `tests/test_mbh_direct_merger.py` (expected: no change), `tests/test_mbh_heterodyned_template.py`, `tests/test_mbh_onfly_tracks.py`, `tests/test_mbh_onfly_gpu.py`, the `scripts/mbh/*.py` and `scripts/validation/heterodyned_templates.py` constructions the grep of Task 6 shows on this branch. Not `scripts/validation/mojito_sources.py` (pending user edit, open question 3).

**Interfaces:**
- `generators(src, orbit, preset, block, backend, scale, onfly_buffer="historical")` accepts three values: `"historical"` (pops the buffer; passes `merger_response="onfly", response_epoch=None`), `"production"` (keeps the buffer; passes the same two pins: the recorded configuration), `"defaults"` (keeps the buffer; passes neither keyword). Any other value raises `ValueError`. If the script has a command-line choice for it, add `"defaults"`; the default stays `"historical"`.

- [ ] **Step 1: Failing test** in `tests/test_direct_stft_run2.py::test_run2_block_builds_real_td_settings_and_preserves_physical_parameters`: keep every assertion; add `onfly["merger_response"] == "onfly" and onfly["response_epoch"] is None`; the same for `configured` (`"production"`); `new = run.generators(..., "defaults")[1]`: `new["buffer_time"] == full["buffer_time"]`, `"merger_response" not in new`, `"response_epoch" not in new`; `"typo"` raises `ValueError`. Run `$DPY -m pytest tests/test_direct_stft_run2.py -q` → fails; implement; → pass.
- [ ] **Step 2: `tests/test_mbh_direct_stft.py::PhentaxTest`.** Keep the existing instance, with `merger_response="onfly", response_epoch=None` added, for the two existing tests (unchanged assertions, `TOL` and `2 * TOL`). Add a second instance built with `buffer_time=15000.0` and no other new keyword (the defaults) and its adapter `MBHDirectSTFT(default_wf, TOL)`, with two tests: `test_defaults_against_the_dense_template` (same assertions as `test_default_system_against_the_dense_template`, against the default instance's own dense template) and `test_default_batch_rows_are_bit_identical_to_alone` (`np.testing.assert_array_equal(batch[i], alone[0])` for `THETA` and `OTHER`: under the bounded merger the adapter works row by row). `FallbackTest` (`:291-340`): where it builds `mbh_heterodyned_template` on a stand-in, the stand-in has no `merger_response`, so nothing changes.
- [ ] **Step 3:** Apply Task 5's table to `tests/test_mbh_heterodyned_template.py` (`_waveform`), `tests/test_mbh_onfly_tracks.py`, `tests/test_mbh_onfly_gpu.py`, and Task 6 step 2's rule to the scripts listed (no `method=` exists here). `$DPY -m py_compile` on each changed script.
- [ ] **Step 4 (light):** `$DPY -m pytest tests/test_direct_stft_run2.py -q`, then `$DPY -m pytest tests/test_mbh_direct_merger.py -q`, then `$DPY -m pytest tests/test_mbh_direct_stft.py -q -k "not PhentaxTest"` → pass.
- [ ] **Step 5: Commit** by explicit path: "Follow the new MBHB defaults in the direct STFT tests and Run 2 generators".
- [ ] **Step 6 [HEAVY], one process each:** `JAX_PLATFORMS=cpu JAX_ENABLE_X64=true $DPY -m pytest tests/test_mbh_direct_stft.py -q -k PhentaxTest` (30 days at 5 s, two instances), then `tests/test_mbh_merger_device.py`, `tests/test_tdionfly_wrapper_conditioning.py`, `tests/test_mbh_onfly_tracks.py`, `tests/test_mbh_heterodyned_template.py`. If `test_defaults_against_the_dense_template` exceeds `TOL` or the bit-identity test fails, stop and report the numbers.

---

### Task 10: Catalogue spot check on sources 17 and 19 (HEAVY)

**Files:**
- Create: `$N/scripts/validation/response_parity/mbhb_default_spotcheck.py`
- Create (receipts): `$N/scripts/validation/response_parity/mbhb_output_results/defaults/row-17.jsonl`, `row-19.jsonl`
- Modify: `$N/scripts/validation/response_parity/mbhb_output_results/README.md` (append a short "Defaults spot check" section with the table of results)

**Interfaces:**
- Consumes: `prepare(record, row, production_buffer=True)` and `evaluate(model, theta, kw, grid)` (`scripts/validation/mbh_heterodyne_vs_production.py`, `mbh_response_parity.py`), `archived_steps`, `selected_trials` (`mbh_native_hermite.py`), `digest`, `measure_residual` (`response_parity/mbhb_output_changes.py`), exactly as `mbhb_output_catalogue.py:16-39` uses them.
- Produces: `mbhb_default_spotcheck.py --index N --records DIR --frozen FILE --out FILE`, exit status 0 only if every hard check holds.

Script behaviour:
1. `src, _, ordinary, grid, weights, kw, setup, _ = prepare(records / f"row-{N:02d}.jsonl", N, production_buffer=True)`. Default object: `type(ordinary)(**{k: v for k, v in ordinary.kwargs.items() if k not in ("response_epoch", "merger_response", "merger_backend", "merger_order")})`, with the coarse scale factor set as `mbhb_output_catalogue.py:30`. Assert `response_epoch == "merger_day"`, `merger_response == "production"`, `merger_order == 20`.
2. Read `local_origin_s` and the three `point` records from `--frozen` (`combined/row-NN.jsonl`). Hard check: `local_origin_s` equals `{17: 148348800.0, 19: 132796800.0}[N]` and equals the default object's origin of the reference row.
3. Trials: scales `[0, 1, 10]` as `mbhb_output_catalogue.py:37-39`. For each: `fit, info = evaluate(default, theta, kw, grid)` and `pinned_fit, pinned_info = evaluate(default.with_response_epoch(local_origin_s), theta, kw, grid)`; `row_origin = default._response_origins(theta[-1], 1)[0]`.
4. Hard checks: `pinned_info["pixel_sha256"] == frozen["bounded_local_sha256"]` at all three scales; `info["pixel_sha256"] == frozen["bounded_local_sha256"]` at scale 0 and at every scale where `row_origin == local_origin_s`. For row 19 the frozen digests are `95458660aeb7c5f194943ea9930bb3d1813423978d91e81a918ba3829ed67c54` (0), `31dc2c7c1bb6142a4a90461315a822be2a85384451c69327c8b1dc9794cbd7d6` (1x), `0d6e07eeaffa2e5875754f8b4734d2ba9e376396ddc50953e00c4722754a7459` (10x).
5. Where `row_origin != local_origin_s` (the expected per-row versus per-reference difference on a proposal): emit `measure_residual(fit - pinned_fit, weights, [frozen["merger_day"]])` and both origins; no hard check.
6. Emit one `setup` record (integration head, `binary_sha256`, module digests as the catalogue does) and one `point` record per scale.

- [ ] **Step 1:** Write the script. `$PY -m py_compile scripts/validation/response_parity/mbhb_default_spotcheck.py`. Commit it.
- [ ] **Step 2 [HEAVY], row 19 then row 17, one process each** (26-69 s and up to 7.2 GB each on the recorded runs), from `$N`:

```
MOJITO_DATA_PATH=/Volumes/as_storage/mojito/mojito_light_2p5s JAX_PLATFORMS=cpu JAX_ENABLE_X64=true \
  $PY scripts/validation/response_parity/mbhb_default_spotcheck.py --index 19 \
  --records $W/.claude/worktrees/mbh-direct-stft/docs/direct_stft/catalogue-fac6446c \
  --frozen scripts/validation/response_parity/mbhb_output_results/combined/row-19.jsonl \
  --out scripts/validation/response_parity/mbhb_output_results/defaults/row-19.jsonl
```

(`ls /Volumes/as_storage/mojito/mojito_light_2p5s` first; `PYTHONPATH` is set by the launcher.) Expected: exit 0, `binary_sha256` starting `720139e9`.
- [ ] **Step 3: If a digest check fails,** separate the environment from the code before anything else: run the frozen driver at this head, `... $PY scripts/validation/response_parity/mbhb_output_catalogue.py --index 19 --bounded-all --records <same> --out /tmp/claude/row-19-rerun.jsonl`, and compare its `bounded_local_sha256` and `bounded_local.full` (frozen: `0.3423974182154518`, `0.3430890511680198`, `0.3515432130419817`; change errors `0.0034254933901361716` at 1x and `0.03153244907440399` at 10x) with the frozen receipt. If the rerun also differs, the explicit-origin path itself changed: stop and report both sets of numbers. Do not edit the frozen receipts.
- [ ] **Step 4:** Commit the two receipts and the README section.

---

### Task 11: Second cadence (2.5 s) against the dense production reference (HEAVY)

**Files:**
- Create: `$N/scripts/validation/response_parity/mbhb_second_cadence.py`
- Create (receipts): `$N/scripts/validation/response_parity/mbhb_output_results/cadence-2p5s/row-19.jsonl` (and `row-17.jsonl` if memory allows)
- Modify: `$N/docs/reftemplate/response-parity.md` (append the numbers)

**Interfaces:**
- Consumes: `load_stft_preset("run2")` and `STFTPreset` (`scripts/validation/mbh_stft_preset.py`), `load_source`, `orbits`, `DAY` (`mojito_sources.py`), `run2_armlength` (`mojito_run2_noise.py`), `evaluate`, `measure_residual`, `archived_steps`, `selected_trials`, `read_yaml`. Reads `mojito_input/mojito_run_2/global.yaml` and `blocks/{mbh,psd}.yaml`; edits none of them.
- Produces: `mbhb_second_cadence.py --index N --out FILE`.

Script behaviour:
1. Preset: `dataclasses.replace(load_stft_preset("run2"), name="run2-2p5s", sampling_dt=2.5)` (segment 1 day, band `1e-4`-`0.09999` Hz and taper from `global.yaml`, read only).
2. Noise weights, script-side (the Run 2 helper `run2_noise_weights` requires the 5 s analysis cadence and a 2.5 → 5 s decimation, `mojito_run2_noise.py:32-34,57-68`): `XYZSensitivityBackend(orbits=orbit, settings=settings, data_td_settings=td, force_backend="cpu", window_values=grid.window, **kwargs)` with `kwargs` the Run 2 `sensitivity.kwargs` minus `galactic_grid_kwargs`, no filter and no alias response (at 2.5 s the brick is not decimated), `settings = STFTSettings.make_factory(86400.0, 1e-4, 0.09999)(np.broadcast_to(td.t0, (td.N,)), 2.5, "cpu")`, PSD amplitudes from the `psd.yaml` injection, zero foreground; `weights = 2 * settings.df * invC`. Record in the setup line: `noise="Run 2 XYZ sensitivity at 2.5 s, no decimation filters, no alias term"`. If the backend refuses to build without the filter responses, stop and report; do not edit sensitivity code.
3. Models, as `mbhb19_response_baseline.prepare:84-97` with `td = TDSettings(round(src.num * src.dt / 2.5), 2.5, t0=src.t0, force_backend="cpu")`: the dense `PhenomTHMTDIWaveform(**production kwargs ...)` (`order: 20`, `buffer_time: 15000` from the block); the default on-the-fly object (the same keywords without `order` and `run_async`, `coarse_grain=True`, `coarse_graining_scale_factor=12`, `buffer_time` kept, nothing else); the opted-out object (`merger_response="onfly", response_epoch=None` in addition). Assert `preset.checked_grid` passes for all three.
4. Points: scales `[0, 1, 10]` as Task 10. For each model and scale emit `measure_residual(fit - oracle, weights, [day])` and, for scales 1 and 10, the change error `measure_residual((fit - ref_fit) - (oracle - ref_oracle), weights, days)`, exactly as `mbhb_output_catalogue.py:86-95`.
5. Emit elapsed time and peak RSS.

- [ ] **Step 1:** Write the script; `$PY -m py_compile` it; commit.
- [ ] **Step 2 [HEAVY]:** row 19 (expect roughly twice the 5 s memory: watch that 15 GB are free; if the process is killed for memory, report and do not retry with other settings):

```
MOJITO_DATA_PATH=/Volumes/as_storage/mojito/mojito_light_2p5s JAX_PLATFORMS=cpu JAX_ENABLE_X64=true \
  $PY scripts/validation/response_parity/mbhb_second_cadence.py --index 19 \
  --out scripts/validation/response_parity/mbhb_output_results/cadence-2p5s/row-19.jsonl
```

Expected: completes; the constructor does not raise at 2.5 s; every error is finite. Then row 17 if row 19's peak RSS was below 12 GB.
- [ ] **Step 3: Report the numbers** (the spec asks for the numbers, it sets no threshold): the table default / opted-out for full, before-merger and merger-day errors at the three scales and the two change errors, beside the 5 s values of `combined/row-19.jsonl` (`0.3424` reference; `0.0034` and `0.0315` change). Flag, without changing anything, any scale where the default is worse than the opted-out object or where the 10x change error exceeds `0.1`.
- [ ] **Step 4:** Commit the receipts and the `response-parity.md` paragraph.

---

## Controller calls: where the plan differs from the spec, and why

1. **`fixed_epoch` is not changed; `epoch_setting` is added.** `fixed_epoch` also validates the numeric origins handed to the hooks, which must never be a string. `tests/test_mbh_response_epoch.py:13-17` keeps asserting that it rejects `"auto"`; the new assertions are on `epoch_setting`.
2. **Hooks receive the origin; none reads `waveform.response_epoch`.** With a per-row rule the waveform no longer has one origin, and the JAX and ragged adapters are copies whose closures captured the old value. Passing the origin explicitly is also what makes `with_response_epoch` safe on every adapter.
3. **`kwargs` exports more than the spec lists:** also `merger_backend`, and `coarse_graining_scale_factor` whenever coarse graining is on. Today the scale factor is exported only for local or bounded instances (`waveform.py:755`), so an opted-out replica could differ from its parent.
4. **Receiver minimum buffer:** the spec says "keep real checks". The receiver's own check runs at the first call (`directresponse.py:614-617`). The plan mirrors its formula at construction in `merger_response.minimum_receiver_buffer`, so a wrong buffer fails before sampling starts; `directresponse.py` is not edited (shared with dev).
5. **"The four validation drivers"**: four rebuild lines need the dict merge (`mbhb_output_catalogue.py:34`, `mbhb_public_merger.py:32`, `production_merger/measure.py:110`, `production_merger/clocks.py:89`). In addition about a dozen scripts construct the waveform with no buffer and would raise; they are pinned to their recorded settings (Task 6), mostly through one line in `mojito_sources.mbh_waveform`.
6. **Raw track APIs:** no code moves. On integration the internal consumers already use the patch-aware path (`native_heterodyne.py:67`, the guard at `reftemplate.py:175-181`). On the direct branch `MBHDirectSTFT.tracks` already does; the sparse template cannot (item 8).
7. **Direct port by cherry-pick:** `3b4d62d2` applies as is. `f5d43a9b`'s test imports `tests.test_mbh_ragged_tdi.groups`, which does not exist on the direct branch, so the trimmed test carries a copy of that helper. The commits of Tasks 1 and 3 are picked with `-n` and resolved by hand (the hook structure differs); Tasks 2 and the native half of Task 4 have no target there.
8. **Decision 7 cannot be applied on the direct branch:** it has no `native_heterodyne.py` and `mbh_heterodyned_template` has no `method=`. With a default-constructed waveform the sparse template would fail inside `set_reference` with the track API's error. The plan raises an explicit error at the factory instead, pointing to `merger_response="onfly"` and to `MBHDirectSTFT` (open question 1).
9. **Batch identity on the direct branch** holds bit for bit on the default path (the bounded merger works row by row). On the opted-out path with real phentax it does not, because `df5b5d82` ("preserve intrinsic MBHB modes across batch layouts") is not on that branch; this predates the plan (open question 2).
10. **Base commit:** the integration tip is `9d65b508`, one EMRI-only commit after the spec's `04ea049f`; the new worktree starts from the tip.
11. **`direct_stft_run2.generators`** keeps `"historical"` as its default and gains `"defaults"`: the script reproduces recorded receipts, so its default configuration must not move with the constructor's.
12. **Spot check pass criterion** ("reproduce the frozen receipts ... up to the expected per-row vs per-reference origin difference") is made exact: the default object pinned to the frozen origin must give the frozen pixel digests at all three points; the bare default must give them wherever its row origin equals the frozen origin (always at the reference point); elsewhere the difference is measured and reported.
13. **2.5 s noise weights:** the Run 2 noise helper is tied to the 5 s cadence and its decimation filters, so the script builds the same sensitivity backend without filter and alias terms. Both models are scored with the same weights; the numbers are comparable between models, not with the 5 s receipts in absolute value.

## Open questions for the user

**ANSWERED 2026-12-11 (spec decisions 8-10):** (1) port `native_hermite` to the direct branch, so
controller call 8 is void; (2) port `df5b5d82` to the direct branch; (3) the pending `mojito_sources.py`
edit was discarded by the controller, so the historical pin goes in. Tasks 7-9 are replaced or extended by
the direct-branch addendum `docs/superpowers/plans/2026-12-11-mbhb-onfly-defaults-direct.md`. Tasks 0-6,
10-11 stand.

1. **Direct branch, `mbh_heterodyned_template` with a default (bounded-merger) waveform.** Options: (a) explicit error naming `merger_response="onfly"` and `MBHDirectSTFT` (planned, recommended: `MBHDirectSTFT` is that branch's product); (b) port `native_hermite` to the direct branch (large, outside the spec's port list); (c) let the factory switch the waveform to `"onfly"` itself (rejected in the plan: silent change of model).
2. **Direct branch, bit identity alone versus in a batch on the opted-out path.** Options: (a) leave as is and record it (planned, recommended for this change); (b) also port `df5b5d82` to the direct branch as a separate commit after Task 9 (touches `bbh/waveform.py`, `waveformbase.py`, `tests/test_mbh_heterodyned_template.py`; recommended as the follow-up).
3. **Direct worktree's pending edit of `scripts/validation/mojito_sources.py` (`armlength=2.5e9`).** Its `mbh_waveform` needs the same one-line historical pin as on integration, and the file cannot be staged partially. Options: (a) you commit or discard the pending edit first, then the pin is added (recommended); (b) leave the file alone and record that `mbh_waveform` on the direct branch raises without `buffer_time` until then (planned default).

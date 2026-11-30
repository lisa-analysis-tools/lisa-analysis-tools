# MBH on-the-fly round 2 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Remove the 21-mode amplitude-zero bump of `PhenomTHMTDIOnFlyWaveform` at 1x cost, share the sign-through-zero helper in the core, and give the harness a reference whose onset matches B's.

**Architecture:** `signed_amplitude_through_nulls` moves to `response/tdionfly.py`; the MBH adapter applies it to each mode's phase residual against `(m/2) * phi_22` at the end of `get_amp_phase`. The harness builds A from an early start with B's raised-cosine onset. Python only.

**Tech Stack:** Python 3.12, numpy/cupy (`xp`), phentax (JAX), pytest runner over unittest-style tests.

**Spec:** `docs/superpowers/specs/2026-11-27-mbh-onfly-round2-design.md`

## Global Constraints

- Python only; no C++ / CUDA change; runs on the private build `$JOB/tmp/emri_rebase/site_new` (C++ = base).
- `xp`-generic code (numpy or cupy), as in `CLAUDE.md`; black line length 100.
- EMRI behaviour unchanged: the helper moves verbatim (parameters renamed `amp, phase`).
- B's output for a system without an amplitude zero must be bit-identical to before (phase returned
  as `phase - (res - res_signed)`, which is exactly `phase` when nothing flips).
- Output-side null handling (`TDTDIOutput.eval_tdi` Re/Im envelope) and A's ramp are not touched.
- Commit each task on `fix-mbh-onfly-emri-sparse`; do not push (the user pushes).

Run wrappers (create in Task 1, job tmp `$J=/Users/alessandrosantini/.claude/jobs/50dba713/tmp`):
- `$J/r2/wtest <pytest args>`: `cd` worktree; `PYTHONPATH=$J/overlay:<wt>/src:$J/emri_rebase/site_new`,
  `JAX_ENABLE_X64=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`,
  `uv run --no-sync --project <erebor_org_setup> python -m pytest -p no:cacheprovider -q "$@"`.
- `$J/r2/wtpy <script> <args>`: same environment, `python "$@"`.

## Review Focus

1. Sources without negative modes (`include_negative_modes=False`): the signed-m vector is only
   `waveform.mms`; the synthetic adapter test runs with and without the negative half.
2. A batch whose shorter source is left-padded (zero amplitude, linearly continued phase): padding
   stays zero and unflipped; covered in the synthetic adapter test.
3. Coarse-grained (`coarse_grain=True`) sparse inspiral nodes, where a misfire would need a residual
   step >= pi/2: the real-phentax test runs heavy with coarse graining and expects zero flips.
4. cupy arrays on the box: the code is `xp`-generic but untested here; listed for the GPU run.
5. A non-finite phase sample: the helper keeps it local (helper test).

---

### Task 1: Helper in the core

**Files:**
- Modify: `src/lisatools/response/tdionfly.py` (new module-level function, before `class TDIOutput`)
- Modify: `src/lisatools/sources/emri/sparse_tracks.py:429-461` (definition replaced by an import)
- Create: `tests/test_tdionfly_signed_amplitude.py`

**Interfaces:**
- Produces: `lisatools.response.tdionfly.signed_amplitude_through_nulls(amp, phase, xp=np) -> (amp, phase)`;
  shapes `(..., N)` along the last axis; body verbatim from `sparse_tracks.py`. `sparse_tracks`
  keeps the name importable (`from ...response.tdionfly import signed_amplitude_through_nulls`).

- [ ] **Step 1: Create the run wrappers** `$J/r2/wtest`, `$J/r2/wtpy` (Global Constraints), `chmod +x`.
- [ ] **Step 2: Write the failing tests** in `tests/test_tdionfly_signed_amplitude.py`
  (`SignedAmplitudeThroughNullsTest`):
  - `test_zero_crossing_becomes_a_sign_change`: uneven grid `t = cumsum(r_[0, full(40, 3.0), full(40, 0.5)])`,
    signed amplitude `a = t - t[60] + 0.25` (one zero between two samples), smooth phase `p = 0.02 t`;
    input `(abs(a), p + pi * (a < 0))`. Assert: output amp has exactly one sign change, output
    phase has `max|diff| < 0.1`, and `out_amp * exp(1j out_phase)` equals `abs(a) * exp(1j * input phase)`
    to `atol=1e-12`.
  - `test_smooth_signal_is_untouched`: positive amp, phase steps `< pi/2`: outputs equal inputs exactly.
  - `test_non_finite_phase_stays_local`: a `nan` at index 10 of a smooth phase: amp signs elsewhere unchanged.
  - `test_emri_module_reexports_the_core_helper`: `sparse_tracks.signed_amplitude_through_nulls is tdionfly.signed_amplitude_through_nulls`
    (skip if importing `sparse_tracks` fails).
- [ ] **Step 3: Run** `$J/r2/wtest tests/test_tdionfly_signed_amplitude.py` → FAIL (ImportError).
- [ ] **Step 4: Move the function** to `tdionfly.py`; docstring: the general contract (a signed
  amplitude's zero shows up as a ~pi phase step; each step reduced by its nearest multiple of pi,
  odd multiples flip the amplitude sign from there on; requires the phase to move by < pi/2 between
  samples elsewhere), then the EMRI response-null and the MBH mode-zero uses in one sentence each.
  Replace the definition in `sparse_tracks.py` by the import; adjust its module docstring reference.
- [ ] **Step 5: Run** `$J/r2/wtest tests/test_tdionfly_signed_amplitude.py tests/test_emri_sparse_response.py tests/test_emri_track_evaluation.py`
  → new tests PASS; EMRI files same outcome as on the base (skips where `few` is missing).
- [ ] **Step 6: Commit** `refactor(tdionfly): signed_amplitude_through_nulls moves to the response core`.

### Task 2: MBH adapter signs the modes through their zeros

**Files:**
- Modify: `src/lisatools/sources/bbh/waveform.py` (`PhenomTHMTDIOnFlyWaveform`: new property, new
  static method, call at the end of `get_amp_phase`)
- Modify: `tests/test_tdionfly_wrapper_conditioning.py` (new class `ModeZeroTest`)

**Interfaces:**
- Consumes: `signed_amplitude_through_nulls` (Task 1).
- Produces:
  - `PhenomTHMTDIOnFlyWaveform.mode_m -> NDArrayLike`: signed `m` per output mode,
    `concatenate([waveform.mms, waveform.negative_mms])` as `self.xp` floats; raises `ValueError`
    unless `waveform.ells[0] == 2 and waveform.mms[0] == 2`.
  - `PhenomTHMTDIOnFlyWaveform._sign_through_amplitude_zeros(amp, phase, m, xp) -> (amp, phase)`
    (staticmethod): `amp, phase (Nbatch, num_modes, N)`, `m (num_modes,)`, mode 0 is the 22.
    `carrier = (m / 2)[None, :, None] * phase[:, :1]`; `res = phase - carrier`;
    `a_s, res_s = signed_amplitude_through_nulls(amp, res, xp)`; returns `(a_s, phase - (res - res_s))`.

- [ ] **Step 1: Write the failing tests** (`ModeZeroTest`):
  - `test_zero_of_one_mode_becomes_a_sign_change`: 3 modes, `m = [2, 1, -1]`, `t` uniform 5 s,
    `phi22 = 0.3 t`; mode 1 signed amplitude `s = tanh((t - t0) / 20)` with `t0` between samples,
    `phase1 = 0.5 phi22 + 0.1 + pi * (s < 0)`, `amp1 = abs(s)`; mode 2 the `-m` partner
    (`-0.5 phi22`, same zero). Assert: modes 1, 2 change sign exactly once each, mode 0 unchanged
    exactly, and `amp * exp(1j phase)` is unchanged for all modes (`atol=1e-12`).
  - `test_no_zero_is_bit_identical`: smooth positive amplitudes: outputs `assert_array_equal` to inputs.
  - `test_without_negative_modes`: same as the first test with `m = [2, 1]` (2 modes).
  - `test_batch_padding_stays_zero`: 2 sources, the second with 4 padded samples of zero amplitude
    and linearly continued phase: padding amplitude stays exactly 0, no flip there.
  - `test_phentax_light_and_heavy` (`skipUnless(phentax_available)`): real
    `PhenomTHMTDIOnFlyWaveform` (`waveform_kwargs={higher_modes: [21, 33, 44], include_negative_modes: True,
    t_low_fit: True, coarse_grain: True}`, `Tobs=30 d`, harness `T0`, data `TDSettings(518400, 5.0)`,
    `start_freq=1e-3`, `use_reference_time=True`, `sampling_frequency=0.2`, CPU). Light
    `(4e5, 3e5, 0.3, -0.2, 3e4, 0.7, pi/2, 1.1)`, merger 20 d: modes `(2,1)` and `(2,-1)` (indices
    1 and 5) change sign exactly once each, at `|t| < 100 s`; all other modes never negative.
    Heavy `(1e6, 5e5, 0.3, -0.2, 3e4, 0.7, 1.0, 0.4)`, `start_freq=2e-4`: no negative amplitude.
- [ ] **Step 2: Run** `$J/r2/wtest tests/test_tdionfly_wrapper_conditioning.py` → new tests FAIL (AttributeError).
- [ ] **Step 3: Implement** `mode_m` and `_sign_through_amplitude_zeros`; call it last in
  `get_amp_phase` (after the ramp and `_extend_phase_into_padding`), with a two-line comment
  (phentax returns |A| and arg; a zero of a mode's amplitude is a kink and a pi step the splines
  ring on; the residual against `(m/2) phi_22` is slow, so the step is detected and becomes a sign).
- [ ] **Step 4: Run** `$J/r2/wtest tests/test_tdionfly_wrapper_conditioning.py tests/test_tdionfly_td_envelope.py` → PASS.
- [ ] **Step 5: Commit** `fix(bbh): on-the-fly modes change sign through amplitude zeros instead of stepping by pi`.

### Task 3: Harness reference with B's onset; onset ramp documented

**Files:**
- Modify: `src/lisatools/sources/bbh/waveform.py` (`onset_taper_time` property; comment at the ramp)
- Modify: `scripts/mbh/mbh_onfly_vs_pyresponse_repro.py`
- Modify: `tests/test_tdionfly_wrapper_conditioning.py` (`OnsetConditioningTest.test_onset_taper_time`)

**Interfaces:**
- Produces: `PhenomTHMTDIOnFlyWaveform.onset_taper_time -> float` = `int(self.tdi_buffer_time * 5 / self.dt) * self.dt`
  (3000.0 s at dt=5), used by `get_amp_phase` in place of the inline expression.
- Harness CLI: `--ref-onset {ramp,zeroed}` (default `ramp`), `--ref-start-freq` (default `1e-5`).
  `ramp`: A is a harness-local `PhenomTHMTDIWaveform` subclass built with `start_freq=--ref-start-freq`
  whose `wave_gen_batch` multiplies h+/hx by `0.5 * (1 - cos(pi * clip((t - t_on) / taper, 0, 1)))`,
  `t_on = B.get_amp_phase(*params)[0][0, 0]`, `taper = B.onset_taper_time`; it raises `ValueError`
  unless its own first valid time + `buffer_time` + 600 s < `t_on`. `zeroed`: A as built (old numbers).
  The header line prints which reference is used.

- [ ] **Step 1: Write the failing test** `test_onset_taper_time`: B built as in Task 2 (no phentax
  call needed) has `onset_taper_time == 3000.0` at dt=5.
- [ ] **Step 2: Run** → FAIL (AttributeError).
- [ ] **Step 3: Implement** the property and use it in `get_amp_phase`; comment at the ramp: an
  abrupt strain onset switches the 2nd-generation TDI terms on one delay at a time, the low-frequency
  cancellation is lost for ~35 s and the template gets a broadband burst at ~8% of the merger peak;
  the ramp also keeps a source's template independent of its batch (round 4, 2026-11-26).
- [ ] **Step 4: Run** `$J/r2/wtest tests/test_tdionfly_wrapper_conditioning.py` → PASS.
- [ ] **Step 5: Implement the harness options**; module docstring: what `ramp` and `zeroed` compare.
- [ ] **Step 6: Verify** (runs from `$J/r2`, logs kept there):
  - `wtpy <wt>/scripts/mbh/mbh_onfly_vs_pyresponse_repro.py --tag heavy` → full-band white mm ~1.7e-12.
  - same with `--ref-onset zeroed` → 1.012e-10 / 1.953e-9 (unchanged from round 3).
  - `--phentax-kw '{"coarse_grain": true}' --tag heavy_cg` → ~2e-11.
  - light (`--m1 4e5 --m2 3e5 --inc 1.5708 --ra 4.0 --dec 0.9 --psi 1.1 --start-freq 1e-3 --buffer-time 6000 --phentax-kw '{"coarse_grain": true}'`)
    → merger peak `|B-A|` ~2e-5 of peak (was 2.92e-4 at +285 s), white mm ~1e-10 or below.
- [ ] **Step 7: Commit** `feat(scripts/mbh): harness reference with B's onset ramp; document why B ramps`.

### Task 4: Branch verification and records

**Files:**
- Modify: `tasks/todo_mbh_onfly_match.md` (round 2 implementation section + review)
- Modify (outside the repo): memory `mbh-onfly-vs-pyresponse-match.md`

- [ ] **Step 1: Run** the round-3 file list (`$J/emri_rebase/run_tests.sh` list) through `$J/r2/wtest`
  plus the new test file; compare outcomes with `$J/emri_rebase/logs/outcomes_new.txt`
  (237P/19F/13E/25S): the only differences are the new tests, all passing.
- [ ] **Step 2: Record** results (numbers from Task 3 Step 6, test outcomes) in the tasks file and memory.
- [ ] **Step 3: Commit** `tasks: round 2 implemented (21-mode signed amplitude, harness onset reference)`.

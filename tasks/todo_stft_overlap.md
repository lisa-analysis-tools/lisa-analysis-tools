# Task: overlapping STFT segments — Round 1 (Python grid, numerical STFT, normalisation, noise term, guards)

Plan: `~/.claude/plans/nifty-weaving-storm.md` (approved 2026-11-14). Branch `feat/stft-overlap`.
Hann window at hop = T_seg / overlap (overlap = 3), `dt` = hop, `overlap = 1` bit-identical to today.

## Checklist
- [x] Baseline: existing STFT-related tests on the unchanged branch (per file, worktree shim)
- [x] `STFTSettings`: `overlap` kwarg + validation; `seg_duration`, `window_power`, `redundancy`,
      `segment_window`, `check_segment_window`, `get_nhop`; `get_nperseg` = segment samples;
      `differential_component`; `kwargs`, `__eq__`, `__repr__`, `get_slice`, `compute_slice_indices`
- [x] `DomainSettingsBase.redundancy` default 1.0
- [x] `get_stft_settings` / `make_factory`: `overlap`, NT = floor((N − nperseg)/nhop) + 1
- [x] `TDSignal.stft`: overlap > 1 frame gather (`_stft_overlapping`), default Hann window, window checks
- [x] `noise_likelihood_term` × redundancy
- [x] Guards on overlap > 1: STFTComputationGroup, batched PSD likelihood (`_log_like_batch`: C++,
      numba and window-convolution paths), `_apply_stft_add` (templates on another grid — covers
      waveformbase, which only builds contiguous grids), stft_band_structure, GWTF
- [x] `tests/test_stft_overlap.py` (19 tests, one GPU)
- [x] Regression: same tests as baseline, identical results
- [x] Commit + push branch (c248fad4)
- [x] Follow-up: name the overlapping window "Tukey alpha = 1 (Hann)" in docs and messages

## Review
- New tests: 19 passed (CPU + GPU 5). Contiguous `TDSignal.stft` is bit-equal to the pre-change
  reshape + rfft; overlapping frames are exact; white-noise Parseval with `differential_component`
  (df / (9/8)) matches dt Σx² to 1e-12; noise term at overlap 3 is exactly 1/3; GPU = CPU to 1e-12.
- Regression (9 files, worktree shim, GPU 5 visible): the per-file pass/fail/skip counts and the
  failure set are identical before and after. 24 failures predate the change: CUDA-class tests of
  stft_cross_terms / noise_layout / store_windows / index_width, sensitivity (CuPy → NumPy implicit
  conversion with a GPU visible), domain_backend_threading (backend-name strings).
  test_stft_multi_gpu skips (one GPU visible).
- Design notes: `overlap` travels in `kwargs` only when ≠ 1, so contiguous grids keep their recorded
  kwargs/hdf attrs; the class-level default `overlap = 1` covers settings objects pickled before.
- Round 2 lifts the guards (C++ geometry, PSD-kernel redundancy, window ownership).

---

# Round 2a — C++ STFT grid geometry for the GB likelihood path (2026-11-14)

The C++ `dt` split into the hop (`dt`, unchanged), the window length (`seg_duration`) and the
inner-product weight (`diff_comp`). Plan: `~/.claude/plans/nifty-weaving-storm.md`.

## Checklist
- [x] `STFTSettings` (+ `STFTDomain`, `STFTFresnel`): trailing `seg_duration`, `diff_comp`
      (negative = contiguous value); `taper_duration` from the resolved `seg_duration`
- [x] Bindings: `seg_duration` / `diff_comp` kwargs on `STFTDomainWrap`, `seg_duration` on
      `STFTFresnelWrap`; read-only properties for the tests
- [x] `STFTFresnel` window `[t0, t0 + seg_duration]`, midpoint anchor, right-ramp rotation
- [x] `lat_stft_kernels.hh`: midpoint anchor + slope clamp from `fresnel->seg_duration` (tile, Fisher)
- [x] DFFR: `segment_duration = seg_duration`; table spacing checked against the hop (argument,
      not a device-struct field); the grid-match check includes `seg_duration`
- [x] ABI 1 → 2 (`STFTSettings` listed)
- [x] `STFTComputationGroup`: kwargs to both wraps (by keyword), kinematics at t0 + seg/2 step dt,
      guard lifted, `window_alpha == 1` required on overlap > 1
- [x] Audit: every inner-product weight goes through `diff_comp` (domains.cu, stft kernels, DFFR,
      cross terms); bare `df` only for bin geometry
- [x] Scratch builds (LAT cpu+cuda12x, GBGPU) for base and new
- [x] Contiguous bit-identity on CPU: base vs new, both responses (templates, ll, swap, grad, Fisher)
- [x] Same on GPU (GPU 5): 24 outputs bit-identical
- [x] Oracle `scripts/dffr/stft_overlap_oracle.py` on CPU
- [x] Oracle on GPU: ALL OK (templates bit-exact, terms <= 8e-15, gradient = rounding)
- [x] `tests/test_stft_overlap.py` + regression suite, CPU-only (failure sets vs baseline)
- [x] GBGPU STFT/DFFR suites on the new build, CPU-only
- [x] LAT + GBGPU suites with the GPU visible: failure sets identical to base (LAT 9, GBGPU 7, all pre-existing)
- [ ] Commit + push; hand over the venv reinstall commands (LAT + GBGPU together)

## Review (CPU, 2026-11-14)
- Contiguous grid: all 20 outputs (templates, d_h, h_h, 5 swap terms, gradient, Fisher; both responses,
  production Tukey alpha, real STFTComputationGroup) bit-identical between the base and new scratch builds.
- Oracle (overlap 3, 24 production sources, 8 days): templates equal the offset grids bit for bit for
  both responses; d_h, h_h, swap, Fisher = 8/9 sum over offset grids to <= 1.8e-14; gradient to 1.4e-6
  (central-difference rounding floor, tolerance 1e-5).
- LAT suite (12 files) and GBGPU STFT suites (4 files): same results and failure sets as base (9
  pre-existing test_sensitivity failures, CuPy-free run).
- Oracle (strengthened): gradient per column, Fisher per sqrt(F_ii F_jj), F-statistic N/M added. Every
  gradient column's error falls 9x-150x when the steps widen 100x (rounding); an earlier systematic
  1e-6 came from the shim's fixed envelope, not the kernels.
- gbbands store-window cells dropped `overlap` (args round-trip); fixed + test.
- Harness lesson: KinematicsTableWrap keeps raw pointers; a shim must keep the field arrays alive
  (the Phase 0 script did not, and only got away with it).

---

# Merge of l2d-dev (2026-11-24)

`origin/l2d-dev` (cd31460d, 105 commits) merged into `feat/stft-overlap`. Eight files conflicted, all
where the overlap geometry (`seg_duration`, `overlap`) meets l2d-dev's symmetric Tukey window
(`window_samples`, `sample_cadence`, `window_span`).

## Resolution
- `STFTFresnel` / `STFTFresnelWrap`: both argument sets, `(..., window_samples, sample_cadence,
  seg_duration)`; every Python call passes them by keyword.
- The periodic window spans `seg_duration` (was `dt`); the symmetric window's N samples must fill
  `seg_duration` (wrap check and DFFR check; was `dt`). On a contiguous grid both are `dt`.
- `STFTSettings`: `sample_cadence` and `overlap`; `get_stft_settings` sets `sample_cadence` on both
  the contiguous and the overlapping grid; the store-window cells of gbbands keep both.
- `STFTComputationGroup._fresnel_window_kwargs` returned nothing on an overlapping grid (periodic
  templates whatever `use_sym_window` said). Replaced the same day, see the next section.
- ABI stays 2 (no downstream asserts the value); its history line names the symmetric-window fields.

## Review (CPU, macOS, scratch builds of LAT and of GBGPU l2d-dev 34fb1e9 against the merged headers)
- `test_stft_overlap` 26 OK (two new tests for the points above), `test_fresnel` 14 OK,
  `test_stft_noise_layout` 15 OK, `test_stft_store_windows` 16 OK, `test_stft_cross_terms` 8 OK,
  `test_gb_likelihood_engine` 16 OK, `test_l2d_gb` 18 OK, `test_gb_search_interface` 10 OK.
- Oracle `scripts/dffr/stft_overlap_oracle.py cpu`: ALL OK (templates bit-exact, terms <= 1.9e-14,
  gradient = rounding).
- Nine further STFT/domain files give the same results on the merged build as on l2d-dev.
- `test_gbspecial_flow_stft.test_in_model_propose_two_passes` errors (`_periodic_cache` missing on
  `GBSpecialStretchMove`): the test and `gbspecialmove.py` are l2d-dev's, untouched by the merge.
- [ ] GPU: rebuild LAT and GBGPU together, rerun the oracle and the suites.

---

# Symmetric segment window on overlapping grids (2026-11-24)

Decided with the user: an overlapping grid defaults to the symmetric Tukey alpha = 1 window, for
data and templates alike, with the periodic window selectable in one place.

## Checklist
- [x] `STFTSettings.sym_window` (default `True`; needs `sample_cadence` on an overlapping grid):
      `kwargs` (only when `False`), `__eq__`, `__repr__`, `get_slice`, `make_factory`,
      `get_stft_settings` (through its kwargs), gbbands store-window cells
- [x] `segment_window`: `sin^2(pi n / (N - 1))` symmetric, `sin^2(pi n / N)` periodic. The
      half-sample-offset window of round 1 is gone: it matched neither C++ model (segment mismatch
      2.2e-8 against the periodic templates)
- [x] `window_power`: `3 overlap / 8`, times `(N - 1) / N` for the symmetric window (the mean of
      the summed squares); `check_segment_window` to rounding (periodic) or `0.5 / N` (symmetric)
- [x] `STFTComputationGroup(use_sym_window=None)`: `True` on a contiguous grid as before, the
      grid's `sym_window` on an overlapping one; a contradicting value is refused
- [x] Tests (41 in `test_stft_overlap`), oracle for both windows, docs/response/dffr/README.md
- [ ] GPU: rebuild LAT and GBGPU together, rerun the oracle and the suites (no C++ changed here)

## Review (CPU, macOS, scratch builds)
- Why the symmetric window cannot sum exactly: its period is N - 1 samples and the hop N / overlap.
  Largest departure from the mean 0.386 / N (overlap 3), 0.06 / N (overlap 4); 4.7e-5 at one day
  of 10 s samples.
- Templates against the direct sum over a segment's windowed samples (real group, one-day
  segments, hop a third): 1.1e-13 of the peak at most with the grid's window, 2.0e-4 with the other.
- Parseval (white noise): pixels times `differential_component` equal the time-domain sum with
  each sample weighted by its summed squares / `window_power` to 1e-12, for both windows.
- Oracle, both windows and both responses: ALL OK, templates bit-exact, terms <= 2.2e-14.
- `test_fresnel`, `test_stft_store_windows`, `test_stft_cross_terms`, `test_gb_likelihood_engine`,
  `test_l2d_gb`, `test_domain_backend_threading`, `test_sobbh_tf_setup`, `test_band_view`,
  `test_gb_search_interface`: all OK.
- Not wired for either window: the global-fit engine cuts STFT data with its own
  `windowfun(window_type, nperseg, alpha)`, which an overlapping grid refuses unless it is the
  grid's segment window; stft_band_structure, the batched PSD likelihood, GWTF and waveformbase
  still refuse or bypass overlapping grids (round 1 guards).

---

# Round 3 — the global-fit pipeline on overlapping grids, CPU part (2026-11-26)

GPU validation deferred to the end (no GPU access); everything below runs on CPU.

## Checklist
- [x] `STFTSettings.span` = (NT - 1) dt + seg_duration; GB band layout (guard lifted), coherent bin,
      F-statistic epoch, store-window track count use it (NT dt was short by overlap - 1 hops)
- [x] Noise model: on an overlapping grid `window_values` scaled to unit mean power (the window's power
      is in `differential_component`); normalisation 1, convolution kernel sums to 1
- [x] Batched PSD likelihood: log-det weighted by the redundancy r. First as a Python identity
      (kernels at weight w / r, sums times r, synchronous); replaced 2026-12-01 by a kernel
      argument, see "PSD kernels: log_det_weight" below
- [x] Engine + postprocessing: overlapping grid cut with `segment_window`, `window_alpha = 1`
- [x] Waveforms (`TDWaveformBase` + both subclasses): `stft_overlap`, `stft_sym_window`; residual path
      pads to every segment holding a source sample and windows with the grid's window; raw path frames
      by the hop; on-the-fly dense grid aligned to the hop; `_apply_stft_add` refuses another window
- [x] Builder: `GeneralSetup.stft_dt` is the segment length (the waveforms' meaning), `stft_overlap`;
      `engine_waveform_kwargs` adds overlap + window on overlapping grids only
- [x] L2D config: `domain.overlap` (1 or >= 3), `domain.segment_window` (symmetric | periodic);
      hop must be whole samples; window.type / taper_duration refused on overlapping grids (by value,
      so snapshots reload)
- [ ] GWTF (SOBBH STFT generator, pygwtf) still refuses overlapping grids
- [ ] GPU: rebuild LAT + GBGPU, oracle + suites; PSD kernels at the new weight on GPU
- [ ] Injection run: GB + PSD on overlap 3 vs contiguous

## Review (CPU, scratch builds, one module at a time)
- Noise model: overlapping log-likelihood = twin-grid quadratic / window_power - redundancy * log-det to
  1e-11 (plain), 1e-10 (window convolution); normalisation 1, kernel sum 1.
- Waveforms: both paths equal the data grid's STFT of each source alone to 1e-13 of the peak, both
  windows, for sources starting before the data, mid-hop, and running past its end.
- Modules (peak RSS): test_stft_overlap 51 OK (0.35 GB), test_l2d_io 84 OK (0.30 GB),
  test_td_signal_gens, test_l2d_load_settings, test_l2d_blocks, test_l2d_td OK (< 0.4 GB),
  test_noise_covariance_batched and test_stft_store_windows as baseline.
- test_l2d_sources: 21 errors, all the ereborpriors coalescence-time prior (maximum < 0); same on the
  installed l2d-dev, unrelated.
- The native tests now share one coarse orbit grid: the default grid takes 2 GB per object.

---

# PSD kernels: log_det_weight (2026-12-01)

The user asked for the kernel change in place of the Python identity: both implementations in, the
CPU an exact mirror of the GPU, tested locally.

## Checklist
- [x] `psd_likelihood_xyz_kernel` and `psd_likelihood_basis_kernel` (PSD.cu, one source for CPU and
      GPU): `log_det_weight`, term = -2 w Q - log_det_weight log|det C|
- [x] `XYZSensitivityMatrix::psd_likelihood_wrap` / `psd_likelihood_basis_wrap`, PSD.hpp, the two
      nanobind wraps: trailing `log_det_weight = 1.0`
- [x] Python: `XYZSensitivityBackend._log_det_weight` (the basis redundancy) passed to both kernels;
      the weight-rescaling wrapper and the forced synchronous run are gone, `run_async` reaches the
      kernels on every grid
- [ ] GPU: compile with nvcc; PSD likelihood GPU = CPU on a contiguous and an overlapping grid, with
      `run_async` on and off

## Review (CPU scratch build)
- Against the values recorded with the previous build: contiguous STFT (plain, window, convolved)
  and FD bit-identical; overlapping within 2.2e-16 of the Python identity.
- `test_stft_overlap` 52 OK (0.35 GB): the overlapping likelihood equals the twin grid's sums
  reweighted, for the in-kernel covariance and for both convolution modes ("exact": basis kernel,
  "legacy": first kernel on a covariance handed in). The test data are now noise-like (quadratic
  term about 10 per pixel), so the log-det sum is the larger part of the value.
- `test_noise_covariance_batched` likelihood classes: 7 of 8 OK (4.95 GB); the one failure,
  `test_per_walker_knots_match_looped`, is one of the two the l2d-dev baseline has.

---

# SOBBH template (gwtf) on overlapping grids (2026-12-01)

The user forked gwtf (`../gwtf-fork`, origin `asantini29/gwtf`) and asked for the overlapping grid in a
branch there. Worktree `../wt-gwtf-overlap`, branch `feat/overlapping-segments` (commit 4a9367c, local).

## Checklist
- [x] pygwtf: config `dT_hop`, the time between segment starts, apart from `dT`, the segment duration
      (default `dT`): waveform, statistic, semi-coherent and block-vectorised GPU kernels, the segment
      range of a source, `t_tranche`
- [x] pygwtf tests (`tests/test_overlapping_segments.py`, the fork's first): 21 OK, 0.35 GB
- [x] LAT `GWTF_generator`: the contiguous-only guard is gone. Overlapping grid -> `dT_hop = settings.dt`,
      Tukey alpha = 1 kernel over the window span (`seg_duration`, or `(N - 1) sample_cadence` for the
      symmetric window), response at the window midpoints, inner products folded with
      `4 * settings.differential_component`. A pygwtf without `dT_hop` is refused (`NotImplementedError`)
- [x] LAT tests: `GWTFGeneratorTest` in `tests/test_stft_overlap.py`
- [ ] The venv's pygwtf is an editable install of `../gwtf` (upstream main, no `dT_hop`): the overlapping
      SOBBH path needs the fork branch installed (the user's call; the tests skip until then)
- [ ] GPU: the fork's cuda kernels (thread-per-source and block-vectorised) are untested on a GPU
- [ ] Not changed: gwtf's own noise convention. Its non-prefolded paths and the semi-coherent statistic
      count the data `dT / dT_hop` times unless the caller scales the noise

## Review (CPU)
- pygwtf, contiguous grids: 34 arrays (TT and TDI waveforms, per-segment statistics, mixed precision,
  semi-coherent, global-fit full invC, segment ranges) bit-identical to the fork's main.
- pygwtf, overlapping grids: the kernel equals the per-segment Fresnel formula at
  `i * dT_hop + dT / 2` to 1e-13; with exact Fresnel integrals that formula equals the FFT of the
  Hann-windowed signal to 8e-6 for both windows (5e-4 with the other window's span); the kernel itself
  agrees to 1 %, its approximate-Fresnel floor, as on contiguous grids.
- LAT wrapper, contiguous grids: 24 arrays (templates, folded invC, d_h, h_h; box-car, Tukey 0.1 and 1,
  both phase conventions) bit-identical between the old wrapper on the installed pygwtf and the new one
  on the fork branch.
- LAT wrapper, overlapping grids: overlap with the time-domain waveform through the grid's STFT 0.996
  for both windows (contiguous box-car: 0.980), same phase offset as the contiguous grid to 1e-3 rad;
  `<h|h>` per unit of data equals the contiguous grid's to 1 % once the uncovered end hops are counted.
- `test_stft_overlap`: 57 OK, 1 GPU skip (0.71 GB) on the fork branch; on the installed pygwtf the four
  overlapping gwtf tests skip and the refusal test passes.
- The time-domain comparison needs JAX: run with a scratch jaxlib overlay, the shared venv untouched.

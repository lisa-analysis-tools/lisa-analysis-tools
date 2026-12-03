# JAX response: direct response and TDI on the fly (2026-11-24)

Design: `docs/specs/2026-11-24-jax-response-design.md`. Branch `feat-jax-response` (from
`origin/fix/l2d-dev-tmp`), worktree `.claude/worktrees/jax-response`.

**Status: rounds 1 (direct response) and 2 (TDI on the fly) done on the CPU. Round 3 is a sketch.**

## Why
The JAX backend had orbits, TDI config and the on-the-fly projection for analytic sources, but no
direct response and no spline-fed on-the-fly wrap, and `get_backend("jax")` did not build. The user
wants the response on JAX for derivatives and for running on GPU with JAX only.

## Exploration
- [x] Compared `src/lisatools/jax` and `src/lisatools/response` on `l2d-dev`, `dev`, `main`, remotes:
  no JAX direct response or spline-fed on-the-fly on any branch
- [x] Read the C++ kernels to mirror: `LISAResponse.cu` (`response`, `TDI_delay`, `interp`),
  `lat_tdi_on_the_fly.cu` (`get_tdi`, `get_tdi_Xf_single`), `lat_spline_tdi_waveform.cu`
- [x] Throwaway spike outside the repo: JAX vs C++ CPU, see the table in the design note
- [x] Defects D1-D5 listed in the design note

## Round 1: backend repair + direct response

Environment
- [x] Private venv in the worktree (`.venv`, ignored by git): the shared venv's packages through a
  `.pth`, its own `jaxlib==0.8.3`, an editable install of the worktree with the CPU native build.
  The shared `erebor_org_setup/.venv` is not touched.

Backend
- [x] `jax/backend.py`: pass `KinematicsTableWrap=None` (D1)
- [x] Test: `lisatools.get_backend("jax")` builds; the JAX loader names every field of
  `LISAToolsBackendMethods`

Orbits
- [x] `OrbitsWrapJAX`: C++ argument order (spacecraft grid first) (D3); normals on the spacecraft grid
- [x] `OrbitsWrapJAX`: C++ interpolation formula (the old one was off by up to 0.7 mm)
- [x] Test vs CPU orbits: positions and light travel times, equal-arm and ESA orbits
- [ ] Zero outside the tables + an in-range mask (D4): moved to round 2, with the projection that
  needs it (the direct response never leaves the tables; the frontend trims to them)

Direct response kernels (`jax/response/direct.py`)
- [x] `lagrange_interp`, `delay_to_index`: exact prefactor, fixed-length stencil, exact fraction
- [x] `get_projections(h, lam, beta, t0, t0_shift, ...)` -> `(6, n)`; links are a `vmap`
- [x] `get_tdi_delays(y_gw, t0, ...)` -> `(3, n)`; TDI units as a padded table under `lax.scan`
- [x] Residual vs C++ understood: fused multiply-add in the fractional delay (now reproduced) and
  rare rounding flips of the delayed time (left); tolerances set from it

Wrap + frontend
- [x] `LISAResponseWrapJAX` (batch axis, compiled kernels); `LISAResponseWrap` / `LISAResponse` slots
- [x] `pyResponseTDI`: JAX branch at the two kernel calls; JAX in `supported_backends`; CPU-backend
  orbits accepted under JAX; `use_spline=True` raises `NotImplementedError` under JAX
- [x] `ResponseWrapper` runs with `force_backend="jax"`

Tests (`tests/test_jax_direct_response.py`, 27 tests, skipped when jax is missing)
- [x] Parity vs CPU: 1st / 2nd generation, equal-arm and ESA orbits, orders 8 and 25, 4096 to 131072
  samples; worst sample within a multiple of the index spacing, median sample within 1e-14 / 2e-13
- [x] Batch with per-source `t0` and `t0_shift_to_data`; XYZ / AET / AE
- [x] White-noise `<h|h>`, `<d|h>` vs CPU below 1e-12 (measured 1.5e-15, 8e-16)
- [x] `jit`, `vmap` of the functional layer; `grad` wrt sky, `t0`, amplitude vs finite differences;
  `grad` through the frontend
- [x] Existing suites unchanged on CPU: `test_batched_response`, `test_response_alignment`,
  `test_response_lagrange_prefactor`, `test_quintic_response`, `test_orbits`, `test_detector`,
  `test_orbit_kinematics` (55 tests, 17 skipped, as before)

## Memory fix (2026-11-25)
- [x] `OrbitsWrapJAX` is a pytree of its tables; kernels take it as an argument (no table baked in
  as a constant) and gather only the rows they need
- [x] Tests on a one-hour orbit grid built once; each JAX test module ~25 s, 2.0 - 2.5 GB, one process

## Round 2: TDI on the fly
Checked against both direct responses (JAX and C++), as the user asked.
- [x] `projection.py`: `|1 - k.n|` guard, out-of-range zeroing (D4), TDI units as a padded table
  (compile time 3 - 5 s for 2nd generation, was 1 - 2 min)
- [x] `amp_phase_extract.py`: IEEE remainder of the reference phase (the 2 pi offset of the spike);
  last-sample rule
- [x] `jax/response/tdi_on_the_fly.py`: source-agnostic `run_single_source` / `run_wave_tdi` in LAT;
  spline-backed sources; `td_spline_tdi`, `fd_spline_tdi`
- [x] `jax/response/spline.py`: not-a-knot cubic spline fit in JAX, so derivatives pass through it
- [x] `TDSplineTDIWaveformWrapJAX`, `FDSplineTDIWaveformWrapJAX`; backend slots
- [x] `TDTDIonTheFly` / `FDTDIonTheFly` JAX branch; `TDIOutput` splines on JAX
- [x] Tests (`tests/test_jax_tdi_on_the_fly.py`, 19): vs the C++ on-the-fly kernels and frontends; vs
  the direct response on JAX and on C++ (difference proportional to the orbit grid step);
  gradients through the frontend; kernel reuse; tables as arguments
- [ ] Re-run the GBGPU JAX kernels that call `get_tdi_Xf_single` (not done: no cheap test here)
- [ ] User decision: the C++ FD path never applies its amplitude spline (see the design note)

## Round 3a: `PhenomTHMTDIWaveform` computed in JAX (plan approved 2026-11-25)
Waveform, response and FFT in JAX; the result stays in JAX or is handed to another backend once,
at the end (`output_backend`). The numpy / cupy statements are not edited: JAX-only branches.
- [x] Unit tests without phentax (JAX vs numpy): `tukey`, `build_common_grid`, `fft` / `stft`,
  `_td_signal_on_grid`, `_td_to_output_domain`, `with_backend`, `_to_jax` / `_from_jax`,
  `output_backend`, WDM target raises
- [x] `jaxbase.py`: `_to_jax` passes JAX arrays and tracers; `_from_jax` keeps JAX on the JAX backend
- [x] `waveformbase.py`: `is_jax`; JAX branches at the three in-place writes; WDM on JAX raises
- [x] `utility.py`: `tukey` on `jax.numpy`
- [x] `domains.py`: `with_backend` to and from JAX
- [x] `output_backend` on `TDWaveformBase` and its subclasses; applied in `__call__`,
  `get_signals_for_residuals`, `get_td_signals`
- [x] Integration tests with phentax, JAX vs `cpu`: every entry point, single and batch,
  inner products, `output_backend="cpu"`
- [x] Gradients vs finite differences (`distance`, `inclination`, `phi_ref`, `ra`, `dec`);
  `m1`, spins, `merger_time` measured and reported
- [x] Measured: compilations of the response kernels when the source length changes
- [x] Mutation checks
- [x] Existing CPU modules for the edited functions unchanged; rounds 1 and 2 modules pass
- [x] Design note updated; committed

## Later rounds (sketch)
- 3b: `PhenomTHMTDIOnFlyWaveform` on JAX
- 3c: fixed-length input on JAX if each new length recompiles; `jit` of the whole chain
- 3d: the global fit (how a block asks for JAX compute), GPU validation, timing, memory
- Quintic projection under JAX (needs a JAX quintic fit in GPUBackendTools)
- GBGPU re-exports LAT's `run_wave_tdi`; forward-port to `dev`; WDM on JAX; the SOBBH class

## Review

Round 1 (2026-11-24)
- Agreement with the CPU C++ (arm64): inner products 1e-15; median sample 6e-16 (projections) and
  2e-14 (TDI); a few samples in a thousand differ by one rounding of the delayed time.
- A mutation (dropping the exact fraction) fails three tests, so the tolerances are not slack.
- Not done: any run on a GPU; a comparison against a C++ build without fused multiply-add.
- Full project suite: run once on the round-1 commit (1061 tests, 4 failures, 44 errors, none in a
  response or JAX test file; the errors read as environment ones: GBGPU native build out of step,
  `FlowGaussianMove` missing from Eryn, no MPI library). The base-vs-branch comparison of those
  modules was **not** completed (the runs were killed for memory) and the suite was not run again.

Round 2 (2026-11-25)
- On the fly vs the C++ kernels: 2e-10 (complex), 4e-9 rad (phase). On the fly vs both direct
  responses: equal for the two, 1e-8 - 1e-6 on coarse orbit grids, proportional to the grid step.
- Mutations (no out-of-table mask, no safe denominator, Python modulo) each fail a test.
- Existing CPU tests of the two edited frontends pass in one process (49 tests, 11 skipped, 6.9 GB
  peak from the stock orbit grid): `test_batched_response`, `test_response_alignment`,
  `test_response_lagrange_prefactor`, `test_quintic_response`, `test_waveform_bin_edges`,
  `test_orbits`, `test_detector`. `test_global_fit_signal_gen_mojito` was not run.
- Not done: GPU; GBGPU JAX re-run; full suite.

Round 3a (2026-11-25)
- `PhenomTHMTDIWaveform(force_backend="jax")`: phentax, response and FFT / STFT in JAX; results in
  JAX, or handed once to `output_backend`. JAX vs `cpu`: TDI channels median 5e-16, worst sample
  1.8e-12; FD / STFT worst sample 5e-13 / 3e-13; white-noise inner products 1e-15.
- `jax.grad` vs finite differences: all eleven parameters agree to 2e-9 - 4e-8. In the suite:
  `distance`, `phi_ref`, `inclination`, `ra`, `dec` (process near 3 GB). Not in the suite, measured
  by hand: `merger_time` (4.9 GB) and the masses and spins (7.0 GB, 72 s for one gradient).
- Compilations: none for a repeated source length (0.04 - 0.09 s per call), 49 functions for a new
  length (1.3 - 1.5 s). Most calls of a sampler would have a new length: round 3c.
- 18 mutations (each JAX branch undone or broken), all caught by the unit tests. The first pass
  left one survivor (hand-over of `get_td_signals` for a single source); a test was added.
- Regression caught before commit: `wrapper_kwargs` gained `output_backend` but
  `TDTDIOnFlyWaveformBase.__init__` did not take it, so rebuilding an on-the-fly generator from its
  `kwargs` (add / remove move) would have raised. Fixed, with a test over the three base classes.
- Tests, one process each: `test_jax_phenom_waveform` 44 tests, 67 s, 3.0 GB;
  `test_jax_phenom_gradients` 3 tests, 43 s, 3.7 GB; `test_waveform_bin_edges` 7,
  `test_td_signal_gens` 14, `test_domains_stft_settings` 7 (0.3 GB each); `test_response_alignment`
  4 (3.2 GB); `test_jax_direct_response` 30 (2.0 GB); `test_jax_tdi_on_the_fly` 19 (2.4 GB). All pass.
- My own slip: the first gradient measurement (all eleven parameters, two paths, in one process)
  peaked at 7.2 GB and ran past the foreground limit into the background. I should have costed one
  gradient first; the later runs did.
- Not run: `test_l2d_td`, `test_l2d_sources`, `test_l2d_recipe`, `test_l2d_sobbh`,
  `test_sobbh_phase_convention`, `test_fresnel`, `test_global_fit_signal_gen_mojito` (they also
  reach the edited functions); the whole suite; anything on a GPU. **The hand-over to cupy has run
  nowhere.**

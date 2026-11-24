# JAX response: direct response and TDI on the fly (2026-11-24)

Design: `docs/specs/2026-11-24-jax-response-design.md`. Branch `feat-jax-response` (from `l2d-dev`),
worktree `.claude/worktrees/jax-response`.

**Status: plan drafted, awaiting review. No package code written.**

## Why
The JAX backend has orbits, TDI config and the on-the-fly projection for analytic sources, but no
direct response and no spline-fed on-the-fly wrap; `get_backend("jax")` does not even build on
`l2d-dev`. Port both response paths so they run (and differentiate) on JAX, matching the CPU C++.

## Done so far (exploration)
- [x] Compared `src/lisatools/jax` and `src/lisatools/response` on `l2d-dev`, `dev`, `main`, remotes:
  no JAX direct response or spline-fed on-the-fly on any branch
- [x] Read the C++ kernels to mirror: `LISAResponse.cu` (`response`, `TDI_delay`, `interp`),
  `lat_tdi_on_the_fly.cu` (`get_tdi`, `get_tdi_Xf_single`), `lat_spline_tdi_waveform.cu`
- [x] Throwaway spike outside the repo: JAX vs C++ CPU, see the table in the design note
- [x] Defects D1-D5 listed in the design note
- [x] Residual vs C++ traced to the rounding of the delay in samples (error doubles per power of two
  of the sample index)

## Round 1: backend repair + direct response

Environment
- [ ] Private venv in the worktree (`uv venv`, editable install of the worktree with the CPU native
  build, `jax==0.8.3` / `jaxlib==0.8.3`). The shared `erebor_org_setup/.venv` is not touched.

Backend
- [ ] `jax/backend.py`: pass `KinematicsTableWrap=None` (D1)
- [ ] Test: `lisatools.get_backend("jax")` builds; the JAX loader names every field of
  `LISAToolsBackendMethods` (fails when a slot is added and the JAX loader is forgotten)

Orbits
- [ ] `OrbitsWrapJAX`: C++ argument order (spacecraft grid first) (D3); normals on the spacecraft grid
- [ ] `OrbitsWrapJAX`: C++ interpolation formula; zero outside the tables + an in-range mask (D4)
- [ ] Test vs CPU `OrbitsWrap`: positions and light travel times, equal-arm and ESA orbits, in range
  and out of range

Direct response kernels (`jax/response/direct.py`)
- [ ] `lagrange_delay(samples, order, delay_in_samples)`: exact prefactor, fixed-length stencil
- [ ] `get_projections(h, lam, beta, t0, t0_shift, ...)` -> `(batch, 6, num_pts)`; `vmap` over the batch
- [ ] `get_tdi_delays(y_gw, t0, ...)` -> `(batch, 3, num_pts)`; TDI units as one padded table
- [ ] Tolerances vs C++: the residual follows the spacing of doubles at the sample index (rounding of
  `clipped_delay * sampling_frequency`, see the design note); scale the test tolerances with it

Wrap + frontend
- [ ] `LISAResponseWrapJAX` (binds orbits + TDI config); fill `LISAResponseWrap` / `LISAResponse` slots
- [ ] `pyResponseTDI`: JAX branch in `get_projections` / `get_tdi_delays`; JAX in `supported_backends`;
  CPU-backend orbits accepted under JAX; `use_spline=True` raises `NotImplementedError` under JAX
- [ ] `ResponseWrapper` runs with `force_backend="jax"` (garbage removal on immutable arrays)

Tests (`tests/test_jax_direct_response.py`, skipped when jax is missing)
- [ ] Parity vs CPU: 1st / 2nd generation, equal-arm and ESA orbits, orders 8 and 25
- [ ] Batch with per-source `t0` and `t0_shift_to_data`; XYZ / AET / AE
- [ ] Inner products `<h|h>`, `<d|h>` vs CPU, reported against the 1e-12 rule of `CLAUDE.md`
- [ ] `jax.jit` of the functional layer; `jax.grad` wrt sky and `t0` vs finite differences
- [ ] Existing suites unchanged on CPU: `test_batched_response`, `test_response_alignment`,
  `test_response_lagrange_prefactor`, `test_quintic_response`, `test_orbits`, `test_detector`

## Round 2: TDI on the fly (sketch; to be detailed after round 1 is reviewed)
- `jax/response/tdi_on_the_fly.py`: source-agnostic `run_wave_tdi` in LAT; spline-backed sources
- `projection.py`: `|1 - k.n|` guard, out-of-range zeroing (D4), TDI units as a padded table
  (compile time: 1 - 2 min today for 2nd generation)
- `TDSplineTDIWaveformWrapJAX`, `FDSplineTDIWaveformWrapJAX`; backend slots
- `TDTDIonTheFly` / `FDTDIonTheFly` JAX branch; `TDIOutput` splines through `gbt_jax`
- Tests vs CPU at the complex-signal level (amplitude sign and 2 pi branch are a gauge)

## Round 3 (sketch)
- Quintic projection under JAX (needs a JAX quintic fit in GPUBackendTools)
- JAX-GPU validation and timing on the cluster (no GPU on the Mac)
- All-JAX phentax MBH classes (`PhenomTHMTDIWaveform`, `PhenomTHMTDIOnFlyWaveform`)
- GBGPU re-exports LAT's `run_wave_tdi`; forward-port to `dev`

## Review
(to be filled after each round)

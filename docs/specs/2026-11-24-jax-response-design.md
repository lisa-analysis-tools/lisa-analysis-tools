# JAX response: direct response and TDI on the fly (design, 2026-11-24)

Status: **draft, awaiting review**. Nothing below is implemented. Checklist: `tasks/todo_jax_response.md`.
Branch `feat-jax-response` (from `l2d-dev` @ `cd31460d`), worktree `.claude/worktrees/jax-response`.

## Intent

Make the LISA response available on the JAX backend next to the CPU and CUDA ones:

1. the **direct response** from the polarizations `h_+ + i h_x` (`pyResponseTDI`, `ResponseWrapper`;
   C++ `LISAResponse::get_response` + `get_tdi_delays`);
2. the **spline-fed TDI on the fly** (`TDTDIonTheFly`, `FDTDIonTheFly`; C++ `TDSplineTDIWaveform`,
   `FDSplineTDIWaveform` on top of `LISATDIonTheFly`).

Why (my reading, not yet confirmed by the user): the phentax MBH generators are JAX but hand their
output to the C++ response through cupy (`PhenomTHMTDIWaveform` -> `pyResponseTDI`,
`PhenomTHMTDIOnFlyWaveform` -> `TDTDIonTheFly`). A JAX response keeps that chain in JAX end to end
and makes it differentiable.

## What exists today

Checked on `l2d-dev`, `dev`, `main` and the remote branches.

- **`dev` has no extra JAX response work.** `src/lisatools/jax/` holds the same 14 files on `dev` and
  `l2d-dev`. `dev` differs by a docstring audit only; `l2d-dev` has the newer backend class (on
  `GBTJaxBackend`, with `None` placeholders for the missing slots). `main` has no `jax/` at all.
- **Already in JAX (LAT):** `OrbitsWrapJAX` (linear interpolation of positions and light travel times),
  `TDIConfigWrapJAX`, `projection.get_tdi_Xf_single` + `get_phase_ref` (the on-the-fly projection for a
  source given as amplitude(t), phase(t)), `amp_phase_extract` (amplitude / phase extraction and unwrap),
  the `JaxAmpPhaseSource` contract, WDM helpers.
- **Already in JAX (siblings):** GPUBackendTools has `CubicSplineWrapJAX` and a `gbt_jax` path in
  `CubicSplineInterpolant`. GBGPU has a source-agnostic `run_wave_tdi` and wrap classes for GB / SOBBH.
- **Missing:** the JAX backend loader sets `LISAResponseWrap`, `LISAResponse`, `TDSplineTDIWaveformWrap`
  and `FDSplineTDIWaveformWrap` to `None`. There is no JAX direct response anywhere (no Lagrange
  fractional delay, no link projection from `h_+, h_x`, no TDI from link projections), and no JAX
  spline-fed on-the-fly wrap. The frontends have no JAX path: `pyResponseTDI` fills C++ buffers in
  place and lists only cpu / cuda in `supported_backends`; so does `Orbits`.

### Defects found on the way

| # | Defect | Evidence |
|---|---|---|
| D1 | `lisatools.get_backend("jax")` cannot be built on `l2d-dev`: `LISAToolsBackendMethods` gained the required field `KinematicsTableWrap`, the JAX loader does not pass it. | `TypeError: ... missing 1 required positional argument: 'KinematicsTableWrap'` (run in `wt-emri-sparse-stft/.venv`) |
| D2 | The shared venv (`erebor_org_setup/.venv`) has an emptied `jaxlib` (no `version.py`, no `RECORD`), so `import jax` fails there and `lisatools_jax` is silently never registered. | `ImportError: This version of jax requires jaxlib version >= 0.8.2` |
| D3 | `OrbitsWrapJAX.__init__` takes the light-travel-time grid first; `Orbits.pycppdetector_args` and the C++ `OrbitsWrap` take the spacecraft grid first. All 6 call sites pass `*pycppdetector_args`. Harmless only while both grids coincide. | `jax/orbits.py`, `detector.py:555`, `Detector.hpp:175` |
| D4 | The JAX projection lacks two guards of the C++ `get_tdi_Xf_single`: the skip when `|1 - k.n| < 1e-12`, and the zero output when a delayed time leaves the orbit tables (JAX clips the index and extrapolates). | `lat_tdi_on_the_fly.cu:275-330` vs `jax/response/projection.py` |
| D5 | No test in `tests/` exercises the JAX orbits or response. | `grep -l jax tests/` |

## Feasibility (throwaway spike, not in the repo)

A JAX direct response and a JAX spline-fed on-the-fly, written in ~200 lines outside the repo and
compared with the CPU C++ kernels on this Mac (JAX 0.8.3, CPU). Relative error is `max|a-b| / max|b|`.

| Case | Error vs C++ CPU | C++ CPU | JAX CPU (after compile) | Compile |
|---|---|---|---|---|
| Direct, TDI 1st gen, equal arm, N=16384, order 25 | projections 2.0e-12, TDI 1.1e-11 | 0.041 s | 0.011 s | 14.6 s |
| Direct, TDI 2nd gen, equal arm, N=65536, order 25 | projections 7.9e-12, TDI 9.3e-11 | 0.20 s | 0.046 s | 21 s |
| Direct, TDI 2nd gen, ESA orbits, N=65536, order 25 | projections 9.3e-12, TDI 1.1e-10 | 0.20 s | 0.042 s | 32 s |
| Direct, TDI 2nd gen, equal arm, N=1048576 (dt = 5 s), order 25 | projections 5.4e-11, TDI 7.9e-10 | 3.3 s | 0.99 s | 24 s |
| On the fly (TD splines), 2nd gen, equal arm, 3 sources x 1024 samples | amplitude 1.6e-11, complex TDI 1.6e-10, reference phase identical | 0.05 s | 0.015 s and 0.17 s (two runs) | 63 s and 118 s |
| On the fly (TD splines), 2nd gen, ESA orbits, 3 sources x 1024 samples | amplitude 3.8e-11, complex TDI 1.9e-10, reference phase identical | 0.03 s | 0.05 s | 120 s |

Gradient check (direct, 1st gen, N=16384): `d/d lam` of `sum(X^2)` by `jax.grad` is -2.32547223e-01,
by central finite differences -2.32547224e-01.

The N=1048576 run peaked at 6.7 GB for the whole process (imports and the C++ run included; the JAX
share was not separated).

Where the residual comes from. In one run (1st gen, N=262144) the projection error, taken over
bands of the sample index, doubles from band to band:

| Samples | 1024-2048 | 2048-4096 | 4096-8192 | 8192-16384 | 16384-32768 | 32768-65536 | 65536-131072 | 131072-261364 |
|---|---|---|---|---|---|---|---|---|
| Error | 3.5e-13 | 7.1e-13 | 1.5e-12 | 2.9e-12 | 6.6e-12 | 1.3e-11 | 2.5e-11 | 2.6e-11 |

So it follows the spacing of doubles at the sample index. Both kernels form the fractional delay as
`1 + integer_delay - clipped_delay * sampling_frequency`, where the product is as large as the sample
index and is rounded to its last bit; a rounding of 2.2e-13 samples at index ~1500 gives of order 3e-13 on
the projection for this signal (3 mHz, dt = 10 s), which is the first band. Scaling and size both
point at this product being rounded differently in the two backends; that was not shown directly,
and which compiler choice would do it (fused multiply-add or other) was not identified. The last
band does not double; the input amplitude is lower there by up to ~40%, which may be part of it.

Reading:

- The port is feasible: JAX and C++ agree to 1e-11 - 1e-9 on the TDI output, and the residual grows
  with the number of samples. If the reading above is right, it is a property of the algorithm,
  present in the C++ too (each backend carries a rounding of this size), and 1e-15 agreement on
  long inputs is not reachable by a faithful port.
- Side observation, not part of this work: forming the delay in samples from the small part only
  (`i - (L + k.x / c - shift) * fs` instead of `(t - t0) * fs`) would remove this rounding in every
  backend. That is a change to the C++ kernels and the user's call.
- On the fly, the largest `tdi_phase` difference to C++ is 6.28 rad (2 pi to the printed precision)
  while the complex signal agrees to 1.6e-10. That is what a different branch in the unwrap would give;
  it was not checked sample by sample.
- **Compile time is the real cost.** The existing projection unrolls the TDI units in Python at trace
  time (48 units for 2nd generation, 4 waveform evaluations each): 1 - 2 minutes to compile.
- Limits of the spike: CPU only (no GPU on this machine); a single source for the direct response and
  3 for the on-the-fly; slowly chirping sinusoids as input; the spike's own orbit interpolation for the
  direct response (not `OrbitsWrapJAX`); FD splines not tried.

## Goals

- `pyResponseTDI(..., force_backend="jax")` and `ResponseWrapper(..., force_backend="jax")` return the
  same TDI channels as the CPU backend, single source and batch, XYZ / AET / AE, 1st and 2nd generation
  and custom combinations.
- `TDTDIonTheFly` / `FDTDIonTheFly` with `force_backend="jax"` return the same `TDIOutput` content.
- A pure functional layer under the frontends (arrays in, arrays out) that works under `jax.jit`,
  `jax.vmap` and `jax.grad` with respect to the waveform samples, sky position, `t0` and the shift.
- Agreement with C++ CPU checked on the TDI output and on inner products (`<h|h>`, `<d|h>`), per the
  backend hierarchy rule in `CLAUDE.md` (target reldiff 1e-12). Sample-wise agreement is limited by
  the index rounding above; whether inner products reach 1e-12 on long inputs is to be measured and
  reported, not assumed.
- `lisatools.get_backend("jax")` works again, with a test that fails when a new backend slot is added
  and the JAX loader is not updated.

## Non-goals

- The cached-orbit and heterodyned variants (`get_tdi_cached`, `get_tdi_heterodyned*`), chunked-het,
  DFFR, STFT and sensitivity kernels.
- `TDDenseTDIWaveform` (exists on `dev` only).
- The quintic projection (`use_spline=True`): GBT's `QuinticSplineInterpolant` has no JAX path. Under
  JAX it raises `NotImplementedError` until a later round.
- Rewiring the global-fit recipes to the JAX response.
- Repairing the shared venv (D2): reported, left to the user.

## Anti-goals

- A second copy of the frontend logic (trimming, `t0` / shift handling, buffers) living apart from
  `pyResponseTDI` and drifting from it.
- Changing CPU / CUDA results or signatures.
- A JAX path that silently extrapolates where the C++ returns zero.

## Approaches

**A. Mirror the C++ wrap surface only.** `LISAResponseWrapJAX.get_response_wrap(y_gw, ...)` etc. with
the C++ signatures, writing into the caller's buffers; frontends untouched apart from the backend list.
Smallest change. Cost: the buffers are numpy, so tracing stops at the frontend (no `jit` / `grad`
through it) and every call goes through the host.

**B. Functional core, thin wrap classes, a JAX branch in the frontends (recommended).** Pure functions
in `lisatools/jax/response/` hold the algorithm. `*WrapJAX` classes bind orbits + TDI config to those
functions and fill the backend slots. The frontends keep all their bookkeeping and, on the JAX backend,
call the functional methods and keep the returned arrays (the pattern `GBTDIonTheFly.__call__` already
uses for JAX). One implementation of the frontend logic, differentiable underneath.

**C. A separate JAX-native API** (new response classes, no relation to `pyResponseTDI`). Cleanest for
JAX-only users, but it duplicates the frontend logic and is not "JAX as one more backend".

Choice: **B** (my recommendation; the user has not picked yet).

## Design (approach B)

New / changed files, all under `src/lisatools/`:

- `jax/backend.py`: fill `KinematicsTableWrap=None` (D1); fill `LISAResponseWrap` / `LISAResponse`,
  `TDSplineTDIWaveformWrap`, `FDSplineTDIWaveformWrap` with the new classes.
- `jax/orbits.py`: C++ argument order (D3), the C++ interpolation formula, zero outside the tables
  with an explicit in-range mask (D4).
- `jax/response/direct.py` (new): `lagrange_delay`, `get_projections`, `get_tdi_delays`.
- `jax/response/wrappers.py` (new): `LISAResponseWrapJAX`, `TDSplineTDIWaveformWrapJAX`,
  `FDSplineTDIWaveformWrapJAX`.
- `jax/response/tdi_on_the_fly.py` (new): the source-agnostic `run_wave_tdi` (today only in
  `gbgpu.jax.tdi_on_the_fly`, which LAT cannot import); spline-backed `JaxAmpPhaseSource` classes.
- `jax/response/projection.py`: the two guards of D4; TDI units evaluated as one padded table
  instead of a Python loop (compile time).
- `response/directresponse.py`, `response/tdionfly.py`: JAX branch; `supported_backends` with JAX.

Kernel shape (JAX-native, per the backend hierarchy rule: JAX may differ internally, must match outputs):

- Everything is vectorized over the time samples; the batch axis is `jax.vmap`.
- Static at trace time: number of samples, Lagrange order, the TDI combination table, the start
  indices. Traced: waveform samples, sky angles, `t0`, the sub-sample shift.
- The Lagrange stencil is a fixed-length sum over the `(order + 1) / 2 - 1` pairs with gathered
  samples; the prefactor is the exact product, as in the current C++ (`lagrange_prefactor`), not the
  1001-entry table that `pyResponseTDI._fill_A_E` still builds.
- TDI units: the per-unit delay links are padded to the longest unit into an integer table, and one
  vectorized expression runs over units, then a segment sum into the 3 channels.
- Orbits passed to a JAX response may be CPU-backend `Orbits`; their tables are converted once.
  The "orbits backend == response backend" assert is relaxed for JAX.
- Outputs under the JAX backend are `jax.numpy` arrays (`xp` is `jax.numpy`).

Gradients: the integer part of a delay has zero derivative and the fractional part carries it, so the
derivative is that of the piecewise Lagrange interpolant. Amplitude / phase extraction is piecewise
constant in its sign and winding counters; gradients are undefined at amplitude nulls, as expected.

My calls (not yet agreed): approach B; base branch `l2d-dev`; no in-place C++-signature adapters in LAT
unless a consumer needs one; quintic path deferred; tests run in a venv private to this worktree.

Left to the builder:

- Output length when the input waveform is longer than `num_pts`. The C++ kernel indexes `y_gw` with
  the input length while `pyResponseTDI` allocates it with `num_pts`; `dev` has a fix (`18db12af`)
  that `l2d-dev` lacks. Match the CPU frontend of the base branch for equal lengths, and check the
  unequal case against it before choosing.
- Test tolerances: scale them with the spacing of doubles at the sample index (see Feasibility),
  with a short-input case that must agree far more tightly than a long one.
- Whether the padded-table TDI evaluation is a `vmap` over units or a `lax.scan` (memory vs compile
  time at N ~ 1e6 samples and 48 units); measure both.

## Rounds

1. **Backend repair + direct response** (detailed in the checklist).
2. **TDI on the fly** (TD and FD spline wraps, frontends, projection rework). Sketch only; to be
   detailed after round 1 is reviewed.
3. **Later, sketch:** quintic projection; JAX-GPU validation and timing on the cluster; all-JAX phentax
   MBH waveform classes; GBGPU re-exporting LAT's `run_wave_tdi`; forward-port to `dev`.

## Open questions for the user

1. What is the JAX response for: gradients through the full MBH chain, running on JAX-GPU without the
   cupy hop, or something else? It decides how much of the frontends has to be traceable.
2. Is `l2d-dev` the right base (rather than `dev`)?
3. Rounds: direct response first, on the fly second, or both in one round?

# JAX response: direct response and TDI on the fly (design, 2026-11-24)

Status: **rounds 1 (backend repair + direct response), 2 (TDI on the fly) and 3a
(`PhenomTHMTDIWaveform` computed in JAX, with a hand-over of the result to another backend)
implemented**, on the CPU only; the later rounds are a sketch.
Checklist: `tasks/todo_jax_response.md`.
Branch `feat-jax-response` (from `origin/fix/l2d-dev-tmp` at `b86e3731`), worktree
`.claude/worktrees/jax-response`.

## Decisions by the user (2026-11-24)

- The JAX response is wanted for **derivatives** and for **running on GPU with JAX only**.
- Base branch: `fix/l2d-dev-tmp`.
- Order: the direct response first, checked against the C++ one; TDI on the fly after it, checked
  against **both** direct responses (JAX and C++).

## Round 1 results

`pyResponseTDI` and `ResponseWrapper` run with `force_backend="jax"`; the functional layer is
`lisatools.jax.response.direct` (`get_projections`, `get_tdi_delays`), the backend slot is
`LISAResponseWrapJAX`. Measured against the CPU C++ on this Mac (arm64, JAX 0.8.3 on CPU), TDI 2,
order 25, 131072 samples at 10 s:

| Quantity | JAX vs C++ |
|---|---|
| White-noise `<h|h>`, `<d|h>` (d = C++, h = JAX) | 1.5e-15, 8e-16 |
| Projections, median sample | 6e-16 of the maximum |
| TDI, median sample | 2e-14 of the maximum |
| TDI stage alone, from the C++ projections, every sample | 1e-14 |
| Projections, worst sample | 4.6e-11 (0.4% of samples above 1e-14, 0.02% above 1e-13) |
| TDI, worst sample | 1.5e-10 (0.8% of samples above 1e-13) |

What sets these numbers (this replaces the reading in "Feasibility" below, which was half right):

1. **The fractional delay.** `fraction = 1 + integer_delay - delay * sampling_frequency` contains a
   product as large as the sample index. The C++ built here fuses the product into the subtraction
   (one rounding; clang on arm64 and nvcc do this by default, gcc with `-march=native` on x86 can),
   XLA does not (two roundings). That alone moved every sample by about one spacing of doubles at
   the sample index, and made jitted and eager JAX disagree with each other by 1e-11. The JAX
   kernel now subtracts the rounding error of the product explicitly (Dekker two-product), which
   reproduces the fused result on any compiler. A mutation test confirms the tests depend on it.
2. **The delayed time.** `t - k.x / c` is rounded to the spacing of doubles at the absolute time. Any
   last-bit difference upstream (e.g. `cos` of the sky angles from two math libraries) flips that
   rounding on a few samples in a thousand. This is the worst-sample row; it is present between any
   two builds (jitted and eager JAX differ by the same amount) and I did not try to remove it.
   Reproducing the fused multiply-add in this step too changed nothing, so it is not the cause.

Not measured: JAX on GPU (none on this machine), and a C++ build without fused multiply-add (the
worst-sample numbers would then apply to every sample; the test tolerances allow for it, the
`1e-14` median checks do not).

Also found and fixed on the way: `OrbitsWrapJAX` interpolated with the fractional index
`(t - t0) / dt - floor(...)`, which moved positions by up to 0.7 mm (2e-12 relative) against the C++;
it now uses the C++ expression and agrees to 4e-16.

Side observation on the C++, not acted on: item 2 means each delayed time carries a rounding of the
spacing of doubles at the absolute time (1.9e-9 s at t = 1e7 s, 1.5e-8 s at 1e8 s). Forming the
delay in samples from the small part only (`i - (L + k.x / c - shift) * fs`) would remove it in every
backend. That is a change to the C++ kernels and the user's call.

Frontend behaviour under JAX:

- `get_projections` / `get_tdi_delays` return and store `jax.numpy` arrays; CPU-backend `Orbits` are
  accepted (their tables are copied to JAX once).
- They can sit inside `jax.grad` (tested for the sky longitude). They cannot be jitted or vmapped
  as a whole (Python-side checks on values); jit / vmap the functional layer instead.
- `use_spline=True` raises `NotImplementedError`.
- A waveform longer than `num_pts` is cut to `num_pts` (as the fix `18db12af` on `dev` does for the
  C++; the C++ path on this base is untouched).

Pre-existing, not touched: `pyResponseTDI.get_tdi_delays(y_gw=...)` reads `self.orbits`, which the
class does not define, so entering projections directly fails on every backend.

### Memory (found on 2026-11-25, fixed)

One small direct-response call (8192 samples) peaked at 6.2 GB on JAX. Two causes:

- The stock orbit grid (`linear_interp_setup=True`: 50 s over the whole file) has 3.16 million
  rows; building it peaks at 2.9 GB on any backend. That is existing behaviour and is untouched.
  A JAX response holds one more copy of the tables (0.8 GB).
- My kernels closed over the orbit tables, so `jit` compiled them in as constants, and each link
  sliced a whole column of the position table. Fixed: `OrbitsWrapJAX` is a pytree whose leaves
  are the tables, the wraps pass it to the compiled kernels as an argument, and every lookup
  gathers only the two rows around a time. Tests assert that no constant or intermediate value of
  the kernels has the length of a table.

The JAX tests use a one-hour orbit grid built once; each test module now runs in about 25 s at
2.0 - 2.5 GB in one process. When you jit the functional layer yourself, pass the orbits as an
argument of the jitted function.

## Round 2 results

`TDTDIonTheFly` and `FDTDIonTheFly` run with `force_backend="jax"`. The functional layer is
`lisatools.jax.response.tdi_on_the_fly` (`td_spline_tdi`, `fd_spline_tdi`, `run_single_source`,
`run_wave_tdi`); the backend slots are `TDSplineTDIWaveformWrapJAX` and
`FDSplineTDIWaveformWrapJAX`.

Against the C++ on-the-fly kernels on the CPU (3 sources, 1024 samples, TDI 1 and 2, equal-arm and
ESA orbits):

| Quantity | JAX vs C++ |
|---|---|
| Complex TDI samples | 2e-10 of the maximum |
| `tdi_amp` | 2e-10 |
| `tdi_phase` | 4e-9 rad |
| `phase_ref` | 6e-11 rad |

These are the size of one rounding of a phase of about 1e6 rad (2e-10 rad), amplified by the TDI
cancellation; the 2 pi offset of the spike is gone (see the extraction fix below).

Against the direct response, as the user asked: the same source through `td_spline_tdi` (JAX) and
through `pyResponseTDI` on the CPU (C++) and on JAX. The two direct responses agree with each other
far below the numbers here (median sample 2e-14, worst sample 1e-10, see round 1), so the on-the-fly
result is at the same distance from both to the digits shown:

| Case (16384 samples at 10 s, order 25) | Orbit grid 3600 s | 1200 s | 400 s |
|---|---|---|---|
| TDI 2, 1 mHz | 1.04e-6 | 3.5e-7 | 1.2e-7 |
| TDI 2, 10 mHz | 1.3e-8 | 4.4e-9 | 1.5e-9 |

The difference is proportional to the orbit grid step and does not change with the interpolation
order (25 or 35). It comes from the piecewise-linear orbit: the direct response interpolates its
projections across the kinks at the orbit nodes, the on-the-fly kernel evaluates on either side of
them. Extrapolated to the stock 50 s grid it is about 1e-8 at 1 mHz and 2e-10 at 10 mHz; that
case was not run (it needs the 3 GB orbit build).

What changed in the existing JAX code:

- `projection.get_tdi_Xf_single`: TDI units as a padded table under `lax.scan` (compile time for
  the 2nd generation 3 - 5 s, was 1 - 2 min); the `|1 - k.n| < 1e-12` skip and the zero output
  outside the orbit tables of the C++ (D4). The GBGPU JAX kernels call this function; they were
  **not** re-run.
- `amp_phase_extract`: the reference phase is reduced with the IEEE `remainder` of the C++ (the
  Python modulo was the 2 pi offset); the last sample takes the sign of the one before it.
- New `spline.py`: a not-a-knot cubic spline fit in JAX (tridiagonal solve), identical to scipy's
  coefficients, so derivatives pass through the fit. GPUBackendTools' JAX path fits with scipy on
  the host. Candidate to move into GPUBackendTools.

Derivatives: `jax.grad` through `TDTDIonTheFly` on JAX agrees with finite differences for the sky
longitude (2e-7) and for a scale of the amplitude samples, i.e. through the spline fit (3e-13).

A finding about the C++ FD path, for the user to decide. `FDSplineTDIWaveform::get_tdi` multiplies
`tdi_amp` by the amplitude spline, but it is never called: `get_tdi` is not virtual and
`LISATDIonTheFly::run_wave_tdi` calls the base one. So the C++ `FDTDIonTheFly` returns the response
of a unit-amplitude wave (amplitudes of order 1 for inputs of 1e-21) and its amplitude spline is
unused. The JAX path returns the same by default; `fd_spline_tdi(..., apply_amplitude=True)` gives
the scaled output. Nothing in LAT, GBGPU or BBHx uses `FDTDIonTheFly`.

Not done in round 2: any run on a GPU; `jit` / `vmap` of the frontends as a whole (use the
functional layer); the all-JAX phentax waveform classes; the full project test suite (see the
checklist).

## Round 3a results: `PhenomTHMTDIWaveform` computed in JAX (2026-11-25)

Decision by the user (2026-11-25): the generic setup (data, residuals, likelihood) still relies on
cupy, so the class does waveform + response + FFT in JAX and must be able to **return the finished
signal on another backend**. JAX output stays available, because derivatives need it.

What changed:

- `PhenomTHMTDIWaveform(force_backend="jax")` keeps the phentax output in JAX through the response
  and the FFT / STFT. The DLPack hop that sat after phentax is gone on this backend
  (`JaxBase._from_jax` returns the array as it is when the owner's `xp` is `jax.numpy`;
  `_to_jax` passes JAX arrays and traced values through).
- New argument **`output_backend`** on `TDWaveformBase` (passed through by
  `TDPyResponseWaveformBase` and `TDTDIOnFlyWaveformBase`, listed in `wrapper_kwargs`). `None`
  (default): results on the compute backend. With `force_backend="jax"` it may name another
  backend (`"cpu"`, `"cuda12x"`, `"gpu"`): `__call__`, `get_signals_for_residuals` and
  `get_td_signals` (the three methods the global fit uses) hand their result over once, at the
  return. `compute_tdi_channels` always returns compute-backend arrays. Any other mixed pair
  raises `ValueError`.
- The hand-over: JAX to cupy by `cp.from_dlpack` (same device, no copy; the call the class made
  after phentax before); JAX to numpy by `np.array` (one copy: the no-copy view of a JAX array is
  read-only). Domain objects go through `DomainBase.with_backend`, which gained the JAX branches
  (to JAX, and from JAX to cupy / numpy).
- JAX-only branches at the in-place writes of the time-domain base: the scatter of
  `build_common_grid`, the chunk assembly of `fft`, `_td_signal_on_grid`, and `tukey`. **The
  numpy / cupy statements are unchanged** (they are on the path of the production runs and cupy
  cannot be run here); one form for all three array modules can follow once it runs on the cluster.
- A WDM target on the JAX backend raises `NotImplementedError` at construction (the WDM transform
  writes in place).

Measured on this Mac (arm64, JAX on CPU), JAX against the `cpu` backend, TDI 2 XYZ, order 25,
3.8 days at 10 s, one-hour orbit grid:

| Quantity | JAX vs `cpu` |
|---|---|
| Polarizations out of `wave_gen` | identical |
| TDI channels, median sample / worst sample | 5e-16 / 1.8e-12 of the maximum |
| `__call__` and `get_signals_for_residuals`, FD, worst sample | 5.4e-13 |
| `__call__` and `get_signals_for_residuals`, STFT, worst sample | 2.8e-13 |
| White-noise `<h|h>`, `<d|h>` (d = `cpu`, h = JAX), FD | 8e-16, 2e-16 |
| White-noise `<h|h>`, `<d|h>`, STFT | 1e-15, 4e-16 |
| `output_backend="cpu"` against the JAX result | identical, writable numpy arrays |

Derivatives (`jax.grad` of `sum |signal|^2` against central finite differences, through
`compute_tdi_channels` and through `__call__` to FD): all eleven parameters agree, to 2e-9 - 4e-8
(`m1`, `m2`, `s1z`, `s2z`, `distance`, `phi_ref`, `inclination`, `psi`, `ra`, `dec`, `merger_time`;
for `merger_time` the finite difference converges to the gradient as its step shrinks, 1e-3 at
100 s down to 2e-9 at 0.05 s). Cost on this machine: a gradient in `ra` or `dec` takes about 1 s
and one in `distance`, `phi_ref` or `inclination` about 10 s, with the process near 3 GB; a
gradient in `merger_time` takes it to 4.9 GB, one in a mass to 7.0 GB (72 s). Only the first group
is in the test suite.

Compilation when the source length changes (single source, `compute_tdi_channels`):

| Call | Time | Jitted functions compiled |
|---|---|---|
| First call | 9.0 s | 142 |
| Same parameters, or new sky position | 0.07 s | 0 |
| `merger_time` moved (same input length, output cut by one sample more or less) | 0.09 s | 6 small ones |
| New source length (masses changed) | 1.3 - 1.5 s | 49, the response kernel (`one_source`) among them |
| That length again | 0.04 s | 0 |

So a new input length costs about 20 times a repeated one on this CPU. `wave_gen` cuts the padded
phentax grid to each source's valid length and `wave_gen_batch` to the longest of the batch, so in
a sampler most calls would have a new length, and each compiled shape stays in the cache. This is
the main obstacle to sampling with this class on JAX; the remedy (keep the fixed-length padded
grid on JAX) changes behaviour and is left for round 3c.

Found on the way:

- `build_common_grid` on numpy: a template that runs past the grid end gets its last grid sample
  overwritten with zero (out-of-grid samples are zeroed and clipped onto the edge index, and the
  last write wins). The Tukey window is zero on that sample, so the transformed output is not
  affected. The JAX branch adds into the zero array and keeps the valid sample; the two backends
  agree after the window. The numpy / cupy line was left as it is.
- `isinstance(ra, float)` decides "single source" in `_apply_response`, so a traced `ra` (under
  `jax.grad`) gives an output with a leading batch axis of one. Left as it is.
- `get_signals_for_residuals` to FD needs the source inside the data span on any backend
  (`pad_td_signal` does not clip a source that ends after the data); and `freq_max` above the
  Nyquist frequency trips an assertion in `FDSignal`. Both pre-existing, both left.
- `kwargs` is used to rebuild generators (`addremovemove.py`, one per device), so every
  constructor of the family must accept every key of `wrapper_kwargs`. A test now checks it.

Not done in round 3a: any run on a GPU, so **the hand-over to cupy has run nowhere** (it is tested
with numpy as the output); GPU memory with two pools on one card (JAX now holds the response and
the FFT as well as phentax); `jit` / `vmap` of the class as a whole; WDM on JAX;
`PhenomTHMTDIOnFlyWaveform`; the SOBBH class; selecting JAX from the global-fit configuration. The
default orbits (`orbits=None`) were not run on JAX (the stock grid costs 3 GB to build).

## Intent

Make the LISA response available on the JAX backend next to the CPU and CUDA ones:

1. the **direct response** from the polarizations `h_+ + i h_x` (`pyResponseTDI`, `ResponseWrapper`;
   C++ `LISAResponse::get_response` + `get_tdi_delays`);
2. the **spline-fed TDI on the fly** (`TDTDIonTheFly`, `FDTDIonTheFly`; C++ `TDSplineTDIWaveform`,
   `FDSplineTDIWaveform` on top of `LISATDIonTheFly`).

Why (confirmed, see the decisions above): the phentax MBH generators are JAX but hand their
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

Choice: **B** (my recommendation; the user answered the three open questions and did not object).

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
3. **3a, done:** `PhenomTHMTDIWaveform` computed in JAX, result in JAX or handed to another backend
   (see "Round 3a results").
4. **Later, sketch:** 3b `PhenomTHMTDIOnFlyWaveform` on JAX; 3c fixed-length input on JAX (one
   compilation instead of one per source length) and `jit` of the whole chain; 3d the global fit
   (how a block asks for JAX compute; the builder passes `force_backend=g.force_backend` today),
   with GPU validation, timing and memory on the cluster; quintic projection; WDM on JAX; the SOBBH
   class; GBGPU re-exporting LAT's `run_wave_tdi`; forward-port to `dev`.

## Open questions for the user

Answered on 2026-11-24, see "Decisions by the user" at the top.

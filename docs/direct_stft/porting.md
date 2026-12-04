# Direct STFT: what would move from the array library to C++ / CUDA / JAX

Requested by the user on 2026-12-04, so that these pieces are not lost track of. Everything the direct STFT
work adds is array-library code (NumPy / CuPy / SciPy); this file lists each piece, when it runs, what keeps
it slow or host-bound today, and where it would go under this repository's backend hierarchy (a CUDA kernel
in a single-source `.cu` with its CPU mirror; a JAX counterpart written with JAX idioms). It is kept current:
a task that adds or changes array-library code adds or updates its rows in the same commit.

**Status of every row:** written for NumPy / CuPy, run on NumPy only. No row has run on a GPU or with JAX.

Columns
- **Runs:** per grid (once per `(SegmentGrid, tol)`, cached), per template call (once per batch), per row
  (work proportional to the number of batch rows), per cell (work proportional to the number of cells).
- **Priority:** 1 = in the hot path of every template and worth a kernel if the GPU timing justifies the
  method at all; 2 = hot path but cheap, port together with a neighbour; 3 = set-up, leave in Python.

## Pieces added by this work

| Piece (file: function) | Runs | What it does | Slow or host-bound today because | Native target (CUDA + CPU mirror; JAX) | Resembles | Priority | Task |
|---|---|---|---|---|---|---|---|
| `direct_stft/plan.py: window_margin` | per grid | leakage half-width [bins] of the grid's window at `tol`, from the window's rfft zero-padded 8 times; `window.size` when none below N/4 (forces full cadence); cached by (SHA-1 of the window bytes, size, `tol`, `pad`) | host NumPy by design: one rfft of 8 N points and one hash, once per (grid, tol) | none: stays in Python, returns a scalar for the planner | none found | 3 | 2 |
| `direct_stft/plan.py: design_crossfade` (+ `_tail_start`) | per grid (per `tol`) | scans Kaiser `beta` = 2..39, for each the leakage of a crossfade pair (rfft of 131072 points), keeps the smallest `g`; builds the read-only 65537-point crossfade table; `lru_cache`. `_tail_start`: first rfft bin whose two-sided tail is at most `tol**2` (None at `tol <= 0` or in the upper half of the range) | host by design: a Python loop over 38 `beta`, 38 FFTs, SciPy `kaiser` (about 0.05 s once per `tol`) | none: stays in Python; the caller moves the table to the device once | none found | 3 | 2 |
| `direct_stft/plan.py: crossfade` | per cell (every sample of a crossfaded cell) | the crossfade at `u` by linear lookup in the uniform table (clip, floor, two gathers, lerp); the cell left of a boundary takes `1 - cf(u)` at the same `u` | `xp` code, no loop, but one launch and one temporary per elementwise step on CuPy; copies the 0.5 MB table to the device on every call if the caller did not move it once | absorbed into the cell evaluation (Task 3 `_transform_decimated` / `_full_cadence`): weight `window * cf` computed per sample in the evaluation kernel, table in global memory; JAX: the same gather inside the jitted evaluation | none found | 2 | 2 |
| `direct_stft/plan.py: crossfade_margin` | per cell (planner) | margin [bins] of a cell's crossfades, `ceil(min(g N / (2 h), N))`, clamped in floating point before the int cast (`g` may be `inf`); 0 where `h = 0` | `xp` code, no loop; a few elementwise launches | absorbed into the planner (Tasks 4-5 `plan`) | none found | 2 | 2 |
| `direct_stft/plan.py: decimation_ladder` (+ `divisors`) | per grid | the usable `(D, M = N / D)`: divisors of `nperseg`, greedy thinning (`M >= min_length`, `M <= N / ratio`, consecutive `M` at least `ratio` apart), always ending with `(1, N)`; one warning when no decimation exists | host by design: a Python loop over the divisors (at most about 100), `warnings.warn` | none: stays in Python; the caller moves `(D, M)` (about 20 entries) to the device once | none found | 3 | 2 |
| `direct_stft/plan.py: pick` | per cell (planner) | for each needed band width, the `(D, M)` of the shortest ladder FFT with `M >= need` (`D = 1` when none fits): one `searchsorted`, a clip, two gathers | `xp` code, no loop; copies the small ladder to the device on every call if the caller did not move it once | absorbed into the planner (Tasks 4-5 `plan`): the ladder in constant or shared memory, a search per cell | none found | 2 | 2 |

## Existing native pieces this work relies on

| Piece | Used for | Note |
|---|---|---|
| `gpubackendtools.interpolate.CubicSplineInterpolant` (native, CPU + CUDA) | the not-a-knot coefficients of the tracks (built by the on-the-fly response, or by `cubic_tracks`) | only the coefficients are used; its evaluation call is NOT used (it flushes the CuPy memory pool on every call) |
| `TDTDIonTheFly` / `lat_spline_tdi_waveform.{hh,cu}` (native, through `build_tdi_tracks`) | the sparse TDI tracks the MBHB adapter consumes | unchanged by this work |
| `xp.fft` (pocketfft on NumPy, cuFFT on CuPy) | the batched complex FFTs per length and the batched real FFT of the full-cadence buffers | a native port would call cuFFT / the CPU FFT directly with cached plans |

## Paths never run on a GPU or with JAX

- All of `lisatools.direct_stft` and `lisatools.sources.bbh.direct_stft` on CuPy (no GPU on the development
  machine). First run: `tests/test_direct_stft_gpu.py` and `scripts/mbh/direct_stft_benchmark.py --backend cuda`.
- There is no JAX version of any piece.

## Host steps of one template call (the Python that a native driver would absorb)

Filled in as the tasks land: loops over the distinct FFT lengths, over the tree levels, over the check
rounds; scalar read-backs used to allocate.

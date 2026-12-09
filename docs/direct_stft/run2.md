# MBHB direct STFT controls

Run from the direct worktree. Use a fresh JSONL output outside the archive. One process owns the waveform slot at a time. The first command exercises a complete source at the default planner depth. The second runs the 18 source, tolerance and depth combinations, reusing the reference waveforms and covariance for each source.

```sh
.claude/pyoverlay/py scripts/mbh/direct_stft_run2.py --rows 15 --tols 1e-4 --depths 1 --repeat 1 --out /tmp/mbh-direct-smoke.jsonl
.claude/pyoverlay/py scripts/mbh/direct_stft_run2.py --rows 0 15 18 --depths 0 1 full --tols 1e-4 1e-5 --out /tmp/mbh-direct-controls.jsonl
```

Set `MOJITO_DATA_PATH` to the local catalogue and bricks. On the box, use the Python environment that imports this checkout. `--backend cuda12x` requests LAT, CuPy and x64 JAX on the same GPU. The three observations use the source-local epochs. The comparison fixes the instrument amplitudes at the Run 2 injection and uses zero Galactic foreground. Historical walker replay would require that walker's noise state and segment epochs.

## Family sampler selection

`--family-backend` selects ordered family sampling in both the adapter and the frozen-track direct transform. The default is `array`. The full-cadence oracle always uses `array` on the same tracks. In the Run 2 driver a list of samplers shares the source window, weights, dense oracle and frozen tracks. When the list includes `array`, it runs first at each depth and tolerance. Each port's `vs_array_direct` field then gives the placed adapter and frozen-core discrepancies against that array direct result. The exit gate includes worst-segment L2 and exact empty segments for both comparisons.

```sh
python scripts/mbh/direct_stft_run2.py --rows 15 --tols 1e-4 --depths 1 --family-backend array native jax --repeat 1 --out /tmp/mbh-family-row15.jsonl
python scripts/mbh/direct_stft_benchmark.py --backend cpu --systems mbh_1e6_5e5_tm20 --grids tukey0.1_1d_contig --segments 18:19 --max-depth 1 --tol 1e-4 --family-backend native --repeat 2 --out /tmp/mbh-family-cache.jsonl
```

The cache/adapter benchmark takes one sampler per invocation. Its optional `--out` writes a fresh JSONL with selector, oracle, repeats, accuracy and cost per case. The native sampler requires the LAT backend's `mbh_direct_family_track` binding. The JAX sampler uses x64 on the array owner's device. On a CUDA box select its installed LAT backend with `--backend cuda12x` (or its CUDA version).

### Matched CPU smoke on row 15

The three samplers used depth 1, `tol=1e-4`, `max_pairs=262144`, and the same placed 47-segment grid. All three passed against the independent array dense oracle with worst-segment relative L2 of `2.15528e-5` and 332,488 member-sample evaluations. Their weighted residual against production pyResponse was 7.79414. The on-the-fly versus pyResponse baseline was 7.79245. [Full matched row 15 records (JSONL)](run2-cpu-family-row15.jsonl)

| Family sampler | Frozen direct (s) | Whole adapter warm-up (s) | Whole adapter after warm-up (s) | Worst segment L2 vs array direct |
|---|---:|---:|---:|---:|
| array | 0.1197 | 0.8693 | 0.7611 | reference |
| native | 0.0599 | 0.7119 | 0.6924 | 2.48e-17 |
| jax | 0.0656 | 3.1350 | 0.7274 | 1.68e-14 |

Each timing has one synchronized repeat. The adapter and frozen core gave the same port-to-array errors. The process peaked at 5.20 GB RSS. The driver revision was `8dbcbaec` and the staged native CPU binding came from `e649de25`. The two branch-local JAX source files match commit `16ae4aad` byte for byte.

## Reference and normalization

- `pyresponse` is the Run 2 MBHB waveform specified in `blocks/mbh.yaml`. `onfly` uses the same physical parameters and start, with on-the-fly TDI and configurable Phenom coarse-graining (scale 12 by default). `same_tracks_dense` uses the exact dense evaluation of the same on-the-fly splines as the direct transform. The runner compares the public adapter against all three, and compares the transform in isolation against the frozen splines.
- The branch-local grid and noise helpers derive from integration commit `6c7592cc` in `scripts/validation/{mbh_stft_preset,mojito_run2_noise}.py`. The span reader comes from that commit's `mojito_sources.orbits`. The raw 2.5 s cadence sets the filter design. Both orbits use the configured 2493162305.42235 m nominal arm. The analysis uses 5 s samples, contiguous one-day segments, FFT bins 9–8639 inclusive, and Tukey alpha 10000/86400.
- The CPU XYZ covariance includes the upstream AA, zero-phase Butterworth and decimator power responses, the signed alias at `f - 0.2 Hz`, and convolution with the actual sample window. The runner uses original windowed `dt * rfft` template pixels. The helper supplies `2 df invC` and the per-segment bilinear form supplies the other factor of two. A two-segment CPU test checks the full matrix against independent coefficients.
- JSONL records include weighted residual norms and fixed-parameter normalized mismatch. The direct accuracy gate uses worst per-segment relative L2 over channels and kept bins above the existing relative norm floor of 1e-13, with exact zeros required for empty reference segments. A separate pyResponse residual measures the generator and response differences. Timings include one warm-up and all repeats. The runner brackets calls with JAX and device completion. Both original-call and placed-output times are available for the public dense waveforms. The adapter returns the placed output directly. CPU RSS is the process high-water mark. CuPy pool reservation is a sample after the case and excludes JAX allocations.

## Measured Run 2 CPU controls

The archive preserves each source’s run settings, baseline comparisons, six depth/tolerance comparisons and completion record. To examine the production response discrepancy, read `onfly_vs_pyresponse` in the baseline record and compare it with `direct_vs.pyresponse` in each comparison record. [Full measured CPU records (JSONL)](run2-cpu-08f37f41.jsonl)

Local commit `08f37f41`, x64 JAX 0.8.3, `lisatools_cpu`, 47 complete segments per source and `max_pairs=262144`. Each source ran in a fresh process. Times below are medians of two synchronized post-warmup calls. All 18 cases met the per-segment transform and adapter criteria. The smoke and the full matrix used the same configured grid, covariance and local drive.

| Row | Tolerance | Worst core L2 / tol across depths | Evaluations at depth 0 / 1 / full | Whole adapter at depth 0 / 1 / full (s) | Largest weighted residual vs on-the-fly |
|---:|---:|---:|---:|---:|---:|
| 0 | 1e-04 | 0.161 | 161,928 / 161,928 / 144,938 | 6.368 / 7.057 / 6.608 | 0.003491 |
| 0 | 1e-05 | 0.152 | 376,428 / 376,428 / 366,594 | 6.631 / 6.407 / 6.389 | 0.001537 |
| 15 | 1e-04 | 0.216 | 332,488 / 332,488 / 306,642 | 0.805 / 0.811 / 0.814 | 0.01528 |
| 15 | 1e-05 | 0.192 | 711,028 / 711,028 / 655,368 | 1.121 / 1.001 / 0.944 | 0.0001628 |
| 18 | 1e-04 | 0.172 | 167,090 / 167,090 / 169,086 | 0.427 / 0.420 / 0.434 | 0.0001233 |
| 18 | 1e-05 | 0.699 | 295,900 / 295,900 / 301,088 | 0.462 / 0.465 / 0.478 | 0.0004225 |

Depth 1 reproduced the depth-0 counts in all six real cases. Full depth on row 18 increased evaluations by 1.19% at `1e-4` and 1.75% at `1e-5`. The across-depth cost inequality seen on the 18 cached cases therefore has two real counterexamples.

| Row | Peak RSS (GB) | Baseline on-the-fly vs pyResponse weighted residual | Normalized mismatch | Frozen dense vs on-the-fly worst L2 | PyResponse / on-the-fly / track extraction / core dense (s) |
|---:|---:|---:|---:|---:|---:|
| 0 | 7.50 | 0.87022 | 2.7e-06 | 1.17e-12 | 2.973 / 10.130 / 6.453 / 1.365 |
| 15 | 5.12 | 7.7925 | 4.55e-05 | 3.24e-13 | 1.438 / 2.246 / 0.674 / 1.107 |
| 18 | 3.66 | 33.787 | 0.0008883 | 7.18e-14 | 0.623 / 0.929 / 0.365 / 0.379 |

The largest direct-versus-on-the-fly weighted error was 0.01528. The production-model residual is already present between the two baseline waveforms, especially on row 18. The adapter was faster than the on-the-fly baseline on all three rows. On row 0 it was slower than pyResponse and track extraction took 6.45 s. The three JSONL files took 208, 61 and 40 seconds respectively from first to last record, excluding interpreter startup.

## Cached accuracy and cost

The Hann hop-N/4 logistic onset at 0.04 day ramp width, padding fraction 0.5 and first amplitude fraction 1e-9 exceeded tolerance in segment 0. The ratios were 1.100878 at a shift of 11232 s (`tol=1e-5`) and 1.037458 at 12096 s (`tol=1e-4`) at all three depths. A failed cell that contains the first nonzero knot now escalates to full cadence. The initial plan and the check constant are retained.

The cost fixture counts absolute member-sample evaluations including crossfades and retries. Its own accurate baseline is frozen at `9a5b2bf7`. The three cached systems, three grids and two tolerances had identical depth-0 and depth-1 counts. Full depth reduced evaluations on all 18 cases. The regression checks apply a 15% ceiling at each depth and require full depth to cost at most depth 0. No wall-time threshold follows from evaluation counts.

### Original and accuracy-matched prototype costs

**The original 1.5× evaluation goal remains open.** Nine full-depth cases exceed the raw prototype count. Five still exceed 1.5× after calibrating the prototype to the required accuracy. The cached regression asserts both gates and currently reports nine raw and five matched subtest failures. Accuracy and the frozen accurate-cost ceiling pass at all three depths.

The replay starts at the nominal tolerance, multiplies it by 0.9 per trial, and stops at the first measured pass. Both transforms are scored against the same independent SciPy cubic series followed by windowed NumPy RFFTs. Every nonzero segment must meet its nominal relative L2 tolerance and empty segments must stay exactly zero. The denominator is all member-sample evaluations in the successful call, including crossfades and every internal refinement. The JSON also records every calibration attempt and their cumulative evaluations. The calibration cost is paid offline.

| System | Grid | Nominal | Full-depth evals | Raw proto evals | Raw ratio | Matched setting | Matched worst / nominal | Matched evals | Matched ratio |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1e6_5e5_tm20 | Tukey 1d | 1e-04 | 89,160 | 44,014 | 2.026 | 5.314e-05 | 0.8231 | 53,502 | 1.666 |
| 1e6_5e5_tm20 | Tukey 1d | 1e-05 | 151,710 | 82,258 | 1.844 | 5.905e-06 | 0.9276 | 139,350 | 1.089 |
| 1e6_5e5_tm20 | Hann 1d / 4 | 1e-04 | 207,564 | 134,632 | 1.542 | 8.1e-05 | 0.8889 | 139,292 | 1.490 |
| 1e6_5e5_tm19.6 | Tukey 1d | 1e-04 | 102,934 | 63,738 | 1.615 | 6.561e-05 | 0.9619 | 74,870 | 1.375 |
| 3e5_1.5e5_tm20 | Tukey 1d | 1e-04 | 103,186 | 45,262 | 2.280 | 6.561e-05 | 0.8226 | 53,212 | 1.939 |
| 3e5_1.5e5_tm20 | Tukey 1d | 1e-05 | 174,072 | 96,344 | 1.807 | 7.29e-06 | 0.9502 | 111,308 | 1.564 |
| 3e5_1.5e5_tm20 | Tukey 7d | 1e-04 | 59,220 | 33,148 | 1.787 | 8.1e-05 | 0.9897 | 33,524 | 1.766 |
| 3e5_1.5e5_tm20 | Hann 1d / 4 | 1e-04 | 128,372 | 79,552 | 1.614 | 7.29e-05 | 0.9480 | 83,040 | 1.546 |
| 3e5_1.5e5_tm20 | Hann 1d / 4 | 1e-05 | 193,514 | 114,428 | 1.691 | 5.905e-06 | 0.9697 | 130,752 | 1.480 |

The direct worst-segment errors in these cases were 0.069–0.254 times nominal. At day 20 on one-day Tukey, the heavy system used 30,856 full-cadence evaluations and redid 57 cells at `1e-4`. Its matched prototype used 21,400 and redid 20. The lighter system's four remaining misses had 19–114 redone cells, while the matched prototype had zero. Its largest single-segment cost excess on seven-day Tukey was 16,350 evaluations in segment 2. These counts locate the overhead in cadence selection and refinement. They do not measure FFT time or prove a speedup.

```sh
.claude/pyoverlay/py -m pytest -q tests/test_direct_stft_onset.py
.claude/pyoverlay/py -m pytest -q tests/test_direct_stft_run2.py
.claude/pyoverlay/py -m pytest -q tests/test_direct_stft_benchmark.py
.claude/pyoverlay/py -m pytest -q tests/test_mojito_run2_noise.py
.claude/pyoverlay/py scripts/mbh/direct_stft_cost_replay.py > /tmp/mbh-prototype-replay.jsonl
.claude/pyoverlay/py -m pytest -qs tests/test_direct_stft_cached.py
```

## Native operations and port boundary

At the measured revision `08f37f41`, the direct adapter reuses the installed native on-the-fly TDI response and spline fitting. Phenom generation uses the installed generator and JAX. The executor calls NumPy FFTs or cuFFT. On CUDA, its two package-local CuPy `ElementwiseKernel` functions accumulate members in a fixed order and assign one writer to each sorted destination. Device compilation and identity still require box verification.

The array library handles coefficient layout, knot summaries, range tables, live-span discovery, tree selection, cost decisions, spline evaluation, crossfades, FFT input construction, band-edge energy checks, refinement, folding and placement. The host schedules workspace tiles and FFT-length groups. The measurements above used the array family evaluator. The integration checkout's native and JAX heterodyned correction/projection code serves a different algorithm. This reference-free executor has no dependency on that checkout.

The bounded family-sampling port targets `tracks.evaluate` and ordered member accumulation. Profile that stage on the box before selecting it as the default. Use one component-local interval search per query and Horner evaluation for the carrier and three complex envelopes. Keep `max_pairs` per tile, repeat-knot endpoint conventions, the array implementation as the oracle, and the same logical evaluation counts. Gate an opt-in implementation on edge queries, padded knots, three depths, two tolerances and strict on-device row/reorder identity. Compare stage times and full adapter times. Kernel fusion can reduce the time per evaluation. The five counted-work misses need separate planner/refinement changes.

## CUDA acceptance

In the CUDA environment, check the installed checkout and device before collecting timings. The small device gate requires two passes. The larger gate checks rows alone and reordered. A skipped device test leaves GPU identity unverified.

```sh
python -m pytest -q -rs tests/test_direct_stft_batch.py -k cuda
python -m pytest -q -rs tests/test_direct_stft_gpu.py
python -m pytest -q -rs tests/test_direct_stft_native.py::test_cuda_family_track
python -m pytest -q -rs tests/test_direct_stft_jax.py::test_cuda_family_samples
python scripts/mbh/direct_stft_benchmark.py --backend cuda12x --systems mbh_1e6_5e5_tm20 --grids tukey0.1_1d_contig --max-depth 0 1 full --tol 1e-4 1e-5 --core-max-pairs 262144 --repeat 5
python scripts/mbh/direct_stft_run2.py --backend cuda12x --rows 0 15 18 --repeat 3 --out /tmp/mbh-direct-cuda.jsonl
```

The planner's combined-family flags in `full_cadence_pairs`, `_partition` and `_balance` only write the same Boolean value at a duplicate key. The floating-point accumulation and FFTs require actual device tests for row identity. In the box report, keep strict same-device repeat/singleton/reorder checks alongside CPU–CUDA numerical comparisons. Record skipped and out-of-memory cases explicitly. Use a device profiler for allocator-independent peak workspace. Compare cached transform-only, sparse response generation, full adapter and placed dense timings independently.

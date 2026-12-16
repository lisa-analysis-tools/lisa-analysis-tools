# MBHB direct STFT controls

The bounded merger receiver, the waveform default since 2026-12-15, steps at the data `dt` (see the [bounded direct STFT usage and source 3/19 measurements](bounded-response.md)); this driver keeps `--onfly-buffer historical` as its default and reaches the waveform defaults with `--onfly-buffer defaults`, which it refuses together with `--integration-cache`.

Run from the direct worktree. Use a fresh JSONL output outside the archive. One process owns the waveform slot at a time. The first command exercises a complete source at the default planner depth. The second runs the 18 source, tolerance and depth combinations, reusing the reference waveforms and covariance for each source.

**Default tolerance, 2026-12-16.** `direct_stft` and `MBHDirectSTFT` now default to `tol=1e-5` (`1e-4` before): at `1e-4`, Run 2 sources 7, 10 and 13 lose 9.64, 1.01 and 0.023 log-likelihood units, at `1e-5` their weighted residuals all fall below 0.007 ([weighted-error diagnostics](weighted-fac6446c.md)). The commands below pass `--tols` explicitly and reproduce the recorded controls unchanged.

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

### Historical three-sampler CPU smoke on row 15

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

## Refined merger response on rows 19 and 18

The direct branch at `0d8fe5a5` uses the integration merger grid from `8f766981`. Its half-width is 120 total-mass times plus the TDI delay buffer (`4d145794`). On a thinned native grid, `f1201e0c` preserves the intrinsic knots through the configured discard and four further knots. Both runs used full native detector knots, the configured output support, scale 12, depth 1, tolerance `1e-4` and `max_pairs=262144`. Array and native refer to the direct family samplers. The dense oracle evaluates the same fitted tracks at full cadence with the array sampler.

Each cached integration reference came from `4d145794`, which uses the same full grid. The prefix applies only when thinning. The runner checked the row, detector grid, full production pixel SHA-256 and exact noise weights before comparing the refined dense pixels. The values below are absolute Run 2 weighted residual norms across the complete source window, except for the final column.

| Row | Dense vs integration on-the-fly | Dense vs production | Direct vs production | Direct vs same-track dense | Worst direct vs dense segment relative L2 |
|---:|---:|---:|---:|---:|---:|
| 19 | 6.3867e-11 | 0.564100088 | 0.564099267 | 0.000154807 | 1.2567e-05 |
| 18 | 1.7847e-11 | 0.0588178899 | 0.148818024 | 0.1407214 | 1.36056e-05 |

Both CPU samplers returned zero measured difference to each other on each row. Row 19's direct–production residual was 23.80940 on the support-only fit. With refinement, the largest direct–dense contribution is 0.00015123 in segment 33. On row 18 the direct transform alone contributes a weighted residual of 0.1407214 despite passing the segment relative L2 gate. Replacing segment 34 alone with dense pixels gives 0.00002234 against same-track dense and 0.05881811 against production. The replacement uses the measured per-segment powers. [Segment replacement controls](refined-0d8fe5a5/segment-34-control.jsonl)

Node counts are per mode before the two STFT zero anchors. Each binary has eight modes. Member evaluations count actual samples across modes, including retries. The support-only row 19 counts come from the historical production-buffer run. Row 18 used the support-only source at `784f6a56` with the same placement, bounds and work-counter settings. [Row 19 support-only record](support-row19-2dd9eb89.jsonl) · [Row 18 support-only counts](refined-0d8fe5a5/support-only-row-18.jsonl)

| Row | Intrinsic → refined response nodes | Added nodes | Support-only → refined member evaluations | Change | Refined full-cadence member evaluations | Dense oracle member evaluations |
|---:|---:|---:|---:|---:|---:|---:|
| 19 | 1,634 → 7,743 | 6,109 | 331,442 → 374,908 | +43,466 | 279,896 | 1,105,920 |
| 18 | 1,487 → 5,799 | 4,312 | 362,396 → 386,000 | +23,604 | 269,756 | 1,244,160 |

The JSONL records include per-segment errors, mismatches, timings, repeated work, exact integration revisions and pixel checksums. [Refined row 19](refined-0d8fe5a5/row-19.jsonl) · [Refined row 18](refined-0d8fe5a5/row-18.jsonl)

To reproduce from the direct checkout, point `INTEGRATION_CACHE` at the directory containing the integration runner’s `response-19.npz` and `response-18.npz` reference files. Use fresh output filenames.

```sh
set -e
for row in 19 18; do
    JAX_PLATFORMS=cpu python3 "$SERIAL_WAVEFORM" "$DIRECT_PYTHON" \
        scripts/mbh/direct_stft_run2.py --rows "$row" --backend cpu --family-backend array native \
        --depths 1 --tols 1e-4 --scale 12 --max-pairs 262144 --repeat 1 --onfly-buffer production \
        --integration-cache "$INTEGRATION_CACHE" --out "/tmp/refined-row-${row}.jsonl"
done
```

## Configured detector-output support on row 19

Use `--onfly-buffer production` to forward the Run 2 response buffer to the on-the-fly waveform. The driver's default, `--onfly-buffer historical`, omits the output cut. The code revision determines the merger fit. Reproduce the support-only comparison below on `2dd9eb89`. The intervals in `baseline.detector_sample_support_s` are inclusive absolute detector seconds, with one pair per mode. The comparison scores every segment and bin of the source window.

The direct branch ports the output clock from integration commit `17c94eba`. It solves for the uniform Phenom start and end using one clock point, maps the labels to the data cadence, and applies the configured discard to the start of each binary. The delayed links and the fitted cubics retain their input history. The adapter passes the output interval through ragged-part reordering. The planner intersects it with the spline's active span and gives cells crossing a cut full cadence. The array, native and JAX family samplers enforce the bounds on the retained detector samples, including the `tol=0` and coherent-retry dense paths.

From the direct checkout in its CPU environment, with the local catalogue and the shared process lock configured:

```sh
JAX_PLATFORMS=cpu python3 "$SERIAL_WAVEFORM" "$DIRECT_PYTHON" \
    scripts/mbh/direct_stft_run2.py --rows 19 --onfly-buffer production \
    --backend cpu --family-backend array native --depths 1 --tols 1e-4 \
    --scale 12 --max-pairs 262144 --repeat 1 --out /tmp/mbh19-support.jsonl
```

The measured executable was `2dd9eb89`. At depth 1 and tolerance `1e-4`, all eight mode bounds were [132244032.327664, 132855972.327664] seconds, sample indices 481164 through 603552 in the source window. A SHA-256 comparison confirmed byte identity of the complete production pixel array with the independently cached integration waveform. The production waveform class and pyResponse wrapper also match their historical implementations. [Full measured CPU records (JSONL)](support-row19-2dd9eb89.jsonl)

| Row 19 metric | Historical `fac6446c` | Configured `2dd9eb89` |
|---|---:|---:|
| Direct vs production weighted error (array and native) | 833.32619 | 23.80940 |
| Direct vs production normalized mismatch | 0.0277235 | 2.36075e-5 |
| Direct vs production weighted error in first active segment (27) | 832.98599 | 0.0383055 |
| Direct vs production weighted error in last active segment (34) | 23.80325 | 23.80325 |
| On-the-fly vs production weighted error | 833.32575 | 23.79409 |
| Direct vs same-track dense weighted error | 0.01856287 | 0.01856285 |
| Direct vs same-track dense worst segment relative L2 | 2.37438e-5 | 2.37431e-5 |
| Member-sample evaluations, including full cadence | 160,982 | 331,442 |
| Member-sample evaluations at full cadence | 60,154 | 243,818 |

The configured independent array dense transform differed from on-the-fly by 9.76e-11 in weighted norm. The placed and frozen native comparisons to array direct both had zero measured error. One coherent segment rebuild and its repeated real FFT are included in the configured counts. The remaining production discrepancy concentrates in segment 34. This comparison kept the historical merger fit to isolate the output-support change. [Historical source record](catalogue-fac6446c/row-19.jsonl)

Each family can evaluate only the fitted response knots it receives. For a finite track with nonzero amplitude at its final knot, a delayed TDI path can remain live after the last fitted knot. Representing that tail requires the upstream response builder to supply later detector-time knots. The per-binary support convention follows singleton production rounding. A separate exact-half-sample tie with odd batch padding can move the historical batched production origin by one sample.

## Measured Run 2 controls at `fac6446c`

Across the full 20-row catalogue, rows 7, 10 and 13 exceeded a default weighted error (at `tol=1e-4`, the default when recorded) of 0.1 against on-the-fly. The separate diagnostic reports tighter-tolerance measurements and the residual after replacing the last scored segment with its dense pixels. [Weighted-error diagnostics](weighted-fac6446c.md)

All 18 array comparisons passed on the pinned CPU checkout. The largest error across the frozen transform and placed adapter checks was 0.69901 times nominal on row 18 at depth 0 and `1e-5`. Every empty same-track reference segment was exactly zero. The archive combines 15 additional controls with the three catalogue runs at depth 1 and `1e-4`. Those three also measured the native CPU sampler. Each comparison used the same array dense oracle, one synchronized repeat after warm-up, and `max_pairs=262144`. The archive identifies the five input streams by SHA-256 and includes the per-segment measurements and scored edges. [Full measured matrix (JSONL)](run2-cpu-fac6446c.jsonl)

| Row | Tolerance | Member evaluations at depth 0 / 1 / full | Worst same-track L2 / tol across depths | Largest weighted error vs same-track dense |
|---:|---:|---:|---:|---:|
| 0 | 1e-4 | 105,192 / 93,686 / 83,602 | 0.186 | 0.004564 |
| 0 | 1e-5 | 232,440 / 222,304 / 206,924 | 0.172 | 0.002414 |
| 15 | 1e-4 | 444,016 / 432,960 / 552,574 | 0.226 | 0.01528 |
| 15 | 1e-5 | 940,348 / 919,932 / 1,014,380 | 0.151 | 0.0001628 |
| 18 | 1e-4 | 302,630 / 302,630 / 442,626 | 0.136 | 0.0001227 |
| 18 | 1e-5 | 428,740 / 445,566 / 588,910 | 0.699 | 0.0004225 |

Physical cost increased 28.6% over `08f37f41`, from 6,033,440 to 7,759,460 member evaluations. All six row 0 cases became cheaper and all twelve row 15 and 18 cases became more expensive. Relative to the intermediate `6b967e7e` matrix, the terminal coherent-cancellation check rebuilt 19 segments at full cadence on rows 15 and 18. Each rebuild cost 138,240 member evaluations. These rebuilds account for the entire increase of 2,626,560 evaluations over the intermediate result. The full-depth row 15 case at `1e-5` also repeated a previously computed real FFT. The cached 1.5× gates use separate prototype comparisons, documented below.

| Row at depth 1, `1e-4` | Native vs array direct worst segment L2 | Direct vs on-the-fly weighted error | Direct vs pyResponse weighted error | On-the-fly vs pyResponse weighted error |
|---:|---:|---:|---:|---:|
| 0 | 0 | 0.001786 | 0.87028 | 0.87022 |
| 15 | 2.48e-17 | 0.01528 | 7.79414 | 7.79245 |
| 18 | 1.76e-17 | 0.0001227 | 33.78711 | 33.78711 |

The pyResponse discrepancy was already present in the production baselines. On rows 15 and 18 the largest segment residuals were 7.73857 in segment 6 and 33.69848 in segment 25. Each is the first scored on-the-fly segment, one segment before pyResponse crosses the scoring floor. Row 0 instead peaks in the last scored segment, 34, with weighted error 0.87027. All three comparisons have zero weighted error in the following segment, 35. These are zero-based segment indices within each source-local window.

## Historical Run 2 CPU controls at `08f37f41`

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

The cost fixture counts absolute member-sample evaluations including crossfades and retries. Its own accurate baseline is frozen at `9a5b2bf7`. At the frozen revision the three cached systems, three grids and two tolerances had identical depth-0 and depth-1 counts. Full depth reduced evaluations on all 18 cases. The regression checks apply a 15% ceiling at each depth and require full depth to cost at most depth 0. No wall-time threshold follows from evaluation counts.

### Intermediate physical controls at `6b967e7e`

The array adapter passed all 18 row/depth/tolerance comparisons against the frozen-track array dense transform. The largest worst-segment L2 was 0.700 times nominal and the largest weighted residual norm was 0.01528. All empty same-track reference segments remained exactly zero. Across the 18 cases, member evaluations fell from 6,033,440 to 5,132,900. The archive includes one warm-up and one measured repeat per case, source and device metadata, every segment error and the separate pyResponse and on-the-fly controls. [Measured physical CPU comparisons (JSONL)](run2-cpu-6b967e7e.jsonl)

| Row | Tolerance | Previous full-depth evaluations | Revised full-depth evaluations |
|---:|---:|---:|---:|
| 0 | 1e-4 | 144,938 | 83,602 |
| 0 | 1e-5 | 366,594 | 206,924 |
| 15 | 1e-4 | 306,642 | 276,094 |
| 15 | 1e-5 | 655,368 | 599,660 |
| 18 | 1e-4 | 169,086 | 166,146 |
| 18 | 1e-5 | 301,088 | 312,430 |

Sixteen cases used fewer member evaluations. Row 18 at `1e-5` rose 3.9% at depth 1 and 3.8% at full depth against the previous same-depth runs. At full depth 82,902 evaluations ran at full cadence, up from 67,674. The revised unsplit plan took 290,500 evaluations and met tolerance. The source-model discrepancy persisted in the full-depth pyResponse comparisons, with weighted residual norms of 0.87, 7.79 and 33.79 on rows 0, 15 and 18.

### Historical prototype cost misses

Before the planner change, nine full-depth cases exceeded the original 1.5× prototype count. Five exceeded 1.5× after calibrating the prototype to the required accuracy. The following table preserves those measurements. The accuracy and frozen accurate-cost gates passed at all three depths.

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

### Measured cost after scheduling from window leakage

Revision `fac6446c` passed both 1.5× gates on all 18 cached cases. The largest raw ratio was 1.470 on the day-20 heavy binary on one-day Tukey at `1e-4`. The largest matched ratio was 1.253 on the light binary on seven-day Tukey at `1e-4`. The worst live-segment error across the full-depth cases was 0.349 times nominal. Empty segments were exactly zero. The archive includes every prototype calibration attempt. In `before_c6d14f97`, `total` and `full` count member samples, `redone` counts retry decisions, and `fft` counts waveform FFT points with complex points weighted by two. [Measured cached comparisons (JSONL)](cost-cpu-fac6446c.jsonl)

| Full-depth total, 18 cases | Before | After |
|---|---:|---:|
| Member-sample evaluations, including retries | 2,453,902 | 1,752,054 |
| Cells retried, summed across rounds | 1,100 | 285 |
| Waveform FFT points, counting a complex point as two real points | 15,304,986 | 12,752,202 |

The planner measures the sampled data window's outer-eighth energy for tones at fractional-bin offsets on each FFT ladder rung. On a whole, in-band segment inside a track, it estimates each family's share of the segment energy from its envelope and chooses the first FFT accordingly. It compares the complex spectrum of the sampled tone with the full-rate window on the represented bins and counts power outside those bins. A comb of weak lines can otherwise alias coherently into the main lobe. Revision `d0b8c137` measured only the omitted power. Each measured spectrum still faces the `KAPPA = 0.02` check. After accumulation each accepted cell in a mixed segment also faces the same energy threshold using the actual completed spectrum, including full-cadence contributions. The runner reports `coherent_rechecks` for segments rebuilt at full cadence and `repeated_full_buffers` for additional real FFTs on already-buffered segments. A rejected cell still doubles its target width or goes to full cadence. The table is shared across tolerances and segment slices with identical windows on the host. Window-only preprocessing FFTs contribute to cold planning time. The FFT counter above counts waveform transforms.

The tree queries the knot ranges over each candidate's crossfade extent. A transition spans half the shorter neighbouring leaf, with the wider leakage margin fitted to the final leaf. Adjacent full-cadence leaves of the same family and segment share one evaluation through their complementary tapers. These changes apply independently of masses, grid names and source indices.

In experiments on the same fixtures, ignoring FFT costs reduced member evaluations by 39% and raised waveform FFT work by 6.37×. Choosing a shorter retry from a fitted power-law slope saved about one further percentage point of total evaluations once the window estimate was in place. The measured gate passed with the existing doubling rule.

The final checks cover three synthetic failures. With two nearly cancelling decimated families, the initial window schedule gave 25.08 times tolerance on a 4,096-sample Hann grid at `1e-4`. Eight weak comb lines in a modulated Hann window gave 2.90 times tolerance through coherent aliasing. Both pass against independent analytic signals. With mixed cadences, two carriers 0.001 bins apart with amplitudes 1 and −0.99 gave 25.88 times tolerance on `01983121`. Rebuilding the affected segment now reproduces the dense pixels exactly. The 12,352 member evaluations include all discarded work and both real FFTs are counted.

The provisional coherent check in `01983121` also changed a singleton's FFT choice when an unrelated row shared its workspace tile at a rounding boundary. The terminal check in `fac6446c` uses each segment's own participants. The regression exercises the original tolerance `0.00034962655758977813`, both row orders and two tile limits, comparing the bit patterns.

The window guard evaluates reconstruction at eight fractional offsets per FFT bin. Its measured errors on the Hann and Tukey fixtures provide no certified bound between those offsets or for an arbitrary signal spectrum. For an uncalibrated window or track that requires full-cadence evaluation, use `tol=0` or call `dense_stft` directly.

The checks remain heuristic for arbitrary tracks. On a 4,096-sample periodic Hann grid with unit cadence, two carriers at bins 301.25 and 551.25 with envelopes `1 + 0.0008 cos(2π · 128 t / 4096)` alias their intrinsic modulation into the carrier. With knots every four samples from −128 through 4224 and depth zero, two 128-point FFTs pass the outer-bin check at `1e-4`. The measured relative L2 against dense is `9.79608e-4`. The pre-cost planner also missed this signal. The full-rate window model measures window aliasing. A signal-side spectral bound or an independent sampling check would be needed for this case.

```sh
.claude/pyoverlay/py -m pytest -q tests/test_direct_stft_onset.py
.claude/pyoverlay/py -m pytest -q tests/test_direct_stft_refinement.py
.claude/pyoverlay/py -m pytest -q tests/test_direct_stft_run2.py
.claude/pyoverlay/py -m pytest -q tests/test_direct_stft_benchmark.py
.claude/pyoverlay/py -m pytest -q tests/test_mojito_run2_noise.py
.claude/pyoverlay/py scripts/mbh/direct_stft_cost_replay.py --all > /tmp/mbh-prototype-replay.jsonl
.claude/pyoverlay/py -m pytest -qs tests/test_direct_stft_cached.py
```

## Native operations and port boundary

At the measured revision `08f37f41`, the direct adapter reuses the installed native on-the-fly TDI response and spline fitting. Phenom generation uses the installed generator and JAX. The executor calls NumPy FFTs or cuFFT. On CUDA, its two package-local CuPy `ElementwiseKernel` functions accumulate members in a fixed order and assign one writer to each sorted destination. Device compilation and identity still require box verification.

The array library handles coefficient layout, knot summaries, range tables, live-span discovery, tree selection, cost decisions, spline evaluation, crossfades, FFT input construction, band-edge energy checks, refinement, folding and placement. The host schedules workspace tiles and FFT-length groups. The measurements above used the array family evaluator. The integration checkout's native and JAX heterodyned correction/projection code serves a different algorithm. This reference-free executor has no dependency on that checkout.

The bounded family-sampling port targets `tracks.evaluate` and ordered member accumulation. Profile that stage on the box before selecting it as the default. Use one component-local interval search per query and Horner evaluation for the carrier and three complex envelopes. Keep `max_pairs` per tile, repeat-knot endpoint conventions, the array implementation as the oracle, and the same logical evaluation counts. Gate an opt-in implementation on edge queries, padded knots, three depths, two tolerances and strict on-device row/reorder identity. Compare stage times and full adapter times. Kernel fusion can reduce the time per evaluation. The cached cost results above measure the subsequent planner changes independently of the sampler.

## CUDA acceptance

Run from the direct checkout with its installed Python. The integration checkout supplies the strict test runner. For separately located checkouts, set `INTEGRATION_ROOT` to its absolute path. The suite runs one pytest file per process and exits nonzero for a missing device, empty selection, skip or failure.

```sh
set -e
INTEGRATION_ROOT="${INTEGRATION_ROOT:-$(git -C ../../.. rev-parse --show-toplevel)}"
python "$INTEGRATION_ROOT/scripts/validation/waveform_gpu_checks.py" --suite direct
for batch in 1 4 8 16; do
    python scripts/mbh/direct_stft_benchmark.py --require-measured --backend cuda12x --batch "$batch" --systems mbh_1e6_5e5_tm20 --grids tukey0.1_1d_contig --max-depth 0 1 full --tol 1e-4 1e-5 --core-max-pairs 262144 --repeat 5 --out "/tmp/mbh-bench-b${batch}.jsonl"
done
python scripts/mbh/direct_stft_run2.py --backend cuda12x --rows 0 15 18 --repeat 3 --out /tmp/mbh-direct-cuda.jsonl
```

`--require-measured` finishes the case loop and exits nonzero if any case lacks a measurement or the loop produced zero cases. An OOM keeps its JSONL status of `out_of_memory`. Read `within_tol` separately for accuracy. Each invocation accepts one numeric batch size and requires a fresh output path.

The planner's combined-family flags in `full_cadence_pairs`, `_partition` and `_balance` only write the same Boolean value at a duplicate key. The floating-point accumulation and FFTs require actual device tests for row identity. In the box report, keep strict same-device repeat/singleton/reorder checks alongside CPU–CUDA numerical comparisons. Record skipped and out-of-memory cases explicitly. Use a device profiler for allocator-independent peak workspace. Compare cached transform-only, sparse response generation, full adapter and placed dense timings independently.

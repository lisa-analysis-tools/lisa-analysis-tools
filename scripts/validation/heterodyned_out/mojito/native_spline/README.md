# MBHB response-knot density on Mojito

This sweep compares the packaged marching-grid, reduced-knot and full-knot corrections on all 20 Mojito MBHBs. Each source used a verified pre-data start (S2). Fifteen of the same binaries also used a deliberately in-window onset (S4). Each of the 35 windows contributed one seeded mixed proposal at each nominal scale. All methods saw the same physical parameters for each trial. The zero-offset control returned the exact full reference for every method and window. [Per-trial results](catalogue_grid_sweep.tsv)

## Accuracy on the configured Run 2 grid

The budget is an absolute noise-weighted error of 0.1 against an independently evaluated full on-the-fly waveform. A pass counts a proposal that used the heterodyne and met that budget. The denominator counts all proposals that used the heterodyne. Each fallback was checked for bitwise equality with the independent waveform. The table gives the median fraction of native response evaluations per mode across nonzero heterodyned trials. The four reduced native grids retain the first and last hour at full density. Their policy names describe the interior.

| Response grid | Median knots retained | Passed / heterodyned, 1× | Fallbacks, 1× | Worst error, 1× | Passed / heterodyned, 10× | Fallbacks, 10× | Worst error, 10× |
|---|---:|---:|---:|---:|---:|---:|---:|
| Reference marching grid | 9.6% | 23/35 | 0 | 4.04 | 9/33 | 2 | 2.68 |
| 1 of 8 | 18.8% | 26/35 | 0 | 1.31 | 10/35 | 0 | 3.37 |
| 1 of 4 | 30.4% | 28/35 | 0 | 0.993 | 12/35 | 0 | 1.07 |
| 1 of 2 | 53.6% | 31/35 | 0 | 0.685 | 17/35 | 0 | 0.864 |
| 7 of 8 | 88.4% | 34/35 | 0 | 0.424 | 31/35 | 0 | 0.487 |
| All native knots | 100.0% | 35/35 | 0 | 3.3e-06 | 35/35 | 0 | 0.000159 |

In 31 of 35 windows, at least one reduced native grid met the budget at both scales. Ten windows passed both scales with one interior knot in eight. All four initial reduced grids missed at least once on S2 MBHBs 17 and 19 and S4 MBHBs 8 and 19. Identifying these cases used the independently measured fallback error. A production selector would need a cheaper check, for example comparing the interpolated complex XYZ envelope with fresh response evaluations at withheld knots. Its missed-error rate would need testing on further mixed directions. [Ten-step errors by retained knot fraction](catalogue_knot_errors.png)

The tables retain each normalized mismatch, absolute errors against both the fallback and the full-knot correction, the exact parameter offsets and the measured fallback step norms. The 1× and 10× labels describe archived step scales, with a fresh mixed direction at each scale. The full-knot method's largest normalized mismatch on the 70 proposals was 2.21e-15 or less. [Physical offsets and source windows](catalogue_offsets.tsv)

## How close to full density on MBHB 19?

On the same mixed proposals we dropped one interior knot every 16, 32 or 64 knots. The verified-start case still exceeded budget, so we extended its sweep through 511 of 512. Each entry gives the absolute errors at 1× and 10×. [Near-native trials](run2_near_native.tsv)

| Response grid | S2 verified start | S4 in-window onset |
|---|---:|---:|
| 7 of 8 | 0.424 / 0.487 | 0.0626 / 0.188 |
| 15 of 16 | 0.275 / 0.306 | 0.0719 / 0.137 |
| 31 of 32 | 0.186 / 0.211 | 0.0202 / 0.0707 |
| 63 of 64 | 0.132 / 0.134 | 0.00524 / 0.00629 |
| 127 of 128 | 0.0993 / 0.0852 | — |
| 255 of 256 | 0.0839 / 0.0372 | — |
| 511 of 512 | 0.00202 / 0.0156 | — |
| All native | 1.39e-10 / 6.32e-09 | 2.11e-06 / 0.000159 |

The first tested grids that passed both offsets kept 2,840 of 2,861 knots in S2 and 1,003 of 1,033 in S4. On S2 that saves 21 response evaluations per mode, and the 1× error of 0.0993 leaves little margin.

## End-to-end CPU check

For MBHB 19 with an in-window onset, one batch of four contains both merger-time and mixed offsets at both scales. Each time is the median of two evaluated calls after a warmup. Reference setup is excluded. On this run every method reproduced each singleton and reversed-batch row, including its labels and route. [Timings and per-row checks](run2_package_cpu.tsv)

| Method | Batch of four (s) | Speedup over fallback | Worst error |
|---|---:|---:|---:|
| Full waveform fallback | 1.085 | 1.00× | 0 |
| Reference marching grid | 0.448 | 2.42× | 3.9 |
| 1 of 4 | 0.479 | 2.26× | 0.234 |
| All native knots | 0.970 | 1.12× | 0.000864 |

On the same binary with a verified pre-data start, full native took 0.821 and 0.825 s for the two singleton proposals. The full waveform took 2.52 and 2.48 s. Comparing these CPU results with the batch above illustrates how strongly cost depends on the active signal duration and batch.

GPU throughput remains open. The paired timing runner synchronizes LAT and JAX and checks each batch against its singleton and reversed-batch evaluations. The guide gives the GPU command and the knot-selector API. [Timing runner](../../../mbh_knot_timing.py) · [Usage guide](../../../../../docs/reftemplate/guide.md)

## Reproducing the comparison

Run 2 specifies one-day segments, 5 s samples and bins 9–8639 of each 17,280-sample real FFT. The raw sample window is Tukey with alpha 10,000/86,400. The full XYZ covariance uses that window, the configured ICRS orbit arm length, instrument noise at the injection, zero foreground, the preprocessing filter responses and the signed downsampling alias. The comparisons use each source's validation window and data epoch. A production chain would cover the full observation and sample additional proposals and noise states.

Use the same sweep command for each existing S2 or S4 case. The JSONL records include the physical offsets, actual response build counts, fallback and candidate timings, labels and noise settings. Four Hermite subdivisions reuse the fitted response coefficients at no extra TDI evaluations.

```sh
python scripts/validation/mbh_knot_sweep.py --stage S2 --index 19 \
    --mojito "$MOJITO_DATA_PATH" --stft-preset run2 --implementation package \
    --directions "random 0" --scales 1 10 --strides 2 4 8 --drop-every 8 \
    --edge-seconds 3600 --marching-a --out mbhb19-knot-sweep.jsonl
```

## Historical validation grid

The historical probes below use the validation grid (Tukey alpha 0.01, FFT bins 1–8640). They convolve the XYZ covariance with that window and omit preprocessing filter and alias terms. Run 2 configures a different taper and frequency band. On the validation grid four Hermite subdivisions per native-knot interval met the weighted error budget on all 24 nonzero proposals. The local patch passed 18 of 22. Its four misses were all on verified-start MBHB 19, where even copying the exact fallback into the selected segment left too much error elsewhere.

### Matched proposals

The probes used eight PhenomTHM modes, 5 s samples and 47 one-day XYZ STFT segments. S2 used the checked automatic start, S4 a fixed 0.2 mHz start inside the data. The inner product uses the inverse of the full per-pixel Run 2 XYZ covariance after convolution with the template's Tukey window, with the foreground disabled. The budget is an **absolute weighted L2 error** $E=\|h-h_{\rm fb}\|\leq 0.1$. Normalized mismatch $M=1-\langle h,h_{\rm fb}\rangle/(\|h\|\|h_{\rm fb}\|)$ measures overlap. The relation $E^2=(\|h\|-\|h_{\rm fb}\|)^2+2\|h\|\|h_{\rm fb}\|M$ also depends on amplitude. The probes did not record per-proposal mismatches.

| Method | Pass at 1× | Pass at 10× | Median E, matched | Worst E, matched |
|---|---:|---:|---:|---:|
| Refined sparse | 2/11 | 0/11 | 0.214 | 1.340 |
| Local native patch | 9/11 | 9/11 | 0.000627 | 0.1845 |
| Fallback pixels on patched segments (oracle) | 9/11 | 9/11 | 0.000627 | 0.1845 |
| Full native, 1 Hermite subdivision | 11/11 | 10/11 | 8.67e-6 | 0.2197 |
| Full native, 4 Hermite subdivisions | 11/11 | 11/11 | 2.61e-8 | 0.0009154 |

The two additional S2 MBHB 19 declination trials had only Hermite results. Across all 24, one subdivision passed 23 (median E 4.69e-6) and four passed 24 (median E 1.46e-8). The worst errors were the same as in the matched set. These are selected directions from six cases.

| Case and physical offset (rounded) | Fallback step norm | Sparse E | Patch E | Hermite E, 1 / 4 |
|---|---:|---:|---:|---:|
| S2 MBHB 5, merger time +1.078 s | 9.996 | 0.808 | 0.000502 | 2.68e-5 / 8.13e-8 |
| S2 MBHB 13, random 2 at 1× | 2.474 | 0.242 | 0.0647 | 7.26e-8 / 9.51e-10 |
| S2 MBHB 17, declination +0.0003520215 rad | 0.995 | 1.143 | 0.0397 | 6.69e-8 / 7.16e-10 |
| S2 MBHB 19, primary mass +3.64 solar masses | 0.940 | 0.1075 | 0.1009 | 2.77e-9 / 1.64e-10 |
| S4 MBHB 18, declination +0.01212 rad | 9.864 | 0.230 | 7.39e-12 | 0.0181 / 7.42e-5 |
| S4 MBHB 19, merger time +0.7917 s | 9.903 | 1.340 | 4.79e-11 | 0.2197 / 0.0009154 |

The row table gives every nonzero physical parameter difference at binary64 round-trip precision and the actual step norm $\|h_{\rm fb}-h_0\|$. Both probes used identical references and proposals on every matched row. Step sizes came from the archived calibrations, including the verified-start S2 MBHB 19 and full-precision declination step for S2 MBHB 17. Seed 1 draws fresh mixed directions at each nominal scale. Mass differences are in solar masses, distance in Mpc, angles in radians and merger time in seconds. Spin components are dimensionless. Omitted coordinates have zero offset. `NA` denotes an unmeasured method. [Per-proposal errors, offsets and times](proposals.tsv)

### Reconstruction and controls

The local patch starts from the refined sparse template. It replaces whole segments intersecting the two rows' onset span through one hour after the latest onset sample, or their merger/ringdown span from one hour before the earlier detector merger through the later end anchor. All 22 proposals took the sparse path and selected just segment 34 (zero-based). The patch added the STFT of the local native proposal minus reference to the reference pixels there. Its largest distance from the fallback-pixel oracle was 5.01e-11. The oracle had zero error on both S4 controls and exceeded budget on all four matched S2 MBHB 19 proposals. [Local patch probe](../../../mbh_native_patch.py)

Full-knot Hermite uses both rows' own anchored complex-envelope and carrier fits. On their shared detector clock it interpolates the demodulated difference using endpoint values and analytic derivatives, remodulates with the cached reference carrier, sums modes and transforms each segment. Subdividing intervals reuses the fitted response. All 24 proposals moved a support anchor, yet every in-window active sample was shared with equal detector times. The exact branch for one-sided samples or unequal clocks still needs a trial that exercises it. [Hermite probe](../../../mbh_native_hermite.py)

| Reference | Knots incl. anchors | Carrier cache (MB) | Reference norm | Reconstruction E |
|---|---:|---:|---:|---:|
| S2 MBHB 5 | 13,755 | 75.74 | 220.29 | 3.63e-11 |
| S2 MBHB 13 | 5,655 | 76.09 | 579.65 | 8.41e-12 |
| S2 MBHB 17 | 4,491 | 76.42 | 1366.22 | 1.08e-11 |
| S2 MBHB 19 | 2,863 | 77.27 | 3344.26 | 2.79e-11 |
| S4 MBHB 18 | 834 | 1.40 | 773.59 | 4.21e-12 |
| S4 MBHB 19 | 1,035 | 1.66 | 3352.58 | 2.06e-11 |

Reconstruction compares the native reference synthesized from spline coefficients and placed on the data grid with the independent waveform fallback. A second control rebuilt each reference as a proposal. All 12 zero-offset checks (six references at both subdivisions) produced exactly zero correction pixels and zero weighted error. The aggregates exclude those controls.

### CPU wall times

| Matched rows | Sparse (s) | Patch total (s) | Fallback in patch run (s) | Hermite build (s) | 4-subdivision evaluation + STFT (s) | Hermite build + evaluation (s) | Fallback in Hermite run (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| S2 (14) | 0.320 | 1.415 | 3.460 | 1.076 | 0.513 | 1.563 | 3.344 |
| S4 (8) | 0.119 | 0.380 | 0.272 | 0.210 | 0.035 | 0.246 | 0.264 |

Each cell is a median across proposals, with totals formed per row first. The patch pays for the sparse call, a separate full native proposal build and the splice, including the first local reference evaluation per segment. Hermite charges one native build for either subdivision count. Its timer ends after the correction STFT, before adding the reference pixels. Reference setup and validation are excluded. Single CPU wall times mix cold and warm work, use separate fallback timings and have no repeat-based uncertainty. The response-grid measurements below use the same noise model. Synchronized GPU throughput remains unmeasured. [Port targets and acceptance checks](../../../../../docs/reftemplate/porting.md)

### Intermediate response grids

Every retained knot costs one delayed XYZ response evaluation per mode. The two artificial zero anchors and four Hermite subdivisions add no response evaluations. For the stride policies both ends keep their first two native samples. A one-hour edge window additionally keeps every knot within 3,600 s of either end of the waveform. Both the proposed and reference tracks use the same policy for their difference, which is added to the independently computed full reference.

| Source and proposal, 10× | Full native knots | Intermediate knots | Weighted error against fallback |
|---|---:|---:|---:|
| S4 MBHB 19, merger time | 1,033 | 519, every second knot | 0.3044 |
| S4 MBHB 19, merger time | 1,033 | 320, every fourth with one-hour edges | 0.06572 |
| S4 MBHB 19, merger time | 1,033 | all | 0.0009154 |
| S2 MBHB 17, mixed 0 | 4,489 | 682, every eighth with one-hour edges | 0.05771 |
| S2 MBHB 19, mixed 0 | 2,861 | 1,462, every second with one-hour edges | 0.1276 |
| S2 MBHB 19, mixed 0 | 2,861 | 2,511, seven out of eight with one-hour edges | 0.07628 |

On S2 MBHB 19, retaining every native envelope sample but only half the carrier knots brought the ten-step error down to 1.05e-6. Retaining every carrier sample with the half-density envelope left the error at 0.1276. Both comparisons use the same fine Hermite intervals. This locates the dominant error on this proposal in the complex XYZ envelope. Full fields in this diagnostic require a full response build. [Density measurements](density_pilots.tsv) · [Carrier and envelope controls](carrier_ablation.tsv) · [Paired sweep runner](../../../mbh_knot_sweep.py)

### End-to-end package checks

The package used its compiled binary64 CPU projector. On S4 MBHB 19, a batch of four included merger-time and mixed proposals at both scales. The full fallback took 1.126 s, the marching-grid method 0.456 s, guarded stride four 0.487 s, and full knots 1.045 s. Their largest weighted errors were 0, 1.340, 0.08548, and 0.0009154 respectively. Every row matched its singleton and its reversed-batch counterpart byte for byte, including frequency and time labels.

On S2 MBHB 19 the seven-of-eight grid passed both mixed proposals with errors of 0.0640 and 0.0763. Its singleton calls took 0.97 and 0.78 s. The full-knot calls took 0.84 and 0.81 s with errors of 1.4e-10 and 1.9e-8. Each time is the median of two CPU calls after one warmup, with reference setup measured separately. The table includes normalized mismatch as well as absolute error. Inference throughput on CUDA remains to be measured with the same offsets and routing. [Package measurements](package_cpu.tsv) · [Timing runner](../../../mbh_knot_timing.py)

For comparison with the earlier experiments, the historical grid was also run on one
seeded mixed proposal at each scale for all 20 sources and 15 fixed-onset controls.
The ungated full-knot numerical oracle passed 35/35 at each scale. Guarded stride
four passed 34/35 and 32/35. The marching-grid method passed 30/35 accepted rows
at 1× and 23/33 accepted rows at 10×, with two additional fallbacks. Each of the
35 controls at the exact reference had zero error. [Historical sweep](historical_grid_sweep.tsv)

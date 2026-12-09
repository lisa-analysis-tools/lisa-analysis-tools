# MBHB native-spline corrections on Mojito

The historical probes below use the validation grid (Tukey alpha 0.01, FFT bins 1–8640). They convolve the XYZ covariance with that window and omit preprocessing filter and alias terms. Run 2 configures a different taper and frequency band. On the validation grid four Hermite subdivisions per native-knot interval met the weighted error budget on all 24 nonzero proposals. The local patch passed 18 of 22. Its four misses were all on verified-start MBHB 19, where even copying the exact fallback into the selected segment left too much error elsewhere.

## Matched proposals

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

## Reconstruction and controls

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

## CPU wall times

| Matched rows | Sparse (s) | Patch total (s) | Fallback in patch run (s) | Hermite build (s) | 4-subdivision evaluation + STFT (s) | Hermite build + evaluation (s) | Fallback in Hermite run (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| S2 (14) | 0.320 | 1.415 | 3.460 | 1.076 | 0.513 | 1.563 | 3.344 |
| S4 (8) | 0.119 | 0.380 | 0.272 | 0.210 | 0.035 | 0.246 | 0.264 |

Each cell is a median across proposals, with totals formed per row first. The patch pays for the sparse call, a separate full native proposal build and the splice, including the first local reference evaluation per segment. Hermite charges one native build for either subdivision count. Its timer ends after the correction STFT, before adding the reference pixels. Reference setup and validation are excluded. Single CPU wall times mix cold and warm work, use separate fallback timings and have no repeat-based uncertainty. The response-grid measurements below use the same noise model. Synchronized GPU throughput remains unmeasured. [Port targets and acceptance checks](../../../../../docs/reftemplate/porting.md)

## Intermediate response grids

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

## End-to-end package checks

The package used its compiled binary64 CPU projector. On S4 MBHB 19, a batch of four included merger-time and mixed proposals at both scales. The full fallback took 1.126 s, the marching-grid method 0.456 s, guarded stride four 0.487 s, and full knots 1.045 s. Their largest weighted errors were 0, 1.340, 0.08548, and 0.0009154 respectively. Every row matched its singleton and its reversed-batch counterpart byte for byte, including frequency and time labels.

On S2 MBHB 19 the seven-of-eight grid passed both mixed proposals with errors of 0.0640 and 0.0763. Its singleton calls took 0.97 and 0.78 s. The full-knot calls took 0.84 and 0.81 s with errors of 1.4e-10 and 1.9e-8. Each time is the median of two CPU calls after one warmup, with reference setup measured separately. The table includes normalized mismatch as well as absolute error. Inference throughput on CUDA remains to be measured with the same offsets and routing. [Package measurements](package_cpu.tsv) · [Timing runner](../../../mbh_knot_timing.py)

For comparison with the earlier experiments, the historical grid was also run on one
seeded mixed proposal at each scale for all 20 sources and 15 fixed-onset controls.
The ungated full-knot numerical oracle passed 35/35 at each scale. Guarded stride
four passed 34/35 and 32/35. The marching-grid method passed 30/35 accepted rows
at 1× and 23/33 accepted rows at 10×, with two additional fallbacks. Each of the
35 controls at the exact reference had zero error. [Historical sweep](historical_grid_sweep.tsv)

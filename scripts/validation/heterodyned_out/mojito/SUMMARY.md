# Heterodyned templates on the mojito sources: summary

The [packaged MBHB knot-density comparison](native_spline/README.md) uses the configured
Run 2 band, taper, filter responses and signed noise aliases. The December 9 tables below
use the historical validation grid.

Written 2026-12-09 18:49 from 52 tables (an unfinished table shows what it has). Worst / median `err` = sqrt(<delta|delta>).

The December 9 MBHB rerun covers all 20 catalogue cases (S2) and 15 onset controls (S4). It uses the
refined grid (`refine=0.1, lo=0.005`) and the full Run 2 XYZ covariance convolved with the harness's
STFT window. The configuration supplies no foreground injection. The earlier MBHB tables and S5
cadence controls are preserved in `a2_uncapped/`. The EMRI tables use the earlier analytic weights.

## MBHB review

The [verified-start rerun of MBHB 19](verified_start/S2_mbh19.txt) measures the generated onset
at both template cadences. An automatic 7.627-day input lead places the onset 2.760 days before
the data. The windowed XYZ mismatch against the injection at 2.5 s falls to `5.45e-7`. All 28
proposals took the heterodyne path. At the newly calibrated 1× and 10× offsets, the worst errors
are 0.23 and 0.41. Both exceed the production budget of 0.1. The table below describes the earlier
catalogue run.

| Metric | Catalogue (S2) | Onset controls (S4) |
|---|---:|---:|
| References bit-equal to fallback | 20/20 | 15/15 |
| Proposals using heterodyne | 553/560 | 420/420 |
| Per-source worst error at 1×, median / largest | 0.0205 / 18 | 0.041 / 0.27 |
| Per-source worst error at 10×, median / largest | 0.26 / 18 | 0.36 / 1.5 |
| CPU speedup vs fallback, median (range) | 13.1× (9.8–22.7×) | 5.0× (2.1–15.7×) |

The 1× and 10× labels are nominal scales. Single-parameter steps are calibrated locally, while the
combined random directions and responses near a moving onset can have different actual norms. The
archived diagonal PSD and the new covariance give different step sizes and weights.

- **Reference model.** Fallback-to-Mojito mismatch at the data cadence was at most `1.32e-5` for 19
  of 20 catalogue sources. MBHB 19 reached `0.0129`. Its onset fell 1.58 days into the data despite
  the chirp-time estimate placing it before the window. Several near proposals had an error of
  about 18, concentrated in the first day of signal, and passed the drift rule.
- **Onset and merger.** In 10 of 15 onset controls, masking to the first day retained at least half
  the worst 1× error power. The masked powers need not add because windowing and inverse covariance
  couple time intervals. In the catalogue, MBHB 5's 10× merger-time error was 0.81 in the last hour
  before merger. MBHB 17's one-step declination error was 1.1 and concentrated after merger. The
  phase-drift rule accepted both. MBHB 13 also had a 1× mixed-direction error earlier in the waveform.
- **Batch parity.** The sampled paths agreed between single and batched calls. The largest template
  difference was `1.8e-8` relative to peak, or `0.0039` in noise-weighted norm. Strict bit equality
  for general MBHB proposals remains open.

For MBHB 19, increasing the validation waveform's requested lead from 3 to 10 days moved the
measured onset from 1.58 days into the data to 4.99 days before it. This reduced the fallback-to-data
mismatch from `0.0129` to `5.45e-7` and the error for the same mass offset from `18.34` to `0.106`.
That check used a fixed physical offset, so its fallback norm changed from `1.05` to `0.94`.

Matched checks varied the grid while holding the covariance, physical offset and `lo=0.005` fixed.

| Source and direction | Marching error at 1× / 10× | Refined error at 1× / 10× |
|---|---:|---:|
| MBHB 5, merger time | 6.11 / 86.7 | 0.0685 / 0.808 |
| MBHB 17, declination | 0.0443 / 0.0631 | 1.143 / 0.723 |

At least 99.9% of the refined error power in these two probes fell below 3 mHz. Double precision
changed the errors by less than `2e-4` in absolute terms. Both sources passed the phase-drift rule.
The node refinement is valuable for MBHB 5 and harmful for MBHB 17 under the same validation metric.


## 1. Templates against mojito (fallback at the catalogue parameters, data's 2.5 s)

| source | threshold | spacing | mm flat | mm noise | |h| noise | |d| noise |
|---|---|---|---|---|---|---|
| emri0 | 0.001 | 2.5 s | 5.91e-03 | 6.82e-04 | 20.963 | 21.272 |
| emri0 | 1e-05 | 2.5 s | 5.50e-04 | 2.81e-05 | 21.261 | 21.272 |
| emri1 | 0.001 | 2.5 s | 1.01e-01 | 4.90e-03 | 18.9 | 18.636 |
| emri1 | 1e-05 | 2.5 s | 3.27e-03 | 6.33e-05 | 18.634 | 18.636 |
| emri2 | 0.001 | 2.5 s | 1.12e-01 | 1.77e-02 | 7.1465 | 7.2109 |
| emri2 | 1e-05 | 2.5 s | 8.55e-03 | 3.75e-04 | 7.2011 | 7.2109 |
| emri3 | 0.001 | 2.5 s | 5.59e-02 | 1.03e-02 | 12.566 | 12.886 |
| emri3 | 1e-05 | 2.5 s | 4.48e-03 | 2.92e-04 | 12.861 | 12.886 |
| emri4 | 0.001 | 2.5 s | 5.61e-02 | 1.70e-03 | 18.207 | 18.436 |
| emri4 | 1e-05 | 2.5 s | 1.14e-03 | 1.86e-05 | 18.43 | 18.436 |
| emri5 | 0.001 | 2.5 s | 9.13e-02 | 6.05e-03 | 6.6786 | 6.7888 |
| emri5 | 1e-05 | 2.5 s | 1.06e-03 | 5.60e-05 | 6.7863 | 6.7888 |
| emri6 | 0.001 | 2.5 s | 7.67e-02 | 3.67e-03 | 13.926 | 14.306 |
| emri6 | 1e-05 | 2.5 s | 2.05e-03 | 4.30e-05 | 14.294 | 14.306 |
| emri7 | 0.001 | 2.5 s | 3.28e-02 | 1.31e-03 | 18.119 | 18.561 |
| emri7 | 1e-05 | 2.5 s | 5.39e-04 | 1.90e-05 | 18.57 | 18.561 |
| mbh0 | - | 2.5 s | 1.25e-05 | 1.69e-06 | 367.81 | 367.81 |
| mbh1 | - | 2.5 s | 6.79e-05 | 1.32e-05 | 328.76 | 328.76 |
| mbh10 | - | 2.5 s | 6.03e-07 | 1.59e-07 | 1005.3 | 1005.3 |
| mbh11 | - | 2.5 s | 2.43e-07 | 8.21e-08 | 441.58 | 441.58 |
| mbh12 | - | 2.5 s | 2.90e-07 | 1.98e-06 | 233.01 | 233.01 |
| mbh13 | - | 2.5 s | 1.35e-06 | 9.05e-07 | 579.64 | 579.64 |
| mbh14 | - | 2.5 s | 2.40e-07 | 1.17e-06 | 1604.3 | 1604.3 |
| mbh15 | - | 2.5 s | 4.40e-08 | 3.97e-08 | 788.82 | 788.81 |
| mbh16 | - | 2.5 s | 1.57e-07 | 3.95e-07 | 536.46 | 536.45 |
| mbh17 | - | 2.5 s | 9.43e-07 | 6.50e-07 | 1366.2 | 1366.2 |
| mbh18 | - | 2.5 s | 1.72e-06 | 6.46e-07 | 773.26 | 773.24 |
| mbh19 | - | 2.5 s | 3.92e-03 | 1.29e-02 | 3388 | 3344.1 |
| mbh2 | - | 2.5 s | 7.79e-05 | 1.27e-05 | 571.38 | 571.38 |
| mbh3 | - | 2.5 s | 7.75e-06 | 1.14e-06 | 275.77 | 275.77 |
| mbh4 | - | 2.5 s | 3.94e-05 | 8.09e-06 | 411.79 | 411.79 |
| mbh5 | - | 2.5 s | 1.52e-05 | 2.81e-06 | 220.29 | 220.29 |
| mbh6 | - | 2.5 s | 3.45e-05 | 1.05e-05 | 141.46 | 141.46 |
| mbh7 | - | 2.5 s | 6.41e-07 | 4.90e-07 | 1141 | 1141 |
| mbh8 | - | 2.5 s | 8.92e-06 | 2.57e-06 | 650.54 | 650.54 |
| mbh9 | - | 2.5 s | 1.07e-06 | 3.01e-06 | 773.11 | 773.11 |


## 2. Heterodyned against fallback (S1, S2)

| run | ref bit-equal | err 1 step | err 10 steps | paths | max drift | nodes | het call [s] | fallback call [s] | set-up [s] | held [MB] |
|---|---|---|---|---|---|---|---|---|---|---|
| S1_emri0 | True | 3.7e-04 / 3.2e-04 | 7.8e-03 / 2.9e-03 | heterodyned 30 | 1.59e-02 | 283 | 0.044 | 1.381 | 2.24 | 13.5 |
| S1_emri1 | True | 4.3e-04 / 3.7e-04 | 5.1e-03 / 3.4e-03 | heterodyned 30 | 2.06e-02 | 283 | 0.141 | 1.205 | 5.88 | 99.2 |
| S1_emri2 | True | 8.5e-04 / 5.3e-04 | 1.3e-02 / 4.5e-03 | heterodyned 30 | 3.87e-02 | 283 | 0.259 | 2.183 | 6.79 | 91.2 |
| S1_emri3 | True | 1.6e-03 / 1.1e-03 | 1.3e-02 / 1.1e-02 | heterodyned 29; fallback: drift 1 | 6.55e+00 | 283 | 0.181 | 2.381 | 11.51 | 59.0 |
| S1_emri4 | True | 3.6e-04 / 2.9e-04 | 5.4e-03 / 2.7e-03 | heterodyned 30 | 1.71e-02 | 283 | 0.313 | 3.486 | 17.52 | 88.5 |
| S1_emri5 | True | 3.9e-04 / 2.8e-04 | 3.5e-03 / 2.5e-03 | heterodyned 20; fallback: drift 10 | 6.41e+00 | 283 | 0.874 | 4.448 | 46.01 | 297.5 |
| S1_emri6 | True | 3.0e-04 / 2.5e-04 | 2.7e-03 / 2.3e-03 | heterodyned 30 | 2.86e-02 | 283 | 1.302 | 3.108 | 30.50 | 257.3 |
| S1_emri7 | True | 3.5e-04 / 2.9e-04 | 3.4e-03 / 2.6e-03 | heterodyned 30 | 2.25e-02 | 283 | 0.281 | 1.533 | 44.93 | 265.3 |
| S2_mbh0 | True | 6.0e-03 / 6.5e-04 | 8.6e-02 / 9.5e-04 | heterodyned 28 | 1.13e-01 | 404 | 0.293 | 6.661 | 18.85 | 186.6 |
| S2_mbh1 | True | 1.5e-02 / 1.9e-03 | 1.5e-01 / 2.3e-03 | heterodyned 28 | 1.87e-01 | 413 | 0.295 | 5.725 | 18.58 | 191.7 |
| S2_mbh10 | True | 5.3e-02 / 6.0e-03 | 1.1e-01 / 7.3e-03 | heterodyned 28 | 5.19e-02 | 431 | 0.332 | 4.709 | 19.82 | 196.9 |
| S2_mbh11 | True | 1.0e-02 / 4.8e-03 | 4.3e-02 / 4.9e-03 | heterodyned 28 | 1.26e-01 | 456 | 0.301 | 3.431 | 13.08 | 197.6 |
| S2_mbh12 | True | 5.6e-02 / 1.6e-03 | 7.0e-01 / 3.6e-04 | heterodyned 25; fallback: drift 3 | 7.79e-01 | 434 | 0.299 | 3.613 | 12.98 | 197.0 |
| S2_mbh13 | True | 2.6e-01 / 1.1e-02 | 8.6e-01 / 3.0e-03 | heterodyned 25; fallback: drift 3 | 8.80e-01 | 417 | 0.333 | 4.097 | 13.72 | 201.3 |
| S2_mbh14 | True | 2.1e-02 / 1.1e-02 | 1.8e-01 / 1.2e-02 | heterodyned 28 | 2.43e-01 | 425 | 0.258 | 3.380 | 11.28 | 177.7 |
| S2_mbh15 | True | 1.1e-02 / 4.8e-03 | 5.2e-02 / 5.2e-03 | heterodyned 28 | 3.10e-02 | 416 | 0.266 | 2.907 | 12.12 | 196.5 |
| S2_mbh16 | True | 1.4e-02 / 3.9e-03 | 3.8e-01 / 8.1e-03 | heterodyned 28 | 1.02e-01 | 417 | 0.261 | 2.687 | 10.90 | 187.0 |
| S2_mbh17 | True | 1.1e+00 / 2.6e-02 | 7.3e-01 / 3.0e-02 | heterodyned 28 | 4.35e-01 | 402 | 0.273 | 3.260 | 12.14 | 205.7 |
| S2_mbh18 | True | 2.3e-01 / 1.2e-02 | 3.5e-01 / 2.1e-02 | heterodyned 28 | 5.02e-02 | 412 | 0.256 | 2.502 | 10.58 | 186.9 |
| S2_mbh19 | True | 1.8e+01 / 7.2e-01 | 1.8e+01 / 9.2e+00 | heterodyned 28 | 6.32e-03 | 395 | 0.257 | 2.533 | 10.53 | 167.3 |
| S2_mbh2 | True | 2.0e-02 / 1.4e-03 | 2.2e-01 / 2.8e-03 | heterodyned 28 | 8.35e-02 | 437 | 0.300 | 6.228 | 18.65 | 192.3 |
| S2_mbh3 | True | 1.5e-02 / 1.3e-03 | 2.5e-01 / 1.8e-03 | heterodyned 27; fallback: drift 1 | 1.03e+00 | 418 | 0.297 | 6.071 | 18.43 | 182.3 |
| S2_mbh4 | True | 8.3e-03 / 2.0e-03 | 2.7e-01 / 2.3e-03 | heterodyned 28 | 4.56e-02 | 452 | 0.312 | 5.317 | 16.45 | 192.8 |
| S2_mbh5 | True | 6.8e-02 / 8.2e-04 | 8.1e-01 / 7.3e-03 | heterodyned 28 | 1.89e-01 | 448 | 0.331 | 5.665 | 21.71 | 192.6 |
| S2_mbh6 | True | 2.1e-02 / 1.1e-03 | 5.2e-01 / 2.0e-03 | heterodyned 28 | 1.88e-01 | 458 | 0.348 | 5.260 | 18.93 | 197.7 |
| S2_mbh7 | True | 2.0e-02 / 3.8e-03 | 5.6e-02 / 4.8e-03 | heterodyned 28 | 5.81e-02 | 449 | 0.357 | 4.165 | 13.90 | 197.4 |
| S2_mbh8 | True | 7.7e-02 / 2.3e-03 | 7.8e-01 / 4.4e-03 | heterodyned 28 | 6.93e-02 | 433 | 0.408 | 5.366 | 19.50 | 192.2 |
| S2_mbh9 | True | 1.4e-02 / 4.6e-03 | 1.2e-01 / 5.0e-03 | heterodyned 28 | 8.82e-02 | 440 | 0.374 | 5.612 | 16.47 | 192.4 |


## 3. Open item 1: tail at the end of the data (S1 default tail against S3 tail 0)

| source | segments S1 | segments S3 | het S1 [s] | het S3 [s] | err 1 S1 | err 1 S3 | err 10 S1 | err 10 S3 | where S1 (10) | where S3 (10) |
|---|---|---|---|---|---|---|---|---|---|---|
| emri0 | 141 from tables, 3 exact, 0 zero | 144 from tables, 0 exact, 0 zero | 0.044 | 0.019 | 3.7e-04 / 3.2e-04 | 3.7e-04 / 3.3e-04 | 7.8e-03 / 2.9e-03 | 7.8e-03 / 3.0e-03 | phiK: last 1/2/4 tabled 0.00/0.01/0.01, | phiK: last 1/2/4 tabled 0.00/0.00/0.01, |
| emri1 | 141 from tables, 3 exact, 0 zero | 144 from tables, 0 exact, 0 zero | 0.141 | 0.097 | 4.3e-04 / 3.7e-04 | 4.5e-04 / 3.7e-04 | 5.1e-03 / 3.4e-03 | 5.1e-03 / 3.5e-03 | dec: last 1/2/4 tabled 0.00/0.00/0.01, | dec: last 1/2/4 tabled 0.00/0.01/0.01, |
| emri2 | 141 from tables, 3 exact, 0 zero | 144 from tables, 0 exact, 0 zero | 0.259 | 0.090 | 8.5e-04 / 5.3e-04 | 8.7e-04 / 5.4e-04 | 1.3e-02 / 4.5e-03 | 1.3e-02 / 4.7e-03 | random 2: last 1/2/4 tabled 0.01/0.02/0.03, | random 2: last 1/2/4 tabled 0.00/0.01/0.04, |
| emri3 | 141 from tables, 3 exact, 0 zero | 144 from tables, 0 exact, 0 zero | 0.181 | 0.059 | 1.6e-03 / 1.1e-03 | 1.7e-03 / 1.2e-03 | 1.3e-02 / 1.1e-02 | 1.3e-02 / 1.1e-02 | phiK: last 1/2/4 tabled 0.01/0.02/0.04, | phiK: last 1/2/4 tabled 0.01/0.03/0.06, |
| emri4 | 141 from tables, 3 exact, 0 zero | 144 from tables, 0 exact, 0 zero | 0.313 | 0.090 | 3.6e-04 / 2.9e-04 | 5.0e-04 / 3.0e-04 | 5.4e-03 / 2.7e-03 | 5.5e-03 / 2.8e-03 | phiK: last 1/2/4 tabled 0.01/0.05/0.09, | phiK: last 1/2/4 tabled 0.01/0.02/0.04, |
| emri5 | 141 from tables, 3 exact, 0 zero | 144 from tables, 0 exact, 0 zero | 0.874 | 0.278 | 3.9e-04 / 2.8e-04 | 4.1e-04 / 2.8e-04 | 3.5e-03 / 2.5e-03 | 3.5e-03 / 2.5e-03 | qK: last 1/2/4 tabled 0.00/0.00/0.02, | qK: last 1/2/4 tabled 0.01/0.02/0.03, |
| emri6 | 141 from tables, 3 exact, 0 zero | 144 from tables, 0 exact, 0 zero | 1.302 | 0.252 | 3.0e-04 / 2.5e-04 | 4.6e-04 / 2.7e-04 | 2.7e-03 / 2.3e-03 | 2.9e-03 / 2.3e-03 | Phi_phi0: last 1/2/4 tabled 0.00/0.00/0.01, | Phi_phi0: last 1/2/4 tabled 0.01/0.05/0.09, |
| emri7 | 141 from tables, 3 exact, 0 zero | 144 from tables, 0 exact, 0 zero | 0.281 | 0.254 | 3.5e-04 / 2.9e-04 | 3.9e-04 / 2.9e-04 | 3.4e-03 / 2.6e-03 | 3.9e-03 / 2.7e-03 | m2: last 1/2/4 tabled 0.00/0.00/0.18, | m2: last 1/2/4 tabled 0.00/0.23/0.23, |


## 4. Open item 2: MBHB onset inside the data (S2 against S4)

| source | err 1 S2 | err 1 S4 | err 10 S2 | err 10 S4 | where S2 (1) | where S4 (1) | S4 start-moving err (sqrt dh2), 1 step | S4 onset [d before merger] |
|---|---|---|---|---|---|---|---|---|
| mbh10 | 5.3e-02 / 6.0e-03 | 8.4e-02 / 2.8e-02 | 1.1e-01 / 7.3e-03 | 7.4e-01 / 2.4e-02 | dec: first day 0.00 | t_merge: first day 0.11 | m1 2.8e-02 (1), m2 2.8e-02 (1), ra 6.6e-02 (0.999), dec 6.7e-02 (1), t_merge 8.4e-02 (1) | 6.073 |
| mbh11 | 1.0e-02 / 4.8e-03 | 1.5e-02 / 5.7e-03 | 4.3e-02 / 4.9e-03 | 2.4e-02 / 1.2e-02 | random 0: first day 0.01 | random 0: first day 0.85 | m1 1.4e-02 (1), m2 1.4e-02 (1), ra 6.4e-03 (1), dec 6.4e-03 (1), t_merge 1.5e-02 (1) | 3.553 |
| mbh12 | 5.6e-02 / 1.6e-03 | 1.0e-02 / 6.3e-03 | 7.0e-01 / 3.6e-04 | 6.9e-02 / 9.1e-03 | ra: first day 0.00 | dec: first day 0.77 | m1 7.6e-03 (1), m2 7.6e-03 (1), ra 5.4e-03 (1), dec 1.0e-02 (0.999), t_merge 9.8e-03 (1) | 3.091 |
| mbh13 | 2.6e-01 / 1.1e-02 | 4.1e-02 / 1.3e-02 | 8.6e-01 / 3.0e-03 | 3.6e-01 / 1.3e-02 | random 2: first day 0.00 | ra: first day 0.08 | m1 1.3e-02 (0.999), m2 1.2e-02 (0.999), ra 4.1e-02 (0.999), dec 3.1e-02 (1), t_merge 3.1e-02 (1) | 2.561 |
| mbh14 | 2.1e-02 / 1.1e-02 | 2.5e-02 / 5.4e-03 | 1.8e-01 / 1.2e-02 | 2.2e-01 / 2.4e-02 | random 2: first day 0.00 | random 1: first day 1.00 | m1 5.5e-03 (1), m2 5.3e-03 (1), ra 1.5e-02 (0.997), dec 1.6e-02 (1), t_merge 1.0e-02 (1) | 0.505 |
| mbh15 | 1.1e-02 / 4.8e-03 | 2.4e-02 / 1.7e-02 | 5.2e-02 / 5.2e-03 | 9.5e-02 / 3.2e-02 | dec: first day 0.00 | random 0: first day 1.00 | m1 2.0e-02 (1), m2 2.0e-02 (1), ra 2.3e-02 (1), dec 1.4e-02 (1), t_merge 2.1e-02 (1) | 0.687 |
| mbh16 | 1.4e-02 / 3.9e-03 | 6.4e-02 / 5.0e-03 | 3.8e-01 / 8.1e-03 | 5.7e-01 / 5.0e-02 | ra: first day 0.00 | t_merge: first day 1.00 | m1 1.9e-03 (1), m2 2.4e-03 (1), ra 2.5e-02 (1), dec 5.4e-02 (1), t_merge 6.4e-02 (1) | 0.421 |
| mbh17 | 1.1e+00 / 2.6e-02 | 2.6e-01 / 1.8e-02 | 7.3e-01 / 3.0e-02 | 4.6e-01 / 2.3e-02 | dec: first day 0.00 | random 2: first day 0.99 | m1 1.9e-02 (0.998), m2 1.8e-02 (0.998), ra 4.4e-02 (0.998), dec 1.6e-01 (0.999), t_merge 2.2e-02 (0.999) | 1.055 |
| mbh18 | 2.3e-01 / 1.2e-02 | 2.7e-01 / 1.0e-02 | 3.5e-01 / 2.1e-02 | 3.7e-01 / 1.0e-01 | random 0: first day 0.00 | dec: first day 1.00 | m1 4.6e-03 (1), m2 7.3e-03 (0.999), ra 9.4e-02 (1), dec 2.7e-01 (0.999), t_merge 3.5e-02 (1) | 0.141 |
| mbh19 | 1.8e+01 / 7.2e-01 | 1.5e-01 / 3.0e-02 | 1.8e+01 / 9.2e+00 | 1.5e+00 / 7.0e-02 | dec: first day 1.00 | t_merge: first day 1.00 | m1 3.3e-02 (1), m2 3.0e-02 (1), ra 1.1e-01 (3.16), dec 1.3e-01 (4.46), t_merge 1.5e-01 (0.991) | 0.045 |
| mbh4 | 8.3e-03 / 2.0e-03 | 1.3e-02 / 5.4e-03 | 2.7e-01 / 2.3e-03 | 2.9e-01 / 1.0e-02 | t_merge: first day 0.00 | t_merge: first day 0.38 | m1 6.9e-03 (1), m2 6.9e-03 (1), ra 9.1e-03 (1), dec 3.9e-03 (0.998), t_merge 1.3e-02 (1) | 29.101 |
| mbh6 | 2.1e-02 / 1.1e-03 | 6.8e-02 / 1.4e-03 | 5.2e-01 / 2.0e-03 | 7.0e-01 / 5.4e-03 | random 2: first day 0.00 | t_merge: first day 0.00 | m1 1.4e-03 (1), m2 1.4e-03 (1), ra 5.8e-02 (1), dec 6.7e-02 (1), t_merge 6.8e-02 (1) | 15.081 |
| mbh7 | 2.0e-02 / 3.8e-03 | 2.0e-02 / 1.4e-02 | 5.6e-02 / 4.8e-03 | 3.8e-02 / 1.5e-02 | dec: first day 0.00 | random 1: first day 0.56 | m1 1.4e-02 (1), m2 1.4e-02 (1), ra 1.8e-02 (1), dec 1.4e-02 (0.999), t_merge 1.6e-02 (1) | 6.114 |
| mbh8 | 7.7e-02 / 2.3e-03 | 7.5e-02 / 5.7e-03 | 7.8e-01 / 4.4e-03 | 8.2e-01 / 9.0e-03 | dec: first day 0.00 | dec: first day 0.00 | m1 5.8e-03 (1), m2 5.7e-03 (1), ra 6.3e-02 (0.997), dec 7.5e-02 (1), t_merge 7.1e-02 (1) | 7.732 |
| mbh9 | 1.4e-02 / 4.6e-03 | 1.9e-02 / 1.3e-02 | 1.2e-01 / 5.0e-03 | 1.0e-01 / 1.5e-02 | dec: first day 0.00 | ra: first day 0.63 | m1 1.5e-02 (1), m2 1.4e-02 (1), ra 1.9e-02 (1), dec 1.6e-02 (0.999), t_merge 1.7e-02 (1) | 4.394 |


## 5. Open item 3: zero modes (terms in ratio form of all terms; rows sent back by 'limit')

| run | ratio-form terms | rows with reason limit |
|---|---|---|
| S2_mbh0 | 24 of 24 | none |
| S2_mbh1 | 24 of 24 | none |
| S2_mbh10 | 24 of 24 | none |
| S2_mbh11 | 24 of 24 | none |
| S2_mbh12 | 24 of 24 | none |
| S2_mbh13 | 24 of 24 | none |
| S2_mbh14 | 24 of 24 | none |
| S2_mbh15 | 24 of 24 | none |
| S2_mbh16 | 24 of 24 | none |
| S2_mbh17 | 24 of 24 | none |
| S2_mbh18 | 24 of 24 | none |
| S2_mbh19 | 24 of 24 | none |
| S2_mbh2 | 24 of 24 | none |
| S2_mbh3 | 24 of 24 | none |
| S2_mbh4 | 24 of 24 | none |
| S2_mbh5 | 24 of 24 | none |
| S2_mbh6 | 24 of 24 | none |
| S2_mbh7 | 24 of 24 | none |
| S2_mbh8 | 24 of 24 | none |
| S2_mbh9 | 24 of 24 | none |
| S4_mbh10 | 24 of 24 | none |
| S4_mbh11 | 24 of 24 | none |
| S4_mbh12 | 24 of 24 | none |
| S4_mbh13 | 24 of 24 | none |
| S4_mbh14 | 24 of 24 | none |
| S4_mbh15 | 24 of 24 | none |
| S4_mbh16 | 24 of 24 | none |
| S4_mbh17 | 24 of 24 | none |
| S4_mbh18 | 24 of 24 | none |
| S4_mbh19 | 24 of 24 | none |
| S4_mbh4 | 24 of 24 | none |
| S4_mbh6 | 24 of 24 | none |
| S4_mbh7 | 24 of 24 | none |
| S4_mbh8 | 24 of 24 | none |
| S4_mbh9 | 24 of 24 | none |


## 6. Open item 6: pinning (S1)

| source | lists differ 1 | lists differ 10 | err 1 | err 10 | err free 1 | err free 10 | mojito mm noise 1e-3 | mojito mm noise 1e-5 |
|---|---|---|---|---|---|---|---|---|
| emri0 | 0/15 | 4/15 | 3.7e-04 / 3.2e-04 | 7.8e-03 / 2.9e-03 | 3.7e-04 / 3.2e-04 | 1.4e+00 / 2.9e-03 | 6.82e-04 | 2.81e-05 |
| emri1 | 5/15 | 4/15 | 4.3e-04 / 3.7e-04 | 5.1e-03 / 3.4e-03 | 7.7e-01 / 3.8e-04 | 1.1e+00 / 3.6e-03 | 4.90e-03 | 6.33e-05 |
| emri2 | 6/15 | 7/15 | 8.5e-04 / 5.3e-04 | 1.3e-02 / 4.5e-03 | 7.1e-01 / 6.5e-04 | 2.4e+00 / 5.6e-03 | 1.77e-02 | 3.75e-04 |
| emri3 | 4/15 | 6/15 | 1.6e-03 / 1.1e-03 | 1.3e-02 / 1.1e-02 | 1.0e+00 / 1.2e-03 | 1.8e+00 / 1.1e-02 | 1.03e-02 | 2.92e-04 |
| emri4 | 4/15 | 7/15 | 3.6e-04 / 2.9e-04 | 5.4e-03 / 2.7e-03 | 5.8e-01 / 3.0e-04 | 1.0e+00 / 3.0e-03 | 1.70e-03 | 1.86e-05 |
| emri5 | 7/15 | 7/15 | 3.9e-04 / 2.8e-04 | 3.5e-03 / 2.5e-03 | 3.8e-01 / 2.8e-04 | 6.4e-01 / 2.5e-03 | 6.05e-03 | 5.60e-05 |
| emri6 | 8/15 | 7/15 | 3.0e-04 / 2.5e-04 | 2.7e-03 / 2.3e-03 | 5.8e-01 / 2.4e-01 | 1.6e+00 / 2.7e-03 | 3.67e-03 | 4.30e-05 |
| emri7 | 7/15 | 6/15 | 3.5e-04 / 2.9e-04 | 3.4e-03 / 2.6e-03 | 1.7e-01 / 3.5e-04 | 1.0e+00 / 2.9e-03 | 1.31e-03 | 1.90e-05 |


## 7. Controls (S5, against S1/S2 of the same source) and plunge windows (S6)

| run | err 1 | err 10 | het call [s] | base err 1 | base err 10 | segments | where (10) |
|---|---|---|---|---|---|---|---|
| S5_emri1 | 4.3e-04 / 3.7e-04 | 5.1e-03 / 3.4e-03 | 0.215 | 4.3e-04 / 3.7e-04 | 5.1e-03 / 3.4e-03 | 141 from tables, 3 exact, 0 zero | dec: last 1/2/4 tabled 0.00/0.00/0.01, |


## 8. Failed or skipped

| run | message |
|---|---|




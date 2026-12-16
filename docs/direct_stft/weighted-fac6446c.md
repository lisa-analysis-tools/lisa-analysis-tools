# Run 2 MBHB weighted-error diagnostics at `fac6446c`

Of 20 catalogue rows at depth 1 and tolerance `1e-4`, 3 exceeded a direct-versus-on-the-fly weighted residual norm of 0.1. Only those rows (7, 10, 13) were repeated at `1e-5` and `1e-6`. The selection uses the placed array adapter. The scientific acceptance check remains worst live-segment relative L2 plus exact empty segments. [Selection, timings and per-segment measurements (JSONL)](weighted-fac6446c.jsonl)

All controls used the frozen executable `fac6446c62ba844099aac1eaefebd202183c77eb`, CPU array family sampling, one warm-up and one synchronized repeat. The source windows, grid, Run 2 covariance and dense reference comparisons matched the catalogue records. The pinned real driver accepts positive tolerances. At `1e-6` the planner still selects cadences. The measured dense-versus-on-the-fly result supplies the full-cadence baseline.

## Tolerance and cost

Relative L2 and weighted errors here compare the public direct adapter to the full-cadence array transform of the same frozen tracks. The absolute weighted error is the square root of the XYZ inverse-noise-covariance quadratic form summed across segments. The normalized mismatch uses unit-norm templates at fixed parameters. Member-sample counts include retries.

| Row | Tolerance | Worst segment relative L2 | Weighted error | Normalized mismatch | Member samples | Weighted error vs pyResponse |
|---:|---:|---:|---:|---:|---:|---:|
| 7 | 1e-04 | 2.041e-05 | 4.3907 | 6.9174e-06 | 109,540 | 0.70083 |
| 7 | 1e-05 | 2.1106e-06 | 9.213e-05 | 3.0453e-15 | 245,496 | 4.7984 |
| 7 | 1e-06 | 2.4642e-07 | 1.1656e-06 | 4.8744e-19 | 616,784 | 4.7984 |
| 10 | 1e-04 | 2.2575e-05 | 1.4181 | 9.3002e-07 | 137,946 | 2.301 |
| 10 | 1e-05 | 2.485e-06 | 1.0555e-05 | 5.1524e-17 | 318,580 | 0.8848 |
| 10 | 1e-06 | 2.57e-07 | 5.3399e-05 | 1.3187e-15 | 730,714 | 0.88478 |
| 13 | 1e-04 | 1.4829e-05 | 0.21357 | 6.3397e-08 | 203,124 | 2.8462 |
| 13 | 1e-05 | 2.0807e-06 | 0.0060596 | 5.1034e-11 | 479,364 | 2.6301 |
| 13 | 1e-06 | 2.1774e-07 | 1.2307e-07 | 2.105e-20 | 1,433,818 | 2.6361 |

| Row | Dense member samples | Dense vs on-the-fly weighted error | On-the-fly vs pyResponse weighted error | Same-track reference SNR |
|---:|---:|---:|---:|---:|
| 7 | 4,838,400 | 4.4165e-08 | 4.7984 | 1180.5 |
| 10 | 4,838,400 | 8.7664e-09 | 0.8848 | 1039.8 |
| 13 | 4,838,400 | 5.5466e-10 | 2.6361 | 599.78 |

## Replacing the last scored segment

For each source, take the last segment whose same-track dense norm exceeds the driver's relative scoring floor. Replace just that segment with its dense pixels. The residual to the same-track oracle is then exactly zero there, and every other segment keeps its measured direct residual. The hybrid norm is the quadrature sum over the other segments. This calculation uses the recorded per-segment powers and requires no additional waveform call. This yields the hybrid residual directly. Timing and sample counts in the tables belong to the measured plans.

| Row | Tolerance | Last scored segment | Segment with largest weighted error | Weighted error in last segment | Weighted error with last segment dense |
|---:|---:|---:|---:|---:|---:|
| 7 | 1e-04 | 34 | 34 | 4.3907 | 0.0005301 |
| 7 | 1e-05 | 34 | 34 | 6.7892e-05 | 6.2278e-05 |
| 7 | 1e-06 | 34 | 33 | 2.0908e-07 | 1.1467e-06 |
| 10 | 1e-04 | 34 | 34 | 1.4181 | 0.00050374 |
| 10 | 1e-05 | 34 | 32 | 0 | 1.0555e-05 |
| 10 | 1e-06 | 34 | 34 | 5.3374e-05 | 1.6278e-06 |
| 13 | 1e-04 | 34 | 34 | 0.21357 | 0.00017638 |
| 13 | 1e-05 | 34 | 34 | 0.0060596 | 6.6076e-06 |
| 13 | 1e-06 | 34 | 33 | 0 | 1.2307e-07 |

The archive also gives the hybrid residual to on-the-fly. The baseline measures the dense-versus-on-the-fly residual in the replaced segment. For pyResponse, the archive gives lower and upper bounds from the triangle inequality using the two measured production baselines on that segment.

## Likelihood implications

For noiseless data equal to the dense same-track template at fixed parameters and covariance, the Gaussian log-likelihood loss is one half the squared weighted residual. This is also the expected loss under zero-mean noise. It measures the effect of this approximation before any refit.

- Row 7 loses 9.6391 log-likelihood units at the default setting. Replacing segment 34 alone reduces this to 1.4051e-07.

- Row 10 loses 1.0055 log-likelihood units at the default setting. Replacing segment 34 alone reduces this to 1.2688e-07.

- Row 13 loses 0.022807 log-likelihood units at the default setting. Replacing segment 34 alone reduces this to 1.5555e-08.

"The default setting" here is `tol=1e-4`, the default when recorded. On 2026-12-16 the default of `direct_stft` and `MBHDirectSTFT` became `1e-5` on this evidence.

On row 7 the default direct result is closer to pyResponse than the dense on-the-fly result is. Tightening to `1e-5` reduces the same-track error to 9.21e-5 and returns the pyResponse residual to the production baseline of 4.7984. On row 10 the last segment agrees exactly with the same-track reference at `1e-5`. At `1e-6` its relative L2 is smaller than at the default setting, but its nonzero weighted error raises the total above the `1e-5` result. This illustrates how the tolerance and weighted residual can order two plans differently.

## Reproduction

From the frozen direct checkout, use its CPU environment and the same local dataset as the catalogue. On the shared machine, set `SERIAL_WAVEFORM` to the process-lock script and `DIRECT_PYTHON` to the direct checkout's configured interpreter. Use a fresh output path per run.

```sh
set -e
for row in 7 10 13; do
    JAX_PLATFORMS=cpu python3 "$SERIAL_WAVEFORM" "$DIRECT_PYTHON" \
        scripts/mbh/direct_stft_run2.py --rows "$row" --backend cpu --family-backend array \
        --depths 1 --tols 1e-5 1e-6 --max-pairs 262144 --scale 12 --repeat 1 \
        --out "/tmp/direct-weighted-row-${row}.jsonl"
done
```

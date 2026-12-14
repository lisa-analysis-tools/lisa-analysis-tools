# Merger response knots

The sweep compares detector interpolation on identical Phentax scale-12 modes. Both the interpolant and the direct-sample control evaluate the same delayed TDI response. The production comparison uses the configured Run 2 order-20 pyResponseTDI waveform and convolved XYZ weights. The values below are weighted residual norms in segment 34, with each source on its own physical detector clock.

| Row | Original spline vs direct samples | Local detector clock vs direct samples | Original spline vs production | Local detector clock vs production | Direct samples vs production |
|---:|---:|---:|---:|---:|---:|
| 19 | 23.8453 | 0.05437 | 23.7879 | 0.15848 | 0.14744 |
| 18 | 2.4465 | 0.01721 | 2.4450 | 0.02256 | 0.0143 |
| 3 | 1.0205 | 0.00188 | 15.0333 | 14.01313 | 14.01340 |

The table shows the full intrinsic grid with additional detector labels within 120 total-mass times of merger plus the 600 s TDI buffer on each side. Each source retains its full input span. In the JSONL, a positive subdivision count inserts equally spaced fractions of native intervals, and zero inserts detector-clock labels. At fixed extent on row 19, eight subdivisions per interval gave 0.3094 against direct samples and sixteen gave 0.1774. Row 3 still differs substantially from production even at direct detector samples.

Run `mbhb_merger_grid.py` from the integration checkout, with the same CPU extension and local generator imports as `mbhb_interior.py`. Supply `--rows 19 18 3`, `--records` pointing to the direct catalogue's row files, and a fresh `--out` path. The default runs the density sweep. With `--public` the script checks the waveform's current default and a stride-four correction grid, including the configured production buffer. Pass `--direct-checkout` to also compare the direct adapter's packed knots to the anchored spline for every mode. Both scripts run under the shared waveform lock.

The direct-sample control and the on-the-fly fit both use the track builder's detector-span mask. Delayed links can retain signal past that mask for a mode with a finite endpoint amplitude. The configured production comparison has its own bounds and includes any associated residual. The merger-only comparison does not isolate a late tail beyond the shared track span.

## Public paths and cost

The full 120M response used 7,743 knots for row 19, 5,799 for row 18 and 23,172 for row 3. Their intrinsic grids had 1,634, 1,487 and 22,752 knots. The full public waveform's absolute residual norms over the 47 Run 2 segments were 0.56410, 0.05882 and 14.01313 respectively with production support enabled. On all three sources the native CPU sampler reproduced the fitted per-mode signal at the checked merger samples. The direct-STFT consumer retained identical anchored knots and every used envelope and carrier coefficient. These checks cover coefficient handoff and native sampling on CPU.

On row 19, reducing the interval to 60M plus the same delay buffer saved 2,935 knots on the full grid, but increased its merger residual from 0.1585 to 0.2507. The stride-four merger residual increased from 0.2841 to 1.9626. The implementation uses 120M. The original and alternative raw records are in `merger-grid-sweep.jsonl`, `merger-public-60M.jsonl` and `merger-public-120M.jsonl`.

## First live samples on stride-four grids

The one-hour edge in `NativeKnotGrid(4, edge_seconds=3600)` starts at the first intrinsic knot. Production discards 15,000 s before retaining detector samples. The experiment preserved the native prefix through this discard on the incident clock, allowed one sample for the clock shift and restored the next four native knots. The table compares a waveform using the thinned fit for its own output to configured production. Each row has its own support.

| Row | Extra knots | Original onset norm | Protected onset norm | Original total norm | Protected total norm | Protected merger norm |
|---:|---:|---:|---:|---:|---:|---:|
| 19 | 9 | 50.41265 | 0.04001 | 50.43096 | 0.76105 | 0.28409 |
| 18 | 8 | 1.04228 | 0.00672 | 1.07359 | 0.25750 | 0.24681 |

For row 19 the onset norms with zero, eight and sixteen extra intervals of margin were 0.06638, 0.04394 and 0.03831. For row 18 they were 0.00696, 0.00646 and 0.01029. Four intervals cost under 0.2% of either thinned grid and both rows fell below 0.05. These marginal changes occur against an independent production waveform and need not be monotone.

Specifying `response_grid` on the native Hermite factory uses the full waveform for the reference pixels and exact fallback. Before protecting the prefix, both were bit-identical to the full public waveform. With a 1% distance increase, the actual accepted corrections differed from their respective full-waveform proposals by 0.49934 on row 19 and 0.01067 on row 18. The corresponding onset contributions were 0.49914 and 0.01032. These are correction-versus-full errors at a finite physical offset. The onset table above measures the standalone thinned fit against production at the reference parameters.

Replay the raw prefix scan with `--public --scan-prefix` and the waveform revision before automatic prefix protection. The measured process peaked at 5,327,077,376 bytes of process RSS, including both waveform generators, covariance weights, full pixel arrays and checks of both consumers.

The focused device check is `tests/test_mbh_onfly_tracks.py::MergerNodeGeometryTest::test_cupy_preserves_native_and_detector_clocks`. It compares NumPy and resident CuPy nodes for the full and thinned grids, including the configured discard. The existing `tests/test_mbh_onfly_gpu.py::MBHTemplatesOnGPUTest::test_onfly_heavy_coarse_grained` compares full public CPU and GPU waveforms.

## Committed prefix verification

The public run at integration revision `989c8e9a` exercised the four-knot prefix from `f1201e0c` with opposite detector arrival shifts of +495.445 s and −445.888 s. The standalone protected onset and total norms matched the four-knot trials above. Full and thinned native CPU samples agreed with the fitted mode samples at every tested merger label. All used cubic coefficients matched the direct-STFT consumer at `784f6a56`.

| Row | Protected stride-four knots | 1% distance correction vs full, unprotected | 1% distance correction vs full, protected | Protected correction onset contribution |
|---:|---:|---:|---:|---:|
| 19 | 6,812 | 0.499344 | 0.009002 | 0.000456 |
| 18 | 4,932 | 0.010667 | 0.002696 | 0.000119 |

Both proposals used the native correction. For each row the public reference and fallback pixels remained bit-identical to the full on-the-fly waveform. Peak CPU process RSS was 4,246,880,256 bytes for these two rows. The complete receipts are in `merger-public-protected.jsonl`.

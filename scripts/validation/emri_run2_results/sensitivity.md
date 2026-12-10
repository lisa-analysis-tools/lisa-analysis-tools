# Direct EMRI sensitivity at the reference

The eight completed CPU pilots rank sources 3 and 6 highest by direct error at the reference. Each control uses the same 36 daily Run 2 XYZ windows, covariance and independently cached production waveform as its pilot. The error is the absolute noise-weighted norm of the pixel difference. Mismatch uses the supplied phase and time.

| Source | Half-band extension (bins) | Cubic tolerance (rad) | Track / exact days | Error | Mismatch |
|---|---:|---:|---:|---:|---:|
| 3 | 30 | 0.03 | 36 / 0 | 1.557956 | 0.0149893 |
| 3 | 120 | 0.03 | 36 / 0 | 1.557057 | 0.0149725 |
| 3 | 30 | 0.003 | 36 / 0 | 1.557956 | 0.0149893 |
| 3 | 30 | −1 (exact) | 0 / 36 | 5.70727e−9 | 2.04110e−19 |
| 6 | 30 | 0.03 | 36 / 0 | 0.390048 | 0.000905550 |
| 6 | 120 | 0.03 | 36 / 0 | 0.389996 | 0.000905153 |
| 6 | 30 | 0.003 | 36 / 0 | 0.390048 | 0.000905550 |
| 6 | 30 | −1 (exact) | 0 / 36 | 2.65828e−7 | 4.17764e−16 |

Both catalogue errors exactly reproduce their pilot values. Quadrupling the added band reduced the error by 0.0577% on source 3 and 0.0134% on source 6. Tightening the cubic test left every day on tracks and reproduced the original errors. Only the all-exact controls fell below 0.1, used here as an EMRI diagnostic. The approved 0.1 budget applies to accepted MBHB proposals measured against full fallback. Day one contributed 5.80% and 13.92% of the respective squared catalogue errors, so substantial residual power extends beyond the initial response buffer. The daily squared errors sum to the full squared error within rounding. [Source 3 records](sensitivity3.jsonl) · [Source 6 records](sensitivity6.jsonl)

To reproduce, use the pilot cache and independent dense phase documented in the [catalogue instructions](README.md). Set `DENSE_CACHE_DIR` to the directory containing those files and `MOJITO_DATA_PATH` to the data root. A CUDA run needs its own dense pilot cache from the same backend. Pass `--catalogue DIR` to rank a different set of eight pilot compare files.

```sh
python scripts/validation/emri_direct_sensitivity.py --rank
python scripts/validation/emri_direct_sensitivity.py --index 3 --backend cpu \
  --cache "$DENSE_CACHE_DIR/pilot3.npz" --out sensitivity3.jsonl
python scripts/validation/emri_direct_sensitivity.py --index 6 --backend cpu \
  --cache "$DENSE_CACHE_DIR/pilot6.npz" --out sensitivity6.jsonl
```

## Sampled harmonics and the amplitude slope

The midpoint model holds the signed amplitude of each harmonic and XYZ channel constant and advances its phase quadratically across the day. The fitted model evaluates both its signed amplitude and its carrier plus residual phase from the TDI tracks. Both sum real cosines on the original 5-second sample clock, apply the same daily Tukey window, and take the real FFT before selecting bins 9 through 8639. Both use the actual tracks captured from the direct waveform call.

| Weighted norm of the difference | Source 3 | Source 6 |
|---|---:|---:|
| Actual direct Fresnel vs sampled midpoint | 0.053047 | 0.018006 |
| Sampled midpoint vs fitted harmonics | 1.535498 | 0.364988 |
| Fitted harmonics vs independent production dense | 0.259954 | 0.137723 |
| Actual direct Fresnel vs production dense | 1.557956 | 0.390048 |

Using the fitted amplitude with quadratic phase reduces the discrepancy from the fitted harmonics to 0.001212 and 0.001063 respectively. The 80 and 412 signed harmonics have maximum absolute midpoint frequencies of 3.74 and 11.20 mHz, and none of their linear chirps crosses the 100 mHz Nyquist frequency. The records include the cross terms between the three error vectors. [Source 3 breakdown](breakdown3.jsonl) · [Source 6 breakdown](breakdown6.jsonl)

For the slope check, each component uses `A(mid) + u A′(mid)` with its original quadratic phase and with `u` measured from that day's midpoint. Two signed fitted amplitudes at `mid ± 5 s` give the central difference. This calculation allows a nonzero slope at a midpoint amplitude of zero. Halving the finite-difference spacing changed the slopes by at most 4.2e−10 times the largest absolute slope in either source's run.

| Weighted norm of the difference | Source 3 | Source 6 |
|---|---:|---:|
| Change from constant to linear amplitude | 1.535739 | 0.365020 |
| Constant vs fitted amplitude, same quadratic phase | 1.535396 | 0.364981 |
| Linear vs fitted amplitude, same quadratic phase | 0.032139 | 0.003451 |
| Linear amplitude with quadratic phase vs fully fitted harmonics | 0.032155 | 0.003612 |
| Constant amplitude with quadratic phase vs production dense | 1.557071 | 0.389993 |
| Linear amplitude with quadratic phase vs production dense | 0.261929 | 0.137770 |

The sampled linear model reduces the error against fitted harmonics by factors of 47.8 and 101.0. Against production dense the reductions are 5.94 and 2.83. Day one holds 98.50% and 99.93% of the remaining squared linear-model error, and over 99.999% of the squared fitted-harmonic discrepancy on both sources. That day overlaps the production response buffer. These scores locate the remaining discrepancy in time; isolating the buffer itself would require a separate control. [Source 3 linear-amplitude records](linear_amp3.jsonl) · [Source 6 linear-amplitude records](linear_amp6.jsonl)

The first moment is a promising integration target on these two references. The sampled result supplies a comparison for a compiled implementation. The existing accumulator takes the fractional slope `A′/A`, and the native track kernel skips a zero midpoint amplitude. Reproducing the sampled behavior at a null requires representing the absolute derivative contribution there. [Accumulator interface](../../../src/lisatools/stft_tracks.py) · [Native track kernel](../../../src/lisatools/cutils/lat_stft_track_sum.cu)

Run the sampled controls with the same pilot caches and environment as above. The default processes 512 times at once and records both the comparison norms and normalized mismatches.

```sh
for i in 3 6; do
  python scripts/validation/emri_direct_breakdown.py --index "$i" --backend cpu \
    --cache "$DENSE_CACHE_DIR/pilot$i.npz" --out "linear_amp$i.jsonl"
done
```

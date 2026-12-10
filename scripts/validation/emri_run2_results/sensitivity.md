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
  --cache "$DENSE_CACHE_DIR/dense3.npz" --out sensitivity3.jsonl
python scripts/validation/emri_direct_sensitivity.py --index 6 --backend cpu \
  --cache "$DENSE_CACHE_DIR/dense6.npz" --out sensitivity6.jsonl
```

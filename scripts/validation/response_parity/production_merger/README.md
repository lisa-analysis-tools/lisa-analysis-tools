# Public MBHB production-clock merger option

This check compares the opt-in CPU waveform `PhenomTHMTDIOnFlyWaveform(merger_response="production")` with an independent, normal `PhenomTHMTDIWaveform` call. Both use the catalogue source, its Run 2 detector window and the configured 5-second grid. The candidate builds its own source-dependent output support and merger interval. All 47 days of XYZ pixels enter the comparison, including bins and days occupied by just one waveform. There is no alignment or common cutoff.

The reference and both archived S2 random-0 proposals are scored separately. The absolute error is the noise-weighted norm of candidate minus production. The change error compares the two models' changes from their own references. The 1× and 10× proposals reproduce the archived seeded draws, which change direction between scales. Per-source receipts also contain normalized mismatch, relative error and segment errors.

## Catalogue results

| MBHB | Ref error | 1× error | 10× error | 1× change error | 10× change error | Candidate vs injection | Production vs injection |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.00430 | 0.00394 | 0.00448 | 0.00343 | 0.00389 | 0.72028 | 0.72028 |
| 1 | 0.00858 | 0.00870 | 0.00993 | 0.00839 | 0.01051 | 2.07978 | 2.07976 |
| 2 | 0.00573 | 0.00578 | 0.00573 | 0.00552 | 0.00582 | 4.94753 | 4.94754 |
| 3 | 0.00655 | 0.00540 | 0.00659 | 0.00611 | 0.00922 | 0.43317 | 0.43314 |
| 4 | 0.00866 | 0.00884 | 0.00876 | 0.00747 | 0.00912 | 1.71765 | 1.71763 |
| 5 | 0.00248 | 0.00267 | 0.00260 | 0.00214 | 0.00250 | 0.54185 | 0.54184 |
| 6 | 0.00425 | 0.00467 | 0.00474 | 0.00521 | 0.00584 | 0.60696 | 0.60694 |
| 7 | 0.01791 | 0.01804 | 0.01753 | 0.01863 | 0.02156 | 0.72990 | 0.72975 |
| 8 | 0.01396 | 0.01562 | 0.01476 | 0.01341 | 0.01528 | 1.45831 | 1.45824 |
| 9 | 0.02081 | 0.01893 | 0.01960 | 0.02101 | 0.02604 | 0.80121 | 0.80095 |
| 10 | 0.02623 | 0.02468 | 0.02604 | 0.02944 | 0.03087 | 0.58041 | 0.57982 |
| 11 | 0.01954 | 0.02020 | 0.01860 | 0.02291 | 0.02504 | 0.17769 | 0.17656 |
| 12 | 0.00688 | 0.00673 | 0.00750 | 0.00829 | 0.00998 | 0.10858 | 0.10836 |
| 13 | 0.03690 | 0.04024 | 0.03549 | 0.04538 | 0.04965 | 0.64944 | 0.64837 |
| 14 | 0.06086 | 0.05677 | 0.06105 | 0.05451 | 0.07844 | 0.10262 | 0.08067 |
| 15 | 0.02263 | 0.02177 | 0.02137 | 0.02052 | 0.02680 | 0.15199 | 0.15044 |
| 16 | 0.01990 | 0.01953 | 0.01815 | 0.02133 | 0.02391 | 0.19895 | 0.19831 |
| 17 | 0.10731 | 0.11365 | 0.10571 | 0.11568 | 0.15208 | 1.53530 | 1.53108 |
| 18 | 0.05339 | 0.05213 | 0.05082 | 0.04477 | 0.06068 | 0.57315 | 0.57208 |
| 19 | 0.53148 | 0.51006 | 0.51665 | 0.47211 | 0.49278 | 1.93989 | 1.85858 |

All 60 production pixel digests and physical parameter digests matched the independent post-fix survey. All 20 filtered-injection joins matched the independently generated production reference and grid. The four reused mixed calls on rows 2 and 3 matched their independent public replay pixel for pixel. The remaining 56 candidate calls have fresh pixel digests in their source receipts.

Across 20 sources, median reference, 1× change and 10× change errors were 0.01872, 0.01957 and 0.02273. Row 19 had the largest values in all three columns. All 56 freshly evaluated points exercised a nonempty merger patch; exact replay covered the other four. Peak CPU process RSS was 7,722,729,472 bytes on source 4, including generation, covariance weights and comparison arrays.

## Replay

Use the CPU x64 integration environment and Run 2 data. Check out the tested waveform revision `cf8d775f` in a detached local copy, place the measurement driver in the corresponding validation directory, and use that copy's `src` for waveform imports. The driver checks the revision and hashes of the loaded response modules. Launch one source per process under the shared waveform lock.

```sh
python3 "$WAVEFORM_LOCK_RUNNER" "$INTEGRATION_PYTHON" -B \
  scripts/validation/response_parity/production_merger/measure.py \
  --revision cf8d775ff205c95686e391a57eb79aa5fce24f2a --index 19 \
  --direct-record "$DIRECT_RECORDS/row-19.jsonl" \
  --out "$RESULTS/row-19.jsonl" --cache "$REFERENCE_CACHE/row-19.npz"
```

For rows 2 and 3, `--public-receipt` accepts the corresponding `rowNN-public-merger.jsonl`. Those earlier public calls checked every mixed-proposal pixel against a bounded independent replay. Reuse requires matching source hashes, settings, physical parameters, exact replay pixels and matching weighted errors. The driver evaluates the public candidate reference and all three production controls afresh. A missing candidate digest on a reused proposal reflects the contents of the original public receipt.

Run the independent join after the source computations. It verifies the candidate reference against its saved digest and joins filtered injection pixels only if the independent production digest, grid and shapes match. It also checks the normal-production digest and exact parameter vector against Pascal's post-fix survey at all three scales. Missing joins appear in the output and make the final audit fail.

```sh
"$INTEGRATION_PYTHON" -B scripts/validation/response_parity/production_merger/audit.py \
  --results "$RESULTS" --survey scripts/validation/mbh_response_results \
  --cache-dir "$REFERENCE_CACHE" --truth-dir "$FILTERED_INJECTION_CACHE" --out "$AUDIT_FILE"
```

## Crop clock check

`clocks.py` compares the frozen survey's `cf8d775f` merger crop with `e0371f04`, which anchors the crop to the full source's snapped first detector index. It runs both revisions' source-row selection, incident-clock construction, clock alignment and detector sample selection at each physical parameter point. The checks include runtime arguments, input label digest, projection time origin and shift, returned detector label digest, and occupied output interval. It uses the actual Phentax uniform clock and orbit geometry. Zero strain and zero TDI values isolate label handling and avoid regenerating waveforms in this check. Public pixel digests in the physical receipts identify the revision that actually computed them.

From the final revision's detached checkout, use the same serial wrapper and set `--rows` to one source per process. Pass the original detached checkout as `--old-root`, its full commit as `--old-revision`, the final commit as `--new-revision`, and the directory of `fac6446c-NN.jsonl` inputs as `--records`. Use a fresh JSONL output per source.

All 60 archived draws had one effective source row and a nonempty merger patch on both revisions. The physical parameters, runtime arguments, support endpoints, incident labels, kernel time origins and shifts, detector labels, and occupied intervals matched exactly. The per-draw results are in `clock-audit.jsonl`. No catalogue case changed its clock or required another physical evaluation. The full-waveform pixel measurements are from `cf8d775f`; the `e0371f04` measurements cover clock and source-row equivalence. CUDA was outside this CPU survey.

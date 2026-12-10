# A bounded production-response candidate on MBHB proposals

The local finite-cadence response reproduced the configured production waveform on two Run 2 references and their four archived mixed proposals. The largest full-window weighted residual was 0.00659 with the tapered correction. The largest error in a predicted proposal change was 0.00923. Both occurred on source 3. This CPU research control uses the packaged full detector-knot policy at `5d16b4f2`.

## Reference and proposal measurements

All entries are 47-day XYZ residual norms with the convolved Run 2 instrument weights. The last three columns score the difference between a candidate's own proposal change and the independently generated production change. The 1× and 10× rows are the independently drawn archived mixed directions at their respective scales.

| Source | Scale | On-the-fly vs production | Hard vs production | Taper vs production | On-the-fly change error | Hard change error | Taper change error |
|---:|:---|---:|---:|---:|---:|---:|---:|
| 3 | Reference | 14.01313 | 0.006594 | 0.006548 | — | — | — |
| 3 | 1× | 13.98695 | 0.005463 | 0.005401 | 0.026878 | 0.006050 | 0.006113 |
| 3 | 10× | 10.28691 | 0.006541 | 0.006588 | 3.728180 | 0.009247 | 0.009223 |
| 2 | Reference | 7.12597 | 0.005628 | 0.005727 | — | — | — |
| 2 | 1× | 7.11771 | 0.005678 | 0.005778 | 0.010771 | 0.005488 | 0.005517 |
| 2 | 10× | 7.15663 | 0.005646 | 0.005727 | 0.081965 | 0.005908 | 0.005824 |

The production change norms at 1× and 10× were 0.82572 and 4.61110 on source 3, and 0.49306 and 9.80754 on source 2. Source 3's five unmodified absolute and change errors reproduced the independent public-waveform catalogue values. The taper helped some comparisons and slightly worsened others.

## Independent injection check

Each number is a distance to the source's own stored, filtered injection at its physical reference. The high-cadence local control evaluates the same fitted modes through the continuous on-the-fly response at 0.625 s, then decimates XYZ with a zero-phase Kaiser FIR. Both local treatments use the same time taper. The last row holds the entire production exterior fixed and substitutes only the tapered difference between the filtered high-cadence and local finite-cadence treatments. It uses oracle pixels solely for this injection comparison.

| Candidate against filtered injection | Source 3 | Source 2 |
|---|---:|---:|
| Configured 5 s production | 0.433144 | 4.947541 |
| Local finite response, on-the-fly exterior | 0.433173 | 4.947535 |
| Filtered high-cadence merger, on-the-fly exterior | 0.433164 | 3.043738 |
| Filtered high-cadence merger, production exterior | 0.433134 | 3.043749 |

On source 2 the filtered high-cadence merger was closer to the injection by 1.90379 with the production exterior, even though its on-the-fly-exterior candidate differed from configured production by 3.94796. On source 3 the matched-exterior improvement was 0.000010. The catalogue contains an injection at the reference parameters only.

## Bounded evaluator and reproduction

`bounded_projection(wf, receiver, theta, modes, grid, runtime)` accepts one CPU source and returns detector indices, their local XYZ values and clock metadata. A one-point uniform Phentax parameter solve supplies the physical strain grid phase, extent and cadence for that parameter set. The evaluator selects a short part of that grid, fits and sums the eight supplied coarse harmonics into incident polarizations, then runs the configured six-link projection and order-20 TDI combination. The input crop includes the 15,000 s production history, delay buffer and sky delay within the physical input endpoints. The separate full generator runs after the candidates. Every crop label matched its independent full-generator counterpart within 3.64e-12 s.

The hard candidate replaces the on-the-fly summed XYZ within ±512 total-mass times of detector-frame merger. The tapered candidate applies the full difference through ±256M and multiplies it by a raised cosine that reaches zero at ±512M. At each parameter set the local receiver used 3,939 incident samples for 770 detector samples on source 3, and 3,799 for 683 on source 2. Each full generator produced 1,051,939 incident samples. The candidates use their own clocks and waveform samples throughout. Runtime, GPU performance, batch behavior and catalogue-wide accuracy were outside this measurement.

Run in an isolated checkout of `5d16b4f2fd7db5f6f588c66b2e45a8fb3fce7646` with the adjacent proposal driver copied into its validation directory. Use the same Run 2 data, direct catalogue, CPU JAX/x64 environment, interpreter and lock launcher as the [projection controls](light-projection.md). The CPU binary SHA-256 was `73d16c765071ac2575f1633553c2e6fa8df7884accf9811ebcf4d54fe1c9dc73`. The two JSONLs contain the driver digest, physical coordinates, per-case clock checks, absolute and differential normalized mismatch, and every segment norm.

```bash
for row in 03 02; do
    python3 "$WAVEFORM_LOCK_RUNNER" "$PYTHON" -Bu \
        scripts/validation/response_parity/mbhb_bounded_proposals.py \
        --index "$row" --direct-record "$DIRECT_CATALOGUE/row-$row.jsonl" \
        --out "row$row-bounded.jsonl" || exit 1
done
```

## Public waveform option

Select the bounded receiver on a NumPy CPU waveform with a 5 s data cadence. Pass the configured production discard and the same source, observation and orbit settings as for the ordinary on-the-fly waveform.

```python
waveform = PhenomTHMTDIOnFlyWaveform(
    **onfly_settings, buffer_time=15000, merger_response="production"
)
template = mbh_heterodyned_template(
    waveform, method="native_hermite", correction_backend="native"
)
template.set_reference(*reference, **runtime)
pixels, frequencies, starts = template(*proposal, **runtime)
```

Here `onfly_settings` excludes the two explicitly supplied keywords. The default `merger_response="onfly"` selects the original detector fit. The opt-in waveform shares each binary's own coarse mode samples between that fit and the local order-20 response. The source's configured production support bounds the fit and the local correction on the observed clock. A merger window can intersect only part of the observation or miss it entirely.

The full-knot template accepts CPU array and native corrections. On a segment touched by either merger it samples each side's summed XYZ, applies that source's taper, subtracts the two signals and then windows and transforms the difference. Other segments use the usual native Hermite approximation. Both the reference and the full fallback use the selected public waveform. Per-mode track export, sparse corrections, custom or thinned node selectors and JAX corrections are outside this option.

The two locked CPU runs at implementation `cf8d775f` covered 47-day references and archived 1× and 10× proposals. All six public spectra matched the independent tapered replay at every pixel. Native Hermite took the accepted route in all six singleton calls and every reordered row, with a largest weighted difference from the corrected public waveform of 8.163 × 10⁻¹⁰. Both references matched their stored full waveform, all six explicit fallbacks matched the public spectra, and the repeated/reordered batch matched singleton values for the public pixels and all three template fields. The measurements cover these two sources and grid only. See the [source 2 record](row02-public-merger.jsonl) and [source 3 record](row03-public-merger.jsonl).

The receipts include the driver digest and SHA-256 for each of the five package modules. All six digests match `cf8d775f` for both runs. Source 3 started before that commit landed, so its recorded checkout HEAD is the parent revision. The factory subsequently added a rejection for a preconfigured custom node selector.

Repeat the packaged checks from the integration root with the CPU environment, direct catalogue and lock launcher above. Each output must be a fresh path.

```bash
for row in 02 03; do
    python3 "$WAVEFORM_LOCK_RUNNER" "$PYTHON" -Bu \
        scripts/validation/response_parity/mbhb_public_merger.py \
        --index "$row" --direct-record "$DIRECT_CATALOGUE/row-$row.jsonl" \
        --out "row$row-public.jsonl" || exit 1
done
```

# Run 2 MBHB response catalogue on CPU

All 20 sources were evaluated with the historical and combined responses. All 20 original
reference residuals, mismatches and 47-segment error vectors reproduced the direct-branch
archive exactly. The production pyResponse pixel hashes at reference and 1× agree between
revisions on every source. Each independently generated filtered-injection cache reproduced
the corresponding complete array of production pixels exactly.

The combined response reduced the reference residual on 14 sources and increased it
on 6 (rows 0, 1, 2, 4, 5, 10). The catalogue median went from 3.71726
to 0.449248. The maximum went from 833.326 on row 19 to
14.0131 on row 3. The largest combined reference mismatch was
0.001241 on row 3.

Row 19's large onset discrepancy fell from 832.986 to
0.0383055 in its first live segment. Its full residual
fell from 833.326 to 0.5641. On row 3 the last segment alone contributed
14.0131, and the full residual was 14.0131.

The largest 1× differential residual was 0.493826 on row 19, against a production
displacement of 0.782672. The largest 10× value was
3.72818 on row 3, against 4.6111.
These measure the response error that remains after anchoring the approximate waveform at
the exact production reference. An accurate correction relative to the on-the-fly model
can still inherit this error in a proposal. The inference interpretation is limited to one fixed physical direction per source at each scale.

Against the filtered single-source injections, the production residual ranged from
0.0806708 to 4.94754, and the combined on-the-fly residual ranged from
0.108727 to 14.0207. Its largest injection residual was on row
3, where production gave 0.433144. The configured pyResponse waveform was closer to
the filtered injection on all 20 sources. The difference in weighted residuals
was smallest on row 9 (0.000520) and largest on row 3 (13.5876). The injection norm uses
all analysis segments, including the production waveform's empty segments.

## Per-source weighted errors

The reference columns compare on-the-fly to production. The differential columns compare
each waveform's proposal-minus-reference change. The two injection columns are at the
catalogue reference. Absolute mixed residuals, mismatches, both norms, and segment
diagnostics are in [summary.csv](summary.csv). The [before](before), [after](after) and
[injection](injection) receipts give every retained segment and all input provenance.

| Row | Ref before | Ref after | 1× diff before | 1× diff after | 10× diff after | Production vs injection | On-the-fly vs injection |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 0 | 0.870219 | 1.753 | 0.119081 | 0.121559 | 0.431138 | 0.720277 | 1.88403 |
| 1 | 6.04642 | 6.13337 | 0.0715048 | 0.081917 | 3.28848 | 2.07976 | 6.28042 |
| 2 | 6.99901 | 7.12597 | 0.033178 | 0.0107705 | 0.0819649 | 4.94754 | 6.6484 |
| 3 | 15.0333 | 14.0131 | 0.0232927 | 0.0268778 | 3.72818 | 0.433144 | 14.0207 |
| 4 | 1.83923 | 6.71012 | 0.0382173 | 0.0290576 | 0.30445 | 1.71763 | 6.92339 |
| 5 | 2.24568 | 3.65197 | 0.00411911 | 0.00669958 | 0.280329 | 0.541836 | 3.69146 |
| 6 | 1.53871 | 1.27547 | 0.00702324 | 0.00534761 | 0.316553 | 0.606938 | 1.41197 |
| 7 | 4.7984 | 0.963288 | 0.0299657 | 0.0200089 | 0.0230283 | 0.729747 | 1.20822 |
| 8 | 2.48797 | 0.334396 | 0.0130375 | 0.0130402 | 0.035508 | 1.45824 | 1.49588 |
| 9 | 9.71605 | 0.0291757 | 0.0216211 | 0.0232525 | 0.110407 | 0.800948 | 0.801468 |
| 10 | 0.884797 | 2.75454 | 0.0319899 | 0.0318954 | 0.115355 | 0.579815 | 2.81507 |
| 11 | 0.257416 | 0.0403779 | 0.025608 | 0.0232915 | 0.0259721 | 0.176564 | 0.181102 |
| 12 | 2.56765 | 0.0412126 | 0.0225209 | 0.00897932 | 0.0146342 | 0.108357 | 0.115835 |
| 13 | 2.63613 | 0.0463503 | 0.0467678 | 0.0460541 | 0.0507034 | 0.648373 | 0.650058 |
| 14 | 14.3519 | 0.0706435 | 0.0664163 | 0.0606674 | 0.0919745 | 0.0806708 | 0.108727 |
| 15 | 7.79245 | 0.025013 | 0.0261676 | 0.021879 | 0.0289626 | 0.150435 | 0.152368 |
| 16 | 8.27807 | 0.0685775 | 0.0272718 | 0.0228166 | 0.0490016 | 0.198311 | 0.209783 |
| 17 | 2.62121 | 0.114195 | 0.179223 | 0.124675 | 0.155825 | 1.53108 | 1.53583 |
| 18 | 33.7871 | 0.0588179 | 0.131408 | 0.0461882 | 0.0614806 | 0.57208 | 0.573711 |
| 19 | 833.326 | 0.5641 | 0.839283 | 0.493826 | 0.516698 | 1.85858 | 1.96212 |

## Measurement

For each source, the public dense Run 2 pyResponse and on-the-fly waveforms receive
the same physical parameters on every call. The first input is
the Mojito catalogue value. The second uses the archived S2 step size for each
parameter and the seed-1 `random 0` mixed direction at unit scale. After the fix,
the driver also evaluates the independently drawn 10× `random 0` trial from that
same seeded sequence. S2 supplies the step sizes. Both waveforms use the Run 2
configuration on the catalogue source's observation window. The setup record contains
the complete parameter vectors, step sizes and archive path.

The production pyResponse call uses the configured regular Phentax sampling.
The on-the-fly call uses the existing coarse-grained Phentax modes at scale 12.
Their responses include their own physical support and are placed on all 47
one-day Tukey segments before comparison. The retained XYZ bins are 9 through
8639 at 5 s cadence. The inverse covariance includes window convolution, the
analysis filters and signed aliases. Each source record contains its orbit and
noise settings. Segment numbers start at zero.

For each of the reference and mixed inputs the residual is the noise-weighted
norm of on-the-fly minus pyResponse. For the differential measurement the
same comparison is applied to `h(mixed) - h(reference)` from each waveform.
Mismatch is half the squared distance between the unit-normalized waveforms
at their published time and phase. The first, middle and last reported segments
are drawn from the union of the two signals' nonzero segment powers. Middle
uses index `len(live) // 2`. Interior combines all live segments between
the first and last. Every receipt also gives both norms and the residual on
every analysis segment, including empty segments.

The independent historical reference is the `baseline.onfly_vs_pyresponse`
measurement in each direct-branch `docs/direct_stft/catalogue-fac6446c/row-NN.jsonl`.
The integration driver verifies the catalogue parameters, production settings,
orbit, clock, grid and noise setup and records the SHA-256 of that source record.

The independently tested optional production-clock merger replay has its own
[validation records](../response_parity/production_merger). This catalogue measures
the default full-grid on-the-fly waveform at the pinned revision.

## Reproduction

Use an interpreter importing the indicated integration checkout, its CPU extension,
BBHx, and the Phentax checkout. Set `MOJITO_DATA_PATH` to the Mojito-light root,
`JAX_PLATFORMS=cpu` and `JAX_ENABLE_X64=true`. On the acceptance machine, prefix
each waveform process with `python3 "$WAVEFORM_LOCK_RUNNER"`. The recorded native
CPU binary SHA-256 is `17e4cb3273377ed623a545a105377919f7798e705731665b6a105c0254006aa6`.
The Phentax checkout was `a0e6587b035b07b46df6ef4ddd02a69ddfab8a88`. NumPy was
2.4.6 and JAX and jaxlib were 0.8.3. All results are measured on CPU.

For one source, supply a fresh output filename and that source's record from the
direct-branch catalogue. At the before revision `4b9b2b4977c7a1085f7c794906eb1f1ecf9b5787`
the driver omitted the on-the-fly buffer argument, reproducing the historical
selector. At the after revision `4d145794c2f6ba7a83f6fe91effa4af3580a86bb`
the driver passes the configured 15000 s buffer and uses the public detector
refinement over a half-width of 120 total-mass times plus the TDI buffer around merger.

```sh
python3 "$WAVEFORM_LOCK_RUNNER" python scripts/validation/mbh_response_parity.py \
    --index 19 --direct-record "$DIRECT_CATALOGUE/row-19.jsonl" --out before-19.jsonl
# In the after checkout
python3 "$WAVEFORM_LOCK_RUNNER" python scripts/validation/mbh_response_parity.py \
    --index 19 --direct-record "$DIRECT_CATALOGUE/row-19.jsonl" --out after-19.jsonl \
    --onfly-buffer production --include-10x --reference-cache reference-19.npz
python3 "$WAVEFORM_LOCK_RUNNER" python scripts/validation/mbh_response_injection.py \
    --waveform-cache reference-19.npz --injection-cache "$BRICK_CACHE/response-19.npz" \
    --out injection-19.jsonl
```

The injection cache comes from `scripts/validation/mbh_response_prehistory.py`
and contains the filtered single-source L1 injection and its independent
production control. The join requires equal grid labels, shapes and exact
complex production pixels before evaluating either waveform against the injection.
The injection receipts contain both waveform pixel hashes and the injection pixel hash.

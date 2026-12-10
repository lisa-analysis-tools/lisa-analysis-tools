# Mojito MBHB catalogue at Run 2 depth 1

## Catalogue result

Both the array and native family samplers passed on **20/20 sources**
(indices 0–19, 40 comparisons). The largest relative segment L2 across all
gated comparisons was `2.7557335e-5` on source 14, below `1e-4`. Across
the catalogue, the largest native-to-array direct weighted difference was
`2.29e-12`.

### Direct versus on-the-fly weighted residuals above 0.1

**Sources 7, 10 and 13** exceeded `0.1` in the noise-weighted diagnostic.
Both samplers gave the values shown to the printed precision. The last two
columns give independent results against the full-cadence array transform
of the same tracks. Segment indices start at zero.

| Source | Direct vs on-the-fly | Worst segment | Weighted error in segment | Direct vs same-track dense | Same-track segment and weighted error |
|---:|---:|---:|---:|---:|---:|
| 7 | 4.3907017 | 34 | 4.3907016 | 4.3907016 | 34, 4.3907016 |
| 10 | 1.4181260 | 34 | 1.4181259 | 1.4181260 | 34, 1.4181259 |
| 13 | 0.21357376 | 34 | 0.21357369 | 0.21357376 | 34, 0.21357369 |

The worst weighted segment against both on-the-fly and same-track dense was
segment 34 of source 7. Against pyResponse, the worst weighted segment was
segment 27 of source 19 (`832.98599`). On that source, the direct-to-pyResponse
total was `833.32619`, the on-the-fly-to-pyResponse total was `833.32575`,
and direct-to-on-the-fly was `0.018562873`.

The [CSV](summary.csv) gives every total and worst weighted segment, the original
pass/fail decision and the input record for each sampler. Ohm's independent
[tighter-tolerance measurements](../weighted-fac6446c.md) use the three sources
selected by the diagnostic.

## Measurement

The requested catalogue setting uses a direct tolerance of `1e-4`, maximum
depth 1, workspace limit 262144 member-sample pairs and Phenom coarse-graining
scale 12. Each source uses its Run 2 source window with 5 s samples, contiguous
one-day Tukey segments and retained bins 9 through 8639. The source record in
each JSONL gives its actual observation epoch, noise settings and parameters.

The weighted errors are `sqrt(<direct - reference | direct - reference>)`
over the retained XYZ pixels with the segment-resolved inverse covariance. The
on-the-fly versus pyResponse column measures the difference between the two
reference waveforms at the same parameters.

The driver scores both the public adapter and the frozen-track transform. It
requires worst live-segment relative L2 at or below `1e-4` against the full-cadence
array transform of the same tracks, and for the adapter against the on-the-fly
waveform. The native sampler also has to match the array direct adapter and
core under that gate. Every checked comparison requires exact zeros on empty
segments. The pyResponse weighted residual is a separately reported measurement.

## Provenance

All 20 rows ran in separate CPU processes from a clean checkout of
`fac6446c62ba844099aac1eaefebd202183c77eb`. Each process took the shared waveform
lock and evaluated the array and native direct samplers with an array dense oracle.
The local native family binding came from `e649de25`, with SHA-256
`d82be9fdd02702c1e00fe3e4bdabbd1db0cbbc9286fd187f5b1fb951280066bc`.
The Phentax checkout was `a0e6587b035b07b46df6ef4ddd02a69ddfab8a88`.
The driver measured one synchronized warmup and one repeat.

The Git tree of `src/lisatools/direct_stft` was
`590f665a8b215fea11f5ac888ccb2cd83fb80e46`. The driver blob was
`7c950806e2e29c1be1756bb14bf7c66d2be1f437`. Each row has its own new
array and native measurements from this snapshot. The earlier
[source-1 control](../catalogue-c6d14f97/README.md),
[source-0 control](../catalogue-01983121/README.md), and separate
18-case depth scan retain their own provenance.

The native source tree `src/lisatools/cutils` has the same Git tree hash,
`6323a19338b67cf1c6194d3df8a3f25cfc673d2a`, at the local binary build
commit and the catalogue commit. At the later branch commit
`6bda668625f21af2c087041026ca7daaf87b5428`, the direct implementation
tree and catalogue driver still have the hashes above. That revision changes
the separate cache benchmark CLI, its test, docs and archived records.

At public-docstring revision `329f1885`, the affected numerical Python files
had identical executable ASTs to the pinned source. SHA-256 values below are
over the Python 3.12 `ast.dump` with location attributes omitted after removing
module, class and function docstrings at both revisions.

| File | Normalized AST SHA-256 at both revisions |
| --- | --- |
| `src/lisatools/direct_stft/stft.py` | `4e17cc3c8a353f9df63684f78a009776c5f35c81d3cc033c65a89343a9a2227b` |
| `src/lisatools/sources/bbh/direct_stft.py` | `7accc00959525074304bd73764317acdb974dfdd1f7120454c967a24b68f3f4b` |

To reproduce a fresh row, use the pinned checkout with the native CPU extension,
BBHx and Phentax on the import path and `MOJITO_DATA_PATH` set. On the shared
validation host, run the following command separately for each desired index.

```sh
python3 /private/tmp/lat-waveform-acceptance.Ljbc6h/serial_waveform.py \
    uv run --no-sync python scripts/mbh/direct_stft_run2.py \
    --backend cpu --rows 1 --depths 1 --tols 1e-4 --max-pairs 262144 \
    --family-backend array native --scale 12 --repeat 1 --out /tmp/mbhb-row01.jsonl
```

# MBHB inspiral response clock

This extends the [row 19 output-fit study](../row19-output-fit.md) to finite parameter changes and a second binary. Each comparison uses the configured Run 2 XYZ grid, the full convolved inverse-noise matrix and both models' own support. The error is the square root of the noise-weighted squared difference on all 47 days. No time, amplitude or phase adjustment is fitted.

The reference error compares the two waveforms. The 1× and 10× errors compare their changes from their own references. The offsets are the two archived S2 random-0 draws at those scales. They have different directions. Comparing the resulting waveforms at just the proposal would miss changes in how the numerical error correlates with the reference.

## All 20 catalogue sources

On the complete days before the merger, the local clock has the lower error on all 20 sources at the reference and at both proposal scales. The median change error before the merger falls from 0.0192 to 0.00052 at 1× and from 0.0216 to 0.0019 at 10×. The worst source is 19 in both cases: 0.486 to 0.0035 at 1× and 0.502 to 0.032 at 10×. At the reference, the median error before the merger falls from 0.0179 to 0.0045.

The merger days do not depend on the clock at the reference or at 10×. The median local/ordinary ratio of merger-day errors is 0.995 at the reference and 0.997 at 10×. The largest merger-day error is 14.01 for both clocks, on source 3 at the reference. These errors come from the default merger response. The ordinary-clock run with the bounded production-cadence merger in [production_merger](../production_merger/README.md) scores 0.0065 on the same source and point. At 1×, the merger-day change errors are small for most sources: the median is 0.0090 (ordinary) and 0.0013 (local). The local clock lowers them on 17 of 20 sources. The largest, on source 0, is 0.12 for both clocks.

The full 47-day score mixes the two effects. The local clock gives the lower full error on 14, 18 and 13 of 20 sources at the reference, 1× and 10×, respectively. Where it does not, the merger days carry at least 97% of the local clock's squared error. The local error is then higher by at most 4.3% at the reference (source 9), 9.8% at 1× (source 5) and 28% at 10× (source 10: 0.115 / 0.148).

`python3 scripts/validation/response_parity/mbhb_output_audit.py scripts/validation/response_parity/mbhb_output_results` passes and prints the full-score table below. Each cell gives ordinary / local error. The reference column compares the waveforms with production. The proposal columns compare changes from each clock's own reference.

| Source | Reference | 1× change | 10× change |
|---:|---:|---:|---:|
| 0 | 1.753 / 1.7535 | 0.12156 / 0.12151 | 0.43114 / 0.43203 |
| 1 | 6.1334 / 6.1371 | 0.081917 / 0.079035 | 3.2885 / 3.2882 |
| 2 | 7.126 / 7.1195 | 0.010771 / 0.0037977 | 0.081965 / 0.082275 |
| 3 | 14.013 / 14.014 | 0.026878 / 0.027431 | 3.7282 / 3.7289 |
| 4 | 6.7101 / 6.7084 | 0.029058 / 0.027013 | 0.30445 / 0.30724 |
| 5 | 3.652 / 3.6513 | 0.0066996 / 0.0073575 | 0.28033 / 0.28123 |
| 6 | 1.2755 / 1.2756 | 0.0053476 / 0.0013962 | 0.31655 / 0.31477 |
| 7 | 0.96329 / 0.96121 | 0.020009 / 0.0033843 | 0.023028 / 0.0018269 |
| 8 | 0.3344 / 0.32989 | 0.01304 / 0.00043911 | 0.035508 / 0.036403 |
| 9 | 0.029176 / 0.030425 | 0.023253 / 0.0024274 | 0.11041 / 0.10983 |
| 10 | 2.7545 / 2.7232 | 0.031895 / 0.022411 | 0.11536 / 0.14769 |
| 11 | 0.040378 / 0.0342 | 0.023291 / 0.00054666 | 0.025972 / 0.0011184 |
| 12 | 0.041213 / 0.041628 | 0.0089793 / 0.0013034 | 0.014634 / 0.012353 |
| 13 | 0.04635 / 0.023719 | 0.046054 / 0.0011547 | 0.050703 / 0.0062095 |
| 14 | 0.070643 / 0.039882 | 0.060667 / 0.0010369 | 0.091975 / 0.040765 |
| 15 | 0.025013 / 0.015303 | 0.021879 / 0.00057897 | 0.028963 / 0.010797 |
| 16 | 0.068578 / 0.066078 | 0.022817 / 0.00075859 | 0.049002 / 0.041392 |
| 17 | 0.11419 / 0.025571 | 0.12468 / 0.0020994 | 0.15583 / 0.0031678 |
| 18 | 0.058818 / 0.038876 | 0.046188 / 0.00096138 | 0.061481 / 0.021086 |
| 19 | 0.5641 / 0.36261 | 0.49383 / 0.0035474 | 0.5167 / 0.034665 |
| Median | 0.4492 / 0.3463 | 0.02508 / 0.002263 | 0.1012 / 0.04108 |
| Maximum (source) | 14.013 (3) / 14.014 (3) | 0.4938 (19) / 0.1215 (0) | 3.728 (3) / 3.729 (3) |
| Local lower | 14/20 | 18/20 | 13/20 |

The same errors split into complete days before the earlier of the reference and proposal merger days ("before"), and the merger days themselves. Each cell gives ordinary / local error. Every source and point has its detector merger on day index 34 (of 0–46).

| Source | Before: reference | Before: 1× change | Before: 10× change | Merger days: reference | Merger days: 1× change | Merger days: 10× change |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.003879 / 0.002593 | 0.003207 / 0.0001678 | 0.003627 / 0.0005424 | 1.753 / 1.754 | 0.1215 / 0.1215 | 0.4311 / 0.432 |
| 1 | 0.007378 / 0.003474 | 0.008141 / 0.0001968 | 0.009626 / 0.0008017 | 6.133 / 6.137 | 0.08151 / 0.07903 | 3.288 / 3.288 |
| 2 | 0.00532 / 0.003109 | 0.005128 / 0.0002628 | 0.005629 / 0.001025 | 7.126 / 7.12 | 0.009471 / 0.003789 | 0.08177 / 0.08227 |
| 3 | 0.006192 / 0.001317 | 0.005835 / 0.0002974 | 0.008956 / 0.000774 | 14.01 / 14.01 | 0.02624 / 0.02743 | 3.728 / 3.729 |
| 4 | 0.007454 / 0.003455 | 0.007075 / 0.0003637 | 0.008609 / 0.00133 | 6.71 / 6.708 | 0.02818 / 0.02701 | 0.3043 / 0.3072 |
| 5 | 0.002266 / 0.001662 | 0.002071 / 9.35e-05 | 0.002296 / 0.0007116 | 3.652 / 3.651 | 0.006371 / 0.007357 | 0.2803 / 0.2812 |
| 6 | 0.004071 / 0.001656 | 0.005052 / 0.0001255 | 0.005643 / 0.0009259 | 1.275 / 1.276 | 0.001752 / 0.001391 | 0.3165 / 0.3148 |
| 7 | 0.01687 / 0.006166 | 0.01808 / 0.0007945 | 0.01922 / 0.001784 | 0.9631 / 0.9612 | 0.008564 / 0.00329 | 0.01269 / 0.0003943 |
| 8 | 0.01347 / 0.004098 | 0.01194 / 0.0003097 | 0.01437 / 0.000754 | 0.3341 / 0.3299 | 0.00525 / 0.0003113 | 0.03247 / 0.03639 |
| 9 | 0.01903 / 0.004809 | 0.02024 / 0.001054 | 0.025 / 0.002655 | 0.02212 / 0.03004 | 0.01144 / 0.002187 | 0.1075 / 0.1098 |
| 10 | 0.02527 / 0.00808 | 0.02769 / 0.001188 | 0.02968 / 0.002117 | 2.754 / 2.723 | 0.01582 / 0.02238 | 0.1115 / 0.1477 |
| 11 | 0.01933 / 0.002548 | 0.02244 / 0.0004998 | 0.02473 / 0.00108 | 0.03545 / 0.0341 | 0.006247 / 0.0002214 | 0.00794 / 0.0002908 |
| 12 | 0.00674 / 0.001514 | 0.008174 / 0.0003637 | 0.00976 / 0.002006 | 0.04066 / 0.0416 | 0.003717 / 0.001252 | 0.0109 / 0.01219 |
| 13 | 0.03649 / 0.007922 | 0.04528 / 0.001133 | 0.04931 / 0.003551 | 0.02858 / 0.02236 | 0.008424 / 0.0002248 | 0.01182 / 0.005094 |
| 14 | 0.05919 / 0.02049 | 0.05434 / 0.0009272 | 0.07823 / 0.005248 | 0.03856 / 0.03422 | 0.02697 / 0.0004642 | 0.04836 / 0.04043 |
| 15 | 0.02252 / 0.012 | 0.0205 / 0.0005468 | 0.02678 / 0.005673 | 0.01088 / 0.009495 | 0.00765 / 0.0001902 | 0.01104 / 0.009186 |
| 16 | 0.01979 / 0.01138 | 0.02128 / 0.0007332 | 0.02391 / 0.009817 | 0.06566 / 0.06509 | 0.00823 / 0.0001945 | 0.04277 / 0.04021 |
| 17 | 0.1076 / 0.02021 | 0.1164 / 0.002083 | 0.1517 / 0.002773 | 0.03836 / 0.01566 | 0.04476 / 0.0002577 | 0.03549 / 0.001532 |
| 18 | 0.05432 / 0.03462 | 0.04544 / 0.0009589 | 0.06085 / 0.01987 | 0.02256 / 0.01769 | 0.008303 / 6.839e-05 | 0.008758 / 0.007064 |
| 19 | 0.5414 / 0.3373 | 0.4861 / 0.003543 | 0.5023 / 0.03198 | 0.1585 / 0.1332 | 0.08728 / 0.000178 | 0.121 / 0.01337 |
| Median | 0.0179 / 0.00445 | 0.0192 / 0.000523 | 0.0216 / 0.00189 | 0.246 / 0.232 | 0.00902 / 0.00132 | 0.0651 / 0.0403 |
| Maximum (source) | 0.541 (19) / 0.337 (19) | 0.486 (19) / 0.00354 (19) | 0.502 (19) / 0.0320 (19) | 14.01 (3) / 14.01 (3) | 0.122 (0) / 0.122 (0) | 3.728 (3) / 3.729 (3) |
| Local lower | 20/20 | 20/20 | 20/20 | 14/20 | 17/20 | 11/20 |
| Median local/ordinary | 0.386 | 0.031 | 0.100 | 0.995 | 0.264 | 0.997 |

### Provenance

The receipts are `catalogue/row-00.jsonl` to `catalogue/row-19.jsonl`. Rows 0–16 and 18 ran on the CPU native module with SHA-256 `5f4198b3…`, the integration `.venv` build before its December rebuild. Rows 17 and 19 were produced separately on native module `73d16c76…`. To connect the two, row 19 was rerun on `5f4198b3…`. Every digest (production, local, bounded-local and ordinary pixels, and the parameter vector) and every error value matched the committed row 19 receipt bit for bit at all three points. Rows 17 and 19 read the frozen production pixels from the reference cache at the reference point (`production_cached: true`). Every other point, including the row 19 rerun's reference, recomputed production. The driver checked each production pixel digest against the archived survey before scoring. The integration commits recorded in the receipts range from `c7ea7bb6` to `07b3cc1e`. The five loaded response and waveform modules have the same SHA-256 digests in all 20 receipts. Waveforms came from Phentax `a0e6587b`. Each source ran in its own CPU process with `JAX_PLATFORMS=cpu` and `JAX_ENABLE_X64=true`. `PYTHONPATH` contained the BBHx overlay and the Phentax `src` directory, and `MOJITO_DATA_PATH` pointed at the 2.5-second Mojito light data. A source took 26–69 s, and the peak RSS was 7.2 GB, on row 17.

## Combined: local clock with the bounded merger

The local clock combined with the bounded production-cadence merger (variant d) has the lowest full error of the four variants on every source at all three points. Its median error is 0.0047 at the reference, 0.00052 for the 1× change and 0.0019 for the 10× change. The largest values are all on source 19: 0.342, 0.0034 and 0.032. Source 19 at the reference is the only value above 0.1. No source exceeds 0.1 in either proposal change.

2026-12-11: variant d is now the constructor default of `PhenomTHMTDIOnFlyWaveform` (`merger_response="production"` with `response_epoch="merger_day"`, the day boundary nearest each row's merger); in this note "the default merger" still means the earlier default, `merger_response="onfly"`.

Each of the two options removes one part of the error, and neither removes the other part:

- The bounded merger removes the merger-day error. With the default merger, the merger days alone exceed 0.1 at the reference on 11 sources with either clock. The largest error is 14.01, on source 3.
- The local clock removes the inspiral error before the merger. With the ordinary clock, sources 17 and 19 exceed 0.1 at all three points with either merger option.

The four variants are compared with the same independent production pixels, at the same three parameter points, with the same weights:

- **a**, ordinary clock with the default merger: the frozen ordinary comparisons carried in `catalogue/`.
- **b**, local clock with the default merger: the step-2 receipts in `catalogue/`.
- **c**, ordinary clock with the bounded merger: [`../production_merger/row-NN.jsonl`](../production_merger/README.md), measured at `cf8d775f`.
- **d**, local clock with the bounded merger: `combined/row-NN.jsonl`.

Full 47-day error. Each cell gives a / b / c / d. The reference compares the waveforms with production. The proposal columns compare changes from each variant's own reference.

| Source | Reference | 1× change | 10× change |
|---:|---:|---:|---:|
| 0 | 1.75 / 1.75 / 0.0043 / 0.00274 | 0.122 / 0.122 / 0.00343 / 0.000168 | 0.431 / 0.432 / 0.00389 / 0.000543 |
| 1 | 6.13 / 6.14 / 0.00858 / 0.00373 | 0.0819 / 0.079 / 0.00839 / 0.000199 | 3.29 / 3.29 / 0.0105 / 0.000826 |
| 2 | 7.13 / 7.12 / 0.00573 / 0.00352 | 0.0108 / 0.0038 / 0.00552 / 0.000269 | 0.082 / 0.0823 / 0.00582 / 0.00102 |
| 3 | 14.0 / 14.0 / 0.00655 / 0.00132 | 0.0269 / 0.0274 / 0.00611 / 0.0003 | 3.73 / 3.73 / 0.00922 / 0.000777 |
| 4 | 6.71 / 6.71 / 0.00866 / 0.00363 | 0.0291 / 0.027 / 0.00747 / 0.000366 | 0.304 / 0.307 / 0.00912 / 0.00133 |
| 5 | 3.65 / 3.65 / 0.00248 / 0.00195 | 0.0067 / 0.00736 / 0.00214 / 9.43e-05 | 0.28 / 0.281 / 0.0025 / 0.000714 |
| 6 | 1.28 / 1.28 / 0.00425 / 0.00184 | 0.00535 / 0.0014 / 0.00521 / 0.000126 | 0.317 / 0.315 / 0.00584 / 0.000927 |
| 7 | 0.963 / 0.961 / 0.0179 / 0.00779 | 0.02 / 0.00338 / 0.0186 / 0.000796 | 0.023 / 0.00183 / 0.0216 / 0.00178 |
| 8 | 0.334 / 0.33 / 0.014 / 0.00441 | 0.013 / 0.000439 / 0.0134 / 0.000314 | 0.0355 / 0.0364 / 0.0153 / 0.000755 |
| 9 | 0.0292 / 0.0304 / 0.0208 / 0.00503 | 0.0233 / 0.00243 / 0.021 / 0.00105 | 0.11 / 0.11 / 0.026 / 0.00266 |
| 10 | 2.75 / 2.72 / 0.0262 / 0.00873 | 0.0319 / 0.0224 / 0.0294 / 0.0012 | 0.115 / 0.148 / 0.0309 / 0.00213 |
| 11 | 0.0404 / 0.0342 / 0.0195 / 0.00279 | 0.0233 / 0.000547 / 0.0229 / 0.000502 | 0.026 / 0.00112 / 0.025 / 0.00108 |
| 12 | 0.0412 / 0.0416 / 0.00688 / 0.00154 | 0.00898 / 0.0013 / 0.00829 / 0.000364 | 0.0146 / 0.0124 / 0.00998 / 0.00201 |
| 13 | 0.0464 / 0.0237 / 0.0369 / 0.00797 | 0.0461 / 0.00115 / 0.0454 / 0.00113 | 0.0507 / 0.00621 / 0.0497 / 0.00355 |
| 14 | 0.0706 / 0.0399 / 0.0609 / 0.0247 | 0.0607 / 0.00104 / 0.0545 / 0.000928 | 0.092 / 0.0408 / 0.0784 / 0.00527 |
| 15 | 0.025 / 0.0153 / 0.0226 / 0.0122 | 0.0219 / 0.000579 / 0.0205 / 0.000547 | 0.029 / 0.0108 / 0.0268 / 0.00567 |
| 16 | 0.0686 / 0.0661 / 0.0199 / 0.0116 | 0.0228 / 0.000759 / 0.0213 / 0.000733 | 0.049 / 0.0414 / 0.0239 / 0.00982 |
| 17 | 0.114 / 0.0256 / 0.107 / 0.0203 | 0.125 / 0.0021 / 0.116 / 0.00208 | 0.156 / 0.00317 / 0.152 / 0.00277 |
| 18 | 0.0588 / 0.0389 / 0.0534 / 0.0353 | 0.0462 / 0.000961 / 0.0448 / 0.000955 | 0.0615 / 0.0211 / 0.0607 / 0.0196 |
| 19 | 0.564 / 0.363 / 0.531 / 0.342 | 0.494 / 0.00355 / 0.472 / 0.00343 | 0.517 / 0.0347 / 0.493 / 0.0315 |
| Median | 0.449 / 0.346 / 0.0187 / 0.00472 | 0.0251 / 0.00226 / 0.0196 / 0.000525 | 0.101 / 0.0411 / 0.0227 / 0.0019 |
| Maximum (source) | 14.0 (3) / 14.0 (3) / 0.531 (19) / 0.342 (19) | 0.494 (19) / 0.122 (0) / 0.472 (19) / 0.00343 (19) | 3.73 (3) / 3.73 (3) / 0.493 (19) / 0.0315 (19) |
| Sources above 0.1 | 12 / 11 / 2 / 1 | 3 / 1 / 2 / 0 | 10 / 8 / 2 / 0 |

Sources above 0.1 on the full score:

| Variant | Reference | 1× change | 10× change |
|---|---|---|---|
| a | 0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 17, 19 | 0, 17, 19 | 0, 1, 3, 4, 5, 6, 9, 10, 17, 19 |
| b | 0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 19 | 0 | 0, 1, 3, 4, 5, 6, 9, 10 |
| c | 17, 19 | 17, 19 | 17, 19 |
| d | 19 | none | none |

### Where the remaining error sits

In variant d, most of the remaining squared error falls on the complete days before the merger, on every source and point. The share is at least 63% at the reference (median 87%) and at least 94% for both proposal changes (medians 99.4% and 99.8%). Source 19's reference error of 0.342 splits into 0.316 before the merger and 0.132 on the merger day. The before-merger part is close to variant b's 0.337. The output-fit table below shows the local clock's source 19 reference error against production falling as the output-knot density rises, from 0.363 at density 1 to 0.215 at density 8.

Each cell gives the median, then the maximum with its source in parentheses, then the sources above 0.1.

| Point | Days | a | b | c | d |
|---|---|---|---|---|---|
| Reference | before merger | 0.0179; 0.541 (19); 17, 19 | 0.00445; 0.337 (19); 19 | 0.0179; 0.515 (19); 17, 19 | 0.00445; 0.316 (19); 19 |
| Reference | merger days | 0.246; 14.0 (3); 0–8, 10, 19 | 0.232; 14.0 (3); 0–8, 10, 19 | 0.00327; 0.132 (19); 19 | 0.00156; 0.132 (19); 19 |
| 1× change | before merger | 0.0192; 0.486 (19); 17, 19 | 0.000523; 0.00354 (19); none | 0.0192; 0.472 (19); 17, 19 | 0.000523; 0.00343 (19); none |
| 1× change | merger days | 0.00902; 0.122 (0); 0 | 0.00132; 0.122 (0); 0 | 0.00192; 0.00998 (10); none | 3.61e-05; 0.000191 (10); none |
| 10× change | before merger | 0.0216; 0.502 (19); 17, 19 | 0.00189; 0.032 (19); none | 0.0216; 0.493 (19); 17, 19 | 0.00189; 0.0315 (19); none |
| 10× change | merger days | 0.0651; 3.73 (3); 0, 1, 3–6, 9, 10, 19 | 0.0403; 3.73 (3); 0, 1, 3–6, 9, 10 | 0.00215; 0.00977 (7); none | 7.3e-05; 0.0017 (19); none |

With the bounded merger, the local clock also lowers the merger-day error on 17 of 20 sources at the reference and 18 of 20 at both proposal scales. For example, source 3's reference merger-day error falls from 0.0021 (c) to 0.00012 (d). On sources 18 and 19, the merger-day errors of c and d differ by less than one part in 10¹¹ at all three points. On sources 0–15, the merger option changes the before-merger errors by less than 0.008%. On sources 16–19, the bounded merger also changes the last complete day before the merger (day index 33), which shifts their before-merger errors slightly. For example, on source 19 at the reference they fall from 0.541 to 0.515 (ordinary) and from 0.337 to 0.316 (local).

### Checks and provenance

`python3 scripts/validation/response_parity/mbhb_output_audit.py scripts/validation/response_parity/mbhb_output_results --combined` passes. For each of the 20 rows, it checks the parameter and production digests at all three points against both `../production_merger/row-NN.jsonl` and the step-2 receipt. It also checks that the frozen ordinary values and merger days are unchanged. It splits c by day from the per-day errors in the production_merger receipts, after checking that they add up to the stored full error.

The combined receipts ran on the rebuilt CPU native module `720139e9…` at integration commit `68716025`, with the `--bounded-all` driver option added in the next commit. The rebuild did not change either local-clock path. The local-clock pixel digests and errors equal the step-2 receipts at all 60 points. Those receipts were made on `5f4198b3…` (rows 0–16 and 18) and `73d16c76…` (rows 17 and 19). On rows 17 and 19, the bounded local-clock pixel digests equal the step-2 values at all three points. All 20 runs read the reference production from the frozen reference cache. The driver checked the cached grid, weights, source row, direct record and frozen ordinary digest. Production at 1× and 10× was recomputed and matched the archived survey digests.

Variant c comes from `cf8d775f`. The merger code has since gained the crop anchoring of `e0371f04`, the array and JAX receivers of `f85ebfb8` and the local epoch of `f5d43a9b`. The crop-clock audit in `../production_merger` shows identical labels for `e0371f04`. The identical merger-day errors of c and d on sources 18 and 19 are consistent with an unchanged patch result. The bounded merger was not rerun with the ordinary clock at the current revision.

The environment matches step 2. One source per process took 40–118 s inside the driver and 45–124 s end to end. The full sequential pass took about 28 minutes, and the peak RSS was 7.07 GB, on source 11. On rows 0–16 and 18, the driver times are 13–53 s longer than in step 2, even though step 2 recomputed the reference production that these runs read from the cache.

Replay one source per process with a fresh output file, then audit:

```sh
mbhb_output_catalogue.py --index N --bounded-all --reference-cache DIR --out combined/row-NN.jsonl
python3 scripts/validation/response_parity/mbhb_output_audit.py RESULTS --combined
```

## Controls

The ordinary and local delayed responses receive the same signed Phenom modes, physical output knots, detector labels and support at each parameter point. The local calculation subtracts one fixed origin from the padded input knots, detector queries and the spacecraft and link-time table origins. Both clocks fit the output against the original absolute knot labels. Each waveform instance uses the day nearest its catalogue **reference** merger for its entire series. A proposal that crosses midnight still uses that instance's configured origin.

The directly sampled control evaluates delayed TDI at every supported 5-second detector tick before applying the same STFT. It shares the fitted model's input modes and internal clock. Independent production uses the full configured Phenom polarization generator and discrete pyResponseTDI receiver. Each density run keeps all intrinsic knots and the standard merger refinement. Factor (k) inserts (k-1) equally spaced points in each original output interval longer than (10k) seconds. The oversampling grid declares that it retains all input knots, so the guard for *thinned* onset grids cannot discard new points. This explains the small difference from the earlier density sweep at factors above one.

The receipts include full errors, errors on complete days before the earliest of the reference/proposal detector merger days, and errors on the merger days themselves. This isolates the inspiral while preserving the original full-band, full-support score.

## Matched output fits

Each cell gives ordinary / local noise-weighted error. Proposal columns compare changes from each clock’s own reference.

| Source | Density | Reference knots including anchors | Fit vs sampled at reference | Fit vs production at reference | 1× change vs sampled | 1× change vs production | 10× change vs sampled | 10× change vs production |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 19 | 1 | 7,745 | 0.54937 / 0.33925 | 0.56410 / 0.36261 | 0.49064 / 0.00353 | 0.49383 / 0.00355 | 0.50489 / 0.03201 | 0.51670 / 0.03467 |
| 19 | 2 | 9,378 | 0.39424 / 0.26909 | 0.41806 / 0.29831 | 0.36011 / 0.00223 | 0.36536 / 0.00223 | 0.38789 / 0.02231 | 0.39981 / 0.02591 |
| 19 | 4 | 12,644 | 0.29803 / 0.23755 | 0.32795 / 0.27484 | 0.26446 / 0.00157 | 0.26941 / 0.00158 | 0.27831 / 0.01644 | 0.29716 / 0.02107 |
| 19 | 8 | 12,106 | 0.23106 / 0.16971 | 0.27118 / 0.21526 | 0.19362 / 0.00115 | 0.20520 / 0.00116 | 0.19648 / 0.01384 | 0.22811 / 0.01909 |
| 17 | 1 | 7,675 | 0.11374 / 0.02077 | 0.11419 / 0.02557 | 0.12138 / 0.00209 | 0.12468 / 0.00210 | 0.15703 / 0.00278 | 0.15583 / 0.00317 |
| 17 | 2 | 12,365 | 0.08089 / 0.01300 | 0.08243 / 0.01913 | 0.08925 / 0.00163 | 0.09314 / 0.00166 | 0.10481 / 0.00218 | 0.10529 / 0.00269 |
| 17 | 4 | 18,475 | 0.05530 / 0.01148 | 0.05837 / 0.01744 | 0.05976 / 0.00126 | 0.06759 / 0.00130 | 0.07201 / 0.00161 | 0.07625 / 0.00222 |
| 17 | 8 | 32,770 | 0.04046 / 0.00754 | 0.04537 / 0.01573 | 0.04915 / 0.00085 | 0.05747 / 0.00087 | 0.05062 / 0.00119 | 0.05646 / 0.00196 |

At native density, the row 19 pre-merger change errors at 1× and 10× are 0.48605 / 0.00354 and 0.50233 / 0.03198 (ordinary / local). Row 17 gives 0.11636 / 0.00208 and 0.15173 / 0.00277. These improvements survive removing the entire merger day.

| Direct samples vs production | Reference | 1× change | 10× change |
|---|---:|---:|---:|
| 19, ordinary / local | 0.15259 / 0.13342 | 0.08812 / 0.00030 | 0.11573 / 0.01317 |
| 17, ordinary / local | 0.02454 / 0.01412 | 0.02844 / 0.00031 | 0.03315 / 0.00161 |

The two diagnostic processes took 306.05 s (19) and 916.18 s (17), with peak RSS of 2,581,364,736 and 6,081,396,736 bytes, respectively. These times include independent production, per-tick controls, every density and weight setup.

## Replay

From the integration checkout, use the Run 2 CPU environment and the shared waveform process lock for every invocation. Use a fresh output file for each source.

- Run `scripts/validation/response_parity/mbhb_output_changes.py --index 19 --out row-19.jsonl` and repeat for 17. This crosses both clocks with four output densities. The driver records SHA-256 digests of the intrinsic arrays, absolute knot labels, full detector grid and production pixels.
- Run `scripts/validation/response_parity/mbhb_output_catalogue.py --index N --reference-cache DIR --out catalogue/row-NN.jsonl` for the public constructor, original density and the three physical parameter points. The optional cache directory contains the frozen `response-N.npz` reference arrays. The driver verifies each reference's pixels and weights and every production proposal against the separate archived survey. The frozen ordinary comparisons supply the baseline across the catalogue.
- Run `python3 scripts/validation/response_parity/mbhb_output_audit.py RESULTS` to check all 20 receipts. It also checks the native-density public pixels for 17 and 19 against the independently instrumented diagnostic at all three parameter points.
- Run the defaults spot check below for 19 and repeat for 17. `DIRECT` is the checkout of the direct-STFT branch (the script's default records directory is `.claude/worktrees/mbh-direct-stft/docs/direct_stft/catalogue-fac6446c`), and `MOJITO_DATA_PATH` points at the 2.5-second Mojito light data:

  ```sh
  MOJITO_DATA_PATH=/Volumes/as_storage/mojito/mojito_light_2p5s JAX_PLATFORMS=cpu JAX_ENABLE_X64=true \
    python scripts/validation/response_parity/mbhb_default_spotcheck.py --index 19 \
    --records DIRECT/docs/direct_stft/catalogue-fac6446c \
    --frozen scripts/validation/response_parity/mbhb_output_results/combined/row-19.jsonl \
    --out scripts/validation/response_parity/mbhb_output_results/defaults/row-19.jsonl
  ```

## Defaults spot check

`PhenomTHMTDIOnFlyWaveform` now defaults to the bounded merger (`merger_response="production"`, `merger_backend="array"`, order 20) and the merger-day clock (`response_epoch="merger_day"`). `scripts/validation/response_parity/mbhb_default_spotcheck.py` (command under Replay) rebuilds each row's waveform from its kwargs with those four settings (`merger_response`, `merger_backend`, `merger_order`, `response_epoch`) dropped, so the defaults apply. It compares the pixels with the frozen bounded-local receipts at the reference and the 1× and 10× proposals. The pinned check fixes the default waveform to the frozen origin (`with_response_epoch`) and must match at every scale. The default check leaves the clock on each proposal's own merger day and must match at the reference and wherever that day's origin is the frozen one. Elsewhere the script records the weighted difference between the two clocks instead of checking it. In both rows, every proposal's own origin is the reference's, so every check applied and no difference was recorded.

| Row | Origin (s) | Reference | 1× | 10× | Pinned / default | Wall time, peak RSS |
|---|---:|---|---|---|---|---|
| 19 | 132796800 | `95458660` | `31dc2c7c` | `0d6e07ee` | equal / equal at all three | 36.1 s, 2,723,971,072 B |
| 17 | 148348800 | `eb331e54` | `239ad1c3` | `c6b29a2f` | equal / equal at all three | 40.9 s, 5,703,696,384 B (receipt: 5,495,685,120 B) |

Both runs exited with status 0 (`passed: true`) at head `583517e7`, with `binary_sha256` `720139e9…`, the same binary as the frozen receipts. The digests above are the bounded-local pixel digests of `combined/` and are matched in full. The wall time and peak RSS come from `/usr/bin/time -l`. The receipts' `peak_rss_bytes` is the script's in-process `ru_maxrss`: equal to the `time -l` value on row 19, 5,495,685,120 B on row 17.

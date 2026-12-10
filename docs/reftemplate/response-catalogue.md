# Paired Run 2 response measurements

Each row uses the source's physical time and phase and XYZ noise weighting on its
full catalogue window. The production waveform is regular PhenomTHM or FEW through
pyResponseTDI. The second waveform uses the on-the-fly response. Both share the
orbit, 5 s grid, 1-day Tukey window, band, and window-convolved instrument weights.
MBHB windows span 47 days. The eight 36-day EMRI windows all precede plunge.

The original and fixed reference columns give the noise-weighted distance between
the two waveforms at the catalogue parameters. The fixed MBHB path uses the
detector-start buffer and merger-knot refinement. The fixed EMRI path evaluates
the response at every detector sample with the production startup boundary.
Mismatch is the normalized, fixed-time and fixed-phase mismatch.

The 1× and 10× columns give the same distance at the two archived mixed proposals.
The change columns subtract each waveform's own reference before taking that
distance. They measure what would remain if one used an exact production
reference with the on-the-fly proposal change. The last two columns compare
the reference waveforms independently to the stored, filtered source injection.
The underlying records retain full precision and the individual segment errors.

## MBHB

| Source | Original reference | Fixed reference | Fixed mismatch | 1× | 10× | 1× change | 10× change | Production vs injection | On-the-fly vs injection |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.8702 | 1.753 | 1.096e-05 | 1.874 | 2.183 | 0.1216 | 0.4311 | 0.7203 | 1.884 |
| 1 | 6.046 | 6.133 | 0.000166 | 6.213 | 2.971 | 0.08192 | 3.288 | 2.08 | 6.28 |
| 2 | 6.999 | 7.126 | 7.439e-05 | 7.118 | 7.157 | 0.01077 | 0.08196 | 4.948 | 6.648 |
| 3 | 15.03 | 14.01 | 0.001241 | 13.99 | 10.29 | 0.02688 | 3.728 | 0.4331 | 14.02 |
| 4 | 1.839 | 6.71 | 0.0001252 | 6.682 | 7.014 | 0.02906 | 0.3044 | 1.718 | 6.923 |
| 5 | 2.246 | 3.652 | 0.0001306 | 3.658 | 3.932 | 0.0067 | 0.2803 | 0.5418 | 3.691 |
| 6 | 1.539 | 1.275 | 3.81e-05 | 1.276 | 1.592 | 0.005348 | 0.3166 | 0.6069 | 1.412 |
| 7 | 4.798 | 0.9633 | 3.33e-07 | 0.9571 | 0.9689 | 0.02001 | 0.02303 | 0.7297 | 1.208 |
| 8 | 2.488 | 0.3344 | 1.236e-07 | 0.3335 | 0.3606 | 0.01304 | 0.03551 | 1.458 | 1.496 |
| 9 | 9.716 | 0.02918 | 6.65e-10 | 0.02708 | 0.1242 | 0.02325 | 0.1104 | 0.8009 | 0.8015 |
| 10 | 0.8848 | 2.755 | 3.509e-06 | 2.745 | 2.866 | 0.0319 | 0.1154 | 0.5798 | 2.815 |
| 11 | 0.2574 | 0.04038 | 3.902e-09 | 0.041 | 0.04431 | 0.02329 | 0.02597 | 0.1766 | 0.1811 |
| 12 | 2.568 | 0.04121 | 1.461e-08 | 0.03798 | 0.03106 | 0.008979 | 0.01463 | 0.1084 | 0.1158 |
| 13 | 2.636 | 0.04635 | 2.986e-09 | 0.04697 | 0.04137 | 0.04605 | 0.0507 | 0.6484 | 0.6501 |
| 14 | 14.35 | 0.07064 | 9.04e-10 | 0.06329 | 0.09121 | 0.06067 | 0.09197 | 0.08067 | 0.1087 |
| 15 | 7.792 | 0.02501 | 4.689e-10 | 0.02708 | 0.02242 | 0.02188 | 0.02896 | 0.1504 | 0.1524 |
| 16 | 8.278 | 0.06858 | 7.619e-09 | 0.0691 | 0.03011 | 0.02282 | 0.049 | 0.1983 | 0.2098 |
| 17 | 2.621 | 0.1142 | 3.262e-09 | 0.12 | 0.1134 | 0.1247 | 0.1558 | 1.531 | 1.536 |
| 18 | 33.79 | 0.05882 | 2.696e-09 | 0.05983 | 0.05631 | 0.04619 | 0.06148 | 0.5721 | 0.5737 |
| 19 | 833.3 | 0.5641 | 1.325e-08 | 0.5557 | 0.5438 | 0.4938 | 0.5167 | 1.859 | 1.962 |

## EMRI

| Source | Original reference | Fixed reference | Fixed mismatch | 1× | 10× | 1× change | 10× change | Production vs injection | On-the-fly vs injection |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.2464 | 3.821e-05 | 3.194e-12 | 3.74e-05 | 4.077e-05 | 3.995e-05 | 4.235e-05 | 0.5946 | 0.5946 |
| 1 | 0.2 | 2.724e-05 | 2.292e-12 | 2.779e-05 | 3.1e-05 | 2.781e-05 | 2.978e-05 | 0.8114 | 0.8114 |
| 2 | 0.06559 | 3.639e-05 | 2.462e-11 | 3.508e-05 | 3.752e-05 | 3.812e-05 | 4.306e-05 | 0.3678 | 0.3678 |
| 3 | 0.26 | 9.666e-05 | 5.901e-11 | 9.629e-05 | 9.029e-05 | 9.35e-05 | 0.0001011 | 0.6458 | 0.6458 |
| 4 | 0.3231 | 0.0003394 | 4.557e-10 | 0.0003362 | 0.0004375 | 0.0001436 | 0.0002428 | 0.5192 | 0.5192 |
| 5 | 0.1515 | 8.395e-05 | 1.711e-10 | 7.435e-05 | 4.143e-05 | 6.393e-05 | 8.858e-05 | 0.208 | 0.208 |
| 6 | 0.1377 | 0.0001683 | 1.687e-10 | 0.0001671 | 0.0002097 | 6.232e-05 | 0.0002712 | 0.2664 | 0.2664 |
| 7 | 0.07058 | 0.0001039 | 4.101e-11 | 0.0001058 | 9.456e-05 | 3.673e-05 | 0.0001315 | 0.5299 | 0.5299 |

The ordinary MBHB table measures the continuous on-the-fly response with a fitted
detector output. The bounded production-cadence merger option has its own
catalogue because it changes how the delayed links are combined near merger.
The sparse EMRI Fresnel transform and reference-dependent corrections also have
separate accuracy measurements.
[MBHB public waveforms](../../scripts/validation/mbh_response_results/) ·
[Bounded merger option](../../scripts/validation/response_parity/production_merger/) ·
[EMRI detector responses](../../scripts/validation/emri_response_results/) ·
[EMRI injection comparisons](../../scripts/validation/response_parity/emri-injections.jsonl) ·
[Controls and interpretation](response-parity.md)

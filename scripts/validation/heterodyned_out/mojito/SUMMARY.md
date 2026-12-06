# Heterodyned templates on the mojito sources: summary

Written 2026-12-06 04:59 from 55 tables (an unfinished table shows what it has). Worst / median `err` = sqrt(<delta|delta>).


## 1. Templates against mojito (fallback at the catalogue parameters, data's 2.5 s)

| source | threshold | spacing | mm flat | mm noise | |h| noise | |d| noise |
|---|---|---|---|---|---|---|
| emri0 | 0.001 | 2.5 s | 5.91e-03 | 6.82e-04 | 20.963 | 21.272 |
| emri0 | 1e-05 | 2.5 s | 5.50e-04 | 2.81e-05 | 21.261 | 21.272 |
| emri1 | 0.001 | 2.5 s | 1.01e-01 | 4.90e-03 | 18.9 | 18.636 |
| emri1 | 1e-05 | 2.5 s | 3.27e-03 | 6.33e-05 | 18.634 | 18.636 |
| emri2 | 0.001 | 2.5 s | 1.12e-01 | 1.77e-02 | 7.1465 | 7.2109 |
| emri2 | 1e-05 | 2.5 s | 8.55e-03 | 3.75e-04 | 7.2011 | 7.2109 |
| emri3 | 0.001 | 2.5 s | 5.59e-02 | 1.03e-02 | 12.566 | 12.886 |
| emri3 | 1e-05 | 2.5 s | 4.48e-03 | 2.92e-04 | 12.861 | 12.886 |
| emri4 | 0.001 | 2.5 s | 5.61e-02 | 1.70e-03 | 18.207 | 18.436 |
| emri4 | 1e-05 | 2.5 s | 1.14e-03 | 1.86e-05 | 18.43 | 18.436 |
| emri5 | 0.001 | 2.5 s | 9.13e-02 | 6.05e-03 | 6.6786 | 6.7888 |
| emri5 | 1e-05 | 2.5 s | 1.06e-03 | 5.60e-05 | 6.7863 | 6.7888 |
| emri6 | 0.001 | 2.5 s | 7.67e-02 | 3.67e-03 | 13.926 | 14.306 |
| emri6 | 1e-05 | 2.5 s | 2.05e-03 | 4.30e-05 | 14.294 | 14.306 |
| emri7 | 0.001 | 2.5 s | 3.28e-02 | 1.31e-03 | 18.119 | 18.561 |
| emri7 | 1e-05 | 2.5 s | 5.39e-04 | 1.90e-05 | 18.57 | 18.561 |
| mbh0 | - | 2.5 s | 1.25e-05 | 3.60e-06 | 429.59 | 429.59 |
| mbh1 | - | 2.5 s | 6.79e-05 | 2.29e-05 | 419.95 | 419.95 |
| mbh10 | - | 2.5 s | 6.03e-07 | 2.77e-07 | 1168.9 | 1168.9 |
| mbh11 | - | 2.5 s | 2.43e-07 | 1.12e-07 | 496.26 | 496.26 |
| mbh12 | - | 2.5 s | 2.90e-07 | 1.64e-07 | 194.06 | 194.06 |
| mbh13 | - | 2.5 s | 1.35e-06 | 9.16e-07 | 445.49 | 445.49 |
| mbh14 | - | 2.5 s | 2.40e-07 | 6.21e-09 | 812.2 | 812.21 |
| mbh15 | - | 2.5 s | 4.40e-08 | 2.26e-08 | 430.79 | 430.79 |
| mbh16 | - | 2.5 s | 1.57e-07 | 9.11e-08 | 243.82 | 243.82 |
| mbh17 | - | 2.5 s | 9.43e-07 | 8.40e-07 | 748.08 | 748.08 |
| mbh18 | - | 2.5 s | 1.72e-06 | 5.00e-07 | 195.31 | 195.32 |
| mbh19 | - | 2.5 s | 3.92e-03 | 3.98e-04 | 513.48 | 513.28 |
| mbh2 | - | 2.5 s | 7.79e-05 | 2.04e-05 | 744.82 | 744.82 |
| mbh3 | - | 2.5 s | 7.75e-06 | 3.23e-06 | 307.65 | 307.65 |
| mbh4 | - | 2.5 s | 3.94e-05 | 1.57e-05 | 561.72 | 561.72 |
| mbh5 | - | 2.5 s | 1.52e-05 | 5.61e-06 | 283.13 | 283.13 |
| mbh6 | - | 2.5 s | 3.45e-05 | 1.62e-05 | 200.5 | 200.5 |
| mbh7 | - | 2.5 s | 6.41e-07 | 3.23e-07 | 1490.6 | 1490.6 |
| mbh8 | - | 2.5 s | 8.92e-06 | 4.04e-06 | 711.4 | 711.4 |
| mbh9 | - | 2.5 s | 1.07e-06 | 7.20e-07 | 800.16 | 800.16 |

Reading: to be written when the batch is done.


## 2. Heterodyned against fallback (S1, S2)

| run | ref bit-equal | err 1 step | err 10 steps | paths | max drift | nodes | het call [s] | fallback call [s] | set-up [s] | held [MB] |
|---|---|---|---|---|---|---|---|---|---|---|
| S1_emri0 | True | 3.7e-04 / 3.2e-04 | 7.8e-03 / 2.9e-03 | heterodyned 30 | 1.59e-02 | 283 | 0.044 | 1.381 | 2.24 | 13.5 |
| S1_emri1 | True | 4.3e-04 / 3.7e-04 | 5.1e-03 / 3.4e-03 | heterodyned 30 | 2.06e-02 | 283 | 0.141 | 1.205 | 5.88 | 99.2 |
| S1_emri2 | True | 8.5e-04 / 5.3e-04 | 1.3e-02 / 4.5e-03 | heterodyned 30 | 3.87e-02 | 283 | 0.259 | 2.183 | 6.79 | 91.2 |
| S1_emri3 | True | 1.6e-03 / 1.1e-03 | 1.3e-02 / 1.1e-02 | heterodyned 29; fallback: drift 1 | 6.55e+00 | 283 | 0.181 | 2.381 | 11.51 | 59.0 |
| S1_emri4 | True | 3.6e-04 / 2.9e-04 | 5.4e-03 / 2.7e-03 | heterodyned 30 | 1.71e-02 | 283 | 0.313 | 3.486 | 17.52 | 88.5 |
| S1_emri5 | True | 3.9e-04 / 2.8e-04 | 3.5e-03 / 2.5e-03 | heterodyned 20; fallback: drift 10 | 6.41e+00 | 283 | 0.874 | 4.448 | 46.01 | 297.5 |
| S1_emri6 | True | 3.0e-04 / 2.5e-04 | 2.7e-03 / 2.3e-03 | heterodyned 30 | 2.86e-02 | 283 | 1.302 | 3.108 | 30.50 | 257.3 |
| S1_emri7 | True | 3.5e-04 / 2.9e-04 | 3.4e-03 / 2.6e-03 | heterodyned 30 | 2.25e-02 | 283 | 0.281 | 1.533 | 44.93 | 265.3 |
| S2_mbh0 | True | 2.5e-01 / 5.0e-04 | 2.5e+00 / 5.0e-03 | heterodyned 28 | 7.37e-02 | 249 | 0.302 | 6.747 | 22.25 | 183.3 |
| S2_mbh1 | True | 5.0e-01 / 1.6e-03 | 5.0e+00 / 1.6e-02 | heterodyned 28 | 1.03e-01 | 251 | 0.243 | 5.497 | 25.88 | 198.2 |
| S2_mbh10 | True | 2.7e-03 / 1.6e-05 | 2.7e-02 / 5.7e-05 | heterodyned 28 | 4.12e-02 | 252 | 0.244 | 3.516 | 13.49 | 223.8 |
| S2_mbh11 | True | 7.7e-04 / 9.5e-06 | 7.7e-03 / 9.0e-05 | heterodyned 28 | 1.08e-01 | 252 | 0.245 | 3.233 | 13.46 | 203.1 |
| S2_mbh12 | True | 2.1e-03 / 7.7e-06 | 2.2e-02 / 1.2e-04 | heterodyned 25; fallback: drift 3 | 8.08e-01 | 249 | 0.235 | 3.228 | 12.84 | 203.0 |
| S2_mbh13 | True | 3.8e-03 / 2.0e-05 | 3.8e-02 / 7.3e-05 | heterodyned 25; fallback: drift 3 | 1.09e+00 | 245 | 0.237 | 3.277 | 12.94 | 207.9 |
| S2_mbh14 | True | 1.9e-02 / 1.7e-05 | 1.8e-01 / 1.2e-04 | heterodyned 28 | 3.38e-01 | 215 | 0.212 | 2.496 | 11.13 | 182.1 |
| S2_mbh15 | True | 2.0e-03 / 1.2e-05 | 2.0e-02 / 1.1e-04 | heterodyned 28 | 4.85e-02 | 232 | 0.281 | 3.033 | 11.75 | 202.5 |
| S2_mbh16 | True | 5.2e-03 / 5.5e-05 | 5.4e-02 / 5.4e-04 | heterodyned 28 | 2.34e-01 | 223 | 0.222 | 2.521 | 11.62 | 192.3 |
| S2_mbh17 | True | 9.3e-04 / 5.5e-05 | 9.3e-03 / 6.7e-05 | heterodyned 27; fallback: drift 1 | 8.65e-01 | 234 | 0.233 | 3.025 | 12.50 | 212.5 |
| S2_mbh18 | True | 6.6e-03 / 3.8e-04 | 6.6e-02 / 5.7e-03 | heterodyned 28 | 1.92e-01 | 218 | 0.222 | 2.375 | 10.83 | 192.2 |
| S2_mbh19 | True | 1.7e+00 / 8.6e-01 | 1.7e+00 / 9.5e-01 | heterodyned 28 | 5.86e-02 | 198 | 0.202 | 2.191 | 10.30 | 171.7 |
| S2_mbh2 | True | 1.6e-01 / 1.2e-03 | 1.6e+00 / 2.0e-02 | heterodyned 28 | 5.91e-02 | 252 | 0.244 | 5.733 | 17.99 | 188.2 |
| S2_mbh3 | True | 4.5e-02 / 1.2e-04 | 5.0e-01 / 1.2e-03 | heterodyned 28 | 1.17e-01 | 246 | 0.246 | 5.690 | 17.57 | 178.5 |
| S2_mbh4 | True | 1.9e-01 / 8.2e-04 | 1.9e+00 / 1.8e-02 | heterodyned 28 | 3.30e-02 | 255 | 0.242 | 4.676 | 16.86 | 188.2 |
| S2_mbh5 | True | 9.3e-02 / 5.4e-04 | 8.7e-01 / 8.7e-03 | heterodyned 28 | 9.90e-02 | 249 | 0.244 | 5.127 | 16.95 | 188.1 |
| S2_mbh6 | True | 8.7e-03 / 1.1e-04 | 8.6e-02 / 2.3e-03 | heterodyned 28 | 1.36e-01 | 251 | 0.240 | 4.194 | 15.01 | 192.9 |
| S2_mbh7 | True | 8.0e-04 / 1.1e-05 | 8.0e-03 / 3.8e-05 | heterodyned 28 | 4.42e-02 | 253 | 0.235 | 3.554 | 13.45 | 203.2 |
| S2_mbh8 | True | 1.4e-03 / 7.1e-06 | 1.4e-02 / 5.4e-05 | heterodyned 28 | 4.94e-02 | 245 | 0.232 | 3.658 | 14.34 | 188.0 |
| S2_mbh9 | True | 7.0e-04 / 1.1e-05 | 7.0e-03 / 2.0e-05 | heterodyned 28 | 6.93e-02 | 247 | 0.242 | 3.262 | 12.98 | 207.9 |

Reading: to be written when the batch is done.


## 3. Open item 1: tail at the end of the data (S1 default tail against S3 tail 0)

| source | segments S1 | segments S3 | het S1 [s] | het S3 [s] | err 1 S1 | err 1 S3 | err 10 S1 | err 10 S3 | where S1 (10) | where S3 (10) |
|---|---|---|---|---|---|---|---|---|---|---|
| emri0 | 141 from tables, 3 exact, 0 zero | 144 from tables, 0 exact, 0 zero | 0.044 | 0.019 | 3.7e-04 / 3.2e-04 | 3.7e-04 / 3.3e-04 | 7.8e-03 / 2.9e-03 | 7.8e-03 / 3.0e-03 | phiK: last 1/2/4 tabled 0.00/0.01/0.01, | phiK: last 1/2/4 tabled 0.00/0.00/0.01, |
| emri1 | 141 from tables, 3 exact, 0 zero | 144 from tables, 0 exact, 0 zero | 0.141 | 0.097 | 4.3e-04 / 3.7e-04 | 4.5e-04 / 3.7e-04 | 5.1e-03 / 3.4e-03 | 5.1e-03 / 3.5e-03 | dec: last 1/2/4 tabled 0.00/0.00/0.01, | dec: last 1/2/4 tabled 0.00/0.01/0.01, |
| emri2 | 141 from tables, 3 exact, 0 zero | 144 from tables, 0 exact, 0 zero | 0.259 | 0.090 | 8.5e-04 / 5.3e-04 | 8.7e-04 / 5.4e-04 | 1.3e-02 / 4.5e-03 | 1.3e-02 / 4.7e-03 | random 2: last 1/2/4 tabled 0.01/0.02/0.03, | random 2: last 1/2/4 tabled 0.00/0.01/0.04, |
| emri3 | 141 from tables, 3 exact, 0 zero | 144 from tables, 0 exact, 0 zero | 0.181 | 0.059 | 1.6e-03 / 1.1e-03 | 1.7e-03 / 1.2e-03 | 1.3e-02 / 1.1e-02 | 1.3e-02 / 1.1e-02 | phiK: last 1/2/4 tabled 0.01/0.02/0.04, | phiK: last 1/2/4 tabled 0.01/0.03/0.06, |
| emri4 | 141 from tables, 3 exact, 0 zero | 144 from tables, 0 exact, 0 zero | 0.313 | 0.090 | 3.6e-04 / 2.9e-04 | 5.0e-04 / 3.0e-04 | 5.4e-03 / 2.7e-03 | 5.5e-03 / 2.8e-03 | phiK: last 1/2/4 tabled 0.01/0.05/0.09, | phiK: last 1/2/4 tabled 0.01/0.02/0.04, |
| emri5 | 141 from tables, 3 exact, 0 zero | 144 from tables, 0 exact, 0 zero | 0.874 | 0.278 | 3.9e-04 / 2.8e-04 | 4.1e-04 / 2.8e-04 | 3.5e-03 / 2.5e-03 | 3.5e-03 / 2.5e-03 | qK: last 1/2/4 tabled 0.00/0.00/0.02, | qK: last 1/2/4 tabled 0.01/0.02/0.03, |
| emri6 | 141 from tables, 3 exact, 0 zero | 144 from tables, 0 exact, 0 zero | 1.302 | 0.252 | 3.0e-04 / 2.5e-04 | 4.6e-04 / 2.7e-04 | 2.7e-03 / 2.3e-03 | 2.9e-03 / 2.3e-03 | Phi_phi0: last 1/2/4 tabled 0.00/0.00/0.01, | Phi_phi0: last 1/2/4 tabled 0.01/0.05/0.09, |
| emri7 | 141 from tables, 3 exact, 0 zero | 144 from tables, 0 exact, 0 zero | 0.281 | 0.254 | 3.5e-04 / 2.9e-04 | 3.9e-04 / 2.9e-04 | 3.4e-03 / 2.6e-03 | 3.9e-03 / 2.7e-03 | m2: last 1/2/4 tabled 0.00/0.00/0.18, | m2: last 1/2/4 tabled 0.00/0.23/0.23, |

Reading: to be written when the batch is done.


## 4. Open item 2: MBHB onset inside the data (S2 against S4)

| source | err 1 S2 | err 1 S4 | err 10 S2 | err 10 S4 | where S2 (1) | where S4 (1) | S4 start-moving err (sqrt dh2), 1 step | S4 onset [d before merger] |
|---|---|---|---|---|---|---|---|---|
| mbh10 | 2.7e-03 / 1.6e-05 | 6.4e-03 / 1.6e-03 | 2.7e-02 / 5.7e-05 | 2.0e-02 / 5.8e-03 | t_merge: first day 0.00 | t_merge: first day 0.92 | m1 6.1e-03 (1), m2 6.1e-03 (1), ra 1.6e-03 (1), dec 1.6e-03 (1), t_merge 6.4e-03 (1) | 6.073 |
| mbh11 | 7.7e-04 / 9.5e-06 | 3.2e-03 / 3.5e-04 | 7.7e-03 / 9.0e-05 | 7.4e-03 / 2.8e-03 | t_merge: first day 0.00 | t_merge: first day 0.95 | m1 3.1e-03 (1), m2 3.1e-03 (1), ra 6.7e-04 (1), dec 6.1e-04 (1), t_merge 3.2e-03 (1) | 3.553 |
| mbh12 | 2.1e-03 / 7.7e-06 | 2.6e-03 / 1.8e-03 | 2.2e-02 / 1.2e-04 | 1.8e-02 / 2.2e-03 | random 2: first day 0.00 | t_merge: first day 0.56 | m1 1.9e-03 (1), m2 1.9e-03 (1), ra 1.7e-03 (1), dec 2.3e-03 (0.999), t_merge 2.6e-03 (1) | 3.091 |
| mbh13 | 3.8e-03 / 2.0e-05 | 3.6e-03 / 2.4e-03 | 3.8e-02 / 7.3e-05 | 2.7e-02 / 2.1e-03 | ra: first day 0.00 | ra: first day 0.43 | m1 2.4e-03 (1), m2 2.4e-03 (1), ra 3.6e-03 (1), dec 3.0e-03 (1), t_merge 3.5e-03 (1) | 2.561 |
| mbh14 | 1.9e-02 / 1.7e-05 | 3.9e-02 / 8.3e-04 | 1.8e-01 / 1.2e-04 | 1.1e-01 / 3.8e-02 | ra: first day 0.00 | ra: first day 1.00 | m1 5.7e-05 (1), m2 5.6e-05 (1), ra 3.9e-02 (0.997), dec 9.7e-03 (1), t_merge 3.9e-02 (1) | 0.505 |
| mbh15 | 2.0e-03 / 1.2e-05 | 6.2e-03 / 4.7e-03 | 2.0e-02 / 1.1e-04 | 4.3e-02 / 7.7e-03 | dec: first day 0.00 | ra: first day 1.00 | m1 5.2e-03 (1), m2 5.2e-03 (1), ra 6.2e-03 (1), dec 4.2e-03 (1), t_merge 6.0e-03 (1) | 0.687 |
| mbh16 | 5.2e-03 / 5.5e-05 | 9.0e-03 / 6.0e-03 | 5.4e-02 / 5.4e-04 | 6.4e-02 / 1.5e-02 | t_merge: first day 0.00 | t_merge: first day 1.00 | m1 6.5e-03 (1), m2 6.5e-03 (1), ra 6.9e-03 (1), dec 5.9e-03 (1), t_merge 9.0e-03 (1) | 0.421 |
| mbh17 | 9.3e-04 / 5.5e-05 | 2.1e-02 / 3.6e-04 | 9.3e-03 / 6.7e-05 | 3.3e-02 / 2.0e-02 | ra: first day 0.00 | random 2: first day 0.98 | m1 7.6e-05 (1), m2 8.5e-05 (1), ra 3.2e-03 (1), dec 2.0e-02 (1), t_merge 2.0e-02 (1) | 1.055 |
| mbh18 | 6.6e-03 / 3.8e-04 | 6.3e-02 / 7.6e-03 | 6.6e-02 / 5.7e-03 | 2.2e-01 / 7.1e-02 | t_merge: first day 0.00 | m1: first day 1.00 | m1 6.3e-02 (1), m2 8.8e-04 (1), ra 6.0e-02 (1), dec 1.1e-02 (0.996), t_merge 5.8e-02 (1) | 0.141 |
| mbh19 | 1.7e+00 / 8.6e-01 | 7.7e-01 / 1.5e-03 | 1.7e+00 / 9.5e-01 | 5.4e+00 / 2.5e-01 | dec: first day 1.00 | t_merge: first day 1.00 | m1 1.5e-03 (1), m2 1.5e-03 (1), ra 1.7e-01 (1.01), dec 6.0e-01 (0.999), t_merge 7.7e-01 (1) | 0.045 |
| mbh4 | 1.9e-01 / 8.2e-04 | 1.9e-01 / 2.0e-03 | 1.9e+00 / 1.8e-02 | 1.9e+00 / 1.8e-02 | ra: first day 0.00 | ra: first day 0.00 | m1 1.9e-03 (1), m2 1.8e-03 (1), ra 1.9e-01 (1), dec 8.9e-02 (0.998), t_merge 1.8e-01 (1) | 29.101 |
| mbh6 | 8.7e-03 / 1.1e-04 | 8.0e-03 / 3.2e-04 | 8.6e-02 / 2.3e-03 | 8.0e-02 / 2.2e-03 | ra: first day 0.00 | ra: first day 0.00 | m1 3.1e-04 (1), m2 3.1e-04 (1), ra 8.0e-03 (1), dec 7.0e-03 (1), t_merge 7.1e-03 (1) | 15.081 |
| mbh7 | 8.0e-04 / 1.1e-05 | 3.6e-03 / 8.1e-04 | 8.0e-03 / 3.8e-05 | 8.5e-03 / 3.1e-03 | dec: first day 0.00 | t_merge: first day 0.95 | m1 3.5e-03 (1), m2 3.5e-03 (1), ra 7.9e-04 (1), dec 8.2e-04 (1), t_merge 3.6e-03 (1) | 6.114 |
| mbh8 | 1.4e-03 / 7.1e-06 | 1.8e-03 / 1.2e-03 | 1.4e-02 / 5.4e-05 | 1.3e-02 / 1.2e-03 | t_merge: first day 0.00 | t_merge: first day 0.48 | m1 1.2e-03 (1), m2 1.2e-03 (1), ra 1.6e-03 (0.998), dec 1.2e-03 (1), t_merge 1.8e-03 (1) | 7.732 |
| mbh9 | 7.0e-04 / 1.1e-05 | 3.5e-03 / 3.3e-04 | 7.0e-03 / 2.0e-05 | 7.8e-03 / 2.8e-03 | ra: first day 0.00 | ra: first day 0.96 | m1 3.4e-03 (1), m2 3.4e-03 (1), ra 3.5e-03 (1), dec 3.9e-04 (0.999), t_merge 3.5e-03 (1) | 4.394 |

Reading: to be written when the batch is done.


## 5. Open item 3: zero modes (terms in ratio form of all terms; rows sent back by 'limit')

| run | ratio-form terms | rows with reason limit |
|---|---|---|
| S2_mbh0 | 24 of 24 | none |
| S2_mbh1 | 24 of 24 | none |
| S2_mbh10 | 24 of 24 | none |
| S2_mbh11 | 24 of 24 | none |
| S2_mbh12 | 24 of 24 | none |
| S2_mbh13 | 24 of 24 | none |
| S2_mbh14 | 24 of 24 | none |
| S2_mbh15 | 24 of 24 | none |
| S2_mbh16 | 24 of 24 | none |
| S2_mbh17 | 24 of 24 | none |
| S2_mbh18 | 24 of 24 | none |
| S2_mbh19 | 24 of 24 | none |
| S2_mbh2 | 24 of 24 | none |
| S2_mbh3 | 24 of 24 | none |
| S2_mbh4 | 24 of 24 | none |
| S2_mbh5 | 24 of 24 | none |
| S2_mbh6 | 24 of 24 | none |
| S2_mbh7 | 24 of 24 | none |
| S2_mbh8 | 24 of 24 | none |
| S2_mbh9 | 24 of 24 | none |
| S4_mbh10 | 24 of 24 | none |
| S4_mbh11 | 24 of 24 | none |
| S4_mbh12 | 24 of 24 | none |
| S4_mbh13 | 24 of 24 | none |
| S4_mbh14 | 24 of 24 | none |
| S4_mbh15 | 24 of 24 | none |
| S4_mbh16 | 24 of 24 | none |
| S4_mbh17 | 24 of 24 | none |
| S4_mbh18 | 24 of 24 | none |
| S4_mbh19 | 24 of 24 | none |
| S4_mbh4 | 24 of 24 | none |
| S4_mbh6 | 24 of 24 | none |
| S4_mbh7 | 24 of 24 | none |
| S4_mbh8 | 24 of 24 | none |
| S4_mbh9 | 24 of 24 | none |

Reading: to be written when the batch is done.


## 6. Open item 6: pinning (S1)

| source | lists differ 1 | lists differ 10 | err 1 | err 10 | err free 1 | err free 10 | mojito mm noise 1e-3 | mojito mm noise 1e-5 |
|---|---|---|---|---|---|---|---|---|
| emri0 | 0/15 | 4/15 | 3.7e-04 / 3.2e-04 | 7.8e-03 / 2.9e-03 | 3.7e-04 / 3.2e-04 | 1.4e+00 / 2.9e-03 | 6.82e-04 | 2.81e-05 |
| emri1 | 5/15 | 4/15 | 4.3e-04 / 3.7e-04 | 5.1e-03 / 3.4e-03 | 7.7e-01 / 3.8e-04 | 1.1e+00 / 3.6e-03 | 4.90e-03 | 6.33e-05 |
| emri2 | 6/15 | 7/15 | 8.5e-04 / 5.3e-04 | 1.3e-02 / 4.5e-03 | 7.1e-01 / 6.5e-04 | 2.4e+00 / 5.6e-03 | 1.77e-02 | 3.75e-04 |
| emri3 | 4/15 | 6/15 | 1.6e-03 / 1.1e-03 | 1.3e-02 / 1.1e-02 | 1.0e+00 / 1.2e-03 | 1.8e+00 / 1.1e-02 | 1.03e-02 | 2.92e-04 |
| emri4 | 4/15 | 7/15 | 3.6e-04 / 2.9e-04 | 5.4e-03 / 2.7e-03 | 5.8e-01 / 3.0e-04 | 1.0e+00 / 3.0e-03 | 1.70e-03 | 1.86e-05 |
| emri5 | 7/15 | 7/15 | 3.9e-04 / 2.8e-04 | 3.5e-03 / 2.5e-03 | 3.8e-01 / 2.8e-04 | 6.4e-01 / 2.5e-03 | 6.05e-03 | 5.60e-05 |
| emri6 | 8/15 | 7/15 | 3.0e-04 / 2.5e-04 | 2.7e-03 / 2.3e-03 | 5.8e-01 / 2.4e-01 | 1.6e+00 / 2.7e-03 | 3.67e-03 | 4.30e-05 |
| emri7 | 7/15 | 6/15 | 3.5e-04 / 2.9e-04 | 3.4e-03 / 2.6e-03 | 1.7e-01 / 3.5e-04 | 1.0e+00 / 2.9e-03 | 1.31e-03 | 1.90e-05 |

Reading: to be written when the batch is done.


## 7. Controls (S5, against S1/S2 of the same source) and plunge windows (S6)

| run | err 1 | err 10 | het call [s] | base err 1 | base err 10 | segments | where (10) |
|---|---|---|---|---|---|---|---|
| S5_emri1 | 4.3e-04 / 3.7e-04 | 5.1e-03 / 3.4e-03 | 0.215 | 4.3e-04 / 3.7e-04 | 5.1e-03 / 3.4e-03 | 141 from tables, 3 exact, 0 zero | dec: last 1/2/4 tabled 0.00/0.00/0.01, |
| S5_mbh0 | 2.3e-01 / 4.7e-04 | 2.3e+00 / 4.7e-03 | 0.584 | 2.5e-01 / 5.0e-04 | 2.5e+00 / 5.0e-03 | - | dec: first day 0.00 |
| S5_mbh15 | 1.8e-03 / 1.3e-05 | 1.8e-02 / 3.4e-03 | 0.546 | 2.0e-03 / 1.2e-05 | 2.0e-02 / 1.1e-04 | - | dec: first day 0.00 |
| S5_mbh18 | 4.5e-03 / 4.2e-05 | 4.1e-02 / 5.4e-07 | 0.535 | 6.6e-03 / 3.8e-04 | 6.6e-02 / 5.7e-03 | - | dec: first day 0.00 |

Reading: to be written when the batch is done.


## 8. Failed or skipped

| run | message |
|---|---|




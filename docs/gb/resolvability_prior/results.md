# Resolvability prior: tests and results

The tests behind the defaults and the code of the resolvability prior (`README.md`). Section 1 is the study that chose
the form and the settings, in a sampling harness on one band; sections 2 to 4 test the code in LAT. The harness and the
card runs ran outside this repository.

## 1. The study in a sampling harness

**Set-up.**

- One 64-bin band at 2.49 to 3.23 mHz, 120 one-day STFT segments, TDI XYZ, ESA orbits, DFFR templates on the CPU.
- 6059 binaries injected from a population with amplitude density proportional to $A^{-4}$, plus Gaussian instrument
  noise: 17 with $\rho \ge 7.5$ and 43 with $\rho \ge 5$. Four more independent draws of population and noise test
  the spread between data sets.
- Noise $C(S) = C_{\text{inst}} + S\,C_{\text{fg}}$, with the level $S$ sampled (flat prior on $\ln S$).
- The production GB update scheme (`GBSpecialBase.propose`: RJ step, in-model repeats, band sorting), copied into the
  harness with the terms of the prior added. No split and merge; one temperature from the third round on.
- Sampling prior: $\ln A$ uniform on $10^{-24}$ to $10^{-21}$, down to $\rho \approx 0.2$, so that it holds the
  invisible sources that become phantoms.
- Births from the prior, or with probability 0.5 from a frozen mixture of one F-statistic search of the data
  (`FStatResidualSearch`).
- Measures on the cold chain: **phantoms**, leaves with $\rho < 3$; the **found fraction**, the share of samples in which
  an injection with $\rho \ge 5$ has a leaf within three bins with an overlap of at least 0.5; **faint leaves** with
  $\rho \ge 3$ and no such match, split into real fits and fits without a counterpart by a chance control (the same
  match after a shift of 40 bins); the **SNR shift**, the leaf's $\rho$ minus the injected one.

**Steps that chose the form.**

- Three sigmoid forms. Forms with a floor fill the free slots (24 slots: $n$ from 17 to 23 in the first sweep); the Hill
  form stays at 17.
- Prior-only runs ($\beta = 0$, $10^4$ sweeps): $n$, $S$ and the SNR distribution follow the intended prior, with
  $Z$ in or out and with a Poisson count prior; the largest gaps of the distribution functions are 0.005 to 0.013.
- With F-statistic births gated at an effective SNR of 7.5, the gate and not the weight set the catalogue, and the
  starts did not agree ($n$ = 34 against 15). This led to informed proposals and a low $\rho_{50}$.

**Four data sets** (empty start, 500 sweeps, $Z$ in; means over the data sets, range in brackets):

| | No weight | $\rho_{50} = 3.5$ | 4.5 | 7.5 |
| --- | ---: | ---: | ---: | ---: |
| Leaves per walker | 115 (110 to 119) | 62.3 (59 to 65) | 58.0 (55 to 60) | 43.3 (43 to 44) |
| Phantoms ($\rho < 3$), observed / predicted | 44.3 / 44.7 | 0.5 / 0.3 | 0.05 / 0.03 | 0 / 0 |
| Found, injected $\rho \ge 7.5$ | 0.99 | 0.99 | 0.99 | 0.99 |
| Found, injected $\rho$ = 5 to 7.5 | 0.67 | 0.64 | 0.63 | 0.54 |
| Faint leaves that fit a real source | 29.7 | 23.6 | 21.6 | 11.5 |
| Faint leaves without a counterpart | 8.0 | 4.5 | 2.9 | 0.7 |

The phantom prediction comes from a flat likelihood: $p(m) \propto \binom{n_v + m}{m} f^m$ for $m$ invisible sources
next to $n_v$ others, with $f$ the prior probability of $\rho < 3$ (0.395 without the weight, about 0.005 with it).

**SNR shift** (relative to the run without the weight on the same data, standard error about 0.04; the prediction
$\Delta\rho = \kappa (1 - w) / \rho$ at the edges of each bin in brackets):

| $\rho_{50}$ | Injected $\rho$ 5 to 6 | 6 to 7.5 | 7.5 to 10 | $\ge 10$ |
| --- | --- | --- | --- | --- |
| 3.5 | +0.08 (0.01 to 0.05) | +0.08 (0.00 to 0.01) | +0.02 (0.00) | +0.04 (0.00) |
| 4.5 | +0.25 (0.08 to 0.30) | +0.15 (0.01 to 0.08) | +0.07 (0.00 to 0.01) | -0.06 (0.00) |
| 7.5 | +1.10 (0.97 to 1.33) | +0.76 (0.45 to 0.97) | +0.36 (0.05 to 0.45) | -0.01 (0.00 to 0.05) |

**Proposal depth.** At $\rho_{50} = 3.5$, a shallow mixture (gate 5.5, 8 passes) stalled at $n \approx 50$: without
phantoms there is no path by which a faint fit grows in place, and the proposal missed 16.9 leaves with $\rho \ge 3$
per walker. A deeper mixture (gate 4.5, 16 passes) missed 7.1. With it, the true and the empty start agree at every
stage: over sweeps 1201 to 1500 of a 1500-sweep run, $n$ = 78.7 ± 1.7 and 79.5 ± 1.4, both find 0.73 of the injections
at $\rho$ = 5 to 7.5 and all above 7.5, 72 to 76 % of the faint leaves are real, and the phantoms stay below one per
walker.

**Settings that follow.**

- $\rho_{50} = 3.5$, $\kappa = 10$: no phantoms, no measurable SNR shift, the most faint real fits. 4.5 removes 1.6 more
  leaves without a counterpart but also 2 real faint fits, and shifts sources at $\rho$ = 5 to 6 by +0.25; 7.5 shifts
  them by +1.1 and finds fewer of them.
- $Z$ included: the source prior stays normalised; in the test band it adds 2 to 3 sources.
- The uniform count prior stays: a Poisson prior with mean 15 or 45 changed $n$ by 3 of 47.
- The noise blocks stay as they are: with likelihood-only coupling $n$ = 46.9 against 46.7 and $S$ = 0.909 against
  0.908; for fixed catalogues the two prior terms of a noise update move $S$ by -0.0011 and +0.0009, together -0.0002,
  against a posterior width of 0.019.

**Limits.** One band of 120 days on the CPU; no split and merge, and one temperature, so the swap term was not tested
there; a frozen mixture in place of the F-statistic move; one foreground level.

## 2. Unit tests in LAT

`tests/test_gb_resolvability.py` (CPU; the small STFT fixture of `test_gbspecial_flow_stft`, the DFFR version of
`test_gb_update_order` for the split and merge, and the configuration helpers of `test_l2d_gb`):

| Class | Checks |
| --- | --- |
| `LogResolvabilityTest` | ln w against scipy's `log_expit` (1e-12); $w(\rho_{50}) = 1/2$; finite at `h_h` = 0; cupy against numpy (on a card) |
| `AmplitudeMeanTest` | the closed form against a Monte Carlo over $\ln A$ (within 4 standard errors); its limits; the limit of a steep weight |
| `SettingsTest` | defaults and value checks |
| `NormalisationTest` | a rebuild gives the same draws and ln Z; the draws leave the run's random stream alone; ln Z against a band-by-band sum at three times the amplitude (1e-10); scaling one walker's inverse covariance by $s$ moves its $\ln \rho_1^2$ by $\ln s$ and leaves the others; the error against a larger draw set; the counts are the Neyman counts of the pilot; the allocation file keeps the draws and refuses other settings; propose updates ln Z only with the prior on; the move takes only the shared object |
| `SweepTermsTest` | with a table, the table decides a swap; the entries a template cannot reach are never read |
| `MoveTermsTest` | a seeded propose with the prior switched off equals one without it, bit for bit; the swap table and the split and merge term against direct norms through the move's engine (1e-8), each walker at its own noise level; the RJ prior and the split and merge moves run with the prior; the classic swap path refuses it |
| `BlockSettingTest` | the block mapping becomes the settings; unknown fields and bad values fail at load; a move cannot set its own; the builders' object and its allocation file |

With `test_l2d_gb`, `test_l2d_blocks`, `test_gbspecial_flow_stft`, `test_gb_update_order` and `test_gb_walker_cells`,
124 of 126 tests pass on the CPU; the cupy test is skipped there (it passes on an A100), and
`test_in_model_propose_two_passes`, which builds its move from the old `gbspecialstretch.py`, fails as on the base of
the change.

## 3. Z at production size

A copy of a Mojito GB run: 713 one-day segments, 1731 bands from 0.106 to 26.3 mHz, DFFR with time nodes below
9.86 mHz and the direct response above, noise with the galactic foreground, the production GB prior. ln Z at the first
GB propose, equal draws per band, 24 walkers on two A100:

| Draws per band | Draws | Time per update | ln Z | Monte Carlo error | Difference to 1000 per band |
| --- | ---: | ---: | ---: | ---: | ---: |
| 25 | 43 275 | 5.6 s | -0.06126 | 2.0e-3 | 4.8e-3 |
| 50 | 86 550 | 11.3 s | -0.05733 | 1.3e-3 | 8.8e-4 |
| 50, other seed | 86 550 | 11.3 s | -0.05777 | 1.3e-3 | 1.3e-3 |
| 100 | 173 100 | 22.7 s | -0.05681 | 8.7e-4 | 3.6e-4 |
| 200 | 346 200 | 45.2 s | -0.05707 | 6.4e-4 | 6.2e-4 |
| 400 | 692 400 | 90.4 s | -0.05724 | 4.3e-4 | 7.9e-4 |
| 1000 | 1 731 000 | 226 s | -0.05645 | 2.7e-4 | 0 |

- The differences to the reference lie within the stated errors, so the logged error can be trusted.
- The time grows linearly: 5.4 µs per draw and walker, the cards in turn. The free memory of the cards is the same
  after every update.
- On the reference draws, Neyman allocation gives about 12 times less error than equal draws for the same number.

**Neyman allocation with the defaults** (20 000 draws, a pilot of 50 per band; 8 walkers on one A100): 20 028 draws,
2 to 5695 per band (the top band, 18.9 to 26.3 mHz, takes 5695; 488 bands sit at the floor of 2). ln Z = -0.0566 with
an error of 2.0e-4, the pilot 0.97 s, an update 3.3 s. A draw costs about 21 µs per walker here against 5.4 µs with
equal draws: the allocation puts 11 698 of the draws above 10 mHz, where the templates use the direct response.

## 4. Runs on the cards

The prior RJ move alone (births from the prior, in-model repeats, swaps over 12 temperatures), the same Mojito run,
the first two GB proposes after the noise search:

| Run | Walkers, cards | Propose | Total | Swap terms (`temper_resolvability`) | Z step (`resolvability_z`) |
| --- | --- | --- | ---: | ---: | ---: |
| Prior from a recipe hook, 50 draws per band | 24 on 2 A100 | 1 | 1331 s | 94.0 s (7.1 %) | 11.9 s |
| | | 2 | 1186 s | 92.7 s (7.8 %) | 11.2 s |
| Prior from the block setting, Neyman | 8 on 1 A100 | 1 | 763 s | 54.7 s (7.2 %) | 4.3 s |
| The same, resumed | 8 on 1 A100 | 1 | 776 s | 54.0 s (7.0 %) | 3.4 s |

- Every term ran through CuPy without an error, and no out-of-prior acceptance was logged.
- The swap terms cost about 15 % of the in-model kernel time (610 s in the first propose), as the estimate of 7 template
  evaluations per live source against about 52 for the RJ step and the in-model repeats gave. They about double the
  time of the swap pass.
- The sum of $\ln w - \ln Z$ over a cold walker's sources is 349 to 376 for about 6600 sources: with $-\ln Z = 0.057$
  per source, $\sum \ln w \approx -10$, so almost every source of the start catalogue has $w \approx 1$.
- The resume read the allocation file (0.02 s against the pilot's 0.97 s), rebuilt the same 20 028 draws and left the
  file unchanged.

## 5. Prior only (beta = 0) with the production moves

At $\beta = 0$ the likelihood drops out of every acceptance, so each chain must sample the prior: the number of sources
$k$ of a (temperature, walker) uniform on $0..K$, and each source from $\pi_0 w(\rho; C_w)/Z_w$ at its walker's noise.
Unlike the harness, this covers the split and merge and the swap terms.

- **Set-up.** The DFFR STFT fixture of the tests (6 bands, 4 walkers, 2 temperatures, CPU) with $K = 12$ slots per
  walker; the weak-source noise scale of `test_gb_update_order`, times $1 + 0.4\,w$ for walker $w$, so that the walkers'
  noises differ ($\ln Z$ from -1.32 to -0.94: most prior draws are faint); all inverse temperatures 0; the prior RJ
  move (births from the prior) and the split and merge move in turn, both with swaps, one shared `GBResolvability`
  ($\rho_{50} = 3.5$, $\kappa = 10$, $Z$ in). 4000 proposes; the first 200 left out, every tenth kept.
- **Number of sources.** In all eight chains $k$ follows the uniform distribution on 0 to 12: means 5.77 to 6.20
  (expected 6.00), variances 12.7 to 15.8 (expected 14.0), $\chi^2$ p-values 0.08 to 0.99.
- **SNR of the sources.** Each walker's $\ln \rho$ against 200 000 prior draws weighted by $w$ at that walker's noise
  (about 4500 sources per walker; the p-values take the kept samples as independent, so they are on the low side):

  | Walker | KS distance | p | Median $\rho$, sampled / target | Share below $\rho_{50}$, sampled / target |
  | --- | ---: | ---: | --- | --- |
  | 0 | 0.016 | 0.17 | 5.59 / 5.65 | 0.084 / 0.082 |
  | 1 | 0.019 | 0.08 | 5.94 / 6.02 | 0.079 / 0.070 |
  | 2 | 0.011 | 0.65 | 6.29 / 6.30 | 0.059 / 0.064 |
  | 3 | 0.013 | 0.41 | 6.64 / 6.57 | 0.057 / 0.058 |

  The walkers keep their own distributions although their sources swap between them at every propose: the swap terms
  carry each source's $\ln w$ to the noise of the walker it moves to.

# Resolvability prior of the galactic-binary block

Under the uniform prior on the number of sources, the galactic-binary (GB) block fills free leaf slots with sources
that the data cannot see: leaves with an optimal SNR below about 3, which change the likelihood by less than its
noise. In a test band they were a third of the catalogue (31 to 45 leaves per walker). The resolvability prior
multiplies the GB source prior by a soft weight of the optimal SNR and normalises it, inside the acceptance ratios of
the GB moves only. It removes these sources and leaves the resolvable ones and their SNR in place (`results.md`).

The prior is off by default. A run switches it on with one setting of the gb block (section 5). All its code is in
`src/lisatools/globalfit/moves/gbspecialmove.py`; the builders pass one object to every GB move.

| Document | Content |
| --- | --- |
| `README.md` | The weight, the normalisation Z and how it is computed, the terms in each GB move, what stays unchanged, the settings and where the code lives. |
| [`results.md`](results.md) | The tests: the study in a sampling harness that set the defaults, the unit tests, Z at production size, the runs on the cards, and the prior-only test of the production moves. |

The harness study and the card runs ran outside this repository, with scripts that drive the production move classes.
Author: Coen Rondeel.

## 1. The weight and the source prior

For a source $\theta$ in a cell of walker $w$, with the walker's noise covariance $C_w$, the optimal SNR is
$\rho^2 = (h|h)_{C_w}$, the `h_h` that the band buffer returns with every likelihood call. $\rho$ is proportional to the
amplitude and does not depend on the initial phase.

The weight has the Hill form, with midpoint $\rho_{50}$ and slope $\kappa$:

$$
w(\rho) = \frac{\rho^{\kappa}}{\rho^{\kappa} + \rho_{50}^{\kappa}}, \qquad
\ln w = -\ln\big(1 + (\rho_{50}/\rho)^{\kappa}\big).
$$

- $w(\rho_{50}) = 1/2$. At the defaults $\rho_{50} = 3.5$ and $\kappa = 10$, $w$ rises from 0.1 to 0.9 between
  $\rho = 2.8$ and $4.4$.
- $w(0) = 0$: no floor. A weight with a floor gives every invisible source some prior mass, and the count then runs to
  the slot limit.
- $\partial \ln w / \partial \ln \rho = \kappa (1 - w)$ vanishes for bright sources, so their SNR is not pulled.
- Far below $\rho_{50}$, $\ln w \approx \kappa \ln(\rho/\rho_{50})$: a finite penalty. Faint sources are suppressed,
  never forbidden.

The source prior, with $\pi_0$ the GB prior of the run, is

$$
\pi(\theta \mid C_w) = \frac{\pi_0(\theta)\, w(\rho(\theta; C_w))}{Z(C_w)}, \qquad
Z(C_w) = \int \pi_0(\theta)\, w(\rho(\theta; C_w))\, \mathrm{d}\theta .
$$

$Z$ is the share of the prior mass that is resolvable at the walker's noise. The uniform prior on the number of sources
and its slot term stay as they are. Leaving $Z$ out (`normalise: false`) multiplies the count prior by $Z^n$, which
favours fewer sources.

## 2. The normalisation Z

### One Z per walker, over the full prior

The noise belongs to the walker, and the temperatures of a walker share it, so $Z$ has one value per walker. It is the
mean of $w$ over the whole prior, not per band. A Z per band would give a birth in a band of loud noise, where few
sources are resolvable and $Z_c$ is small, a large bonus $-\ln Z_c$; the Z of the full prior gives every birth the
same one. For the production prior ($\ln A$ uniform on $10^{-23.5}$ to $10^{-20}$, $f_0$ uniform over the bands) and the
noise of a Mojito run, $Z = 0.945$: most of the prior volume lies at high frequency, where the sources are loud.

### The closed form over ln A

With $\rho = A \rho_1$ ($\rho_1$ the SNR at unit amplitude) and $\ln A$ uniform on $[\ln A_{\min}, \ln A_{\max}]$, the
amplitude integral of $w$ has a closed form:

$$
\bar w(\rho_1) = \frac{\mathrm{softplus}\big(\kappa(\ln A_{\max} + x)\big) - \mathrm{softplus}\big(\kappa(\ln A_{\min} + x)\big)}
{\kappa (\ln A_{\max} - \ln A_{\min})}, \qquad x = \ln(\rho_1/\rho_{50}).
$$

Then $Z = \sum_c p_c Z_c$, with $p_c$ the prior mass of band $c$ and $Z_c$ the mean of $\bar w$ over draws of the other
parameters in band $c$. The code checks that the priors on $\ln A$ and $f_0$ are uniform, since both steps need it.

### Fixed draws, computed at every propose

`GBResolvability` holds a fixed set of draws of the run prior restricted to each band (as `FStatSearchBase.band_start`
draws them), with $\ln A$ in the middle of its range. At the start of every GB propose it computes `h_h` of every draw
at each walker's noise, through the move's own routed engine on the run's container (each walker on its own card),
and from it $\ln Z$ and its Monte Carlo standard error per walker. $\ln Z$ is constant within a propose, since the
noise is.

The draws are fixed, so $\hat Z$ is a smooth function of the noise and the GB moves keep detailed balance. An error
$\delta$ in $\ln Z$ only multiplies the count prior by $e^{-n\delta}$: each birth sees the same small shift of $\delta$
in its log acceptance. With the defaults the error is about $2 \times 10^{-4}$, against $-\ln Z = 0.057$.

### Neyman allocation

The bands add very unequal shares to the variance of $\hat Z$: band $c$ adds $p_c^2 s_c^2 / n_c$, with $s_c$ the spread
of $\bar w$ between its draws. The $f_0$ prior is uniform, so the few wide bands at high frequency carry most of the
prior mass (in the Mojito runs the top band, 18.9 to 26.3 mHz, holds 28 %), and there $\bar w$ still varies with the
sky position and the inclination. At the first update a pilot of `z_pilot_draws_per_band` draws per band, scored at
walker 0's noise, gives each band's $s_c$. Band $c$ then takes $n_c \propto p_c s_c$ of the `z_num_draws` draws, at
least `z_min_draws_per_band`. The kept draws use the seed `z_seed + 1`, so they do not reuse the pilot. For the same
number of draws this gives about 12 times less error than equal draws per band. In the Mojito runs it puts 5695 of
20 028 draws in the top band and leaves 488 bands at the floor of 2. The counts
are written to `z_allocation_file` (by default `resolvability_z_allocation.npz` in the run's artifacts folder), and a
restart reads them and rebuilds the same draws. A file made for other bands or settings is refused.

## 3. The terms in the GB moves

Every GB update that adds, removes, moves or relabels a source carries the change of $\ln w$, and of $\ln Z$ where the
number of sources changes. The terms are prior terms, without a temperature factor. Each takes $\rho$ from the same
`h_h` that the update's likelihood uses, so no update needs a template it did not have.

| Update | Added term | Where |
| --- | --- | --- |
| Birth of $\theta$ | $\ln w(\theta) - \ln Z$ | `_run_rj_step`, in the prior value of the birth |
| Death of $\theta$ | $-\ln w(\theta) + \ln Z$ | `_run_rj_step`, in the prior value of the death |
| In-model move $\theta \to \theta'$ | $\ln w(\theta') - \ln w(\theta)$ ($Z$ cancels) | `_run_in_model_repeats`, with the prior values of the current and proposed source |
| Split of $p$ into $a$ and $b$ | $\ln w_a + \ln w_b - \ln w_p - \ln Z$ | `GBSplitMergeCellsMixin._likelihood_changes`, added in `_decide` |
| Merge of $a$ and $b$ into $p$ | $\ln w_p - \ln w_a - \ln w_b + \ln Z$ | as the split |
| Band swap between temperatures | the change of $\sum \ln w - n \ln Z$ of both walkers' cells | `_tempering_res_prior_table`, read by `sweep_tempering_rows` |

**Band swaps.** A swap pairs two walkers at adjacent temperatures, each with its own noise, so the sources of a cell
need $\ln w$ at the noise of the cell they move to. For each grid row (one band, one cell per temperature)
`res_prior_values[r, t, j]` holds, for the sources of column $j$, the sum of $\ln w$ at column $t$'s noise minus their
number times $\ln Z$ of column $t$'s walker. A template can move up one column and down any number in the sweep from
the top, so only the columns $t \le j + 1$ are computed; the sweep never reads the others. Each value comes from
`get_ll` on the tempering buffer with the destination slot as the noise: the cells of a row share their band, so their
grid window and card. At 12 temperatures this is about 7 template evaluations per live source and propose, about 7 % of
a GB propose (`results.md`, section 4). The classic swap path (no cross terms) has no such table and raises when the
prior is on.

**Signal heterodyne.** With `GBSigHetSettings` active, the in-model $\ln w$ uses the heterodyned `h_h`, as the
likelihood does, and the refresh of the reference resets the current value with it.

**The birth clamp.** The weight replaces the hard SNR clamp of the births (`opt_snr_rej_samp_limit`), which breaks
detailed balance, since deaths do not see it. Both on raises. No production path sets the clamp.

## 4. What stays unchanged

- The Eryn prior containers, erebor-priors and the stored `log_prior` of the state: the terms live in the acceptance
  ratios only. A log line of the swap pass gives, per cold walker, the sum of $\ln w - \ln Z$ over its sources.
- The PSD and foreground blocks. With full coupling a noise update would carry $\sum_i \Delta \ln w_i - n\,\Delta \ln Z$.
  Since $\pi_0 w / Z$ is normalised for every noise, $\partial \ln Z = \mathrm{E}_{\pi}[\partial \ln w]$: for sources
  that follow the prior the two terms cancel on average, and at $\rho_{50} = 3.5$ each is small, since almost every
  source has $w \approx 1$. In the harness the two terms moved the foreground level by 0.0002, about 1 % of its
  posterior width. Dropping both, as the noise blocks do, is safe; dropping only one is not.
- The uniform prior on the number of sources and its slot term.

## 5. Settings and switching it on

In an l2d run configuration, the gb block takes one mapping of `GBResolvabilitySettings` fields, for all its GB moves:

```yaml
# blocks/gb.yaml
resolvability: {enabled: true}                    # the defaults below
# resolvability: {enabled: true, snr_50: 3.5, slope: 10.0, z_num_draws: 20000}
```

The setting belongs to the block, not to a move: moves with different priors would target different posteriors. A
move's `kwargs` cannot set `resolvability`, since the builder fills it. In the stock recipe it is
`GBMoveSettings.resolvability_settings`. Unknown fields and bad values fail when the configuration loads.

| Field | Default | Meaning |
| --- | --- | --- |
| `enabled` | `false` | The prior in every GB move |
| `snr_50` | 3.5 | $\rho_{50}$, the SNR where $w = 1/2$ |
| `slope` | 10.0 | $\kappa$ |
| `normalise` | `true` | $\ln Z$ in births, deaths, splits, merges and swaps |
| `z_pilot_draws_per_band` | 50 | Pilot draws per band for the allocation |
| `z_num_draws` | 20000 | Draws for Z over all bands |
| `z_min_draws_per_band` | 2 | Least draws per band (2 or more, for the band's variance) |
| `z_seed` | 20261214 | Seed of the pilot; the kept draws take `z_seed + 1` |
| `z_allocation_file` | `None` | Counts per band; the builders put it in the run's artifacts |

The run log shows, per GB propose, $\ln Z$ over the walkers with its Monte Carlo error and the time of the step, and
the sum of $\ln w - \ln Z$ per cold walker. The `[GB_TIMING]` line holds the spans `resolvability_z` (the Z step) and
`temper_resolvability` (the swap terms).

**What the prior needs from the birth proposal.** Without the faint noise fits, the chain reaches real sources at
$\rho$ = 4 to 6 only through informed births: an F-statistic proposal deep enough to land there, with every walker
keeping access to every source that a search has found. In the harness a mixture from one F-statistic search with gate
target 4.5 and up to 16 passes did this; with a shallower one the number of sources stalled.

## 6. Where the code lives

| Piece | Location (`src/lisatools/globalfit/`) |
| --- | --- |
| `GBResolvabilitySettings`, `log_resolvability`, `resolvability_amplitude_mean` | `moves/gbspecialmove.py` |
| `GBResolvability` (draws, allocation, $\ln Z$ per walker) | `moves/gbspecialmove.py` |
| The terms: `_resolvability_log_terms`, `_run_rj_step`, `_run_in_model_repeats`, `_tempering_res_prior_table`, `sweep_tempering_rows`, `GBSplitMergeCellsMixin._likelihood_changes` and `_decide` | `moves/gbspecialmove.py` |
| The block setting and the one object of the builders: `GBBlock.resolvability`, `block_resolvability_settings`, `GBMoveSettings.resolvability_settings`, `make_gb_resolvability` | `stock/l2d/blocks/gb.py`, `stock/erebor.py`, `recipe.py`, `stock/l2d/build_recipe.py` |
| Tests | `tests/test_gb_resolvability.py` |

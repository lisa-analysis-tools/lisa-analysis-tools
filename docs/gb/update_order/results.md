# Update order of the galactic-binary move: results

The tests of the two update orders of `GBSpecialBase` (`RJ_SWEEP_FIRST`, see [`README.md`](README.md)), run on
2026-12-13 and 2026-12-14 on the feat-dffr branch. "Joint pass" is the earlier order, "two passes" the RJ pass
followed by the in-model pass. On the outcome of section 5 the two passes became the default on 2026-12-14
(`RJ_SWEEP_FIRST = True`, `RJ_SWEEP_FIRST_MIN_WIDTH = 0`).

| Section | Question | Answer |
| --- | --- | --- |
| 1 | Does the joint pass (`RJ_SWEEP_FIRST = False`) still give the results of the code before the change? | Yes, bit for bit. |
| 2 | Does each pass visit the right leaves? | Yes: every leaf once in the RJ pass, and in the in-model pass exactly the leaves alive at its start. |
| 3 | Do the two passes sample the same distribution as the joint pass, and do they mix as well? | No difference is seen, in the prior recovery or in a posterior with births and deaths. The mixing test resolves a factor of about 1.5 to 2. |
| 4 | A departure of f0 from its prior, found in both orders | It is in the move as it was, not in the order: an in-model step may cross a band edge. Open. |
| 5 | Does it run on the cards, and is it faster? | Yes, after one fault in the memory handling between the passes was fixed. The three GB moves together take 37 % less time; acceptance, source counts and drift agree. |
| 6 | Does the split and merge move's RJ pass still pick leaves that cannot split or merge? | Not since 2026-12-14: it picks the members of a cell only. The move then takes 24 % less time, with the same proposals. |

The scripts of sections 1, 3 and 5 are outside this repository (`global_fit_dev/scripts/gb_update_order`), with
their outputs in `global_fit_dev/results/gb_update_order`.

## 1. The joint pass is unchanged

Two proposes of the prior RJ move on the small STFT fixture of `tests/test_gbspecial_flow_stft.py` (CPU, 2
temperatures, 4 walkers, 4 leaves), with a fixed seed, once with every in-model proposal a Fisher jump and once
with the stretch at probability 0.5. The coordinates, alive flags, log-likelihoods and proposal counters after
each propose were stored with the code before the change (28 arrays) and compared with the code after it, with
the constant off: all 28 arrays are identical (`seeded_propose.py`). With the constant on, the proposal counts
are the same (32 RJ proposals and 48 in-model proposals per propose) and the draws differ, as they must.

## 2. The visits of each pass

`tests/test_gb_update_order.py`, 9 tests on the same fixture. A recorder wraps the pass, the RJ step and the
in-model repeats of the move's own class and keeps the sorter rows that each visits. Most tests set every band
temperature to beta = 0, so that births and deaths are accepted by the count prior alone and the alive set
changes in every RJ pass.

| Test | What it shows |
| --- | --- |
| `test_two_passes_visit_the_right_leaves` | Each band unit runs an RJ pass and then an in-model pass. The RJ pass visits each of the 32 leaves once. The in-model pass visits exactly the leaves that are alive at its start, once each, and the stored state holds that many sources. The in-model proposals number `num_repeat_proposals` times the alive leaves. No likelihood drift is reported. |
| `test_two_passes_with_the_exact_stretch` | The same over two proposes at stretch probability 0.5, where each in-model block runs in two halves by walker parity. |
| `test_two_passes_on_the_width_class_path` | The same with the DFFR response and store windows, where the unit runs through its width classes with windowed cells. |
| `test_two_passes_of_the_split_and_merge_move` | The same for `GBFStatSplitMergeRJMove`, whose RJ step is its own, on a fixture with weak sources so that a split is accepted. |
| `test_minimum_width_on_the_width_class_path`, `test_minimum_width_and_switch` | A class narrower than `RJ_SWEEP_FIRST_MIN_WIDTH` keeps the joint pass; a pure in-model move has one pass. |
| `test_second_buffer_takes_its_slots_from_the_free_memory` | Between the passes the pools are freed and the slot count is read anew (the fault of section 5). |
| `test_constant_off_keeps_the_joint_pass` | With the constant off every pass is a joint pass. |
| `test_default_is_two_passes_in_every_class` | The default (since 2026-12-14) is the two passes in every width class. |

`GBFStatRJMove` has no test of its own here, since it needs its search. Its RJ step is that of the base class,
which the tests above cover; the card runs of section 5 cover the move itself.

## 3. Statistical tests on the CPU fixture

Chains of the prior RJ move on a larger copy of the fixture (2 temperatures, 16 walkers, no tempering swaps),
one set per order (`fixture_chain.py`, `chain_report.py`). A difference between the orders is judged by a
permutation test: the statistic is computed again after shuffling the order labels of the chains, which is exact
when the order has no effect on a chain. The tests against the prior use the pooled samples.

What the tables below show:

- **Prior recovery.** With the likelihood off (beta = 0, 8 leaves) both orders give a source count that is
  uniform on 0 to 8, and the two orders agree in the source count and in every parameter histogram (p-values
  0.14 to 0.90 over 20 comparisons). Seven of the eight parameters follow their priors in both orders; f0 does
  not, in both orders alike (section 4).
- **Posterior agreement.** With the fixture's start sources as data at an SNR of about 0.5 to 10, births and
  deaths are accepted in the cold chain (RJ acceptance 0.22). The two orders agree in the source count per
  walker, in the share of states that hold each start source, in the parameters of the bright sources and in
  ln L (p-values 0.14 to 1.00 over 16 comparisons). With 2 chains per order one comparison had given p = 0.046;
  with 16 chains per order the same comparison gives 0.52.
- **Mixing.** The variance of a chain mean between the chains of one order measures the autocorrelation time.
  The ratio of the two orders' variances is 0.69 to 0.93 at stretch probability 0 (8 chains per order) and 0.96
  to 1.36 at 0.5 (16 chains per order), with p-values of 0.20 to 0.85. No difference is resolved. A ratio of
  1.36 gives p = 0.20 here, so the test would show a factor of about 1.5 to 2 and nothing smaller. The
  autocorrelation times from the autocorrelation function (the tau columns) scatter by a factor of 2 between
  the cases, in both directions, since the chains hold only about 10 autocorrelation times of ln L.
- **Acceptance and drift.** The RJ and in-model acceptance rates of the two orders agree within 0.002, and the
  likelihood drift that the parallel update of the cells leaves is reported equally often.
- **Cost on the fixture.** A propose takes 3 to 4 % longer with the two passes (0.156 s against 0.150 s), the
  price of the second buffer build at this small size.

### Prior recovery (every band temperature at beta = 0)

#### Stretch probability 0.0

Chains: 6 with the joint pass, 6 with the two passes, 2000 proposes each, the first 50 left out.

| Order | Samples of k | tau of k [proposes] | Mean k (uniform: 4.0) | Variance of k (uniform: 6.67) | chi-square / dof | p-value | Proposes with a drift warning |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| one joint pass | 374400 | 2.46 | 4.001 | 6.663 | 3.08 / 8 | 0.930 | 626 of 12000 |
| RJ pass, then in-model pass | 374400 | 2.42 | 4.003 | 6.673 | 3.42 / 8 | 0.905 | 636 of 12000 |

Against the prior, from the pooled samples of the alive leaves (Kolmogorov-Smirnov, which takes the samples as independent):

| Parameter | p-value against the prior, joint pass | the same, two passes |
| :--- | ---: | ---: |
| ln A | 0.391 | 0.283 |
| f0 | 0.000 | 0.000 |
| fdot | 0.850 | 0.737 |
| phi0 | 0.412 | 0.880 |
| cos iota | 0.380 | 0.868 |
| psi | 0.328 | 0.395 |
| lambda | 0.361 | 0.882 |
| sin beta | 0.463 | 0.062 |

Alive leaves in these tests: 74968 (joint pass), 75238 (two passes), from every 20th propose.

Share of the f0 samples within a quarter band width of an interior band edge: 0.4167 for the uniform prior, 0.4683 +- 0.0030 with the joint pass, 0.4691 +- 0.0033 with the two passes (mean and standard deviation over the chains).

One order against the other. The statistic is the rms, over the values, of the difference between the two orders' means over their chains; the p-value is the share of shuffles of the order labels (5000 shuffles) that give at least the observed statistic:

| Quantity | Values compared | rms difference between the orders | p-value |
| :--- | ---: | ---: | ---: |
| P(k), all walkers | 9 | 5.926e-04 | 0.685 |
| Histogram of ln A, 10 bins over the prior range | 10 | 5.507e-04 | 0.859 |
| Histogram of f0, 10 bins over the prior range | 10 | 8.336e-04 | 0.255 |
| Histogram of fdot, 10 bins over the prior range | 10 | 6.782e-04 | 0.646 |
| Histogram of phi0, 10 bins over the prior range | 10 | 6.104e-04 | 0.857 |
| Histogram of cos iota, 10 bins over the prior range | 10 | 6.830e-04 | 0.521 |
| Histogram of psi, 10 bins over the prior range | 10 | 4.106e-04 | 0.901 |
| Histogram of lambda, 10 bins over the prior range | 10 | 1.012e-03 | 0.278 |
| Histogram of sin beta, 10 bins over the prior range | 10 | 9.340e-04 | 0.139 |
| Share of f0 next to a band edge | 1 | 7.919e-04 | 0.670 |

#### Stretch probability 0.5

Chains: 6 with the joint pass, 6 with the two passes, 2000 proposes each, the first 50 left out.

| Order | Samples of k | tau of k [proposes] | Mean k (uniform: 4.0) | Variance of k (uniform: 6.67) | chi-square / dof | p-value | Proposes with a drift warning |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| one joint pass | 374400 | 2.45 | 4.001 | 6.674 | 0.98 / 8 | 0.998 | 232 of 12000 |
| RJ pass, then in-model pass | 374400 | 2.46 | 3.987 | 6.660 | 6.29 / 8 | 0.614 | 238 of 12000 |

Against the prior, from the pooled samples of the alive leaves (Kolmogorov-Smirnov, which takes the samples as independent):

| Parameter | p-value against the prior, joint pass | the same, two passes |
| :--- | ---: | ---: |
| ln A | 0.436 | 0.244 |
| f0 | 0.006 | 0.000 |
| fdot | 0.897 | 0.825 |
| phi0 | 0.099 | 0.033 |
| cos iota | 0.300 | 0.766 |
| psi | 0.192 | 0.406 |
| lambda | 0.143 | 0.974 |
| sin beta | 0.713 | 0.121 |

Alive leaves in these tests: 75136 (joint pass), 74814 (two passes), from every 20th propose.

Share of the f0 samples within a quarter band width of an interior band edge: 0.4167 for the uniform prior, 0.4468 +- 0.0034 with the joint pass, 0.4479 +- 0.0029 with the two passes (mean and standard deviation over the chains).

One order against the other. The statistic is the rms, over the values, of the difference between the two orders' means over their chains; the p-value is the share of shuffles of the order labels (5000 shuffles) that give at least the observed statistic:

| Quantity | Values compared | rms difference between the orders | p-value |
| :--- | ---: | ---: | ---: |
| P(k), all walkers | 9 | 7.994e-04 | 0.463 |
| Histogram of ln A, 10 bins over the prior range | 10 | 8.107e-04 | 0.472 |
| Histogram of f0, 10 bins over the prior range | 10 | 7.254e-04 | 0.683 |
| Histogram of fdot, 10 bins over the prior range | 10 | 6.210e-04 | 0.747 |
| Histogram of phi0, 10 bins over the prior range | 10 | 8.280e-04 | 0.469 |
| Histogram of cos iota, 10 bins over the prior range | 10 | 8.270e-04 | 0.353 |
| Histogram of psi, 10 bins over the prior range | 10 | 7.728e-04 | 0.329 |
| Histogram of lambda, 10 bins over the prior range | 10 | 7.332e-04 | 0.608 |
| Histogram of sin beta, 10 bins over the prior range | 10 | 6.950e-04 | 0.617 |
| Share of f0 next to a band edge | 1 | 1.191e-03 | 0.528 |

### Posterior agreement and mixing (start sources as data, SNR about 0.5 to 10, no tempering swaps)

#### Stretch probability 0.0

Chains: 8 with the joint pass, 8 with the two passes, 3000 proposes each, the first 300 left out.

| Order | Mean k, cold | Mean k, hot | tau of k, cold [proposes] | tau of ln L, cold [proposes] | RJ acceptance, cold | RJ acceptance, hot | In-model acceptance, cold | In-model acceptance, hot | Proposes with a drift warning | s per propose |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| one joint pass | 1.2261 +- 0.0566 | 1.1509 +- 0.0200 | 14.2 | 201.6 | 0.2229 +- 0.0033 | 0.2836 +- 0.0022 | 0.2893 +- 0.0053 | 0.3528 +- 0.0038 | 0 | 0.150 |
| RJ pass, then in-model pass | 1.2104 +- 0.0485 | 1.1525 +- 0.0278 | 20.0 | 328.8 | 0.2238 +- 0.0030 | 0.2827 +- 0.0031 | 0.2891 +- 0.0048 | 0.3519 +- 0.0068 | 0 | 0.156 |

The values after +- are the standard deviations between the chains of an order.

Agreement of the two orders. The statistic is the rms, over the values, of the difference between the two orders' means over their chains. The p-value is the share of shuffles of the order labels (5000 shuffles) that give at least the observed statistic:

| Quantity | Values compared | rms difference between the orders | p-value |
| :--- | ---: | ---: | ---: |
| Mean k per walker, cold chain | 16 | 7.074e-02 | 0.828 |
| Mean k per walker, hot chain | 16 | 3.568e-02 | 0.783 |
| P(k) per walker, cold chain | 112 | 9.808e-03 | 0.904 |
| P(k) per walker, hot chain | 112 | 5.159e-03 | 0.766 |
| Share of states that hold each start source | 32 | 3.493e-02 | 0.632 |
| Mean ln A of the bright start sources | 3 | 4.997e-02 | 0.347 |
| Mean f0 [mHz] of the bright start sources | 3 | 7.296e-05 | 0.347 |
| Mean ln L per walker, cold chain | 16 | 7.090e-01 | 0.569 |

Bright start sources: 3 of 32.

Mixing. The variance of a chain mean between the chains of one order is proportional to the autocorrelation time of that quantity, so the ratio of the two orders' variances is the ratio of their autocorrelation times (above 1: the two passes mix more slowly). The p-value is two-sided, from the same shuffles:

| Chain mean of | Variance between chains, two passes over joint pass | p-value |
| :--- | ---: | ---: |
| Mean k per walker, cold chain | 0.69 | 0.462 |
| Mean k per walker, hot chain | 0.80 | 0.763 |
| Share of states that hold each start source | 0.93 | 0.804 |
| Mean ln L per walker, cold chain | 0.71 | 0.282 |

#### Stretch probability 0.5

Chains: 16 with the joint pass, 16 with the two passes, 3000 proposes each, the first 300 left out.

| Order | Mean k, cold | Mean k, hot | tau of k, cold [proposes] | tau of ln L, cold [proposes] | RJ acceptance, cold | RJ acceptance, hot | In-model acceptance, cold | In-model acceptance, hot | Proposes with a drift warning | s per propose |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| one joint pass | 1.1898 +- 0.0492 | 1.1436 +- 0.0365 | 27.6 | 318.6 | 0.2243 +- 0.0029 | 0.2830 +- 0.0026 | 0.2462 +- 0.0056 | 0.3046 +- 0.0044 | 3 | 0.160 |
| RJ pass, then in-model pass | 1.2153 +- 0.0632 | 1.1504 +- 0.0344 | 14.2 | 254.9 | 0.2222 +- 0.0043 | 0.2820 +- 0.0031 | 0.2443 +- 0.0065 | 0.3058 +- 0.0051 | 4 | 0.165 |

The values after +- are the standard deviations between the chains of an order.

Agreement of the two orders. The statistic is the rms, over the values, of the difference between the two orders' means over their chains. The p-value is the share of shuffles of the order labels (5000 shuffles) that give at least the observed statistic:

| Quantity | Values compared | rms difference between the orders | p-value |
| :--- | ---: | ---: | ---: |
| Mean k per walker, cold chain | 16 | 1.050e-01 | 0.144 |
| Mean k per walker, hot chain | 16 | 4.659e-02 | 0.521 |
| P(k) per walker, cold chain | 112 | 1.219e-02 | 0.296 |
| P(k) per walker, hot chain | 112 | 5.744e-03 | 0.507 |
| Share of states that hold each start source | 32 | 2.620e-02 | 0.552 |
| Mean ln A of the bright start sources | 3 | 3.404e-02 | 0.477 |
| Mean f0 [mHz] of the bright start sources | 3 | 6.870e-06 | 0.999 |
| Mean ln L per walker, cold chain | 16 | 4.437e-01 | 0.732 |

Bright start sources: 3 of 32.

Mixing. The variance of a chain mean between the chains of one order is proportional to the autocorrelation time of that quantity, so the ratio of the two orders' variances is the ratio of their autocorrelation times (above 1: the two passes mix more slowly). The p-value is two-sided, from the same shuffles:

| Chain mean of | Variance between chains, two passes over joint pass | p-value |
| :--- | ---: | ---: |
| Mean k per walker, cold chain | 1.36 | 0.196 |
| Mean k per walker, hot chain | 1.27 | 0.355 |
| Share of states that hold each start source | 1.13 | 0.556 |
| Mean ln L per walker, cold chain | 0.96 | 0.850 |

## 4. A departure of f0 from its prior, in both orders

In the prior recovery of section 3 the f0 samples do not follow their uniform prior (Kolmogorov-Smirnov p-value
below 0.01 in every case), while the other seven parameters do. The two orders show the same departure and agree
with each other (permutation p-values 0.26 and 0.68 for the f0 histogram), so it does not come from the update
order.

Where it is: the density of f0 is too high next to the interior band edges and too low in the band centres. The
share of the samples within a quarter band width of an interior band edge is 0.468 (stretch probability 0) and
0.447 (0.5), against 0.417 for the uniform prior, with a scatter of 0.003 between chains.

A likely cause, not tested: an in-model step may take a source up to a quarter band width past the edge of its
band (`STFT_F0_LIMIT_FRACTION` in `gbbands.py`), and the source is assigned to the neighbouring band at the next
propose. The step into the neighbouring band's edge zone can start anywhere in the source's own band, but the
step back can only start from that zone, so the two directions do not balance.

How large it is in a run is not measured. The test has the likelihood off, where an in-model jump is as wide as
the cell. A source whose f0 posterior is much narrower than a quarter band width, and that does not sit at a band
edge, cannot make such a step.

## 5. On the cards

### The card check of the time-node limit

Both orders are compared with the time nodes as planned for production ("auto" below the band edge at
9.8588 mHz, the direct response above it). That limit passed its card check first (step 11907048.15, 2 A100):
the 74 tests of GBGPU `tests/test_stft_gb_dffr_time_nodes.py` pass on a card, and the prior RJ move runs its wide
classes within 3 % of the direct response (4096 bins: 1.12 s per pick round, 1.09 s with the direct response,
1.53 s with the time nodes and no limit).

### Smoke run with the two passes

The GB block of the profile run of 2026-12-12 (1733 bands, 32 walkers, 12 temperatures, 8000 leaves, 713 days,
2 A100), resumed from its stored state with `RJ_SWEEP_FIRST = True`: one propose of the prior RJ move and one of
the split-merge move, each pass ended after 20 pick rounds, free timers, time nodes with the limit (step
11907048.16, and step 11907048.17 after the fix below). The state of such a run is no sample and is not kept.

**A fault, found and fixed.** In the first smoke both moves stopped with an out-of-memory error when the
in-model buffer of the 4096-bin class was built. A buffer takes all the free memory of a card except the
headroom. Between the passes the move freed the memory pool of the current card only, so the 16.5 GiB block of
the RJ buffer stayed in the pool of the second card, and the in-model buffer found no room there. The joint
pass is not affected: before each class the move reads the free memory through a routine that frees the pools
of every card. The move now does the same between the passes and takes the slot count of the in-model buffer
from the memory that is then free. The CPU tests could not show this fault, since it needs two cards.

**The second smoke is clean.** Both moves run both passes in every class without an error. The slot counts of
the two passes are equal in 16 of the 18 class visits; in the first 64-bin unit of each move the in-model buffer
gets 25 and 52 slots fewer than the 16 327 of the RJ buffer, since slightly less memory is free at the second
reading. The in-model acceptance is 0.2997 (cold chain) and 0.2988 (all temperatures) in the prior RJ move,
against 0.2992 and 0.2986 in the profile run. The drift of the running likelihood sum after the capped
proposals is 32 (prior RJ) and 36 (split-merge), of the size the joint pass shows.

**Memory.** The peak memory of the cards with the two passes is 80 227 MiB and 79 767 MiB, against 80 841 MiB and
81 151 MiB in the profile run with the joint pass. The in-model calls of the 64-bin class hold about 16 200
sources and do not raise the peak. A joint round of that class holds fewer: about 13 000 by an estimate from
the leaf counts (the dead leaves are uniform in f0, so about 37 % of them fall in the 64-bin bands); the alive
picks of its joint rounds were not logged.

**First times per round** of the prior RJ move. The joint pass is given for comparison: the 64-bin class from
the profile run (synchronised timers), the wider classes from the card check of the time-node limit above (free
timers, the same settings as the smoke; the 256-bin class was not part of that check).

| Cell width [bins] | RJ step per round | In-model repeats per round | Alive picks per in-model round | Joint pass: time per round | Joint pass: alive picks per round |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 179 ms | 5.9 s | 16 180 | 5.5 s | about 13 000 (estimate) |
| 128 | 48 ms | 1.44 s | 807 | 1.16 s | 126 |
| 256 | 31 ms | 1.10 s | 197 | not measured | not measured |
| 512 | 27 ms | 1.05 s | 157 | 1.21 s | 24 |
| 1024 | 27 ms | 1.20 s | 363 | 1.24 s | 44 |
| 4096 | 26 ms | 1.21 s | 252 | 1.12 s | 9 |

In the wide classes an in-model round costs about what a joint round costs and holds 6 to 27 times as many
alive sources, so the in-model pass needs far fewer rounds; an RJ round costs 26 to 48 ms. The 512-bin unit
finished its in-model pass in 19 rounds and 23 s, against 328 rounds and 341 s for its joint pass in the profile
run. In the 64-bin class the in-model time per alive pick is 0.36 ms, against about 0.4 ms in a joint round
(with the estimate above), so its total changes little.
The split-merge move shows the same in-model times; its RJ step costs 0.29 to 0.40 s per round in the wide
classes and 3.3 s in the 64-bin class.

### The two orders compared

One run per order. Each run is a chain of three iterations from the stored state of the profile run (25
iterations), and each iteration holds one GB move kind: F-statistic RJ, then split-merge, then prior RJ. Every
move is one start of the run, so the state after a move is the start of the next. 2 A100, free timers, time
nodes with the limit.

**Status on 2026-12-14.** Both runs are complete, without an error or a memory fault. The run with the two
passes (`order_on`) is step 11907048.18. The run with the joint pass (`order_off`) is step 11907048.20 for its
F-statistic RJ move and step 11919698.0 for its split-merge and prior RJ moves; that second step ran on two
other A100 cards of the same node. In each order a move starts from the state that the previous move of the same
run stored, so the two orders start their first move from the same state and the later moves from equivalent
states.

**Time per move [s].**

| Move kind | Quantity | Joint pass (`order_off`) | Two passes (`order_on`) | Change |
| :--- | :--- | ---: | ---: | ---: |
| F-statistic RJ | Whole move | 3792 | 3757 | -1 % |
| | Search and setup before the first band unit | 2579 | 2542 | |
| | Proposals | 1084 | 1089 | |
| | of which 64-bin classes | 861 | 847 | |
| | of which wider classes | 212 | 230 | |
| Split-merge | Whole move | 5436 | 3092 | -43 % |
| | Search and setup before the first band unit | 747 | 771 | |
| | Proposals | 4560 | 2192 | |
| | of which 64-bin classes | 1214 | 1230 | |
| | of which wider classes | 3335 | 948 | |
| Prior RJ | Whole move | 3694 | 1318 | -64 % |
| | Proposals | 3558 | 1182 | |
| | of which 64-bin classes | 832 | 847 | |
| | of which wider classes | 2716 | 323 | |
| The three moves | Whole moves | 12 922 | 8167 | -37 % |

The three moves together run 1.58 times faster with the two passes. The gain lies in the wide classes of the
split-merge move (3.5 times faster) and of the prior RJ move (8.4 times faster). The F-statistic RJ move gains
nothing: its wide classes hold few dead leaves, so the joint pass needs only as many rounds as a cell has alive
sources (57 in the 4096-bin class), and the two passes add an RJ pass of the same length.

**The passes per width class**, summed over the two band parities.

| Move kind | Cell width [bins] | Joint pass: rounds | time [s] | RJ pass: rounds | time [s] | In-model pass: rounds | time [s] |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| F-statistic RJ | 64 | 189 | 861 | 189 | 69 | 131 | 779 |
| | 128 | 24 | 44 | 24 | 7 | 24 | 42 |
| | 256 | 22 | 31 | 22 | 6 | 22 | 30 |
| | 512 | 18 | 24 | 18 | 3 | 18 | 22 |
| | 1024 | 31 | 39 | 31 | 4 | 31 | 38 |
| | 4096 | 57 | 75 | 57 | 5 | 57 | 73 |
| Split-merge | 64 | 152 | 1214 | 152 | 447 | 130 | 783 |
| | 128 | 215 | 257 | 220 | 62 | 24 | 43 |
| | 256 | 408 | 354 | 407 | 77 | 21 | 30 |
| | 512 | 354 | 341 | 338 | 71 | 18 | 23 |
| | 1024 | 628 | 687 | 593 | 153 | 31 | 38 |
| | 4096 | 1626 | 1696 | 1645 | 377 | 57 | 74 |
| Prior RJ | 64 | 158 | 832 | 152 | 68 | 129 | 778 |
| | 128 | 219 | 205 | 216 | 14 | 24 | 43 |
| | 256 | 395 | 288 | 398 | 17 | 21 | 30 |
| | 512 | 334 | 280 | 331 | 12 | 17 | 21 |
| | 1024 | 601 | 541 | 599 | 20 | 29 | 37 |
| | 4096 | 1662 | 1402 | 1658 | 54 | 58 | 75 |

**The 64-bin class.** With the two passes it takes -14 s, +16 s and +15 s against the joint pass (F-statistic
RJ, split-merge, prior RJ), less than the scatter between its two units within one move of the joint pass (31 s,
39 s and 20 s). The second buffer build of a move (108 s to 113 s for all builds, against 56 s to 59 s) is offset
by the fuller in-model rounds: about 16 200 alive sources per call. The plan's rule for
`RJ_SWEEP_FIRST_MIN_WIDTH` (128 if the 64-bin class loses more than this scatter) therefore keeps it at 0.

**Acceptance, source counts and drift.**

| Quantity | Move kind | Joint pass (`order_off`) | Two passes (`order_on`) |
| :--- | :--- | ---: | ---: |
| In-model acceptance, cold chain / all temperatures | F-statistic RJ | 0.2982 / 0.2973 | 0.2980 / 0.2973 |
| | Split-merge | 0.2978 / 0.2971 | 0.2973 / 0.2969 |
| | Prior RJ | 0.2972 / 0.2967 | 0.2974 / 0.2968 |
| RJ acceptance, all temperatures | F-statistic RJ | 0.0005 | 0.0005 |
| | Split-merge | 0.0082 | 0.0082 |
| | Prior RJ | 0.0304 | 0.0303 |
| Split acceptance, cold chain / all temperatures | Split-merge | 0.0422 / 0.0089 | 0.0461 / 0.0091 |
| Merge acceptance, cold chain / all temperatures | Split-merge | 0.0005 / 0.0078 | 0.0004 / 0.0078 |
| Swap acceptance | F-statistic RJ | 0.5975 | 0.5980 |
| | Split-merge | 0.5968 | 0.5982 |
| | Prior RJ | 0.5955 | 0.5974 |
| Alive sources after the move, all temperatures | F-statistic RJ | 2 136 810 | 2 136 700 |
| | Split-merge | 2 132 958 | 2 132 956 |
| | Prior RJ | 2 125 719 | 2 125 926 |
| Likelihood drift after the proposals | F-statistic RJ | 69.7 | 66.5 |
| | Split-merge | 66.0 | 76.1 |
| | Prior RJ | 65.1 | 70.8 |
| Peak memory of the two cards [MiB] | first move / later moves | 80 301 / 81 111 and 80 035 / 80 251 | 80 233 / 80 233 |

Per width class (`order_run_bands.py`), the accepted RJ proposals of the two orders differ by at most 2.1 times
their counting scatter, in 23 comparisons (classes with accepted proposals, cold chain and all temperatures, three
moves); about one value beyond 2 is expected in that many. The largest is the cold chain of the prior RJ move: 26
births and deaths accepted against 13, all in the 64-bin class. The in-model acceptance agrees within 0.008 in
every class. The drift of the running likelihood sum is of the same size in both orders and in the profile run
(46 to 72).

**A limit of the stored state for the RJ numbers of the cold chain.** The cold chain of the stored state holds
7987 alive sources per walker on average, of the 8000 leaves of a walker; some walkers hold 8000. It grew to
this from the 6616 sources of the start in 25 iterations. A walker of the cold chain then has 0 to 30 dead
leaves, so it can hardly propose a birth, and the RJ acceptance of the cold chain says little in either order.
The hotter chains are not at this limit (7474 down to 2602 alive sources per walker), so the comparison of the
RJ acceptance rests on them.

**What one iteration per move can and cannot show.** These runs measure time, memory, and the acceptance and
source counts of one move of each kind. They cannot show a difference in mixing over many iterations; that rests
on the CPU tests of section 3, which resolve a factor of about 1.5 to 2 in the mixing measures and found none.

**Against the profile run.** Before `order_off` was complete, the profile run stood in for the joint pass. It
overstated the joint pass: its timers were synchronised and its time nodes had no limit, so its classes above
10 mHz ran slower. For the F-statistic RJ move the whole gain against it came from the time-node limit (wide
classes 345 s to 359 s there, 212 s in `order_off`), and the wide classes of the prior RJ move took 3822 s there
against 2716 s in `order_off`.

**Next lever, not built.** The RJ pass of the split-merge move visits every leaf, but a dead pick makes no
proposal in that move: its RJ pass takes 740 s in the wide classes and 447 s in the 64-bin class. A pass over
the alive leaves only would remove most of the wide-class part.

### Decision

On 2026-12-14 the two passes became the default: `RJ_SWEEP_FIRST = True` and `RJ_SWEEP_FIRST_MIN_WIDTH = 0`.
The rule set before the runs was to switch the order on if the three moves together are faster, the CPU tests
pass, and the acceptance and source counts of the two orders agree; all three hold. The minimum width stays 0,
since the 64-bin class loses less than the scatter between its two units. `RJ_SWEEP_FIRST = False` still gives
the joint pass, bit for bit as before the change (section 1).

## 6. The RJ pass of the split and merge move

In the split and merge move a pick proposes only at a member of its cell, an alive source with f0 inside the band's
edges. The RJ pass of the two passes picked every leaf in turn, most of them dead birth candidates: in the run with
the two passes the split and merge move made 937 249 picks without a primary, and its RJ pass took 3203 rounds and
740 s in the wide classes. Since 2026-12-14 the RJ pass of this move picks, per round and cell, the next member in
the cell's random order and uses up the leaves before it (`README.md`, "The RJ pass of the split and merge move").

**The other paths are unchanged.** Seeded proposes against references recorded before the change are identical in all
28 stored arrays for the prior RJ move in both orders and for the split and merge move in the joint pass. With the
picker of the base class restored, the split and merge move's two passes reproduce their own reference bit for bit;
with the new picker they differ, as they must, with proposal counts of the same size.

**Unit tests** (`tests/test_gb_update_order.py`, 11 tests): in each propose of the split and merge move every leaf is
used up exactly once, the picks are the members at their turn, every skipped leaf was no member at that moment, some
leaves are skipped, and no pick lacks a primary. The joint pass still picks every leaf, and the scheduler retires a
cell when all its leaves are used up.

**The new picker against the old one on the CPU.** Prior recovery at beta = 0 is not possible for this move: its
amplitude draw has the precision beta M plus a ridge in proportion to it. In its place, chains of the CPU fixture
with the DFFR response compare the two pickers directly, both with the two passes: 8 chain seeds of 6000 proposes per
picker, in the posterior case (weak sources) and at a low band temperature (every band at beta = 0.05, where the prior
on the source count dominates). The CPU path stopped these chains at first, with the old picker as with the new: when
the precision of a pair's amplitude Gaussian is not positive definite, numpy raises for the whole batch, where cupy
leaves NaN in the row and the move makes no proposal there. The chains below gave the CPU the GPU's behaviour, for
both pickers alike.

Chains of 6000 proposes, the first 300 left out; the values after +- are the standard deviations between the 8
chains of a picker (`chain_report.py --compare picker`, report in `global_fit_dev/results/gb_update_order`).

| Case | Picker | Mean k, cold | Mean k, hot | RJ acceptance, cold | RJ acceptance, hot | In-model acceptance, cold | tau of k, cold [proposes] | s per propose |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Posterior | every leaf | 2.13 +- 0.09 | 2.16 +- 0.15 | 0.0193 +- 0.0012 | 0.0142 +- 0.0007 | 0.3179 +- 0.0061 | 379 | 0.185 |
| Posterior | members | 2.06 +- 0.09 | 2.04 +- 0.09 | 0.0196 +- 0.0006 | 0.0137 +- 0.0007 | 0.3175 +- 0.0017 | 295 | 0.167 |
| Low beta | every leaf | 2.84 +- 0.24 | 2.79 +- 0.27 | 0.0022 +- 0.0003 | 0.0021 +- 0.0002 | 0.4292 +- 0.0005 | 1100 | 0.224 |
| Low beta | members | 2.78 +- 0.53 | 2.65 +- 0.25 | 0.0021 +- 0.0002 | 0.0021 +- 0.0002 | 0.4287 +- 0.0008 | 1067 | 0.223 |

Agreement of the two pickers, permutation tests over the picker labels (5000 shuffles), p-values:

| Quantity | Posterior | Low beta |
| :--- | ---: | ---: |
| Mean k per walker, cold chain | 0.752 | 0.806 |
| Mean k per walker, hot chain | 0.145 | 0.306 |
| P(k) per walker, cold chain | 0.935 | 0.625 |
| P(k) per walker, hot chain | 0.272 | 0.213 |
| Share of states that hold each start source | 0.789 | 0.160 |
| Mean ln A and f0 of the bright start sources (7 at beta = 1, none at 0.05) | 0.446, 0.426 | none |
| Mean ln L per walker, cold chain | 0.103 | 0.362 |

Mixing, the ratio of the variances of chain means between the chains (members over every leaf; it is the ratio of the
autocorrelation times): posterior 0.92, 0.71, 0.71, 0.83 for the mean k (cold, hot), the share of start sources and
ln L, p 0.29 to 0.74; low beta 1.10, 0.98, 1.24, 1.05, p 0.27 to 0.92.

No difference between the pickers is resolved, in the source counts and their distribution, the recovered sources,
ln L, the acceptance or the mixing. The resolution is limited: at beta = 0.05 the source count of a walker has an
autocorrelation time of about 1100 proposes, so a chain holds about 5 independent values of it. Rows whose amplitude
precision was not positive definite: 290 and 235 (posterior, every leaf and members), 41 and 20 (low beta), none of
which stopped a chain.

**On the cards.** One split and merge move with the new picker, from the stored state of the profile run, against the
split and merge move of the run with the two passes (2 A100, free timers, time nodes with the limit):

| Quantity | Old picker (`order_on`) | New picker (`split_merge_members`) |
| :--- | ---: | ---: |
| Whole move [s] | 3092 | 2363 |
| Search and setup before the first band unit [s] | 771 | 701 |
| Proposals [s] | 2192 | 1535 |
| RJ pass of the wide classes [s] | 740 | 91 |
| RJ pass of the 64-bin class [s] | 447 | 443 |
| Pick rounds, all passes | 3636 | 592 |
| Picks without a primary | 937 249 | 0 |
| Splits proposed, all temperatures | 502 972 | 505 617 |
| Merges proposed, all temperatures | 1 064 482 | 1 062 941 |
| Split acceptance, cold chain / all temperatures | 0.0461 / 0.0091 | 0.0377 / 0.0094 |
| Merge acceptance, cold chain / all temperatures | 0.0004 / 0.0078 | 0.0007 / 0.0077 |
| In-model acceptance, cold chain / all temperatures | 0.2973 / 0.2969 | 0.2980 / 0.2972 |
| Likelihood drift after the proposals | 76.1 | 71.7 |
| Peak memory of the two cards [MiB] | 80 233 / 80 233 | 80 081 / 79 379 |

RJ pass per width class, rounds and seconds, summed over the two band parities:

| Cell width [bins] | Old picker | New picker |
| ---: | ---: | ---: |
| 64 | 152 rounds, 447 s | 136 rounds, 443 s |
| 128 | 220 rounds, 62 s | 26 rounds, 19 s |
| 256 | 407 rounds, 77 s | 22 rounds, 13 s |
| 512 | 338 rounds, 71 s | 18 rounds, 8 s |
| 1024 | 593 rounds, 153 s | 31 rounds, 14 s |
| 4096 | 1645 rounds, 377 s | 80 rounds, 37 s |

The move makes the same number of proposals and takes 24 % less time; the RJ pass of the wide classes runs 8 times
faster. The 64-bin class gains little: its cells hold on average less than one dead leaf. The two moves start from
different states of the same chain (the run with the two passes made an F-statistic move first), so their acceptance
rates compare loosely. In the cold chain the splits agree within their counting scatter (85 of 2254 against 55 of
1192), the merges do not (125 against 71 accepted of about 178 000). The cold chain's merge acceptance also moved from
move to move in the profile run (0.0015 to 0.0024), and the CPU chains above compare the two pickers on the same data.

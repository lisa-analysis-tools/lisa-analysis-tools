# Validation

What has been tested against what, and how well it agrees. And, just as important,
[what has not been checked](#what-has-not-been-checked). It is for somebody who wants to know how far to trust
a result.

All numbers are for simulated signals that lisatools or a sister package makes itself, unless a row says
"published". They were measured in the last months of 2026, on CPUs. Most rows
name the test that shows it. The tests are in the folder
[`tests`](https://github.com/lisa-analysis-tools/lisa-analysis-tools/tree/dev/tests) of the source code, and GitHub
runs them for every change, on a CPU. The [end of this page](#run-a-test-yourself) says how to run one.

Three words:

- **Error in power**: |difference|² over |signal|², added up over all frequencies. For a source with
  signal-to-noise ratio SNR, the log-likelihood at the true parameters is too low by about half of
  this number times SNR². So 1e-6 costs 0.005 at SNR 100.
- **Mismatch**: 1 minus the normalised overlap of two signals. It is half the error in power if the
  amplitudes agree.
- **Width**: the standard deviation of a posterior. A shift of 0.1 widths cannot be seen in a plot.

## Waveforms and the response of LISA

"Independent" means: by other people. "Other route" means: another calculation in our own packages, which shares
little code with the one that is tested.

| What | Against | Agreement | Test |
|---|---|---|---|
| Wavelet transform (WDM), its inverse, and the noise of its pixels | **independent**: the package [domania](https://github.com/nsgs-analysis-center/domania) 3.0.1 | 6e-16 of the largest value. The conventions are the same by design, the code is not | `test_wdm_domania_crosscheck.py` |
| Massive black hole binaries, waveform PhenomHM of BBHx, 6 modes | **independent**: LALSimulation | 7e-14 in the amplitude, 1e-11 rad in the phase, after a common shift in time and phase | `test_phenomhm_amplitude.py` in BBHx |
| Physical constants | **independent**: the package `lisaconstants` | identical | `test_lisaconstants_values.py` |
| Galactic binaries, X, Y, Z of TDI 2; 0.5 to 20 mHz, three months to two years, equal and ESA orbits | other route: the response in the time domain, sample by sample | error in power 1e-9 to 1e-5 at the frequencies of the template; up to 2e-4 counting the far wings, which the template leaves out | `test_gb_waveform.py`, `test_waveform.py` in GBGPU |
| Massive black hole binaries, response in the frequency domain (BBHx) | other route: the response in the time domain, 18 sky positions | mismatch 7e-9 to 7e-5 | `test_response_time_domain.py` in BBHx |
| Massive black hole binaries in the fit: waveform PhenomTHM, X, Y, Z of TDI 2 | other route: the waveform at the exact delayed times, without a grid in time; 6 binaries of 3e5 to 1e7 solar masses, 90 days, a sample every 2.5 or 5 s | mismatch below 6e-9, and no parameter off by more than 0.003 widths at SNR 1000. Lighter ones: [Open TODOs](todos.md#physics-and-accuracy). With `USE_TDIONFLY=1` the mismatch is 1e-11 to 2e-5 from 1e6 solar masses on, and up to 0.5 below | `test_mbh_paths_accuracy.py` |
| Extreme mass-ratio inspirals: the fast template of the fit | other route: the sum over all modes in the time domain; three sources, 30 days | mismatch 6e-6 to 2e-5 | `reference/test_emri.py` |
| Stellar-mass binaries: the fast template from a table | other route: the exact template | mismatch 2e-8 | `test_stock_waveform_alignment.py` |
| The response does not depend on the frame (ecliptic or equatorial) in which sky and orbits are given | itself | the same signal. If only the angles are changed, it is not | `test_orbit_frames.py` |
| Stochastic background, power in X, Y, Z, A, E, T and the correlation of X and Y | other route: plane waves from all directions through the links of a triangle | 1 to 2 % below 3 mHz. At 10 mHz the model is 10 % too large | `test_background_response.py` |

Two of these comparisons found errors:

- **BBHx 1.1.0 to 1.2.5: the frequency-domain response is wrong** (two arms exchanged, one delay counted twice). If you
  analysed data from another code with it, check your results. The ready-made global fits do not use it.
- **A stochastic background was 4.8 times too weak in TDI 2** in development versions of lisatools before 2027. See the
  [changelog](https://github.com/lisa-analysis-tools/lisa-analysis-tools/blob/dev/CHANGELOG.md).

## The fast likelihoods

A global fit computes a very large number of likelihoods, so it uses short cuts. Here is what they cost.

**Nothing is left at the true parameters.** Data without noise, 90 days, minus the template that the fit itself uses, at the
parameters with which the data were made. A perfect code leaves ln L = 0:

| Source | SNR | Left over, of the power | ln L |
|---|---|---|---|
| 2 galactic binaries | 27 | 1.4e-6 | −5e-4 |
| 40 verification binaries | 110 | 1.4e-6 | −8e-3 |
| massive black hole binary | 3285 | below 1e-13 | −4e-7 |
| extreme mass-ratio inspiral | 10 | 1.2e-6 | −6e-5 |
| stellar-mass binary | 0.5 | 1.1e-7 | −1e-8 |

Data and templates of the last three come from closely related code, so this tests the fit and not the waveforms. For galactic
binaries the two are separate (`test_synthetic_binaries_null.py`).

**The signal heterodyne** of the galactic binaries compares a proposal with a reference close by. Its error in a
*change* of the log-likelihood is a fixed share of this change. It grows with the distance from the reference, which
is measured in radians of phase over the whole observation:

| Distance | 5 rad | 20 rad | 40 rad | 80 rad |
|---|---|---|---|---|
| 90 days, 5 mHz | 0.00004 | 0.0005 | 0.002 | 0.008 |
| 270 days; 1, 5 and 20 mHz | 0.0001 | 0.0006 | 0.002 | 0.009 |
| 720 days, 5 mHz | 0.0005 | 0.001 | 0.003 | 0.01 |

A step may end at most 40 rad away. In tests no accepted step was more than 20 rad away, and its error was 0.0001 to 0.001 in the
middle and 0.02 at most. After every operator the stored log-likelihood is computed from the complete residual again, so the errors do not
add up.

**Modes of an EMRI that are left out.** This is the largest approximation that you control. The weakest
modes are dropped, up to about the fraction `emri.eps` of the power. One source (10⁶ and 10 solar masses,
spin 0.5, eccentricity 0.3), compared with 1e-7:

| `emri.eps` | Mismatch, weighted with the noise | Largest possible shift of a parameter at SNR 50 |
|---|---|---|
| 1e-2 | 6e-2 | 17 widths |
| 1e-3 | 9e-3 | 7 widths |
| 1e-4 | 1.4e-3 | 2.7 widths |
| **1e-5, the default** | 1.5e-4 | 0.9 widths |

The last column is an upper bound: it holds for the combination of parameters that reacts most. It is SNR × √(2 × mismatch), so
it grows with the SNR, and at SNR 20 the default costs at most 0.35 widths. For a loud source take a smaller `emri.eps`, which is
slower.

## Simulated sources come back

| What | Result | Test |
|---|---|---|
| One galactic binary at 5 mHz, SNR 8 to 60, data of 90 to 720 days, against an exact sampler with a simple model of the signal | the width of the frequency derivative is 1.00 to 1.02 times the exact one (± 0.01) | `test_sighet_gate_center.py` tests the rule |
| One known binary with SNR 20, against its exact posterior | every mean within 0.04 widths, about two standard errors | `test_vgb_kept_matrix.py` tests the rule |
| One galactic binary at 10, 5 and 3 mHz, with the optional prior for two groups (detached binaries, and those whose frequency falls because one star loses mass to the other), against a separate sampler | chirp mass and distance within 0.08 widths; probability of the second group 0.19 instead of 0.23 in the worst case | measured once; `test_gb_two_groups.py` tests the prior |
| A source in noise, sampled by the default operator `SliceMove` | mean and covariance as in the exact posterior | `test_slice_move.py` |
| A sine wave and the unknown level of the noise together | mean and width as in the exact joint posterior | `test_single_walker_fit.py` |
| Five galactic binaries in three days of data, births and deaths on, three random seeds | three of the five found by every walker | measured once |
| Three galactic binaries in two weeks of data, empty start, twelve random seeds with four walkers each | after 60 iterations 47 of the 48 walkers have these three and no others. The last one has a fourth | [the run to read](../concepts/how_the_global_fit_works.md#and-the-result) |

**Published**, with an earlier version of this fit, which differs in many parts from the present one: *Sangria*, a public set of
simulated LISA data with one year of black holes, galactic binaries and unknown noise. All 15 massive black hole binaries of the
training data were recovered, and 6 in the blind data. Of about 12,000 galactic binaries in the catalogue, some 8,000 were
detections with high confidence
([Katz et al. 2024](https://arxiv.org/abs/2405.04690)).

## The sampler against known answers

A sampler can be wrong and look healthy. So its parts are run on problems whose answer is known.

| What | How | Result | Test |
|---|---|---|---|
| Births and deaths: the density with which each kind of birth is proposed | compared with its own draws | right to a few per cent, for every kind. The test notices a constant that is 5 % wrong | `test_birth_densities.py` |
| The number of galactic binaries | a model with a known number: 16.05 on average in 40 places | 16.04 ± 0.03 | `test_free_places.py` |
| | an infinite temperature, so that only the prior counts: 50 on average in 100 places | 50.1 ± 0.2 | `test_gb_two_groups_fit.py`, small version |
| Priors come back, same run | chirp mass, ratios, frequencies | yes, but for the chirp mass: its mean is off by 0.1 widths of the prior | the same |
| Exchange between temperatures | all arrangements of a small ladder, counted | the distribution stays as it is | `test_vertical_ladder_pass.py` |
| The step of a galactic binary, whose size depends on where the chain was | 13 runs with one binary each | inclination off by 0.022 ± 0.007 widths, amplitude by 0.026 ± 0.008, frequency and position right to 0.007 | `test_gb_prior_width.py` tests the rule |
| The single-walker test fit | **independent**: the package enchilada 0.4, same blocks and seed | 2e-16 in every parameter of 12 cycles | `test_single_walker_fit.py` |
| Blocks of enchilada in a fit with several walkers (`fit.add_block`) | **independent**: enchilada 0.4, same blocks and random numbers, one walker; and with four walkers the posterior of a signal and its noise, known exactly | 2e-14 in every parameter of 50 cycles; means and widths within their statistical errors | `test_external_block.py` |
| A run that is stopped and continued | its own log-likelihood | differs by less than 1e-13 | `test_store_record.py` |

The row about the step of a galactic binary is a known, small error: strictly, the size of a step must not depend on the history of
the chain.

## The noise model

| What | Against | Agreement | Test |
|---|---|---|---|
| Covariance of X, Y, Z for arms of different length | the formula for equal arms, in that limit | better than 1e-13 in the median, and than 1e-9 everywhere | `test_unequal_arm_noise.py` |
| The same, arms of different length | the compiled code, which is written in another way | better than 1e-10 | `test_unequal_arm_noise.py` |
| Its form in wavelets | **independent**: domania | 6e-16 | `test_wdm_domania_crosscheck.py` |
| Simulated noise with moving arms, in the time domain | the covariance that the fit assumes | within 3 %, the limit of the test; one standard error is 0.5 % | `test_unequal_arm_synthetic.py` |
| A noise fit on its own simulated data | | the likelihood is highest near the true levels | `test_noise_globalfit.py` |

## What has not been checked

**Hardware**

- **GPUs.** The corrections of the last weeks of December 2026 have run on CPUs only. The tests on GitHub have no GPU, and the
  tests that compare CPU and GPU are run by hand.
- Several computers, and several processes for one walker, outside of short tests.

**The fit as a whole**

- **Many simulated skies.** The proof that error bars are right is to fit many data sets with known sources and to count how
  often the truth is inside (a *P–P plot*). This has not been done for the global fit, and not for galactic binaries with
  births and deaths.
- **Two long runs with different random seeds** have not been compared.
- **A blind search for all kinds of sources.** The fit looks for galactic binaries only. Black holes, EMRIs and stellar-mass
  binaries have to be given to it. In the tests they start at or near their true parameters.
- **Many binaries that overlap.** The comparisons with exact posteriors have one binary at a time. In a crowded band, nobody knows
  the exact answer. That the *number* of binaries comes out right has been shown with models and priors, not with a real
  likelihood.
- Another global fit on the same data.

**Physics**

- **The waveform models themselves.** We test that our code does what the models say. How close PhenomTHM, PhenomHM or the EMRI
  amplitudes of FastEMRIWaveforms are to nature is the subject of the papers on these models.
  `lisatools_citations` prints them.
- **Real detector noise.** Gaps, glitches, noise that changes with time, and laser noise that is left over are not modelled. The only
  change with time is the foreground of the Galaxy, and the length of the arms.
- **The instrument noise has two numbers**, one for the optical system and one for the accelerations. If the true noise has another
  shape, the sources will take up a part of the difference. How much has not been measured.
- **The meaning of the amplitude of the galactic foreground** is not settled, see [Open TODOs](todos.md#physics-and-accuracy). It does not
  matter as long as you compare fits of lisatools with each other.
- **Fits in the frequency domain.** The ready-made fits use wavelets. A fit of galactic binaries in the frequency domain compares
  tapered data with templates without a taper by default. By calculation this is about 2 % of the power.

**Results of older versions**

The tests above have found errors in development versions of 2026 that changed results: births and deaths of galactic binaries
in runs that began with the results of an earlier run (a *warm start*), frequency derivatives whose posterior was up to 13 % too narrow, and verification binaries that did not move. If you have a run
from before January 2027, read the section for users of a
development version in the
[changelog](https://github.com/lisa-analysis-tools/lisa-analysis-tools/blob/dev/CHANGELOG.md) before you use it.

## Run a test yourself

You need the source code and the extras of the sources in question, see [Install](../start/install.md).

```sh
cd LISAanalysistools
pip install pytest domania
python -m pytest tests/test_wdm_domania_crosscheck.py tests/test_gb_waveform.py
```

A test that needs a package or a file that you do not have is *skipped*. That is not a pass: `pytest -rs` prints the reasons. The
tests of EMRIs need a file of 5.1 GB, which `few_files fetch` gets.

The comparisons marked "measured once", and the tables without the name of a test, are described in the pull requests
[121](https://github.com/lisa-analysis-tools/lisa-analysis-tools/pull/121),
[131](https://github.com/lisa-analysis-tools/lisa-analysis-tools/pull/131),
[143](https://github.com/lisa-analysis-tools/lisa-analysis-tools/pull/143),
[144](https://github.com/lisa-analysis-tools/lisa-analysis-tools/pull/144),
[146](https://github.com/lisa-analysis-tools/lisa-analysis-tools/pull/146),
[149](https://github.com/lisa-analysis-tools/lisa-analysis-tools/pull/149) and
[150](https://github.com/lisa-analysis-tools/lisa-analysis-tools/pull/150), with the settings that were used.

Have you compared lisatools with another code? We would like to add it here, also if the two disagree: open an
[issue](https://github.com/lisa-analysis-tools/lisa-analysis-tools/issues).

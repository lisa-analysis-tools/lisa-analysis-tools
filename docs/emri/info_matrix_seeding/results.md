# Seeding EMRI walkers from the information matrix: results

The evidence behind the settings of the information-matrix seeding of an EMRI block ([`README.md`](README.md)
describes it), from December 2026.

- **Source and run:** EMRI source 7 of the mojito light data, with the configuration of the EMRI and noise run
  `test_emri_psd_runtime_act_ensemble`: `EMRITDIWaveform`, `mode_selection_threshold` 1e-3 in the likelihood, 60
  walkers, 4 temperatures (the EMRI ladder has one rung, every beta is 1), and the noise built as the engine
  builds it. Sampling basis: `log_m1, m2, a, p0, e0, d_L, cos_qK, phiK, Phi_phi0, Phi_r0, alpha, sin_delta`.
- **Reference:** the cold chain of that run, 4860 samples after the first 100 steps. Its start was a per-parameter
  spread of 1e-6 on the first five parameters and 1e-3 on the others.
- **Hardware:** one A100 for the waveform work; the sample-file checks ran on CPU.
- **Two measures.** A covariance is compared with the chain's by the smallest and the largest ratio of their
  variances over all directions of parameter space (1 and 1 for equal matrices), and by the ratio of the standard
  deviations per parameter. A set of walkers is measured by its waveform distance
  $\langle \delta h | \delta h \rangle$ from the centre, half of which is the drop in log-likelihood without noise;
  a Gaussian in 12 linear parameters has a median of 11.3.

## The directions

At the likelihood's mode threshold (1e-3), 651 waveforms, about 6 minutes:

| matrix | smallest eigenvalue | step change | variance ratio to the chain | sigma over the chain's |
| --- | --- | --- | --- | --- |
| along the parameters (first pass) | 6.5e-6 | | 0.001 to 1.359 | `p0` 0.07, `log_m1` 0.21 |
| refined, third pass | 0.328 | 7.4 % | 0.526 to 1.355 | 0.82 to 1.10 (`d_L` 0.82, `cos_qK` 0.86) |

The first row is the matrix along the parameters with unit-distance steps. The generator's own route without
`refine_passes`, with its ladder of steps, was not run on the real waveform (see the last section).

## The mode threshold

Twelve matrices along the refined directions, varying the derivative step and the stencil:

| `mode_selection_threshold` | lowest variance ratio to the chain | highest | sigma over the chain's |
| --- | --- | --- | --- |
| 1e-3 | 0.096 (step 0.3), 0.173 (0.5), 0.277 (1), 0.423 (2), 0.515 (3) | | `d_L` 0.65 to 0.84 |
| 1e-5 | 0.576 to 0.589 for all six choices | 1.324 to 1.334 | 0.96 to 1.09 (`d_L` 0.97 to 0.99) |

At 1e-3 the matrix depends on the step: the waveform is not smooth at the one-sigma scale. At 1e-5 it does not,
which is why `waveform_kwargs` lowers the threshold for the matrix alone.

What is left at 1e-5, read off the chain:

- The 0.59 direction is extrinsic (`d_L`, `cos_qK`, `phiK`). The chain is heavy-tailed along it (excess kurtosis
  +1.9), so a Gaussian cannot have both its core and its variance.
- The 1.33 direction is intrinsic (`log_m1`, `m2`, `a`, `p0`, `e0`). The chain is Gaussian and stationary along it
  (kurtosis 0.00, both halves 1.00). **Unexplained.** It is about twice what the chain resolves between its
  halves, and it is not the noise level: the sampled noise sits on the injection to 0.02 % and 0.12 %.

## The seeds

Waveform distance of 60 walkers from the maximum-likelihood sample of the chain:

| walkers | median | 16 to 84 % | largest |
| --- | --- | --- | --- |
| refined covariance | 12.6 | 8.9 to 15.7 | 31.9 |
| samples of the chain | 12.9 | 8.3 to 17.4 | 27.7 |
| the run's per-parameter spread | 8452 | 6177 to 9526 | 12590 |
| covariance along the parameters | 10.1 | | |

The seeds of the refined matrix sit where the chain sits. The per-parameter spread starts about 4000 units of
log-likelihood lower. The covariance along the parameters is too narrow, not misplaced.

## Through a run's own seeding

A scratch copy of the run's configuration with the settings of the README (`refine_passes: 5`,
`distance_cap: 1.0`, threshold 1e-5 for the matrix, no `fallback_spread`), through `load_run`, `build_curr_info`
and `GlobalFit.load_info`, around the catalogue values:

| quantity | value |
| --- | --- |
| time of the covariance | 277 s, the first waveform call included |
| passes | 3 of 5; smallest eigenvalue 0.933, step change 0.8 % |
| condition number | 3.8e7 |
| distance cap | 25 waveforms, no direction capped |
| walkers | 4 temperatures of 60, none outside the prior, no fallback, no warning |
| waveform distance from the search point, per temperature | median 11.98, 11.69, 12.31, 11.14 (largest 33) |
| covariance against the chain | variance ratio 0.487 to 1.576, sigma within 0.98 to 1.09 |

- The keywords reach the waveform: $\langle h | h \rangle$ is 4273 as the likelihood calls it and 4398 at
  threshold 1e-5, 0.27 s and 0.34 s per call.
- The variance ratios are wider than in the first table. The search point here is the catalogue value, up to 2.6
  chain sigmas from the chain's mean; whether that offset is the cause was not separated.
- The same matrix at the likelihood's threshold, without the keywords: 148 s, 3 passes, smallest eigenvalue
  0.854, step change 12.7 %, variance ratio 0.404 to 1.338, sigma within 0.84 to 1.09 (`d_L` 0.86, `cos_qK`
  0.84). It works, and is the worse of the two.

## Sample files

On CPU, with the EMRI transform and the covariance of the table above. The distances of this section are not
waveform distances: they are the squared distance of a walker from the mean of the file's rows, in units of the
covariance of those rows (median over 60 walkers; 11.3 for a Gaussian in 12 parameters).

| check | result |
| --- | --- |
| a written file read back by a `samples` search | exact, 2.9e-15 of the samples' spread (5000 rows of 14 columns) |
| walkers drawn by the `samples` search, mixture fitted on raw samples | 2.2e7 |
| the same, mixture fitted on scaled samples | 12.0 (the file's own rows: 11.3) |
| a folder with that file and the chain as the file of a second source | 11.0 and 11.1 (own rows: 11.3 and 11.1) |

The reader cuts every source to the rows of the smallest file. With the file above next to a second file of
its first 64, 500 or 5000 rows, the walkers of the first source sit at a median of 5.2, 9.9 and 10.6 (one draw of
60 walkers each): a short file narrows the seeds of the others, to about 0.7 of the width at 64 rows.

The raw fit failed because its regularisation, 1e-10, is added to the variances: the inflation of each sigma
followed $\sqrt{1 + 10^{-10} / \sigma^2}$, 47 for `e0`. With the chain as the samples it gave 1.9e7.

The fit is shared with the MBHB and GB `samples` seeding, so it was checked on the 20 sources of an MBHB search
(first 5000 rows each, sky in the LISA frame, 2 to 8 separated modes per source):

| fit | weight in the wrong mode, median | largest | width inside a mode, draws over samples, median |
| --- | --- | --- | --- |
| raw, fit seed 42 | 1.7 % | 20.8 % | 1.03 |
| raw, fit seed 43 | 1.3 % | 19.5 % | 1.02 |
| scaled, fit seed 42 | 1.0 % | 16.4 % | 1.02 |

- Per source the misplaced weight changes by 0.49 points between the two raw seeds and by 0.16 from raw to
  scaled: the scaling is inside the scatter of the fit.
- The scaling is a linear map, and with the same start and no regularisation the raw and the scaled fit agree to
  1e-9 in weights, means and covariances. The start (k-means++) and the regularisation are the two parts that
  depend on the scale.
- Not caused by the scaling, and not changed: the priors of the mixture add (variance of all the samples +
  (mode mean - overall mean)$^2$) / rows of the mode to the variance of each mode. On a toy with a mode of 900
  rows the fitted variance is 1.077 times the sampled one at 10 widths apart (predicted 1.080) and 1.703 at 30
  (predicted 1.709). The MBHB samples are consistent with it, though the formula was checked on the toy only:
  with the raw and with the scaled fit, the widest parameter of a mode is 4 times too wide for the median
  source and about 50 times for three of the 20 (259 times for one parameter of the source with 8 modes, in
  the scaled fit). The excess falls with the rows per mode; the fit takes the first 5000 rows of a file that
  holds 125000 per source.

## Tests

| check | result |
| --- | --- |
| new unit tests (49): the directions on a toy on which the plain axes fail, the generator, the block's settings, the log line, the scaled mixture, the sample files | pass; written before the code they test |
| the 26 test modules that touch the search interfaces, the mixture, the matrix or the block schema (744 tests) | 15 fail, the same 15 as on the base commit without this work |

## Not checked

- A sampling run from these seeds (acceptance, length of the burn-in).
- The generator's route without `refine_passes` (ladder of steps) on the real waveform.
- The settings of the README were loaded through the run schema (CPU backend); the `samples` block was built by
  hand on CPU, not started as a run.
- The writer of the sample files through a run's own seeding on a card, and several EMRIs at once: the files were
  written from a saved covariance on CPU.
- More than one source and one noise realisation; `point_estimate` searches; temperatures other than 1 on the
  real waveform.
- The distance cap capped nothing on this source; that it shortens a direction where needed is tested on toys.
- A prior that samples final quantities: the round trip of its files goes through the trajectory and was not
  measured.

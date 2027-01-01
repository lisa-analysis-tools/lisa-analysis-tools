# How the global fit works

What happens while a global fit runs, and why. It is for somebody who has done the
[Quickstart](../start/quickstart.md) and wants to understand a larger fit, or its log. There is no
formula beyond the log-likelihood. The technical words in *italics* are also in the [Glossary](glossary.md).

The global fit is experimental. This page describes the version that you are reading about; details
will change.

## The idea in one picture

![Left: a spectrum with nine lines above noise. Middle: the same nine lines, as templates. Right: what is left after the templates are subtracted, which is noise.](residual_idea.png)

LISA's data contain thousands of signals at the same time. For each source in the fit, lisatools
computes a *template*: the signal that LISA would record, given the parameters of the source. What
is left after all templates are subtracted is the *residual*:

> residual = data − templates of all sources

If all parameters are right, the residual is noise and nothing else. (The picture shows simulated
data: nine galactic binaries, 30 days, one channel.)

The **log-likelihood** says how well the residual agrees with the noise model:

> ln L = −½ ∑ [ |residual|² / noise + ln(noise) ]

The sum goes over all pixels of a grid in time and frequency. The global fits use a wavelet grid, the
*WDM* transform, because the noise and the signals change slowly with time. The three channels X, Y and
Z are correlated, so `noise` is a small matrix for each pixel.

Only *differences* of ln L mean something. Strain is a tiny number, and so is the noise, so the second
term makes ln L a large positive number: two million is normal. If the noise is fixed, a fit may leave
the second term out. Then ln L is negative, and 0 is the best possible value.

## One source at a time

Nobody can propose new parameters for thousands of sources at once: almost every such step would be
refused. So the fit goes round. Each part is updated while all others stay as they are.

```text
   +--> take one source, or one kind of source, out of the model:
   |         its template goes back into the residual
   |    propose new parameters, compare with the residual, accept or refuse.
   |         Repeat this some times
   |    subtract the template with the new parameters
   +--- next source
```

One update of this kind is a *move*. When every move has had its turn, one *iteration* is done, and the
parameters of all sources are written to the file, the *store*. In the ready-made fit of all sources an
iteration is:

| Move | What it updates |
|---|---|
| `psd_pe` | the level of the instrument noise: two numbers |
| `galfor_pe` | the foreground, which is the sum of all galactic binaries too faint to fit one by one: five numbers |
| `sobbh_pe`, `mbh_pe`, `emri_pe` | black hole binaries (stellar-mass, massive) and extreme mass-ratio inspirals, one source after the other |
| `vgb_pe` | the verification binaries. Their frequencies and positions are known and stay fixed, the rest is measured |
| `rj_fstat_pe` | galactic binaries: how many there are, and their parameters |

The noise is fitted like a source: it has parameters, and the residual says which values are likely.
So an error in a source shows up in the noise, and the other way round. That is why the fit has to be
*global*.

Galactic binaries are too many to go one by one. The frequency axis is cut into narrow **bands**. Bands
that lie far enough apart do not influence each other, so they are updated at the same time; then
comes the next set of bands. This is what makes a GPU worth while.

## Why several walkers

A *walker* is one complete version of the sky: parameters for every source, the noise, and a residual of
its own. The default is four. They are samples of the same posterior, and their updates are nearly
independent.

- **One walker cannot tell you that it is wrong.** If one source has settled at wrong parameters, its
  neighbours and the noise adapt to the error. From inside, this looks like a finished fit. Another
  walker has probably not made the same mistake.
- **The spread of the walkers carries the uncertainty of the whole sky.** Each walker has subtracted
  slightly different sources.

"Nearly", because some proposals look at the other walkers to find out how far to step. So walkers that
agree are a weaker proof than two runs with different random seeds.
[Do the walkers agree?](../howto/read_a_store.md#8-do-the-walkers-agree) shows how to compare them.

## What the hot copies are for

A chain can sit on a wrong solution with a valley between it and the right one. It would have to accept
a much worse likelihood to get across. *Temperatures* help. For a temperature T, the likelihood is used as
L^(1/T), which makes valleys shallow:

```text
temperature 0     T = 1       sees the full likelihood. Its samples are the result
temperature 1     T > 1       valleys are shallower
   ...              |         neighbours may exchange their states
last one          large T     hardly sees the data, and walks through the whole prior
```

A good solution that a hot copy has found moves down, exchange by exchange, until it reaches
temperature 0.

Two things that are easy to get wrong:

- **Each kind of source has its own set of temperatures**, its *ladder*. A hot copy is another version of
  one source, or of one band of galactic binaries. It is not another version of the whole sky.
- **Only temperature 0 is subtracted from the data.** The hot copies of a source are compared with the
  residual that the cold sources have left. So use temperature 0 for your results, which is what
  `lisatools.open_store` gives you.

Default numbers of temperatures: 24 for galactic binaries, 12 for the noise, the foreground and EMRIs, 8
for the other sources.

## Births and deaths

Nobody knows how many galactic binaries can be told apart. So their number is a parameter as well.

- Every walker has a number of free places. (The code calls a place a *leaf*.) A **birth** proposes a new
  binary in one of them, a **death** proposes to remove one. Such steps are called *reversible jump*, `rj`
  in the names of the moves. They are accepted or refused by a rule like any other step, so the number of
  binaries comes out with its uncertainty.
- A birth at random parameters would hardly ever fit. So the fit first searches the data with the
  *F-statistic*, a detection statistic on a grid of frequencies and sky positions, and then proposes
  births where it has found peaks. This map takes a while. It is made again every few iterations.
- The template of a binary needs a signal-to-noise ratio of at least 5, in a search stage 8. What is fainter belongs
  to the foreground.

The place has no meaning: binary number 7 at one iteration can be another one at the next. Identify
galactic binaries by their frequency.

**The other kinds have a fixed number of sources.** Massive black holes, stellar-mass binaries, EMRIs and
the known verification binaries are given to the fit at the start. It measures them; it does not look
for them.

## Stages: first search, then measure

A run has one or more *stages*, each with its own list of moves. Two kinds do different things:

- A **search** has to find the sources. It may use shortcuts, for example maximise over a phase, or stop
  working in bands where nothing changes any more. **Samples from a search are not samples of the
  posterior.** Do not use them in a histogram.
- An **estimation** (`pe`, parameter estimation) takes no such shortcuts. Its samples are the result,
  after the first part, in which the chains still move to the right place.

What ends a stage depends on its kind:

| `kind` | It ends |
|---|---|
| `search` | when its moves say that the likelihood does not improve any more. They are repeated inside one iteration, which therefore takes longer |
| `rj`, `gb_search` | when the number of sources has stopped growing |
| `pe` | never. It goes on until the run has made its number of iterations. So a stage after it is not reached |

The ready-made fits have estimation stages only. With lisatools' own synthetic data, the sources of fixed
number start close to their true parameters, and galactic binaries start from nothing. With the files of the
simulated mission data *mojito*, galactic binaries start at their true parameters as well. So these fits *measure*;
they do not show that a source would have been found without help. You can add a search in front, see
[below](#a-run-to-read) and
[Change a stage or a move](../howto/configure_a_run.md#change-a-stage-or-a-move). The long runs of the
developers have five stages, which a script puts together
(`scripts/fstat_proposal/run_combined_staged.py`).

**Which samples to use.** Those of the estimation stage, temperature 0, after all walkers have become flat. Iterations
are counted from the start of the run, so leave out the search as well:

```python
def settled_samples(run, branch, stage, burn_in):
    first = run.stages().loc[stage, "first_iteration"]
    return run[branch].samples(discard=int(first) + burn_in)
```

## What runs where

On a laptop, one process does everything. On a cluster, a fit is several processes that talk through MPI,
which calls each of them a *rank*. The usual shape is one GPU for each walker:

```text
rank 0   head       walker 0, GPU      also decides which move is next
rank 1   compute    walker 1, GPU
rank 2   compute    walker 2, GPU
rank 3   compute    walker 3, GPU
rank 4   saver      writes the store, so that the others need not wait
```

A walker's residual and noise stay on its GPU. Only parameters travel. So more GPUs allow more walkers, or
fewer walkers on each GPU, which is faster. [Run on a cluster](../howto/run_on_a_cluster.md) has the job
script, and [Ranks and GPUs in a proposal](../howto/ranks_and_gpus.md) the details for somebody who
writes a move.

## A run to read

This small fit has all of the above except the noise and several ranks: three galactic binaries in
two weeks of simulated data without noise, an empty start, a search stage and an estimation stage. It
takes three to four minutes on a laptop.

```python
import numpy as np
from lisatools.globalfit import Move, Stage
from lisatools.globalfit.stock import erebor

# amplitude, frequency [Hz], its change [Hz/s], 0, phase, inclination, polarization,
# right ascension, declination
binaries = np.array([[1.0e-22, 7.45e-3, 1e-15, 0, 1.0, 0.6, 0.4, 1.5, 0.3],
                     [0.7e-22, 7.56e-3, 1e-15, 0, 2.0, 1.0, 1.0, 4.0, -0.6],
                     [1.2e-22, 7.68e-3, 1e-15, 0, 3.0, 2.3, 0.7, 2.7, 0.1]])

fit = erebor.gb_no_fg_lite(data_mode="synthetic", num_iterations=30, file_store_dir="three",
                           base_file_name="three", make_diagnostic_plots=False)
fit.general.gb_injection_params = binaries
fit.gb.ntemps = 4
fit.gb.num_repeat_proposals = 10
fit.gb.fstat_refit_every = 0                 # one map of birth places for the whole stage
search = Stage("gb_search", kind="rj", moves=[Move("rj_fstat_search", branch="gb")],
               step_kwargs={"convergence_iter": 5})
fit.recipe.add_stage(search, before="gb_pe")

for model, state in fit.sample():
    pass
```

(`erebor` is the name of the family of ready-made fits.) The log is in the folder of the run, in
`three/three_artifacts/globalfit_run.log`. It has two thousand lines, most of them for developers. These
are the ones to look for, shortened and without the time and the name of the module:

```text
 1  initial log likelihood: [-428.67 -428.67 -428.67 -428.67]
 2  rj_fstat_search: F-stat grid fit epoch 0 starting (...)
 3  rj_fstat_search: F-stat grid fit epoch 0 done in 91.4s (4 peaks)
 4  [GB_ACCEPT rj-split rj_fstat_search] births 295:
        viable 212 (acc 7 = 0.0330; cold 2/47 = 0.0426) | gated: prior 0 oob 0 capped 0 |
        scored-dropped: snr 83 kernel 0 | deaths 0 (acc 0)
 5  [GB_ACCEPT rj_fstat_search] rj cold 0.0270 (n=74) all 0.0237 (n=295) |
        in-model cold 0.0100 (n=400) all 0.0471 (n=1400)
 6  [SAVE] save_step 0.12 s (sync write; h5 now 0.3 MB)
    ...
 7  Previous nleaves: 4 --> new nleaves: 4
 8  [V9-STAGE pe] entering (recipe step 1): ...
```

| Line | What it says |
|---|---|
| 1 | The starting point: one number for each of the four walkers. They are equal because all four start without a source. The log-likelihood is negative here because the noise is fixed |
| 2, 3 | The search for places where a birth is worth a try. *Epoch* counts these maps, and a peak is a candidate. Most of the time of this small run is spent here |
| 4 | What became of the births and deaths in this iteration. 295 births were tried, at all temperatures of all walkers that this process has: in a run with several processes, each has a log of its own. 212 were good enough to be compared with the data, and 83 were too faint (`snr`). 7 were accepted. At temperature 0 (`cold`), 47 were good enough and 2 accepted. Nothing has died yet. The number of accepted deaths counts all temperatures |
| 5 | The accepted share of all steps: births and deaths (`rj`), and changes of the parameters of binaries that are there (`in-model`). `n` is the number of tries, here with those that were too faint: 74 at temperature 0 |
| 6 | The iteration is in the store. The time between two such lines is the time of one iteration |
| 7 | The rule that ends a search: the largest number of binaries (`nleaves`) has not grown in the last 5 iterations, so the stage is over |
| 8 | The next stage begins. Step 0 was the first |

Warnings that some sub-bands have `ZERO peaks` are normal: there is no binary in most bands. Other lines that you
will meet:

| Line | Meaning |
|---|---|
| `walker-block layout: ...`, in `global_fit.log` beside it | which process has which walkers and GPU |
| `FRESH START` or `RESUMING from existing backend ... at stored iteration 30` | a new run, or the continuation of one |
| `the log-likelihood of the last row is computed anew. The largest difference ... is 0` | a continued run has found the same data and templates as before |
| `[PSD_TIMING psd pe move] total=0.12s` | a noise move, and its time |
| `[GF_TIMING] stage=... move=... wall_s=...` | the time of every move. Only on the screen, and only if `GF_MOVE_TIMING=1` is set |
| `[RESIDUAL_SNAPSHOT]` | data and residuals were written to a file next to the store |

### And the result

```python
import lisatools

run = lisatools.open_store("three/three_testing.h5")
print(run.stages())
print(run.log_like().iloc[[0, 5, 10, 20, 29]].round(1))
print(run.n_sources().iloc[[0, 5, 10, 20, 29]])

table = settled_samples(run, "gb", "gb_pe", burn_in=18)     # here only the last iteration
f_mhz = table.set_index("walker")["f0"]
print(f_mhz.sort_values().round(3).groupby("walker").apply(list))
```

```text
           first_iteration   end  finished moves
gb_search                0    11      True  None
gb_pe                   11  <NA>     False  None

walker         0      1      2      3             walker     0  1  2  3
iteration                                         iteration
0         -174.2 -238.7 -209.9 -428.7             0          2  1  1  0
5          -51.8  -69.8 -208.2 -147.3             5          4  3  1  3
10         -20.5  -61.2  -66.2  -92.2             10         4  3  4  4
20         -25.3  -23.5  -66.2  -62.9             20         4  4  4  6
29         -25.3  -23.5  -40.7  -63.5             29         4  4  4  6

walker
0                  [7.45, 7.56, 7.68, 7.68]
1                [7.451, 7.56, 7.68, 7.681]
2                [7.451, 7.56, 7.68, 7.681]
3    [7.451, 7.451, 7.56, 7.68, 7.68, 7.68]
```

(Left ln L, right the number of binaries. Your numbers may differ a little.) What this tells:

- All four walkers have found the three frequencies 7.45, 7.56 and 7.68 mHz, from an empty start.
- None has the right *number*. Each describes the strongest binary with two or three templates, which add up to one
  signal. Walker 3 does this with another one too.
- The log-likelihoods differ by 40 between the walkers, and there is no noise in these data, so a perfect fit would
  have 0. **This run has not settled.** One walker alone, with its steady log-likelihood since iteration 10, would not
  have told you.

That is normal after 30 iterations. A run for results makes thousands, with more temperatures, and more data hold such
binaries apart. Until the walkers agree, a search result is a list of candidates.

## What is approximate

Every fit is a compromise between exact and fast. These are the compromises, and where each is
written down:

| What | How | Where you find it |
|---|---|---|
| Likelihood of a step | Galactic binaries are scored with fast methods: lookup tables, and a *heterodyne*, which compares with a reference close by. After every move the log-likelihood that is stored is computed from the whole residual again | [Validation](../about/validation.md#the-fast-likelihoods) |
| Templates of EMRIs | The weakest modes are left out, see `emri.eps` | [Settings](../howto/configure_a_run.md#the-settings-that-matter-most) |
| Ends of the data | The first and last 20 time steps of the grid, about 20 hours each, are not used: there the wavelet transform is disturbed by the cut | `general.edge_crop_wavelets` |
| Faint binaries | Below an SNR of 5 there is no binary in the model, only the foreground | The environment variables `GB_OPT_SNR_LIMIT_PE` (5) and `GB_OPT_SNR_LIMIT_SEARCH` (8) |
| Noise | Two numbers for the instrument, five for the foreground. Gaussian, without gaps or disturbances (*glitches*) | [Validation](../about/validation.md#what-has-not-been-checked) |
| Size of the steps | It comes from an *information matrix* at the place where the chain was some time ago. Strictly, this is not allowed in an estimation. The shift that is left is about 0.02 posterior widths in tests | [Validation](../about/validation.md#the-sampler-against-known-answers) |
| Searches | Maximise, and close bands that do not improve. Not samples of the posterior | [above](#stages-first-search-then-measure) |

What is known to be wrong or missing is on the pages [Known issues](../about/known_issues.md) and
[Open TODOs](../about/todos.md).

## Where to go next

- Change something: [Configure a run](../howto/configure_a_run.md)
- Get the results: [Read the output of a fit](../howto/read_a_store.md)
- A cluster: [Run on a cluster](../howto/run_on_a_cluster.md), [Memory and scaling](memory.md)
- How far can it be trusted? [Validation](../about/validation.md)

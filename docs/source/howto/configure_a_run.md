# Configure a run

How to change the settings of a global fit, how to find the right one, and how to check afterwards
what a run really used. You need the [Quickstart](../start/quickstart.md), nothing more.

You start from a *ready-made fit* and change what you want to be different. The ready-made fits are in
`lisatools.globalfit.stock.erebor` (`erebor` is only the name of this family). To see them:

```python
from lisatools.globalfit.stock import erebor

for name, description in erebor.get_stock_options():
    print(f"{name:25s} {description[:90]}")
```

The names that end in `_lite` are small versions for a laptop. This page uses `noise_only_lite`, which
fits the instrument noise and the galactic foreground to simulated data in a few seconds.

## Three places for a setting

| | You write | Take it for |
|---|---|---|
| 1 | attributes in Python: `fit.general.nwalkers = 8` | a notebook, a script of your own. Everything can be changed this way |
| 2 | the same in a *settings file*, and run it with `scripts/run_global.py` | keeping each run's settings in a file, and starting all of them with one command |
| 3 | environment variables: `export NWALKERS=8` | a job script on a cluster, where the same fit is started with other numbers |

All three end in the same place, the attributes of a fit. They can be mixed. What wins is
[below](#which-one-wins).

### 1. In Python

```python
fit = erebor.noise_only_lite(data_mode="synthetic", nwalkers=6)     # settings as arguments

fit.general.num_iterations = 5                                      # or one by one
fit.general.file_store_dir = "my_run"
fit.psd.num_prop_repeats = 20

for model, state in fit.sample():
    print(state.log_like[0].round())
```

The settings come in blocks. `fit.general` is about the whole run. Each kind of source has its own
block: `fit.gb`, `fit.vgb`, `fit.mbh`, `fit.emri`, `fit.sobbh`, and for the noise `fit.psd` (the instrument)
and `fit.galfor` (the foreground of the galactic binaries). Nothing heavy happens before `fit.sample()`,
`fit.run()` or `fit.build()`. Make all changes before that.

> **A misspelt attribute is not noticed.** `fit.general.nwalker = 8` makes a new attribute that nobody
> reads. A misspelt *argument*, `erebor.noise_only_lite(nwalker=8)`, is an error. If in doubt, print
> `fit.describe(full=True)` and look for your value.

`fit.sample()` is for one process. With `fit.run()` in its place the script also works under `mpiexec`
with several processes, see [Run on a cluster](run_on_a_cluster.md).

### 2. A settings file

A Python file with a function `get_global_fit_settings` that returns a built fit:

```py
# my_settings.py
from lisatools.globalfit.stock import erebor


def get_global_fit_settings():
    fit = erebor.noise_only_lite(data_mode="synthetic", nwalkers=6)
    fit.general.num_iterations = 5
    fit.general.file_store_dir = "my_run"
    fit.psd.num_prop_repeats = 20
    return fit.build()
```

```sh
python LISAanalysistools/scripts/run_global.py -sfp my_settings.py
```

`-sff NAME` uses another function of the file, so one file can hold several runs. The script
`run_global.py` is in the source code of lisatools and not in the installed package.

It can also start a ready-made fit without any file. Then all settings come from environment variables:

```sh
DATA_MODE=synthetic NUM_ITERATIONS=5 FILE_STORE_DIR=my_run \
    python LISAanalysistools/scripts/run_global.py --stock noise_only_lite
```

Write a new file as above. Some of the older examples in the folders `global_fit_input` and
`mojito_input` were made for earlier versions and do not run any more.

With several processes, a settings file and a script behave differently: see
[Run on a cluster](run_on_a_cluster.md#which-way-to-start).

### 3. Environment variables

The name of the variable is the name of the setting in capitals. For a source, the name of its block
comes first:

| Setting | Variable |
|---|---|
| `fit.general.nwalkers` | `NWALKERS` |
| `fit.general.tobs_target` | `TOBS_TARGET` |
| `fit.gb.ntemps` | `GB_NTEMPS` |
| `fit.emri.eps` | `EMRI_EPS` |

Yes and no are written `1` and `0`. A list of numbers is written `0,1`.

Three things to know:

- **A name that nobody reads is ignored without a message.** That is so for a typing error, and for the
  few settings that have no variable: `general.random_seed` everywhere, and `general.min_freq` and
  `general.max_freq` in `blank`, `noise_only`, `noise_sgwb` and `vgb`. The store shows whether a variable
  had an effect, see [What did a run really use?](#what-did-a-run-really-use)
- **The variables are read when a fit is made.** `erebor.NAME(...)` copies a fit that was made when
  `erebor` was imported. So a variable that you set later, inside Python, comes too late. In a notebook use
  `erebor.get_stock("NAME", ...)`, which makes a new fit.
- Some variables are not settings of a fit but switches of the code, for example `GF_MOVE_TIMING=1`, which
  writes the time of every move into the log. They often start with `GF_`. They are internal and may
  change at any time.

## Which one wins

From strong to weak:

1. an attribute that you set in Python, also in a settings file
2. an argument in the call, `erebor.noise_only_lite(nwalkers=6)`
3. an environment variable
4. the small values of a `_lite` fit
5. the default in the code

```python
import os

os.environ["NWALKERS"] = "8"                                # as a job script would do

print(erebor.get_stock("noise_only_lite").nwalkers)         # 8: the variable
fit = erebor.get_stock("noise_only_lite", nwalkers=3)
print(fit.nwalkers)                                         # 3: the argument is stronger
fit.general.nwalkers = 2
print(fit.nwalkers)                                         # 2: the attribute is stronger still
print(erebor.noise_only_lite().nwalkers)                    # 4: made at the import, before line 3

del os.environ["NWALKERS"]
```

So if a job script should be able to change something, do not set it in your Python file as well.

## Find a setting

```python
fit = erebor.noise_only_lite(data_mode="synthetic")

print(fit.describe())                    # the most important settings, the sources and the moves
everything = fit.describe(full=True)     # every setting with its value
print([line.strip() for line in everything.splitlines() if "freq" in line])
```

- `fit.all_settings()` gives the same as a dictionary.
- What a setting means, its unit and its variable are in the description of its class. In a notebook,
  `fit.general?` or `help(type(fit.gb))`. The same texts are on the page
  [Stock Global Fits](../user/globalfitstock.rst).
- `erebor.all_sources().describe(full=True)` lists several hundred settings. Most of them are for
  developers.

## The settings that matter most

The defaults are those of `all_sources`, the fit with every kind of source. Other fits differ in some;
`fit.describe(full=True)` shows yours.

<!-- This table is compared with the code by tests/test_page_configure_a_run.py -->

| Setting | Variable | Default | What it does |
|---|---|---|---|
| **The run** | | | |
| `general.nwalkers` | `NWALKERS` | `4` | Number of walkers, the independent versions of the whole fit. Memory and time grow with it. It cannot be changed for a run that has begun |
| `general.num_iterations` | `NUM_ITERATIONS` | `500` | Iterations of *this start*. If you continue a run, it makes this many more |
| `general.file_store_dir` | `FILE_STORE_DIR` | `"./gf_output/"` | The folder of the run. If it holds a store already, that run is continued. So one folder for each run |
| `general.base_file_name` | `BASE_FILE_NAME` | `"global_fit_smoke_test"` | The beginning of all file names |
| `general.random_seed` | none | `103209` | For a second, independent run take another number |
| `general.verbose` | `VERBOSE` | `False` | Show the log on the screen. The log files have it in any case |
| `general.make_diagnostic_plots` | `MAKE_DIAGNOSTIC_PLOTS` | `True` | Figures every 100 iterations, in the folder of the run. Without them it is a little faster |
| `general.hot_rows_every` | `HOT_ROWS_EVERY` | `1` | The hot temperatures of the galactic binaries take most of a store. `10` keeps them at every tenth iteration only. You need them to study the sampling, not for the results |
| **Data and grid** | | | |
| `general.data_mode` | `DATA_MODE` | `"mojito"` | Which data. `mojito` is a set of simulated mission data, which you need to have on disk. `synthetic` makes simple data itself |
| `general.tobs_target` | `TOBS_TARGET` | `7776000.0` | Length of the data in seconds (90 days). See the note below the table |
| `general.min_freq` | `MIN_FREQ` | `2.5e-4` | Lowest frequency that is analysed, in Hz. Memory grows with the width of the band |
| `general.max_freq` | `MAX_FREQ` | `2.5e-2` | Highest frequency, in Hz |
| `general.edge_crop_wavelets` | `EDGE_CROP_WAVELETS` | `20` | So many time steps of the grid, about one hour each, are left out at both ends of the data |
| `general.unequal_arm` | `UNEQUAL_ARM` | `True` | Noise model with the real length of each arm. `False`: all arms equal |
| **The computer** | | | |
| `general.use_gpu` | `USE_GPU` | `None` | `None`: use a GPU if there is one |
| `general.gpus` | `GPUS` | `None` | The numbers of the GPUs of one computer, `[0, 1]` in Python, `0,1` as a variable. `None`: the first one only |
| **The sources** | | | |
| `gb.min_freq` | `GB_MIN_FREQ` | `5.5e-4` | Galactic binaries are fitted from here, in Hz ... |
| `gb.max_freq` | `GB_MAX_FREQ` | `2.2e-2` | ... to here |
| `gb.ntemps` | `GB_NTEMPS` | `24` | Number of temperatures. Fewer are faster and find less. The other kinds have their own: `mbh.ntemps`, `psd.ntemps` ... |
| `gb.num_repeat_proposals` | `GB_NUM_REPEAT_PROPOSALS` | `25` | Steps for each galactic binary in one iteration |
| `gb.fstat_refit_every` | `GB_FSTAT_REFIT_EVERY` | `2` | The map of places where new binaries are proposed is made again after so many iterations. It takes much of the time. `0`: only once |
| `gb.n_subbands` | `GB_N_SUBBANDS` | `1024` | So many frequency windows of galactic binaries are on a GPU at once. **The first thing to lower if the memory of the GPU is full**, and to raise if it is not |
| `mbh.num_prop_repeats` | `MBH_NUM_PROP_REPEATS` | `25` | Steps for each massive black hole binary in one iteration. The same for `emri` and `sobbh`, and with the default 10 for `psd` and `galfor` |
| `emri.eps` | `EMRI_EPS` | `1e-5` | Modes of an EMRI weaker than this fraction of its power are left out. Larger is faster and less exact: see [Validation](../about/validation.md) |

**The length of the data.** Some fits have a fixed grid, with `general.nf` frequencies times `general.nt`
time steps, and it beats `tobs_target`. Remove it, and look at the result:

```python
fit = erebor.all_sources(data_mode="synthetic")
fit.general.tobs_target = 30 * 86400.0
fit.general.nf = fit.general.nt = None                       # without this line: still 90 days

frequencies, times, seconds, length = fit.wdm_grid
print(f"{frequencies} x {times}, one time step is {seconds:.0f} s, {length / 86400:.1f} days")
```

(`run_global.py --stock NAME` does this by itself when `TOBS_TARGET` is set.)

## Change a stage or a move

A run has *stages*, and a stage has *moves*, the updates that it makes at every iteration.
[How the global fit works](../concepts/how_the_global_fit_works.md) explains both. Look at them first:

```python
fit = erebor.all_sources(data_mode="synthetic")
print(fit.list_moves())
```

```text
[pe] full_pe:
    psd_pe  <- stock branch=psd
    galfor_pe  <- stock branch=galfor
    sobbh_pe  <- stock branch=sobbh
    mbh_pe  <- stock branch=mbh
    emri_pe  <- stock branch=emri
    rj_fstat_pe  <- stock branch=gb
[pe] vgb_pe:
    vgb_pe  <- stock branch=vgb
```

`[pe]` is the kind of the stage, then come its name and its moves. Small changes:

```python
fit.recipe.get_move("mbh_pe").every = 5                      # only at every fifth iteration
fit.pop_move("sobbh_pe")                                     # leave a move out
fit.add_move("rj_prior_pe", branch="gb", stage="full_pe", after="rj_fstat_pe")
fit.remove_branch("emri")                                    # a whole kind of source, with its move
print(fit.list_moves())
```

Without its move, a source stays at its starting point, and its template is still subtracted.
`remove_branch` takes the source out of the model.

A stage of kind `pe` never ends by itself, so a stage after it is not reached. To sample the
verification binaries of this fit as well, put their move into the first stage:

```python
fit.recipe.pop_stage("vgb_pe")
fit.add_move("vgb_pe", branch="vgb", stage="full_pe")
```

A new stage has a name, a kind and moves. Here a search for the best noise level comes before the
estimation. It takes some seconds and the start is much better:

```python
from lisatools.globalfit import Move, Stage

fit = erebor.noise_only_lite(data_mode="synthetic", num_iterations=12, file_store_dir="two_stages",
                             make_diagnostic_plots=False)
fit.recipe.add_stage(
    Stage("noise_search", kind="search", moves=[Move("psd_search", branch="psd"),
                                                Move("galfor_search", branch="galfor")]),
    before="noise_pe")
for model, state in fit.sample():
    pass
```

| `kind` | For | The stage ends |
|---|---|---|
| `"search"` | noise, and sources of fixed number | when the likelihood does not improve any more |
| `"rj"` | galactic binaries | when their number has not grown for `convergence_iter` iterations (default 5) |
| `"pe"` | the results | never |

Options of a stage go into `step_kwargs`, for example
`Stage("gb_search", kind="rj", moves=[...], step_kwargs={"convergence_iter": 10})`. A misspelt option is
ignored without a message.

Names of moves that the ready-made fits know:

| Name | What it does |
|---|---|
| `psd_pe`, `galfor_pe` | noise and foreground; with `_search` in place of `_pe`, a search for the best level |
| `mbh_pe`, `emri_pe`, `sobbh_pe`, `vgb_pe` | the sources of fixed number |
| `rj_fstat_pe`, `rj_fstat_search` | galactic binaries: births at peaks of the F-statistic, deaths, and steps of those that are there |
| `rj_prior_pe` | the same, with births drawn from the prior |

The full list, and the two further kinds of stages, are in
[Stock global fits: stages vs. moves](../devguides/stock-stages-and-moves.md), which is written for
developers. Your own move goes in with the same `add_move`: see [Three ways in](three_ways_in.md).

## What did a run really use?

Do not trust the script, ask the store. Every start of a run writes down all settings, the
environment variables that the code reads, and the versions of the packages:

```python
import lisatools

run = lisatools.open_store("two_stages/noise_smoke_test_testing.h5")
settings = run.settings()
print(settings["general"]["nwalkers"], settings["branches"]["psd"]["num_prop_repeats"])
print(settings["recipe"])                                    # the stages and moves
print(run.record("sessions/000/environment"))                # the variables
print(run.stages())                                          # which stage ran when
```

If the run was continued, there is a session for every start, and a list of what changed:

```python
fit = erebor.noise_only_lite(data_mode="synthetic", num_iterations=2, file_store_dir="two_stages",
                             make_diagnostic_plots=False)
fit.recipe.add_stage(
    Stage("noise_search", kind="search", moves=[Move("psd_search", branch="psd"),
                                                Move("galfor_search", branch="galfor")]),
    before="noise_pe")
fit.psd.num_prop_repeats = 30
for model, state in fit.sample():
    pass

run = lisatools.open_store("two_stages/noise_smoke_test_testing.h5")
print(run.record("sessions/001/changes"))
```

```text
settings.general.num_iterations: 12 -> 2
settings.branches.psd.num_prop_repeats: 10 -> 30
```

`lisatools_store FILE` prints the same on a command line. The same settings are also in a text file in
the folder of the run, `*_artifacts/run_settings.log`.

If a variable is in `environment` and there is no such line under `settings` in `changes`, it had no effect.

## What can be changed in a run that has begun

Run the script again with the same folder, and the fit goes on. In between you may change what the
next steps do. You may not change what the samples mean:

| You may change | Keep |
|---|---|
| the number of iterations, of repeats, the log, the plots | the number of walkers |
| the number of processes and GPUs | the number of temperatures of the noise and of each source |
| the moves of a stage that is still running | the data, the frequency band and the length of the data |
| | the noise model, `general.unequal_arm` |
| | the kinds of sources, their priors and parameters |

A change of the grid, the data or the noise model is refused with a message that says what differs. A
changed number of walkers or temperatures stops with an error about shapes (`could not broadcast`, `out of
bounds`). Start a new folder then.

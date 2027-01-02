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

Packages that are installed beside lisatools can [add fits of their own](#a-ready-made-fit-of-your-own) to this list.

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
fit.psd.ntemps = 3

for model, state in fit.sample():
    print(state.log_like[0].round())
```

The settings come in blocks. `fit.general` is about the whole run. Each kind of source has its own
block: `fit.gb`, `fit.vgb`, `fit.mbh`, `fit.emri`, `fit.sobbh`, and for the noise `fit.psd` (the instrument)
and `fit.galfor` (the foreground of the galactic binaries). Nothing heavy happens before `fit.sample()`,
`fit.run()` or `fit.build()`. Make all changes before that.

A misspelt setting is an error that names the nearest one, `fit.psd.ntempss = 3` as well as
`erebor.noise_only_lite(nwalker=8)`. For a misspelt environment variable there is a warning.
`print(fit.describe(full=True))` shows all settings and their values.

Use one fit in a Python session. A second one writes into the log of the first as well.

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
    fit.psd.ntemps = 3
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
[All variables](../user/environment_variables.md), with their defaults and what they do, are on a page of their own.

Three things to know:

- **A misspelt name has no effect.** The first fit that you make gives a warning with the nearest names, if the name begins like
  one of ours (`GB_`, `MBH_`, `GF_`, ...). A misspelt `NWALKERS` cannot be told from a variable of another program.
  `general.random_seed` has no variable. [Below](#what-did-a-run-really-use) is how to find out what was used.
- **The variables are read when a fit is made.** `erebor.NAME(...)` copies a fit that was made when
  `erebor` was imported. So a variable that you set later, inside Python, comes too late. In a notebook use
  `erebor.get_stock("NAME", ...)`, which makes a new fit.
- Some variables are not settings of a fit but switches of the code, for example `GF_MOVE_TIMING=1`, which
  prints the time of every operator on the screen. On that page they have no attribute in Python. They are internal
  and may change at any time.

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
print(fit.nwalkers)                                         # 2: so is the attribute
print(erebor.noise_only_lite().nwalkers)                    # 4: made at the import

del os.environ["NWALKERS"]
```

So if a job script should be able to change something, do not set it in your Python file as well.

## Find a setting

```python
fit = erebor.noise_only_lite(data_mode="synthetic")

print(fit.describe())                    # the main settings, the sources and the operators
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

| Setting, variable | Default | What it does |
|---|---|---|
| **The run** | | |
| `general.nwalkers`<br>`NWALKERS` | `4` | Number of walkers, the independent versions of the whole fit. Memory and time grow with it. It cannot be changed for a run that has begun |
| `general.num_iterations`<br>`NUM_ITERATIONS` | `500` | Iterations of *this start*. If you continue a run, it makes this many more |
| `general.file_store_dir`<br>`FILE_STORE_DIR` | `"./gf_output/"` | The folder of the run. If it holds a store already, that run is continued. So one folder for each run |
| `general.base_file_name`<br>`BASE_FILE_NAME` | `"global_fit_smoke_test"` | The beginning of all file names |
| `general.random_seed`<br>(no variable) | `103209` | Start of a part of the random numbers. Take another one for a second, independent run. The same number does *not* repeat a run: the starting points differ |
| `general.verbose`<br>`VERBOSE` | `False` | Show the log on the screen. The log files have it in any case |
| `general.make_diagnostic_plots`<br>`MAKE_DIAGNOSTIC_PLOTS` | `True` | Figures every 100 iterations, in the folder of the run. Without them it is a little faster |
| `general.hot_rows_every`<br>`HOT_ROWS_EVERY` | `10` | The hot temperatures of the galactic binaries take most of a large store, so it keeps them at every tenth iteration only, and the latest. The cold chain, which has the results, has every iteration. `1` keeps everything, to study the sampling |
| **Data and grid** | | |
| `general.data_mode`<br>`DATA_MODE` | `"mojito"` | Which data. `mojito` is a set of simulated mission data, which you need to have on disk. `synthetic` makes simple data itself |
| `general.tobs_target`<br>`TOBS_TARGET` | `7776000.0` | Length of the data in seconds (90 days). See the note below the table |
| `general.min_freq`<br>`MIN_FREQ` | `2.5e-4` | Lowest frequency that is analysed, in Hz. Memory grows with the width of the band |
| `general.max_freq`<br>`MAX_FREQ` | `2.5e-2` | Highest frequency, in Hz |
| `general.edge_crop_wavelets`<br>`EDGE_CROP_WAVELETS` | `20` | So many time steps of the grid, about one hour each, are left out at both ends of the data |
| `general.unequal_arm`<br>`UNEQUAL_ARM` | `True` | Noise model with the real length of each arm. `False`: all arms equal |
| **The computer** | | |
| `general.use_gpu`<br>`USE_GPU` | `None` | `None`: use a GPU if there is one |
| `general.gpus`<br>`GPUS` | `None` | The numbers of the GPUs of one computer, `[0, 1]` in Python, `0,1` as a variable. `None`: the first one only |
| **The sources** | | |
| `gb.min_freq`<br>`GB_MIN_FREQ` | `5.5e-4` | Galactic binaries are fitted from here, in Hz ... |
| `gb.max_freq`<br>`GB_MAX_FREQ` | `2.2e-2` | ... to here |
| `gb.ntemps`<br>`GB_NTEMPS` | `24` | Number of temperatures. Fewer are faster and find less. The other kinds have their own: `mbh.ntemps`, `psd.ntemps` ... |
| `gb.num_repeat_proposals`<br>`GB_NUM_REPEAT_PROPOSALS` | `25` | Steps for each galactic binary in one iteration |
| `gb.fstat_refit_every`<br>`GB_FSTAT_REFIT_EVERY` | `2` | The map of places where new binaries are proposed is made again after so many iterations. It takes much of the time. `0`: only once |
| `gb.n_subbands`<br>`GB_N_SUBBANDS` | `1024` | So many frequency windows of galactic binaries are on a GPU at once. **The first thing to lower if the memory of the GPU is full**, and to raise if it is not |
| `mbh.num_prop_repeats`<br>`MBH_NUM_PROP_REPEATS` | `25` | Steps for each massive black hole binary in one iteration. The same for `emri` and `sobbh`, and with the default 10 for `psd` and `galfor` |
| `emri.eps`<br>`EMRI_EPS` | `1e-5` | The weakest modes of an EMRI are left out, up to about this fraction of its power. Larger is faster and less exact: see [Validation](../about/validation.md) |

**The length of the data.** Some fits have a fixed grid, with `general.nf` frequencies times `general.nt`
time steps, and it beats `tobs_target`. Remove it, and look at the result:

```python
fit = erebor.all_sources(data_mode="synthetic")
fit.general.tobs_target = 30 * 86400.0
fit.general.nf = fit.general.nt = None              # without this line: still 90 days

frequencies, times, seconds, length = fit.wdm_grid
print(f"{frequencies} x {times}, a time step of {seconds:.0f} s, {length / 86400:.1f} days")
```

(`run_global.py --stock NAME` does this by itself when `TOBS_TARGET` is set.)

## Change a stage or an operator

A run has *stages*, and a stage has *operators*, which run at every iteration. An operator updates one kind of
source, or the noise. [How the global fit works](../concepts/how_the_global_fit_works.md) explains both. Look at
them first:

```python
fit = erebor.all_sources(data_mode="synthetic")
print(fit.list_operators())
```

```text
[pe] full_pe:
    psd_pe  <- stock branch=psd
    galfor_pe  <- stock branch=galfor
    sobbh_pe  <- stock branch=sobbh
    mbh_pe  <- stock branch=mbh
    emri_pe  <- stock branch=emri
    vgb_pe  <- stock branch=vgb
    vgb_ridge_gibbs  <- stock branch=vgb
    rj_fstat_pe  <- stock branch=gb
    gb_ridge_gibbs  <- stock branch=gb
```

`[pe]` is the kind of the stage, then come its name and its operators. Small changes:

```python
fit.recipe.get_operator("mbh_pe").every = 5         # only at every fifth iteration
fit.pop_operator("sobbh_pe")                        # leave an operator out
fit.add_operator("rj_prior_pe", branch="gb", stage="full_pe", after="rj_fstat_pe")
fit.remove_branch("emri")                           # a whole kind of source, with its operators
print(fit.list_operators())
```

Without its operator, as `sobbh` here, a source stays at its starting point, and its template is still
subtracted. `remove_branch` takes the source out of the model. A stage of kind `pe` never ends by itself, so a
stage after it is not reached. In both cases the log has a warning at the start: `No operator samples ['sobbh']` or
`Stage(s) ... never run`.

A new stage has a name, a kind and operators. Here a search for the best noise level comes before the
estimation. It takes some seconds and the start is much better. The search repeats
its operators *inside one iteration* until the likelihood does not improve any more, so this iteration takes longer
than the others:

```python
from lisatools.globalfit import Operator, Stage


def two_stages(iterations):
    fit = erebor.noise_only_lite(data_mode="synthetic", num_iterations=iterations,
                                 file_store_dir="two_stages", make_diagnostic_plots=False)
    search = Stage("noise_search", kind="search",
                   operators=[Operator("psd_search", branch="psd"),
                              Operator("galfor_search", branch="galfor")])
    fit.recipe.add_stage(search, before="noise_pe")
    return fit


for model, state in two_stages(iterations=12).sample():
    pass
```

| `kind` | For | The stage ends |
|---|---|---|
| `"search"` | noise, and sources of fixed number | when the likelihood does not improve any more |
| `"rj"` | galactic binaries | when their number has not grown for `convergence_iter` iterations (default 5) |
| `"pe"` | the results | never |

Options of a stage go into `step_kwargs`, for example
`Stage("gb_search", kind="rj", operators=[...], step_kwargs={"convergence_iter": 10})`. A misspelt option is
ignored without a message.

Names of operators that the ready-made fits know:

| Name | What it does |
|---|---|
| `psd_pe`, `galfor_pe` | noise and foreground; with `_search` in place of `_pe`, a search for the best level |
| `mbh_pe`, `emri_pe`, `sobbh_pe`, `vgb_pe` | the sources of fixed number |
| `rj_fstat_pe`, `rj_fstat_search` | galactic binaries: births at peaks of the F-statistic, deaths, and steps of those that are there |
| `rj_prior_pe` | the same, with births drawn from the prior |
| `gb_ridge_gibbs`, `vgb_ridge_gibbs` | distance and chirp mass of each binary together, along the line on which its template stays the same. The steps of the operators above keep the chirp mass, so leave it in a recipe of your own: without it the distances come out far too certain |

The full list, and the two further kinds of stages, are in
[Stock global fits: stages vs. operators](../devguides/stock-stages-and-moves.md), which is written for
developers. Your own operator goes in with the same `add_operator`: see [Three ways in](three_ways_in.md).

Before version 2.0.0b1 the operators were called moves. The old names (`add_move`, `list_moves`, `Move`, `moves=`)
still work, and the log and the store still use the old word in places.

## What did a run really use?

Every start of a run writes down all settings, the environment variables that the code reads, and the
versions of the packages. So nobody has to remember them:

```python
import lisatools

run = lisatools.open_store("two_stages/noise_smoke_test_testing.h5")
settings = run.settings()
print(settings["general"]["nwalkers"], settings["branches"]["psd"]["ntemps"])
print(settings["recipe"])                           # the stages, the operators, and the steps of each
print(run.record("sessions/000/environment"))       # the variables
```

`lisatools_store FILE` prints an overview on a command line. The settings of the last start are also in a text file,
`run_settings.log`, in the folder of the run whose name ends in `_artifacts`.

This is what was *asked for*. What was *done* is in the store as well:

```python
print(run.stages())                                 # which stage ran when
print(run["psd"].acceptance()[["in_model_proposed", "in_model_accepted"]])      # steps
print(run["psd"].temperatures())                     # 1/T, for the noise
grid = run.domain_settings()
print(grid.min_freq, grid.max_freq, grid.Tobs)      # the band in Hz, the length in seconds
```

In a fit with galactic binaries, `run.n_sources()` belongs to this list too.

If the run was continued, there is a *session* for every start, and a list of what changed since the
start before it:

```python
for model, state in two_stages(iterations=2).sample():         # the same folder, so it goes on
    pass

run = lisatools.open_store("two_stages/noise_smoke_test_testing.h5")
print(run.sessions()["first_iteration"])
print(run.record("sessions/001/changes"))
```

```text
settings.general.num_iterations: 12 -> 2
```

**Did my variable have an effect?** `environment` lists a variable also when this fit does not read it. So
look at the setting itself before you start: `print(fit.general.min_freq)`. For a job, put
`print(fit.describe(full=True))` into the script, in front of `fit.run()`. Then the output of the job has the
value of every setting.

**Will it run?** `fit.check()` goes through the settings, the recipe, the files and the memory, and then tries one
iteration in a temporary folder. It names variables that are misspelt, or that do not count because the script sets
the same thing, and says how long the run will take. `fit.check(level="fast")` stops before the data are loaded, and takes
a second. More in [Before you queue a long run](run_on_a_cluster.md#before-you-queue-a-long-run).

## What can be changed in a run that has begun

Run the script again with the same folder, and the fit goes on. In between you may change what the
next steps do. You may not change what the samples mean:

| You may change | Keep |
|---|---|
| the number of iterations, of repeats, the log, the plots | the number of walkers |
| the number of processes and GPUs | the number of temperatures, and of places for sources |
| the operators of a stage that is still running | the data, the frequency band and the length of the data |
| | the noise model, `general.unequal_arm` |
| | the kinds of sources, their priors and parameters |

Most of these changes are refused before the first step, with a message that names the old and the new value:
`Cannot resume ...: it was made with 6 walkers, and this run has 4`. Start a new folder then. One thing is not refused:
if the number of temperatures of a *source* differs, the run goes on with the one in the store, and a warning in
the log says so.

## A ready-made fit of your own

A group that uses the same settings again and again can put them into a function, in a small Python package of its own:

```py
# my_package/fits.py
from lisatools.globalfit.stock import erebor


def quick_noise(**settings):
    """The noise of simulated data, in five iterations."""
    fit = erebor.get_stock("noise_only_lite", data_mode="synthetic", **settings)
    fit.general.num_iterations = 5
    return fit                                       # not built
```

The `pyproject.toml` of the package gives it a name:

```toml
[project.entry-points."lisatools.stock"]
quick_noise = "my_package.fits:quick_noise"
```

Where the package is installed, `erebor.get_stock_options()` lists this fit with the first line of its docstring,
`erebor.get_stock("quick_noise", nwalkers=6)` makes it, and `run_global.py --stock quick_noise` starts it. lisatools imports the package
when somebody asks for the list, or for a name that lisatools does not have. If that fails, or if the name is
taken, a warning says so, and everything else works as before.

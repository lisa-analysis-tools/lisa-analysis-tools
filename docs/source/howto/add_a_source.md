# Add a source

This page takes you from a function that returns a template to a running fit. It is for a
physicist with a waveform. You need no knowledge of the engine.

The global fit is experimental, and this interface will change.

> **Code on this page.** Every block was run in this order on 29 December 2026, on a laptop CPU,
> with the `dev` branch at commit `e25ff72f`.

## What you need

| You bring | It is |
|---|---|
| a template function | takes your parameters, returns a signal in the TDI channels X, Y, Z |
| priors | one distribution per parameter |
| a move | a function that proposes new parameters and accepts or rejects them |

In the global fit, a source type is called a *branch*. Each *walker* is a complete state of the
fit with its own *residual*: the data minus the templates of every source. The rule for your
move is short: **when you change the parameters, change the residual to match.**

## 1. The template

The example is a sine wave with a fixed starting phase. It has no LISA response, so it is not a
real source.

```python
# line_source.py
import numpy as np
from eryn.priors import UniformDistribution
from lisatools.domains import TDSettings, TDSignal

# The data grid of erebor.blank: 256 x 256 samples, 5 s apart (3.8 days), starting at 0.
N, DT = 256 * 256, 5.0
T = np.arange(N) * DT
GRID = TDSettings(N=N, dt=DT, t0=0.0, force_backend="cpu")


def line_template(log10_amp, f_mhz):
    phase = 2 * np.pi * f_mhz * 1e-3 * T
    xyz = [10**log10_amp * np.sin(phase + k * 2 * np.pi / 3) for k in range(3)]
    return TDSignal(np.stack(xyz), GRID)          # shape (3, N)


PRIORS = {0: UniformDistribution(-23.0, -21.0),   # log10 of the amplitude
          1: UniformDistribution(2.9, 3.1)}       # frequency in mHz
```

You can return a time-domain, frequency-domain or wavelet signal (`TDSignal`, `FDSignal`,
`WDMSignal`). The fit transforms it to the domain of the data. The number of samples, the
spacing and the start time must match the data.

For a real source, start from h₊ and h×. `lisatools.response.ResponseWrapper` turns them into
X, Y, Z; LATW tutorial 05 shows how. Tutorial 06 shows the built-in sources.

## 2. The move

```python
STEP = np.array([4e-3, 1e-5])                     # typical size of one step, per parameter


def log_prior(p):
    return sum(float(PRIORS[i].logpdf(p[i])) for i in range(len(p)))


def line_move(model, state):
    residuals = model.analysis_container_arr      # one container per walker
    coords = state.branches["line"].coords        # [temperature, walker, source, parameter]
    accepted = np.zeros(state.log_like.shape)

    for w in range(coords.shape[1]):
        r = residuals[w]
        old = coords[0, w, 0].copy()
        new = old + STEP * model.random.randn(old.size)
        prior_change = log_prior(new) - log_prior(old)
        if not np.isfinite(prior_change):
            continue                              # outside the prior: reject

        before = float(r.likelihood(complex=False))
        r.add_signal_to_data({"line": old})            # put the old template back ...
        r.subtract_signal_from_data({"line": new})     # ... and take the new one out
        after = float(r.likelihood(complex=False))

        if np.log(model.random.rand()) < after - before + prior_change:
            coords[0, w, 0] = new
            accepted[0, w] = 1
        else:                                     # rejected: undo
            r.add_signal_to_data({"line": new})
            r.subtract_signal_from_data({"line": old})

    return state, accepted
```

After your move, the fit computes the stored log-likelihood from the residual. Adjust `STEP`
until roughly 20 to 50 % of the steps are accepted.

## 3. Build the fit

```python
from lisatools.globalfit.stock import erebor

TRUTH = np.array([-22.0, 3.0])


def make_fit(move, folder):
    fit = erebor.blank(nwalkers=4, ntemps=1, file_store_dir=folder,
                       make_diagnostic_plots=False)
    fit.add_branch("line", ndim=2, priors=PRIORS, signal_gen=line_template,
                   injection=TRUTH[None, :],      # start close to here; leave out to start from the prior
                   moves=[move])
    fit.build()

    # The blank fit has data that are all zero. Add the signal we want to find.
    data = fit.general_info.input_data_residual_array
    data.add_signal(line_template(*TRUTH).transform(data.settings))
    return fit
```

`signal_gen` is the template function. The fit calls it to subtract your source at the start, and
the two residual calls in your move use it too.

`include_noise=True` in `erebor.blank` adds simulated instrument noise. To use your own data,
pass `data_processor_class=UserDataProcessor`; the docstring of
`lisatools.globalfit.stock.erebor.variants.blank` has an example.

## 4. Check before you sample

Start exactly at the true values with a move that does nothing. The residual is then empty, so
**every log-likelihood must be zero**, up to rounding. If it is not, the template and the data do
not agree: look at the grid, the units and the start time.

```python
import os


def do_nothing(model, state):
    return state, None


os.environ["LINE_START_FACTOR"] = "0"             # branch name in capitals: start at the injection
for model, state in make_fit(do_nothing, "check_run").sample(iterations=1, store=False):
    print(state.log_like[0])
del os.environ["LINE_START_FACTOR"]               # back to a small scatter around it
```

## 5. Run

```python
fit = make_fit(line_move, "line_run")
chain = []
for model, state in fit.sample(iterations=2000, store=False):
    chain.append(state.branches["line"].coords[0, :, 0].copy())     # [walker, parameter]
chain = np.array(chain)
```

This takes about four minutes. After the first quarter, the chain should sit at the true values,
-22 and 3 mHz, with a spread of about 0.0035 in the first parameter and 6.5e-6 mHz in the second.

Without `store=False`, each iteration is also written to a file:

```python
from lisatools.globalfit.hdfbackend import GFHDFBackend

reader = GFHDFBackend(fit.general_info.main_file_path)
print(reader.get_chain()["line"].shape)           # [iteration, temperature, walker, source, parameter]
```

Use a new folder for each new run. A fit that finds an earlier run in its folder continues it.

## What is awkward today

- **You must write the move.** There is no default one, and a branch without a move is refused.
- **The loop hands you the residual only after the first iteration.** You cannot adjust it
  before that. You can change the data between `build()` and `sample()`, as in step 3. That
  changes them for every walker in the same way.
- **The template cannot ask the fit for its grid.** It is handed over before the fit is built,
  so the grid is written out twice, here in `N` and `DT`.
- **A function as a move has no temperature ladder.** All temperatures share one residual per
  walker, so use `ntemps=1`.
- **`state.log_prior` is not updated for you.** That does not matter for flat priors. Otherwise
  set it in your move.
- **Two similar names have opposite signs.** On one walker's container, `add_signal_to_data`
  adds. On the array of all walkers, `add_signal_to_residual` *subtracts* the template.
- **With several MPI ranks, a function sees only some walkers.** Use one process and
  `fit.sample()`. See [Ranks and GPUs in a proposal](ranks_and_gpus.md).
- **Branches must be added before the run starts.** Moves can be added while it is running.
- **Nothing checks your branch for you yet,** beyond the test in step 4.

## When this is not enough

For a source that needs temperature ladders, its own stored quantities, or proposals shaped by
the information matrix, use the machinery that the massive black holes and EMRIs use. You
write a settings class, a small state class and a move built on `SingleSourcePEBuilder`. LATW
tutorial 02, sections 5.1 to 5.3, does this from start to finish and has been run. The page
"Stock global fits: stages vs. moves" explains stages, moves and their order.

If you would like your source to become part of lisatools, open an issue before you start.

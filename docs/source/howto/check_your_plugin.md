# Check your plug-in

You wrote a template function, a source or a sampler for the global fit. This page shows how to find
out, on a laptop and in about a minute, whether it does what the fit needs. It is for a physicist;
you need no knowledge of the engine.

A mistake in one source does not stay there. It goes into the residual, and every other source is
fitted to that. So check before you use real data.

The global fit is experimental, and so are these checks.

## Three calls

| You have | Call |
|---|---|
| a template function | `check_signal_gen` |
| a source: a template function, priors, a starting point | `check_branch` |
| a sampler, so an operator | `check_operator` |

Each of them makes small fits with a synthetic signal, in a temporary folder. It prints what it
found, or stops with an error that says what is wrong.

## An example

The source is the sine wave of [Add a source](add_a_source.md), on a grid that is small and fast.
What describes the source goes into one dictionary. You can use the same one for the real fit:
`fit.add_branch("line", **LINE)`.

```python
import numpy as np
from eryn.priors import UniformDistribution
from lisatools.domains import TDSettings, TDSignal

NF, NT, DT = 64, 32, 5.0                          # 64 x 32 samples, 5 s apart
T = np.arange(NF * NT) * DT
GRID = TDSettings(N=T.size, dt=DT, t0=0.0, force_backend="cpu")


def line_template(log10_amp, f_mhz):
    phase = 2 * np.pi * f_mhz * 1e-3 * T
    xyz = [10**log10_amp * np.sin(phase + k * 2 * np.pi / 3) for k in range(3)]
    return TDSignal(np.stack(xyz), GRID)


PRIORS = {0: UniformDistribution(-23.0, -20.0),   # log10 of the amplitude
          1: UniformDistribution(2.5, 3.5)}       # frequency in mHz
LINE = dict(ndim=2, priors=PRIORS, signal_gen=line_template, injection=[[-21.5, 3.0]])

small = dict(nf=NF, nt=NT, min_freq=2e-3, max_freq=2e-2)        # settings of erebor.blank
```

Leave out `fit=small` below to use the grid of the other pages, 256 × 256 samples.

### The source

```python
from lisatools.testing import check_branch

print(check_branch("line", fit=small, **LINE))
```

```text
check_branch: line (contract 0.1, 3 s)
  ok       template      9 points; SNR 67.4 at the injection
                         0.876 ms for one, with its transformation to the data; 0.0492 MB
  ok       prior         1000 draws; the injection is inside
  ok       stored        the fit was loaded from its file with the same residuals and the same numbers (0.1 MB)
  note     operators     the operators of the branch are not part of this check: use check_operator
```

`check_signal_gen(fit=small, **LINE)` checks the first line alone.

### The sampler

The sampler is the one of [Three ways in](three_ways_in.md). The size of its steps is an argument here,
because we need it twice.

```python
from lisatools.globalfit import branch_view


def log_prior(x):
    return sum(float(PRIORS[i].logpdf(x[i])) for i in range(len(x)))


def sampler(step):
    def metropolis(model, state):
        view = branch_view(model, state, "line")
        accepted = np.zeros(state.log_like.shape)
        for w in view.walkers:
            old = view.coords(w)[0]
            new = old + step * model.random.randn(2)
            if not np.isfinite(log_prior(new)):
                continue
            with view.conditional_residual(w):
                change = view.log_like(w, new) - view.log_like(w, old)
                if np.log(model.random.rand()) < change + log_prior(new) - log_prior(old):
                    view.commit(w, new)
                    accepted[0, w] = 1
        return state, accepted
    return metropolis
```

```python
from lisatools.testing import check_operator

print(check_operator(sampler(step=[8e-3, 2e-3]), "line", fit=small, **LINE))
```

```text
check_operator: metropolis, on the branch 'line' (contract 0.1, 27 s)
  ok       residual      after each of 5 steps, to an SNR of 2e-14
  ok       numbers       after each of 5 steps
  ok       own branches  only 'line' changed
  ok       restart       5 steps in memory and from the file give the same
  ok       walkers       6 steps with the walkers in two orders; 3 of 24 were accepted
  ok       ranks         4 ranks with one walker each give what one process gives
  ok       no data       200 x 4 walkers still follow the prior after 5 step(s); largest difference 2.5 errors
                         one step is 0.9 %, 0.7 % of the width, for each parameter
  note     no data       in 5 steps a walker went only 1 % of the width of the prior. What goes wrong over a
                         longer way stays unseen, for example at the edges. Check again with larger steps or a
                         narrower prior
  ok       data          200 x 4 walkers still follow the posterior after 5 step(s); largest difference 3.6 errors
                         one step is 49 %, 49 % of the width, for each parameter
```

**Read the lines "not run" and "note".** A check that did not run has not been passed. Here the steps are
so small that no walker came near the edge of the prior. So we check once more, with steps as large as the
prior:

```python
print(check_operator(sampler(step=[0.8, 0.25]), "line", fit=small, **LINE))
```

### A mistake

This sampler writes the new parameters and forgets the residual:

```python
from lisatools.testing import ContractError


def forgetful(model, state):
    state.branches["line"].coords[0, :, 0] += [1e-3, 0.0]
    return state


try:
    check_operator(forgetful, "line", fit=small, **LINE)
except ContractError as error:
    print(error)
```

```text
the plug-in breaks: residual
check_operator: forgetful, on the branch 'line' (contract 0.1, 1 s)
  FAILED   residual      After step 1, the residual of walker(s) [0, 1, 2, 3] is not the data minus the templates
                         of the state. In walker 2 a signal of SNR 0.155 is too much or missing.
                         Was a template subtracted and not the old one put back, or were coordinates written
                         without the residual? branch_view(...).commit(w, x) does both.
                         The contract: After a step, the residual of every walker is the data minus the templates
                         of the sources in the state, and its noise is the one of the noise parameters there. A
                         source that was removed (inds false) is not subtracted.
```

### Several sources in one step

An operator that changes several sources together gets them back in the residual, with the argument `residual` of
`fit.add_operator` ([Several sources in one step](three_ways_in.md#several-sources-in-one-step)). Give the check the
same argument:

```python
def joint(model, state):
    accepted = np.zeros(state.log_like.shape)
    for w, walker in enumerate(model.analysis_container_arr):
        old = state.branches["line"].coords[0, w].copy()          # [slot, parameter]; every slot has a line
        new = old + [4e-3, 1e-3] * model.random.randn(*old.shape)
        if not all(np.isfinite(log_prior(one)) for one in new):
            continue
        change = (walker.calculate_signal_likelihood({"line": new})
                  - walker.calculate_signal_likelihood({"line": old}))
        if np.log(model.random.rand()) < change:                  # flat priors
            state.branches["line"].coords[0, w] = new
            accepted[0, w] = 1
    return state, accepted


TWO = dict(LINE, nleaves_max=2, injection=[[-21.5, 2.9], [-21.5, 3.1]])
print(check_operator(joint, "line", residual="own", fit=small, **TWO))
```

`joint` puts nothing back and subtracts nothing. If it did, the line `data` would find it: each source would be in the
residual twice.

## What is checked

| Line | What the fit needs | What breaks it, usually |
|---|---|---|
| `template` | a signal on the grid of the data, the same one for the same parameters | units; another number of samples; one array that is filled again and again; an error other than `WaveformDomainError` where there is no source |
| `prior` | finite for its own draws; the starting point is inside | parameters in another order |
| `stored` | the fit can be loaded from its file | a sub-state without `sub_backend` |
| `residual` | data minus the templates of the stored parameters, after every step | parameters written without the residual |
| `numbers` | the stored log-likelihood is that of the residual | a full operator that does not update `state.log_like` |
| `own branches` | the other sources stay | with `residual=`: a change of a source that the operator was not handed |
| `restart` | the run goes on from its file as if it had not stopped | a counter, a step size or a cache in the operator, without [`for_restart`](three_ways_in.md#what-your-sampler-promises); random numbers that are not from `model.random` |
| `walkers` | each walker uses its own residual and noise | walker 0 in the place of `w` |
| `ranks` | four ranks with one walker each do the same as one process | a mean over the walkers; the number of a walker in the whole fit in the place of its row, [`model.placement.w0 + w`](ranks_and_gpus.md) instead of `w` |
| `no data` | without information in the data, the sampler gives back the prior | a step that is not as likely as the step back; the edges of the prior; a forgotten ratio of priors |
| `data` | with data, it gives back the posterior | a factor in the log-likelihood; the residual of another walker; a source that is put back twice |

The last two are the most important ones. The check starts four walkers at independent draws of the right
distribution, lets them make five steps, and does this 200 times. Afterwards the walkers must still have
that distribution, however small the steps are. The report gives the largest difference in units of its
statistical error, and up to 5 pass. For `no data`, the noise is made so strong that the data
say nothing. For `data`, the check puts a template of its own in the place of yours, for which the
posterior is known. Each walker has another one.

The rules in full: [The contract](../user/plugins.rst).

## If your sampler is different

| Your sampler | Tell the check |
|---|---|
| uses the parameters of other walkers, as a stretch move does | `reads_other_walkers=True` |
| is added with `residual=` | the same `residual=` |
| changes sources of several branches in one step | `residual=["line", "second"]`, and a `fit` that has the branch `second`, added with `operators=[]`. The line `data` is left out |
| picks its sources with a function | `residual=` with this function, and `stay_open=True` or `drift="undo"`. The operator is alone in the check, so no other one brings back a source that has left the selection |
| changes signal and noise together | `also_changes=["psd"]` |
| makes its templates itself, and not with the `signal_gen` of the fit | `own_templates=True` |
| is made to search, and not to sample | `samples=False` |
| needs longer until it moves | `steps=20` |
| is a full operator | the entry for the recipe: `check_operator(MyOperator("my_operator"), ...)` |
| belongs into a ready-made fit | that fit: `check_operator("psd_pe", "psd", fit=erebor.noise_only_lite(data_mode="synthetic"), ...)` |

With `reads_other_walkers=True`, the lines `walkers` and `ranks` are left out. The line `data` still finds
a sampler that uses the residual of another walker.

## Keep the check

Put it into a test, and run it after every change:

```python
def test_my_sampler():
    check_operator(sampler(step=[0.8, 0.25]), "line", fit=small, **LINE)
```

The random numbers have a fixed seed. So the result is the same every time, until your code changes.

## What the checks do not show

- **Whether your sampler finds the source.** They start near it. Try that in a fit of its own, with
  several starting points.
- **Whether your waveform is right.** They know only that it is the same each time.
- **Small errors.** With 200 starts, they see that the mean of a parameter is wrong by about a fifth of
  the width of its distribution, in all walkers together. `starts=2000` sees a third of that, and takes ten
  times as long. A right sampler fails by chance about once in ten thousand times; then another `seed=`
  passes.
- **A GPU, or MPI itself.** Everything runs on the CPU in one process; the four ranks are threads.

# Three ways in

This page shows the three places in a global fit where your own sampler can sit. It is for
someone who has a sampler, or another package that contains one. The same small sampler goes
through all three.

The global fit is experimental, and this interface will change.

| Way | Your sampler is | Take it when |
|---|---|---|
| 1. A basic branch | a function, called at every iteration | you want a source sampled, together with the others |
| 2. The loop | the body of a `for` loop | you try things out, or your code wants to be in charge |
| 3. A full operator | a class with a setup step | it needs heavy preparation, settings, its own place in the order of the operators, or several GPUs |

If you have a source but no sampler, you need none of them:
[Add a source](add_a_source.md) works without an operator of your own.

An *operator* receives the state of the fit and the residuals, and generates the next state. A *move* is one
proposal of a sampler inside it. (Before version 2.0.0b1 the operators were called moves. The old names, such as
`fit.add_move` and `moves=`, still work.)

## The source and the sampler

The source is the sine wave of [Add a source](add_a_source.md).

```python
import numpy as np
from eryn.priors import UniformDistribution
from lisatools.domains import TDSettings, TDSignal

# The data grid of erebor.blank: 256 x 256 samples, 5 s apart, starting at 0.
N, DT = 256 * 256, 5.0
T = np.arange(N) * DT
GRID = TDSettings(N=N, dt=DT, t0=0.0, force_backend="cpu")


def line_template(log10_amp, f_mhz):
    phase = 2 * np.pi * f_mhz * 1e-3 * T
    xyz = [10**log10_amp * np.sin(phase + k * 2 * np.pi / 3) for k in range(3)]
    return TDSignal(np.stack(xyz), GRID)


PRIORS = {0: UniformDistribution(-23.0, -21.0),   # log10 of the amplitude
          1: UniformDistribution(2.9, 3.1)}       # frequency in mHz
TRUTH = np.array([-22.0, 3.0])
```

The sampler is one Metropolis step per walker. A *walker* is a complete state of the fit with
its own *residual*: the data minus the templates of every source.

```python
STEP = np.array([4e-3, 1e-5])                         # typical size of one step


def log_prior(x):
    return sum(float(PRIORS[i].logpdf(x[i])) for i in range(len(x)))


def metropolis(model, state):
    accepted = np.zeros(state.log_like.shape)         # [temperature, walker]
    x = state.branches["line"].coords[0]              # [walker, source, parameter]
    for w, walker in enumerate(model.analysis_container_arr):
        old = x[w, 0].copy()
        new = old + STEP * model.random.randn(2)
        if not np.isfinite(log_prior(new)):
            continue                                  # outside the prior: reject
        change = (walker.calculate_signal_likelihood({"line": new})
                  - walker.calculate_signal_likelihood({"line": old}))
        if np.log(model.random.rand()) < change + log_prior(new) - log_prior(old):
            x[w, 0] = new                             # nothing else to do
            accepted[0, w] = 1
    return state, accepted
```

`walker.data` is the residual of this walker, a signal, and `walker.sens_mat` its noise.
`calculate_signal_likelihood({"line": x})` is the log-likelihood of the residual minus the template with the
parameters `x`. That is the right number only if the line is still in the residual, and it is: see below.

**The size of the steps** decides how well this samples. Change one parameter at a time until the
log-likelihood is lower by one half: the change is a good step, or a little too large if the parameters
depend on each other. Count the accepted steps. Between a fifth and a half of them is good. If it is one in
a hundred, the chain hardly moves, and its spread means nothing.

## Way 1: a basic branch

```python
from lisatools.globalfit.stock import erebor


def make_fit(folder, operators):
    fit = erebor.blank(nwalkers=4, ntemps=1, min_freq=1e-3, file_store_dir=folder,
                       make_diagnostic_plots=False)
    fit.add_branch("line", ndim=2, priors=PRIORS, signal_gen=line_template,
                   injection=TRUTH[None, :], operators=operators)
    fit.build()
    data = fit.general_info.input_data_residual_array     # all zero in a blank fit
    data.add_signal(line_template(*TRUTH).transform(data.settings))
    return fit


fit = make_fit("way_1", operators=[metropolis])
for model, state in fit.sample(iterations=20):
    print(state.log_like[0])
```

The fit calls `metropolis(model, state)` once per iteration. Your function only changes parameters.
lisatools does the bookkeeping:

1. It computes the templates of your sources from the parameters in the state, and puts them back into
   the residual: the data minus everything *except your own sources*.
2. It calls your function.
3. It computes the residual again, with the templates of the parameters that your function returned. It also
   computes the stored log-likelihood from the residual, and the log-prior from the priors of the branches.

While your function runs, the residual is yours to change. Add and subtract at every inner step, if you like. When
it returns, lisatools computes the residual again from the parameters. If your function
stops with an error, parameters and residual are as before.

Who knows `enchilada`: a function gets its own residual, as a block does there. The difference is that no
template is stored for the next operator. Each one is computed from the parameters that are in the state now.
So several operators may change the same source, and one operator several kinds of sources.

### Which sources are still in the residual

The argument `residual` of `fit.add_operator` says so.

| `residual=` | Your function gets the data minus | Who keeps the residual |
|---|---|---|
| `"own"`, the default | everything except the sources of its `branch` | lisatools |
| `["line", "second"]` | everything except the sources of these branches: for a step that changes them together | lisatools |
| a function of the state | everything except the sources that it picks | lisatools |
| `"full"` | everything | your function |

Every branch needs a `signal_gen`. Without a `branch`, `"own"` means `"full"`: then there is nothing
of its own. The massive black holes, EMRIs and stellar-mass binaries of the ready-made fits can be asked for, too.
Galactic binaries and the noise cannot yet: use `"full"`.

**Several branches together.** Add a second source, and step in both at once:

```python
def both(model, state):
    accepted = np.zeros(state.log_like.shape)
    for w, walker in enumerate(model.analysis_container_arr):
        old = {name: state.branches[name].coords[0, w, 0].copy() for name in ("line", "second")}
        new = {name: x + STEP * model.random.randn(2) for name, x in old.items()}
        change = walker.calculate_signal_likelihood(new) - walker.calculate_signal_likelihood(old)
        if np.log(model.random.rand()) < change:      # flat priors, and far from their edges
            for name, x in new.items():
                state.branches[name].coords[0, w, 0] = x
            accepted[0, w] = 1
    return state, accepted


def two_lines(folder):
    fit = make_fit(folder, operators=[])
    fit.add_branch("second", ndim=2, priors={0: PRIORS[0], 1: UniformDistribution(3.2, 3.4)},
                   signal_gen=line_template, injection=[[-22.0, 3.3]], operators=[])
    data = fit.general_info.input_data_residual_array
    data.add_signal(line_template(-22.0, 3.3).transform(data.settings))
    return fit


fit = two_lines("together")
fit.add_operator(both, residual=["line", "second"])
fit.add_operator(metropolis, branch="line")           # another operator of the same source is fine
for model, state in fit.sample(iterations=5):
    pass
```

**Some of the sources.** With thousands of sources in a branch, an operator works on a few of them at a time. Pass a
function of the state that picks them. It returns an array like `state.branches[name].inds`
(temperature, walker, source), `True` where you want to have the source. For the galactic binaries between 3.00 and
3.01 mHz it would be

```text
def choose(state):
    f = state.branches["gb"].coords[..., 1]
    return (f > 3.00) & (f < 3.01)
```

Empty slots do not matter. To pick from several branches, return `{"line": array, "second": array}`. While your
function runs, `model.own_sources` has the result: `{branch: array (walker, source)}`. Change these sources only.
lisatools looks at every source at the end, and an error names the branch, the walker and the slot if another one
has changed.

The example has three lines in one branch, and an operator for those below 3.05 mHz:

```python
BELOW = 3.05


def choose(state):
    return state.branches["line"].coords[..., 1] < BELOW


def walk_below(model, state):
    accepted = np.zeros(state.log_like.shape)
    x = state.branches["line"].coords[0]              # [walker, source, parameter]
    for w, walker in enumerate(model.analysis_container_arr):
        mine = np.flatnonzero(model.own_sources["line"][w])
        if len(mine) == 0:
            continue                                  # no line of this walker is there now
        old = x[w, mine].copy()
        new = old + STEP * model.random.randn(*old.shape)
        if not all(np.isfinite(log_prior(one)) and one[1] < BELOW for one in new):
            continue                                  # outside the prior or the range: reject
        change = (walker.calculate_signal_likelihood({"line": new})
                  - walker.calculate_signal_likelihood({"line": old}))
        if np.log(model.random.rand()) < change:      # flat priors
            x[w, mine] = new
            accepted[0, w] = 1
    return state, accepted


from lisatools.globalfit.moves import SliceMove

THREE = np.array([[-22.0, 2.95], [-22.0, 3.0], [-22.0, 3.08]])
fit = erebor.blank(nwalkers=4, ntemps=1, min_freq=1e-3, file_store_dir="some", make_diagnostic_plots=False)
fit.add_branch("line", ndim=2, nleaves_max=3, priors=PRIORS, signal_gen=line_template, injection=THREE,
               operators=[])
fit.add_operator(walk_below, branch="line", residual=choose)
fit.add_operator(SliceMove("line"))                   # moves all three
fit.build()
data = fit.general_info.input_data_residual_array
for one in THREE:
    data.add_signal(line_template(*one).transform(data.settings))
for model, state in fit.sample(iterations=5):
    pass
```

A source may leave the range while your function runs, if the function lets it (this one does not: `one[1] < BELOW`).
That is fine for the residual: what was handed over and what was born is subtracted at the end, wherever it is then.
But such a source is not picked at the next call, so this operator alone cannot bring it back, and that
shifts the posterior. In a test with a known posterior the mean moved by up to half a width when this operator
made 25 steps for each step of the others, and by 0.001 widths when the others made as many. So do
one of these:

- reject every inner step that leaves the range, as above. Then nothing is shifted;
- keep an operator in the stage that moves all sources, and does most of the work. The ready-made ones do;
- pass `drift="undo"`. lisatools asks `choose` again after the step, and undoes the step of a walker where it
  picks other sources than before.

`choose` must not draw random numbers.

**Everything yourself.** With `residual="full"` the function gets the data minus everything, and
what it leaves in the residual stays there. It has to match the parameters: put your old template back, and subtract
the new one. Use this for something that no parameters describe, such as a glitch that you remove by hand, and for a
branch without a `signal_gen`.

```python
def by_hand(model, state):
    x = state.branches["line"].coords[0]
    for w, walker in enumerate(model.analysis_container_arr):
        old = x[w, 0].copy()
        new = old + STEP * model.random.randn(2)
        before = walker.likelihood(complex=False)     # of data - everything, the old line included
        walker.add_signal_to_data({"line": old})
        walker.subtract_signal_from_data({"line": new})
        if np.log(model.random.rand()) < walker.likelihood(complex=False) - before:
            x[w, 0] = new
        else:                                         # rejected: the residual as it was
            walker.add_signal_to_data({"line": new})
            walker.subtract_signal_from_data({"line": old})
    return state, None


fit = make_fit("by_hand", operators=[])
fit.add_operator(by_hand, branch="line", residual="full")
for model, state in fit.sample(iterations=5):
    pass
```

**Do not mix the two.** The same function *without* `residual="full"` is wrong. lisatools has put the line back
already, and `add_signal_to_data({"line": old})` puts it there a second time. The function compares the likelihoods of a
residual with the line in it twice, and accepts and rejects the wrong steps. The residual is right again afterwards,
so nothing looks odd. lisatools writes a warning to the log when the first thing that a function does to
a residual is to add a template, but it does not see everything: not what you write into the array yourself. So if
you have a function that does its own bookkeeping, delete those lines, or pass `residual="full"`.

**Memory and time.** While your function runs there is a copy of the residual of every walker, on the same GPU:
channels x pixels x 8 bytes each in the wavelet domain. Between the calls lisatools keeps the last template of each
walker and branch, of the same size, and uses it again if the parameters are bitwise the same. So a
call costs one template per walker for the parameters that it returns, and one for those that it finds if another
operator has changed them. `FunctionOperator(function, branch=..., keep_templates=False)` keeps nothing.
To see that all is well, run a few iterations with `GF_RESIDUAL_CHECK=1` in the environment: then every
residual is compared with the data minus all templates after each call, which is slow.

## Way 2: the loop

In the body of the loop you do the work, and the operator of the fit does nothing. Here `model` has the full
residual: the data minus everything. `branch_view` does the bookkeeping for one branch and one walker at a time.

```python
from lisatools.globalfit import branch_view


def metropolis_with_view(model, state):
    view = branch_view(model, state, "line")
    accepted = np.zeros(state.log_like.shape)
    for w in view.walkers:
        old = view.coords(w)[0]                       # the only source of this branch
        new = old + STEP * model.random.randn(2)
        if not np.isfinite(log_prior(new)):
            continue
        with view.conditional_residual(w):
            change = view.log_like(w, new) - view.log_like(w, old)
            if np.log(model.random.rand()) < change + log_prior(new) - log_prior(old):
                view.commit(w, new)
                accepted[0, w] = 1
    return state, accepted


def do_nothing(model, state):
    return state, None


fit = make_fit("way_2", operators=[do_nothing])
for model, state in fit.sample(iterations=20):
    metropolis_with_view(model, state)
```

| Call | What you get |
|---|---|
| `view.walkers` | the walkers to go through |
| `view.coords(w)` | a copy of the parameters, one row per source |
| `view.noise(w)` | the noise model of this walker |
| `with view.conditional_residual(w) as residual:` | the residual with the templates of this branch put back: what your source has to explain. It is a signal; `residual.arr` is the array |
| `view.log_like(w, x)` | the log-likelihood with the parameters `x`. Changes nothing |
| `view.commit(w, x)` | writes the parameters `x` and subtracts their templates |

When the `with` block ends without a commit, the old templates are subtracted again. This also
happens when your code stops with an error. So the residual always matches the parameters. A view also works
inside an operator of way 1, in every mode: it knows what is in the residual already.

Each step is written to the file before your loop body runs. A change that you make there is
written with the next step, and the change of the last round is not written.

The line `operators=[do_nothing]` matters: a branch that was added without `operators` is sampled by
the default operator.

## Way 3: a full operator

A full operator has two parts. The entry in the recipe has a `setup`, which runs once when the run
is prepared. It returns the object whose `propose` runs at every iteration.

```python
from eryn.moves import Move as ErynMove
from lisatools.globalfit import Operator
from lisatools.globalfit.moves import GlobalFitOperator
from lisatools.utils.utility import asnumpy


class RunningMetropolis(GlobalFitOperator, ErynMove):
    def __init__(self, repeats):
        GlobalFitOperator.__init__(self, name="metropolis")
        ErynMove.__init__(self)
        self.repeats = repeats

    def propose(self, model, state):
        total = np.zeros(state.log_like.shape)
        with self.own_residual(model, state, ["line"]):      # the line is in the residual now
            for _ in range(self.repeats):
                state, accepted = metropolis(model, state)
                total += accepted
        state.log_like[:] = asnumpy(model.analysis_container_arr.likelihood(complex=False))
        return state, total


class MetropolisOperator(Operator):
    def __init__(self, name, repeats, **kwargs):
        super().__init__(name, **kwargs)
        self.repeats = repeats

    def setup(self, ctx):                 # ctx has the data settings, the priors, the GPUs, ...
        return RunningMetropolis(self.repeats)


fit = make_fit("way_3", operators=[MetropolisOperator("metropolis", repeats=3)])
for model, state in fit.sample(iterations=10):
    pass
print(fit.list_operators())
```

`self.own_residual(model, state, ...)` is what a function gets by itself. It takes the same values as
`residual=`, and it builds the templates and computes the residual at the end of the block. Leave it out, and
you have the data minus everything.

Here you update `state.log_like` yourself, as the last line of `propose` does. `state.log_prior`
stays at zero unless you fill it too. `Operator` also takes `every=5`, which runs the operator at every
fifth iteration, and a recipe can have several stages with different operators.
[Ranks and GPUs in an operator](ranks_and_gpus.md) shows a full operator that runs on several GPUs.
`own_residual` and `branch_view` work there too, and serve the walkers of each rank.

## If your sampler is another package

It probably wants plain NumPy arrays. Ask the view for a copy, which is yours to keep and to change, and
which is in the memory of the computer when the fit runs on a GPU:

```python
run = make_fit("arrays", operators=[do_nothing]).prepare()
view = branch_view(run.model, run.state, "line")

with view.conditional_residual(0, copy=True) as residual:
    r = residual.arr                                  # [channel, frequency layer, time]
inverse_noise = asnumpy(view.noise(0).invC)           # [channel, channel, frequency layer, time]

without = -0.5 * np.einsum("iab,ijab,jab->", r, inverse_noise, r)
print(without, view.log_like(0, view.coords(0)))      # log-likelihood without and with the source
```

Hand `r` and `inverse_noise` to the package, and give its answer to `view.commit(0, x)`. This
goes in the place of the Metropolis step above, in any of the three ways. In way 1 you can also take
`walker.data.arr` and `walker.sens_mat.invC`, and write the answer into `state.branches["line"].coords`.

## Changing the residual before the loop starts

Suppose you know one signal in the data and want it gone before the first iteration. Prepare
the run, change the residuals, then loop:

```python
known = line_template(-21.5, 5.0)                     # a signal that is not in the fit

fit = make_fit("adjusted", operators=[metropolis])
data = fit.general_info.input_data_residual_array
data.add_signal(known.transform(data.settings))       # here it is part of the data

run = fit.prepare()                                   # nothing is sampled yet
print(run.state.log_like[0])                          # very low: nothing explains the signal

aca = run.model.analysis_container_arr                # one residual per walker
aca.add_signal_to_residual([known.transform(aca.settings)] * len(aca))

for model, state in run.sample(iterations=20):
    print(state.log_like[0])
```

**Mind the name.** `add_signal_to_residual` adds a signal to the *model*, so it *subtracts* the
signal from the residual: residual = data − signals. `remove_signal_from_residual` puts it back.
Pass one template per walker, or name the walkers with `data_index=[0, 2]`.

`run.model` and `run.state` are the objects that the loop hands you. So you can also call
`branch_view(run.model, run.state, "line")` here, for example to choose the starting points.

What happens when:

```
run = fit.prepare()              residual = data − templates of all branches at the start
aca.add_signal_to_residual(...)  residual = residual − your template
run.sample(...) starts           the log-likelihood is computed from the residual
iteration 1                      the operators run, and the step is written to the file
    your loop body               a change made here is written with iteration 2
iteration 2                      ...
```

What lasts, and for how long:

| You change | It lasts | In the file |
|---|---|---|
| a residual, before the loop or in it | as long as the run is in memory | never. The log-likelihoods in the file include it |
| parameters, with `view.commit` in the loop | as long as the run is in memory | with the next step |
| anything after the last round of the loop | until the next `run.sample(...)`, which goes on from there | with the first step of that loop |

**After a restart** the script runs from the top. `prepare()` takes the last parameters from the
file and makes the residuals again from the data and the templates of the branches. It does not
know about your known signal. So keep the lines between `prepare()` and `run.sample()` in the
script: they do the same change again.

**With `store=False`** no step is written. Everything above holds while the run is in memory,
and a restart begins at the starting points.

`prepare()` in other situations:

- *After `fit.build()`*, as above, it uses what was built, with your changes of the data.
- *Called a second time*, it starts again from the data and the file. The first run is closed,
  and its changes are gone.
- *Followed by `fit.sample()` or `fit.run()`* in place of `run.sample()`, it leads to an error:
  they would prepare again and drop your changes.
- *Under several MPI ranks* it stops with an error. There, take the signal out of the data
  before the fit gets them.

## What your sampler promises

1. You change the sources that you asked for, and no others.
2. With `residual="full"`, and in the loop: the residual of every walker matches the parameters. `branch_view`
   takes care of it. In the other modes lisatools does.
3. A step leaves the posterior unchanged, as in any Markov chain. A sampler that keeps adapting,
   or that remembers things between calls, is yours to justify. What it remembers is also lost
   at a restart.

## Limits today

- lisatools builds the templates of branches that have a `signal_gen`, and of the black holes, EMRIs and
  stellar-mass binaries of the ready-made fits. For galactic binaries and the noise use `residual="full"`.
- Your operator reads and writes the coldest temperature only.
- Ways 1 and 2 work in one process. Under several MPI ranks a function stops with an error when the run is
  prepared, unless it has `residual="full"`: then it gets the walkers of the first rank. A full operator that runs
  on every rank has no such limit.

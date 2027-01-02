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
[Add a source](add_a_source.md) works without an operator of your own. If you have a block that was written for the package
enchilada, `fit.add_block` takes it as it is: [Use a block written for enchilada](use_an_enchilada_block.md).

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

The sampler is one Metropolis step for every source of every walker. A *walker* is a complete state of the fit with
its own *residual*: the data minus the templates of every source.

```python
from lisatools.globalfit import branch_view

STEP = np.array([4e-3, 1e-5])                         # typical size of one step


def log_prior(x):
    return sum(float(PRIORS[i].logpdf(x[i])) for i in range(len(x)))


def metropolis(model, state):
    view = branch_view(model, state, "line")
    accepted = np.zeros(state.log_like.shape)         # [temperature, walker]
    for w in view.walkers:
        for i, old in enumerate(view.coords(w)):      # one source after the other
            new = old + STEP * model.random.randn(2)
            if not np.isfinite(log_prior(new)):
                continue                              # outside the prior: reject
            with view.conditional_residual(w, source=i):      # put this source back
                change = view.log_like(w, new, source=i) - view.log_like(w, old, source=i)
                if np.log(model.random.rand()) < change + log_prior(new) - log_prior(old):
                    view.commit(w, new, source=i)
                    accepted[0, w] += 1
    return state, accepted
```

**The size of the steps** decides how well this samples. Change one parameter at a time until `view.log_like` is
lower by one half: the change is a good step, or a little too large if the parameters depend on each other. Count
the accepted steps. Between a fifth and a half of them is good. If it is one in a hundred, the chain hardly moves,
and its spread means nothing.

The view does the bookkeeping:

| Call | What you get |
|---|---|
| `view.walkers` | the walkers to go through |
| `view.coords(w)` | a copy of the parameters, one row per source |
| `view.noise(w)` | the noise model of this walker |
| `with view.conditional_residual(w, source=i) as residual:` | the residual with the template of source `i` put back: what this source has to explain. It is a signal; `residual.arr` is the array |
| `view.log_like(w, x, source=i)` | the log-likelihood if this source had the parameters `x`. Changes nothing |
| `view.commit(w, x, source=i)` | writes the parameters `x` and subtracts their template |

When the `with` block ends without a commit, the old template is subtracted again. This also
happens when your code stops with an error. So the residual always matches the parameters. Leave `source` out, and the
same calls are about all sources of the branch together: `x` then has one row per source.

### Why one source at a time

The residual is what all operators share. It is the data minus *everything*, and your operator gets it like this. The parameters
in the state are the record of every source. Nobody stores templates, for two reasons:

- *A stored template gets old.* Another operator may have changed the source since. So the template that you put back
  has to be computed from the newest parameters. The view does that.
- *Templates of black holes and EMRIs are expensive.* To work on one source of N, you need two: the one that you put back,
  and the one that you subtract at the end. The other N−1 sources are in the residual already, and nobody touches them. If you
  were handed a residual without any of your N sources, you would first have to compute the other N−1 and take them out, for
  every source again.

Who knows `enchilada`: there, each block keeps its last template, and no other block can change it. Here, the
residual is what is kept. So several operators may change the same source, and one operator several kinds of sources.

If you want to change several sources in one step, they have to be back in the residual together.
[Several sources in one step](#several-sources-in-one-step) shows how.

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

The fit calls `metropolis(model, state)` once per iteration, with the data minus everything. Afterwards it computes the stored
log-likelihood from the residuals, and the log-prior from the priors of the branches.

## Way 2: the loop

The function is called in the loop, and the operator does nothing.

```python
def do_nothing(model, state):
    return state, None


fit = make_fit("way_2", operators=[do_nothing])
for model, state in fit.sample(iterations=20):
    metropolis(model, state)
```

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

Here, too, the residual is the data minus everything. You update `state.log_like` yourself, as the last line of `propose` does. `state.log_prior`
stays at zero unless you fill it too. `Operator` also takes `every=5`, which runs the operator at every
fifth iteration, and a recipe can have several stages with different operators.

## Where your function runs

On a laptop, one process has all walkers. On a cluster, a fit is often several processes, one for each GPU, and each has
some of the walkers. MPI, with which they talk, calls them *ranks*. Write your function once. lisatools calls it on
every rank, for the walkers of this rank, and puts the results together:

```text
one process                          four ranks, mpiexec -n 5 (the fifth saves)

metropolis(model, state)             rank 0  metropolis(model, state)   walker 0
    walkers 0, 1, 2, 3               rank 1  metropolis(model, state)   walker 1
                                     rank 2  metropolis(model, state)   walker 2
                                     rank 3  metropolis(model, state)   walker 3
                                     then rank 0 collects parameters, accepted steps and log-likelihoods
```

In each call, `model` and `state` are about the walkers of this rank and no others: their residuals, their noise, their
parameters, and arrays like `state.log_like` with one column for each of them. So go through `view.walkers`, or
`enumerate(model.analysis_container_arr)`, and never write the number of walkers into the function.
The view, `residual=`, `model.own_sources` and everything else on this page work in the same way. It is the same for the
`propose` of a class, way 3.

- **Start the fit with `fit.run()`,** in the same script on every rank ([Run on a cluster](run_on_a_cluster.md)).
  `fit.sample()` is for one process. Every rank builds the fit, and nothing sends your function to the others. So
  add the same operators under the same names on all of them, before `fit.run()`. If one is missing somewhere, the run stops at
  the start and names it.
- **Random numbers:** `model.random` is another stream on every rank. So one process and four ranks give other
  chains, of the same distribution. A function that draws nothing gives the same numbers.
- **Other walkers:** a function that reads the parameters of other walkers sees those of its rank. With one walker for each
  rank there are none.
- **What your function keeps** in variables of its own stays on its rank.
- **A function that only looks,** to print or to plot something, can run once instead:
  `fit.add_operator(look, on="head")`. It runs on rank 0 and sees the parameters of all walkers, and the residuals of
  the walkers of rank 0. If it changes a parameter or a residual, the run stops, because the other ranks would not know.
  It can [share out work of its own](ranks_and_gpus.md#share-out-work-from-the-first-rank), such as a large table.
- **Where it runs,** if you need to know, is in `model.placement`: the rank, its walkers and its GPUs. See
  [Ranks and GPUs in an operator](ranks_and_gpus.md).
- **The temperatures** of a branch that has them (`state.sub_states`) travel too, except those of galactic binaries, which
  are large. An operator of theirs says `branch="gb"`.
- **Ranks that share a walker** (`ranks_per_block`) cannot run functions, and say so.

To see how your function behaves on several ranks without a cluster, use [Check your plug-in](check_your_plugin.md): it
compares one process with one rank for each walker.

## Several sources in one step

Two sources that overlap are sampled badly one after the other: what one explains, the other cannot take over. A step
that changes both at once needs both in the residual, for the whole call. The argument `residual` of `fit.add_operator`
asks for it. lisatools then computes the templates of these sources from the parameters, puts them back, calls
your operator, and computes the residual again from the parameters that you return.

| `residual=` | Your operator gets the data minus |
|---|---|
| `"full"`, the default | everything. You put back one source at a time, as above |
| `["line", "second"]` | everything except the sources of these branches |
| `"own"` | everything except the sources of its own `branch` |
| a function of the state | everything except the sources that it picks |

**Take one of the last three only if your step changes all these sources together.** Everything that you ask for is
in the residual for the whole call, so every likelihood in your operator has to contain the templates of all of them. If you
compare one source with the residual while the others are still in it, it sees them as if they were noise.

Add a second line, and step in both at once:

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


fit = make_fit("together", operators=[metropolis])    # other operators of the same source are fine
fit.add_branch("second", ndim=2, priors={0: PRIORS[0], 1: UniformDistribution(3.2, 3.4)},
               signal_gen=line_template, injection=[[-22.0, 3.3]], operators=[])
fit.add_operator(both, residual=["line", "second"])
data = fit.general_info.input_data_residual_array
data.add_signal(line_template(-22.0, 3.3).transform(data.settings))
for model, state in fit.sample(iterations=5):
    pass
```

`both` only changes parameters. There is nothing to put back and nothing to subtract. `walker.data` is the residual of this walker,
`walker.sens_mat` its noise, and `calculate_signal_likelihood(x)` the log-likelihood of the residual minus the templates with
the parameters `x`. While your operator runs, the residual is yours to change, as often as you like. What you leave
in it does not count. If your operator stops with an error, parameters and residual are as before.

### What is there when your operator is called

| You get | It is |
|---|---|
| `model.analysis_container_arr[w]` | walker `w`: `.data` is its residual, with your sources in it, and `.sens_mat` its noise |
| `model.own_sources["line"]` | the sources that were put back: `True` or `False`, `[walker, slot]` |
| `state.branches["line"].coords[0]` | the parameters, `[walker, slot, parameter]` |
| `state.branches["line"].inds[0]` | which slots hold a source, `[walker, slot]` |
| `model.random` | the random numbers of the run, as `np.random` |

A branch has a fixed number of slots for its sources, and a slot can be empty. So for a walker `w`:

```text
mine = model.own_sources["line"][w] & state.branches["line"].inds[0, w]    # you may change or remove these
free = ~state.branches["line"].inds[0, w]                                  # empty slots, for new sources
```

Every other source belongs to somebody else. Changing or removing it is an error when your operator returns, and the
message names the branch, the walker and the slots. To remove a source, set its `inds` to `False`. To add one, write its
parameters into a free slot and set `inds` to `True`. `model.own_sources` stays as it was at the start of the call.

### Some sources of a branch

Pass a function of the state that picks them. It may pick by anything that is in the state. It returns an array like
`state.branches[name].inds`, with the axes temperature, walker and slot, `True` where you want to have the source. For
example the black holes in a patch of the sky, here around the galactic centre:

```text
def near_the_galactic_centre(state):
    alpha = state.branches["mbh"].coords[..., 8]          # right ascension
    sin_delta = state.branches["mbh"].coords[..., 9]
    return (abs(alpha - 4.65) < 0.3) & (abs(sin_delta + 0.48) < 0.2)

fit.add_operator(my_function, branch="mbh", residual=near_the_galactic_centre)
```

Empty slots do not matter. To pick from several branches, return `{"line": array, "second": array}`. The function must
not draw random numbers. Sources that are not picked stay subtracted, and their templates are not computed.

Here is an operator for the lines with an amplitude above 10⁻²². The branch has three lines, and two of them are
louder. Both are in the residual, so both are in `old` and `new`, and they are changed together:

```python
def loud(state):
    return state.branches["line"].coords[..., 0] > -22.0


def step_of_my_sources(model, state):
    accepted = np.zeros(state.log_like.shape)
    x = state.branches["line"].coords[0]              # [walker, slot, parameter]
    for w, walker in enumerate(model.analysis_container_arr):
        mine = np.flatnonzero(model.own_sources["line"][w])
        if len(mine) == 0:
            continue                                  # no loud line in this walker now
        old = x[w, mine].copy()
        new = old + STEP * model.random.randn(*old.shape)
        if not all(np.isfinite(log_prior(one)) for one in new):
            continue
        change = (walker.calculate_signal_likelihood({"line": new})
                  - walker.calculate_signal_likelihood({"line": old}))
        if np.log(model.random.rand()) < change:      # flat priors
            x[w, mine] = new
            accepted[0, w] = 1
    return state, accepted


THREE = np.array([[-21.9, 2.95], [-21.95, 3.0], [-22.2, 3.05]])


def three_lines(folder):
    fit = erebor.blank(nwalkers=4, ntemps=1, min_freq=1e-3, file_store_dir=folder, make_diagnostic_plots=False)
    fit.add_branch("line", ndim=2, nleaves_max=3, priors=PRIORS, signal_gen=line_template, injection=THREE,
                   operators=[metropolis])            # steps in each of the three
    fit.build()
    data = fit.general_info.input_data_residual_array
    for one in THREE:
        data.add_signal(line_template(*one).transform(data.settings))
    return fit


fit = three_lines("loud")
fit.add_operator(step_of_my_sources, branch="line", residual=loud)
for model, state in fit.sample(iterations=5):
    pass
```

*A source may change so much that `loud` would not pick it any more.* That is fine for the residual: lisatools goes by the list of
sources from the start of the call. What was put back and is still alive at the end is subtracted, with its new parameters, and so is
what was born. But this operator does not get the source at the next call, so it alone cannot bring it back, and that
shifts the posterior. In a test with a known posterior the mean moved by up to half a width when this operator
made 25 steps for each step of the others, and by 0.001 widths when the others made as many. So do one of these:

- keep an operator in the stage that moves all sources, and does as much work;
- reject every inner step after which your function would pick other sources. Then nothing is shifted;
- pass `stay_open=True` to `fit.add_operator`. A source that this operator has had once is handed over again
  at every call, until it dies. Nothing is shifted. This is for an operator that always wants the same kind of sources. One that
  goes through different ones from call to call would collect them all;
- pass `drift="undo"`. lisatools asks `loud` again after the step, and undoes the step of a walker where it picks
  other sources than before. Nothing is shifted either, but the work is lost.

*A range of one parameter* is so common that there is a ready-made function for it. `SubBand("line", 2.9, 3.02,
parameter=1)` picks the lines between 2.90 and 3.02 mHz, and has `stay_open`. `SubBands("line", edges, parameter=1)` has several
neighbouring ones, and `numbers(state, own)` says which source is in which.

```python
from lisatools.globalfit import SubBand

fit = three_lines("sub_band")
fit.add_operator(step_of_my_sources, branch="line", residual=SubBand("line", 2.9, 3.02, parameter=1))
for model, state in fit.sample(iterations=5):
    pass
```

### Good to know

- **A class works like a function.** `propose(self, model, state)` of way 3 is called with the sources in the residual and
  `model.own_sources` filled. Pass `residual=` to `fit.add_operator`, or set it in the class: `residual = ["line", "second"]`, or a method
  `residual(self, state)` that picks. lisatools then also updates `state.log_like`.
- **For a part of `propose`,** or for several groups one after the other, leave `residual=` out and open a block for each:
  `with self.own_residual(model, state, ["line", "second"]):`.
- **Do not put a source back that is back already.** An operator like `metropolis` uses the view, which knows what is there. But if you
  write `walker.add_signal_to_data({"line": old})` yourself, and also pass `residual="own"`, the line is in the residual twice. Your
  operator accepts and rejects the wrong steps, and the residual is right again afterwards, so nothing looks odd. lisatools writes
  a warning to the log when the first thing that happens to a residual is that a template is added. It does not see what you write
  into the array yourself.
- **What is served:** branches with a `signal_gen`, and the massive black holes, EMRIs and stellar-mass binaries of the ready-made fits. Not
  the galactic binaries and not the noise.
- **Memory and time.** While your operator runs there is a copy of the residual of every walker, on the same GPU: channels x pixels x
  8 bytes each in the wavelet domain. Between the calls lisatools keeps the last template of each walker and branch, of the same
  size, and uses it again if the parameters are bitwise the same. So a call costs one template per source for the
  parameters that it returns, and one for those that it finds if another operator has changed them.
  `FunctionOperator(function, residual=..., keep_templates=False)` keeps nothing.

## If your sampler is another package

It probably wants plain NumPy arrays. Ask for a copy, which is yours to keep and to change, and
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
goes in the place of the Metropolis step above, in any of the three ways.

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

[Check your plug-in](check_your_plugin.md) shows how to test all of this on a laptop, with one call.

1. The residual of every walker matches the parameters you return. The view takes care of it, or lisatools if you
   pass `residual=`. To see that all is well, run a few iterations with `GF_RESIDUAL_CHECK=1` in the environment: then every
   residual is compared with the data minus all templates after each call, which is slow. Beside the ready-made operators
   of black holes, write `GF_RESIDUAL_CHECK=1e-5`: their templates are made in a faster way and differ by a few millionths.
2. You change the sources that you have put back, and no others.
3. A step leaves the posterior unchanged, as in any Markov chain. A sampler that keeps adapting,
   or that remembers things between calls, is yours to justify. What it remembers is also lost
   at a restart. If your sampler is a class, it can keep it: lisatools stores what its method `for_restart()`
   returns with every row, and gives it to `after_restart()` when the run goes on. See
   `GlobalFitOperator.for_restart`.

## Limits today

- The view serves branches that you added with a `signal_gen`, and the massive black holes, EMRIs and
  stellar-mass binaries of the ready-made fits. It refuses the noise and the galactic binaries.
- It reads and writes the coldest temperature only.
- Way 2, the loop, works in one process.

# Ranks and GPUs in an operator

This page is for someone writing an operator. It says which walkers your code sees,
which GPU it runs on, and how to make it run on every rank. To launch a job, see
[Run on a cluster](run_on_a_cluster.md).

The global fit is experimental, and so is the interface on this page.

## The short version

| You write | It runs on | It sees |
|---|---|---|
| a function `fn(model, state)`, or a class with `propose` | every compute rank | on each rank, the residuals and parameters of that rank's walkers |
| the same, added with `on="head"` | the head rank only | the residuals of the head's walkers; the parameters of all walkers. It must not change anything |
| an operator built on `WalkerFanoutMixin` | every compute rank | the same as a function. You also decide what travels |

In a single process (a laptop, or `fit.sample()`) one rank holds every walker, so
all see everything. The difference only appears under `mpiexec`.

**Most operators need nothing from this page.** [Three ways in](three_ways_in.md) explains where a function
runs. Read on if your operator has temperatures of its own that adapt, or has to send something between the ranks.

## Which rank does what

The shape of the long runs: 4 walkers, 4 GPUs, 6 processes.

```
rank 0   HEAD      walker 0   GPU   runs the recipe, holds every walker's parameters
rank 1   COMPUTE   walker 1   GPU   holds walker 1's residual and noise
rank 2   COMPUTE   walker 2   GPU   holds walker 2's residual and noise
rank 3   COMPUTE   walker 3   GPU   holds walker 3's residual and noise
rank 4   SAVER                      writes the output file
rank 5   MONITOR                    builds the monitor page (split off before the run starts)
```

Residuals are large, so they never leave their rank. Parameters are small, so the
head sends them out and collects them again.

## What happens in one call of `propose`

```
            head                                compute ranks
            ----                                -------------
 propose(model, state)   all walkers
      |  slice the state by walker
      |------------- walkers 1, 2, 3 -------->  propose_local(model, part)
 propose_local(model, part)  walker 0           each on its own walkers and GPU
      |<------------ updated parts -----------
      |  merge
 new state               all walkers
```

`propose` belongs to `WalkerFanoutMixin`. You write `propose_local`. With one
compute rank, `propose` simply calls `propose_local` on the whole state.

A function operator, and a class of your own with `propose`, goes the same way. lisatools writes the
`propose_local` around it. Only with `on="head"` it is called once, on the head; the run logs a warning that
names every such operator.

## The same operator in three shapes

```
one process           4 walkers on 1 rank     propose_local sees 4 walkers
4 GPUs, 4 ranks       1 walker per rank       propose_local sees 1 walker, on each rank
2 GPUs, 2 ranks       2 walkers per rank      propose_local sees 2 walkers, on each rank
```

So never assume the number of walkers. Read it from the state you are handed.
Two less common shapes exist: one rank that owns several GPUs, and several ranks
that share the same walkers. Both are described in the launch guide.

## An operator that decides what travels

```python
import numpy as np
from eryn.moves import Move as ErynMove
from lisatools.globalfit import Operator
from lisatools.globalfit.moves import GlobalFitOperator
from lisatools.globalfit.moves.walkerfanout import WalkerFanoutMixin
from lisatools.globalfit.state import GFState


class MyRuntimeOperator(WalkerFanoutMixin, GlobalFitOperator, ErynMove):
    def __init__(self, ctx, branch):
        GlobalFitOperator.__init__(self, name="my_operator")
        ErynMove.__init__(self)
        self.branch = branch
        self.accepted = np.zeros((ctx.ntemps, ctx.nwalkers))

    def fanout_temperature_controls(self):
        return []                                 # this one has no temperature ladder

    def propose_local(self, model, state):
        aca = model.analysis_container_arr        # this rank's residuals
        new = GFState(state, copy=True)
        nwalkers_here = new.log_like.shape[1]     # this rank's walkers
        accepted = np.zeros(new.log_like.shape)   # numbers, not booleans
        for w in range(nwalkers_here):
            ...                                   # row w of aca goes with column w of new
        new.log_like[:] = np.asarray(aca.likelihood(complex=False))[None, :]
        return new, accepted


class MyOperator(Operator):
    def setup(self, ctx):                         # runs once, on every rank
        runtime = MyRuntimeOperator(ctx, self.branch)
        runtime.fanout_branches = [self.branch]   # the branches it reads or writes
        runtime.install_walker_fanout(ctx.curr)
        return runtime


fit.add_branch("mine", ndim=2, priors=...,
               operators=[MyOperator("my_operator", branch="mine")])
```

On a GPU, `aca.likelihood()` returns a device array. Convert it with
`lisatools.utils.utility.asnumpy` before storing it in the state.

If your operator changes a branch that has its own temperature ladder, it must also keep
the cold row of the ladder and the main state equal (`_sync_cold_row`).

## I want to ...

| I want to | Use |
|---|---|
| run on all walkers | the example above |
| know which walkers this rank holds | `ctx.layout.block_of(ctx.rank)`, which gives `(w0, w1)`. `ctx.layout` can be `None` in a single process |
| use my GPU | build device objects in `setup(ctx)`. The rank's GPU is already selected |
| know whether there is a GPU at all | `ctx.acs.gpus`: a list of device ids, or `None` on the CPU |
| use several GPUs on one rank | `aca.gpu_map[w]` gives the device that holds walker `w` |
| draw random numbers | `model.random`. Each compute rank has its own stream |
| use another walker's current state | not from `propose_local`, which holds only its own walkers. Override `fanout_payload_extra` on the head and `fanout_apply_extra` on the ranks to send what is needed |

## Rules

1. Do heavy construction in `setup`, which runs once. `propose` runs every iteration.
2. Choose the backend when you build an object, never in a call.
3. Do not keep `numpy` or `cupy` as an attribute. The operator would no longer pickle.
4. Never use `MPI.COMM_WORLD` inside an operator. The saver and the monitor are in it, and
   they will not answer.
5. Leave each residual consistent with the parameters you return.
6. Do not override `propose` in a class that uses `WalkerFanoutMixin`. With several
   compute ranks this raises an error.
7. Return `accepted` as numbers, not booleans.

## Expect different numbers in different shapes

Each rank draws from its own random stream. The same seed on one rank and on four
ranks gives different chains that sample the same distribution. Compare runs of
different shapes statistically, not number by number.

## Try it without MPI

`FakeWorld` runs each rank as a thread in one Python process, which is enough to check
that an operator works in every shape:

```python
from lisatools.globalfit.communication.fakecomm import FakeWorld
from lisatools.globalfit.communication.ranks import prepare_rank
from lisatools.globalfit.run import GlobalFit

def one_rank(rank, comm):
    fit = make_my_fit()              # build the fit inside the function, once per rank
    prepare_rank(fit, comm)          # before build()
    fit.build()
    GlobalFit(fit, comm).run_global_fit()

FakeWorld(5).run(one_rank)           # head, three compute ranks and a saver
```

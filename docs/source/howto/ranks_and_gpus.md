# Ranks and GPUs in an operator

This page is for someone writing an operator. It says which walkers your code sees,
which GPU it runs on, and how to share out work between the ranks. To launch a job, see
[Run on a cluster](run_on_a_cluster.md).

The global fit is experimental, and so is the interface on this page.

## The short version

On a cluster, a fit is several processes that talk through MPI, which calls each of them a *rank*. The walkers
are divided among them.

| You write | It runs on | It sees |
|---|---|---|
| a function `fn(model, state)`, or a class with `propose` | every rank that computes | on each rank, the residuals and parameters of that rank's walkers |
| the same, added with `on="head"` | the first rank only | the residuals of the walkers there; the parameters of all walkers. It must not change anything |
| an operator built on `WalkerFanoutMixin` | every rank that computes | the same as a function. You also decide what travels |

In a single process (a laptop, or `fit.sample()`) one rank holds every walker, so
all see everything. The difference only appears under `mpiexec`.

**Most operators need nothing from this page.** [Three ways in](three_ways_in.md) explains where a function
runs.

## I want to ...

`aca` is `model.analysis_container_arr`, which holds the residuals and the noise.

| I want to | Use |
|---|---|
| run on all walkers | a function, or a class with `propose`. There is nothing else to do |
| know which walkers are here, and how many ranks there are | [`model.placement`](#where-am-i), and `ctx.placement` in `setup(ctx)` |
| use my GPU | build device objects in `setup(ctx)`. The GPU of this rank is selected already |
| know whether there is a GPU at all | `model.placement.devices`: the numbers of the GPUs, empty on the CPU |
| use several GPUs on one rank | `with device_context(aca.xp, aca.device_of(w)):` puts what you make next to walker `w` (`device_context` is in `lisatools.utils.device`) |
| share out work of my own, for example a large table | [`model.run_on_ranks(...)`](#share-out-work-from-the-first-rank) in an operator with `on="head"` |
| look at the fit, and change nothing | `fit.add_operator(look, on="head")` |
| draw random numbers | `model.random`. Each rank has its own stream |
| use the current parameters of walkers on other ranks | [an operator that decides what travels](#an-operator-that-decides-what-travels): override `fanout_payload_extra` on the first rank and `fanout_apply_extra` on the others |
| call MPI myself | `model.fanout.comm`, in which are the ranks that compute and no others. `model.fanout` is `None` in one process. A collective call has to be made by every one of these ranks |

## Which rank does what

The shape of the long runs: 4 walkers, 4 GPUs, 6 processes.

```text
rank 0   HEAD      walker 0   GPU   runs the recipe, holds every walker's parameters
rank 1   COMPUTE   walker 1   GPU   holds walker 1's residual and noise
rank 2   COMPUTE   walker 2   GPU   holds walker 2's residual and noise
rank 3   COMPUTE   walker 3   GPU   holds walker 3's residual and noise
rank 4   SAVER                      writes the output file
rank 5   MONITOR                    builds the monitor page (split off before the run starts)
```

Residuals are large, so they never leave their rank. Parameters are small, so the first rank, the *head*,
sends them out and collects them again:

```text
            head                                the other ranks that compute
            ----                                ----------------------------
 your operator is next: state of all walkers
      |------------- walkers 1, 2, 3 -------->  propose(model, state)
 propose(model, state)   walker 0               each on its own walkers and GPU
      |<------------ new parameters ----------
      |  put together
 new state of all walkers
```

## Where am I?

`placement` says it. It is there in every call as `model.placement`, and in `setup(ctx)` as `ctx.placement`, on every
rank and on a laptop too. So you write one version of your code.

```text
                       one process,     four ranks with a GPU each
                       one GPU          rank 0    rank 1    rank 2    rank 3

placement.rank         0                0         1         2         3
placement.n_compute    1                4         4         4         4      how many ranks compute
placement.w0, .w1      0, 4             0, 1      1, 2      2, 3      3, 4   its walkers, without w1
placement.devices      (0,)             (0,)      (0,)      (0,)      (0,)   its GPUs

w in your arrays       0, 1, 2, 3       0         0         0         0
```

- **Rows.** Your arrays have a row for each walker that is here, from 0. Row `w` is walker `placement.w0 + w` of the
  fit. Use `w` for everything that you were handed, and `w0 + w` only to print it, or to choose from a table for
  all walkers. Never assume the number of walkers: read it from the state.
- **GPUs.** The numbers are those that CuPy uses in this process. Here every rank sees its own GPU only, and calls it 0.
- `placement.role` and `placement.node` are the part that the rank plays and the name of its computer.
- **Ranks that share a walker** have the same `w0` and `w1`. This is a special layout for more GPUs than walkers, see
  the [launch guide](../devguides/global-fit-launch.md).

## Share out work from the first rank

Updating the walkers is shared out already. This is for other work, such as a table of many templates
for the proposals of your operator. One rank decides who does what, and collects the results:

```text
 rank 0, an operator with on="head"                       ranks 1, 2, 3

 model.run_on_ranks(self.part, [a, b, c, d])
      |------------------ b, c, d -------------------->   self.part(b, model), ...
 self.part(a, model)
      |<----------------- what they return ------------
 a list with the results of rank 0, 1, 2, 3
```

Here the table is the signal-to-noise ratio of a sine wave at twelve frequencies:

```python
import numpy as np
from eryn.priors import UniformDistribution
from lisatools.domains import TDSettings, TDSignal
from lisatools.globalfit.stock import erebor

NF, NT, DT = 64, 32, 5.0                              # 64 x 32 samples, 5 s apart
T = np.arange(NF * NT) * DT
GRID = TDSettings(N=T.size, dt=DT, t0=0.0, force_backend="cpu")


def line_template(log10_amp, f_mhz):
    phase = 2 * np.pi * f_mhz * 1e-3 * T
    xyz = [10**log10_amp * np.sin(phase + k * 2 * np.pi / 3) for k in range(3)]
    return TDSignal(np.stack(xyz), GRID)


class Scan:
    f_mhz = np.linspace(2.5, 3.5, 12)

    def make(self, model, state):                     # on the first rank
        n = model.placement.n_compute
        parts = model.run_on_ranks(self.part, np.array_split(self.f_mhz, n))
        model.run_on_ranks(self.keep, [np.concatenate(parts)] * n)

    def part(self, f_mhz, model):                     # on every rank: a part of the table
        here = model.placement
        self.did = f"rank {here.rank}: walkers {[*range(here.w0, here.w1)]}, {len(f_mhz)} templates"
        walker = model.analysis_container_arr[0]      # the first one here
        return [walker.calculate_signal_snr({"line": [-21.5, f]})[0] for f in f_mhz]

    def keep(self, snr, model):                       # on every rank: the whole table
        self.snr = snr


def make_fit(folder):
    fit = erebor.blank(nwalkers=4, ntemps=1, nf=NF, nt=NT, min_freq=2e-3, max_freq=2e-2,
                       num_iterations=2, file_store_dir=folder, make_diagnostic_plots=False)
    fit.add_branch("line", ndim=2, signal_gen=line_template, injection=[[-21.5, 3.0]],
                   priors={0: UniformDistribution(-23.0, -20.0), 1: UniformDistribution(2.5, 3.5)})
    scan = Scan()
    fit.add_operator(scan.make, on="head")
    return fit, scan


fit, scan = make_fit("one_process")
for model, state in fit.sample():
    pass
print(scan.did)                                       # rank 0: walkers [0, 1, 2, 3], 12 templates
print(scan.snr.round())
```

`keep` is there because every rank has a `Scan` of its own. What a method stores in `self` stays on its rank. With
the second call, every rank has the whole table, and an operator that runs on every rank, such as another method of
`Scan`, can use it in its steps.

- **`fn(payload, model)`** is a method of your operator, as here, or a function at the top level of a file. Each rank
  has built the same fit and uses its own; only the name is sent.
- **One payload for each rank,** and one result from each, in the order of the ranks. They are pickled, so send NumPy
  arrays, and not arrays on a GPU.
- **It only computes.** If it changes a residual, the run stops, because nobody would know.
- **An error on any rank** is raised on the first one as a `RemoteWorkerError`, with the number of the rank and the
  traceback from there. The other ranks wait for the next step. They do not hang.
- **Only with `on="head"`.** An operator without it runs on all ranks at the same time, so there is nobody to
  share with. In one process the call works all the same, and with several ranks it is an error. So try it
  [on several ranks](#try-it-without-mpi) before you submit a job.

## Try it without MPI

`FakeWorld` runs each rank as a thread in one Python process, which is enough to check
that an operator works in every shape. This is the fit from above on four ranks. A fifth one saves:

```python
from lisatools.globalfit.communication.fakecomm import FakeWorld
from lisatools.globalfit.communication.ranks import prepare_rank
from lisatools.globalfit.run import GlobalFit


def one_rank(rank, comm):
    fit, scan = make_fit("four_ranks")                # inside the function: every rank builds its own
    prepare_rank(fit, comm)                           # before build()
    fit.build()
    GlobalFit(fit, comm).run_global_fit()
    return scan


scans = FakeWorld(5).run(one_rank)
for rank in range(4):
    print(scans[rank].did)                            # rank 1: walkers [1], 3 templates
```

With MPI, `fit.run()` does what `one_rank` does here, and the script is the same on every rank.

**Expect different numbers in different shapes.** Each rank draws from its own random stream. The same seed on one rank
and on four ranks gives different chains that sample the same distribution. Compare runs of different shapes
statistically, not number by number.

## An operator that decides what travels

You need this if your operator has temperatures of its own that adapt, or has to send something with every step.
A class with `WalkerFanoutMixin` writes `propose_local` in place of `propose`, for the walkers of one rank. The mixin has
`propose`: it cuts the state into pieces, sends them, and puts the results together.

```python
import numpy as np
from eryn.moves import Move as ErynMove
from lisatools.globalfit import Operator
from lisatools.globalfit.moves import GlobalFitOperator
from lisatools.globalfit.moves.walkerfanout import WalkerFanoutMixin
from lisatools.globalfit.state import GFState
from lisatools.utils.utility import asnumpy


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
        accepted = np.zeros(new.log_like.shape)   # numbers, not booleans
        for w in range(new.log_like.shape[1]):    # this rank's walkers
            ...                                   # row w of aca goes with column w of new
        new.log_like[:] = asnumpy(aca.likelihood(complex=False))[None, :]
        return new, accepted


class MyOperator(Operator):
    def setup(self, ctx):                         # runs once, on every rank
        runtime = MyRuntimeOperator(ctx, self.branch)
        runtime.fanout_branches = [self.branch]   # the branches it reads or writes
        runtime.install_walker_fanout(ctx.curr)
        return runtime


fit, scan = make_fit("full_operator")
fit.add_operator(MyOperator("my_operator", branch="line"))
for model, state in fit.sample():
    pass
```

If your operator changes a branch that has its own temperature ladder, it must also keep
the cold row of the ladder and the main state equal (`_sync_cold_row`). To share out work with
`model.run_on_ranks`, do it in the method `fanout_prepare_state(model, state)`, which runs on the first rank before
the state is sent.

## Rules

1. Do heavy construction in `setup`, which runs once. `propose` runs every iteration.
2. Choose the backend when you build an object, never in a call.
3. Do not keep `numpy` or `cupy` as an attribute. The operator would no longer pickle.
4. Never use `MPI.COMM_WORLD` inside an operator. The saver and the monitor are in it, and
   they will not answer.
5. Leave each residual consistent with the parameters you return.
6. Do not override `propose` in a class that uses `WalkerFanoutMixin`. With several
   ranks this raises an error.
7. Return `accepted` as numbers, not booleans.

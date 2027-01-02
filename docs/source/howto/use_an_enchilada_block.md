# Use a block written for enchilada

[enchilada](https://github.com/nsgs-analysis-center/enchilada) (Aaron Johnson) is a package for global
fits that are made of *blocks*. A block models one signal, or one part of the noise, with a sampler
of its own. A block that was written for it can take part in a global fit of lisatools, next to the
sources that lisatools samples itself. You do not have to change the block.

A block knows one state. A fit of lisatools has several *walkers*, and each walker is a complete state
of the fit, with its own residual and its own noise. So each walker gets a state of the block of its
own.

To run blocks alone and with one walker, see [Fit with blocks and one walker](one_walker.md). Like the
global fit itself, this is experimental, and the names may still change.

```sh
pip install "enchilada>=0.4,<0.5"
```

> **Code on this page.** The blocks below are run in this order by a test
> (`tests/test_page_enchilada_block.py`).

## The block

Say that you have this one. It models a sine wave of known frequency, the same in all channels, and
draws its two amplitudes directly from their posterior.

```python
import enchilada
import numpy as np


class SineBlock:
    role = "signal"

    def __init__(self, name, frequency_hz, width=1e-21):
        self.name, self.frequency_hz, self.width = name, frequency_hz, width

    def waves(self, data):
        """A sine and a cosine on the grid of ``data``: (2, layers, times, channels)."""
        t = data.t0 + np.arange(data.N) * data.dt
        out = []
        for wave in (np.sin, np.cos):
            series = enchilada.L1Data(
                {name: wave(2 * np.pi * self.frequency_hz * t) for name in data.channel_names},
                sample_rate_hz=data.fs, start_time_gps=data.t0, tdi_generation=data.tdi_generation,
                physical_observable=data.physical_observable)
            moved = enchilada.transform(
                series, "wdm", num_frequency_divisions=data.wdm_grid.num_frequency_divisions)
            out.append(np.stack([moved.channel_data[name] for name in data.channel_names], -1))
        return np.array(out)

    def state_from_parameters(self, parameters, reference_data):
        a, b = parameters["a"], parameters["b"]
        template = np.tensordot([a, b], self.waves(reference_data), 1)
        return reference_data.block_state(
            {name: template[..., i] for i, name in enumerate(reference_data.channel_names)},
            parameters={"a": a, "b": b})

    def initial_sample(self, conditional_residual, covariance, *, rng):
        a, b = self.width * rng.normal(size=2)
        return self.state_from_parameters({"a": a, "b": b}, conditional_residual)

    def sample(self, conditional_residual, covariance, current_block_state, *, rng):
        data, nchannels = conditional_residual, len(conditional_residual.channel_names)
        waves = self.waves(data).reshape(2, -1, nchannels)                      # (2, pixels, channels)
        residual = np.stack([data.channel_data[name].ravel() for name in data.channel_names], -1)
        inverse = np.linalg.inv(covariance.blocks.reshape(nchannels, nchannels, -1).T)
        weighted = np.einsum("xij,pxj->pxi", inverse, waves)
        precision = np.einsum("pxi,qxi->pq", weighted, waves) + np.eye(2) / self.width**2
        mean = np.linalg.solve(precision, np.einsum("pxi,xi->p", weighted, residual))
        root = np.linalg.cholesky(np.linalg.inv(precision))
        a, b = mean + root @ rng.normal(size=2)
        return self.state_from_parameters({"a": a, "b": b}, data)
```

## Add it to a fit

The fit has the instrument noise of `erebor.blank` and two sources. lisatools samples the first one, and
the block samples the second. That noise has no value near zero frequency, so the fit starts at 1 mHz.

```python
from eryn.priors import UniformDistribution
from lisatools.domains import TDSettings, TDSignal
from lisatools.globalfit.stock import erebor

T = np.arange(256 * 256) * 5.0                    # the data grid of erebor.blank
GRID = TDSettings(N=T.size, dt=5.0, t0=0.0, force_backend="cpu")


def line(amplitude, f_mhz=3.0):
    return TDSignal(1e-23 * amplitude * np.sin(2e-3 * np.pi * f_mhz * T) * np.ones((3, 1)), GRID)


def make_fit(folder):
    fit = erebor.blank(nwalkers=4, ntemps=1, min_freq=1e-3, include_noise=True, random_seed=1,
                       file_store_dir=folder, make_diagnostic_plots=False)
    fit.add_branch("line", ndim=1, priors={0: UniformDistribution(0.0, 10.0)},
                   signal_gen=lambda amplitude: line(amplitude), injection=[[2.0]])
    fit.add_block("sine", SineBlock, dict(name="sine", frequency_hz=5e-3), data_domain="wdm")
    fit.build()
    data = fit.general_info.input_data_residual_array
    for signal in (line(2.0), line(3.0, f_mhz=5.0)):        # what is in the data
        data.add_signal(signal.transform(data.settings))
    return fit


fit = make_fit("with_a_block")
chain = []
for model, state in fit.sample(iterations=40):
    chain.append(1e23 * state.branches["sine"].coords[0, :, 0])      # [walker, parameter]
chain = np.array(chain[10:])
for w in range(4):
    print(f"walker {w}: a = {chain[:, w, 0].mean():.3f} +- {chain[:, w, 0].std():.3f}, "
          f"b = {chain[:, w, 1].mean():.3f} +- {chain[:, w, 1].std():.3f}")
```

```text
walker 0: a = 3.005 +- 0.028, b = -0.033 +- 0.036
walker 1: a = 2.995 +- 0.033, b = -0.040 +- 0.033
walker 2: a = 2.995 +- 0.028, b = -0.041 +- 0.028
walker 3: a = 2.995 +- 0.030, b = -0.035 +- 0.032
```

`fit.add_block(name, block, settings, ...)` takes

- `name`: the name of the branch that gets the parameters, in the state and in the store;
- `block` and `settings`: the class of the block and the arguments for it;
- `data_domain`: the grid that the block works on, as in `Wheel.add`: `"time"` (the default),
  `"frequency"` or `"wdm"`.

The parameters are in the store, like those of every other source:

```python
import lisatools

run = lisatools.open_store(fit.general_info.main_file_path)
print(run["sine"].samples(discard=10)[["a", "b"]].describe())
```

## What happens in one iteration

For every walker, the fit

1. makes the template of the parameters that the walker has now, with `state_from_parameters` of the
   block, and puts it back into the residual. So the block gets the data minus all *other* sources;
2. hands over copies of this residual, of the noise of this walker, and of the state with the present
   parameters, and a random generator that belongs to this block and this walker;
3. checks what comes back: the shape, the grid, the names of the parameters, that all numbers are
   finite, and that `state_from_parameters` gives the same template or noise for the new parameters (to
   a relative 1e-9, like `check_block` of enchilada);
4. takes over the parameters and the generator, makes the template of the new parameters as in step 1, and
   subtracts it. For a noise block it renews the noise of the walker.

As in enchilada, a block sees its own residual and nothing else. What is different is the record. enchilada
keeps the templates, and a fit of lisatools the parameters. Another move of the fit may therefore change
the parameters of a block between two of its steps, together with the residual:
[`branch_view(model, state, "sine").commit(w, x)`](three_ways_in.md) does both. The block goes on from there.

If the block stops with an error, or a check fails, nothing is taken over. The fit stops with an error
that names the block and the walker. To go on from the last stored iteration, call `fit.prepare()` again.

With `random_seed=` in the settings of the fit, a run can be repeated. With one walker and the same
random numbers, the parameters are those of the `Wheel` of enchilada 0.4, to rounding.

## The object that you have

The class and its settings are the best thing to give: each walker gets an object of its own. If you have
something else:

| You have | What to write | What the fit does |
|---|---|---|
| a class, or a function that makes a block | `add_block(name, TheClass, dict(...))` | one object for each walker |
| one object | `add_block(name, block)` | one copy for each walker, made before its first step |
| one object whose `sample` and `initial_sample` depend on their arguments alone | set `block.stateless = True`, then `add_block(name, block)` | the object serves all walkers in turn |
| one object that cannot be copied | `nwalkers=1`, and `parameters=` with an example of its parameters | the fit has one walker |
| the same, in a fit with several walkers | `add_block(name, block, anchor=0, parameters=...)` | walker 0 is sampled, and the others use its state |

- Only the author of a block knows whether it is `stateless`. The fit makes a test at the start: two equal
  calls, with a call for another walker in between. If they differ, it stops. The test can find a memory,
  but it cannot prove that there is none.
- `anchor=` is there for blocks that cannot be used in another way. Only the walker that is sampled is a
  chain of the joint posterior then. The uncertainty of the block is missing in the residuals of the
  others, and comparing the walkers does not show whether the block has converged. The log has a
  warning, and the store has the number of the walker that each state is from:
  `run["sine"].backend.get_value("state_from_walker")`.

## Noise blocks

A noise block is added in the same way. The noise of the fit is then the sum of its noise blocks, and the
instrument noise of the fit is not used any more. Add them before the signal blocks: for its first
state, a signal block gets the noise of those that came before it. Noise blocks do not go together with
the noise branches of lisatools (`psd`, `galfor`, `sgwb`), and they have not been tested next to the
ready-made sources (`gb`, `mbh`, `emri`, ...).

A noise block needs the whole grid, and so does a block with `data_domain="time"`:
`min_freq=0, max_freq=None`.

```python
class WhiteNoise:
    name, role = "noise", "noise"

    def state_from_parameters(self, parameters, reference_data):
        level = np.full(reference_data.N, parameters["variance"])
        return enchilada.BlockState(
            covariance=enchilada.Covariance.like(
                reference_data, {name: level for name in reference_data.channel_names}),
            parameters={"variance": parameters["variance"]})

    def initial_sample(self, conditional_residual, covariance, *, rng):
        return self.state_from_parameters({"variance": 1e-44 * rng.uniform(0.1, 10)}, conditional_residual)

    def sample(self, conditional_residual, covariance, current_block_state, *, rng):
        values = np.concatenate(list(conditional_residual.channel_data.values()))
        variance = 0.5 * np.sum(values**2) / rng.gamma(0.5 * values.size)
        return self.state_from_parameters({"variance": variance}, conditional_residual)


fit = erebor.blank(nwalkers=4, ntemps=1, min_freq=0.0, max_freq=None, random_seed=1,
                   file_store_dir="with_noise", make_diagnostic_plots=False)
fit.add_block("noise", WhiteNoise)
fit.add_block("sine", SineBlock, dict(name="sine", frequency_hz=5e-3), data_domain="wdm")
fit.build()
data = fit.general_info.input_data_residual_array
noise = TDSignal(1e-22 * np.random.default_rng(1).normal(size=(3, T.size)), GRID)
for signal in (noise, line(3.0, f_mhz=5.0)):
    data.add_signal(signal.transform(data.settings))
for model, state in fit.sample(iterations=5):
    print("variance", state.branches["noise"].coords[0, :, 0, 0], "a", state.branches["sine"].coords[0, :, 0, 0])
```

## When the fit uses a band

A fit usually keeps a part of the wavelet grid, from `min_freq` to `max_freq`. enchilada has whole grids. So
the block gets the whole grid. Outside of the band the residual is zero, and the noise is a factor 10¹²
above the largest one inside, so that nothing there counts. This works for signal blocks

- with `data_domain="wdm"`, without a further approximation;
- with `data_domain="frequency"`, if the fit does not leave out the edges in time
  (`edge_crop_wavelets=0`). enchilada averages the noise over time for this domain, and a
  quarter of a layer is lost at either edge of the band.

Other blocks are refused with a band.

## What it costs

**Memory.** To save time, the fit keeps the last template of every walker, in the memory of the data. It is
used again only if the parameters are still the same, to the last bit. For a block of enchilada the
fit also keeps the state on the grid of the block, in host memory. A template has one number for each
channel and wavelet pixel, 8 bytes each. A noise matrix has nine, for three channels. So for one signal
block, with three channels and `N` samples, count `48 N` bytes for each walker, and for one noise
block `144 N`.

| Data | Signal block, for each walker | Signal block, 32 walkers |
|---|---|---|
| 3 months, 5 s apart | 0.08 GB | 2.4 GB |
| 1 year, 5 s apart | 0.3 GB | 9.7 GB |
| 2 years, 5 s apart | 0.6 GB | 19 GB |

With `add_block(..., keep_templates=False)` nothing of this is kept. Each step then calls
`state_from_parameters` twice and not once. The numbers stay the same.

What the block itself keeps comes on top, once for each object, and there is one spare object. The log of
the run (`globalfit_run.log`) says at the start how much the fit keeps for each block. A population of many sources is therefore better off as one block than as one block for each
source, or as a branch of lisatools, which makes its templates again from the parameters.

**Time.** The block is called once for each walker. Every call moves the residual and the noise to the grid
of the block, in host memory, also when the fit runs on a GPU. `walkers_per_visit=1` samples one walker
in each iteration, and the walkers take turns.

**Exactness.** The chain of each walker is as exact as the step of the block. It is right if `sample` leaves
the distribution unchanged that it gets: the posterior of the parameters of the block, for this residual
and this noise. Two things to know:

- Some blocks keep a group of walkers or temperatures of their own between two calls, and return one of
  them. The others then belong to the residual of the last call, and the step is an approximation. It is
  a good one if the block makes many steps in each call, or if its source has little in common with
  the others. This is not special to one package. It is true inside each walker of the fit, and it
  would be the same with one walker.
- If a block moves the noise from one grid to another, it gets the variances on the new grid, without
  the correlations between neighbours. For white noise this is exact.

## Restart, ranks and limits

- The same script with the same `file_store_dir` goes on from the last stored iteration. The templates and
  the noise are made again from the parameters, with `state_from_parameters`. The fit checks at the start
  that this gives the same template. The random generators are in the store too. What a block
  remembers in its own attributes is lost; `initial_sample` is called before the first step, so that it
  can set itself up again. What such a sampler has to promise is the same as for your own move:
  [What your sampler promises](three_ways_in.md#what-your-sampler-promises).
- Under several MPI ranks (`fit.run()`), each rank samples its own walkers. `anchor=` works in one process
  only, and ranks that share a walker are not supported.
- Blocks have no temperatures that the fit knows of.
- All of this has been tested on CPUs, and not yet on a GPU.
- The `L1Data` objects have no orbit, and their `physical_observable` is `"fractional_frequency"`.
- Noise that is correlated between pixels (`BlockTridiagonalCovariance`), and a wavelet grid of its own for
  a block, are not supported.

A block may also use the signals and matrices of lisatools, which then stay on the GPU:
[What a block gets and gives](one_walker.md#what-a-block-gets-and-gives).

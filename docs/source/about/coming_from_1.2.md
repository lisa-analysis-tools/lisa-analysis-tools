# Coming from 1.2

This page is for someone who has code for `lisatools` 1.2. It lists what has another name now, or
works in another way. Code blocks marked "1.2" are the old form; all others run on 2.0.

## Uninstall the old packages first

If you had a plug-in for the GPU, remove everything of the family before you install 2.0:

```sh
pip uninstall lisaanalysistools lisaanalysistools-cuda11x lisaanalysistools-cuda12x \
    gbgpu gbgpu-cuda11x gbgpu-cuda12x bbhx bbhx-cuda11x bbhx-cuda12x eryn gpubackendtools
```

The old plug-ins contain a copy of the Python files. When pip replaces one, it deletes the new files
too, and `pip check` does not notice. `import lisatools` fails then, or parts are missing. If that has
happened: `pip install --force-reinstall --no-deps` of `lisaanalysistools`, `gbgpu` and `bbhx`, with
the versions that you want.

## In short

| 1.2 | 2.0 |
|---|---|
| Python 3.10 | Python 3.12 |
| `pip install lisaanalysistools` | the same for the library, plus extras such as `lisaanalysistools[gb,plot]` |
| `DataResidualArray(x, f_arr=f)`, `df=`, `dt=` | `FDSignal(x, settings)`, `TDSignal(x, settings)` |
| `AE1SensitivityMatrix(f)` and the other matrices | `AE1SensitivityMatrix(settings)` |
| `inner_product(a, b, f_arr=f, psd=...)` | `inner_product(a, b, psd=...)` with two signals |
| `from fastlisaresponse import ResponseWrapper` | `from lisatools.response import ResponseWrapper` |
| `orbits.configure(linear_interp_setup=True)` | nothing: orbits are ready when they are made |
| `lisaanalysistools-cuda11x` | `lisaanalysistools-cuda12x` or `-cuda13x` |

These have not changed: `get_sensitivity(f, ...)` with an array of frequencies, the names of the noise
curves and noise models, `AnalysisContainer(data, noise)` with `snr()` and `likelihood()`, and the
orbit classes.

## Signals and noise share a grid

In 1.2, a signal was an array and you gave its frequencies, or its time step, next to it:

```py
# 1.2
data = DataResidualArray(x, f_arr=f)
noise = AE1SensitivityMatrix(f)
AnalysisContainer(data, noise).snr()
```

In 2.0, a *settings* object describes the grid once. The signal and the noise are made with it:

```python
import numpy as np
from lisatools.analysiscontainer import AnalysisContainer
from lisatools.domains import FDSettings, FDSignal
from lisatools.sensitivity import AE1SensitivityMatrix

# The frequencies are 0, df, 2 df, ... with N of them. The active ones start at min_freq.
settings = FDSettings(N=2000, df=1e-5, min_freq=1e-4, force_backend="cpu")

rng = np.random.default_rng(1)
x = 1e-21 * (rng.normal(size=(2, settings.N_active)) + 1j * rng.normal(size=(2, settings.N_active)))

data = FDSignal(x, settings)
noise = AE1SensitivityMatrix(settings)
print(AnalysisContainer(data, noise).snr())
```

The frequencies of the signal are `settings.f_arr`. They must be equally spaced; 1.2 also took uneven
ones.

A signal in time is a `TDSignal`. 1.2 transformed it to frequencies by itself. Now you ask for it:

```python
from lisatools.domains import TDSettings, TDSignal

x = 1e-21 * rng.normal(size=(2, 4000))
data = TDSignal(x, TDSettings(N=4000, dt=10.0, force_backend="cpu")).fft()
noise = AE1SensitivityMatrix(data.settings)
print(AnalysisContainer(data, noise).snr())
```

`DataResidualArray` still exists. It prints a warning, and it takes a signal, not an array with
`f_arr=`.

## Inner products and SNRs

```python
from lisatools.diagnostic import inner_product, snr

print(inner_product(data, data, psd=noise))
print(inner_product(data, data, psd="A1TDISens"))        # one noise curve for all channels
print(snr(data, psd=noise))
```

2.0 adds up the frequencies with equal weights, where 1.2 used the trapezoidal rule. The first and the
last frequency count fully now, not half.

At zero frequency the noise is infinite. `get_sensitivity` returned 1e10 there; now it returns `nan`,
or the largest number there is for a plain array of frequencies.

## The response

The package `fastlisaresponse` is now `lisatools.response`. Do not install it next to lisatools 2.0.
One argument has another meaning:

| | `fastlisaresponse` | `lisatools.response` |
|---|---|---|
| time cut off at both ends | `t0=10000.0` | `t_buffer=10000.0` |
| time at which the waveform starts | | `t0=0.0` |

If your code sets `t0`, rename it to `t_buffer`.

## Orbits

- `orbits.configure(...)` works, with a warning. Give its arguments when you make the orbits:
  `EqualArmlengthOrbits(dt=600.0, linear_interp_setup=False)`.
- The default grid is finer than before and takes 1 GB of memory. The line above takes much less.
- Positions are in ecliptic coordinates, as in 1.2. If your sky angles are right ascension and
  declination, make the orbits with `frame="icrs"`. This is new.

## Results that can differ

- The characteristic strain of a signal is 2 f |h|. It was √f |h| in `char_strain` and f |h| in
  `loglog(char_strain=True)`. Noise curves are unchanged.
- `info_matrix` with one step for each parameter and a selection in `deriv_inds` used the wrong steps
  in 1.2.
- `GBAETWaveform` returned the channel X as its third channel in 1.2, not T.
- `EMRITDIWaveform` returns X, Y, Z with second-generation TDI unless you ask for something else.

## Gone

- `GBBandLogLConvergeStopping` in `lisatools.sampling.stopping`, and `DetermineGBGroups` and
  `GetLastGBState` in `lisatools.sampling.utility`. The global fit does their work now:
  `lisatools.globalfit`.
- `frequency_arr` and `update_frequency_arr` of the noise matrices. The grid is
  `matrix.basis_settings`. For another grid, make a new matrix.

Something else does not work any more? Please open an
[issue](https://github.com/lisa-analysis-tools/lisa-analysis-tools/issues). It belongs on this page.

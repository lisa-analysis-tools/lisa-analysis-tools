# Stability

What you can rely on, from version 2.0. Every public name is listed in
[`tests/data/public_names.txt`](https://github.com/lisa-analysis-tools/lisa-analysis-tools/blob/dev/tests/data/public_names.txt),
and a test compares that list with the package.

| Level | What it means for your code |
|---|---|
| **Stable** | Keeps working in all 2.x releases. A name that has to go is deprecated first. |
| **Experimental** | May change in any release. The release notes say how. |
| **Deprecated** | Still works, and gives a `DeprecationWarning` that names the replacement and the release that removes it. That is at least two minor releases later. |
| **Internal** | Everything else, including every name that starts with an underscore. May change at any time. |

Release numbers follow [semantic versioning](https://semver.org): 2.1 adds to 2.0, and only 3.0
may break the stable part.

## Stable: the library

| Module | What is in it |
|---|---|
| `lisatools` | the main classes, and the choice of the backend (`get_backend`, `has_backend`) |
| `lisatools.detector` | orbits, instrument noise levels |
| `lisatools.domains` | time, frequency, short-time Fourier and wavelet grids, and the signals on them |
| `lisatools.sensitivity` | noise curves and noise matrices |
| `lisatools.analysiscontainer` | data and noise together: inner products, SNR, likelihood |
| `lisatools.response`, with `lisatools.response.directresponse`, `lisatools.response.tdiconfig` and `lisatools.response.tdionfly` | the response of LISA, up to the TDI channels |
| `lisatools.sources.gb`, `lisatools.sources.bbh`, `lisatools.sources.emri`, `lisatools.sources.sobbh`, and their base classes in `lisatools.sources.waveformbase` | waveforms |
| `lisatools.utils.constants` | physical constants |

In these modules, the public names are the ones in `__all__`.

## Experimental: the global fit

| Module | What is in it |
|---|---|
| `lisatools.globalfit` | `Recipe`, `Stage`, `Operator`, `FunctionOperator`, `SubBand`, `SubBands`, `branch_view` |
| `lisatools.globalfit.stock.erebor` | the ready-made fits: `blank`, `gb_no_fg`, `all_sources`, ..., and the methods `add_branch`, `add_operator`, `remove_branch`, `list_operators`, `build`, `check`, `run` and `sample` of a fit |
| `lisatools.globalfit.store` | `open_store`, also `lisatools.open_store`, to read the output of a run, and its classes `Store` and `Branch` |
| `lisatools.globalfit.compare` | `convergence` and `compare_walkers`: do the walkers agree? |
| `lisatools.globalfit.hdfbackend` | `GFHDFBackend`, which writes the output of a run |
| `lisatools.globalfit.api` | the contract for a source or a sampler of your own. `CONTRACT_VERSION` is its version, which is not that of the package |
| `lisatools.testing` | `check_signal_gen`, `check_branch` and `check_operator`, which check a plug-in against the contract |

Before version 2.0.0b1 an operator was called a move. The old names are the same things and still work:
`Move`, `FunctionMove`, `MoveBuildContext`, `add_move`, `list_moves` and the argument `moves=`, among others. Write
the new ones.

The first import of `lisatools.globalfit` gives one `ExperimentalWarning`. To silence it, put
this in front of the import:

```python
import warnings
warnings.filterwarnings("ignore", message="lisatools.globalfit is experimental")
```

## Deprecated

| Name | Use instead | Gone in |
|---|---|---|
| `DataResidualArray` | `FDSignal`, `WDMSignal`, `TDSignal` or `STFTSignal` of `lisatools.domains` | 2.3 |
| the modules on the page [Legacy and unused modules](../user/legacy.rst) | named there | 2.3 |

Python hides a `DeprecationWarning` that comes from inside a package. To see them all:
`python -W default::DeprecationWarning my_script.py`.

## Python and NumPy

lisatools needs Python 3.12 or later. The automatic tests run with Python 3.12 and
the newest NumPy that pip can install: 2.5 and 2.6 in December 2026. Older versions of NumPy are
not tested.

We drop old versions as [SPEC 0](https://scientific-python.org/specs/spec-0000/) of the
scientific Python projects suggests, and not earlier: a version of Python three years after it
came out, a version of NumPy after two. This happens in a minor release, never in a patch.

The page [Validation](validation.md) says what has been tested against what.

## Not covered

- **Numbers.** Results may change when an error is corrected or a method becomes more accurate.
  The release notes say so.
- **Environment variables, launch scripts and log files** of the global fit are internal.
- **Files of a global-fit run** can be read and continued by the version that wrote them. A later
  version may refuse to continue an older run, and then says why.
- **The C++ and CUDA headers** are for the sister packages, which are built against one version.

# Known issues

What is wrong or limited in the current `dev` branch, and what to do about it. Entries
marked **fix planned** are meant to be closed before the first beta. Work that is
still to be checked is on the [TODO page](todos.md) instead.

## Installing

- **`pip install lisatools` installs something else.** That name on PyPI is an unrelated
  package. Install `lisaanalysistools`, and import `lisatools`. To check what you have:
  `python -c "import lisatools; print(lisatools.__file__)"`.
- **The `[sampling]` extras of gbgpu, bbhx and fastemriwaveforms pull that package in.**
  Released versions list it by mistake, and it overwrites part of this one. Install
  `eryn` directly instead. *Fix planned.*
- **Released wheels need a CPU with AVX-512** (issue #50). On other machines the import
  stops with an illegal-instruction error. Build from source. *Fix planned.*
- **There are no Windows wheels.** Use WSL2.

## Library

- **The packaged orbit files are labelled with the wrong frame.** `EqualArmlengthOrbits`
  and `ESAOrbits` hold ecliptic positions but default to `frame="icrs"`. Pass
  `frame="ecliptic"`. *Fix planned.*
- **`lisatools.get_backend("jax")` raises a `TypeError`.** The JAX functions that other
  modules call directly are not affected. *Fix planned.*
- **`lisatools.has_backend("cuda")` raises instead of answering.** Ask for a specific
  version, such as `"cuda12x"`. *Fix planned.*

## Global fit (experimental)

- **A function move reaches only some walkers under MPI.** It runs on the head rank and
  sees the head's walkers. See [Ranks and GPUs in a proposal](../howto/ranks_and_gpus.md).
- **`fit.run(**kwargs)` raises a `TypeError` for any keyword.** Set options on the fit
  before calling it. *Fix planned.*
- **`save_residuals` writes an empty file** for the residuals the engine holds today. Use
  `lisatools.globalfit.residual_snapshot`. *Fix planned.*
- **Resuming a frequency-domain run that contains galactic binaries raises a
  `NameError`.** Wavelet-domain runs, the default, are not affected.
- **Some error paths open the Python debugger.** Leftover `breakpoint()` calls can stop a
  rank at a debugger prompt, for example when a starting point lies outside the
  galactic-binary priors. Set `PYTHONBREAKPOINT=0` for batch jobs. *Fix planned.*
- **Three galactic-binary ladder settings have no effect in the stock fits.**
  `GB_LADDER_HOT_RATIO`, `GB_LADDER_HOT_FROM` and `GB_LADDER_PIN_LAST` are read only when
  no ladder was given, and the stock fits always give one.
- **EMRIs need a development branch of FastEMRIWaveforms.** Fits with EMRIs do not run on
  the released package.
- **Galactic binaries: neighbouring temperatures exchange only every other pair.** In the
  moves with many repeats per block, which includes all of parameter estimation in the long
  runs, the temperatures from the third up never exchange with the two coldest. This does not
  bias the result, but it slows the search and the mixing. Setting
  `GB_SIGHET_REFRESH_EVERY` one below the number of repeats avoids it. *Fix proposed in pull
  request 106.*
- **Environment variables are read when a stock fit is first used.** `erebor.gb_no_fg(...)`
  copies a fit that was made at the first use of that name, so a variable set later has no
  effect. Set it before, or use `erebor.get_stock("gb_no_fg", ...)`, which reads it now.

## Memory

Memory grows with the number of walkers and with the length of the data. At nine months,
GPUs on the head node have been recorded at 35 to 51 GB with four walkers.

The default grid of `EqualArmlengthOrbits` has a step of 50 s over five years, and a source class
that uses it can take 2 GB. `orbits = EqualArmlengthOrbits(); orbits.configure(dt=600.0)` takes a
quarter of that and changes a galactic-binary waveform by 1e-8.

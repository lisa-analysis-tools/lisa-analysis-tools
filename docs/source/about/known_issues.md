# Known issues

What is wrong or limited in this version, and what to do about it. Work that is still to be
checked is on the [TODO page](todos.md) instead.

## Installing

- **`pip install lisatools` installs something else.** That name on PyPI is an unrelated
  package. Install `lisaanalysistools`, and import `lisatools`. To check what you have:
  `python -c "import lisatools; print(lisatools.__file__)"`.
- **The extra `[sampling]` of older releases pulls that package in:** gbgpu up to 1.2, bbhx up to
  1.2.3 and fastemriwaveforms. It overwrites part of this one. Install `eryn` directly instead.
- **The wheels of version 1.2 need a CPU with AVX-512** (issue #50). On other machines the import
  stops with an illegal-instruction error. Those of 2.0 run on any 64-bit PC since about 2011.
- **There are no Windows wheels.** Use WSL2.

## Global fit (experimental)

- **A function operator reaches only some walkers under MPI.** It runs on the head rank and
  sees the head's walkers. See [Ranks and GPUs in an operator](../howto/ranks_and_gpus.md).
- **With galactic binaries, a run that was stopped and goes on is not the same chain** as one that was never
  stopped. Their operators draw random numbers that the store does not have, and some of their counters start
  again. The same holds on a GPU, where some random numbers come from CuPy. Both chains sample the same
  posterior, but they cannot be compared number by number. Without galactic binaries and on a CPU they are the
  same, up to what comes from making the residuals again: the last digits, and a few millionths with black holes,
  whose templates are made in a faster way during the run.
- **Only the estimation stages give samples of the posterior.** The search stages climb, and some of
  their operators do not keep detailed balance. Do not use their rows for results.
- **Galactic binaries need one MPI rank per GPU** with the default likelihood. Its copy for a second GPU
  in the same process is not complete. A fit that would need one stops at the start and says so.
- **EMRIs need a development branch of FastEMRIWaveforms.** Fits with EMRIs do not run on
  the released package.
- **Massive black hole binaries compile at the start.** JAX compiles the waveform for every new number
  of sources in a batch, in every process and after every restart. It takes some tens of seconds
  each time.
- **Environment variables are read when a stock fit is first used.** `erebor.gb_no_fg(...)`
  copies a fit that was made at the first use of that name, so a variable set later has no
  effect. Set it before, or use `erebor.get_stock("gb_no_fg", ...)`, which reads it now.

## Library

- **A wavelet grid that starts at zero frequency** gets a noise value in its first row that is wrong in
  every second pixel, where the grid keeps the Nyquist frequency. Give the grid a `min_freq`, as all
  ready-made fits do.

## Memory

Memory grows with the number of walkers and with the length of the data. At nine months,
GPUs on the head node have been recorded at 35 to 51 GB with four walkers. See
[Memory and scaling](../concepts/memory.md).

The default grid of `EqualArmlengthOrbits` has a step of 50 s over five years, and takes 0.9 GB,
once per process. `EqualArmlengthOrbits(linear_interp_setup=False, dt=600.0)` takes much less and
changes a galactic-binary waveform by 1e-8.

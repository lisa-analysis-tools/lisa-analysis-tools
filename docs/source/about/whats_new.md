# What's new in 2.0

Version 1.2 could draw a noise curve and compare a signal with it. With version 2.0 you can go all the
way from a waveform to a fit of LISA data. Every single change is in the
[changelog](https://github.com/lisa-analysis-tools/lisa-analysis-tools/blob/dev/CHANGELOG.md). If you
have code for 1.2, read [Coming from 1.2](coming_from_1.2.md).

```{note}
2.0 is being prepared. Some of what is on this page is in pull requests that are not merged yet.
```

## In the library

- **Signals know their domain.** `TDSignal`, `FDSignal`, `STFTSignal` and `WDMSignal` hold a signal in
  time, in frequency, in short Fourier transforms or in wavelets, together with its grid.
  `signal.transform(...)` turns one into the other. See [Domains](../user/domains.rst).
- **The response of the detector is built in.** It turns h₊ and h× into the channels X, Y and Z, for
  orbits with equal or realistic arms. It used to be the separate package `fastlisaresponse`. See
  [Response](../user/response.rst).
- **More realistic noise:** unequal arms, levels that change with time, the correlations between the
  channels, and the foreground of the Galaxy.
- **Waveforms for all the main sources of LISA,** which return X, Y and Z directly. See
  [Sources](../user/sources.rst).
- **Many states at once.** An `AnalysisContainerArray` computes the likelihoods of many parameter
  sets in one call, on the CPU, on one GPU or on several.
- **A lighter package.** `import lisatools` loads only what it needs, and extras such as
  `lisaanalysistools[gb]` bring the rest. See [Install](../start/install.md).

## The global fit

A *global fit* measures all sources and the noise together, because the signals in LISA data overlap.
`lisatools.globalfit` is new and **experimental**: it can change in any release.

- **Ready-made fits.** `lisatools.globalfit.stock.erebor` has fits for one kind of source, for
  several, and for all. You change their settings instead of writing your own.
- **Your own source in a few lines.** Give a template function, priors and a starting point. See
  [Add a source](../howto/add_a_source.md).
- **Your own sampler.** See [Three ways in](../howto/three_ways_in.md), and
  [Check your plug-in](../howto/check_your_plugin.md) for tests of it that run on a laptop.
- **The output in one call.** `lisatools.open_store("my_run.h5")` gives the samples as tables with
  named columns. `run.convergence()` says whether the walkers agree, and `run.to_arviz()` hands them to ArviZ.
- **From a laptop to a cluster.** `fit.sample()` runs in one process, `fit.run()` on several GPUs with
  MPI. Before that, `fit.check()` says in minutes whether the run will go well, and how long it takes. See [Memory and scaling](../concepts/memory.md).

## Results to check from 1.2

Two defects in 1.2 can have changed your numbers:

- `info_matrix`, with one step for each parameter *and* a selection of parameters in `deriv_inds`,
  used the wrong steps.
- `GBAETWaveform` returned the channel X where it should have returned T.

And one definition changed: the characteristic strain of a signal is now 2 f |h|, the definition of
[Moore, Cole and Berry](https://arxiv.org/abs/1408.0740). In 1.2, plots of signals showed f |h| or
√f |h|. Noise curves are unchanged.

## In the other packages

- **eryn 1.3:** new proposals that learn from the chains (differential evolution, adaptive Metropolis,
  information matrix) by `asantini29`, a draw from the prior by `gabefreedman`, and a correction of
  the stretch move for periodic parameters by `coen-rondeel`.
- **gbgpu 2.0:** faster likelihoods and templates by `asasli`. Errors on a GPU arrive in Python.
- **bbhx 2.0:** second-generation TDI in the frequency-domain response, `MBHTDIonFly.call_batch`
  by `Majoburo`, 64-bit Windows by `pandoranp`.
- **gpubackendtools 0.2:** splines for many series on one grid by `asasli`; clearer names, proposed by
  `duboism` and `mpigou`.

In lisatools itself, `mcoughlin` contributed the joint fit of light curves and gravitational waves,
`gabefreedman` a correction of the signal heterodyne, `Majoburo` the choice of LaTeX in plots,
`mcdigman` safer build workflows, and `mtauraso` the definition of the characteristic strain. The
tutorials have a Windows guide and corrections by `pandoranp`. Thank you.

## What is missing

Read the [Known issues](known_issues.md). The most important: the global fit is experimental, and
EMRIs need a version of FastEMRIWaveforms that you have to build.

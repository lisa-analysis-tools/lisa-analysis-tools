# Changelog

What changed for users of `lisaanalysistools`, newest first. Add a line under "Unreleased" in the
pull request that makes the change. Write what a user will notice, not how it was done. The number
in brackets is the pull request or issue. The names are those of the people outside the core team
whose change it is, as on GitHub.

## Unreleased: 2.0.0

### In short

Version 1.2 had orbits, noise curves, and tools to compare a signal with noise. Version 2.0 adds what
is between a waveform and a fit: the response of the detector, signals in time, frequency and
wavelets, likelihoods for many states at once, and a global fit with ready-made configurations. The
library is meant to stay as it is during 2.x. The global fit is experimental.

### Before you upgrade

- **Python 3.12 or newer** is required. 1.2 accepted 3.10.
- **Noise matrices take a settings object,** not an array of frequencies. The page "Coming from 1.2"
  in the documentation has this and the other changed names.
- **A plain install brings less.** Plotting, galactic binaries, black hole binaries, the global fit
  and the mojito files are extras: `pip install "lisaanalysistools[gb,plot]"`. If a package is
  missing, the error names the extra. (#113)
- **The characteristic strain of a signal is now 2 f |h|,** in every plot and in
  `DataResidualArray.char_strain`. It was √f |h| in one place and f |h| in another. (#25, `mtauraso`)
- **If you used a development version,** see the section for it below: running global fits have to be
  finished with the version that started them.

### Added

**Library**

- Signals in the time, frequency, short-time Fourier and wavelet (WDM) domains, with transforms
  between them: `lisatools.domains`.
- The response of the detector, which used to be the package `fastlisaresponse`:
  `lisatools.response`.
- Noise with unequal arms, spectra that change with time, and models of the galactic foreground:
  `lisatools.sensitivity` and `lisatools.stochastic`.
- `AnalysisContainerArray`: data, noise and likelihoods of many states at once, on one or several
  GPUs.
- Waveforms of galactic binaries, massive and stellar-mass black hole binaries and extreme mass-ratio
  inspirals that return the TDI channels directly: `lisatools.sources`.
- A joint fit of a light curve and gravitational waves: `lisatools.sampling.joint`. (#52,
  `mcoughlin`)
- JAX functions for orbits, response, transforms and noise: `lisatools.jax`.
- The chunked-heterodyne likelihood in the wavelet domain in JAX, for any source that you write:
  `lisatools.jax.wdm.chunked_het`. It has the first and second derivatives too. The inner products of
  galactic binaries agree with the C++ code to 1e-12. For them, use `GBWDMComputations(..., force_backend="jax")` of gbgpu with
  `get_ll_grad_wdm` and `hessian_wdm`, and for stellar-mass black hole binaries `SOBBHWDMComputations` of bbhx.
- `lisatools_citations` prints the papers behind the parts you use, as BibTeX.
- Orbits can take their frame, their start time and the step of their grid as arguments.
- `ResponseWrapper(Tobs=None)` takes the length from the waveform. (#104, an idea of `jonahg17`)

**Global fit** (experimental)

- `lisatools.globalfit`, with ready-made configurations in `lisatools.globalfit.stock.erebor`: from
  an empty fit (`blank`) to all sources at once (`all_sources`).
- A new source needs a template function, priors and a starting point:
  `fit.add_branch("mine", ndim=..., priors=..., signal_gen=...)`. The default operator `SliceMove`
  samples it. (#115)
- `branch_view` gives your own sampler the residual, the noise and the parameters of one kind of
  source, or of one source: `view.conditional_residual(w, source=i)` puts back only this one. It also works for the
  black holes, EMRIs and stellar-mass binaries of the ready-made fits. (#115)
- A written contract for sources and samplers of your own, `lisatools.globalfit.api`, and functions that
  check them on a laptop: `check_signal_gen`, `check_branch` and `check_operator` in `lisatools.testing`.
  They say in words what is wrong, for example a residual that does not match the parameters, a sampler that
  does not give back the prior, or one that cannot be restarted. `check_operator(..., residual="own")` checks an
  operator that is added with `residual=`.
- A step that changes several sources together: `fit.add_operator(my_operator, residual=["mine", "other"])`.
  lisatools puts them back into the residual before the call, and computes it again from the parameters that come
  back. `residual` can also be `"own"` or a function that picks sources (`SubBand` is a ready-made one for a range
  of one parameter). The default is the data minus everything, as before.
- `fit.prepare()` loads the data and makes the residuals. You can change them before
  `run.sample(...)`. (#115)
- `lisatools.open_store("my_run.h5")` reads the output of a fit: samples as tables with named columns,
  likelihoods, noise, residuals. (#116)
- A store says how its run was made: data, noise, priors and units, and for every start the versions
  and settings. `lisatools_store my_run.h5` prints it, and `--share` writes a copy without the parts
  that may belong to the data. A run refuses to continue a store with other data. (#127)
- `lisatools_store my_run.h5 --compare 0,1 2,3` and `--compare-with other_run.h5`: do two sets of
  walkers describe the same sky? (#128)
- `run.convergence()`, and `lisatools_store my_run.h5 --convergence`: for every parameter the mean and the
  width of each walker, R-hat, and the number of independent samples. It says when there are too few to tell.
  (#178)
- `run.to_xarray()` and `run.to_arviz()` give the samples to xarray and to ArviZ (version 1 or newer). They
  need the new extra `arviz`. (#178)
- The store of a large fit keeps every 10th row of the hot temperatures, which are most of it, and the latest. It gets
  about five times smaller. The cold chain has every row, and the run can be continued at any time.
  `general.hot_rows_every = 1` keeps every row. (#127)
- A run that was stopped goes on as if it had not been stopped: the store keeps the tables of step sizes, the
  clocks of the temperatures, other counters and the random numbers. Up to rounding, on a CPU, and not yet with
  galactic binaries. A class of your own can take part with `for_restart` and `after_restart`.
- `SingleWalkerTestGlobalFit`, a small fit of blocks for tests, not for results. It also runs blocks
  that were written for `enchilada`. (#126)
- `fit.add_block(name, TheClass, settings)` puts a block that was written for `enchilada` into a fit with
  several walkers, next to the sources of lisatools. Signal blocks and noise blocks. Each walker gets a
  state of its own. (#169)
- A prior for galactic binaries with two groups, detached and mass-transferring. It is off by default:
  `fit.gb.two_group_prior = True`. (#143)
- `fit.general.stage_timing = "on"` measures how long the parts of a run take, from its stages to the
  response inside a likelihood; `lisatools.utils.stagetimer` does the same for your own code. (#80,
  `Majoburo`)
- `lisatools_globalfit --run 9mo --print-recipe` shows the stages of a long run without data, and
  `--describe` every setting. The recipe is now `lisatools.globalfit.staged`. (#139)
- `fit.check()` says in minutes whether a fit will run, and how long it will take: it looks at the settings, the recipe, the
  ranks, the files and the memory, and runs each stage once in a temporary folder, with a check of the residuals
  after every operator. `fit.check(level="fast")` takes a second and needs neither data nor a GPU. For the staged run:
  `lisatools_globalfit --check`. (#179)
- An operator can ask where it runs: `model.placement` in every call, and `ctx.placement` in `setup`, have the rank, its
  walkers, its GPUs and the number of ranks that compute. They are the same on a laptop and on a cluster.
  `aca.device_of(w)` is the GPU of walker `w`. (#181)
- `model.run_on_ranks(fn, payloads)` shares out work of an operator that runs on the first rank (`on="head"`), for
  example a large table: one payload for each rank, one result from each. An error on another rank is raised on the first,
  with the number of the rank. (#181)
- A package of your own can add a ready-made fit to the list of `erebor.get_stock_options()`, with an entry point of the
  group `lisatools.stock`. (#181)
- A page with every environment variable, its default and what it does. The list is
  `lisatools.utils.env_register`. A misspelt variable gives a warning that names the nearest ones, when the first fit
  is made. (#170)
- Realistic arm lengths for synthetic data: `fit.general.orbits = ESAOrbits()`. (#108)
- The verification binaries of Kupfer et al. (2024), used where the mojito data are missing. (#124)

**Documentation**

- Four new pages: how the global fit works, how to configure a run, how to run on a cluster, and what
  has been validated and what has not.

**Installing**

- Wheels for CUDA 13. (#110)
- Extras `gb`, `mbhb`, `globalfit`, `mojito`, `plot` and `all`. (#113)
- On a Mac with an Intel processor, `install.sh` asks for `numba` at once. It stopped after minutes, with
  the error of another package.
- For groups that work in a fork: `install.sh` takes single packages from it, a weekly report says
  what is in conflict, and a page has the commands. (#140)

### Changed

- `import lisatools` takes less time, and loads matplotlib, astropy, eryn and the waveform packages
  only when they are used. (#113)
- Orbits are ready when they are made. Calling `orbits.configure(...)` still works and is deprecated.
- All orbits of a process that need the same tables share them: 0.9 GB once, where it was 2 GB for
  each. Setting `t`, `ltt`, `x`, `n` or `v` of `EqualArmlengthOrbits` or `ESAOrbits` is an error
  now. For all but `t` it had no effect.
- `get_sensitivity` returned 1e10 at zero frequency. It returns `nan` now, or for a plain array of
  frequencies the largest number there is.
- The released CPU code runs on every x86-64 processor since about 2011. 1.2.8 needed AVX-512. (#50,
  #110)
- **Wrong input is a `TypeError` or a `ValueError`** that names the argument, what came, and what is expected.
  It was an `AssertionError`, most often without a text, and no error at all with `python -O`. If your code
  catches `AssertionError` from the signals, the noise, the response or the waveforms, change that.
- **Signals, noise and orbits that do not belong together are refused,** with both values in the message. These
  gave a wrong number before: a template in frequency or in wavelets that starts at another time than the data, a
  wavelet template with layers of another width, two signals with another step in frequency, two noise
  matrices on two grids or of two TDI generations. `AnalysisContainer` compares the grids of data and noise when it is
  made. A `t0` of 0, the default, is not compared. The page "Domains" says what is compared, and what
  nobody can see.
- A signal can say what it is, `data.tdi_channels = "XYZ"` and `data.tdi_generation = 2`, and everything made from
  it keeps that. Noise for other channels or the other generation is then an error. `start_time` is the
  time of its first sample, also for a spectrum.

### Deprecated

- `lisatools.datacontainer.DataResidualArray`. Use the signals in `lisatools.domains`: `TDSignal`,
  `FDSignal`, `STFTSignal` and `WDMSignal`.

### Removed

- The packages for CUDA 11, and those for CUDA on arm64.
- `GBBandLogLConvergeStopping`, `DetermineGBGroups` and `GetLastGBState` from `lisatools.sampling`.
- `Orbits.ptr`, which always failed. (#156)

### Fixed

- `info_matrix` with one step for each parameter and a selection in `deriv_inds` used the steps of
  other parameters. (#114)
- `GBAETWaveform` returned the channel X as its third channel, not T. (#114)
- `generate_noise_fd` works without the argument `func`, and a noise model refuses an unknown `unit`.
  (#156)
- A misspelt setting of a ready-made fit, for example `fit.psd.ntempss = 7`, is an error that names the nearest
  setting. It had no effect, and no message.
- A misspelt `stochastic_params`, for example `stochastic_param`, is an error. The curve came out without the
  galactic foreground, without a word. Years in place of seconds give a warning.
- Errors about an unknown noise model or curve list the names. Those about two grids, two numbers of
  channels, a folder in place of a store, or a store with other kinds of sources say what to change.
- `lisatools.has_backend` answers for `"cuda"` and `"gpu"`, and says `False` for a backend that does
  not load. (#113)
- Noise curves on a Fourier grid no longer print warnings about a division by zero, also with the
  galactic foreground. (#152)
- A fit with fixed noise no longer warns after every step of the black holes, EMRIs or stellar-mass
  binaries that the log-likelihood should be positive. Without the term of the noise it is always
  negative. (#77, `Majoburo`)
- `snr`, `AnalysisContainer.snr` and `template_snr` warn if much of the SNR comes from below 0.1 mHz
  or from next to a multiple of 30 mHz, where the noise model goes to zero. The message gives the SNR
  without it. (#151)
- `TDSignal` refuses an array of another length than its grid.
- A batch of spectra or wavelets on the whole grid, `(batch, channel, frequency)`, is cut to the band. The cut went
  along the channels, and the result had none or other ones.
- `FDSettings` and `STFTSettings` with a `max_freq` above the last bin end with the last bin. They counted bins that no
  signal had. A band without any point is an error, also in `WDMSettings`.
- Two time grids that start up to a quarter of an hour apart counted as equal, if their `t0` was that of real data:
  the comparison was relative to the number of seconds since a date years ago.
- `TDSettings.get_slice` exchanged the number of samples, the step and the start.
- `SensitivityMatrix.update_stochastic` and `loglog` with a single axis failed for every matrix.
- `pyResponseTDI.get_tdi_delays(t_arr=..., y_gw=...)` stopped for an attribute that does not exist.
- `pyResponseTDI(tdi_orbits=...)` is an error if these are not the `orbits`. They had no effect. So are a `tdi_chan` other
  than `"XYZ"` for the response on the fly, and a term of the type `"advance"` in a list of TDI terms.
- A waveform that goes through the response in the time domain (`TDPyResponseWaveformBase`) refuses a
  `sampling_frequency` that is not that of the data. With the default, which is for steps of 2.5 s, and data of 10 s, all
  delays in the response were four times too long.
- Orbits warn if `armlength` is not that of their file. It looked as if it changed the arms, and the response has
  always had those of the file.
- `ResponseWrapper` says when the orbits do not cover the data. Before the start of the orbits the signal was zero,
  without a word.
- Orbits give zero before their first time and after their last one, and so do the samples of a
  response at such a time. Less than one step outside, the numbers were wrong, and a response in the
  time domain contained NaN. With `ESAOrbits` the last 75 s were wrong by up to 25 s. Inside, nothing
  changes, but for data that start with the orbits: their first 17 s were zero or wrong. (#159)

### For users of a development version

These lines concern things that were never in a released version.

- **Finish running global fits with the version that started them.** The defaults of the stock fits
  changed, and a store written with the old ones is refused. These settings change what is stored:
  `general.unequal_arm`, `general.wdm_psd_method`, `general.coarse_Q`, `general.coarse_gpu_mode`,
  `galfor.log_sampling`, `gb.min_freq`, `gb.max_freq`, `gb.subband_divisor`, `gb.cap_divisor`,
  `gb.cap_stagger` and `vgb.chirp_mass_basis`. To go on with such a run, set them back to the old
  values. (#108)

**Changed**

- **A function operator runs on every MPI rank,** for the walkers of this rank, and so does a class of your own with
  `propose`. Before, a function was called on the first rank only and reached the walkers there, and a class stopped with an
  error. The default operator `SliceMove`, `branch_view` and `residual=` work under several ranks, too. A function that only
  looks at the fit, to print or to plot, is added with `on="head"`; it must not change anything.
- A run on several ranks stops at the start if an operator does not exist on all of them, and names it.
- After `view.commit`, the residual stays without the branch until the end of the `with` block of the view.
- **What a stage runs is called an operator now, not a move.** An *operator* receives the state and the
  residuals and generates the next state; a *move* is one proposal of a sampler inside it. The names are
  `Operator`, `FunctionOperator`, `GlobalFitOperator`, `OperatorBuildContext`, `fit.add_operator(...)`,
  `fit.list_operators()`, and `operators=[...]` in `Stage(...)` and `fit.add_branch(...)`. The old ones are
  the same things and still work. Two places have only the new name, `operators`: the column of
  `open_store(...).stages()`, and the key in `fit.all_settings()["recipe"]`. The names of the stock classes
  (`PSDMove`, ...), of the operators in a recipe and of the environment variables stay, and so does the log.
- After a restart the instrument noise and the foreground go on with the temperatures that they have
  adapted to. They went back to those of the settings. And `SliceMove` takes the same 1000 draws every time to
  measure the width of a prior, so its chains are others than before.
- On several MPI ranks, black holes, EMRIs and stellar-mass binaries took the first table of step sizes from
  the head or made their own, depending on which rank was faster. So a run could not be repeated. In a new run
  each rank makes its own now.
- The stock global fits start from the settings of the long runs, with unequal arms and
  `eigen_refresh_every=10` for every source. (#108)
- `eigen_info` says for every kind of source how the information matrix of the proposal is made:
  `gram`, `expected` or `ll`. The value `fisher` of `PSD_EIGEN_INFO` and `GALFOR_EIGEN_INFO` is
  deprecated and means `expected`. (#108)
- A process that drives several GPUs is refused with the new defaults for galactic binaries. Start
  one MPI rank for each GPU. (#108)
- Galactic binaries: one copy of the inverse noise covariance on each GPU, where there was one for
  each window. The results are the same, bit for bit. (#108)
- Galactic binaries: in the operators with many repeats, every pair of neighbouring temperatures
  exchanges. It was every other pair. (#106)
- Galactic binaries: the uniform priors count in the width of an in-model step, so fewer steps are
  refused at low frequencies. The shift of inclination and amplitude there is nearly gone in
  simulated chains. (#131)
- Verification binaries: each keeps its information matrix through an estimation stage. Made anew at
  the position of the chain, it shifted the posteriors. (#121)
- `GBXYZTDIWaveform` uses the exact response, also with unequal arms. It needs the new `gbgpu`.
  `GBAETWaveform` is deprecated. (#129)
- The F-statistic grid of the whole Galaxy is held on the GPU one group at a time, which takes much
  less memory. (#137)
- The response on the fly, and with it the likelihoods of galactic binaries, takes about half the
  time on a CPU. The results differ by less than 1e-10. GBGPU and BBHx have it
  after they are built again.
- On a CPU the likelihood of the noise and the response of EMRIs take about 0.6 of the time they
  took, the response of the black holes 0.8. The likelihood of the noise needs a third less memory for
  its matrices. The results differ by rounding.
- Every start logs how much the log-likelihood of the last stored row differs from the one computed
  now, with a warning above 1. A store without a record of its data is refused if the data are
  synthetic and the difference is larger. (#154)
- A warning names the frequencies if the noise model has no value in some bins of a fit. (#149)
- `WDMSettings` refuses an odd `Nf` or `Nt`. An odd `Nf` lost part of the signal. (#108)
- `transform` to another band of frequencies or another span of time cuts the signal, and fills with
  zeros where it has nothing. It used to ignore the target. A target of another length or spacing is
  an error. (#151)
- Two `FDSettings` are equal if they have the same bins. `max_freq=None` used to be equal to every
  band. (#151)
- With CuPy but no GPU in the machine, a global fit goes on with the CPU and says so. It used to stop
  unless `USE_GPU=0` was set. (#151)
- `erebor.blank` starts at the lowest frequency where its noise model has a value: 0.78 mHz on the
  default grid. The layer below was left out of the likelihood before, too. (#151)
- `add_branch` takes priors with the names of the parameters as keys, and refuses names in another
  order than the arguments of the template. (#151)
- One switch for all timers, `GF_STAGE_TIMING`: `off`, `on` or `exact`. `GF_MOVE_TIMING`,
  `GF_MOVE_TIMING_SYNC`, `GB_PROP_TIMING_SYNC` and `MBHTDIONFLY_TIMING` are deprecated names for it.
- `StockGlobalFit.run` refuses an unknown keyword at the call, not after the whole build. (#114)
- Errors where the program used to stop in the Python debugger. (#114)
- A stock operator followed by a function of your own may count acceptances in different types. (#114)
- The laptop presets (`*_lite`) take less memory: `gb_no_fg_lite` 0.6 GB (4.6 GB before), and
  `all_sources_lite` 9 GB (more than 15 GB before). With synthetic data they use a grid of 600 s
  for the orbits, which changes the data by less than 1e-7.
- The lookup tables for the waveforms of EMRIs, stellar-mass and galactic binaries are built in
  seconds, not in 47 minutes or more. The numbers in them are the same to 1e-14. All runs of a user
  share the tables for EMRIs and stellar-mass binaries, in `~/.cache/lisatools/lookup_tables` or
  `LISATOOLS_LOOKUP_TABLE_DIR`. A run with a table in its own folder goes on with that one.
- `all_sources_lite` looks for galactic binaries between 7.36 and 7.78 mHz, not between 1 and 10, so
  that its first step takes minutes less. Its synthetic data have three there. (#161)
- More values of the long runs are the defaults, for settings that are environment variables only.
  Galactic and verification binaries take one axis of the information matrix at a time
  (`GB_INMODEL_OBSERVABLE_EIGEN`, `VGB_INMODEL_OBSERVABLE_EIGEN`). Births go like the signal-to-noise
  ratio of a peak of the F-statistic, not like its square (`FSTAT_PEAK_WEIGHT_ALPHA`), with at most
  512 sky points for a peak (`FSTAT_STAGEB_NSKY_MAX`). Temperatures exchange in every iteration, not in
  every third (`GB_TEMPER_EVERY_PROPOSES`). The frequency window of a step is as wide as it was meant
  to be (`GB_BAND_WINDOW_STRICT`). (#161)
- `gb_no_fg_lite` and `all_sources_lite` have four temperatures for galactic binaries, at the inverse
  temperatures 1, 0.5, 0.2 and 0.05. The two that they had, 1 and 0.0001, never exchanged. Every fit
  with fewer than 19 gets such a ladder if you do not give one. A small fit that began with two cannot
  be continued. (#161)
- More than three months of data: the signal heterodyne takes a point in time for every 35 hours, not
  64 in all (`sighet_nt_layer`). For a year of data its errors are 14 times smaller, in the same time.
  (#161)
- The slope alpha of the galactic foreground goes up to 20, as in the long runs. It was 5.
  `GALFOR_ALPHA_MAX` still changes it, and a run that was started with 5 can be continued.
- A run is refused when you continue it with narrower limits for the foreground, and a walker lies outside
  them. It used to go on without a word. The message has the variables to look at.
- `import lisatools` no longer switches JAX to 64-bit numbers. If you use JAX yourself, call
  `lisatools.jax.configure_jax()` first. (#113)
- Plots use LaTeX only if you set `LISATOOLS_USETEX=1`. (#79, `Majoburo`)
- The log no longer says that `general.random_seed` repeats a run. It does not: see "Open TODOs".
- A run that is continued with another number of walkers, temperatures or places for sources is refused,
  with both numbers. It used to stop with an error about the shapes of arrays, after it had written into
  the store.
- A run of `blank`, `noise_only`, `noise_sgwb` or `vgb` that was started with `MIN_FREQ` or `MAX_FREQ` in the
  environment is refused when you continue it: these fits did not read the variables, and do now. Unset them
  to go on.

**Removed**

- The mid-iteration checkpoint of the global fit (`general.midit_checkpoint`). A run goes on from the
  last row of its store. (#108)
- `GB_LADDER_HOT_RATIO`, `GB_LADDER_HOT_FROM` and `GB_LADDER_PIN_LAST`. They had no effect in any ready-made
  fit, and a warning says so if one is set. The temperatures are the same as before.

**Fixed**

- **The signal of a light massive black hole binary could stop before its merger.** LISA sees a merger up to
  500 s later than the barycentre of the solar system, and the signal ended 500 total masses after the merger
  there. Below about 300,000 solar masses a part of the merger was missing if the Sun was between the binary
  and LISA, below 200,000 all of it. It concerns `PhenomTHMTDIWaveform`: simulated data, and the residual of a fit.
  The fast template of the fit was right.
- `USE_TDIONFLY=1` stopped with an `ImportError` for massive black hole binaries.
- A stage in which no operator is due in an iteration (`every=2` for the only one) stopped with an `AttributeError`.
- **Births of galactic binaries from a warm start were priced wrong by a factor of 1000,** so faint
  binaries were removed again and again. It concerns every run with a warm start since September
  2026. (#134)
- `SingleWalkerTestGlobalFit` tells a block of `enchilada` when the data start. It always said zero. (#169)
- **Ready-made fits hardly moved their galactic and verification binaries.** With two weeks of data
  fewer than one step in a thousand was accepted at the lowest temperature, with a year one in ten.
  So a binary was often described by two templates, and the walkers did not agree. The long runs take
  other steps, which are the default now. (#161)
- **Ready-made fits did not sample the chirp masses of galactic and verification binaries.** Each kept
  the one it started with, so its distance came out far too certain. Their recipes have the operators
  `gb_ridge_gibbs` and `vgb_ridge_gibbs` now, as the long runs do. A recipe of your own needs them too;
  a warning says so. (#161)
- **The small fits with noise, `noise_only_lite` and others, gave a wrong galactic foreground.** Its five
  parameters were sampled with a stretch move, which stays in the plane through the walkers of a
  temperature. So all four walkers agreed, on a place that was not the best one. With fewer than twice as
  many walkers as parameters, the noise now takes steps along the axes of its information matrix, as in
  the long runs. (#161)
- `gb_no_fg` with synthetic data had no binary in its band, so that nothing moved. It has three. (#161)
- A fit whose first map of birth places is empty makes another one after 10 iterations. `all_sources`
  makes this map in its first iteration, when the noise can still be far too high, and if that hid all
  galactic binaries, none was looked for again. (#161)
- `gb_no_fg`, continued or started with binaries, left out the lookup tables and the signal heterodyne
  without a word. An iteration took 100 times longer. `vgb` left out the tables. (#161)
- **The response to a stochastic background was 4.8 times too weak in TDI 2, and 1.2 times in TDI
  1.5,** for templates given as an energy density (`PowerLawSGWB`, `LogNormalSGWB`,
  `PhaseTransitionSGWB`). A fitted Omega_gw came out too large by the same factor. The galactic
  foreground does not change. (#147)
- Galactic and verification binaries: the limit on a block of in-model steps made the posterior of the
  frequency derivative too narrow, by up to 13 % in the cases that were measured. (#144)
- Verification binaries in the first and last frequency band never moved in phase, inclination and
  polarisation. (#121)
- The noise operators did not get the number of steps in `PE_INMODEL_REPEATS`. They took 10. (#121)
- Galactic binaries: a swap between temperatures did not count the free places of a rung, so the
  number of binaries was slightly too small, and a small fit could stop with an `IndexError`. (#150)
- Galactic binaries: with more ladders than places in the buffer, those at the highest frequencies
  could be left out of a pass. (#153)
- The hot temperatures of the noise proposed steps wider than the prior when there was little data.
  (#133)
- The sign of the amplitude of a response flips at the right sample. The effect on a template is below
  1e-7 in mismatch. (#148)
- The chunked heterodyne refuses sizes that its kernels cannot hold. They wrote past the end of an
  array. (#136)
- `open_store` opens a store whose run was stopped in the middle of a save. (#154)
- One walker on several ranks (one walker in all, or `GF_GPU_ROUTING=1` with more ranks than walkers;
  the table of ranks in the log says `REPLICAS`): a new galactic binary was tried in one of `R` empty
  places, and a removal for every binary, with `R` the number of ranks for one walker. So each binary
  counted as `R` times less likely than it was, and faint ones were missing. Other runs are not
  concerned.
- `EqualArmlengthOrbits` and `ESAOrbits` are in ecliptic coordinates and now say so. They were
  labelled `"icrs"`. With `frame="icrs"` they are rotated, and `orbits.in_frame("icrs")` does it for
  orbits that you have. Results change where a program asked for `frame="icrs"`, in stock fits
  without mojito data (their sky angles are right ascension and declination, and were used with
  ecliptic orbits), and in EMRI waveforms with the packaged orbits. Fits to mojito data do not
  change.
- Computations in the wavelet domain keep the grid of the orbits that you chose. (#105)
- The reference of the signal heterodyne for galactic binaries no longer drifts off its grid. (#86,
  `gabefreedman`)
- The compiled density of a Gaussian mixture was wrong on the CPU. (#111)
- `gather_gb_samples` lost a source when the samples of one binary started in two groups. (#114)
- `save_residuals` wrote empty files. (#114)
- The submission files for galactic binaries stopped at the first source with fewer samples than the
  largest one. (#114)
- Starting a frequency-domain fit from a state with galactic binaries raised a `NameError`. (#114)
- `erebor.all_sources` samples its verification binaries. They were in a stage of their own, after one
  that never ends, so they stayed at their starting points. It has one stage now, as the long runs have,
  and refuses a store that was made with two.
- A fit warns when a stage of its recipe is never reached, and when no operator samples a kind of source.
- `psd.num_prop_repeats` and `galfor.num_prop_repeats` count without a GPU too. The noise operators made 5
  steps there, whatever the settings said. So without a GPU `noise_only` makes 10 steps of each, and
  `noise_sgwb` also 50 of the background (`sgwb.num_prop_repeats`). The laptop presets set 5 for all three.
  The store has the numbers of each stage, under `recipe` in `run.settings()`: `steps` in one iteration, or
  `steps_per_repetition` for a search, which repeats its operators until the likelihood does not improve any more.
- `fit.sample()` under `mpiexec` with several processes stops with a message. Each process ran a fit of its
  own, and all wrote into one file. `fit.sample(comm=MPI.COMM_SELF)` allows it, for fits in folders of their own.
- `MIN_FREQ` and `MAX_FREQ` also set the band of the fits `blank`, `noise_only`, `noise_sgwb` and `vgb`, and
  of their small versions. These fits ignored the two variables.
- `run_settings.log` in the artifacts folder holds the settings of each source. It had `<PSDSetup>` in their place,
  and the monitor page read no reference time of the galactic binaries from it and used a fixed one.
- The monitor page of a fit without noise or without galactic binaries is the short page, with a line that says so.
  Such a fit ended in a `KeyError`.
- The full monitor page works for a fit with the public table of 40 verification binaries, and for a band that ends
  below 3 mHz. It was written for the 55 of the mojito table.

### Known issues

See the Known issues page of the documentation.

## 1.2.8 and earlier

See the [tags](https://github.com/lisa-analysis-tools/lisa-analysis-tools/tags).

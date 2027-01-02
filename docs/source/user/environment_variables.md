<!-- Made from src/lisatools/utils/env_register.py. Change that file, and then run: python -m tests.reference.env_reads -->

# Environment variables

All 988 variables that change something in lisatools, from one list, the *register*
(`src/lisatools/utils/env_register.py`).

**In a notebook or a script you do not need them.** A setting is an attribute of a fit there,
`fit.gb.ntemps = 12`; see [Configure a run](../howto/configure_a_run.md). Variables are for a job script on a
cluster, where the same fit is started with other numbers:

```bash
export GB_NTEMPS=12
```

- **What wins:** an attribute that you set in Python, then the variable, then the default of a `_lite` fit, then the
  default here. A variable has to be set before the fit is made, and the best place is before Python starts.
- **A misspelt name** has no effect. The first fit that you make warns about it, and names the nearest ones.
- **Values:** *yes or no* understands 1/0, true/false, yes/no and on/off. Where *1 or 0* stands, write only these. An empty
  value counts as not set for the variables that have an attribute in Python.
- **"In Python"** is the attribute of the same setting. `.ntemps` stands for `fit.gb.ntemps`, `fit.mbh.ntemps` and so on. Variables
  without one work only as variables so far.
- **What a variable is for** stands at the end, when it does not change what is sampled or how. *For the cluster*: memory, devices,
  files, and the watching of a run. *For debugging*: checks, and ways back to older code. *Job script*: only the scripts in
  `scripts/flagship` read it.


## The run

Read in `globalfit/singlewalker.py`, `globalfit/staged/compose.py`, `globalfit/staged/describe.py`, `globalfit/staged/settings.py`, `globalfit/stock/base.py`, `globalfit/stock/erebor/fit.py`, `globalfit/stock/erebor/variants/all_sources.py`, `globalfit/stock/erebor/variants/blank.py`, `globalfit/stock/erebor/variants/full_year_combined.py`, `globalfit/stock/erebor/variants/gb_no_fg.py`, `globalfit/stock/erebor/variants/noise.py`, `globalfit/stock/erebor/variants/noise_mojito.py`, `globalfit/stock/erebor/variants/vgb.py`.

| Variable | Default | What it does |
|---|---|---|
| `NUM_ITERATIONS`<br>in Python: `fit.general.num_iterations` | `500`<br>*whole number* | Iterations of the sampler, which is the number of stored rows. *Other defaults:* with `GB_DEBUG=1` `4`. |
| `NITER` | not set<br>*whole number* | Another name for `NUM_ITERATIONS`, in the staged run only. |
| `NWALKERS`<br>in Python: `fit.general.nwalkers` | `4`<br>*whole number* | Number of walkers. *Other defaults:* in `full_year_combined` `6`; with `GB_DEBUG=1` `3`; in the staged run `16`. |
| `NTEMPS`<br>in Python: `fit.general.ntemps` | not set<br>*whole number* | Only for `erebor.blank`: temperatures of the branches that you add. Every other fit refuses it, because each branch has a number of its own (`GB_NTEMPS`, ...). *Other defaults:* in `blank` `2`. |
| `FILE_STORE_DIR`<br>in Python: `fit.general.file_store_dir` | `./gf_output/`<br>*text* | Folder for the store, the logs and the plots. *Other defaults:* in `singlewalker` `./gf_output_single_walker/`; in `blank` `./gf_output_blank/`; in `gb_no_fg` `./gf_output_gb_no_fg/`; in `noise` `./gf_output_noise/`; in `noise_mojito` `./gf_output_noise_mojito/` or `./gf_output_noise_galfor_mojito/`; in `vgb` `./gf_output_vgb/`. |
| `BASE_FILE_NAME`<br>in Python: `fit.general.base_file_name` | `erebor_run`<br>*text* | Beginning of the names of the files of the run. *Other defaults:* in `singlewalker` `single_walker_fit`; in `all_sources` `global_fit_smoke_test`; in `blank` `blank_fit`; in `full_year_combined` `full_year_combined_run`; in `gb_no_fg` `gb_no_fg_test_2`; in `noise` `noise_smoke_test`; in `noise_mojito` `noise_mojito` or `noise_galfor_mojito`; in `vgb` `vgb_test_1`. |
| `BACKUP_ITER`<br>in Python: `fit.general.backup_iter` | `1`<br>*whole number* | A backup copy of the store is made at every so many-th save. |
| `HOT_ROWS_EVERY`<br>in Python: `fit.general.hot_rows_every` | `10`<br>*whole number* | Of the hot temperatures of the galactic binaries the store keeps every so many-th row, and always the last one. |
| `ON_OTHER_DATA`<br>in Python: `fit.general.on_other_data` | `refuse`<br>*text* | When a store would be continued with other data or on another grid: `refuse` or `warn`. |
| `VERBOSE`<br>in Python: `fit.general.verbose` | no<br>*yes or no* | Show the messages on the screen. Without it they are only in the log files of the run. |
| `PROGRESS`<br>in Python: `fit.general.progress` | not set<br>*yes or no* | Show a progress bar. Not set: as `VERBOSE`. |
| `MAKE_DIAGNOSTIC_PLOTS`<br>in Python: `fit.general.make_diagnostic_plots` | yes<br>*yes or no* | Make the plots of Eryn during the run. |
| `PLOT_ITERATIONS`<br>in Python: `fit.general.plot_iterations` | `100`<br>*whole number* | Iterations between two rounds of these plots. |
| `LIKELIHOOD_SOURCE_ONLY`<br>in Python: `fit.general.likelihood_source_only` | no<br>*yes or no* | Leave the normalization of the noise out of the likelihood. Only for a fit that does not sample the noise. |

## Devices and MPI ranks

Read in `globalfit/communication/ranks.py`, `globalfit/moves/gb/propose.py`, `globalfit/moves/walkerfanout.py`, `globalfit/recipe.py`, `globalfit/run.py`, `globalfit/stock/erebor/fit.py`.

| Variable | Default | What it does |
|---|---|---|
| `USE_GPU`<br>in Python: `fit.general.use_gpu` | not set<br>*yes or no* | Run on a GPU. Not set: yes if there is one. (*for the cluster*) |
| `GPU_BACKEND`<br>in Python: `fit.general.gpu_backend` | `auto`<br>*text* | `cuda11x`, `cuda12x`, `cuda13x`, or `auto` for the one that is installed. (*for the cluster*) |
| `GPUS`<br>in Python: `fit.general.gpus` | not set<br>*numbers, as 0,1* | The GPUs to use. Not set: the first one. (*for the cluster*) |
| `GPUS_PER_RANK`<br>in Python: `fit.general.gpus_per_rank` | not set<br>*whole number* | GPUs that one rank uses for its walkers. Not set: from the numbers of GPUs and ranks. (*for the cluster*) |
| `RANKS_PER_GPU`<br>in Python: `fit.general.ranks_per_gpu` | `1`<br>*whole number* | Ranks that share one GPU. (*for the cluster*) |
| `RANKS_PER_BLOCK`<br>in Python: `fit.general.ranks_per_block` | not set<br>*whole number* | Ranks that share the same walkers. Not set: from the numbers of walkers and ranks. (*for the cluster*) |
| `GF_GPU_ROUTING` | no<br>*yes or no* | Allow more ranks than walkers: the sources of a walker are split over several GPUs. (*for the cluster*) |
| `GF_ONE_WALKER_REPLICAS` | `1`<br>*1 or 0* | Allow several ranks for a fit with one walker. (*for the cluster*) |
| `GF_LEGACY_RANK_LAYOUT` | `0`<br>*1 or 0* | The older layout, in which one rank samples with all GPUs. (*for the cluster*) |
| `GF_LAYOUT_DRY_RUN` | `0`<br>*1 or 0* | Print what each rank would do and stop before the data are loaded. (*for the cluster*) |
| `MBH_LIKELIHOOD_FANOUT`<br>`EMRI_LIKELIHOOD_FANOUT`<br>`SOBBH_LIKELIHOOD_FANOUT`<br>`PSD_LIKELIHOOD_FANOUT`<br>`GALFOR_LIKELIHOOD_FANOUT`<br>`SGWB_LIKELIHOOD_FANOUT`<br>`GB_LIKELIHOOD_FANOUT`<br>`VGB_LIKELIHOOD_FANOUT` | not set<br>*1 or 0* | With several ranks for the same walkers: share the likelihoods of this branch out to them. Not set: as the operator says, which is yes. (*for the cluster*) |
| `GB_PROPOSE_ORCHESTRATE` | `0`<br>*1 or 0* | Send the steps of the galactic binaries through the code for several ranks also when there is only one. For tests. (*for debugging*) |
| `GF_FANOUT_DIGEST` | `0`<br>*1 or 0* | Log a line in every iteration that shows whether all ranks have the same state. (*for debugging*) |

## Data

Read in `globalfit/check.py`, `globalfit/monitor/_generator.py`, `globalfit/preprocessing.py`, `globalfit/staged/compose.py`, `globalfit/stock/erebor/fit.py`, `globalfit/stock/erebor/injections.py`, `globalfit/stock/erebor/source_runtime.py`, `globalfit/stock/erebor/variants/all_sources.py`, `globalfit/stock/erebor/variants/blank.py`, `globalfit/stock/erebor/variants/full_year_combined.py`, `globalfit/stock/erebor/variants/noise.py`, `globalfit/stock/erebor/variants/noise_mojito.py`, `globalfit/warmstart/match_referee.py`, `globalfit/warmstart/noise_pin.py`.

| Variable | Default | What it does |
|---|---|---|
| `DATA_MODE`<br>in Python: `fit.general.data_mode` | `mojito`<br>*text* | `mojito`: the mojito data. `synthetic`: signals and noise made by lisatools. `sangria`: the LDC2 data, in `all_sources` only. *Other defaults:* in `blank` `synthetic`. |
| `DATA_PROCESSOR`<br>in Python: `fit.general.data_mode` | `mojito`<br>*text* | The older name of `DATA_MODE`. The two fits `noise_mojito` and `noise_galfor_mojito` read only this one, and only `mojito` is possible there. |
| `MOJITO_DATA_PATH`<br>in Python: `fit.general.mojito_data_path` | `~/.mojito_cache/brickmarket/mojito_light_v1_0_0/`<br>*text* | Folder of the mojito data, the one that contains `data/`. *Other defaults:* when a warm start is made `~/.mojito_cache/brickmarket/mojito_light_v1_0_0`. |
| `MOJITO_COMBINED_FILE` | empty<br>*text* | One file with the signals of all sources. Not set: it is looked for in `MOJITO_DATA_PATH`. |
| `MOJITO_GALFOR_FILE` | empty<br>*text* | One file with the signal of the galactic foreground. Not set: it is looked for in `MOJITO_DATA_PATH`. |
| `SOURCE_TYPES`<br>in Python: `fit.general.source_types` | not set<br>*names, as NOISE,GB* | Streams of the mojito data that are added up, in the staged run. Not set: `NOISE,GB,VGB` and the classes with `MBHB_IDS`, `EMRI_IDS`, `SOBHB_IDS`. |
| `MBHB_IDS`<br>`EMRI_IDS`<br>`SOBHB_IDS`<br>in Python: `fit.general.mojito_source_ids` | not set<br>*numbers, as 2,5,16* | Numbers of the sources of this class in the mojito catalogue that are fitted. Not set: none; in `full_year_combined` EMRI 1. |
| `NOISE_FILE`<br>in Python: `fit.general.noise_file` | not set<br>*text* | File with the mojito noise. Not set: it is looked for in `MOJITO_DATA_PATH`. |
| `PSD_FROM_NOISE_FILE`<br>in Python: `fit.general.psd_from_noise_file` | not set<br>*yes or no* | Fits with fixed noise: read its level from the noise file. Not set: yes if the file is found. |
| `LDC_SOURCE_FILE`<br>in Python: `fit.general.ldc_source_file` | `LDC2_sangria_training_v2.h5`<br>*text* | File for `DATA_MODE=sangria`. |
| `SYNTHESIZE_MISSING_BRICKS`<br>in Python: `fit.general.synthesize_missing_bricks` | no<br>*yes or no* | When the mojito file of a source is missing, make its signal from the catalogue and do not stop. |
| `ADD_INSTRUMENT_NOISE`<br>in Python: `fit.general.add_instrument_noise` | `1`<br>*yes, no, mojito or synthetic* | Add instrument noise to the data: that of mojito, synthetic noise, or none. Yes: that of mojito where it is found. |
| `INCLUDE_NOISE`<br>in Python: `fit.general.include_noise` | no<br>*yes or no* | `erebor.blank`: draw noise. Without it the data are zero. |
| `NOISE_SEED`<br>in Python: `fit.general.noise_seed` | `0`<br>*whole number* | Seed of the synthetic noise. |
| `SYNTHETIC_INJECTIONS`<br>in Python: `fit.general.synthetic_injections` | not set<br>*text* | Which synthetic sources: `stock`, a fixed list, or `prior`, drawn from the prior. Not set: `stock`, or `prior` when mojito data were asked for and are not there. |
| `SYNTHETIC_INJECTION_SEED`<br>in Python: `fit.general.synthetic_injection_seed` | `1234`<br>*whole number* | Seed for the draws from the prior. |
| `SYNTHETIC_INJECTION_BACKEND`<br>in Python: `fit.general.synthetic_injection_backend` | `cpu`<br>*text* | Where the synthetic signals are made: `cpu`, `gpu`, `auto`, or the name of a backend. |
| `GB_SYNTH_N_SPARSE` | not set<br>*whole number* | Points in time for synthetic galactic binaries in the frequency domain. Not set: from the length of the data. |
| `CHOP_WINDOW`<br>in Python: `fit.general.chop_window` | no<br>*yes or no* | `full_year_combined` with one source: analyse only a piece of the data around it. |

## Grid, band and window

Read in `globalfit/staged/compose.py`, `globalfit/stock/erebor/fit.py`, `globalfit/stock/erebor/variants/all_sources.py`, `globalfit/stock/erebor/variants/blank.py`, `globalfit/stock/erebor/variants/full_year_combined.py`, `globalfit/stock/erebor/variants/gb_no_fg.py`, `globalfit/stock/erebor/variants/noise.py`, `globalfit/stock/erebor/variants/noise_mojito.py`, `globalfit/stock/erebor/variants/vgb.py`.

| Variable | Default | What it does |
|---|---|---|
| `TOBS_TARGET`<br>in Python: `fit.general.tobs_target` | `7776000`<br>*number* | Length of the data in seconds. The grid comes close to it. *Other defaults:* with `GB_DEBUG=1` `259200`. |
| `WAVELET_DURATION_MIN`<br>in Python: `fit.general.wavelet_duration_min` | `3600`<br>*number* | Shortest wavelet, in seconds, when the grid is chosen. *Other defaults:* in `full_year_combined` `40000`. |
| `WAVELET_DURATION_MAX`<br>in Python: `fit.general.wavelet_duration_max` | `4400`<br>*number* | Longest wavelet, in seconds. *Other defaults:* in `full_year_combined` `48000`. |
| `NF`<br>in Python: `fit.general.nf` | `1440`<br>*whole number* | Layers in frequency, in `noise_mojito`. With `NT` it takes the place of `TOBS_TARGET`. |
| `NT`<br>in Python: `fit.general.nt` | `2160`<br>*whole number* | Points in time of a layer, in `noise_mojito`. |
| `MIN_FREQ`<br>in Python: `fit.general.min_freq` | `0.0001`<br>*number* | Lower end of the analysed band, in Hz. *Other defaults:* in `all_sources` `0.00025`; in `blank` not set; in `gb_no_fg` `0.006`; in `noise` `0.0003`; in `noise_mojito` `0.00025`; in `vgb` `0.0002`. |
| `MAX_FREQ`<br>in Python: `fit.general.max_freq` | `0.025`<br>*number* | Upper end of the analysed band, in Hz. *Other defaults:* in `blank` `0.008`; in `noise` `0.008`; in `vgb` `0.007`. |
| `WINDOW_TUKEY_ALPHA`<br>in Python: `fit.general.window_tukey_alpha` | `0.05`<br>*number* | Share of the data under the taper of the Tukey window. Counts only when `WINDOW_TAPER_WAVELETS` is 0. |
| `WINDOW_TAPER_WAVELETS`<br>in Python: `fit.general.window_taper_wavelets` | `2`<br>*whole number* | Length of the taper at each end, in wavelets. It does not grow with the data. *Other defaults:* in `blank` `0`. |
| `EDGE_CROP_WAVELETS`<br>in Python: `fit.general.edge_crop_wavelets` | not set<br>*whole number* | Wavelets at each end of the data that the likelihood leaves out. Not set: from the window. *Other defaults:* in `all_sources` `20`; in `full_year_combined` `20`; in `noise_mojito` `20`. |

## Noise: model and priors

Read in `cmd/globalfit.py`, `globalfit/monitor/_generator.py`, `globalfit/run.py`, `globalfit/staged/compose.py`, `globalfit/stock/erebor/noise.py`, `globalfit/stock/erebor/variants/all_sources.py`, `globalfit/stock/erebor/variants/noise.py`, `globalfit/stock/erebor/variants/noise_mojito.py`.

| Variable | Default | What it does |
|---|---|---|
| `UNEQUAL_ARM`<br>in Python: `fit.general.unequal_arm` | yes<br>*yes or no* | Model the instrument noise with the real length of each arm. |
| `UNEQUAL_ARM_STRIDE`<br>in Python: `fit.general.unequal_arm_stride` | `200`<br>*whole number* | Of the table of the arm lengths, every so many-th point is used. The table has a point every 2.5 s. |
| `WDM_PSD_METHOD`<br>in Python: `fit.general.wdm_psd_method` | `layer_calibrated`<br>*text* | How the noise is brought onto the wavelet grid: `fold` is exact, `layer_constant` and `layer_calibrated` are faster. *Other defaults:* in `noise` not set. |
| `FIT_SGWB`<br>in Python: `fit.general.fit_sgwb` | no<br>*yes or no* | Also fit a stochastic background with a power law. |
| `JOINT_NOISE_MOVE`<br>in Python: `fit.general.joint_noise_move` | no<br>*yes or no* | One operator for the instrument and the foreground together. Needs `PSD_NTEMPS` equal to `GALFOR_NTEMPS`. |
| `PSD_BUILD_THREADS`<br>in Python: `fit.general.psd_build_threads` | `1`<br>*whole number* | CPU threads that build the noise of the walkers. (*for the cluster*) |
| `KEEP_NOISE_ESTIMATES`<br>in Python: `fit.general.keep_noise_estimates` | no<br>*yes or no* | `noise_mojito`: keep the noise estimate of the mojito file and the raw noise. |
| `GALFOR_MODULATION_PATH`<br>in Python: `fit.general.galfor_modulation_path` | `auto`<br>*text* | File with the change of the foreground over the year. `auto`: the one in lisatools. `none`: no change over the year. *Other defaults:* in `noise` not set. |
| `GALFOR_MODULATION_T0`<br>in Python: `fit.general.galfor_modulation_t0` | not set<br>*data or a time in s* | Time at which this table begins. `data`: the first sample. Not set: `data` for the table in lisatools, else the times are those of the data. |
| `PSD_LOG_SAMPLING`<br>`GALFOR_LOG_SAMPLING`<br>in Python: `.log_sampling` | PSD no<br>GALFOR yes<br>*yes or no* | Sample the logarithm of the noise levels. For the foreground: of all its parameters but alpha. |
| `GALFOR_ALPHA_MAX` | not set<br>*number* | Upper end of the prior of the slope alpha of the foreground. Not set: 20. |
| `GALFOR_FREQ_PRIOR` | not set<br>*two numbers in Hz, as 1e-4,1e-2* | Prior range of the three frequencies of the foreground (f_k, f_1, f_2) together. |
| `GALFOR_FK_PRIOR` | not set<br>*two numbers in Hz* | Prior range of the knee frequency f_k alone. |
| `GALFOR_F1_PRIOR` | not set<br>*two numbers in Hz* | Prior range of f_1 alone. |
| `GALFOR_F2_PRIOR` | not set<br>*two numbers in Hz* | Prior range of f_2 alone. |
| `PSD_START_PARAMS`<br>`GALFOR_START_PARAMS` | not set<br>*numbers, with commas* | Start every walker at these values. Instrument: Soms_d and Sa_a, not squared. Foreground: amplitude, f_k, alpha, f_1, f_2. Never logarithms. |
| `PSD_FIXED_PARAMS`<br>`GALFOR_FIXED_PARAMS`<br>in Python: `fit.general.fixed_psd_kwargs` | not set<br>*numbers, with commas* | Staged run without noise operators: the fixed noise, in the same form as `PSD_START_PARAMS` and `GALFOR_START_PARAMS`. |
| `PSD_TRUTH` | not set<br>*two numbers* | The true Soms_d and Sa_a of the noise in the data, for the lines in the plots. Not set: those fitted to the mojito noise. |
| `MOJITO_PSD_REFERENCE_FIT_UNEQUAL_ARM` | `1`<br>*1 or 0* | These reference levels were fitted with the real arm lengths. 0: the older fit with equal arms, to continue a run that began with it. |
| `MOJITO_PSD_FIT_UNEQUAL_ARM` | not set<br>*1 or 0* | The older name of `MOJITO_PSD_REFERENCE_FIT_UNEQUAL_ARM`. |

## Temperatures and steps, for sources and noise

Read in `globalfit/moves/addremovemove.py`, `globalfit/moves/eigen_table_persist.py`, `globalfit/moves/psdmove.py`, `globalfit/recipe.py`, `globalfit/staged/settings.py`, `globalfit/stock/erebor/emri.py`, `globalfit/stock/erebor/gb.py`, `globalfit/stock/erebor/mbh.py`, `globalfit/stock/erebor/noise.py`, `globalfit/stock/erebor/sobbh.py`, `globalfit/stock/erebor/source_runtime.py`, `globalfit/stock/erebor/stochastic.py`, `globalfit/stock/erebor/variants/gb_no_fg.py`, `globalfit/stock/erebor/vgb.py`.

| Variable | Default | What it does |
|---|---|---|
| `PSD_NTEMPS`<br>`GALFOR_NTEMPS`<br>`SGWB_NTEMPS`<br>`MBH_NTEMPS`<br>`EMRI_NTEMPS`<br>`SOBBH_NTEMPS`<br>`GB_NTEMPS`<br>`VGB_NTEMPS`<br>in Python: `.ntemps` | PSD `12`<br>GALFOR `12`<br>SGWB `12`<br>MBH `8`<br>EMRI `12`<br>SOBBH `8`<br>GB `24`<br>VGB `8`<br>*whole number* | Number of temperatures of this branch. *Other defaults:* GB with `GB_DEBUG=1` `2`. |
| `PSD_NUM_PROP_REPEATS`<br>`GALFOR_NUM_PROP_REPEATS`<br>`SGWB_NUM_PROP_REPEATS`<br>`MBH_NUM_PROP_REPEATS`<br>`EMRI_NUM_PROP_REPEATS`<br>`SOBBH_NUM_PROP_REPEATS`<br>in Python: `.num_prop_repeats` | PSD `10`<br>GALFOR `10`<br>SGWB `50`<br>MBH `25`<br>EMRI `25`<br>SOBBH `25`<br>*whole number* | Steps in each iteration. For the sources: steps of each source. |
| `PSD_INNER_MOVE_KIND`<br>`GALFOR_INNER_MOVE_KIND`<br>`SGWB_INNER_MOVE_KIND`<br>`MBH_INNER_MOVE_KIND`<br>`EMRI_INNER_MOVE_KIND`<br>`SOBBH_INNER_MOVE_KIND`<br>in Python: `.inner_move_kind` | PSD not set<br>GALFOR not set<br>SGWB not set<br>MBH `eigen`<br>EMRI `eigen`<br>SOBBH `eigen`<br>*text* | `eigen`: steps along the axes of the information matrix. `stretch`: the stretch move. Not set, for the noise: from the number of walkers. |
| `PSD_EIGEN_REFRESH`<br>`GALFOR_EIGEN_REFRESH`<br>`SGWB_EIGEN_REFRESH`<br>`MBH_EIGEN_REFRESH`<br>`EMRI_EIGEN_REFRESH`<br>`SOBBH_EIGEN_REFRESH`<br>in Python: `.eigen_refresh_every` | `10`<br>*whole number* | The information matrix is built again after so many calls of the operator. |
| `PSD_EIGEN_INFO`<br>`GALFOR_EIGEN_INFO`<br>`SGWB_EIGEN_INFO`<br>`MBH_EIGEN_INFO`<br>`EMRI_EIGEN_INFO`<br>`SOBBH_EIGEN_INFO`<br>in Python: `.eigen_info` | PSD `expected`<br>GALFOR `expected`<br>SGWB `ll`<br>MBH `gram`<br>EMRI `gram`<br>SOBBH `gram`<br>*text* | How the information matrix is made. `ll`: second differences of the log-likelihood. `gram`, for the sources: inner products of the derivatives of the template. `expected`, for the noise: the formula. *Other defaults:* in an operator that you make yourself `ll`. |
| `PSD_EIGEN_EPS_REL`<br>`GALFOR_EIGEN_EPS_REL`<br>`SGWB_EIGEN_EPS_REL`<br>`MBH_EIGEN_EPS_REL`<br>`EMRI_EIGEN_EPS_REL`<br>`SOBBH_EIGEN_EPS_REL`<br>in Python: `.eigen_eps_rel` of psd, galfor, sgwb | `0.0001`<br>*number* | Step of the differences for `ll`, as a share of the width of the prior. |
| `PSD_EIGEN_SCOPE`<br>`GALFOR_EIGEN_SCOPE`<br>`SGWB_EIGEN_SCOPE`<br>`MBH_EIGEN_SCOPE`<br>`EMRI_EIGEN_SCOPE`<br>`SOBBH_EIGEN_SCOPE`<br>in Python: `.eigen_table_scope` of mbh, emri, sobbh | PSD `cold_per_walker`<br>GALFOR `cold_per_walker`<br>SGWB `cold_per_walker`<br>MBH `walker_max`<br>EMRI `walker_max`<br>SOBBH `walker_max`<br>*text* | Sources: one information matrix, at the walker with the highest log-likelihood (`walker_max`), or one for each walker and temperature (`per_walker`). Noise: one for each walker (`cold_per_walker`), or for each temperature (`per_temp`). |
| `PSD_EIGEN_TEMPER_SIGMAS`<br>`GALFOR_EIGEN_TEMPER_SIGMAS`<br>`SGWB_EIGEN_TEMPER_SIGMAS`<br>`MBH_EIGEN_TEMPER_SIGMAS`<br>`EMRI_EIGEN_TEMPER_SIGMAS`<br>`SOBBH_EIGEN_TEMPER_SIGMAS`<br>in Python: `.eigen_temper_sigmas` of mbh, emri, sobbh | yes<br>*yes or no* | Longer steps at higher temperatures. *Other defaults:* in an operator that you make yourself no. |
| `MBH_EIGEN_GRAM_TARGET`<br>`EMRI_EIGEN_GRAM_TARGET`<br>`SOBBH_EIGEN_GRAM_TARGET` | `0.001`<br>*number* | For `gram`: the step of the differences is chosen so that it changes the template by this share. 0: the step of `EIGEN_GRAM_EPS_REL`. |
| `MBH_EIGEN_GRAM_EPS_REL`<br>`EMRI_EIGEN_GRAM_EPS_REL`<br>`SOBBH_EIGEN_GRAM_EPS_REL` | not set<br>*number* | For `gram`: the first step of the differences, as a share of the width of the prior. Not set: as `EIGEN_EPS_REL`. |
| `MBH_EIGEN_JUMP_MIX`<br>`EMRI_EIGEN_JUMP_MIX`<br>`SOBBH_EIGEN_JUMP_MIX`<br>in Python: `.eigen_jump_mix` | `0.1`<br>*number* | Share of the steps that are longer. |
| `MBH_EIGEN_JUMP_FACTOR`<br>`EMRI_EIGEN_JUMP_FACTOR`<br>`SOBBH_EIGEN_JUMP_FACTOR`<br>in Python: `.eigen_jump_factor` | `3`<br>*number* | These are longer by this factor. |
| `MBH_EIGEN_AXIS_ADAPT`<br>`EMRI_EIGEN_AXIS_ADAPT`<br>`SOBBH_EIGEN_AXIS_ADAPT`<br>in Python: `.eigen_axis_adapt` | yes<br>*yes or no* | Fit the length of the steps along each axis to the width of the chain. *Other defaults:* in an operator that you make yourself no. |
| `MBH_EIGEN_ADAPT_POOL`<br>`EMRI_EIGEN_ADAPT_POOL`<br>`SOBBH_EIGEN_ADAPT_POOL`<br>in Python: `.eigen_adapt_pool` | yes<br>*yes or no* | With several ranks: use the walkers of all of them for that. *Other defaults:* in an operator that you make yourself no. |
| `MBH_EIGEN_ADAPT_VISITS`<br>`EMRI_EIGEN_ADAPT_VISITS`<br>`SOBBH_EIGEN_ADAPT_VISITS` | `50`<br>*whole number* | Use the last so many visits to a source for it. |
| `MBH_EIGEN_ADAPT_MIN_VISITS`<br>`EMRI_EIGEN_ADAPT_MIN_VISITS`<br>`SOBBH_EIGEN_ADAPT_MIN_VISITS` | `10`<br>*whole number* | Begin with it after so many visits. |
| `MBH_EIGEN_ADAPT_MAX_FACTOR`<br>`EMRI_EIGEN_ADAPT_MAX_FACTOR`<br>`SOBBH_EIGEN_ADAPT_MAX_FACTOR`<br>in Python: `.eigen_adapt_max_factor` | `100`<br>*number* | A step gets at most this much longer than the information matrix says. 0: no limit. |
| `MBH_EIGEN_AXIS_ACC_LOG`<br>`EMRI_EIGEN_AXIS_ACC_LOG`<br>`SOBBH_EIGEN_AXIS_ACC_LOG`<br>in Python: `.eigen_axis_acc_log` | yes<br>*yes or no* | Log the accepted share for each axis. *Other defaults:* in an operator that you make yourself no. |
| `MBH_EIGEN_AXIS_ACC_TUNE`<br>`EMRI_EIGEN_AXIS_ACC_TUNE`<br>`SOBBH_EIGEN_AXIS_ACC_TUNE`<br>in Python: `.eigen_axis_acc_tune` | yes<br>*yes or no* | Change the length of the steps along an axis when its accepted share is too low or too high. *Other defaults:* in an operator that you make yourself no. |
| `MBH_EIGEN_AXIS_ACC_MIN`<br>`EMRI_EIGEN_AXIS_ACC_MIN`<br>`SOBBH_EIGEN_AXIS_ACC_MIN`<br>in Python: `.eigen_axis_acc_min` | `0.1`<br>*number* | Too low is below this. |
| `MBH_EIGEN_AXIS_ACC_MAX`<br>`EMRI_EIGEN_AXIS_ACC_MAX`<br>`SOBBH_EIGEN_AXIS_ACC_MAX`<br>in Python: `.eigen_axis_acc_max` | `0.5`<br>*number* | Too high is above this. |
| `MBH_EIGEN_AXIS_ACC_FACTOR`<br>`EMRI_EIGEN_AXIS_ACC_FACTOR`<br>`SOBBH_EIGEN_AXIS_ACC_FACTOR`<br>in Python: `.eigen_axis_acc_factor` | `2`<br>*number* | The length is changed by this factor. |
| `MBH_DE_JUMP_MIX`<br>`EMRI_DE_JUMP_MIX`<br>`SOBBH_DE_JUMP_MIX`<br>in Python: `.de_jump_mix` | MBH `0.1`<br>EMRI `0.2`<br>SOBBH `0.2`<br>*number* | Share of the steps that go along the difference of two other walkers. |
| `MBH_DE_JUMP_MODE_FRAC`<br>`EMRI_DE_JUMP_MODE_FRAC`<br>`SOBBH_DE_JUMP_MODE_FRAC`<br>in Python: `.de_jump_mode_frac` | `0.5`<br>*number* | Share of these that have the full length of the difference, to get from one maximum to another. |
| `MBH_LADDER_TMAX`<br>`EMRI_LADDER_TMAX`<br>`SOBBH_LADDER_TMAX`<br>in Python: `.ladder_tmax` | MBH `10`<br>EMRI `625`<br>SOBBH `6`<br>*number* | Highest temperature. *Other defaults:* in an operator that you make yourself not set. |
| `MBH_LADDER_TOP_SNR`<br>`EMRI_LADDER_TOP_SNR`<br>`SOBBH_LADDER_TOP_SNR`<br>in Python: `.ladder_top_snr` | `0`<br>*a number, yes or no* | Above 0: each source gets a highest temperature of its own, (its SNR / this number) squared. Yes means 2. |
| `MBH_LADDER_TMAX_MIN`<br>`EMRI_LADDER_TMAX_MIN`<br>`SOBBH_LADDER_TMAX_MIN`<br>in Python: `.ladder_tmax_min` | `4`<br>*number* | With `LADDER_TOP_SNR`: a highest temperature is at least this. |
| `MBH_LADDER_TOP_SNR_REFRESH`<br>`EMRI_LADDER_TOP_SNR_REFRESH`<br>`SOBBH_LADDER_TOP_SNR_REFRESH`<br>in Python: `.ladder_top_snr_refresh` | `0`<br>*whole number* | With `LADDER_TOP_SNR`: take the SNR of the chain again after so many calls. 0: never. |
| `MBH_LADDER_TOP_SNR_REFRESH_PE`<br>`EMRI_LADDER_TOP_SNR_REFRESH_PE`<br>`SOBBH_LADDER_TOP_SNR_REFRESH_PE`<br>in Python: `.ladder_top_snr_refresh_pe` | no<br>*yes or no* | Do that also while posterior samples are taken. They are then not exact. |
| `MBH_LADDER_RESET_ON_RESUME`<br>`EMRI_LADDER_RESET_ON_RESUME`<br>`SOBBH_LADDER_RESET_ON_RESUME`<br>in Python: `.ladder_reset_on_resume` | no<br>*yes or no* | When a run is continued, take the temperatures of the settings and not those of the store. |
| `MBH_LADDER_REANCHOR_NATS`<br>`EMRI_LADDER_REANCHOR_NATS`<br>`SOBBH_LADDER_REANCHOR_NATS`<br>in Python: `.ladder_reanchor_nats` | MBH `0`<br>EMRI `100`<br>SOBBH `60`<br>*number* | A temperature whose log-likelihood is this far below that of the cold chain, more than its temperature explains, starts again from the cold chain. 0: never. *Other defaults:* in an operator that you make yourself `200`. |
| `MBH_COLD_TO_HOT_EVERY`<br>`EMRI_COLD_TO_HOT_EVERY`<br>`SOBBH_COLD_TO_HOT_EVERY` | `125`<br>*whole number* | In a search, the cold chain is copied to the hottest temperature after so many steps of a source. 0: never. |
| `MBH_PERMUTE_EVERY`<br>`EMRI_PERMUTE_EVERY`<br>`SOBBH_PERMUTE_EVERY` | not set<br>*whole number* | Exchange temperatures between different walkers at every so many-th call of the operator. 0: only within a walker. Not set: as the operator says. |
| `ADDREMOVE_PERMUTE_EVERY` | not set<br>*whole number* | The same for black holes, EMRIs and stellar-mass binaries together. |
| `EIGEN_TABLES_PERSIST` | yes<br>*yes or no* | Keep the lengths of the steps in a file beside the store, for a run that is continued. |
| `PE_INMODEL_REPEATS` | not set<br>*whole number* | Staged run, last stage: steps in each iteration for the branches in `PE_INMODEL_REPEATS_BRANCHES`. Not set: as in the searches. |
| `PE_INMODEL_REPEATS_BRANCHES` | `gb,vgb,sobbh,mbh,psd,galfor`<br>*names, as gb,vgb* | The branches for `PE_INMODEL_REPEATS`. |

## Where the walkers start

Read in `globalfit/run.py`, `globalfit/staged/compose.py`, `globalfit/stock/erebor/source_runtime.py`, `globalfit/stock/erebor/variants/gb_no_fg.py`.

| Variable | Default | What it does |
|---|---|---|
| `MBH_START_FACTOR`<br>`EMRI_START_FACTOR`<br>`SOBBH_START_FACTOR`<br>`GB_START_FACTOR`<br>`VGB_START_FACTOR` | MBH `1e-05`<br>EMRI `1e-05`<br>SOBBH `1e-05`<br>GB `0.0001`<br>VGB `1e-05`<br>*number* | Scatter of the walkers around the true values at the start, as a share of each value. 0: all at the true values. |
| `SOURCE_WARM_START_STORE`<br>in Python: `.source_warm_start_store` | not set<br>*text* | Store of an earlier run. Black holes, EMRIs and stellar-mass binaries that it has start at its last samples. |
| `SOURCE_WARM_START_SNR_MIN`<br>in Python: `.source_warm_start_snr_min` | `10`<br>*number* | Only sources with more SNR than this. |
| `SOURCE_WARM_START_SNR_UNKNOWN`<br>in Python: `.source_warm_start_snr_unknown` | `refuse`<br>*text* | When the earlier store has no SNR for a source: `refuse` stops, `truth` starts at the catalogue, `warm` at the samples. |
| `MBH_SOURCE_WARM_START_IDS`<br>`EMRI_SOURCE_WARM_START_IDS`<br>`SOBBH_SOURCE_WARM_START_IDS`<br>in Python: `.source_warm_start_ids` | not set<br>*numbers, or none* | The catalogue numbers that the earlier run had for this branch. `none`: start at the catalogue. |

## Noise: search with groups of copies, and checks

Read in `diagnostic.py`, `globalfit/moves/psdmove.py`, `globalfit/stock/erebor/noise.py`.

| Variable | Default | What it does |
|---|---|---|
| `PSD_ENSEMBLE_SEARCH`<br>`GALFOR_ENSEMBLE_SEARCH`<br>in Python: `.ensemble_search` | no<br>*yes or no* | In a search, give each walker a small group of copies that take stretch moves among themselves. |
| `PSD_ENSEMBLE_REPEATS`<br>`GALFOR_ENSEMBLE_REPEATS`<br>in Python: `.ensemble_repeats` | `10`<br>*whole number* | Copies of each walker in such a group. |
| `PSD_ENSEMBLE_SPREAD_LO`<br>`GALFOR_ENSEMBLE_SPREAD_LO`<br>in Python: `.ensemble_spread_lo` | `1`<br>*number* | The copies are spread until their log-likelihoods differ by at least this. |
| `PSD_ENSEMBLE_SPREAD_HI`<br>`GALFOR_ENSEMBLE_SPREAD_HI`<br>in Python: `.ensemble_spread_hi` | `10`<br>*number* | And by at most this. |
| `PSD_ENSEMBLE_SCALE0`<br>`GALFOR_ENSEMBLE_SCALE0`<br>in Python: `.ensemble_scale0` | `0.001`<br>*number* | First try for the spread, as a share of the width of the prior. |
| `PSD_ENSEMBLE_SCALE_TRIES`<br>`GALFOR_ENSEMBLE_SCALE_TRIES`<br>in Python: `.ensemble_scale_tries` | `4`<br>*whole number* | How often the spread is corrected. |
| `PSD_BATCH` | `1`<br>*1 or 0* | Compute the noise of all walkers in one call. (*for debugging*) |
| `PSD_DEBUG_CHECKS` | `0`<br>*1 or 0* | Check every noise matrix for values that are not finite or not positive. Slow. (*for debugging*) |

## Noise: the coarse likelihood

Read in `globalfit/stock/erebor/fit.py`, `globalfit/stock/erebor/variants/all_sources.py`.

| Variable | Default | What it does |
|---|---|---|
| `COARSE_Q`<br>in Python: `fit.general.coarse_Q` | `1`<br>*whole number* | Average so many points in time for the likelihood of the noise. 1: no averaging. |
| `COARSE_USE_WS`<br>in Python: `fit.general.coarse_use_ws` | yes<br>*yes or no* | Count the degrees of freedom of an average after Welch and Satterthwaite. 0: the number of points. |
| `COARSE_FIDUCIAL`<br>in Python: `fit.general.coarse_fiducial` | `injection`<br>*text* | Noise at which the degrees of freedom are counted: `injection` or `initial`. |
| `COARSE_GPU_MODE`<br>in Python: `fit.general.coarse_gpu_mode` | `off`<br>*text* | The same in a fit with sources: `off`, `auto`, `search_approx` (searches only) or `delayed_acceptance` (the only one that is right for posterior samples). |
| `COARSE_GPU_BATCH_BYTES`<br>in Python: `fit.general.coarse_gpu_batch_bytes` | `268435456`<br>*whole number* | Memory for one batch of it, in bytes. (*for the cluster*) |
| `COARSE_GPU_DEBUG`<br>in Python: `fit.general.coarse_gpu_debug` | no<br>*yes or no* | Check it against the full likelihood. (*for debugging*) |

## Massive black holes

Read in `globalfit/moves/addremovemove.py`, `globalfit/moves/mbhbatchedmove.py`, `globalfit/stock/erebor/mbh.py`, `globalfit/stock/erebor/source_runtime.py`.

| Variable | Default | What it does |
|---|---|---|
| `USE_TDIONFLY`<br>in Python: `.use_tdionfly` | no<br>*yes or no* | Response of the waveforms of black holes computed on the fly, not with the older code. *Other defaults:* for stellar-mass binaries yes. |
| `MBH_LIKELIHOOD`<br>in Python: `fit.mbh.likelihood` | `auto`<br>*text* | `batched`: a window around the merger, many at once. `full`: all data, one after the other. `auto`: `batched` where it is possible. |
| `MBH_BATCH_MAX_SIZE`<br>in Python: `fit.mbh.batch_max_size` | `8`<br>*whole number* | Waveforms in one batch. (*for the cluster*) |
| `MBH_RESPONSE_ORDER`<br>in Python: `fit.mbh.response_order` | `8`<br>*whole number* | Order of the interpolation in the response. |
| `MBH_WINDOW_BEFORE_DAYS`<br>in Python: `fit.mbh.window_before_days` | `90`<br>*number* | The window begins so many days before the merger. |
| `MBH_WINDOW_AFTER_DAYS`<br>in Python: `fit.mbh.window_after_days` | `10`<br>*number* | And ends so many days after it. |
| `MBH_WINDOW_PAD_DAYS`<br>in Python: `fit.mbh.window_pad_days` | `4`<br>*number* | Days at each end of it that are computed and thrown away. |
| `MBH_WINDOW_MARGIN_DAYS`<br>in Python: `fit.mbh.window_margin_days` | `1`<br>*number* | Days around the part that is used. |
| `MBH_WINDOW_DECIMATE`<br>in Python: `fit.mbh.window_decimate` | not set<br>*whole number* | Compute the window with every so many-th point in time. Not set: 2 for data with 2.5 s between two points, else 1. |
| `MBH_WAVEFORM_DURATION`<br>in Python: `fit.mbh.waveform_duration` | `2629845.8136287997`<br>*seconds, or none* | Length of the waveforms for `full`. `none`: as long as the data. |
| `MBH_MERGER_TIME_BUFFER`<br>in Python: `fit.mbh.mbh_merger_time_buffer` | `1209600`<br>*number* | Also fit black holes that merge up to so many seconds after the end of the data. |
| `MBH_PROPOSAL_FRAME`<br>in Python: `fit.mbh.proposal_frame` | `lisa`<br>*text* | Take the steps in the coordinates of LISA (`lisa`) or in those that are sampled (`sampling`). *Other defaults:* in an operator that you make yourself `sampling`. |
| `MBH_SKY_MOVE_BOTH_WEIGHT`<br>in Python: `fit.mbh.sky_move_both_weight` | `0.02`<br>*number* | Share of the steps that hop to another of the eight similar sky positions. |
| `MBH_SKY_MOVE_LAT_WEIGHT`<br>in Python: `fit.mbh.sky_move_lat_weight` | `0.04`<br>*number* | Share of the hops to the other side of the plane of LISA. |
| `MBH_SKY_MOVE_LONG_WEIGHT`<br>in Python: `fit.mbh.sky_move_long_weight` | `0.02`<br>*number* | Share of the hops by 0, 90, 180 or 270 degrees in this plane. |
| `MBH_REJECT_OUTSIDE_BOX` | `1`<br>*1 or 0* | Refuse a step whose merger is outside the window that is computed. 0: score what is left of it. (*for debugging*) |
| `MBH_BATCHED_FILL` | `1`<br>*1 or 0* | Also add and subtract the templates in batches. (*for debugging*) |

## EMRIs

Read in `globalfit/stock/erebor/emri.py`, `globalfit/stock/erebor/source_runtime.py`, `sources/emri/wdm_direct.py`.

| Variable | Default | What it does |
|---|---|---|
| `EMRI_EPS`<br>in Python: `fit.emri.eps` | `1e-05`<br>*number* | Modes of the waveform that are weaker than this are left out. Larger is faster and less exact. |
| `EMRI_LIKELIHOOD`<br>in Python: `fit.emri.likelihood` | `auto`<br>*text* | `direct`: templates straight on the wavelet grid. `full`: through the time domain. `auto`: `direct` where it is possible. |
| `EMRI_BATCH_MAX_SIZE`<br>in Python: `fit.emri.batch_max_size` | `8`<br>*whole number* | Templates in one batch. (*for the cluster*) |
| `EMRI_TRAJ_WORKERS`<br>in Python: `fit.emri.traj_workers` | `0`<br>*whole number* | Extra processes that compute the orbits. 0: none. (*for the cluster*) |
| `EMRI_DIRECT_TABLE`<br>in Python: `fit.emri.direct_table` | not set<br>*text* | File with the table of wavelets for `direct`. Not set: one in the folder of the run, or one that all your runs share, made when it is missing. (*for the cluster*) |
| `EMRI_DIRECT_RESPONSE`<br>in Python: `fit.emri.direct_response` | `dense`<br>*text* | Response for `direct`: `dense` or `spline`. |
| `EMRI_DIRECT_RESPONSE_GRID` | `sparse`<br>*text* | Where the `dense` response is computed: `sparse`, at the points of the orbit, or `pixels`, at every point of the grid. |
| `EMRI_DIRECT_SPARSE_DT` | `43200`<br>*number* | For `sparse`: at most so many seconds between two points. |
| `EMRI_DIRECT_NUM_M_LAYERS` | `2`<br>*whole number* | Layers in frequency on each side of a mode that get a part of it. |
| `EMRI_DIRECT_PLUNGE_TAPER_S` | `120`<br>*number* | Length of the taper at the plunge, in seconds. |
| `EMRI_DIRECT_HANDOFF_BOUND` | `1`<br>*1 or 0* | Find out quickly, by a bound, whether any mode reaches the last part, where the plunge needs a finer grid. 0: always compute every mode for that. (*for debugging*) |
| `EMRI_DIRECT_LOOKUP` | `kernel`<br>*text* | Use the table with compiled code (`kernel`) or with Python (`python`). (*for debugging*) |
| `EMRI_DIRECT_LOOKUP_CHUNK` | `2000000`<br>*whole number* | For `python`: pixels in one batch. (*for the cluster*) |
| `EMRI_DIRECT_MODE_BLOCK_ELEMS` | `20000000`<br>*number* | For `python`: numbers in one array. (*for the cluster*) |
| `EMRI_DIRECT_TAIL_BLOCK_ELEMS` | `20000000`<br>*number* | Numbers in one array for the last orbits. (*for the cluster*) |
| `EMRI_TRACER` | `analytic`<br>*text* | How the frequency of a mode is taken from its phase: `analytic`, or `stencil` with differences. (*for debugging*) |
| `EMRI_TRACER_H_FDOT` | `300`<br>*number* | For `stencil`: the step in seconds. (*for debugging*) |
| `EMRI_TRACER_MAX_ELEMS` | `60000000`<br>*number* | Numbers in one array of this step. (*for debugging*) |

## Stellar-mass binary black holes

Read in `chunked_het.py`, `globalfit/moves/addremovemove.py`, `globalfit/moves/sobbhspecialmove.py`, `globalfit/stock/erebor/source_runtime.py`.

| Variable | Default | What it does |
|---|---|---|
| `SOBBH_LIKELIHOOD`<br>in Python: `fit.sobbh.likelihood` | `lookup`<br>*text* | `lookup`: templates from a table of wavelets. `chunked`: with a heterodyne in pieces. `full`: through the time domain. |
| `SOBBH_LOOKUP_TABLE_PATH`<br>in Python: `fit.sobbh.lookup_table_path` | empty<br>*text* | File with the table. Empty: one in the folder of the run, or one that all your runs share, made when it is missing. (*for the cluster*) |
| `SOBBH_LOOKUP_NUM_M_LAYERS`<br>in Python: `fit.sobbh.lookup_num_m_layers` | `2`<br>*whole number* | `lookup`: layers in frequency on each side of the signal. |
| `SOBBH_LOOKUP_EVAL_DT`<br>in Python: `fit.sobbh.lookup_eval_dt` | `43200`<br>*number* | `lookup`: seconds between two points of the response. |
| `SOBBH_LOOKUP_INTERP`<br>in Python: `fit.sobbh.lookup_interp` | `spline`<br>*text* | `lookup`: interpolation in the table, `spline`, `cubic` or `linear`. |
| `SOBBH_LOOKUP_ROW_BATCH`<br>in Python: `fit.sobbh.lookup_row_batch` | `32`<br>*whole number* | `lookup`: templates in one batch. (*for the cluster*) |
| `SOBBH_LOOKUP_KERNEL`<br>in Python: `fit.sobbh.lookup_kernel` | `auto`<br>*text* | `lookup`: with compiled code (`kernel`), with Python (`python`), or what is there (`auto`). (*for debugging*) |
| `SOBBH_NT_SUB`<br>in Python: `fit.sobbh.nt_sub` | `32`<br>*whole number* | `chunked`: points in time of a piece. 0: from the length of the data. |
| `SOBBH_SWEEP_MAX_LAYERS`<br>in Python: `fit.sobbh.sweep_max_layers` | `3.5`<br>*number* | `chunked`: layers in frequency that the signal may cross within a piece. |
| `SOBBH_N_SPARSE`<br>in Python: `fit.sobbh.n_sparse` | `256`<br>*whole number* | `chunked`: points of the heterodyne in a piece. |
| `SOBBH_N_PAD`<br>in Python: `fit.sobbh.n_pad` | `4`<br>*whole number* | `chunked`: points that the pieces overlap. |
| `SOBBH_M_BAND_HALF_WIDTH`<br>in Python: `fit.sobbh.m_band_half_width` | `3`<br>*whole number* | `chunked`: layers on each side of the signal that count in the likelihood. |
| `SOBBH_FILL_M_BAND_HALF_WIDTH`<br>in Python: `fit.sobbh.fill_m_band_half_width` | `8`<br>*whole number* | `chunked`: layers on each side that are written when a template is added or subtracted. |
| `SOBBH_CHUNKED_FILL` | `1`<br>*1 or 0* | `chunked`: also add and subtract templates this way. 0: through the time domain, half a minute each. (*for debugging*) |
| `SOBBH_GEOM_CACHE` | `1`<br>*1 or 0* | `chunked`: keep the grid on the GPU between two calls. (*for debugging*) |
| `SOBBH_SINGLE_CALL` | `1`<br>*1 or 0* | Score all walkers in one call and not in two halves. Not for the stretch move. In spite of its name it also holds for black holes and EMRIs. (*for debugging*) |
| `SOBBH_TAYLOR_T3_PATH` | not set<br>*text* | File of the waveform with its eccentric terms. Not set: the one in BBHx. Read by bbhx. (*for debugging*) |

## Galactic binaries: sources, band and priors

Read in `globalfit/moves/gb/bands.py`, `globalfit/moves/gb/move.py`, `globalfit/moves/gb/steps.py`, `globalfit/recipe.py`, `globalfit/staged/settings.py`, `globalfit/stock/erebor/gb.py`, `globalfit/stock/erebor/variants/all_sources.py`, `globalfit/stock/erebor/variants/gb_no_fg.py`.

| Variable | Default | What it does |
|---|---|---|
| `GB_MODE`<br>in Python: `fit.gb.mode` | `pe`<br>*text* | `pe`: posterior samples, starting at the catalogue. `search`: start without any source. *Other defaults:* in the staged run `search`. |
| `VGB_MODE` | `pe`<br>*text* | `search` gives the verification binaries the numbers of steps of a search. No ready-made fit does that. (*for debugging*) |
| `GB_START`<br>in Python: `fit.gb.start` | `truth`<br>*text* | For `pe`: start at the `truth`, or at draws from the `prior`. |
| `GB_MIN_FREQ`<br>in Python: `fit.gb.min_freq` | `0.00055`<br>*number* | Lower end of the band in which binaries are sampled, in Hz. *Other defaults:* in `gb_no_fg` `0.00736`. |
| `GB_MAX_FREQ`<br>in Python: `fit.gb.max_freq` | `0.022`<br>*number* | Upper end of it. *Other defaults:* in `gb_no_fg` `0.00778`. |
| `GB_CENTER_FREQ`<br>in Python: `fit.gb.center_freq` | not set<br>*number* | Another way to give the band: its centre in Hz, with `GB_N_LAYERS`. It wins over `GB_MIN_FREQ` and `GB_MAX_FREQ`. |
| `GB_N_LAYERS`<br>in Python: `fit.gb.n_layers` | not set<br>*whole number* | Width of the band around `GB_CENTER_FREQ`, in layers of the wavelet grid. |
| `GB_HIGHEST_FREQUENCIES`<br>in Python: `fit.gb.highest_frequencies` | not set<br>*whole number* | A third way: centre it on the binary with the N-th highest frequency of the catalogue. |
| `DATA_BAND_LAYERS`<br>in Python: `fit.gb.data_band_layers` | not set<br>*whole number* | Keep only so many layers of the data on each side of the band of the binaries, to save memory. Not in `all_sources`. |
| `GB_DOMAIN` | `wdm`<br>*text* | `wdm`: the wavelet grid. `fd`: the frequency domain. |
| `GB_FD_BANDWIDTH`<br>in Python: `fit.gb.fd_bandwidth` | not set<br>*number* | For `fd`: width of the band in Hz. |
| `GB_SUBTRACT_NEIGHBORS`<br>in Python: `fit.gb.subtract_neighbors` | no<br>*yes or no* | Take binaries of the catalogue just outside the band out of the data. |
| `GB_SUBTRACT_OUT_OF_BAND`<br>in Python: `fit.gb.subtract_out_of_band` | no<br>*yes or no* | Take every binary of the catalogue outside the band out of the data. |
| `GB_SUBTRACT_BUFFER_LAYERS` | `8`<br>*whole number* | Layers beyond the data in which such binaries are taken out too, because their signals reach into it. |
| `GB_NLEAVES_MAX`<br>in Python: `fit.gb.nleaves_max` | not set<br>*whole number* | Places for binaries in each walker. Not set: twice the number in the catalogue, at most `GB_NLEAVES_MAX_CAP`. |
| `GB_NLEAVES_MAX_CAP`<br>in Python: `fit.gb.nleaves_max_cap` | `20000`<br>*whole number* | See `GB_NLEAVES_MAX`. |
| `GB_USE_CHIRP_MASS`<br>in Python: `fit.gb.use_chirp_mass` | yes<br>*yes or no* | Sample the chirp mass and not the frequency derivative. |
| `GB_USE_ASTROPHYSICAL_F0_MC_PRIOR`<br>in Python: `fit.gb.use_astrophysical_f0_mc_prior` | yes<br>*yes or no* | Prior of frequency and chirp mass from a model of the Galaxy. No: both uniform. |
| `GB_FDOT_ASTRO_RATIO_MAX`<br>in Python: `fit.gb.fdot_astro_ratio_max` | `5`<br>*number* | The frequency derivative may differ from that of gravitational waves alone by this factor: fdot = fdot_gw (1 + r), with r between minus and plus this. |
| `GB_TWO_GROUP_PRIOR`<br>in Python: `fit.gb.two_group_prior` | no<br>*yes or no* | One prior for frequency, chirp mass and r with two groups: detached binaries and binaries with mass transfer. |
| `GB_TWO_GROUP_STEP_FRACTION` | `0.2`<br>*number* | With it: share of the steps that go from one group to the other. |
| `GB_USE_GALAXY_PRIOR`<br>in Python: `fit.gb.use_galaxy_prior` | yes<br>*yes or no* | Prior of distance and sky position from a model of the Galaxy. No: uniform. |
| `GB_OPT_SNR_LIMIT` | `5`<br>*number* | Smallest optimal SNR of a binary. It belongs to the prior. *Other defaults:* in a search `8`. |
| `GB_OPT_SNR_LIMIT_SEARCH` | not set<br>*number* | The same for the operators of a search. Not set: `GB_OPT_SNR_LIMIT`, or 8. |
| `GB_OPT_SNR_LIMIT_PE` | not set<br>*number* | The same for the operators that take posterior samples. Not set: `GB_OPT_SNR_LIMIT`, or 5. |
| `GB_SNR_REJ_DETECTED` | `0`<br>*1 or 0* | Also refuse binaries whose SNR measured in the data is below the limit. |

## Galactic binaries: operators

Read in `globalfit/moves/gb/births.py`, `globalfit/moves/gb/fstat_births.py`, `globalfit/moves/gb/move.py`, `globalfit/moves/gb/optional/replace.py`, `globalfit/moves/gb/passes.py`, `globalfit/moves/globalfitmove.py`, `globalfit/recipe.py`, `globalfit/staged/compose.py`, `globalfit/staged/describe.py`, `globalfit/staged/settings.py`, `globalfit/stock/erebor/gb.py`, `globalfit/stock/erebor/variants/gb_no_fg.py`.

| Variable | Default | What it does |
|---|---|---|
| `GB_PE_MOVES_STRICT` | `0`<br>*1 or 0* | Operators with `pe` in their name take right posterior samples also in a fit in search mode. *Other defaults:* in the staged run `1`. |
| `GB_SEARCH_IN_MODEL`<br>in Python: `fit.gb.search_in_model` | yes<br>*yes or no* | In a search, an operator with steps only, before the one that removes binaries. |
| `GB_SEARCH_PRIOR_REMOVAL`<br>in Python: `fit.gb.search_prior_removal` | yes<br>*yes or no* | In a search, an operator that removes binaries. |
| `GB_SEARCH_PRIOR_REMOVAL_ONLY`<br>in Python: `fit.gb.search_prior_removal_only` | yes<br>*yes or no* | This operator only removes them. No: it also draws new ones from the prior. |
| `GB_SEARCH_RJ_REPLACE`<br>in Python: `fit.gb.search_rj_replace` | no<br>*yes or no* | In a search, an operator that puts a new binary in the place of an old one. |
| `GB_PE_RJ_REPLACE`<br>in Python: `fit.gb.pe_rj_replace` | no<br>*yes or no* | The same while posterior samples are taken. |
| `GB_RIDGE_GIBBS` | `1`<br>*1 or 0* | Steps along the line on which distance, chirp mass and frequency derivative change together and the signal stays the same. |
| `GB_RIDGE_GIBBS_LEAF_FRACTION` | `1`<br>*number* | Share of the binaries that it moves in each iteration. |
| `GB_RJ_FLIP_FRACTION`<br>`VGB_RJ_FLIP_FRACTION` | not set<br>*number* | Share of the places for binaries at which a birth or a death is tried in one round, for every operator. Not set: one of the next two. |
| `GB_SEARCH_RJ_FLIP_FRACTION` | `0.2`<br>*number* | The same for the operators of a search. |
| `GB_PE_RJ_FLIP_FRACTION` | `0.2`<br>*number* | The same for the operators that take posterior samples. |
| `GB_PE_RJ_DRAW_ONE` | `0`<br>*1 or 0* | While posterior samples are taken, draw one of the birth operators in each iteration. 0: all of them run. |
| `GB_PE_RJ_FSTAT_FRACTION` | `0.8`<br>*number* | With it: chance of births from the map of the F-statistic. |
| `GB_PE_RJ_WARM_FRACTION` | `0`<br>*number* | Chance of births from the warm start. |
| `GB_PE_RJ_PARA_FRACTION` | `0`<br>*number* | Chance of births from `GB_PARA_SEARCH`. What is left goes to births from the prior. |
| `GB_PE_RJ_FSTAT_RESIDUAL_SPLIT` | `0.5`<br>*number* | There are two such maps. Share of the one on the residual, without the binaries that are already there. The rest is the map of the whole Galaxy. |
| `GB_PE_EXTRINSIC_DRAW`<br>in Python: `fit.gb.pe_extrinsic_draw` | yes<br>*yes or no* | Births from the map draw phase, inclination and polarization around their best values. No: they take the best values, which is not exact. |
| `GB_PE_EXTRINSIC_SIGMA_GEOM` | `2`<br>*number* | Width of these draws, times 1/SNR. |
| `GB_PE_EXTRINSIC_FLOOR_EPS` | `0.05`<br>*number* | Share of them that is uniform. |
| `GB_RJ_PHASE_MAXIMIZE` | `0`<br>*1 or 0* | Births take the best phase. Only for a search. *Other defaults:* in a search with `gb_no_fg` `1`. |
| `GB_RJ_AMP_MAXIMIZE` | `0`<br>*1 or 0* | Births take the best amplitude. Only for a search. |
| `GB_PE_PHASE_MAXIMIZE` | `0`<br>*1 or 0* | Let births take the best phase while posterior samples are taken. The samples are then wrong. For tests. (*for debugging*) |
| `GB_RJ_FSTAT_DIST_BIRTH` | not set<br>*1 or 0* | Births draw the distance around the best one of the F-statistic, and not from the prior. Not set: each operator as it was built. |
| `GB_RJ_SNR_TRUNC_DIST` | `1`<br>*1 or 0* | With it: do not draw distances at which the SNR would be below the limit. |
| `GB_RJ_GROUPED_INMODEL` | `1`<br>*1 or 0* | Try all births and deaths of a round first, and then take steps with all binaries together. 0: in turns. |
| `GB_RJ_DIRECT_BATCH` | `1`<br>*1 or 0* | With it: in batches of a fixed size. 0: in rounds, until the steps have converged; the searches need that. |
| `GB_RJ_LIVE_CAP_PICK` | `1`<br>*1 or 0* | With a limit on the number of binaries: look at the limit again when a place is chosen. |
| `GB_RJ_SKIP_CAPPED` | `1`<br>*1 or 0* | With such a limit, and without `GB_RJ_LIVE_CAP_PICK`: try no birth where it is reached. |

## Galactic binaries: steps

Read in `globalfit/moves/gb/bands.py`, `globalfit/moves/gb/chol_cache.py`, `globalfit/moves/gb/in_model.py`, `globalfit/moves/gb/move.py`, `globalfit/moves/gb/optional/caps.py`, `globalfit/moves/gb/steps.py`, `globalfit/stock/erebor/variants/gb_no_fg.py`, `globalfit/stock/erebor/vgb.py`.

| Variable | Default | What it does |
|---|---|---|
| `GB_NUM_REPEAT_PROPOSALS`<br>`VGB_NUM_REPEAT_PROPOSALS`<br>in Python: `.num_repeat_proposals` | GB `25`<br>VGB `1`<br>*whole number* | Steps of each binary in one call of an operator. |
| `GB_INMODEL_REPEATS_NEWBORN`<br>`VGB_INMODEL_REPEATS_NEWBORN` | not set<br>*whole number* | Steps of a binary that was just born. Not set: 200 in a search, else `NUM_REPEAT_PROPOSALS`. |
| `GB_INMODEL_REPEATS_SURVIVOR`<br>`VGB_INMODEL_REPEATS_SURVIVOR` | not set<br>*whole number* | Steps of every other binary after the births and deaths. Not set: 25 in a search, else `NUM_REPEAT_PROPOSALS`. |
| `GB_INMODEL_PROPOSAL` | `observable`<br>*text* | `observable`: steps in what the data measure. `legacy`: steps in the sampled parameters. |
| `GB_INMODEL_OBSERVABLE_BASIS` | not set<br>*1 or 0* | An older way to say that: 1 is `observable`, 0 is `legacy`. It wins. |
| `VGB_INMODEL_PROPOSAL` | `observable`<br>*text* | The same for the verification binaries: `observable`, `eigen` (along the axes of the information matrix) or `stretch`. |
| `GB_INMODEL_OBSERVABLE_EIGEN`<br>`VGB_INMODEL_OBSERVABLE_EIGEN` | `axis`<br>*text* | For `observable`: `axis`, one axis of the information matrix in each step; `full`, all at once; `off`, each parameter with a width of its own. |
| `GB_INMODEL_OBSERVABLE_JUMP`<br>`VGB_INMODEL_OBSERVABLE_JUMP` | `1`<br>*number* | For `observable`: factor on the length of the steps. |
| `GB_INMODEL_OBSERVABLE_EIGEN_SMAX` | `10`<br>*number* | For `axis` and `full`: a step along an axis gets at most this much longer than the step without the information matrix. |
| `GB_INMODEL_OBSERVABLE_SHEAR` | `0.5`<br>*number* | For `observable`: the frequency is taken at this part of the observation; 0.5 is the middle. |
| `GB_INMODEL_OBSERVABLE_MC_STEP` | `0.05`<br>*number* | For `observable`: step of the chirp mass, as a share of its prior range. |
| `GB_INMODEL_OBSERVABLE_FIBER_WEIGHT` | `0`<br>*number* | For `observable`: share of the steps along the line on which the signal stays the same. 0: `GB_RIDGE_GIBBS` does that. |
| `GB_JUMP_FACTOR` | not set<br>*number* | For `legacy`: factor on the length of the steps. Not set: as the operator says. |
| `GB_STRETCH_PROBABILITY` | not set<br>*number* | Share of stretch moves among the steps. Not set: as the operator says. It also holds for the verification binaries. |
| `GB_INMODEL_EIGEN_AXIS` | `0`<br>*1 or 0* | For `legacy`: one axis of the information matrix in each step. |
| `GB_INFOMAT_PER_BLOCK`<br>in Python: `fit.gb.infomat_per_block` | yes<br>*yes or no* | Build the information matrix for the binaries of each batch. No: one table for all, from the cold chain. *Other defaults:* in an operator that you make yourself no. |
| `GB_CHOL_CACHE`<br>in Python: `fit.gb.chol_cache` | yes<br>*yes or no* | Keep the information matrix of a binary from one call to the next. *Other defaults:* in an operator that you make yourself no. |
| `GB_CHOL_CACHE_EVERY` | `40`<br>*whole number* | With it: build all matrices again after so many calls. |
| `GB_CHOL_CACHE_TOL` | `5`<br>*number* | With it: a binary without a number is found again by its parameters, when they are within so many widths. |
| `GB_CHOL_CACHE_WINDOW` | `32`<br>*whole number* | With it: how many neighbours in frequency are looked at for that. |
| `GB_CHOL_CACHE_BATCH` | `4096`<br>*whole number* | With it: matrices in one batch. (*for the cluster*) |
| `GB_CHOL_CACHE_UID` | `1`<br>*1 or 0* | With it: every binary has a number, by which it is found again. (*for debugging*) |
| `GB_DOPPLER_JUMP_EVERY` | `0`<br>*whole number* | In a search: one in so many steps jumps to another sky position with the same Doppler shift. 0: never. |
| `GB_DOPPLER_SKY_SCALE` | `0.5`<br>*number* | With it: length of these jumps, in radians. |
| `GB_BAND_WINDOW_STRICT` | `1`<br>*1 or 0* | A step stays in the sub-band of its binary. 0: the older code, with an error of units, where it could go almost anywhere. (*for debugging*) |
| `GB_INMODEL_POOL_AT_CAP` | `1`<br>*1 or 0* | With a limit on the number of binaries: binaries where it is reached take steps too. |
| `GB_INMODEL_ACCEPT_KERNEL` | `0`<br>*1 or 0* | Accept or refuse the steps in compiled code. (*for debugging*) |

## Galactic binaries: steps until convergence, for the searches

Read in `globalfit/moves/gb/in_model.py`, `globalfit/moves/gb/move.py`.

| Variable | Default | What it does |
|---|---|---|
| `GB_INMODEL_CONVERGE`<br>`VGB_INMODEL_CONVERGE` | `off`<br>*text* | `on`: a binary takes steps until its log-likelihood no longer rises. `observe`: only log it. `off`: the fixed number of steps. |
| `GB_INMODEL_CONVERGE_CLASSES`<br>`VGB_INMODEL_CONVERGE_CLASSES` | `newborn`<br>*names* | Which binaries: `newborn`, or `newborn,mature` for all. |
| `GB_INMODEL_CONVERGE_ITERS`<br>`VGB_INMODEL_CONVERGE_ITERS` | `100`<br>*whole number* | Converged: it did not rise by `_DLL` in so many steps. |
| `GB_INMODEL_CONVERGE_ITERS_SURVIVOR`<br>`VGB_INMODEL_CONVERGE_ITERS_SURVIVOR` | `0`<br>*whole number* | The same for `mature`. 0: as `_ITERS`. |
| `GB_INMODEL_CONVERGE_DLL`<br>`VGB_INMODEL_CONVERGE_DLL` | not set<br>*number* | How much it has to rise to go on. Not set: half of `GB_LEAF_CAP_NDIM`, which is 4. |
| `GB_INMODEL_CONVERGE_DLL_SCALE_WITH_WINDOW`<br>`VGB_INMODEL_CONVERGE_DLL_SCALE_WITH_WINDOW` | `0`<br>*1 or 0* | Scale it with the number of steps. |
| `INMODEL_CONVERGE_DLL_SCALE_WITH_WINDOW` | `0`<br>*1 or 0* | The same for all branches. |
| `GB_INMODEL_CONVERGE_MAX`<br>`VGB_INMODEL_CONVERGE_MAX` | `0`<br>*whole number* | At most so many steps. 0: four times the fixed number. |
| `GB_INMODEL_CONVERGE_STOP_FRAC`<br>`VGB_INMODEL_CONVERGE_STOP_FRAC` | `0.5`<br>*number* | A batch ends when this share of its sub-bands has converged. |
| `GB_INMODEL_CONVERGE_GATE_FRAC`<br>`VGB_INMODEL_CONVERGE_GATE_FRAC` | `0.5`<br>*number* | A sub-band has converged when this share of its temperatures has, from the coldest on. |
| `GB_INMODEL_CONVERGE_GATE_RUNGS`<br>`VGB_INMODEL_CONVERGE_GATE_RUNGS` | not set<br>*whole number* | The same as a number of temperatures. It wins. |
| `GB_INMODEL_CONVERGE_REFILL`<br>`VGB_INMODEL_CONVERGE_REFILL` | yes<br>*yes or no* | Put waiting binaries in the places of those that have converged. |
| `GB_INMODEL_POST_GATE_NEWBORN`<br>`VGB_INMODEL_POST_GATE_NEWBORN` | `100`<br>*whole number* | After that, the other temperatures take so many more steps. |
| `GB_INMODEL_POST_GATE_SURVIVOR`<br>`VGB_INMODEL_POST_GATE_SURVIVOR` | `0`<br>*whole number* | The same for binaries that were not just born. |
| `GB_INMODEL_GROUP`<br>`VGB_INMODEL_GROUP` | no<br>*yes or no* | Repeat an operator with steps only until each walker has converged in each sub-band. |
| `GB_INMODEL_GROUP_ITERS`<br>`VGB_INMODEL_GROUP_ITERS` | `3`<br>*whole number* | Converged: no rise by `_DLL` in so many rounds. |
| `GB_INMODEL_GROUP_DLL`<br>`VGB_INMODEL_GROUP_DLL` | not set<br>*number* | How much it has to rise to go on. Not set: as for a single binary. |
| `GB_INMODEL_GROUP_MAX_PASSES`<br>`VGB_INMODEL_GROUP_MAX_PASSES` | `20`<br>*whole number* | At most so many rounds. |
| `GB_INMODEL_GROUP_SCALE`<br>`VGB_INMODEL_GROUP_SCALE` | `flat`<br>*text* | `flat`: the same `_DLL` everywhere. `per_source`: times the number of binaries. |

## Galactic binaries: exchange between temperatures

Read in `globalfit/moves/gb/in_model.py`, `globalfit/moves/gb/move.py`, `globalfit/moves/gb/propose.py`, `globalfit/moves/gb/tempering.py`, `globalfit/moves/gb/workspace.py`, `globalfit/recipe.py`, `globalfit/stock/erebor/gb.py`.

| Variable | Default | What it does |
|---|---|---|
| `GB_LADDER_RATIO` | `1.2`<br>*number* | Ratio of two neighbouring temperatures in a block `GBSettings` that is set up by itself. The ready-made fits do not use it. |
| `GB_TEMPER_EVERY_PROPOSES` | `1`<br>*whole number* | Exchange temperatures after every so many-th call of an operator that takes posterior samples. |
| `GB_TEMPER_ALL_MOVES` | `1`<br>*1 or 0* | In a search, exchange in all operators with births and deaths, not in one of them. |
| `GB_TEMPER_ON_REMOVAL` | `1`<br>*1 or 0* | Without `GB_TEMPER_ALL_MOVES`: exchange in the operator that removes binaries, which is the last one. |
| `GB_RUN_FANCY_TEMPERING`<br>`VGB_RUN_FANCY_TEMPERING` | not set<br>*1 or 0* | 0: no exchange between different walkers. Not set: as the operator says. |
| `GB_TEMPER_VERTICAL`<br>`VGB_TEMPER_VERTICAL` | no<br>*yes or no* | Also exchange within a walker, after each step. |
| `GB_TEMPER_CELL_ORDER`<br>`VGB_TEMPER_CELL_ORDER` | `band`<br>*text* | With it: put the temperatures of a sub-band next to each other in the memory (`band`), so that they can be exchanged, or those with most binaries first (`count`). (*for debugging*) |
| `GB_VERTICAL_ADAPT_LADDER`<br>`VGB_VERTICAL_ADAPT_LADDER` | `auto`<br>*auto, 1 or 0* | Adapt the temperatures with the exchange within a walker. `auto`: when there is no other exchange. |
| `GB_TEMPER_VERT_ADAPT_EVERY` | `1`<br>*whole number* | With it: adapt after so many batches. 0: never within a call. |
| `GB_TEMPER_ALL_RUNGS` | no<br>*yes or no* | With `GB_TEMPER_VERTICAL`: exchange all temperatures of a sub-band, and not only those that took a step. |
| `GB_TEMPER_VERTICAL_AT_REFIT` | no<br>*yes or no* | With `GB_TEMPER_VERTICAL`: exchange only in steps in which the reference of the heterodyne is renewed. |
| `GB_VERT_EXACT_PRICE` | no<br>*yes or no* | With `GB_TEMPER_VERTICAL`: compute the likelihood of each exchange without the heterodyne. |
| `GB_TEMPER_SKIP_SHUTOFF_BANDS` | `0`<br>*1 or 0* | No exchange in sub-bands that a search has closed. |
| `GB_TEMPER_SKIP_EMPTY` | `1`<br>*1 or 0* | Do not load sub-bands without binaries for the exchange. (*for debugging*) |
| `GB_TEMPER_COMPACT_ROWS` | `0`<br>*1 or 0* | Leave them out of the batches. Faster, same result. (*for the cluster*) |
| `GB_TEMPER_CENSUS_HOIST` | `0`<br>*1 or 0* | Count the binaries once and not for every batch. Faster, same result. (*for the cluster*) |
| `GB_TEMPER_BATCH_PERMS` | `0`<br>*1 or 0* | Draw the order of the walkers for all sub-bands at once. Faster, with other random numbers. (*for the cluster*) |
| `GB_TEMPER_PRELOAD_CELLS` | `1200`<br>*whole number* | Sub-bands, times temperatures, in one batch. (*for the cluster*) |

## Galactic binaries: sub-bands

Read in `globalfit/moves/gb/bands.py`, `globalfit/moves/gb/workspace.py`, `globalfit/stock/erebor/gb.py`, `globalfit/stock/erebor/vgb.py`.

| Variable | Default | What it does |
|---|---|---|
| `GB_SUBBAND_DIVISOR`<br>in Python: `fit.gb.subband_divisor` | `8`<br>*whole number* | Sub-bands in each layer of the wavelet grid. |
| `GB_BAND_EDGES_MODE`<br>in Python: `fit.gb.band_edges_mode` | `uniform`<br>*text* | `uniform`: sub-bands of the same width. `get_n`: each as narrow as the signals allow. |
| `GB_BAND_TARGET_COUNT`<br>in Python: `fit.gb.band_target_count` | `0`<br>*whole number* | For `get_n`: join sub-bands until there are about so many. 0: do not. |
| `GB_BAND_MIN_LAYERS`<br>in Python: `fit.gb.band_min_layers` | not set<br>*number* | Has no effect any more. |
| `GB_BAND_UNIT_STRIDE`<br>`VGB_BAND_UNIT_STRIDE`<br>in Python: `.band_unit_stride` | GB `9`<br>VGB not set<br>*whole number* | Every so many-th sub-band is worked on at the same time. Their signals must not overlap. Verification binaries, not set: as `GB_BAND_UNIT_STRIDE`, or 2 for `VGB_BAND_EDGES_MODE=preset`. |
| `GB_BAND_UNIT_START_PER_WALKER`<br>`VGB_BAND_UNIT_START_PER_WALKER` | no<br>*yes or no* | Each walker begins with other sub-bands. |
| `GB_BAND_UNIT_DIR_PER_WALKER`<br>`VGB_BAND_UNIT_DIR_PER_WALKER` | no<br>*yes or no* | Each walker goes up or down through them, at random. |
| `GB_ORTHO_SEP_FACTOR` | `1`<br>*number* | Distance that is asked for between the signals of two sub-bands that are worked on together, times their width. |
| `GB_N_SUBBANDS`<br>in Python: `fit.gb.n_subbands` | `1024`<br>*whole number* | Sub-bands, times walkers and temperatures, in the memory of the GPU at once. More is faster and needs more memory. (*for the cluster*) |
| `GB_WDM_BAND_SLAB_LAYERS`<br>in Python: `fit.gb.wdm_band_slab_layers` | `0`<br>*whole number* | Layers of data that are kept for each of them. 0: as many as needed. (*for the cluster*) |
| `GB_WDM_SLAB_GUARD_LAYERS`<br>in Python: `fit.gb.wdm_slab_guard_layers` | `0`<br>*whole number* | Extra layers on each side, when that is 0. (*for the cluster*) |
| `GB_SLAB_SUPPORT_CHECK` | `1`<br>*1 or 0* | Stop when they are too few for the signals. (*for debugging*) |

## Galactic binaries: map of the F-statistic, from which births are drawn

Read in `chunked_het.py`, `globalfit/moves/gb/bands.py`, `globalfit/moves/gb/fstat_births.py`, `globalfit/moves/gb/fstat_move.py`, `globalfit/moves/gb/move.py`, `globalfit/moves/gb/passes.py`, `globalfit/recipe.py`, `globalfit/staged/describe.py`, `globalfit/stock/erebor/variants/gb_no_fg.py`, `globalfit/warmstart/para_search.py`, `sampling/fstat_gridfit.py`, `sampling/fstat_proposal.py`.

| Variable | Default | What it does |
|---|---|---|
| `GB_FSTAT_FIT_IN_MOVE`<br>in Python: `fit.gb.fstat_fit_in_move` | yes<br>*yes or no* | Make the map during the run, from the residual. |
| `GB_FSTAT_REFIT_EVERY`<br>in Python: `fit.gb.fstat_refit_every` | `2`<br>*whole number* | Make a new map after so many iterations. 0: only one. |
| `GB_FSTAT_REFIT_EVERY_PE` | `150`<br>*whole number* | The same while posterior samples are taken, for the map of the residual. |
| `GB_FSTAT_REFIT_EVERY_PE_GB_FREE` | `0`<br>*whole number* | The same for the map of the whole Galaxy. 0: only one. |
| `GB_FSTAT_FIT_DIR`<br>in Python: `fit.gb.fstat_fit_dir` | empty<br>*text* | Folder for the maps. Empty: `gb_fstat_fit` beside the store. (*for the cluster*) |
| `GB_FSTAT_SEARCH_REF` | `rotate`<br>*text* | Whose residual the map of a search is made from: `rotate`, each walker in turn, or `min`, the one with the lowest log-likelihood. |
| `GB_FSTAT_PE_REF` | `random`<br>*text* | The same for posterior samples: `random`, `rotate`, `min` or `max`. |
| `GB_FSTAT_PE_REF_SEED` | `0`<br>*whole number* | Seed for `random`. |
| `GB_FSTAT_FIT_WALKERS` | `1`<br>*whole number* | Number of walkers whose residuals go into one map. |
| `GB_FSTAT_GB_FREE` | `1`<br>*1 or 0* | Put the binaries back into the residual before the map is made. The operators that work on the residual do not do that. |
| `GB_FSTAT_FIT_PER_MOVE` | `0`<br>*1 or 0* | A map for each operator. 0: operators of the same kind share one. |
| `GB_FSTAT_FORCE_REFIT` | `0`<br>*1 or 0* | Make a new map when a run is continued, once. |
| `GB_FSTAT_KEEP_NODES` | not set<br>*1 or 0* | Keep the values of the map in memory. Not set: only when an operator needs them. (*for the cluster*) |
| `FSTAT_PEAK_MIN_SNR` | `8`<br>*number* | Smallest SNR of a peak that is used. The stages of the staged run have their own. |
| `FSTAT_PEAK_MIN_F` | not set<br>*number* | The same as a value of the F-statistic, which is SNR squared, over 2. Counts only when `FSTAT_PEAK_MIN_SNR` is not set. |
| `GB_FSTAT_PEAK_MIN_SNR_PE_GB_FREE` | `6.5`<br>*a number, or none* | The same for the map of the whole Galaxy, while posterior samples are taken. `none`: as in the stage. |
| `FSTAT_PEAK_MIN_SNR_COARSE` | not set<br>*number* | The same with `GB_SEARCH_STAGE_PER_WALKER`, for a walker in the first part. Not set: `FSTAT_PEAK_MIN_SNR`. |
| `FSTAT_PEAK_MIN_SNR_FINE` | `6.25`<br>*number* | And in the second part. |
| `FSTAT_PEAKS_PER_BAND` | `200`<br>*whole number* | At most so many peaks in each sub-band. |
| `FSTAT_PEAKS_TO_FIT` | not set<br>*whole number* | At most so many peaks in all. Not set: no limit. |
| `FSTAT_PEAK_HALF_MHZ` | `0.0025`<br>*number* | Half of the width of the box around a peak, in mHz. |
| `FSTAT_PEAK_WEIGHTING` | `fstat`<br>*text* | `fstat`: stronger peaks get more births. `equal`: all the same. |
| `FSTAT_PEAK_WEIGHT_ALPHA` | `0.5`<br>*number* | For `fstat`: births go with the F-statistic to this power. 0.5 is with the SNR. |
| `FSTAT_PEAK_WEIGHT_ALPHA_LATE` | `0.25`<br>*number* | The same for later maps. |
| `FSTAT_PEAK_WEIGHT_ALPHA_AFTER_EPOCH` | `1`<br>*whole number* | These are the maps after so many. |
| `FSTAT_PEAK_WEIGHT_CELLS` | `1`<br>*whole number* | Every sub-band is divided into so many parts, and each part with a peak gets the same number of births. 0: no such rule. |
| `FSTAT_FLOOR_EPS` | `0.1`<br>*number* | Share of the births that are uniform. |
| `FSTAT_COMB_WEIGHT` | `0.3`<br>*number* | Share of the births from the first, coarse map of the frequencies. |
| `FSTAT_F0_SPACING_MHZ` | not set<br>*number* | First map: distance of two frequencies, in mHz. Not set: half of 1/Tobs. |
| `FSTAT_COMB_MC` | not set<br>*number* | First map: the chirp mass. Not set: the middle of its range. |
| `FSTAT_COMB_NSKY` | not set<br>*whole number* | First map: number of sky positions. Not set: more at higher frequencies. |
| `FSTAT_COMB_NSKY_MIN` | `16`<br>*whole number* | At least so many. |
| `FSTAT_COMB_NSKY_MAX` | `512`<br>*whole number* | At most so many. |
| `FSTAT_SKY_VC` | not set<br>*number* | Speed over the speed of light that decides how many are needed. Not set: `FSTAT_COMB_SKY_VC`. |
| `FSTAT_COMB_SKY_VC` | `0.0001`<br>*number* | See `FSTAT_SKY_VC`. 1e-4 is the speed of the Earth around the Sun. |
| `FSTAT_N_F0` | not set<br>*whole number* | Second map, in the box of a peak: number of frequencies. Not set: from the length of the data. |
| `FSTAT_N_MC` | not set<br>*whole number* | With `FSTAT_FDOT_AXIS=0`: number of chirp masses. Not set: from the length of the data. |
| `FSTAT_N_ALPHA` | `8`<br>*whole number* | Number of right ascensions. If it is set, the number of sky positions is no longer adapted. |
| `FSTAT_N_SINDELTA` | `8`<br>*whole number* | The same for the declination. |
| `FSTAT_N_PER_AXIS` | not set<br>*whole number* | One number for all axes that have none of their own. |
| `FSTAT_STAGEB_SKY_ADAPT` | `1`<br>*1 or 0* | More sky positions at higher frequencies. |
| `FSTAT_STAGEB_NSKY_MIN` | `64`<br>*whole number* | At least so many. |
| `FSTAT_STAGEB_NSKY_MAX` | `512`<br>*whole number* | At most so many, for the memory. 0: no limit. |
| `FSTAT_STAGEB_GROUP_MAX_GB` | `8`<br>*number* | Memory for the peaks that are computed together, in GB. (*for the cluster*) |
| `FSTAT_GRID_MEM_MB` | not set<br>*number* | Memory for one batch of it, in MB. Not set: all at once. (*for the cluster*) |
| `FSTAT_FDOT_AXIS` | `1`<br>*1 or 0* | The third axis is the frequency derivative. 0: the chirp mass. |
| `FSTAT_FDOT_RATIO_MAX` | not set<br>*number* | Its range, as in `GB_FDOT_ASTRO_RATIO_MAX`. Not set: as the prior of the fit. *Other defaults:* for the table of `GB_FSTAT_CTR_MODE` `5`. |
| `FSTAT_MC_MIN` | `0.01`<br>*number* | Smallest chirp mass. |
| `FSTAT_MC_ETA` | `1`<br>*number* | Distance of two points on the third axis: so many 1/(pi Tobs^2) in the frequency derivative. |
| `FSTAT_MC_GROUPING` | `1`<br>*1 or 0* | Compute peaks together that need about the same number of points on the third axis. (*for the cluster*) |
| `FSTAT_BATCH` | `4096`<br>*whole number* | Templates in one batch. (*for the cluster*) |
| `FSTAT_CKPT_SECS` | `300`<br>*number* | Save the unfinished map after so many seconds. (*for the cluster*) |
| `FSTAT_USE_SIGHET` | `1`<br>*1 or 0* | Compute the map with the signal heterodyne. 0: slower, without it. |
| `FSTAT_SIGHET_MULTIDEV` | `0`<br>*0, 1 or check* | With it: use all GPUs of the rank. `check`: compare with one GPU. (*for the cluster*) |
| `FSTAT_SIGHET_REF_SPACING_HZ` | not set<br>*number* | With it: distance of two references in Hz. Not set: from the grid. |
| `FSTAT_SIGHET_REF_BLOCK` | `512`<br>*whole number* | With it: references in memory at once. (*for the cluster*) |
| `FSTAT_PEAK_SAMPLING` | `grid`<br>*text* | Births from the `grid`, or from a mixture of Gaussians (`gmm`). Read by scripts in scripts/fstat_proposal. |
| `FSTAT_FIT_GMM` | `0`<br>*whole number* | Fit this mixture. Read by scripts in scripts/fstat_proposal. |
| `FSTAT_GMM_SAMPLES` | `4096`<br>*whole number* | Draws for the fit. Read by scripts in scripts/fstat_proposal. |
| `FSTAT_GMM_MAX_COMP` | `12`<br>*whole number* | At most so many Gaussians for a peak. Read by scripts in scripts/fstat_proposal. |
| `FSTAT_PLOT_PEAKS` | `2`<br>*whole number* | Plot so many peaks. Read by scripts in scripts/fstat_proposal. |
| `GB_FSTAT_CTR_MODE` | `epoch`<br>*text* | Best distance, phase and orientation for a birth: `epoch`, from a table made with the map, or `unit`, computed for each batch. |
| `GB_RJ_BIRTH_CTR_MODE` | `auto`<br>*text* | `perrow`: compute them for each birth. `table`: take the table. `auto`: `perrow` in a search. |
| `GB_FSTAT_CTR_SMEAR` | not set<br>*number* | Widen the draw of the distance by this factor. Not set: 2 with the table, else 1.5. |
| `GB_FSTAT_CTR_MAX_NODES` | `1000000`<br>*whole number* | Largest size of the table. (*for the cluster*) |
| `GB_FSTAT_CTR_BATCH` | `4096`<br>*whole number* | Births in one batch of this step. (*for the cluster*) |
| `GB_FSTAT_CTR_AUDIT` | `0`<br>*whole number* | Compare the table with an exact computation for so many births. 1 means 4096. (*for debugging*) |
| `GB_FSTAT_PERROW_UNIT_CACHE` | `1`<br>*1 or 0* | For `perrow`: compute them once for each batch of sub-bands. (*for debugging*) |
| `GB_RJ_FSTAT_CTR_HOIST` | `1`<br>*1 or 0* | Compute them before the births are tried, all together. (*for debugging*) |
| `GB_FSTAT_BIRTH_RATIO_TIGHT` | `1`<br>*1 or 0* | Births take the frequency derivative of the map. 0: from the prior. |
| `GB_FSTAT_BIRTH_RATIO_PHASE` | `6.283185307179586`<br>*number* | With it: width of this draw, as the phase in radians that it changes over the observation. |
| `GB_FSTAT_BIRTH_RATIO_EPS` | `0.1`<br>*number* | With it: share from the prior. |
| `GB_FSTAT_BIRTH_RATIO_WMIN` | `0.05`<br>*number* | With it: smallest width. |
| `GB_FSTAT_NM_MULTIDEV` | `1`<br>*0, 1 or check* | Use all GPUs of the rank for this. `check`: compare with one GPU. (*for the cluster*) |
| `GB_FSTAT_NM_LANE_WEIGHTS` | not set<br>*numbers, with commas* | Share of each GPU. Not set: equal. (*for the cluster*) |
| `GB_FSTAT_FOLD` | `1`<br>*1 or 0* | A faster kernel for the F-statistic. Read when lisatools is imported. (*for debugging*) |
| `GB_FSTAT_ORBIT_CACHE` | `1`<br>*1 or 0* | Interpolate the orbits for the F-statistic, as the likelihood does. Read when lisatools is imported. (*for debugging*) |

## Galactic binaries: warm start from an earlier run

Read in `globalfit/recipe.py`, `globalfit/run_record.py`, `globalfit/staged/compose.py`, `globalfit/stock/erebor/gb.py`, `globalfit/warmstart/build.py`, `globalfit/warmstart/match_referee.py`, `globalfit/warmstart/proposal.py`, `globalfit/warmstart/self_refit.py`.

| Variable | Default | What it does |
|---|---|---|
| `GB_WARM_START_COMPONENTS`<br>in Python: `fit.gb.warm_start_components` | empty<br>*text* | File with a mixture of Gaussians that was fitted to an earlier run. Births are drawn from it. Empty: no warm start. |
| `GB_WARM_START_SOURCE_STORE` | empty<br>*text* | Store of the earlier run. If the file above is missing, it is made from it. |
| `GB_WARM_START_SOURCE_TOBS` | `7776000`<br>*number* | Length of the data of the earlier run, in seconds. |
| `GB_WARM_START_LAST_K` | `10`<br>*whole number* | Take the last so many rows of its store. |
| `GB_WARM_START_BUILD_TIMEOUT` | `7200`<br>*number* | Stop when this takes longer than so many seconds. (*for the cluster*) |
| `GB_WARM_START_REFEREE_BACKEND` | `cpu`<br>*text* | Where the overlaps for it are computed. (*for the cluster*) |
| `GB_WARM_START_REFEREE_CHUNK_GB` | `1`<br>*number* | Memory for one batch of them, in GB. (*for the cluster*) |
| `GB_WARM_START_WEIGHT`<br>in Python: `fit.gb.warm_start_weight` | not set<br>*number* | Has no effect. |
| `GB_WARM_START_FLOOR_EPS` | `0.05`<br>*number* | Share of these births that is uniform. |
| `GB_WARM_START_P_FLOOR` | `0`<br>*number* | Give each Gaussian at least this weight. |
| `GB_WARM_START_CIRC_IMAGES` | `3`<br>*whole number* | For the density of the angles, count so many full turns on each side. Only while posterior samples are taken. |
| `GB_WARM_START_F0_WINDOW_DF` | `10`<br>*number* | For the density, look only at Gaussians within so many 1/Tobs in frequency. |
| `GB_WARM_START_LOGPDF_MAX_BYTES` | `1073741824`<br>*whole number* | Memory for one batch of the density, in bytes. (*for the cluster*) |
| `GB_WARM_SELF`<br>in Python: `fit.gb.warm_self` | yes<br>*yes or no* | During the run, fit the mixture again to the last rows of this run. |
| `GB_WARM_SELF_EVERY_SEARCH`<br>in Python: `fit.gb.warm_self_every_search` | `1`<br>*whole number* | In a search: after so many rows. 0: never. |
| `GB_WARM_SELF_EVERY_PE`<br>in Python: `fit.gb.warm_self_every_pe` | `25`<br>*whole number* | While posterior samples are taken: after so many rows. |
| `GB_WARM_SELF_LAST_K`<br>in Python: `fit.gb.warm_self_last_k` | `50`<br>*whole number* | Use the last so many rows. |
| `GB_WARM_SELF_AT_ENTRY`<br>in Python: `fit.gb.warm_self_at_entry` | yes<br>*yes or no* | Do it when the operator begins. No: on the rank that saves, after a save. |
| `GB_WARM_SELF_ADOPT_LAG`<br>in Python: `fit.gb.warm_self_adopt_lag` | yes<br>*yes or no* | The operator that made a new fit still draws from the one before. |
| `GB_WARM_SELF_SPLIT_SEARCH`<br>in Python: `fit.gb.warm_self_split_search` | `0.5,0,0.5`<br>*three weights* | In a search: shares of births from the earlier run, from this run, and from this run without the binaries that every walker has. |
| `GB_WARM_SELF_SPLIT_PE`<br>in Python: `fit.gb.warm_self_split_pe` | `1,1,1`<br>*three weights* | The same while posterior samples are taken. |
| `GB_WARM_SELF_CONSENSUS`<br>in Python: `fit.gb.warm_self_consensus` | `0.95`<br>*number* | Every walker has a binary when it is in more than this share of the samples. |
| `GB_WARM_SELF_FRACTION`<br>`GB_WARM_SELF_FRACTION_SEARCH` | not set<br>*number* | Has no effect any more. Use `GB_WARM_SELF_SPLIT_SEARCH` and `GB_WARM_SELF_SPLIT_PE`. |

## Searches: a limit on the number of binaries

Read in `globalfit/moves/gb/move.py`, `globalfit/moves/gb/optional/caps.py`, `globalfit/recipe.py`, `globalfit/stock/erebor/gb.py`, `globalfit/stock/erebor/variants/gb_no_fg.py`.

| Variable | Default | What it does |
|---|---|---|
| `GB_LEAF_CAP_START` | not set<br>*whole number* | First limit on the number of binaries of a walker in each part of the band. It rises during the search. Not set: no limits. *Other defaults:* in a search with `gb_no_fg` `1`. |
| `GB_LEAF_CAP_MIN_ITERS` | `3`<br>*whole number* | The limit of a part rises when the log-likelihood did not improve there for so many iterations. |
| `GB_LEAF_CAP_LL_IMPROVE` | `1`<br>*1 or 0* | This rule. 0: an older one, which compares with the scatter of the log-likelihood. *Other defaults:* with `GB_LEAF_CAP_ITER_ONLY=1` `0`. |
| `GB_LEAF_CAP_NDIM` | `8`<br>*number* | An improvement is half of this, the number of parameters of a binary. |
| `GB_LEAF_CAP_LL_NSIGMA` | `3`<br>*number* | For the older rule: how many widths of the scatter. |
| `GB_LEAF_CAP_OCCUPANCY` | `1`<br>*1 or 0* | For the older rule: the limit has to be reached before it rises. |
| `GB_LEAF_CAP_ITER_ONLY`<br>in Python: `fit.gb.leaf_cap_iter_only` | no<br>*yes or no* | Raise the limits after `GB_LEAF_CAP_MIN_ITERS` iterations, whatever happens. |
| `GB_LEAF_CAP_PER_WALKER`<br>in Python: `fit.gb.leaf_cap_per_walker` | no<br>*yes or no* | Limits of its own for each walker. |
| `GB_LEAF_CAP_REQUIRE_IMPROVEMENT` | `0`<br>*1 or 0* | Begin to count the iterations when a part has improved once. |
| `GB_LEAF_CAP_ENGAGE_TOL` | `0.1`<br>*number* | With it: what counts as improved. |
| `GB_LEAF_CAP_ALL_WALKERS` | `0`<br>*1 or 0* | Raise a limit only when no walker improves any more, and not only the best one. |
| `GB_CAP_DIVISOR`<br>in Python: `fit.gb.cap_divisor` | `1`<br>*whole number* | Parts in each sub-band that have a limit. |
| `GB_CAP_STAGGER`<br>in Python: `fit.gb.cap_stagger` | yes<br>*yes or no* | Shift the parts by half a width against the sub-bands. |
| `GB_CAP_OVERLAP_FRAC`<br>in Python: `fit.gb.cap_overlap_frac` | `0`<br>*number* | Share of its width that a part overlaps with the next. |
| `GB_CAP_CELL_MAX` | `0`<br>*whole number* | No limit rises above this. 0: `GB_NLEAVES_MAX`. |
| `GB_CAP_DRIFT_GATE` | `1`<br>*1 or 0* | Steps must not bring a binary into a part where the limit is reached. |
| `GB_CAP_DRIFT_GATE_EDGE_LEAK` | `0`<br>*1 or 0* | Keep this rule also when the parts are the sub-bands. |
| `GB_CAP_INMODEL_HEADROOM` | `2`<br>*whole number* | But so many more than the limit may come by steps. |
| `GB_CAP_DEST_BAND` | `1`<br>*1 or 0* | Take the limit at the new frequency. 0: at the old one. (*for debugging*) |
| `GB_CAP_TEMPER_GATE` | `1`<br>*1 or 0* | The limits also hold when temperatures are exchanged. |
| `GB_CAP_LL_SOURCE` | `auto`<br>*text* | Log-likelihood of a part from the `residual`, or from the binaries (`source`). `auto`: from the residual where the grid is fine enough. |
| `GB_SEARCH_CAP_QUIESCENT` | `1`<br>*1 or 0* | The search does not end while a limit is about to rise. |
| `GB_SEARCH_CAP_HEADROOM` | `0`<br>*whole number* | The search does not end before every part with binaries has so many free places. 0: no such rule. |

## Searches: closing sub-bands and ending

Read in `globalfit/monitor/_generator.py`, `globalfit/moves/gb/move.py`, `globalfit/moves/gb/optional/replace.py`, `globalfit/moves/gb/propose.py`, `globalfit/moves/gb/search_control.py`, `globalfit/recipe.py`, `globalfit/staged/compose.py`, `globalfit/staged/describe.py`, `globalfit/stock/erebor/gb.py`.

| Variable | Default | What it does |
|---|---|---|
| `GB_SEARCH_BAND_SHUTOFF_PER_WALKER`<br>in Python: `fit.gb.search_shutoff_per_walker` | yes<br>*yes or no* | Close a sub-band of a walker, so that no births, deaths and exchanges are tried there, when its log-likelihood no longer rises. |
| `GB_SEARCH_BAND_SHUTOFF_CONV_ITER`<br>in Python: `fit.gb.search_shutoff_conv_iter` | `3`<br>*whole number* | No rise for so many iterations. *Other defaults:* in an operator that you make yourself `5`. |
| `GB_SEARCH_BAND_SHUTOFF_LL_TOL` | not set<br>*number* | A rise is more than this. Not set: half of `GB_LEAF_CAP_NDIM`, which is 4. *Other defaults:* on the page that shows a run `4`. |
| `GB_SEARCH_BAND_SHUTOFF_REQUIRE_OCC` | `1`<br>*1 or 0* | Do not close a sub-band without binaries by this rule. |
| `GB_SEARCH_BAND_SHUTOFF_ALL_WALKERS` | yes<br>*yes or no* | Close it only when that is so for every walker. |
| `GB_SEARCH_STAGE_END_ON_SHUTOFF` | yes<br>*yes or no* | The stage ends when all sub-bands are closed. |
| `GB_PLATEAU_ITERS` | `5`<br>*whole number* | The stage also ends when the number of binaries did not grow for so many iterations. |
| `GB_SEARCH_STAGE_PER_WALKER`<br>in Python: `fit.gb.search_stage_per_walker` | no<br>*yes or no* | Two parts of the search for each walker and sub-band: first binaries with a higher SNR, then fainter ones. |
| `GB_SEARCH_STAGE_MIN_ITERS`<br>in Python: `fit.gb.search_stage_min_iters` | `20`<br>*whole number* | With it: the second part begins when the number did not change for so many iterations. |
| `GB_OPT_SNR_LIMIT_SEARCH_COARSE`<br>in Python: `fit.gb.opt_snr_limit_search_coarse` | not set<br>*number* | With it: smallest SNR in the first part. Not set: that of the operator. |
| `GB_OPT_SNR_LIMIT_SEARCH_FINE`<br>in Python: `fit.gb.opt_snr_limit_search_fine` | `5`<br>*number* | With it: smallest SNR in the second part. |
| `GB_RJ_BAND_SHUTOFF_SCOPE` | `search`<br>*text* | Another rule, for high frequencies: try no births in a sub-band that stays empty. `search`: in searches. `all`: always. `off`: never. |
| `GB_RJ_BAND_SHUTOFF_ITERS` | `2`<br>*whole number* | Empty in every walker for so many iterations. 0: never. |
| `GB_RJ_BAND_SHUTOFF_AFTER` | not set<br>*whole number* | The older name of `GB_RJ_BAND_SHUTOFF_ITERS`. |
| `GB_RJ_BAND_SHUTOFF_FMIN_MHZ` | `10`<br>*number* | Only above this frequency, in mHz. |
| `GB_RJ_BAND_SHUTOFF_RESET_ITERS` | `10`<br>*whole number* | After so many iterations, open them again if the noise has changed. |
| `GB_RJ_BAND_SHUTOFF_NOISE_TOL` | `0.001`<br>*number* | Changed: a parameter of the noise by more than this share. |
| `GB_RJ_BAND_SHUTOFF_EPOCH_REVIVE` | `0`<br>*1 or 0* | Open them again with every new map of the F-statistic. |
| `GB_COLD_RESEED_EVERY` | `0`<br>*whole number* | In the operator that replaces binaries: start the hottest temperature again from the cold chain after so many iterations. 0: never. |
| `GB_COLD_RESEED_REPLACE_PASSES` | `3`<br>*whole number* | With it: rounds of replacing before that. |

## Searches: replacing a binary

Read in `globalfit/moves/gb/optional/replace.py`, `globalfit/recipe.py`.

| Variable | Default | What it does |
|---|---|---|
| `GB_REPLACE_PASSES` | not set<br>*names, as fstat,warm* | Where the new binaries come from: the map of the F-statistic, the warm start, or both. Not set: what there is. |
| `GB_REPLACE_WARM_PASS` | `1`<br>*1 or 0* | Also take them from the warm start, if there is one. |
| `GB_REPLACE_CTR_MODE` | `auto`<br>*text* | As `GB_RJ_BIRTH_CTR_MODE`. |
| `GB_REPLACE_INCELL` | `trilinear`<br>*text* | Draw within a cell of the map after its corners, or `uniform`. |
| `GB_REPLACE_PHASE_MAX` | `auto`<br>*auto, 1 or 0* | Take the best phase. `auto`: in a search. |
| `GB_REPLACE_FSTAT_MAX` | `auto`<br>*auto, 1 or 0* | Take the best amplitude and orientation. `auto`: in a search. |
| `GB_REPLACE_SLOT0_FLOOR_EPS` | `0.05`<br>*number* | Share of the distances that are drawn uniformly. |
| `GB_REPLACE_DEBUG` | `0`<br>*1 or 0* | Check that the residual is the same after a binary that was refused. (*for debugging*) |
| `GB_REPLACE_FORCE_ACCEPT` | `0`<br>*1 or 0* | Accept every one. Only for a test. (*for debugging*) |

## Searches: maximum of the log-likelihood

Read in `globalfit/check.py`, `globalfit/moves/globalfitmove.py`, `globalfit/staged/compose.py`, `globalfit/staged/describe.py`, `globalfit/staged/moves.py`.

| Variable | Default | What it does |
|---|---|---|
| `MAXLOGL_TOL` | `5`<br>*number* | A search for the best noise, or for the best sources, goes on while the log-likelihood rises by more than this. |
| `MAXLOGL_MAX_ITER` | `0`<br>*whole number* | At most so many rounds. 0: no limit. |
| `MAXLOGL_ITERS_PER_STEP` | `10`<br>*whole number* | Rounds in one iteration, which is one row of the store. |
| `MAXLOGL_PER_WALKER` | yes<br>*yes or no* | Every walker has to stop rising. No: only the best one. |
| `MAXLOGL_FREEZE_CONVERGED` | no<br>*yes or no* | Hold the walkers that have stopped. |
| `MAXLOGL_LOG_EVERY` | `1`<br>*whole number* | Log every so many-th round. 0: none. |
| `NOISE_SEARCH_CHECKS` | `5`<br>*whole number* | Stopped: no rise for so many rounds. |

## The staged run

Read in `globalfit/recipe.py`, `globalfit/run.py`, `globalfit/staged/command.py`, `globalfit/staged/compose.py`, `globalfit/staged/settings.py`.

| Variable | Default | What it does |
|---|---|---|
| `COMBINED_SMOKE` | `0`<br>*1 or 0* | A small run with all stages, for a test. (*for debugging*) |
| `COMBINED_DRY_RUN` | `0`<br>*1 or 0* | Put the fit together and stop. (*for debugging*) |
| `GF_PRINT_RECIPE` | `0`<br>*1 or 0* | Print the stages with their operators and stop, as `--print-recipe`. (*for debugging*) |
| `NULL_CHECK_ONLY` | no<br>*yes or no* | Compute the log-likelihood of the start and stop. With all sources at the true values it has to be that of the noise alone. (*for debugging*) |
| `GB_ONLY` | `0`<br>*1 or 0* | Sample only galactic binaries, with fixed noise (`erebor.gb_no_fg`). |
| `REMOVE_BRANCHES` | empty<br>*names, as gb,vgb* | Leave these out: of the fit, and of the default for `SOURCE_TYPES`. |
| `STAGE_V9_SEARCH` | `1`<br>*1 or 0* | The search for binaries has the numbered stages. 0: one older stage. |
| `GB_SEARCH_STAGES` | not set<br>*numbers, as 1,2* | Which of the three numbered stages. Not set: all. |
| `GB_SEARCH_SEED_ITERS` | `5`<br>*whole number* | Iterations of the stage before them, in which the binaries of the earlier run come in. 0: no such stage. |
| `STAGE_SKIP_NOISE` | `0`<br>*1 or 0* | No stages that search for the noise. |
| `STAGE_FORCE_NOISE_SEARCH` | `0`<br>*1 or 0* | Have them also when the noise starts at given values. |
| `STAGE_NOISE_PSD_ONLY` | `0`<br>*1 or 0* | They search for the instrument noise only. The foreground stays at `GALFOR_START_PARAMS`. |
| `STAGE_SKIP_NOISE_VGB` | `0`<br>*1 or 0* | No stage for noise and verification binaries together. |
| `STAGE_NOISE_ONLY` | `0`<br>*1 or 0* | Stop after the stages for the noise. |
| `STAGE_NOISE_VGB_PE` | `0`<br>*1 or 0* | After them, take posterior samples of noise and verification binaries. |
| `STAGE_SKIP_SOURCE_SEARCH` | `0`<br>*1 or 0* | No stage that searches for black holes, EMRIs and stellar-mass binaries. |
| `SOURCE_SEARCH_POSITION` | `first`<br>*text* | Where this stage is: `first`, or `after_seed`, when the binaries of the earlier run are in. |
| `SOURCE_SEARCH_CHECKS` | not set<br>*whole number* | As `NOISE_SEARCH_CHECKS`, for this stage. Not set: the same. |
| `SOURCE_SEARCH_TOL` | not set<br>*number* | As `MAXLOGL_TOL`, for this stage. Not set: the same. |
| `SOURCE_SEARCH_MAX_ROUNDS` | not set<br>*whole number* | As `MAXLOGL_MAX_ITER`, for this stage. Not set: the same. |
| `GB_SEARCH_SOURCE_EVERY` | `5`<br>*whole number* | In the searches for binaries, the other sources take steps in every so many-th iteration. |
| `GB_SEARCH_1_SOURCE_EVERY`<br>`GB_SEARCH_2_SOURCE_EVERY`<br>`GB_SEARCH_3_SOURCE_EVERY` | not set<br>*whole number* | The same for one stage. 0: never. Not set: `GB_SEARCH_SOURCE_EVERY`. |
| `GB_SEARCH_2_OPT_SNR`<br>`GB_SEARCH_3_OPT_SNR` | `5`<br>*number* | Smallest optimal SNR of a binary in this stage. Stage 1 has 8. |
| `GB_SEARCH_1_PRIOR_BIRTHS`<br>`GB_SEARCH_2_PRIOR_BIRTHS`<br>`GB_SEARCH_3_PRIOR_BIRTHS` | 1 no<br>2 yes<br>3 yes<br>*yes or no* | The operator that removes binaries also draws new ones from the prior. |
| `GB_SEARCH_1_NOISE_MODE`<br>`GB_SEARCH_2_NOISE_MODE`<br>`GB_SEARCH_3_NOISE_MODE` | not set<br>*text* | The noise in this stage: `fixed`, `interleaved` (searched several times in an iteration) or `cycle_end` (at its end, until it has converged). Not set: `fixed`, and `interleaved` in stage 3. |
| `GB_SEARCH_1_NOISE_MAX_ROUNDS`<br>`GB_SEARCH_2_NOISE_MAX_ROUNDS`<br>`GB_SEARCH_3_NOISE_MAX_ROUNDS` | `5000`<br>*whole number* | For `cycle_end`: at most so many rounds. |
| `GB_SEARCH_1_RESET_VALVES`<br>`GB_SEARCH_2_RESET_VALVES`<br>`GB_SEARCH_3_RESET_VALVES` | no<br>*yes or no* | Open all closed sub-bands when this stage begins. |
| `GB_SEARCH_1_NUM_REPEAT_PROPOSALS`<br>`GB_SEARCH_2_NUM_REPEAT_PROPOSALS`<br>`GB_SEARCH_3_NUM_REPEAT_PROPOSALS` | not set<br>*whole number* | As `GB_NUM_REPEAT_PROPOSALS`, for this stage. Not set: the same. |
| `GB_SEARCH_1_INMODEL_GROUP_ITERS`<br>`GB_SEARCH_2_INMODEL_GROUP_ITERS`<br>`GB_SEARCH_3_INMODEL_GROUP_ITERS` | not set<br>*whole number* | As `GB_INMODEL_GROUP_ITERS`, for this stage. |
| `GB_SEARCH_1_INMODEL_CONVERGE_ITERS`<br>`GB_SEARCH_2_INMODEL_CONVERGE_ITERS`<br>`GB_SEARCH_3_INMODEL_CONVERGE_ITERS` | not set<br>*whole number* | As `GB_INMODEL_CONVERGE_ITERS`, for this stage. |
| `GB_SEARCH_1_FSTAT_REFIT_EVERY`<br>`GB_SEARCH_2_FSTAT_REFIT_EVERY`<br>`GB_SEARCH_3_FSTAT_REFIT_EVERY` | not set<br>*whole number* | As `GB_FSTAT_REFIT_EVERY`, for this stage. |
| `GB_SEARCH_3_WARM_EVERY` | `5`<br>*whole number* | In stage 3, births from the warm start in every so many-th iteration. |
| `GB_SEARCH_SAMPLE_NOISE_ALL_STAGES` | `0`<br>*1 or 0* | `interleaved` in all three stages. |
| `GB_SEARCH_NOISE_CHECKS` | `1`<br>*whole number* | As `NOISE_SEARCH_CHECKS`, for the noise within these stages. |
| `GB_SEARCH_NOISE_ITERS_PER_STEP` | `0`<br>*whole number* | As `MAXLOGL_ITERS_PER_STEP`, for the same. 0: the same number. |
| `GB_SEARCH_LEGS` | `0`<br>*1 or 0* | Store a row after each group of operators, and not only after all of them. A run that is stopped then loses less. |
| `GB_SEARCH_DROP_MOVES` | empty<br>*names* | Leave these operators out of the search stages. |
| `GB_SEARCH_INMODEL_AFTER_REMOVAL` | yes<br>*yes or no* | Take steps after the operator that removes binaries. |
| `GB_SEARCH_IN_MODEL_REPLACE` | no<br>*yes or no* | Take steps after the operator that replaces them. |
| `STAGE_REPLICA_PE` | `1`<br>*1 or 0* | A stage before the last one that takes samples until nothing drifts any more. |
| `REPLICA_PE_WINDOW` | `10`<br>*whole number* | For it: look at the last so many rows. |
| `REPLICA_PE_LEAF_TOL` | `10`<br>*number* | For it: the number of binaries may change by this much. |
| `REPLICA_PE_LNL_TOL` | `100`<br>*number* | For it: the log-likelihood may change by this much. |
| `REPLICA_PE_MIN_ITERS` | not set<br>*whole number* | For it: at least so many iterations. Not set: `REPLICA_PE_WINDOW`. |
| `FULL_PE_WEIGHTED_CYCLE` | `1`<br>*1 or 0* | Last stage: draw in each iteration which operators run, as many as there are. |
| `FULL_PE_RANDOM_CHOICE` | `0`<br>*1 or 0* | Last stage: one operator, drawn at random, in each iteration. |
| `GF_PERSIST_STAGE_START` | no<br>*yes or no* | A stage of a run that is continued goes on counting its iterations, and does not begin at 0. |

## The staged run: lowering the foreground again and again

Read in `globalfit/noise_ratchet.py`, `globalfit/recipe.py`, `globalfit/staged/compose.py`.

| Variable | Default | What it does |
|---|---|---|
| `GALFOR_RATCHET` | no<br>*yes or no* | In stage 3, push the foreground down and let it go in turns, so that binaries take its place. Not in use since October 2026. |
| `GALFOR_RATCHET_HOLD` | `3`<br>*whole number* | Iterations in which it is held down. |
| `GALFOR_RATCHET_RELEASE` | `2`<br>*whole number* | Iterations in which it is free. |
| `GALFOR_RATCHET_CYCLES` | `2`<br>*whole number* | How often, at most. |
| `GALFOR_RATCHET_RELEASE_FIRST` | no<br>*yes or no* | Begin with a free part. |
| `GALFOR_RATCHET_STOP_RULE` | `galfor`<br>*text* | End by the change of the foreground (`galfor`), of the log-likelihood (`gain`), or only after `_CYCLES` (`off`). |
| `GALFOR_RATCHET_MIN_GAIN` | `0`<br>*number* | For `gain`: end when the log-likelihood rose by less. |
| `GALFOR_RATCHET_MIN_DROP` | `0.01`<br>*number* | For `galfor`: end when it fell by less than this share. |
| `GALFOR_RATCHET_DROP_BAND` | not set<br>*two numbers in Hz* | For `galfor`: in this band. Not set: 3e-3,5e-3. |
| `GALFOR_RATCHET_MIN_NUDGES` | `0`<br>*whole number* | Do not end before so many pushes. |
| `GALFOR_RATCHET_DLOG10_AMP` | `-0.05`<br>*number* | A push adds this to the logarithm of the amplitude. |
| `GALFOR_RATCHET_DLOG10_FK` | `-0.1`<br>*number* | The same for f_k. |
| `GALFOR_RATCHET_DLOG10_F2` | `-0.15`<br>*number* | The same for f_2. |
| `GALFOR_RATCHET_RELEASE_CHECKS` | not set<br>*whole number* | As `NOISE_SEARCH_CHECKS`, for the free part. Not set: the same. |
| `GALFOR_RATCHET_RELEASE_ITERS` | `5000`<br>*whole number* | At most so many rounds in the free part. |
| `GALFOR_RATCHET_RELEASE_TOL` | `5`<br>*number* | As `MAXLOGL_TOL`, for the free part. |
| `GALFOR_RATCHET_CLOCK_RESET` | no<br>*yes or no* | Begin again when a run is continued. |
| `GALFOR_RATCHET_CLOCK_START` | `0`<br>*whole number* | With it: begin at this iteration. |
| `GALFOR_RATCHET_HOLD_STAGE` | yes<br>*yes or no* | The stage does not end before that. |
| `GALFOR_RATCHET_END_STAGE_ON_STOP` | `1`<br>*1 or 0* | And then it ends. |
| `GALFOR_RATCHET_SHUTOFF_MIN_FREQ` | `0.007`<br>*number* | Close sub-bands only above this frequency, in Hz, until then. |
| `GALFOR_RATCHET_REFIT_ONLY_ON_NUDGE` | yes<br>*yes or no* | New maps of the F-statistic only after a push. |

## Galactic binaries: likelihood

Read in `globalfit/stock/erebor/variants/gb_no_fg.py`, `globalfit/stock/erebor/vgb.py`, `wdm_lookup_store.py`.

| Variable | Default | What it does |
|---|---|---|
| `GB_LIKELIHOOD`<br>in Python: `fit.gb.likelihood` | `lookup`<br>*text* | `lookup`: templates from a table of wavelets. `chunked`: with a heterodyne in pieces. |
| `GB_SIGHET_INMODEL`<br>in Python: `fit.gb.sighet_inmodel` | yes<br>*yes or no* | Steps use the signal heterodyne: the template relative to a reference close to it. Much faster. |
| `VGB_SIGHET_INMODEL`<br>in Python: `fit.vgb.sighet_inmodel` | yes<br>*yes or no* | The same for the verification binaries. Not set: as `GB_SIGHET_INMODEL`. |
| `GB_LOOKUP_TABLE_PATH`<br>in Python: `fit.gb.lookup_table_path` | empty<br>*text* | File with the table of wavelets. Empty: made when it is missing, in `GB_LOOKUP_TABLE_DIR`. (*for the cluster*) |
| `GB_LOOKUP_TABLE_DIR`<br>in Python: `fit.gb.lookup_table_dir` | empty<br>*text* | Folder for the table. Empty: `LISATOOLS_LOOKUP_TABLE_DIR`. (*for the cluster*) |
| `LISATOOLS_LOOKUP_TABLE_DIR` | not set<br>*text* | Folder for all tables of wavelets, which your runs share. Not set: `~/.cache/gb_lookup_tables`. (*for the cluster*) |
| `GB_LOOKUP_N_NODES`<br>in Python: `fit.gb.lookup_n_nodes` | `-1`<br>*whole number* | `lookup`: points in time at which the response is computed. -1: one every 2.8 days. |
| `GB_LOOKUP_K_COARSE`<br>in Python: `fit.gb.lookup_k_coarse` | yes<br>*yes or no* | `lookup`: compute the part of the response that changes slowly at fewer points. |
| `GB_LOOKUP_FILL`<br>in Python: `fit.gb.lookup_fill` | yes<br>*yes or no* | `lookup`: also add and subtract templates with the table. |
| `GB_LOOKUP_NODE_SPACING_DAYS` | `2.8`<br>*number* | For `GB_LOOKUP_N_NODES=-1`: the distance of the points, in days. Read by gbgpu. |
| `GB_LOOKUP_VERBOSE` | not set<br>*1 or 0* | Messages of the kernel for the table. Read by gbgpu. (*for debugging*) |
| `CHUNKED_NT_SUB`<br>in Python: `fit.gb.nt_sub` | `256`<br>*whole number* | `chunked`: points in time of a piece. *Other defaults:* with `GB_DEBUG=1` `64`. |
| `CHUNKED_N_PAD`<br>in Python: `fit.gb.n_pad` | `32`<br>*whole number* | `chunked`: points that the pieces overlap. *Other defaults:* with `GB_DEBUG=1` `8`. |
| `CHUNKED_N_SPARSE`<br>in Python: `fit.gb.n_sparse` | `256`<br>*whole number* | `chunked`: points of the heterodyne in a piece. *Other defaults:* with `GB_DEBUG=1` `64`. |
| `CHUNKED_N_CP_SIG`<br>in Python: `fit.gb.n_cp_sig` | `48`<br>*whole number* | `chunked`: points of the splines of the signal. *Other defaults:* with `GB_DEBUG=1` `16`. |
| `CHUNKED_N_CP_ORBIT`<br>in Python: `fit.gb.n_cp_orbit` | `32`<br>*whole number* | `chunked`: points of the splines of the orbits. *Other defaults:* with `GB_DEBUG=1` `16`. |

## Galactic binaries: signal heterodyne

Read in `globalfit/moves/gb/chol_cache.py`, `globalfit/moves/gb/diagnostics.py`, `globalfit/recipe.py`, `globalfit/stock/erebor/gb.py`, `globalfit/stock/erebor/variants/gb_no_fg.py`, `globalfit/stock/erebor/vgb.py`, `info_matrix_ll.py`.

| Variable | Default | What it does |
|---|---|---|
| `SIGHET_NT_LAYER`<br>in Python: `fit.gb.sighet_nt_layer` | not set<br>*whole number* | Points in time at which the heterodyne is computed. Not set: 64 up to three months of data, then one every 35 hours. -1: always the latter. |
| `SIGHET_NT_AUTO_SPACING_H` | `35`<br>*number* | For -1: their distance in hours. Read by gbgpu. |
| `SIGHET_N_SPARSE_FD`<br>in Python: `fit.gb.sighet_n_sparse_fd` | `1024`<br>*whole number* | Points in frequency of the reference. |
| `SIGHET_N_CP`<br>in Python: `fit.gb.sighet_n_cp` | `256`<br>*whole number* | Points of the splines of the signal. -1: from the length of the data. 0: no splines. |
| `SIGHET_N_CP_SPACING` | `30239.999999999996`<br>*number* | For -1: their distance in seconds. Read by gbgpu. |
| `SIGHET_V5`<br>in Python: `fit.gb.sighet_v5` | `1`<br>*whole number* | The kernel in use. 0: the one before. 2: for comparisons. (*for debugging*) |
| `SIGHET_V4_KNOTS`<br>in Python: `fit.gb.sighet_v4_knots` | `128`<br>*whole number* | Points at which the kernel computes the ratio to the reference. 0: at all. |
| `SIGHET_V4_BAND`<br>in Python: `fit.gb.sighet_v4_band` | `16`<br>*whole number* | Neighbours of a point that count for the spline between them. 0: all. |
| `SIGHET_V3_NODES`<br>in Python: `fit.gb.sighet_v3_nodes` | `64`<br>*whole number* | The same as `SIGHET_V4_KNOTS`, for an older kernel. 0: off. -1: from the data. (*for debugging*) |
| `SIGHET_MAX_R`<br>in Python: `fit.gb.sighet_max_r` | `0`<br>*number* | Largest ratio to the reference. 0: no limit. (*for debugging*) |
| `SIGHET_TUKEY_ALPHA`<br>in Python: `fit.gb.sighet_tukey_alpha` | `0.01`<br>*number* | Share of the data under the taper of the reference. |
| `SIGHET_REF_BUILD`<br>in Python: `fit.gb.sighet_ref_build` | `lookup`<br>*text* | Make the reference from the table of wavelets (`lookup`) or in the frequency domain (`fd`). |
| `SIGHET_ANCHOR_ENGINE`<br>in Python: `fit.gb.sighet_anchor_engine` | `lookup`<br>*text* | Likelihood of the reference itself: `lookup` or `chunked`. |
| `SIGHET_ANCHOR_CORRECT` | `1`<br>*1, 0 or auto* | Correct the heterodyne so that it is exact at the reference. Read by gbgpu. |
| `SIGHET_INFOMAT_ENGINE`<br>in Python: `fit.gb.sighet_infomat_engine` | `lookup`<br>*text* | Information matrix from the table of wavelets (`lookup`), or as before (`default`). |
| `SIGHET_INFOMAT` | `0`<br>*1 or 0* | For `default`: the information matrix from differences of the log-likelihood. Read by gbgpu. |
| `SIGHET_INFOMAT_BATCH` | `4096`<br>*whole number* | With it: templates in one batch. (*for the cluster*) |
| `SIGHET_INFOMAT_EPS_SCALE` | `1`<br>*number* | With it: factor on the steps of the differences. Read by gbgpu. |
| `SIGHET_INFOMAT_ONESIDED` | `0`<br>*1 or 0* | With it: differences to one side only. Read by gbgpu. (*for debugging*) |
| `SIGHET_INFOMAT_VALIDATE` | `0`<br>*1 or 0* | With it: compare with the other way. Read by gbgpu. (*for debugging*) |
| `SIGHET_CP_REPR` | `carrier`<br>*text* | What the splines hold: `carrier`, `polar` or `reim`. Read by gbgpu. (*for debugging*) |
| `SIGHET_CARRIER_LAYOUT` | `sym`<br>*text* | How the sums of the reference are stored: `sym`, `collapsed` or `full`. Read by gbgpu. (*for debugging*) |
| `SIGHET_CARRIER_COLLAPSE` | `1`<br>*1 or 0* | 0: as `SIGHET_CARRIER_LAYOUT=full`. Read by gbgpu. (*for debugging*) |
| `SIGHET_CARRIER_C1` | `1`<br>*1 or 0* | Count the change of the signal within a wavelet. Read by gbgpu. (*for debugging*) |
| `SIGHET_FSTAT_CARRIER` | `1`<br>*1 or 0* | The same way for the F-statistic. Read by gbgpu. (*for debugging*) |
| `SIGHET_SETUP_PROFILE` | `0`<br>*1 or 0* | Log the time of the parts of making a reference. Read by gbgpu. (*for debugging*) |
| `GB_SIGHET_FSTAT_MODE` | `0`<br>*whole number* | 1: check the sums of the F-statistic. Read by gbgpu. (*for debugging*) |
| `GB_SIGHET_V5_VERBOSE` | not set<br>*1 or 0* | Messages of the kernel. Read by gbgpu. (*for debugging*) |
| `GB_SIGHET_INMODEL_WINDOWED` | not set<br>*1 or 0* | Keep only the layers around each reference. Not set: with `SIGHET_V5`. Read by gbgpu. (*for the cluster*) |
| `GB_SIGHET_WINDOW_MARGIN` | `1`<br>*whole number* | With it: extra layers on each side. Read by gbgpu. (*for debugging*) |
| `GB_SIGHET_FOLD_MAX_BYTES` | `1073741824`<br>*whole number* | Memory for one batch of references, in bytes. Read by gbgpu. (*for the cluster*) |
| `GB_PHASE_MAX_FUSED` | `1`<br>*1 or 0* | Find the best phase with one likelihood and not with two. Read by gbgpu. (*for debugging*) |
| `GB_SIGHET_GATE_CENTER`<br>in Python: `fit.gb.sighet_gate_center` | `random`<br>*text* | A binary may not go far from its reference. The middle of the allowed region is drawn at `random`, or is where it was at the `start`, which makes posteriors too narrow. |
| `GB_SIGHET_TRUST_DLNA` | `1.5`<br>*number* | Half of the width of this region in the logarithm of the amplitude. 0: no limit. |
| `GB_SIGHET_TRUST_SNR_C` | `30`<br>*number* | Narrower for strong signals: this over the SNR. 0: the same for all. |
| `GB_SIGHET_TRUST_DLNA_MIN` | `0.3`<br>*number* | But not narrower than this. |
| `GB_SIGHET_TRUST_DPHASE` | `0.5`<br>*number* | Half of the width of this region in the phase, in radians. 0: no limit. |
| `GB_SIGHET_TRUST_PHASE_C` | `0`<br>*number* | Wider for weak signals: this over the SNR. 0: the same for all. |
| `GB_SIGHET_TRUST_DPHASE_MAX` | `20`<br>*number* | But not wider than this. |
| `GB_SIGHET_REFRESH_EVERY` | `0`<br>*whole number* | Make new references after so many steps in one call. 0: never. |
| `GB_SIGHET_REFRESH_DPHASE` | `0.5`<br>*number* | With it: only for binaries whose phase moved by more than this. |
| `GB_SIGHET_REFRESH_MIN_BETA` | `0.1`<br>*number* | With it: only for inverse temperatures above this. |
| `GB_SIGHET_ANCHOR_CHECK` | `0`<br>*1 or 0* | Compare the heterodyne with the full likelihood at the reference, in every batch. (*for debugging*) |
| `GB_SIGHET_DRIFT_CHECK` | `0`<br>*1 or 0* | Log how far the binaries went from their references. (*for debugging*) |
| `GB_SIGHET_TIER_SCAN` | empty<br>*text* | Log the error of the heterodyne at these distances from the reference, in radians of phase, with commas. (*for debugging*) |
| `GB_SIGHET_DISSECT` | not set<br>*number* | With it: store the parts of the likelihood when the error is above this. (*for debugging*) |
| `GB_SIGHET_DISSECT_MAX` | `32`<br>*whole number* | With it: at most so many files. (*for debugging*) |
| `GB_SIGHET_DISSECT_RAW` | `0`<br>*1 or 0* | With it: also store the data. (*for debugging*) |
| `GB_SIGHET_SWEEP` | empty<br>*text* | With it: compare other settings of the heterodyne, for example `nt_layer=256;n_cp=512`. (*for debugging*) |
| `GB_SIGHET_SWEEP_BLOCKS` | `2`<br>*whole number* | For `GB_SIGHET_SWEEP`: so many batches. (*for debugging*) |
| `GB_SIGHET_SWEEP_F0` | empty<br>*numbers in Hz* | For `GB_SIGHET_SWEEP`: binaries at these frequencies. (*for debugging*) |
| `GB_SIGHET_SWEEP_F0_TOL_HZ` | `2e-06`<br>*number* | For `GB_SIGHET_SWEEP`: within this, in Hz. (*for debugging*) |
| `GB_SIGHET_SWEEP_MAX_SRC` | `512`<br>*whole number* | For `GB_SIGHET_SWEEP`: at most so many binaries. (*for debugging*) |

## Verification binaries

Read in `globalfit/recipe.py`, `globalfit/staged/compose.py`, `globalfit/stock/erebor/vgb.py`.

| Variable | Default | What it does |
|---|---|---|
| `VGB_TABLE`<br>in Python: `fit.vgb.table` | `auto`<br>*text* | Which table: `mojito`, `public`, or `auto` for that of mojito where it is found. |
| `VGB_OPT_SNR_LIMIT` | `0`<br>*number* | Smallest optimal SNR. 0: none, because these binaries are known to be there. |
| `VGB_SAMPLE_DISTANCE`<br>in Python: `fit.vgb.sample_distance` | yes<br>*yes or no* | Sample the distance and not the amplitude. |
| `VGB_CHIRP_MASS_BASIS`<br>in Python: `fit.vgb.chirp_mass_basis` | yes<br>*yes or no* | Also sample the chirp mass. No: it stays at the value of the table. |
| `VGB_RATIO_INIT_WIDTH`<br>in Python: `fit.vgb.ratio_init_width` | `0.02`<br>*number* | Scatter of r (see `GB_FDOT_ASTRO_RATIO_MAX`) at the start, as a share of its prior, times `VGB_START_FACTOR`. |
| `VGB_BAND_EDGES_MODE`<br>in Python: `fit.vgb.band_edges_mode` | `uniform`<br>*text* | As `GB_BAND_EDGES_MODE`. `preset`: a sub-band around each binary. |
| `VGB_BAND_LAYERS`<br>in Python: `fit.vgb.band_layers` | `8`<br>*whole number* | For `uniform`: join so many sub-bands of the galactic binaries. |
| `VGB_BAND_TARGET_COUNT`<br>in Python: `fit.vgb.band_target_count` | `0`<br>*whole number* | As `GB_BAND_TARGET_COUNT`. |
| `VGB_BAND_MIN_LAYERS`<br>in Python: `fit.vgb.band_min_layers` | `1`<br>*number* | Has no effect any more. |
| `VGB_PRESET_WIDTH_CAP_LAYERS`<br>in Python: `fit.vgb.preset_width_cap_layers` | `8`<br>*number* | For `preset`: widest sub-band, in layers. |
| `VGB_PRESET_SUPPORT_MARGIN`<br>in Python: `fit.vgb.preset_support_margin` | `1`<br>*number* | For `preset`: width, times that of the signal. |

## Galactic binaries: a search beside the sampler, for births

Read in `globalfit/stock/erebor/gb.py`, `globalfit/warmstart/para_search.py`.

| Variable | Default | What it does |
|---|---|---|
| `GB_PARA_SEARCH`<br>in Python: `fit.gb.para_search` | no<br>*yes or no* | Search the residual with many short chains, and draw births from what they find. See docs/gb-para-search.md. |
| `GB_PARA_SEARCH_EVERY_PE`<br>in Python: `fit.gb.para_search_every_pe` | `100`<br>*whole number* | Do it after so many iterations. |
| `GB_PARA_SEARCH_NTEMPS`<br>in Python: `fit.gb.para_search_ntemps` | `8`<br>*whole number* | First part, with the F-statistic: temperatures. |
| `GB_PARA_SEARCH_NWALKERS`<br>in Python: `fit.gb.para_search_nwalkers` | `16`<br>*whole number* | First part: walkers in each sub-band. |
| `GB_PARA_SEARCH_MIN_STEPS`<br>in Python: `fit.gb.para_search_min_steps` | `100`<br>*whole number* | First part: at least so many steps. |
| `GB_PARA_SEARCH_MAX_STEPS`<br>in Python: `fit.gb.para_search_max_steps` | `600`<br>*whole number* | First part: at most so many. |
| `GB_PARA_SEARCH_CONVERGE_TOL`<br>in Python: `fit.gb.para_search_converge_tol` | `0.5`<br>*number* | First part: it ends when the log-likelihood rose by less than this. |
| `GB_PARA_SEARCH_CONVERGE_WINDOW`<br>in Python: `fit.gb.para_search_converge_window` | `50`<br>*whole number* | First part: in so many steps. |
| `GB_PARA_SEARCH_INIT`<br>in Python: `fit.gb.para_search_init` | `comb`<br>*text* | First part: start from a coarse map (`comb`) or from the `prior`. |
| `GB_PARA_SEARCH_INIT_NSKY_MIN`<br>in Python: `fit.gb.para_search_init_nsky_min` | `8`<br>*whole number* | For `comb`: at least so many sky positions. |
| `GB_PARA_SEARCH_INIT_NSKY_MAX`<br>in Python: `fit.gb.para_search_init_nsky_max` | `64`<br>*whole number* | For `comb`: at most so many. |
| `GB_PARA_SEARCH_SCORER`<br>in Python: `fit.gb.para_search_scorer` | `auto`<br>*text* | First part: F-statistic with the signal heterodyne (`auto`) or `chunked`. |
| `GB_PARA_SEARCH_GROUP_BANDS`<br>in Python: `fit.gb.para_search_group_bands` | `0`<br>*whole number* | First part: sub-bands together. 0: as many as the memory allows. (*for the cluster*) |
| `GB_PARA_SEARCH_CLUSTER_RUNGS`<br>in Python: `fit.gb.para_search_cluster_rungs` | `2`<br>*whole number* | Look for groups of samples in so many of the coldest temperatures. |
| `GB_PARA_SEARCH_SPLIT_BINS`<br>in Python: `fit.gb.para_search_split_bins` | `4`<br>*number* | Two groups are two binaries when they are further apart than so many 1/Tobs. |
| `GB_PARA_SEARCH_SNR_MIN`<br>in Python: `fit.gb.para_search_snr_min` | `5`<br>*number* | Smallest SNR of a find. |
| `GB_PARA_SEARCH_DET_FRAC`<br>in Python: `fit.gb.para_search_det_frac` | `0.7`<br>*number* | Smallest SNR measured in the data, over the optimal one. |
| `GB_PARA_SEARCH_MAX_FINDS`<br>in Python: `fit.gb.para_search_max_finds` | `512`<br>*whole number* | Keep at most so many finds of a walker. |
| `GB_PARA_SEARCH_STAGE2_NTEMPS`<br>in Python: `fit.gb.para_search_stage2_ntemps` | `4`<br>*whole number* | Second part, with the likelihood: temperatures. |
| `GB_PARA_SEARCH_STAGE2_STEPS`<br>in Python: `fit.gb.para_search_stage2_steps` | `100`<br>*whole number* | Second part: steps. |

## Galactic binaries: memory and speed on a GPU

Read in `globalfit/moves/gb/bands.py`, `globalfit/moves/gb/in_model.py`, `globalfit/moves/gb/passes.py`, `globalfit/moves/gb/propose.py`, `globalfit/moves/gb/ranks.py`, `globalfit/moves/gb/steps.py`, `globalfit/moves/gb/workspace.py`, `globalfit/stock/erebor/gb.py`.

| Variable | Default | What it does |
|---|---|---|
| `GB_INMODEL_SETUP_BATCH` | `0`<br>*whole number* | References of the signal heterodyne in memory at once. 0: all. (*for the cluster*) |
| `GB_RJ_INMODEL_CHUNK` | `4096`<br>*whole number* | Binaries that take steps together, after births and deaths. (*for the cluster*) |
| `GB_BAND_LL_CHUNK` | `1024`<br>*whole number* | Sub-bands in one batch of their log-likelihoods. (*for the cluster*) |
| `GB_FILL_CHUNK` | `2048`<br>*whole number* | Sub-bands in one batch when their data are loaded. (*for the cluster*) |
| `GB_MEMPOOL_FREE_EACH_ROUND` | `0`<br>*1 or 0* | Give memory back after each round of births and deaths. (*for the cluster*) |
| `GB_INFOMAT_MEMPOOL_FREE` | `0`<br>*1 or 0* | Give memory back before each information matrix. (*for the cluster*) |
| `GB_INMODEL_BATCH_MEMPOOL_FREE` | `1`<br>*1 or 0* | Give memory back between the batches of `GB_INMODEL_SETUP_BATCH`. (*for the cluster*) |
| `GB_BUFFER_PERSIST` | `1`<br>*1 or 0* | Keep the memory of the sub-bands from one call to the next. 0: give it to the other sources. (*for the cluster*) |
| `GB_BUFFER_FIXED_CAPACITY` | `1`<br>*1 or 0* | One size of it for all batches. (*for the cluster*) |
| `GB_BUFFER_FIXED_CAPACITY_TWIN` | `1`<br>*1 or 0* | The same for the exchange between temperatures. (*for the cluster*) |
| `GB_BUFFER_CACHE_PER_SIZE` | `0`<br>*1 or 0* | Without a fixed size: keep one for each size. (*for the cluster*) |
| `GB_BUFFER_CACHE_MAX` | `8`<br>*whole number* | With it: at most so many. (*for the cluster*) |
| `GB_PSD_SHARED_MIRROR`<br>in Python: `fit.gb.psd_shared_mirror` | not set<br>*yes or no* | Keep the noise once for each walker and not for every sub-band. Not set: yes, where the kernels can do it. (*for the cluster*) |
| `GB_PSD_MIRROR_PARITY_PROPOSES`<br>in Python: `fit.gb.psd_mirror_parity_proposes` | `0`<br>*whole number* | With it: compare with the other way in the first so many batches. (*for debugging*) |
| `GB_PSD_MIRROR_PARITY_ROWS`<br>in Python: `fit.gb.psd_mirror_parity_rows` | `64`<br>*whole number* | For this comparison: so many sub-bands. (*for debugging*) |
| `GB_ROUTER_THREADED` | `1`<br>*1 or 0* | Several GPUs in one rank work at the same time. (*for the cluster*) |
| `GB_ROUTER_DEVICE_RESIDENT` | `1`<br>*1 or 0* | Copy between them directly and not through the memory of the computer. (*for the cluster*) |
| `GB_CELL_LABEL_DEFERRED` | `1`<br>*1 or 0* | Write exchanged temperatures into the table of the binaries once for each batch. (*for debugging*) |

## Galactic binaries: checks and debugging

Read in `chunked_het.py`, `globalfit/branchview.py`, `globalfit/moves/addremovemove.py`, `globalfit/moves/emridirectmove.py`, `globalfit/moves/gb/bands.py`, `globalfit/moves/gb/births.py`, `globalfit/moves/gb/diagnostics.py`, `globalfit/moves/gb/optional/caps.py`, `globalfit/moves/gb/passes.py`, `globalfit/moves/gb/search_control.py`, `globalfit/moves/gb/tempering.py`, `globalfit/moves/globalfitmove.py`, `globalfit/moves/mbhbatchedmove.py`, `globalfit/moves/psdmove.py`, `globalfit/moves/sobbhspecialmove.py`, `globalfit/recipe.py`, `globalfit/run.py`, `globalfit/stock/erebor/variants/gb_no_fg.py`.

| Variable | Default | What it does |
|---|---|---|
| `GB_DEBUG`<br>`MBH_DEBUG`<br>`EMRI_DEBUG`<br>`SOBBH_DEBUG`<br>`PSD_DEBUG`<br>`GALFOR_DEBUG`<br>`SGWB_DEBUG`<br>`FG_DEBUG` | `0`<br>*1 or 0* | Checks and plots for this branch. For `erebor.gb_no_fg` also a small, short fit. *Other defaults:* GB with `gb_no_fg(debug=True)` `1`. (*for debugging*) |
| `GB_DEBUG_DIR`<br>`MBH_DEBUG_DIR`<br>`EMRI_DEBUG_DIR`<br>`SOBBH_DEBUG_DIR`<br>`PSD_DEBUG_DIR`<br>`GALFOR_DEBUG_DIR`<br>`FG_DEBUG_DIR`<br>`SGWB_DEBUG_DIR` | GB `./gf_output/gb_debug/`<br>MBH `./gf_output/mbh_debug/`<br>EMRI `./gf_output/emri_debug/`<br>SOBBH `./gf_output/sobbh_debug/`<br>PSD `./gf_output/psd_debug/`<br>GALFOR `./gf_output/galfor_debug/`<br>FG `./gf_output/galfor_debug/`<br>SGWB `./gf_output/sgwb_debug/`<br>*text* | Folder for these plots. (*for debugging*) |
| `GB_DEBUG_PLOT_WALKER`<br>`MBH_DEBUG_PLOT_WALKER`<br>`EMRI_DEBUG_PLOT_WALKER`<br>`SOBBH_DEBUG_PLOT_WALKER`<br>`PSD_DEBUG_PLOT_WALKER`<br>`GALFOR_DEBUG_PLOT_WALKER`<br>`SGWB_DEBUG_PLOT_WALKER`<br>`FG_DEBUG_PLOT_WALKER` | `0`<br>*whole number* | The walker that is plotted. (*for debugging*) |
| `MBH_DEBUG_EVERY`<br>`EMRI_DEBUG_EVERY`<br>`SOBBH_DEBUG_EVERY`<br>`PSD_DEBUG_EVERY`<br>`GALFOR_DEBUG_EVERY`<br>`SGWB_DEBUG_EVERY`<br>`FG_DEBUG_EVERY` | `1`<br>*whole number* | Plot at every so many-th call. (*for debugging*) |
| `MBH_DEBUG_PLOT_LEAF`<br>`EMRI_DEBUG_PLOT_LEAF`<br>`SOBBH_DEBUG_PLOT_LEAF` | not set<br>*whole number* | The source that is plotted. Not set: the first. (*for debugging*) |
| `MBH_DEBUG_LOG`<br>`EMRI_DEBUG_LOG`<br>`SOBBH_DEBUG_LOG` | `1`<br>*1 or 0* | Logarithmic colours. (*for debugging*) |
| `GB_DEBUG_PLOT_BAND` | not set<br>*whole number* | The sub-band that is plotted. Not set: all in the staged run, which makes thousands of plots, and the middle one in `gb_no_fg`. (*for debugging*) |
| `GB_DEBUG_SEQ_PICK` | `first`<br>*first, loudest or a number in mHz* | The binary in it whose steps are plotted. (*for debugging*) |
| `MBH_SWAP_DEBUG`<br>`EMRI_SWAP_DEBUG`<br>`SOBBH_SWAP_DEBUG` | `0`<br>*1 or 0* | Log every exchange between temperatures. (*for debugging*) |
| `MBH_RECORD_DH`<br>`EMRI_RECORD_DH`<br>`SOBBH_RECORD_DH` | `1`<br>*1 or 0* | Store the SNR of each source with every row. *Other defaults:* in an operator that you make yourself `0`. (*for debugging*) |
| `MBH_CHECK_LL`<br>`EMRI_CHECK_LL`<br>`SOBBH_CHECK_LL` | not set<br>*1, 0 or strict* | Compare the fast log-likelihood with the full one at every source, and warn. `strict`: stop. Not set: as `ADDREMOVE_CHECK_LL`. (*for debugging*) |
| `ADDREMOVE_CHECK_LL` | `1`<br>*1, 0 or strict* | The same for black holes, EMRIs and stellar-mass binaries together. (*for debugging*) |
| `MBH_CHECK_LL_EVERY`<br>`EMRI_CHECK_LL_EVERY`<br>`SOBBH_CHECK_LL_EVERY` | not set<br>*whole number* | With it: only at every so many-th time. Not set: as the operator says. (*for debugging*) |
| `MBH_CHECK_LL_TOL`<br>`EMRI_CHECK_LL_TOL`<br>`SOBBH_CHECK_LL_TOL` | MBH `0.5`<br>EMRI `1`<br>SOBBH `0.5`<br>*number* | With it: the largest difference. (*for debugging*) |
| `EMRI_CHECK_LL_MM` | `0.0003`<br>*number* | With it: also allow this share of the SNR squared. (*for debugging*) |
| `ADDREMOVE_ROUNDTRIP` | not set<br>*1 or 0* | Check that subtracting a source and adding it again changes nothing. (*for debugging*) |
| `GF_RESIDUAL_CHECK` | `0`<br>*number* | Compare every residual with the data minus all templates after each operator of your own. 1: to 1e-8 of the largest number in the data; another number: to this fraction. Slow. `fit.check()` does it for every operator. (*for debugging*) |
| `GF_SUBSTATE_CHECK` | `1`<br>*1 or 0* | Check after each operator that the two copies of the cold chain are the same. (*for debugging*) |
| `GB_CELL_LL_CREDIT` | `1`<br>*1 or 0* | Take the change of a sub-band's log-likelihood from the data before and after, and not from the sum of the steps. (*for debugging*) |
| `GB_CELL_LL_REP_TOL` | `0.05`<br>*number* | With it: warn when the two differ by more than this. (*for debugging*) |
| `GB_CELL_LL_TEMP_SCALED` | `1`<br>*1 or 0* | With it: allow more at higher temperatures. (*for debugging*) |
| `GB_ORTHO_LL_CHECK` | `1`<br>*1 or 0* | Check that sub-bands that are worked on together do not disturb each other. (*for debugging*) |
| `GB_ORTHO_LL_TOL` | `0.05`<br>*number* | With it: the largest difference of the log-likelihood. (*for debugging*) |
| `GB_ORTHO_CHECK` | `0`<br>*1 or 0* | Compute the overlap of the closest binaries of such sub-bands. (*for debugging*) |
| `GB_ORTHO_MAX_PAIRS` | `8`<br>*whole number* | With it: so many pairs. (*for debugging*) |
| `GB_ORTHO_TOL` | `0.001`<br>*number* | With it: the largest overlap. (*for debugging*) |
| `GB_INFO_VALIDATE` | `0`<br>*1 or 0* | At the start, compare the information matrix of one binary with its SNR. (*for debugging*) |
| `GB_INDEX_ASSERTS` | `0`<br>*1 or 0* | Check every index before it goes to a kernel. Slow. (*for debugging*) |
| `GB_MULTIGPU_SYNC_DEBUG` | `0`<br>*1 or 0* | Wait for all GPUs after each step. (*for debugging*) |
| `GB_INMODEL_TRACE` | `0`<br>*whole number* | Log every step of one binary. (*for debugging*) |
| `GB_JUMP_TRACE` | `0`<br>*1 or 0* | Log the lengths of the steps in frequency. (*for debugging*) |
| `GB_RJ_TRACE` | not set<br>*1 or 0* | Log every death that is tried in the cold chain. (*for debugging*) |
| `GB_RJ_BIRTH_DEBUG` | not set<br>*1 or 0* | Log why births were refused before their likelihood was computed. (*for debugging*) |
| `GB_LADDER_DEBUG_BAND` | not set<br>*whole number* | Log every exchange between temperatures in this sub-band. (*for debugging*) |
| `GB_LADDER_DEBUG_WALKER` | `0`<br>*whole number* | With it: of this walker. (*for debugging*) |
| `GB_TEMPER_AUDIT` | `0`<br>*1 or 0* | Compare the log-likelihood after the exchange with a new computation. (*for debugging*) |
| `GB_CAP_DIAG` | `0`<br>*1 or 0* | Count pairs of binaries at the edges of the sub-bands. (*for debugging*) |
| `GB_CAP_PW_DIAG` | `0`<br>*1 or 0* | Log the limits on the number of binaries for each walker. (*for debugging*) |
| `GB_CAP_PW_DIAG_MAX` | `20`<br>*whole number* | With it: at most so many lines. (*for debugging*) |
| `GB_CAP_INC_DIAG` | `1`<br>*1 or 0* | Log every limit that rises. (*for debugging*) |
| `GB_CAP_LL_CHECK` | `0`<br>*1 or 0* | Check that the parts of a sub-band add up to its log-likelihood. (*for debugging*) |
| `GB_CAP_LL_CHECK_TOL` | `1e-06`<br>*number* | With it: the largest difference, as a share. (*for debugging*) |
| `GB_SEARCH_STAGE_DIAG` | `0`<br>*1 or 0* | Log each walker and sub-band that goes to the second part of the search. (*for debugging*) |
| `GB_SEARCH_STAGE_DIAG_MAX` | `20`<br>*whole number* | With it: at most so many lines. (*for debugging*) |
| `GB_UNIT_POOL_LOG_EVERY` | `25`<br>*whole number* | Log the memory of the GPU after so many batches. 0: never. (*for debugging*) |
| `GB_LAYER_CHI2` | not set<br>*1 or 0* | Log the power of the residual in each layer at the start. (*for debugging*) |

## Timing and memory of a run

Read in `globalfit/memwatch.py`, `utils/stagetimer.py`.

| Variable | Default | What it does |
|---|---|---|
| `GF_STAGE_TIMING`<br>in Python: `fit.general.stage_timing` | `off`<br>*text* | Log the time of the parts of a run: `off`, `on`, or `exact`, which waits for the GPU and is slower. (*for the cluster*) |
| `GF_MOVE_TIMING` | `0`<br>*1 or 0* | Older: as `GF_STAGE_TIMING=on`. (*for the cluster*) |
| `GF_MOVE_TIMING_SYNC` | `0`<br>*1 or 0* | Older: with `GF_MOVE_TIMING`, as `GF_STAGE_TIMING=exact`. (*for the cluster*) |
| `GB_PROP_TIMING_SYNC` | `0`<br>*1 or 0* | Older: as `GF_STAGE_TIMING=exact`. (*for the cluster*) |
| `MBHTDIONFLY_TIMING` | `0`<br>*1 or 0* | Older: as `GF_STAGE_TIMING=exact`. (*for the cluster*) |
| `GF_MEMWATCH` | yes<br>*yes or no* | Log the memory of the computer during the run. (*for the cluster*) |
| `GF_MEMWATCH_PERIOD` | `30`<br>*number* | With it: look after so many seconds. (*for the cluster*) |
| `GF_MEMWATCH_FAST_PERIOD` | `5`<br>*number* | With it: seconds when memory is short. (*for the cluster*) |
| `GF_MEMWATCH_PRESS_FRAC` | `0.3`<br>*number* | With it: short means less free than this share. (*for the cluster*) |
| `GF_MEMWATCH_DELTA_GB` | `2`<br>*number* | With it: log a change of this many GB. (*for the cluster*) |
| `GF_MEMWATCH_HEARTBEAT_S` | `600`<br>*number* | With it: log a line at least after so many seconds. (*for the cluster*) |
| `GF_MEMWATCH_TOP_S` | `600`<br>*number* | With it: log the largest processes after so many seconds. (*for the cluster*) |
| `GF_MEMWATCH_LOW_FRAC` | `0.15`<br>*number* | With it: below this free share, log them more often. (*for the cluster*) |
| `GF_MEMWATCH_LOW_S` | `15`<br>*number* | With it: then after so many seconds. (*for the cluster*) |
| `GF_MEMWATCH_DUMP` | yes<br>*yes or no* | With it: then also log what the largest process is doing. (*for the cluster*) |
| `GF_MEMWATCH_DUMP_GAP_S` | `120`<br>*number* | With it: at most once in so many seconds. (*for the cluster*) |

## The page that shows a run

Read in `globalfit/monitor/__init__.py`, `globalfit/monitor/_add_info.py`, `globalfit/monitor/_generator.py`, `globalfit/monitor/_png.py`, `globalfit/monitor/_short.py`, `globalfit/monitor/build_truth.py`, `globalfit/monitor/hooks.py`, `globalfit/monitor/rank.py`, `globalfit/residual_snapshot.py`, `globalfit/warmstart/self_refit.py`.

| Variable | Default | What it does |
|---|---|---|
| `GF_MONITOR_AFTER_SAVE` | `0`<br>*1 or 0* | Make the page during the run, after a save. (*for the cluster*) |
| `GF_MONITOR_RANK` | no<br>*yes or no* | A rank of its own makes it, so that no save has to wait. (*for the cluster*) |
| `GF_MONITOR_ITER` | `1`<br>*whole number* | After every so many-th save. (*for the cluster*) |
| `GF_MONITOR_PAGE` | `1`<br>*1 or 0* | Make the page. (*for the cluster*) |
| `GF_MONITOR_PAGE_SHORT` | `0`<br>*1 or 0* | Make a short one in its place, in less than a minute. (*for the cluster*) |
| `GF_MONITOR_SNAPSHOT` | `1`<br>*1 or 0* | Also make a small archive of the run. (*for the cluster*) |
| `GF_MONITOR_SNAPSHOT_SHORT` | `0`<br>*1 or 0* | With only what the short page needs. (*for the cluster*) |
| `GF_MONITOR_SNAPSHOT_FSTAT` | `0`<br>*1 or 0* | Also with the maps of the F-statistic. (*for the cluster*) |
| `GF_MONITOR_OUT` | not set<br>*text* | File of the page. Not set: beside the folder of the run. (*for the cluster*) |
| `GF_MONITOR_TIMEOUT` | `1800`<br>*number* | Give up after so many seconds. (*for the cluster*) |
| `GF_MONITOR_WARN_FRAC` | `0.25`<br>*number* | Warn when it takes more than this share of the time between two saves. (*for the cluster*) |
| `GF_MONITOR_SUBPROCESS` | no<br>*yes or no* | Make it in a process of its own. (*for the cluster*) |
| `GF_MONITOR_ADD_INFO` | not set<br>*folders, with colons* | Folders of other runs that are drawn in the same plots. `none`: no others. (*for the cluster*) |
| `GF_MONITOR_MATCH_STATS` | `1`<br>*1 or 0* | Show which binaries of the catalogue were found. (*for the cluster*) |
| `GF_MONITOR_MATCH_MM` | `0.8`<br>*number* | Found: an overlap above this. (*for the cluster*) |
| `GF_MONITOR_USETEX` | no<br>*yes or no* | Write the text in the plots with LaTeX. (*for the cluster*) |
| `GF_MONITOR_PNG_QUANTIZE` | yes<br>*yes or no* | Make the plots smaller by using fewer colours. (*for the cluster*) |
| `GF_RESIDUAL_SNAPSHOT_EVERY` | `3`<br>*whole number* | Write the residual for the page after so many iterations. 0: never. (*for the cluster*) |
| `MOJITO_INFO_PATH` | not set<br>*text* | Folder with the catalogues and the data of mojito, for the page. Not set: it is looked for where the run had its data. (*for the cluster*) |
| `MOJITO_CAT` | not set<br>*text* | Catalogue of the galactic binaries, or its folder, for the page. (*for the cluster*) |
| `ITERATION` | not set<br>*whole number* | For `python -m lisatools.globalfit.monitor.build_truth`: the row of the store whose noise is used for the SNR. (*for the cluster*) |

## The library

Read in `analysiscontainer.py`, `detector.py`, `domains.py`, `globalfit/diagnosticplot.py`, `response/tdionfly.py`.

| Variable | Default | What it does |
|---|---|---|
| `LISATOOLS_ORBITS_CACHE` | `1`<br>*1 or 0* | Orbits from the same file share their tables. 0: each has its own. (*for debugging*) |
| `LISATOOLS_USETEX` | `0`<br>*1 or 0* | Write the text in the plots with LaTeX. Slow. |
| `LISATOOLS_WDM_CLEAR_FFT_CACHE` | no<br>*yes or no* | Forget the plans of the FFT on a GPU after each transform, to save memory. Read when lisatools is imported. (*for the cluster*) |
| `LISATOOLS_VERBOSE` | not set<br>*1 or 0* | Messages of the compiled code for the response. (*for debugging*) |
| `WDM_BUILD_KIND` | `n_ref_only`<br>*text* | How a table of wavelets is made: `n_ref_only`, or the older `per_n`. Read when lisatools is imported. (*for debugging*) |
| `WDM_LOOKUP_INTERP` | `linear`<br>*text* | Interpolation in such a table: `linear`, `cubic` or `spline`. Read when lisatools is imported. |
| `ACA_REPACK_FREE_BLOCKS` | `1`<br>*1 or 0* | Give memory of the GPU back when the data of the walkers are put together. (*for the cluster*) |

## Other programs

Read in `globalfit/check.py`, `globalfit/communication/ranks.py`, `globalfit/memwatch.py`, `globalfit/monitor/_generator.py`, `globalfit/monitor/build_truth.py`, `globalfit/monitor/from_tar.py`, `globalfit/monitor/rank.py`, `globalfit/warmstart/match_referee.py`, `globalfit/warmstart/opt_snr.py`, `jax/configure.py`.

| Variable | Default | What it does |
|---|---|---|
| `MOJITO_CACHE_DIR` | not set<br>*text* | Folder in which the package mojito keeps its files. (*for the cluster*) |
| `CUDA_VISIBLE_DEVICES` | not set<br>*numbers, as 0,1* | The GPUs that a process can see. Each rank sets it for itself. (*for the cluster*) |
| `XLA_PYTHON_CLIENT_PREALLOCATE` | `false`<br>*true or false* | Whether JAX takes most of the memory of the GPU at once. lisatools sets `false`, unless you set it. *Other defaults:* JAX alone `true`. (*for the cluster*) |
| `XLA_PYTHON_CLIENT_MEM_FRACTION` | not set<br>*number* | The share that JAX takes. (*for the cluster*) |
| `OMP_NUM_THREADS`<br>`OPENBLAS_NUM_THREADS` | `1`<br>*whole number* | Threads for linear algebra. The programs that make a warm start set 1, unless you set it. (*for the cluster*) |
| `VECLIB_MAXIMUM_THREADS` | `1`<br>*whole number* | The same on a Mac. (*for the cluster*) |
| `TMPDIR` | `/tmp`<br>*text* | Folder for temporary files. (*for the cluster*) |
| `SLURM_JOB_ID` | not set<br>*whole number* | Number of the job. Only read, for names of files. (*for the cluster*) |
| `PMI_RANK`<br>`PMIX_RANK`<br>`OMPI_COMM_WORLD_RANK`<br>`SLURM_PROCID` | not set<br>*whole number* | Number of a rank, among all of them. Only read. (*for the cluster*) |
| `MPI_LOCALRANKID`<br>`PMI_LOCAL_RANK`<br>`OMPI_COMM_WORLD_LOCAL_RANK`<br>`MV2_COMM_WORLD_LOCAL_RANK`<br>`SLURM_LOCALID` | not set<br>*whole number* | Number of a rank on its computer. Only read. (*for the cluster*) |
| `HDF5_USE_FILE_LOCKING` | not set<br>*TRUE or FALSE* | Whether HDF5 locks its files. The launchers set `FALSE`. Read by HDF5. (*for the cluster*) |

## Job scripts in scripts/flagship

Read in `cmd/globalfit.py`.

| Variable | Default | What it does |
|---|---|---|
| `NGPUS` | `4`<br>*whole number* | Number of GPUs of the job: 2, 4 or 8. (*job script*) |
| `NODES` | not set<br>*whole number* | Number of computers. Not set: from `NGPUS`. (*job script*) |
| `PARTITION` | not set<br>*text* | Partition of the cluster. Not set: from `NGPUS`. (*job script*) |
| `STORE_DIR` | not set<br>*text* | Folder of the run. It becomes `FILE_STORE_DIR`. Not set: that of the script. (*job script*) |
| `GF_SEED_STORE` | not set<br>*text* | Store of the earlier run. The warm start and the first noise come from it. (*job script*) |
| `V9_PIN_REQUIRED` | `0`<br>*1 or 0* | Stop when the noise cannot be taken from it. (*job script*) |
| `GPU_SAMPLE_SEC` | `5`<br>*whole number* | The use of the GPUs is written to a file after so many seconds. (*job script*) |
| `I_MPI_FABRICS` | not set<br>*text* | How the ranks talk to each other. Set by the script. Read by Intel MPI. (*job script*) |
| `FI_PROVIDER` | not set<br>*text* | The same. Read by libfabric. (*job script*) |
| `I_MPI_HYDRA_BOOTSTRAP` | not set<br>*text* | How the ranks are started. Set by the script. Read by Intel MPI. (*job script*) |
| `I_MPI_JOB_RESPECT_PROCESS_PLACEMENT` | not set<br>*1 or 0* | Set to 0 by the script, which places the ranks itself. Read by Intel MPI. (*job script*) |

## Older names

They still work, with a warning.

| Older name | Now |
|---|---|
| `GF_NUM_ITER` | `NUM_ITERATIONS` |
| `DATA_PROCESSOR` | `DATA_MODE` |
| `MAKE_PLOTS` | `MAKE_DIAGNOSTIC_PLOTS` |
| `WAVELET_DUR_MIN` | `WAVELET_DURATION_MIN` |
| `WAVELET_DUR_MAX` | `WAVELET_DURATION_MAX` |
| `ALL_SOURCES_SGWB` | `FIT_SGWB` |
| `GB_F0MC_GMM_PRIOR` | `GB_USE_ASTROPHYSICAL_F0_MC_PRIOR` |

## Removed

They have no effect, and the first fit says so.

| Variable | Why |
|---|---|
| `MIDIT_CHECKPOINT` | The mid-iteration checkpoint was removed. A run resumes from the last row of its store; to lose less work, let it store rows more often (see 'How often a run saves' in the stock global fits page of the documentation). |
| `GB_LADDER_HOT_RATIO` | No ready-made fit ever used it. GB_NTEMPS gives the number of temperatures of the galactic binaries, and fit.gb.betas the temperatures themselves. |
| `GB_LADDER_HOT_FROM` | No ready-made fit ever used it. GB_NTEMPS gives the number of temperatures of the galactic binaries, and fit.gb.betas the temperatures themselves. |
| `GB_LADDER_PIN_LAST` | No ready-made fit ever used it. GB_NTEMPS gives the number of temperatures of the galactic binaries, and fit.gb.betas the temperatures themselves. |

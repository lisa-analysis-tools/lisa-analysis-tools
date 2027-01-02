<!-- Made from src/lisatools/utils/env_register.py. Change that file, and then run: python -m tests.reference.env_reads -->

# Environment variables

All 987 variables that change something in lisatools, from one list, the *register*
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
- **Other defaults in some fits** stand behind the first one, with the name of the fit.
- **The last column** says what a variable is for. *fit*: it changes what is sampled, or how. *cluster*: memory, devices, files, and
  the watching of a run. *debugging*: checks, and ways back to older code. *job script*: only the scripts in `scripts/flagship` read it.

Variables without an attribute in Python work only as variables so far.


## The run

Read in `globalfit/singlewalker.py`, `globalfit/staged/compose.py`, `globalfit/staged/describe.py`, `globalfit/staged/settings.py`, `globalfit/stock/base.py`, `globalfit/stock/erebor/fit.py`, `globalfit/stock/erebor/variants/all_sources.py`, `globalfit/stock/erebor/variants/blank.py`, `globalfit/stock/erebor/variants/full_year_combined.py`, `globalfit/stock/erebor/variants/gb_no_fg.py`, `globalfit/stock/erebor/variants/noise.py`, `globalfit/stock/erebor/variants/noise_mojito.py`, `globalfit/stock/erebor/variants/vgb.py`.

| Variable | Value: default | What it does | In Python | For |
|---|---|---|---|---|
| `NUM_ITERATIONS` | whole number: `500`; with `GB_DEBUG=1` `4` | Iterations of the sampler, which is the number of stored rows. | `fit.general.num_iterations` | fit |
| `NITER` | whole number: not set | Another name for `NUM_ITERATIONS`, in the staged run only. |  | fit |
| `NWALKERS` | whole number: `4`; in `full_year_combined` `6`; with `GB_DEBUG=1` `3`; in the staged run `16` | Number of walkers. | `fit.general.nwalkers` | fit |
| `NTEMPS` | whole number: not set; in `blank` `2` | Only for `erebor.blank`: temperatures of the branches that you add. Every other fit refuses it, because each branch has a number of its own (`GB_NTEMPS`, ...). | `fit.general.ntemps` | fit |
| `FILE_STORE_DIR` | text: `./gf_output/`; in `singlewalker` `./gf_output_single_walker/`; in `blank` `./gf_output_blank/`; in `gb_no_fg` `./gf_output_gb_no_fg/`; in `noise` `./gf_output_noise/`; in `noise_mojito` `./gf_output_noise_mojito/` or `./gf_output_noise_galfor_mojito/`; in `vgb` `./gf_output_vgb/` | Folder for the store, the logs and the plots. | `fit.general.file_store_dir` | fit |
| `BASE_FILE_NAME` | text: `erebor_run`; in `singlewalker` `single_walker_fit`; in `all_sources` `global_fit_smoke_test`; in `blank` `blank_fit`; in `full_year_combined` `full_year_combined_run`; in `gb_no_fg` `gb_no_fg_test_2`; in `noise` `noise_smoke_test`; in `noise_mojito` `noise_mojito` or `noise_galfor_mojito`; in `vgb` `vgb_test_1` | Beginning of the names of the files of the run. | `fit.general.base_file_name` | fit |
| `BACKUP_ITER` | whole number: `1` | A backup copy of the store is made at every so many-th save. | `fit.general.backup_iter` | fit |
| `HOT_ROWS_EVERY` | whole number: `10` | Of the hot temperatures of the galactic binaries the store keeps every so many-th row, and always the last one. | `fit.general.hot_rows_every` | fit |
| `ON_OTHER_DATA` | text: `refuse` | When a store would be continued with other data or on another grid: `refuse` or `warn`. | `fit.general.on_other_data` | fit |
| `VERBOSE` | yes or no: no | Show the messages on the screen. Without it they are only in the log files of the run. | `fit.general.verbose` | fit |
| `PROGRESS` | yes or no: not set | Show a progress bar. Not set: as `VERBOSE`. | `fit.general.progress` | fit |
| `MAKE_DIAGNOSTIC_PLOTS` | yes or no: yes | Make the plots of Eryn during the run. | `fit.general.make_diagnostic_plots` | fit |
| `PLOT_ITERATIONS` | whole number: `100` | Iterations between two rounds of these plots. | `fit.general.plot_iterations` | fit |
| `LIKELIHOOD_SOURCE_ONLY` | yes or no: no | Leave the normalization of the noise out of the likelihood. Only for a fit that does not sample the noise. | `fit.general.likelihood_source_only` | fit |

## Devices and MPI ranks

Read in `globalfit/communication/ranks.py`, `globalfit/moves/gb/propose.py`, `globalfit/moves/walkerfanout.py`, `globalfit/recipe.py`, `globalfit/run.py`, `globalfit/stock/erebor/fit.py`.

| Variable | Value: default | What it does | In Python | For |
|---|---|---|---|---|
| `USE_GPU` | yes or no: not set | Run on a GPU. Not set: yes if there is one. | `fit.general.use_gpu` | cluster |
| `GPU_BACKEND` | text: `auto` | `cuda11x`, `cuda12x`, `cuda13x`, or `auto` for the one that is installed. | `fit.general.gpu_backend` | cluster |
| `GPUS` | numbers, as 0,1: not set | The GPUs to use. Not set: the first one. | `fit.general.gpus` | cluster |
| `GPUS_PER_RANK` | whole number: not set | GPUs that one rank uses for its walkers. Not set: from the numbers of GPUs and ranks. | `fit.general.gpus_per_rank` | cluster |
| `RANKS_PER_GPU` | whole number: `1` | Ranks that share one GPU. | `fit.general.ranks_per_gpu` | cluster |
| `RANKS_PER_BLOCK` | whole number: not set | Ranks that share the same walkers. Not set: from the numbers of walkers and ranks. | `fit.general.ranks_per_block` | cluster |
| `GF_GPU_ROUTING` | yes or no: no | Allow more ranks than walkers: the sources of a walker are split over several GPUs. |  | cluster |
| `GF_ONE_WALKER_REPLICAS` | 1 or 0: `1` | Allow several ranks for a fit with one walker. |  | cluster |
| `GF_LEGACY_RANK_LAYOUT` | 1 or 0: `0` | The older layout, in which one rank samples with all GPUs. |  | cluster |
| `GF_LAYOUT_DRY_RUN` | 1 or 0: `0` | Print what each rank would do and stop before the data are loaded. |  | cluster |
| `MBH_LIKELIHOOD_FANOUT`<br>`EMRI_LIKELIHOOD_FANOUT`<br>`SOBBH_LIKELIHOOD_FANOUT`<br>`PSD_LIKELIHOOD_FANOUT`<br>`GALFOR_LIKELIHOOD_FANOUT`<br>`SGWB_LIKELIHOOD_FANOUT`<br>`GB_LIKELIHOOD_FANOUT`<br>`VGB_LIKELIHOOD_FANOUT` | 1 or 0: not set | With several ranks for the same walkers: share the likelihoods of this branch out to them. Not set: as the move says, which is yes. |  | cluster |
| `GB_PROPOSE_ORCHESTRATE` | 1 or 0: `0` | Send the steps of the galactic binaries through the code for several ranks also when there is only one. For tests. |  | debugging |
| `GF_FANOUT_DIGEST` | 1 or 0: `0` | Log a line in every iteration that shows whether all ranks have the same state. |  | debugging |

## Data

Read in `globalfit/monitor/_generator.py`, `globalfit/preprocessing.py`, `globalfit/staged/compose.py`, `globalfit/stock/erebor/fit.py`, `globalfit/stock/erebor/injections.py`, `globalfit/stock/erebor/source_runtime.py`, `globalfit/stock/erebor/variants/all_sources.py`, `globalfit/stock/erebor/variants/blank.py`, `globalfit/stock/erebor/variants/full_year_combined.py`, `globalfit/stock/erebor/variants/noise.py`, `globalfit/stock/erebor/variants/noise_mojito.py`, `globalfit/warmstart/match_referee.py`, `globalfit/warmstart/noise_pin.py`.

| Variable | Value: default | What it does | In Python | For |
|---|---|---|---|---|
| `DATA_MODE` | text: `mojito`; in `blank` `synthetic` | `mojito`: the mojito data. `synthetic`: signals and noise made by lisatools. `sangria`: the LDC2 data, in `all_sources` only. | `fit.general.data_mode` | fit |
| `DATA_PROCESSOR` | text: `mojito` | The older name of `DATA_MODE`. The two fits `noise_mojito` and `noise_galfor_mojito` read only this one, and only `mojito` is possible there. | `fit.general.data_mode` | fit |
| `MOJITO_DATA_PATH` | text: `~/.mojito_cache/brickmarket/mojito_light_v1_0_0/`; when a warm start is made `~/.mojito_cache/brickmarket/mojito_light_v1_0_0` | Folder of the mojito data, the one that contains `data/`. | `fit.general.mojito_data_path` | fit |
| `MOJITO_COMBINED_FILE` | text: empty | One file with the signals of all sources. Not set: it is looked for in `MOJITO_DATA_PATH`. |  | fit |
| `MOJITO_GALFOR_FILE` | text: empty | One file with the signal of the galactic foreground. Not set: it is looked for in `MOJITO_DATA_PATH`. |  | fit |
| `SOURCE_TYPES` | names, as NOISE,GB: not set | Streams of the mojito data that are added up, in the staged run. Not set: `NOISE,GB,VGB` and the classes with `MBHB_IDS`, `EMRI_IDS`, `SOBHB_IDS`. | `fit.general.source_types` | fit |
| `MBHB_IDS`<br>`EMRI_IDS`<br>`SOBHB_IDS` | numbers, as 2,5,16: not set | Numbers of the sources of this class in the mojito catalogue that are fitted. Not set: none; in `full_year_combined` EMRI 1. | `fit.general.mojito_source_ids` | fit |
| `NOISE_FILE` | text: not set | File with the mojito noise. Not set: it is looked for in `MOJITO_DATA_PATH`. | `fit.general.noise_file` | fit |
| `PSD_FROM_NOISE_FILE` | yes or no: not set | Fits with fixed noise: read its level from the noise file. Not set: yes if the file is found. | `fit.general.psd_from_noise_file` | fit |
| `LDC_SOURCE_FILE` | text: `LDC2_sangria_training_v2.h5` | File for `DATA_MODE=sangria`. | `fit.general.ldc_source_file` | fit |
| `SYNTHESIZE_MISSING_BRICKS` | yes or no: no | When the mojito file of a source is missing, make its signal from the catalogue and do not stop. | `fit.general.synthesize_missing_bricks` | fit |
| `ADD_INSTRUMENT_NOISE` | yes, no, mojito or synthetic: `1` | Add instrument noise to the data: that of mojito, synthetic noise, or none. Yes: that of mojito where it is found. | `fit.general.add_instrument_noise` | fit |
| `INCLUDE_NOISE` | yes or no: no | `erebor.blank`: draw noise. Without it the data are zero. | `fit.general.include_noise` | fit |
| `NOISE_SEED` | whole number: `0` | Seed of the synthetic noise. | `fit.general.noise_seed` | fit |
| `SYNTHETIC_INJECTIONS` | text: not set | Which synthetic sources: `stock`, a fixed list, or `prior`, drawn from the prior. Not set: `stock`, or `prior` when mojito data were asked for and are not there. | `fit.general.synthetic_injections` | fit |
| `SYNTHETIC_INJECTION_SEED` | whole number: `1234` | Seed for the draws from the prior. | `fit.general.synthetic_injection_seed` | fit |
| `SYNTHETIC_INJECTION_BACKEND` | text: `cpu` | Where the synthetic signals are made: `cpu`, `gpu`, `auto`, or the name of a backend. | `fit.general.synthetic_injection_backend` | fit |
| `GB_SYNTH_N_SPARSE` | whole number: not set | Points in time for synthetic galactic binaries in the frequency domain. Not set: from the length of the data. |  | fit |
| `CHOP_WINDOW` | yes or no: no | `full_year_combined` with one source: analyse only a piece of the data around it. | `fit.general.chop_window` | fit |

## Grid, band and window

Read in `globalfit/staged/compose.py`, `globalfit/stock/erebor/fit.py`, `globalfit/stock/erebor/variants/all_sources.py`, `globalfit/stock/erebor/variants/blank.py`, `globalfit/stock/erebor/variants/full_year_combined.py`, `globalfit/stock/erebor/variants/gb_no_fg.py`, `globalfit/stock/erebor/variants/noise.py`, `globalfit/stock/erebor/variants/noise_mojito.py`, `globalfit/stock/erebor/variants/vgb.py`.

| Variable | Value: default | What it does | In Python | For |
|---|---|---|---|---|
| `TOBS_TARGET` | number: `7776000`; with `GB_DEBUG=1` `259200` | Length of the data in seconds. The grid comes close to it. | `fit.general.tobs_target` | fit |
| `WAVELET_DURATION_MIN` | number: `3600`; in `full_year_combined` `40000` | Shortest wavelet, in seconds, when the grid is chosen. | `fit.general.wavelet_duration_min` | fit |
| `WAVELET_DURATION_MAX` | number: `4400`; in `full_year_combined` `48000` | Longest wavelet, in seconds. | `fit.general.wavelet_duration_max` | fit |
| `NF` | whole number: `1440` | Layers in frequency, in `noise_mojito`. With `NT` it takes the place of `TOBS_TARGET`. | `fit.general.nf` | fit |
| `NT` | whole number: `2160` | Points in time of a layer, in `noise_mojito`. | `fit.general.nt` | fit |
| `MIN_FREQ` | number: `0.0001`; in `all_sources` `0.00025`; in `blank` not set; in `gb_no_fg` `0.006`; in `noise` `0.0003`; in `noise_mojito` `0.00025`; in `vgb` `0.0002` | Lower end of the analysed band, in Hz. | `fit.general.min_freq` | fit |
| `MAX_FREQ` | number: `0.025`; in `blank` `0.008`; in `noise` `0.008`; in `vgb` `0.007` | Upper end of the analysed band, in Hz. | `fit.general.max_freq` | fit |
| `WINDOW_TUKEY_ALPHA` | number: `0.05` | Share of the data under the taper of the Tukey window. Counts only when `WINDOW_TAPER_WAVELETS` is 0. | `fit.general.window_tukey_alpha` | fit |
| `WINDOW_TAPER_WAVELETS` | whole number: `2`; in `blank` `0` | Length of the taper at each end, in wavelets. It does not grow with the data. | `fit.general.window_taper_wavelets` | fit |
| `EDGE_CROP_WAVELETS` | whole number: not set; in `all_sources` `20`; in `full_year_combined` `20`; in `noise_mojito` `20` | Wavelets at each end of the data that the likelihood leaves out. Not set: from the window. | `fit.general.edge_crop_wavelets` | fit |

## Noise: model and priors

Read in `cmd/globalfit.py`, `globalfit/monitor/_generator.py`, `globalfit/run.py`, `globalfit/staged/compose.py`, `globalfit/stock/erebor/noise.py`, `globalfit/stock/erebor/variants/all_sources.py`, `globalfit/stock/erebor/variants/noise.py`, `globalfit/stock/erebor/variants/noise_mojito.py`.

| Variable | Value: default | What it does | In Python | For |
|---|---|---|---|---|
| `UNEQUAL_ARM` | yes or no: yes | Model the instrument noise with the real length of each arm. | `fit.general.unequal_arm` | fit |
| `UNEQUAL_ARM_STRIDE` | whole number: `200` | Of the table of the arm lengths, every so many-th point is used. The table has a point every 2.5 s. | `fit.general.unequal_arm_stride` | fit |
| `WDM_PSD_METHOD` | text: `layer_calibrated`; in `noise` not set | How the noise is brought onto the wavelet grid: `fold` is exact, `layer_constant` and `layer_calibrated` are faster. | `fit.general.wdm_psd_method` | fit |
| `FIT_SGWB` | yes or no: no | Also fit a stochastic background with a power law. | `fit.general.fit_sgwb` | fit |
| `JOINT_NOISE_MOVE` | yes or no: no | One move for the instrument and the foreground together. Needs `PSD_NTEMPS` equal to `GALFOR_NTEMPS`. | `fit.general.joint_noise_move` | fit |
| `PSD_BUILD_THREADS` | whole number: `1` | CPU threads that build the noise of the walkers. | `fit.general.psd_build_threads` | cluster |
| `KEEP_NOISE_ESTIMATES` | yes or no: no | `noise_mojito`: keep the noise estimate of the mojito file and the raw noise. | `fit.general.keep_noise_estimates` | fit |
| `GALFOR_MODULATION_PATH` | text: `auto`; in `noise` not set | File with the change of the foreground over the year. `auto`: the one in lisatools. `none`: no change over the year. | `fit.general.galfor_modulation_path` | fit |
| `GALFOR_MODULATION_T0` | data or a time in s: not set | Time at which this table begins. `data`: the first sample. Not set: `data` for the table in lisatools, else the times are those of the data. | `fit.general.galfor_modulation_t0` | fit |
| `PSD_LOG_SAMPLING`<br>`GALFOR_LOG_SAMPLING` | yes or no: PSD no, GALFOR yes | Sample the logarithm of the noise levels. For the foreground: of all its parameters but alpha. | `log_sampling` of the branch | fit |
| `GALFOR_ALPHA_MAX` | number: not set | Upper end of the prior of the slope alpha of the foreground. Not set: 20. |  | fit |
| `GALFOR_FREQ_PRIOR` | two numbers in Hz, as 1e-4,1e-2: not set | Prior range of the three frequencies of the foreground (f_k, f_1, f_2) together. |  | fit |
| `GALFOR_FK_PRIOR` | two numbers in Hz: not set | Prior range of the knee frequency f_k alone. |  | fit |
| `GALFOR_F1_PRIOR` | two numbers in Hz: not set | Prior range of f_1 alone. |  | fit |
| `GALFOR_F2_PRIOR` | two numbers in Hz: not set | Prior range of f_2 alone. |  | fit |
| `PSD_START_PARAMS`<br>`GALFOR_START_PARAMS` | numbers, with commas: not set | Start every walker at these values. Instrument: Soms_d and Sa_a, not squared. Foreground: amplitude, f_k, alpha, f_1, f_2. Never logarithms. |  | fit |
| `PSD_FIXED_PARAMS`<br>`GALFOR_FIXED_PARAMS` | numbers, with commas: not set | Staged run without noise moves: the fixed noise, in the same form as `PSD_START_PARAMS` and `GALFOR_START_PARAMS`. | `fit.general.fixed_psd_kwargs` | fit |
| `PSD_TRUTH` | two numbers: not set | The true Soms_d and Sa_a of the noise in the data, for the lines in the plots. Not set: those fitted to the mojito noise. |  | fit |
| `MOJITO_PSD_REFERENCE_FIT_UNEQUAL_ARM` | 1 or 0: `1` | These reference levels were fitted with the real arm lengths. 0: the older fit with equal arms, to continue a run that began with it. |  | fit |
| `MOJITO_PSD_FIT_UNEQUAL_ARM` | 1 or 0: not set | The older name of `MOJITO_PSD_REFERENCE_FIT_UNEQUAL_ARM`. |  | fit |

## Temperatures and steps, for sources and noise

Read in `globalfit/moves/addremovemove.py`, `globalfit/moves/eigen_table_persist.py`, `globalfit/moves/psdmove.py`, `globalfit/recipe.py`, `globalfit/staged/settings.py`, `globalfit/stock/erebor/emri.py`, `globalfit/stock/erebor/gb.py`, `globalfit/stock/erebor/mbh.py`, `globalfit/stock/erebor/noise.py`, `globalfit/stock/erebor/sobbh.py`, `globalfit/stock/erebor/source_runtime.py`, `globalfit/stock/erebor/stochastic.py`, `globalfit/stock/erebor/variants/gb_no_fg.py`, `globalfit/stock/erebor/vgb.py`.

| Variable | Value: default | What it does | In Python | For |
|---|---|---|---|---|
| `PSD_NTEMPS`<br>`GALFOR_NTEMPS`<br>`SGWB_NTEMPS`<br>`MBH_NTEMPS`<br>`EMRI_NTEMPS`<br>`SOBBH_NTEMPS`<br>`GB_NTEMPS`<br>`VGB_NTEMPS` | whole number: PSD `12`, GALFOR `12`, SGWB `12`, MBH `8`, EMRI `12`, SOBBH `8`, GB `24`, VGB `8`; GB with `GB_DEBUG=1` `2` | Number of temperatures of this branch. | `ntemps` of the branch | fit |
| `PSD_NUM_PROP_REPEATS`<br>`GALFOR_NUM_PROP_REPEATS`<br>`SGWB_NUM_PROP_REPEATS`<br>`MBH_NUM_PROP_REPEATS`<br>`EMRI_NUM_PROP_REPEATS`<br>`SOBBH_NUM_PROP_REPEATS` | whole number: PSD `10`, GALFOR `10`, SGWB `50`, MBH `25`, EMRI `25`, SOBBH `25` | Steps in each iteration. For the sources: steps of each source. | `num_prop_repeats` of the branch | fit |
| `PSD_INNER_MOVE_KIND`<br>`GALFOR_INNER_MOVE_KIND`<br>`SGWB_INNER_MOVE_KIND`<br>`MBH_INNER_MOVE_KIND`<br>`EMRI_INNER_MOVE_KIND`<br>`SOBBH_INNER_MOVE_KIND` | text: PSD not set, GALFOR not set, SGWB not set, MBH `eigen`, EMRI `eigen`, SOBBH `eigen` | `eigen`: steps along the axes of the information matrix. `stretch`: the stretch move. Not set, for the noise: from the number of walkers. | `inner_move_kind` of the branch | fit |
| `PSD_EIGEN_REFRESH`<br>`GALFOR_EIGEN_REFRESH`<br>`SGWB_EIGEN_REFRESH`<br>`MBH_EIGEN_REFRESH`<br>`EMRI_EIGEN_REFRESH`<br>`SOBBH_EIGEN_REFRESH` | whole number: `10` | The information matrix is built again after so many calls of the move. | `eigen_refresh_every` of the branch | fit |
| `PSD_EIGEN_INFO`<br>`GALFOR_EIGEN_INFO`<br>`SGWB_EIGEN_INFO`<br>`MBH_EIGEN_INFO`<br>`EMRI_EIGEN_INFO`<br>`SOBBH_EIGEN_INFO` | text: PSD `expected`, GALFOR `expected`, SGWB `ll`, MBH `gram`, EMRI `gram`, SOBBH `gram`; in a move that you make yourself `ll` | How the information matrix is made. `ll`: second differences of the log-likelihood. `gram`, for the sources: inner products of the derivatives of the template. `expected`, for the noise: the formula. | `eigen_info` of the branch | fit |
| `PSD_EIGEN_EPS_REL`<br>`GALFOR_EIGEN_EPS_REL`<br>`SGWB_EIGEN_EPS_REL`<br>`MBH_EIGEN_EPS_REL`<br>`EMRI_EIGEN_EPS_REL`<br>`SOBBH_EIGEN_EPS_REL` | number: `0.0001` | Step of the differences for `ll`, as a share of the width of the prior. | `eigen_eps_rel` of `psd`, `galfor`, `sgwb` | fit |
| `PSD_EIGEN_SCOPE`<br>`GALFOR_EIGEN_SCOPE`<br>`SGWB_EIGEN_SCOPE`<br>`MBH_EIGEN_SCOPE`<br>`EMRI_EIGEN_SCOPE`<br>`SOBBH_EIGEN_SCOPE` | text: PSD `cold_per_walker`, GALFOR `cold_per_walker`, SGWB `cold_per_walker`, MBH `walker_max`, EMRI `walker_max`, SOBBH `walker_max` | Sources: one information matrix, at the walker with the highest log-likelihood (`walker_max`), or one for each walker and temperature (`per_walker`). Noise: one for each walker (`cold_per_walker`), or for each temperature (`per_temp`). | `eigen_table_scope` of `mbh`, `emri`, `sobbh` | fit |
| `PSD_EIGEN_TEMPER_SIGMAS`<br>`GALFOR_EIGEN_TEMPER_SIGMAS`<br>`SGWB_EIGEN_TEMPER_SIGMAS`<br>`MBH_EIGEN_TEMPER_SIGMAS`<br>`EMRI_EIGEN_TEMPER_SIGMAS`<br>`SOBBH_EIGEN_TEMPER_SIGMAS` | yes or no: yes; in a move that you make yourself no | Longer steps at higher temperatures. | `eigen_temper_sigmas` of `mbh`, `emri`, `sobbh` | fit |
| `MBH_EIGEN_GRAM_TARGET`<br>`EMRI_EIGEN_GRAM_TARGET`<br>`SOBBH_EIGEN_GRAM_TARGET` | number: `0.001` | For `gram`: the step of the differences is chosen so that it changes the template by this share. 0: the step of `EIGEN_GRAM_EPS_REL`. |  | fit |
| `MBH_EIGEN_GRAM_EPS_REL`<br>`EMRI_EIGEN_GRAM_EPS_REL`<br>`SOBBH_EIGEN_GRAM_EPS_REL` | number: not set | For `gram`: the first step of the differences, as a share of the width of the prior. Not set: as `EIGEN_EPS_REL`. |  | fit |
| `MBH_EIGEN_JUMP_MIX`<br>`EMRI_EIGEN_JUMP_MIX`<br>`SOBBH_EIGEN_JUMP_MIX` | number: `0.1` | Share of the steps that are longer. | `eigen_jump_mix` of the branch | fit |
| `MBH_EIGEN_JUMP_FACTOR`<br>`EMRI_EIGEN_JUMP_FACTOR`<br>`SOBBH_EIGEN_JUMP_FACTOR` | number: `3` | These are longer by this factor. | `eigen_jump_factor` of the branch | fit |
| `MBH_EIGEN_AXIS_ADAPT`<br>`EMRI_EIGEN_AXIS_ADAPT`<br>`SOBBH_EIGEN_AXIS_ADAPT` | yes or no: yes; in a move that you make yourself no | Fit the length of the steps along each axis to the width of the chain. | `eigen_axis_adapt` of the branch | fit |
| `MBH_EIGEN_ADAPT_POOL`<br>`EMRI_EIGEN_ADAPT_POOL`<br>`SOBBH_EIGEN_ADAPT_POOL` | yes or no: yes; in a move that you make yourself no | With several ranks: use the walkers of all of them for that. | `eigen_adapt_pool` of the branch | fit |
| `MBH_EIGEN_ADAPT_VISITS`<br>`EMRI_EIGEN_ADAPT_VISITS`<br>`SOBBH_EIGEN_ADAPT_VISITS` | whole number: `50` | Use the last so many visits to a source for it. |  | fit |
| `MBH_EIGEN_ADAPT_MIN_VISITS`<br>`EMRI_EIGEN_ADAPT_MIN_VISITS`<br>`SOBBH_EIGEN_ADAPT_MIN_VISITS` | whole number: `10` | Begin with it after so many visits. |  | fit |
| `MBH_EIGEN_ADAPT_MAX_FACTOR`<br>`EMRI_EIGEN_ADAPT_MAX_FACTOR`<br>`SOBBH_EIGEN_ADAPT_MAX_FACTOR` | number: `100` | A step gets at most this much longer than the information matrix says. 0: no limit. | `eigen_adapt_max_factor` of the branch | fit |
| `MBH_EIGEN_AXIS_ACC_LOG`<br>`EMRI_EIGEN_AXIS_ACC_LOG`<br>`SOBBH_EIGEN_AXIS_ACC_LOG` | yes or no: yes; in a move that you make yourself no | Log the accepted share for each axis. | `eigen_axis_acc_log` of the branch | fit |
| `MBH_EIGEN_AXIS_ACC_TUNE`<br>`EMRI_EIGEN_AXIS_ACC_TUNE`<br>`SOBBH_EIGEN_AXIS_ACC_TUNE` | yes or no: yes; in a move that you make yourself no | Change the length of the steps along an axis when its accepted share is too low or too high. | `eigen_axis_acc_tune` of the branch | fit |
| `MBH_EIGEN_AXIS_ACC_MIN`<br>`EMRI_EIGEN_AXIS_ACC_MIN`<br>`SOBBH_EIGEN_AXIS_ACC_MIN` | number: `0.1` | Too low is below this. | `eigen_axis_acc_min` of the branch | fit |
| `MBH_EIGEN_AXIS_ACC_MAX`<br>`EMRI_EIGEN_AXIS_ACC_MAX`<br>`SOBBH_EIGEN_AXIS_ACC_MAX` | number: `0.5` | Too high is above this. | `eigen_axis_acc_max` of the branch | fit |
| `MBH_EIGEN_AXIS_ACC_FACTOR`<br>`EMRI_EIGEN_AXIS_ACC_FACTOR`<br>`SOBBH_EIGEN_AXIS_ACC_FACTOR` | number: `2` | The length is changed by this factor. | `eigen_axis_acc_factor` of the branch | fit |
| `MBH_DE_JUMP_MIX`<br>`EMRI_DE_JUMP_MIX`<br>`SOBBH_DE_JUMP_MIX` | number: MBH `0.1`, EMRI `0.2`, SOBBH `0.2` | Share of the steps that go along the difference of two other walkers. | `de_jump_mix` of the branch | fit |
| `MBH_DE_JUMP_MODE_FRAC`<br>`EMRI_DE_JUMP_MODE_FRAC`<br>`SOBBH_DE_JUMP_MODE_FRAC` | number: `0.5` | Share of these that have the full length of the difference, to get from one maximum to another. | `de_jump_mode_frac` of the branch | fit |
| `MBH_LADDER_TMAX`<br>`EMRI_LADDER_TMAX`<br>`SOBBH_LADDER_TMAX` | number: MBH `10`, EMRI `625`, SOBBH `6`; in a move that you make yourself not set | Highest temperature. | `ladder_tmax` of the branch | fit |
| `MBH_LADDER_TOP_SNR`<br>`EMRI_LADDER_TOP_SNR`<br>`SOBBH_LADDER_TOP_SNR` | a number, yes or no: `0` | Above 0: each source gets a highest temperature of its own, (its SNR / this number) squared. Yes means 2. | `ladder_top_snr` of the branch | fit |
| `MBH_LADDER_TMAX_MIN`<br>`EMRI_LADDER_TMAX_MIN`<br>`SOBBH_LADDER_TMAX_MIN` | number: `4` | With `LADDER_TOP_SNR`: a highest temperature is at least this. | `ladder_tmax_min` of the branch | fit |
| `MBH_LADDER_TOP_SNR_REFRESH`<br>`EMRI_LADDER_TOP_SNR_REFRESH`<br>`SOBBH_LADDER_TOP_SNR_REFRESH` | whole number: `0` | With `LADDER_TOP_SNR`: take the SNR of the chain again after so many calls. 0: never. | `ladder_top_snr_refresh` of the branch | fit |
| `MBH_LADDER_TOP_SNR_REFRESH_PE`<br>`EMRI_LADDER_TOP_SNR_REFRESH_PE`<br>`SOBBH_LADDER_TOP_SNR_REFRESH_PE` | yes or no: no | Do that also while posterior samples are taken. They are then not exact. | `ladder_top_snr_refresh_pe` of the branch | fit |
| `MBH_LADDER_RESET_ON_RESUME`<br>`EMRI_LADDER_RESET_ON_RESUME`<br>`SOBBH_LADDER_RESET_ON_RESUME` | yes or no: no | When a run is continued, take the temperatures of the settings and not those of the store. | `ladder_reset_on_resume` of the branch | fit |
| `MBH_LADDER_REANCHOR_NATS`<br>`EMRI_LADDER_REANCHOR_NATS`<br>`SOBBH_LADDER_REANCHOR_NATS` | number: MBH `0`, EMRI `100`, SOBBH `60`; in a move that you make yourself `200` | A temperature whose log-likelihood is this far below that of the cold chain, more than its temperature explains, starts again from the cold chain. 0: never. | `ladder_reanchor_nats` of the branch | fit |
| `MBH_COLD_TO_HOT_EVERY`<br>`EMRI_COLD_TO_HOT_EVERY`<br>`SOBBH_COLD_TO_HOT_EVERY` | whole number: `125` | In a search, the cold chain is copied to the hottest temperature after so many steps of a source. 0: never. |  | fit |
| `MBH_PERMUTE_EVERY`<br>`EMRI_PERMUTE_EVERY`<br>`SOBBH_PERMUTE_EVERY` | whole number: not set | Exchange temperatures between different walkers at every so many-th call of the move. 0: only within a walker. Not set: as the move says. |  | fit |
| `ADDREMOVE_PERMUTE_EVERY` | whole number: not set | The same for black holes, EMRIs and stellar-mass binaries together. |  | fit |
| `EIGEN_TABLES_PERSIST` | yes or no: yes | Keep the lengths of the steps in a file beside the store, for a run that is continued. |  | fit |
| `PE_INMODEL_REPEATS` | whole number: not set | Staged run, last stage: steps in each iteration for the branches in `PE_INMODEL_REPEATS_BRANCHES`. Not set: as in the searches. |  | fit |
| `PE_INMODEL_REPEATS_BRANCHES` | names, as gb,vgb: `gb,vgb,sobbh,mbh,psd,galfor` | The branches for `PE_INMODEL_REPEATS`. |  | fit |

## Where the walkers start

Read in `globalfit/run.py`, `globalfit/staged/compose.py`, `globalfit/stock/erebor/source_runtime.py`, `globalfit/stock/erebor/variants/gb_no_fg.py`.

| Variable | Value: default | What it does | In Python | For |
|---|---|---|---|---|
| `MBH_START_FACTOR`<br>`EMRI_START_FACTOR`<br>`SOBBH_START_FACTOR`<br>`GB_START_FACTOR`<br>`VGB_START_FACTOR` | number: MBH `1e-05`, EMRI `1e-05`, SOBBH `1e-05`, GB `0.0001`, VGB `1e-05` | Scatter of the walkers around the true values at the start, as a share of each value. 0: all at the true values. |  | fit |
| `SOURCE_WARM_START_STORE` | text: not set | Store of an earlier run. Black holes, EMRIs and stellar-mass binaries that it has start at its last samples. | `source_warm_start_store` of the branch | fit |
| `SOURCE_WARM_START_SNR_MIN` | number: `10` | Only sources with more SNR than this. | `source_warm_start_snr_min` of the branch | fit |
| `SOURCE_WARM_START_SNR_UNKNOWN` | text: `refuse` | When the earlier store has no SNR for a source: `refuse` stops, `truth` starts at the catalogue, `warm` at the samples. | `source_warm_start_snr_unknown` of the branch | fit |
| `MBH_SOURCE_WARM_START_IDS`<br>`EMRI_SOURCE_WARM_START_IDS`<br>`SOBBH_SOURCE_WARM_START_IDS` | numbers, or none: not set | The catalogue numbers that the earlier run had for this branch. `none`: start at the catalogue. | `source_warm_start_ids` of the branch | fit |

## Noise: search with groups of copies, and checks

Read in `diagnostic.py`, `globalfit/moves/psdmove.py`, `globalfit/stock/erebor/noise.py`.

| Variable | Value: default | What it does | In Python | For |
|---|---|---|---|---|
| `PSD_ENSEMBLE_SEARCH`<br>`GALFOR_ENSEMBLE_SEARCH` | yes or no: no | In a search, give each walker a small group of copies that take stretch moves among themselves. | `ensemble_search` of the branch | fit |
| `PSD_ENSEMBLE_REPEATS`<br>`GALFOR_ENSEMBLE_REPEATS` | whole number: `10` | Copies of each walker in such a group. | `ensemble_repeats` of the branch | fit |
| `PSD_ENSEMBLE_SPREAD_LO`<br>`GALFOR_ENSEMBLE_SPREAD_LO` | number: `1` | The copies are spread until their log-likelihoods differ by at least this. | `ensemble_spread_lo` of the branch | fit |
| `PSD_ENSEMBLE_SPREAD_HI`<br>`GALFOR_ENSEMBLE_SPREAD_HI` | number: `10` | And by at most this. | `ensemble_spread_hi` of the branch | fit |
| `PSD_ENSEMBLE_SCALE0`<br>`GALFOR_ENSEMBLE_SCALE0` | number: `0.001` | First try for the spread, as a share of the width of the prior. | `ensemble_scale0` of the branch | fit |
| `PSD_ENSEMBLE_SCALE_TRIES`<br>`GALFOR_ENSEMBLE_SCALE_TRIES` | whole number: `4` | How often the spread is corrected. | `ensemble_scale_tries` of the branch | fit |
| `PSD_BATCH` | 1 or 0: `1` | Compute the noise of all walkers in one call. |  | debugging |
| `PSD_DEBUG_CHECKS` | 1 or 0: `0` | Check every noise matrix for values that are not finite or not positive. Slow. |  | debugging |

## Noise: the coarse likelihood

Read in `globalfit/stock/erebor/fit.py`, `globalfit/stock/erebor/variants/all_sources.py`.

| Variable | Value: default | What it does | In Python | For |
|---|---|---|---|---|
| `COARSE_Q` | whole number: `1` | Average so many points in time for the likelihood of the noise. 1: no averaging. | `fit.general.coarse_Q` | fit |
| `COARSE_USE_WS` | yes or no: yes | Count the degrees of freedom of an average after Welch and Satterthwaite. 0: the number of points. | `fit.general.coarse_use_ws` | fit |
| `COARSE_FIDUCIAL` | text: `injection` | Noise at which the degrees of freedom are counted: `injection` or `initial`. | `fit.general.coarse_fiducial` | fit |
| `COARSE_GPU_MODE` | text: `off` | The same in a fit with sources: `off`, `auto`, `search_approx` (searches only) or `delayed_acceptance` (the only one that is right for posterior samples). | `fit.general.coarse_gpu_mode` | fit |
| `COARSE_GPU_BATCH_BYTES` | whole number: `268435456` | Memory for one batch of it, in bytes. | `fit.general.coarse_gpu_batch_bytes` | cluster |
| `COARSE_GPU_DEBUG` | yes or no: no | Check it against the full likelihood. | `fit.general.coarse_gpu_debug` | debugging |

## Massive black holes

Read in `globalfit/moves/addremovemove.py`, `globalfit/moves/mbhbatchedmove.py`, `globalfit/stock/erebor/mbh.py`, `globalfit/stock/erebor/source_runtime.py`.

| Variable | Value: default | What it does | In Python | For |
|---|---|---|---|---|
| `USE_TDIONFLY` | yes or no: no; for stellar-mass binaries yes | Response of the waveforms of black holes computed on the fly, not with the older code. | `use_tdionfly` of the branch | fit |
| `MBH_LIKELIHOOD` | text: `auto` | `batched`: a window around the merger, many at once. `full`: all data, one after the other. `auto`: `batched` where it is possible. | `fit.mbh.likelihood` | fit |
| `MBH_BATCH_MAX_SIZE` | whole number: `8` | Waveforms in one batch. | `fit.mbh.batch_max_size` | cluster |
| `MBH_RESPONSE_ORDER` | whole number: `8` | Order of the interpolation in the response. | `fit.mbh.response_order` | fit |
| `MBH_WINDOW_BEFORE_DAYS` | number: `90` | The window begins so many days before the merger. | `fit.mbh.window_before_days` | fit |
| `MBH_WINDOW_AFTER_DAYS` | number: `10` | And ends so many days after it. | `fit.mbh.window_after_days` | fit |
| `MBH_WINDOW_PAD_DAYS` | number: `4` | Days at each end of it that are computed and thrown away. | `fit.mbh.window_pad_days` | fit |
| `MBH_WINDOW_MARGIN_DAYS` | number: `1` | Days around the part that is used. | `fit.mbh.window_margin_days` | fit |
| `MBH_WINDOW_DECIMATE` | whole number: not set | Compute the window with every so many-th point in time. Not set: 2 for data with 2.5 s between two points, else 1. | `fit.mbh.window_decimate` | fit |
| `MBH_WAVEFORM_DURATION` | seconds, or none: `2629845.8136287997` | Length of the waveforms for `full`. `none`: as long as the data. | `fit.mbh.waveform_duration` | fit |
| `MBH_MERGER_TIME_BUFFER` | number: `1209600` | Also fit black holes that merge up to so many seconds after the end of the data. | `fit.mbh.mbh_merger_time_buffer` | fit |
| `MBH_PROPOSAL_FRAME` | text: `lisa`; in a move that you make yourself `sampling` | Take the steps in the coordinates of LISA (`lisa`) or in those that are sampled (`sampling`). | `fit.mbh.proposal_frame` | fit |
| `MBH_SKY_MOVE_BOTH_WEIGHT` | number: `0.02` | Share of the steps that hop to another of the eight similar sky positions. | `fit.mbh.sky_move_both_weight` | fit |
| `MBH_SKY_MOVE_LAT_WEIGHT` | number: `0.04` | Share of the hops to the other side of the plane of LISA. | `fit.mbh.sky_move_lat_weight` | fit |
| `MBH_SKY_MOVE_LONG_WEIGHT` | number: `0.02` | Share of the hops by 0, 90, 180 or 270 degrees in this plane. | `fit.mbh.sky_move_long_weight` | fit |
| `MBH_REJECT_OUTSIDE_BOX` | 1 or 0: `1` | Refuse a step whose merger is outside the window that is computed. 0: score what is left of it. |  | debugging |
| `MBH_BATCHED_FILL` | 1 or 0: `1` | Also add and subtract the templates in batches. |  | debugging |

## EMRIs

Read in `globalfit/stock/erebor/emri.py`, `globalfit/stock/erebor/source_runtime.py`, `sources/emri/wdm_direct.py`.

| Variable | Value: default | What it does | In Python | For |
|---|---|---|---|---|
| `EMRI_EPS` | number: `1e-05` | Modes of the waveform that are weaker than this are left out. Larger is faster and less exact. | `fit.emri.eps` | fit |
| `EMRI_LIKELIHOOD` | text: `auto` | `direct`: templates straight on the wavelet grid. `full`: through the time domain. `auto`: `direct` where it is possible. | `fit.emri.likelihood` | fit |
| `EMRI_BATCH_MAX_SIZE` | whole number: `8` | Templates in one batch. | `fit.emri.batch_max_size` | cluster |
| `EMRI_TRAJ_WORKERS` | whole number: `0` | Extra processes that compute the orbits. 0: none. | `fit.emri.traj_workers` | cluster |
| `EMRI_DIRECT_TABLE` | text: not set | File with the table of wavelets for `direct`. Not set: one in the folder of the run, or one that all your runs share, made when it is missing. | `fit.emri.direct_table` | cluster |
| `EMRI_DIRECT_RESPONSE` | text: `dense` | Response for `direct`: `dense` or `spline`. | `fit.emri.direct_response` | fit |
| `EMRI_DIRECT_RESPONSE_GRID` | text: `sparse` | Where the `dense` response is computed: `sparse`, at the points of the orbit, or `pixels`, at every point of the grid. |  | fit |
| `EMRI_DIRECT_SPARSE_DT` | number: `43200` | For `sparse`: at most so many seconds between two points. |  | fit |
| `EMRI_DIRECT_NUM_M_LAYERS` | whole number: `2` | Layers in frequency on each side of a mode that get a part of it. |  | fit |
| `EMRI_DIRECT_PLUNGE_TAPER_S` | number: `120` | Length of the taper at the plunge, in seconds. |  | fit |
| `EMRI_DIRECT_HANDOFF_BOUND` | 1 or 0: `1` | Find out quickly, by a bound, whether any mode reaches the last part, where the plunge needs a finer grid. 0: always compute every mode for that. |  | debugging |
| `EMRI_DIRECT_LOOKUP` | text: `kernel` | Use the table with compiled code (`kernel`) or with Python (`python`). |  | debugging |
| `EMRI_DIRECT_LOOKUP_CHUNK` | whole number: `2000000` | For `python`: pixels in one batch. |  | cluster |
| `EMRI_DIRECT_MODE_BLOCK_ELEMS` | number: `20000000` | For `python`: numbers in one array. |  | cluster |
| `EMRI_DIRECT_TAIL_BLOCK_ELEMS` | number: `20000000` | Numbers in one array for the last orbits. |  | cluster |
| `EMRI_TRACER` | text: `analytic` | How the frequency of a mode is taken from its phase: `analytic`, or `stencil` with differences. |  | debugging |
| `EMRI_TRACER_H_FDOT` | number: `300` | For `stencil`: the step in seconds. |  | debugging |
| `EMRI_TRACER_MAX_ELEMS` | number: `60000000` | Numbers in one array of this step. |  | debugging |

## Stellar-mass binary black holes

Read in `chunked_het.py`, `globalfit/moves/addremovemove.py`, `globalfit/moves/sobbhspecialmove.py`, `globalfit/stock/erebor/source_runtime.py`.

| Variable | Value: default | What it does | In Python | For |
|---|---|---|---|---|
| `SOBBH_LIKELIHOOD` | text: `lookup` | `lookup`: templates from a table of wavelets. `chunked`: with a heterodyne in pieces. `full`: through the time domain. | `fit.sobbh.likelihood` | fit |
| `SOBBH_LOOKUP_TABLE_PATH` | text: empty | File with the table. Empty: one in the folder of the run, or one that all your runs share, made when it is missing. | `fit.sobbh.lookup_table_path` | cluster |
| `SOBBH_LOOKUP_NUM_M_LAYERS` | whole number: `2` | `lookup`: layers in frequency on each side of the signal. | `fit.sobbh.lookup_num_m_layers` | fit |
| `SOBBH_LOOKUP_EVAL_DT` | number: `43200` | `lookup`: seconds between two points of the response. | `fit.sobbh.lookup_eval_dt` | fit |
| `SOBBH_LOOKUP_INTERP` | text: `spline` | `lookup`: interpolation in the table, `spline`, `cubic` or `linear`. | `fit.sobbh.lookup_interp` | fit |
| `SOBBH_LOOKUP_ROW_BATCH` | whole number: `32` | `lookup`: templates in one batch. | `fit.sobbh.lookup_row_batch` | cluster |
| `SOBBH_LOOKUP_KERNEL` | text: `auto` | `lookup`: with compiled code (`kernel`), with Python (`python`), or what is there (`auto`). | `fit.sobbh.lookup_kernel` | debugging |
| `SOBBH_NT_SUB` | whole number: `32` | `chunked`: points in time of a piece. 0: from the length of the data. | `fit.sobbh.nt_sub` | fit |
| `SOBBH_SWEEP_MAX_LAYERS` | number: `3.5` | `chunked`: layers in frequency that the signal may cross within a piece. | `fit.sobbh.sweep_max_layers` | fit |
| `SOBBH_N_SPARSE` | whole number: `256` | `chunked`: points of the heterodyne in a piece. | `fit.sobbh.n_sparse` | fit |
| `SOBBH_N_PAD` | whole number: `4` | `chunked`: points that the pieces overlap. | `fit.sobbh.n_pad` | fit |
| `SOBBH_M_BAND_HALF_WIDTH` | whole number: `3` | `chunked`: layers on each side of the signal that count in the likelihood. | `fit.sobbh.m_band_half_width` | fit |
| `SOBBH_FILL_M_BAND_HALF_WIDTH` | whole number: `8` | `chunked`: layers on each side that are written when a template is added or subtracted. | `fit.sobbh.fill_m_band_half_width` | fit |
| `SOBBH_CHUNKED_FILL` | 1 or 0: `1` | `chunked`: also add and subtract templates this way. 0: through the time domain, half a minute each. |  | debugging |
| `SOBBH_GEOM_CACHE` | 1 or 0: `1` | `chunked`: keep the grid on the GPU between two calls. |  | debugging |
| `SOBBH_SINGLE_CALL` | 1 or 0: `1` | Score all walkers in one call and not in two halves. Not for the stretch move. In spite of its name it also holds for black holes and EMRIs. |  | debugging |
| `SOBBH_TAYLOR_T3_PATH` | text: not set | File of the waveform with its eccentric terms. Not set: the one in BBHx. Read by bbhx. |  | debugging |

## Galactic binaries: sources, band and priors

Read in `globalfit/moves/gb/bands.py`, `globalfit/moves/gb/move.py`, `globalfit/moves/gb/steps.py`, `globalfit/recipe.py`, `globalfit/staged/settings.py`, `globalfit/stock/erebor/gb.py`, `globalfit/stock/erebor/variants/all_sources.py`, `globalfit/stock/erebor/variants/gb_no_fg.py`.

| Variable | Value: default | What it does | In Python | For |
|---|---|---|---|---|
| `GB_MODE` | text: `pe`; in the staged run `search` | `pe`: posterior samples, starting at the catalogue. `search`: start without any source. | `fit.gb.mode` | fit |
| `VGB_MODE` | text: `pe` | `search` gives the verification binaries the numbers of steps of a search. No ready-made fit does that. |  | debugging |
| `GB_START` | text: `truth` | For `pe`: start at the `truth`, or at draws from the `prior`. | `fit.gb.start` | fit |
| `GB_MIN_FREQ` | number: `0.00055`; in `gb_no_fg` `0.00736` | Lower end of the band in which binaries are sampled, in Hz. | `fit.gb.min_freq` | fit |
| `GB_MAX_FREQ` | number: `0.022`; in `gb_no_fg` `0.00778` | Upper end of it. | `fit.gb.max_freq` | fit |
| `GB_CENTER_FREQ` | number: not set | Another way to give the band: its centre in Hz, with `GB_N_LAYERS`. It wins over `GB_MIN_FREQ` and `GB_MAX_FREQ`. | `fit.gb.center_freq` | fit |
| `GB_N_LAYERS` | whole number: not set | Width of the band around `GB_CENTER_FREQ`, in layers of the wavelet grid. | `fit.gb.n_layers` | fit |
| `GB_HIGHEST_FREQUENCIES` | whole number: not set | A third way: centre it on the binary with the N-th highest frequency of the catalogue. | `fit.gb.highest_frequencies` | fit |
| `DATA_BAND_LAYERS` | whole number: not set | Keep only so many layers of the data on each side of the band of the binaries, to save memory. Not in `all_sources`. | `fit.gb.data_band_layers` | fit |
| `GB_DOMAIN` | text: `wdm` | `wdm`: the wavelet grid. `fd`: the frequency domain. |  | fit |
| `GB_FD_BANDWIDTH` | number: not set | For `fd`: width of the band in Hz. | `fit.gb.fd_bandwidth` | fit |
| `GB_SUBTRACT_NEIGHBORS` | yes or no: no | Take binaries of the catalogue just outside the band out of the data. | `fit.gb.subtract_neighbors` | fit |
| `GB_SUBTRACT_OUT_OF_BAND` | yes or no: no | Take every binary of the catalogue outside the band out of the data. | `fit.gb.subtract_out_of_band` | fit |
| `GB_SUBTRACT_BUFFER_LAYERS` | whole number: `8` | Layers beyond the data in which such binaries are taken out too, because their signals reach into it. |  | fit |
| `GB_NLEAVES_MAX` | whole number: not set | Places for binaries in each walker. Not set: twice the number in the catalogue, at most `GB_NLEAVES_MAX_CAP`. | `fit.gb.nleaves_max` | fit |
| `GB_NLEAVES_MAX_CAP` | whole number: `20000` | See `GB_NLEAVES_MAX`. | `fit.gb.nleaves_max_cap` | fit |
| `GB_USE_CHIRP_MASS` | yes or no: yes | Sample the chirp mass and not the frequency derivative. | `fit.gb.use_chirp_mass` | fit |
| `GB_USE_ASTROPHYSICAL_F0_MC_PRIOR` | yes or no: yes | Prior of frequency and chirp mass from a model of the Galaxy. No: both uniform. | `fit.gb.use_astrophysical_f0_mc_prior` | fit |
| `GB_FDOT_ASTRO_RATIO_MAX` | number: `5` | The frequency derivative may differ from that of gravitational waves alone by this factor: fdot = fdot_gw (1 + r), with r between minus and plus this. | `fit.gb.fdot_astro_ratio_max` | fit |
| `GB_TWO_GROUP_PRIOR` | yes or no: no | One prior for frequency, chirp mass and r with two groups: detached binaries and binaries with mass transfer. | `fit.gb.two_group_prior` | fit |
| `GB_TWO_GROUP_STEP_FRACTION` | number: `0.2` | With it: share of the steps that go from one group to the other. |  | fit |
| `GB_USE_GALAXY_PRIOR` | yes or no: yes | Prior of distance and sky position from a model of the Galaxy. No: uniform. | `fit.gb.use_galaxy_prior` | fit |
| `GB_OPT_SNR_LIMIT` | number: `5`; in a search `8` | Smallest optimal SNR of a binary. It belongs to the prior. |  | fit |
| `GB_OPT_SNR_LIMIT_SEARCH` | number: not set | The same for the moves of a search. Not set: `GB_OPT_SNR_LIMIT`, or 8. |  | fit |
| `GB_OPT_SNR_LIMIT_PE` | number: not set | The same for the moves that take posterior samples. Not set: `GB_OPT_SNR_LIMIT`, or 5. |  | fit |
| `GB_SNR_REJ_DETECTED` | 1 or 0: `0` | Also refuse binaries whose SNR measured in the data is below the limit. |  | fit |

## Galactic binaries: moves

Read in `globalfit/moves/gb/births.py`, `globalfit/moves/gb/fstat_births.py`, `globalfit/moves/gb/move.py`, `globalfit/moves/gb/optional/replace.py`, `globalfit/moves/gb/passes.py`, `globalfit/moves/globalfitmove.py`, `globalfit/recipe.py`, `globalfit/staged/compose.py`, `globalfit/staged/describe.py`, `globalfit/staged/settings.py`, `globalfit/stock/erebor/gb.py`, `globalfit/stock/erebor/variants/gb_no_fg.py`.

| Variable | Value: default | What it does | In Python | For |
|---|---|---|---|---|
| `GB_PE_MOVES_STRICT` | 1 or 0: `0`; in the staged run `1` | Moves with `pe` in their name take right posterior samples also in a fit in search mode. |  | fit |
| `GB_SEARCH_IN_MODEL` | yes or no: yes | In a search, a move with steps only, before the one that removes binaries. | `fit.gb.search_in_model` | fit |
| `GB_SEARCH_PRIOR_REMOVAL` | yes or no: yes | In a search, a move that removes binaries. | `fit.gb.search_prior_removal` | fit |
| `GB_SEARCH_PRIOR_REMOVAL_ONLY` | yes or no: yes | This move only removes them. No: it also draws new ones from the prior. | `fit.gb.search_prior_removal_only` | fit |
| `GB_SEARCH_RJ_REPLACE` | yes or no: no | In a search, a move that puts a new binary in the place of an old one. | `fit.gb.search_rj_replace` | fit |
| `GB_PE_RJ_REPLACE` | yes or no: no | The same while posterior samples are taken. | `fit.gb.pe_rj_replace` | fit |
| `GB_RIDGE_GIBBS` | 1 or 0: `1` | A move along the line on which distance, chirp mass and frequency derivative change together and the signal stays the same. |  | fit |
| `GB_RIDGE_GIBBS_LEAF_FRACTION` | number: `1` | Share of the binaries that it moves in each iteration. |  | fit |
| `GB_RJ_FLIP_FRACTION`<br>`VGB_RJ_FLIP_FRACTION` | number: not set | Share of the places for binaries at which a birth or a death is tried in one round, for every move. Not set: one of the next two. |  | fit |
| `GB_SEARCH_RJ_FLIP_FRACTION` | number: `0.2` | The same for the moves of a search. |  | fit |
| `GB_PE_RJ_FLIP_FRACTION` | number: `0.2` | The same for the moves that take posterior samples. |  | fit |
| `GB_PE_RJ_DRAW_ONE` | 1 or 0: `0` | While posterior samples are taken, draw one of the birth moves in each iteration. 0: all of them run. |  | fit |
| `GB_PE_RJ_FSTAT_FRACTION` | number: `0.8` | With it: chance of births from the map of the F-statistic. |  | fit |
| `GB_PE_RJ_WARM_FRACTION` | number: `0` | Chance of births from the warm start. |  | fit |
| `GB_PE_RJ_PARA_FRACTION` | number: `0` | Chance of births from `GB_PARA_SEARCH`. What is left goes to births from the prior. |  | fit |
| `GB_PE_RJ_FSTAT_RESIDUAL_SPLIT` | number: `0.5` | There are two such maps. Share of the one on the residual, without the binaries that are already there. The rest is the map of the whole Galaxy. |  | fit |
| `GB_PE_EXTRINSIC_DRAW` | yes or no: yes | Births from the map draw phase, inclination and polarization around their best values. No: they take the best values, which is not exact. | `fit.gb.pe_extrinsic_draw` | fit |
| `GB_PE_EXTRINSIC_SIGMA_GEOM` | number: `2` | Width of these draws, times 1/SNR. |  | fit |
| `GB_PE_EXTRINSIC_FLOOR_EPS` | number: `0.05` | Share of them that is uniform. |  | fit |
| `GB_RJ_PHASE_MAXIMIZE` | 1 or 0: `0`; in a search with `gb_no_fg` `1` | Births take the best phase. Only for a search. |  | fit |
| `GB_RJ_AMP_MAXIMIZE` | 1 or 0: `0` | Births take the best amplitude. Only for a search. |  | fit |
| `GB_PE_PHASE_MAXIMIZE` | 1 or 0: `0` | Let births take the best phase while posterior samples are taken. The samples are then wrong. For tests. |  | debugging |
| `GB_RJ_FSTAT_DIST_BIRTH` | 1 or 0: not set | Births draw the distance around the best one of the F-statistic, and not from the prior. Not set: each move as it was built. |  | fit |
| `GB_RJ_SNR_TRUNC_DIST` | 1 or 0: `1` | With it: do not draw distances at which the SNR would be below the limit. |  | fit |
| `GB_RJ_GROUPED_INMODEL` | 1 or 0: `1` | Try all births and deaths of a round first, and then take steps with all binaries together. 0: in turns. |  | fit |
| `GB_RJ_DIRECT_BATCH` | 1 or 0: `1` | With it: in batches of a fixed size. 0: in rounds, until the steps have converged; the searches need that. |  | fit |
| `GB_RJ_LIVE_CAP_PICK` | 1 or 0: `1` | With a limit on the number of binaries: look at the limit again when a place is chosen. |  | fit |
| `GB_RJ_SKIP_CAPPED` | 1 or 0: `1` | With such a limit, and without `GB_RJ_LIVE_CAP_PICK`: try no birth where it is reached. |  | fit |

## Galactic binaries: steps

Read in `globalfit/moves/gb/bands.py`, `globalfit/moves/gb/chol_cache.py`, `globalfit/moves/gb/in_model.py`, `globalfit/moves/gb/move.py`, `globalfit/moves/gb/optional/caps.py`, `globalfit/moves/gb/steps.py`, `globalfit/stock/erebor/variants/gb_no_fg.py`, `globalfit/stock/erebor/vgb.py`.

| Variable | Value: default | What it does | In Python | For |
|---|---|---|---|---|
| `GB_NUM_REPEAT_PROPOSALS`<br>`VGB_NUM_REPEAT_PROPOSALS` | whole number: GB `25`, VGB `1` | Steps of each binary in one call of a move. | `num_repeat_proposals` of the branch | fit |
| `GB_INMODEL_REPEATS_NEWBORN`<br>`VGB_INMODEL_REPEATS_NEWBORN` | whole number: not set | Steps of a binary that was just born. Not set: 200 in a search, else `NUM_REPEAT_PROPOSALS`. |  | fit |
| `GB_INMODEL_REPEATS_SURVIVOR`<br>`VGB_INMODEL_REPEATS_SURVIVOR` | whole number: not set | Steps of every other binary after the births and deaths. Not set: 25 in a search, else `NUM_REPEAT_PROPOSALS`. |  | fit |
| `GB_INMODEL_PROPOSAL` | text: `observable` | `observable`: steps in what the data measure. `legacy`: steps in the sampled parameters. |  | fit |
| `GB_INMODEL_OBSERVABLE_BASIS` | 1 or 0: not set | An older way to say that: 1 is `observable`, 0 is `legacy`. It wins. |  | fit |
| `VGB_INMODEL_PROPOSAL` | text: `observable` | The same for the verification binaries: `observable`, `eigen` (along the axes of the information matrix) or `stretch`. |  | fit |
| `GB_INMODEL_OBSERVABLE_EIGEN`<br>`VGB_INMODEL_OBSERVABLE_EIGEN` | text: `axis` | For `observable`: `axis`, one axis of the information matrix in each step; `full`, all at once; `off`, each parameter with a width of its own. |  | fit |
| `GB_INMODEL_OBSERVABLE_JUMP`<br>`VGB_INMODEL_OBSERVABLE_JUMP` | number: `1` | For `observable`: factor on the length of the steps. |  | fit |
| `GB_INMODEL_OBSERVABLE_EIGEN_SMAX` | number: `10` | For `axis` and `full`: a step along an axis gets at most this much longer than the step without the information matrix. |  | fit |
| `GB_INMODEL_OBSERVABLE_SHEAR` | number: `0.5` | For `observable`: the frequency is taken at this part of the observation; 0.5 is the middle. |  | fit |
| `GB_INMODEL_OBSERVABLE_MC_STEP` | number: `0.05` | For `observable`: step of the chirp mass, as a share of its prior range. |  | fit |
| `GB_INMODEL_OBSERVABLE_FIBER_WEIGHT` | number: `0` | For `observable`: share of the steps along the line on which the signal stays the same. 0: `GB_RIDGE_GIBBS` does that. |  | fit |
| `GB_JUMP_FACTOR` | number: not set | For `legacy`: factor on the length of the steps. Not set: as the move says. |  | fit |
| `GB_STRETCH_PROBABILITY` | number: not set | Share of stretch moves among the steps. Not set: as the move says. It also holds for the verification binaries. |  | fit |
| `GB_INMODEL_EIGEN_AXIS` | 1 or 0: `0` | For `legacy`: one axis of the information matrix in each step. |  | fit |
| `GB_INFOMAT_PER_BLOCK` | yes or no: yes; in a move that you make yourself no | Build the information matrix for the binaries of each batch. No: one table for all, from the cold chain. | `fit.gb.infomat_per_block` | fit |
| `GB_CHOL_CACHE` | yes or no: yes; in a move that you make yourself no | Keep the information matrix of a binary from one call to the next. | `fit.gb.chol_cache` | fit |
| `GB_CHOL_CACHE_EVERY` | whole number: `40` | With it: build all matrices again after so many calls. |  | fit |
| `GB_CHOL_CACHE_TOL` | number: `5` | With it: a binary without a number is found again by its parameters, when they are within so many widths. |  | fit |
| `GB_CHOL_CACHE_WINDOW` | whole number: `32` | With it: how many neighbours in frequency are looked at for that. |  | fit |
| `GB_CHOL_CACHE_BATCH` | whole number: `4096` | With it: matrices in one batch. |  | cluster |
| `GB_CHOL_CACHE_UID` | 1 or 0: `1` | With it: every binary has a number, by which it is found again. |  | debugging |
| `GB_DOPPLER_JUMP_EVERY` | whole number: `0` | In a search: one in so many steps jumps to another sky position with the same Doppler shift. 0: never. |  | fit |
| `GB_DOPPLER_SKY_SCALE` | number: `0.5` | With it: length of these jumps, in radians. |  | fit |
| `GB_BAND_WINDOW_STRICT` | 1 or 0: `1` | A step stays in the sub-band of its binary. 0: the older code, with an error of units, where it could go almost anywhere. |  | debugging |
| `GB_INMODEL_POOL_AT_CAP` | 1 or 0: `1` | With a limit on the number of binaries: binaries where it is reached take steps too. |  | fit |
| `GB_INMODEL_ACCEPT_KERNEL` | 1 or 0: `0` | Accept or refuse the steps in compiled code. |  | debugging |

## Galactic binaries: steps until convergence, for the searches

Read in `globalfit/moves/gb/in_model.py`, `globalfit/moves/gb/move.py`.

| Variable | Value: default | What it does | In Python | For |
|---|---|---|---|---|
| `GB_INMODEL_CONVERGE`<br>`VGB_INMODEL_CONVERGE` | text: `off` | `on`: a binary takes steps until its log-likelihood no longer rises. `observe`: only log it. `off`: the fixed number of steps. |  | fit |
| `GB_INMODEL_CONVERGE_CLASSES`<br>`VGB_INMODEL_CONVERGE_CLASSES` | names: `newborn` | Which binaries: `newborn`, or `newborn,mature` for all. |  | fit |
| `GB_INMODEL_CONVERGE_ITERS`<br>`VGB_INMODEL_CONVERGE_ITERS` | whole number: `100` | Converged: it did not rise by `_DLL` in so many steps. |  | fit |
| `GB_INMODEL_CONVERGE_ITERS_SURVIVOR`<br>`VGB_INMODEL_CONVERGE_ITERS_SURVIVOR` | whole number: `0` | The same for `mature`. 0: as `_ITERS`. |  | fit |
| `GB_INMODEL_CONVERGE_DLL`<br>`VGB_INMODEL_CONVERGE_DLL` | number: not set | How much it has to rise to go on. Not set: half of `GB_LEAF_CAP_NDIM`, which is 4. |  | fit |
| `GB_INMODEL_CONVERGE_DLL_SCALE_WITH_WINDOW`<br>`VGB_INMODEL_CONVERGE_DLL_SCALE_WITH_WINDOW` | 1 or 0: `0` | Scale it with the number of steps. |  | fit |
| `INMODEL_CONVERGE_DLL_SCALE_WITH_WINDOW` | 1 or 0: `0` | The same for all branches. |  | fit |
| `GB_INMODEL_CONVERGE_MAX`<br>`VGB_INMODEL_CONVERGE_MAX` | whole number: `0` | At most so many steps. 0: four times the fixed number. |  | fit |
| `GB_INMODEL_CONVERGE_STOP_FRAC`<br>`VGB_INMODEL_CONVERGE_STOP_FRAC` | number: `0.5` | A batch ends when this share of its sub-bands has converged. |  | fit |
| `GB_INMODEL_CONVERGE_GATE_FRAC`<br>`VGB_INMODEL_CONVERGE_GATE_FRAC` | number: `0.5` | A sub-band has converged when this share of its temperatures has, from the coldest on. |  | fit |
| `GB_INMODEL_CONVERGE_GATE_RUNGS`<br>`VGB_INMODEL_CONVERGE_GATE_RUNGS` | whole number: not set | The same as a number of temperatures. It wins. |  | fit |
| `GB_INMODEL_CONVERGE_REFILL`<br>`VGB_INMODEL_CONVERGE_REFILL` | yes or no: yes | Put waiting binaries in the places of those that have converged. |  | fit |
| `GB_INMODEL_POST_GATE_NEWBORN`<br>`VGB_INMODEL_POST_GATE_NEWBORN` | whole number: `100` | After that, the other temperatures take so many more steps. |  | fit |
| `GB_INMODEL_POST_GATE_SURVIVOR`<br>`VGB_INMODEL_POST_GATE_SURVIVOR` | whole number: `0` | The same for binaries that were not just born. |  | fit |
| `GB_INMODEL_GROUP`<br>`VGB_INMODEL_GROUP` | yes or no: no | Repeat a move with steps only until each walker has converged in each sub-band. |  | fit |
| `GB_INMODEL_GROUP_ITERS`<br>`VGB_INMODEL_GROUP_ITERS` | whole number: `3` | Converged: no rise by `_DLL` in so many rounds. |  | fit |
| `GB_INMODEL_GROUP_DLL`<br>`VGB_INMODEL_GROUP_DLL` | number: not set | How much it has to rise to go on. Not set: as for a single binary. |  | fit |
| `GB_INMODEL_GROUP_MAX_PASSES`<br>`VGB_INMODEL_GROUP_MAX_PASSES` | whole number: `20` | At most so many rounds. |  | fit |
| `GB_INMODEL_GROUP_SCALE`<br>`VGB_INMODEL_GROUP_SCALE` | text: `flat` | `flat`: the same `_DLL` everywhere. `per_source`: times the number of binaries. |  | fit |

## Galactic binaries: exchange between temperatures

Read in `globalfit/moves/gb/in_model.py`, `globalfit/moves/gb/move.py`, `globalfit/moves/gb/propose.py`, `globalfit/moves/gb/tempering.py`, `globalfit/moves/gb/workspace.py`, `globalfit/recipe.py`, `globalfit/stock/erebor/gb.py`.

| Variable | Value: default | What it does | In Python | For |
|---|---|---|---|---|
| `GB_LADDER_RATIO` | number: `1.2` | Ratio of two neighbouring temperatures in a block `GBSettings` that is set up by itself. The ready-made fits do not use it. |  | fit |
| `GB_TEMPER_EVERY_PROPOSES` | whole number: `1` | Exchange temperatures after every so many-th call of a move that takes posterior samples. |  | fit |
| `GB_TEMPER_ALL_MOVES` | 1 or 0: `1` | In a search, exchange in all moves with births and deaths, not in one of them. |  | fit |
| `GB_TEMPER_ON_REMOVAL` | 1 or 0: `1` | Without `GB_TEMPER_ALL_MOVES`: exchange in the move that removes binaries, which is the last one. |  | fit |
| `GB_RUN_FANCY_TEMPERING`<br>`VGB_RUN_FANCY_TEMPERING` | 1 or 0: not set | 0: no exchange between different walkers. Not set: as the move says. |  | fit |
| `GB_TEMPER_VERTICAL`<br>`VGB_TEMPER_VERTICAL` | yes or no: no | Also exchange within a walker, after each step. |  | fit |
| `GB_TEMPER_CELL_ORDER`<br>`VGB_TEMPER_CELL_ORDER` | text: `band` | With it: put the temperatures of a sub-band next to each other in the memory (`band`), so that they can be exchanged, or those with most binaries first (`count`). |  | debugging |
| `GB_VERTICAL_ADAPT_LADDER`<br>`VGB_VERTICAL_ADAPT_LADDER` | auto, 1 or 0: `auto` | Adapt the temperatures with the exchange within a walker. `auto`: when there is no other exchange. |  | fit |
| `GB_TEMPER_VERT_ADAPT_EVERY` | whole number: `1` | With it: adapt after so many batches. 0: never within a call. |  | fit |
| `GB_TEMPER_ALL_RUNGS` | yes or no: no | With `GB_TEMPER_VERTICAL`: exchange all temperatures of a sub-band, and not only those that took a step. |  | fit |
| `GB_TEMPER_VERTICAL_AT_REFIT` | yes or no: no | With `GB_TEMPER_VERTICAL`: exchange only in steps in which the reference of the heterodyne is renewed. |  | fit |
| `GB_VERT_EXACT_PRICE` | yes or no: no | With `GB_TEMPER_VERTICAL`: compute the likelihood of each exchange without the heterodyne. |  | fit |
| `GB_TEMPER_SKIP_SHUTOFF_BANDS` | 1 or 0: `0` | No exchange in sub-bands that a search has closed. |  | fit |
| `GB_TEMPER_SKIP_EMPTY` | 1 or 0: `1` | Do not load sub-bands without binaries for the exchange. |  | debugging |
| `GB_TEMPER_COMPACT_ROWS` | 1 or 0: `0` | Leave them out of the batches. Faster, same result. |  | cluster |
| `GB_TEMPER_CENSUS_HOIST` | 1 or 0: `0` | Count the binaries once and not for every batch. Faster, same result. |  | cluster |
| `GB_TEMPER_BATCH_PERMS` | 1 or 0: `0` | Draw the order of the walkers for all sub-bands at once. Faster, with other random numbers. |  | cluster |
| `GB_TEMPER_PRELOAD_CELLS` | whole number: `1200` | Sub-bands, times temperatures, in one batch. |  | cluster |

## Galactic binaries: sub-bands

Read in `globalfit/moves/gb/bands.py`, `globalfit/moves/gb/workspace.py`, `globalfit/stock/erebor/gb.py`, `globalfit/stock/erebor/vgb.py`.

| Variable | Value: default | What it does | In Python | For |
|---|---|---|---|---|
| `GB_SUBBAND_DIVISOR` | whole number: `8` | Sub-bands in each layer of the wavelet grid. | `fit.gb.subband_divisor` | fit |
| `GB_BAND_EDGES_MODE` | text: `uniform` | `uniform`: sub-bands of the same width. `get_n`: each as narrow as the signals allow. | `fit.gb.band_edges_mode` | fit |
| `GB_BAND_TARGET_COUNT` | whole number: `0` | For `get_n`: join sub-bands until there are about so many. 0: do not. | `fit.gb.band_target_count` | fit |
| `GB_BAND_MIN_LAYERS` | number: not set | Has no effect any more. | `fit.gb.band_min_layers` | fit |
| `GB_BAND_UNIT_STRIDE`<br>`VGB_BAND_UNIT_STRIDE` | whole number: GB `9`, VGB not set | Every so many-th sub-band is worked on at the same time. Their signals must not overlap. Verification binaries, not set: as `GB_BAND_UNIT_STRIDE`, or 2 for `VGB_BAND_EDGES_MODE=preset`. | `band_unit_stride` of the branch | fit |
| `GB_BAND_UNIT_START_PER_WALKER`<br>`VGB_BAND_UNIT_START_PER_WALKER` | yes or no: no | Each walker begins with other sub-bands. |  | fit |
| `GB_BAND_UNIT_DIR_PER_WALKER`<br>`VGB_BAND_UNIT_DIR_PER_WALKER` | yes or no: no | Each walker goes up or down through them, at random. |  | fit |
| `GB_ORTHO_SEP_FACTOR` | number: `1` | Distance that is asked for between the signals of two sub-bands that are worked on together, times their width. |  | fit |
| `GB_N_SUBBANDS` | whole number: `1024` | Sub-bands, times walkers and temperatures, in the memory of the GPU at once. More is faster and needs more memory. | `fit.gb.n_subbands` | cluster |
| `GB_WDM_BAND_SLAB_LAYERS` | whole number: `0` | Layers of data that are kept for each of them. 0: as many as needed. | `fit.gb.wdm_band_slab_layers` | cluster |
| `GB_WDM_SLAB_GUARD_LAYERS` | whole number: `0` | Extra layers on each side, when that is 0. | `fit.gb.wdm_slab_guard_layers` | cluster |
| `GB_SLAB_SUPPORT_CHECK` | 1 or 0: `1` | Stop when they are too few for the signals. |  | debugging |

## Galactic binaries: map of the F-statistic, from which births are drawn

Read in `chunked_het.py`, `globalfit/moves/gb/bands.py`, `globalfit/moves/gb/fstat_births.py`, `globalfit/moves/gb/fstat_move.py`, `globalfit/moves/gb/move.py`, `globalfit/moves/gb/passes.py`, `globalfit/recipe.py`, `globalfit/staged/describe.py`, `globalfit/stock/erebor/variants/gb_no_fg.py`, `globalfit/warmstart/para_search.py`, `sampling/fstat_gridfit.py`, `sampling/fstat_proposal.py`.

| Variable | Value: default | What it does | In Python | For |
|---|---|---|---|---|
| `GB_FSTAT_FIT_IN_MOVE` | yes or no: yes | Make the map during the run, from the residual. | `fit.gb.fstat_fit_in_move` | fit |
| `GB_FSTAT_REFIT_EVERY` | whole number: `2` | Make a new map after so many iterations. 0: only one. | `fit.gb.fstat_refit_every` | fit |
| `GB_FSTAT_REFIT_EVERY_PE` | whole number: `150` | The same while posterior samples are taken, for the map of the residual. |  | fit |
| `GB_FSTAT_REFIT_EVERY_PE_GB_FREE` | whole number: `0` | The same for the map of the whole Galaxy. 0: only one. |  | fit |
| `GB_FSTAT_FIT_DIR` | text: empty | Folder for the maps. Empty: `gb_fstat_fit` beside the store. | `fit.gb.fstat_fit_dir` | cluster |
| `GB_FSTAT_SEARCH_REF` | text: `rotate` | Whose residual the map of a search is made from: `rotate`, each walker in turn, or `min`, the one with the lowest log-likelihood. |  | fit |
| `GB_FSTAT_PE_REF` | text: `random` | The same for posterior samples: `random`, `rotate`, `min` or `max`. |  | fit |
| `GB_FSTAT_PE_REF_SEED` | whole number: `0` | Seed for `random`. |  | fit |
| `GB_FSTAT_FIT_WALKERS` | whole number: `1` | Number of walkers whose residuals go into one map. |  | fit |
| `GB_FSTAT_GB_FREE` | 1 or 0: `1` | Put the binaries back into the residual before the map is made. The moves that work on the residual do not do that. |  | fit |
| `GB_FSTAT_FIT_PER_MOVE` | 1 or 0: `0` | A map for each move. 0: moves of the same kind share one. |  | fit |
| `GB_FSTAT_FORCE_REFIT` | 1 or 0: `0` | Make a new map when a run is continued, once. |  | fit |
| `GB_FSTAT_KEEP_NODES` | 1 or 0: not set | Keep the values of the map in memory. Not set: only when a move needs them. |  | cluster |
| `FSTAT_PEAK_MIN_SNR` | number: `8` | Smallest SNR of a peak that is used. The stages of the staged run have their own. |  | fit |
| `FSTAT_PEAK_MIN_F` | number: not set | The same as a value of the F-statistic, which is SNR squared, over 2. Counts only when `FSTAT_PEAK_MIN_SNR` is not set. |  | fit |
| `GB_FSTAT_PEAK_MIN_SNR_PE_GB_FREE` | a number, or none: `6.5` | The same for the map of the whole Galaxy, while posterior samples are taken. `none`: as in the stage. |  | fit |
| `FSTAT_PEAK_MIN_SNR_COARSE` | number: not set | The same with `GB_SEARCH_STAGE_PER_WALKER`, for a walker in the first part. Not set: `FSTAT_PEAK_MIN_SNR`. |  | fit |
| `FSTAT_PEAK_MIN_SNR_FINE` | number: `6.25` | And in the second part. |  | fit |
| `FSTAT_PEAKS_PER_BAND` | whole number: `200` | At most so many peaks in each sub-band. |  | fit |
| `FSTAT_PEAKS_TO_FIT` | whole number: not set | At most so many peaks in all. Not set: no limit. |  | fit |
| `FSTAT_PEAK_HALF_MHZ` | number: `0.0025` | Half of the width of the box around a peak, in mHz. |  | fit |
| `FSTAT_PEAK_WEIGHTING` | text: `fstat` | `fstat`: stronger peaks get more births. `equal`: all the same. |  | fit |
| `FSTAT_PEAK_WEIGHT_ALPHA` | number: `0.5` | For `fstat`: births go with the F-statistic to this power. 0.5 is with the SNR. |  | fit |
| `FSTAT_PEAK_WEIGHT_ALPHA_LATE` | number: `0.25` | The same for later maps. |  | fit |
| `FSTAT_PEAK_WEIGHT_ALPHA_AFTER_EPOCH` | whole number: `1` | These are the maps after so many. |  | fit |
| `FSTAT_PEAK_WEIGHT_CELLS` | whole number: `1` | Every sub-band is divided into so many parts, and each part with a peak gets the same number of births. 0: no such rule. |  | fit |
| `FSTAT_FLOOR_EPS` | number: `0.1` | Share of the births that are uniform. |  | fit |
| `FSTAT_COMB_WEIGHT` | number: `0.3` | Share of the births from the first, coarse map of the frequencies. |  | fit |
| `FSTAT_F0_SPACING_MHZ` | number: not set | First map: distance of two frequencies, in mHz. Not set: half of 1/Tobs. |  | fit |
| `FSTAT_COMB_MC` | number: not set | First map: the chirp mass. Not set: the middle of its range. |  | fit |
| `FSTAT_COMB_NSKY` | whole number: not set | First map: number of sky positions. Not set: more at higher frequencies. |  | fit |
| `FSTAT_COMB_NSKY_MIN` | whole number: `16` | At least so many. |  | fit |
| `FSTAT_COMB_NSKY_MAX` | whole number: `512` | At most so many. |  | fit |
| `FSTAT_SKY_VC` | number: not set | Speed over the speed of light that decides how many are needed. Not set: `FSTAT_COMB_SKY_VC`. |  | fit |
| `FSTAT_COMB_SKY_VC` | number: `0.0001` | See `FSTAT_SKY_VC`. 1e-4 is the speed of the Earth around the Sun. |  | fit |
| `FSTAT_N_F0` | whole number: not set | Second map, in the box of a peak: number of frequencies. Not set: from the length of the data. |  | fit |
| `FSTAT_N_MC` | whole number: not set | With `FSTAT_FDOT_AXIS=0`: number of chirp masses. Not set: from the length of the data. |  | fit |
| `FSTAT_N_ALPHA` | whole number: `8` | Number of right ascensions. If it is set, the number of sky positions is no longer adapted. |  | fit |
| `FSTAT_N_SINDELTA` | whole number: `8` | The same for the declination. |  | fit |
| `FSTAT_N_PER_AXIS` | whole number: not set | One number for all axes that have none of their own. |  | fit |
| `FSTAT_STAGEB_SKY_ADAPT` | 1 or 0: `1` | More sky positions at higher frequencies. |  | fit |
| `FSTAT_STAGEB_NSKY_MIN` | whole number: `64` | At least so many. |  | fit |
| `FSTAT_STAGEB_NSKY_MAX` | whole number: `512` | At most so many, for the memory. 0: no limit. |  | fit |
| `FSTAT_STAGEB_GROUP_MAX_GB` | number: `8` | Memory for the peaks that are computed together, in GB. |  | cluster |
| `FSTAT_GRID_MEM_MB` | number: not set | Memory for one batch of it, in MB. Not set: all at once. |  | cluster |
| `FSTAT_FDOT_AXIS` | 1 or 0: `1` | The third axis is the frequency derivative. 0: the chirp mass. |  | fit |
| `FSTAT_FDOT_RATIO_MAX` | number: not set; for the table of `GB_FSTAT_CTR_MODE` `5` | Its range, as in `GB_FDOT_ASTRO_RATIO_MAX`. Not set: as the prior of the fit. |  | fit |
| `FSTAT_MC_MIN` | number: `0.01` | Smallest chirp mass. |  | fit |
| `FSTAT_MC_ETA` | number: `1` | Distance of two points on the third axis: so many 1/(pi Tobs^2) in the frequency derivative. |  | fit |
| `FSTAT_MC_GROUPING` | 1 or 0: `1` | Compute peaks together that need about the same number of points on the third axis. |  | cluster |
| `FSTAT_BATCH` | whole number: `4096` | Templates in one batch. |  | cluster |
| `FSTAT_CKPT_SECS` | number: `300` | Save the unfinished map after so many seconds. |  | cluster |
| `FSTAT_USE_SIGHET` | 1 or 0: `1` | Compute the map with the signal heterodyne. 0: slower, without it. |  | fit |
| `FSTAT_SIGHET_MULTIDEV` | 0, 1 or check: `0` | With it: use all GPUs of the rank. `check`: compare with one GPU. |  | cluster |
| `FSTAT_SIGHET_REF_SPACING_HZ` | number: not set | With it: distance of two references in Hz. Not set: from the grid. |  | fit |
| `FSTAT_SIGHET_REF_BLOCK` | whole number: `512` | With it: references in memory at once. |  | cluster |
| `FSTAT_PEAK_SAMPLING` | text: `grid` | Births from the `grid`, or from a mixture of Gaussians (`gmm`). Read by scripts in scripts/fstat_proposal. |  | fit |
| `FSTAT_FIT_GMM` | whole number: `0` | Fit this mixture. Read by scripts in scripts/fstat_proposal. |  | fit |
| `FSTAT_GMM_SAMPLES` | whole number: `4096` | Draws for the fit. Read by scripts in scripts/fstat_proposal. |  | fit |
| `FSTAT_GMM_MAX_COMP` | whole number: `12` | At most so many Gaussians for a peak. Read by scripts in scripts/fstat_proposal. |  | fit |
| `FSTAT_PLOT_PEAKS` | whole number: `2` | Plot so many peaks. Read by scripts in scripts/fstat_proposal. |  | fit |
| `GB_FSTAT_CTR_MODE` | text: `epoch` | Best distance, phase and orientation for a birth: `epoch`, from a table made with the map, or `unit`, computed for each batch. |  | fit |
| `GB_RJ_BIRTH_CTR_MODE` | text: `auto` | `perrow`: compute them for each birth. `table`: take the table. `auto`: `perrow` in a search. |  | fit |
| `GB_FSTAT_CTR_SMEAR` | number: not set | Widen the draw of the distance by this factor. Not set: 2 with the table, else 1.5. |  | fit |
| `GB_FSTAT_CTR_MAX_NODES` | whole number: `1000000` | Largest size of the table. |  | cluster |
| `GB_FSTAT_CTR_BATCH` | whole number: `4096` | Births in one batch of this step. |  | cluster |
| `GB_FSTAT_CTR_AUDIT` | whole number: `0` | Compare the table with an exact computation for so many births. 1 means 4096. |  | debugging |
| `GB_FSTAT_PERROW_UNIT_CACHE` | 1 or 0: `1` | For `perrow`: compute them once for each batch of sub-bands. |  | debugging |
| `GB_RJ_FSTAT_CTR_HOIST` | 1 or 0: `1` | Compute them before the births are tried, all together. |  | debugging |
| `GB_FSTAT_BIRTH_RATIO_TIGHT` | 1 or 0: `1` | Births take the frequency derivative of the map. 0: from the prior. |  | fit |
| `GB_FSTAT_BIRTH_RATIO_PHASE` | number: `6.283185307179586` | With it: width of this draw, as the phase in radians that it changes over the observation. |  | fit |
| `GB_FSTAT_BIRTH_RATIO_EPS` | number: `0.1` | With it: share from the prior. |  | fit |
| `GB_FSTAT_BIRTH_RATIO_WMIN` | number: `0.05` | With it: smallest width. |  | fit |
| `GB_FSTAT_NM_MULTIDEV` | 0, 1 or check: `1` | Use all GPUs of the rank for this. `check`: compare with one GPU. |  | cluster |
| `GB_FSTAT_NM_LANE_WEIGHTS` | numbers, with commas: not set | Share of each GPU. Not set: equal. |  | cluster |
| `GB_FSTAT_FOLD` | 1 or 0: `1` | A faster kernel for the F-statistic. Read when lisatools is imported. |  | debugging |
| `GB_FSTAT_ORBIT_CACHE` | 1 or 0: `1` | Interpolate the orbits for the F-statistic, as the likelihood does. Read when lisatools is imported. |  | debugging |

## Galactic binaries: warm start from an earlier run

Read in `globalfit/recipe.py`, `globalfit/run_record.py`, `globalfit/staged/compose.py`, `globalfit/stock/erebor/gb.py`, `globalfit/warmstart/build.py`, `globalfit/warmstart/match_referee.py`, `globalfit/warmstart/proposal.py`, `globalfit/warmstart/self_refit.py`.

| Variable | Value: default | What it does | In Python | For |
|---|---|---|---|---|
| `GB_WARM_START_COMPONENTS` | text: empty | File with a mixture of Gaussians that was fitted to an earlier run. Births are drawn from it. Empty: no warm start. | `fit.gb.warm_start_components` | fit |
| `GB_WARM_START_SOURCE_STORE` | text: empty | Store of the earlier run. If the file above is missing, it is made from it. |  | fit |
| `GB_WARM_START_SOURCE_TOBS` | number: `7776000` | Length of the data of the earlier run, in seconds. |  | fit |
| `GB_WARM_START_LAST_K` | whole number: `10` | Take the last so many rows of its store. |  | fit |
| `GB_WARM_START_BUILD_TIMEOUT` | number: `7200` | Stop when this takes longer than so many seconds. |  | cluster |
| `GB_WARM_START_REFEREE_BACKEND` | text: `cpu` | Where the overlaps for it are computed. |  | cluster |
| `GB_WARM_START_REFEREE_CHUNK_GB` | number: `1` | Memory for one batch of them, in GB. |  | cluster |
| `GB_WARM_START_WEIGHT` | number: not set | Has no effect. | `fit.gb.warm_start_weight` | fit |
| `GB_WARM_START_FLOOR_EPS` | number: `0.05` | Share of these births that is uniform. |  | fit |
| `GB_WARM_START_P_FLOOR` | number: `0` | Give each Gaussian at least this weight. |  | fit |
| `GB_WARM_START_CIRC_IMAGES` | whole number: `3` | For the density of the angles, count so many full turns on each side. Only while posterior samples are taken. |  | fit |
| `GB_WARM_START_F0_WINDOW_DF` | number: `10` | For the density, look only at Gaussians within so many 1/Tobs in frequency. |  | fit |
| `GB_WARM_START_LOGPDF_MAX_BYTES` | whole number: `1073741824` | Memory for one batch of the density, in bytes. |  | cluster |
| `GB_WARM_SELF` | yes or no: yes | During the run, fit the mixture again to the last rows of this run. | `fit.gb.warm_self` | fit |
| `GB_WARM_SELF_EVERY_SEARCH` | whole number: `1` | In a search: after so many rows. 0: never. | `fit.gb.warm_self_every_search` | fit |
| `GB_WARM_SELF_EVERY_PE` | whole number: `25` | While posterior samples are taken: after so many rows. | `fit.gb.warm_self_every_pe` | fit |
| `GB_WARM_SELF_LAST_K` | whole number: `50` | Use the last so many rows. | `fit.gb.warm_self_last_k` | fit |
| `GB_WARM_SELF_AT_ENTRY` | yes or no: yes | Do it when the move begins. No: on the rank that saves, after a save. | `fit.gb.warm_self_at_entry` | fit |
| `GB_WARM_SELF_ADOPT_LAG` | yes or no: yes | The move that made a new fit still draws from the one before. | `fit.gb.warm_self_adopt_lag` | fit |
| `GB_WARM_SELF_SPLIT_SEARCH` | three weights: `0.5,0,0.5` | In a search: shares of births from the earlier run, from this run, and from this run without the binaries that every walker has. | `fit.gb.warm_self_split_search` | fit |
| `GB_WARM_SELF_SPLIT_PE` | three weights: `1,1,1` | The same while posterior samples are taken. | `fit.gb.warm_self_split_pe` | fit |
| `GB_WARM_SELF_CONSENSUS` | number: `0.95` | Every walker has a binary when it is in more than this share of the samples. | `fit.gb.warm_self_consensus` | fit |
| `GB_WARM_SELF_FRACTION`<br>`GB_WARM_SELF_FRACTION_SEARCH` | number: not set | Has no effect any more. Use `GB_WARM_SELF_SPLIT_SEARCH` and `GB_WARM_SELF_SPLIT_PE`. |  | fit |

## Searches: a limit on the number of binaries

Read in `globalfit/moves/gb/move.py`, `globalfit/moves/gb/optional/caps.py`, `globalfit/recipe.py`, `globalfit/stock/erebor/gb.py`, `globalfit/stock/erebor/variants/gb_no_fg.py`.

| Variable | Value: default | What it does | In Python | For |
|---|---|---|---|---|
| `GB_LEAF_CAP_START` | whole number: not set; in a search with `gb_no_fg` `1` | First limit on the number of binaries of a walker in each part of the band. It rises during the search. Not set: no limits. |  | fit |
| `GB_LEAF_CAP_MIN_ITERS` | whole number: `3` | The limit of a part rises when the log-likelihood did not improve there for so many iterations. |  | fit |
| `GB_LEAF_CAP_LL_IMPROVE` | 1 or 0: `1`; with `GB_LEAF_CAP_ITER_ONLY=1` `0` | This rule. 0: an older one, which compares with the scatter of the log-likelihood. |  | fit |
| `GB_LEAF_CAP_NDIM` | number: `8` | An improvement is half of this, the number of parameters of a binary. |  | fit |
| `GB_LEAF_CAP_LL_NSIGMA` | number: `3` | For the older rule: how many widths of the scatter. |  | fit |
| `GB_LEAF_CAP_OCCUPANCY` | 1 or 0: `1` | For the older rule: the limit has to be reached before it rises. |  | fit |
| `GB_LEAF_CAP_ITER_ONLY` | yes or no: no | Raise the limits after `GB_LEAF_CAP_MIN_ITERS` iterations, whatever happens. | `fit.gb.leaf_cap_iter_only` | fit |
| `GB_LEAF_CAP_PER_WALKER` | yes or no: no | Limits of its own for each walker. | `fit.gb.leaf_cap_per_walker` | fit |
| `GB_LEAF_CAP_REQUIRE_IMPROVEMENT` | 1 or 0: `0` | Begin to count the iterations when a part has improved once. |  | fit |
| `GB_LEAF_CAP_ENGAGE_TOL` | number: `0.1` | With it: what counts as improved. |  | fit |
| `GB_LEAF_CAP_ALL_WALKERS` | 1 or 0: `0` | Raise a limit only when no walker improves any more, and not only the best one. |  | fit |
| `GB_CAP_DIVISOR` | whole number: `1` | Parts in each sub-band that have a limit. | `fit.gb.cap_divisor` | fit |
| `GB_CAP_STAGGER` | yes or no: yes | Shift the parts by half a width against the sub-bands. | `fit.gb.cap_stagger` | fit |
| `GB_CAP_OVERLAP_FRAC` | number: `0` | Share of its width that a part overlaps with the next. | `fit.gb.cap_overlap_frac` | fit |
| `GB_CAP_CELL_MAX` | whole number: `0` | No limit rises above this. 0: `GB_NLEAVES_MAX`. |  | fit |
| `GB_CAP_DRIFT_GATE` | 1 or 0: `1` | Steps must not bring a binary into a part where the limit is reached. |  | fit |
| `GB_CAP_DRIFT_GATE_EDGE_LEAK` | 1 or 0: `0` | Keep this rule also when the parts are the sub-bands. |  | fit |
| `GB_CAP_INMODEL_HEADROOM` | whole number: `2` | But so many more than the limit may come by steps. |  | fit |
| `GB_CAP_DEST_BAND` | 1 or 0: `1` | Take the limit at the new frequency. 0: at the old one. |  | debugging |
| `GB_CAP_TEMPER_GATE` | 1 or 0: `1` | The limits also hold when temperatures are exchanged. |  | fit |
| `GB_CAP_LL_SOURCE` | text: `auto` | Log-likelihood of a part from the `residual`, or from the binaries (`source`). `auto`: from the residual where the grid is fine enough. |  | fit |
| `GB_SEARCH_CAP_QUIESCENT` | 1 or 0: `1` | The search does not end while a limit is about to rise. |  | fit |
| `GB_SEARCH_CAP_HEADROOM` | whole number: `0` | The search does not end before every part with binaries has so many free places. 0: no such rule. |  | fit |

## Searches: closing sub-bands and ending

Read in `globalfit/monitor/_generator.py`, `globalfit/moves/gb/move.py`, `globalfit/moves/gb/optional/replace.py`, `globalfit/moves/gb/propose.py`, `globalfit/moves/gb/search_control.py`, `globalfit/recipe.py`, `globalfit/staged/compose.py`, `globalfit/staged/describe.py`, `globalfit/stock/erebor/gb.py`.

| Variable | Value: default | What it does | In Python | For |
|---|---|---|---|---|
| `GB_SEARCH_BAND_SHUTOFF_PER_WALKER` | yes or no: yes | Close a sub-band of a walker, so that no births, deaths and exchanges are tried there, when its log-likelihood no longer rises. | `fit.gb.search_shutoff_per_walker` | fit |
| `GB_SEARCH_BAND_SHUTOFF_CONV_ITER` | whole number: `3`; in a move that you make yourself `5` | No rise for so many iterations. | `fit.gb.search_shutoff_conv_iter` | fit |
| `GB_SEARCH_BAND_SHUTOFF_LL_TOL` | number: not set; on the page that shows a run `4` | A rise is more than this. Not set: half of `GB_LEAF_CAP_NDIM`, which is 4. |  | fit |
| `GB_SEARCH_BAND_SHUTOFF_REQUIRE_OCC` | 1 or 0: `1` | Do not close a sub-band without binaries by this rule. |  | fit |
| `GB_SEARCH_BAND_SHUTOFF_ALL_WALKERS` | yes or no: yes | Close it only when that is so for every walker. |  | fit |
| `GB_SEARCH_STAGE_END_ON_SHUTOFF` | yes or no: yes | The stage ends when all sub-bands are closed. |  | fit |
| `GB_PLATEAU_ITERS` | whole number: `5` | The stage also ends when the number of binaries did not grow for so many iterations. |  | fit |
| `GB_SEARCH_STAGE_PER_WALKER` | yes or no: no | Two parts of the search for each walker and sub-band: first binaries with a higher SNR, then fainter ones. | `fit.gb.search_stage_per_walker` | fit |
| `GB_SEARCH_STAGE_MIN_ITERS` | whole number: `20` | With it: the second part begins when the number did not change for so many iterations. | `fit.gb.search_stage_min_iters` | fit |
| `GB_OPT_SNR_LIMIT_SEARCH_COARSE` | number: not set | With it: smallest SNR in the first part. Not set: that of the move. | `fit.gb.opt_snr_limit_search_coarse` | fit |
| `GB_OPT_SNR_LIMIT_SEARCH_FINE` | number: `5` | With it: smallest SNR in the second part. | `fit.gb.opt_snr_limit_search_fine` | fit |
| `GB_RJ_BAND_SHUTOFF_SCOPE` | text: `search` | Another rule, for high frequencies: try no births in a sub-band that stays empty. `search`: in searches. `all`: always. `off`: never. |  | fit |
| `GB_RJ_BAND_SHUTOFF_ITERS` | whole number: `2` | Empty in every walker for so many iterations. 0: never. |  | fit |
| `GB_RJ_BAND_SHUTOFF_AFTER` | whole number: not set | The older name of `GB_RJ_BAND_SHUTOFF_ITERS`. |  | fit |
| `GB_RJ_BAND_SHUTOFF_FMIN_MHZ` | number: `10` | Only above this frequency, in mHz. |  | fit |
| `GB_RJ_BAND_SHUTOFF_RESET_ITERS` | whole number: `10` | After so many iterations, open them again if the noise has changed. |  | fit |
| `GB_RJ_BAND_SHUTOFF_NOISE_TOL` | number: `0.001` | Changed: a parameter of the noise by more than this share. |  | fit |
| `GB_RJ_BAND_SHUTOFF_EPOCH_REVIVE` | 1 or 0: `0` | Open them again with every new map of the F-statistic. |  | fit |
| `GB_COLD_RESEED_EVERY` | whole number: `0` | In the move that replaces binaries: start the hottest temperature again from the cold chain after so many iterations. 0: never. |  | fit |
| `GB_COLD_RESEED_REPLACE_PASSES` | whole number: `3` | With it: rounds of replacing before that. |  | fit |

## Searches: replacing a binary

Read in `globalfit/moves/gb/optional/replace.py`, `globalfit/recipe.py`.

| Variable | Value: default | What it does | In Python | For |
|---|---|---|---|---|
| `GB_REPLACE_PASSES` | names, as fstat,warm: not set | Where the new binaries come from: the map of the F-statistic, the warm start, or both. Not set: what there is. |  | fit |
| `GB_REPLACE_WARM_PASS` | 1 or 0: `1` | Also take them from the warm start, if there is one. |  | fit |
| `GB_REPLACE_CTR_MODE` | text: `auto` | As `GB_RJ_BIRTH_CTR_MODE`. |  | fit |
| `GB_REPLACE_INCELL` | text: `trilinear` | Draw within a cell of the map after its corners, or `uniform`. |  | fit |
| `GB_REPLACE_PHASE_MAX` | auto, 1 or 0: `auto` | Take the best phase. `auto`: in a search. |  | fit |
| `GB_REPLACE_FSTAT_MAX` | auto, 1 or 0: `auto` | Take the best amplitude and orientation. `auto`: in a search. |  | fit |
| `GB_REPLACE_SLOT0_FLOOR_EPS` | number: `0.05` | Share of the distances that are drawn uniformly. |  | fit |
| `GB_REPLACE_DEBUG` | 1 or 0: `0` | Check that the residual is the same after a binary that was refused. |  | debugging |
| `GB_REPLACE_FORCE_ACCEPT` | 1 or 0: `0` | Accept every one. Only for a test. |  | debugging |

## Searches: maximum of the log-likelihood

Read in `globalfit/moves/globalfitmove.py`, `globalfit/staged/compose.py`, `globalfit/staged/describe.py`, `globalfit/staged/moves.py`.

| Variable | Value: default | What it does | In Python | For |
|---|---|---|---|---|
| `MAXLOGL_TOL` | number: `5` | A search for the best noise, or for the best sources, goes on while the log-likelihood rises by more than this. |  | fit |
| `MAXLOGL_MAX_ITER` | whole number: `0` | At most so many rounds. 0: no limit. |  | fit |
| `MAXLOGL_ITERS_PER_STEP` | whole number: `10` | Rounds in one iteration, which is one row of the store. |  | fit |
| `MAXLOGL_PER_WALKER` | yes or no: yes | Every walker has to stop rising. No: only the best one. |  | fit |
| `MAXLOGL_FREEZE_CONVERGED` | yes or no: no | Hold the walkers that have stopped. |  | fit |
| `MAXLOGL_LOG_EVERY` | whole number: `1` | Log every so many-th round. 0: none. |  | fit |
| `NOISE_SEARCH_CHECKS` | whole number: `5` | Stopped: no rise for so many rounds. |  | fit |

## The staged run

Read in `globalfit/recipe.py`, `globalfit/run.py`, `globalfit/staged/command.py`, `globalfit/staged/compose.py`, `globalfit/staged/settings.py`.

| Variable | Value: default | What it does | In Python | For |
|---|---|---|---|---|
| `COMBINED_SMOKE` | 1 or 0: `0` | A small run with all stages, for a test. |  | debugging |
| `COMBINED_DRY_RUN` | 1 or 0: `0` | Put the fit together and stop. |  | debugging |
| `GF_PRINT_RECIPE` | 1 or 0: `0` | Print the stages with their moves and stop, as `--print-recipe`. |  | debugging |
| `NULL_CHECK_ONLY` | yes or no: no | Compute the log-likelihood of the start and stop. With all sources at the true values it has to be that of the noise alone. |  | debugging |
| `GB_ONLY` | 1 or 0: `0` | Sample only galactic binaries, with fixed noise (`erebor.gb_no_fg`). |  | fit |
| `REMOVE_BRANCHES` | names, as gb,vgb: empty | Leave these out: of the fit, and of the default for `SOURCE_TYPES`. |  | fit |
| `STAGE_V9_SEARCH` | 1 or 0: `1` | The search for binaries has the numbered stages. 0: one older stage. |  | fit |
| `GB_SEARCH_STAGES` | numbers, as 1,2: not set | Which of the three numbered stages. Not set: all. |  | fit |
| `GB_SEARCH_SEED_ITERS` | whole number: `5` | Iterations of the stage before them, in which the binaries of the earlier run come in. 0: no such stage. |  | fit |
| `STAGE_SKIP_NOISE` | 1 or 0: `0` | No stages that search for the noise. |  | fit |
| `STAGE_FORCE_NOISE_SEARCH` | 1 or 0: `0` | Have them also when the noise starts at given values. |  | fit |
| `STAGE_NOISE_PSD_ONLY` | 1 or 0: `0` | They search for the instrument noise only. The foreground stays at `GALFOR_START_PARAMS`. |  | fit |
| `STAGE_SKIP_NOISE_VGB` | 1 or 0: `0` | No stage for noise and verification binaries together. |  | fit |
| `STAGE_NOISE_ONLY` | 1 or 0: `0` | Stop after the stages for the noise. |  | fit |
| `STAGE_NOISE_VGB_PE` | 1 or 0: `0` | After them, take posterior samples of noise and verification binaries. |  | fit |
| `STAGE_SKIP_SOURCE_SEARCH` | 1 or 0: `0` | No stage that searches for black holes, EMRIs and stellar-mass binaries. |  | fit |
| `SOURCE_SEARCH_POSITION` | text: `first` | Where this stage is: `first`, or `after_seed`, when the binaries of the earlier run are in. |  | fit |
| `SOURCE_SEARCH_CHECKS` | whole number: not set | As `NOISE_SEARCH_CHECKS`, for this stage. Not set: the same. |  | fit |
| `SOURCE_SEARCH_TOL` | number: not set | As `MAXLOGL_TOL`, for this stage. Not set: the same. |  | fit |
| `SOURCE_SEARCH_MAX_ROUNDS` | whole number: not set | As `MAXLOGL_MAX_ITER`, for this stage. Not set: the same. |  | fit |
| `GB_SEARCH_SOURCE_EVERY` | whole number: `5` | In the searches for binaries, the other sources take steps in every so many-th iteration. |  | fit |
| `GB_SEARCH_1_SOURCE_EVERY`<br>`GB_SEARCH_2_SOURCE_EVERY`<br>`GB_SEARCH_3_SOURCE_EVERY` | whole number: not set | The same for one stage. 0: never. Not set: `GB_SEARCH_SOURCE_EVERY`. |  | fit |
| `GB_SEARCH_2_OPT_SNR`<br>`GB_SEARCH_3_OPT_SNR` | number: `5` | Smallest optimal SNR of a binary in this stage. Stage 1 has 8. |  | fit |
| `GB_SEARCH_1_PRIOR_BIRTHS`<br>`GB_SEARCH_2_PRIOR_BIRTHS`<br>`GB_SEARCH_3_PRIOR_BIRTHS` | yes or no: 1 no, 2 yes, 3 yes | The move that removes binaries also draws new ones from the prior. |  | fit |
| `GB_SEARCH_1_NOISE_MODE`<br>`GB_SEARCH_2_NOISE_MODE`<br>`GB_SEARCH_3_NOISE_MODE` | text: not set | The noise in this stage: `fixed`, `interleaved` (searched several times in an iteration) or `cycle_end` (at its end, until it has converged). Not set: `fixed`, and `interleaved` in stage 3. |  | fit |
| `GB_SEARCH_1_NOISE_MAX_ROUNDS`<br>`GB_SEARCH_2_NOISE_MAX_ROUNDS`<br>`GB_SEARCH_3_NOISE_MAX_ROUNDS` | whole number: `5000` | For `cycle_end`: at most so many rounds. |  | fit |
| `GB_SEARCH_1_RESET_VALVES`<br>`GB_SEARCH_2_RESET_VALVES`<br>`GB_SEARCH_3_RESET_VALVES` | yes or no: no | Open all closed sub-bands when this stage begins. |  | fit |
| `GB_SEARCH_1_NUM_REPEAT_PROPOSALS`<br>`GB_SEARCH_2_NUM_REPEAT_PROPOSALS`<br>`GB_SEARCH_3_NUM_REPEAT_PROPOSALS` | whole number: not set | As `GB_NUM_REPEAT_PROPOSALS`, for this stage. Not set: the same. |  | fit |
| `GB_SEARCH_1_INMODEL_GROUP_ITERS`<br>`GB_SEARCH_2_INMODEL_GROUP_ITERS`<br>`GB_SEARCH_3_INMODEL_GROUP_ITERS` | whole number: not set | As `GB_INMODEL_GROUP_ITERS`, for this stage. |  | fit |
| `GB_SEARCH_1_INMODEL_CONVERGE_ITERS`<br>`GB_SEARCH_2_INMODEL_CONVERGE_ITERS`<br>`GB_SEARCH_3_INMODEL_CONVERGE_ITERS` | whole number: not set | As `GB_INMODEL_CONVERGE_ITERS`, for this stage. |  | fit |
| `GB_SEARCH_1_FSTAT_REFIT_EVERY`<br>`GB_SEARCH_2_FSTAT_REFIT_EVERY`<br>`GB_SEARCH_3_FSTAT_REFIT_EVERY` | whole number: not set | As `GB_FSTAT_REFIT_EVERY`, for this stage. |  | fit |
| `GB_SEARCH_3_WARM_EVERY` | whole number: `5` | In stage 3, births from the warm start in every so many-th iteration. |  | fit |
| `GB_SEARCH_SAMPLE_NOISE_ALL_STAGES` | 1 or 0: `0` | `interleaved` in all three stages. |  | fit |
| `GB_SEARCH_NOISE_CHECKS` | whole number: `1` | As `NOISE_SEARCH_CHECKS`, for the noise within these stages. |  | fit |
| `GB_SEARCH_NOISE_ITERS_PER_STEP` | whole number: `0` | As `MAXLOGL_ITERS_PER_STEP`, for the same. 0: the same number. |  | fit |
| `GB_SEARCH_LEGS` | 1 or 0: `0` | Store a row after each group of moves, and not only after all of them. A run that is stopped then loses less. |  | fit |
| `GB_SEARCH_DROP_MOVES` | names: empty | Leave these moves out of the search stages. |  | fit |
| `GB_SEARCH_INMODEL_AFTER_REMOVAL` | yes or no: yes | Take steps after the move that removes binaries. |  | fit |
| `GB_SEARCH_IN_MODEL_REPLACE` | yes or no: no | Take steps after the move that replaces them. |  | fit |
| `STAGE_REPLICA_PE` | 1 or 0: `1` | A stage before the last one that takes samples until nothing drifts any more. |  | fit |
| `REPLICA_PE_WINDOW` | whole number: `10` | For it: look at the last so many rows. |  | fit |
| `REPLICA_PE_LEAF_TOL` | number: `10` | For it: the number of binaries may change by this much. |  | fit |
| `REPLICA_PE_LNL_TOL` | number: `100` | For it: the log-likelihood may change by this much. |  | fit |
| `REPLICA_PE_MIN_ITERS` | whole number: not set | For it: at least so many iterations. Not set: `REPLICA_PE_WINDOW`. |  | fit |
| `FULL_PE_WEIGHTED_CYCLE` | 1 or 0: `1` | Last stage: draw in each iteration which moves run, as many as there are. |  | fit |
| `FULL_PE_RANDOM_CHOICE` | 1 or 0: `0` | Last stage: one move, drawn at random, in each iteration. |  | fit |
| `GF_PERSIST_STAGE_START` | yes or no: no | A stage of a run that is continued goes on counting its iterations, and does not begin at 0. |  | fit |

## The staged run: lowering the foreground again and again

Read in `globalfit/noise_ratchet.py`, `globalfit/recipe.py`, `globalfit/staged/compose.py`.

| Variable | Value: default | What it does | In Python | For |
|---|---|---|---|---|
| `GALFOR_RATCHET` | yes or no: no | In stage 3, push the foreground down and let it go in turns, so that binaries take its place. Not in use since October 2026. |  | fit |
| `GALFOR_RATCHET_HOLD` | whole number: `3` | Iterations in which it is held down. |  | fit |
| `GALFOR_RATCHET_RELEASE` | whole number: `2` | Iterations in which it is free. |  | fit |
| `GALFOR_RATCHET_CYCLES` | whole number: `2` | How often, at most. |  | fit |
| `GALFOR_RATCHET_RELEASE_FIRST` | yes or no: no | Begin with a free part. |  | fit |
| `GALFOR_RATCHET_STOP_RULE` | text: `galfor` | End by the change of the foreground (`galfor`), of the log-likelihood (`gain`), or only after `_CYCLES` (`off`). |  | fit |
| `GALFOR_RATCHET_MIN_GAIN` | number: `0` | For `gain`: end when the log-likelihood rose by less. |  | fit |
| `GALFOR_RATCHET_MIN_DROP` | number: `0.01` | For `galfor`: end when it fell by less than this share. |  | fit |
| `GALFOR_RATCHET_DROP_BAND` | two numbers in Hz: not set | For `galfor`: in this band. Not set: 3e-3,5e-3. |  | fit |
| `GALFOR_RATCHET_MIN_NUDGES` | whole number: `0` | Do not end before so many pushes. |  | fit |
| `GALFOR_RATCHET_DLOG10_AMP` | number: `-0.05` | A push adds this to the logarithm of the amplitude. |  | fit |
| `GALFOR_RATCHET_DLOG10_FK` | number: `-0.1` | The same for f_k. |  | fit |
| `GALFOR_RATCHET_DLOG10_F2` | number: `-0.15` | The same for f_2. |  | fit |
| `GALFOR_RATCHET_RELEASE_CHECKS` | whole number: not set | As `NOISE_SEARCH_CHECKS`, for the free part. Not set: the same. |  | fit |
| `GALFOR_RATCHET_RELEASE_ITERS` | whole number: `5000` | At most so many rounds in the free part. |  | fit |
| `GALFOR_RATCHET_RELEASE_TOL` | number: `5` | As `MAXLOGL_TOL`, for the free part. |  | fit |
| `GALFOR_RATCHET_CLOCK_RESET` | yes or no: no | Begin again when a run is continued. |  | fit |
| `GALFOR_RATCHET_CLOCK_START` | whole number: `0` | With it: begin at this iteration. |  | fit |
| `GALFOR_RATCHET_HOLD_STAGE` | yes or no: yes | The stage does not end before that. |  | fit |
| `GALFOR_RATCHET_END_STAGE_ON_STOP` | 1 or 0: `1` | And then it ends. |  | fit |
| `GALFOR_RATCHET_SHUTOFF_MIN_FREQ` | number: `0.007` | Close sub-bands only above this frequency, in Hz, until then. |  | fit |
| `GALFOR_RATCHET_REFIT_ONLY_ON_NUDGE` | yes or no: yes | New maps of the F-statistic only after a push. |  | fit |

## Galactic binaries: likelihood

Read in `globalfit/stock/erebor/variants/gb_no_fg.py`, `globalfit/stock/erebor/vgb.py`, `wdm_lookup_store.py`.

| Variable | Value: default | What it does | In Python | For |
|---|---|---|---|---|
| `GB_LIKELIHOOD` | text: `lookup` | `lookup`: templates from a table of wavelets. `chunked`: with a heterodyne in pieces. | `fit.gb.likelihood` | fit |
| `GB_SIGHET_INMODEL` | yes or no: yes | Steps use the signal heterodyne: the template relative to a reference close to it. Much faster. | `fit.gb.sighet_inmodel` | fit |
| `VGB_SIGHET_INMODEL` | yes or no: yes | The same for the verification binaries. Not set: as `GB_SIGHET_INMODEL`. | `fit.vgb.sighet_inmodel` | fit |
| `GB_LOOKUP_TABLE_PATH` | text: empty | File with the table of wavelets. Empty: made when it is missing, in `GB_LOOKUP_TABLE_DIR`. | `fit.gb.lookup_table_path` | cluster |
| `GB_LOOKUP_TABLE_DIR` | text: empty | Folder for the table. Empty: `LISATOOLS_LOOKUP_TABLE_DIR`. | `fit.gb.lookup_table_dir` | cluster |
| `LISATOOLS_LOOKUP_TABLE_DIR` | text: not set | Folder for all tables of wavelets, which your runs share. Not set: `~/.cache/gb_lookup_tables`. |  | cluster |
| `GB_LOOKUP_N_NODES` | whole number: `-1` | `lookup`: points in time at which the response is computed. -1: one every 2.8 days. | `fit.gb.lookup_n_nodes` | fit |
| `GB_LOOKUP_K_COARSE` | yes or no: yes | `lookup`: compute the part of the response that changes slowly at fewer points. | `fit.gb.lookup_k_coarse` | fit |
| `GB_LOOKUP_FILL` | yes or no: yes | `lookup`: also add and subtract templates with the table. | `fit.gb.lookup_fill` | fit |
| `GB_LOOKUP_NODE_SPACING_DAYS` | number: `2.8` | For `GB_LOOKUP_N_NODES=-1`: the distance of the points, in days. Read by gbgpu. |  | fit |
| `GB_LOOKUP_VERBOSE` | 1 or 0: not set | Messages of the kernel for the table. Read by gbgpu. |  | debugging |
| `CHUNKED_NT_SUB` | whole number: `256`; with `GB_DEBUG=1` `64` | `chunked`: points in time of a piece. | `fit.gb.nt_sub` | fit |
| `CHUNKED_N_PAD` | whole number: `32`; with `GB_DEBUG=1` `8` | `chunked`: points that the pieces overlap. | `fit.gb.n_pad` | fit |
| `CHUNKED_N_SPARSE` | whole number: `256`; with `GB_DEBUG=1` `64` | `chunked`: points of the heterodyne in a piece. | `fit.gb.n_sparse` | fit |
| `CHUNKED_N_CP_SIG` | whole number: `48`; with `GB_DEBUG=1` `16` | `chunked`: points of the splines of the signal. | `fit.gb.n_cp_sig` | fit |
| `CHUNKED_N_CP_ORBIT` | whole number: `32`; with `GB_DEBUG=1` `16` | `chunked`: points of the splines of the orbits. | `fit.gb.n_cp_orbit` | fit |

## Galactic binaries: signal heterodyne

Read in `globalfit/moves/gb/chol_cache.py`, `globalfit/moves/gb/diagnostics.py`, `globalfit/recipe.py`, `globalfit/stock/erebor/gb.py`, `globalfit/stock/erebor/variants/gb_no_fg.py`, `globalfit/stock/erebor/vgb.py`, `info_matrix_ll.py`.

| Variable | Value: default | What it does | In Python | For |
|---|---|---|---|---|
| `SIGHET_NT_LAYER` | whole number: not set | Points in time at which the heterodyne is computed. Not set: 64 up to three months of data, then one every 35 hours. -1: always the latter. | `fit.gb.sighet_nt_layer` | fit |
| `SIGHET_NT_AUTO_SPACING_H` | number: `35` | For -1: their distance in hours. Read by gbgpu. |  | fit |
| `SIGHET_N_SPARSE_FD` | whole number: `1024` | Points in frequency of the reference. | `fit.gb.sighet_n_sparse_fd` | fit |
| `SIGHET_N_CP` | whole number: `256` | Points of the splines of the signal. -1: from the length of the data. 0: no splines. | `fit.gb.sighet_n_cp` | fit |
| `SIGHET_N_CP_SPACING` | number: `30239.999999999996` | For -1: their distance in seconds. Read by gbgpu. |  | fit |
| `SIGHET_V5` | whole number: `1` | The kernel in use. 0: the one before. 2: for comparisons. | `fit.gb.sighet_v5` | debugging |
| `SIGHET_V4_KNOTS` | whole number: `128` | Points at which the kernel computes the ratio to the reference. 0: at all. | `fit.gb.sighet_v4_knots` | fit |
| `SIGHET_V4_BAND` | whole number: `16` | Neighbours of a point that count for the spline between them. 0: all. | `fit.gb.sighet_v4_band` | fit |
| `SIGHET_V3_NODES` | whole number: `64` | The same as `SIGHET_V4_KNOTS`, for an older kernel. 0: off. -1: from the data. | `fit.gb.sighet_v3_nodes` | debugging |
| `SIGHET_MAX_R` | number: `0` | Largest ratio to the reference. 0: no limit. | `fit.gb.sighet_max_r` | debugging |
| `SIGHET_TUKEY_ALPHA` | number: `0.01` | Share of the data under the taper of the reference. | `fit.gb.sighet_tukey_alpha` | fit |
| `SIGHET_REF_BUILD` | text: `lookup` | Make the reference from the table of wavelets (`lookup`) or in the frequency domain (`fd`). | `fit.gb.sighet_ref_build` | fit |
| `SIGHET_ANCHOR_ENGINE` | text: `lookup` | Likelihood of the reference itself: `lookup` or `chunked`. | `fit.gb.sighet_anchor_engine` | fit |
| `SIGHET_ANCHOR_CORRECT` | 1, 0 or auto: `1` | Correct the heterodyne so that it is exact at the reference. Read by gbgpu. |  | fit |
| `SIGHET_INFOMAT_ENGINE` | text: `lookup` | Information matrix from the table of wavelets (`lookup`), or as before (`default`). | `fit.gb.sighet_infomat_engine` | fit |
| `SIGHET_INFOMAT` | 1 or 0: `0` | For `default`: the information matrix from differences of the log-likelihood. Read by gbgpu. |  | fit |
| `SIGHET_INFOMAT_BATCH` | whole number: `4096` | With it: templates in one batch. |  | cluster |
| `SIGHET_INFOMAT_EPS_SCALE` | number: `1` | With it: factor on the steps of the differences. Read by gbgpu. |  | fit |
| `SIGHET_INFOMAT_ONESIDED` | 1 or 0: `0` | With it: differences to one side only. Read by gbgpu. |  | debugging |
| `SIGHET_INFOMAT_VALIDATE` | 1 or 0: `0` | With it: compare with the other way. Read by gbgpu. |  | debugging |
| `SIGHET_CP_REPR` | text: `carrier` | What the splines hold: `carrier`, `polar` or `reim`. Read by gbgpu. |  | debugging |
| `SIGHET_CARRIER_LAYOUT` | text: `sym` | How the sums of the reference are stored: `sym`, `collapsed` or `full`. Read by gbgpu. |  | debugging |
| `SIGHET_CARRIER_COLLAPSE` | 1 or 0: `1` | 0: as `SIGHET_CARRIER_LAYOUT=full`. Read by gbgpu. |  | debugging |
| `SIGHET_CARRIER_C1` | 1 or 0: `1` | Count the change of the signal within a wavelet. Read by gbgpu. |  | debugging |
| `SIGHET_FSTAT_CARRIER` | 1 or 0: `1` | The same way for the F-statistic. Read by gbgpu. |  | debugging |
| `SIGHET_SETUP_PROFILE` | 1 or 0: `0` | Log the time of the parts of making a reference. Read by gbgpu. |  | debugging |
| `GB_SIGHET_FSTAT_MODE` | whole number: `0` | 1: check the sums of the F-statistic. Read by gbgpu. |  | debugging |
| `GB_SIGHET_V5_VERBOSE` | 1 or 0: not set | Messages of the kernel. Read by gbgpu. |  | debugging |
| `GB_SIGHET_INMODEL_WINDOWED` | 1 or 0: not set | Keep only the layers around each reference. Not set: with `SIGHET_V5`. Read by gbgpu. |  | cluster |
| `GB_SIGHET_WINDOW_MARGIN` | whole number: `1` | With it: extra layers on each side. Read by gbgpu. |  | debugging |
| `GB_SIGHET_FOLD_MAX_BYTES` | whole number: `1073741824` | Memory for one batch of references, in bytes. Read by gbgpu. |  | cluster |
| `GB_PHASE_MAX_FUSED` | 1 or 0: `1` | Find the best phase with one likelihood and not with two. Read by gbgpu. |  | debugging |
| `GB_SIGHET_GATE_CENTER` | text: `random` | A binary may not go far from its reference. The middle of the allowed region is drawn at `random`, or is where it was at the `start`, which makes posteriors too narrow. | `fit.gb.sighet_gate_center` | fit |
| `GB_SIGHET_TRUST_DLNA` | number: `1.5` | Half of the width of this region in the logarithm of the amplitude. 0: no limit. |  | fit |
| `GB_SIGHET_TRUST_SNR_C` | number: `30` | Narrower for strong signals: this over the SNR. 0: the same for all. |  | fit |
| `GB_SIGHET_TRUST_DLNA_MIN` | number: `0.3` | But not narrower than this. |  | fit |
| `GB_SIGHET_TRUST_DPHASE` | number: `0.5` | Half of the width of this region in the phase, in radians. 0: no limit. |  | fit |
| `GB_SIGHET_TRUST_PHASE_C` | number: `0` | Wider for weak signals: this over the SNR. 0: the same for all. |  | fit |
| `GB_SIGHET_TRUST_DPHASE_MAX` | number: `20` | But not wider than this. |  | fit |
| `GB_SIGHET_REFRESH_EVERY` | whole number: `0` | Make new references after so many steps in one call. 0: never. |  | fit |
| `GB_SIGHET_REFRESH_DPHASE` | number: `0.5` | With it: only for binaries whose phase moved by more than this. |  | fit |
| `GB_SIGHET_REFRESH_MIN_BETA` | number: `0.1` | With it: only for inverse temperatures above this. |  | fit |
| `GB_SIGHET_ANCHOR_CHECK` | 1 or 0: `0` | Compare the heterodyne with the full likelihood at the reference, in every batch. |  | debugging |
| `GB_SIGHET_DRIFT_CHECK` | 1 or 0: `0` | Log how far the binaries went from their references. |  | debugging |
| `GB_SIGHET_TIER_SCAN` | text: empty | Log the error of the heterodyne at these distances from the reference, in radians of phase, with commas. |  | debugging |
| `GB_SIGHET_DISSECT` | number: not set | With it: store the parts of the likelihood when the error is above this. |  | debugging |
| `GB_SIGHET_DISSECT_MAX` | whole number: `32` | With it: at most so many files. |  | debugging |
| `GB_SIGHET_DISSECT_RAW` | 1 or 0: `0` | With it: also store the data. |  | debugging |
| `GB_SIGHET_SWEEP` | text: empty | With it: compare other settings of the heterodyne, for example `nt_layer=256;n_cp=512`. |  | debugging |
| `GB_SIGHET_SWEEP_BLOCKS` | whole number: `2` | For `GB_SIGHET_SWEEP`: so many batches. |  | debugging |
| `GB_SIGHET_SWEEP_F0` | numbers in Hz: empty | For `GB_SIGHET_SWEEP`: binaries at these frequencies. |  | debugging |
| `GB_SIGHET_SWEEP_F0_TOL_HZ` | number: `2e-06` | For `GB_SIGHET_SWEEP`: within this, in Hz. |  | debugging |
| `GB_SIGHET_SWEEP_MAX_SRC` | whole number: `512` | For `GB_SIGHET_SWEEP`: at most so many binaries. |  | debugging |

## Verification binaries

Read in `globalfit/recipe.py`, `globalfit/staged/compose.py`, `globalfit/stock/erebor/vgb.py`.

| Variable | Value: default | What it does | In Python | For |
|---|---|---|---|---|
| `VGB_TABLE` | text: `auto` | Which table: `mojito`, `public`, or `auto` for that of mojito where it is found. | `fit.vgb.table` | fit |
| `VGB_OPT_SNR_LIMIT` | number: `0` | Smallest optimal SNR. 0: none, because these binaries are known to be there. |  | fit |
| `VGB_SAMPLE_DISTANCE` | yes or no: yes | Sample the distance and not the amplitude. | `fit.vgb.sample_distance` | fit |
| `VGB_CHIRP_MASS_BASIS` | yes or no: yes | Also sample the chirp mass. No: it stays at the value of the table. | `fit.vgb.chirp_mass_basis` | fit |
| `VGB_RATIO_INIT_WIDTH` | number: `0.02` | Scatter of r (see `GB_FDOT_ASTRO_RATIO_MAX`) at the start, as a share of its prior, times `VGB_START_FACTOR`. | `fit.vgb.ratio_init_width` | fit |
| `VGB_BAND_EDGES_MODE` | text: `uniform` | As `GB_BAND_EDGES_MODE`. `preset`: a sub-band around each binary. | `fit.vgb.band_edges_mode` | fit |
| `VGB_BAND_LAYERS` | whole number: `8` | For `uniform`: join so many sub-bands of the galactic binaries. | `fit.vgb.band_layers` | fit |
| `VGB_BAND_TARGET_COUNT` | whole number: `0` | As `GB_BAND_TARGET_COUNT`. | `fit.vgb.band_target_count` | fit |
| `VGB_BAND_MIN_LAYERS` | number: `1` | Has no effect any more. | `fit.vgb.band_min_layers` | fit |
| `VGB_PRESET_WIDTH_CAP_LAYERS` | number: `8` | For `preset`: widest sub-band, in layers. | `fit.vgb.preset_width_cap_layers` | fit |
| `VGB_PRESET_SUPPORT_MARGIN` | number: `1` | For `preset`: width, times that of the signal. | `fit.vgb.preset_support_margin` | fit |

## Galactic binaries: a search beside the sampler, for births

Read in `globalfit/stock/erebor/gb.py`, `globalfit/warmstart/para_search.py`.

| Variable | Value: default | What it does | In Python | For |
|---|---|---|---|---|
| `GB_PARA_SEARCH` | yes or no: no | Search the residual with many short chains, and draw births from what they find. See docs/gb-para-search.md. | `fit.gb.para_search` | fit |
| `GB_PARA_SEARCH_EVERY_PE` | whole number: `100` | Do it after so many iterations. | `fit.gb.para_search_every_pe` | fit |
| `GB_PARA_SEARCH_NTEMPS` | whole number: `8` | First part, with the F-statistic: temperatures. | `fit.gb.para_search_ntemps` | fit |
| `GB_PARA_SEARCH_NWALKERS` | whole number: `16` | First part: walkers in each sub-band. | `fit.gb.para_search_nwalkers` | fit |
| `GB_PARA_SEARCH_MIN_STEPS` | whole number: `100` | First part: at least so many steps. | `fit.gb.para_search_min_steps` | fit |
| `GB_PARA_SEARCH_MAX_STEPS` | whole number: `600` | First part: at most so many. | `fit.gb.para_search_max_steps` | fit |
| `GB_PARA_SEARCH_CONVERGE_TOL` | number: `0.5` | First part: it ends when the log-likelihood rose by less than this. | `fit.gb.para_search_converge_tol` | fit |
| `GB_PARA_SEARCH_CONVERGE_WINDOW` | whole number: `50` | First part: in so many steps. | `fit.gb.para_search_converge_window` | fit |
| `GB_PARA_SEARCH_INIT` | text: `comb` | First part: start from a coarse map (`comb`) or from the `prior`. | `fit.gb.para_search_init` | fit |
| `GB_PARA_SEARCH_INIT_NSKY_MIN` | whole number: `8` | For `comb`: at least so many sky positions. | `fit.gb.para_search_init_nsky_min` | fit |
| `GB_PARA_SEARCH_INIT_NSKY_MAX` | whole number: `64` | For `comb`: at most so many. | `fit.gb.para_search_init_nsky_max` | fit |
| `GB_PARA_SEARCH_SCORER` | text: `auto` | First part: F-statistic with the signal heterodyne (`auto`) or `chunked`. | `fit.gb.para_search_scorer` | fit |
| `GB_PARA_SEARCH_GROUP_BANDS` | whole number: `0` | First part: sub-bands together. 0: as many as the memory allows. | `fit.gb.para_search_group_bands` | cluster |
| `GB_PARA_SEARCH_CLUSTER_RUNGS` | whole number: `2` | Look for groups of samples in so many of the coldest temperatures. | `fit.gb.para_search_cluster_rungs` | fit |
| `GB_PARA_SEARCH_SPLIT_BINS` | number: `4` | Two groups are two binaries when they are further apart than so many 1/Tobs. | `fit.gb.para_search_split_bins` | fit |
| `GB_PARA_SEARCH_SNR_MIN` | number: `5` | Smallest SNR of a find. | `fit.gb.para_search_snr_min` | fit |
| `GB_PARA_SEARCH_DET_FRAC` | number: `0.7` | Smallest SNR measured in the data, over the optimal one. | `fit.gb.para_search_det_frac` | fit |
| `GB_PARA_SEARCH_MAX_FINDS` | whole number: `512` | Keep at most so many finds of a walker. | `fit.gb.para_search_max_finds` | fit |
| `GB_PARA_SEARCH_STAGE2_NTEMPS` | whole number: `4` | Second part, with the likelihood: temperatures. | `fit.gb.para_search_stage2_ntemps` | fit |
| `GB_PARA_SEARCH_STAGE2_STEPS` | whole number: `100` | Second part: steps. | `fit.gb.para_search_stage2_steps` | fit |

## Galactic binaries: memory and speed on a GPU

Read in `globalfit/moves/gb/bands.py`, `globalfit/moves/gb/in_model.py`, `globalfit/moves/gb/passes.py`, `globalfit/moves/gb/propose.py`, `globalfit/moves/gb/ranks.py`, `globalfit/moves/gb/steps.py`, `globalfit/moves/gb/workspace.py`, `globalfit/stock/erebor/gb.py`.

| Variable | Value: default | What it does | In Python | For |
|---|---|---|---|---|
| `GB_INMODEL_SETUP_BATCH` | whole number: `0` | References of the signal heterodyne in memory at once. 0: all. |  | cluster |
| `GB_RJ_INMODEL_CHUNK` | whole number: `4096` | Binaries that take steps together, after births and deaths. |  | cluster |
| `GB_BAND_LL_CHUNK` | whole number: `1024` | Sub-bands in one batch of their log-likelihoods. |  | cluster |
| `GB_FILL_CHUNK` | whole number: `2048` | Sub-bands in one batch when their data are loaded. |  | cluster |
| `GB_MEMPOOL_FREE_EACH_ROUND` | 1 or 0: `0` | Give memory back after each round of births and deaths. |  | cluster |
| `GB_INFOMAT_MEMPOOL_FREE` | 1 or 0: `0` | Give memory back before each information matrix. |  | cluster |
| `GB_INMODEL_BATCH_MEMPOOL_FREE` | 1 or 0: `1` | Give memory back between the batches of `GB_INMODEL_SETUP_BATCH`. |  | cluster |
| `GB_BUFFER_PERSIST` | 1 or 0: `1` | Keep the memory of the sub-bands from one call to the next. 0: give it to the other sources. |  | cluster |
| `GB_BUFFER_FIXED_CAPACITY` | 1 or 0: `1` | One size of it for all batches. |  | cluster |
| `GB_BUFFER_FIXED_CAPACITY_TWIN` | 1 or 0: `1` | The same for the exchange between temperatures. |  | cluster |
| `GB_BUFFER_CACHE_PER_SIZE` | 1 or 0: `0` | Without a fixed size: keep one for each size. |  | cluster |
| `GB_BUFFER_CACHE_MAX` | whole number: `8` | With it: at most so many. |  | cluster |
| `GB_PSD_SHARED_MIRROR` | yes or no: not set | Keep the noise once for each walker and not for every sub-band. Not set: yes, where the kernels can do it. | `fit.gb.psd_shared_mirror` | cluster |
| `GB_PSD_MIRROR_PARITY_PROPOSES` | whole number: `0` | With it: compare with the other way in the first so many batches. | `fit.gb.psd_mirror_parity_proposes` | debugging |
| `GB_PSD_MIRROR_PARITY_ROWS` | whole number: `64` | For this comparison: so many sub-bands. | `fit.gb.psd_mirror_parity_rows` | debugging |
| `GB_ROUTER_THREADED` | 1 or 0: `1` | Several GPUs in one rank work at the same time. |  | cluster |
| `GB_ROUTER_DEVICE_RESIDENT` | 1 or 0: `1` | Copy between them directly and not through the memory of the computer. |  | cluster |
| `GB_CELL_LABEL_DEFERRED` | 1 or 0: `1` | Write exchanged temperatures into the table of the binaries once for each batch. |  | debugging |

## Galactic binaries: checks and debugging

Read in `chunked_het.py`, `globalfit/moves/addremovemove.py`, `globalfit/moves/emridirectmove.py`, `globalfit/moves/gb/bands.py`, `globalfit/moves/gb/births.py`, `globalfit/moves/gb/diagnostics.py`, `globalfit/moves/gb/optional/caps.py`, `globalfit/moves/gb/passes.py`, `globalfit/moves/gb/search_control.py`, `globalfit/moves/gb/tempering.py`, `globalfit/moves/globalfitmove.py`, `globalfit/moves/mbhbatchedmove.py`, `globalfit/moves/psdmove.py`, `globalfit/moves/sobbhspecialmove.py`, `globalfit/recipe.py`, `globalfit/run.py`, `globalfit/stock/erebor/variants/gb_no_fg.py`.

| Variable | Value: default | What it does | In Python | For |
|---|---|---|---|---|
| `GB_DEBUG`<br>`MBH_DEBUG`<br>`EMRI_DEBUG`<br>`SOBBH_DEBUG`<br>`PSD_DEBUG`<br>`GALFOR_DEBUG`<br>`SGWB_DEBUG`<br>`FG_DEBUG` | 1 or 0: `0`; GB with `gb_no_fg(debug=True)` `1` | Checks and plots for this branch. For `erebor.gb_no_fg` also a small, short fit. |  | debugging |
| `GB_DEBUG_DIR`<br>`MBH_DEBUG_DIR`<br>`EMRI_DEBUG_DIR`<br>`SOBBH_DEBUG_DIR`<br>`PSD_DEBUG_DIR`<br>`GALFOR_DEBUG_DIR`<br>`FG_DEBUG_DIR`<br>`SGWB_DEBUG_DIR` | text: GB `./gf_output/gb_debug/`, MBH `./gf_output/mbh_debug/`, EMRI `./gf_output/emri_debug/`, SOBBH `./gf_output/sobbh_debug/`, PSD `./gf_output/psd_debug/`, GALFOR `./gf_output/galfor_debug/`, FG `./gf_output/galfor_debug/`, SGWB `./gf_output/sgwb_debug/` | Folder for these plots. |  | debugging |
| `GB_DEBUG_PLOT_WALKER`<br>`MBH_DEBUG_PLOT_WALKER`<br>`EMRI_DEBUG_PLOT_WALKER`<br>`SOBBH_DEBUG_PLOT_WALKER`<br>`PSD_DEBUG_PLOT_WALKER`<br>`GALFOR_DEBUG_PLOT_WALKER`<br>`SGWB_DEBUG_PLOT_WALKER`<br>`FG_DEBUG_PLOT_WALKER` | whole number: `0` | The walker that is plotted. |  | debugging |
| `MBH_DEBUG_EVERY`<br>`EMRI_DEBUG_EVERY`<br>`SOBBH_DEBUG_EVERY`<br>`PSD_DEBUG_EVERY`<br>`GALFOR_DEBUG_EVERY`<br>`SGWB_DEBUG_EVERY`<br>`FG_DEBUG_EVERY` | whole number: `1` | Plot at every so many-th call. |  | debugging |
| `MBH_DEBUG_PLOT_LEAF`<br>`EMRI_DEBUG_PLOT_LEAF`<br>`SOBBH_DEBUG_PLOT_LEAF` | whole number: not set | The source that is plotted. Not set: the first. |  | debugging |
| `MBH_DEBUG_LOG`<br>`EMRI_DEBUG_LOG`<br>`SOBBH_DEBUG_LOG` | 1 or 0: `1` | Logarithmic colours. |  | debugging |
| `GB_DEBUG_PLOT_BAND` | whole number: not set | The sub-band that is plotted. Not set: all in the staged run, which makes thousands of plots, and the middle one in `gb_no_fg`. |  | debugging |
| `GB_DEBUG_SEQ_PICK` | first, loudest or a number in mHz: `first` | The binary in it whose steps are plotted. |  | debugging |
| `MBH_SWAP_DEBUG`<br>`EMRI_SWAP_DEBUG`<br>`SOBBH_SWAP_DEBUG` | 1 or 0: `0` | Log every exchange between temperatures. |  | debugging |
| `MBH_RECORD_DH`<br>`EMRI_RECORD_DH`<br>`SOBBH_RECORD_DH` | 1 or 0: `1`; in a move that you make yourself `0` | Store the SNR of each source with every row. |  | debugging |
| `MBH_CHECK_LL`<br>`EMRI_CHECK_LL`<br>`SOBBH_CHECK_LL` | 1, 0 or strict: not set | Compare the fast log-likelihood with the full one at every source, and warn. `strict`: stop. Not set: as `ADDREMOVE_CHECK_LL`. |  | debugging |
| `ADDREMOVE_CHECK_LL` | 1, 0 or strict: `1` | The same for black holes, EMRIs and stellar-mass binaries together. |  | debugging |
| `MBH_CHECK_LL_EVERY`<br>`EMRI_CHECK_LL_EVERY`<br>`SOBBH_CHECK_LL_EVERY` | whole number: not set | With it: only at every so many-th time. Not set: as the move says. |  | debugging |
| `MBH_CHECK_LL_TOL`<br>`EMRI_CHECK_LL_TOL`<br>`SOBBH_CHECK_LL_TOL` | number: MBH `0.5`, EMRI `1`, SOBBH `0.5` | With it: the largest difference. |  | debugging |
| `EMRI_CHECK_LL_MM` | number: `0.0003` | With it: also allow this share of the SNR squared. |  | debugging |
| `ADDREMOVE_ROUNDTRIP` | 1 or 0: not set | Check that subtracting a source and adding it again changes nothing. |  | debugging |
| `GF_SUBSTATE_CHECK` | 1 or 0: `1` | Check after each move that the two copies of the cold chain are the same. |  | debugging |
| `GB_CELL_LL_CREDIT` | 1 or 0: `1` | Take the change of a sub-band's log-likelihood from the data before and after, and not from the sum of the steps. |  | debugging |
| `GB_CELL_LL_REP_TOL` | number: `0.05` | With it: warn when the two differ by more than this. |  | debugging |
| `GB_CELL_LL_TEMP_SCALED` | 1 or 0: `1` | With it: allow more at higher temperatures. |  | debugging |
| `GB_ORTHO_LL_CHECK` | 1 or 0: `1` | Check that sub-bands that are worked on together do not disturb each other. |  | debugging |
| `GB_ORTHO_LL_TOL` | number: `0.05` | With it: the largest difference of the log-likelihood. |  | debugging |
| `GB_ORTHO_CHECK` | 1 or 0: `0` | Compute the overlap of the closest binaries of such sub-bands. |  | debugging |
| `GB_ORTHO_MAX_PAIRS` | whole number: `8` | With it: so many pairs. |  | debugging |
| `GB_ORTHO_TOL` | number: `0.001` | With it: the largest overlap. |  | debugging |
| `GB_INFO_VALIDATE` | 1 or 0: `0` | At the start, compare the information matrix of one binary with its SNR. |  | debugging |
| `GB_INDEX_ASSERTS` | 1 or 0: `0` | Check every index before it goes to a kernel. Slow. |  | debugging |
| `GB_MULTIGPU_SYNC_DEBUG` | 1 or 0: `0` | Wait for all GPUs after each step. |  | debugging |
| `GB_INMODEL_TRACE` | whole number: `0` | Log every step of one binary. |  | debugging |
| `GB_JUMP_TRACE` | 1 or 0: `0` | Log the lengths of the steps in frequency. |  | debugging |
| `GB_RJ_TRACE` | 1 or 0: not set | Log every death that is tried in the cold chain. |  | debugging |
| `GB_RJ_BIRTH_DEBUG` | 1 or 0: not set | Log why births were refused before their likelihood was computed. |  | debugging |
| `GB_LADDER_DEBUG_BAND` | whole number: not set | Log every exchange between temperatures in this sub-band. |  | debugging |
| `GB_LADDER_DEBUG_WALKER` | whole number: `0` | With it: of this walker. |  | debugging |
| `GB_TEMPER_AUDIT` | 1 or 0: `0` | Compare the log-likelihood after the exchange with a new computation. |  | debugging |
| `GB_CAP_DIAG` | 1 or 0: `0` | Count pairs of binaries at the edges of the sub-bands. |  | debugging |
| `GB_CAP_PW_DIAG` | 1 or 0: `0` | Log the limits on the number of binaries for each walker. |  | debugging |
| `GB_CAP_PW_DIAG_MAX` | whole number: `20` | With it: at most so many lines. |  | debugging |
| `GB_CAP_INC_DIAG` | 1 or 0: `1` | Log every limit that rises. |  | debugging |
| `GB_CAP_LL_CHECK` | 1 or 0: `0` | Check that the parts of a sub-band add up to its log-likelihood. |  | debugging |
| `GB_CAP_LL_CHECK_TOL` | number: `1e-06` | With it: the largest difference, as a share. |  | debugging |
| `GB_SEARCH_STAGE_DIAG` | 1 or 0: `0` | Log each walker and sub-band that goes to the second part of the search. |  | debugging |
| `GB_SEARCH_STAGE_DIAG_MAX` | whole number: `20` | With it: at most so many lines. |  | debugging |
| `GB_UNIT_POOL_LOG_EVERY` | whole number: `25` | Log the memory of the GPU after so many batches. 0: never. |  | debugging |
| `GB_LAYER_CHI2` | 1 or 0: not set | Log the power of the residual in each layer at the start. |  | debugging |

## Timing and memory of a run

Read in `globalfit/memwatch.py`, `utils/stagetimer.py`.

| Variable | Value: default | What it does | In Python | For |
|---|---|---|---|---|
| `GF_STAGE_TIMING` | text: `off` | Log the time of the parts of a run: `off`, `on`, or `exact`, which waits for the GPU and is slower. | `fit.general.stage_timing` | cluster |
| `GF_MOVE_TIMING` | 1 or 0: `0` | Older: as `GF_STAGE_TIMING=on`. |  | cluster |
| `GF_MOVE_TIMING_SYNC` | 1 or 0: `0` | Older: with `GF_MOVE_TIMING`, as `GF_STAGE_TIMING=exact`. |  | cluster |
| `GB_PROP_TIMING_SYNC` | 1 or 0: `0` | Older: as `GF_STAGE_TIMING=exact`. |  | cluster |
| `MBHTDIONFLY_TIMING` | 1 or 0: `0` | Older: as `GF_STAGE_TIMING=exact`. |  | cluster |
| `GF_MEMWATCH` | yes or no: yes | Log the memory of the computer during the run. |  | cluster |
| `GF_MEMWATCH_PERIOD` | number: `30` | With it: look after so many seconds. |  | cluster |
| `GF_MEMWATCH_FAST_PERIOD` | number: `5` | With it: seconds when memory is short. |  | cluster |
| `GF_MEMWATCH_PRESS_FRAC` | number: `0.3` | With it: short means less free than this share. |  | cluster |
| `GF_MEMWATCH_DELTA_GB` | number: `2` | With it: log a change of this many GB. |  | cluster |
| `GF_MEMWATCH_HEARTBEAT_S` | number: `600` | With it: log a line at least after so many seconds. |  | cluster |
| `GF_MEMWATCH_TOP_S` | number: `600` | With it: log the largest processes after so many seconds. |  | cluster |
| `GF_MEMWATCH_LOW_FRAC` | number: `0.15` | With it: below this free share, log them more often. |  | cluster |
| `GF_MEMWATCH_LOW_S` | number: `15` | With it: then after so many seconds. |  | cluster |
| `GF_MEMWATCH_DUMP` | yes or no: yes | With it: then also log what the largest process is doing. |  | cluster |
| `GF_MEMWATCH_DUMP_GAP_S` | number: `120` | With it: at most once in so many seconds. |  | cluster |

## The page that shows a run

Read in `globalfit/monitor/__init__.py`, `globalfit/monitor/_add_info.py`, `globalfit/monitor/_generator.py`, `globalfit/monitor/_png.py`, `globalfit/monitor/_short.py`, `globalfit/monitor/build_truth.py`, `globalfit/monitor/hooks.py`, `globalfit/monitor/rank.py`, `globalfit/residual_snapshot.py`, `globalfit/warmstart/self_refit.py`.

| Variable | Value: default | What it does | In Python | For |
|---|---|---|---|---|
| `GF_MONITOR_AFTER_SAVE` | 1 or 0: `0` | Make the page during the run, after a save. |  | cluster |
| `GF_MONITOR_RANK` | yes or no: no | A rank of its own makes it, so that no save has to wait. |  | cluster |
| `GF_MONITOR_ITER` | whole number: `1` | After every so many-th save. |  | cluster |
| `GF_MONITOR_PAGE` | 1 or 0: `1` | Make the page. |  | cluster |
| `GF_MONITOR_PAGE_SHORT` | 1 or 0: `0` | Make a short one in its place, in less than a minute. |  | cluster |
| `GF_MONITOR_SNAPSHOT` | 1 or 0: `1` | Also make a small archive of the run. |  | cluster |
| `GF_MONITOR_SNAPSHOT_SHORT` | 1 or 0: `0` | With only what the short page needs. |  | cluster |
| `GF_MONITOR_SNAPSHOT_FSTAT` | 1 or 0: `0` | Also with the maps of the F-statistic. |  | cluster |
| `GF_MONITOR_OUT` | text: not set | File of the page. Not set: beside the folder of the run. |  | cluster |
| `GF_MONITOR_TIMEOUT` | number: `1800` | Give up after so many seconds. |  | cluster |
| `GF_MONITOR_WARN_FRAC` | number: `0.25` | Warn when it takes more than this share of the time between two saves. |  | cluster |
| `GF_MONITOR_SUBPROCESS` | yes or no: no | Make it in a process of its own. |  | cluster |
| `GF_MONITOR_ADD_INFO` | folders, with colons: not set | Folders of other runs that are drawn in the same plots. `none`: no others. |  | cluster |
| `GF_MONITOR_MATCH_STATS` | 1 or 0: `1` | Show which binaries of the catalogue were found. |  | cluster |
| `GF_MONITOR_MATCH_MM` | number: `0.8` | Found: an overlap above this. |  | cluster |
| `GF_MONITOR_USETEX` | yes or no: no | Write the text in the plots with LaTeX. |  | cluster |
| `GF_MONITOR_PNG_QUANTIZE` | yes or no: yes | Make the plots smaller by using fewer colours. |  | cluster |
| `GF_RESIDUAL_SNAPSHOT_EVERY` | whole number: `3` | Write the residual for the page after so many iterations. 0: never. |  | cluster |
| `MOJITO_INFO_PATH` | text: not set | Folder with the catalogues and the data of mojito, for the page. Not set: it is looked for where the run had its data. |  | cluster |
| `MOJITO_CAT` | text: not set | Catalogue of the galactic binaries, or its folder, for the page. |  | cluster |
| `ITERATION` | whole number: not set | For `python -m lisatools.globalfit.monitor.build_truth`: the row of the store whose noise is used for the SNR. |  | cluster |

## The library

Read in `analysiscontainer.py`, `detector.py`, `domains.py`, `globalfit/diagnosticplot.py`, `response/tdionfly.py`.

| Variable | Value: default | What it does | In Python | For |
|---|---|---|---|---|
| `LISATOOLS_ORBITS_CACHE` | 1 or 0: `1` | Orbits from the same file share their tables. 0: each has its own. |  | debugging |
| `LISATOOLS_USETEX` | 1 or 0: `0` | Write the text in the plots with LaTeX. Slow. |  | fit |
| `LISATOOLS_WDM_CLEAR_FFT_CACHE` | yes or no: no | Forget the plans of the FFT on a GPU after each transform, to save memory. Read when lisatools is imported. |  | cluster |
| `LISATOOLS_VERBOSE` | 1 or 0: not set | Messages of the compiled code for the response. |  | debugging |
| `WDM_BUILD_KIND` | text: `n_ref_only` | How a table of wavelets is made: `n_ref_only`, or the older `per_n`. Read when lisatools is imported. |  | debugging |
| `WDM_LOOKUP_INTERP` | text: `linear` | Interpolation in such a table: `linear`, `cubic` or `spline`. Read when lisatools is imported. |  | fit |
| `ACA_REPACK_FREE_BLOCKS` | 1 or 0: `1` | Give memory of the GPU back when the data of the walkers are put together. |  | cluster |

## Other programs

Read in `globalfit/communication/ranks.py`, `globalfit/memwatch.py`, `globalfit/monitor/_generator.py`, `globalfit/monitor/build_truth.py`, `globalfit/monitor/from_tar.py`, `globalfit/monitor/rank.py`, `globalfit/warmstart/match_referee.py`, `globalfit/warmstart/opt_snr.py`, `jax/configure.py`.

| Variable | Value: default | What it does | In Python | For |
|---|---|---|---|---|
| `MOJITO_CACHE_DIR` | text: not set | Folder in which the package mojito keeps its files. |  | cluster |
| `CUDA_VISIBLE_DEVICES` | numbers, as 0,1: not set | The GPUs that a process can see. Each rank sets it for itself. |  | cluster |
| `XLA_PYTHON_CLIENT_PREALLOCATE` | true or false: `false`; JAX alone `true` | Whether JAX takes most of the memory of the GPU at once. lisatools sets `false`, unless you set it. |  | cluster |
| `XLA_PYTHON_CLIENT_MEM_FRACTION` | number: not set | The share that JAX takes. |  | cluster |
| `OMP_NUM_THREADS`<br>`OPENBLAS_NUM_THREADS` | whole number: `1` | Threads for linear algebra. The programs that make a warm start set 1, unless you set it. |  | cluster |
| `VECLIB_MAXIMUM_THREADS` | whole number: `1` | The same on a Mac. |  | cluster |
| `TMPDIR` | text: `/tmp` | Folder for temporary files. |  | cluster |
| `SLURM_JOB_ID` | whole number: not set | Number of the job. Only read, for names of files. |  | cluster |
| `PMI_RANK`<br>`PMIX_RANK`<br>`OMPI_COMM_WORLD_RANK`<br>`SLURM_PROCID` | whole number: not set | Number of a rank, among all of them. Only read. |  | cluster |
| `MPI_LOCALRANKID`<br>`PMI_LOCAL_RANK`<br>`OMPI_COMM_WORLD_LOCAL_RANK`<br>`MV2_COMM_WORLD_LOCAL_RANK`<br>`SLURM_LOCALID` | whole number: not set | Number of a rank on its computer. Only read. |  | cluster |
| `HDF5_USE_FILE_LOCKING` | TRUE or FALSE: not set | Whether HDF5 locks its files. The launchers set `FALSE`. Read by HDF5. |  | cluster |

## Job scripts in scripts/flagship

Read in `cmd/globalfit.py`.

| Variable | Value: default | What it does | In Python | For |
|---|---|---|---|---|
| `NGPUS` | whole number: `4` | Number of GPUs of the job: 2, 4 or 8. |  | job script |
| `NODES` | whole number: not set | Number of computers. Not set: from `NGPUS`. |  | job script |
| `PARTITION` | text: not set | Partition of the cluster. Not set: from `NGPUS`. |  | job script |
| `STORE_DIR` | text: not set | Folder of the run. It becomes `FILE_STORE_DIR`. Not set: that of the script. |  | job script |
| `GF_SEED_STORE` | text: not set | Store of the earlier run. The warm start and the first noise come from it. |  | job script |
| `V9_PIN_REQUIRED` | 1 or 0: `0` | Stop when the noise cannot be taken from it. |  | job script |
| `GPU_SAMPLE_SEC` | whole number: `5` | The use of the GPUs is written to a file after so many seconds. |  | job script |
| `I_MPI_FABRICS` | text: not set | How the ranks talk to each other. Set by the script. Read by Intel MPI. |  | job script |
| `FI_PROVIDER` | text: not set | The same. Read by libfabric. |  | job script |
| `I_MPI_HYDRA_BOOTSTRAP` | text: not set | How the ranks are started. Set by the script. Read by Intel MPI. |  | job script |
| `I_MPI_JOB_RESPECT_PROCESS_PLACEMENT` | 1 or 0: not set | Set to 0 by the script, which places the ranks itself. Read by Intel MPI. |  | job script |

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

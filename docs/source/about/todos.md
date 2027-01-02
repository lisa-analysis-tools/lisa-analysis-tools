# Open TODOs

Things in lisatools that are known, not finished, and worth someone's time. This is a list
for developers. What is wrong or limited for users today is on the [Known issues](known_issues.md) page.

Each entry says where it is, what is open, and what would settle it. When you add a TODO to
the code, add it here too, and name this page in the comment. When one is settled, remove
both. Last reviewed: 31 December 2026.

## Physics and accuracy

**What does the amplitude of the Galactic foreground mean?**
The response of the noise model to a stochastic signal is 4x²sin²x in TDI 1.5 and 4x²sin²x sin²2x
in TDI 2, but the step from one to the other is a factor of 4 sin²2x. For a background given as an
energy density the exact response is 4.8x²sin²x and 19.2x²sin²x sin²2x, so an Omega_gw fitted in
TDI 2 is 4.8 times too large today (pull request #147 repairs it). The foreground keeps the response
of today, because stored fits have been made with it and its amplitude is a free number. So the same amplitude stands for a foreground
that is four times stronger in TDI 1.5 than in TDI 2, and the stock curve
`FittedHyperbolicTangentGalacticForeground` is probably four times too weak in TDI 2.
In the channels A and E of TDI 2 the foreground also lacks the factor 3/2 against X, and in T it is
as strong as in X, where it should nearly vanish. The global fit uses X, Y and Z.
*To settle it:* find the source of the amplitude of that curve, choose one meaning, and convert
stored amplitudes.

**Five parameters for a foreground that shows fewer.**
In small synthetic noise fits the knee `fk` gathers near its lower limit of 0.8 mHz when the slope `alpha` may be steeper
than 5. Probably a steep `alpha` already cuts the spectrum off, and the knee has nothing left to do. The
spectrum is found all the same; single parameters should not be quoted (`GALFOR_PRIOR_RANGE` in
`globalfit/stock/erebor/noise.py`).
*To settle it:* a form with fewer parameters, or a prior that links `alpha`, `f_1` and `fk`.

**Is the zero-crossing test right?**
`new_extract_amplitude_and_phase` in `cutils/lat_tdi_on_the_fly.cu` finds the samples where an
amplitude has passed through zero. One case is left: on a curved envelope, two zeros less than 10 to
20 samples apart are not noticed. On templates of stellar-mass binaries this costs nothing (mismatch
below 1e-7, `tests/test_zero_crossing.py`).
*To settle it:* spline the real and imaginary part instead, if a coarser grid ever needs it.

## Global fit

**The same `general.random_seed` does not repeat a run.**
The seed goes to the priors and proposals of the galactic binaries and, with several ranks, to the random
numbers of each rank, but only after the starting points have been drawn (`GlobalFit.prepare_main` in
`globalfit/run.py`). The priors of the noise and the scatter of the starting points use NumPy's global random
numbers, and on one process so do most operators. Nothing seeds these. So two noise fits with the same seed
differ from the start (`tests/test_random_seed.py`, an expected failure).
*To decide:* to seed the global numbers of NumPy at every start would repeat a run, but it also overrules a
`np.random.seed` of the user, and two runs with the default settings would be the same run without a word.
The other way is a generator of its own, handed to the priors and all operators.

**Which F-statistic grid should parameter estimation use?**
It keeps the grid fitted to data with no galactic binaries subtracted, so that births can
still reach a source that one walker has already found (`globalfit/recipe.py`). This was left
undecided in September 2026.
*To settle it:* compare birth rates on both grids in one run.

**How much does skipping tempering in closed bands save?**
`GB_TEMPER_SKIP_SHUTOFF_BANDS` has been on in the long runs since September 2026, and the saving
was never measured.
*To settle it:* compare the tempering time of two short runs.

**Should the other sources take part in the galactic-binary seed stage?**
They are left out to save time, on the assumption that an unconverged model of them does not
bias the start. That was judged at six months of data and not at longer spans
(`scripts/fstat_proposal/run_combined_staged.py`).
*To settle it:* run the stage both ways from one start.

**Should a weighted stage draw its operators without replacement?**
With `weighted_cycle` (`globalfit/moves/globalfitmove.py`), one iteration of a stage with n
operators makes n draws with replacement. Each is then missed in a third of the iterations (0.30 for 3
operators, 0.35 for 12) and runs twice or more in a quarter of them. The samples are right either way.
The long runs with galactic binaries do not use it: with `GB_PE_RJ_DRAW_ONE=1` every operator runs
once in a fixed order, and one of those with births and deaths. A fit without galactic binaries does use it.
*To decide:* a random order of all operators (none is missed, and `move_weights` then changes only the
order), or the fixed order for every fit.

**Is swap scoring safe if a source likelihood is heterodyned about one walker's reference?**
Temperature swaps can score a state against another walker (`globalfit/moves/addremovemove.py`).
Today's default likelihoods do not use such a reference, so this matters only if one is added.
*To settle it:* write the test together with such a likelihood.

**The shared table of galactic-binary proposal shapes.**
A source can borrow a proposal shape computed for a neighbour, at another walker's noise
(`_refresh_infomat_table`, `globalfit/moves/gbspecialstretch.py`). The long runs compute the shape
per source (`GB_INFOMAT_PER_BLOCK=1`). *Decided:* that becomes the default, and the table will
be deprecated and then removed.

## Needs a GPU

- The lookup Gram matrix has no GPU unit test.
- Tracking galactic binaries by ID through a run has been tested on the CPU only
  (`docs/eigen-info-routes.md`).

## Tidying

- `Orbits` takes the arm length as an argument. It could be computed from the file.
- The time-domain settings have no active sub-range, unlike the other domains.
- The older `per_n` way of building the WDM lookup table: keep it or remove it?
- The frequency spline in `FDSplineTDIWaveform` and `FDTDIOutput` may not be needed.
- `cutils/CMakeLists.txt` has a special case for editable installs. Is it still needed?

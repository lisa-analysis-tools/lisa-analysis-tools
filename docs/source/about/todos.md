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
energy density this is repaired: it gets the exact response, 4.8x²sin²x and 19.2x²sin²x sin²2x
(`tests/test_background_response.py`). The foreground keeps the old one, because stored fits have
been made with it and its amplitude is a free number. So the same amplitude stands for a foreground
that is four times stronger in TDI 1.5 than in TDI 2, and the stock curve
`FittedHyperbolicTangentGalacticForeground` is probably four times too weak in TDI 2.
In the channels A and E of TDI 2 the foreground also lacks the factor 3/2 against X, and in T it is
as strong as in X, where it should nearly vanish. The global fit uses X, Y and Z.
*To settle it:* find the source of the amplitude of that curve, choose one meaning, and convert
stored amplitudes.

**Is the zero-crossing test right?**
`new_extract_amplitude_and_phase` in `cutils/lat_tdi_on_the_fly.cu` decides whether an
amplitude passed through zero by comparing two ratios with 0.1. The chunked-heterodyne
kernels here, in GBGPU and in BBHx all depend on it, and no test names it.
*To settle it:* test made-up envelopes with a zero at many positions between two samples, a
shallow minimum that never reaches zero, and zeros near the ends. *Planned with the
reference tests.*

**Should the noise determinant warn when it drops bins?**
In `diagnostic.py`, bins whose determinant is zero, infinite or not a number are left out of
the noise term silently.
*To settle it:* decide whether that is intended, then log a count.

**Do the first and last time layers of the WDM lookup table need special care?**
The window that tapers the data in time also touches those layers (`WDMLookupTable`,
`domains.py`).
*To settle it:* compare them with the dense transform.

**Is the synthetic data now consistent with the analysis templates?**
Synthetic galactic binaries used to differ from the analysis template by about 0.7 %. Both
now come from the same family of kernels, which should have removed the difference
(`globalfit/stock/erebor/injections.py`).
*To settle it:* measure the starting log-likelihood of a synthetic fit at the injected values.

## Global fit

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

**Should a weighted stage draw its moves without replacement?**
With replacement, a move can be missed in an iteration (`globalfit/moves/globalfitmove.py`).
*To settle it:* decide whether every move must run each time.

**Is swap scoring safe if a source likelihood is heterodyned about one walker's reference?**
Temperature swaps can score a state against another walker (`globalfit/moves/addremovemove.py`).
Today's default likelihoods do not use such a reference, so this matters only if one is added.
*To settle it:* write the test together with such a likelihood.

**The shared table of galactic-binary proposal shapes.**
A source can borrow a proposal shape computed for a neighbour, at another walker's noise
(`_refresh_infomat_table`, `globalfit/moves/gbspecialstretch.py`). The long runs compute the shape
per source (`GB_INFOMAT_PER_BLOCK=1`). *Decided:* that becomes the default, and the table will
be deprecated and then removed.

**The `state.py` constructor marked "bandaid".**
Nobody has written down what it works around.
*To settle it:* find out, and either explain it or remove it.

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

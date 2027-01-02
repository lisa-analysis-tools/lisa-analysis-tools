# Glossary

Words that these pages use, and that mean something special here. [How the global fit
works](how_the_global_fit_works.md) explains most of them in one story.

| Word | Meaning |
|---|---|
| backend | the compiled code that does the computation: `cpu`, or `cuda12x` and `cuda13x` for an NVIDIA GPU |
| band | a narrow piece of the frequency axis. Galactic binaries in bands that are far apart are updated at the same time |
| birth, death | a step that adds a source to the fit, or removes one |
| branch | one kind of source in a global fit, with its parameters, priors and templates. The noise is a branch too |
| container | an `AnalysisContainer`: data, or a residual, together with its noise. It gives SNRs and likelihoods |
| erebor | the name of the ready-made global fits that come with lisatools: `lisatools.globalfit.stock.erebor` |
| extra | an optional part of a Python package, written in square brackets: `lisaanalysistools[gb]` |
| F-statistic | a detection statistic for galactic binaries. lisatools uses it to propose new ones |
| global fit | one fit of all signals and the noise together. LISA needs it because its signals overlap |
| heterodyne | a fast way to compute a likelihood: compare with a reference template that is close, so that only slow differences remain |
| information matrix | how sharply the likelihood falls off around a point. It gives good step sizes |
| iteration | one round of all operators. After it, one row is written to the store |
| ladder | the set of temperatures of one kind of source |
| `lite` | at the end of a name: a stock fit made small enough for a laptop, to try things out |
| LATW | the LISA Analysis Tools Workshop: the tutorials |
| leaf | a place for one source of a branch. It can be empty: a walker has more places for galactic binaries than binaries |
| mojito | a set of simulated LISA data. lisatools reads its files with the extra `mojito` |
| move | one proposal of a sampler inside an operator: new values, then accepted or rejected |
| operator | the part of a fit that updates one kind of source, or the noise. It receives the state and the residuals, and generates the next state. Called a move before 2.0.0b1; the old names still work |
| rank | one of the processes of a job. The word comes from MPI, with which they talk |
| R-hat | a number that says how far the walkers are from each other, compared with how much each one moves. 1 is good, but it is no proof: see [Do the walkers agree?](../howto/read_a_store.md#8-do-the-walkers-agree) |
| residual | the data minus the templates of all sources |
| reversible jump (RJ) | steps that add or remove a source, so that the number of sources is measured too |
| stage | a part of a run with its own list of operators, for example a search and then the measurement |
| state | the present parameters of all walkers, with their likelihoods |
| stock fit | a ready-made configuration. You change its settings instead of writing your own |
| store | the HDF5 file into which a run writes its samples |
| TDI | time-delay interferometry: the combination of laser signals that removes the laser noise. Its channels are X, Y, Z, or A, E, T |
| template | the signal that LISA would record from a source with given parameters |
| temperature | a copy of one source, or of one band of galactic binaries, that sees a flattened likelihood and so explores more freely. Hot copies help the cold one, temperature 0, whose samples are the real posterior |
| walker | one complete, independent state of the fit, with parameters for every source and its own residual |
| warm start | beginning a fit, or proposing births, with the help of an earlier result |
| WDM | a wavelet transform, named after Wilson, Daubechies and Meyer. It shows a signal in time and frequency at once. The global fits work in it |

The abbreviations for the sources: `gb` galactic binaries, `vgb` verification binaries (known from
telescopes), `mbh` massive black hole binaries, `sobbh` stellar-mass black hole binaries, `emri`
extreme mass-ratio inspirals, `galfor` the foreground of the unresolved galactic binaries, `psd` the
instrument noise.

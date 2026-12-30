# Eigen / information-matrix routes

Every proposal in the global fit that is shaped by a local curvature, which
information matrix feeds it, how to switch, and what is production. Status as
of **2026-10-06**.

Three proposal families need an information matrix:

- **GB in-model block proposal** (`gbspecialstretch.py`): per source, the
  Cholesky factor of the inverse information matrix (and, with
  `GB_INMODEL_OBSERVABLE_EIGEN`, the observable-basis `Gamma_z`), frozen across
  each in-model block.
- **Add/remove source branches** (SOBBH / EMRI / MBH,
  `addremovemove.py::ResidualAddOneRemoveOneMove`): one eigen table
  `(axes, sigmas)` per leaf for the eryn `EigenAxisMove` inner move, rebuilt
  every `{BRANCH}_EIGEN_REFRESH` leaf visits.
- **Noise branches** (psd / galfor / sgwb, `psdmove.py::PSDMove`): per-branch
  eigen tables for the same inner move, rebuilt every `{P}_EIGEN_REFRESH`
  proposes.

In all three the matrix only shapes a proposal that is **frozen and symmetric
between refreshes**, so every route is valid Metropolis-Hastings; the routes
differ in cost and in how well the proposal is scaled. The source / noise
opt-ins and the GB cache fall back to the older route on any error, with a
logged warning. `SIGHET_INFOMAT_ENGINE=lookup` by itself has no fallback:
without an attached lookup table GBGPU raises, so it always goes with
`SIGHET_REF_BUILD=lookup` (and, in production, the cache).

## At a glance

| Family | Default (code) | Other route | How to select | Fallback | Status 2026-10-06 |
|---|---|---|---|---|---|
| GB in-model factor | the chunked delegate's matrix; with `SIGHET_INFOMAT=1` + `GB_INFOMAT_PER_BLOCK=1` (set in the v9 launchers) sig-het second differences of lnL per block | **lookup Gram** `<dh_a\|dh_b>` (GBGPU) + **host factor cache** | `SIGHET_INFOMAT_ENGINE=lookup` (needs `SIGHET_REF_BUILD=lookup`), `GB_CHOL_CACHE=1` | cache error: cache disabled AND `SIGHET_INFOMAT_ENGINE` unset, direct per-block factors resume | **Production**: on in the 6mo / 1yr v9 launchers; healthy on the cluster since 6mo job 738 |
| SOBBH / EMRI / MBH eigen tables | `"ll"`: likelihood second differences | `"gram"`: Gram matrix of the move's own templates | `{BRANCH}_EIGEN_INFO=gram` | Gram error: the ll route | **Launcher default** (`gram`) in the 6mo / 1yr / 9mo v9 launchers since 2026-10-07 (V9-30, Mike's production line; `ll` on the line restores the second differences); CPU-validated, first GPU run = the first launch on those defaults |
| SOBBH / EMRI / MBH step SCALE (after either route above) | the information-matrix sigma | **adapted from the chain**: per-axis robust width of the leaf's rung ensemble, floor = the matrix sigma, axes kept (2026-10-14) | `{BRANCH}_EIGEN_AXIS_ADAPT=1` | adaptation error: the information-matrix table | Code default OFF; CPU-tested only, no run yet |
| SOBBH / EMRI / MBH adaptation buffer (walker-block fan-out) | the rank's own walkers | **pooled**: the union of every walker's rung ensemble, shipped by the head per propose (2026-10-15) | `{BRANCH}_EIGEN_ADAPT_POOL=1` (with `{BRANCH}_EIGEN_AXIS_ADAPT=1`) | no shipped sample yet: the own buffer | Code default OFF; CPU-tested only, no run yet |
| SOBBH / EMRI / MBH step per RUNG | the cold sigma at every rung | **tempered**: rung `k` steps `sigma / sqrt(beta_k)`, capped (2026-10-15) | `{BRANCH}_EIGEN_TEMPER_SIGMAS=1` | no ladder: the cold sigma | Code default OFF; CPU-tested only, no run yet |
| SOBBH / EMRI / MBH step per AXIS from its acceptance | the adapted (or information-matrix) sigma | **acceptance-tuned**: an axis with cold acceptance < 0.1 over a refresh window is halved (floor = the matrix sigma), > 0.5 doubled (ceiling = the adapted width) (2026-10-18) | `{BRANCH}_EIGEN_AXIS_ACC_TUNE=1` (`_ACC_LOG=1` for the per-axis log alone) | controller error: the untuned table | Code default OFF; launchers: EMRI tune + log, MBH / SOBBH log only; CPU-tested only |
| SOBBH / EMRI / MBH cross-walker jump | none (the walkers never exchange states in PE) | **difference jump** `x + gamma (x_a - x_b)`, partners = the other walker group's start-of-propose states, groups alternating by iteration (2026-10-18) | `{BRANCH}_DE_JUMP_MIX` (stack weight), `_DE_JUMP_MODE_FRAC` | no pool / no partner: the eigen move | Code default 0; launchers: EMRI 0.2; CPU-tested only |
| MBH proposal coordinates | the ICRS sampling basis | **the LISA frame**: every inner move proposes in `(lam_L, sinbeta_L, psi_L, t_L)`, mapped back with the frame Jacobian; tables, adaptation, controller and jump partners in that frame (2026-10-19) | `MBH_PROPOSAL_FRAME=lisa` | -- (a frame that cannot be served is refused at build) | Code default `sampling`; launchers `lisa`; CPU-tested only |
| PSD / galfor (/ sgwb) eigen tables | `"ll"`: likelihood second differences | `"fisher"`: expected Fisher of the noise covariance | `{PSD,GALFOR,SGWB}_EIGEN_INFO=fisher` | Fisher error: the ll route | **Launcher default** (`fisher` for PSD and GALFOR) in the 6mo / 1yr / 9mo v9 launchers since 2026-10-07 (V9-30); CPU-validated, first GPU run = the first launch on those defaults |

## GB in-model factors: the lookup Gram and `GB_CHOL_CACHE`

The factor for source `x` is `chol(Gamma_y^-1)`, with
`Gamma_y = J^T Gamma_x J` the physical information matrix mapped to the
sampling basis by the transform Jacobian
(`GBSpecialBase._compute_proposal_cholesky`). `Gamma_x` comes from the comp's
`information_matrix`, routed per shard (`gbbands._RoutedBandEngine`). The
routes, in the order GBGPU's `GBSignalHetComputations.information_matrix`
takes them:

1. **`SIGHET_INFOMAT_ENGINE=lookup`** (GBGPU f8073ce, env read on every call):
   the Gram (expected Fisher) `<dh_a|dh_b>` from 2 lookup-table fills per
   parameter and one contraction against the walker's inverse-covariance rows
   (`GBLookupComputations.information_matrix`). f0 / fdot steps are
   `1e-4/Tobs` and `1e-4/Tobs^2`: the chunked defaults move the phase by only
   ~1e-7 / 1e-8 rad, where interpolation noise dominates (fdot-fdot came out
   6x the exact-template Gram at 30 d). Needs the table attached by
   `SIGHET_REF_BUILD=lookup` (else it raises). It needs no in-model block and
   no buffer slot, which is what lets the cache below build every alive
   source in one batch. The switch is process-wide: in the v9 launchers it
   also serves the VGB per-block factors (VGB builds its sig-het engine from
   the same `SIGHET_*` knobs).
2. **`SIGHET_INFOMAT=1`** inside an in-model block with buffer slots: second
   differences of the sig-het in-model scorer (`information_matrix_from_ll`),
   ~2.4 ms/source.
3. Otherwise the **chunked delegate**'s matrix (~46 ms/source).

`GB_INFOMAT_PER_BLOCK=1` (VGB: always) computes exact factors per block for
the block's own sources; with it off, a cold-chain table built once per
proposal is borrowed nearest-in-frequency.

**`GB_CHOL_CACHE=1`** (`src/lisatools/globalfit/moves/gb_chol_cache.py`; GB
only, off by default) keeps the factors and `Gamma_z` in HOST memory, one
cache per rank and branch shared by every GB move, each entry mapped to its
living source:

- **Map: per-source IDs (2026-10-07).** Every living GB source carries a
  persistent int64 ID (`GBState.source_uid`, one per leaf slot beside
  `d_h`/`h_h`; `BandSorter.source_uid` per sorter row), and an entry is keyed
  by **(walker, ID)** -- within the source's own walker, never its rung. No
  f0 window, no tolerance, no end-of-block retrack. The ID follows its source
  through the sorter build, RJ birth (new ID) / death (retired), replace (new
  ID), in-model moves, vertical and tempering swaps (a swap relabels the row
  that carries the ID), the write-back repack, GFState copies, the
  multi-rank walker slices and block merges (`block_source_uid` in the
  `gb_finish` reply), the one-walker replica merge, and the cold->hot reseed
  (reseeded sources get new IDs). Alive leaves without an ID (the first
  propose after a load or relaunch) get one at the sorter build, once,
  before any lookup. IDs are per-process (random per-process prefix over a
  counter, unique across ranks and restarts in practice) and are NOT in the
  HDF5 store; a mid-iteration checkpoint pickle keeps them, harmlessly. A
  source moved to another walker (a tempering walker permutation) is a new
  key there, computed once.
- **Fallback: coordinate matching**, for a row without an ID (and for every
  row with the rollback switch `GB_CHOL_CACHE_UID=0`, which makes the GB moves
  build their sorters without the ID column -- bitwise the pre-ID cache). A
  source matches within its own walker against the best of the
  `GB_CHOL_CACHE_WINDOW` (32) f0-neighbours on each side, accepted when
  sampling columns 0-2 (amplitude, f0, Mc in the production basis) are all
  within `GB_CHOL_CACHE_TOL` (5) of the entry's own marginal widths; a hit
  moves the entry's key with the source, and coordinate-keyed entries are
  re-keyed to their source's final coordinates at the end of each block. Its
  two failure modes (two sources of one walker within 5 sigma trading
  factors; a source moved between blocks by another move missing) cannot
  happen to a row with an ID.
- **Refresh.** Every `GB_CHOL_CACHE_EVERY` (40) proposes on a global ticker
  (the largest `move.time`), ALL alive sources are rebuilt together, in
  `GB_CHOL_CACHE_BATCH` (4096) chunks, at the first in-model block. Births and
  unmatched sources are computed per block in one batch before the repeats.
- **Fallback.** Any exception disables the cache for the rest of the run,
  unsets `SIGHET_INFOMAT_ENGINE` (process-wide: every move and cache on the
  rank leaves the lookup Gram), and logs `[GB_CHOL_CACHE] DISABLED`; the move
  continues on the direct per-block factors. The ID bookkeeping (sorter
  build, RJ / replace accepts, write-back, fan-out) runs outside that net, in
  the GB moves themselves; `GB_CHOL_CACHE_UID=0` on the launch line switches
  it off entirely.

Cluster record: job 735 (GBGPU f8073ce alone) disabled itself on the first
refresh (`np.asarray` of a cupy step array; fixed in GBGPU 376c94f); job 738
(LAT a20072e7 + GBGPU 376c94f): misses ~1.5-2 %, `inmodel_cholesky` 53 -> ~5 s
per propose, iteration 6.6 -> 5.5 min. Larger Gram steps lowered in-model
acceptance (0.67 -> 0.49 in job 736) while moving sources further per
accepted step.

Tests: `tests/test_gb_chol_cache.py` (LAT, CPU); GBGPU
`tests/test_lookup_information_matrix.py` (lookup Gram vs the exact-template
Gram: elements 7.6e-3, marginal widths within 30 %; CPU);
`tests/test_sighet_engine_parity.py` (the `SIGHET_REF_BUILD` /
`SIGHET_ANCHOR_ENGINE` wiring); the per-source IDs:
`tests/test_gb_source_uid.py` (continuity through every path above, CPU
`BandSorter`) and `tests/test_gb_orchestrator_merge.py` (the head's block
merge). Open (1yr TODO list): a GPU unit test of the lookup Gram; the ID
path has not run on a GPU yet (1yr TODO #9 implemented 2026-10-07, CPU-tested
only).

## Add/remove source branches: `{BRANCH}_EIGEN_INFO=gram`

`ResidualAddOneRemoveOneMove._build_eigen_table` picks, in order:

1. an `eigen_table_builder` installed from the branch Settings'
   `info_matrix_gen` (custom; overrides everything);
2. **`"gram"`** when `{BRANCH}_EIGEN_INFO=gram` (move attribute `eigen_info`)
   and the move implements `_gram_templates`;
3. **`"ll"`** (default): second differences of the move's own `compute_like`
   at `{BRANCH}_EIGEN_EPS_REL` (1e-4) of the prior box, shaped by
   `{BRANCH}_EIGEN_SCOPE` (`walker_max`: one table at the max-lnL cold walker;
   `per_walker`: one per (temperature, walker) point). A failed ll build gives
   identity axes with 1 %-of-box steps.

**The Gram route** (`_build_eigen_table_gram`, `_gram_info`) builds
`<dh_a|dh_b>` at the max-lnL cold walker from central differences, in the
sampling basis, of the move's OWN batched templates, through that walker's
container (`_slice_to_template` + `inner_product`: the scorers' PSD and
normalization). One batch of `2 * ndim + 1` templates per pass. Steps start at
`{BRANCH}_EIGEN_GRAM_EPS_REL` (default: `{BRANCH}_EIGEN_EPS_REL`) of the box
and are rescaled once so each column moves the template by
`{BRANCH}_EIGEN_GRAM_TARGET` (1e-3) of `||h||` (factor clipped to
[1e-3, 1e3], step to [1e-12, 1e-2] of the box; `0` keeps the fixed steps).
No fixed relative step works for a chirping source: on the SOBBH toy, f_low
goes nonlinear above ~1e-6 of its box while the masses reach the template's
float noise floor below ~1e-7. The Gram route always builds ONE shared table
(`{BRANCH}_EIGEN_SCOPE` does not apply) and returns the same `(axes, sigmas)`
form as the ll route's `walker_max`.

Hooks (`_gram_templates(phys_rows, walker) -> (arr, box)`, plus an optional
`_gram_context(walker)` device context):

| Branch | Templates | Notes |
|---|---|---|
| SOBBH (`SOBBHChunkedLikeMove`) | `comp.fill_global_wdm`, one zeroed slab per row: lookup fills under the stock `SOBBH_LIKELIHOOD=lookup`, chunked fills under `chunked` | single-shard ACA only; holds 23 data-shaped slabs (~0.6 GB peak at 6 months, ~1.2 GB at 1 year) |
| EMRI (`EMRIDirectLikeMove`) | the direct-to-WDM adapter's templates on the active box, `batch_max_size` chunks | a refused row raises into the fallback |
| MBH (`MBHBatchedLikeMove`) | the batched windowed templates in the leaf's window, on the containers' box | no window / a refused batch raises into the fallback |

**Why** (SOBBH chunked toy, 2026-10-06): at its production step (1e-4 of the
box) the ll route gave an **f_low curvature ~250x too small** (that step is
deep in f_low's nonlinear range; the resulting f_low step ~16x too wide),
**spin entries dominated by lnL noise**, and **masses ~1.5x off** the Gram.
(The ba428237 commit message's "25-250x off in masses / spins / f_low"
overstates the masses.)

Accuracy (CPU): SOBBH chunked vs an independent dense stock-template Gram at
the same steps, diagonal within 1-3 %, marginal widths within 3.3 %; SOBBH
lookup comp, max correlation-normalized difference 1.5e-2; EMRI exact (1e-8)
vs the toy generator; MBH windowed within 2e-2. Step-target convergence:
3e-3 vs 1e-3 differs by 5e-3, 1e-4 vs 1e-3 by 4e-4.

Tests: `tests/test_sobbh_chunked_move.py::SOBBHGramInfoTest`,
`tests/test_sobbh_lookup_move.py::SOBBHLookupGramTest`,
`tests/test_source_gram_info.py` (EMRI + MBH: per-walker PSD with a negative
control, exactly flat columns, routing, fallback). The ll route:
`tests/test_eigen_refresh.py`, `tests/test_eigen_table_persist.py`.

The eigen-table sidecar does not record which route built a table: after a
restart the persisted table serves until the leaf's next refresh, whichever
route is selected (valid for the same frozen-proposal reason as above).

## Add/remove source branches: the adapted step scale (`{BRANCH}_EIGEN_AXIS_ADAPT`)

Added 2026-10-14 (user ruling). It sits after whichever route above built the
table:

```
route (custom / gram / ll)  ->  (axes, sigma_fisher)  ->  [EIGEN_AXIS_ADAPT]  ->  (axes, sigma_adapted)  ->  EigenAxisMove
                                                              ^ ring buffer of the leaf's end-of-visit rung ensemble
```

**Why.** On the 9mo run (job 763, rows 453-561, T_max 6 EMRI ladder) every
EMRI sampled a long, degenerate intrinsic ridge (ln M, mu, a, p0, e0). The
table is the curvature at ONE point, and its widest intrinsic axis was the
ridge direction, so the directions were right. The scale was not: the
eigen move steps one table sigma per draw, while the chain's own cold spread
along the ridge was 1.4-56x that sigma (EMRI 0 5.4x, 1 3.8x, 2 2.0x, 3 3.2x,
4 13x, 5 1.4x, 6 5.5x, 7 56x). A random walk whose step is r times smaller
than the ridge needs about r^2 iterations to cross it. The four cold walkers sat
at different places on one connected ridge, while within each walker the
autocorrelation time was 2-6 iterations.

**What it does** (`addremovemove.py::_eigen_adapt_table`, helpers in
`eigen_refresh.py`), at every table refresh of a leaf:

1. **Samples**: a per-leaf ring buffer (`_note_eigen_adapt_sample`, called at
   the end of every leaf visit in `propose_local`) of `work.coords[:ntemps,
   :, leaf]`, meaning every rung of the walker(s) THIS rank's body sampled (one
   walker per rank in production), with the visit's betas. The buffer keeps the last
   `{BRANCH}_EIGEN_ADAPT_VISITS` (50) visits (400 samples at 8 rungs). It is
   not persisted.
2. **Cold units** (`cold_unit_deviations`): each sample's deviation from
   its rung's OWN robust centre, with the periodic columns wrapped to `[-P/2, P/2)`
   (the move's `PeriodicContainer`) before anything else, x `sqrt(beta)`.
   The rung's own centre rather than the cold rung's: a hot rung sitting
   elsewhere (another stretch of the ridge, another island, a cold->hot
   rotation copy, a re-anchored rung) would otherwise add its centre offset
   to every deviation and size the cold step to the distance between modes.
3. **Width** (`empirical_axis_widths`): the deviations in the table's AXIS
   BASIS, `c = A^-1 dev` (the axes are unit vectors but NOT orthogonal in
   the sampling basis; an axis step changes only its own `c_k`), re-centred
   per rung on the per-axis median in that basis (a column-space centre error
   set by a wide axis would otherwise leak onto a narrow one), pooled,
   `1.4826 x MAD`. The MAD resists transient outliers.
4. **Adapted sigma** (`adapt_axis_sigmas`): `max(sigma_fisher, min(width,
   cap))`. The cap is the one the table is built with (`axis_caps` =
   `sigma_max_frac x axis_prior_bounds`, shared with `_tables_from_info_batch`),
   so a railed axis stays at the cap and the information-matrix sigma is the
   floor. **The axes are not changed.** A `per_walker` stash is adapted
   table by table on its own axes.
5. Until the buffer holds `{BRANCH}_EIGEN_ADAPT_MIN_VISITS` (10) visits, the
   table is the information-matrix one.
6. **Safety cap** (`{BRANCH}_EIGEN_ADAPT_MAX_FACTOR`, default 100, added
   2026-10-15): the adapted sigma never exceeds 100x the information-matrix
   sigma, so step 4 becomes `max(sigma_fisher, min(width, cap, max_factor x
   sigma_fisher))` (`addremovemove.factor_capped_sigmas`, applied to
   `adapt_axis_sigmas`' output). The floor and the prior-box cap are
   unchanged, and the factor cap sits under the floor, so it can never push a
   sigma below the information-matrix one. See "The safety cap" below.

The scale changes only at a refresh, at a leaf-visit boundary, so the
proposal stays frozen and symmetric inside every repeat sweep (the same
status as the table refresh itself). The eryn move is unchanged.

**Persistence.** The sidecar entry's `sigmas` are the adapted scale; a new
key, `sigmas_fisher`, carries the information-matrix floor. It is written only
while the switch is on, so an off-run entry is exactly the old entry, and no
format bump was needed. On a resume the head and the read-only compute ranks
adopt the adapted scale. A refresh that lands before the refilling buffer
reaches the minimum maps the carried scale onto the new axes
(`carried_axis_widths`: the old table read as a Gaussian covariance, exact
when the axes did not change). A resume with the switch OFF runs the
`sigmas_fisher` table.

**Note on rungs.** The source branches' shared table (walker_max / Gram) is
installed as ONE `(ndim, ndim)` table for every rung: the same cold-unit
sigma at every temperature. `eigen_refresh.temper_sigmas` is used by the
noise branches only. The adaptation keeps that behaviour, with cold-unit
widths in a shared table. (Since 2026-10-15, `{BRANCH}_EIGEN_TEMPER_SIGMAS=1`
widens it per rung at install time; see the next section.)

**Measured** (CPU, `tests/test_eigen_axis_adapt.py::MixingTest`, 5-D
Gaussian, long axis 20x the table sigma, 4 rungs x 2 walkers, 25 repeats per
visit): the cold long-axis autocorrelation time is 48 repeats with the
adaptation, against more than 900 without over the test's 10k repeats (a lower
bound) and about 6200 over a 300k-repeat run, a gain of about 130x. The adapted
long-axis sigma is 22.6 for a true 20; a chain started at the mode
bootstraps to 19.0 in 250 visits.

Log: `[EMRI_EIGEN] leaf k: step scale adapted on N of 12 axes, max x12.3
(axis 3, ridge), median x1.8 (50 visits, 8 rungs)` (also `[MBH_EIGEN]`,
`[SOBBH_EIGEN]`), once per refresh when any axis moved by more than 20 %.
The ratio is adapted / information-matrix sigma, the median is over the
adapted axes, and `ridge` marks the table's widest unrailed axis. After a
restart the parenthesis reads `carried from the persisted table, buffer n of
10 visits`. A failure warns `step-scale adaptation failed` and runs the
information-matrix table. Nothing is logged when the switch is off.

Tests: `tests/test_eigen_axis_adapt.py`.

### The safety cap (`{BRANCH}_EIGEN_ADAPT_MAX_FACTOR`)

Added 2026-10-15 (user ruling, after the 12mo's first tar with the
adaptation live). On MBH leaves 4/7/8/9/10/11 and EMRI 0/2/7 the narrowest
Fisher axis (the last axis, the best-measured phase / time combination) came
out x600-4900 wider, at the prior-box cap. The rung chains straddle discrete
degenerate solutions (sky-mode hops, phase degeneracies) inside the 50-visit
window, so the per-rung MAD measures the distance between solutions, not a
width. `draw_axis_step` picks one axis per repeat, so such an axis wastes
~1/ndim of the proposals.

- Per axis: `adapted = max(fisher, min(width, box cap, max_factor x
  fisher))`. A 5000x width becomes 100x, a 56x width is untouched, and an
  axis whose box cap is below `max_factor x fisher` stays at the box cap.
  `max_factor < 1` leaves the floor.
- Knob: kwarg / settings field `eigen_adapt_max_factor` > env
  `{BRANCH}_EIGEN_ADAPT_MAX_FACTOR` > **100**. `<= 0` or `inf` = no cap. An
  unreadable value warns once and keeps 100.
- The default is 100 although the other switches default off. The cap acts
  only inside the adaptation, so with `{BRANCH}_EIGEN_AXIS_ADAPT` off it is
  inert and stock runs stay bit-identical
  (`tests/test_eigen_pool_temper.py::GoldenStreamTest`).
- The cap also applies to an adapted scale ADOPTED from the sidecar (the
  first visit after a restart), so a sidecar written by an uncapped run does
  not serve uncapped until the leaf's next refresh. Log: `[EMRI_EIGEN] leaf
  k: persisted step scale factor-capped at x100 on N entries`.
- Tempering (`{BRANCH}_EIGEN_TEMPER_SIGMAS`) multiplies the ADAPTED,
  factor-capped sigma, with its own box cap unchanged. The sidecar stores the
  capped cold sigma.
- Log: the adaptation line gains `, factor-capped at x100 on N axes` after
  its parenthesis, and its ratios are taken after the cap, so a capped line
  reads `max x100.0`.

Tests: `tests/test_eigen_axis_adapt.py::FactorCapTest`.

## Add/remove source branches: pooled adaptation and tempered steps (`{BRANCH}_EIGEN_ADAPT_POOL`, `{BRANCH}_EIGEN_TEMPER_SIGMAS`)

Added 2026-10-15 (user ruling "just do 1 for now", item 1 of the sampling
list). Both switches are independent, code default OFF, and with both off
every proposal is bit-identical to the code before them (pinned against HEAD
aaace7ab by `tests/test_eigen_pool_temper.py::GoldenStreamTest`).

**Why** (9mo, EMRI leaf 3, SNR 50, plunge in the window). Walker 0's hot
rungs (T >= 2.1) spanned the whole degenerate ridge (p0 12.3309..12.3372,
with M and a sliding along it), while walkers 1 and 3 had ladders whose
EVERY rung stayed within 1e-4. Two causes: every rung proposed with the same
cold-sized sigma (the shared source table is untempered), and the per-rank
adaptation above can only learn 1e-4 from a stuck walker, because in
production each compute rank holds one walker. EMRI leaf 0 shows the same
(one walker crossed the e0 valley, the others creep), and MBH / SOBBH can in
principle too.

### Pooling (`{BRANCH}_EIGEN_ADAPT_POOL=1`, needs `{BRANCH}_EIGEN_AXIS_ADAPT=1`)

```
head, top of propose (fanout_prepare_state, before the state is sliced and
before the cold->hot rotation edits a hot rung):
    coords[:ntemps, :, leaf] of EVERY walker + betas_all[leaf], every alive leaf
        -> propose payload "eigen_pool"   (ntemps x nwalkers x ndim floats per leaf)
every compute rank, the head's own body included (fanout_apply_extra):
    append to its POOLED ring buffer (_eigen_pool_buffer, the same K visits)
every table refresh (_eigen_adapt_table), on the rank's OWN axes:
    pooled ring >= {BRANCH}_EIGEN_ADAPT_MIN_VISITS ? the union : the own ring
```

- The adapted sigma of every walker is the robust width of the UNION of all
  walkers' rung ensembles: the same estimator as before (cold units per
  rung, periodic wrap, axis-basis MAD, floor and cap), run on a sample that
  holds every walker. Each rung is centred on its own median over the union,
  so walkers sitting at different places on the ridge contribute their
  spread. That spread is the point of pooling.
- **Why the raw ensemble is shipped and not widths.** Each rank rebuilds its
  table from its OWN walker at every refresh (walker_max / Gram at the rank's
  max-lnL cold walker). Compute ranks adopt the head's persisted table only at
  start-up, so the axes differ between ranks. Widths measured on the head's
  axes could only be mapped onto a rank's axes through a Gaussian
  approximation (`carried_axis_widths`). The raw ensemble is as small as the
  state slice itself (8 rungs x 4 walkers x 12 dims = 384 floats per EMRI
  leaf per propose), and with it each rank computes the exact union estimator
  on its own axes.
- The state at the top of a propose is the previous propose's end-of-visit
  ensemble, so the pooled sample is what the single-process body buffers at
  the end of each visit. Its betas are one pooled ladder step later, and the
  first propose after a start also buffers the starting state.
- **Layouts.** Pooling only acts under the walker-block fan-out (production:
  one walker per compute rank). Single process and the `GF_GPU_ROUTING=1`
  replica layout run the add/remove body FLAT on one process (the head runs
  the full ensemble, the replicas only score rows), so the own buffer
  already is the union and nothing is shipped. The replicas build and hold no
  table at all.
- **Fallbacks.** Switch off: no sample, no payload key (the payload is
  byte-identical). Pooled ring shorter than the minimum (the first proposes,
  or a rank that never received a payload): the rank's own ring, exactly as
  before. A failed note or append warns (`pooled adaptation sample not
  shipped / not recorded`) and the own ring serves. Never persisted: after a
  restart the pooled ring refills like the own ring.
- Detailed balance: the buffer only feeds the table refresh, which happens at
  a leaf-visit boundary, so every repeat sweep still runs a frozen symmetric
  proposal.

### Tempered steps (`{BRANCH}_EIGEN_TEMPER_SIGMAS=1`)

- Rung `k` steps with `sigma_k = sigma / sqrt(beta_k)` (the target at inverse
  temperature `beta` is `exp(beta lnL)`, `1 / sqrt(beta)` wider than the
  cold one; `EigenAxisMove` applies no temperature scaling of its own). The
  tempered sigma is capped at the table's own cap (`axis_caps`), so a railed
  axis stays at the prior-box step, and its floor is the cold sigma. `beta <=
  0` keeps the cold sigma (`eigen_refresh.temper_sigmas`).
- The multiplier is fixed at the start of each leaf visit from the visit's
  ladder (`betas_all[leaf]`, the leaf's temperature control) and held for the
  whole visit. It depends only on the rung, never on the point, so each
  rung's proposal is a frozen symmetric kernel. Under the fan-out the ranks
  never adapt their ladders. In single-process mode the ladder adapts every
  repeat, but the step keeps the visit-start ladder.
- Installed per split (`_install_eigen_split_table`, the same seam the
  per-walker stash uses): a shared table becomes per-rung rows `(ntemps,
  nwalkers_split, 1, ndim, ndim)`, and a `per_walker` stash is tempered row
  by row at install time (so the lost-rung guard's row edits are respected).
  The random stream is unchanged: the cold rung draws bit-identically, and
  rung `k`'s step is exactly `1 / sqrt(beta_k)` times the untempered one.
- The stored table (`_eigen_tables`) and the sidecar entry stay the COLD
  table (the adapted cold sigma with `{BRANCH}_EIGEN_AXIS_ADAPT`).

### Log lines

- `[EMRI_EIGEN] leaf k: step scale adapted on N of 12 axes, max x12.3 (axis 3,
  ridge), median x1.8 (50 visits, 8 rungs, pooled over 4 walkers)` (also
  `[MBH_EIGEN]`, `[SOBBH_EIGEN]`). `pooled over W walkers` appears when the
  union served: the shipped ring on a block rank, or the own ring of a
  full-ensemble body with the pool switch on.
- With tempering on, the refresh's line carries `, tempered 1/sqrt(beta) over
  8 rungs, x1.00..x2.45` inside the same parenthesis. When the adaptation line
  does not fire (adaptation off, or nothing moved by 20 %) the refresh logs
  `[EMRI_EIGEN] leaf k: step tempered 1/sqrt(beta) over 8 rungs,
  x1.00..x2.45` instead. Either way it is once per leaf refresh.
- DEBUG, on the head, once per propose with the pool on: `[EMRI_EIGEN]
  propose payload: pooled adaptation sample, L leaves x 8 rungs x 4 walkers
  (F floats)`.
- WARNING: `no ladder to temper the eigen step with` (once per move),
  `tempered eigen step failed`, `pooled adaptation sample not shipped / not
  recorded`. Each falls back as above.

### Measured (CPU, synthetic)

`tests/test_eigen_axis_adapt.py::PooledRidgeTest`: the 5-D Gaussian with
its long axis 20x the table sigma, 4 walkers x 8 rungs (T_max 6), 25
repeats per visit, refresh every 5 visits, 160 visits. Walker 0 starts
stationary. Walkers 1-3 start with every rung at -2 sigma on the ridge.
Each walker runs on its own one-walker "rank" behind the real head and rank
hooks. Stuck walkers, seed 33:

| configuration | first visit cold c4 > +1 sigma | IAT over the run (repeats) | IAT, 2nd half |
|---|---|---|---|
| information-matrix table | 100, 83, never | 199 | 11 |
| per-rank adaptation (a523d4c0) | 31, 19, 38 | 167 | 6 |
| per-rank adaptation + tempered | 16, 10, 13 | 57 | 5 |
| pooled adaptation | 21, 18, 20 | 102 | 3 |
| pooled + tempered | 10, 10, 11 | 41 | 4 |

The 10-visit floor of the pooled rows is `{BRANCH}_EIGEN_ADAPT_MIN_VISITS`
plus the refresh cadence. Seeds 1-5 give 11-15 (pooled + tempered) against
16-37 (per-rank) visits, and an over-the-run IAT of 48-65 against 125-255.
In this Gaussian toy a stuck walker's own adaptation still bootstraps within
~30 visits. A ridge on which it cannot (the 1e-4 ladders of the 9mo) is the
case pooling is for, and no synthetic test here reproduces it.

Tests: `tests/test_eigen_pool_temper.py` (pooling across two FakeWorld
ranks with a stuck and a spanning walker, the payload seam and its
fallbacks, the tempered rows and draws, the cap, the per-walker stash, the
sidecar, the log lines, the real EMRI move single-process, under the 4-rank
block fan-out and under the 4 x 2 routed layout, the knobs, and the golden
bit-identity with both off), `tests/test_eigen_axis_adapt.py::PooledRidgeTest`.

## Add/remove source branches: per-axis acceptance, the acceptance controller, the cross-walker jump (2026-10-18)

Added by the EMRI sampling audit (user ruling 2026-10-18; the audit itself,
with the 9mo numbers, is [`docs/emri-sampling-audit.md`](emri-sampling-audit.md)).
The finding behind the three: the loud EMRIs' posteriors are combs of
discrete islands along the intrinsic degeneracy (EMRI 3: p0 12.3307 / 12.3310
/ 12.3329 / 12.3346 / 12.3371 with a, logm1, m2, e0 sliding). Each walker's
ladder holds one or two islands. The pooled adaptation sized the narrow
intrinsic axes to the between-island offsets, x14-100, where the walkers'
own spread is 0.04-0.2 of the step. Nothing in PE exchanges states between
walkers.

```
route -> (axes, sigma_fisher) -> [ADAPT] -> [ACC_TUNE: x m_k per axis] -> EigenAxisMove (1 - DE_JUMP_MIX)
                                                  ^ cold acceptance per axis      + WalkerDifferenceJumpMove (DE_JUMP_MIX)
                                                    over the refresh window             ^ the other walker group's
                                                    (_note_inner_outcome)                 start-of-propose states
```

* **Per-axis accounting** (`{BRANCH}_EIGEN_AXIS_ACC_LOG`, telemetry only;
  `ResidualAddOneRemoveOneMove._note_inner_outcome`). Proposals and
  acceptances per table axis, cold rung vs hot rungs, counting eigen draws at
  the table width. The jump mixture's wide draws and the cross-walker jumps
  are tallied apart. The axis is `EigenAxisJumpMixMove.last_pick`, or for
  the plain eryn move it is derived from the displacement (`A^-1 dy`,
  periodic columns wrapped). No random numbers are drawn: the stream is
  bit-identical
  (`tests/test_emri_sampling_audit.py::TelemetryGoldenTest`).
* **The controller** (`{BRANCH}_EIGEN_AXIS_ACC_TUNE`, `_ACC_MIN` 0.1,
  `_ACC_MAX` 0.5, `_ACC_FACTOR` 2; `_eigen_axis_tune_table`). A
  per-leaf, per-axis multiplier `m_k` acts on the table's sigma, decided at
  each refresh from the cold acceptance accumulated since its last decision
  (at least 8 proposals; fewer carry over). The installed sigma is
  `max(fisher, min(m_k x sigma, ceiling))`, with the ceiling the adapted
  sigma (adaptation on) or the box cap (off). It is fixed between refreshes,
  the status of the table refresh. The tempered rungs scale the tuned cold
  sigma. The sidecar entry carries `axis_tune` (written only with the switch
  on), and an adopted carried scale has it divided back out, so the next
  refresh does not apply it twice.
* **The cross-walker jump** (`{BRANCH}_DE_JUMP_MIX` = its stack weight,
  `_DE_JUMP_MODE_FRAC`; `lisatools/sampling/moves/walkerdiffjump.py`, built
  by `stock.erebor.common.make_default_inner_moves` with the eigen move as
  its fallback). For the active walker group's rows it proposes `x' = x +
  gamma (x_a - x_b)`: an ordered pair of distinct partner states (all rungs
  of the OTHER group's start-of-propose ensembles), with `gamma` = 1 w.p.
  `MODE_FRAC`, else `2.38 / sqrt(2 d) x N(1, 0.1)`, and periodic differences
  wrapped. The groups are the parity of the global walker index. They
  alternate per distinct `gf_iteration` the move proposes in
  (`_de_next_parity`). The pool is taken in `fanout_prepare_state`, before
  the cold -> hot rotation, and the walker-block head ships it as
  `de_pool` / `de_parity`, sharing arrays with `eigen_pool`. The proposal is
  symmetric and the joint kernel is `K_A(. | x_B start) K_B`, so the product
  target is invariant. With ONE rung the all-in-one-island configurations
  are unreachable, so the chain samples the target restricted to the rest:
  measured 0.62-0.63 against the exact 0.612 for a 0.7 / 0.3 pair. With a
  ladder the cold weight is the target's (0.700-0.705). See
  `tests/test_emri_sampling_audit.py::JumpExactnessTest`, with the negative
  controls.

Log lines (each once per refresh and rank):

```
[EMRI_EIGEN] leaf 3 (walker 1): axis acceptance over the last 10 visits, cold 0.45 ... (n 14-25 per axis), hot ...; jump-mix draws cold a/b hot c/d
[EMRI_EIGEN] leaf 3 (walker 1): acceptance-tuned step: shrunk axes 8,9,10,11 (cold acc 0.00-0.06), widened none (band 0.10-0.50, factor 2); step now x0.50..x1.00 of the adapted sigma
[EMRI_DE] leaf 3 (walker 1): cross-walker jumps over the last 10 visits (active on 5 of 10): mode cold a/b hot c/d, scaled cold e/f hot g/h
```

The adaptation line gains `, cold acceptance of the widened axes 8:0.00
9:0.04 ...`.

Synthetic comb (`tests/test_emri_sampling_audit.py::CombRidgeHarnessTest`,
two islands joined by a curved bridge 45 nats down, 4 walkers x 8 rungs, 200
visits), cold island switches per walker visit to visit: today 0; + the
controller 0, with the dead axes' cold acceptance 0.06 / 0.15 -> 0.32 /
0.38; + the jump 70-98, each walker 39-60 % of the time in the second
island.

## Add/remove source branches: proposal frames (`{BRANCH}_PROPOSAL_FRAME`, 2026-10-19)

Ruling (Mike, 2026-10-19, examining the MBHB sampling): "There are clear
difficulties in the equatorial frame. Can we keep the same sampling/waveform
parameters on the MBHB, but when we do the sampling moves, can we move in the
LISA reference frame (similar to what is needed for the MBHB sky move). Check
for any jacobians ... We want to keep everything the same as now. Only the
move that produces the new coordinates should be moved in the LISA frame."
and "This is very similar to how we sample the GBs ... Only make the changes
for the MBHBs now."

**Evidence** (9mo, job 773, rows 858-1007, 600 cold samples per leaf, the
frame map below with a fitted constant phase). In the ICRS sampling basis
`t_plunge` is a near-deterministic, partly NONLINEAR function of the sky: the
R^2 of `t` on `(alpha, sin_delta, psi)` is 0.87-0.998 linear and
0.997-1.000 quadratic, with `t` widths 3-243 s. In the LISA frame `t_L` is
20-75x narrower (0.17-3.2 s) and decoupled (R^2 0.02-0.28). The standardized
4x4 condition number drops 304 -> 3.7 (leaf 1), 2314 -> 119 (leaf 2),
2923 -> 556 (leaf 3), 421 -> 9.8 (leaf 4); leaf 0 rises 19883 -> 35504
through a perfectly LINEAR `lam_L`-`psi_L` correlation, which a Fisher
table captures. A single-axis Gaussian step along a Fisher axis in ICRS
leaves the curved `t(sky)` relation and is rejected; in the LISA frame the
same step stays on the posterior.

### The conjugation

```
x (ICRS sampling basis, the state, the waveform)
  --F-->  y = (.., psi_L, lam_L, sinbeta_L, t_L)     inner move proposes y' from y
  <--F^-1-- x' = F^-1(y')                             prior + likelihood at x', as always
factor  = f_y (the inner move's own) + ln|J_F(x)| - ln|J_F(x')|
```

`ResidualAddOneRemoveOneMove._frame_proposal`, called at the inner-move call
site of `propose_local` when the frame is on. The target is `pi(x)`. The
induced proposal on `x` has density `q_x(x' | x) = q_y(F(x') | F(x))
|J_F(x')|`, so the Hastings ratio is `pi(x')/pi(x) * q_y(y|y')/q_y(y'|y) *
|J_F(x)|/|J_F(x')|`. The factor is a proposal term, added outside the
tempering (every rung's target is still a density in `x`). A `y'` with no
preimage (`|sinbeta_L'| > 1`) is rejected outright (`factors = -inf`, `x' =
x`, an infinite prior so the row is never scored). Only the frame columns
change; `logM, Q, s1z, s2z, dist, phi_ref, cos_iota` pass through
(`phi_ref` is the intrinsic phase at coalescence and does not depend on the
frame).

**The map** (`lisatools.sampling.moves.skymodehop.LISAFrameMap`, factored out
of `SkyMove`, which uses it bit-identically): ICRS -> ecliptic (fixed
obliquity, sky AND polarization), then bbhx `SSB_to_LISA` with each row's
constellation phase pinned to the run's orbits at that row's time
(`ConstellationPhase`, the sky hops' table). The inverse is bbhx
`LISA_to_SSB` (phase pinned at `t_L`, second-order retardation) refined by
chord-Newton on `F` (3 steps, the central-difference Jacobian at the first
guess). Measured on the 9mo MBH rows with the ESA-orbit phase: the legacy
inverse misses by up to 8.9e-4 s and 6.4e-6 rad (above 1e-3 of the
narrowest posterior widths, 0.17 s and 3e-3 rad); the refined one by
<= 5e-15 rad and 0 s (`F(F^-1(y)) - y` <= 4e-15 rad). `SkyMove` keeps the
legacy inverse (bit-identical; `tests/test_mbh_proposal_frame.py::
GoldenStreamTest` against 34cd57e7).

**The Jacobian.** `|det dF/dx| = 1 + O(Omega R / c)`: `(lam, sin beta)` are
equal-area coordinates and the sky rotations are area preserving, the
polarization block is unit triangular, so only the retardation moves it off
1: `ln|det J| = ln|1 - (R/c) alpha'(t) cos(zeta) cos(beta_L) sin(lam_L -
alpha(t))|` (+-2-5e-5 on the 9mo leaves). The move keeps the central
differences SkyMove always used (`LISAFrameMap.log_abs_det_jacobian`,
memoized per row within a leaf visit): they agree with the analytic form to
<= 9e-9 (Richardson: 7e-10) and with a 10x coarser stencil to 4-7e-9.

**What runs in `y`** (all with the frame on, all unchanged with it off):

| piece | in the frame |
|---|---|
| the eigen table (every route) | the information matrix is taken by perturbations IN `y`: stencil `y0 +/- s_i e_i` around `y0 = F(x0)` (the usual expansion point), each row mapped back with `F^-1` before it is templated (Gram, `_gram_info(frame=...)`) or scored (ll, both scopes); whitened and capped with the frame's box (`lam_L` 2 pi, `sinbeta_L` 2, `psi_L` pi, `t_L` the `t_plunge` width). A custom `eigen_table_builder` table is pushed forward as its Gaussian, `C_y = J C_x J^T` |
| the adaptation (own and pooled buffers) | the buffers keep sampling-basis rows (the payload is unchanged); the deviations are taken in `y` (periodic `lam_L` / `psi_L` / `phi_ref`: the same columns and periods as `alpha` / `psi` / `phi_ref`) |
| tempered sigmas, factor cap, controller, per-axis accounting | on the frame's table, with the frame's box caps; the accounting reads the `y` displacement |
| the cross-walker jump | the shipped partner states (sampling basis) are mapped to `y` before the differences |
| the sky hops (`SkyMove`, ICRS) | NOT conjugated (`conjugates_own_frame`): a hop already is `F^-1 o S o F` with its own factor. Handing a LISA-frame hop `y` instead proposes the same `x'` to the legacy inverse's 3e-3 s / 2e-5 rad, with the same factor to 1e-7 (`SkyHopFrameTest`) |
| the eigen-table sidecar | an entry carries `frame: "lisa"` (written only when not `"sampling"`: knob-off entries are byte-identical), and the load guard discards an entry of the other frame, so neither a table nor its carried adapted / tuned scale ever crosses frames (the first refresh after a switch rebuilds) |

Why `y`-perturbations and not `J^-T F_x J^-1` of the sampling-basis matrix
(`eigen_refresh.transform_information`): the ll route's matrix is the
likelihood HESSIAN, which is not a tensor. Away from the maximum it carries
the gradient times the curvature of `F`, which the transform does not
remove. On the curved test target, at six draws within ~1 sigma of the mode,
the transformed ll matrix gave marginal sky steps of 0.03-4.1 for true 0.15 /
0.1 (at the exact mode it is right to 2e-3); the `y`-perturbed one gave the
exact values to 1e-7. The Gram matrix (first derivatives of the templates)
does transform as a tensor, and there the two agree (the real MBH move's
Gram route on the toy, `FrameInfoMatrixTest`: correlation-normalized
difference < 2e-2). Perturbing in `y` also avoids amplifying finite-difference
noise in `x` entries that cancel in `y` (`t` vs the sky: a factor of about
`(sigma_t / sigma_tL)^2` = 400-5600 on the 9mo leaves).

**Log**, once per leaf refresh: `[MBH_EIGEN] leaf k: proposals in the LISA
frame (t_L sigma 0.42 s vs t_plunge 31.00 s in the sampling basis)` -- the
marginal width along the time of the built table's Gaussian in `y`, and the
same covariance mapped back to `x`. The adaptation, axis-acceptance and
controller lines are unchanged in form. At build: `[MBH] proposals in the
lisa frame (LISA frame from icrs (orbit phase table))`.

**Knob.** `MBH_PROPOSAL_FRAME` = Settings field `MBHSettings.proposal_frame`
(`"sampling"` code default, bit-identical; `"lisa"`), stamped onto the move
with the frame map `MBHSettings.proposal_frame_map` (built by
`source_runtime.prepare_mbh_branch` -> `make_mbh_proposal_frame_map`, with the
sky hops' constellation phase). The move reads attribute > `{BRANCH}_PROPOSAL_FRAME`
env > `"sampling"`. `EMRI_PROPOSAL_FRAME=lisa` / `SOBBH_PROPOSAL_FRAME=lisa`
are refused at build (`check_proposal_frame`: those bases carry no frame
columns); any other value raises. Launchers: `MBH_PROPOSAL_FRAME=lisa` in the
6mo / 9mo / 1yr v9 and every flagship launcher (rollback `=sampling`).

**Cost.** Per repeat and 32 rows: `F` 0.16 ms, `F` + the refined inverse
2.9 ms, `ln|det J|` 1.4 ms (memoized for the current points). At 25 repeats
of 8 rows per rank and 6 leaves that is well under 1 s per propose against
the 9mo `mbh_pe` wall of ~25 s. No likelihood row is added.

**Measured** (CPU, `tests/test_mbh_proposal_frame.py::CurvedPosteriorHarnessTest`):
a Gaussian in the LISA frame (`lam_L` 0.15, `sinbeta_L` 0.1, `psi_L` 0.1,
`t_L` 0.5 s) in the stock MBH basis, so in ICRS `t_plunge` spreads 43 s
along a curved sky relation (~5 s = 10 `sigma_tL` of curvature across the
sky width); 4 walkers x 8 rungs (T_max 10), 25 repeats per visit, the ll
table refreshed every 5 visits; integrated autocorrelation times of the cold
chain in repeats:

| configuration | IAT `t_plunge` | IAT `alpha` | IAT `sin_delta` | cold acceptance |
|---|---|---|---|---|
| sampling frame (100 visits, the unit test) | 65 | 46 | 89 | 0.57 |
| LISA frame (100 visits, the unit test) | 21 | 21 | 27 | 0.66 |
| sampling, 160 visits | 111 | 56 | 117 | 0.57 |
| LISA, 160 visits | 24 | 26 | 31 | 0.67 |
| sampling + adaptation + tempering + controller, 160 visits | 111 | 72 | 146 | 0.51 |
| LISA + adaptation + tempering + controller, 160 visits | 23 | 21 | 24 | 0.67 |
| sampling, ONE rung, 160 visits | 277 | 319 | 255 | 0.57 |
| LISA, ONE rung, 160 visits | 60 | 92 | 66 | 0.67 |

The frame-on chain's moments match the target (`t` mean / std, `alpha` mean
/ std within 4 standard errors / 20 %); the frame-off chains are short of
the target's widths (`t` 35-41 s, `alpha` 0.085-0.13 against 43 s / 0.14).

Tests: `tests/test_mbh_proposal_frame.py` (the map, the Jacobian, the
SkyMove golden, detailed balance on a curved toy with `|J| = e^u` and its
paired negative controls -- no Jacobian, the wrong sign --, the information
matrix in the frame, the sky hop either way, the adaptation and the jump
partners in the frame, the sidecar guard, the knob and its refusal, the
stock wiring, the real `MBHBatchedLikeMove` single process and under the
4-rank walker-block fan-out, the knob-off golden, the harness).

### What else a proposal frame applies to (assessment, not implemented)

Measured on the same 9mo extract (rows 858-1007, cold chain, every walker):

| source / parameters | map | one frame? | Jacobian | measured on the 9mo | expected gain |
|---|---|---|---|---|---|
| MBH `(logM, Q)` | `(ln Mc, ln eta)`, `Mc = M eta^(3/5)`, `eta = Q/(1+Q)^2` | intrinsic, frame-free | analytic, `|J| = |d ln eta / d ln Q|` (one factor) | leaves 0 / 1 (inspiral-dominated): corr(lnM, lnQ) +1.000 / +0.999, 2-D cond 17587 -> 6.4, 3152 -> 1.9; leaves 2 / 3: 4.8 -> 1.3, 8.1 -> 1.7; leaves 4 / 5 (merger-dominated): 3.8 -> 9.3, 3.9 -> 8.7 (WORSE) | large on inspiral-dominated leaves, negative on merger-dominated ones; a per-leaf choice (or the Fisher table, which already captures a linear correlation) |
| MBH `(s1z, s2z)` | `(chi_eff, chi_a)` | frame-free | constant (linear map at fixed q) / analytic | corr(s1z, s2z) -0.75..-0.98 -> corr(chi_eff, chi_a) -0.31..-0.93; 2-D cond 7-87 -> 1.9-28; chi_eff still R^2 0.14-0.76 on the masses; the 4-D intrinsic block 114193 -> 1339, 43059 -> 1635, 347 -> 20, 230 -> 94 (leaves 0-3), 36 -> 40, 163 -> 172 (4-5) | moderate alone; combined with the mass map large on leaves 0-3. Mostly LINEAR correlations, which the Fisher table already handles; the gain is in conditioning the adaptation / controller |
| MBH `(dist, cos_iota)` | e.g. `(ln(d / A(iota)), cos_iota)` with `A` the (2,2) amplitude factor | frame-free | analytic | corr(ln d, |cos i|) +0.51..+0.93 (the face-on / face-off fold) | moderate; the fold is a reflection the Fisher table cannot follow, a candidate for a hop like the sky one rather than a frame |
| SOBBH masses + `f_low` | an observable basis like the GB one: `(f(t_ref), fdot(t_ref), ln eta)` or `(ln Mc, ln eta, ln f_low)` | intrinsic: frame-free (the sky: no single LISA frame, the source lives all mission) | analytic (`ln Mc` linear in `ln m1, ln m2`; fdot by the 0PN chirp) | detectable leaves 0 / 1 (SNR 9-11): corr(logm1, logm2) -1.000, cond(logm1, logm2, ln f_low) 46271 -> 6 and 78363 -> 124 with `(ln Mc, ln eta, ln f_low)`; 96-97 % of the variance of `ln f_low` is explained by the masses + spins; quiet leaves (SNR <= 7) prior-dominated, no gain | large for the detected leaves, the same mechanism as the GB observable basis |
| EMRI intrinsic `(logm1, m2, a, p0, e0)` | the orbital-frequency observable basis (`Omega_phi, Omega_r, Omega_theta` at a reference time and their drifts) | frame-free | NO closed form: each evaluation is a trajectory integration, and the inverse a root-find over trajectories | 5-D cond 1e3-9e6; R^2(p0 on the other four) 0.974-1.0000 (a near-deterministic ridge); the posterior's p0 "islands" share the same orbital phases (EMRI 3: to 0.03 cycles) or differ only in the weakly constrained radial frequency (EMRI 0, e0 ~ 0.02), so they are points along one phase-degenerate valley, not cycle-count solutions (2026-10-23, `docs/emri-sampling-audit.md`) | potentially the largest: in this basis the valley is one flat axis and the islands collapse; but the map costs a trajectory per row and per Newton step and its Jacobian is numerical. Cheaper steps first: a linearised "valley move" along the local direction that keeps the phases fixed, and, for near-circular orbits, Cartesian `(e0 cos Phi_r0, e0 sin Phi_r0)` (analytic, `|J| = e0`) |
| EMRI sky / spin `(qS, phiS, qK, phiK)` | the spin relative to the line of sight (`K` rotated into the frame of `S`) | frame-free (a source frame, not the LISA one; the EMRI lives the whole mission, no single LISA frame) | 1: a rotation per fixed `S`, equal-area `(cos, phi)` coordinates | cond4 2.4-18; corr(qS, qK) up to +-0.85; `Phi_phi0` R^2 0.20-0.81 on the four angles | moderate; worth it only with a phase shift that removes the `Phi_phi0` coupling (polarization-like) |
| GB / VGB | already the observable basis (`Gamma_z`, `GB_INMODEL_OBSERVABLE_EIGEN`) | -- | -- | -- | none: the model for this ruling |


`PSDMove._refresh_eigen_tables` expands at the points `{P}_EIGEN_SCOPE` picks
(`cold_per_walker`, the default: each walker's cold row, shared up its ladder
with tempered sigmas; `per_temp`: every rung at walker 0) and takes, per
branch:

- **`"ll"`** (default): second differences of the noise likelihood through
  `compute_psd_rows`, step `{P}_EIGEN_EPS_REL` (1e-4) of the box.
- **`"fisher"`** (`PSDMove._noise_fisher`, move attribute `eigen_info`, env per
  branch): the expected Fisher

      F_ij = kappa * sum_pix Tr(C^-1 dC/dx_i C^-1 dC/dx_j)

  with `kappa` the likelihood's `logdet_factor` and `dC` central differences
  (same `{P}_EIGEN_EPS_REL` step) of the SAME PSD_BATCH covariance the noise
  scorer builds (`_batched_covariance`); the other noise branches are held
  where the ll route holds them. It needs no residual, so it is positive
  semi-definite everywhere; the observed curvature is not (34 of 55 galfor
  builds were non-positive on the 3-month run). PSD_BATCH route only (raises
  into the ll route otherwise).

Accuracy (CPU, the synthetic noise_only fit, residual drawn from `C(x0)`, 60k
pixels): psd diagonal within 0.6 % of the observed curvature; galfor (loud)
alpha / f_1 within 4 %, while the observed curvature of fk / f_2 is negative
on the same draw. Tests: `tests/test_psd_move_batched.py::NoiseFisherTest`
(psd and galfor; `SGWB_EIGEN_INFO=fisher` runs the same code but has no test);
the ll route: `tests/test_psd_eigen_inner.py`.

Related (LAT 290c1902): the PSD_BATCH scorer now folds galfor / SGWB with the
backend's `WDM_PSD_METHOD` (production `layer_calibrated`), the same model the
per-walker sensitivity uses, so both noise routes differentiate the
likelihood the rest of the run scores.

## Knob reference

The new knobs follow the naming rule (env = branch prefix + capitalized
attribute). Two older ones do not and are kept because production launch
lines use them: `{BRANCH}_EIGEN_REFRESH` seeds `eigen_refresh_every` and
`{BRANCH}_EIGEN_SCOPE` seeds `eigen_table_scope`.

| Env knob | Attribute | Code default | 6mo / 1yr / 9mo v9 launchers |
|---|---|---|---|
| `SIGHET_INFOMAT` | (GBGPU env) | off | `1` |
| `GB_INFOMAT_PER_BLOCK` | move `infomat_per_block` | `0` (VGB: always on) | `1` |
| `SIGHET_REF_BUILD` | GB / VGB Settings `sighet_ref_build` | `fd` | `lookup` |
| `SIGHET_ANCHOR_ENGINE` | GB / VGB Settings `sighet_anchor_engine` | `chunked` | `lookup` |
| `SIGHET_INFOMAT_ENGINE` | (GBGPU env) | unset | `lookup` (set-empty on the launch line turns it off) |
| `GB_CHOL_CACHE` | (env, `gb_chol_cache.py`) | `0` | `1` |
| `GB_CHOL_CACHE_EVERY` / `_TOL` / `_WINDOW` / `_BATCH` | (env) | `40` / `5` / `32` / `4096` | `40` / `5` / default / default |
| `GB_CHOL_CACHE_UID` | (env, `gb_chol_cache.py`; rollback switch) | `1` (per-source IDs) | not set (`0` = coordinate matching for every source, the pre-ID cache) |
| `{SOBBH,EMRI,MBH}_EIGEN_INFO` | move `eigen_info` | `ll` | `gram` (default since 2026-10-07, V9-30; `${K:-gram}`) |
| `{SOBBH,EMRI,MBH}_EIGEN_GRAM_TARGET` | move `eigen_gram_target` | `1e-3` | not set |
| `{SOBBH,EMRI,MBH}_EIGEN_GRAM_EPS_REL` | move `eigen_gram_eps_rel` | `{BRANCH}_EIGEN_EPS_REL` | not set |
| `{SOBBH,EMRI,MBH}_EIGEN_EPS_REL` | move `eigen_eps_rel` | `1e-4` | not set |
| `{SOBBH,EMRI,MBH}_EIGEN_AXIS_ADAPT` | Settings field + move `eigen_axis_adapt` | `False` (tables bit-identical) | not set as of 2026-10-14 (the coordinator adds the exports) |
| `{SOBBH,EMRI,MBH}_EIGEN_ADAPT_VISITS` | move `eigen_adapt_visits` | `50` (ring-buffer length, visits) | not set |
| `{SOBBH,EMRI,MBH}_EIGEN_ADAPT_MIN_VISITS` | move `eigen_adapt_min_visits` | `10` | not set |
| `{SOBBH,EMRI,MBH}_EIGEN_ADAPT_MAX_FACTOR` | Settings field + move `eigen_adapt_max_factor` | `100` (inert unless `_EIGEN_AXIS_ADAPT` is on; `<= 0` / `inf` = no cap) | not set as of 2026-10-15 (the coordinator adds the exports) |
| `{SOBBH,EMRI,MBH}_EIGEN_ADAPT_POOL` | Settings field + move `eigen_adapt_pool` | `False` (per-rank buffer, bit-identical) | not set as of 2026-10-15 (the coordinator adds the exports) |
| `{SOBBH,EMRI,MBH}_EIGEN_TEMPER_SIGMAS` | Settings field + move `eigen_temper_sigmas` | `False` (cold sigma at every rung, bit-identical) | not set as of 2026-10-15 (the coordinator adds the exports) |
| `{SOBBH,EMRI,MBH}_EIGEN_AXIS_ACC_LOG` | Settings field + move `eigen_axis_acc_log` | `False` (telemetry only) | `1` for all three (2026-10-18) |
| `{SOBBH,EMRI,MBH}_EIGEN_AXIS_ACC_TUNE` | Settings field + move `eigen_axis_acc_tune` | `False` (bit-identical) | EMRI / MBH / SOBBH `1` (2026-10-18; MBH and SOBBH the same day, "do this for the other sources": MBH's pooled adaptation had dropped its cold acceptance to 0.07-0.21) |
| `{SOBBH,EMRI,MBH}_EIGEN_AXIS_ACC_MIN` / `_MAX` / `_FACTOR` | Settings fields + move `eigen_axis_acc_min` / `_max` / `_factor` | `0.1` / `0.5` / `2` | EMRI `0.1` / `0.5` / `2` |
| `{SOBBH,EMRI,MBH}_DE_JUMP_MIX` | Settings field `de_jump_mix` -> the inner-move stack | `0` (not in the stack) | EMRI `0.2`, SOBBH `0.2` (bimodal masses on leaves 0/1), MBH `0.1` (2026-10-18) |
| `{SOBBH,EMRI,MBH}_DE_JUMP_MODE_FRAC` | Settings field `de_jump_mode_frac` | `0.5` | EMRI `0.5` |
| `MBH_PROPOSAL_FRAME` (`{BRANCH}_PROPOSAL_FRAME`) | Settings field `MBHSettings.proposal_frame` + move `proposal_frame` (with `proposal_frame_map`) | `sampling` (bit-identical); EMRI / SOBBH `lisa` refused | MBH `lisa` (2026-10-19) |
| `{PSD,GALFOR,SGWB}_EIGEN_INFO` | PSDMove `eigen_info` | `ll` | `fisher` for PSD and GALFOR (default since 2026-10-07, V9-30; `${K:-fisher}`); SGWB not set |
| `{PSD,GALFOR,SGWB}_EIGEN_EPS_REL` | Settings / PSDMove `eigen_eps_rel` | `1e-4` | not set |

The `eigen_info` / `eigen_gram_*` move attributes are constructor kwargs too;
`None` (the default) defers to the env knob, read when the table is built, so
an attribute set on a live move wins. Unlike `eigen_eps_rel` /
`eigen_refresh_every` they are not Settings fields: set them on the launch
line (env) or on the built move. The same holds for `eigen_adapt_visits` /
`eigen_adapt_min_visits`. `eigen_axis_adapt` is also a field of the
EMRI / MBH / SOBBH Settings, handed to the move by `SingleSourcePEBuilder`
like `eigen_table_scope`. `eigen_adapt_pool`, `eigen_temper_sigmas`,
`eigen_adapt_max_factor` and (2026-10-18) `eigen_axis_acc_log` / `_tune` /
`_min` / `_max` / `_factor` are Settings fields too, stamped onto the built
move by `stock/erebor/source_runtime.py::build_source_moves`
(`stamp_source_move_settings`; a value the builder already set wins).
`de_jump_mix` / `de_jump_mode_frac` act at construction instead: they shape
the inner-move stack (`common.inner_move_kwargs`).

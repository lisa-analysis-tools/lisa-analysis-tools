# Mode-aware whitening for the flow proposal (design, 2026-12-18)

Status: design, waiting for approval. Nothing is implemented.

Prototype and the rows it was checked on: `gf_dev/mode_whitening/` (`gap_modes.py` the mode finder,
`check_gap_modes.py` and `check_feed.py` the checks, `mbhb_gmm_search_cold_it21-56.npy` the cold MBH rows of the
live run, 36 iterations x 12 walkers x 20 sources).

Marks: **(agreed)** was decided with the user in conversation on 2026-12-18; **(my pick, seen)** is a choice of
mine that the user saw before saying "go on with the design"; **(my call)** is a choice of mine that is new in
this document. All can be changed.

## Why

The flow proposal works for EMRIs and fails for MBHBs. Measured on the live run `mbhb_gmm_search` (20 MBHBs,
12 walkers, sampled in the LISA frame, 432 cold rows per source):

- The current MBH setting (flow on 6 columns, Gaussian walk on the other 5) accepts 0.2-0.4% on the cold chain.
  Inside one mode the two blocks are correlated at 0.986-0.9997, so a proposal that moves one block with the
  other held is rejected whatever the flow looks like.
- The flow on all columns with one whitening per source was tried by the user and was extremely poor. With one
  whitening over several modes, each mode is 0.0002-0.007 of unit width in its thinnest latent direction
  (sources 5, 12, 14, 15, 16, 18, 19): the whitening no longer does its job, and the network is asked to carve
  slivers out of a unit cloud.
- One row far from the rest is enough to spoil a whitening: on sources 7, 9 and 13 dropping a single row out of
  432 shrinks the covariance volume by 4-5 nats.

## Goals

- The flow proposes all parameters of a source and is a sampler of its whole posterior, every mode included.
- Nothing in it knows the source type. It works from the trainer's buffer and handles periodic parameters.
- A source with one mode and no far rows gets exactly today's whitening.
- The move stays an exact Metropolis-Hastings move in every case, not only when modes are well separated.
- Blocks that keep `WhiteningTransform` (EMRI, SOBBH) run through unchanged code paths.

## Non-goals

- No mode label in the network's context, no maximum number of modes, no clustering fit.
- Modes that overlap in every single column are not separated. They stay one mode, as today.
- `FlowNUTSMove` with the new transform (it needs gradients and a mass matrix per mode).
- Reducing `num_prop_repeats`. That comes after the acceptance is measured.

## What would make this a failure even if it runs

- Single-mode sources get worse than with `WhiteningTransform`.
- A draw that leaves its mode is given the density of the mode it landed in (a biased sampler that looks fine).
- MBHB knowledge (sky lattice, frames, parameter names) ends up in Eryn.

## Constraints

- The live run imports the main checkouts of Eryn (`l2d-dev`) and lisa-analysis-tools (`gmm_search`) through
  editable installs. All code changes go in git worktrees on new branches. Tests must show they import the
  worktree (`eryn.__file__` under the worktree path). The live run's input folder
  `mojito_input/mbh_gmm_search/` is not edited.
- A live backend is never opened: byte-copy it (`cat src > copy`) and read the copy with
  `HDF5_USE_FILE_LOCKING=FALSE`.
- The transform runs on the CPU in float64 and travels as a pickle inside the weights snapshot and the
  checkpoint, so it holds only numpy and torch objects.
- One network evaluation per point for the density (plus the existing sum over periodic aliases).

## Approaches considered

| | Approach | Outcome |
|---|---|---|
| 1 | Flow on a subset of columns, Gaussian walk on the rest (current) | Measured: 0.2-0.4%. The blocks are 0.99 correlated. |
| 2 | Flow on all columns, one whitening per source | Tried by the user: extremely poor. Modes are slivers in the latent space. |
| 3 | Condition on (source, sky-lattice image), proposals inside the walker's image | Rejected by the user: specific to MBHBs, and not a sample of the full posterior. The fixed lattice also cuts connected structure on 3 of 20 sources. |
| 4 | One flow per source | Buffers and whitening are per source already; each flow would see the same slivers. |
| 5 | Mode mixture with a Gaussian-mixture clustering and a context slot per mode (July 2026, pruned) | Clustering under-resolved the modes and changed between windows; each mode had its own rows only. |
| 6 | **Mode-aware whitening, modes from empty gaps in each column** | **Picked by the user.** |

Approach 6 stands on the same ground as approach 5. What differs: the modes come from fixed cuts instead of a
fit, the network is shared by the modes of a source, and the density needs one network evaluation.

## Design

### The transform

A new class in `eryn/flows/torch/transforms.py`, exported by `eryn.flows` next to `WhiteningTransform`:
`MultimodalWhiteningTransform(ndim, periodic=None, trim=5.0, min_rows=None, min_side=12, periodic_cut="antimode",
periodic_in_cholesky=False)` (name and signature: **my call**). After `fit` it holds, per condition (source):

- the cut table: for each column an origin (periodic columns only) and the sorted cut positions, mostly empty;
- the modes: the occupied cells of those cuts, each with its own whitening map, weight and row count;
- a summary of the fit (modes, rows per mode, rows left out, columns cut), for the log.

Each mode's map is built by the existing single-map code of `WhiteningTransform` (circular shift, centring,
Cholesky, relative regularisation, alias offsets), so none of that is written twice (**my call**). The defaults
are those of `WhiteningTransform`. There is no `shared` argument: modes are always per source.

For any rows of a source the transform answers: which mode each row belongs to (or none), whether the row is
kept for the fit, and each mode's map, weight and alias offsets. `forward` sends each row through its own mode's
map. `inverse` needs the mode a latent point was drawn for and raises without it.

### Finding the modes (agreed)

Per source, on that source's buffer, one column at a time:

1. Sort the values. A periodic column is first opened in the middle of its widest empty arc.
2. Take the widest gap that leaves `min_side` rows on both sides. Search both sides first, then cut in the middle
   of the gap if it is wider than `trim` times the standard deviation of the wider of the two clumps next to it.
   Searching the sides first matters: comparing the gap with everything on either side hides three or more modes
   in one column.
3. The cuts of all columns define cells. A cell with at least `min_rows` rows is a mode.

Reference implementation: `gf_dev/mode_whitening/gap_modes.py` (40 lines of numpy).

The label of any point is read from the cut table: compare each cut column with its cut positions and look the
cell up. It is a fixed function of the point. Cells are not bounded by the rows that defined them: a far point
inside a mode's cell belongs to that mode and gets that mode's (tiny) density.

Additions to what was discussed (**my calls**):

- **Two sizes instead of one.** `min_side` (default 12) is the smallest group a cut may split off; `min_rows`
  (default `10 * ndim`, 110 for MBHBs) is the smallest cell that becomes a mode. A cell below `min_rows` has no
  mode: its rows are left out of the fit and a point there has zero proposal density.
- **Far rows inside a mode.** Rows farther than `trim` robust spreads (1.4826 times the median absolute
  deviation) from the mode's median in any column are left out of the mean, covariance, weight and training
  rows. They stay in the mode's cell. Evidence and its limits are below.
- **A source always has a mode.** If no cell reaches `min_rows` (a young buffer), all rows of the source form one
  mode with nothing left out, which is today's `WhiteningTransform`. A source never seen in `fit` raises, as today.
- **Weights.** A mode's weight is its share of the source's rows that are kept.

### What the trainer feeds it, and what the defaults give

In the run `mbhb_gmm_search` the buffer of a source is not a set of independent draws. It is 12 walker tracks,
one snapshot every 5 repeats (`flow_buffer_thin`), flattened. From the run log:

- The trainer is fed from the burn-in on: 5 repeats, so 12 rows per source per iteration. `min_train_samples`
  2000 counts all sources together, so the first fit comes about 9 iterations in, on about 110 rows per source.
- The flow is first used when the tune stage starts (iteration 21), on about 250 rows per source, all from the
  burn-in, where walkers still drift.
- In the tune stage an iteration adds 120 rows per source at 50 repeats and 240 at 100. The ring buffer of 6000
  rows is full 25 to 50 iterations later.

`min_rows` and `min_side` count buffer rows, not independent samples: 110 rows are 5 to 10 walker-iterations of
correlated snapshots, which is thin for a covariance in 11 dimensions. Both defaults are to be set on a real
buffer (below), not taken from this document.

**Single modes are not cut on such rows** (`check_feed.py`; 12 simulated tracks of one mode, 400 trials per
case, Gaussian and heavy-tailed steps). The walker correlation over one iteration measured on the chain is
0.1-0.45, which is 0.90-0.96 from one snapshot to the next for a track of that kind.

| Correlation between snapshots | Columns with a false cut, at 240 / 480 / 1200 / 2400 / 6000 rows |
|---|---|
| 0, 0.9, 0.96, 0.99 | none in any case |
| 0.999 (walkers nearly frozen) | 4-6.5% / 1.3-1.5% / none / none / none |

This is a model of the feed, not the feed: stationary tracks, no burn-in drift, smallest case 240 rows. The real
buffer is not on disk (the checkpoint holds weights and transform, the chain one snapshot per iteration). The
first implementation step dumps one real buffer and runs the rule on it.

**Modes per source.** Cells found on the saved rows (`trim` 5, `min_side` 12), and what `min_rows` 110 makes of
them. The saved window has 432 rows per source; the last column scales the cell shares to the full buffer of
6000 rows, which is an extrapolation.

| Source | Rows per cell (of 432) | Modes at 432 rows (rows left out) | Modes at 6000 rows |
|---|---|---|---|
| 0, 1, 2, 4, 6, 7, 9, 10, 13 | 432 | 1 | 1 |
| 3 | 410 / 22 | 1 (5%) | 2 |
| 5 | 351 / 81 | 1 (19%) | 2 |
| 8 | 417 / 15 | 1 (3%) | 2 |
| 11 | 402 / 30 | 1 (7%) | 2 |
| 12 | 159 / 139 / 73 / 61 | 2 (31%) | 4 |
| 14 | 296 / 136 | 2 | 2 |
| 15 | 231 / 201 | 2 | 2 |
| 16 | 143 / 132 / 86 / 71 | 2 (36%) | 4 |
| 17 | 395 / 37 | 1 (9%) | 2 |
| 18 | 143 / 138 / 79 / 70 / 1 / 1 | 2 (35%) | 4 |
| 19 | 249 / 153 / 25 / 5 | 2 (7%) | 3 |

So on a young buffer the small modes have no map yet and their walkers get no flow proposal; they come in as
the buffer fills.

**Far rows.** Applied to every cell of at least 40 rows in the saved window, the rule drops 51 of 8504 rows
(0.6%). Most modes lose 0 to 3 rows and their covariance volume changes by 0.1 to 8 nats. The worst case is one
mode of source 16, which loses 11 of 71 rows: 7 of them are a second sky position, too few to be cut off, the
rest are outliers in distance. Not shown: that every dropped row is a walker in transit. The share left out is
logged per mode; a large share means a small mode the cuts cannot resolve, or heavy tails.

### Density and draws (agreed in outline; rule 2 and the wording are mine)

For a source `c` and a point `x` with mode `m = label(x)`:

    log q(x | c) = log w_m + log q_net(T_m(x) | context of c) + log |det T_m|

with `T_m` the whitening of mode `m` and the periodic alias sum taken with mode `m`'s offsets, as today. A point
whose cell has no mode has `log q = -inf`.

A draw: pick a mode `m` with probability `w_m`, draw `z` from the network, map it out with mode `m`'s whitening.
Its density is the formula above evaluated at the point. Rules that keep the move exact:

1. A draw from mode `m` whose label is not `m` is **void**. It is never relabelled. `sample_and_log_prob`
   reports `NaN` as its log density (**my call**: `NaN` is the contract `ConditionalFlowMove` documents for a
   rejection).
2. A proposed point never carries `-inf`. The factor is `log q(old) - log q(new)`, so a proposed point with
   `log q = -inf` would give `+inf` and be accepted always. A draw that lands in a cell without a mode is void
   like any other: `sample_and_log_prob` returns finite values or `NaN`, nothing else.
3. Both terms of the Hastings factor come from the same formula, weights included.
4. A current point with `log q = -inf` is not moved by the flow (factor `-inf`). Other moves move it.
5. Cuts, weights and maps ship in the same snapshot as the network. This is already true: the transform object
   is part of the snapshot.

Why this is exact: with rule 1 a point can only be reached through the mode its label names, so the proposal has
density `w_label(x) q(x | label(x))` on valid draws and a point mass on "stay" otherwise. That density need not
integrate to one for the Metropolis-Hastings ratio to hold.

Checked in the code: both places that accept or reject a flow proposal compare `factors + ...` with
`log(uniform)`, so a `NaN` or `-inf` factor rejects and a `+inf` factor accepts (hence rule 2). They are
`ResidualAddOneRemoveOneMove._propose_step` (`addremovemove.py:823`, inherited by `TDMBHSpecialMove`) and
`MHMove.propose` (`eryn/moves/mh.py:173`).

A void draw still costs a prior and a likelihood evaluation, because the outer move evaluates every proposal
inside the prior. Left as it is unless the void fraction turns out large.

`sample(n)` redraws void draws, so it returns `n` points from the normalised density; this is the sample of the
full posterior, and what the corner diagnostics plot.

### Training (my pick, seen: one network for all modes of a source)

Kept rows are whitened with their mode's map and train the one network under the source's context, as today.
Rows without a mode and far rows are left out. The temporal validation split stays per source, in buffer order.
Nothing in the network is indexed by mode, so a mode appearing or disappearing at a refit changes only the table.

### Where the code goes

Eryn (worktree `Eryn/.claude/worktrees/mode-whitening`, branch `feat-mode-whitening` off `l2d-dev`):

- `flows/torch/transforms.py`: the new class and the gap rule.
- `flows/torch/flows.py`, `ZukoFlow`: `log_prob`, `sample_and_log_prob`, `sample` and `fit` take a branch for a
  transform that declares modes, found by duck typing as `periodic_alias_offsets` is today (**my call**: an
  explicit branch in the flow, not hidden inside `forward`/`inverse`, because the exactness rules live there).
  `log_prob` groups the rows by label and sends each group through the existing single-map path. For any other
  transform the code path is the one of today. `log_prob_and_grad` raises `NotImplementedError` for this transform.
- **The trap in `sample_and_log_prob`.** `periodic_aliases` defaults to 1 and MBHBs have three periodic columns,
  so production takes the branch that returns `self.log_prob(x)` for the drawn points. In the mode branch that
  call reads the label of the landing point, which is exactly the forbidden relabelling, and returns `-inf` for
  a landing point without a mode, which is the always-accepted case of rule 2. The void check (label of the
  draw against the mode it was drawn from) comes first, and void draws get `NaN`.
- `flows/__init__.py`: export (in `__all__` and in the lazily imported torch names, where the YAML builder
  looks classes up).
- Unchanged: `moves/flow.py`, `flows/executors.py`, `flows/conditioning.py`, `flows/diagnostics.py`.

lisa-analysis-tools (worktree `.claude/worktrees/mode-whitening`, branch `feat-mode-whitening` off `gmm_search`):

- A new run folder `mojito_input/mbh_mode_whitening/`, a copy of `mbh_gmm_search/` with, in `blocks/mbh.yaml`:
  `flow.parameters: null`, `flow.gaussian: null`,
  `flow.data_transform: {class: MultimodalWhiteningTransform, kwargs: {periodic_in_cholesky: true}}` (`shared`
  dropped: the builder passes the YAML arguments on as they are), and `'moves[-1].adapt_cov': false` removed
  from `stages.pe.attributes` (that attribute does not exist on `ConditionalFlowMove` and the stage setter
  raises on a missing attribute).
- The YAML builder (`make_flow_move`) needs no change: it fills `ndim` and `periodic` for any transform class
  found in `eryn.flows`.
- **Logging, all from the outer move** (`addremovemove.py`), once per iteration. No line of an Eryn logger is in
  the run log today, and the trainer is another process, so nothing is logged from Eryn. Per source, on the cold
  chain: the share of walkers without a mode (factor `-inf`), and the acceptance of the flow move among the
  others. Per temperature: the share of void draws (factor `NaN`). When the flow move has loaded new weights:
  the fit summary read off `move.flow.data_transform`. None of this is logged today (the line in
  `_propose_step` is commented out), and the per-source acceptance is the number this work is judged by.

## How it is checked

Eryn unit tests (CPU, seconds):

1. Gap rule: four modes a quarter turn apart on a circle give four clumps; a single clump (normal, Student-t
   with 3 degrees of freedom, uniform, lognormal) gives no cut; two equal Gaussians are one clump at 6 sigma and
   two at 20; a mode sitting on the wrap of a periodic column is not torn; twelve correlated walker tracks of one
   mode (correlation 0.96 between snapshots, 240 and 6000 rows) give no cut.
2. One mode and nothing left out: `forward`, `inverse`, the log-determinant and the alias offsets equal those of
   `WhiteningTransform` fitted on the same rows.
3. Far rows do not move a mode's mean and covariance.
4. Density, on a toy with two modes and a third clump below `min_rows`, a periodic column, `periodic_aliases` 1
   and one mode close to a cut, with and without `base_scale`: the density integrates to one minus the void
   fraction; `sample_and_log_prob` returns `log_prob` of its points on valid draws and `NaN` on void ones, never
   an infinity; a draw is void exactly when its label differs from the mode it was drawn from, the small clump's
   cell included; `log_prob` is `-inf` in the small clump's cell.
5. Exactness, same ingredients as test 4: an ensemble sampler with the flow move and an ordinary move (which
   reaches the small clump) on a three-dimensional target, with a deliberately poor flow, recovers the share and
   the moments of each mode and of the small clump. The same test must fail when void draws are relabelled, when
   the weights are dropped from the factor, and when a void draw reports `-inf`.
6. Pickle round trip of a fitted transform; a refit that changes the number of modes through `InlineExecutor`.
7. The saved rows reproduce the table of modes above, cells and modes at `min_rows` 110.

The measurement that decides success is the per-source cold-chain acceptance of the flow move on the 20-source
data set:

- **Control:** sources 0, 2, 4 and 10 have one mode and no far rows in the saved window, so there the new
  transform equals `WhiteningTransform`. If they are near zero too, something other than modes limits the flow
  (first suspect: the training feed) and this design is not the fix. Stop and diagnose before tuning anything.
  For scale: the only number on record is 0.095 on one single-mode source in the July harness, on other data.
- **Target:** on the sources with several modes, the acceptance among walkers that have a mode reaches the level
  of the control sources, and the share of walkers without a mode goes to a few percent. Both are read once the
  buffer is full (25 to 50 tune iterations). Before that the small modes have no map and the raw acceptance of
  those sources is low by construction.

The control number needs none of the new code: on those four sources the new transform is today's whitening on
all columns, so the logging lines and the all-columns YAML with `WhiteningTransform` are enough. It is the
number nobody has on record for this run, and it can be measured before the transform is built or alongside.

How to get these numbers cheaply (a short run on a spare card, or the offline scorer in
`scripts/diagnostics/flow_proposal_harness/` if it still works on a run built from YAML) is the first thing the
plan has to settle.

## Known limits and open points

- **No acceptance has been measured.** Everything above is geometry of the chain.
- **Shared network.** It assumes the modes of a source look alike after their own whitening. No difference is
  visible at 130-300 rows per mode; that test is weak. If the acceptance shows a gap between sources with one
  and with several modes, the mode label in the context is the next thing to try, not before.
- **Hot chains.** Their draws are widened by `beta ** -0.5` and will leave their cell more often. That costs
  likelihood evaluations on rejected draws, not exactness. The void fraction per temperature is logged to see it.
- **Hidden gaps.** A gap covered by a third, broad mode in the same column is not seen. Repeating the search
  inside each cell fixes it; not built until it shows up.
- **Small modes** come and go between refits. Between two halves of the saved window the cells differ on 3 of 20
  sources (3, 8, 19; cells of 5 to 25 rows, measured before `min_rows`). Walkers in a mode without a map get no
  flow proposal in the meantime.
- **Nearly frozen walkers on a young buffer** are cut into pieces (table above). Those pieces rarely reach
  `min_rows`, so the cost is rows left out until the buffer grows.
- **The threshold.** With `trim` 5 two equal Gaussian modes are split from about 12 sigma apart; between 4 and
  12 sigma they are one mode with two lumps for the network.

## Left to the builder

Method names of the mode protocol, log levels and line formats, whether the per-mode loop is vectorised, the
launcher that makes tests import the worktree.

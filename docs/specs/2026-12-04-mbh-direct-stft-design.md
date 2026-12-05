# Direct STFT templates from sparse tracks (MBHBs first): design

- **Status:** accepted by the controller on 2026-12-04 ("GO"), with these rulings: default `tol = 1e-4`
  (per-segment relative L2 against dense over the kept bins; a constructor argument everywhere, the user's to
  change, the measured error printed next to it in every table); the generic core is its own package
  `src/lisatools/direct_stft/` (`tracks.py`, `plan.py`, `stft.py`), a sibling of `lisatools.reftemplate`, of
  which it only imports `SegmentGrid` / `segment_grid` (nothing under `reftemplate/` is edited); the dense
  baseline is timed both as shipped and with one batched FFT; "no Python loop over rows, families, segments or
  cells" is a requirement checked by every reviewer of a hot-path task, and the benchmark prints the count of
  host steps it took (FFT lengths, tree levels, check rounds).
- **Branch / worktree:** `feat-mbh-direct-stft`, `.claude/worktrees/mbh-direct-stft` (from the trunk at `3bd72e9c`).
- **Evidence:** `scripts/mbh/direct_stft_spike.py` and the tables in `scripts/mbh/direct_stft_out/` (CPU, NumPy,
  three systems, three grids); Cornish, arXiv:2609.28316, Sec. II.5 and II.6.
- **Plan:** `docs/superpowers/plans/2026-12-04-mbh-direct-stft.md`.

---

## 1. Intent

Today an on-the-fly MBHB template in the STFT domain is built by evaluating every sub-source's splines at every
data sample, summing, windowing and Fourier transforming every segment ("dense"). The tracks are slow almost
everywhere, so most of those evaluations are redundant. This work builds the same STFT pixels from far fewer
evaluations: over a stretch of a segment where a track is narrow-band, it is heterodyned to an integer bin,
sampled every D-th sample (D a divisor of `nperseg`) and transformed with an FFT of length `nperseg / D`, whose
outputs are the segment's own bins around the heterodyne bin. Where a track is not narrow-band (merger, onset),
the samples are taken at full cadence, as the dense construction does. The purpose is a clean, batched,
array-module implementation that can be **timed on a GPU** against the dense template.

## 2. Goals, non-goals

Goals
- A source-agnostic builder: tracks (piecewise cubics on knots) + `SegmentGrid` + one tolerance -> template
  `(R, nch, NT, NF)` on the data grid. Thin MBHB adapter over `OnFlyTracks`; usable alone and as `fallback=`.
- Any `SegmentGrid` (arbitrary segment starts, window, band): segments are treated one by one, nothing assumes
  that they are contiguous.
- Equal to the dense template to the tolerance on every segment, with full cadence as the safe end of every
  decision; `tol=0` IS the dense construction.
- A row's result does not depend on its batch companions (bitwise on the CPU).
- `xp` code only (NumPy / CuPy), hot path batched; a benchmark script with `--backend`.

Non-goals (this round)
- Native C++/CUDA or JAX versions; single precision; WDM output; the lookup-table construction of the paper.
- Sharing spline evaluations between overlapping segments (the "unique" column of the prototype: a further
  factor 2 to 3 on hop-N/4 grids); noted as the first optimisation to try after the GPU numbers.
- Changing the dense path, `SegmentGrid.place` (contiguous only today) or any GB code.

## 3. What exists (verified in the code)

- `OnFlyTracks.output` (`TDTDIOutput`): per sub-source (row `b * num_modes + m`) knots `x (S, n)`, a spline of
  `[Re c; Im c]` (`tdi_envelope_spl`) and one of `phase_ref`; real channel `Re[c exp(-1j phase_ref)]`. The
  splines are `gpubackendtools.interpolate.CubicSplineInterpolant` (not-a-knot); their coefficients `.x .y .c1
  .c2 .c3` are public. In the STFT domain two "zero anchors" are added one data sample outside the first and
  last knot (envelope 0, phase repeated); beyond them the spline call returns 0. Rows shorter than the longest
  one are left-padded with zero-envelope knots.
- Dense path: `evaluate_tdi_tracks` (all samples) -> `build_common_grid` -> `stft` (`dt * rfft(tukey * x)`,
  Python loop over rows) -> local template; the MBHB adapter puts it on the data grid with `grid.place`.
- `SegmentGrid` (host NumPy): `t0, dt, start (NT,), nperseg, window, bin_lo, num_freqs`, `transform`, `place`.
- A fallback of `HeterodynedTemplate` is `fallback(*params, **kwargs) -> (template (B, nch, NT, NF),
  start_freqs (B,), start_times (B,))` on one fixed grid; `_check_same_grid` compares `segment_grid(fallback)`.

## 4. Approaches

**A. The paper's method as it is.** Each carrier's whole time axis is cut into overlapping intervals with
complementary tapers, each heterodyned and sampled at its local bandwidth; the FFTs are projected on the Meyer
packets; one summed full-cadence "endpoint" FFT per channel covers merger and ringdown, placed by a
track-dependent rule. Good: few knobs, one endpoint. Not usable as it is: Meyer packets are compact in
frequency, an STFT segment is compact in time, so there is no cheap projection of an interval's FFT on a
segment that does not share its duration; and the endpoint rule is tuned by hand per source, with no check.

**B. The prototype: per segment, adaptive cells + full-cadence buffer + a-posteriori check.** Cells are found
by recursive bisection on a cost, each with its own band and D; a check on the outer bins doubles the band of a
cell that was planned too narrow. Measured: 1e-4 to 1e-5 on the worst segment at 2.5 to 10 % of the dense
evaluations on all three grids. Weak points: Python recursion per (family, segment) with hundreds to thousands
of scalar cost evaluations, which cannot stay on a device; the check is a heuristic.

**C. Decimate only on inspiral-only segments, dense elsewhere.** One cell per (family, segment); a segment that
holds an edge of the track or fails the check is done at full cadence. Simplest, two kinds of work only. From
the prototype's tables ("1 cell + refine"): about 11 % of the dense evaluations on 1-day segments, and no gain
at all on 7-day segments where the two live segments hold the onset and the merger.

**Chosen: B's mathematics with a planner that is a batched array computation, and C as its depth-0 case.**
The cells of a segment are the nodes of a dyadic tree (depth 0 = the whole segment = approach C). The cost of
every node is computed at once for all (row, family, segment); the best partition is a bottom-up pass over the
levels (this is the prototype's "exhaustive" planner, which gave the same plan as the greedy one where it was
tried); neighbours are kept within a factor two in length. `max_depth=0` gives C, so the two can be timed
against each other on the GPU with one knob. Built in that order: C end to end first, then the partition.

## 5. Design

### 5.1 Mathematics (unchanged from the prototype)

Component `s` has `z_s = c_s exp(-1j phi_s)` and the real channel is `sum_s Re z_s`. Because `Re z = Re conj z`,
each component is replaced by the one of `z, conj z` at positive frequency; components of a row that share a
track (a mode and its negative-m partner) are summed into a *family* `zt_F`. For a cell = (row, family,
segment, samples `[a, e)`, crossfade half-widths `h_l, h_r`, decimation D, centre bin `j_c`) with weight
`q = window * crossfade` (crossfades of neighbouring cells add to one exactly):

    u[k'] = q[D k'] zt_F(t_{D k'}) exp(-2 pi i j_c D k' / N),   Z[j_c + m] = dt D fft(u)[m],   M = N / D

`Z[j] / 2` goes to bin `j` and `conj(Z[j]) / 2` to bin `-j` (mod N, kept inside the grid's band). A cell with
D = 1 adds `q * Re zt_F` to one real buffer per (row, segment), transformed once per channel with
`grid.transform`. The only error of a decimated cell is the alias of what lies outside its M bins.

### 5.2 Pieces and interfaces (names are proposals)

`src/lisatools/direct_stft/tracks.py`
- `CubicTracks`: K components as piecewise cubics: `knots (K, n)`, envelope coefficients `(K, nch, n)` complex
  x4, phase coefficients `(K, n)` x4, `row (K,)`, `family (K,)`, `num_rows`. Arrays live on `xp`.
  `cubic_tracks(knots, envelope, phase, row, family)` fits not-a-knot splines to node values (tests, other
  sources); adapters that already hold splines pass their coefficients, so the direct and the dense template
  use the very same interpolant.
- `evaluate(tracks, component, t)`: flat evaluation (one searchsorted over all components, gather, Horner).
- `knot_summary(tracks)`: per family, at the knots: frequency range (carrier derivative + envelope rotation),
  `|c|`, `|dc/dt|`, the span where the envelope is non-zero; and range-min/max tables over knots.

`src/lisatools/direct_stft/plan.py`
- `window_margin(window, tol)`, `crossfade(tol)`: leakage half-widths, computed once per (grid, tol), cached.
- `decimation_ladder(nperseg)`: the usable divisors (thinned to a geometric set to limit the number of FFT
  lengths). **Every `nperseg` is accepted**; the gain needs divisors (17280 has 64, a power of two has all the
  dyadic ones, a prime has none: then every cell is full cadence, the result is the dense one, and a warning
  says so once).
- `plan(summary, grid, tol, max_depth, ...) -> CellTable`: flat arrays `row, family, segment, a, e, h_l, h_r,
  D, j_c` on `xp`. Rules: band = frequency range over the cell and its crossfades + envelope term + leakage
  margin; a cell that holds an end of the track where the envelope is not below `tol` of its size, or whose
  band needs D = 1, or that is cheaper so, is full cadence; cells wholly outside the band are dropped.

`src/lisatools/direct_stft/stft.py`
- `direct_stft(tracks, grid, tol=1e-4, *, max_depth=None, batch_size=None, stats=None) -> (R, nch, NT, NF)`:
  plan; transform the decimated cells **grouped by FFT length** (one batched evaluation, one batched FFT, one
  accumulation per length); check; redo the failed cells with twice the band or at full cadence (at most
  `log2(N)` rounds, each batched); full-cadence buffers, one batched `rfft`; accumulate.
- `dense_stft(tracks, grid)`: every sample, same code path as D = 1 (the reference for tests and benchmark).
- `stats`: evaluations, FFT points per length, cells, redone, full-cadence segments, seconds per stage.

`src/lisatools/sources/bbh/direct_stft.py`
- `MBHDirectSTFT(waveform, tol=1e-4, *, overlap=1, window=None, **knobs)`: `__call__(*params, **kwargs)` =
  `build_tdi_tracks` -> `CubicTracks` from the coefficients of `output.tdi_envelope_spl` / `phase_ref_spl`
  (anchors included), families = a mode and its partner -> `direct_stft` -> `(template, start_freqs = bin_lo /
  duration, start_times = grid.t0)`. It forwards the attributes `segment_grid` reads, so `_check_same_grid`
  accepts it as `fallback=` of `mbh_heterodyned_template`. Nothing else is MBHB-specific.

### 5.3 How the tolerance is met: what is exact, what is a heuristic

- **Exact (to rounding):** the partition (cells sum to the windowed segment); a D = 1 cell (same interpolant,
  same samples, same `dt * rfft(window * x)` as the dense path); the fold of `conj`; `tol = 0`.
- **Heuristic:** the a-priori band (unreliable near merger and ringdown) and the a-posteriori check (energy in
  a cell's outer eighth of bins against `tol^2` times the segment's energy shared over its cells). The check
  sees a spectrum that has not decayed at the band edge; it cannot see out-of-band content that aliases to the
  middle of the band. There is **no proven bound** on a decimated cell, and I do not think a useful one exists
  for cubic-spline tracks. What stands in for it: every doubtful decision goes to full cadence; the constants
  of the check are calibrated so that the nine prototype cases and the synthetic ones meet `tol` per segment;
  the tests and the benchmark print the measured error next to `tol`; `dense_stft` is one call away.
- The stated accuracy: relative L2 difference from the dense template, per segment, over channels and kept
  bins. Segments whose in-band content is only the leakage tail of an out-of-band track are held to the
  tolerance relative to that track's full energy, not to the tail's.

### 5.4 What makes it GPU-friendly, and what stays on the host

- No Python loop over rows, families, segments or cells: the planner is level-by-level array work on
  `(triples, 2^level)` arrays; evaluation is one flat gather + Horner + one complex exponential per FFT length
  group (the heterodyne is folded into that exponential); FFTs are batched per length; accumulation is one
  indexed add per group.
- Host steps that remain: a loop over the distinct FFT lengths (about 5 to 15), over the tree levels (8 to 11)
  and over check rounds (rarely more than 3); array sizes read back as scalars to allocate; the grid's window
  and leakage constants are prepared on the host once per (grid, tol) and moved to the device once.
- The calls that differ between NumPy and CuPy (indexed accumulation is the one known) sit in one helper.
- Memory is bounded by `batch_size` rows at a time; rows never interact, so chunking cannot change a result.

## 6. Validation

Dense against direct: relative L2 per segment and overall, `sqrt(<d|d>)` next to `sqrt(<h|h>)` (noise shape
`lisa_psd_x`), cost counters, CPU wall time labelled as such; the prototype's three systems and three grids
from the cached knots (light); synthetic tracks with a merger-like feature for the unit tests (a lighter
system, a null of the envelope crossed during slow inspiral, rows of different length in both orders, an
awkward `nperseg`); one phentax test through the production path with its zero anchors (heavy: written, run
only with the slot). The GPU: a box-gate test and the benchmark script, neither run here.

## 7. What I am not sure about

1. **The vectorised planner against the prototype's bisection.** Same cost model, but the band of a tree node
   is taken over the node and both neighbours (simpler, wider), and the "exhaustive" plan was compared with the
   greedy one on one table only. Gate in the plan: on the nine cached cases, evaluations within 1.5 times the
   prototype's at the same measured accuracy; otherwise I report before going on.
2. **The check is a heuristic** (5.3). Calibrated, not proven. A source with a second, well-separated spectral
   component inside one family would defeat it; families are built so that this does not happen for MBHBs.
3. **The cached knots are not the production tracks**: they were made in the TD domain (no zero anchors) and
   before the trunk's batch fix. The anchors turn every track end into a one-sample step, which must go to
   full cadence; covered by the edge rule and by a synthetic test, confirmed only by the heavy run.
4. **CuPy parity cannot be run here.** Kept clean by construction (no `np.` in the hot modules, checked by a
   test); the first run on the box may still find an unsupported call.
5. **The gain may be small or negative on a GPU**: the dense path is already cheap there, and the direct path
   adds a planner and gathers. That is the question the benchmark answers; the production dense path loops
   over rows in its FFT (`fft_batch_size=1`), so the benchmark times it as it is and with one batched FFT.
6. **Plan jitter**: the plan is discrete, so the error (not the template) jumps at the `tol` level when it
   changes; a sampler sees likelihood steps of that size. Inherent to the method.
7. **End-to-end batch independence** also needs the trunk's fix of the on-the-fly tracks; this work guarantees
   it from the tracks onward.
8. **Sharp windows** (Tukey 0.01: leakage margin 624 bins at 1e-4, against 102 for Tukey 0.1 and 17 for Hann)
   leave little to gain on 1-day segments; nothing in the design changes that.
9. **Sample times**: the dense path forms them as `left_edge + i * dt`, the direct one as `t0 + (start + n) *
   dt`; they can differ by one unit of rounding of a time near 1e8 s (about 1e-8 s, 5e-9 rad at 0.05 Hz). Far
   below any tolerance of interest, but it means "D = 1 equals dense" holds to about 1e-8, not 1e-15, against
   the production path (it holds to rounding against `dense_stft`).

## 7b. What changed while building (Tasks 1 to 4, 2026-12-05)

- **Modules.** The core has four files: `tracks.py`, `margins.py` (the per-(grid, tol) constants: window
  margin, crossfade, decimation ladder), `plan.py` (`CellTable`, `plan_cells`, `escalate`), `stft.py`
  (`transform_cells`, `dense_stft`, `direct_stft`).
- **The span of a track is where its interpolant is non-zero**, not where its knot values are: a not-a-knot
  spline rings around a jump (about 0.27 per knot) into the zero padding, and the dense template contains
  that ringing. Cells in the ringing, and cells near a *hard edge* (an end of the track whose envelope is
  above `tol` of the cell's largest: in production every track end, because of the zero anchors), are at
  full cadence. How far inside the track that zone reaches is a heuristic scaled from the measured reach
  outside.
- **A cell that needs more than half the segment's bins is at full cadence** (no D = 2 cells): the merger.
- **The accuracy is over the kept bins**: the check compares a cell's outer eighth with a share of `tol^2`
  times the pair's energy on the kept bins after the conjugate fold. The one exemption: a track wholly
  outside the grid's band by more than its leakage margin is not computed (its tail into the band is below
  `tol` of its own norm on that segment).
- **`KAPPA = 0.02` is calibrated, not a bound.** It was lowered three times (10, 0.15, 0.1, 0.03, 0.02), each
  time after a reviewer found a case above `tol`. The reason is understood: what aliases is everything outside
  a cell's M bins, and for a spectrum that is flat beyond the edge that is `8 (D - 1)` times the outer eighth,
  so a cell with a flat floor just under the threshold can be off by up to `sqrt(8 KAPPA (D - 1))` times its
  share of `tol` (1.1 at D = 8, 3.6 at D = 80). Steep tails (window leakage, the usual case) are far below
  that. Measured at 0.03 on shifted runs of the three cached systems on three grids: worst segment 0.29 `tol`
  at 1e-4, 0.43 at 1e-5. **Open:** a check that estimates the tail's decay from two bands, instead of one
  band and a constant, would rest on a stated assumption rather than on calibration; not built.
- **`TOL_FLOOR = 1e-6`**: below it `direct_stft` is the dense construction (the heuristics are calibrated for
  1e-6 to 1e-2; the spline tracks' own spectral tail sits near 1e-7).
- **A systematic waste to remove in the partition task**: the plan's margin holds leakage at `tol`, the check
  asks the outer eighth for much less, so on Tukey grids every inspiral cell is transformed twice (inspiral
  cost 5 % of dense at 1e-4, 12 % at 1e-5). The margin should be matched to `KAPPA`.
- **Memory**: about 365 B per member-sample pair at full cadence; one row of 50 one-day segments at full
  cadence is 2.5 GB. The batch knob must bound member-sample pairs and buffers, not rows.

## 8. Left to the builder

Constants of the check and of the ladder thinning; the layout of the range tables; how `stats` is printed.

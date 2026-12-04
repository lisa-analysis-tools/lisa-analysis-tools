# Direct STFT templates from sparse tracks: implementation plan

Design: `docs/specs/2026-12-04-mbh-direct-stft-design.md`. Prototype: `scripts/mbh/direct_stft_spike.py`.

**Rules for every task.** Work only in the worktree `.claude/worktrees/mbh-direct-stft`; interpreter
`.claude/pyoverlay/py`; one test file per pytest process (`.claude/pyoverlay/py -m pytest tests/<file> -q`),
never `pytest tests`; no process that builds a phentax / JAX / FEW waveform; scratch files in
`/Users/alessandrosantini/.claude/jobs/c75107a3/tmp/direct_stft/`; no native code; no GB code. Implementers and
reviewers do not run state-changing git: the lead commits after the review. Each task: tests first, then code,
then a fresh reviewer (spec compliance and quality). Hot modules (`lisatools.direct_stft.tracks`, `.plan`,
`.stft`) use `xp` only: no `np.` on array data, no Python loop over rows, families, segments or cells.
Tests are `unittest.TestCase` classes, as in `tests/test_reftemplate_*.py`.

**Porting inventory (user, 2026-12-04).** `docs/direct_stft/porting.md` lists every piece of array-library
code this work adds: file and function, when it runs, what it does, what keeps it slow or host-bound, the
native target (CUDA kernel with CPU mirror; JAX counterpart), the existing kernel it resembles, a priority.
Every task that adds or changes such code adds or updates its rows (and the "host steps" section) in the same
commit; the reviewer checks the rows against the code. Task 9 verifies the "resembles" column against the
named native sources and repeats the table in the final report.

## Task 1: tracks container, flat evaluation, dense reference

Files: `src/lisatools/direct_stft/__init__.py` (package docstring; the public names are re-exported as the
tasks add them), `src/lisatools/direct_stft/tracks.py`, `tests/_direct_stft_synthetic.py`,
`tests/test_direct_stft_tracks.py`.

- `CubicTracks` (frozen dataclass): `knots (K, n)`, `envelope` = 4 arrays `(K, nch, n)` complex128 (value and
  the three polynomial coefficients per interval), `phase` = 4 arrays `(K, n)` float64, `row (K,)`, `family
  (K,)` int, `num_rows`; property `xp`. Component k is `z = c(t) exp(-1j phi(t))`, zero outside its knots.
- `cubic_tracks(knots, envelope, phase, row, family, num_rows=None, xp=None)`: not-a-knot fit of node values
  through `gpubackendtools.interpolate.CubicSplineInterpolant` on the CPU backend, coefficients moved to `xp`.
- `evaluate(tracks, component, t) -> (c (M, nch) complex, phi (M,))` for flat `component (M,)`, `t (M,)`: one
  `searchsorted` over all components (knots offset per component), gather, Horner. Zero envelope outside.
- `knot_summary(tracks) -> KnotSummary`: per component the sign (which of `z, conj z` is at positive
  frequency: from the median carrier derivative), per family at the knots `nu_lo, nu_hi` [Hz] (carrier
  derivative + envelope rotation where `|c| > 1e-3 max|c|`), `amp = max |c|`, `damp = max |dc/dt|`, the active
  span (first and last knot with non-zero envelope), and range-min / range-max tables with
  `range_min(table, i0, i1)` (two gathers per query).
- Synthetic fixtures (`tests/_direct_stft_synthetic.py`, NumPy only): `merger_tracks(...)`: per row a chirp
  `f(t) ~ (tc - t)^(-3/8)` saturating at a ringdown frequency, envelope rising to a peak and decaying over a
  few samples, 2 families x 2 members (one at negative frequency) x 3 channels with slow modulations, optional
  onset ramp, optional sign change of one channel's envelope during the inspiral ("null"), rows of different
  duration; `grids(...)`: contiguous Tukey, long-segment Tukey, Hann with hop N/4 (`SegmentGrid` built
  directly); `dense_by_scipy(tracks_nodes, grid)`: independent reference with `scipy.interpolate.CubicSpline`.
- Tests: `evaluate` equals scipy's not-a-knot spline to 1e-12 at random times incl. knots and outside the span;
  flat evaluation of two components does not mix them; `knot_summary` frequencies equal the analytic chirp at
  the knots to 1e-6 relative; signs and families as built; range tables equal brute force.

## Task 2: margins and decimation ladder

Files: `src/lisatools/direct_stft/plan.py` (first part), `tests/test_direct_stft_plan.py`.

- `window_margin(window, tol)` and `design_crossfade(tol) -> (g, table)` as in the prototype (host NumPy /
  SciPy, cached per `(window bytes hash, tol)`), `crossfade(table, u, xp)`.
- `decimation_ladder(nperseg, min_length=16, ratio=1.4) -> (D (L,), M (L,))` host ints, D descending from the
  largest usable divisor to 1, thinned so that consecutive `M` differ by at least `ratio`; `pick(ladder,
  need)`: the largest D with `M >= need` (xp array in, xp array out); one `warnings.warn` when no D > 1 exists.
- Tests: the prototype's numbers (`K_win` 102 / 624 / 17 for Tukey 0.1 / Tukey 0.01 / Hann at 1e-4 on 17280
  samples, `g` 2.66); complementary crossfades add to one to 1e-15; ladders of 17280, 4096, 17291 (prime: only
  D = 1, warning), `pick` on arrays.

## Task 3: executor on a given cell table

Files: `src/lisatools/direct_stft/stft.py`, `tests/test_direct_stft_executor.py`.

- `CellTable` (dataclass of flat `xp` arrays): `row, family, segment, a, e, h_l, h_r, D, j_c`.
- `_transform_decimated(tracks, summary, grid, cells, ...)`: for each distinct `M` (host loop): the valid
  `(cell, k')` pairs as flat arrays, sample times `t0 + (start + D k') dt`, weights, `evaluate` per member with
  the heterodyne inside the exponential, members summed into the family, scatter into `u (cells, nch, M)`,
  one batched `fft`, returns per-cell spectra and energies (total, outer eighth) in common units.
- `_accumulate(out, ...)`: `Z / 2` at `j`, `conj(Z) / 2` at `-j mod N`, inside `[bin_lo, bin_lo + num_freqs)`;
  indexed add in the cells' own order (helper `_add_at(xp, ...)` holds the NumPy / CuPy difference).
- `_full_cadence(...)`: cells with D = 1 add `q * Re zt_F` to `(row, segment)` buffers, one batched
  `grid.transform`.
- `dense_stft(tracks, grid, batch_size=None)`: one D = 1 cell per (row, family, segment) through the same code.
- Tests (hand-made tables on the synthetic tracks): `dense_stft` equals `dense_by_scipy` to 1e-11 on the three
  grids; any partition of a segment into D = 1 cells with crossfades equals `dense_stft` to 1e-12 (partition of
  unity); a narrow-band tone with a generous band and D > 1 equals dense to 1e-10; the fold near f = 0; bins
  outside the band are not written; overlapping segments.

## Task 4: planner at depth 0, check and escalation = approach C end to end

Files: `direct_stft/plan.py` (`plan`), `direct_stft/stft.py` (`direct_stft`), `tests/test_direct_stft_core.py`.

- `plan(summary, grid, tol, max_depth=0, min_cell=64, fft_weight=0.5) -> CellTable`: live (row, family,
  segment) triples from the active spans and the band; per cell the band `[floor((nu_lo - dnu) T - K),
  ceil((nu_hi + dnu) T + K)]`, `dnu = ln(1 / tol) damp / amp / 2 pi`, `K` from the window where the cell
  touches a segment edge; D from the ladder; D = 1 when an end of the track with envelope above `tol` of the
  cell's largest lies inside the cell, when the band needs it, or when it is cheaper; dropped when wholly
  outside the grid's band.
- `direct_stft(tracks, grid, tol=1e-4, *, max_depth=None, batch_size=None, stats=None)`: plan, transform,
  check (outer-eighth energy of a cell against `kappa tol^2 E(row, segment) / cells(row, segment)`, the
  reference energy fixed after the first pass), redo failed cells with at least twice the band or at D = 1,
  until none fails; full cadence; accumulate. `tol = 0` -> `dense_stft`. `stats` dict: evaluations, FFT points
  by length, cells, redone, full-cadence (row, segment) pairs, seconds per stage.
- Tests: per-segment relative L2 against `dense_stft` at `tol` in {1e-3, 1e-4, 1e-5} on the three grids
  (asserted `<= tol`; `kappa` is calibrated here and recorded in the ledger); merger and onset segments are
  full cadence at depth 0; evaluations on inspiral-only segments below 5 % of dense; `tol = 0` equals dense
  exactly; the null fixture; a track wholly outside the band gives zeros; awkward `nperseg` (prime) equals
  dense with a warning.
- **Cached cases** (`tests/test_direct_stft_cached.py`, skipped when `scripts/mbh/direct_stft_out/cache/` is
  absent): the three systems on the three grids at 1e-4: worst segment `<= tol`.

## Task 5: the partition (dyadic tree, bottom-up cost pass, 2:1 balance)

Files: `direct_stft/plan.py`, `tests/test_direct_stft_plan.py`, `tests/test_direct_stft_core.py`,
`tests/test_direct_stft_cached.py`.

- Levels `0 .. max_depth` (default: `floor(log2(nperseg / min_cell))`), node `i` of level `l` = samples
  `[round(i N / 2^l), round((i + 1) N / 2^l))`. Range quantities at the finest level from the range tables,
  coarser levels by pairwise min / max; a node's band is taken over itself and both neighbours. Cost of a node
  = `evaluations + fft_weight * complex FFT points`, full cadence when cheaper (the segment's real FFT charged
  on a first pass, free on a second when the first shows the segment needs the buffer anyway). Bottom-up:
  `best[l, i] = min(cost[l, i], best[l + 1, 2 i] + best[l + 1, 2 i + 1])`; top-down selection; then cells more
  than twice as long as a neighbour are halved until none is; crossfade half-width = half the shorter of the
  two neighbours; D and `j_c` recomputed with the final crossfades.
- Tests: the selected cells tile each live segment exactly; neighbours within a factor two; plan invariants
  under a batch (the plan of a row alone equals its plan inside a batch); accuracy tests of Task 4 at full
  depth; long-segment grid: the merger segment uses less than 15 % of its dense evaluations.
- **Gate (cached cases, full depth, 1e-4 and 1e-5):** worst segment `<= tol` and evaluations `<= 1.5 x` the
  prototype's "split + refine" row (numbers copied from `direct_stft_out/*.txt` into the test). If the gate
  fails after one fix round, the lead stops and reports.

## Task 6: batches

Files: `direct_stft/stft.py`, `tests/test_direct_stft_batch.py`.

- `batch_size` rows per pass; nothing computed over the batch enters a row's result.
- Tests: three rows of different duration and merger time; each row alone, the batch in both orders, and
  `batch_size` 1 / 2 / None give bitwise identical rows (NumPy); a row with no signal on the grid gives zeros
  and does not disturb the others.

## Task 7: the MBHB adapter and the fallback

Files: `src/lisatools/sources/bbh/direct_stft.py`, `tests/test_mbh_direct_stft.py`.

- `MBHDirectSTFT(waveform, tol=1e-4, *, overlap=1, window=None, max_depth=None, batch_size=None)`:
  `grid = segment_grid(waveform, overlap, window)`; `tracks(*params, **kwargs) -> CubicTracks` from
  `waveform.build_tdi_tracks(...)`: knots and coefficients of `output.tdi_envelope_spl` and
  `output.phase_ref_spl` (anchors included), `row = arange(S) // num_modes`, `family` from the waveform's mode
  list (a mode and its negative-m partner); `__call__(*params, **kwargs) -> (template, start_freqs,
  start_times)` with `start_times = grid.t0`; `last_stats`; forwards `analysis_domain, nperseg,
  domain_settings, dt, tukey_alpha, freq_min, freq_max, data_t0` so that `segment_grid(self)` works.
- Tests without phentax: a fake waveform (`SimpleNamespace` as `_reftemplate_synthetic.stub_waveform` plus
  `build_tdi_tracks` returning an `OnFlyTracks` around a `TDTDIOutput` made from the synthetic nodes, with
  the STFT anchors and a left-padded short row): the template equals `grid.transform` of the fake's own dense
  series to `tol` per segment; shapes and extras of the fallback contract; `_check_same_grid(waveform,
  adapter)` passes and a different `tol`-independent grid is refused; `mbh_heterodyned_template(waveform,
  fallback=adapter)` constructs.
- Test with phentax (class skipped without it; **heavy, not run by the team**): `MBHDirectSTFT(wf)(*theta)`
  against `grid.place(*wf(*theta))` per segment at 1e-4 for the prototype's default system; a batch of two.

## Task 8: benchmark, validation tables, GPU gate

Files: `scripts/mbh/direct_stft_benchmark.py`, `scripts/mbh/direct_stft_validation.py`,
`tests/test_direct_stft_gpu.py`.

- Validation (light, from the cached knots; `--from-waveform` is heavy): for the three systems x three grids x
  `tol` in {1e-4, 1e-5}, depth 0 and full depth: relative L2 overall / worst segment, `sqrt(<d|d>)` next to
  `sqrt(<h|h>)` (`lisa_psd_x`), evaluations and FFT points against dense, CPU wall time labelled "CPU, NumPy";
  tables written to `scripts/mbh/direct_stft_out/package_*.txt`.
- Benchmark: `--backend cpu|cuda`, `--source cache|waveform`, `--systems`, `--grids`, `--tol`, `--batch`,
  `--repeat`: per stage (tracks, plan, evaluation, FFT, accumulation; dense: evaluation, FFT as shipped and
  with one batched FFT, two clearly labelled rows), synchronised on the device before each timestamp, the
  measured error next to `tol` and to the time, and one line with the host steps taken (number of FFT lengths,
  tree levels, check rounds).
- GPU gate (`skipUnless` cupy and a device): the core on CuPy equals the core on NumPy to 1e-12 on the
  synthetic fixtures; batch independence to 1e-13.

## Task 9: closing

Module docstrings checked against the code; `CHANGELOG`; the ledger's deferred findings resolved or listed;
whole-branch review by a fresh reviewer; then `NEEDS_HEAVY_SLOT` with the exact commands (the phentax test of
Task 7, `direct_stft_validation.py --from-waveform`, the benchmark on the CPU with `--source waveform`), or the
final report.

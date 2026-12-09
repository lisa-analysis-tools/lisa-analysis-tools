# Direct STFT: what would move from the array library to C++ / CUDA / JAX

Requested by the user on 2026-12-04, so that these pieces are not lost track of. Everything the direct STFT
work adds is array-library code (NumPy / CuPy / SciPy); this file lists each piece, when it runs, what keeps
it slow or host-bound today, and where it would go under this repository's backend hierarchy (a CUDA kernel
in a single-source `.cu` with its CPU mirror; a JAX counterpart written with JAX idioms). It is kept current:
a task that adds or changes array-library code adds or updates its rows in the same commit.

**Status of every row:** written for NumPy / CuPy, run on NumPy only. No row has run on a GPU or with JAX.

Columns
- **Runs:** per grid (once per `(SegmentGrid, tol)`, cached), per template call (once per batch), per row
  (work proportional to the number of batch rows), per cell (work proportional to the number of cells).
- **Priority:** 1 = in the hot path of every template and worth a kernel if the GPU timing justifies the
  method at all; 2 = hot path but cheap, port together with a neighbour; 3 = set-up, leave in Python.

## Pieces added by this work

| Piece (file: function) | Runs | What it does | Slow or host-bound today because | Native target (CUDA + CPU mirror; JAX) | Resembles | Priority | Task |
|---|---|---|---|---|---|---|---|
| `direct_stft/margins.py: window_margin` | per grid | leakage half-width [bins] of the grid's window at `tol`, from the window's rfft zero-padded 8 times; `window.size` when none below N/4 (forces full cadence); cached by (SHA-1 of the window bytes, size, `tol`, `pad`) | host NumPy by design: one rfft of 8 N points and one hash, once per (grid, tol) | none: stays in Python, returns a scalar for the planner | none found | 3 | 2 |
| `direct_stft/margins.py: design_crossfade` (+ `_tail_start`) | per grid (per `tol`) | scans Kaiser `beta` = 2..39, for each the leakage of a crossfade pair (rfft of 131072 points), keeps the smallest `g`; builds the read-only 65537-point crossfade table; `lru_cache`. `_tail_start`: first rfft bin whose two-sided tail is at most `tol**2` (None at `tol <= 0` or in the upper half of the range) | host by design: a Python loop over 38 `beta`, 38 FFTs, SciPy `kaiser` (about 0.05 s once per `tol`) | none: stays in Python; the caller moves the table to the device once | none found | 3 | 2 |
| `direct_stft/margins.py: crossfade` | per cell (every sample of a crossfaded cell) | the crossfade at `u` by linear lookup in the uniform table (clip, floor, two gathers, lerp); the cell left of a boundary takes `1 - cf(u)` at the same `u` | `xp` code, no loop, but one launch and one temporary per elementwise step on CuPy; copies the 0.5 MB table to the device on every call if the caller did not move it once | absorbed into the cell evaluation (Task 3 `_transform_decimated` / `_full_cadence`): weight `window * cf` computed per sample in the evaluation kernel, table in global memory; JAX: the same gather inside the jitted evaluation | none found | 2 | 2 |
| `direct_stft/margins.py: crossfade_margin` | per cell (planner) | margin [bins] of a cell's crossfades, `ceil(min(g N / (2 h), N))`, clamped in floating point before the int cast (`g` may be `inf`); 0 where `h = 0` | `xp` code, no loop; a few elementwise launches | absorbed into the planner (Tasks 4-5 `plan`) | none found | 2 | 2 |
| `direct_stft/margins.py: decimation_ladder` (+ `divisors`) | per grid | the usable `(D, M = N / D)`: divisors of `nperseg`, greedy thinning (`M >= min_length`, `M <= N / ratio`, consecutive `M` at least `ratio` apart), always ending with `(1, N)`; one warning when no decimation exists | host by design: a Python loop over the divisors (at most about 100), `warnings.warn` | none: stays in Python; the caller moves `(D, M)` (about 20 entries) to the device once | none found | 3 | 2 |
| `direct_stft/margins.py: pick` | per cell (planner) | for each needed band width, the `(D, M)` of the shortest ladder FFT with `M >= need` (`D = 1` when none fits): one `searchsorted`, a clip, two gathers | `xp` code, no loop; copies the small ladder to the device on every call if the caller did not move it once | absorbed into the planner (Tasks 4-5 `plan`): the ladder in constant or shared memory, a search per cell | none found | 2 | 2 |
| `direct_stft/tracks.py: cubic_tracks` | per template call (sources that hold node values; the MBHB adapter passes its splines' coefficients instead) | not-a-knot fit of `[Re c; Im c; phi]` node values, one `CubicSplineInterpolant` call on the CPU backend; refuses fewer than 4 knots or non-increasing knots; moves the coefficients to `xp` | host by design: `asnumpy` of the inputs, NumPy checks, CPU fit, copy to the device | the fit is native already (`CubicSplineInterpolant` with a CUDA backend could fit on the device: only `force_backend="cpu"` keeps it on the host) | `gpubackendtools.interpolate.CubicSplineInterpolant` (its fit, called as is) | 3 | 1 |
| `direct_stft/tracks.py: evaluate` (+ `_horner`) | per cell (every sample a cell evaluates; called once per FFT-length group and per check round) | for flat `(component, t)` queries: one `searchsorted` over all components' knots (offset by `k * width`, relative to each component's first knot), a one-step exact correction of the interval with the knots themselves (batch independence), gathers of 4 coefficients, Horner for the `nch` envelopes and the carrier; zero envelope outside the knots, carrier held at its end | `xp` code, no loop, no read-back; on CuPy about 30 launches and (M, nch) temporaries per call, and the (K, n) key array built once per `CubicTracks` (cached) | CUDA: one thread per query, binary search in the component's own knots (no offset keys), coefficients in registers, fused with the carrier exponential and the heterodyne of Task 3; JAX: `vmap` of `jnp.searchsorted` per component + gathers | `gpubackendtools.interpolate.CubicSplineInterpolant.__call__` / `searchsorted2d_vec` (Python source opened: the same row-offset search, gather and cubic, without the exact correction); its native evaluation kernel not opened | 1 | 1 |
| `direct_stft/tracks.py: knot_summary` (+ `_families`, `_slopes`) | per template call | families = distinct (row, label) pairs (`unique`, a sort, a members table); per component the sign (`-phi'` weighted by the largest `|c|` at each knot) and per knot the frequency range (carrier slope `c1` + envelope rotation where `|c| > 1e-3 max`); per family at the knots `nu_lo, nu_hi, amp, damp` (gather over the members), the active span (first / last interval where a term of the envelope cubic exceeds `SPAN_FLOOR` of the member's largest `|c|`) and the edges (first / last non-zero knot) | `xp` code, no loop over components or families; three scalar read-backs (`label.min`, `label.max`, largest family size) to allocate, one `bool` read-back for the shared-knots check; the span reads 4 (K, nch, n - 1) coefficient arrays | CUDA: one block per family over its knots (members are few), the sign as a reduction per component; JAX: the same array code, with the family count and size as static arguments | none found | 2 | 1 |
| `direct_stft/tracks.py: _sparse_table`, `range_min`, `range_max` (+ `_knots_within`, `knot_summary(max_span=)`) | per template call (tables: 4 of `(L, F, n)`, `L = floor(log2 n) + 1`, or capped); per cell and per finest tree node (queries) | sparse tables of the running min / max of `nu_lo`, `nu_hi`, `amp`, `damp` over knot ranges `[i, i + 2^j)`; a query `[i0, i1)` is two gathers at level `floor(log2(i1 - i0))`; an empty range gives `+inf` (min) / `-inf` (max). With `max_span` (`direct_stft` passes the segment's duration) the levels stop at what a query over that time needs: `_knots_within`, the most knots such a query brackets (`interval(knots + span) - i`, one `searchsorted` over all families, max + 3) | tables: a host loop over the `L` levels (about 12), memory `4 L F n` float64 (about 0.8 GB for 400 families x 5000 knots); the cap saves 2 of 13 levels on the cached MBHB tracks with 1-day segments, 1 with 7-day ones (the knots crowd near the merger), one scalar read-back (`_knots_within`); float32 rounded outward (`nu_lo`, `amp` down, `nu_hi`, `damp` up) would halve it, not built; queries: `xp` code, no loop | CUDA: the table build as one kernel per level (or a segmented scan), queries fused into the planner; JAX: `lax.scan` over the levels, queries as gathers | none found | 2 | 1, 5 |
| `direct_stft/plan.py: CellTable` (`take`, `concatenate`; moved from `stft.py` in Task 4, the planner returns it) | per template call | the flat table of cells: 9 int64 `xp` arrays `row, family, segment, a, e, h_l, h_r, D, j_c` (scalars broadcast to the length of `row`); `take` gathers every field by a mask or indices; `concatenate` joins tables in order | `xp` code; a boolean-mask `take` reads the selected count back on CuPy | CUDA: a struct of device arrays; JAX: a pytree of arrays (ragged counts: padded with a mask, static size) | none found | 2 | 3, 4 |
| `direct_stft/stft.py: transform_cells` (+ `_check`, `_evaluations`) | per template call | the executor's driver: checks the table (9 rules; skipped with `validate=False`, the planner's tables), allocates or takes `out (R, nch, NT, NF)`, decimated cells (`_transform_decimated`, `_accumulate`), then full-cadence cells (`_full_cadence`); counters (0-d device integers) and per-cell energies in `info` | `_check` reads back 9 bools when it runs; nothing else (the counters stay on the device) | stays a host driver; `_check` dropped or fused into the planner | none found | 3 | 3 |
| `direct_stft/margins.py: plan_constants` (+ `_grid_arrays`, `_device`; all the per-(grid, tol) pieces moved from `plan.py` to `margins.py` in Task 4) | per grid (per `tol` and device) | `PlanConstants` of a (grid, tol): `window_margin`, crossfade `g` and table, ladder `(D, M)`, computed on the host and copied to `xp` once; `_grid_arrays`: the device copies of the grid's `window` and `start`, once per grid and device. Both in one weak cache keyed by the grid; `_device` is the (module, current GPU) key, the one NumPy / CuPy difference of `plan.py` | host by design (see the three constant rows above); copies to the device once | none: stays in Python, hands device arrays to the kernels | none found | 3 | 4 |
| `direct_stft/tracks.py: KnotSummary.interval` (+ `_locate`, `_offset_keys`, `num_members`; `evaluate` now calls `_locate`) | per cell (planner: two queries per cell) | the knot interval of each (family, time), any shape: the time clipped to the family's knots, then `evaluate`'s search (offset keys of all families, one `searchsorted`, one exact correcting comparison on each side: independent of the other families); keys built once per summary (cached) | `xp` code, no loop, no read-back | CUDA: a binary search in the family's own knots, inside the planner kernel; JAX: `vmap` of `jnp.searchsorted` | none found (the search of `evaluate`, see its row) | 2 | 4 |
| `direct_stft/plan.py: plan_cells` (+ `live_pairs`, `_spans`, `_ladder_fit`, `full_depth`, `_first_time`) | per template call | the plan: live (family, segment) pairs (`nonzero` of the overlap of every segment with every family's active span), each pair's span = the segment's samples inside the span plus one on each side; depth 0: one cell per span; default depth 1: up to two cells per span; deeper (`max_depth="full"`: `full_depth = floor(log2(nperseg / min_cell))`; an integer clamped to it): the leaves of its tree (`_partition`). Then per cell with its own extent and crossfades: ranges (`_ranges`) and band, `(D, M)`, forced and dropped (`_fit`); drops cells that could be decimated whose band is outside the grid's band (both sides of the fold), and on request (`info=`) reports their distinct (row, segment) pairs and the host iterations over tree levels (1 at depth 0); otherwise full cadence by `_full_cadence_rule`; `j_c = (lo + hi + 1) // 2`, the band's upper middle. `live_pairs` also serves `dense_stft` | read-backs: live pairs, leaves (depth > 0), kept cells, and the `unique` of the dropped pairs only with `info=`; temporaries `(F, NT)` for the overlap test | CUDA: one thread per (family, segment) with a compaction (scan) of the live / kept ones, the settling fused into one kernel per cell; JAX: fixed-size masks over `(F, NT)` | none found | 2 | 4, 5, 8 |
| `direct_stft/plan.py: _fit` (+ `_ranges`, `_hard_edge`; was `_cell_band`) | per cell and per tree node (planner) | for pieces of any `[a, e)` and crossfades, given the range quantities over the knots they read (`_ranges`: the knots that bracket `[ta, tb]` by `KnotSummary.interval`, range min / max of `nu_lo, nu_hi, amp, damp`; for tree nodes, combined from finer nodes): `dnu = ln(1/tol) max damp / max amp / 2 pi` (guarded at `amp = 0`), margin `K` = largest of the crossfades' (`crossfade_margin`) and, where the piece touches a segment edge, the window's; band `[floor((nu_lo - dnu) T - K), ceil((nu_hi + dnu) T + K)]` in float64 (may be unbounded); `(D, M)` from the ladder; `decimable` (not only `D <= 2`, no hard edge, `amp > 0`) and `dropped` (decimable, band outside the grid's). `_hard_edge`: the piece overlaps an end zone of the track whose edge envelope exceeds `tol` of the piece's largest; the zone runs from the span's end over `max(2, ceil(2 reach ln(tol) / ln(SPAN_FLOOR)))` knots into the track, `reach` the knots the spline rings outside it (a heuristic, guarded by the check) | `xp` code, no loop, no read-back; about 50 elementwise launches and 8 gathers per call on CuPy, once for the cells and once per tree level | CUDA: fused into the planner kernels (per cell; per node of a level); JAX: the same jitted | none found | 2 | 4, 5 |
| `direct_stft/plan.py: _partition` (+ `_Tree`, `_node_costs`, `_Piece`) | per template call (depth > 0) | the tree of every span at once: node `i` of level `l` = samples `a0 + round(i size / 2^l)` to the next (`_Tree.bound`, integers); range quantities of the finest nodes from the tables (`(P, 2^depth)` queries), coarser levels by pairwise min / max; per level (`_node_costs`): each node's band over itself and both neighbours, crossfades of half its length where it has a neighbour, `_fit`, evaluations decimated `ceil(ext / D) members` and at full cadence `ext members` (`ext` = node + crossfades), skipped when empty or dropped; `_select` twice: the buffer fee charged to every full-cadence node, then not charged where the first pass gave the (row, segment) a full-cadence leaf (one indexed write of `True` into an `(R NT + 1,)` array, the last entry a dump); `_balance`; `_leaves` | host loops over the tree levels (`depth` + `depth + 1` here, see the host steps); arrays `(P, 2^l)` per level for every term, `(P, 2^depth)` of int64 / float64 temporaries (P = live (row, family, segment) triples: about 225 per row on a 1-day Hann grid, 2^8 = 256 nodes); duplicate-index writes of `True` on CuPy never run here | CUDA: one kernel per level over `(P, 2^l)` nodes (the finest one with the table queries, the others combine two children); JAX: `lax.scan` over static levels, or unrolled (depth is static) | none found | 1 | 5 |
| `direct_stft/plan.py: _select` | per template call (depth > 0), twice | bottom-up over the levels: a node's cost `0` (skipped), its evaluations decimated + `fft_weight nch M` or at full cadence + the fee, the cheaper (full cadence only if not decimable); `best = min(cost, best of its two halves)`, the node kept on a tie; top-down: the leaf of each finest node is its first kept ancestor (one gather per level), with whether that leaf is at full cadence | two host loops over the levels (`depth + 1` each), no read-back; `(P, 2^l)` temporaries | CUDA: one thread per span walking its tree (bottom-up in shared memory: 2^9 nodes at depth 8), or one kernel per level; JAX: a `lax.scan` per direction | none found | 2 | 5 |
| `direct_stft/plan.py: _balance` | per template call (depth > 0) | 2:1 balance on the per-finest-node leaf level `(P, 2^depth)`: a leaf whose neighbour is two or more levels finer is replaced by its two halves; the leaf's finest nodes flag it by one indexed write of `True` into one slot per tree node (`(P 2^(depth + 1) + 1,)`, the last a dump), gathered back; `depth` passes | a host loop of `depth` passes, no read-back (a pass that changes nothing costs the same); duplicate-index writes of `True` on CuPy never run here | CUDA: one thread per span (a sweep over its leaves, at most depth passes in registers / shared memory); JAX: `lax.fori_loop` over passes | none found | 2 | 5 |
| `direct_stft/plan.py: _leaves` | per template call (depth > 0) | the leaves as cells: each finest node that begins a non-empty leaf (one `nonzero` over `(P, 2^depth)`), its bounds from the leaf level, pair-major in sample order; crossfade half-widths half the shorter of two neighbours in the same span, 0 at the span's ends | one read-back (the number of cells) | CUDA: a compaction (scan) over the finest nodes; JAX: a padded static size with a mask | none found | 2 | 5 |
| `direct_stft/plan.py: _full_cadence_rule` (+ `full_cadence_pairs`) | per cell (planner and every check round) | which cells go to full cadence: the forced ones, and those for which `ext * members + fee <= ceil(ext / D) * members + fft_weight * nch * M`; the buffer fee `fft_weight * nch * N / 2` charged on a first pass, not on a second one for the (row, segment) pairs with a buffer (marked by one indexed write into an `(R NT + 1,)` bool array, the last entry a dump: no read-back) | `xp` code, a fixed host loop of two passes; duplicate-index writes of the same value (`True`) on CuPy never run here | CUDA: two passes of one thread per cell with a per-pair flag array (plain stores of 1); JAX: `.at[].max` / `.set` | none found | 2 | 4 |
| `direct_stft/plan.py: escalate` | per check round (failed cells) | new `D` of the cells that failed the check: `pick(ladder, 2 M)` (same `j_c`), full cadence when that `D <= 2` (`_ladder_fit`, the planner's rule), when `forced` (the caller's: pairs with nothing on the kept bins), or when `_full_cadence_rule` finds it cheaper given the pairs that have a buffer | `xp` code, no read-back | CUDA: one thread per failed cell, with the planner kernel's cost rule; JAX: the same | none found | 2 | 4 |
| `direct_stft/stft.py: direct_stft` (+ `_dense`, `_finish`, `_passed`, `_stage`, `_synchronize`, `KAPPA`, `TOL_FLOOR`) | per template call | `tol < TOL_FLOOR` -> the dense construction (`_dense`: the operations of `dense_stft` on `_dense_cells`, the summary and table timed as `plan`, same `stats` keys); summary (range tables capped at the segment's duration) + `plan_cells` (`max_depth` passed on); full-cadence cells set aside; a host loop over check rounds: `_transform_decimated` of the round's table, reference `KAPPA tol^2 E / n` per (row, segment) from the first round, `E` the cells' `band_energy` (two indexed adds), fail mask, the spectra accumulated in table order with the failed ones zeroed (`_passed`, no read-back), `escalate` of the failed cells (straight to full cadence where `E = 0`) into the next round's table or the full-cadence list; then one `_full_cadence` on all full-cadence cells; `stats` (counters read back only then; `dropped_pairs` and `host_steps["tree_levels"]` from the planner); `_stage` times the stages (`decimated` and `full_cadence` each in two parts, evaluation and FFT, their sums kept as the stage: `_finish`), `_synchronize` waits for the device (CuPy) around each | a host loop over the check rounds (1 to 5 measured: 5 for a smooth onset on Hann hop 4 at 1e-5 and for a narrow band), one scalar read-back per round (`count_nonzero`), the boolean takes of the next round's tables read their sizes back; holds the round's spectra until they are added; with `stats=`, two device synchronisations per FFT length and stage part | stays a host driver over the round's kernels; the round loop could move to a device-side queue only with a persistent kernel, not planned | none found | 3 | 4, 8 |
| `direct_stft/stft.py: _samples` (+ `_extent`) | per cell (every sample a cell takes) | ragged to flat: per cell the first `k'` and the number of samples `n = D k'` in `[a - h_l, e + h_r)` (ceil divisions), then the flat `(cell, n)` pairs by a `cumsum` and a `searchsorted` of `arange(P)`, cells in table order | one read-back of the total `P` per call, to allocate; a P-long `searchsorted` | CUDA: an exclusive scan of the counts, then one thread per sample (or one block per cell); JAX: the same with a static padded `P` and a mask | none found | 1 | 3 |
| `direct_stft/stft.py: _family_track` | per cell (every member-sample pair) | the positive-frequency family track at flat times: one `evaluate` for all member slots (empty slots of a smaller family evaluate its first member, masked), the heterodyne folded into ONE angle per member and sample (`-(phi + het)` plain, `phi - het` conjugated, with `conj c`), `cos`/`sin`, the complex product in real arithmetic (bitwise batch independence on NumPy), sum over the slots; `Re` only at full cadence | `xp` code, no loop; (P S, nch) temporaries and some 25 elementwise launches besides `evaluate`'s on CuPy; padded slots are wasted work when families differ in size | CUDA: fused with `evaluate`: one thread per (cell, sample), search + Horner + `sincos` + member sum in registers, the weighted value written straight into `u` or the full-cadence buffer; JAX: the same jitted | none found | 1 | 3 |
| `direct_stft/stft.py: _transform_decimated` (+ `_by_decimation`, `_fade`, `_offsets`) | per cell (decimated cells), per FFT length | groups the cells with `D > 1` by `D` (distinct values and counts read back once, table order kept by a unique sort key); per length: flat samples, times `t0 + (start + n) dt`, weights `window[n] * crossfades` (`_fade`: two table lookups, no factor where `h = 0`), heterodyne angle `2 pi ((j_c mod N) n mod N) / N` in int64, `_family_track`, scatter into `u (C, nch, M)` (unique indices), one batched `fft`, `Z = dt D fft(u)`, per cell `sum abs(Z)^2` over all bins and over the outer eighth `abs(m) >= 7M // 16`; `_fold`: per output the value it adds to its segment's kept bins, `(Z[j] + conj(Z[-j])) / 2` where the cell holds both `j` and `-j` (near 0 and `N / 2`: the conjugate partner by one `take_along_axis`), `conj(Z) / 2` at `-j` alone, 0 elsewhere (weighted at the first kept bin), and the cell's `band_energy = 4 sum abs(values)^2`; with `seconds=`, timed in two parts: up to `u` (`decimated_evaluate`), the FFT, energies and fold (`decimated_fft`) | a host loop over the distinct FFT lengths (up to the number of decimated ladder lengths: 16 for nperseg 17280, 20 for 69120, 23 for 120960) with one read-back each (`_samples`); `u` is dense in `M` per cell (the FFT needs it) | CUDA: one block per cell: samples into shared memory, an in-place FFT (cuFFTDx) or one batched cuFFT per length, energies by a block reduction; JAX: per length a jitted `vmap` over cells, `M` static | `cutils/lat_chunked_het_kernels.hh: wdm_het_get_ll_kernel` (its design comment and signature opened: per chunk, samples the track, heterodynes it in time and FFTs it in shared memory; GB / WDM specific) | 1 | 3, 8 |
| `direct_stft/stft.py: _accumulate` (+ `_add_at`) | per cell (decimated cells), per FFT length | the folded values of `_fold` (one entry per FFT output and channel, zeros where nothing lands in `[bin_lo, bin_lo + NF)`), one indexed add into `out` in table order; `_add_at` = `np.add.at` (sequential in index order: a row's result is bitwise the same alone or in a batch) or `cupyx.scatter_add` (atomics, order undefined) | a host loop over the FFT lengths, no read-back; adds every output (zeros included: work grows with the bins outside the band), the out-of-band ones as zeros to ONE bin of their segment (the band's first): on a GPU many atomic adds then hit one address, so a native kernel should skip them instead; `cupyx.scatter_add` on complex128 never run here | CUDA: the epilogue of the FFT kernel: each thread adds its bin(s) with two `atomicAdd(double)` (real, imaginary); JAX: `out.at[...].add` | `cutils/lat_stft_track_sum.cu: stft_track_sum_point` (opened: adds a band of bins per (component, channel, segment) into the same `(row, channel, segment, freq)` layout with two double `atomicAdd`s) | 1 | 3 |
| `direct_stft/stft.py: _full_cadence` | per cell (cells with `D = 1`) | the distinct (row, segment) buffers by `unique`; `crossfades * Re zt` at every sample of `[a - h_l, e + h_r)` scatter-added into `(buffers, nch, N)` float64 (table order); one batched `_rfft_band` (`dt rfft(window x)`, band slice: `SegmentGrid.transform` with the window already on the device, bitwise the same on NumPy); added to `out[row, :, segment]`; with `seconds=`, timed in two parts: the filled buffers (`full_cadence_evaluate`), the transform and its addition (`full_cadence_rfft`) | three read-backs (cells with `D = 1`, buffers, samples); buffer memory `buffers x nch x N` float64 | CUDA: the scatter fused into the evaluation kernel (double atomics), a batched cuFFT R2C; JAX: `.at[].add` + `jnp.fft.rfft` | none found | 1 | 3, 8 |
| `direct_stft/stft.py: dense_stft` | per template call (the reference; `tol = 0`) | one `D = 1` cell over the whole segment per (row, family, segment) whose segment overlaps the family's active span (`_dense_cells`, shared with `direct_stft`'s `_dense`: `plan.live_pairs`, one `nonzero`), through `transform_cells` (without its check); returns the template, the counters go to `stats=` (read back only then) | all of `_full_cadence`, at every sample of every live segment; peak memory about 365 B per member-sample pair at 3 channels (measured, NumPy): 2.5 GB for one row of 50 one-day segments with 4 families x 2 members, so Task 6's `batch_size` must bound member-sample pairs and buffers, not rows | none: the reference (the production dense path is `evaluate_tdi_tracks` + `stft`) | none found | 3 | 3, 8 |
| `sources/bbh/direct_stft.py: MBHDirectSTFT.tracks` (+ `_coefficients`, `_pad_start`) | per template call | `build_tdi_tracks`, then per part of the batch (or the whole batch) the knots and coefficient arrays of the output splines as they are (`tdi_envelope_spl`'s `[Re c; Im c]` curves joined into complex `c`; `phase_ref_spl`'s), a shorter part's components padded at their start to the common knot count (`xp.pad`: first knot and carrier coefficients repeated, envelope zero), concatenated and put in batch order (one gather); `row`, `family` from the mode labels | a host loop over the parts (one per layout: in a typical MCMC batch one per binary, since the pad points depend on the sky); a host `argsort` of the parts' rows, copied to the device, and two more small host-to-device copies (`row`, `family`, `(S,)` each); three copies of the coefficients (padding, concatenation, gather) besides the complex envelope | none if the response kernel wrote one batch's output splines in the `CubicTracks` layout (complex envelope, common knot count): this becomes a view. Until then CUDA: one gather kernel per part; JAX: the same array code | none found | 2 | 7 |
| `sources/bbh/direct_stft.py: MBHDirectSTFT.__call__` | per template call | `tracks`, then `direct_stft(tracks, grid, tol, max_depth=..., stats=...)`; `start_freqs = bin_lo / (nperseg dt)` and `start_times = grid.t0` as `(B,)` arrays (`xp.full`); with `stats=True` keeps `last_stats` | nothing of its own; with `stats=True` (opt-in, off by default) the device is synchronised around each stage of `direct_stft` and its counters read back once (see its row) | stays a host driver | none found | 3 | 7 |
| `sources/bbh/direct_stft.py: MBHDirectSTFT.__init__` (+ `_mode_families`) | once per adapter | the grid (`segment_grid` with `overlap`, `window`) and the waveform's own, compared (`start`, `window`) to tell whether the adapter can stand in for the waveform; the settings `segment_grid` reads copied from the waveform, `analysis_domain` `"STFT"` on the waveform's own grid and otherwise a string naming the cause (so `segment_grid` refuses it); a family label per mode: `unique` of `(l, abs(m))` over phentax's mode lists | host NumPy by design, once | none: stays in Python | none found | 3 | 7 |

## Existing native pieces this work relies on

| Piece | Used for | Note |
|---|---|---|
| `gpubackendtools.interpolate.CubicSplineInterpolant` (native, CPU + CUDA) | the not-a-knot coefficients of the tracks (built by the on-the-fly response, or by `cubic_tracks`) | only the coefficients are used; its evaluation call is NOT used (it flushes the CuPy memory pool on every call) |
| `TDTDIonTheFly` / `lat_spline_tdi_waveform.{hh,cu}` (native, through `build_tdi_tracks`) | the sparse TDI tracks the MBHB adapter consumes | unchanged by this work |
| `xp.fft` (pocketfft on NumPy, cuFFT on CuPy) | the batched complex FFTs per length and the batched real FFT of the full-cadence buffers | a native port would call cuFFT / the CPU FFT directly with cached plans |
| `cupyx.scatter_add` (CuPy) | `_add_at` on a device: the indexed adds into the template (complex128) and the full-cadence buffers (float64) | never run here; complex128 support assumed (else: add the real and imaginary views apart) |

## Paths never run on a GPU or with JAX

- First to check on the box: `cupyx.scatter_add` with complex128 values and broadcast tuple indices
  (`stft._add_at`, the indexed adds into the template). If complex128 is refused, add the real and imaginary
  views apart.
- Also CuPy-only and never run (Task 4): `margins._device` (`xp.cuda.runtime.getDevice()`),
  `stft._synchronize` (`xp.cuda.get_current_stream().synchronize()`), and the duplicate-index write of
  `True` in `plan.full_cadence_pairs` (same value at every duplicate, so any order gives the same result),
  `cupyx.scatter_add` with a scalar value (`_add_at(number, pair, 1.0)` in `direct_stft`), and
  `take_along_axis` on complex128 in `stft._fold`.
- Also CuPy-only and never run (Task 5, the partition in `plan.py`): the duplicate-index writes of `True`
  in `_partition` (the buffered (row, segment) pairs) and `_balance` (one flag per tree node), `2**level`
  and `index >> (depth - level)` with int64 array exponents and shifts (`_Tree.bound`, `_select`,
  `_balance`, `_leaves`), `searchsorted` with a 2-D query array (`KnotSummary.interval` on `(P, 2^depth)`
  nodes; also `tracks._knots_within`), `xp.broadcast_to` of the family column.
- All of `lisatools.direct_stft` and `lisatools.sources.bbh.direct_stft` on CuPy (no GPU on the development
  machine). First run: `tests/test_direct_stft_gpu.py` and `scripts/mbh/direct_stft_benchmark.py
  --backend cuda` (see "First run on the box").
- There is no JAX version of any piece.
- Exercised by the Task 8 scripts and gate, never run on a GPU (the scripts add no package code, so no row
  above; their own array code, the batch stacking and the inner products, is set-up that stays in Python):
  - `tests/test_direct_stft_gpu.py`: `stft._add_at` on CuPy with complex128 values and a tuple of
    broadcast indices, with float64 values, with a scalar value (first, on its own); `dense_stft`,
    `transform_cells` on a mixed table and `direct_stft` at 1e-4 on CuPy against NumPy; batch
    independence on the device. Dry-run once with NumPy standing in for CuPy (all pass); never run
    against CuPy.
  - `direct_stft_benchmark.py --backend cuda`: `lisatools.get_backend` of the first of `cuda13x`,
    `cuda12x`, `cuda11x` that loads, else plain `import cupy` (`--source cache`); the cached batch moved
    to the device (`xp.asarray` of host-fitted coefficients); the whole core on CuPy with and without
    `stats` (`stft._stage` / `_synchronize` around each stage part); `cupy.cuda.Device().synchronize()`
    before every timestamp; the error reductions on the device; the memory pool's `total_bytes` and
    `free_all_blocks`; `getDeviceProperties`.
  - `direct_stft_benchmark.py --source waveform` (heavy, run nowhere yet): `MBHDirectSTFT.tracks` and
    `__call__` on a CUDA waveform; the production dense path on CUDA, whole and by stage
    (`build_tdi_tracks`, `evaluate_tdi_tracks`, `build_common_grid`, `transform_to_domain` at
    `fft_batch_size` 1 and the batch: `TDWaveformBase.fft`'s batched branch); `SegmentGrid.place(xp=cupy)`.
  - `direct_stft_validation.py --from-waveform` (heavy, CPU, run nowhere yet; a waveform with
    `stft_dt` of 7 days has not been built by anyone yet).

## First run on the box

From the worktree root, in the box's environment (CuPy matching the CUDA backend), one process at a
time, every output kept with `2>&1 | tee <name>.txt`. The gate first: `AddAtOnDeviceTest` alone,
stopping at the first failure, then the whole file. Expect "7 passed" and 0 skipped: "7 skipped" means
CuPy or the device was not found, and then nothing was tested. The benchmark's header gives the backend
(a lisatools CUDA backend, or plain CuPy for `--source cache` when none loads), the device, the library
versions, the commit (`git describe --always --dirty`) and the machine as `--host-label` names it (the
scripts never read the host name: their tables are committed).

Device memory: the core's dense path (and the direct one at full cadence) holds about 0.5 KB per
member-sample pair (measured on NumPy) and has no `batch_size` yet. The estimates below are of the
largest configuration of each command; after every configuration the benchmark prints what the CuPy
pool held (about its peak), and one that runs out of device memory is reported and skipped. JAX takes
75 % of the device at its first call unless `XLA_PYTHON_CLIENT_PREALLOCATE=false` (set below for the
heavy commands).

```sh
BOX="<box name>"                             # how the tables and headers name the machine
# 1. the gate (device: about 2 GB)
python -m pytest tests/test_direct_stft_gpu.py -q -rs -x -k AddAtOnDeviceTest 2>&1 | tee gate_add_at.txt
python -m pytest tests/test_direct_stft_gpu.py -q -rs 2>&1 | tee gate.txt     # expect: 7 passed
# 2. the benchmark from the cached knots (light)
python scripts/mbh/direct_stft_benchmark.py --backend cuda --repeat 5 --host-label "$BOX" \
    2>&1 | tee bench_cache.txt               # 3 systems x 3 grids; about 6 GB (lighter system, Hann)
python scripts/mbh/direct_stft_benchmark.py --backend cuda --repeat 5 --batch 8 --host-label "$BOX" \
    --systems mbh_1e6_5e5_tm20 --grids tukey0.1_1d_contig 2>&1 | tee bench_batch8.txt   # about 9 GB
python scripts/mbh/direct_stft_benchmark.py --backend cuda --repeat 5 --grids tukey0.1_1d_contig \
    --batch mbh_1e6_5e5_tm20 mbh_1e6_5e5_tm19.6 mbh_3e5_1.5e5_tm20 --host-label "$BOX" \
    2>&1 | tee bench_distinct.txt            # distinct systems in one batch; about 4 GB
python scripts/mbh/direct_stft_benchmark.py --backend cuda --repeat 5 --tol 1e-4 1e-5 \
    --max-depth 0 full --host-label "$BOX" 2>&1 | tee bench_tols.txt   # about 6 GB
# 3. heavy (phentax + JAX): the adapter, the production dense path whole and by stage
export XLA_PYTHON_CLIENT_PREALLOCATE=false
python scripts/mbh/direct_stft_benchmark.py --backend cuda --source waveform --batch 4 --repeat 5 \
    --systems mbh_1e6_5e5_tm20 --grids tukey0.1_1d_contig --host-label "$BOX" \
    2>&1 | tee bench_waveform_gpu.txt        # about 5 GB, plus what JAX takes
python scripts/mbh/direct_stft_benchmark.py --backend cpu --source waveform --batch 4 --repeat 3 \
    --systems mbh_1e6_5e5_tm20 --grids tukey0.1_1d_contig --host-label "$BOX" \
    2>&1 | tee bench_waveform_cpu.txt        # the same on the box's CPU (host memory)
python scripts/mbh/direct_stft_validation.py --from-waveform --out direct_stft_box \
    --host-label "$BOX" 2>&1 | tee validation_waveform.txt  # CPU; laptop: 7.3 GB host, 3 min
nvidia-smi -L 2>&1 | tee gpu.txt
```

Send back: every `.txt` file above and the directory `direct_stft_box/`.

## Host steps of one template call (the Python that a native driver would absorb)

Filled in as the tasks land: loops over the distinct FFT lengths, over the tree levels, over the check
rounds; scalar read-backs used to allocate.

- `knot_summary` (Task 1): read-backs `int(label.min())`, `int(label.max())` (family keys) and
  `int(rank.max())` (members table width), one `bool` for the shared-knots check; a host loop over the
  `floor(log2 n) + 1` levels of each of the 4 sparse tables.
- `evaluate` (Task 1): none (the key width stays a 0-d device array).
- `cubic_tracks` (Task 1, only when a source fits node values): the whole fit on the host, `int(row.max())`
  when `num_rows` is not given.
- Host -> device copies (Tasks 3, 4): the grid's `window` and `start` once per grid and GPU
  (`margins._grid_arrays`); the crossfade table and the ladder once per `(grid, tol)` and GPU
  (`margins.plan_constants`, which also computes the window margin, the crossfade and the ladder on the
  host then); `transform_cells` takes the table as given (`xp.asarray` is then free).
- `plan_cells` (Task 4): two read-backs (the number of live (family, segment) pairs, `nonzero` in
  `live_pairs`; the number of kept cells, `nonzero`), a third with `info=` (`unique` of the dropped pairs);
  a fixed host loop of two passes in `_full_cadence_rule`, without read-back. No loop over rows,
  families, segments or cells.
- `plan_cells` at depth `d > 0` (Task 5; full depth `d = 8` for 1-day segments of 5 s, 10 for 7-day
  ones): host loops over the tree levels, `7 d + 5` iterations in all (`stats["host_steps"]["tree_levels"]`:
  61 at `d = 8`, 75 at `d = 10`; 1 at depth 0): `d` to combine the finest nodes' range quantities level by
  level, `d + 1` to cost the levels, twice `2 (d + 1)` in `_select` (bottom-up, top-down; two fee passes),
  `d` passes of `_balance`. No read-back inside them; one more read-back after them (the number of leaves,
  `nonzero` in `_leaves`). Measured on the CPU (NumPy, cached 1e6 + 5e5 system, warm): `plan_cells` 0.2 ms
  at depth 0, 6 to 8 ms at full depth on the Tukey grids, 28 ms on the Hann hop-N/4 grid (224 spans x 256
  finest nodes); the whole plan stage (knot summary included) 4.7 ms at depth 0, 10 to 30 ms at full depth.
- `knot_summary(tracks, max_span=)` (Task 5, as `direct_stft` calls it): one more read-back, the longest
  knot range a query within `max_span` brackets (`_knots_within`), which caps the range tables' levels.
- `direct_stft` (Task 4): a host loop over the check rounds (1 to 5 measured), each running
  `_transform_decimated` and `_accumulate` (their loops over the FFT lengths) and ONE scalar read-back
  (`count_nonzero` of the failed cells). Below `TOL_FLOOR` it is `dense_stft`.
- Every read-back of one `direct_stft` call (Task 4), in order:
  - `knot_summary`: `label.min()`, `label.max()`, `rank.max()` and the size of `unique` (families), one
    `bool` (shared knots), the cap of the range tables (`_knots_within`, Task 5);
  - `plan_cells`: `nonzero` (live pairs), `nonzero` (leaves, at depth > 0), `nonzero` (kept cells); with
    `stats=`, `unique` (dropped pairs);
  - before the rounds: two boolean `take`s (the plan's `D = 1` and `D > 1` cells);
  - per round: `_by_decimation` (distinct `D` and counts), per FFT length `_samples` (sample count),
    `count_nonzero` (failed cells); in a round with failures, the boolean selections `take(fail)`,
    `nothing[pair][fail]`, `take(D == 1)`, `take(D > 1)`;
  - `_full_cadence`: `nonzero(D == 1)` (redundant here: all its cells are at `D = 1`), `unique`
    (buffers), `_samples` (sample count);
  - with `stats=`: the counters (`evaluations`, `evaluations_full`) once at the end, and the device
    synchronised around each timed stage.

  Needed to allocate: the live and kept cells, `_by_decimation`, `_samples`, the `unique`s; `count_nonzero`
  controls the loop. The others (boolean takes, `knot_summary`'s scalars, the redundant `nonzero`) are
  the candidates a native driver removes.
- `transform_cells` (Task 3): one read-back of 9 bools when `validate=True` (`_check`); none with
  `validate=False`. The counters stay on the device (`dense_stft` reads them back only when `stats=` is given).
- `_transform_decimated` (Task 3): one read-back of the distinct `D` and their counts (`_by_decimation`), then
  a host loop over the distinct FFT lengths with one read-back of the sample count `P` each (`_samples`). No
  host loop over member slots: one `evaluate` serves all of them (`_family_track`).
- `_accumulate` (Tasks 3, 4): a host loop over the FFT lengths, no read-back (Task 4 dropped its
  `nonzero`: entries with nothing to add carry zeros).
- `_full_cadence` (Task 3): three read-backs (`nonzero(D == 1)`, the `unique` (row, segment) buffers, the
  sample count `P`).
- `dense_stft` (Task 3): one `nonzero` over (family, segment) for the table's size, then `transform_cells`
  with `validate=False`; 2 ints read back only when `stats=` is given.
- `MBHDirectSTFT` (Task 7), per call: a host loop over the parts of `build_tdi_tracks` (one per layout;
  per binary in a typical MCMC batch), three small host-to-device copies (the `argsort` of their rows,
  `row`, `family`), then `direct_stft`; only with `stats=True` (opt-in) the device synchronised around
  each stage and the counters read back at the end. The mode family labels are computed once, at
  construction.
- What the benchmark prints of these (Task 8): the distinct FFT lengths (`sorted(stats["fft_points"])`)
  and `stats["host_steps"]`: the iterations of the loops over FFT lengths (summed over the rounds), the
  check rounds and `tree_levels` (from `plan_cells(info=)`: the host iterations over tree levels, 1 at depth
  0, `7 d + 5` at depth `d`; 0 on the dense path). The read-backs are not counted; they are the ones listed
  above.

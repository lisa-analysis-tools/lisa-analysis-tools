# Plan: one worker process per card for the MBH and EMRI moves

Status: draft approved 2026-12-01; steps 0-4 done (4 verified on one card only). Steps 5-8 not started. Worktree `card-workers`, branch `feat-card-workers`.

## Why

Measured on the 7-card production run (job 51, 2026-11-30 / 12-01):

| Block | Cards' worth of work delivered | Cause |
|---|---|---|
| EMRI | 1.4 of 7 | FEW holds Python's lock for its whole call; 7 threads take turns |
| MBH | 2.6 of 7 | Workers wait for their cards in turn (~440 ms each, ~3 per step); call not yet identified |

Threads share one interpreter and one CUDA process. A process per card shares neither.
FEW is not touched. MPI is not used.

## Design in one paragraph

A pool of persistent worker processes, one per card, is created once per run and shared by all
source blocks. A block registers how to build its waveform generator; each worker builds its own
copy on its card. Before each leaf, the main process sends each worker a read-only snapshot of
that card's residuals (and, once per block, the noise). During the leaf the main process sends
parameter rows and receives likelihood values. When the block ends, the workers drop the snapshot
and return the memory. The main process stays the only owner of the residuals.

## How it lines up with the current threaded design

| Today | With workers |
|---|---|
| `run_threaded: bool` on the move and the container | `parallel: "serial" \| "threads" \| "workers"`; `run_threaded: true/false` still accepted and mapped to `threads` / `serial` |
| `acs._loop_operation(op, args_per_split, run_threaded)` fans out over splits and returns a list aligned to splits | `pool.run(op_name, args_per_split)` with the same contract: one entry per split, empty splits return `None`, worker exceptions re-raised in the caller |
| `acs.thread_pool` (`_DaemonThreadPool`, persistent, one thread per card) | `CardWorkerPool` (persistent, one process per card), held next to it |
| One waveform generator replica per card, rebuilt from `waveform_gen.kwargs` (`create_waveform_gen_replicas`) | Same recipe (class + init kwargs), executed inside each worker |
| Per chunk: fan out waveforms, join, fan out likelihoods, join | Per chunk: one request per worker doing waveform + likelihood + host copy, one reply |
| `setup_likelihood_here` computes the data terms before each leaf | Same call also pushes the snapshot to the workers, which compute the data terms on their copy |

The seam is `_compute_like_chunk` (base move and the EMRI override). Proposals, priors,
acceptance, temperature swaps, flows, bookkeeping of accepted sources and backend writes stay in
the main process, unchanged. GB, PSD and SOBBH moves are not affected.

## Answers to the design questions

1. **String key instead of the boolean.** Yes. Three values are needed, because the non-threaded
   path exists today (`run_threaded: false`).
2. **Copy residuals and noise in the likelihood setup before each leaf.** Yes, and it is better
   than my earlier proposal. The move removes the leaf's source from the residual before the
   repeats and only puts the accepted one back afterwards (`add_back_in_cold_chain_sources`,
   then `setup_likelihood_here`), so the residual is constant during a leaf. The worker copy is
   therefore a read-only snapshot and there is no second owner to keep in step.
   Refinement: the noise does not change within a block, so it is sent once per block, not per leaf.
3. **Same pool for different source blocks.** Yes. The pool is generic; a block supplies a
   generator recipe and its snapshots.
4. **Release the copies when the block finishes.** Yes. The worker drops the arrays and empties
   its cupy pool, which returns the memory to the driver.

One point that does not work as stated: the per-card generators already built in the main process
cannot be handed to the workers. Their GPU arrays and handles belong to the main process's CUDA
context and cannot cross a process boundary. Each worker builds its own from the same class and
init kwargs. The main process keeps its replicas for the bookkeeping waveforms.

## Costs to expect (estimates, to be measured in step 0)

- **Snapshot transfer.** Through host shared memory: card -> host in the main process, host ->
  card in the worker. Up to ~18 GiB per card per leaf (the log reports ~3 GiB per walker including
  noise; residual alone is less). Guess: several seconds per leaf, against 400-800 s per leaf.
- **Memory per card while a block runs.** One extra residual copy, plus ~0.4 GiB for the worker's
  CUDA context. Template working memory moves from the main process to the worker, it is not doubled.
- **JAX in the MBH workers.** Each keeps its own arena (~4.6 GiB at batch 36) for the whole run;
  JAX does not return it. The main process's arena stays small if it only does bookkeeping batches.
- **Two processes on one card** time-slice rather than overlap. The main process is idle on the
  card while the worker computes, so this should be minor. To be measured.

## Open technical points

- **Building a one-card likelihood workspace in the worker.** The kernel is reached through the
  container's per-split object (`acs.cpp_split(i).compute_signal_likelihood`). The worker needs
  the equivalent built from snapshot arrays. This is the main unknown and is step 0.
- **Picklable generator recipe.** `orbits` and `data_td_settings` in the init kwargs hold GPU
  objects. The recipe must describe them (file, configuration, grid) so the worker rebuilds them.
  The flow executor met the same problem with deep copies.
- **Device selection.** Each worker sets `CUDA_VISIBLE_DEVICES` to its card before importing cupy
  and JAX. It then sees one device, which also removes the JAX default-device problem.
- **`MBHSpecialMove` (heterodyned)** uses `like_fn.get_ll`, a different path. Out of scope;
  `TDMBHSpecialMove`, which the run uses, goes through the common path.
- **Zero-copy sharing of the residual between processes on a card (CUDA IPC)** would remove both
  the transfer and the extra copy. Not relied upon: unverified with cupy. Possible later.

## Steps

- [x] **0. Feasibility spike (one card).** In a spawned child: build an EMRI generator from class +
      kwargs, receive a residual and noise snapshot, build the one-card workspace, return
      likelihoods. Compare with the main process on the same inputs. Time the snapshot transfer.
      Done: `gf_dev/card_workers/spike_step0.py`, results in "Step 0 results" below.
- [x] **1. `CardWorkerPool`** (`src/lisatools/utils/cardworkers.py`, tests in `tests/test_cardworkers.py`):
      spawn context, one process per card, request/reply over pipes, `run(operation, args_per_split,
      kwargs, positions_per_split)` with the `_loop_operation` contract, `build` / `drop` for objects
      kept in the workers, exception propagation with the worker's traceback, a dead worker or a
      timeout breaks the pool instead of hanging it, shutdown at exit. Each worker sees only its card
      (`CUDA_VISIBLE_DEVICES` set before its interpreter starts, mapped through the parent's own
      value) and the card is checked against the main process's by PCI bus id.
      Verified: 18 CPU tests + 1 on card 7; `gf_dev/card_workers/spike_pool.py` repeats step 0
      through the pool (likelihoods bit-identical, release back to the generator's footprint).
      Not done here: worker log forwarding (workers write to the inherited stderr), deep-copy policy
      (step 3, to be settled where the flow executor is attached).
      Development: `PYTHONPATH=gf_dev/card_workers/wt_site` makes this worktree's lisatools the one
      imported, also in spawned workers (the usual launcher is not inherited by them).
- [x] **2. Snapshot protocol** (`src/lisatools/utils/cardsnapshot.py`, tests in
      `tests/test_cardsnapshot.py`): `CardSnapshot(pool, acs, name)` with `load_noise()` (per block),
      `load_residuals()` (per leaf, after the main process computed its data terms, which are sent
      along) and `release()` (per block). Each worker ends up with a `CardWorkspace` in
      `ctx.objects[name]` whose `group` is the container's own per-card likelihood class over the
      worker's copies. Several snapshots (source blocks) can live in one pool under different names.
      Residual segments are kept between leaves; noise segments are removed as soon as the workers
      have read them, so host memory holds residuals only.
      Verified: 7 CPU tests with the real STFT kernel in two workers (identical likelihoods, reload
      follows in-place changes, release removes workspace and segments, two snapshots in one pool);
      `gf_dev/card_workers/snapshot_gpu_check.py` on card 7, run-sized: identical EMRI likelihoods
      over three reloads, residuals 0.6-0.7 s per leaf, noise 12 s once per block (first use of a
      fresh segment), worker back to the generator's 7.5 GiB after release.
      Not supported (raises): containers that share external noise rows (the GB band buffer).
- [x] **3. `parallel` key:** `MultiGPUMoveBase` and `MultiGPUResidualAddRemoveMove` take
      `parallel: "serial" | "threads" | "workers"`; without it `run_threaded` decides as before.
      `run_threaded` stays true with workers (the main process's bookkeeping of accepted sources is
      threaded as today). The pool is `acs.worker_pool`, lazy, next to `acs.thread_pool`: made on
      first use in the sampling process (moves are built in `setup_recipe`, after the deep copies),
      shared by every move on that container. A pool cannot be pickled, so a later deep copy of the
      container fails loudly instead of duplicating workers.
- [x] **4. EMRI move, `parallel: workers`:** at construction each worker builds its generator from
      the class and recorded arguments of the main replica (`as_recipe` turns orbits and domain
      settings into rebuild instructions, the protocol `devicereplicas` already uses). `propose`
      loads the noise before the first leaf and releases after the last; `setup_likelihood_here`
      sends the residuals after the data terms are computed; `_compute_like_chunk` sends each split's
      rows to its worker (`_worker_likelihood`: templates + kernel + host copy in one call).
      Moves without support refuse the mode (`SUPPORTS_WORKERS`).
      Also: `EMRITDIWaveform.wave_gen` drops few's stored integrator error after every call
      (threads and workers alike), which is what kept templates and buffers alive.
      Verified: `tests/test_emri_move_workers.py` (CPU, real STFT kernel, stand-in generator):
      workers = threads = serial, bit for bit, including an empty split and a residual reload;
      `gf_dev/card_workers/move_path_gpu_check.py` on card 7 with the real EMRI generator built from
      its recipe: identical likelihoods, worker back to 7.5 GiB after release. The 8 existing test
      files that touch this code give the same result as the unchanged checkout (2 errors in
      `test_l2d_ports`, present before).
      Guard: the move marks the snapshot stale whenever it adds or removes sources
      (`_apply_cold_chain_sources`) and the workers path refuses to score until the residuals are
      reloaded, so a likelihood against old residuals is an error, never a wrong number. Read of
      `propose`: every `compute_like` (entry likelihoods, proposals, the walker-permuting swap) falls
      between a leaf's `setup_likelihood_here` and its `remove_cold_chain_sources`.
      Threaded path, what changed: `_emri_signal_op` now calls the shared stacking helper, `wave_gen`
      clears few's stored error, `parallel`/`run_threaded` are resolved in one place. EMRI generator
      outputs are unchanged: 8 of 8 output hashes equal to the unchanged checkout on card 7.
      YAML: `check_pe_move` accepts `parallel: workers` next to `run_threaded: true` (tested).
      Not verified: a whole `propose` of the real move in a run (needs the full recipe on a free
      card), more than one card, `batch_size_per_gpu` with workers on a card.
      **Host memory, to settle before step 5:** a worker with the EMRI generator built holds
      13.6 GiB resident (0.42 GiB when idle). Seven workers are ~95 GiB on top of the job's current
      76 GiB (`MemoryUsage`), against `request_memory = 120 GB`, plus ~12 GiB of residual segments.
      Either the request goes up or the main process stops keeping its own seven EMRI replicas.
- [ ] **5. Verification (needs two free cards):** likelihoods identical to the threaded path on
      stored run coordinates; measured templates per second against threads; memory per card
      before, during and after a block; a short end-to-end run of the EMRI block.
- [ ] **6. Cross-check in production mode:** every N iterations recompute a few likelihoods in the
      main process and compare (reuse `iters_compare_likelihood`).
- [ ] **7. MBH move:** same steps, plus the JAX arena accounting. Only after step 5 shows the gain.
- [ ] **8. Docs and YAML reference:** `parallel` in the block templates and `docs/conventions.md`.

## Gates

- After step 0: if the one-card workspace cannot be built cleanly from snapshot arrays, stop and
  rethink before writing the pool.
- After step 5: adopt for EMRI only if the measured speed-up is clear (ceiling is about 3.5x the
  current rate) and likelihoods match.

## Step 0 results (card 7, shared with another user's job, 2026-12-01)

Run-sized snapshot for 6 walkers: residual 1.65 GiB + noise 4.95 GiB, stored run coordinates.

- **Likelihoods:** worker and main process bit-identical (6 of 6).
- **Workspace:** `STFTComputationGroup` builds from plain arrays through a small stand-in for the
  container (`OneCardHost` in `spike_common.py`); no `AnalysisContainer` objects are needed.
  The data terms are six numbers, so the main process sends them; the worker does not recompute them.
- **Transfer, steady state** (shared-memory segments reused): card -> host 0.11 s residual, 0.31 s
  noise; host -> card in the worker 0.94 s for both. First use of a segment: ~13 s (page touching),
  so the segments must be created once and kept.
- **Speed:** 6 templates + likelihood take the same time in the worker as in the main process.
- **Worker start-up:** 80-140 s (imports + generator). Once per run.
- **Memory:** the EMRI generator alone holds 6.0 GiB after build and 7.4-8.8 GiB after calls, in
  whichever process owns it. After release the worker returns to 7.4 GiB.
- **Release needs one extra line.** FEW's integrator keeps the exception of its last failed step
  (`Integrate.last_error`). Its traceback holds every calling frame, so the templates and the
  workspace stayed alive (17 GiB instead of 7.4). Setting `last_error = None` after the call fixes
  it without changing FEW. The same retention exists in the threaded run today (it pins the
  caller's local arrays at the time of the last failed step); size there not measured.
- **The worker must cap the FFT plan cache** (`limit_fft_plan_cache`), as every thread does today.

Not tested: two cards at once (speed-up), the MBH generator, a real container's noise layout
(`external_noise_rows`).

## Review

(to be filled in)

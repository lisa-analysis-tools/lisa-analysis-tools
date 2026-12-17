# Plan: one worker process per card for the MBH and EMRI moves

Status: draft approved 2026-12-01; steps 0-4 and 5b done (verified on one card only). Steps 5-8 not started. Worktree `card-workers`, branch `feat-card-workers`.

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
      **Whole `propose` in a real run (card 7, 2026-12-01):** `gf_dev/card_workers/make_run_check.py`
      writes two cut-down run folders (EMRI + PSD, two EMRI sources, 6 walkers, two iterations) that
      differ only in `parallel`. Both ran to the end through `scripts/run_global.py`. In workers mode:
      no error, no stale-snapshot refusal, no non-finite likelihood, and the move's own expose
      invariant (workers' entry likelihoods against the main container's, checked at every leaf) raised
      no warning. EMRI move: 51 s threaded, 75 s with workers (first leaf 50 s with the noise load and
      first use of the segments, second leaf 25 s as threaded); one card, so no gain expected.
      The two chains are not equal and cannot be: the PSD chain already differs at iteration 0, before
      the EMRI move runs, so the run is not reproducible from its seed.
      **Host memory:** the EMRI generator costs ~5.3 GiB resident in whichever process builds it.
      A worker first measured 13.6 GiB because cupy kept the pinned staging buffer of the snapshot
      upload; the workers now free it after each load: 5.0 GiB measured (6.7 GiB while its template
      segment exists, after 5b).
      Budget for a seven-card workers run of the EMRI block, against `request_memory = 120 GB`:
      | item | GiB | status |
      |---|---|---|
      | the job today (`MemoryUsage`, seven EMRI replicas in the main process) | 76 | measured |
      | six main-process replicas no longer built (5b) | -32 | by construction, not measured |
      | seven workers with their generator | +35 | measured per worker |
      | residual segments, kept between leaves | +12 | measured per card |
      | template segments, until the block is released | +12 | measured per card |
      | total | ~103 | 135 if the saving does not materialise |
      So the request should go up for the first multi-card run, until the saving is measured.
- [x] **5. Verification (needs two free cards):** likelihoods identical to the threaded path on
      stored run coordinates; measured templates per second against threads; memory per card
      before, during and after a block; a short end-to-end run of the EMRI block.
      **Done on three cards (0, 1, 2; free) on 2026-12-07, at the production load per card.**
      Runs: `make_run_check.py <run> <scratch> emri|mbh --cards 3 --ntemps 12 --sources 3 --repeats 20|40`
      (18 walkers x 12 temperatures = 216 proposals per repeat, 72 per card as in the 7-card run),
      one run per setting, each followed by a resume check; `run_monitor.py` sampled the cards and host
      memory every second; `summarize_runs.py` reads logs and samples. Time per repeat is taken from
      the progress bars without the first repeat (compilation); "fixed" is leaf time minus its repeats.
      | block, setting | s per repeat | proposals/s | later leaves | card-equivalents* |
      |---|---|---|---|---|
      | EMRI threads | 3.63 | 59 | 87.6 s | 1.28 of 3 |
      | EMRI workers | 1.84 | 117 | 51.7 s | 2.29 of 3 |
      | MBH threads, `fft_batch_size: 8` | 2.66 | 81 | 109.2 s | 1.83 of 3 |
      | MBH threads, `fft_batch_size: 12` | 1.73 | 125 | 74.3 s | 2.76 of 3 |
      | MBH workers, `fft_batch_size: 8` | 1.44 | 150 | 63.1 s | 2.35 of 3 |
      | MBH workers, `fft_batch_size: 12` | 1.42 | 152 | 63.1 s | 2.35 of 3 |
      *mean summed utilisation of the three cards over the later leaves (any kernel running; not throughput).
      - EMRI: workers 2.0x faster per repeat (per leaf id 1.9-2.3x; the EMRI sources differ in cost),
        1.7x per leaf with the fixed cost. MBH: workers 1.85x per repeat against the run's setting.
      - **The plan-cache finding is confirmed:** in threads mode `fft_batch_size: 12` alone makes MBH
        1.54x faster (card utilisation 90-95 % against ~60 %). Workers are still 1.2x faster than that,
        and in workers mode the batch size makes no difference (1.42 against 1.44 s): each card has its
        own process there, so a call that waits for its card holds up no other card.
      - Leaf-to-leaf scatter within a run: EMRI threads 2.95-4.32 s (by source), workers 1.53-1.89;
        MBH 2.54-2.79 / 1.44 / 1.69-1.77. All differences above are larger than it.
      - Fixed cost per leaf: the same in both modes after the first leaf (EMRI ~15 s, MBH ~6 s). First
        leaf in workers mode: + noise load (5.4 s main, 23.8 s in the workers, one card after the other,
        ~8 s per card) and the first residual load (~9.5 s). At seven cards the serial noise load would be
        ~55 s per block and iteration (inferred), against leaves of 250-750 s in production.
      - Correctness: every run ended without error, non-finite likelihood, expose-invariant warning or
        leaked segment, and every resume rebuilt likelihoods equal to the stored ones (difference 0) for
        all 18 walkers, all 3 sources of every walker having moved, on all three cards. In workers mode
        cards 1 and 2 hold no generator of the main process, so this is the first check of templates
        generated in a worker and applied on a card without a main replica.
      - Card memory, peak over the run (GiB), card 0 / cards 1-2:
        EMRI threads 34.5 / 27.9; EMRI workers 47.6 / 36.0 (main process 26.4 / 15.1 during the move,
        each worker 20.7 while proposing, 8.1-8.6 after release). MBH threads 30.5 / 29.6; MBH workers
        40.7 / 39.7 (main 16.0 / 15.1, each worker 24.5 while proposing, ~6 after release).
        So workers mode adds ~8-10 GiB per card for one block, and for EMRI another ~5 GiB on card 0:
        the main process's EMRI replica there (~11 GiB) is finding 1. Measured for one block at a time;
        a run with both blocks in workers mode (each worker holding both generators) is not measured.
      - Host memory: main process 18-20 GiB in both modes. Workers ~5-7 GiB each while proposing, with
        transients of ~10 GiB each while building the EMRI generator and while loading snapshots (the
        monitor counts mapped shared-memory pages in each process); /dev/shm up to 9.9 GiB.
      Not measured: seven cards (threads mode used 1.4 of 7 card-equivalents for EMRI in production, so
      the gain there should be larger than on three cards; inferred), both blocks in one run.
- [x] **5b. Bookkeeping templates from the workers (agreed 2026-12-02; done before step 5 because the
      other cards were busy; verified on one card only).**
      In workers mode `_apply_cold_chain_sources` asks the workers for the templates
      (`_worker_residual_templates`): the worker generates them with `waveform_gen_method`, writes the
      arrays to a segment it owns and reuses (`WorkerSegment`) and returns each signal's settings as
      class + args + kwargs; the main process rebuilds each signal on the card that owns the walker
      (`settings.associated_class(array, settings)`) and calls `acs.signal_operation` as before. The
      residual stays owned by the main process. `create_waveform_gen_replicas` builds only the main
      device's replica in workers mode (start-up / resume rebuild through `signal_gen`, diagnostics).
      Verified:
      - CPU (`tests/test_emri_move_workers.py`): for every walker the applied sign, signal type,
        settings and array are identical to the threaded path; one main replica is built.
      - Card 7, real EMRI generator (`move_path_gpu_check.py`): 6 of 6 worker templates bit-identical
        to the main generator's; 0.28 GiB each; main reads six onto the card in 1.1 s.
      - Real run (`make_run_check.py`, workers mode): no error, no expose-invariant warning.
      - Resume check (`run_full_precision.py` + `compare_resume.py`): the engine rebuilds the
        residuals from the stored state with fresh templates; its likelihoods equal the stored ones
        to the last digit for all 6 walkers, in the workers run and in the threaded baseline. The
        state had changed over the iteration (9 of 12 walker-leaf sources moved, likelihoods by
        76-2750), so a wrong, missing or stale template would show. Resolution of this check: 2e-7 in
        ln L (the values are ~1.66e9); finer agreement rests on the bit-identical templates above.
      - Negative control (`run_negative_control.py`): the same workers run with every bookkeeping
        template scaled by 1 + 1e-4 on the main side (24 templates). Its resume differs from the stored
        likelihoods by 0.06-0.34 for 5 of 6 walkers (0 for the one whose sources did not move, where
        add-back and subtraction cancel). So the resume check does fail on wrong templates, and by
        linear scaling it resolves relative template errors of about 1e-10 for sources that moved.
        The move's expose invariant does not notice a 1e-4 error (its tolerance is 1 in ln L).
      - No shared-memory warning or leak in any run log; nothing left in `/dev/shm` afterwards.
      - Every consumer of the per-card replica list was read (`rg waveform_generators` over the
        package and scripts): the threaded per-split operations (not used in workers mode), index 0
        (kept), the SOBBH move (refuses workers mode) and `get_waveforms_here` (no caller; would fail
        loudly on the length mismatch).
      - Existing tests: same result as the unchanged checkout (2 errors in `test_l2d_ports`).
      Cost measured on card 7 (shared with another user's job, 3 repeats per leaf): about +6 s per
      leaf per card (twelve template transfers and one residual snapshot), i.e. +20% there. The cost
      does not depend on the number of repeats, so for the production 50 repeats (~415 s per leaf) it
      extrapolates to about 1.5%; that figure is not measured.
      Peak memory: the worker holds all of a card's templates at once before writing them (six x
      0.28 GiB = 1.7 GiB on the card, where the threaded path holds one), next to its snapshot, and the
      template segment keeps the same 1.7 GiB in host memory until the block's snapshot is released.
      Not verified: more than one card (templates read onto a card where the main process has no
      generator; a whole multi-card `propose` in workers mode has never run), and therefore the memory
      saving itself, which on one card is zero by construction.
- [ ] **6. Cross-check in production mode:** every N iterations recompute a few likelihoods in the
      main process and compare (reuse `iters_compare_likelihood`).
- [x] **7. MBH move (done on one card 2026-12-02, before step 5 at the user's request).**
      Design agreed with the user: the workers likelihood path lives in the base
      `MultiGPUResidualAddRemoveMove`, mirroring the threaded setup (base = one batched generator call
      per split, EMRI overrides with its per-source loop):
      - `_compute_like_chunk_in_workers` and `_worker_likelihood` are in the base module; the one
        extension point is `worker_templates()`, which returns the module-level function that turns a
        split's rows into the kernel's arguments (`batched_templates` by default,
        `single_source_templates` for EMRI). `TDMBHSpecialMove` needs no code of its own.
        (2026-12-07, review finding 5: now the class attribute `templates_for_split`, used by the threaded
        path too; the EMRI override is gone.)
      - Support stays opt-in per move (`SUPPORTS_WORKERS`): the machinery is shared, but a move
        declares it only after its generator was checked in a worker (rebuilt from recorded arguments,
        identical output). True for EMRI and TD MBH; SOBBH and the bare base class refuse.
      - The threaded path was not restructured: it is the baseline of step 5. Later, threads and
        workers could run the same per-split function, which would also merge the threaded path's two
        fan-outs into one.
      Verified on card 7 (shared with another user's job):
      - CPU test: the batched workers path equals the container's kernel on the same templates and the
        per-source move, also with `batch_size_per_gpu` chunks.
      - Real PhenomTHM generator rebuilt in a worker from its recipe (JAX in the worker process), 36
        stored walkers: likelihoods bit-identical to the main process; bookkeeping templates
        bit-identical (6 of 6), 0.024 GiB each (62 segments), six read onto the card in 0.11 s.
      - Cut-down real run (MBH + PSD, `make_run_check.py ... mbh`): workers mode clean (no error, no
        expose-invariant warning, no shared-memory leak); resume check: rebuilt = stored likelihoods to
        the last digit for all 6 walkers, 12 of 12 sources having moved (threaded baseline equal too).
      - EMRI again after the move into the base class: cut-down workers run clean, resume check
        rebuilt = stored for all 6 walkers; single-card check identical as before.
      - Related existing tests: same result as the unchanged checkout.
      Measured: empty round trip to a worker 48 microseconds; one 36-template batch takes the same time
      in a worker as in the main process when both see only card 7 (1.30 vs 1.27 s, card shared; 0.54 s
      on a free card); first call in a worker 41 s (JAX compilation, once per worker and per batch
      shape, another ~30 s for the single-source shape of the bookkeeping); worker card memory: cupy
      1.3-3.9 GiB in use + JAX arena 3.6 GiB (peak 2.0) at batch 36; worker host memory 5.6 GiB.
      Not verified: more than one card, hence the speed-up. For MBH this is the open question, since
      the serial wait of the threaded run is not identified (see below).

- [x] **8. Docs and housekeeping before the merge (2026-12-07).** The `parallel` argument's docstring
      (the block reference reads it for `pe_move.kwargs`) says what workers mode covers, which moves take
      it and what it costs. `gf_dev/card_workers/` pruned to the reusable checks, with a README.
- [ ] **9. Full recipe in workers mode, from `l2d-dev` after the merge (the user's run).** Never run so
      far: the flow moves on (their trainer process next to the card workers), adaptive repeats, stage
      changes after the workers started, EMRI and MBH both in workers mode next to the GB, SOBBH and
      PSD blocks, seven cards (card 0 memory, finding 1; host memory for `request_memory`).
- [ ] **10. Workers read the residuals and noise in place (CUDA IPC; agreed with the user 2026-12-17).**
      Why: in the user's one-card gmm run (12 walkers, 713 x 8631 grid) the worker's copies are 13.2 GiB of
      its 34.6 GiB, and the noise copy takes ~14 s at the start of every MBH propose.
      Design (`cardsnapshot.py` only; the moves and the snapshot's three calls stay):
      - On a card, every load sends a fresh export of the main process's array: the CUDA IPC handle of
        the allocation that holds it (cupy's pool carves arrays out of larger allocations, so the base
        comes from `cuMemGetAddressRange`), the offset, shape, dtype and the card's PCI bus id; taken under
        the split's device after a device synchronize (the native kernels may still be writing).
      - The worker opens the handle, wraps the range as a cupy array and keeps the opened pointer on its
        `CardWorkspace`; the driver counts opens per process (probe, card 6: second open returns the same
        pointer, one close per open), so noise and residuals in one allocation, or two snapshots of the
        same container, need no table of our own. A residual reload closes the previous mapping first;
        release drops the group, then the arrays, then closes.
      - The host path (no card) keeps the copies through shared memory: there the worker's arrays are a
        snapshot, on a card they are the main process's own (`load_residuals` still syncs the cards and
        sends the data terms; `mark_stale` / `require_current` keep the order).
      - The transport is a tag in the spec, so the copy path can never write into a mapped array.
      - The pinned-buffer release after uploads goes (no uploads on a card any more).
      - The worker's own check of the card's PCI bus was dropped again: the pool already compares the bus
        ids of every worker at start-up (`verify_devices`, which nobody turns off).
      Checks (card 6, free, 2026-12-17):
      - [x] CPU tests unchanged: test_cardsnapshot, test_emri_move_workers, test_cardworkers,
            test_emri_special_move, test_l2d_recipe: 101 OK (4 skipped: the card tests).
      - [x] GPU tests in `tests/test_cardsnapshot.py` (`CARDWORKERS_TEST_GPU=<device>`): the worker equals
            the main process with both arrays in one allocation at an offset and leaves the main arrays
            unchanged; an in-place residual change is seen after `load_residuals`; two snapshots of one
            container, 3 x (load_noise, 2 x load_residuals, release), each release keeps the other
            scoring and the pool held after release is the same every block. Mutation check: a close that
            unmaps the allocation entirely makes the last test fail (the worker dies on the next read).
      - [x] `snapshot_gpu_check.py` (6 walkers, 713 x 8631 grid), committed code against IPC: three leaves
            identical to the main process in both; noise 13.77 s -> 0.26 s; residuals per leaf 5.85, 0.94,
            0.35 s -> 0.02-0.04 s; worker pool while loaded 20.05 -> 13.44 GiB (the arrays are 6.60 GiB);
            after release 7.50 GiB in both.
      - [x] `move_path_gpu_check.py` emri and mbh: likelihoods and bookkeeping templates identical to the main
            process; pool held after release as with the committed code (EMRI 7.50, MBH 1.84 GiB; the
            1.36 noted before for MBH is the pool's in-use figure).
      - [x] Export with the main process on two cards (cards 6 and 7, next to the user's run, with their
            leave; ~0.9 GiB added on card 7, 5 min limit): one split per card, one worker per card, the stub
            container (its strategy without the noise model, since the stub orbits cannot be copied to a
            second card). Both cards' arrays exported while device 0 is current, which stays current;
            workers identical to the main process on both cards; main arrays unchanged; an in-place change on
            the second card seen after the reload, the first card's results unchanged; three blocks, pool
            held after release the same. Script: `gf_dev/card_workers/snapshot_two_cards_check.py`.
      - [x] Cut-down runs (`make_run_check.py ... --modes workers`, one card, 6 walkers, 2 sources), MBH and
            EMRI, each with the resume check: rebuilt = stored for all 6 walkers, difference 0.0 in both.
            Workers mode active (one worker; noise 0.17 / 0.27 s, residuals 0.02 s per leaf). Peak card
            memory of the worker: MBH 7.87 GiB, EMRI 14.08 GiB; host segments at most 0.14 / 1.65 GiB
            (the bookkeeping templates only).
            The same MBH run on the committed code, monitored (`run_monitor.py`, peaks over the run):
            | | committed (copies) | IPC |
            |---|---|---|
            | worker, card | 14.47 GiB | 7.87 GiB |
            | card in all | 30.72 GiB | 24.15 GiB |
            | main process, card | 17.13 GiB | 17.13 GiB |
            | worker, host resident | 15.93 GiB | 6.10 GiB |
            | main process, host resident | 14.66 GiB | 9.71 GiB |
            | shared-memory segments | 4.95 GiB | 0.14 GiB |
            | noise load / first residual load | 12.2 s / 5.8 s | 0.17 s / 0.02 s |
            The card saving is the size of the arrays (6.6 GiB for 6 walkers, 1.1 GiB per walker at this
            grid), so 13.2 GiB per card in the user's 12-walker one-card run (by scaling, not measured).
            Host memory of an EMRI worker in `move_path_gpu_check.py emri`: 11.78 GiB with IPC, 11.40 GiB
            with the committed code, so removing the pinned-buffer release costs nothing there (no uploads
            on a card any more); the 5.0 / 6.7 GiB recorded in step 4 predates later changes, not checked.

### What SOBBH would need (not done)

`SOBBHSpecialMove` does not use the shared kernel: its generator computes the inner products itself
(`compute_inner_products`) from arrays it derives from the residual and the noise at each leaf
(`_data_gwtf`, `_invC_gwtf`). Pool, snapshots, bookkeeping templates and the `propose` hooks apply as
they are. Two more hooks are needed: a worker-side step after each residual load that derives those
arrays from the snapshot, and a per-split likelihood function of its own in place of the kernel-based
`_worker_likelihood` (generalising the hook from "templates" to "split likelihood").

### Finding: the plan-cache cap makes the MBH call wait for its card (2026-12-02)

Every transforming thread keeps one cuFFT plan (`limit_fft_plan_cache`, commit 84d4031c). A batch of 36
templates is transformed as 4 x 8 + 4 (`fft_batch_size: 8`): two shapes, so the single plan is replaced
twice per call, and replacing a plan waits for the transforms in flight.
Measured on card 7, one visible card, one cached plan:
| setting | call returns after | card done at |
|---|---|---|
| `fft_batch_size: 8` (the run's) | 1.51 s | 1.51 s |
| `fft_batch_size: 12` (36 = 3 x 12) | 0.46-0.48 s | ~1.5 s |
| 8, two cached plans | 0.38-0.50 s | ~1.5 s |
Outputs with 8 and 12 are bit-identical (same hash). Making a plan costs 15 ms; the two plans are
0.10 and 0.21 GiB. Python's lock is not held during the wait (heartbeat test, one thread).
What this does and does not show: as configured, each card's MBH call returns only when its card is
done, so the move's asynchronous design (launch on every card, wait once) is not in effect. In a threaded
run that alone need not cost anything: a thread that waits with Python's lock released still overlaps
with the other cards' threads, and the lock is released here (heartbeat test, one thread). It explains the
cards taking turns (the ~440 ms serial bursts) only if the wait holds something process-wide, e.g. inside
the CUDA driver, which one card cannot show. So this is an experiment to run, not a fix: in threads mode
on two or more cards, `fft_batch_size: 12` (or two cached plans) against the current setting. If it
restores the overlap, the MBH block needs that YAML change and not workers. No earlier log settles it:
the only 7-card log from before the cap (job 17) ran one repeat per leaf.
Dropping a plan while its transforms are in flight waits for them (8 ms against 0.1 ms idle in
`cufft_plan_cost.py`): that is the mechanism of the in-call wait.

### Slip: two check scripts ran with every card visible

`move_path_gpu_check.py mbh 7` (12:14-12:18) and `mbh_worker_vs_main.py 7` (12:27-12:31) took a device
id but did not restrict `CUDA_VISIBLE_DEVICES`. Three timings of the same 36-template batch:
0.54 s on a free card with one card visible; ~1.3 s on the busy card 7 with one card visible (main
process and worker alike); 0.57-0.76 s in those two main processes, on the busy card 7 but with every
card visible. Free-card speed on a busy card means that most of that work most likely ran elsewhere,
i.e. on a production card, presumably JAX's default device (card 0). The conversion code
(`JaxBase._to_jax`) is written to keep work on the caller's cupy device, so I cannot point at the line
responsible, and I will not repeat the run to find out. At the least those processes held a JAX context
and a small arena on card 0. No effect on the production run is visible: 50 MBH repeats took 2.6-3.7 min
before, during and after; no error; memory unchanged.
A third slip of the same kind stayed on card 7: `mbh_generator_memory.py` first started JAX before
lisatools had set `XLA_PYTHON_CLIENT_PREALLOCATE=false`, so JAX reserved most of the card's free memory
for the seconds until the script failed.
All scripts in `gf_dev/card_workers/` now set the visible card before importing cupy or JAX, the run
wrappers refuse to start without it, and scripts that start JAX themselves set the preallocation flag.

### Worker memory with both blocks (measured per generator on card 7; totals are estimates)

| in a worker, per card | card memory | host memory |
|---|---|---|
| EMRI generator | 7.4-8.8 GiB | ~5.0 GiB |
| MBH generator | 1.3 GiB built, 3.9 GiB after a batch of 36 | ~5.5 GiB |
| JAX arena (MBH, batch 36) | 3.6 GiB (peak in use 2.0) | |
| CUDA context | ~0.4 GiB | |
| snapshot of the proposing block (released at its end) | 6.6 GiB in the checks (6 walkers) | residual segment 1.65 GiB |
| bookkeeping templates of a leaf | 1.7 GiB (EMRI), 0.14 GiB (MBH) | the same, until release |
The two host figures were measured in separate processes and share the libraries, so a worker with both
generators is somewhere between 6 and 10 GiB; not measured. For seven cards that is 40-70 GiB of workers,
plus ~24 GiB of segments while a block proposes, plus the main process (76 GiB today, less the replicas
it no longer builds: about -32 GiB for EMRI by construction). Ask for about 200 GB for the first
multi-card run with both blocks and measure.

### Two retention bugs found on the way (both: a stored exception keeps its traceback)

- few: `Integrate.last_error` (fixed on our side in `EMRITDIWaveform.wave_gen`, see step 4).
- gpubackendtools: resolving the `"gpu"` alias tries the CUDA backends in turn and the manager keeps the
  exception of each one that is not installed (`BackendStatusUnavailable(reason=e)`). In an MBH worker
  the first resolution happened while its first likelihood workspace was built, so that workspace and
  its 6.6 GiB of residual and noise were never freed (`mbh_worker_release_trace.py`). The workers are
  now given the container's exact backend name, which involves no failed attempt: after release an
  MBH worker is back to its generator (1.3-3.9 GiB) in every sequence tried. The same mechanism exists
  in the main process of any run, pinning whatever frames first resolved the alias; not examined.

### Single-card and CPU tests after the commits of 2026-12-02

Done:
- **Pool endurance (CPU, `pool_endurance.py`):** 200,000 round trips to two workers at 52 microseconds
  each, then 3,000 with 1 MB each way at 1 ms; host memory flat (main 431 -> 438 MiB, workers 431 -> 435).
- **A worker killed from outside mid-operation:** was reported only when the other workers had answered
  (5.0 s in the test). The pool now waits on every pipe and every worker process at once: 0.56 s.
- **The main process killed hard (SIGKILL) while its workers are busy:** the workers stayed until their
  operation ended, holding their card's memory. Each worker is now tied to the main process (the kernel
  kills it with its parent, and a watch thread leaves when the parent changes): gone after 0.1 s, and
  the shared-memory segments it owned are removed by the resource tracker. Both are unit tests now.
- **Workers never let JAX reserve their card:** a worker sets `XLA_PYTHON_CLIENT_PREALLOCATE=false`
  for itself (a memory report that touched JAX before lisatools' JAX modules had reserved 31.6 GiB).
- **Snapshots check the container's noise layout at every noise load**, not only when they are made.
  (External noise rows belong to the GB band buffers, which read rows of the shared container's noise;
  the shared container itself keeps one row per walker.)
- **One worker with both generators (`worker_both_generators.py`):** host 8.1 GiB (EMRI 5.6, +2.5 for
  MBH); card: cupy 11.2 GiB in use + JAX arena 3.6 GiB, i.e. about 15 GiB per worker for the whole run,
  plus the snapshot of the proposing block. Seven workers: 57 GiB of host memory.
- **Does a plan drop block another thread's driver allocations (`cufft_plan_drop_blocks.py`)?**
  Inconclusive: on this card the transforms finish as fast as they are launched, so no long drop wait
  could be produced in isolation.

Still possible on one card (each needs a large share of card 7, which other jobs use):
- The full recipe (GB, SOBBH, PSD, flows, with EMRI and MBH in workers mode) on one card, with the
  resume check: integration with the other moves and the shared container. About 55-60 GiB of the card.
- A soak run: both blocks in workers mode, the production ladder (12 temperatures, so real chunks of
  36), five to ten iterations, worker memory logged per iteration, resume check at the end. ~40 GiB.
- Seven MBH workers on the one card: concurrent start-up and JAX compilation with the shared caches.
- Kill tests inside a real run (a worker mid-propose; the main process): clear error, no orphans.

Only on two or more cards: the speed-up, templates read onto a card where the main process has no
generator, and the plan-cache experiment in threads mode.

Incident: the first version of `cufft_plan_drop_blocks.py` kept 300 results (62 GiB) on card 7 and hung
for ten minutes; another session's job on that card (`gmm-mode-seeding`, `step_reuse.py`) died with an
out-of-memory error at 14:45:46 and was restarted by that session. See `tasks/lessons.md`.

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

### Deep review of the branch (2026-12-02) and what was done about it

Ten findings. State after the fixes (all uncommitted on top of 6d2b0d9a):

| # | Finding | State |
|---|---------|-------|
| 1 | The main card carries the main process's generators and a worker's (card 0 at 34.5 GiB between moves already) | open: measure with the full recipe on one card first |
| 2 | `load_noise` put every card's noise in host memory at once (7 x 4.95 GiB) | fixed |
| 3 | Clearing FEW's stored integrator error could silently stop working | fixed |
| 4 | The mode was held in three fields (`_parallel`, `_run_threaded`, class default) | fixed |
| 5 | Two ways to make per-source templates (EMRI override for threads, hook for workers) | done 2026-12-07: one templates function for threads and workers, see below |
| 6 | Settings sent as hand-made (class, args, kwargs) triples in four places | fixed |
| 7 | The `propose` wrapper's load/release was untested; one test set a private flag | fixed |
| 8 | `noise_index` always equals `data_index` in the worker call | kept as it is (the user's decision, 2026-12-07) |
| 9 | The `/proc` read at worker start-up fails on macOS | fixed 2026-12-07 |
| 10 | 1,151 lines of one-off scripts in `gf_dev/card_workers/` | done 2026-12-07: reusable checks kept, README added, 15 scripts removed |

What the fixes are:
- **2:** the noise goes one split at a time through one segment that is reused (`pool.run` with
  `positions_per_split` so only that split's worker is asked). Host peak is one card's noise instead of
  all of them. The workers now read one after the other instead of at the same time. Time: writing
  into a new segment costs 1.0 s per GiB on this host and 0.05 s per GiB into one already written
  (measured with a 0.83 GiB array, host only). From that I expect seven cards to load no slower than
  with seven new segments, but this is an inference: it has not been timed on several cards.
  If a worker fails, the later workers no longer get their noise in that call; the caller sees the same
  error either way.
- **3:** `EMRITDIWaveform` looks up FEW's integrator once in `__init__` and raises a `TypeError` if it is
  not an `Integrate`; `wave_gen` clears `last_error` in a `finally`. A FEW layout change now fails at
  construction instead of bringing the 11 GiB retention back unnoticed.
- **4:** `MultiGPUMoveBase` stores `_parallel` only; `parallel` and `run_threaded` are read-only
  properties. Tests that built moves without `__init__` now call `MultiGPUMoveBase.__init__`.
- **6:** every settings object crosses a process boundary as `as_recipe(settings)` and is rebuilt with
  `.build()` (snapshot layout and bookkeeping templates). Pickling the settings objects themselves was
  rejected: some hold device arrays.
- **7:** `test_propose_serves_the_leaves_and_releases_the_workers` drives the real wrapper with a
  one-leaf stub of the parent `propose`, for a normal return and for an exception; it fails without the
  noise load and without the release. The missing-noise test now uses `pool.drop`.

**5 was deferred until the multi-card baseline, then done (2026-12-07).** The EMRI `_compute_like_chunk`
override was not only a second way to make templates: it also skipped the base class's emptying of the
memory pool after each chunk. Now:
- `MultiGPUResidualAddRemoveMove.templates_for_split` (class attribute, `batched_templates` by default,
  `single_source_templates` for EMRI) is the one function that turns a split's rows into the kernel's
  arguments, in the threads (base `_compute_like_chunk`) and in the workers (`_worker_likelihood`). The EMRI
  override, `_emri_signal_op` and the `worker_templates()` method are gone; the threaded path hands the
  generators host rows, as the EMRI override did (`prepare_inputs` stays for `get_waveforms_here`).
- The emptying keeps each move's behaviour: `EMPTY_POOL_PER_CHUNK` (True in the base class, so the MBH
  move still empties after each chunk; False for EMRI). The question whether MBH needs it stays open: one
  line to flip; the workers never empty per chunk and held their memory in the three-card runs.
- The threaded path keeps its two fan-outs (templates, then kernel) and the main thread's synchronize.
- Checked: `threads_path_gpu_check.py` on one card with the real generators (EMRI 12 rows,
  `batch_size_per_gpu` 5; MBH 36 rows, no batching), before and after: likelihoods identical bit for bit,
  same time per call (EMRI 2.94 / 2.93 s, MBH 0.56 / 0.55 s), same pool memory. CPU tests: the batched
  base path is now also tested in serial and threads mode.

**9:** `_resident_bytes()` returns `None` without `/proc`; the ready line then says "unknown". Tested with a
worker whose start-up cannot read `/proc`.

**Found on the way (2026-12-07):** `snapshot_gpu_check.py` sets `CUDA_VISIBLE_DEVICES` from its own first
argument when imported, and `move_path_gpu_check.py emri|mbh <card>` imported `MainSide` from it (since
25fa7f5a), which overwrote the variable with `'emri'`/`'mbh'`. That tool still worked (its runs on
2026-12-02 and 2026-12-07 are fine): the lisatools imports before it start CUDA with the right card, in the
main process and in each worker, which re-imports the script. A new script that imported `MainSide` first
saw no card. `MainSide` now lives in `emri_common.py`, which sets nothing.

Checked after the fixes: 14 test modules on CPU (340 tests; the same two errors in `test_l2d_ports`
that the unchanged main checkout gave on 2026-12-01), and `move_path_gpu_check.py emri 7` and `mbh 7`
(likelihoods and bookkeeping templates identical to the main process's, worker back to 7.4 GiB / 1.4 GiB
after release). That script uses a stand-in for the container (`MainSide`) and its reply format had to
follow finding 6 (`recipe.build()`).
A whole `propose` against the real container, after the fixes: the cut-down EMRI + PSD runs
(`make_run_check.py`, card 7) in threads and in workers mode. Both ended without error, stale-snapshot
refusal, non-finite likelihood or expose-invariant warning, and each resume rebuilt likelihoods equal to
the stored ones to the last digit for all 6 walkers (difference 0). No segment left in `/dev/shm`.
EMRI move 60 s threaded and 90 s with workers, on a card another job kept at 100 % (51 s and 75 s on
2026-12-01), so no timing conclusion. Not re-run after the fixes: the MBH cut-down pair.

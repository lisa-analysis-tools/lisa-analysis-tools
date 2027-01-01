# Monitor memory audit and build guard (2026-10-20)

## Why this exists

The 9mo production job 795 (4 compute ranks on 2 nodes, cyclic placement: node A
= ranks 0 head, 2, 4 saver; node B = ranks 1, 3, 5 = the dedicated monitor rank)
was SIGKILLed by the kernel OOM killer on node B after 8 h 10 min. Hydra
reported rank 1 (compute) and rank 5 (monitor) killed by signal 9, with no
traceback. A monitor page + snapshot build had started at 02:50:43, right after
save 70, and the kill came about 80 s later. The builds after saves 40, 50 and
60 of the same job had completed. The head's RSS stayed flat at 70 GB the whole
job.

Two facts frame the fix:

- The kernel kills the largest process, which here is a ~70 GB compute rank,
  even when another process did the allocating.
- If the monitor rank itself dies, hydra tears the whole job down.

So a monitor build must never be able to take down a compute rank or the job.
Mike asked for two things: "implement a guard against that and audit the
monitor so we can do smaller data reads". This file is the audit. The guard is
`src/lisatools/globalfit/monitor/buildguard.py`.

Nothing in this file was observed on the cluster. Every `/proc`, rlimit and
`oom_score_adj` behaviour described below is **unverified on Linux**: the code
was developed and tested on macOS, where those parts are no-ops. See
"Unverified" at the end.

## 1. The guard

The monitor rank (`monitor/rank.py::run_monitor_rank`) no longer builds in its
own process. Each page + snapshot build runs in a **child process**:
`python -m lisatools.globalfit.monitor.buildguard --child RUN_DIR`. The child is
a fresh interpreter, not an MPI rank, and it runs the same
`hooks.build_products` as before.

| piece | where | what it does |
|---|---|---|
| child environment | `buildguard.child_env` | Drops `PMI_*`, `PMIX_*`, `HYDI_*`, `HYDRA_*`, `OMPI_*`, `OPAL_*`, `PRTE_*`, `MPI_LOCALRANKID`, `MPI_LOCALNRANKS`. `globalfit/run.py` imports `mpi4py` at module level; without this, a stray import in the child would try to join the job through a closed PMI descriptor. Sets `PYTHONUNBUFFERED=1` so a killed child does not lose its last log lines. |
| OOM score | `_memprobe.apply_child_limits`, in the child | Writes `1000` to `/proc/self/oom_score_adj`. Raising your own score needs no privilege. When the node runs short, the kernel then picks the build first. |
| data limit | same | Sets the soft `RLIMIT_DATA` to the limit. Since Linux 4.7 this counts every private writable mapping, including anonymous `mmap`, which is where numpy puts large arrays, so an oversized read raises `MemoryError` inside the child. On kernels before 4.7 it falls back to `RLIMIT_AS` = limit + the child's current `VmSize`. Trade-off of `RLIMIT_AS`: it also counts reserved-but-untouched address space (thread stacks, allocator arenas, a JAX or CUDA reservation), which could trip it spuriously and cost one build. |
| parent death | same | Sets `PR_SET_PDEATHSIG=SIGKILL` (via `ctypes`, best effort), so the child dies if the monitor rank is killed. |
| watchdog | `buildguard.run_build_child`, in the parent | Polls every `GF_MONITOR_POLL_S`: the child's RSS from `/proc/<pid>/status` `VmRSS` (`ps -o rss=` off Linux) and the node's `MemAvailable` from `/proc/meminfo`. If the RSS passes the limit, or `MemAvailable` falls below the floor, it SIGKILLs the child's pid and never its own. It reaps the child with `wait4` (bounded wait). The wall limit stops a wedged build, such as a hung NFS read. |
| outcomes | `rank._guarded_build` | `ok` is counted and logs the peak RSS (the larger of `wait4`'s `ru_maxrss` and the largest polled RSS). `aborted`, `timeout`, `memory` (MemoryError, child exit 11), `failed` (any other exit, including a kernel kill) and `spawn_failed` are all WARNINGS; the loop goes on to the next build. `nothing` (both products switched off, exit 10) is not counted. Nothing raises into the rank. |
| notices during a build | `rank._drain` | The parent keeps receiving save notices while it polls the child. |

### Knobs

| knob | default | meaning |
|---|---|---|
| `GF_MONITOR_BUILD_CHILD` | `1` | `0` restores the in-process build on the monitor rank. The CLI and the saver-rank hook never used the child. |
| `GF_MONITOR_MEM_LIMIT_GB` | `min(48, 25 % of MemAvailable at build start)`; 48 when MemAvailable is unknown | Both the child's rlimit and the watchdog's RSS threshold. |
| `GF_MONITOR_MIN_AVAIL_GB` | `32` | Kill the child when the node's `MemAvailable` drops below this. `0` turns it off. |
| `GF_MONITOR_BUILD_TIMEOUT` | `2 x GF_MONITOR_TIMEOUT`, i.e. 3600 s with the launchers' 1800 | Wall limit of the whole child (page + snapshot). `0` = none. 9mo builds took 1,407-1,501 s in job 773. `GF_MONITOR_TIMEOUT` keeps its old meaning for the page. |
| `GF_MONITOR_POLL_S` | `1.0` | Watchdog poll interval. |
| `GF_MONITOR_READ_CAP_GB` | `4` | Page read budget; see section 4. |
| `GF_MONITOR_LOG_TEXT_CAP_MB` | `512` | Ceiling on the kept log text; see section 4. |

### Log lines

Monitor rank:

```
[GF_MONITOR_RANK] build after save 70 starting in a child: node MemAvailable 212.4 GB, child limit 48.0 GB, abort below 32.0 GB available (timeout 3600 s).
[GF_MONITOR_RANK] page+snapshot after save 70 in 1495.2 s, peak RSS 6.1 GB; node MemAvailable 208.9 GB at the end (212.4 GB at the start).
[GF_MONITOR_RANK] build after save 80 ABORTED: child RSS 48.3 GB / node available 160.2 GB (limit 48.0 GB, floor 32.0 GB; child RSS 48.3 GB over the 48.0 GB limit) -- the run is unaffected. node MemAvailable 205.0 GB at the end (209.0 GB at the start).
[GF_MONITOR_RANK] build after save 90 failed in the child after 312.0 s (child killed by signal 9 (the kernel OOM killer, or an external kill); peak RSS 30.2 GB) -- the run is unaffected. ...
```

Build child:

```
[GF_MONITOR_BUILD] child pid 12345: oom_score_adj 1000, rlimit ('RLIMIT_DATA', 51539607552), parent-death signal on
```

Every compute rank logs from the fan-out serve path (`moves/walkerfanout.py::gf_serve`).
It writes a line when its RSS or the node's `MemAvailable` has moved by more than
2 GB since its last line (but not within 30 s of that line), and at least every
10 min:

```
[GF_MEM] r1 rss 70.3 GB node_avail 212.4 GB
```

## 2. Method

1. **Every store read.** I ran the unmodified generator in-process on the 9mo
   extract
   (`snap9mo_t15/gf_prod_9mo_v9/gf_prod_9mo_testing_extract.h5`: iteration attr
   1,008, store capacity 2,871 rows) with `h5py.Dataset.__getitem__` wrapped.
   The wrapper recorded each read's dataset, selection, bytes returned, chunk
   layout and calling line: 4,093 reads at 166 call sites. An extract keeps
   the full store's shapes (only the last rows hold data; the rest read back as
   zeros), so the size of every read is exactly the full store's at NIT 1,008.
   I then scaled them to NIT 1,478 (job 795), to NIT 1,500 and to a 2,900-row
   store (the 9mo capacity; the 12mo and 24mo launchers carry the same
   `NUM_ITERATIONS=2000`).
2. **Code reading** of every read site that did not fire on the extract: the
   ratchet panels, the scorecard and the RJ-per-band panel need rows the extract
   lacks.
3. **Laptop measurements.** On macOS, RSS undercounts compressed pages, so peaks
   are the lifetime maximum `phys_footprint` from `proc_pid_rusage`, or
   `ru_maxrss` where stated.

### Production shapes (from the extract's datasets)

These are 9mo shapes: 4 walkers, 20,000 GB leaves, 1,232 sub-bands, 24 GB rungs.
12mo is the same. 24mo has 25,000 leaves (`GB_NLEAVES_MAX`), so the leaf-sized
rows are 1.25x larger.

| dataset | shape (capacity 2,871) | one row |
|---|---|---|
| `sub_backend/gb/chain` | (rows, 24, 4, 20000, 9) f64 | 138 MB |
| `chain/gb` | (rows, 1, 1, 4, 20000, 9) f64 | 5.76 MB |
| `sub_backend/gb/inds` | (rows, 24, 4, 20000) bool | 1.92 MB |
| `sub_backend/gb/band_num_binaries` | (rows, 24, 4, 1232) f64 | 946 kB |
| `sub_backend/gb/d_h`, `h_h` | (rows, 4, 20000) f64 | 640 kB |
| `sub_backend/gb/band_temps`, `band_num_*`, `band_swaps_*` | (rows, 1232, 24) f64 | 236 kB |
| `inds/gb` | (rows, 1, 1, 4, 20000) bool | 80 kB |
| valve family `band_cold_logl_w`, `_max_w`, `_peak_w`, `band_shutoff_*_w`, `cap_cell_cold_ll` | (rows, 4, 1232) f64 / int64 | 39 kB |
| `band_rj_shutoff_w` | (rows, 4, 1232) bool | 4.9 kB |
| `cap_cell_leaf_cap`, `band_*` | (rows, 1232) f64 | 9.9 kB |
| source chains `chain/{mbh,emri,sobbh}` | (rows, 1, 1, 4, 6-8, 11-12) | 2-3 kB |

## 3. The audit, ranked by peak bytes

Sizes are at job 795 (NIT 1,478) unless stated. "Grows with" says what makes a
term bigger over a run.

| # | read / load | where | peak at 9mo NIT 1,478 | NIT 2,900 / 24mo | grows with | fix |
|---|---|---|---|---|---|---|
| 1 | **Every run log, whole, in one str**: the head's cumulative `globalfit_run.log`, every cumulative `globalfit_run.rank<k>.log`, the newest `slurm_stdout`. Then `"".join`, then `splitlines()` twice. | `_generator.py` log read (was `"".join(open(p).read() for p in logpaths)`), the `TIM_RE` and `mem_re` loops | **~5x the log bytes on disk.** Measured on the job-773 stdout (317 MB): the str is 629 MB at 2 B/char (the progress bars' U+2588 and a U+2713 force UCS-2; one emoji anywhere would make it 4 B/char). Peak footprint was +1,575 MB. During job 773 the head log alone was 628-670 MB (the snapshot module's own `run log N MB` lines), and the rank logs are cumulative across every launch. So at job 795 the old read was **plausibly 10-25 GB**; the exact log sizes on the cluster were not seen. | larger every save and every launch | **Streamed and filtered** (`_logs.read_tagged_lines`). 16 MB blocks; only the lines a consumer can match are kept. The `[GB_VERT` family (111 of the 126 MB of tagged lines) is folded into per-flush sums. `[GB_CELL_LL` lines are cut to their matched spans. The kept text is capped at 512 MB. Measured on the same log: **+31 MB peak, 17.2 MB text**, 31.7 s against 40.1 s before. |
| 2 | Data / template / residual block: 8 mojito L1 bricks summed on `N_TD` = 9.33 M samples (224 MB a stream), the FFT, two GB+VGB template arrays (complex, 224 MB each), and above all the residual-snapshot WDM to FD (`snapshot_wdm_to_fd`: a `(3, Nf, Nt)` pad of 224 MB and `wdm_to_fd`'s temporaries) | `_generator.py` 4040-5140 | **7.6 GB footprint** at `snapshot_wdm_to_fd` (laptop, lifetime max `phys_footprint`; `ru_maxrss` said 3.5 GB because macOS does not count compressed pages). The page's peak. The block then holds 5.3-6 GB until its arrays are deleted. | x1.33 at 12mo; x2.67 at 24mo, about **20 GB** | Tobs only, not rows | **One channel at a time** through `wdm_to_fd` (same numbers; test against the old 3-channel call). The rest of the block is unchanged: all three channels are drawn (AE combinations). |
| 3 | `wdwd` catalogue, 15.5 M rows: `GW22FrequencySSBFrame` and `Amplitude` read whole (124 MB each), plus the in-band copies | ~6983-6990 | ~0.4-0.6 GB | fixed | catalogue | Not changed. |
| 4 | L1 orbits: `ltts[:N_TD+20000]` for 6 links (75 MB each), plus the C++ copy | 4236 | ~0.5-0.9 GB | x Tobs | Tobs | Not changed (already windowed). |
| 5 | Snapshot extract, whole copies: every unlisted dataset under `SIZE_CAP` (600 MB) and `inds/gb` (`FULL_ALWAYS`) were read with `src[name][...]` | `_store_extract.extract` | up to 600 MB per dataset. `inds/gb` is 230 MB at capacity 2,871 (24mo: ~290 MB); the valve family is 113 MB each at capacity. | with the store's capacity | capacity | **Row blocks of at most 64 MB**, aligned to the source's row chunks. Same shape, dtype, gzip and auto chunks. Content was checked identical against the old whole read (test). |
| 6 | Valve family `_opt(sub, ...)[:NIT]`: `band_cold_logl_w` (read twice), `_max_w`, `band_shutoff_streak_w`, `band_shutoff_reset_w`, `band_stage_w` and `cap_cell_leaf_cap_w` (when present), `band_rj_shutoff_w` (bool, x3), plus `band_num_binaries[:NIT, 0]` (whose chunks span 2 rungs, so it decompresses 2x) | 2444-3252 | 6 x 58 MB, about **350 MB** live together (measured 39.7 MB each at NIT 1,008) | ~690 MB | rows | **Freed after their panels** (`globals().pop`), instead of living until the page is written. |
| 7 | `inds/gb[0:NIT, 0, 0]`: the page's `gb_inds` plus the glance block's own read (`_short.read_store`) | `_row` at 978; `_short` 386 | 2 x 118 MB (measured 80.6 MB each at 1,008) | 2 x 232 MB (24mo 2 x 290 MB) | rows | Kept: bool, under the read cap. |
| 8 | Snapshot extract, last-K rows: `sub_backend/gb/chain` one row at a time (keep 5); cold chains keep 12 | `_store_extract` | 138 MB (one row) | 173 MB at 24mo | fixed | **Confirmed**: only rows `[it-K, it)` are read (test). |
| 9 | Noise brick `noise_estimates/XYZ` (731, 1000, 3, 3), read twice | `erebor/noise.py:918` | 2 x 105 MB | fixed | | Not changed. |
| 10 | Per-row loops: `chain/gb[i,0,0,:,:,1]` for every row (the GB leaf-count-in-band panel), the ratchet scorecard's row scan, `_cell_counts`, `_leaf_f0`, the pooled windows (30 rows of `chain/gb`, one at a time) | 1701, 5603, 2075, 5883, 775 | 640 kB to 5.8 MB transient per row. Decompressed I/O is about 1 GB per page at 1,478 rows (n = 1,567 row reads at 1,008). | I/O grows with rows, memory does not | rows (I/O) | Not changed (memory-bounded). |
| 11 | Per-sub-band history `band_history`: at most ~800 rows of f0, `d_h`, `h_h`, kept as `BAND_HIST` (rows, 4, 1232) f64 + f32 | 1918 | ~50 MB | bounded (400-row raster cap + 300 strided + 100 zoom) | | Already bounded. |
| 12 | psd / galfor / vgb chains `[:NIT]`, caps `[:NIT]`, source dropdowns `chain/{mbh,emri,sobbh}[:NIT]` + `d_h` / `h_h` | 575-614, 1055, 2044, 8834 | ~60 MB together (largest is vgb chain, 10.6 MB at 1,008) | ~120 MB | rows | Not changed. |
| 13 | Short page: head-log tail scan | `_short.read_live` | at most 256 MB of bytes plus tagged lines | bounded | | Already bounded. |
| 14 | `gpu_util_*.csv`, the last three, parsed into lists | 8145 | tens of MB | job length | | Not changed. |

**What could reach tens to hundreds of GB.** Only item 1, the run logs. Its
peak was about 5x the bytes of the head log, the rank logs and the newest stdout
together, and those grow with every save and every launch. No store read in
the page, the extract or the short page returns more than ~0.3 GB at
production shapes. The exception would be a future `[:NIT]` / `[()]` of a
per-row dataset with large trailing dims:

- `sub_backend/gb/chain[:1478]` = 204 GB
- `chain/gb[:1478]` = 8.5 GB
- `sub_backend/gb/inds[:1478]` = 2.8 GB

`_safe` and `_opt` will do exactly that for any key they are handed. They now
refuse it (section 4).

**The incident.** The builds after saves 40, 50 and 60 completed, and the kill
came ~80 s into the next one. On the laptop, the generator reaches the log read
about 10 s in and the data block about 50 s in. On the cluster both come later
(the store is on NFS), so both fall inside 80 s. Item 1 is the only term that is
both large enough and growing. Node B also held two ~70 GB compute ranks, and
nothing logged their memory. The cause is therefore **not proven**. The
`[GF_MEM]` lines exist so that the next one is.

## 4. What changed in the reads

| change | file | content change? |
|---|---|---|
| Streamed, filtered log read. Each kept line is a universal-newline line (`\r` and `\r\n` end a line, as the text-mode read did). Lines of the `[GB_VERT` family with no other tag are folded into synthetic `[GB_VERT <move>] proposed P accepted A`, `ALL-RUNGS on, N pair(s) dropped` and `T<i>-T<j>: a/p` lines. The sums are flushed before every launch marker (so the rewind cut stays exact) and at the end of each file. `[GB_CELL_LL` lines with no other tag keep only their two consumers' match spans. The kept text is capped at `GF_MONITOR_LOG_TEXT_CAP_MB`; past the cap the oldest lines go and the page says so in Notes. | `_logs.py`, `_generator.py` log read | **None for the panels.** The test finds every consumer of `log_text` in the generator's AST (24) and runs it on a corpus (progress-bar `\r`, CRLF, undecodable bytes, non-ASCII): every one gives the same matches as the whole-file read. For the folded family it gives the same sums, which is all the page uses (pinned). On the **real job-773 stdout**, every non-folded consumer matched identically. The folded sums matched too: proposed 27,551,833, accepted 8,450,395, dropped 683,087, 12 rung pairs. The one raw difference is `tm_rj`: its `[^|]+` runs past the end of the fan-out-degenerate `total=... \| ` line into whatever later line carries a `|`. The breakdown bars it feeds were identical on that log. Its junk-prone tail feeds only `RJ_STATS["gbt_counters"]`, which nothing reads (pinned). |
| Read budget: `_over_read_cap` sizes a selection with h5py's own selection arithmetic before any byte is read. `_safe`, `_opt` and `_row` refuse anything over `GF_MONITOR_READ_CAP_GB` (default 4) and put the reason on the page (MISSING / torn-rows note). | `_generator.py`; `_short.GEN_HELPER_DEPS` brings the helper along wherever `_row` / `_safe` / `_opt` are reused by name | None at production shapes: the largest legitimate read is ~0.3 GB. |
| The valve family is freed after its panels. | `_generator.py` (after 5b-3) | None. |
| `snapshot_wdm_to_fd` puts one channel at a time through `WDMSignal.wdm_to_fd`, instead of all three together. | `_generator.py` | None: each channel is transformed independently; the test compares against the old 3-channel call (to 1e-13 relative). |
| The extract copies whole datasets above 64 MB in row blocks of at most 64 MB. | `_store_extract.py` | None: same content, shape, dtype, compression and chunks (test against the old path). |

**No panel changed resolution**: nothing was strided. The history panels that
read every row (the leaf count in band, the scorecard) already hold one row at a
time; their cost is I/O, not memory.

**Not done.** Per-figure try/except for the top-level panels (lnL, noise, leaf
count) was not added. Their arrays are small, most later sections already sit in
`try / except Exception` (which catches `MemoryError`), and the child makes any
uncaught `MemoryError` cost one page. One more limit: under the child,
`GF_MONITOR_SUBPROCESS=1` would start a grandchild. The grandchild inherits the
rlimit and `oom_score_adj`, but the watchdog does not watch its RSS.

## 5. Measured, before and after (laptop, 9mo extract)

| measurement | before | after |
|---|---|---|
| log read, job-773 stdout (317 MB): peak footprint above baseline | +1,575 MB | +31 MB |
| log read: text held | 629 MB (314 M chars) | 17.2 MB (8.6 M chars; 48,871 lines kept, 215,679 folded) |
| log read + two `splitlines` passes: wall | 40.1 s | 31.7 s |
| whole page on the 9mo extract (NIT 1,008; one 317 MB log) | `ru_maxrss` 3.54 GB, 331 s; 37 plots + 11 VGB corners, missing=28 | see the note below |

On this extract the whole-page peak sits in item 2 (the data / residual block),
not in the log read: the extract carries one job's stdout and no head or rank
logs. The production page carries the cumulative logs, so the gain there is
larger than this table shows.

## Unverified

- **All Linux behaviour.** That covers `/proc/<pid>/status` RSS polling,
  `/proc/meminfo` MemAvailable, `oom_score_adj` = 1000 being accepted
  unprivileged on the compute nodes, `RLIMIT_DATA` turning a large numpy
  allocation into `MemoryError`, the `RLIMIT_AS` fallback, `PR_SET_PDEATHSIG`,
  and `[GF_MEM]` lines appearing in the job log. The Linux-only test
  (`RealLinuxLimitsTest`) is skipped on macOS.
- **The child in a hydra job.** I have not checked that a child started by
  `subprocess` from an MPI rank on Azure H100 nodes (vfork + exec) runs cleanly,
  or that the scrubbed environment keeps an `mpi4py` import in the child from
  touching the job.
- **Cluster log sizes**, and therefore item 1's production peak. The head log
  was 628-670 MB during job 773; the rank logs were not seen.
- **Wall time** of the streamed read on NFS. It took 31.7 s on the laptop's SSD
  for 317 MB, including the two `splitlines` passes.
- **The incident cause** (section 3).

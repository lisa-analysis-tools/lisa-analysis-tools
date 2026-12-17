# Checks for `parallel: workers` (card worker processes)

Tools to check the workers mode of the multi-card source moves (`EMRISpecialMove`, `TDMBHSpecialMove`)
against the threaded mode. Design, measurements and history: `tasks/todo_card_workers.md`.

## Rules for running them

- Every script that touches a card makes only its card(s) visible (`CUDA_VISIBLE_DEVICES`) before cupy or
  JAX are imported, and addresses them from 0. Pass the physical card; most default to card 7.
  On a card someone else uses, read its free memory first and run under `timeout`.
- In a git worktree, put `wt_site` on the path so that this process and the spawned workers import the
  worktree's `lisatools`, not the one installed in the venv:
  `PYTHONPATH=gf_dev/card_workers/wt_site python gf_dev/card_workers/<script> ...`

## Whole runs: does a whole `propose` keep the residuals right, and how fast is it?

| script | what it does |
|---|---|
| `make_run_check.py` | writes cut-down run folders from a production one, one per mode (`threads`, `workers`): one source block plus psd, two iterations; `--cards`, `--ntemps`, `--sources`, `--repeats`, `--fft-batch-size` |
| `run_full_precision.py` | `scripts/run_global.py` printing numpy at full precision (the resume's `initial log likelihood`) |
| `compare_resume.py` | stored likelihoods of a finished run against those of the residuals a resume rebuilds |
| `run_negative_control.py` | the same run with every bookkeeping template off by 1e-4: shows the resume check fails then |
| `run_monitor.py` | samples a run's cards and host memory every second until it ends |
| `summarize_runs.py` | per run: time per leaf and per repeat, card-equivalents, peak memory, resume check per card |

Recipe (three cards, production load per card):

```sh
python gf_dev/card_workers/make_run_check.py <production run folder> <scratch>/emri emri --cards 3 --ntemps 12 --sources 3 --repeats 20
export CUDA_VISIBLE_DEVICES=0,1,2 XLA_PYTHON_CLIENT_PREALLOCATE=false USE_HDF5_FILE_LOCKING=FALSE
# for each mode: run it (with run_monitor.py on its pid), copy its backend .h5 to <scratch>/emri/backup/,
# resume it with run_full_precision.py into resume_<mode>.log and stop it once "initial log likelihood" is logged
python gf_dev/card_workers/summarize_runs.py <scratch>/emri threads workers
```

`summarize_runs.py` reads the start of each run from `<scratch>/chain.log` (`HH:MM:SS emri/<mode>: start`).

## Single card, real generators

| script | what it does |
|---|---|
| `move_path_gpu_check.py emri\|mbh <card>` | a move's worker path against the same generator in the main process: likelihoods and bookkeeping templates bit for bit, timings, what a worker holds after release |
| `threads_path_gpu_check.py emri\|mbh <card> save\|compare <file>` | the move's own threaded `compute_like` (production batching): keeps its likelihoods, or compares them bit for bit with kept ones, e.g. before and after a change; times and pool memory |
| `snapshot_gpu_check.py <card>` | `CardSnapshot` with run-sized residual and noise; EMRI likelihoods from a worker against the main process over three leaves, load times, the worker's pool while loaded and after release |
| `snapshot_two_cards_check.py <card>,<card>` | `CardSnapshot` with the main process on two cards, one worker per card reading its card's arrays in place: likelihoods equal on both cards, an in-place change on one card seen after the reload, release (small arrays, ~0.5 GiB per process and card) |
| `mbh_fft_batch.py` | the MBH generator with `fft_batch_size` 8 and 12: identical outputs, when the call returns |
| `emri_common.py`, `mbh_common.py` | the run's generators and stored coordinates (`emri_coords.npy`, `mbh_coords.npy`) |

## CPU only

`pool_endurance.py`: many round trips through the worker pool, a worker killed mid-operation, the main
process killed while workers hold shared memory.

## Removed

The one-off investigations (step 0 spike, retention bugs, generator memory, cuFFT plan cache, a slow MBH
worker) answered their questions and were removed from the tree; their results are in
`tasks/todo_card_workers.md`. Find them with `git log --diff-filter=D --stat -- gf_dev/card_workers`.

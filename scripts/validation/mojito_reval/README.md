# Mojito re-validation on any backend (20 MBHB + 8 EMRI sources)

Reruns the 2026-12-17 CPU re-validation of the direct STFT templates at the library defaults on a
chosen backend (the GPU box: `cuda12x`) and gates the result the same way. The as-run CPU
material stays the provenance and is never written to:

- MBHB: [`docs/direct_stft/reval-2026-12-17-d6c92db8/`](../../../docs/direct_stft/reval-2026-12-17-d6c92db8/README.md)
- EMRI: [`scripts/validation/emri_run2_results/reval-2026-12-17-d6c92db8/`](../emri_run2_results/reval-2026-12-17-d6c92db8/README.md)

| File | Role |
|---|---|
| `run_mbh.sh` | MBHB, one source per process: the CPU census command (`direct_stft_run2.py --onfly-buffer defaults --tols 1e-5 1e-4 --depths 1 --scale 12 --repeat 1`) with `--backend` and the family samplers as parameters (default `array native jax`, all in one process per source so native and JAX are also scored against array) |
| `run_emri.sh` | EMRI, per source: dense production pilot cache (`emri_run2_sweep.py --phase dense`), direct template at the library defaults (`emri_direct_defaults.py`), stored L1 injection (`emri_run2_brick.py`) |
| `emri_direct_defaults.py` | the as-run CPU driver promoted: `--backend` instead of the hard-wired `cpu`, the tree is this checkout; same records, checks and gate |
| `compare.py` | tabulates a run (one or more output directories per family) next to the CPU receipts, checks that every source ran, applies the gate, exits 1 on a failure |
| `common.sh` | shell helpers of the two run scripts |

## Running

From the checkout, with a Python whose `lisatools` is this checkout's `src` (editable install;
both scripts refuse another one) and `MOJITO_DATA_PATH` set to the root of the `mojito_light_2p5s`
release, the CPU run's dataset (the drivers do not check the release). The EMRI script needs FEW's
data files present: it turns downloads off unless `FEW_FILE_ALLOW_DOWNLOAD` is set, and passes
`FEW_FILE_EXTRA_PATHS` through.

```sh
set -o pipefail  # compare.py's exit status through tee
out=$HOME/mojito-reval-$(git rev-parse --short=8 HEAD)
scripts/validation/mojito_reval/run_mbh.sh --backend cuda12x --python python --out "$out/mbh"
scripts/validation/mojito_reval/run_emri.sh --backend cuda12x --python python --out "$out/emri"
python scripts/validation/mojito_reval/compare.py --mbh "$out/mbh" --emri "$out/emri" | tee "$out/compare.md"
```

Options can also come from the environment (`BACKEND`, `PYTHON`, `OUT`, `SAMPLERS`); trailing
arguments select sources (MBHB rows 0-19, EMRI indices 0-7; default all). `--dry-run` checks the
arguments and prints the commands and exported variables without running anything. The output
directory must be absent or empty and outside the two receipt folders; there is no resume: rerun
the remaining sources into a fresh directory and pass both directories to `compare.py` (below).
Both scripts take one machine-wide lock (`$TMPDIR/lisatools-reval-heavy.lock`, override with
`REVAL_LOCK`) and refuse to start a step while another Python process of the same user above
1 GiB RSS runs (other users' processes are not counted), or when the process list cannot be read.
GPU runs export `JAX_PLATFORMS=cuda
JAX_ENABLE_X64=true` (the CPU run: `cpu`), `XLA_PYTHON_CLIENT_PREALLOCATE=false` and one BLAS/OpenMP
thread, as the CPU scripts did. The source 3 `n_side` band study of the CPU run is not included.

Each output directory holds the receipts (`row-RR.jsonl`; `dense<i>.jsonl`, `direct<i>.jsonl`,
`brick<i>.jsonl`), `logs/` (with peak memory from `time(1)` where available), `run-info.txt`
(commit, interpreter, environment, and the GPUs from `nvidia-smi` where it exists) and
`commands.txt`. The EMRI `cache/` holds the dense pixels
(about 45 MB per source) and the direct reference pixels the brick step reads.

## Gate

The same as the CPU run, against the dense reference **of the same backend**:

- MBHB, per source and sampler: at `tol=1e-5`, `within_tol` and the Run 2 noise-weighted error
  against the dense template on the same tracks <= 0.1. `tol=1e-4` is a diagnostic.
- EMRI, per source: every default row (scales 0, 1, 10) within 0.1 of the dense production template
  in the Run 2 noise-weighted norm, plus the enforced checks below.
- Complete receipts (a crash is a failure), for every source of the CPU receipts (MBHB rows 0-19,
  EMRI 0-7). `--allow-partial` lists the missing sources instead of failing (a smoke test, a
  subset); the sources that are present are gated as usual.

`--mbh` and `--emri` can be repeated to merge the directories of one census, for example after a
crash stopped a script and the remaining sources were rerun into a fresh directory:

```sh
python scripts/validation/mojito_reval/compare.py --mbh "$out/mbh" --mbh "$out/mbh-rerun" \
    --emri "$out/emri" --emri "$out/emri-rerun" | tee "$out/compare.md"
```

Per source, the copy holding the terminal record is used: for MBHB the driver's `complete` record
(passing or not); for EMRI the brick record, or the direct receipt completed with enforced-check
failures (`run_emri.sh` exit 4). An EMRI source's dense, direct and brick receipts always come from
one directory. Copies without a terminal record (a crash, a refused step) are not used and are
listed. A source with a terminal record in two directories is refused as a gate failure, with or
without `--allow-partial`: a rerun never replaces a finished receipt, passing or failing, so
compare one copy only. All merged sources of a family must come from one backend.

`compare.py` also prints, for every error, this run minus the CPU receipt (native and JAX samplers
against the CPU `array` receipt) and the largest absolute difference per error. These differences
are reported only: no GPU-versus-CPU tolerance has been set. It also reports, without gating,
whether each source's inputs equal the CPU receipt's (MBHB source grid and noise; EMRI brick file,
origin, start and segments): on another Mojito release every difference is a data difference.

## Check classification

The EMRI driver compares some quantities bitwise with the 04ea049f CPU archive
(`emri_signed_amplitude_results/head-04ea049f/`). On `cpu` every check stays enforced (exit 4,
listed in `failures`). On a CUDA backend the CPU-archive checks are recorded in `reported` and
shown by `compare.py`, but do not fail the run.

| Check | Class | Reason |
|---|---|---|
| MBHB `within_tol` (driver exit 1): worst-segment L2 <= tol and empty segments exact, direct vs same-track dense, on-the-fly, core and (native, JAX) array sampler | backend-independent | compares outputs of one process on one backend |
| noise-weighted error <= 0.1 (MBHB and EMRI) | backend-independent | the reference is the dense template of the same backend |
| EMRI theta equals 04ea049f | backend-independent | the proposals are host NumPy from the catalogue, the archived step table and a fixed seed (`emri_run2_sweep.proposals`) |
| EMRI projector and tracks hashes equal 04ea049f | backend-independent | SHA-256 of the Python sources `lisatools/stft_tracks.py` and `lisatools/sources/emri/sparse_tracks.py`, shared by every backend; a difference means the code is not the archive's |
| EMRI reordered batch bitwise equal to the singletons | backend-independent | a template must be identical alone or in a batch on every backend |
| EMRI extension hash equals 04ea049f | CPU-archive-specific | the archive hashed `lisatools_backend_cpu.pycppdetector`; the driver hashes the selected backend's binary, a different file on CUDA |
| EMRI dense pixels equal the 04ea049f hash | CPU-archive-specific | bitwise equality with CPU pixels; device FFTs and arithmetic change the rounding |
| EMRI control (recorded fill, pinned modes) reproduces the 04ea049f pixels | CPU-archive-specific | as above |

The drivers' hard errors (settings equal the signature defaults, the accumulator's
`linear_envelope` is the library default, `lisatools` comes from this checkout, pilot rows 0/1/10,
the dense cache matches the configuration, the brick's filter context) are backend-independent
and stop the run as a crash.

The extension hash pins the CPU binary of the machine that recorded the archive. A `cpu` run on
another machine fails that check unless its build is byte-identical, and then stops after its
setup record (exit 4).

#!/bin/bash
# EMRI direct STFT re-validation on the 8 Mojito sources, on any backend: the box-runnable form of
# scripts/validation/emri_run2_results/reval-2026-12-17-d6c92db8/run_emri.sh. Per source, in
# sequence and strictly one heavy process at a time: the dense production pilot cache
# (emri_run2_sweep.py --phase dense) -> the direct template at the library defaults
# (emri_direct_defaults.py here) -> the stored L1 injection (emri_run2_brick.py). The source 3
# n_side band study of the CPU run is not part of this script. Gate and comparison with the CPU
# receipts: compare.py (README.md).
#
# Usage: run_emri.sh [--dry-run] [--backend B] [--python PY] --out DIR [INDEX ...]
#   --backend   lisatools backend: cpu, cuda12x, cuda13x             (env BACKEND, default cuda12x)
#   --python    interpreter importing this checkout's lisatools      (env PYTHON, default python)
#   --out       fresh output directory: absent or empty, and outside the CPU receipt folders (env OUT)
#   --dry-run   check the arguments and print the commands; run nothing
#   INDEX ...   catalogue sources 0..7 (default all, in order)
# Needs MOJITO_DATA_PATH and FEW's data files (FEW_FILE_EXTRA_PATHS is passed through; downloads stay
# off unless FEW_FILE_ALLOW_DOWNLOAD is set). Writes OUT/dense<i>.jsonl, OUT/direct<i>.jsonl,
# OUT/brick<i>.jsonl, OUT/cache/ (dense<i>.npz, direct/direct<i>-reference.npy), OUT/logs/,
# OUT/run-info.txt, OUT/commands.txt.
# Exit: 0 every step completed (the budget is gated by compare.py); 2 usage or environment; 3 a
# crash (a receipt without its terminal record); 4 the direct driver's enforced checks failed (its
# receipt is kept); 5 refused (the lock is held or another heavy python process of this user runs).
# 3 and 4 stop the loop.
PROG=$(basename "$0")
DRY_RUN=0
BACKEND=${BACKEND:-cuda12x}
PYTHON=${PYTHON:-python}
OUT=${OUT:-}
SOURCES=()
while [ $# -gt 0 ]; do
    case "$1" in
        --dry-run) DRY_RUN=1 ;;
        --backend) [ $# -ge 2 ] || { echo "$PROG: $1 needs a value" >&2; exit 2; }; BACKEND=$2; shift ;;
        --python) [ $# -ge 2 ] || { echo "$PROG: $1 needs a value" >&2; exit 2; }; PYTHON=$2; shift ;;
        --out) [ $# -ge 2 ] || { echo "$PROG: $1 needs a value" >&2; exit 2; }; OUT=$2; shift ;;
        -h|--help) sed -n '2,23p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        --) shift; SOURCES+=("$@"); break ;;
        -*) echo "$PROG: unknown option $1" >&2; exit 2 ;;
        *) SOURCES+=("$1") ;;
    esac
    shift
done
. "$(cd "$(dirname "$0")" && pwd -P)/common.sh"

case "$BACKEND" in cpu|cuda12x|cuda13x) ;; *) die "unknown backend $BACKEND (cpu, cuda12x, cuda13x)" ;; esac
check_out
check_sources 7
preflight

export MOJITO_DATA_PATH
if [ "$BACKEND" = cpu ]; then
    export JAX_PLATFORMS=cpu  # as the CPU run
else
    export JAX_PLATFORMS=cuda JAX_ENABLE_X64=true
fi
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export FEW_FILE_ALLOW_DOWNLOAD=${FEW_FILE_ALLOW_DOWNLOAD:-0}
ENV_VARS="MOJITO_DATA_PATH JAX_PLATFORMS JAX_ENABLE_X64 XLA_PYTHON_CLIENT_PREALLOCATE OMP_NUM_THREADS
OPENBLAS_NUM_THREADS VECLIB_MAXIMUM_THREADS FEW_FILE_ALLOW_DOWNLOAD FEW_FILE_EXTRA_PATHS CUDA_VISIBLE_DEVICES"
CACHE="$OUT/cache"

commands_of() {  # DENSE, DIRECT, BRICK: the three steps of source $1, as the CPU run
    DENSE=("$PYTHON" -Bu scripts/validation/emri_run2_sweep.py
        --phase dense --coverage pilot --index "$1" --backend "$BACKEND"
        --cache "$CACHE/dense$1.npz" --out "$OUT/dense$1.jsonl")
    DIRECT=("$PYTHON" -Bu scripts/validation/mojito_reval/emri_direct_defaults.py
        --backend "$BACKEND" --index "$1" --cache "$CACHE/dense$1.npz"
        --direct-dir "$CACHE/direct" --out "$OUT/direct$1.jsonl")
    BRICK=("$PYTHON" -Bu scripts/validation/emri_run2_brick.py
        --indices "$1" --cache-dir "$CACHE" --direct-dir "$CACHE/direct" --out "$OUT/brick$1.jsonl")
}

if [ "$DRY_RUN" = 1 ]; then
    echo "# $PROG --dry-run: nothing is run. From $ROOT, one process at a time, after mkdir -p $CACHE:"
    for var in $ENV_VARS; do
        value=$(printenv "$var") && echo "export $var=$(printf %q "$value")"
    done
    for i in "${SOURCES[@]}"; do
        commands_of "$i"
        show "${DENSE[@]}"
        show "${DIRECT[@]}"
        show "${BRICK[@]}"
    done
    exit 0
fi

# shellcheck disable=SC2086
start_run $ENV_VARS
mkdir -p "$CACHE/direct" || exit 2
echo "$PROG: backend $BACKEND, sources ${SOURCES[*]}, out $OUT"
for i in "${SOURCES[@]}"; do
    commands_of "$i"
    step "src $i dense" "$OUT/logs/emri-dense$i.log" "${DENSE[@]}"
    { complete "$OUT/dense$i.jsonl" && [ -f "$CACHE/dense$i.npz" ]; } ||
        { echo "src $i dense: crashed, see its log"; exit 3; }

    step "src $i direct" "$OUT/logs/emri-direct$i.log" "${DIRECT[@]}"
    rc=$?
    if [ "$rc" = 4 ]; then
        echo "src $i direct: enforced checks FAILED (exit 4), receipt kept: $OUT/direct$i.jsonl"
        grep '"kind": "complete"' "$OUT/direct$i.jsonl" | head -1
        exit 4
    fi
    { complete "$OUT/direct$i.jsonl" && [ -f "$CACHE/direct/direct$i-reference.npy" ]; } ||
        { echo "src $i direct: crashed, see its log"; exit 3; }

    step "src $i brick" "$OUT/logs/emri-brick$i.log" "${BRICK[@]}"
    [ -s "$OUT/brick$i.jsonl" ] || { echo "src $i brick: crashed, see its log"; exit 3; }
done
echo "$PROG: all sources complete; gate them with compare.py --emri $OUT"

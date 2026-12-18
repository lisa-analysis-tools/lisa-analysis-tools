#!/bin/bash
# MBHB direct STFT re-validation on the 20 Mojito sources, on any backend: the box-runnable form
# of docs/direct_stft/reval-2026-12-17-d6c92db8/run_mbh.sh (same driver command; backend,
# interpreter, output and samplers are parameters). One source per process, strictly sequential,
# one heavy process at a time. Gate and comparison with the CPU receipts: compare.py (README.md).
#
# Usage: run_mbh.sh [--dry-run] [--backend B] [--python PY] [--samplers "S ..."] --out DIR [ROW ...]
#   --backend   lisatools backend: cpu, cuda11x, cuda12x, cuda13x   (env BACKEND, default cuda12x)
#   --python    interpreter importing this checkout's lisatools      (env PYTHON, default python)
#   --samplers  direct family samplers, one process per source       (env SAMPLERS,
#               runs them all on shared tracks; array is the oracle    default "array native jax")
#   --out       fresh output directory: absent or empty, and outside the CPU receipt folders (env OUT)
#   --dry-run   check the arguments and print the commands; run nothing
#   ROW ...     catalogue rows 0..19 (default all, in order)
# Needs MOJITO_DATA_PATH. Writes OUT/row-RR.jsonl, OUT/logs/, OUT/run-info.txt, OUT/commands.txt.
# Exit: 0 every driver exited 0; 1 a driver exited 1 (within_tol failed: a finding, the loop goes
# on); 2 usage or environment; 3 a crash (a receipt without "complete": the loop stops); 5 refused
# (the lock is held or another heavy python process of this user runs).
PROG=$(basename "$0")
DRY_RUN=0
BACKEND=${BACKEND:-cuda12x}
PYTHON=${PYTHON:-python}
SAMPLERS=${SAMPLERS:-array native jax}
OUT=${OUT:-}
SOURCES=()
while [ $# -gt 0 ]; do
    case "$1" in
        --dry-run) DRY_RUN=1 ;;
        --backend) [ $# -ge 2 ] || { echo "$PROG: $1 needs a value" >&2; exit 2; }; BACKEND=$2; shift ;;
        --python) [ $# -ge 2 ] || { echo "$PROG: $1 needs a value" >&2; exit 2; }; PYTHON=$2; shift ;;
        --samplers) [ $# -ge 2 ] || { echo "$PROG: $1 needs a value" >&2; exit 2; }; SAMPLERS=$2; shift ;;
        --out) [ $# -ge 2 ] || { echo "$PROG: $1 needs a value" >&2; exit 2; }; OUT=$2; shift ;;
        -h|--help) sed -n '2,18p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        --) shift; SOURCES+=("$@"); break ;;
        -*) echo "$PROG: unknown option $1" >&2; exit 2 ;;
        *) SOURCES+=("$1") ;;
    esac
    shift
done
. "$(cd "$(dirname "$0")" && pwd -P)/common.sh"

case "$BACKEND" in cpu|cuda11x|cuda12x|cuda13x) ;; *) die "unknown backend $BACKEND" ;; esac
[ -n "${SAMPLERS// /}" ] || die "--samplers is empty"
seen=" "
for s in $SAMPLERS; do
    case "$s" in array|native|jax) ;; *) die "unknown sampler $s (array, native, jax)" ;; esac
    case "$seen" in *" $s "*) die "sampler $s is listed twice" ;; esac
    seen="$seen$s "
done
check_out
check_sources 19
preflight

export MOJITO_DATA_PATH
if [ "$BACKEND" = cpu ]; then export JAX_PLATFORMS=cpu; else export JAX_PLATFORMS=cuda; fi
export JAX_ENABLE_X64=true XLA_PYTHON_CLIENT_PREALLOCATE=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
ENV_VARS="MOJITO_DATA_PATH JAX_PLATFORMS JAX_ENABLE_X64 XLA_PYTHON_CLIENT_PREALLOCATE OMP_NUM_THREADS
OPENBLAS_NUM_THREADS VECLIB_MAXIMUM_THREADS CUDA_VISIBLE_DEVICES"

command_of() {  # the CPU census command of one row, with this run's backend and samplers
    # shellcheck disable=SC2086  # SAMPLERS is a list of names
    CMD=("$PYTHON" -Bu scripts/mbh/direct_stft_run2.py
        --rows "$1" --onfly-buffer defaults --tols 1e-5 1e-4 --depths 1
        --family-backend $SAMPLERS --scale 12 --repeat 1 --backend "$BACKEND"
        --out "$OUT/row-$(printf %02d "$1").jsonl")
}

if [ "$DRY_RUN" = 1 ]; then
    echo "# $PROG --dry-run: nothing is run. From $ROOT, one process at a time:"
    for var in $ENV_VARS; do
        value=$(printenv "$var") && echo "export $var=$value"
    done
    for row in "${SOURCES[@]}"; do
        command_of "$row"
        show "${CMD[@]}"
    done
    exit 0
fi

# shellcheck disable=SC2086
start_run $ENV_VARS
echo "$PROG: backend $BACKEND, samplers $SAMPLERS, rows ${SOURCES[*]}, out $OUT"
findings=()
for row in "${SOURCES[@]}"; do
    tag=$(printf %02d "$row")
    command_of "$row"
    step "row $row" "$OUT/logs/mbh-row-$tag.log" "${CMD[@]}"
    code=$?
    complete "$OUT/row-$tag.jsonl" || {
        echo "row $row: no complete record (crash) - stopping; see $OUT/logs/mbh-row-$tag.log"
        exit 3
    }
    [ "$code" = 0 ] || findings+=("row $row: exit $code")
done
if [ ${#findings[@]} -gt 0 ]; then
    printf '%s\n' "$PROG: driver findings (see compare.py):" "${findings[@]}"
    exit 1
fi
echo "$PROG: all rows complete; gate them with compare.py --mbh $OUT"

#!/bin/bash
# Phase 2, MBHB direct STFT at today's defaults: one source per process, strictly sequential, resumable.
# Usage: run_mbh.sh ROW [ROW ...]   (rows in the order to run; see plan.md for the order)
# A row is done when its JSONL ends with a "complete" record (exit 1 = a tolerance gate failed: a
# finding, the loop continues). A JSONL without "complete" = crash: it is moved aside and the loop stops.
N=/Users/alessandrosantini/reps/globalift/erebor_org_setup/wt-emri-l2d-integration/.claude/worktrees/direct-stft-reval
TMP=/Users/alessandrosantini/.claude/jobs/c75107a3/tmp/reval
OUT=${MBH_OUT:-$N/docs/direct_stft/reval-2026-12-17-d6c92db8}
LOGS=$TMP/logs
mkdir -p "$OUT" "$LOGS"
cd "$N" || exit 2
[ "$(git rev-parse --short=8 HEAD)" = d6c92db8 ] || { echo "validation worktree is not at d6c92db8"; exit 2; }
ls /Volumes/as_storage/mojito/mojito_light_2p5s/catalogues >/dev/null || { echo "Mojito volume not readable"; exit 2; }
export MOJITO_DATA_PATH=/Volumes/as_storage/mojito/mojito_light_2p5s
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=true XLA_PYTHON_CLIENT_PREALLOCATE=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
for row in "$@"; do
    tag=$(printf %02d "$row")
    out="$OUT/row-$tag.jsonl"
    if [ -f "$out" ] && grep -q '"kind": "complete"' "$out"; then echo "row $row: done, skipped"; continue; fi
    if [ -f "$out" ]; then
        k=1; while [ -e "$out.partial-$k" ]; do k=$((k + 1)); done
        mv "$out" "$out.partial-$k"; echo "row $row: incomplete receipt moved to $out.partial-$k"
    fi
    start=$(date +%s)
    /usr/bin/time -l .claude/pyoverlay/py -Bu scripts/mbh/direct_stft_run2.py \
        --rows "$row" --onfly-buffer defaults --tols 1e-5 1e-4 --depths 1 \
        --family-backend array --scale 12 --repeat 1 --backend cpu \
        --out "$out" >"$LOGS/mbh-row-$tag.log" 2>&1
    code=$?
    echo "row $row: exit $code, wall $(( $(date +%s) - start )) s"
    if ! grep -q '"kind": "complete"' "$out" 2>/dev/null; then
        echo "row $row: no complete record (crash) - stopping; see $LOGS/mbh-row-$tag.log"; exit 3
    fi
done

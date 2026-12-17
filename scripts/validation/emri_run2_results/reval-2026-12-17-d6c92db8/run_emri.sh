#!/bin/bash
# Phase 2, EMRI direct STFT at the library defaults: per source, in sequence and strictly one heavy
# process at a time: dense production pilot cache -> direct at defaults -> stored L1 injection ->
# (source 3 only) the E1 band run on its own receipt band3.jsonl. Resumable.
# Usage: run_emri.sh INDEX [INDEX ...]   (env NSIDE_3="60 120": band widths of source 3's band run)
# Done means: dense: a "complete" record and its cache; direct: a "complete" record with
# "failures": [] and $CACHE/direct/direct<i>-reference.npy; band: "complete" with "failures": [];
# brick: one record. A step whose receipt lacks its terminal record (crash) stops the loop (exit 3);
# the next run moves that receipt aside (a dense receipt together with its cache; the direct npy
# stays, the driver re-checks it bytewise) and redoes the step. A direct or band run whose enforced
# checks fail exits 4: its receipt is kept and the loop stops (exit 4), also on a later rerun.
# Logs are never overwritten (a retry writes <log>-attempt<k>.log). At the end the driver, this
# script and the parser are copied next to the receipts (a differing earlier copy is kept, the new
# one numbered).
N=/Users/alessandrosantini/reps/globalift/erebor_org_setup/wt-emri-l2d-integration/.claude/worktrees/direct-stft-reval
TMP=/Users/alessandrosantini/.claude/jobs/c75107a3/tmp/reval
OUT=${EMRI_OUT:-$N/scripts/validation/emri_run2_results/reval-2026-12-17-d6c92db8}
CACHE=$TMP/cache   # job tmp, NOT /private/tmp (cleaned nightly: the archived dense caches were lost so)
LOGS=$TMP/logs
cd "$N" || exit 2
[ "$(git rev-parse --short=8 HEAD)" = d6c92db8 ] || { echo "validation worktree is not at d6c92db8"; exit 2; }
git diff --quiet HEAD -- src scripts mojito_input || { echo "tracked edits under src/scripts/mojito_input"; exit 2; }
[ -z "$(git ls-files -- "$OUT")" ] || { echo "OUT holds tracked files: $OUT"; exit 2; }
ls /Volumes/as_storage/mojito/mojito_light_2p5s/catalogues >/dev/null || { echo "Mojito volume not readable"; exit 2; }
mkdir "$TMP/heavy.lock" 2>/dev/null || { echo "$TMP/heavy.lock exists: another heavy run is active (remove it only if none is)"; exit 5; }
trap 'rmdir "$TMP/heavy.lock"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
mkdir -p "$OUT" "$CACHE/direct" "$LOGS"
export MOJITO_DATA_PATH=/Volumes/as_storage/mojito/mojito_light_2p5s
export JAX_PLATFORMS=cpu XLA_PYTHON_CLIENT_PREALLOCATE=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export FEW_FILE_ALLOW_DOWNLOAD=0
export FEW_FILE_EXTRA_PATHS="$HOME/Library/Application Support/few/v2.1.0/download"
PY="$N/.claude/pyoverlay/py"
DRIVER="$TMP/emri_direct_defaults.py"

aside() {  # move a crashed step's receipt (and its products) aside
    for f in "$@"; do
        [ -e "$f" ] || continue
        k=1; while [ -e "$f.partial-$k" ]; do k=$((k + 1)); done
        mv "$f" "$f.partial-$k"; echo "moved $f -> $f.partial-$k"
    done
}
complete() { [ -f "$1" ] && grep -q '"kind": "complete"' "$1"; }
clean() { complete "$1" && grep -q '"failures": \[\]' "$1"; }
heavy_python() {  # python processes above 1 GiB RSS (ps rss is in KiB); none of ours runs between steps
    ps -axo pid,rss,comm | awk 'NR > 1 && $2 > 1048576 {
        c = $0; sub(/^ *[0-9]+ +[0-9]+ +/, "", c); n = c; sub(/.*\//, "", n)
        if (n ~ /^[Pp]ython/) print }'
}
step() {  # step NAME LOG CMD... ; returns the command's exit code; never overwrites a log
    local name=$1 log=$2 base=${2%.log} k=2; shift 2
    while [ -e "$log" ]; do log="$base-attempt$k.log"; k=$((k + 1)); done
    local busy; busy=$(heavy_python)
    [ -z "$busy" ] || { echo "$name: refused, a heavy python process is running:"; echo "$busy"; exit 5; }
    local start rc; start=$(date +%s)
    /usr/bin/time -l "$@" >"$log" 2>&1
    rc=$?
    echo "$name: exit $rc, wall $(( $(date +%s) - start )) s, log $log"
    return $rc
}
keep_copy() {  # keep_copy FILE DIR: copy, never overwriting a differing earlier copy
    local dst="$2/$(basename "$1")" k=2
    if [ -e "$dst" ] && ! cmp -s "$1" "$dst"; then
        while [ -e "${dst%.*}-$k.${dst##*.}" ]; do k=$((k + 1)); done
        dst="${dst%.*}-$k.${dst##*.}"
    fi
    cp "$1" "$dst" && echo "copied $1 -> $dst"
}
hard_fail() {  # hard_fail NAME RECEIPT: the driver's enforced checks failed (exit 4)
    echo "$1: enforced checks FAILED (exit 4), receipt kept: $2"
    grep '"kind": "complete"' "$2" | head -1
    exit 4
}

for i in "$@"; do
    dense_out="$OUT/dense$i.jsonl"; cache="$CACHE/dense$i.npz"
    if complete "$dense_out" && [ -f "$cache" ]; then echo "src $i dense: done, skipped"; else
        aside "$dense_out" "$cache"
        step "src $i dense" "$LOGS/emri-dense$i.log" "$PY" -Bu scripts/validation/emri_run2_sweep.py \
            --phase dense --coverage pilot --index "$i" --backend cpu --cache "$cache" --out "$dense_out"
        complete "$dense_out" || { echo "src $i dense: crashed, see its log"; exit 3; }
    fi

    direct_out="$OUT/direct$i.jsonl"; npy="$CACHE/direct/direct$i-reference.npy"
    if clean "$direct_out" && [ -f "$npy" ]; then echo "src $i direct: done, skipped"
    elif complete "$direct_out" && ! clean "$direct_out"; then hard_fail "src $i direct" "$direct_out"
    else
        aside "$direct_out"
        step "src $i direct" "$LOGS/emri-direct$i.log" "$PY" -Bu "$DRIVER" \
            --tree "$N" --index "$i" --cache "$cache" --direct-dir "$CACHE/direct" --out "$direct_out"
        rc=$?
        [ "$rc" = 4 ] && hard_fail "src $i direct" "$direct_out"
        complete "$direct_out" || { echo "src $i direct: crashed, see its log"; exit 3; }
    fi

    brick_out="$OUT/brick$i.jsonl"
    if [ -s "$brick_out" ]; then echo "src $i brick: done, skipped"; else
        aside "$brick_out"
        step "src $i brick" "$LOGS/emri-brick$i.log" "$PY" -Bu scripts/validation/emri_run2_brick.py \
            --indices "$i" --cache-dir "$CACHE" --direct-dir "$CACHE/direct" --out "$brick_out"
        [ -s "$brick_out" ] || { echo "src $i brick: crashed, see its log"; exit 3; }
    fi

    nside=""; [ "$i" = 3 ] && nside="${NSIDE_3-60 120}"
    [ -n "$nside" ] || continue
    band_out="$OUT/band$i.jsonl"
    if clean "$band_out"; then echo "src $i band: done, skipped"
    elif complete "$band_out"; then hard_fail "src $i band" "$band_out"
    else
        aside "$band_out"
        # shellcheck disable=SC2086  # NSIDE_3 is a list of integers
        step "src $i band" "$LOGS/emri-band$i.log" "$PY" -Bu "$DRIVER" \
            --tree "$N" --index "$i" --cache "$cache" --out "$band_out" --n-side $nside
        rc=$?
        [ "$rc" = 4 ] && hard_fail "src $i band" "$band_out"
        complete "$band_out" || { echo "src $i band: crashed, see its log"; exit 3; }
    fi
done
for f in "$DRIVER" "$TMP/run_emri.sh" "$TMP/parse_reval_emri.py"; do keep_copy "$f" "$OUT"; done

# Shared by run_mbh.sh and run_emri.sh (sourced, not run). Bash 3.2 compatible (macOS /bin/bash).
# The caller sets PROG and parses its options into DRY_RUN, BACKEND, PYTHON, OUT and SOURCES.

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
ROOT=$(cd "$HERE/../../.." && pwd -P)
# the as-run CPU receipts (provenance): never written to
RECEIPTS="$ROOT/docs/direct_stft/reval-2026-12-17-d6c92db8
$ROOT/scripts/validation/emri_run2_results/reval-2026-12-17-d6c92db8"
# one heavy re-validation run per machine, shared by both scripts
LOCK_DIR=${TMPDIR:-/tmp}
LOCK=${REVAL_LOCK:-${LOCK_DIR%/}/lisatools-reval-heavy.lock}
LOCK=${LOCK%/}

die() { echo "$PROG: $*" >&2; exit 2; }

abs_path() {  # absolute physical path of $1, which need not exist yet
    local path=$1 rest=""
    case "$path" in /*) ;; *) path="$PWD/$path" ;; esac
    path=${path%/}
    while [ ! -d "$path" ]; do
        rest="/$(basename "$path")$rest"
        path=$(dirname "$path")
    done
    case "$rest" in */..|*/../*|*/.|*/./*) die "--out must not contain . or .. below its first missing directory" ;; esac
    printf '%s%s\n' "$(cd "$path" && pwd -P)" "$rest"
}

check_out() {  # sets OUT to an absolute path; refuses a non-empty directory and the receipt folders
    [ -n "$OUT" ] || die "--out DIR (or OUT=DIR) is required"
    OUT=$(abs_path "$OUT") || exit 2
    local receipt
    while IFS= read -r receipt; do
        receipt=$(cd "$receipt" && pwd -P) || die "receipt folder $receipt is missing"
        case "$OUT/" in "$receipt/"*) die "$OUT is inside the CPU receipt folder $receipt" ;; esac
    done <<EOF
$RECEIPTS
EOF
    if [ -e "$OUT" ]; then
        [ -d "$OUT" ] || die "$OUT exists and is not a directory"
        [ -z "$(ls -A "$OUT")" ] || die "$OUT exists and is not empty; choose a fresh directory"
    fi
}

check_sources() {  # check_sources MAX: default 0..MAX; else integers in 0..MAX, each once
    local s n seen=" " checked=()
    [ ${#SOURCES[@]} -gt 0 ] || SOURCES=($(seq 0 "$1"))
    for s in "${SOURCES[@]}"; do
        case "$s" in ''|*[!0-9]*) die "source '$s' is not an index" ;; esac
        n=$((10#$s))
        [ "$n" -le "$1" ] || die "source $s is out of range 0..$1"
        case "$seen" in *" $n "*) die "source $s is listed twice" ;; esac
        seen="$seen$n "
        checked+=("$n")
    done
    SOURCES=("${checked[@]}")
}

preflight() {  # tree, data and interpreter checks; fatal for a real run, warnings for --dry-run
    local problems=()
    cd "$ROOT" || exit 2
    git diff --quiet HEAD -- src scripts mojito_input ||
        problems+=("tracked edits under src/, scripts/ or mojito_input/: commit or drop them first")
    { [ -n "$MOJITO_DATA_PATH" ] && ls "$MOJITO_DATA_PATH/catalogues" >/dev/null 2>&1; } ||
        problems+=("MOJITO_DATA_PATH must name the dataset root holding catalogues/, data/, spacecraft/")
    if ! command -v "$PYTHON" >/dev/null 2>&1; then
        problems+=("python interpreter '$PYTHON' not found")
    elif [ "$DRY_RUN" = 0 ]; then
        # the receipts record this tree's commit: lisatools must come from this tree's src
        PACKAGE=$("$PYTHON" -c 'import os, lisatools; print(os.path.realpath(lisatools.__file__))' \
            2>/dev/null | tail -n 1)
        case "$PACKAGE" in
            "$ROOT/src/lisatools/"*) ;;
            *) problems+=("'$PYTHON' imports lisatools from '$PACKAGE', not $ROOT/src (install editable)") ;;
        esac
    fi
    [ ${#problems[@]} = 0 ] && return 0
    local p
    for p in "${problems[@]}"; do
        if [ "$DRY_RUN" = 1 ]; then echo "warning: $p"; else echo "$PROG: $p" >&2; fi
    done
    [ "$DRY_RUN" = 1 ] || exit 2
}

ps_list() {  # this user's processes: pid, elapsed time, RSS [KiB], command name only (macOS and Linux)
    ps -U "$(id -u)" -o pid,etime,rss,comm
}

heavy_python() {  # this user's python processes above 1 GiB RSS; none of the run's own is alive between steps
    local list  # fails, rather than reporting none, when the process list cannot be read
    list=$(ps_list) || return 1
    printf '%s\n' "$list" | awk 'NR > 1 && $3 > 1048576 {
        c = $0; sub(/^ *[0-9]+ +[^ ]+ +[0-9]+ +/, "", c); n = c; sub(/.*\//, "", n)
        if (n ~ /^[Pp]ython/) print }'
}

take_lock() {
    mkdir "$LOCK" 2>/dev/null || {
        echo "$PROG: $LOCK exists: another heavy re-validation run is active (remove it only if none is)" >&2
        exit 5
    }
    trap 'rmdir "$LOCK"' EXIT
    trap 'exit 130' INT
    trap 'exit 143' TERM
}

TIMER=()  # peak memory in the step logs, when a suitable time(1) exists
if [ -x /usr/bin/time ]; then
    if [ "$(uname -s)" = Darwin ]; then TIMER=(/usr/bin/time -l)
    elif /usr/bin/time -v true >/dev/null 2>&1; then TIMER=(/usr/bin/time -v); fi
fi

show() {  # print a command as a copyable shell line
    printf '%q ' "$@" | sed 's/ $//'
    echo
}

step() {  # step NAME LOG CMD... ; returns the command's exit code; refuses beside a heavy python
    local name=$1 log=$2 busy start rc
    shift 2
    busy=$(heavy_python) || { echo "$name: refused, cannot list processes (ps -U)"; exit 5; }
    [ -z "$busy" ] || { echo "$name: refused, a heavy python process is running:"; echo "$busy"; exit 5; }
    show "$@" >>"$OUT/commands.txt"
    start=$(date +%s)
    "${TIMER[@]}" "$@" >"$log" 2>&1
    rc=$?
    echo "$name: exit $rc, wall $(( $(date +%s) - start )) s, log $log"
    return $rc
}

complete() { [ -f "$1" ] && grep -q '"kind": "complete"' "$1"; }

start_run() {  # start_run VAR...: lock, output folders and the provenance header of the run
    take_lock
    mkdir -p "$OUT/logs" || exit 2
    {
        echo "script: $PROG"
        echo "date: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
        echo "tree: $ROOT"
        echo "commit: $(git rev-parse HEAD)"
        echo "backend: $BACKEND"
        echo "python: $PYTHON"
        echo "lisatools: $PACKAGE"
        echo "sources: ${SOURCES[*]}"
        local var value
        for var in "$@"; do
            value=$(printenv "$var") || value="<unset>"
            echo "env $var=$value"
        done
        if command -v nvidia-smi >/dev/null 2>&1; then  # the GPUs (index, name, driver)
            nvidia-smi --query-gpu=index,name,driver_version --format=csv,noheader 2>&1 | sed 's/^/gpu: /'
        fi
    } >"$OUT/run-info.txt"
    : >"$OUT/commands.txt"
}

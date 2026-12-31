#!/bin/bash
# Compare FastEMRIWaveforms (FEW) 3 with the branch of version 2 that the long runs use, on one GPU.
#
#   bash few3_check.sh WORKDIR [AMPLITUDE_DIR]
#
# Run it on a node with one GPU and access to the internet, with the CUDA module loaded (12 or 13)
# and a Python 3.12 environment active, for example the one of gpu_check.sh. Nothing is installed
# into that environment: the script makes three of its own in WORKDIR, and clones of its own.
# It does not touch your checkouts, the environment of your runs, or any store.
#
# WORKDIR        a new or empty folder with 25 GB of free space (20 GB with AMPLITUDE_DIR). Its path
#                must not contain a space
# AMPLITUDE_DIR  optional: a folder that holds the data files of FEW already, above all
#                ZNAmps_l10_m10_n55_DS2Outer.h5 (5.1 GB). It is only read. What is missing there
#                is downloaded into WORKDIR.
#
# Send back WORKDIR/results.txt. If something failed: the folder WORKDIR/logs as well.
#
# What it does:
#   1. builds lisatools, and puts the branch of FEW 2 and the released FEW 3 into an environment each
#   2. T1 to T10: the same calls with both, on the GPU, and FEW 3 on the GPU against FEW 3 on the CPU
#   3. S1 to S4: orbits per second, templates, one visit of the EMRI move, start of a process;
#      and the highest use of the GPU's memory
#   4. an error in the spline solver of FEW: does the process survive?
#   5. the summary: one line for each test, with the number, the limit, and ok or NOT OK
# A step that fails does not stop the others. The numbers of part 3 mean little if somebody else
# uses the GPU at the same time.
#
# To measure again without building again, give the new WORKDIR and the pieces of the old one:
#   FROM=OLD_WORKDIR bash few3_check.sh NEW_WORKDIR [AMPLITUDE_DIR]
set -u -o pipefail
W=${1:?usage: few3_check.sh WORKDIR [AMPLITUDE_DIR]}; mkdir -p "$W" || exit 1; W=$(cd "$W" && pwd)
case "$W" in *" "*) echo "the path of WORKDIR must not contain a space"; exit 1;; esac
[ -z "$(ls -A "$W")" ] || { echo "$W is not empty"; exit 1; }
A=${2:-}; [ -z "$A" ] || A=$(cd "$A" && pwd) || exit 1
FROM=${FROM:-}; [ -z "$FROM" ] || FROM=$(cd "$FROM" && pwd) || exit 1
command -v nvidia-smi > /dev/null && command -v nvcc > /dev/null ||
    { echo "no GPU, or no nvcc: load the CUDA module"; exit 1; }
CUDA=$(nvcc --version | sed -n 's/.*release \([0-9]*\)\..*/\1/p')
case "$CUDA" in 12|13) ;; *) echo "CUDA $CUDA: FEW 3 has packages for CUDA 12 and 13 only"; exit 1;; esac
python -c 'import sys; sys.exit(sys.version_info[:2] != (3, 12))' || { echo "Python 3.12 is needed"; exit 1; }
FEW3=3.0.0rc0                       # the newest on PyPI on 30 December 2026
B=${BACKEND:-cuda${CUDA}x}          # BACKEND=cpu and SMALL=1 are to try the script without a GPU
SMALL=${SMALL:+--small}
OUT=$W/results.txt; L=$W/logs; mkdir "$L"
say() { echo "== $(date +%H:%M) $*" | tee -a "$OUT"; }
stop() { say "stopped: $*"; exit 1; }

# only what is in WORKDIR counts, not the settings of the user
unset PYTHONPATH PIP_CONSTRAINT GF_MOVE_TIMING
for v in $(env | grep -oE '^(EMRI|FEW|ADDREMOVE)_[A-Z0-9_]+'); do unset "$v"; done
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg PYTHONNOUSERSITE=1
export JAX_PLATFORMS=cpu XLA_PYTHON_CLIENT_PREALLOCATE=false    # JAX is not used here
export FEW_IGNORE_CFG_FILE=true FEW_FILE_DOWNLOAD_DIR=$W/few-data FEW_FILE_INTEGRITY_CHECK=never

run() {  # name, command...: the whole output goes to logs/name.log, lines with progress to the screen
    local name=$1 code start; shift; start=$(date +%s)
    say "$name ..."
    "$@" 2>&1 | tee "$L/$name.log" | grep --line-buffered -E '^(  ([0-9a-z]|S[1-4] )|==)'; code=${PIPESTATUS[0]}
    say "$name: $([ "$code" = 0 ] && echo done || echo "FAILED, exit code $code"), $(( ($(date +%s) - start) / 60 )) min"
    [ "$code" = 0 ] || { grep -v leaked "$L/$name.log" | tail -12 >> "$OUT"; }
    return "$code"
}

gpu() { nvidia-smi --query-gpu="$1" --format=csv,noheader | head -1; }
say "$(gpu name,driver_version,memory.total), in use at the start: $(gpu memory.used)"
say "CUDA $(nvcc --version | sed -n 's/.*release \([0-9.]*\).*/\1/p'), $(nproc) cores for this job"
[ "$(nproc)" -ge 9 ] || say "NOTE: fewer than 9 cores: the orbits with 8 workers (S1) will be slower than they could be"
others=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -c '[0-9]')
[ "$others" = 0 ] || say "NOTE: $others other process(es) on this GPU: the times and the memory below are not reliable"

# ---- 1. three environments: `base` for everything but FEW, and one for each version, which sees
# the packages of `base` behind its own
get() {  # organisation, repository, branch, folder, name of the branch there
    git clone -q -b "$3" "https://github.com/$1/$2.git" "$W/$4" || stop "$4 could not be cloned"
    git -C "$W/$4" checkout -q -B "$5"
    say "$4 $3 $(git -C "$W/$4" rev-parse --short HEAD)"
}
on_top() {  # name
    python -m venv "$W/$1" &&
        echo "import site; site.addsitedir('$("$W/base/bin/python" -c 'import site; print(site.getsitepackages()[0])')')" \
            > "$("$W/$1/bin/python" -c 'import site; print(site.getsitepackages()[0])')/base.pth"
}
base() {
    python -m venv "$W/base" && . "$W/base/bin/activate" && cd "$W/LISAanalysistools" &&
        { command -v cmake > /dev/null || python -m pip install cmake ninja; } &&
        # the EMRI code needs neither BBHx nor GBGPU, whose CUDA code takes longest to build
        GIT_PULL=0 SKIP_FEW=1 SKIP_BBHX=1 SKIP_GBGPU=1 SKIP_PHENTAX=1 bash install.sh &&
        python -m pip install pytest "cupy-cuda${CUDA}x" h5py numba multispline
}
few2() {
    on_top few2 && PATH=$W/few2/bin:$W/base/bin:$PATH "$W/few2/bin/python" -m pip install --no-build-isolation \
        "$W/FastEMRIWaveforms" --config-settings=cmake.define.GBT_LAPACKE_DETECT_WITH=PKGCONFIG
}
few3() { on_top few3 && "$W/few3/bin/python" -m pip install "fastemriwaveforms-cuda${CUDA}x==$FEW3"; }

if [ -n "$FROM" ]; then
    H=$FROM; say "the builds of $(basename "$FROM") are used again"
else
    H=$W
    free=$(df -Pk "$W" | awk 'NR==2 {print int($4 / 1048576)}')
    say "$free GB free in WORKDIR"
    [ "$free" -ge 20 ] || stop "20 GB are needed (25 GB without AMPLITUDE_DIR)"
    get lisa-analysis-tools GPUBackendTools spline GPUBackendTools spline
    get lisa-analysis-tools Eryn dev Eryn dev
    get lisa-analysis-tools lisa-analysis-tools few-3 LISAanalysistools dev
    get lisa-analysis-tools FastEMRIWaveforms milestone-aspen FastEMRIWaveforms gpu_backend
    [ -e "$W/LISAanalysistools/tests/reference/few_speed.py" ] ||
        stop "the branch few-3 on GitHub is older than this script: tests/reference/few_speed.py is missing"
    run install_base base || stop "lisatools could not be built, see logs/install_base.log"
    run install_few2 few2
    run install_few3 few3
fi
P2=${PY2:-$H/few2/bin/python}; P3=${PY3:-$H/few3/bin/python}
cd "${LAT:-$H/LISAanalysistools}" || stop "no lisatools"
which_backends() {
    "$1" -W ignore - "$B" <<'E'
import sys
import cupy, few, lisatools, numba, numpy
from gpubackendtools import get_backend
name = sys.argv[1]
get_few = getattr(few, "get_backend", lambda name: get_backend("few_" + name))      # FEW 3, FEW 2
print("  few", few.__version__, "lisatools", lisatools.__version__, "numpy", numpy.__version__,
      "numba", numba.__version__, "cupy", cupy.__version__)
print("  backends:", get_few(name).name, lisatools.get_backend(name).name)
E
}
if [ "$B" != cpu ]; then
    for n in 2 3; do p=P$n; run "backends_few$n" which_backends "${!p}"; grep '^  ' "$L/backends_few$n.log" >> "$OUT"; done
fi

# ---- the data files; both versions read the same ones
mkdir "$FEW_FILE_DOWNLOAD_DIR"
for from in "$A" "${FROM:+$FROM/few-data}"; do
    [ -z "$from" ] || find -L "$from" -maxdepth 3 -type f \( -name '*.h5' -o -name '*.hdf5' -o -name '*.dat' \) |
        while read -r f; do [ -e "$FEW_FILE_DOWNLOAD_DIR/$(basename "$f")" ] || ln -s "$f" "$FEW_FILE_DOWNLOAD_DIR/"; done
done
ANY=$P2; "$P2" -W ignore -c 'import few' > /dev/null 2>&1 || ANY=$P3       # one that has a FEW
fetch() {
    [ "$B" = cpu ] || FEW_FILE_INTEGRITY_CHECK=once "$ANY" -W ignore -c 'from few.cmd.files import main; main()' fetch || return
    # read once now, so that the first version that needs it is not the only one to wait for the disk
    cat "$FEW_FILE_DOWNLOAD_DIR"/ZNAmps_l10_m10_n55_DS2Outer.h5 > /dev/null
}
run data_files fetch || stop "the data files are not complete"
export FEW_FILE_ALLOW_DOWNLOAD=no
T=${TABLE:-$W/table.h5}
table() {  # the lookup table of the templates, about 2 minutes; it does not depend on FEW
    [ -e "$T" ] || "$ANY" -W ignore - "$T" <<'E'
import sys
from lisatools.wdm_lookup_store import build_lookup_table
from tests.reference.test_emri import DT, FDOT_MAX, NF
build_lookup_table(sys.argv[1], Nf=NF, dt=DT, recipe=dict(fdot_max_factor=FDOT_MAX))
E
}
run lookup_table table

# ---- the start of a process (S4), first with empty caches of the compilers, then again. From
# here on the caches stay as they are.
tool() {  # 2 or 3, module of tests/reference, options...; at most 60 minutes
    local p=P$1 module=$2 cache=$W/cache/few$1 code left; shift 2; p=${!p}
    # after TERM the tool ends its worker processes and keeps the numbers that it has
    NUMBA_CACHE_DIR=$cache CUPY_CACHE_DIR=$cache/cupy \
        timeout --foreground --signal=TERM --kill-after=120 60m "$p" -W ignore -m "tests.reference.$module" "$@"
    code=$?
    # none should be left; one would hold memory and disturb what follows. Only processes of the
    # python in the folder of this check are looked at.
    sleep 2; left=$(pgrep -f "$p .*multiprocessing[.]spawn" | grep -c .)
    if [ "$left" != 0 ]; then
        pkill -KILL -f "$p .*multiprocessing[.]spawn"; say "NOTE: $left worker process(es) were left behind and are ended now"
    fi
    return $code
}
for n in 2 3; do
    mkdir -p "$W/cache/few$n"
    for state in cold warm; do
        run "start_few${n}_$state" tool $n few_speed --write "$W/speed$n.pkl" --start "$state caches" --backend "$B" --table "$T"
    done
done

# ---- 2. T1 to T10
run results_few2 tool 2 few_versions --write "$W/few2.pkl" --backend "$B" --table "$T" $SMALL
same=; [ ! -e "$W/few2.pkl" ] || same="--pinned $W/few2.pkl"       # the same list of modes for all
run results_few3 tool 3 few_versions --write "$W/few3.pkl" --backend "$B" --table "$T" $same $SMALL
run results_few3_cpu tool 3 few_versions --write "$W/few3_cpu.pkl" --table "$T" $same $SMALL

# ---- 3. S1 to S3 and the memory
for n in 2 3; do run "speed_few$n" tool $n few_speed --write "$W/speed$n.pkl" --backend "$B" --table "$T" $SMALL; done

# ---- 4. a system of two equations, which the solver of cuSPARSE refuses: it needs three
cat > "$W/spline_error.py" <<'E'
import sys

import few
import numpy as np
from scipy.interpolate import CubicSpline

if hasattr(few, "get_backend"):             # FEW 3
    backend = few.get_backend(sys.argv[1])
else:
    from gpubackendtools import get_backend

    backend = get_backend("few_" + sys.argv[1])
xp = backend.xp


def host(x):
    return x.get() if hasattr(x, "get") else x


def fit(n):
    """Slopes at the knots, from the native function that FEW calls."""
    # the arrays have room for more than 8 knots, whatever n is: nothing may be written outside
    t, values, work = xp.linspace(0.0, 2.0, 15), xp.zeros(60), [xp.zeros(15) for _ in range(4)]
    values[:n] = xp.sin(t[:n])
    backend.interpolate_arrays_wrap(t, values, 1, n, *work)
    return host(values)[n:2 * n]


def good():
    t = np.linspace(0.0, 1.0, 8)
    slopes = CubicSpline(t, np.sin(t))(t, 1)
    return np.abs(fit(8) - slopes)[:-1].max() < 1e-10       # the branch does not set the last one


print("  a spline through 8 points is right:", good(), flush=True)
print("  now through 2 points", flush=True)
try:
    print("  no error, slopes", fit(2), flush=True)
except Exception as error:
    print("  an error in Python:", repr(error), flush=True)
print("  the process is still there, a spline through 8 points is right:", good(), flush=True)
E
for n in 2 3; do
    p=P$n; "${!p}" -W ignore "$W/spline_error.py" "$B" > "$L/spline_error_few$n.log" 2>&1
    code=$?; echo "exit code $code" >> "$L/spline_error_few$n.log"
    good="ok    " bad="NOT OK"; [ $n = 3 ] || good="      " bad="      "       # FEW 2 is there to compare
    if grep -q 'no error' "$L/spline_error_few$n.log"; then
        echo "err         the solver of FEW $n took two points without an error, so nothing was tested here"
    elif [ "$(grep -c 'is right: True' "$L/spline_error_few$n.log")" = 2 ]; then
        echo "err  $good the process survives an error in the spline solver, FEW $n: yes (limit yes)"
    elif grep -q 'now through 2 points' "$L/spline_error_few$n.log"; then
        echo "err  $bad the process survives an error in the spline solver, FEW $n: no, exit code $code (limit yes)"
    else
        echo "err  $bad the test of an error in the spline solver, FEW $n, did not work: see logs/spline_error_few$n.log"
    fi
done > "$W/spline_error.txt"
say "error in the spline solver: tried"

# ---- 5. the summary
compare() {  # module, old, new
    [ -e "$2" ] && [ -e "$3" ] || { echo "NOT OK there are no results for this comparison, see logs"; return; }
    "$P3" -W ignore -m "tests.reference.$1" --verdict "$2" "$3" 2>&1
}
{
    echo; echo "FEW 2 (old) against FEW 3 (new) on the GPU:"
    compare few_versions "$W/few2.pkl" "$W/few3.pkl"
    echo; echo "FEW 3 on the CPU (old) against the GPU (new):"
    compare few_versions "$W/few3_cpu.pkl" "$W/few3.pkl"
    echo; echo "Speed and memory, FEW 2 against FEW 3; the limit is 5 % above FEW 2:"
    compare few_speed "$W/speed2.pkl" "$W/speed3.pkl"
    echo; cat "$W/spline_error.txt"
} > "$W/summary.txt"
"$P3" -W ignore -m tests.reference.few_versions --compare "$W/few2.pkl" "$W/few3.pkl" > "$W/report.md" 2> "$L/report.log"
cat "$W/summary.txt" | tee -a "$OUT"
say "$(grep -c ' ok ' "$W/summary.txt") lines ok, $(grep -c 'NOT OK' "$W/summary.txt") NOT OK. More numbers in report.md"
say "done"

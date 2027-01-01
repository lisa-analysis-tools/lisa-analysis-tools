#!/bin/bash
# How much faster is the GPU code of the galactic binaries if nvcc may optimize across source files?
#
#   bash gpu_speed.sh WORKDIR        (the two .py files must lie next to it)
#
# Run it on a node with one GPU and access to the internet, after gpu_check.sh, with the CUDA module
# loaded and the environment of gpu_check.sh active (conda activate gpucheck). That environment is
# only read: every variant is built from its own clones into an environment of its own in WORKDIR,
# which must be new or empty. About 20 minutes. Send back WORKDIR/speed.txt; if something failed,
# the folder WORKDIR/logs as well. Then WORKDIR can be deleted.
#
# The variants, all for the architecture of this GPU only, from the same sources:
#   now         as the packages are built today: every .cu file on its own
#   lto         the same with the new build options *_CUDA_LTO: optimized across files at the link
#   whole       the GPU code of GBGPU as one file, without -rdc
#   raw         one kernel, the TDI on the fly, compiled by CuPy (cupy.RawModule)
#   raw-direct  the same without virtual methods for the amplitude and phase of the binary
#   now-again   "now" once more at the end: what differs between the two is noise
#
# ONE_BUILD=1 builds one after the other, for a node with little memory.
# TEST_WITHOUT_GPU=1 is for trying the script: it builds for ARCH (default 90) if there is an nvcc,
# and runs a few small calls on the CPU.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
for f in speed_calls.py raw_module.py; do [ -f "$HERE/$f" ] || { echo "$f is missing next to this script"; exit 1; }; done
W=${1:?usage: gpu_speed.sh WORKDIR}; mkdir -p "$W" || exit 1; W=$(cd "$W" && pwd)
[ -z "$(ls -A "$W")" ] || { echo "$W is not empty"; exit 1; }
TEST=${TEST_WITHOUT_GPU:-0}
if [ "$TEST" != 1 ]; then
    command -v nvidia-smi > /dev/null && command -v nvcc > /dev/null ||
        { echo "no GPU, or no nvcc: load the CUDA module"; exit 1; }
fi
unset PYTHONPATH PIP_CONSTRAINT
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg XLA_PYTHON_CLIENT_PREALLOCATE=false CUPY_CACHE_DIR=$W/cupy_cache
BASE=$(command -v python) || { echo "no python: activate the environment of gpu_check.sh"; exit 1; }
python -c 'import sys; sys.exit(sys.version_info[:2] != (3, 12))' || { echo "Python 3.12 is needed"; exit 1; }
need="eryn lisatools gbgpu scikit_build_core nanobind"; [ "$TEST" = 1 ] || need="$need cupy"
for m in $need; do
    python -c "import importlib.util, sys; sys.exit(importlib.util.find_spec('$m') is None)" ||
        { echo "$m is missing here: activate the environment of gpu_check.sh, after that script has run"; exit 1; }
done
OUT=$W/speed.txt; L=$W/logs; mkdir "$L" "$W/results"
START=$SECONDS
say() { echo "== $(date +%H:%M) $*" | tee -a "$OUT"; }
stop() { say "stopped: $*"; tail -25 "$L/$1.log" 2> /dev/null | cut -c1-300 >> "$OUT"; exit 1; }

# ---- 1. what is here
if command -v nvcc > /dev/null; then
    CUDA=$(nvcc --version | sed -n 's/.*release \([0-9]*\)\..*/\1/p')
    say "nvcc $(nvcc --version | sed -n 's/.*release \([0-9.]*\).*/\1/p')"
    GPU=ON
else
    CUDA=none; GPU=OFF; say "no nvcc: only the CPU code is built"
fi
if [ "$TEST" = 1 ]; then
    A=${ARCH:-90}; BACKEND=cpu; QUICK=--quick
else
    say "$(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader | head -1)"
    nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | sed 's/^/== another program on this GPU: /' >> "$OUT"
    A=$(python -c 'import cupy; print(cupy.cuda.Device().compute_capability)' 2> "$L/cupy.log"); BACKEND=cuda${CUDA}x; QUICK=
    [ -n "$A" ] || stop cupy
    if ! nvcc --list-gpu-arch | grep -qx "compute_$A"; then
        new=$(nvcc --list-gpu-arch | sed -n 's/^compute_\([0-9]*\)$/\1/p' | sort -n | tail -1)
        say "this nvcc does not know the architecture $A, $new is used: the driver compiles again at the start"; A=$new
    fi
fi
CORES=$(nproc 2> /dev/null || getconf _NPROCESSORS_ONLN)
say "architecture $A, $CORES cores"

# ---- 2. the sources
get() {  # repository, branch
    git clone -q --depth 1 -b "$2" "https://github.com/lisa-analysis-tools/$1.git" "$W/src/$1" 2> "$L/clone_$1.log" || stop "clone_$1"
    say "$1 $2 $(git -C "$W/src/$1" rev-parse --short HEAD)"
}
get GPUBackendTools device-lto
get lisa-analysis-tools device-lto
get GBGPU trial-device-lto          # device-lto, and the option to compile all in one file

# ---- 3. one environment for each variant. It sees the packages of the active environment, but not
# its editable installs: those are found through .pth files, which Python does not read for a folder
# that is itself named in a .pth file.
SITE=$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
ERYN=$(python -c 'import eryn, os; print(os.path.dirname(os.path.dirname(eryn.__file__)))' 2> /dev/null) || stop eryn
for v in now lto whole; do
    "$BASE" -m venv "$W/env_$v" > "$L/env_$v.log" 2>&1 || stop "env_$v"
    printf '%s\n%s\n' "$SITE" "$ERYN" > "$("$W/env_$v/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')/shared.pth"
    # link-time optimization needs CMake 3.25
    "$W/env_$v/bin/python" -m pip install -q --ignore-installed --no-deps "cmake>=3.25" ninja >> "$L/env_$v.log" 2>&1 || stop "env_$v"
done

# ---- 4. the builds; those of one step at the same time
export CMAKE_BUILD_PARALLEL_LEVEL=${CMAKE_BUILD_PARALLEL_LEVEL:-$(( CORES / 2 > 1 ? CORES / 2 : 1 ))}
next() { [ "${ONE_BUILD:-0}" = 1 ] && wait; }
build() {  # name, environment, repository, prefix of the options, further options
    local name=$1 env=$2 repo=$3 p=$4 t=$SECONDS o; shift 4
    local flags=(); for o in "$@"; do flags+=(-C "cmake.define.$o"); done
    cp -r "$W/src/$repo" "$W/src_$name"      # a build writes into its sources
    PATH="$W/env_$env/bin:$PATH" SETUPTOOLS_SCM_PRETEND_VERSION=2.0.0.dev0 \
        "$W/env_$env/bin/python" -m pip wheel --no-build-isolation --no-deps -v -w "$W/wheels/$name" "$W/src_$name" \
        -C build-dir="$W/build_$name" -C "cmake.define.${p}_WITH_GPU=$GPU" -C "cmake.define.${p}_CUDA_ARCH=$A" \
        -C cmake.define.GBT_LAPACKE_DETECT_WITH="${GBT_LAPACKE_DETECT_WITH:-PKGCONFIG}" ${flags[@]+"${flags[@]}"} \
        > "$L/build_$name.log" 2>&1 || { touch "$L/failed_$name"; return 1; }
    local so; so=$(find "$W/build_$name" -name '*.so' -path '*cuda*' | head -1)
    say "$name: built in $((SECONDS - t)) s, GPU module $(du -k "$so" 2> /dev/null | cut -f1) KiB, $(grep -q -- '-dlto' "$W/build_$name/build.ninja" && echo with || echo without) -dlto"
}
into() {  # wheel, environments
    local name=$1 v; shift
    for v in "$@"; do
        "$W/env_$v/bin/python" -m pip install -q --no-deps --ignore-installed "$W/wheels/$name"/*.whl >> "$L/env_$v.log" 2>&1 || stop "env_$v"
    done
}
ok() { for n in "$@"; do [ -e "$L/failed_$n" ] && stop "build_$n"; done; }
build gbt now GPUBackendTools GBT; ok gbt; into gbt now lto whole      # one .cu file: nothing to gain
build lisatools now lisa-analysis-tools LISATOOLS & next
build lisatools-lto lto lisa-analysis-tools LISATOOLS LISATOOLS_CUDA_LTO=ON &
wait; ok lisatools lisatools-lto; into lisatools now whole; into lisatools-lto lto
build gbgpu now GBGPU GBGPU & next
build gbgpu-lto lto GBGPU GBGPU GBGPU_CUDA_LTO=ON & next
build gbgpu-whole whole GBGPU GBGPU GBGPU_CUDA_WHOLE=ON &
wait; ok gbgpu; into gbgpu now
[ -e "$L/failed_gbgpu-lto" ] && say "gbgpu-lto could not be built, see logs/build_gbgpu-lto.log" || into gbgpu-lto lto
[ -e "$L/failed_gbgpu-whole" ] && say "gbgpu-whole could not be built, see logs/build_gbgpu-whole.log" || into gbgpu-whole whole

# ---- 5. the calls
export GB_LOOKUP_TABLE_DIR=$W/tables; mkdir "$GB_LOOKUP_TABLE_DIR"
cd "$W" || exit 1
S=$W/src
calls() {  # variant, environment, further arguments
    local v=$1 env=$2; shift 2
    "$W/env_$env/bin/python" -W ignore "$HERE/speed_calls.py" run "$v" --out "$W/results" --testbox "$S/lisa-analysis-tools/scripts/gb" \
        --packages "$W/env_$env" --backend "$BACKEND" $QUICK "$@" > "$L/run_$v.log" 2>&1
    local code=$?
    say "calls of '$v': exit $code, $(grep -c ' ms$' "$L/run_$v.log") times"; grep '^== ' "$L/run_$v.log" >> "$OUT"
    [ $code = 0 ] || tail -12 "$L/run_$v.log" | cut -c1-300 >> "$OUT"
}
calls now now
[ -e "$L/failed_gbgpu-lto" ] || calls lto lto
[ -e "$L/failed_gbgpu-whole" ] || calls whole whole
if [ "$TEST" = 1 ]; then
    say "raw, raw-direct: left out, they need a GPU"
else
    for v in raw raw-direct; do
        calls $v now --cutils "$S/GPUBackendTools/src/gpubackendtools/cutils" "$S/lisa-analysis-tools/src/lisatools/cutils" "$S/GBGPU/src/gbgpu/cutils"
    done
fi
calls now-again now
{ echo; "$W/env_now/bin/python" "$HERE/speed_calls.py" table "$W/results"; echo; } 2>&1 | tee -a "$OUT"

# ---- 6. what the time goes into, if the profiler of CUDA is there
if [ "$TEST" != 1 ] && command -v nsys > /dev/null; then
    timeout 600 nsys profile -t cuda -o "$W/profile" "$W/env_now/bin/python" -W ignore "$HERE/speed_calls.py" run profile \
        --out "$W/results" --testbox "$S/lisa-analysis-tools/scripts/gb" --backend "$BACKEND" > "$L/profile.log" 2>&1
    say "profile of 'now': exit $?; kernels first, then the calls to CUDA"
    for report in cuda_gpu_kern_sum cuda_api_sum; do
        nsys stats -q -r $report --format csv "$(ls "$W"/profile.*rep | head -1)" 2>> "$L/profile.log" | grep . | head -14 | cut -c1-220 >> "$OUT"
    done
else
    say "no profile: nsys is not here"
fi
say "done in $(( (SECONDS - START) / 60 )) minutes"

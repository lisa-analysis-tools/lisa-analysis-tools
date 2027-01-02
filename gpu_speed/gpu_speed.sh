#!/bin/bash
# How much faster is the GPU code of a global fit if nvcc may optimize across source files, and if the
# kernels no longer repeat calculations, copy no objects and need fewer registers? Times every call that
# costs time on the GPU in a long run, with the settings of the launchers, for each variant of the code.
#
#   bash gpu_speed.sh WORKDIR        (the three .py files must lie next to it)
#
# Run it on a node with one GPU, 8 cores or more and access to the internet, after gpu_check.sh, with
# the CUDA module loaded and the environment of gpu_check.sh active (conda activate gpucheck). That
# environment is only read: every variant is built from its own clones into an environment of its own
# in WORKDIR, which must be new or empty. About 35 minutes. Send back WORKDIR/speed.txt and
# WORKDIR/speed.json; if something failed, the folder WORKDIR/logs as well. Then delete WORKDIR.
#
# The variants, all for the architecture of this GPU only, from the same sources:
#   now         as the packages are built today: every .cu file on its own
#   lto         the same with the new build options *_CUDA_LTO: optimized across files at the link
#   fewer       built as "now", but the kernels no longer repeat calculations: half the amplitudes and
#               phases in the response, each light travel time once, one response instead of two in the
#               F-statistic, EMRI harmonics in pairs, fewer divisions, half the work for the noise
#               (branches fewer-evaluations of lisatools and GBGPU)
#   fewer-lto   both
#   classes     "fewer", and the kernels read orbits, TDI and splines from constant memory: nothing to allocate,
#               copy and free for a call, and no copy for each thread; the amplitude and phase of a galactic
#               binary are no virtual methods (branches device-classes)
#   classes-lto the same with *_CUDA_LTO for GBGPU; the calls for galactic binaries only
#   blocks      "classes-lto", and the compiler has to stay below 128 registers a thread, so that 4 blocks of 128
#               threads fit on a multiprocessor instead of 2 (3 for the lookup on an A100)
#   whole       "now", but all GPU code of GBGPU compiled as one file, without -rdc; three calls. Not in the usual
#               list, because its machine code is the one of "lto"
#   raw         one kernel, the TDI on the fly, compiled by CuPy (cupy.RawModule)
#   raw-direct  the same without virtual methods for the amplitude and phase of the binary
#   now-again   three calls of "now" once more at the end: what differs is noise of the machine
# "now" has the kernels of GBGPU that take orbits and TDI by value already (since 24 December): every thread copies
# them to its stack. So "classes" against "fewer" says whether the copies or the constant memory is faster for these,
# and what allocating, copying and freeing costs for the others (see the calls with one source).
# A call is timed only for the variants that can change it. FastEMRIWaveforms is not needed: the
# EMRI calls get ready-made amplitudes and phases. All data are synthetic. BBHx is not built: none
# of these calls uses a kernel of it.
#
# VARIANTS="now lto" builds only these; "now" is always needed.
# ONE_BUILD=1 builds one after the other, for a node with little memory.
# TEST_WITHOUT_GPU=1 is for trying the script: it builds for ARCH (default 90) if there is an nvcc,
# and runs a few small calls on the CPU.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
for f in speed_calls.py speed_table.py raw_module.py; do [ -f "$HERE/$f" ] || { echo "$f is missing next to this script"; exit 1; }; done
W=${1:?usage: gpu_speed.sh WORKDIR}; mkdir -p "$W" || exit 1; W=$(cd "$W" && pwd)
[ -z "$(ls -A "$W")" ] || { echo "$W is not empty"; exit 1; }
TEST=${TEST_WITHOUT_GPU:-0}
if [ "$TEST" != 1 ]; then
    command -v nvidia-smi > /dev/null && command -v nvcc > /dev/null ||
        { echo "no GPU, or no nvcc: load the CUDA module"; exit 1; }
fi
unset PYTHONPATH PIP_CONSTRAINT
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg XLA_PYTHON_CLIENT_PREALLOCATE=false CUPY_CACHE_DIR=$W/cupy_cache
export JAX_COMPILATION_CACHE_DIR=$W/jax_cache      # the black hole waveform is compiled once, not for each variant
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
get() {  # repository, branch, folder
    git clone -q --depth 40 -b "$2" "https://github.com/lisa-analysis-tools/$1.git" "$W/src/$3" 2> "$L/clone_$1.log" || stop "clone_$1"
    say "$1 $2 $(git -C "$W/src/$3" log -1 --format='%h %s')"
}
before() {  # folder, the last commit without the changes of "fewer"
    git clone -q "$W/src/$1-fewer" "$W/src/$1" 2> /dev/null && git -C "$W/src/$1" checkout -q \
        "$(git -C "$W/src/$1" log --format=%H --grep="$2" -1)" || stop "clone_$1"
    say "$1 without them: $(git -C "$W/src/$1" log -1 --format='%h %s')"
}
# the build options first, then the commits of the branches fewer-evaluations
get GPUBackendTools device-lto gbt
get lisa-analysis-tools trial-speed-fewer lisatools-fewer
get GBGPU trial-speed-fewer gbgpu-fewer
get lisa-analysis-tools trial-speed-classes lisatools-classes
get GBGPU trial-speed-classes gbgpu-classes
before lisatools '^Build option LISATOOLS_CUDA_LTO'
before gbgpu '^Trial: with the response of fewer evaluations'
VARIANTS=${VARIANTS:-now lto fewer fewer-lto classes classes-lto blocks}
# these build GBGPU only, and use the lisatools of another variant
uses() { case $1 in whole) echo now;; classes-lto | blocks) echo classes;; *) echo "$1";; esac; }
for v in $VARIANTS; do
    case " $VARIANTS " in *" $(uses $v) "*) ;; *) stop "'$v' needs '$(uses $v)' in VARIANTS";; esac
done

# ---- 3. one environment for each variant. It sees the packages of the active environment. Editable
# installs are found through .pth files, which Python does not read for a folder that is itself named
# in a .pth file: those of Eryn, BBHx, phentax are copied, those of the three packages here are not.
SITE=$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
{ echo "$SITE"
  for f in "$SITE"/*.pth; do
      case $(basename "$f" | tr '[:upper:]' '[:lower:]') in
          *lisaanalysistools* | *lisatools* | *gbgpu* | *gpubackendtools* | distutils-precedence.pth) ;;
          *) cat "$f"; echo ;;
      esac
  done; } > "$W/shared.pth"
for v in $VARIANTS; do
    "$BASE" -m venv "$W/env_$v" > "$L/env_$v.log" 2>&1 || stop "env_$v"
    cp "$W/shared.pth" "$("$W/env_$v/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')/shared.pth"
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
    say "$name: built in $((SECONDS - t)) s, GPU module $(du -k "${so:-/dev/null}" | cut -f1) KiB, $(grep -q -- '-dlto' "$W/build_$name/build.ninja" && echo with || echo without) -dlto"
}
into() {  # wheel, environments
    local name=$1 v; shift
    for v in "$@"; do
        "$W/env_$v/bin/python" -m pip install -q --no-deps --ignore-installed "$W/wheels/$name"/*.whl >> "$L/env_$v.log" 2>&1 || return 1
    done
}
build gbt now gbt GBT || stop build_gbt
into gbt $VARIANTS || stop env_now      # one .cu file: nothing to gain from the optimization across files
for v in $VARIANTS; do
    new=; o=; g=(); u=$(uses $v)
    case $v in *lto) o=LISATOOLS_CUDA_LTO=ON; g=(GBGPU_CUDA_LTO=ON);; whole) g=(GBGPU_CUDA_WHOLE=ON);;
        blocks) g=(GBGPU_CUDA_LTO=ON "CMAKE_CUDA_FLAGS=-DGB_STEP_MIN_BLOCKS=4 -DGB_LOOKUP_MIN_BLOCKS=4");; esac
    case $v in fewer*) new=-fewer;; classes* | blocks) new=-classes;; esac
    # GBGPU compiles the sources of the lisatools that is installed in its environment
    { if [ $v != $u ]; then
          until [ -e "$L/ready_$u" ] || [ -e "$L/failed_$u" ]; do sleep 2; done
          [ -e "$L/ready_$u" ] && into lisatools-$u $v
      else
          build lisatools-$v $v lisatools$new LISATOOLS $o && into lisatools-$v $v && touch "$L/ready_$v"
      fi && build gbgpu-$v $v gbgpu$new GBGPU ${g[@]+"${g[@]}"} && into gbgpu-$v $v || touch "$L/failed_$v"; } & next
done
wait
[ -e "$L/failed_now" ] && stop "build_$([ -e "$L/failed_lisatools-now" ] && echo lisatools || echo gbgpu)-now"

# ---- 5. the calls
export GB_LOOKUP_TABLE_DIR=$W/tables; mkdir "$GB_LOOKUP_TABLE_DIR"
cd "$W" || exit 1
S=$W/src
calls() {  # variant, environment, log, further arguments
    local v=$1 env=$2 name=$3 log=$L/$3.log t=$SECONDS; shift 3
    ${RUN_IN[@]+"${RUN_IN[@]}"} "$W/env_$env/bin/python" -W ignore "$HERE/speed_calls.py" "$v" --out "$W/results" \
        --lisatools "$S/lisatools" --packages "$W/env_$env" --backend "$BACKEND" $QUICK "$@" > "$log" 2>&1
    local code=$?
    say "$name: exit $code, $(grep -c ' ms$' "$log") times, $((SECONDS - t)) s"; grep -E '^== |blocks/SM' "$log" | awk '!seen[$0]++' >> "$OUT"
    [ $code = 0 ] || tail -12 "$log" | cut -c1-300 >> "$OUT"
}
RUN_IN=()
for v in $VARIANTS; do
    if [ -e "$L/failed_$v" ]; then say "'$v' could not be built, see logs/build_lisatools-$v.log and build_gbgpu-$v.log"; else calls $v $v run_$v; fi
done
if [ "$TEST" = 1 ]; then
    say "raw, raw-direct: left out, they need a GPU"
else
    for v in raw raw-direct; do
        calls $v now run_$v --cutils "$S/gbt/src/gpubackendtools/cutils" "$S/lisatools/src/lisatools/cutils" "$S/gbgpu/src/gbgpu/cutils"
    done
fi
calls now-again now run_now-again

# ---- 6. what the time goes into, if the profiler of CUDA is here
if command -v nsys > /dev/null; then
    profile() {  # variant, its parts
        local v=$1 report; shift
        "$W/env_$v/bin/python" -m pip install -q --no-deps nvtx > "$L/nvtx_$v.log" 2>&1      # if CuPy has no named ranges
        RUN_IN=(nsys profile -t cuda,nvtx --sample=none --cpuctxsw=none -o "$W/profile_$v")
        calls $v $v profile_$v --profile --parts "$@"; RUN_IN=()
        report=$(ls "$W/profile_$v".*rep 2> /dev/null | head -1)
        nsys export --type sqlite -o "$W/profile_$v.sqlite" "$report" >> "$L/profile_$v.log" 2>&1 &&
            "$W/env_now/bin/python" "$HERE/speed_table.py" profile "$W/profile_$v.sqlite" "$W/results/profile_$v.json" >> "$L/profile_$v.log" 2>&1 ||
            { say "no profile of '$v':"; tail -5 "$L/profile_$v.log" | cut -c1-300 >> "$OUT"; }
    }
    profile now tdi gb spline emri sobbh mbh noise
    [ -d "$W/env_fewer-lto" ] && [ ! -e "$L/failed_fewer-lto" ] && profile fewer-lto tdi gb
else
    say "no profile: nsys is not here. The column 'idle' stays empty; 'fixed' is the measure for what is not computing"
fi
{ echo; "$W/env_now/bin/python" "$HERE/speed_table.py" table "$W/results" "$W/speed.json"; echo; } 2>&1 | tee -a "$OUT"
say "done in $(( (SECONDS - START) / 60 )) minutes"

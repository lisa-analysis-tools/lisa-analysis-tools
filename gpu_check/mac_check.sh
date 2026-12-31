#!/bin/bash
# Try lisatools on a Mac with an Apple processor, the way somebody at a workshop meets it.
#
#   bash mac_check.sh WORKDIR
#
# It needs conda, the command line tools of Apple (xcode-select --install), and a NEW conda
# environment that is active:
#
#   conda create -n maccheck -c conda-forge --override-channels \
#       python=3.12 cxx-compiler fortran-compiler cmake ninja pkgconfig \
#       conda-forge/label/lapack_rc::liblapacke
#   conda activate maccheck
#
# (This is the line of the install page with three packages more: fortran-compiler, cmake, ninja.
# Without the first two the build stops on a Mac that has neither Homebrew nor anything like it.)
#
# WORKDIR must be new or empty; allow 10 GB. The script makes its own clones there. It installs
# into the active environment only, and does not touch your checkouts, other environments, or
# Homebrew. The Mac stays awake while it runs. Close large programs: some tests need 5 GB.
#
# Send back WORKDIR/results.txt. If something failed: the folder WORKDIR/logs as well.
#
# Parts: install (build the family as the install page says), pages (the examples of the README
# and of the first pages), tests (the whole test suite), accuracy (the numbers against those of
# x86 processors), tutorials (the notebooks, with their times and memory). To run some of them only, for
# example later in the same WORKDIR:
#
#   PARTS="tests tutorials" bash mac_check.sh WORKDIR
#
# EMRI waveforms need a file of 5.1 GB. It is not downloaded, and what needs it is left out
# (three tutorials, one test), unless you write EMRI=1 in front. Allow 20 GB of disk then.
#
# The tests run so many at a time that 6 GB of memory stay free. Large ones run alone.
#
# Known on 31 December 2026, and not the fault of your Mac: tutorial 00a_InstallCheck expects 59.13
# where the open branches give 58.87. 
set -u -o pipefail
PARTS=${PARTS:-install pages tests accuracy tutorials}
W=${1:?usage: mac_check.sh WORKDIR}; mkdir -p "$W" || exit 1; W=$(cd "$W" && pwd)
wants() { case " $PARTS " in *" $1 "*) return 0;; *) return 1;; esac; }

# ---- 0. the computer, and what has to be there
[ "$(uname -s)" = Darwin ] || { echo "This check is for a Mac."; exit 1; }
[ "$(sysctl -n hw.optional.arm64 2> /dev/null)" = 1 ] ||
    { echo "This Mac has an Intel processor. The check is for Apple processors (M1 and later)."; exit 1; }
[ "$(uname -m)" = arm64 ] ||
    { echo "This terminal runs in Intel mode (Rosetta). Open one that does not, and try again."; exit 1; }
xcode-select -p > /dev/null 2>&1 && xcrun --show-sdk-path > /dev/null 2>&1 ||
    { echo "The command line tools of Apple are missing: run  xcode-select --install  first."; exit 1; }
[ -n "${CONDA_PREFIX:-}" ] && [ "$(command -v python)" = "$CONDA_PREFIX/bin/python" ] ||
    { echo "No conda environment is active. See the first lines of this script."; exit 1; }
[ "$(python -c 'import platform; print(platform.machine())')" = arm64 ] ||
    { echo "The python of this environment is for Intel processors: your conda is the Intel version."
      echo "Install the one for Apple processors from https://conda-forge.org/download"; exit 1; }
python -c 'import sys; sys.exit(sys.version_info < (3, 12))' || { echo "Python 3.12 or newer is needed."; exit 1; }
[ -x "$CONDA_PREFIX/bin/clang++" ] ||
    { echo "The environment has no C++ compiler: make it with the line at the top of this script."; exit 1; }
if wants install; then
    [ -z "$(ls -A "$W")" ] || { echo "$W is not empty"; exit 1; }
    python -c 'import lisatools' 2> /dev/null && { echo "lisatools is installed here already: use a new environment."; exit 1; }
fi

disk=$(df -g "$W" | awk 'NR == 2 {print $4}'); need=$([ "${EMRI:-0}" = 1 ] && echo 20 || echo 10)
[ "$disk" -ge $need ] || { echo "Only $disk GB of disk are free here, and $need GB are needed."; exit 1; }

OUT=$W/results.txt; L=$W/logs; mkdir -p "$L"
say() { echo "== $(date +%H:%M) $*" | tee -a "$OUT"; }
note() { tee -a "$OUT"; }
START=$(date +%s)
minutes() { echo $(( ($(date +%s) - $1 + 30) / 60 )); }
caffeinate -i -w $$ &                                   # no sleep while this script runs
MEMORY=$(( $(sysctl -n hw.memsize) / 1073741824 ))
FREE=$((MEMORY - 6)); [ $FREE -ge 4 ] || FREE=4         # GB for the tests; the rest is for the system
# What takes more than FREE on Linux runs alone. macOS compresses memory: on a virtual M1 with 7 GB
# everything up to 9 GB on Linux went well. So only what is larger than MEMORY + 3 is left out.
MOST=$((MEMORY + 3))
CORES=$(sysctl -n hw.ncpu)
say "$(sysctl -n machdep.cpu.brand_string), $CORES cores, $MEMORY GB, macOS $(sw_vers -productVersion)"
say "compiler of conda: $("$CONDA_PREFIX/bin/clang++" --version | head -1); CXX is ${CXX:-not set}"
say "compiler of Apple: $(xcrun clang++ --version | head -1); SDK $(xcrun --show-sdk-version)"
say "free disk: $disk GB; Homebrew: $([ -d /opt/homebrew/bin ] && echo "/opt/homebrew" || echo no)"
for tool in cmake ninja gfortran pkg-config; do
    say "$tool: $(command -v $tool || echo "not found")"
done

export GIT_PULL=0                       # install.sh leaves the clones where they are
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MPLBACKEND=Agg JAX_PLATFORMS=cpu
unset PYTHONPATH PIP_CONSTRAINT
LAT=$W/LISAanalysistools
[ "${EMRI:-0}" = 1 ] || export FEW_FILE_ALLOW_DOWNLOAD=no

# ---- 1. install: the open branches of every package, under the names that install.sh checks out
get() {  # repository, branch, folder, name
    git clone -q -b "$2" "https://github.com/lisa-analysis-tools/$1.git" "$W/$3" || { say "stopped: $3 could not be cloned"; exit 1; }
    git -C "$W/$3" checkout -q -B "$4"
    say "$3 $2 $(git -C "$W/$3" rev-parse --short HEAD)"
}
install() {
    get lisa-analysis-tools all-open-changes LISAanalysistools dev
    get GPUBackendTools tidy GPUBackendTools spline
    get Eryn tidy Eryn dev
    get BBHx physics-checks BBHx dev
    get GBGPU fd-closed-form GBGPU dev
    get LATW one-walker LATW dev
    # A package that cannot be built is left out in the next try, so that the rest can be tested
    local try t code at skip=""
    for try in 1 2 3 4; do
        t=$(date +%s)
        env $skip bash "$LAT/install.sh" > "$L/install$try.log" 2>&1; code=$?
        say "install.sh $skip: exit $code, $(minutes "$t") min"
        [ $code = 0 ] && break
        at=$(grep -E '^===> (cloning|reusing|installing)' "$L/install$try.log" | tail -1)
        say "it stopped in the part \"$at\". The end of the log:"
        grep -vE '^ *$|^Requirement already' "$L/install$try.log" | tail -30 | cut -c1-240 | note
        case "$at" in
            *BBHx*) skip="$skip SKIP_BBHX=1";;
            *GBGPU*) skip="$skip SKIP_GBGPU=1";;
            *phentax*) skip="$skip SKIP_PHENTAX=1";;
            *FastEMRIWaveforms*) skip="$skip SKIP_FEW=1";;
            *) say "stopped: nothing works without this part"; exit 1;;
        esac
    done
    tail -3 "$L/install$try.log" | note
    # As the install page says; and what only the tests need
    t=$(date +%s)
    "${CONDA_EXE:-conda}" install -y -p "$CONDA_PREFIX" -c conda-forge --override-channels mpi4py > "$L/mpi4py.log" 2>&1 ||
        say "mpi4py could not be installed, see logs/mpi4py.log"
    python -m pip install pytest domania "enchilada>=0.4,<0.5" > "$L/test_packages.log" 2>&1 ||
        say "the packages for the tests could not be installed, see logs/test_packages.log"
    say "mpi4py and the packages for the tests: $(minutes "$t") min"
    # the small one of the data files of FastEMRIWaveforms, 10 MB, for the orbits of EMRIs
    FEW_FILE_ALLOW_DOWNLOAD=yes python -W ignore -c 'from few import get_file_manager as m; print(m().get_file("KerrEccEqFluxData.h5"))' \
        > "$L/few_file.log" 2>&1 || say "the file with the EMRI orbits could not be downloaded, see logs/few_file.log"
    if [ "${EMRI:-0}" = 1 ]; then
        t=$(date +%s); say "the files for EMRI waveforms, 5.2 GB ..."
        few_files fetch > "$L/few_files.log" 2>&1 || say "NOT OK, they could not be downloaded, see logs/few_files.log"
        say "downloaded in $(minutes "$t") min"
    fi
}
which_compiler() {      # the one that the packages are compiled with is chosen by cmake
    command -v cmake > /dev/null || return
    mkdir -p "$W/probe" && printf 'cmake_minimum_required(VERSION 3.23)\nproject(probe LANGUAGES CXX Fortran)\n%s\n' \
        'message(STATUS "takes ${CMAKE_CXX_COMPILER} (${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}) and ${CMAKE_Fortran_COMPILER}")' \
        > "$W/probe/CMakeLists.txt"
    cmake -S "$W/probe" -B "$W/probe/build" > "$L/probe.log" 2>&1
    say "cmake $(cmake --version | sed -n '1s/.* //p') $(sed -n 's/^-- takes/takes/p' "$L/probe.log")$(grep -m1 -A1 'CMake Error' "$L/probe.log" | tr '\n' ' ')"
}
what_was_built() {
    python -m pip freeze > "$L/freeze.txt" 2> /dev/null
    python -W ignore - > "$L/imports.log" 2>&1 <<'E'
for name in ("gpubackendtools", "eryn", "lisatools", "bbhx", "gbgpu", "few", "phentax", "jax", "mpi4py.MPI", "mojito"):
    try:
        module = __import__(name, fromlist=["x"])
        extra = ""
        if hasattr(module, "has_backend"):
            extra = f", CPU code works: {module.has_backend('gbt_cpu' if name == 'gpubackendtools' else 'cpu')}"
        if name == "jax":
            extra = f", runs on {module.devices()[0]}"
        print(f"  {name} {getattr(module, '__version__', '')}{extra}")
    except BaseException as error:
        print(f"  {name}: NOT OK, {type(error).__name__}: {str(error).splitlines()[0][:200] if str(error) else ''}")
E
    grep '^  ' "$L/imports.log" | note
    # Libraries from outside the environment. /usr/lib and /System belong to macOS.
    find "$(python -c 'import site; print(site.getsitepackages()[0])')" -path '*_backend_cpu/*.so' |
        while read -r lib; do
            echo "$(basename "$(dirname "$lib")")/$(basename "$lib")"
            otool -L "$lib" | sed 1d | awk '{print "    " $1}'
            otool -l "$lib" | awk '/LC_RPATH/ {r = 3} r-- == 1 {print "    rpath " $2}'
        done > "$L/libraries.txt"
    say "compiled modules: $(grep -c '^[^ ]' "$L/libraries.txt"); they use: $(grep -vE '^[^ ]|^    rpath' "$L/libraries.txt" |
        sed 's|^ *||' | sort | uniq -c | sort -rn | awk '{printf "%s (%s) ", $2, $1}')"
    local foreign; foreign=$(grep -E '/opt/homebrew|/usr/local|/opt/local' "$L/libraries.txt" | sort | uniq -c)
    if [ -n "$foreign" ]; then say "NOT OK, libraries from outside the environment:"; echo "$foreign" | note
    else say "no library comes from Homebrew or MacPorts: ok"; fi
    say "numpy uses: $(python -W ignore -c '
import numpy
found = numpy.show_config(mode="dicts")["Build Dependencies"]
print(found["blas"]["name"], found["lapack"]["name"])')"
}
if wants install; then
    t0=$(date +%s)
    which_compiler; install; what_was_built
    say "part install: $(minutes "$t0") min, $(du -sg "$W" | cut -f1) GB in WORKDIR"
fi
cd "$LAT" || { echo "no lisatools in $W: run the part  install  first"; exit 1; }

# ---- 2. the examples of the README and of the first pages
if wants pages; then
    t0=$(date +%s)
    python docs/run_pages.py > "$L/pages.log" 2>&1; code=$?
    grep -E '^(===|FAILED|Failed|All pages)' "$L/pages.log" | note
    [ $code = 0 ] || grep -B12 '^FAILED' "$L/pages.log" | cut -c1-200 | note
    say "part pages: $([ $code = 0 ] && echo ok || echo "NOT OK"), $(minutes "$t0") min"
fi

# ---- 3. the tests, every file in a process of its own
if wants tests; then
    t0=$(date +%s)
    # GB on Linux; these run alone, or not at all when there is not enough memory
    alone=""; left=""
    for x in test_mbh_windowed_signal_gen.py:9 test_sobbh_chunked_move.py:8 test_sobbh_lookup_move.py:6 \
             test_emri_tof_feed.py:6 test_gb_wdm_comp_build.py:6 test_emri.py:9 test_sobbh_wdm_direct.py:5 \
             test_sobbh_lookup_kernel.py:5 test_sobbh_lookup_batching.py:5 test_sobbh_sparse_response.py:5 \
             test_emri_sparse_response.py:5 test_response_wrapper_length.py:5; do
        if [ "${x#*:}" -le $MOST ]; then alone="$alone ${x%:*}"; else left="$left ${x%:*}"; fi
    done
    j=$((FREE / 5)); [ $j -ge 1 ] || j=1; [ $j -le $((CORES - 1)) ] || j=$((CORES - 1))
    say "the tests start, $j files at a time${left:+. Left out, because they are too large:$left}"
    python tests/run_each.py -j $j --memory 6 --memory-alone $MOST --timeout 1800 \
        --out "$L/tests" --alone $alone --skip $left > "$L/tests.log" 2>&1
    code=$?
    cat "$L/tests/summary.md" 2> /dev/null | note
    [ -e "$L/tests/summary.md" ] || tail -15 "$L/tests.log" | note
    say "part tests: $([ $code = 0 ] && echo ok || echo "NOT OK"), $(minutes "$t0") min"
fi

# ---- 4. the reference numbers were made on x86 processors: how far off is this Mac?
cat > "$W/accuracy.py" <<'E'
"""Largest change of each reference value on this computer, whether or not the test accepts it."""
import importlib
import sys
import time

import numpy as np

from tests.reference.fixed_inputs import RTOL_ELSEWHERE, load

engine = sys.argv[1]
start, record = time.time(), load(engine)
values = importlib.import_module(f"tests.reference.test_{engine}").compute()
rows, other = [], []
for name, old in record["values"].items():
    if name not in values:
        other.append(f"{name}: not computed")
        continue
    new, limit, scale = values[name], RTOL_ELSEWHERE[engine], None
    if isinstance(new, dict):
        limit, new = new.get("elsewhere", limit), new["values"]
    if isinstance(old, dict):
        scale, old = np.abs(np.asarray(old["scale"], dtype=float)), old["values"]
    old, new = np.asarray(old), np.asarray(new)
    if limit is None:
        continue                # steps of an integrator, which differ on every processor
    if old.shape != new.shape:
        other.append(f"{name}: shape {old.shape} -> {new.shape}")
    elif old.dtype.kind in "biu" and new.dtype.kind in "biu":
        if (old != new).any():
            other.append(f"{name}: {int((old != new).sum())} of {old.size} whole numbers differ")
    elif old.size:
        scale = np.abs(old) if scale is None else scale
        size = np.abs(new - old) / np.maximum(scale, 1e-300)
        rows.append((float(np.max(size)) / limit, float(np.max(size)), limit, name, int((~(size <= limit)).sum()), old.size))
rows.sort(reverse=True)
bad = [r for r in rows if not r[0] <= 1] + other
print(f"  {engine}: {'NOT OK' if bad else 'ok'}, {len(rows)} numbers or lists of numbers, {time.time() - start:.0f} s")
for part, size, limit, name, n, of in rows[:4 if not bad else 25]:
    print(f"    {name}: largest change {size:.1e} (limit {limit:g})" + (f", {n} of {of} above it" if n else ""))
for line in other[:20]:
    print("    " + line)
sys.exit(bool(bad))
E
if wants accuracy; then
    t0=$(date +%s); bad=0
    engines="noise gb sobbh mbh emri_orbit"; [ "${EMRI:-0}" = 1 ] && engines="$engines emri"
    for engine in $engines; do
        PYTHONPATH=$LAT python -W ignore "$W/accuracy.py" $engine > "$L/accuracy_$engine.log" 2>&1 || bad=$((bad + 1))
        grep -qE "^  $engine:" "$L/accuracy_$engine.log" && grep -E '^  ' "$L/accuracy_$engine.log" | note ||
            { echo "  $engine: NOT OK, it stopped:" ; tail -5 "$L/accuracy_$engine.log" | cut -c1-200; } | note
    done
    say "part accuracy: $([ $bad = 0 ] && echo ok || echo "NOT OK for $bad of the engines"), $(minutes "$t0") min"
fi

# ---- 5. the tutorials
if wants tutorials; then
    t0=$(date +%s); cd "$W/LATW" || exit 1
    # what the container has beyond install.sh, in the same versions; what is there stays
    python - container/requirements.txt > "$W/missing.txt" <<'E'
import importlib.metadata
import sys
for line in open(sys.argv[1]):
    name = line.split("==")[0].strip()
    if name and not name.startswith("#") and name not in ("mpich",):
        try:
            importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            print(line.strip())
E
    say "packages of the tutorials that install.sh does not bring: $(tr '\n' ' ' < "$W/missing.txt")"
    python -m pip install -r "$W/missing.txt" > "$L/tutorial_packages.log" 2>&1 || say "some could not be installed, see logs/tutorial_packages.log"
    # GB on Linux
    left=""; run=""
    size() {
        case "$1" in
            01_*) echo 5;; 02_*) echo 7;; 03_*) echo 13;; 06_*) echo 9;; X2_*) echo 7;; X8_*) echo 5;; *) echo 2;;
        esac
    }
    for nb in tutorials/[0-9]*.ipynb tutorials/further/answers/*-complete.ipynb; do
        name=$(basename "$nb" .ipynb)
        case "$name" in
            03_*|06_*|X2_*) [ "${EMRI:-0}" = 1 ] || { left="$left $name (needs the EMRI file);"; continue; };;
        esac
        if [ "$(size "$name")" -le $MOST ]; then run="$run $nb"
        else left="$left $name (needs $(size "$name") GB);"; fi
    done
    say "the tutorials start${left:+. Left out:$left}"
    python scripts/execute_notebooks.py --minutes 30 --out "$L/tutorials" $run > "$L/tutorials.log" 2>&1; code=$?
    cat "$L/tutorials/results.md" 2> /dev/null | note
    [ -e "$L/tutorials/results.md" ] || tail -15 "$L/tutorials.log" | note
    say "part tutorials: $([ $code = 0 ] && echo ok || echo "NOT OK"), $(minutes "$t0") min"
fi

# ---- 6. the summary
{
    echo; echo "Summary"
    grep -E '^== [0-9:]+ (part |install.sh|stopped|NOT OK|no library)' "$OUT" | cut -c4-
} > "$W/summary.txt"
cat "$W/summary.txt" | note
say "done, $(minutes "$START") min in total"

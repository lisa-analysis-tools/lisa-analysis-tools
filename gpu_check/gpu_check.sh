#!/bin/bash
# Check the open pull requests of the family together on one GPU, before they are merged.
#
#   bash gpu_check.sh WORKDIR        (the three .py files must lie next to it)
#
# Run it on a node with one GPU and access to the internet, with the CUDA module loaded and a NEW
# Python 3.12 environment active, for example the one of the README of lisatools:
#
#   conda create -n gpucheck -c conda-forge --override-channels \
#       python=3.12 cxx-compiler pkgconfig conda-forge/label/lapack_rc::liblapacke
#
# WORKDIR must be new or empty. The script makes its own clones there. It does not touch your
# checkouts, the environment of your runs, or any store.
# Send back WORKDIR/results.txt. If something failed: the folder WORKDIR/logs as well.
# Keep the folder and the environment until the results are read.
#
# It builds the family (part 1), looks at the memory that JAX takes (part 2), runs the tests that
# can use a GPU (part 3), compares the new step rule of the verification binaries on the GPU with
# the CPU (part 4), and, with CUDA 12, tests BBHx 1.2.6 against the published lisatools in an
# environment of its own (part 7). Part 5 looks at the temperature swaps of the galactic binaries,
# part 6 at their new waveform, part 8 at the state that comes after this one. Between the two, warm_density.py tests the density of births from the
# warm start (#134), and table_gpu.py builds the lookup tables of EMRIs and stellar-mass binaries (#146).
#
# ROUND=2 bash gpu_check.sh WORKDIR2    does the same for the second round of changes, the branches
# batch-2 of all five packages (faster kernels, the ends of the orbit tables, the ready-made fits),
# without parts 7 and 8. It can follow the first check in the same session, in a second new environment.
#
# The GPU code is compiled for the GPU of this node only. STEP=build does part 1 alone, without a GPU: it needs
# nvcc, the internet, and the generation of the GPU as ARCH (80 for an A100, 90 for an H100). STEP=run does
# the rest later, with the same WORKDIR and environment, on a node with that GPU.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
for f in swap_prices.py waveform_gpu.py warm_density.py table_gpu.py; do [ -f "$HERE/$f" ] || { echo "$f is missing next to this script"; exit 1; }; done
W=${1:?usage: gpu_check.sh WORKDIR}; mkdir -p "$W" || exit 1; W=$(cd "$W" && pwd)
STEP=${STEP:-all}
case $STEP in all | build | run) ;; *) echo "STEP is build, run, or not set"; exit 1;; esac
if [ "$STEP" = run ]; then
    [ -f "$W/built" ] || { echo "$W was not built: STEP=build first"; exit 1; }
else
    [ -z "$(ls -A "$W")" ] || { echo "$W is not empty"; exit 1; }
fi
command -v nvcc > /dev/null || { echo "no nvcc: load the CUDA module"; exit 1; }
HERE_ARCH=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2> /dev/null | head -1 | tr -d '. ')
[ "$STEP" = build ] || [ -n "$HERE_ARCH" ] || { echo "no GPU"; exit 1; }
[ "$STEP" != build ] || [ -n "${ARCH:-$HERE_ARCH}" ] || { echo "no GPU here: say which one it is for, for example ARCH=80 for an A100"; exit 1; }
OUT=$W/results.txt; L=$W/logs; mkdir -p "$L"
say() { echo "== $(date +%H:%M) $*" | tee -a "$OUT"; }
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
unset PYTHONPATH GF_MOVE_TIMING XLA_PYTHON_CLIENT_PREALLOCATE XLA_PYTHON_CLIENT_MEM_FRACTION
python -c 'import sys; sys.exit(sys.version_info[:2] != (3, 12))' || { echo "Python 3.12 is needed"; exit 1; }
if [ "$STEP" != run ]; then
    python -c 'import lisatools' 2> /dev/null && { echo "lisatools is installed here already: use a new environment"; exit 1; }
else
    python -c 'import lisatools' 2> /dev/null || { echo "lisatools is not installed here: activate the environment of STEP=build"; exit 1; }
fi

# ---- 1. the open branches of every package, under the names that install.sh checks out
get() {  # repository, branch, folder, name
    git clone -q -b "$2" "https://github.com/lisa-analysis-tools/$1.git" "$W/$3" || exit 1
    git -C "$W/$3" checkout -q -B "$4"
    say "$3 $2 $(git -C "$W/$3" rev-parse --short HEAD)"
}
case "${ROUND:-1}" in
    1) gbt=tidy; eryn=tidy; lat=gpu-ready; bbhx=physics-checks; gbgpu=fd-closed-form;;
    2) gbt=batch-2; eryn=batch-2; lat=batch-2; bbhx=batch-2; gbgpu=batch-2;;
    *) echo "ROUND is 1 or 2"; exit 1;;
esac
CUDA=$(nvcc --version | sed -n 's/.*release \([0-9]*\)\..*/\1/p')
if [ "$STEP" != run ]; then
say "round ${ROUND:-1}"
get GPUBackendTools $gbt GPUBackendTools spline
get Eryn $eryn Eryn dev
get lisa-analysis-tools $lat LISAanalysistools dev
get BBHx $bbhx BBHx dev
get GBGPU $gbgpu GBGPU dev
say "nvcc $(nvcc --version | sed -n 's/.*release \([0-9.]*\).*/\1/p')"
# only for the GPU of this check. By itself lisatools compiles for five generations of GPUs, which takes several times longer
A=${ARCH:-$HERE_ARCH}
if nvcc --list-gpu-arch 2> /dev/null | grep -qx "compute_$A"; then
    export CMAKE_ARGS="${CMAKE_ARGS:-} -DGBT_CUDA_ARCH=$A -DLISATOOLS_CUDA_ARCH=$A -DBBHX_CUDA_ARCH=$A -DGBGPU_CUDA_ARCH=$A"
    say "compiled for the GPU generation $A only"
else
    say "this nvcc does not know the GPU generation $A: compiled for the usual ones"
fi

# GIT_PULL=0 keeps the clones where they are. EMRIs are not part of this check: few3_check.sh.
( cd "$W/LISAanalysistools" && GIT_PULL=0 SKIP_FEW=1 bash install.sh &&
  python -m pip install pytest "cupy-cuda${CUDA}x" ) > "$L/install.log" 2>&1
code=$?; say "install: exit $code"
[ $code = 0 ] || { tail -30 "$L/install.log" >> "$OUT"; say "stopped"; exit 1; }
python -m pip install mpi4py > "$L/mpi4py.log" 2>&1 || say "mpi4py could not be installed; some tests will fail"
echo "$A" > "$W/built"
[ "$STEP" != build ] || { say "built for $A. Next, on a node with this GPU: STEP=run, the same WORKDIR and environment"; exit 0; }
fi
say "$(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader | head -1)"
[ "$(cat "$W/built")" = "$HERE_ARCH" ] || say "built for the GPU generation $(cat "$W/built"), this one is $HERE_ARCH"
# JAX with the CUDA of the module, as the long runs have it; otherwise with a CUDA of its own
V=$(python -c 'import jax; print(jax.__version__)')
for kind in "cuda${CUDA}_local" "cuda${CUDA}"; do
    python -m pip install "jax[$kind]==$V" >> "$L/jax.log" 2>&1
    s=$(XLA_PYTHON_CLIENT_PREALLOCATE=false python -c 'import jax; print(jax.devices()[0].platform)' 2>> "$L/jax.log" | tail -1)
    say "JAX $V [$kind] runs on: ${s:-nothing, see logs/jax.log}"
    [ "$s" = gpu ] && break
done
python - >> "$OUT" 2>&1 <<'BACKENDS'
import cupy
import bbhx, gbgpu, lisatools
for package in (lisatools, gbgpu, bbhx):
    print("==", package.__name__, "GPU backend:", package.get_backend("gpu").name)
BACKENDS

# ---- 2. the memory that JAX takes, with the settings of lisatools (#113)
cd "$W" && python - >> "$OUT" 2>&1 <<'MEMORY'
try:
    import cupy as cp
    import numpy as np

    def used():
        free, total = cp.cuda.Device().mem_info
        return (total - free) / 2**30, total / 2**30

    cp.zeros(1)
    before, total = used()
    from lisatools.jax import configure_jax
    jax = configure_jax()
    jax.numpy.zeros(1).block_until_ready()
    start = used()[0] - before
    good = start < 0.1 * total and jax.config.jax_enable_x64 and jax.devices()[0].platform == "gpu"
    print(f"== JAX: {'ok' if good else 'NOT OK'}: {jax.devices()[0]}, 64 bit: {jax.config.jax_enable_x64}, "
          f"{start:.2f} of {total:.0f} GB taken at the start")
    from bbhx.mbhtdionfly import MBHTDIonFly
    from lisatools.detector import EqualArmlengthOrbits
    from lisatools.response.tdiconfig import TDIConfig
    from phentax.waveform import IMRPhenomTHM
    T, dt = 30 * 86400.0, 5.0
    wave = IMRPhenomTHM(higher_modes=[21, 33, 44], include_negative_modes=True, t_low_fit=True,
                        coarse_grain=True, atol=1e-10, rtol=1e-10, T=T)
    gen = MBHTDIonFly(wave, EqualArmlengthOrbits(force_backend="gpu"), TDIConfig("2nd generation"),
                      dt, T, 0.0, force_backend="gpu")
    row = np.array([2.0e6, 8.0e5, 0.3, 0.1, 3.0e4, 1.2, 0.7, 2.1, 0.4, 0.9, 0.8 * T])
    for n in (1, 8):
        gen.call_batch(*np.repeat(row[None], n, 0).T, upsample_t_arr=cp.arange(0.0, T, dt), combine=True)
        cp.get_default_memory_pool().free_all_blocks()
        peak = jax.devices()[0].memory_stats()["peak_bytes_in_use"] / 2**30
        print(f"== after {n} merger waveforms: {used()[0] - before:.2f} GB held on the GPU, "
              f"highest use by JAX {peak:.2f} GB")
except Exception as e:
    print("== JAX memory: failed:", repr(e))
MEMORY

# ---- 3. the tests; every file in a process of its own
export XLA_PYTHON_CLIENT_PREALLOCATE=false      # several processes share the GPU from here on
t() {  # package
    cd "$W/$1" || return
    for f in tests/test_*.py; do
        n=$1.$(basename "$f" .py)
        python -W ignore -m pytest -q -rfEs -p no:cacheprovider "$f" > "$L/$n.log" 2>&1
        s=$(grep -vE '^SKIPPED' "$L/$n.log" | grep -E '[0-9]+ (passed|failed|skipped|error)' | tail -1)
        sed -n "s|^SKIPPED|$1 SKIPPED|p" "$L/$n.log" >> "$L/skipped.txt"
        case "$s" in
            *failed*|*error*|"") say "$n: ${s:-stopped}"
                grep -E '^(FAILED|ERROR)' "$L/$n.log" | cut -c1-200 >> "$OUT";;
            *) echo "$n: $s" >> "$L/passed.txt";;
        esac
    done
}
for p in GPUBackendTools Eryn BBHx GBGPU; do t $p; done
say "test files without a failure in these four packages: $(cat "$L/passed.txt" 2>/dev/null | wc -l)"
say "tests skipped in these four packages, by reason:"
sed -E 's/^([A-Za-z]+) SKIPPED \[([0-9]+)\] [^ ]+ /\1, \2 tests: /' "$L/skipped.txt" 2>/dev/null | cut -c1-180 | sort -u >> "$OUT"
cd "$W/LISAanalysistools" || exit 1
say "the tests of lisatools start"
python tests/run_each.py $(grep -lEi 'cupy|cuda|gpu' tests/test_*.py) tests/reference/test_*.py \
    -j 3 --memory 16 --memory-alone 32 --timeout 1800 --out "$L/lisatools" \
    --alone test_mbh_windowed_signal_gen.py test_gb_wdm_comp_build.py test_emri_tof_feed.py \
      test_sobbh_chunked_move.py test_sobbh_lookup_move.py > "$L/lisatools.log" 2>&1
say "the tests of lisatools are finished"
cat "$L/lisatools/summary.md" >> "$OUT"

# ---- 4. the kept information matrix of the verification binaries, GPU against CPU
cat > "$W/known_binaries.py" <<'KNOWN'
"""The kept information matrix of the known binaries (#121) on a GPU, against the CPU.

    python known_binaries.py cpu    then    python known_binaries.py gpu

Run it in the folder of lisatools. The small fit is the one of tests/test_vgb_edge_bands.py:
two binaries, two temperatures, two walkers, ten rows of ten steps, all at the same start.
"""
import sys
from unittest import mock

import numpy as np

sys.path.insert(0, ".")
from tests.test_vgb_edge_bands import _small_vgb_fit

from lisatools.globalfit.moves.gbspecialstretch import VGBSpecialStretchMove
from lisatools.globalfit.stock import erebor

gpu, RENEW = sys.argv[1] == "gpu", 40


def host(x):
    return x.get() if hasattr(x, "get") else np.asarray(x)


steps, draw, lite, module = {}, VGBSpecialStretchMove.in_model_proposal, erebor.vgb_lite, []


def in_model_proposal(move, coords, chol, sorter, ids, model):
    module[:] = [type(coords).__module__.split(".")[0]]
    t, w, l, ids_, table, x = (host(a) for a in (
        sorter.temp_inds, sorter.walker_inds, sorter.leaf_inds, ids, move._obs_eigen_table, coords))
    for i, row in enumerate(ids_):
        steps.setdefault((int(t[row]), int(w[row]), int(l[row])), []).append((table[row].copy(), x[i].copy()))
    return draw(move, coords, chol, sorter, ids, model)


def vgb_lite(*args, **kwargs):
    fit = lite(*args, **kwargs)
    fit.general.use_gpu = gpu
    return fit


ok = True


def check(what, good, value=""):
    global ok
    ok &= bool(good)
    print(f"== known binaries, {sys.argv[1]}: {what}: {'ok' if good else 'NOT OK'} {value}")


with mock.patch.object(VGBSpecialStretchMove, "in_model_proposal", in_model_proposal), \
        mock.patch.object(VGBSpecialStretchMove, "kept_matrix_renew_after", RENEW), \
        mock.patch.object(erebor, "vgb_lite", vgb_lite), \
        _small_vgb_fit((0.3117, 2.05), (0.01, 0.1)) as fit:
    for model, state in fit.sample(store=False):
        pass
    info = state.sub_states["vgb"].band_info
    share = host(info["band_num_accepted"]).sum() / host(info["band_num_proposed"]).sum()
    swaps = int(host(info["band_swaps_accepted"]).sum())
    apart = np.abs(host(state.log_like).ravel() - host(model.analysis_container_arr.likelihood()).ravel()).max()

check("the arrays are where they should be", module == ["cupy" if gpu else "numpy"], module[0])
check("eight matrices, 100 steps each", len(steps) == 8 and {len(s) for s in steps.values()} == {100})
still = max(np.ptp([a[0] for a in s[part]], axis=0).max() for s in steps.values()
            for part in (slice(0, RENEW), slice(RENEW, None)))
check("a matrix stays the same until it is renewed", still == 0.0, f"{still:.1e}")
check("the chains move", min(len(np.unique([a[1][1] for a in s])) for s in steps.values()) > 20)
check("swaps are accepted", swaps > 10, swaps)
check("accepted share", 0.3 < share < 0.95, f"{share:.2f}")
check("stored log-likelihood against the residual", apart < 1e-4, f"{apart:.1e}")
first = np.array([np.abs(steps[c][0][0]) for c in sorted(steps)])     # the sign of an axis is free
name = "known_binaries_cpu.npy"
if gpu:
    ref = np.load(name)
    off = np.abs(first - ref).max(axis=1) / np.abs(ref).max(axis=1)
    check("first matrices, GPU against CPU", off.max() < 1e-5, f"{off.max():.1e}")
else:
    np.save(name, first)
sys.exit(0 if ok else 1)
KNOWN
for where in cpu gpu; do
    say "known binaries on the $where start"
    python -W ignore "$W/known_binaries.py" $where > "$L/known_binaries_$where.log" 2>&1
    code=$?; grep '^==' "$L/known_binaries_$where.log" | tee -a "$OUT"
    say "known binaries, $where: exit $code"
    [ $code = 0 ] || tail -15 "$L/known_binaries_$where.log" >> "$OUT"
done

# speed of the batched on-the-fly response of BBHx
cd "$W" && python - >> "$OUT" 2>&1 <<'E'
import time
import numpy as np
try:
    import cupy as cp
    from bbhx.mbhtdionfly import MBHTDIonFly
    from lisatools.detector import EqualArmlengthOrbits
    from lisatools.response.tdiconfig import TDIConfig
    from phentax.waveform import IMRPhenomTHM
    T, dt = 30 * 86400.0, 5.0
    wave = IMRPhenomTHM(higher_modes=[21, 33, 44], include_negative_modes=True, t_low_fit=True,
                        coarse_grain=True, atol=1e-10, rtol=1e-10, T=T)
    gen = MBHTDIonFly(wave, EqualArmlengthOrbits(force_backend="gpu"), TDIConfig("2nd generation"),
                      dt, T, 0.0, force_backend="gpu")
    row = np.array([2.0e6, 8.0e5, 0.3, 0.1, 3.0e4, 1.2, 0.7, 2.1, 0.4, 0.9, 0.8 * T])
    rows, t = np.repeat(row[None], 8, 0), cp.arange(0.0, T, dt)
    rows[:, 9] = np.linspace(0, 1, 8)
    def clock(fn, n=5):
        fn(); cp.cuda.get_current_stream().synchronize(); t0 = time.perf_counter()
        for _ in range(n):
            fn()
        cp.cuda.get_current_stream().synchronize(); return (time.perf_counter() - t0) / n
    one = clock(lambda: [gen(*r, upsample_t_arr=t, combine=True) for r in rows])
    many = clock(lambda: gen.call_batch(*rows.T, upsample_t_arr=t, combine=True))
    a = cp.stack([cp.asarray(gen(*r, upsample_t_arr=t, combine=True)).reshape(3, -1) for r in rows])
    b = gen.call_batch(*rows.T, upsample_t_arr=t, combine=True)
    print(f"== on-the-fly response, 8 binaries: one at a time {one:.3f} s, together {many:.3f} s, "
          f"largest difference {float(cp.abs(a - b).max() / cp.abs(a).max()):.1e}")
except Exception as e:
    print("== on-the-fly timing failed:", repr(e))
E

# ---- 5. the swaps down the temperature ladder of the galactic binaries, and the restarted ladder (#106)
cd "$W/LISAanalysistools" || exit 1
say "the swaps start"
python -W ignore "$HERE/swap_prices.py" gpu > "$L/swaps.log" 2>&1
code=$?; grep -E '^==' "$L/swaps.log" >> "$OUT"
say "swaps: exit $code, lines with NOT OK: $(grep -c 'NOT OK' "$L/swaps.log")"
[ $code = 0 ] || tail -15 "$L/swaps.log" >> "$OUT"

# ---- 5b. the density of births from the warm start of the galactic binaries (#134)
python -W ignore "$HERE/warm_density.py" > "$L/warm_density.log" 2>&1
code=$?; grep -E '^==' "$L/warm_density.log" >> "$OUT"
say "warm start density: exit $code"
[ $code = 0 ] || tail -15 "$L/warm_density.log" >> "$OUT"

# ---- 5c. the lookup tables of EMRIs and stellar-mass binaries, built on the GPU (#146)
python -W ignore "$HERE/table_gpu.py" "$W/tables" > "$L/tables.log" 2>&1
code=$?; grep -E '^==' "$L/tables.log" >> "$OUT"
say "lookup tables: exit $code"
[ $code = 0 ] || tail -15 "$L/tables.log" >> "$OUT"

# ---- 6. the new waveform of the galactic binaries (GBGPU #46, lisa-analysis-tools #129)
say "the waveform starts"
python -W ignore "$HERE/waveform_gpu.py" > "$L/waveform.log" 2>&1
code=$?; grep -E '^==' "$L/waveform.log" >> "$OUT"
say "waveform: exit $code, lines with NOT OK: $(grep -c 'NOT OK' "$L/waveform.log")"
[ $code = 0 ] || tail -15 "$L/waveform.log" >> "$OUT"

[ "${ROUND:-1}" = 1 ] || { say "done"; exit 0; }      # the rest belongs to the first round

# ---- 7. BBHx 1.2.6, built against the published lisatools
if [ "$CUDA" = 12 ]; then
    get BBHx release-1.2.6 BBHx-1.2.6 release-1.2.6
    python -m venv "$W/env126" && (
        . "$W/env126/bin/activate" && unset PIP_CONSTRAINT && cd "$W/BBHx-1.2.6" &&
        python -m pip install cupy-cuda12x "lisaanalysistools==1.2.8" "lisaanalysistools-cuda12x==1.2.8" &&
        python -m pip install . && cd "$W" &&
        python -c 'import bbhx; print("== GPU backend:", bbhx.get_backend("cuda12x").name)' &&
        python -W ignore -m unittest bbhx.tests.test_bbhx ) > "$L/bbhx_1.2.6.log" 2>&1
    say "BBHx 1.2.6: exit $? $(grep -E '^== |^Ran |^OK|^FAILED' "$L/bbhx_1.2.6.log" | tr '\n' ' ')"
    grep -E '^(ERROR|FAIL):' "$L/bbhx_1.2.6.log" >> "$OUT"
else
    say "BBHx 1.2.6: left out, the published lisatools 1.2.8 is for CUDA 12 only, this is CUDA $CUDA"
fi

# ---- 8. the state after this one: a swap of the galactic binaries counts the free places (#150), and
# no ladder is left without a turn (#153).
# Only Python differs, so nothing is built again. It comes last: if it fails, the rest still counts.
cd "$W/LISAanalysistools" || exit 1
if ! git fetch -q origin gpu-next 2> /dev/null; then
    say "next state: there is none yet, part 8 is left out"
elif [ -n "$(git diff --name-only HEAD FETCH_HEAD -- src/lisatools/cutils CMakeLists.txt pyproject.toml)" ]; then
    say "next state: its compiled code differs, part 8 is left out"
else
    git checkout -q --detach FETCH_HEAD; say "next state: $(git rev-parse --short HEAD)"
    python -W ignore - >> "$OUT" 2>&1 <<'DEVICE'
try:
    from lisatools.globalfit.stock.erebor.common import cupy_available
    print("== next: a fit without USE_GPU takes the GPU:", "ok" if cupy_available() else "NOT OK")
except Exception as e:
    print("== next: the question for a GPU failed:", repr(e))
DEVICE
    python -W ignore "$HERE/swap_prices.py" gpu > "$L/next_swaps.log" 2>&1
    code=$?; grep -E '^==' "$L/next_swaps.log" | sed 's/^==/== next:/' >> "$OUT"
    say "next state, swaps: exit $code, lines with NOT OK: $(grep -c 'NOT OK' "$L/next_swaps.log")"
    [ $code = 0 ] || tail -15 "$L/next_swaps.log" >> "$OUT"
    python -W ignore -m pytest -q -p no:cacheprovider tests/test_free_places.py tests/test_vertical_swap.py \
        tests/test_vertical_ladder_pass.py tests/test_scheduler_ladders.py > "$L/next_tests.log" 2>&1
    say "next state, tests: $(tail -1 "$L/next_tests.log")"
    git checkout -q dev
fi
say "done"

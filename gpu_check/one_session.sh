#!/bin/bash
# Everything that needs a GPU before the next merge, in one session.
#
#   bash gpu_check/one_session.sh WORKDIR
#
# Run it on a node with ONE GPU, 9 cores or more and access to the internet, with the CUDA module
# loaded and a NEW Python 3.12 environment active:
#
#   conda create -n gpucheck -c conda-forge --override-channels \
#       python=3.12 cxx-compiler pkgconfig conda-forge/label/lapack_rc::liblapacke
#   conda activate gpucheck
#
# WORKDIR must be new or empty, without a space in its path, with 40 GB of free space. Nothing else on
# the machine is touched. The parts, one after the other:
#   check   the branches batch-2 of all five packages (gpu_check.sh, ROUND=2). They contain everything
#           that waits for a merge, so the first round is not needed
#   speed   how fast the kernels are, before and after the changes (gpu_speed.sh, about 30 minutes)
#   group   the group stretch move of Eryn (gpu_group_stretch.sh, about 2 minutes)
# If a part fails, the next one still runs. ONLY="speed group" runs these parts only.
#
# Most of the first part is compiling. To keep the GPU free meanwhile, do it before, on a node with the CUDA module
# and the internet but without a GPU, with the same environment:
#   STEP=build ARCH=80 bash gpu_check/one_session.sh WORKDIR      (80: A100, 90: H100)
#   STEP=run bash gpu_check/one_session.sh WORKDIR                (on the GPU)
#
# Send back WORKDIR/send_back.tar.gz. Keep WORKDIR and the environment until it is read.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
W=${1:?usage: one_session.sh WORKDIR}; mkdir -p "$W" || exit 1; W=$(cd "$W" && pwd)
case "$W" in *" "*) echo "the path of WORKDIR must not contain a space"; exit 1;; esac
STEP=${STEP:-all}
if [ "$STEP" = build ]; then STEP=build ROUND=2 exec bash "$HERE/gpu_check.sh" "$W/check"; fi
if [ "$STEP" = run ]; then
    [ -f "$W/check/built" ] || { echo "$W was not built: STEP=build first"; exit 1; }
else
    [ -z "$(ls -A "$W")" ] || { echo "$W is not empty"; exit 1; }
fi
ONLY=${ONLY:-check speed group}
collect() {
    cd "$W" || return
    tar -czf send_back.tar.gz $(ls -d summary.txt check/results.txt check/logs speed/speed.txt speed/speed.json \
        speed/logs group/group_stretch.txt group/install.log 2> /dev/null)
    echo; echo "Please send back $W/send_back.tar.gz ($(du -h send_back.tar.gz | cut -f1))"
}
trap collect EXIT
part() {  # name, command ...
    local name=$1 t=$SECONDS code; shift
    case " $ONLY " in *" $name "*) ;; *) return;; esac
    echo "######## $name, $(date +%H:%M)"
    "$@"; code=$?
    echo "$name: exit $code, $(( (SECONDS - t) / 60 )) minutes" | tee -a "$W/summary.txt"
}
part check env STEP=$STEP ROUND=2 bash "$HERE/gpu_check.sh" "$W/check"
part speed bash "$HERE/../gpu_speed/gpu_speed.sh" "$W/speed"
part group env ERYN_BRANCH=batch-2 bash "$HERE/../gpu_speed/gpu_group_stretch.sh" "$W/group"
echo; cat "$W/summary.txt"

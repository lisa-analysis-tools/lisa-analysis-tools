#!/bin/bash
# All GPU checks, one after the other.
#
#   bash run_all.sh WORKDIR [AMPLITUDE_DIR]
#
# Run it on a node with one GPU, 9 or more cores and access to the internet, with the CUDA module
# loaded and a NEW Python 3.12 environment active (see gpu_check.sh). WORKDIR must be new or empty,
# without a space in its path, with 40 GB of free space.
# AMPLITUDE_DIR (optional) is a folder that holds ZNAmps_l10_m10_n55_DS2Outer.h5 of FastEMRIWaveforms
# already; it saves a download of 5 GB. It is only read.
#
# Send back WORKDIR/results.txt. If a check stops, the next one still runs.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
W=${1:?usage: run_all.sh WORKDIR [AMPLITUDE_DIR]}; mkdir -p "$W" || exit 1; W=$(cd "$W" && pwd)
case "$W" in *" "*) echo "the path of WORKDIR must not contain a space"; exit 1;; esac
[ -z "$(ls -A "$W")" ] || { echo "$W is not empty"; exit 1; }
collect() {
    { for part in family few3; do
        echo "######## $part"; cat "$W/$part/results.txt" 2>/dev/null || echo "no results"
    done; } > "$W/results.txt"
}
trap collect EXIT
echo "1 of 2: the family (gpu_check.sh)"; bash "$HERE/gpu_check.sh" "$W/family"; collect
echo "2 of 2: FastEMRIWaveforms 3 (few3_check.sh)"; bash "$HERE/few3_check.sh" "$W/few3" ${2:+"$2"}; collect
echo "Finished. Please send back $W/results.txt"
tar -czf "$W/logs.tar.gz" -C "$W" family/logs few3/logs 2>/dev/null && echo "and, if something failed, $W/logs.tar.gz"

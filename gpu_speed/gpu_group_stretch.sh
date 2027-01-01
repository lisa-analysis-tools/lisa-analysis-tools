#!/bin/bash
# Does the group stretch move of Eryn run on a GPU, and with the right answer? About two minutes.
#
#   bash gpu_group_stretch.sh WORKDIR
#
# Run it on a node with one GPU and access to the internet, with the environment of gpu_check.sh
# active (conda activate gpucheck). That environment is only read: Eryn goes into an environment of
# its own in WORKDIR, which must be new or empty. Send back what it prints last.
set -u
HERE=$(cd "$(dirname "$0")" && pwd); W=${1:?usage: gpu_group_stretch.sh WORKDIR}
mkdir -p "$W" && W=$(cd "$W" && pwd) || exit 1
[ -z "$(ls -A "$W")" ] || { echo "$W is not empty"; exit 1; }
unset PYTHONPATH PIP_CONSTRAINT
SITE=$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))') || { echo "no python"; exit 1; }
git clone -q --depth 1 -b "${ERYN_BRANCH:-group-stretch-docs}" https://github.com/lisa-analysis-tools/Eryn.git "$W/Eryn" || exit 1
python -m venv "$W/env" && echo "$SITE" > "$("$W/env/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')/shared.pth"
"$W/env/bin/python" -m pip install -q --no-deps --ignore-installed "$W/Eryn" > "$W/install.log" 2>&1 || { tail -5 "$W/install.log"; exit 1; }
cd "$W" && "$W/env/bin/python" -c 'import eryn; print("eryn from", eryn.__file__)'
"$W/env/bin/python" -W ignore "$HERE/gpu_group_stretch.py" ${2:+"$2"} 2>&1 | tee "$W/group_stretch.txt"

#!/bin/bash
# env.sh ROOT LAUNCH.py OUT.bin: the environment that the 3-month launcher hands to the driver, with its own checks (EMRI: spline, the
# dense kernel is checked on a GPU only), stub data files, and stand-ins for sbatch, mpiexec and nvidia-smi
set -euo pipefail
here=$(cd $(dirname $0) && pwd); w=$PWD/env_work; mkdir -p $w/out $w/mojito/data/INSTRUMENT/L1 $w/mojito/data/COMBINED/L1
python - $w/mojito/data <<'PY'
import h5py, numpy as np, sys
with h5py.File(sys.argv[1] + "/INSTRUMENT/L1/NOISE_stub.h5", "w") as f: f["ltts/ltt_12"] = np.zeros(10)
with h5py.File(sys.argv[1] + "/COMBINED/L1/COMBINED_stub.h5", "w") as f: f["x"] = 0
PY
echo "export PATH=$here/stub:\$PATH" > $w/activate
sed -e "s#^activate.*#activate = $w/activate#" -e "s#^output.*#output = $w/out#" -e "s#^mojito.*#mojito = $w/mojito#" -e "s#^partition .*#partition = two#" -e "s#^partition_two_nodes.*#partition_two_nodes = four#" $(dirname $2)/site.cfg > $w/site.cfg
python $2 run 3mo --dry --site $w/site.cfg
f=$w/out/gf_prod_3mo_walkers4; sets=$(sed -n 's/^Settings given with the job: //p' $f/changes.txt)
env DUMP=$3 PATH=$here/stub:$PATH $sets EMRI_DIRECT_RESPONSE=spline STORE_DIR=$f/ NWALKERS=4 NGPUS=2 bash $f/launcher.sh

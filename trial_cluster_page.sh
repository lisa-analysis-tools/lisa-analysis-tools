set -uo pipefail
export OMPI_MCA_rmaps_base_oversubscribe=1 PRTE_MCA_rmaps_default_mapping_policy=:oversubscribe
R=$PWD/LISAanalysistools; mkdir -p cluster && cd cluster
cat > my_fit.py <<'PY'
from lisatools.globalfit.stock import erebor

fit = erebor.get_stock("noise_only_lite", data_mode="synthetic")
fit.run()
PY
export MAKE_DIAGNOSTIC_PLOTS=0
mpiexec --oversubscribe -n 2 python -c "from mpi4py import MPI; print(MPI.COMM_WORLD.Get_rank(), MPI.COMM_WORLD.Get_size())"
export FILE_STORE_DIR=try_cpu
python my_fit.py 2>&1 | tail -3; echo "exit ${PIPESTATUS[0]}"
mpiexec --oversubscribe -n 2 python my_fit.py 2>&1 | tail -3; echo "exit ${PIPESTATUS[0]}"
FILE_STORE_DIR=my_run NWALKERS=4 NUM_ITERATIONS=6 GF_MOVE_TIMING=1 GF_MONITOR_AFTER_SAVE=1 GF_MONITOR_PAGE_SHORT=1 GF_MONITOR_ITER=2 GF_MONITOR_SNAPSHOT=0 \
  mpiexec --oversubscribe -n 5 python -u my_fit.py 2>&1 | grep -E 'GF_TIMING|Error|HOLDING' | head -8
ls . my_run my_run/*_artifacts
head -8 my_run/*_artifacts/global_fit.log
grep -hE "WARNING|ERROR" my_run/*_artifacts/*.log | cut -d" " -f4- | sort | uniq -c | sort -n | tail -5
lisatools_store my_run/noise_smoke_test_testing.h5 | head -20
python -m lisatools.globalfit.monitor --short-page my_run
GF_LAYOUT_DRY_RUN=1 GPUS=0,1,2,3 NWALKERS=4 mpiexec --oversubscribe -n 5 python $R/scripts/run_global.py --stock all_sources 2>&1 | grep -v '^\['
echo "--- new here: the long page for a fit without binaries; another number of walkers; fit.sample() with two processes"
python -m lisatools.globalfit.monitor my_run; echo "exit $?"
FILE_STORE_DIR=my_run NWALKERS=8 python my_fit.py 2>&1 | tail -1; echo "exit ${PIPESTATUS[0]}"
sed 's/^fit.run()/for _ in fit.sample(): pass/' my_fit.py > my_sample.py
FILE_STORE_DIR=never_made mpiexec --oversubscribe -n 2 python my_sample.py 2>&1 | grep RuntimeError; ls never_made
tail -25 my_run/*_artifacts/run_settings.log

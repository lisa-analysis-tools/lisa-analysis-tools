"""TRIAL: all_sources_lite as it comes moves its verification binaries; then its monitor page."""
import subprocess, sys, time
import numpy as np
from lisatools.globalfit.stock import erebor

fit = erebor.get_stock("all_sources_lite", data_mode="synthetic", nwalkers=2, num_iterations=3,
                       file_store_dir="as_it_is", make_diagnostic_plots=False)
for name in ("emri", "mbh", "sobbh"):
    fit.remove_branch(name)
print(fit.list_moves(), flush=True)
t, chain = time.time(), []
for model, state in fit.sample():
    chain.append(state.branches["vgb"].coords[0].copy())
    print(f"{time.time() - t:.0f} s", flush=True)
chain = np.array(chain)
changed = int((np.diff(chain, axis=0) != 0).sum())
print("vgb coordinates that changed between iterations:", changed, "of", chain[1:].size, flush=True)
page = subprocess.run([sys.executable, "-m", "lisatools.globalfit.monitor", "as_it_is"])
print("monitor page, exit code", page.returncode, flush=True)
sys.exit(0 if changed else 1)

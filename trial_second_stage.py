import time, numpy as np
from lisatools.globalfit.stock import erebor

def moved(change):
    fit = erebor.get_stock("all_sources_lite", data_mode="synthetic", nwalkers=2, num_iterations=3,
                           file_store_dir=f"second_{change}", make_diagnostic_plots=False)
    for name in ("emri", "mbh", "sobbh"):
        fit.remove_branch(name)
    if change:
        fit.recipe.pop_stage("vgb_pe")
        fit.add_move("vgb_pe", branch="vgb", stage="full_pe")
    print(fit.list_moves(), flush=True)
    t, chain = time.time(), []
    for model, state in fit.sample():
        chain.append(state.branches["vgb"].coords[0].copy())
        print(f"{time.time() - t:.0f} s", flush=True)
    chain = np.array(chain)
    print("CHANGE" if change else "AS IT IS", "vgb coordinates that changed between iterations:",
          int((np.diff(chain, axis=0) != 0).sum()), "of", chain[1:].size, flush=True)

moved(False)
moved(True)

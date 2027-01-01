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

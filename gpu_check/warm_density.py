"""The density of births from the warm start (#134), on the CPU and, if there is one, on the GPU.

    python warm_density.py

Run it in the folder of lisatools. A birth or death is accepted with the density itself, so it has to
be normalised. For draws x from q and any normalised density h that is narrower than q, the mean of
h(x)/q(x) is 1. Before the repair it was 1/1000. No data and no run are needed.
"""
import sys
import tempfile

import numpy as np

sys.path.insert(0, ".")
from tests.test_warmstart_observable_proposal import _flagship_component

try:
    import cupy
    cupy.zeros(1)
except Exception as e:
    cupy = None
    print("== warm start density: no GPU here, CPU only:", repr(e)[:120])

good = True
with tempfile.TemporaryDirectory() as tmp:
    c, *_ = _flagship_component(tmp)
    x = np.asarray(c.rvs(40000))
    scale = x.std(axis=0)
    d = (x - x.mean(axis=0)) / scale
    cov = 0.6 * np.cov(d.T)
    log_h = (-0.5 * np.einsum("ni,ij,nj->n", d, np.linalg.inv(cov), d)
             - 0.5 * np.linalg.slogdet(2 * np.pi * cov)[1] - np.log(scale).sum())
    out = {}
    for name, xp in (("CPU", np), ("GPU", cupy)):
        if xp is None:
            continue
        lp = c.logpdf(xp.asarray(x))
        out[name] = lp.get() if hasattr(lp, "get") else np.asarray(lp)
        w = np.exp(log_h - out[name])
        mean, err = w.mean(), w.std() / np.sqrt(len(w))
        ok = abs(mean - 1) < max(5 * err, 0.03)
        good &= ok
        print(f"== warm start density on the {name}: {'ok' if ok else 'NOT OK'}, "
              f"mean of h/q {mean:.4f} +- {err:.4f} (1 is right, 0.001 is the old fault)")
    if len(out) == 2:
        apart = np.abs(out["CPU"] - out["GPU"]).max()
        ok = apart < 1e-6
        good &= ok
        print(f"== warm start density, CPU against GPU: {'ok' if ok else 'NOT OK'}, "
              f"largest difference of the logarithm {apart:.1e}")
sys.exit(not good)

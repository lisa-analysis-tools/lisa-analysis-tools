"""The MBH generator with ``fft_batch_size`` 8 (the run's) and 12, one cached cuFFT plan as in the run.

36 templates per card are transformed as 4 x 8 + 4 (two shapes: the single cached plan is replaced twice per
call) or as 3 x 12 (one shape). Compares the outputs bit for bit and when the call returns.

    PYTHONPATH=gf_dev/card_workers/wt_site python gf_dev/card_workers/mbh_fft_batch.py
"""

import hashlib
import os
import sys
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "7")  # before cupy / JAX: nothing here may touch another card

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cupy as cp

import mbh_common as mc
from lisatools.utils.cardworkers import as_recipe, build_from_recipe
from lisatools.utils.device import limit_fft_plan_cache

limit_fft_plan_cache(cp, [0])  # one plan, as every transforming thread of a run
rows = np.asfortranarray(mc.load_rows(36))
base = mc.make_generator()
sync = lambda: cp.cuda.Device().synchronize()


def digest(out):
    h = hashlib.sha256()
    for o in out:
        a = cp.asnumpy(o)
        h.update(str(a.shape).encode()); h.update(str(a.dtype).encode()); h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()[:16]


def call(gen):
    args = tuple(cp.array(rows[:, i]) for i in range(rows.shape[1]))
    return gen(*args, **mc.LIKE_KWARGS)


gens = {}
for size in (8, 12):
    kwargs = dict(base.kwargs)
    kwargs["fft_batch_size"] = size
    gens[size] = build_from_recipe(type(base), as_recipe(kwargs))
    out = call(gens[size]); sync()
    print(f"fft_batch_size {size:2d}: output hash {digest(out)}, shapes {[tuple(o.shape) for o in out]}", flush=True)
    del out
for rnd in range(2):
    for size in (8, 12):
        wall, ret = [], []
        for _ in range(3):
            o = call(gens[size]); sync(); del o
        for _ in range(8):
            sync(); t0 = time.perf_counter(); o = call(gens[size]); t1 = time.perf_counter(); sync(); t2 = time.perf_counter()
            wall.append(t2 - t0); ret.append(t1 - t0); del o
        print(f"fft_batch_size {size:2d}, one cached plan: {np.median(wall):.3f} s per call (min {min(wall):.3f}), "
              f"call returns after {np.median(ret):.3f} s", flush=True)

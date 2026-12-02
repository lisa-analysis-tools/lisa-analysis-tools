"""Cost of the cuFFT plan cache size for the MBH generator: one 36- or 32-template batch per call.

The run caps every transforming thread's plan cache at one plan (``limit_fft_plan_cache``). A batch that is
not a multiple of ``fft_batch_size`` (36 = 4 x 8 + 4) transforms with two shapes, so with one cached plan
every call has to make plans again. Times per call, how long the call itself takes to return, and CPU time.

    PYTHONPATH=gf_dev/card_workers/wt_site CUDA_VISIBLE_DEVICES=7 python gf_dev/card_workers/mbh_plan_cache.py
"""

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "7")  # before cupy / JAX: nothing here may touch another card
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cupy as cp

import mbh_common as mc

gen = mc.make_generator()
rows = np.asfortranarray(mc.load_rows(40))
cache = cp.fft.config.get_plan_cache()
sync = lambda: cp.cuda.Device().synchronize()


def call(batch):
    args = tuple(cp.array(rows[:batch, i]) for i in range(rows.shape[1]))
    return gen(*args, **mc.LIKE_KWARGS)


def measure(label, batch, size, n=8):
    cache.set_size(size)
    cache.clear()
    for _ in range(3):
        out = call(batch); sync(); del out
    wall, ret, cpu = [], [], []
    for _ in range(n):
        sync(); c0 = time.process_time(); t0 = time.perf_counter()
        out = call(batch); t1 = time.perf_counter(); sync(); t2 = time.perf_counter()
        wall.append(t2 - t0); ret.append(t1 - t0); cpu.append(time.process_time() - c0); del out
    print(f"{label:34s} batch {batch:2d}, plans kept {size:2d}: {np.median(wall):.3f} s per call (min {min(wall):.3f}), "
          f"call returns after {np.median(ret):.3f} s, CPU {np.median(cpu):.3f} s; plans in cache {len(str(cache).split('batch')) - 1 if False else ''}",
          flush=True)


for _ in range(2):  # compile both batch shapes first
    for b in (36, 32):
        out = call(b); sync(); del out
for rep in range(2):
    measure("default cache", 36, 16)
    measure("one plan (the run's setting)", 36, 1)
    measure("two plans", 36, 2)
    measure("one plan, batch a multiple of 8", 32, 1)
    measure("default cache, batch 32", 32, 16)
cache.set_size(16); cache.clear()
out = call(36); sync(); del out
print("plan cache after one batch of 36 with the default size:")
cache.show_info()

"""Does the MBH generator call hold Python's lock while it waits for the card, depending on the plan cache?

A second thread sleeps 1 ms at a time; when it wakes late, another thread held the interpreter lock for that
long without a break (a wait inside a native call that does not release it). One 36-template batch per call
(36 = 4 x 8 + 4, two transform shapes), with one, two and the default number of cached cuFFT plans.

    PYTHONPATH=gf_dev/card_workers/wt_site CUDA_VISIBLE_DEVICES=7 python gf_dev/card_workers/mbh_plan_cache_lock.py
"""

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "7")  # before cupy / JAX: nothing here may touch another card
import threading
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cupy as cp

import mbh_common as mc

gen = mc.make_generator()
rows = np.asfortranarray(mc.load_rows(40))
cache = cp.fft.config.get_plan_cache()
sync = lambda: cp.cuda.Device().synchronize()


class Beat:
    def __enter__(self):
        self.stop, self.gaps = False, []

        def run():
            last = time.perf_counter()
            while not self.stop:
                time.sleep(0.001)
                now = time.perf_counter()
                if now - last > 0.02:
                    self.gaps.append(now - last)
                last = now

        self.t = threading.Thread(target=run, daemon=True)
        self.t.start()
        return self

    def __exit__(self, *a):
        self.stop = True
        self.t.join()


def call(batch):
    args = tuple(cp.array(rows[:batch, i]) for i in range(rows.shape[1]))
    return gen(*args, **mc.LIKE_KWARGS)


def measure(label, batch, size, n=10):
    cache.set_size(size)
    cache.clear()
    for _ in range(3):
        out = call(batch); sync(); del out
    wall, ret = [], []
    with Beat() as beat:
        for _ in range(n):
            sync(); t0 = time.perf_counter()
            out = call(batch); t1 = time.perf_counter(); sync(); t2 = time.perf_counter()
            wall.append(t2 - t0); ret.append(t1 - t0); del out
    gaps = np.array(beat.gaps) if beat.gaps else np.zeros(1)
    print(f"{label:30s} batch {batch}, plans kept {size:2d}: {np.median(wall):.2f} s per call, returns after "
          f"{np.median(ret):.2f} s; lock held without a break: {len(beat.gaps) / n:.1f} times per call, "
          f"{gaps.sum() / n * 1e3:5.0f} ms per call in total, longest {gaps.max() * 1e3:4.0f} ms", flush=True)


for b in (36, 32):
    for _ in range(2):
        out = call(b); sync(); del out
for rep in range(2):
    measure("default cache", 36, 16)
    measure("one plan (the run's setting)", 36, 1)
    measure("two plans", 36, 2)
    measure("one plan, batch 32", 32, 1)

"""What a cuFFT plan costs to make and to drop, with cupy alone, for the two transform shapes of an MBH batch.

A batch of 36 templates is transformed as four batches of 8 and one of 4: real-to-complex transforms of
length 17280 with 1488 and 744 rows (8 or 4 templates x 3 channels x 62 segments). With one cached plan the
two shapes evict each other.

    CUDA_VISIBLE_DEVICES=7 python gf_dev/card_workers/cufft_plan_cost.py
"""

import os
import threading
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "7")  # before cupy / JAX: nothing here may touch another card

import cupy as cp
import numpy as np
from cupy.cuda import cufft

N, ROWS8, ROWS4 = 17280, 1488, 744
sync = lambda: cp.cuda.Device().synchronize()
x8 = cp.random.standard_normal((ROWS8, N))
x4 = x8[:ROWS4].copy()
cache = cp.fft.config.get_plan_cache()


class Beat:
    def __enter__(self):
        self.stop, self.gaps = False, []

        def run():
            last = time.perf_counter()
            while not self.stop:
                time.sleep(0.001)
                now = time.perf_counter()
                if now - last > 0.01:
                    self.gaps.append(now - last)
                last = now

        self.t = threading.Thread(target=run, daemon=True)
        self.t.start()
        return self

    def __exit__(self, *a):
        self.stop = True
        self.t.join()

    @property
    def held(self):
        return sum(self.gaps) * 1e3, (max(self.gaps) * 1e3 if self.gaps else 0.0)


def med(f, n=7):
    out = []
    for _ in range(n):
        sync(); t0 = time.perf_counter(); f(); out.append(time.perf_counter() - t0)
    return np.median(out) * 1e3


# 1. making and dropping a plan with nothing in flight
plans = []
with Beat() as b:
    make8 = med(lambda: plans.append(cufft.Plan1d(N, cufft.CUFFT_D2Z, ROWS8)))
    make4 = med(lambda: plans.append(cufft.Plan1d(N, cufft.CUFFT_D2Z, ROWS4)))
    drop = med(lambda: plans.pop())
print(f"idle card: make a plan for 1488 rows {make8:.1f} ms, for 744 rows {make4:.1f} ms; drop one {drop:.1f} ms; "
      f"lock held without a break {b.held[0]:.0f} ms in total (longest {b.held[1]:.0f} ms)", flush=True)
plans.clear()

# 2. one chunk as the generator transforms it: 4 x (8 templates) then 1 x (4 templates), launched without waiting
def chunk():
    outs = [cp.fft.rfft(x8, axis=-1) for _ in range(4)]
    outs.append(cp.fft.rfft(x4, axis=-1))
    return outs


for size in (16, 1, 2, 1, 16):
    cache.set_size(size); cache.clear()
    for _ in range(2):
        o = chunk(); sync(); del o
    ret, wall = [], []
    with Beat() as b:
        for _ in range(8):
            sync(); t0 = time.perf_counter(); o = chunk(); t1 = time.perf_counter(); sync(); t2 = time.perf_counter()
            ret.append(t1 - t0); wall.append(t2 - t0); del o
    print(f"plans kept {size:2d}: chunk launched in {np.median(ret) * 1e3:6.1f} ms, card done at {np.median(wall) * 1e3:6.1f} ms; "
          f"lock held without a break {b.held[0] / 8:.0f} ms per chunk (longest {b.held[1]:.0f} ms)", flush=True)

# 3. where the wait is: drop a plan while its transforms are still running
cache.set_size(0); cache.clear()  # no cache here: the plan is ours alone, so dropping it destroys it
for label, in_flight in (("idle", False), ("transforms in flight", True)):
    t_drop, t_make = [], []
    with Beat() as b:
        for _ in range(6):
            plan = cufft.Plan1d(N, cufft.CUFFT_D2Z, ROWS8); sync()
            if in_flight:
                with plan:  # cupy's transforms pick up the plan of the enclosing context
                    outs = [cp.fft.rfft(x8, axis=-1) for _ in range(4)]
            t0 = time.perf_counter(); del plan
            t1 = time.perf_counter(); other = cufft.Plan1d(N, cufft.CUFFT_D2Z, ROWS4); t2 = time.perf_counter()
            sync(); t_drop.append(t1 - t0); t_make.append(t2 - t1)
            outs = None; del other
    print(f"{label:22s}: dropping the last reference to the plan takes {np.median(t_drop) * 1e3:6.1f} ms, making the next plan "
          f"{np.median(t_make) * 1e3:6.1f} ms; lock held without a break {b.held[0] / 6:.0f} ms per round", flush=True)

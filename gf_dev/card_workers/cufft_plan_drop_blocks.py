"""While one thread waits in a cuFFT plan drop for its transforms, are another thread's driver calls held up?

One card cannot show whether the wait blocks threads that work on *other* cards (the question for the
threaded MBH run), but it can refute it: if even on the same card another thread's memory allocations go
through unhindered during the wait, the wait holds no lock that allocations need.

Thread A launches a few tens of milliseconds of transforms with its own plan, then drops the plan (which waits for
them). Thread B meanwhile allocates and frees 1 MiB straight from the driver, in a loop, and times each call.

    python gf_dev/card_workers/cufft_plan_drop_blocks.py [physical card, default 7]
"""

import os
import sys
import threading
import time

os.environ["CUDA_VISIBLE_DEVICES"] = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("CUDA_VISIBLE_DEVICES", "7")

import cupy as cp
import numpy as np
from cupy.cuda import cufft

N, ROWS, LAUNCHES = 17280, 1488, 24  # each result is 0.2 GiB and all are kept until the drop: 5 GiB
cp.fft.config.get_plan_cache().set_size(0)  # the plan below is ours alone: dropping it destroys it
x = cp.random.standard_normal((ROWS, N))
sync = lambda: cp.cuda.Device().synchronize()


def allocate_loop(stop, out):
    with cp.cuda.Device(0):
        while not stop.is_set():
            t0 = time.perf_counter()
            block = cp.cuda.memory.Memory(1 << 20)  # cudaMalloc, not the pool
            del block  # cudaFree
            out.append((t0, time.perf_counter() - t0))


for attempt in range(3):
    plan = cufft.Plan1d(N, cufft.CUFFT_D2Z, ROWS)
    sync()
    stop, calls = threading.Event(), []
    other = threading.Thread(target=allocate_loop, args=(stop, calls), daemon=True)
    other.start()
    try:
        time.sleep(0.3)  # the allocation loop alone: its normal call time
        t_launch = time.perf_counter()
        with plan:
            # The results are kept until the plan is dropped, so that the launches do not wait for one
            # another: LAUNCHES x 0.2 GiB of the card, which is why LAUNCHES is small.
            outs = [cp.fft.rfft(x, axis=-1) for _ in range(LAUNCHES)]
        t_drop = time.perf_counter()
        del plan  # waits for the transforms still in flight
        t_done = time.perf_counter()
        sync()
        t_idle = time.perf_counter()
        outs = None
        time.sleep(0.3)
    finally:
        stop.set()
        other.join(5.0)
    calls = np.array(calls)
    quiet = calls[calls[:, 0] < t_launch, 1]
    during = calls[(calls[:, 0] >= t_drop) & (calls[:, 0] < t_done), 1]
    held = cp.get_default_memory_pool().total_bytes() / 2**30
    print(f"attempt {attempt}: launching took {(t_drop - t_launch) * 1e3:.0f} ms, the plan drop waited "
          f"{(t_done - t_drop) * 1e3:.0f} ms (card idle {1e3 * (t_idle - t_done):.0f} ms later); other thread's "
          f"allocate+free: {np.median(quiet) * 1e6:.0f} microseconds each before ({len(quiet)} calls), "
          f"{len(during)} calls completed during the wait, median {np.median(during) * 1e6 if len(during) else float('nan'):.0f}, "
          f"longest {during.max() * 1e3 if len(during) else float('nan'):.1f} ms; pool held {held:.2f} GiB", flush=True)

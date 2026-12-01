"""Step 0 spike: likelihoods from a worker process (own generator, snapshot of residual and noise) against
the main process, on one card. Run: CUDA_VISIBLE_DEVICES=7 python spike_step0.py"""
import os
import sys
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "7")
import multiprocessing as mp
from multiprocessing import shared_memory

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import spike_common as sc

NUM = 6  # walkers on one card


def worker(conn):
    import cupy as cp

    from lisatools.utils.device import limit_fft_plan_cache

    limit_fft_plan_cache(cp, [0])  # as the run does in every thread that transforms
    gen, group = sc.make_generator(), None
    conn.send(("ready", cp.get_default_memory_pool().used_bytes()))
    while True:
        msg = conn.recv()
        if msg[0] == "load":
            _, specs, d_d = msg
            t0 = time.perf_counter(); arrays = []
            for name, shape, dtype in specs:
                shm = shared_memory.SharedMemory(name=name)
                arrays.append(cp.asarray(np.ndarray(shape, dtype=dtype, buffer=shm.buf)))
                shm.close()
            cp.cuda.Device().synchronize(); t1 = time.perf_counter()
            group = sc.make_group(arrays[0], arrays[1], d_d); del arrays
            conn.send(("loaded", t1 - t0, time.perf_counter() - t1))
        elif msg[0] == "like":
            t0 = time.perf_counter()
            ll = sc.likelihoods(gen, group, msg[1], msg[2])
            conn.send((ll, time.perf_counter() - t0))
        elif msg[0] == "release":
            import gc

            group = None
            pool = cp.get_default_memory_pool(); before = pool.total_bytes()
            sc.drop_few_last_error(); gc.collect()
            pool.free_all_blocks()
            conn.send((before, pool.total_bytes(), pool.used_bytes()))
        elif msg[0] == "stop":
            return


def main():
    import cupy as cp

    rows = sc.load_rows()[:NUM]
    data_index = np.arange(NUM, dtype=np.int32)
    rng = cp.random.default_rng(3)
    shape = (NUM, sc.NCH, sc.NT, sc.NF_ACTIVE)
    data = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) * 1e-20
    invC = cp.zeros((NUM, sc.NCH, sc.NCH, sc.NT, sc.NF_ACTIVE), dtype=cp.complex128)
    for i in range(sc.NCH):
        invC[:, i, i] = 1e40 * (1.0 + rng.random((NUM, sc.NT, sc.NF_ACTIVE)))
    invC[:, 0, 1] = 1e39 * (0.3 + 0.1j); invC[:, 1, 0] = 1e39 * (0.3 - 0.1j)
    d_d = np.linspace(1.0, 2.0, NUM) * 1e3
    print(f"snapshot: residual {data.nbytes / 2**30:.2f} GiB + noise {invC.nbytes / 2**30:.2f} GiB for {NUM} walkers", flush=True)

    gen = sc.make_generator()
    group = sc.make_group(data, invC, d_d)
    ll_main = sc.likelihoods(gen, group, rows, data_index)
    t0 = time.perf_counter(); ll_main = sc.likelihoods(gen, group, rows, data_index); t_main = time.perf_counter() - t0

    ctx = mp.get_context("spawn")
    parent, child = ctx.Pipe()
    t0 = time.perf_counter(); proc = ctx.Process(target=worker, args=(child,), daemon=True); proc.start()
    _, base = parent.recv(); print(f"worker start-up (imports + generator): {time.perf_counter() - t0:.1f} s; generator holds {base / 2**30:.2f} GiB", flush=True)

    # the shared-memory segments are made once and reused, as a pool would between leaves
    shms = [shared_memory.SharedMemory(create=True, size=arr.nbytes) for arr in (data, invC)]
    views = [np.ndarray(arr.shape, dtype=arr.dtype, buffer=shm.buf) for arr, shm in zip((data, invC), shms)]
    specs = [(shm.name, arr.shape, arr.dtype.str) for arr, shm in zip((data, invC), shms)]
    for attempt in range(3):  # the first pass also pays for touching the pages
        t0 = time.perf_counter(); data.get(out=views[0]); t_res = time.perf_counter() - t0
        t0 = time.perf_counter(); invC.get(out=views[1]); t_noise = time.perf_counter() - t0
        parent.send(("load", specs, d_d)); _, t_in, t_build = parent.recv()
        print(f"transfer {attempt}: card -> host residual {t_res:.2f} s, noise {t_noise:.2f} s; host -> card in worker {t_in:.2f} s", flush=True)
        if attempt < 2:
            parent.send(("release",)); parent.recv()
    del views
    for shm in shms:
        shm.close(); shm.unlink()

    parent.send(("like", rows, data_index)); parent.recv()
    parent.send(("like", rows, data_index)); ll_worker, t_worker = parent.recv()
    diff = np.abs(ll_worker - ll_main)
    print("main  :", ll_main); print("worker:", ll_worker)
    print(f"identical: {np.array_equal(ll_worker, ll_main)}; max abs diff {diff.max():.3e}, max rel {np.max(diff / np.abs(ll_main)):.3e}")
    print(f"{NUM} templates + likelihood: main {t_main:.2f} s, worker {t_worker:.2f} s")
    parent.send(("release",)); before, after, used = parent.recv()
    print(f"worker cupy pool held: {before / 2**30:.2f} GiB before release, {after / 2**30:.2f} GiB after ({used / 2**30:.2f} GiB still in use)")
    parent.send(("stop",)); proc.join(10)


if __name__ == "__main__":
    main()

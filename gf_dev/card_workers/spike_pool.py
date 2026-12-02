"""The step 0 comparison again, through ``CardWorkerPool``: EMRI likelihoods from a pool worker on one card
against the main process. Run with the worktree redirect:

    PYTHONPATH=gf_dev/card_workers/wt_site python gf_dev/card_workers/spike_pool.py [physical card, default 7]
"""
import os
import sys

# Only the card under test is visible to this process and its workers, and it is device 0 here. Set before
# cupy or JAX are imported: JAX initialises every visible card, and cupy returns to device 0 when a device
# context ends, so passing a device id alone would still touch other cards.
os.environ["CUDA_VISIBLE_DEVICES"] = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("CUDA_VISIBLE_DEVICES", "7")
import time
from multiprocessing import shared_memory

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import spike_common as sc
from lisatools.utils.cardworkers import CardWorkerPool

NUM = 6


def op_load(ctx, specs, d_d):
    import cupy as cp

    arrays = []
    for name, shape, dtype in specs:
        shm = shared_memory.SharedMemory(name=name)
        arrays.append(cp.asarray(np.ndarray(shape, dtype=dtype, buffer=shm.buf)))
        shm.close()
    ctx.objects["workspace"] = sc.make_group(arrays[0], arrays[1], d_d)


def op_like(ctx, rows, data_index):
    out = sc.likelihoods(ctx.objects["generator"], ctx.objects["workspace"], rows, data_index)
    sc.drop_few_last_error()
    return out


def op_release(ctx):
    import gc

    import cupy as cp

    ctx.objects.pop("workspace", None)
    gc.collect()
    pool = cp.get_default_memory_pool()
    pool.free_all_blocks()
    return pool.total_bytes()


def main():
    import cupy as cp

    gpu = 0  # the one visible card (see the top of the file)
    with cp.cuda.Device(gpu):
        rows, data_index = sc.load_rows()[:NUM], np.arange(NUM, dtype=np.int32)
        rng = cp.random.default_rng(3)
        shape = (NUM, sc.NCH, sc.NT, sc.NF_ACTIVE)
        data = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) * 1e-20
        invC = cp.zeros((NUM, sc.NCH, sc.NCH, sc.NT, sc.NF_ACTIVE), dtype=cp.complex128)
        for i in range(sc.NCH):
            invC[:, i, i] = 1e40 * (1.0 + rng.random((NUM, sc.NT, sc.NF_ACTIVE)))
        d_d = np.linspace(1.0, 2.0, NUM) * 1e3
        ll_main = sc.likelihoods(sc.make_generator(), sc.make_group(data, invC, d_d, device=gpu), rows, data_index)

        t0 = time.perf_counter(); pool = CardWorkerPool(gpus=[gpu]); t1 = time.perf_counter()
        pool.build("generator", sc.make_generator); t2 = time.perf_counter()
        print(f"pool start {t1 - t0:.1f} s, generator build {t2 - t1:.1f} s; worker info {pool.worker_info}", flush=True)
        shms = [shared_memory.SharedMemory(create=True, size=a.nbytes) for a in (data, invC)]
        try:
            specs = []
            for a, shm in zip((data, invC), shms):
                a.get(out=np.ndarray(a.shape, dtype=a.dtype, buffer=shm.buf)); specs.append((shm.name, a.shape, a.dtype.str))
            pool.run(op_load, [(specs, d_d)])
            (ll_worker,) = pool.run(op_like, [(rows, data_index)])
            print("identical to the main process:", np.array_equal(ll_worker, ll_main), ll_worker, flush=True)
            print(f"worker pool held after release: {pool.run(op_release)[0] / 2**30:.2f} GiB")
        finally:
            for shm in shms:
                shm.close(); shm.unlink()
            pool.close()


if __name__ == "__main__":
    main()

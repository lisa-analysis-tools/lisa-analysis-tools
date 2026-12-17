"""Step 2 on a card: ``CardSnapshot`` with a run-sized residual and noise, EMRI likelihoods from the worker
against the main process, load times, and what the worker's pool holds while loaded and after release.

    PYTHONPATH=gf_dev/card_workers/wt_site python gf_dev/card_workers/snapshot_gpu_check.py [physical card, default 7]
"""
import logging
import os
import sys

# Only the card under test is visible to this process and its workers, and it is device 0 here. Set before
# cupy or JAX are imported: JAX initialises every visible card, and cupy returns to device 0 when a device
# context ends, so passing a device id alone would still touch other cards.
os.environ["CUDA_VISIBLE_DEVICES"] = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("CUDA_VISIBLE_DEVICES", "7")
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import emri_common as sc
from lisatools.utils.cardsnapshot import CardSnapshot
from lisatools.utils.cardworkers import CardWorkerPool

NUM = 6


def op_pool_bytes(ctx):
    import cupy

    return int(cupy.get_default_memory_pool().total_bytes())


def op_like(ctx, rows, data_index):
    out = sc.likelihoods(ctx.objects["generator"], ctx.objects["likelihood"].group, rows, data_index)
    sc.drop_few_last_error()
    return out


def main():
    import cupy as cp

    logging.basicConfig(level=logging.WARNING, format="%(name)s: %(message)s")
    logging.getLogger("lisatools.utils.cardsnapshot").setLevel(logging.DEBUG)
    gpu = 0  # the one visible card (see the top of the file)
    with cp.cuda.Device(gpu):
        rows, data_index = sc.load_rows()[:NUM], np.arange(NUM, dtype=np.int32)
        rng = cp.random.default_rng(3)
        shape = (NUM, sc.NCH, sc.NT, sc.NF_ACTIVE)
        data = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) * 1e-20
        invC = cp.zeros((NUM, sc.NCH, sc.NCH, sc.NT, sc.NF_ACTIVE), dtype=cp.complex128)
        for i in range(sc.NCH):
            invC[:, i, i] = 1e40 * (1.0 + rng.random((NUM, sc.NT, sc.NF_ACTIVE)))
        from lisatools.domaincomputation import STFTComputationGroup

        acs = sc.MainSide(sc.make_settings(), data, invC, NUM, device=gpu)
        acs.group = STFTComputationGroup(acs, split_index=0, tdi_type="XYZ", force_backend="cuda12x")
        acs.group.d_d = cp.asarray(np.linspace(1.0, 2.0, NUM) * 1e3)
        gen = sc.make_generator()

        pool = CardWorkerPool(gpus=[gpu])
        try:
            pool.build("generator", sc.make_generator)
            snapshot = CardSnapshot(pool, acs)
            t0 = time.perf_counter(); snapshot.load_noise(); t_noise = time.perf_counter() - t0
            times = []
            for leaf in range(3):  # between leaves the main process changes its residuals in place
                acs.linear_data_arr[0] *= 1.0 + 0.1 * leaf
                acs.group.d_d = acs.group.d_d * (1.0 + 0.1 * leaf) ** 2
                t0 = time.perf_counter(); snapshot.load_residuals(); times.append(time.perf_counter() - t0)
                ll_main = sc.likelihoods(gen, acs.group, rows, data_index)
                (ll_worker,) = pool.run(op_like, [(rows, data_index)])
                print(f"leaf {leaf}: identical to the main process: {np.array_equal(ll_worker, ll_main)}  {ll_worker[:3]}", flush=True)
            print(f"noise ({invC.nbytes / 2**30:.2f} GiB) loaded in {t_noise:.2f} s; residuals ({data.nbytes / 2**30:.2f} GiB) "
                  f"per leaf in {', '.join(f'{t:.2f}' for t in times)} s")
            (loaded,) = pool.run(op_pool_bytes)
            print(f"worker pool while loaded: {loaded / 2**30:.2f} GiB (the residuals and noise are "
                  f"{(data.nbytes + invC.nbytes) / 2**30:.2f} GiB, read in place on a card)")
            print(f"worker pool held after release: {snapshot.release()[0] / 2**30:.2f} GiB")
        finally:
            pool.close()


if __name__ == "__main__":
    main()

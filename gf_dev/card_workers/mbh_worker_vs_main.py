"""One 36-template MBH batch + likelihood in the main process and in a worker, with one and with 16 cached
cuFFT plans in each, alternated so that the load of other jobs on the card averages out.

    PYTHONPATH=gf_dev/card_workers/wt_site python gf_dev/card_workers/mbh_worker_vs_main.py [device id, default 7]
"""

import os
import sys

# Only the card under test is visible to this process and its workers, and it is device 0 here. Set before
# cupy or JAX are imported: JAX initialises every visible card, and cupy returns to device 0 when a device
# context ends, so passing a device id alone would still touch other cards.
os.environ["CUDA_VISIBLE_DEVICES"] = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("CUDA_VISIBLE_DEVICES", "7")
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mbh_common as mc
import spike_common as sc
from lisatools.globalfit.moves.addremovemove import _worker_likelihood, batched_templates
from lisatools.utils.cardsnapshot import CardSnapshot
from lisatools.utils.cardworkers import CardWorkerPool, as_recipe, build_from_recipe
from snapshot_gpu_check import MainSide

WALKERS = 6


def op_plan_cache(ctx, size):
    import cupy as cp

    cache = cp.fft.config.get_plan_cache()
    cache.set_size(size)
    cache.clear()
    return size


def op_noop(ctx):
    return None


def main():
    import cupy as cp

    from lisatools.domaincomputation import STFTComputationGroup

    gpu = 0  # the one visible card (see the top of the file)
    with cp.cuda.Device(gpu):
        rows = np.asfortranarray(mc.load_rows(36))
        index = (np.arange(len(rows)) % WALKERS).astype(np.int32)
        rng = cp.random.default_rng(3)
        shape = (WALKERS, sc.NCH, sc.NT, sc.NF_ACTIVE)
        data = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) * 1e-20
        invC = cp.zeros((WALKERS, sc.NCH, sc.NCH, sc.NT, sc.NF_ACTIVE), dtype=cp.complex128)
        for i in range(sc.NCH):
            invC[:, i, i] = 1e40 * (1.0 + rng.random((WALKERS, sc.NT, sc.NF_ACTIVE)))
        acs = MainSide(sc.make_settings(), data, invC, WALKERS, device=gpu)
        acs.group = STFTComputationGroup(acs, split_index=0, tdi_type="XYZ", force_backend="cuda12x")
        acs.group.d_d = cp.asarray(np.linspace(1.0, 2.0, WALKERS) * 1e3)
        gen = mc.make_generator()
        cache = cp.fft.config.get_plan_cache()

        def in_main():
            args = batched_templates(gen, "__call__", mc.LIKE_KWARGS, rows)
            out = acs.group.compute_signal_likelihood(cp.asarray(index), cp.asarray(index), *args, run_async=True)
            return cp.asnumpy(out)

        pool = CardWorkerPool(gpus=[gpu])
        try:
            pool.build("mbh/generator", build_from_recipe, [(type(gen), as_recipe(dict(gen.kwargs)))])
            snapshot = CardSnapshot(pool, acs, name="mbh")
            snapshot.load_noise(); snapshot.load_residuals()
            args = [("mbh/generator", "mbh", batched_templates, "__call__", mc.LIKE_KWARGS, rows, index, index, True)]
            in_worker = lambda: pool.run(_worker_likelihood, args)
            in_main(); in_worker()  # compiled on both sides
            t0 = time.perf_counter()
            for _ in range(200):
                pool.run(op_noop)
            print(f"empty round trip to the worker: {(time.perf_counter() - t0) / 200 * 1e6:.0f} microseconds", flush=True)
            times = {("main", 16): [], ("main", 1): [], ("worker", 16): [], ("worker", 1): []}
            for rnd in range(6):
                for size in (16, 1):
                    cache.set_size(size); cache.clear(); pool.run(op_plan_cache, [(size,)])
                    in_main(); in_worker()  # plans made
                    for where, fn in (("main", in_main), ("worker", in_worker), ("main", in_main), ("worker", in_worker)):
                        t0 = time.perf_counter(); fn(); times[(where, size)].append(time.perf_counter() - t0)
            for (where, size), t in times.items():
                print(f"{where:6s} plans kept {size:2d}: median {np.median(t):.3f} s, min {min(t):.3f} s over {len(t)} calls", flush=True)
            snapshot.release()
        finally:
            pool.close()


if __name__ == "__main__":
    main()

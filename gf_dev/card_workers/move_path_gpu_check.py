"""Steps 3-4 on a card with the real EMRI generator: the worker's generator is built from the recipe of the
main process's (``as_recipe(generator.kwargs)``) and scores rows through the move's worker operation.

    PYTHONPATH=gf_dev/card_workers/wt_site python gf_dev/card_workers/move_path_gpu_check.py [device id, default 7]
"""

import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import spike_common as sc
from lisatools.globalfit.moves.emrispecialmove import (
    _stack_single_source_templates,
    _worker_likelihood,
)
from lisatools.utils.cardsnapshot import CardSnapshot
from lisatools.utils.cardworkers import CardWorkerPool, as_recipe, build_from_recipe
from snapshot_gpu_check import MainSide

NUM = 6


def op_resident(ctx):
    from lisatools.utils.cardworkers import _resident_bytes

    return _resident_bytes()


def main():
    import cupy as cp

    from lisatools.domaincomputation import STFTComputationGroup

    gpu = int(sys.argv[1]) if len(sys.argv) > 1 else 7
    with cp.cuda.Device(gpu):
        rows = np.asarray(sc.load_rows()[:NUM], dtype=float)
        index = np.arange(NUM, dtype=np.int32)
        rng = cp.random.default_rng(3)
        shape = (NUM, sc.NCH, sc.NT, sc.NF_ACTIVE)
        data = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) * 1e-20
        invC = cp.zeros((NUM, sc.NCH, sc.NCH, sc.NT, sc.NF_ACTIVE), dtype=cp.complex128)
        for i in range(sc.NCH):
            invC[:, i, i] = 1e40 * (1.0 + rng.random((NUM, sc.NT, sc.NF_ACTIVE)))
        acs = MainSide(sc.make_settings(), data, invC, NUM, device=gpu)
        acs.group = STFTComputationGroup(
            acs, split_index=0, tdi_type="XYZ", force_backend="cuda12x"
        )
        acs.group.d_d = cp.asarray(np.linspace(1.0, 2.0, NUM) * 1e3)
        gen = sc.make_generator()

        def in_main():
            args = _stack_single_source_templates(gen.__call__, gen.xp, rows, sc.RUNTIME)
            out = acs.group.compute_signal_likelihood(
                cp.asarray(index), cp.asarray(index), *args, run_async=True
            )
            return cp.asnumpy(out)

        ll_main = in_main()
        pool = CardWorkerPool(gpus=[gpu])
        try:
            recipe = (type(gen), as_recipe(dict(gen.kwargs)))
            print(
                "recipe keys rebuilt in the worker:",
                [k for k, v in recipe[1].items() if type(v).__name__ == "Rebuild"],
                flush=True,
            )
            t0 = time.perf_counter()
            pool.build("emri/generator", build_from_recipe, [recipe])
            print(f"generator built in the worker in {time.perf_counter() - t0:.0f} s", flush=True)
            snapshot = CardSnapshot(pool, acs, name="emri")
            snapshot.load_noise()
            snapshot.load_residuals()
            args = [("emri/generator", "emri", "__call__", sc.RUNTIME, rows, index, index, True)]
            (ll_worker,) = pool.run(_worker_likelihood, args)
            print(
                "worker identical to the main process:",
                np.array_equal(ll_worker, ll_main),
                ll_worker[:3],
                flush=True,
            )
            tm, tw = [], []
            for _ in range(3):
                t0 = time.perf_counter()
                in_main()
                tm.append(time.perf_counter() - t0)
                t0 = time.perf_counter()
                pool.run(_worker_likelihood, args)
                tw.append(time.perf_counter() - t0)
            print(
                f"{NUM} templates + likelihood: main {min(tm):.2f} s, worker {min(tw):.2f} s (card shared by both)"
            )
            print(f"worker host memory with generator, after likelihood calls: {pool.run(op_resident)[0] / 2**30:.2f} GiB")
            print(f"worker pool held after release: {snapshot.release()[0] / 2**30:.2f} GiB")
        finally:
            pool.close()


if __name__ == "__main__":
    main()

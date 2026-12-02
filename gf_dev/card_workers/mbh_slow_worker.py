"""Why is one MBH batch slower in a worker than in the main process? Three generators, same batch, alternated:

* the main process's own generator,
* a second one built in the main process from the first one's recipe (what a worker builds),
* the worker's (built from the same recipe in its own process).

This process sees one card only (``CUDA_VISIBLE_DEVICES``, default 7), like a worker.

    PYTHONPATH=gf_dev/card_workers/wt_site python gf_dev/card_workers/mbh_slow_worker.py
"""

import os
import sys
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "7")  # before cupy / JAX: nothing here may touch another card

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mbh_common as mc
from lisatools.globalfit.moves.addremovemove import batched_templates
from lisatools.utils.cardworkers import CardWorkerPool, as_recipe, build_from_recipe


def op_templates(ctx, rows, kwargs, repeats):
    """Time the generator call alone in the worker: wall per call, time until the call returns, CPU time."""
    import cupy as cp

    gen = ctx.objects["mbh/generator"]
    out = []
    for _ in range(repeats):
        cp.cuda.Device().synchronize(); c0 = time.process_time(); t0 = time.perf_counter()
        res = batched_templates(gen, "__call__", kwargs, rows); t1 = time.perf_counter()
        cp.cuda.Device().synchronize(); t2 = time.perf_counter()
        out.append((t2 - t0, t1 - t0, time.process_time() - c0)); del res
    return out


def op_info(ctx):
    import os

    import jax

    return {"devices": [str(d) for d in jax.devices()], "cpus": len(os.sched_getaffinity(0)),
            "env": {k: v for k, v in os.environ.items() if k.startswith(("XLA", "JAX", "OMP", "MKL", "OPENBLAS", "CUDA_VIS", "TF_"))}}


def main():
    import cupy as cp
    import jax

    rows = np.asfortranarray(mc.load_rows(36))
    gen = mc.make_generator()
    twin = build_from_recipe(type(gen), as_recipe(dict(gen.kwargs)))
    differing = {k: (v, twin.kwargs[k]) for k, v in gen.kwargs.items()
                 if not hasattr(v, "args") and repr(v) != repr(twin.kwargs.get(k))}
    print("recorded arguments that differ between the generator and its rebuilt twin:", differing or "none", flush=True)
    print("main process:", {"devices": [str(d) for d in jax.devices()], "cpus": len(os.sched_getaffinity(0))}, flush=True)

    def time_here(g, repeats):
        out = []
        for _ in range(repeats):
            cp.cuda.Device().synchronize(); c0 = time.process_time(); t0 = time.perf_counter()
            res = batched_templates(g, "__call__", mc.LIKE_KWARGS, rows); t1 = time.perf_counter()
            cp.cuda.Device().synchronize(); t2 = time.perf_counter()
            out.append((t2 - t0, t1 - t0, time.process_time() - c0)); del res
        return out

    pool = CardWorkerPool(gpus=[0])
    try:
        pool.build("mbh/generator", build_from_recipe, [(type(gen), as_recipe(dict(gen.kwargs)))])
        print("worker:", pool.run(op_info)[0], flush=True)
        time_here(gen, 2); time_here(twin, 2); pool.run(op_templates, [(rows, mc.LIKE_KWARGS, 2)])  # compiled
        results = {"main, own generator": [], "main, rebuilt twin": [], "worker": []}
        for rnd in range(5):
            results["main, own generator"] += time_here(gen, 3)
            results["main, rebuilt twin"] += time_here(twin, 3)
            results["worker"] += pool.run(op_templates, [(rows, mc.LIKE_KWARGS, 3)])[0]
        for label, t in results.items():
            t = np.array(t)
            print(f"{label:20s}: {np.median(t[:, 0]):.3f} s per batch (min {t[:, 0].min():.3f}), call returns after "
                  f"{np.median(t[:, 1]):.3f} s, CPU {np.median(t[:, 2]):.3f} s", flush=True)
    finally:
        pool.close()


if __name__ == "__main__":
    main()

"""Host and card memory of one worker that holds the EMRI and the MBH generator, as it would in a run where
both blocks use ``parallel: workers``. Each generator is built, then used (EMRI: single sources; MBH: a batch
of 36 and a single source), and the worker reports after every step.

    PYTHONPATH=gf_dev/card_workers/wt_site python gf_dev/card_workers/worker_both_generators.py [physical card, default 7]
"""

import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("CUDA_VISIBLE_DEVICES", "7")

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mbh_common as mc
import spike_common as sc
from lisatools.globalfit.moves.addremovemove import batched_templates
from lisatools.globalfit.moves.emrispecialmove import single_source_templates
from lisatools.utils.cardworkers import CardWorkerPool

G = 2**30


def op_memory(ctx):
    import gc
    import sys

    import cupy as cp

    from lisatools.utils.cardworkers import _resident_bytes

    gc.collect()
    pool = cp.get_default_memory_pool()
    out = {"host": _resident_bytes(), "cupy_used": pool.used_bytes(), "cupy_held": pool.total_bytes(), "jax_arena": 0}
    if "jax" in sys.modules:
        import jax

        out["jax_arena"] = (jax.devices("gpu")[0].memory_stats() or {}).get("pool_bytes", 0)
    return out


def op_use(ctx, name, templates, method, kwargs, rows, repeats):
    import cupy as cp

    for _ in range(repeats):
        out = templates(ctx.objects[name], method, kwargs, rows)
        cp.cuda.Device().synchronize()
        del out
    return True


def op_free_pool(ctx):
    import cupy as cp

    cp.get_default_memory_pool().free_all_blocks()
    return True


def main():
    emri_rows = np.asarray(sc.load_rows()[:3], dtype=float)
    mbh_rows = np.asfortranarray(mc.load_rows(36))
    pool = CardWorkerPool(gpus=[0])
    try:
        def report(label):
            m = pool.run(op_memory)[0]
            print(f"{label:46s} host {m['host'] / G:5.2f} GiB; card: cupy {m['cupy_used'] / G:5.2f} in use "
                  f"({m['cupy_held'] / G:5.2f} held), JAX arena {m['jax_arena'] / G:4.2f} GiB", flush=True)

        report("worker started")
        pool.build("emri/generator", sc.make_generator)
        report("EMRI generator built")
        pool.run(op_use, [("emri/generator", single_source_templates, "__call__", sc.RUNTIME, emri_rows, 1)])
        report("after EMRI templates")
        pool.build("mbh/generator", mc.make_generator)
        report("MBH generator built too")
        pool.run(op_use, [("mbh/generator", batched_templates, "__call__", mc.LIKE_KWARGS, mbh_rows, 3)])
        report("after MBH batches of 36")
        pool.run(op_use, [("emri/generator", single_source_templates, "__call__", sc.RUNTIME, emri_rows, 1)])
        report("after EMRI templates again")
        pool.run(op_free_pool)
        report("after emptying the worker's cupy pool")
    finally:
        pool.close()


if __name__ == "__main__":
    main()

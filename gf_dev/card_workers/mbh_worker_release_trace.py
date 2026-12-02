"""In a worker: is the MBH snapshot freed by ``release``, and if not, what still refers to its workspace?

Three sequences on one worker: load + release; load + likelihood + release; load + likelihood +
bookkeeping templates + release. After each, the worker reports its cupy memory and, if the workspace
object is still alive, the chain of objects that refer to it.

    PYTHONPATH=gf_dev/card_workers/wt_site python gf_dev/card_workers/mbh_worker_release_trace.py
"""

import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("CUDA_VISIBLE_DEVICES", "7")
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mbh_common as mc
import spike_common as sc
from lisatools.globalfit.moves.addremovemove import _worker_likelihood, _worker_residual_templates, batched_templates
from lisatools.utils.cardsnapshot import CardSnapshot, templates_segment_name
from lisatools.utils.cardworkers import CardWorkerPool, as_recipe, build_from_recipe
from snapshot_gpu_check import MainSide

WALKERS, G = 6, 2**30


def op_watch(ctx, name):
    import weakref

    ctx.objects["_watch"] = weakref.ref(ctx.objects[name].group)
    return True


def op_report(ctx):
    import gc
    import sys

    import cupy as cp

    gc.collect()
    pool = cp.get_default_memory_pool()
    ref = ctx.objects.get("_watch")
    alive = ref is not None and ref() is not None
    lines = []
    if alive:
        me = sys._getframe()
        seen = {id(me)}

        def walk(obj, depth):
            for r in gc.get_referrers(obj):
                if id(r) in seen or type(r).__name__ == "list_iterator":
                    continue
                seen.add(id(r))
                kind = type(r).__name__
                if kind == "frame":
                    text = f"{r.f_code.co_name} @ {'/'.join(r.f_code.co_filename.split('/')[-3:])}:{r.f_lineno}"
                else:
                    text = str(r)[:150].replace("\n", " ")
                lines.append("  " * depth + f"<- {kind}: {text}")
                if depth < 5 and kind not in ("module", "type") and len(lines) < 40:
                    walk(r, depth + 1)

        walk(ref(), 0)
    return pool.used_bytes(), alive, lines


def main():
    import cupy as cp

    from lisatools.domaincomputation import STFTComputationGroup

    with cp.cuda.Device(0):
        rows = np.asfortranarray(mc.load_rows(36))
        index = (np.arange(len(rows)) % WALKERS).astype(np.int32)
        data = cp.ones((WALKERS, sc.NCH, sc.NT, sc.NF_ACTIVE), dtype=cp.complex128) * 1e-20
        invC = cp.zeros((WALKERS, sc.NCH, sc.NCH, sc.NT, sc.NF_ACTIVE), dtype=cp.complex128)
        for i in range(sc.NCH):
            invC[:, i, i] = 1e40
        acs = MainSide(sc.make_settings(), data, invC, WALKERS, device=0)
        acs.group = STFTComputationGroup(acs, split_index=0, tdi_type="XYZ", force_backend="cuda12x")
        acs.group.d_d = cp.asarray(np.ones(WALKERS))
        gen = mc.make_generator()
        pool = CardWorkerPool(gpus=[0])
        try:
            pool.build("mbh/generator", build_from_recipe, [(type(gen), as_recipe(dict(gen.kwargs)))])
            snapshot = CardSnapshot(pool, acs, name="mbh")
            like = [("mbh/generator", "mbh", batched_templates, "__call__", mc.LIKE_KWARGS, rows, index, index, True)]
            book = [("mbh/generator", templates_segment_name("mbh"), "get_signals_for_residuals", mc.RESIDUAL_KWARGS, rows[:WALKERS])]
            for label, steps in (("load, release", ()), ("load, likelihood, release", ("like",)),
                                 ("load, likelihood, bookkeeping, release", ("like", "book")),
                                 ("load, bookkeeping, release", ("book",))):
                snapshot.load_noise(); snapshot.load_residuals()
                pool.run(op_watch, [("mbh",)])
                for step in steps:
                    pool.run(_worker_likelihood if step == "like" else _worker_residual_templates, like if step == "like" else book)
                before = pool.run(op_report)[0][0]
                snapshot.release()
                used, alive, lines = pool.run(op_report)[0]
                print(f"{label:40s}: in use {before / G:5.2f} GiB with the snapshot, {used / G:5.2f} GiB after release; "
                      f"workspace alive: {alive}", flush=True)
                for line in lines[:24]:
                    print("    " + line, flush=True)
        finally:
            pool.close()


if __name__ == "__main__":
    main()

"""A move's worker path on one card with the real generator, for the EMRI and the MBH move.

The worker builds its generator from the recipe of the main process's (``as_recipe(generator.kwargs)``) and
does what the move asks of it; everything is compared with the same generator in the main process:

* the likelihoods of a batch of rows (``_worker_likelihood`` with the move's templates function),
* the residual-side templates the main process adds to or takes out of its residuals
  (``_worker_residual_templates``), bit for bit,
* timings, the worker's host memory and what it holds after release.

    PYTHONPATH=gf_dev/card_workers/wt_site python gf_dev/card_workers/move_path_gpu_check.py emri|mbh [physical card, default 7]
"""

import os
import sys

# Only the card under test is visible to this process and its workers, and it is device 0 here. Set before
# cupy or JAX are imported: JAX initialises every visible card, and cupy returns to device 0 when a device
# context ends, so passing a device id alone would still touch other cards.
os.environ["CUDA_VISIBLE_DEVICES"] = sys.argv[2] if len(sys.argv) > 2 else os.environ.get("CUDA_VISIBLE_DEVICES", "7")
import time
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import spike_common as sc
from lisatools.globalfit.moves.addremovemove import (
    _worker_likelihood,
    _worker_residual_templates,
    batched_templates,
)
from lisatools.globalfit.moves.emrispecialmove import single_source_templates
from lisatools.utils.cardsnapshot import (
    CardSnapshot,
    attached_segment,
    read_entry,
    templates_segment_name,
)
from lisatools.utils.cardworkers import CardWorkerPool, as_recipe, build_from_recipe
from snapshot_gpu_check import MainSide

WALKERS = 6  # containers on the card


def source_spec(kind: str) -> SimpleNamespace:
    """What differs between the moves: generator, rows, templates function, call arguments."""
    if kind == "emri":
        return SimpleNamespace(
            make_generator=sc.make_generator,
            rows=np.asarray(sc.load_rows()[:WALKERS], dtype=float),
            templates=single_source_templates,
            like_kwargs=sc.RUNTIME,
            residual_kwargs=sc.RUNTIME,
        )
    import mbh_common as mc

    return SimpleNamespace(
        make_generator=mc.make_generator,
        rows=np.asfortranarray(mc.load_rows(36)),  # the production batch per card
        templates=batched_templates,
        like_kwargs=mc.LIKE_KWARGS,
        residual_kwargs=mc.RESIDUAL_KWARGS,
    )


def op_resident(ctx):
    from lisatools.utils.cardworkers import _resident_bytes

    return _resident_bytes()


def op_card_memory(ctx):
    """cupy pool bytes in use / held in the worker and, if JAX is in use there, its arena."""
    import sys

    import cupy as cp

    pool = cp.get_default_memory_pool()
    out = {"cupy_used": pool.used_bytes(), "cupy_held": pool.total_bytes()}
    if "jax" in sys.modules:
        import jax

        stats = jax.devices("gpu")[0].memory_stats() or {}
        out.update(jax_in_use=stats.get("bytes_in_use", 0), jax_peak=stats.get("peak_bytes_in_use", 0),
                   jax_arena=stats.get("pool_bytes", 0))
    return out


def main():
    import cupy as cp

    from lisatools.domaincomputation import STFTComputationGroup

    kind = sys.argv[1] if len(sys.argv) > 1 else "emri"
    gpu = 0  # the one visible card (see the top of the file)
    G = 2**30
    with cp.cuda.Device(gpu):
        spec = source_spec(kind)
        rows = spec.rows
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
        gen = spec.make_generator()

        def in_main():
            args = spec.templates(gen, "__call__", spec.like_kwargs, rows)
            out = acs.group.compute_signal_likelihood(cp.asarray(index), cp.asarray(index), *args, run_async=True)
            return cp.asnumpy(out)

        ll_main = in_main()
        print(f"{kind}: {len(rows)} rows, templates by {spec.templates.__name__}; main likelihoods finite: "
              f"{bool(np.all(np.isfinite(ll_main)))}, spread {np.ptp(ll_main):.3e}", flush=True)
        pool = CardWorkerPool(gpus=[gpu])
        try:
            recipe = (type(gen), as_recipe(dict(gen.kwargs)))
            rebuilt = [k for k, v in recipe[1].items() if type(v).__name__ == "Rebuild"]
            print("recipe keys rebuilt in the worker:", rebuilt, flush=True)
            t0 = time.perf_counter()
            pool.build(f"{kind}/generator", build_from_recipe, [recipe])
            print(f"generator built in the worker in {time.perf_counter() - t0:.0f} s", flush=True)
            snapshot = CardSnapshot(pool, acs, name=kind)
            snapshot.load_noise()
            snapshot.load_residuals()
            args = [(f"{kind}/generator", kind, spec.templates, "__call__", spec.like_kwargs, rows, index, index, True)]
            t0 = time.perf_counter()
            (ll_worker,) = pool.run(_worker_likelihood, args)
            first = time.perf_counter() - t0
            print(f"worker likelihoods identical to the main process: {np.array_equal(ll_worker, ll_main)} "
                  f"(max abs diff {np.abs(ll_worker - ll_main).max():.3e}); first call {first:.1f} s", flush=True)
            print("  first three:", ll_worker[:3], flush=True)
            tm, tw = [], []
            for _ in range(4):
                t0 = time.perf_counter(); in_main(); tm.append(time.perf_counter() - t0)
                t0 = time.perf_counter(); pool.run(_worker_likelihood, args); tw.append(time.perf_counter() - t0)
            print(f"{len(rows)} templates + likelihood: main {min(tm):.3f} s, worker {min(tw):.3f} s "
                  "(both on this card, one after the other)", flush=True)

            # bookkeeping templates: generated in the worker, read back on this card, against the main generator's
            book = rows[:WALKERS]
            t0 = time.perf_counter()
            (reply,) = pool.run(_worker_residual_templates, [(f"{kind}/generator", templates_segment_name(kind),
                                                              "get_signals_for_residuals", spec.residual_kwargs, book)])
            t1 = time.perf_counter()
            name, entries, settings = reply
            same, sizes = [], []
            with attached_segment(name) as buffer:
                for row, entry, (cls, a, k) in zip(book, entries, settings):
                    own = cls(*a, **k)
                    theirs = own.associated_class(read_entry(buffer, entry, cp), own)
                    ours = gen.get_signals_for_residuals(*row, **spec.residual_kwargs)
                    same.append(type(theirs) is type(ours) and theirs.arr.shape == ours.arr.shape
                                and bool(cp.array_equal(theirs.arr, ours.arr))
                                and tuple(own.args) == tuple(ours.settings.args))
                    sizes.append(theirs.arr.nbytes / G)
                    del theirs, ours
            print(f"bookkeeping templates identical to the main generator's: {same}; {type(own).__name__} "
                  f"{tuple(entries[0][1])}, {min(sizes):.3f}-{max(sizes):.3f} GiB each; "
                  f"worker generates + writes {len(book)} in {t1 - t0:.2f} s", flush=True)
            cp.get_default_pinned_memory_pool().free_all_blocks()
            t0 = time.perf_counter()
            with attached_segment(name) as buffer:
                for entry in entries:
                    read_entry(buffer, entry, cp)
            cp.cuda.Device().synchronize()
            print(f"main process reads {len(book)} templates onto the card in {time.perf_counter() - t0:.2f} s", flush=True)
            mem = pool.run(op_card_memory)[0]
            print("worker card memory before release:", {k: round(v / G, 2) for k, v in mem.items()}, "GiB", flush=True)
            print(f"worker host memory: {pool.run(op_resident)[0] / G:.2f} GiB")
            print(f"worker cupy pool held after release: {snapshot.release()[0] / G:.2f} GiB")
            mem = pool.run(op_card_memory)[0]
            print("worker card memory after release:", {k: round(v / G, 2) for k, v in mem.items()}, "GiB", flush=True)
        finally:
            pool.close()


if __name__ == "__main__":
    main()

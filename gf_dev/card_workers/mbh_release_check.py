"""Does the per-card likelihood workspace let go of its residual and noise after an MBH likelihood call?

The EMRI twin is ``release_check.py`` (there few's stored integrator error kept every calling frame alive).
One process, one card, the pieces of ``_worker_likelihood`` by hand so the holder can be traced.

    PYTHONPATH=gf_dev/card_workers/wt_site python gf_dev/card_workers/mbh_release_check.py
"""

import gc
import os
import sys
import weakref

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "7")  # before cupy / JAX: nothing here may touch another card
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cupy as cp

import mbh_common as mc
import spike_common as sc
from lisatools.globalfit.moves.addremovemove import batched_templates
from lisatools.utils.device import limit_fft_plan_cache

limit_fft_plan_cache(cp, [0])
pool, G, NUM = cp.get_default_memory_pool(), 2**30, 6
gen = mc.make_generator()
rows = np.asfortranarray(mc.load_rows(36))
index = (np.arange(len(rows)) % NUM).astype(np.int32)


def snapshot():
    data = cp.ones((NUM, sc.NCH, sc.NT, sc.NF_ACTIVE), dtype=cp.complex128) * 1e-20
    invC = cp.zeros((NUM, sc.NCH, sc.NCH, sc.NT, sc.NF_ACTIVE), dtype=cp.complex128)
    for i in range(sc.NCH):
        invC[:, i, i] = 1e40
    return data, invC


def likelihood(group):
    """The body of ``_worker_likelihood``."""
    args = batched_templates(gen, "__call__", mc.LIKE_KWARGS, rows)
    out = group.compute_signal_likelihood(cp.asarray(index), cp.asarray(index), *args, run_async=True)
    return cp.asnumpy(out)


def describe(frame):
    return f"{frame.f_code.co_name} @ {'/'.join(frame.f_code.co_filename.split('/')[-3:])}:{frame.f_lineno}"


for use_it in (False, True, True):
    base = pool.used_bytes()
    data, invC = snapshot()
    group = sc.make_group(data, invC, np.ones(NUM))
    del data, invC
    if use_it:
        likelihood(group)
        cp.cuda.Device().synchronize()
    ref, held = weakref.ref(group), pool.used_bytes()
    del group
    gc.collect()
    print(f"likelihood called: {use_it}; in use before {base / G:.2f}, with workspace {held / G:.2f}, after dropping it "
          f"{pool.used_bytes() / G:.2f} GiB; workspace object alive: {ref() is not None}", flush=True)
    if ref() is not None:
        me = sys._getframe()
        seen = {id(me)}

        def walk(obj, depth):
            for r in gc.get_referrers(obj):
                if id(r) in seen or type(r).__name__ in ("list_iterator",):
                    continue
                seen.add(id(r))
                kind = type(r).__name__
                text = describe(r) if kind == "frame" else str(r)[:140].replace("\n", " ")
                print("   " + "  " * depth + f"<- {kind}: {text}", flush=True)
                if depth < 5 and kind not in ("module", "type"):
                    walk(r, depth + 1)

        walk(ref(), 0)
        break

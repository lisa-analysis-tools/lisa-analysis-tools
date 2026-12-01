"""Does the per-card workspace let go of its residual and noise after a likelihood call?"""
import os, sys, gc, weakref
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "7")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, cupy as cp
import spike_common as sc
from lisatools.utils.device import limit_fft_plan_cache

limit_fft_plan_cache(cp, [0])
pool = cp.get_default_memory_pool(); G = 2**30; NUM = 6
gen = sc.make_generator(); rows = sc.load_rows()[:NUM]; idx = np.arange(NUM, dtype=np.int32)
def snapshot():
    data = cp.ones((NUM, sc.NCH, sc.NT, sc.NF_ACTIVE), dtype=cp.complex128) * 1e-20
    invC = cp.zeros((NUM, sc.NCH, sc.NCH, sc.NT, sc.NF_ACTIVE), dtype=cp.complex128)
    for i in range(sc.NCH): invC[:, i, i] = 1e40
    return data, invC
for use_it in (False, True, True, True):
    base = pool.used_bytes()
    data, invC = snapshot(); group = sc.make_group(data, invC, np.ones(NUM)); del data, invC
    if use_it:
        sc.likelihoods(gen, group, rows, idx); cp.cuda.Device().synchronize()
    ref = weakref.ref(group); held = pool.used_bytes()
    del group; gc.collect(); kept = pool.used_bytes()
    cleared = sc.drop_few_last_error(); gc.collect()
    print(f"  kept {kept / G:.2f} GiB with FEW's stored error; cleared {cleared} ->", end=" ")
    print(f"likelihood called: {use_it}; before {base / G:.2f}, with workspace {held / G:.2f}, after drop {pool.used_bytes() / G:.2f} GiB; workspace object alive: {ref() is not None}", flush=True)

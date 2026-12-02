"""Card and host memory the MBH generator keeps: after it is built, after batches of 36, after single sources.

    PYTHONPATH=gf_dev/card_workers/wt_site python gf_dev/card_workers/mbh_generator_memory.py
"""

import gc
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "7")  # before cupy / JAX: nothing here may touch another card
# before JAX starts its GPU backend (this script asks it for memory statistics before lisatools is imported,
# which is what normally sets this): otherwise JAX reserves three quarters of the card at once
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cupy as cp
import jax

import mbh_common as mc
from lisatools.utils.device import limit_fft_plan_cache

limit_fft_plan_cache(cp, [0])
pool, G = cp.get_default_memory_pool(), 2**30


def report(label):
    gc.collect()
    stats = jax.devices("gpu")[0].memory_stats() or {}
    with open("/proc/self/statm") as f:
        rss = int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    print(f"{label:44s} cupy {pool.used_bytes() / G:5.2f} GiB in use ({pool.total_bytes() / G:5.2f} held); JAX "
          f"{stats.get('bytes_in_use', 0) / G:4.2f} in use, peak {stats.get('peak_bytes_in_use', 0) / G:4.2f}, arena "
          f"{stats.get('pool_bytes', 0) / G:4.2f}; host {rss / G:4.2f} GiB", flush=True)


report("before the generator")
gen = mc.make_generator()
report("generator built")
rows = np.asfortranarray(mc.load_rows(36))
for k in range(4):
    args = tuple(cp.array(rows[:, i]) for i in range(rows.shape[1]))
    out = gen(*args, **mc.LIKE_KWARGS)
    cp.cuda.Device().synchronize()
    if k == 0:
        report("batch of 36, first call, templates alive")
    del out, args
    report(f"after batch {k}, templates dropped")
for k in range(3):
    sig = gen.get_signals_for_residuals(*rows[k], **mc.RESIDUAL_KWARGS)
    cp.cuda.Device().synchronize()
    del sig
    report(f"after single source {k} (bookkeeping)")
pool.free_all_blocks()
report("after emptying the cupy pool")
big = sorted(((getattr(v, "nbytes", 0), k) for k, v in vars(gen).items() if hasattr(v, "nbytes")), reverse=True)[:4]
print("largest arrays on the generator:", [(k, round(n / G, 2)) for n, k in big if n > 2**20])
resp = getattr(gen, "response", None)
if resp is not None:
    big = sorted(((getattr(v, "nbytes", 0), k) for k, v in vars(resp).items() if hasattr(v, "nbytes")), reverse=True)[:6]
    print("largest arrays on its response:", [(k, round(n / G, 2)) for n, k in big if n > 2**20])

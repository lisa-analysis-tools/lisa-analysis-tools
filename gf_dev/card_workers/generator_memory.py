"""cupy memory the EMRI generator keeps after it is built and after calls (plan cache capped as in the run)."""
import os, sys, gc
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "7")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cupy as cp
import spike_common as sc
from lisatools.utils.device import limit_fft_plan_cache

limit_fft_plan_cache(cp, [0])
pool = cp.get_default_memory_pool(); G = 2**30
gen = sc.make_generator(); rows = sc.load_rows()
print(f"after build: {pool.used_bytes() / G:.2f} GiB in use", flush=True)
for k in range(6):
    out = gen(*[float(x) for x in rows[k]], **sc.RUNTIME); cp.cuda.Device().synchronize()
    with_out = pool.used_bytes(); del out; gc.collect()
    print(f"after call {k}: {with_out / G:.2f} GiB with the template, {pool.used_bytes() / G:.2f} GiB after dropping it", flush=True)
cp.fft.config.get_plan_cache().clear(); gc.collect()
print(f"after clearing the FFT plan cache: {pool.used_bytes() / G:.2f} GiB", flush=True)
big = sorted(((getattr(v, 'nbytes', 0), k) for k, v in vars(gen).items() if hasattr(v, 'nbytes')), reverse=True)[:5]
print("largest arrays on the generator:", [(k, round(n / G, 2)) for n, k in big])

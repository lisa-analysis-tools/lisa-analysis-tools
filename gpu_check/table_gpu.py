"""The lookup tables of the wavelet pixels, built on the GPU, against the same tables built on the CPU (#146).

    python table_gpu.py FOLDER        (a new folder; four files are written there)
"""
import os
import sys
import time

import cupy as cp
import h5py
import numpy as np

from lisatools.wdm_lookup_store import build_lookup_table

ok, folder = True, sys.argv[1]
os.makedirs(folder, exist_ok=True)
for what, Nf, dt in (("the long runs", 1440, 2.5), ("the laptop fit of a year", 16000, 2.5)):
    numbers, seconds = {}, {}
    for where in ("cpu", "gpu"):
        path = os.path.join(folder, f"{where}_{Nf}.h5")
        start = time.perf_counter()
        build_lookup_table(path, Nf=Nf, dt=dt, force_backend=where)
        seconds[where] = time.perf_counter() - start
        with h5py.File(path, "r") as f:
            numbers[where] = f["wdm/table_cx"][:]
    off = np.abs(numbers["gpu"] - numbers["cpu"]).max() / np.abs(numbers["cpu"]).max()
    good = off < 1e-10
    ok &= good
    pool = cp.get_default_memory_pool()
    print(f"== lookup table of {what}: {'ok' if good else 'NOT OK'}: {numbers['cpu'].size} entries, "
          f"GPU against CPU {off:.1e}, {seconds['cpu']:.0f} s on the CPU, {seconds['gpu']:.0f} s on the GPU, "
          f"{pool.total_bytes() / 2**30:.1f} GB of the GPU", flush=True)
    pool.free_all_blocks()
sys.exit(0 if ok else 1)

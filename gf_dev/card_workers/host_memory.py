"""Host (resident) memory of a process that builds the EMRI generator, stage by stage.

PYTHONPATH=gf_dev/card_workers/wt_site CUDA_VISIBLE_DEVICES=7 python gf_dev/card_workers/host_memory.py
"""

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "7")  # before cupy / JAX: nothing here may touch another card

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def report(label):
    fields = {}
    for line in open("/proc/self/status"):
        key, _, value = line.partition(":")
        if key in ("VmRSS", "RssAnon", "RssFile", "RssShmem"):
            fields[key] = int(value.split()[0]) / 2**20
    print(
        f"{label:46s} resident {fields['VmRSS']:6.2f} GiB  (anonymous {fields['RssAnon']:6.2f}, file-backed "
        f"{fields['RssFile']:5.2f}, shared {fields['RssShmem']:5.2f})",
        flush=True,
    )


report("interpreter")
import numpy as np
import lisatools  # noqa: F401

report("lisatools imported")
import cupy as cp

cp.arange(4).sum()
report("cupy + CUDA context")
import few  # noqa: F401

report("few imported")
import spike_common as sc

gen = sc.make_generator()
report("EMRI generator built")
rows = sc.load_rows()
for k in range(3):
    out = gen(*[float(x) for x in rows[k]], **sc.RUNTIME)
    cp.cuda.Device().synchronize()
    del out
report("after three templates")
big = sorted(
    (
        (os.path.getsize(m.__file__), m.__name__)
        for m in list(sys.modules.values())
        if getattr(m, "__file__", None) and os.path.exists(m.__file__)
    ),
    reverse=True,
)[:3]
print("largest loaded module files:", [(n, round(s / 2**20)) for s, n in big], "MiB")
maps = {}
for line in open("/proc/self/smaps"):
    parts = line.split()
    if len(parts) >= 5 and "-" in parts[0] and not line.startswith(("Rss", "Size")):
        name = parts[5] if len(parts) > 5 else "[anonymous]"
    elif line.startswith("Rss:"):
        maps[name] = maps.get(name, 0) + int(parts[1])
top = sorted(maps.items(), key=lambda kv: -kv[1])[:8]
print("largest resident mappings (GiB):")
for name, kb in top:
    print(f"  {kb / 2**20:6.2f}  {name[-90:]}")

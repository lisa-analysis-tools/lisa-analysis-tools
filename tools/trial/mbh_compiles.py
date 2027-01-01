"""How often JAX compiles while the batched black-hole likelihood is called again with other parameters."""
import logging
import time
from types import SimpleNamespace

import jax
import numpy as np

import speed_calls

compiled = []


class Count(logging.Handler):
    def emit(self, record):
        m = record.getMessage()
        if m.startswith("Compiling "):
            compiled.append(m.split(" with ")[0][:90])


jax.config.update("jax_log_compiles", True)
for n in ("jax._src.interpreters.pxla", "jax._src.dispatch", "jax"):
    lg = logging.getLogger(n); lg.addHandler(Count()); lg.propagate = False


class Run(speed_calls.Run):
    def time(self, name, fn, keep=None):
        code = fn.__code__.co_freevars
        cells = dict(zip(code, (c.cell_contents for c in fn.__closure__)))
        move, rows, walker = cells["move"], cells["rows"], cells["walker"]
        rng = np.random.default_rng(0)
        for i in range(8):
            r = rows if i < 4 else rows * (1 + 1e-6 * rng.standard_normal(rows.shape))
            k = len(compiled); t = time.perf_counter()
            move.compute_like(r, walker)
            print(f"call {i} ({'same rows' if i < 4 else 'new rows'}): {time.perf_counter() - t:7.2f} s, {len(compiled) - k} compilations", flush=True)
            for c in sorted(set(compiled[k:]))[:12] if i else []:
                print("     ", c)


r = Run(SimpleNamespace(out="/tmp/o", quick=True, backend="cpu", lisatools=".", variant="now", profile=False))
r.mbh_likelihood()

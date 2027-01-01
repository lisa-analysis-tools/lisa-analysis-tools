"""The calls of speed_calls.py on one core: their times and their results, for one state of the code.

    python compare_calls.py run STATE OUT PARTS
    python compare_calls.py table OUT STATE STATE ...      (the first state is the reference)
"""
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np


def run(state, out, parts):
    import speed_calls

    class Run(speed_calls.Run):
        def __init__(self, a):
            super().__init__(a)
            self.nf, self.nt, self.dt = self.tb.grid_args(90, laptop=False)     # the layers of the fits, 90 days

            class Copies(dict):                 # on the CPU a kept result can be a view of a buffer that is used again
                def __setitem__(self, k, v):
                    super().__setitem__(k, np.array(v))
            self.results = Copies()

        def save(self):
            pass

        def time(self, name, fn, keep=None):
            try:
                fn()
                t = time.perf_counter(); fn(); t = time.perf_counter() - t
                n, blocks = max(1, int(0.25 / t)), []
                for _ in range(7 if t < 0.5 else 3):
                    t = time.perf_counter()
                    for _ in range(n):
                        fn()
                    blocks.append((time.perf_counter() - t) / n)
                self.times[name] = float(np.median(blocks))
                print(f"{state:8s} {name:60s} {1e3 * self.times[name]:10.3f} ms", flush=True)
                if keep is not None:
                    self.results[name] = np.asarray(keep(fn()))
                    if not np.any(self.results[name]):
                        print(f"{state}: the result of '{name}' is zero: Error", flush=True)
            except Exception as e:
                self.failed(name, e)

        def sobbh_closed_form(self):
            import bbhx  # noqa: F401  (registers its backends)
            from lisatools.response.tdionfly import SOBBHTDIonTheFly
            n, N, T0, YEAR = 4, 1024, self.fixed.DATA_T0, 365.25 * 86400.0
            p = np.column_stack([[36.0, 30, 50, 20], [29.0, 25, 40, 18], [.1, 0, .3, -.2], [0, .2, -.1, .1], [4e8, 3e8, 8e8, 2e8],
                                 [0.012, 0.015, 0.010, 0.02], [.3, 1, 2, 3], [.4, 1, 2, 2.5], [.2, .9, 1.5, 2.8], [1., 2, 3, 5], [-.5, 0, .4, 1]])
            from lisatools.detector import EqualArmlengthOrbits
            gen = SOBBHTDIonTheFly(T0 + np.linspace(0, .25 * YEAR, N), YEAR, T0, N / YEAR, n, tdi_config=self.config,
                                   orbits=EqualArmlengthOrbits(force_backend="cpu"), force_backend="cpu")
            a = [np.zeros(3 * N * n, complex), np.zeros(3 * N * n), np.zeros(3 * N * n), np.zeros(N * n), p.ravel().copy(), gen.t_arr.flatten().copy()]
            self.time("stellar-mass binaries, closed form: 4 binaries, 1024 times",
                      lambda: gen.wave_gen.run_wave_tdi_wrap(*a, N, n, 11, 3), lambda _: a[0].reshape(n, 3, N).copy())

        def mbh_warm(self):
            """The batched likelihood as in a fit: what JAX has compiled is kept (--smoke forgets it after each call)."""
            import jax
            import mbh_batched_gpu_benchmark as bench
            from lisatools.response.directresponse import pyResponseTDI
            parse, spent = bench.parse_args, {"get_projections": 0.0, "get_tdi_delays": 0.0}
            bench.parse_args = lambda args: parse(args + ["--no-clear-jax-caches"])
            inner = {k: getattr(pyResponseTDI, k) for k in spent}

            def timed(k):
                def fn(*a, **kw):
                    t = time.perf_counter()
                    try:
                        return inner[k](*a, **kw)
                    finally:
                        spent[k] += time.perf_counter() - t
                return fn
            for k in spent:
                setattr(pyResponseTDI, k, timed(k))
            outer = self.time

            def with_shares(name, fn, keep=None):
                for _ in range(2):
                    fn()
                spent.update(dict.fromkeys(spent, 0.0)); t = time.perf_counter()
                with jax.log_compiles():
                    fn()
                t = time.perf_counter() - t
                print(f"{state:8s} one warm call {1e3 * t:.0f} ms, of this " + ", ".join(f"{k} {1e3 * v:.0f} ms" for k, v in spent.items()), flush=True)
                outer(name, fn, keep)
            self.time = with_shares
            self.mbh_likelihood()

        def emri_many(self):
            """The response of an EMRI with as many harmonics as in a fit, from the public class."""
            from lisatools.response.tdionfly import TDDenseTDIonTheFly
            t_k = np.linspace(0.0, 90 * 86400.0, 60)
            tk, C, mkn, re, im = self.emri_source(t_k, 112)
            S, n = len(mkn), len(mkn) // 2
            t = self.fixed.DATA_T0 + np.linspace(1.0, 89.0, 200) * 86400.0
            kw = dict(amp_factor=0.5, tdi_config=self.config, orbits=self.orbits, force_backend="cpu")
            args = (t[None], np.array([0, S]), mkn, (self.fixed.DATA_T0 + tk)[None], np.array([tk.size]), C[None], re, im)
            partners = (np.r_[np.arange(n, 2 * n), np.full(n, -2)], np.r_[np.full(n, 0.3), np.zeros(n)])
            try:
                dense = TDDenseTDIonTheFly(*args, **kw, partners=partners)
            except TypeError:                       # before the change
                dense = TDDenseTDIonTheFly(*args, **kw)
            par = np.array([[0.3, 1.0, 0.4, 0.2]])
            self.time(f"EMRI, response: {S} harmonics, 200 times", lambda: dense.channels(par), lambda x: x)
            self.time(f"EMRI, response summed: {S} harmonics, 200 times", lambda: dense.channels(par, sum_subs=True), lambda x: x)

    r = Run(SimpleNamespace(out=out, quick=True, backend="cpu", lisatools=str(Path(__file__).resolve().parents[2]),
                            variant="now", profile=False))
    for p in parts.split(","):
        try:
            getattr(r, p)()
        except Exception as e:
            r.failed(p, e)
        r.free()
    Path(out).mkdir(parents=True, exist_ok=True)
    k = len(list(Path(out).glob(f"{state}.*.json")))
    Path(f"{out}/{state}.{k}.json").write_text(json.dumps(r.times))
    for name, x in r.results.items():
        if not np.any(x):
            print(f"{state}: the result of '{name}' is zero: Error", flush=True)
    np.savez(f"{out}/{state}.npz", **r.results)


def table(out, states):
    T = {}
    for s in states:
        runs = [json.loads(p.read_text()) for p in sorted(Path(out).glob(f"{s}.*.json"))]
        T[s] = {k: min(r[k] for r in runs if k in r) for k in set().union(*runs)}
    R = {s: np.load(f"{out}/{s}.npz") for s in states}
    first = states[0]
    print("ms for one call, and how many times faster than " + first)
    print(f"{'':62s}{first:>10s}" + "".join(f"{s:>18s}" for s in states[1:]))
    for k, t in T[first].items():
        print(f"{k:62s}{1e3 * t:10.3f}" + "".join(
            f"{1e3 * T[s][k]:10.3f} {t / T[s][k]:6.2f}x" if k in T[s] else f"{'missing':>18s}" for s in states[1:]))
    print("\nlargest difference to " + first + ", relative to the largest value of each source and channel")
    for k in R[first].files:
        a = R[first][k]
        scale = np.abs(a).max(axis=tuple(range(2, a.ndim)) if a.ndim > 2 else None if a.ndim == 1 else 1, keepdims=True)
        row = f"{k:62s}{'':10s}"
        for s in states[1:]:
            if k not in R[s].files:
                row += f"{'missing':>18s}"
                continue
            b = R[s][k]
            row += f"{'same bits':>18s}" if np.array_equal(a, b) else f"{np.nanmax(np.abs(a - b) / scale):18.1e}"
        print(row)


if sys.argv[1] == "run":
    run(*sys.argv[2:5])
else:
    table(sys.argv[2], sys.argv[3:])

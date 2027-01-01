"""Runs the calls of speed_calls.py for some seconds each, and writes when each one ran, for perf.

    python profile_calls.py PARTS MARKS SECONDS [REGEX]
"""
import json, re, sys, time
from types import SimpleNamespace
import numpy as np
import speed_calls

parts, marks, seconds = sys.argv[1].split(","), sys.argv[2], float(sys.argv[3])
only = re.compile(sys.argv[4]) if len(sys.argv) > 4 else None
found = []


class Run(speed_calls.Run):
    def __init__(self, a):
        super().__init__(a)
        if a.long:          # a grid like the one of the fits, but few sources (quick)
            self.nf, self.nt, self.dt = self.tb.grid_args(90, laptop=False)

    def time(self, name, fn, keep=None):
        if only and not only.search(name):
            return
        try:
            fn()
            a, n = time.clock_gettime(time.CLOCK_MONOTONIC), 0
            while time.clock_gettime(time.CLOCK_MONOTONIC) - a < seconds:
                fn(); n += 1
            b = time.clock_gettime(time.CLOCK_MONOTONIC)
            found.append((name, a, b, n))
            print(f"{name:60s} {1e3 * (b - a) / n:10.3f} ms", flush=True)
        except Exception as e:
            self.failed(name, e)


a = SimpleNamespace(out="/tmp/profile_out", quick=True, backend="cpu", lisatools=speed_calls.sys.argv[0].rsplit("/tools/", 1)[0],
                    variant="now", profile=True, long=True)
r = Run(a)
for p in parts:
    try:
        getattr(r, p)()
    except Exception as e:
        r.failed(p, e)
    r.free()
json.dump(found, open(marks, "w"))

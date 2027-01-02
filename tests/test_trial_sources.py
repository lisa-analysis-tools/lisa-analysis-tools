"""Trial: the restart of the operators of single sources with their real waveforms. Prints what differs."""
import os, sys, time
import numpy as np
from lisatools import testing as T
from lisatools.globalfit.stock import erebor

T.TOLERANCE = 1e9  # the templates of black holes are made in two ways

def probe(name, first=6, more=7):
    fit = erebor.all_sources_lite(data_mode="synthetic", make_diagnostic_plots=False)
    for other in ("mbh", "emri", "sobbh", "gb", "vgb"):
        if other != name and other in fit.branches:
            fit.remove_branch(other)
    report = T.Report(name)
    with T._workshop() as folder:
        lab = T._Lab(folder, name, fit, {}, [f"{name}_pe"])
        lab.steps, lab.seed, lab.own, lab.silence = first, 1, {name}, None
        t = time.time()
        run, store, before, worst, moved = T._some_steps(report, lab, "steps")
        print(f"{name}: {first} steps in {time.time() - t:.0f} s, residual off by SNR {worst:.1e}, moved {moved}", flush=True)
        loaded = lab.start(store)
        a, b = lab.runtime(run), lab.runtime(loaded)
        print("  clocks", [tc.time for tc in a.temperature_controls], [tc.time for tc in b.temperature_controls],
              "visits", getattr(a, "_eigen_visit_count", None), getattr(b, "_eigen_visit_count", None))
        ra, rb = (r.model.analysis_container_arr for r in (run, loaded))
        print("  residuals after loading differ by, relative to the largest value: %.1e" % max(
            np.abs(np.asarray(ra[w].data.arr) - np.asarray(rb[w].data.arr)).max() / np.abs(np.asarray(ra[w].data.arr)).max() for w in range(4)))
        rows = []
        for r in (run, loaded):
            np.random.seed(2); r.model.random.seed(2)
            rows.append([T._numbers(s) for _, s in r.sample(iterations=more, store=False)])
        for i, (x, y) in enumerate(zip(*rows), 1):
            d = T._difference(x, y, tolerance=1e-7)
            print(f"  step {i}:", "the same" if not d else d[:3], flush=True)

if __name__ == "__main__":
    for name in sys.argv[1:]:
        probe(name)

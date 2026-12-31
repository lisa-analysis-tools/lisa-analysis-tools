"""Time and memory of EMRI templates at three thresholds for the modes, for the 1-year run.

    python emri_threshold_gpu.py BACKEND TABLE [--small]      (in the folder of lisatools, branch few-3)

The long runs of October kept the modes above 1e-3, the next ones keep those above 1e-5. For sources
that last longer than the data the cost is known, for sources that plunge inside the data it is not:
their templates are made one by one, with a part in the time domain. 360 days of data in layers of an
hour, as in the 1-year run; the data step is 5 s in place of 2.5 s. No worker processes, so the orbits
are integrated one after the other here. ``--small`` is a quick try on a CPU.
"""
import os
import sys

sys.path.insert(0, os.getcwd())

import numpy as np      # noqa: E402

from tests.reference.few_speed import Device, sources               # noqa: E402
from tests.reference.few_versions import SIZES, lookup_table        # noqa: E402
from tests.reference.test_emri import generators                    # noqa: E402
from tests.reference.test_emri_orbit import inspiral                # noqa: E402

backend, table, small = sys.argv[1], sys.argv[2], "--small" in sys.argv
hours, batch, plunging = (720, 2, 1) if small else (8640, 8, 2)
if small:
    SIZES.update(seconds=0.1, repeats=1)
else:
    SIZES.update(seconds=2.0, repeats=3)

inspiral()              # before the generators: FEW 2 writes into the options that they share
device = Device(backend)
with lookup_table(table):
    s = generators(hours, backend)
s.fast.close_pool()
s.fast.traj_workers = 0
last, end = sources(3600.0 * hours, batch, plunging)
if not len(end):
    sys.exit("no source that plunges inside the data")

print(f"  {hours / 24:.0f} days, {len(last)} sources that last longer, {len(end)} that plunge inside the data")
print("  threshold | modes, lasting | modes, plunging | one alone [ms] | one of a batch [ms] | one that plunges [ms] | memory [GB]")
seconds = {}
for eps in (1e-3, 1e-4, 1e-5):
    kw = dict(mode_selection_threshold=eps)
    count = [np.mean([len(s.fast.direct._mode_list(row, dict(s.fast.runtime_kwargs, **kw))[0]) for row in rows])
             for rows in (last, end)]
    ok = s.fast.templates(np.concatenate([last, end]), **kw)[1]
    if not np.all(ok):
        print(f"  {eps:g}: NOT OK, a template was refused: {np.asarray(ok).astype(int)}")
        continue
    alone = device.time(lambda: s.fast.templates(last[:1], **kw))
    together = device.time(lambda: s.fast.templates(last, **kw)) / len(last)
    plunge = np.mean([device.time(lambda row=row: s.fast.templates(row[None], **kw)) for row in end])
    memory = device.highest(lambda: s.fast.templates(np.concatenate([last, end]), **kw))
    seconds[eps] = together, plunge
    print(f"  {eps:g} | {count[0]:.0f} | {count[1]:.0f} | {1e3 * alone:.0f} | {1e3 * together:.0f} | {1e3 * plunge:.0f} | {memory:.1f}",
          flush=True)

# a visit of the 1-year run: 25 steps at 8 temperatures for each of 8 EMRIs, two of which plunge inside the data
if 1e-3 in seconds:
    for eps in seconds:
        cost = 200 * (6 * seconds[eps][0] + 2 * seconds[eps][1])
        print(f"== EMRIs in the 1-year run at {eps:g}: about {cost / 60:.1f} min for a step of the run"
              + ("" if eps == 1e-3 else f", {(cost - before) / 60:+.1f} min against 1e-3"), flush=True)
        if eps == 1e-3:
            before = cost

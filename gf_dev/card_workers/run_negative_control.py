"""Negative control of the resume check: a workers-mode run whose bookkeeping templates are wrong on purpose.

Like ``run_full_precision.py``, but every template the main process reads from a worker to add to or take
out of its residuals is scaled by ``1 + TEMPLATE_ERROR`` (environment, default 1e-4). The source is not
touched: the main-side reader is replaced in this process only. A resume of that run (through
``run_full_precision.py``) and ``compare_resume.py`` must then show a difference.

    TEMPLATE_ERROR=1e-4 python gf_dev/card_workers/run_negative_control.py --config <run folder, parallel: workers>
"""
import os
import runpy
import sys

if "CUDA_VISIBLE_DEVICES" not in os.environ:
    raise SystemExit("Set CUDA_VISIBLE_DEVICES to the card of this check: the run would otherwise see every card.")

import numpy as np

import lisatools.utils.cardsnapshot as cardsnapshot

np.set_printoptions(precision=17, linewidth=1000, floatmode="unique")
ERROR = float(os.environ.get("TEMPLATE_ERROR", "1e-4"))
_read_entry = cardsnapshot.read_entry
calls = [0]


def read_entry(buffer, entry, xp):
    calls[0] += 1
    return _read_entry(buffer, entry, xp) * (1.0 + ERROR)


cardsnapshot.read_entry = read_entry
script = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "scripts", "run_global.py"))
sys.argv = [script, *sys.argv[1:]]
try:
    runpy.run_path(script, run_name="__main__")
finally:
    print(f"NEGATIVE CONTROL: {calls[0]} bookkeeping templates scaled by 1 + {ERROR:g}", flush=True)

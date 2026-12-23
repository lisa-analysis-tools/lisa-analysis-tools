"""``scripts/run_global.py`` with numpy printing at full precision, so the run's own log lines
(``initial log likelihood: ...``) can be compared with the float64 values stored in the backend.

    python gf_dev/card_workers/run_full_precision.py --config <run folder>
"""

import os
import runpy
import sys

if "CUDA_VISIBLE_DEVICES" not in os.environ:
    raise SystemExit("Set CUDA_VISIBLE_DEVICES to the card of this check: the run would otherwise see every card.")

import numpy as np

np.set_printoptions(precision=17, linewidth=1000, floatmode="unique")
script = os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "scripts", "run_global.py")
)
sys.argv = [script, *sys.argv[1:]]
runpy.run_path(script, run_name="__main__")

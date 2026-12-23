"""Stored likelihoods of a finished check run against the likelihoods of residuals rebuilt from its state.

A run stores, per iteration, the likelihood of the main process's residuals as its moves left them. On a
resume the engine rebuilds the residuals from the stored state with fresh templates and logs
``initial log likelihood`` (at full precision when started through ``run_full_precision.py``). The two
agree to rounding only if every source the moves added back or took out was the right template.

    python compare_resume.py <backend .h5 of the finished run (a copy)> <log of its resume>
"""
import re
import sys

import h5py
import numpy as np

backend, log = sys.argv[1], sys.argv[2]
with h5py.File(backend, "r") as f:
    stored = np.asarray(f["global_fit/log_like"])
stored_last = stored[-1].reshape(-1, stored.shape[-1])[0]  # last iteration, cold chain, one value per walker
text = open(log).read()
match = re.search(r"initial log likelihood: \[([^\]]+)\]", text)
if match is None:
    raise SystemExit("no 'initial log likelihood' line in the log")
rebuilt = np.array([float(x) for x in match.group(1).split()])
diff = rebuilt - stored_last
print(f"iterations stored: {stored.shape[0]}; walkers: {stored_last.size}")
print("stored  :", np.array2string(stored_last, precision=17, floatmode="unique", max_line_width=400))
print("rebuilt :", np.array2string(rebuilt, precision=17, floatmode="unique", max_line_width=400))
print("rebuilt - stored:", np.array2string(diff, precision=3, max_line_width=400))
print(f"largest |difference| {np.abs(diff).max():.3e}  (relative {np.abs(diff / stored_last).max():.1e})")

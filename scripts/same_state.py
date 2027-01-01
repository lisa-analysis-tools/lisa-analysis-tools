"""What can be checked inside one state: partners against every harmonic (EMRI response)."""
import sys
import numpy as np
r = np.load(sys.argv[1])
if sys.argv[2] == "check_lookup":
    print("\npartners against every harmonic, in the new state")
    for k in r.files:
        if " partners " in k:
            a, b = r[k.replace(" partners ", " every harmonic ")], r[k]
            m = np.abs(a).max(-1, keepdims=True); ok = np.isfinite(a) & np.isfinite(b)
            d = np.where(ok, np.abs(a - b), 0) / np.where(m > 0, m, 1)
            i = np.unravel_index(d.argmax(), d.shape)
            print(f"{k:60s}{d.max():10.1e} at {tuple(map(int, i))}  patterns {int((np.isfinite(a) != np.isfinite(b)).sum())} {int(((a == 0) != (b == 0)).sum())}")

"""Largest differences of two states, and where they are: python compare.py old.npz new.npz"""
import sys
import numpy as np
a, b = np.load(sys.argv[1]), np.load(sys.argv[2])
only = sys.argv[3] if len(sys.argv) > 3 else ""
assert sorted(a.files) == sorted(b.files), set(a.files) ^ set(b.files)
print(f"{'':44s}{'of row max':>11s} {'at':16s}{'of itself':>11s} {'at':16s} nan/zero patterns differ")
for k in a.files:
    if only and only not in k: continue
    x, y = a[k], b[k]
    if x.shape != y.shape: print(k, "SHAPES", x.shape, y.shape); continue
    if np.array_equal(x, y, equal_nan=x.dtype.kind in "fc"): print(f"{k:44s}  same bits"); continue
    nanp = int((np.isfinite(x) != np.isfinite(y)).sum()); zero = int(((x == 0) != (y == 0)).sum())
    ok = np.isfinite(x) & np.isfinite(y)
    d = np.where(ok, np.abs(np.where(ok, x, 0) - np.where(ok, y, 0)), 0.0); m = np.where(ok, np.abs(np.where(ok, x, 0)), 0.0)
    scale = m.max(axis=-1, keepdims=True) if m.ndim > 1 else m.max()
    with np.errstate(all="ignore"):
        r = np.nan_to_num(d / scale, nan=0.0, posinf=9e99); s = np.nan_to_num(d / m, nan=0.0, posinf=9e99)
    i, j = (np.unravel_index(q.argmax(), q.shape) for q in (r, s))
    print(f"{k:44s}{r[i]:11.1e} {str(tuple(map(int, i))):16s}{s[j]:11.1e} {str(tuple(map(int, j))):16s} {nanp or ''} {zero or ''}")

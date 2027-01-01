import json, sys
import numpy as np
d, names = sys.argv[1], sys.argv[2:]
T = {n: json.load(open(f"{d}/{n}.json")) for n in names}; R = {n: np.load(f"{d}/{n}.npz") for n in names}
print(f"{'ms per call, and how many times faster than ' + names[0]:46s}{names[0]:>10s}" + "".join(f"{n:>16s}" for n in names[1:]))
for k, t in T[names[0]].items():
    print(f"{k:46s}{1e3*t[0]:10.3f}" + "".join(f"{1e3*T[n][k][0]:9.3f} {t[0]/T[n][k][0]:5.2f}x" for n in names[1:]))
print("largest difference, relative to the largest value of each source and channel")
for k in R[names[0]].files:
    a = R[names[0]][k]; s = np.abs(a).max(axis=-1, keepdims=True)
    row = f"{k:46s}{'':10s}"
    for m, n in zip(names, names[1:]):
        b = R[n][k]; p = R[m][k]
        row += f"  {np.max(np.abs(a-b)/s):.1e}" + (" (as the one before)" if np.array_equal(p, b) else "")
    print(row)

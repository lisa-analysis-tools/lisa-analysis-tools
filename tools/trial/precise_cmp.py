import sys, numpy as np
old, new, truth, f0 = (np.load(f) for f in sys.argv[1:5])
print("f0 [mHz]   old against new   old against exact (largest, median)   new against exact    [relative to the largest |X| of the binary]")
for i, f in enumerate(f0):
    s = np.abs(truth[i]).max(); e = lambda a, b: np.abs(a[i] - b[i]) / s
    print(f"{1e3*f:6.2f}     {e(old,new).max():.1e}           {e(old,truth).max():.1e}  {np.median(e(old,truth)):.1e}            {e(new,truth).max():.1e}  {np.median(e(new,truth)):.1e}")

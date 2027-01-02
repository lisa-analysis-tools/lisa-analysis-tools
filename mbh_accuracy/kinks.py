"""Where the signal of phentax is not smooth: jumps of h and of its first two derivatives.

A smooth signal has nothing far above the frequency of its merger. A jump has a tail, which a
sampling without a low-pass filter folds into the band of the analysis.
"""
import numpy as np

import mbh_accuracy as m

row = np.array([1.0e6, 5.0e5, 0.5, 0.3, 1.0e4, 1.0, np.pi / 3, 0.0, 0.0, 0.0, 1.0e6])
ref = m.Reference(row, None, 2.0e6)
step = 2.0 ** -7                                       # in units of the total mass
x = np.arange(-400 / step, 200 / step) * step
h = np.array(ref.strain(x * ref.M_sec))[0]
h /= np.abs(h).max()
print(f"total mass {row[0] + row[1]:g}, in seconds {ref.M_sec:.4f}")
for order, name in ((0, "h"), (1, "h'"), (2, "h''")):
    d = np.diff(h, n=order) / step ** order if order else h
    # a smooth function is as good as a cubic through its four neighbours: 1, -4, 6, -4, 1
    left = np.abs(np.convolve(d, [1, -4, 6, -4, 1], mode="valid"))
    typical = np.array([np.median(left[max(0, i - 400):i + 400]) for i in range(0, left.size, 50)]).repeat(50)[:left.size]
    jump = np.where(left > 30 * np.maximum(typical, 1e-13 / step ** order))[0]
    groups = np.split(jump, np.where(np.diff(jump) > 20)[0] + 1) if jump.size else []
    for g in groups[:12]:
        i = g[np.argmax(left[g])]
        print(f"{name:4s} jump of about {left[i] / 3:.1e} (in units of the peak of h and of the mass) at {x[i + 2]:+9.2f} M")
H = np.abs(np.fft.rfft(h * np.hanning(h.size))) * step
f = np.fft.rfftfreq(h.size, step)
for v in (0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20):
    i = (f > 0.9 * v) & (f < 1.1 * v)
    print(f"f = {v:5g} / M = {v / ref.M_sec:8.4f} Hz: |h(f)| = {H[i].mean():.2e}")

"""The changed formulas in double precision, old and new, against 40 digits: interpolation weights, powers."""
import math
import mpmath as mp
import numpy as np

mp.mp.dps = 40
rng = np.random.default_rng(1)
h = 4                                                       # order 8
E = [(-1) ** j * math.factorial(h - 1) / math.factorial(h - 1 - j) * math.factorial(h) / math.factorial(h + j) for j in range(1, h)]


def old(up, down, e, f=float):
    A, D, s = f(1), e * (1 - e), f(0)
    for i in range(1, h):
        A *= (i + e) * (i + 1 - e) / f(i * (i + 1))
    for j in range(1, h):
        s += f(E[j - 1]) * (up[j] / (j + e) + down[j] / (j + (1 - e)))
    return A * ((1 - e) * up[0] + e * down[0] + D * s)


def new(up, down, e):
    norm = 1.0
    for j in range(1, h):
        norm *= j * (j + 1)
    norm, P, S = 1.0 / norm, 1.0, 0.0
    for j in range(1, h):
        F, G = j + e, j + (1 - e)
        S = S * (F * G) + (P * E[j - 1]) * (up[j] * G + down[j] * F)
        P *= F * G
    return norm * (P * ((1.0 - e) * up[0] + e * down[0]) + (e * (1.0 - e)) * S)


a, b = [], []
for _ in range(20000):
    e, x = float(rng.uniform()), 2 * np.pi * rng.uniform(1e-4, 2e-2) * 2.5
    p = rng.uniform(0, 6)
    up, down = [math.cos(p + x * (1 + j)) for j in range(h)], [math.cos(p - x * j) for j in range(h)]
    t = old([mp.mpf(v) for v in up], [mp.mpf(v) for v in down], mp.mpf(e), mp.mpf)
    a.append(abs(float(mp.mpf(old(up, down, e)) - t))); b.append(abs(float(mp.mpf(new(up, down, e)) - t)))
print("interpolation of a unit sine, error against 40 digits: old rms %.2e largest %.2e, new rms %.2e largest %.2e" % (
    np.sqrt(np.mean(np.square(a))), max(a), np.sqrt(np.mean(np.square(b))), max(b)))

x, tau = 10 ** rng.uniform(-4, -1, 4000), 10 ** rng.uniform(2, 12, 4000)
err = lambda v, t: max(abs(float((mp.mpf(float(a)) - b) / b)) for a, b in zip(v, t))
q = np.sqrt(np.sqrt(tau)); iq = 1 / q; i8 = np.sqrt(iq); ih = iq * iq; x15 = x * np.sqrt(x)
for name, base, powers in (("tau", tau, {.25: q, -.375: iq * i8, -.625: ih * i8, -.75: ih * iq, -.875: ih * (iq * i8)}),
                           ("x", x, {1.5: x15, 2.5: x * x15, 3.5: x * x * x15})):
    for p, v in powers.items():
        t = [mp.mpf(float(c)) ** mp.mpf(p) for c in base]
        print(f"{name}^{p}: largest relative error pow {err(np.power(base, p), t):.1e}, square roots {err(v, t):.1e}")

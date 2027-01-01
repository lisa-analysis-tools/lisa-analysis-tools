# Task 3, first attempt
import numpy as np
from gpubackendtools.interpolate import CubicSplineInterpolant

rng = np.random.default_rng(7)
K = 80
def knots(a, b):
    x = np.sort(rng.uniform(a, b, K)); x[0], x[-1] = a, b
    return x
# three different curves, each on its own range with its own uneven knots
x = np.array([knots(0, 5), knots(-3, 3), knots(1, 10)])
fun = [lambda t: np.exp(-t) * np.cos(3 * t), lambda t: np.exp(-t**2), np.log]
der = [lambda t: -np.exp(-t) * (np.cos(3 * t) + 3 * np.sin(3 * t)), lambda t: -2 * t * np.exp(-t**2), lambda t: 1 / t]
y = np.array([g(r) for g, r in zip(fun, x)])
new = np.array([np.linspace(r[0], r[-1], 200) for r in x])
s = CubicSplineInterpolant(x, y, force_backend="cpu")
v, d = s(new), s(new, derivative=1)
for i in range(3):
    print(i, "curve error", abs(v[i] - fun[i](new[i])).max(), "slope error", abs(d[i] - der[i](new[i])).max())
from scipy.interpolate import CubicSpline
print("scipy diff", max(abs(CubicSpline(x[i], y[i])(new[i]) - v[i]).max() for i in range(3)))

def attempt(name, g):
    try:
        r = g(); print(name, "->", getattr(r, "shape", r)); return r
    except BaseException as e:
        print(name, "->", type(e).__name__, str(e)[:300])
# the same new points for all curves, in one row
c = np.linspace(1.1, 2.9, 7)
good = s(np.tile(c, (3, 1)))
r = attempt("one row of new points for 3 curves", lambda: s(c[None, :]))
if r is not None: print(r, good)
r = attempt("1-d new points", lambda: s(c))
if r is not None: print(r, good)
attempt("1-d knots", lambda: CubicSplineInterpolant(x[0], y[0], force_backend="cpu")(new[0]))
# curves with a different NUMBER of knots
attempt("list of different lengths", lambda: CubicSplineInterpolant([x[0], x[1][:50]], [y[0], y[1][:50]], force_backend="cpu"))
xs = x.copy()[:, ::-1].copy()
r = attempt("knots in falling order", lambda: CubicSplineInterpolant(xs, y[:, ::-1].copy(), force_backend="cpu")(new))
if r is not None: print("error then", abs(r - v).max())

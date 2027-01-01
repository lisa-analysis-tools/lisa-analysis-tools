# Task 3, second attempt: shapes as the error asked, and how the error falls
import warnings
import numpy as np
from scipy.interpolate import CubicSpline
from gpubackendtools import BackendConsumer, get_backend, has_backend
from gpubackendtools.interpolate import CubicSplineInterpolant
fun = [lambda t: np.exp(-t) * np.cos(3 * t), lambda t: np.exp(-t**2), np.log]
der = [lambda t: -np.exp(-t) * (np.cos(3 * t) + 3 * np.sin(3 * t)), lambda t: -2 * t * np.exp(-t**2), lambda t: 1 / t]
rng = np.random.default_rng(7)
for K in (50, 100, 200, 400):
    # uneven but without large holes
    u = np.linspace(0, 1, K) + 0.3 / K * rng.uniform(-1, 1, (3, K)); u[:, 0], u[:, -1] = 0, 1
    a, b = np.array([0.0, -3, 1])[:, None], np.array([5.0, 3, 10])[:, None]
    x = a + (b - a) * u
    y = np.array([g(r) for g, r in zip(fun, x)])
    new = a + (b - a) * np.linspace(0, 1, 777)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        s = CubicSplineInterpolant(x, y, force_backend="cpu")
    v, d = s(new), s(new, derivative=1)
    print(K, "curve", [f"{abs(v[i]-fun[i](new[i])).max():.1e}" for i in range(3)], "slope", [f"{abs(d[i]-der[i](new[i])).max():.1e}" for i in range(3)], "warnings", len(w))
try:
    CubicSpline(x[0][::-1], y[0][::-1])
except Exception as e:
    print("scipy, falling knots:", type(e).__name__, e)
xu = np.linspace(0, 1, 11)
r = CubicSplineInterpolant(xu[None, ::-1].copy(), (xu[None, ::-1] ** 2).copy(), force_backend="cpu")(np.array([[0.25, 0.5]]))
print("even knots, falling, x**2 at 0.25 and 0.5:", r)
for g in ("cpu", "gbt_cpu"):
    for fn in (has_backend, get_backend):
        try: print(fn.__name__, g, fn(g))
        except Exception as e: print(fn.__name__, g, type(e).__name__, str(e)[:200])
class My(BackendConsumer):
    def __init__(self, force_backend=None): super().__init__(force_backend=force_backend)
    @classmethod
    def supported_backends(cls): return ["gbt_" + d for d in cls.GPU_RECOMMENDED()]
for g in (None, "gbt_cpu", "cpu"):
    try: print("own class", g, My(g).backend.name)
    except Exception as e: print("own class", g, type(e).__name__, str(e)[:200])

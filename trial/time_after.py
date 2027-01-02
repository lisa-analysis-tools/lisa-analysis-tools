"""The JAX backend: time of one likelihood, gradient and Hessian on a CPU."""
import resource, time
import numpy as np, jax
from lisatools.detector import ESAOrbits
from lisatools.domains import WDMSettings
from gbgpu.gbcomps import GBWDMComputations
print("jax", jax.__version__)
dt, start = 10.0, 15778800.0
p = np.array([[1e-21, 3e-3, 1e-17, 0.0, 1.2, 0.7, 0.4, 2.0, 0.5]])
for name, Nf, Nt, kwargs in (("15 days", 256, 512, dict(Nt_sub=128, n_pad=16, N_sparse=256)), ("1 year", 1460, 2160, dict(Nt_sub=256, n_pad=32, N_sparse=256))):
    orbits = ESAOrbits(force_backend="cpu"); orbits._configure(t_arr=np.arange(-2e5, Nf * Nt * dt + 2e5, 1000.0) + start)
    ws = WDMSettings(Nf, Nt, dt, t0=start, min_freq=1e-4, max_freq=2e-2, min_time=40 * Nf * dt, max_time=(Nt - 40) * Nf * dt, force_backend="cpu")
    cpp, comp = (GBWDMComputations(ws, start, orbits=orbits, tdi_config="2nd generation", force_backend=b, **kwargs) for b in ("cpu", "jax"))
    nfa, nta = int(ws.Nf_active), int(ws.Nt_active)
    rng = np.random.default_rng(0); d = np.zeros((3, nfa, nta)); cpp.fill_global_wdm(p, d); s = np.abs(d).max(); d = d + 0.1 * s * rng.normal(size=d.shape)
    c = np.zeros((3, 3, nfa, nta)); c[range(3), range(3)] = (1 + rng.uniform(size=(nfa, nta))) / s ** 2
    class H:
        linear_data_arr, linear_psd_arr = [d.ravel()], [c.ravel()]
        def __len__(self): return 1
    h = H()
    for num in (1, 16):
        q = np.repeat(p, num, axis=0); q[:, 1] += np.arange(num) * 1e-8
        for what in ("get_ll_wdm", "get_ll_grad_wdm", "hessian_wdm"):
            if what == "hessian_wdm" and num > 1: continue
            times = []
            for n in range(4):
                t = time.time(); np.asarray(getattr(comp, what)(q, h)); times.append(time.time() - t)
            t = time.time(); what == "get_ll_wdm" and cpp.get_ll_wdm(q, h); t = time.time() - t
            print(f"{name}, {num:2d} sources, {what}: first {times[0]:.2f} s, then {min(times[1:]):.3f} s" + (f"; C++ {t:.3f} s" if what == "get_ll_wdm" else ""), flush=True)
    comp.get_ll_wdm(q, h); cpp.get_ll_wdm(q, h)
    print(f"{name}: relative difference to C++: d_h {np.abs(comp.d_h_out / cpp.d_h_out - 1).max():.1e}, h_h {np.abs(comp.h_h_out / cpp.h_h_out - 1).max():.1e}")
print("largest memory, GB:", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6)

"""The old JAX functions: agreement with C++, and the time of one gradient."""
import resource, sys, time
import numpy as np
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from lisatools.detector import ESAOrbits
from lisatools.domains import WDMSettings
from gbgpu.gbcomps import GBWDMComputations
from lisatools.jax.orbits import OrbitsWrapJAX
from lisatools.jax.response.tdi_config import TDIConfigWrapJAX
from gbgpu.jax.sources.ucb import JaxUCBSource
import gbgpu.jax.wdm.heterodyne_kernels as k
print("jax", jax.__version__, k.__file__)
Nf, Nt, dt, start = 256, 512, 10.0, 15778800.0
orbits = ESAOrbits(force_backend="cpu"); orbits._configure(t_arr=np.arange(-2e5, Nf * Nt * dt + 2e5, 1000.0) + start)
p = np.array([[1e-21, 3e-3, 1e-17, 0.0, 1.2, 0.7, 0.4, 2.0, 0.5]])
# the response alone, also at the ends of the orbit tables
import gbgpu
from lisatools.detector import EqualArmlengthOrbits
from lisatools.response.tdiconfig import TDIConfig
from gbgpu.jax.tdi_on_the_fly import gb_run_wave_tdi
T_REF, year = 9.7e7, 365.25 * 86400
native = gbgpu.get_backend("cpu")
for cls in (EqualArmlengthOrbits, ESAOrbits):
    o = cls(force_backend="cpu", linear_interp_setup=False, dt=86400.0); tdi = TDIConfig("2nd generation", force_backend="cpu")
    a = o.pycppdetector_args; first, last = max(a[0], a[3]), min(a[0] + (a[2] - 1) * a[1], a[3] + (a[5] - 1) * a[4])
    for where, t in (("inside", T_REF + np.linspace(0.1, 0.9, 40) * year), ("ends", np.r_[first + np.array([-1e5, -500, 0, 5, 100.0]), last + np.array([-1e5, -5, 0, 500, 1e6])])):
        M, x, y = np.zeros(3 * len(t), complex), np.zeros(3 * len(t)), np.zeros(3 * len(t))
        ow, tw = native.OrbitsWrap(*a), native.TDIConfigWrap(*tdi.pytdiconfig_args)
        native.GBTDIonTheFlyWrap(ow, tw, year, T_REF).run_wave_tdi_wrap(M, x, y, np.zeros(len(t)), p[0].copy(), t.copy(), len(t), 1, 9, 3)
        old = np.asarray(gb_run_wave_tdi(p, t, T_REF, OrbitsWrapJAX(*a), TDIConfigWrapJAX(*tdi.pytdiconfig_args))[0])[0]
        print(f"response, {cls.__name__}, {where}: {np.abs(old - M.reshape(3, -1)).max() / np.abs(M).max():.1e}", flush=True)
for edge in (0, 40):
    ws = WDMSettings(Nf, Nt, dt, t0=start, min_freq=1e-4, max_freq=2e-2, min_time=edge * Nf * dt, max_time=(Nt - edge) * Nf * dt, force_backend="cpu")
    comp = GBWDMComputations(ws, start, Nt_sub=128, n_pad=16, N_sparse=256, orbits=orbits, tdi_config="2nd generation", force_backend="cpu")
    nfa, nta = int(ws.Nf_active), int(ws.Nt_active)
    rng = np.random.default_rng(0); d = np.zeros((3, nfa, nta)); comp.fill_global_wdm(p, d); s = np.abs(d).max(); d = d + 0.1 * s * rng.normal(size=d.shape)
    c = np.zeros((3, 3, nfa, nta)); c[range(3), range(3)] = (1 + rng.uniform(size=(nfa, nta))) / s ** 2
    class H:
        linear_data_arr, linear_psd_arr = [d.ravel()], [c.ravel()]
        def __len__(self): return 1
    comp.get_ll_wdm(p, H(), m_band_half_width=Nf)
    o, tdi = OrbitsWrapJAX(*comp.orbits.pycppdetector_args), TDIConfigWrapJAX(*comp.tdi_config.pytdiconfig_args)
    args = [jnp.asarray(x) for x in (p, d, c, *comp._geometry_kernel_args()[:4])] + [JaxUCBSource(start), o, tdi, jnp.asarray(comp.wdm_window)]
    kw = dict(Nf=Nf, Nt=Nt, Nt_sub=128, N_sparse=256, dt=dt, T_chunk=comp.T_chunk, ind_min_f=int(ws.ind_min_f), ind_min_t=int(ws.ind_min_t), Nf_active=nfa, Nt_active=nta, tdi_type=1, tukey_alpha=comp.resolved_tukey_alpha)
    t = time.time(); dh, hh = (np.asarray(x) for x in k.gb_wdm_het_get_ll_jax(*args, **kw))
    print(f"edge {edge}: likelihood {time.time() - t:.1f} s; relative difference to C++: d_h {abs(dh / comp.d_h_out - 1)[0]:.1e}, h_h {abs(hh / comp.h_h_out - 1)[0]:.1e}", flush=True)
    for n in range(2 if edge else 1):
        t = time.time(); g = np.asarray(k.gb_wdm_het_get_ll_grad_jax(*args, **kw)); print(f"edge {edge}: gradient, call {n + 1}: {time.time() - t:.2f} s", flush=True)
print("largest memory, GB:", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6)

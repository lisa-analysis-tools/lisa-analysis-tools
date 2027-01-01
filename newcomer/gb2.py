# Task 1, second attempt: the same noise as in the check by hand, averages, the galactic foreground
import inspect
import numpy as np
from astropy.coordinates import SkyCoord
import astropy.units as u
from gbgpu.gbgpu import GBGPU
from gbgpu.utils.utility import get_amplitude, get_fdot
from lisatools.detector import EqualArmlengthOrbits
import lisatools.sensitivity as sens
from lisatools.sensitivity import get_sensitivity
from lisatools.utils.constants import YRSID_SI

orbits = EqualArmlengthOrbits(dt=600.0, linear_interp_setup=False, frame="ecliptic", force_backend="cpu")
gb = GBGPU(orbits=orbits, force_backend="cpu")
m1, m2, distance, f0 = 0.7, 0.25, 2.0, 2 / 900.0
sky = SkyCoord(ra=305 * u.deg, dec=40 * u.deg).barycentrictrueecliptic
amp, fdot = float(get_amplitude(m1, m2, f0, distance)), float(get_fdot(f0, m1=m1, m2=m2))
mine = [amp, f0, fdot, 0.0, 0.3, 1.0, 0.7, sky.lon.rad, sky.lat.rad]
T, dt = YRSID_SI, 10.0
def snrs(p, model="sangria", **kw):
    f = gb.freqs[0]
    S = np.array([get_sensitivity(f, sens_fn=f"{c}1TDISens", model=model, **kw) for c in "AE"])
    return np.sqrt(4 * gb.df * np.sum(np.abs(np.stack([gb.A, gb.E], 1)) ** 2 / S, axis=(1, 2)))
for o in (None, 1, 2, 4, 8):
    gb.run_wave(*mine, T=T, dt=dt, **({} if o is None else dict(oversample=o)))
    print("oversample", o, "N", gb.N, "SNR", snrs(0)[0])
print("df with T =", T, ":", repr(gb.df), " 1/T:", 1 / T)
n = 4000
rng = np.random.default_rng(3)
many = np.tile(np.array(mine)[:, None], n)
many[5] = np.arccos(rng.uniform(-1, 1, n)); many[6] = rng.uniform(0, np.pi, n)
many[7] = rng.uniform(0, 2 * np.pi, n); many[8] = np.arcsin(rng.uniform(-1, 1, n))
gb.run_wave(*many, T=T, dt=dt, oversample=4)
for m in ("sangria", "scirdv1"):
    print(m, "rms SNR over sky and orientation:", np.sqrt(np.mean(snrs(0, m) ** 2)), "(by hand 33.6 with the noise of Robson et al.)")
print("signature:", inspect.signature(get_sensitivity))
print(inspect.getdoc(get_sensitivity))
print("names:", [k for k in dir(sens) if "onfus" in k or "toch" in k or "alac" in k or "ore" in k.lower()])
print("get_amplitude:", inspect.getdoc(get_amplitude))
gb.run_wave(*mine, T=T, dt=dt, oversample=4)
for kw in (dict(stochastic_params=(T,)), dict(stochastic_params=(1.0 * YRSID_SI,), stochastic_function=None)):
    try:
        s = snrs(0, **kw)[0]
        print("with a foreground", list(kw), "SNR", s, "distance for SNR 7:", 2.0 * s / 7)
    except Exception as e:
        print(kw, type(e).__name__, str(e)[:300])

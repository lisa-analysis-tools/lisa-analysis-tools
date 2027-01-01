# the galactic foreground in both answers, and two small checks of the GBGPU tutorial
import inspect
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.cosmology import Planck18
import astropy.units as u
from gbgpu.gbgpu import GBGPU
from gbgpu.utils.utility import get_amplitude, get_fdot
from bbhx.waveformbuild import BBHWaveformFD
from bbhx.utils.constants import PC_SI
from lisatools.detector import EqualArmlengthOrbits
import lisatools.sensitivity as sens
from lisatools.sensitivity import get_sensitivity
from lisatools.utils.constants import YRSID_SI
orbits = EqualArmlengthOrbits(dt=600.0, linear_interp_setup=False, frame="ecliptic", force_backend="cpu")
gb = GBGPU(orbits=orbits, force_backend="cpu")
T, dt = YRSID_SI, 10.0
f0 = 2 / 900.0
c = SkyCoord(ra=305 * u.deg, dec=40 * u.deg); e = c.barycentrictrueecliptic
amp, fdot = float(get_amplitude(0.7, 0.25, f0, 2.0)), float(get_fdot(f0, m1=0.7, m2=0.25))
def gbsnr(lam, beta, **kw):
    gb.run_wave(amp, f0, fdot, 0.0, 0.3, 1.0, 0.7, lam, beta, T=T, dt=dt, oversample=4)
    f = gb.freqs[0]
    S = np.array([get_sensitivity(f, sens_fn=f"{k}1TDISens", **kw) for k in "AE"])
    return float(np.sqrt(4 * gb.df * np.sum(np.abs(np.array([gb.A[0], gb.E[0]])) ** 2 / S)))
for kw in (dict(model="sangria"), dict(model="scirdv1"), dict(model="sangria", stochastic_params=(T,)), dict(model="scirdv1", stochastic_params=(T,)), dict(model="sangria", stochastic_params=(1.0,))):
    try:
        s = gbsnr(e.lon.rad, e.lat.rad, **kw); print("GB", kw, f"SNR {s:.2f}, SNR 7 at {2 * s / 7:.2f} kpc")
    except Exception as x: print(kw, type(x).__name__, x)
print("GB with right ascension and declination by mistake:", gbsnr(c.ra.rad, c.dec.rad, model="sangria"))
print(inspect.getdoc(sens.HyperbolicTangentGalacticForeground)[:1800])
# the binary of the tutorial: how far apart are the peaks?
T2 = int(2 * YRSID_SI / dt) * dt
gb.run_wave(9.31e-23, 4e-3, 1.74e-16, 0.0, 0.5, 1.1, 0.4, 4.6, 0.3, T=T2, dt=dt, oversample=4)
a = np.abs(gb.A[0]); x = (gb.freqs[0] - 4e-3) * YRSID_SI
i = np.where((a[1:-1] > a[:-2]) & (a[1:-1] > a[2:]) & (a[1:-1] > 0.2 * a.max()))[0] + 1
print("peaks of the tutorial figure at", np.round(x[i], 1), "apart", np.round(np.diff(x[i]), 1))
for o in (None, 1, 2, 4):
    gb.run_wave(9.31e-23, 4e-3, 1.74e-16, 0.0, 0.5, 1.1, 0.4, 4.6, 0.3, T=T2, dt=dt, **({} if o is None else dict(oversample=o)))
    print("tutorial binary, oversample", o, "N", gb.N)
# the black holes
wave = BBHWaveformFD(response_kwargs=dict(orbits=orbits), force_backend="cpu")
dL = Planck18.luminosity_distance(3.0).value
p = (2e6, 8e5, 0.3, 0.1, dL * 1e6 * PC_SI, 0.4, 0.0, 1.0, 2.0, -0.4, 0.9, 8 / 12 * YRSID_SI)
f = np.fft.rfftfreq(int(YRSID_SI / dt), dt)[1:]; df = f[1] - f[0]
for name, end in (("one week before", 8 / 12 - 7 / 365.25), ("whole year", 1.0)):
    h = wave(*p, freqs=f, length=1024, fill=True, t_obs_end=end)[0][:2]
    for kw in (dict(model="sangria"), dict(model="sangria", stochastic_params=(T,)), dict(model="scirdv1"), dict(model="scirdv1", stochastic_params=(T,))):
        S = np.array([get_sensitivity(f, sens_fn=f"{k}1TDISens", **kw) for k in "AE"])
        print("MBH", name, kw, f"{np.sqrt(4 * df * np.sum(abs(h) ** 2 / S)):.2f}")

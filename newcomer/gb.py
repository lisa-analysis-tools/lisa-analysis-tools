# Task 1, first attempt: only what README and the first tutorial say
import numpy as np
from astropy.coordinates import SkyCoord
import astropy.units as u
from gbgpu.gbgpu import GBGPU
from gbgpu.utils.utility import get_amplitude, get_fdot
from lisatools.detector import EqualArmlengthOrbits
from lisatools.sensitivity import get_sensitivity
from lisatools.utils.constants import YRSID_SI

orbits = EqualArmlengthOrbits(dt=600.0, linear_interp_setup=False, frame="ecliptic", force_backend="cpu")
gb = GBGPU(orbits=orbits, force_backend="cpu")

# my binary: 0.7 + 0.25 solar masses, 15 minutes orbital period, 2 kpc, in the constellation Cygnus
m1, m2, distance, period = 0.7, 0.25, 2.0, 15 * 60.0
f0 = 2 / period
sky = SkyCoord(ra=305 * u.deg, dec=40 * u.deg).barycentrictrueecliptic
lam, beta = sky.lon.rad, sky.lat.rad
print("f0", f0, "ecliptic", sky.lon.deg, sky.lat.deg)

def noise(f):
    return np.array([get_sensitivity(f, sens_fn=f"{c}1TDISens", model="sangria") for c in "AE"])

T = YRSID_SI          # one year, as it is
dt = 10.0

def snr(d, iota=1.0, **kw):
    amp = float(get_amplitude(m1, m2, f0, d))
    fdot = float(get_fdot(f0, m1=m1, m2=m2))
    gb.run_wave(amp, f0, fdot, 0.0, 0.3, iota, 0.7, lam, beta, **{**dict(T=T, dt=dt, oversample=4), **kw})
    f = gb.freqs[0]
    h = np.array([gb.A[0], gb.E[0]])
    return float(np.sqrt(4 * gb.df * np.sum(np.abs(h) ** 2 / noise(f)))), gb.N, gb.df, amp, fdot

s, N, df, amp, fdot = snr(distance)
print(f"amp {amp:.3e} fdot {fdot:.3e} N {N} df {df:.5e} 1/T {1/T:.5e}")
print(f"SNR one year at {distance} kpc: {s:.2f}")
d7 = distance * s / 7
print(f"distance for SNR 7: {d7:.1f} kpc; SNR there {snr(d7)[0]:.3f}")
print("SNR from above / from the side:", snr(distance, 0.0)[0], snr(distance, np.pi / 2)[0])
print("default oversample:", snr(distance, oversample=1)[:2])
T2 = int(YRSID_SI / dt) * dt
print("T whole number of samples:", snr(distance, T=T2)[:3])

# check by hand: sky average of Robson, Cornish, Liu 2019, inclination averaged
G, c, Ms, kpc = 6.674e-11, 2.998e8, 1.989e30, 3.0857e19
Mc = (m1 * m2) ** 0.6 / (m1 + m2) ** 0.2
A = 2 * (G * Mc * Ms) ** (5 / 3) * (np.pi * f0) ** (2 / 3) / c**4 / (distance * kpc)
L, fs = 2.5e9, 19.09e-3
Poms = (1.5e-11) ** 2 * (1 + (2e-3 / f0) ** 4)
Pacc = (3e-15) ** 2 * (1 + (0.4e-3 / f0) ** 2) * (1 + (f0 / 8e-3) ** 4)
Sn = 10 / (3 * L**2) * (Poms + 2 * (1 + np.cos(f0 / fs) ** 2) * Pacc / (2 * np.pi * f0) ** 4) * (1 + 0.6 * (f0 / fs) ** 2)
Sc = 9e-45 * f0 ** (-7 / 3) * np.exp(-f0**0.171 + 292 * f0 * np.sin(1020 * f0)) * (1 + np.tanh(1680 * (0.00215 - f0)))
print(f"by hand: amp {A:.3e}, averaged SNR {np.sqrt(16 / 5 * A**2 * T / Sn):.1f}, with the galactic foreground {np.sqrt(16 / 5 * A**2 * T / (Sn + Sc)):.1f}")

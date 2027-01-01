# Task 2, first attempt
import numpy as np
from astropy.cosmology import Planck18
from bbhx.waveformbuild import BBHWaveformFD
from bbhx.utils.constants import PC_SI, YRSID_SI
from lisatools.detector import EqualArmlengthOrbits
from lisatools.sensitivity import get_sensitivity

orbits = EqualArmlengthOrbits(dt=600.0, linear_interp_setup=False, frame="ecliptic", force_backend="cpu")
wave = BBHWaveformFD(response_kwargs=dict(orbits=orbits), force_backend="cpu")

z = 3.0
dL = Planck18.luminosity_distance(z).value  # Mpc
m1, m2 = 5e5 * (1 + z), 2e5 * (1 + z)
merger = 8 / 12  # years
print(f"detector masses {m1:.3g} {m2:.3g}, distance {dL:.0f} Mpc")
p = (m1, m2, 0.3, 0.1, dL * 1e6 * PC_SI, 0.4, 0.0, 1.0, 2.0, -0.4, 0.9, merger * YRSID_SI)

dt = 10.0
n = int(YRSID_SI / dt)
f = np.fft.rfftfreq(n, dt)[1:]
df = f[1] - f[0]
psd = np.array([get_sensitivity(f, sens_fn=f"{c}1TDISens", model="sangria") for c in "AET"])
def snr(h): return np.sqrt(4 * df * np.sum(abs(h) ** 2 / psd))

full = wave(*p, freqs=f, length=1024, fill=True)[0]
print(f"SNR one year: {snr(full):.1f}")
week = merger - 7 / 365.25
early = wave(*p, freqs=f, length=1024, fill=True, t_obs_end=week)[0]
print(f"SNR one week before the merger: {snr(early):.2f}")
print("with more points:", [float(snr(wave(*p, freqs=f, length=l, fill=True, t_obs_end=week)[0])) for l in (256, 4096)])
print("channels:", [float(np.sqrt(4 * df * np.sum(abs(early[i]) ** 2 / psd[i]))) for i in range(3)])
nz = f[np.abs(early[0]) > 0]
print("early signal from", nz[0], "to", nz[-1])
# by hand: Newtonian frequency of (2,2) one week before the merger
Ms = 4.925491e-6
Mc = (m1 * m2) ** 0.6 / (m1 + m2) ** 0.2 * Ms
def fn(tau): return (5 / 256 / tau) ** 0.375 * Mc ** (-0.625) / np.pi
print("f(1 week), f(8 months) by hand:", fn(7 * 86400), fn(merger * YRSID_SI))
ff = np.geomspace(fn(merger * YRSID_SI), fn(7 * 86400), 4000)
DL = dL * 1e6 * PC_SI / 2.998e8
L, fs = 2.5e9, 19.09e-3
Poms = (1.5e-11) ** 2 * (1 + (2e-3 / ff) ** 4)
Pacc = (3e-15) ** 2 * (1 + (0.4e-3 / ff) ** 2) * (1 + (ff / 8e-3) ** 4)
Sn = 10 / (3 * L**2) * (Poms + 2 * (1 + np.cos(ff / fs) ** 2) * Pacc / (2 * np.pi * ff) ** 4) * (1 + 0.6 * (ff / fs) ** 2)
amp = np.sqrt(5 / 24) * Mc ** (5 / 6) * ff ** (-7 / 6) / np.pi ** (2 / 3) / DL
print("averaged SNR by hand until one week before:", np.sqrt(16 / 5 * np.trapezoid(amp**2 / Sn, ff)))
# is the result in step with the distance and with the data span?
q = list(p); q[4] *= 2
print("twice the distance:", float(snr(wave(*q, freqs=f, length=1024, fill=True)[0])))

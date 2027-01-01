# Task 2, second attempt: same answer, with an average over sky and orientation to compare with the check by hand
import numpy as np
from astropy.cosmology import Planck18
from bbhx.waveformbuild import BBHWaveformFD
from bbhx.utils.constants import PC_SI, YRSID_SI
from lisatools.detector import EqualArmlengthOrbits
from lisatools.sensitivity import get_sensitivity
orbits = EqualArmlengthOrbits(dt=600.0, linear_interp_setup=False, frame="ecliptic", force_backend="cpu")
wave = BBHWaveformFD(response_kwargs=dict(orbits=orbits), force_backend="cpu")
dL = Planck18.luminosity_distance(3.0).value
merger = 8 / 12
week = merger - 7 / 365.25
f = np.geomspace(2e-5, 2e-2, 20000)
n = 300
rng = np.random.default_rng(3)
p = np.tile(np.array([2e6, 8e5, 0.3, 0.1, dL * 1e6 * PC_SI, 0.4, 0.0, 1.0, 2.0, -0.4, 0.9, merger * YRSID_SI])[:, None], n)
p[7, 1:] = np.arccos(rng.uniform(-1, 1, n - 1)); p[8, 1:] = rng.uniform(0, 2 * np.pi, n - 1)
p[9, 1:] = np.arcsin(rng.uniform(-1, 1, n - 1)); p[10, 1:] = rng.uniform(0, np.pi, n - 1)
for end, name in ((week, "one week before"), (1.0, "whole year")):
    h = np.concatenate([wave(*p[:, i:i+20], freqs=f, length=1024, fill=True, t_obs_end=end) for i in range(0, n, 20)])
    for m in ("sangria", "scirdv1"):
        S = np.array([get_sensitivity(f, sens_fn=f"{c}1TDISens", model=m) for c in "AET"])
        r = np.sqrt(4 * np.trapezoid(np.sum(abs(h) ** 2 / S, axis=1), f, axis=-1))
        print(name, m, f"mine {r[0]:.2f}, rms over sky and orientation {np.sqrt(np.mean(r**2)):.2f}, range {r.min():.1f} to {r.max():.1f}")
# only the (2,2) harmonic, as in the check by hand
h = wave(*p[:, 0], freqs=f, length=1024, fill=True, t_obs_end=week, modes=[(2, 2)])[0]
S = np.array([get_sensitivity(f, sens_fn=f"{c}1TDISens", model="sangria") for c in "AET"])
print("only (2,2), one week before:", np.sqrt(4 * np.trapezoid(np.sum(abs(h) ** 2 / S, axis=0), f)))
# the time cut, as a function of the time before the merger
for d in (1, 7, 30):
    h = wave(*p[:, 0], freqs=f, length=1024, fill=True, t_obs_end=merger - d / 365.25)[0]
    print(d, "days before:", np.sqrt(4 * np.trapezoid(np.sum(abs(h) ** 2 / S, axis=0), f)))

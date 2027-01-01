import numpy as np
from bbhx.waveformbuild import BBHWaveformFD
from lisatools.detector import EqualArmlengthOrbits
from lisatools.sensitivity import get_sensitivity

orbits = EqualArmlengthOrbits(force_backend="cpu")
wave_gen = BBHWaveformFD(response_kwargs=dict(orbits=orbits), force_backend="cpu")
f = np.logspace(-4, -1.4, 5000)
binary = (1e6, 5e5, 0.2, 0.4, 5.6e26, 0.0, 0.0, 1.0, 0.6, 0.8, 0.5, 1.6e7)
A, E, T = wave_gen(*binary, freqs=f, length=1024, fill=True)[0]
for kw in ({}, {"model": "sangria"}):
    noise = get_sensitivity(f, sens_fn="A1TDISens", **kw)
    print("README", kw, np.sqrt(4 * np.trapezoid((abs(A) ** 2 + abs(E) ** 2) / noise, f)))

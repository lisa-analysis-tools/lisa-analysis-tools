import numpy as np
from gbgpu.gbgpu import GBGPU
from lisatools.detector import EqualArmlengthOrbits
from lisatools.sensitivity import get_sensitivity

gb = GBGPU(orbits=EqualArmlengthOrbits(force_backend="cpu"), force_backend="cpu")
def go(gb, **kw):
    gb.run_wave(1e-22, 4e-3, 1.7e-16, 0.0, 0.5, 1.1, 0.4, 4.6, 0.3, T=3.15e7, dt=10.0)
    noise = get_sensitivity(gb.freqs[0], sens_fn="A1TDISens", **kw)
    return np.sqrt(4 * gb.df * np.sum((abs(gb.A[0]) ** 2 + abs(gb.E[0]) ** 2) / noise))
print(f"README signal-to-noise ratio: {go(gb):.2f}")
for m in ("sangria", "scirdv1"):
    print(m, go(gb, model=m))
# the tutorial says frame="ecliptic": is the README the same thing?
for fr in ("ecliptic", "icrs"):
    try:
        g = GBGPU(orbits=EqualArmlengthOrbits(frame=fr, force_backend="cpu"), force_backend="cpu")
        print(fr, go(g))
    except Exception as e:
        print(fr, type(e).__name__, e)

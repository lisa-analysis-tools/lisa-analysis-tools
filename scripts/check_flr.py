"""The response of the black holes on random input (every order of interpolation), directly through the compiled functions."""
import sys
import numpy as np
import lisatools
from lisatools.detector import EqualArmlengthOrbits, ESAOrbits
from lisatools.response.directresponse import pyResponseTDI

out, rng = {}, np.random.default_rng(7)
for kind, cls in (("equal", EqualArmlengthOrbits), ("esa", ESAOrbits)):
    for tdi in ("1st generation", "2nd generation"):
        for order in (1, 3, 5, 7, 15, 25, 31, 39):
            for dt, N in ((5.0, 6000), (15.0, 6000)):
                if (order not in (1, 25, 39)) and dt == 15.0: continue
                try:
                    r = pyResponseTDI(1.0 / dt, N, order=order, tdi=tdi, orbits=cls(force_backend="cpu"), tdi_chan="XYZ", force_backend="cpu")
                    h = rng.normal(size=(2, N)) + 1j * rng.normal(size=(2, N)) if dt == 5.0 else np.exp(2j * np.pi * 1e-3 * np.arange(N) * dt)[None].repeat(2, 0)
                    t0 = np.array([1.0e7, 1.2345678e7])
                    r.get_projections(h, np.array([0.3, 4.0]), np.array([0.2, -1.1]), t0=t0, t_buffer=2000 * dt)
                    y = np.array(r.y_gw_flat).reshape(2, 6, -1)
                    x = np.array(r.get_tdi_delays())
                    s = r.tdi_start_ind
                    out[f"{kind} {tdi[0]} order {order} dt {dt:.0f} links"] = y
                    out[f"{kind} {tdi[0]} order {order} dt {dt:.0f} TDI"] = x
                except Exception as e:
                    print(kind, tdi, order, dt, type(e).__name__, str(e)[:150])
np.savez_compressed(sys.argv[1], **out)
print(len(out), "arrays")

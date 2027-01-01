"""TDI samples of galactic binaries against the same calculation with 40 digits."""
import sys
import numpy as np
import mpmath as mp

mp.mp.dps = 40
import gbgpu  # noqa
from lisatools.detector import DefaultOrbits
from lisatools.response.tdiconfig import TDIConfig
from lisatools.response.tdionfly import GBTDIonTheFly

out = sys.argv[1]
REF, YEAR, C_INV, PI = 97729089.327664, 365.25 * 86400.0, mp.mpf(1.0 / 299792458.0), mp.mpf(np.pi)
orbits = DefaultOrbits(force_backend="cpu", frame="icrs")
config = TDIConfig("2nd generation", force_backend="cpu")
rng = np.random.default_rng(5)
f0 = np.array([0.6e-3, 1.3e-3, 3.1e-3, 8.0e-3, 20.4e-3])
n, N = f0.size, 24
p = np.column_stack([np.full(n, 1e-22), f0, 1e-18 * (f0 / 1e-3) ** (11 / 3), np.zeros(n), rng.uniform(0, 6, n),
                     np.arccos(rng.uniform(-.9, .9, n)), rng.uniform(0, 3, n), rng.uniform(0, 6, n), rng.uniform(-1, 1, n)])
t = REF + 5e4 + np.sort(rng.uniform(0, 0.9 * YEAR, N))
gen = GBTDIonTheFly(t, YEAR, REF, N / YEAR, n, tdi_config=config, orbits=orbits, force_backend="cpu")
arr = [np.zeros(3 * N * n, complex), np.zeros(3 * N * n), np.zeros(3 * N * n), np.zeros(N * n), p.ravel().copy(), gen.t_arr.flatten().copy()]
gen.wave_gen.run_wave_tdi_wrap(*arr, N, n, 9, 3)
X = arr[0].reshape(n, 3, N)
np.save(out + ".npy", X)
if len(sys.argv) > 2:       # the slow part once
    (t0, dt, _, l0, ldt, _, _, ltt, x, links, rec, em, _) = [np.asarray(a) if np.ndim(a) else a for a in orbits.pycppdetector_args]
    (st, ln, base, comb, sg, ch, nu, _) = [np.asarray(a) if np.ndim(a) else a for a in config.pytdiconfig_args]
    ind = {int(k): i for i, k in enumerate(links)}
    M = lambda v: mp.mpf(float(v))
    def table(a, t, t0, dt, width, pos):
        w = int(mp.floor((t - M(t0)) / M(dt)))
        lo, hi = M(a[w * width + pos]), M(a[(w + 1) * width + pos])
        return (hi - lo) / M(dt) * (t - (M(t0) + M(dt) * w)) + lo
    light = lambda t, k: table(ltt, t, l0, ldt, 6, ind[k])
    place = lambda t, s: [table(x, t, t0, dt, 9, (s - 1) * 3 + c) for c in range(3)]
    dot = lambda a, b: sum(i * j for i, j in zip(a, b))
    truth = np.zeros((n, 3, N), complex)
    for b in range(n):
        A, f, fd, _, ph0, inc, psi, lam, beta = map(M, p[b])
        cb, sb, cl, sl = mp.cos(beta), mp.sin(beta), mp.cos(lam), mp.sin(lam)
        v, u, k = [-sb * cl, -sb * sl, cb], [sl, -cl, mp.mpf(0)], [-cb * cl, -cb * sl, -sb]
        wp = mp.mpc(-(1 + mp.cos(inc) ** 2) * mp.cos(2 * psi), 2 * mp.cos(inc) * mp.sin(2 * psi))
        wc = mp.mpc(-(1 + mp.cos(inc) ** 2) * mp.sin(2 * psi), -2 * mp.cos(inc) * mp.cos(2 * psi))
        def strain(s):
            d = s - M(REF)
            return A * (1 + mp.mpf(2.0 / 3.0) * fd / f * d) * mp.expj(-(-ph0 + 2 * PI * (f * d + fd * d * d / 2)))
        for i in range(N):
            tt, X3 = M(t[i]), [mp.mpc(0)] * 3
            for q in range(nu):
                r = tt - sum(light(tt, int(c)) for c in comb[st[q]:st[q] + ln[q]] if c != -11)
                e = r - light(r, int(base[q])); j = ind[int(base[q])]
                xr, xe = place(r, int(rec[j])), place(e, int(em[j]))
                d = [a - c for a, c in zip(xr, xe)]; norm = mp.sqrt(dot(d, d)); d = [a / norm for a in d]
                un, vn = dot(u, d), dot(v, d)
                X3[int(ch[q])] += M(sg[q]) / (1 - dot(k, d)) * ((un * un - vn * vn) / 2 * wp + un * vn * wc) \
                    * (strain(e - dot(k, xe) * C_INV) - strain(r - dot(k, xr) * C_INV))
            truth[b, :, i] = [complex(z) for z in X3]
    np.save(sys.argv[2], truth)
np.save(out + "_f0.npy", f0)

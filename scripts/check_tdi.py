"""Orbits and responses on the fly for random and for extreme inputs. Saves what one state of the code gives."""
import sys
import numpy as np
import lisatools, gbgpu, bbhx  # noqa: F401,E401
from lisatools.detector import EqualArmlengthOrbits, ESAOrbits
from lisatools.response.tdiconfig import TDIConfig
from lisatools.response.tdionfly import GBTDIonTheFly, SOBBHTDIonTheFly, TDTDIonTheFly

out, YEAR, rng = {}, 365.25 * 86400.0, np.random.default_rng(20270101)
be, keep = lisatools.get_backend("cpu"), []


def tables(kind):
    """Arguments of the C++ orbits. 'grids': light travel times on another grid than the positions, which ends earlier and starts later."""
    a = list((EqualArmlengthOrbits if kind == "equal" else ESAOrbits)(force_backend="cpu").pycppdetector_args)
    N = a[2]
    if kind != "equal":
        N = a[2] = a[5] = min(N, int(0.6 * YEAR / a[1]))          # keep 0.6 years
    if kind == "grids":
        ltt = a[7].reshape(-1, 6)[:N][40::7][:-60]
        a[3], a[4], a[5], a[7] = a[0] + 40 * a[1], 7 * a[1], len(ltt), ltt.ravel()
    for i, n, size in ((6, 18, N), (7, 6, a[5]), (8, 9, N)):     # the code reads one row beyond the end: give it a known one
        x = np.ascontiguousarray(a[i]).ravel()[:n * size]
        keep.append(np.r_[x, x[-n:]]); a[i] = keep[-1][:n * size]
    return a


def times(a, n):
    """Random times in the tables, grid nodes, and times around and beyond every end."""
    lo, hi = a[0], a[0] + (a[2] - 1) * a[1]
    llo, lhi = a[3], a[3] + (a[5] - 1) * a[4]
    e = [x + d for x in (lo, hi, llo, lhi) for d in (-1e5, -60, -25, -1e-6, 0.0, 1e-6, 5, 8.3, 25, 49.9, 100, 499, 700, 1e5)]
    t = np.r_[rng.uniform(max(lo, llo) + 3000, min(hi, lhi) - 3000, n), a[0] + a[1] * rng.integers(100, a[2] - 100, 60), e, np.nan]
    return np.sort(t)


CUSTOM = [{"link": 12, "links_for_delay": [], "sign": 1}, {"link": 21, "links_for_delay": [12, 23, 31, 13, 32, 21, 12], "sign": -1},
          {"link": 23, "links_for_delay": [32, 32], "sign": 1}, {"link": 31, "links_for_delay": [13], "sign": -1}]
LINKS, n_src = np.array([12, 23, 31, 13, 32, 21]), 60
for kind in ("equal", "esa", "grids"):
    a = tables(kind)
    w = be.OrbitsWrap(*a)
    t = times(a, 3000)
    t = t[np.isfinite(t)]
    # the last half grid step beyond a table reads behind its end: not compared
    for link in LINKS:
        q = np.zeros(t.size); w.get_light_travel_time_wrap(q, t, np.full(t.size, link, dtype=np.int32), t.size); out[f"orbit {kind} ltt {link}"] = q
        v = [np.zeros(t.size) for _ in range(3)]; w.get_normal_unit_vec_wrap(*v, t, np.full(t.size, link, dtype=np.int32), t.size); out[f"orbit {kind} n {link}"] = np.array(v)
    for sc in (1, 2, 3):
        v = [np.zeros(t.size) for _ in range(3)]; w.get_pos_wrap(*v, t, np.full(t.size, sc, dtype=np.int32), t.size); out[f"orbit {kind} x {sc}"] = np.array(v)
    out[f"orbit {kind} times"] = t

    def angles(n):
        inc, psi = rng.uniform(0, np.pi, n), rng.uniform(0, np.pi, n)
        lam, beta = rng.uniform(0, 2 * np.pi, n), np.arcsin(rng.uniform(-1, 1, n))
        inc[:5], psi[:5] = [0, np.pi / 2, np.pi, np.pi / 2, 0.3], [0, 0, np.pi / 4, np.pi / 4, np.pi / 2]
        beta[5:8], lam[5:8] = [np.pi / 2, -np.pi / 2, 0], [0, 1, 0]
        return inc, psi, lam, beta

    def run(name, gen, par, N, n, npar, tt):
        c, amp, ph, ref = np.zeros(3 * N * n, complex), np.zeros(3 * N * n), np.zeros(3 * N * n), np.zeros(N * n)
        gen.run_wave_tdi_wrap(c, amp, ph, ref, np.ascontiguousarray(np.array(par).T).ravel().copy(), np.tile(tt, n), N, n, npar, 3)
        for k, x in (("channels", c), ("amplitude", amp), ("phase", ph)):
            out[f"{name} {k}"] = x.reshape(n, 3, N)
        out[f"{name} reference"] = ref.reshape(n, N)

    for g, gen in (("1st", "1st generation"), ("2nd", "2nd generation"), ("own", CUSTOM)):
        cfg = TDIConfig(gen, force_backend="cpu")
        ct = be.TDIConfigWrap(*cfg.pytdiconfig_args)
        tt = times(a, 200); N = tt.size
        # galactic binaries
        inc, psi, lam, beta = angles(n_src)
        f0 = 10 ** rng.uniform(-5, -1, n_src)
        amp = np.full(n_src, 1e-22); amp[10] = 0.0; amp[11] = np.nan; amp[12] = 1e-320; amp[13] = np.inf
        f0[14], f0[15] = 0.0, -3e-3
        fd = rng.choice([-1, 1], n_src) * 10 ** rng.uniform(-20, -12, n_src); fd[16] = np.nan
        gb = gbgpu.get_backend("cpu").GBTDIonTheFlyWrap(w, ct, YEAR, a[0])
        out[f"GB {kind} {g} f0"], out[f"GB {kind} {g} amp"], out[f"GB {kind} {g} times"] = f0.copy(), amp.copy(), tt.copy()
        run(f"GB {kind} {g}", gb, [amp, f0, fd, rng.normal(size=n_src) * 1e-27, rng.uniform(0, 6, n_src), inc, psi, lam, beta], N, n_src, 9, tt)
        # stellar-mass binaries, some merge inside
        inc, psi, lam, beta = angles(n_src)
        sb = bbhx.get_backend("cpu").SOBBHTDIonTheFlyWrap(w, ct, YEAR, a[0])
        m1, m2 = rng.uniform(5, 100, n_src), rng.uniform(5, 100, n_src)
        run(f"SOBBH {kind} {g}", sb, [m1, m2, rng.uniform(-1, 1, n_src), rng.uniform(-1, 1, n_src), rng.uniform(1e8, 1e9, n_src), 10 ** rng.uniform(-2.6, -1.3, n_src),
                                      rng.uniform(0, 6, n_src), inc, psi, lam, beta], N, n_src, 11, tt)
        # amplitude and phase from splines which end inside the window, some with an amplitude of zero over part of it
        inc, psi, lam, beta = angles(n_src)
        ok = np.isfinite(tt)               # a time outside the spline is an error on a CPU: the spline covers all times
        lo, hi = tt[ok].min() - 3000, tt[ok].max() + 3000
        tk = np.linspace(lo, hi, 300)
        A = np.exp(rng.normal(size=(n_src, 1))) * (1 + 0.5 * np.sin(np.linspace(0, 9, 300)[None] * rng.uniform(0, 1, (n_src, 1))))
        A[20:30, 180:] = 0.0; A[30] = 0.0; A[31, 7] = np.nan
        f = 10 ** rng.uniform(-4, -2, (n_src, 1)); P = 2 * np.pi * (f * (tk - lo) + 0.5 * f * rng.normal(size=(n_src, 1)) * 1e-9 * (tk - lo) ** 2)
        orb = (EqualArmlengthOrbits if kind == "equal" else ESAOrbits)(force_backend="cpu")
        sp = TDTDIonTheFly(tt, A, P, 1.0, n_src, n_params=4, tdi_config=cfg, orbits=orb, t_input=tk, force_backend="cpu")
        sp.cpp_orbits = w
        run(f"spline {kind} {g}", sp.wave_gen, [inc, psi, lam, beta], N, n_src, 4, np.where(ok, tt, lo + 4000))
np.savez_compressed(sys.argv[1], **out)
print(len(out), "arrays")

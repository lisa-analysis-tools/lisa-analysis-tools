"""The lookup sums of stellar-mass binaries and EMRIs on random splines and tables; the EMRI response with partners against all harmonics."""
import sys
import numpy as np
from scipy.interpolate import CubicSpline
import lisatools
from lisatools.detector import EqualArmlengthOrbits, ESAOrbits
from lisatools.response.tdiconfig import TDIConfig
from lisatools.response.tdionfly import TDDenseTDIonTheFly

out, rng, be, DAY = {}, np.random.default_rng(5), lisatools.get_backend("cpu"), 86400.0
I = lambda x: np.ascontiguousarray(np.asarray(x, dtype=np.int32)).ravel()  # noqa: E731,E741
spl = lambda x, y: [np.ascontiguousarray(np.concatenate([c, c[..., -1:]], -1)).ravel() for c in (lambda s: (s[3].T, s[2].T, s[1].T, s[0].T))(CubicSpline(x, y.T).c)]  # noqa: E731
layer_dt, layer_df = 3600.0, 1 / 7200.0
for FD, FF in ((1, 121), (11, 121)):
    fg, dfd = np.linspace(-2.5 * layer_df, 3 * layer_df, FF), 2e-10
    cc, cs = rng.normal(size=FD * FF), rng.normal(size=FD * FF)
    tab = (cc, cs, FD, FF, -(FD // 2) * dfd, dfd, fg[0], fg[1] - fg[0], fg[0], fg[-1], 1)
    for nch in (1, 2, 3):
        # stellar-mass
        nr, N, Nta, Nfa, mlo = 30, 80, 300, 50, 4
        x = np.linspace(0, 320 * layer_dt, N)
        f0 = rng.uniform(mlo, mlo + Nfa, nr) * layer_df; f0[0] = (mlo + 7) * layer_df; fd = rng.normal(size=nr) * 4e-10; f0[1] *= -1
        ref = 2 * np.pi * (f0[:, None] * x + 0.5 * fd[:, None] * x ** 2)
        y, r1, r2, r3 = (v.reshape(nr, N) for v in spl(x, ref)); r = [y.ravel().copy(), r1.ravel().copy(), r2.ravel().copy(), r3.ravel().copy()]
        amp = np.exp(rng.normal(size=(nr * nch, 1))) * (1 + 0.2 * rng.normal(size=(nr * nch, N))); amp[3] = 0.0
        ph = rng.normal(size=(nr * nch, 1)) + 0.1 * rng.normal(size=(nr * nch, N)).cumsum(-1)
        A, P = spl(x, amp), spl(x, ph)
        di, ni, tc = I(rng.integers(0, 3, nr)), I(rng.integers(0, 2, nr)), rng.uniform(0.5, 3, nr) * x[-1]
        data = rng.normal(size=3 * nch * Nfa * Nta)
        for full in (0, 1):
            c = rng.normal(size=(2, nch, nch, Nfa, Nta)); c = c + c.transpose(0, 2, 1, 3, 4)
            ic = np.ascontiguousarray(c).ravel() if full else rng.normal(size=2 * nch * Nfa * Nta)
            for mode in (0, 1):
                dh, hh, buf = np.zeros(nr), np.zeros(nr), np.zeros(3 * nch * Nfa * Nta)
                cnt, dead = np.zeros(2, np.uint64), np.zeros(nr, np.int32)
                be.sobbh_lookup(mode, dh, hh, buf, cnt, dead, data, ic, full, di, ni, rng.normal(size=nr) * 0 + np.linspace(-1, 1, nr), 3, 2, nr, nch, N,
                                np.ascontiguousarray(np.tile(x, nr * nch)), *A, *P, *r, tc, 5, 300, 0.0, layer_dt, layer_df, mlo, Nfa, 0, Nta, 2, *tab, tab[4], -tab[4])
                k = f"sobbh FD{FD} nch{nch} full{full} "
                if mode == 0: out[k + "dh"], out[k + "hh"] = dh[:, None], hh[:, None]
                else: out[k + "fill"] = buf.reshape(3, -1)
                out[k + f"counts {mode}"] = cnt.astype(float)
        # EMRI
        nt, K, S = 2, 40, 24
        tk = np.sort(rng.uniform(0, 320 * layer_dt, (nt, K)), -1); tk[:, 0] = 0; nk = I([K, K - 6]); tk[1, K - 6:] = tk[1, K - 7]
        pc = rng.normal(size=(nt, K - 1, 3, 8)) * 1e-2
        for b in range(nt):
            om = np.array([2e-3, 1.5e-3, 1e-3]) * 2 * np.pi
            val = om * tk[b][:, None] + 1e-10 * tk[b][:, None] ** 2
            pc[b, :, :, 0] = val[:-1]; pc[b, :, :, 1] = np.diff(val, axis=0)
        mkn = rng.integers(-4, 5, (S, 3)); st = I(np.repeat([0, 1], S // 2)); n_stop = I(rng.integers(100, 301, S))
        xs = np.linspace(0, 320 * layer_dt, N)
        amp = np.exp(rng.normal(size=(S * nch, 1))) * (1 + 0.2 * rng.normal(size=(S * nch, N))); ph = 0.1 * rng.normal(size=(S * nch, N)).cumsum(-1)
        for carrier in (0, 1):
            o, cnt = np.zeros(2 * nch * 40 * 300), np.zeros(2, np.uint64)
            extra = np.zeros_like(ph) if carrier else 2 * np.pi * rng.uniform(1e-3, 6e-3, (S * nch, 1)) * xs
            be.wdm_lookup_sum(o, 2, cnt, carrier, nt, K, tk.ravel().copy(), nk, pc.ravel().copy(), S, st, st, I(mkn), n_stop, N, nch, np.tile(xs, S * nch),
                              *spl(xs, amp), *spl(xs, ph + extra), 0, 300, 0.0, layer_dt, layer_df, 60, 300, 2, 42, 2, 1e-9, 1e-4, *tab)
            out[f"emri lookup FD{FD} nch{nch} carrier{carrier}"] = o.reshape(2 * nch, -1); out[f"emri lookup FD{FD} nch{nch} carrier{carrier} counts"] = cnt.astype(float)

# the response: partners against every harmonic; two templates of different length, lone harmonics, ending inside the window
import inspect
has = "partners" in inspect.signature(TDDenseTDIonTheFly.__init__).parameters
for kind, cls in (("equal", EqualArmlengthOrbits), ("esa", ESAOrbits)):
    orb = cls(force_backend="cpu"); T0 = orb.pycppdetector_args[0] + 100 * DAY
    for gen in ("1st generation", "2nd generation"):
        K, n_half = 30, 20
        t_k = np.stack([np.sort(rng.uniform(0, 60 * DAY, K)), np.sort(rng.uniform(0, 30 * DAY, K))]); t_k[:, 0] = 0; nk = np.array([K, K - 8]); t_k[1, K - 8:] = t_k[1, K - 9]
        C = rng.normal(size=(2, K - 1, 3, 8)) * 0.1
        for b in range(2):
            val = np.array([2e-3, 1.5e-3, 1e-3]) * 2 * np.pi * t_k[b][:, None]
            C[b, :, :, 0] = val[:-1]; C[b, :, :, 1] = np.diff(val, axis=0)
        mk, re, im, off, par, rat = [], [], [], [0], [], []
        for b in range(2):
            n_l = 5 + b; S = 2 * n_half + n_l
            m = np.c_[rng.integers(0, 11, n_half + n_l), rng.integers(-3, 4, n_half + n_l), rng.integers(-9, 30, n_half + n_l)]
            c = (rng.normal(size=(n_half + n_l, K - 1, 4)) + 1j * rng.normal(size=(n_half + n_l, K - 1, 4))) / DAY ** np.arange(4) * 10.0 ** rng.uniform(-3, 3, (n_half + n_l, 1, 1))
            q = (rng.normal(size=n_half) + 1j * rng.normal(size=n_half)) * 10.0 ** rng.uniform(-30, 30, n_half); q[3] = 0
            c[:n_half] /= np.sqrt(np.abs(q) + (q == 0))[:, None, None]
            mk += [m, -m[:n_half]]; full = np.r_[c, q[:, None, None] * c[:n_half].conj()]; re.append(full.real); im.append(full.imag)
            par.append(np.r_[off[-1] + n_half + n_l + np.arange(n_half), np.full(n_l, -1), np.full(n_half, -2)]); rat.append(np.r_[q, np.zeros(n_l + n_half)])
            off.append(off[-1] + S)
        t = T0 + np.stack([np.linspace(-0.01, 65, 250), np.linspace(1, 31, 250)]) * DAY
        t[1, 100:200] = T0 + t_k[1, -1] + np.linspace(-600, 100, 100)
        angles = np.array([[0.3, 1.0, 0.4, 0.2], [2.9, 0.1, 4.0, -1.2]])
        kw = dict(amp_factor=0.5, tdi_config=TDIConfig(gen, force_backend="cpu"), orbits=orb, force_backend="cpu")
        args = (t, np.array(off), np.concatenate(mk), T0 + t_k, nk, C, np.concatenate(re), np.concatenate(im))
        for name, use in (("every harmonic", False), ("partners", True)):
            d = TDDenseTDIonTheFly(*args, **kw, **(dict(partners=(np.concatenate(par), np.concatenate(rat))) if use and has else {}))
            k = f"emri response {kind} {gen[0]} {name} "
            out[k + "channels"] = d.channels(angles)
            for taper in (0.0, 120.0, 86400.0):
                out[k + f"summed {taper:.0f}"] = d.channels(angles, sum_subs=True, stop_taper=taper)
            o = d(angles, return_spline=False)
            out[k + "complex"] = o.tdi_amp * np.exp(-1j * (o.tdi_phase + o.phase_ref[:, None]))
            out[k + "amplitude"], out[k + "phase"], out[k + "reference"] = o.tdi_amp, o.tdi_phase, o.phase_ref
np.savez_compressed(sys.argv[1], **out)
print(len(out), "arrays")

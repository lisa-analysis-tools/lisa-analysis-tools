"""The likelihood kernels of the galactic binaries on random stashes, for every layout and mode."""
import itertools
import os
import sys
import numpy as np
import lisatools, gbgpu  # noqa: F401,E401
from lisatools.detector import EqualArmlengthOrbits, ESAOrbits
from lisatools.response.tdiconfig import TDIConfig

out, rng, YEAR = {}, np.random.default_rng(99), 365.25 * 86400.0
be, gb = lisatools.get_backend("cpu"), gbgpu.get_backend("cpu")
G = gb.GBComputationGroupWrap()
C = lambda *s: (rng.normal(size=s) + 1j * rng.normal(size=s)).ravel()  # noqa: E731
I = lambda x: np.ascontiguousarray(np.asarray(x, dtype=np.int32)).ravel()  # noqa: E731,E741


def params(n, f_lo, f_hi):
    p = np.zeros((n, 9))
    p[:, 0] = 1e-22 * np.exp(rng.normal(size=n)); p[:, 1] = rng.uniform(f_lo, f_hi, n); p[:, 2] = rng.normal(size=n) * 1e-16
    p[:, 4] = rng.uniform(0, 6.28, n); p[:, 5] = np.arccos(rng.uniform(-1, 1, n)); p[:, 6] = rng.uniform(0, 3.14, n)
    p[:, 7] = rng.uniform(0, 6.28, n); p[:, 8] = np.arcsin(rng.uniform(-1, 1, n))
    p[0, 5], p[0, 6] = np.pi / 2, 0.0
    p[1, 8] = np.pi / 2
    return p


n_bin, R, keep = 24, {}, []
for kind, gen in (("equal", "1st generation"), ("esa", "2nd generation")):
    orb = (EqualArmlengthOrbits if kind == "equal" else ESAOrbits)(force_backend="cpu")
    a = list(orb.pycppdetector_args)
    for i, n in ((6, 18), (7, 6), (8, 9)):                  # the code reads one row beyond the end: give it a known one
        x = np.ascontiguousarray(a[i]).ravel(); keep.append(np.r_[x, x[-n:]]); a[i] = keep[-1][:x.size]
    cfg = TDIConfig(gen, force_backend="cpu")       # (the wrappers keep pointers only)
    w, ct = be.OrbitsWrap(*a), be.TDIConfigWrap(*cfg.pytdiconfig_args)
    t0 = a[0] + 0.3 * YEAR
    tof = gb.GBTDIonTheFlyWrap(w, ct, YEAR, t0)
    for geo, (Nf, Nt, dt, stride, lo, Nfa, W) in {"A": (180, 2160, 20.0, 15, 3, 60, 12), "B": (360, 1536, 10.0, 8, 3, 40, 40), "late": (180, 2160, 20.0, 9, 10, 30, 7)}.items():
        layer_df, layer_dt, T, NtL = 1 / (2 * Nf * dt), Nf * dt, Nf * Nt * dt, Nt // stride
        ind_min_t = 60; Nta = Nt - 2 * ind_min_t
        nsl = np.arange(0, Nta, stride, dtype=np.int32) + stride // 2; nsl = nsl[nsl < Nta]; Ns = len(nsl)
        nd, nch = 3, 3
        t_start = a[0] + (a[2] - 1) * a[1] - T / 2 + 1234.5 if geo == "late" and kind == "esa" else t0       # half beyond the orbits
        if os.environ.get("PERTURB"): t_start = np.nextafter(t_start, np.inf)
        # references in the middle of their windows, candidates around; some rows at the edges of the band, one far outside
        wlo = I(rng.integers(0, Nfa - W + 1, nd))
        ref = params(nd, 0, 1); ref[:, 1] = (lo + wlo + W / 2 + rng.uniform(-2, 2, nd)) * layer_df
        di = I(rng.integers(0, nd, n_bin))
        cand = params(n_bin, 0, 1); cand[:, 1] = ref[di, 1] + rng.normal(size=n_bin) * 3e-8
        cand[2, 1] = (lo + 0.2) * layer_df; cand[3, 1] = (lo + Nfa - 0.6) * layer_df; cand[4, 1] = (lo + Nfa + 30) * layer_df; cand[5, 0] = 0.0; cand[6, 2] = np.nan
        nw = (Ns + 63) // 64
        mask = rng.integers(0, 2**63, (nd, nch, W, nw), dtype=np.uint64) | rng.integers(0, 2**63, (nd, nch, W, nw), dtype=np.uint64)
        mask = np.ascontiguousarray(mask).ravel()
        A0, A1 = C(nd, nch, W, Ns), C(nd, nch, W, Ns) * 0.1
        full = [C(nd, 9, W, Ns) for _ in range(4)]
        diag = [C(nd, 3, W, Ns) for _ in range(4)]
        for n_nodes, n_knots, band in ((64, 128, 16), (33, 64, 0), (16, 40, 8)):
            bw = rng.normal(size=(Ns, band)).ravel() if band else np.zeros(1)
            bj = I(np.linspace(-3, n_knots - band + 3, Ns)) if band else np.zeros(1, np.int32)
            geom = dict(a=(nparams := 9, 1, 2, Nf, Nt, Nfa, W, Nta, NtL, Ns, stride, ind_min_t, lo))
            for m_half, proj in ((2, 1), (0, 0), (8, 1)):
                tail = lambda tdi: (n_bin, nd, None, n_knots, *geom["a"], m_half, layer_df, dt, T, t_start, nch, tdi, proj)  # noqa: E731
                head = lambda B: (mask, A0, A1, *B, nsl, bw, bj, band, cand.ravel().copy(), ref.ravel().copy(), di, wlo)  # noqa: E731
                for name, tdi, code, mode, B in (("polar XYZ", 0, n_nodes, 1, full), ("polar AET", 1, n_nodes, 2, diag), ("re/im XYZ", 0, -n_nodes, 1, full),
                                                 ("carrier XYZ", 0, -1048576 - n_nodes, 1, full), ("carrier AET", 1, -1048576 - n_nodes, 2, diag),
                                                 ("collapsed", 0, -1048576 - n_nodes, 1 | 4, diag), ("collapsed flat", 0, -1048576 - n_nodes, 2 | 4, diag),
                                                 ("sym", 0, -1048576 - n_nodes, 1 | 8, full), ("sym flat", 0, -1048576 - n_nodes, 2 | 8, full)):
                    dh, hh, im = np.zeros(n_bin), np.zeros(n_bin), np.zeros(n_bin)
                    t = list(tail(tdi)); t[2] = code
                    G.gb_signal_het_v5_get_ll(tof, dh, hh, *head(B), *t, mode, im)
                    k = f"{kind} {geo} {n_nodes} m{m_half} {name}"
                    out["step " + k + " dh"], out["step " + k + " hh"], out["step " + k + " im"] = dh[:, None], hh[:, None], im[:, None]
                for name, tdi, mode, B in (("polar XYZ", 0, 0, full), ("polar XYZ 4", 0, 1, full), ("polar AET", 1, 0, diag), ("carrier XYZ", 0, 4, full), ("carrier XYZ 4", 0, 5, full),
                                           ("carrier AET", 1, 4, diag), ("sym", 0, 12, full), ("sym 4", 0, 13, full)):
                    N, M = np.zeros(4 * n_bin), np.zeros(10 * n_bin)
                    t = list(tail(tdi)); t[2] = n_nodes
                    G.gb_signal_het_fstat_get_ll(tof, N, M, *head(B), *t, mode)
                    k = f"{kind} {geo} {n_nodes} m{m_half} {name}"
                    out["F " + k + " N"], out["F " + k + " M"] = N.reshape(n_bin, 4), M.reshape(n_bin, 10)
        # references: both producers
        win, dwin = rng.normal(size=Nt), rng.normal(size=Nt)
        win[:5] = 0.0
        for N_fd, alpha in ((1024, 0.01), (256, 0.0)):
            s0, d0 = np.zeros(nd * nch * W * Ns, complex), np.zeros(nd * nch * W * Nta, complex)
            args = (nsl, wlo, ref.ravel().copy(), nd, 9, 1, 2, Nf, Nt, W, Nta, NtL, Ns, stride, ind_min_t, lo, layer_df, dt, T, t_start, nch, N_fd, alpha, 64)
            G.gb_signal_het_make_reference(tof, s0, d0, win, *args)
            out[f"reference {kind} {geo} {N_fd} sparse"], out[f"reference {kind} {geo} {N_fd} dense"] = s0.reshape(nd * nch * W, Ns), d0.reshape(nd * nch * W, Nta)
            s0, d0, d1 = np.zeros(nd * W * Ns, complex), np.zeros(nd * W * Nta, complex), np.zeros(nd * W * Nta, complex)
            G.gb_signal_het_make_reference_carrier(tof, s0, d0, d1, win, dwin, *args)
            out[f"reference {kind} {geo} {N_fd} carrier"], out[f"reference {kind} {geo} {N_fd} carrier c1"] = d0.reshape(nd * W, Nta), d1.reshape(nd * W, Nta)
        # lookup table likelihood with a random smooth table, at the cell borders as well
        from scipy.ndimage import spline_filter
        for FD, FF in ((1, 161), (9, 161)):
            fgrid, dfd = np.linspace(-2 * layer_df, 2 * layer_df, FF), 4e-17
            smooth = np.exp(-(fgrid / layer_df) ** 2)[None] * (1 + 0.3 * np.cos(np.arange(FD))[:, None])
            cc = np.ascontiguousarray(spline_filter(smooth, mode="mirror") if FD > 1 else spline_filter(smooth[0], mode="mirror")[None]).ravel()
            cs = np.ascontiguousarray(0.5 * cc[::-1])
            tab = lambda: (cc, cs, FD, FF, -(FD // 2) * dfd, dfd, fgrid[0], fgrid[1] - fgrid[0], fgrid[0], fgrid[-1], 1, -(FD // 2) * dfd if FD > 1 else -1.0, (FD // 2) * dfd if FD > 1 else 1.0)  # noqa: E731
            q = params(n_bin, lo * layer_df, (lo + Nfa) * layer_df); q[:, 2] *= 0.5
            q[2, 1] = (lo + 3) * layer_df; q[3, 1] = (lo + 0.01) * layer_df; q[4, 1] = (lo + Nfa + 9) * layer_df; q[5, 0] = 0.0; q[6, 1] = np.nan
            data = rng.normal(size=nd * nch * Nfa * Nta); ic = rng.normal(size=(nd, 3, 3, Nfa, Nta)); ic = np.ascontiguousarray(ic + ic.transpose(0, 2, 1, 3, 4)).ravel()
            none = np.zeros(0, np.int32)
            nn = 64; tn0 = t_start + ind_min_t * layer_dt - 2 * layer_dt; dtn = (Nta + 4) * layer_dt / (nn - 1)
            for coarse, L, k1 in itertools.product((0, 1), (1, 2), (0, 1)):
                grid = (n_bin, 9, 3, nn, tn0, dtn, t_start, layer_dt, layer_df, ind_min_t, Nta, lo, lo + Nfa - 1, L)
                dh, hh, im = np.zeros(n_bin), np.zeros(n_bin), np.zeros(n_bin)
                G.gb_lookup_get_ll(tof, dh, hh, im, q.ravel().copy(), di, di, data, ic, none, none, Nfa, Nfa, nd, nd, *grid, k1, coarse, *tab())
                k = f"lookup {kind} {geo} FD{FD} L{L} k{k1} c{coarse}"
                out[k + " dh"], out[k + " hh"], out[k + " im"] = dh[:, None], hh[:, None], im[:, None]
                f = np.zeros(n_bin * nch * Nfa * Nta)
                G.gb_lookup_fill(tof, f, np.linspace(-1, 1, n_bin), q.ravel().copy(), I(np.arange(n_bin)), none, Nfa, n_bin, *grid, k1, coarse, *tab())
                f = f.reshape(n_bin, -1)          # the first row as it is, and 6 random projections of every row
                if f.shape[1] not in R: R[f.shape[1]] = np.random.default_rng(3).normal(size=(f.shape[1], 6))
                out[k + " fill"], out[k + " fill, projected"] = f[:1], f @ R[f.shape[1]]
                if k1 == 0:
                    c0, c1 = np.zeros(nd * W * Nta, complex), np.zeros(nd * W * Nta, complex)
                    G.gb_lookup_carrier_ref(tof, c0, c1, ref.ravel().copy(), wlo, W, nd, 9, 3, nn, tn0, dtn, t_start, layer_dt, layer_df, ind_min_t, Nta, lo, lo + Nfa - 1, L, coarse, *tab())
                    out[k + " carrier"], out[k + " carrier c1"] = c0.reshape(nd, -1), c1.reshape(nd, -1)
np.savez_compressed(sys.argv[1], **out)
print(len(out), "arrays")

"""SPIKE (throwaway): a proposal's segment spectrum from the REFERENCE's spectrum and the ratio.

In one STFT segment (centre t_m, tau = t - t_m, window w) harmonic s of a proposal is the
reference's times a ratio, x_s = R_s x0_s with R_s = rho_s exp(-i delta_s). Write the ratio's
phase as its value and slope at the centre plus a small remainder:

    R_s(tau) ~= exp(-i (d0 + 2 pi nu tau)) (c0 + c1 tau + c2 tau^2)
    nu = delta'(0) / 2 pi,   c0 = rho(0),   c1 = rho'(0),   c2 = rho''(0) / 2 - i rho(0) delta''(0) / 2

Then the windowed transform is made of quantities of the reference alone:

    FT[w x_s](f) ~= exp(-i d0) sum_p c_p M_sp(f + nu)
    M_sp(f) = FT[w tau^p x0_s](f) = (i / 2 pi)^p d^p M_s0 / df^p

i.e. the reference's spectrum of that harmonic SHIFTED by the frequency offset nu, scaled, plus
corrections that are frequency derivatives of the same spectrum. Nothing here needs the reference
to be a linear chirp: M_s0 is whatever its spectrum is (one FFT per reference).

This script checks that on real segments, at the source level (no response), against the exact
windowed FFT of the proposal's sum of harmonics. The M_sp are tabulated on a frequency grid
``--oversample`` times finer than the bins and read at f + nu by cubic interpolation. rho and
delta enter through their values at the segment's ends and centre only (3 numbers each).

Models compared (relative L2 error of the segment spectrum of the sum of harmonics):

    const      R ~ R(0)                                   (no shift)
    lin        R ~ R(0) + R'(0) tau                       (no shift, complex R)
    quad       complex quadratic through the 3 points     (no shift)
    shift      exp(-i (d0 + 2 pi nu tau)) c0
    shift+1    ... (c0 + c1 tau)
    shift+2    ... (c0 + c1 tau + c2 tau^2)

    FEW_FILE_ALLOW_DOWNLOAD=0 FEW_FILE_EXTRA_PATHS=... .venv/bin/python scripts/emri/ratio_spectrum_spike.py
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_sparse_stft_vs_dense as cmp  # noqa: E402
import harmonic_ratio_spike as hr  # noqa: E402

DAY = 86400.0
MODELS = ("const", "lin", "quad", "shift", "shift+1", "shift+2")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--preset", choices=sorted(cmp.PRESETS), default="plunging")
    p.add_argument("--days", type=float, default=None)
    p.add_argument("--p0", type=float, default=None)
    p.add_argument("--eps", type=float, default=1e-3)
    p.add_argument("--snr", type=float, default=50.0)
    p.add_argument("--dt", type=float, default=10.0, help="sample spacing of the segment [s]")
    p.add_argument("--stft-dt", type=float, default=21600.0, help="segment length [s]")
    p.add_argument("--tukey-alpha", type=float, default=0.5)
    p.add_argument("--oversample", type=int, default=32)
    p.add_argument("--scales", type=float, nargs="+", default=[1, 10, 100])
    p.add_argument("--before-end-days", type=float, nargs="+", default=[30, 10, 3, 1.5, 1.0, 0.5, 0.25],
                   help="segments ending this long before the end of the reference signal")
    p.add_argument("--dt-fine", type=float, default=120.0)
    p.add_argument("--seed", type=int, default=1)
    return p.parse_args()


def table_at(M, q):
    """Cubic (4-point Lagrange) read of the periodic tables ``M`` (S, L) at fractional index ``q`` (S, nf)."""
    L = M.shape[1]
    i = np.floor(q).astype(np.int64)
    x = q - i
    out = np.zeros(q.shape, dtype=complex)
    for off, wgt in ((-1, -x * (x - 1) * (x - 2) / 6.0), (0, (x + 1) * (x - 1) * (x - 2) / 2.0),
                     (1, -(x + 1) * x * (x - 2) / 2.0), (2, (x + 1) * x * (x - 1) / 6.0)):
        out += wgt * np.take_along_axis(M, (i + off) % L, axis=1)
    return out


def components(src, t):
    """(n, S) complex harmonics c_s(t) exp(-i mkn_s . Phi(t))."""
    return src.amplitudes(t) * np.exp(-1j * (src.phases(t) @ src.mkn.T))


def main():
    args = parse_args()
    from lisatools.utils.utility import tukey

    args.outdir, args.no_plot, args.tols = None, True, [1e-3]
    su = hr.Setup(args)
    names = list(cmp.PARAM_NAMES)
    theta0 = np.array([su.params[n] for n in names], dtype=float)
    modes = su.modes_of(theta0, args.eps)
    ref = hr.Source(su, theta0, modes)
    S = ref.mkn.shape[0]
    nper = int(round(args.stft_dt / args.dt))
    T = nper * args.dt
    L = args.oversample * nper
    w = np.asarray(tukey(nper, alpha=args.tukey_alpha, xp=np))
    j0 = 0.5 * (nper - 1)
    tau = (np.arange(nper) - j0) * args.dt
    kq = np.arange(nper)[None, :] * float(args.oversample)                      # native bins on the table
    print(f"preset {args.preset}: {S} harmonics, signal ends at {ref.t_end / DAY:.3f} d; segment {T / 3600:g} h, "
          f"{nper} samples, Tukey {args.tukey_alpha:g}; tables {args.oversample}x finer than the bins")

    def proposal(theta):
        try:
            src = hr.Source(su, theta, modes)
        except Exception as exc:
            return None, type(exc).__name__
        return (src, "") if np.array_equal(src.mkn, ref.mkn) else (None, "harmonic list differs")

    def dist(src):
        t = np.arange(ref.t_k[0], min(src.t_end, ref.t_end), args.dt_fine)
        rho, delta, _ = hr.ratio(src, ref, t)
        return np.sqrt(hr.distance2(rho, delta, np.abs(ref.amplitudes(t)) ** 2, args.snr))

    # the step of each intrinsic parameter with d = 1
    sigma = {}
    for n in ("m1", "m2", "a", "p0", "e0"):
        i = names.index(n)
        step = 1e-7 * max(abs(theta0[i]), 1.0)
        for _ in range(4):
            th = theta0.copy()
            th[i] += step
            src, _ = proposal(th)
            d = dist(src) if src is not None else 1e9
            if 0.1 < d < 1.0:
                break
            step *= 0.3 / max(d, 1e-9)
        sigma[n] = step / d
    rng = np.random.default_rng(args.seed)
    mix = rng.normal(size=5) / np.sqrt(5.0)
    directions = [(n, {n: sigma[n]}) for n in sigma] + [("all 5 mixed", {n: sigma[n] * mix[j] for j, n in enumerate(sigma)})]

    # reference tables per segment
    seg_starts = [ref.t_end - b * DAY - T for b in args.before_end_days]
    tables = {}
    for b, ta in zip(args.before_end_days, seg_starts):
        t = ta + np.arange(nper) * args.dt
        x0 = components(ref, t)                                                 # (n, S)
        M = [np.fft.fft((w * tau ** p)[:, None] * x0, n=L, axis=0).T.copy() for p in range(3)]   # 3 x (S, L)
        strong = np.abs(ref.amplitudes(t[nper // 2:nper // 2 + 1]))[0]
        tables[b] = (t, M, strong >= hr.STRONG * strong.max())

    print(f"\n{'direction':>12s} {'scale':>6s} {'d':>7s} {'ends before':>11s} {'max |nu T|':>10s} {'curv':>8s} | "
          + " ".join(f"{m:>8s}" for m in MODELS))
    print(f"{'':>12s} {'':>6s} {'':>7s} {'plunge [d]':>11s} {'[bins]':>10s} {'[rad]':>8s} |")
    for label, step in directions:
        for s in args.scales:
            th = theta0.copy()
            for n, v in step.items():
                th[names.index(n)] += s * v
            src, why = proposal(th)
            if src is None:
                print(f"{label:>12s} {s:6g}  -- {why}")
                continue
            d = dist(src)
            for b in args.before_end_days:
                t, M, strong = tables[b]
                if t[-1] > src.t_end:
                    print(f"{label:>12s} {s:6g} {d:7.2f} {b:11.2f}  -- the proposal ends inside this segment")
                    continue
                exact = np.fft.fft(w * components(src, t).sum(axis=1))
                # the ratio at the segment's ends and centre
                t3 = np.array([t[0] - 0.5 * args.dt, t[0] + j0 * args.dt, t[-1] + 0.5 * args.dt])
                rho, delta, _ = hr.ratio(src, ref, t3)
                rho, delta = np.nan_to_num(rho, nan=1.0, posinf=1.0), np.nan_to_num(delta)
                half = 0.5 * (t3[2] - t3[0])

                def quad(v):                                                    # v (3, S) -> q0, q1, q2 of q0 + q1 tau + q2 tau^2
                    return v[1], (v[2] - v[0]) / (2 * half), (v[2] + v[0] - 2 * v[1]) / (2 * half ** 2)

                r0, r1, r2 = quad(rho)
                d0, d1, d2 = quad(delta)
                R0, R1, R2 = quad(rho * np.exp(-1j * delta))
                nu = d1 / (2 * np.pi)
                Ms = [table_at(Mp, kq + (nu * L * args.dt)[:, None]) for Mp in M]       # 3 x (S, nper), at f + nu
                ph = (np.exp(-1j * d0) * np.exp(2j * np.pi * nu * j0 * args.dt))[:, None]
                c0, c1, c2 = r0[:, None], r1[:, None], (r2 - 1j * r0 * d2)[:, None]
                M0, M1, M2 = (Mp[:, ::args.oversample] for Mp in M)                     # native bins, no shift
                model = {
                    "const": (R0[:, None] * M0).sum(axis=0),
                    "lin": (R0[:, None] * M0 + R1[:, None] * M1).sum(axis=0),
                    "quad": (R0[:, None] * M0 + R1[:, None] * M1 + R2[:, None] * M2).sum(axis=0),
                    "shift": (ph * c0 * Ms[0]).sum(axis=0),
                    "shift+1": (ph * (c0 * Ms[0] + c1 * Ms[1])).sum(axis=0),
                    "shift+2": (ph * (c0 * Ms[0] + c1 * Ms[1] + c2 * Ms[2])).sum(axis=0),
                }
                norm = np.linalg.norm(exact)
                err = [np.linalg.norm(model[m] - exact) / norm for m in MODELS]
                print(f"{label:>12s} {s:6g} {d:7.2f} {b:11.2f} {np.abs(nu[strong]).max() * T:10.3f} "
                      f"{np.abs(d2[strong]).max() * half ** 2:8.1e} | " + " ".join(f"{e:8.1e}" for e in err))


if __name__ == "__main__":
    main()

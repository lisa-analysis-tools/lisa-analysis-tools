"""SPIKE (throwaway): a proposal's STFT template from tables of the REFERENCE, at the TDI level.

The check of ``ratio_spectrum_spike.py`` after the response, on the trunk's track source. Per
harmonic c and TDI channel X the package gives a signed amplitude ``a``, a residual phase ``r``
(both splined on the sparse response grid) and the exact carrier ``Phi``; the signal of (c, X)
is ``a cos(Phi + r)``. After the response an amplitude crosses zero, so no amplitude ratio is
formed: the reference supplies only its PHASE, and the proposal enters through its complex
envelope relative to that phase,

    zeta_cX(tau) = (a / 2) exp(i s ((Phi - Phi0) + (r - r0))),     zeta0_cX = a0 / 2      (s: sign of the carrier rate)

In a segment (tau from its centre, window w), with ``zeta - zeta0`` a quadratic through its
values at the segment's two ends and centre,

    dh[X, k] = h - h0 ~= sum_c sum_p q_p[c, X] M_p[c, X, k],      M_p = FT[w tau^p exp(i s (Phi0 + r0))]

The tables ``M_p`` are of the reference alone (one FFT per reference, here over the full band).
The reference template ``h0`` itself is the exact fill, computed once; a proposal's template is
``h0 + dh`` and goes to the usual inner products.

Measured against the EXACT-fill template of every proposal (production response), noise-weighted
(A, E, T weights of the comparison script), SNR 50:

* ``rel dh``: sqrt(<delta|delta> / <dh|dh>), delta = dh(tables) - dh(exact);
* the three parts of the error of ``logL - logL0 = <d - h0|dh> - <dh|dh> / 2``: the quadratic
  term, the linear term for the signal part of the data (an injection about one step from the
  reference), and the standard deviation of the linear term over noise, sqrt(<delta|delta>).

One step of a parameter: ``<dh|dh> = 1``. "tail exact": the last ``--tail`` covered segments
before the reference's tracks end are left out (they would stay exact).

    FEW_FILE_ALLOW_DOWNLOAD=0 FEW_FILE_EXTRA_PATHS=... .venv/bin/python scripts/emri/ratio_spectrum_tdi_spike.py
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_sparse_stft_vs_dense as cmp  # noqa: E402
import het_inner_products_spike as hs  # noqa: E402

SCAN = ("m1", "m2", "a", "p0", "e0", "dist", "qK", "phiK", "Phi_phi0", "Phi_r0", "ra", "dec")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--preset", choices=sorted(cmp.PRESETS), default="plunging")
    p.add_argument("--days", type=float, default=None)
    p.add_argument("--eps", type=float, default=1e-3)
    p.add_argument("--snr", type=float, default=50.0)
    p.add_argument("--stft-dt", type=float, default=21600.0)
    p.add_argument("--cubic-tol", type=float, default=0.03)
    p.add_argument("--n-side", type=int, default=30)
    p.add_argument("--sparse-dt", type=float, default=43200.0)
    p.add_argument("--tdi-fallback", action="store_true")
    p.add_argument("--scales", type=float, nargs="+", default=[1, 10])
    p.add_argument("--num-random", type=int, default=3)
    p.add_argument("--tail", type=int, default=2)
    p.add_argument("--seed", type=int, default=1)
    return p.parse_args()


def envelope(source, t):
    """``a (C, nch, M)``, ``r (C, nch, M)``, carrier ``(C, M)`` of a one-template track source."""
    out = source._outs[0]
    return tuple(hs.host(v) for v in out.eval_spline_vals(out.xp.asarray(t)))


def exact_segments(su, source, segs, block=24):
    """(3, len(segs), NF): window + FFT of the exact channel series on the segments ``segs``."""
    offs = np.arange(su.nper) * su.dt
    nf = su.acc.num_freqs
    out = np.zeros((3, len(segs), nf), dtype=complex)
    for i0 in range(0, len(segs), block):
        blk = segs[i0:i0 + block]
        tt = (su.seg_start[blk][:, None] + offs[None, :]).reshape(-1)
        x = hs.host(source.td_channels(0, su.wf.xp.asarray(tt))).reshape(3, len(blk), su.nper)
        out[:, i0:i0 + len(blk)] = su.dt * np.fft.rfft(x * su.window, axis=-1)[..., su.bin_lo:su.bin_lo + nf]
    return out


def quad_fit(v, half):
    """``v`` (..., 3) at tau = -half, 0, +half -> (q0, q1, q2) of q0 + q1 tau + q2 tau^2."""
    return np.stack([v[..., 1], (v[..., 2] - v[..., 0]) / (2 * half), (v[..., 2] + v[..., 0] - 2 * v[..., 1]) / (2 * half ** 2)])


def main():
    args = parse_args()
    tic = time.perf_counter()
    su = hs.Setup(args)
    names = list(cmp.PARAM_NAMES)
    theta0 = np.array([su.params[n] for n in names], dtype=float)
    modes = su.modes_of(theta0, args.eps)
    ref = su.evaluate(theta0, modes, fill=True)
    snr0 = np.sqrt(su.inner_seg(ref["h"], ref["h"]).sum())
    theta0[names.index("dist")] *= snr0 / args.snr
    ref = su.evaluate(theta0, modes, fill=True)
    src0 = ref["source"]
    C = src0._outs[0].num_sub
    het = np.flatnonzero(ref["cover"] & (ref["mode"] > 0))
    NT, nf, half = het.size, su.acc.num_freqs, 0.5 * su.T
    print(f"preset {args.preset}: {su.num_seg} segments of {su.T / 3600:g} h, {nf} bins; {len(modes)} FEW modes, {C} "
          f"harmonics x 3 channels; SNR {np.sqrt(su.inner_seg(ref['h'], ref['h']).sum()):.1f}; segments covered by the "
          f"reference's tracks: {NT} (today: {int((ref['mode'][het] == 1).sum())} tracks, "
          f"{int((ref['mode'][het] == 2).sum())} exact fill); setup {time.perf_counter() - tic:.0f} s")

    tic = time.perf_counter()
    h0 = exact_segments(su, src0, het)
    t_exact = time.perf_counter() - tic
    snr2_seg = su.inner_seg(h0, h0)
    print(f"exact fill of those segments: {t_exact:.2f} s; they hold SNR^2 {snr2_seg.sum():.1f}, the last {args.tail}: "
          f"{snr2_seg[-args.tail:].sum():.1f}")

    # the three node times per segment, the reference's envelope there and the sign of its carrier rate
    t3 = (su.seg_start[het][:, None] + np.array([0.0, half, su.T])[None, :]).reshape(-1)
    a0, r0, car0 = envelope(src0, t3)
    sgn = np.where(car0.reshape(C, NT, 3)[..., 2] < car0.reshape(C, NT, 3)[..., 0], -1.0, 1.0)      # (C, NT)
    s3 = np.repeat(sgn, 3, axis=1)[:, None, :]
    q_ref = quad_fit((0.5 * a0).reshape(C, 3, NT, 3), half)                                          # (3, C, nch, NT)

    def coeffs(src, single_phase=False):
        """Coefficients of ``zeta - zeta0``. ``single_phase``: the carriers are rounded to single
        precision BEFORE their difference is taken (the wrong place to drop to single)."""
        a, r, car = envelope(src, t3)
        if single_phase:
            dcar = (car.astype(np.float32) - car0.astype(np.float32)).astype(float)
        else:
            dcar = car - car0
        zeta = 0.5 * a * np.exp(1j * s3 * ((r - r0) + dcar[:, None, :]))
        return quad_fit(zeta.reshape(C, 3, NT, 3), half) - q_ref

    def proposal(theta):
        try:
            ev = su.evaluate(theta, modes, fill=False)
        except Exception as exc:
            return None, type(exc).__name__
        src = ev["source"]
        if not src._outs or src._outs[0].num_sub != C:
            return None, "other harmonics"
        if not ev["cover"][het].all():
            return None, "tracks do not cover the reference's segments"
        return src, ""

    def exact_dh(theta):
        src, why = proposal(theta)
        return (None, None, why) if src is None else (src, exact_segments(su, src, het) - h0, "")

    # ---- the step of each parameter with <dh|dh> = 1
    sigma = {}
    for n in SCAN:
        i = names.index(n)
        step = 1e-7 * max(abs(theta0[i]), 1.0)
        for _ in range(4):
            th = theta0.copy()
            th[i] += step
            _, dh, why = exact_dh(th)
            n2 = su.inner_seg(dh, dh).sum() if dh is not None else 1e12
            if 0.03 < n2 < 1.0:
                break
            step *= 0.3 / np.sqrt(max(n2, 1e-12))
        sigma[n] = step / np.sqrt(n2)
    print("step with <dh|dh> = 1: " + ", ".join(f"{n} {sigma[n]:.2e}" for n in SCAN))

    rng = np.random.default_rng(args.seed)
    inj = theta0.copy()
    for n in SCAN:
        inj[names.index(n)] += sigma[n] * rng.normal() / np.sqrt(len(SCAN))
    _, d_sig, why = exact_dh(inj)                                    # signal part of d - h0
    assert d_sig is not None, why

    trials = []
    for s in args.scales:
        for n in SCAN:
            th = theta0.copy()
            th[names.index(n)] += s * sigma[n]
            trials.append((n, s, th))
        for k in range(args.num_random):
            th = theta0.copy()
            for n in SCAN:
                th[names.index(n)] += s * sigma[n] * rng.normal() / np.sqrt(len(SCAN))
            trials.append((f"random {k}", s, th))
    rows = []
    tic = time.perf_counter()
    for label, s, th in trials:
        src, dh, why = exact_dh(th)
        if src is None:
            print(f"{label:>10s} {s:5g}  -- {why}")
            continue
        rows.append(dict(label=label, scale=s, dh=dh, q=coeffs(src), model=[np.zeros_like(dh) for _ in range(3)],
                         q_bad=coeffs(src, single_phase=True), m32=np.zeros(dh.shape, dtype=np.complex64),
                         m_bad=np.zeros_like(dh)))
    print(f"{len(rows)} proposals: exact templates and envelopes in {time.perf_counter() - tic:.0f} s")

    # ---- tables of the reference, one segment at a time, applied to every proposal
    tic = time.perf_counter()
    offs = np.arange(su.nper) * su.dt
    tau = offs - half
    floor = np.zeros(NT)
    for jj, j in enumerate(het):
        _, r0s, car0s = envelope(src0, su.seg_start[j] + offs)
        E = np.exp(1j * sgn[:, jj, None, None] * (car0s[:, None, :] + r0s))                         # (C, nch, nper)
        M = [su.dt * np.fft.fft(su.window * tau ** p * E, axis=-1)[..., su.bin_lo:su.bin_lo + nf] for p in range(3)]
        own = sum(np.einsum("cx,cxk->xk", q_ref[p][:, :, jj], M[p]) for p in range(3))             # the reference from its own tables
        floor[jj] = np.linalg.norm(own - h0[:, jj]) / max(np.linalg.norm(h0[:, jj]), 1e-300)
        M32 = [m.astype(np.complex64) for m in M]
        for row in rows:
            acc = np.zeros((3, nf), dtype=complex)
            for p in range(3):
                acc = acc + np.einsum("cx,cxk->xk", row["q"][p][:, :, jj], M[p])
                row["model"][p][:, jj] = acc
            # the same with the tables and the coefficients in single precision (complex64 throughout)
            row["m32"][:, jj] = sum(np.einsum("cx,cxk->xk", row["q"][p][:, :, jj].astype(np.complex64), M32[p])
                                    for p in range(3))
            # double arithmetic, but the carrier difference taken between single-precision carriers
            row["m_bad"][:, jj] = sum(np.einsum("cx,cxk->xk", row["q_bad"][p][:, :, jj], M[p]) for p in range(3))
    print(f"tables + rebuilt templates: {time.perf_counter() - tic:.0f} s. The reference rebuilt from its own tables against "
          f"its exact fill, per segment: median {np.median(floor):.1e}, largest {floor.max():.1e} (segment {int(np.argmax(floor))} "
          f"of {NT}); the proposals below use h0 exact + tables for the DIFFERENCE only")

    keep = {"all": np.ones(NT, dtype=bool), "tail exact": np.arange(NT) < NT - args.tail}
    for name, msk in keep.items():
        print(f"\n=== {name}: {int(msk.sum())} segments from tables"
              f"\n{'direction':>10s} {'scale':>5s} {'<dh|dh>':>9s} | rel dh with 1, 2, 3 numbers per (harmonic, channel, segment) | "
              f"error of logL - logL0 with 3 numbers: {'quadratic':>10s} {'linear':>10s} {'noise std':>10s}")
        worst = {}
        for row in rows:
            dh = row["dh"][:, msk]
            n2 = su.inner_seg(dh, dh).sum()
            rel = []
            for p in range(3):
                delta = row["model"][p][:, msk] - dh
                rel.append(np.sqrt(su.inner_seg(delta, delta).sum() / n2))
            m3 = row["model"][2][:, msk]
            delta = m3 - dh
            e_quad = -0.5 * (su.inner_seg(m3, m3).sum() - n2)
            e_lin = su.inner_seg(d_sig[:, msk], delta).sum()
            e_noise = np.sqrt(su.inner_seg(delta, delta).sum())
            print(f"{row['label']:>10s} {row['scale']:5g} {n2:9.2f} | {rel[0]:9.1e} {rel[1]:9.1e} {rel[2]:9.1e}"
                  f"{'':37s} | {'':38s} {e_quad:10.1e} {e_lin:10.1e} {e_noise:10.1e}")
            w = worst.setdefault(row["scale"], [0.0, 0.0, 0.0, 0.0])
            for i, v in enumerate((rel[2], abs(e_quad), abs(e_lin), e_noise)):
                w[i] = max(w[i], v)
        for s, w in worst.items():
            print(f"  worst at scale {s:g}: rel dh {w[0]:.1e}; logL error: quadratic {w[1]:.1e}, linear {w[2]:.1e}, noise std {w[3]:.1e}")

    # single precision: what it adds to the template, on the segments kept from tables
    msk = keep["tail exact"]
    print("\nsingle precision (tail exact). sqrt(<x|x>) of: the tables' own error in double | what complex64 tables and "
          "coefficients add | what taking the carrier difference between single-precision carriers adds; worst per scale:")
    for s in args.scales:
        w = [0.0, 0.0, 0.0]
        for r in rows:
            if r["scale"] != s:
                continue
            base = r["model"][2][:, msk]
            for i, d in enumerate((base - r["dh"][:, msk], r["m32"][:, msk].astype(complex) - base, r["m_bad"][:, msk] - base)):
                w[i] = max(w[i], float(np.sqrt(su.inner_seg(d, d).sum())))
        print(f"  scale {s:g}: {w[0]:.1e} | {w[1]:.1e} | {w[2]:.1e}")

    # where the error sits: per segment, summed over the proposals of each scale
    print("\nshare of <delta|delta> (3 numbers) in the last segments before the reference's tracks end, per scale:")
    for s in args.scales:
        per_seg = sum(su.inner_seg(r["model"][2] - r["dh"], r["model"][2] - r["dh"]) for r in rows if r["scale"] == s)
        tot = per_seg.sum()
        print(f"  scale {s:g}: last 1 {per_seg[-1:].sum() / tot:.2f}, last 2 {per_seg[-2:].sum() / tot:.2f}, "
              f"last 4 {per_seg[-4:].sum() / tot:.2f}, last 8 {per_seg[-8:].sum() / tot:.2f}")


if __name__ == "__main__":
    main()

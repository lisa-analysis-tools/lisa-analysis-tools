"""Where the responses differ by more than rounding: python detail.py old.npz new.npz"""
import sys
import numpy as np
a, b = np.load(sys.argv[1]), np.load(sys.argv[2])
if "GB equal 1st channels" in a.files:
    for k in a.files:
        if not k.endswith(" channels"): continue
        n = k[:-9]; c0, c1 = a[k], b[k]; A0, A1, p0, p1 = a[n + " amplitude"], b[n + " amplitude"], a[n + " phase"], b[n + " phase"]; r = a[n + " reference"]
        zero = c0 == 0
        print(f"\n{n}: channels exactly zero old {zero.sum()} new {(c1 == 0).sum()} both {(zero & (c1 == 0)).sum()}; signs of zeros old {np.signbit(c0.real[zero]).sum()} {np.signbit(c0.imag[zero]).sum()} new {np.signbit(c1.real[zero]).sum()} {np.signbit(c1.imag[zero]).sum()}")
        skip = np.zeros(c0.shape[0], bool); skip[12] = n.startswith("GB")            # the amplitude 1e-320
        ok = np.isfinite(c0) & np.isfinite(c1) & ~skip[:, None, None]
        m = np.where(ok, np.abs(np.where(ok, c0, 0)), 0).max(-1, keepdims=True)
        rel = np.where(ok & (m > 0), np.abs(np.where(ok, c0 - c1, 0)) / np.where(m > 0, m, 1), 0)
        print(f"   channels: largest difference {rel.max():.1e} of the largest value, at {tuple(map(int, np.unravel_index(rel.argmax(), rel.shape)))}")
        z0, z1 = A0 * np.exp(-1j * p0), A1 * np.exp(-1j * p1); q = np.where(ok & (m > 0), np.abs(np.where(ok, z0 - z1, 0)) / np.where(m > 0, m, 1), 0)
        print(f"   A exp(-i phase): {q.max():.1e}")
        dp = np.where(ok & np.isfinite(p0) & np.isfinite(p1), np.abs(np.nan_to_num(p0) - np.nan_to_num(p1)), 0)
        for name, sel in (("where the signal is above 1e-6 of its largest value", np.abs(np.where(ok, c0, 0)) > 1e-6 * m), ("where the signal is smaller and not zero", (np.abs(np.where(ok, c0, 0)) <= 1e-6 * m) & ~zero), ("where it is zero", zero)):
            d = np.where(sel, dp, 0); i = tuple(map(int, np.unravel_index(d.argmax(), d.shape)))
            print(f"   phase {name}: {int((d > 1e-3).sum())} of {int(sel.sum())} differ by more than 1e-3 rad, largest {d.max():.2e} at {i}")
            if d.max() > 1e-3:
                s, c, t = i; lo = max(0, t - 2)
                for j in range(lo, min(c0.shape[-1], t + 3)):
                    print(f"      t[{j}] old {c0[s, c, j]:.6e} A {A0[s, c, j]:.3e} phase {p0[s, c, j]:.6f} | new {c1[s, c, j]:.6e} A {A1[s, c, j]:.3e} phase {p1[s, c, j]:.6f} | reference {r[s, j]:.4f}")

        if n.startswith("GB"):      # one unit in the last place of the time, in every term, as a fraction of the largest value of the channel
            f, A, t = np.abs(a[n + " f0"]), a[n + " amp"], a[n + " times"]
            terms = {"1st": 8, "2nd": 16, "own": 4}[n.split()[-1]] * 2
            one = 2 * np.pi * f * np.spacing(np.nanmax(t)) * terms * 2 * A
            with np.errstate(all="ignore"): ratio = rel.max(axis=(1, 2)) * m[..., 0].max(1) / one
            good = np.isfinite(ratio) & (A > 1e-100)
            print(f"   largest difference / (one unit in the last place of the time in every term): {ratio[good].max():.2f} (median {np.median(ratio[good]):.1e}, {good.sum()} binaries)")

"""Which steps of the kernel's tdi_phase between response knots are far from a multiple of pi?"""
import sys, argparse, os
import numpy as np
sys.path.insert(0, "scripts/emri")
import het_inner_products_spike as sp
cmp = sp.cmp
if os.environ.get("ORBITS", "equal") == "esa":
    import lisatools.detector as det
    det.EqualArmlengthOrbits = det.ESAOrbits
args = argparse.Namespace(preset="plunging", days=None, eps=1e-3, snr=50.0, stft_dt=21600.0, cubic_tol=0.03,
                          n_side=30, tdi_fallback=False, sparse_dt=float(os.environ.get("SPARSE_DT", 43200)))
su = sp.Setup(args)
names = cmp.PARAM_NAMES
theta0 = np.array([su.params[n] for n in names], dtype=float)
modes = su.modes_of(theta0, args.eps)
src = su.evaluate(theta0, modes, fill=False)["source"]
x = sp.host(src._out.x)[0]
dense, par = su.response._dense_kernel([src.items[0]], x[None, :])[:2]
raw = dense(par, return_spline=False)
amp, tph = sp.host(raw.tdi_amp), sp.host(raw.tdi_phase)
M = sp.host(dense.channels(par, sum_subs=False, stop_taper=0.0))
h = np.diff(x) / 3600
d = np.diff(tph, axis=-1)
n = np.rint(d / np.pi)
margin = np.abs(d - np.pi * n)
A = np.abs(M)
rel = A / A.max(axis=-1, keepdims=True)            # relative to the pair's own largest amplitude
print(f"orbits {type(su.wf.orbits).__name__}, sparse_dt {args.sparse_dt:g}: {x.size} knots; pi multiples {int((n != 0).sum())}; "
      f"margin median {np.median(margin):.1e}, 99% {np.percentile(margin, 99):.2f}, max {margin.max():.2f}; above 0.5: {int((margin > 0.5).sum())}")
t_end = x[-1]
big = np.argwhere(margin > 0.5)
# group by knot interval
ks = sorted({int(k) for _, _, k in big})
print(f"large-margin steps sit in {len(ks)} knot intervals: " + ", ".join(
    f"k={k} (t_end-{(t_end - x[k + 1]) / 3600:.2f} h, h={h[k]:.3f} h): {int((big[:, 2] == k).sum())}" for k in ks))
print("  sub ch  k   h[h]   step  margin |M|/max at k, k+1   min of |M|/max within +-1 knot  n")
for s, c, k in big[np.argsort(-margin[tuple(big.T)])][:14]:
    lo, hi = max(k - 1, 0), min(k + 3, x.size)
    print(f"  {s:3d} {c:2d} {k:3d} {h[k]:6.3f} {d[s, c, k]:+6.2f} {margin[s, c, k]:6.2f}   {rel[s, c, k]:.1e} {rel[s, c, k + 1]:.1e}"
          f"        {rel[s, c, lo:hi].min():.1e}          {int(n[s, c, k]):+d}   tdi_phase k-1..k+2: "
          + " ".join(f"{v:+.2f}" for v in tph[s, c, lo:hi]))
# is the fast part common to all harmonics / proportional to the harmonic frequency?
f_s = np.abs(np.gradient(sp.host(src._out.carrier(x)), x, axis=-1)) / (2 * np.pi)   # (S, N)
for k in ks[-4:]:
    sel = (rel[:, 0, k] > 0.05) & (rel[:, 0, k + 1] > 0.05)
    if sel.sum() > 3:
        dd = d[sel, 0, k] - np.pi * n[sel, 0, k]
        ff = 0.5 * (f_s[sel, k] + f_s[sel, k + 1])
        df = (f_s[sel, k + 1] - f_s[sel, k])
        cc = np.corrcoef(dd, df)[0, 1] if np.std(df) > 0 else np.nan
        print(f"  interval k={k}: step of tdi_phase over {int(sel.sum())} strong harmonics (channel 0): {dd.min():+.2f} .. {dd.max():+.2f} rad; "
              f"f = {ff.min() * 1e3:.1f} .. {ff.max() * 1e3:.1f} mHz; change of f in the interval {df.min() * 1e3:.2f} .. {df.max() * 1e3:.2f} mHz; "
              f"correlation of step with the change of f: {cc:+.3f}; step / (2 pi df) = {np.median(dd / (2 * np.pi * df)):.2f} s")

import sys, argparse
import numpy as np
sys.path.insert(0, "scripts/emri")
import het_inner_products_spike as sp
cmp = sp.cmp
args = argparse.Namespace(preset="plunging", days=None, eps=1e-3, snr=50.0, stft_dt=21600.0, cubic_tol=0.03,
                          n_side=30, tdi_fallback=False, sparse_dt=float(__import__("os").environ.get("SPARSE_DT", 43200)))
su = sp.Setup(args)
names = cmp.PARAM_NAMES
theta0 = np.array([su.params[n] for n in names], dtype=float)
modes = su.modes_of(theta0, args.eps)
ref = su.evaluate(theta0, modes)
snr = np.sqrt(su.inner_seg(ref["h"], ref["h"]).sum())
theta0[names.index("dist")] *= snr / args.snr
ref = su.evaluate(theta0, modes)
h0 = ref["h"]
hetseg = ((ref["mode"] == 1) | (ref["mode"] == 2)) & ref["cover"]
H, _ = sp.reference_basis(su, ref, hetseg)
H[:, :, :, ~hetseg, :] = 0
rng = np.random.default_rng(1)
var = 1.0 / su.w_aet
noise = np.sqrt(0.5 * var)[:, None, :] * (rng.normal(size=h0.shape) + 1j * rng.normal(size=h0.shape))
d = h0 + np.einsum("xa,atk->xtk", np.linalg.inv(su.M), noise)
sums = sp.Sums(su, H, hetseg, d, h0, ref["tracks"])
logl0 = sums.dh0 - 0.5 * sums.hh0
t_lo, t_hi = (np.asarray(v, dtype=float) for v in ref["source"].track_span())
print("sparse_dt", args.sparse_dt, "front end ms", ref["t_front"] * 1e3)
print("reference track span ends [d from data start]:", (t_hi.min() - 2e7) / 86400, (t_hi.max() - 2e7) / 86400,
      "signal span", [(v[0] - 2e7) / 86400 for v in ref["source"].signal_span()])
amp0, ph0, f0, fd0 = ref["tracks"]
for name, step in (("p0", 4.71e-7), ("p0", 4.71e-6), ("m1", 11.8)):
    th = theta0.copy(); th[names.index(name)] += step
    ev = su.evaluate(th, modes, frozen_mode=ref["mode"])
    ok = hetseg & ev["cover"]
    h = ev["h_frozen"]
    ex = su.inner_seg(d, h) - 0.5 * su.inner_seg(h, h) - logl0
    qex = su.inner_seg(h - h0, h - h0)
    g = sp.coefficients(ev["tracks"], ref["tracks"]); g[..., ~ok] = 0
    Q = sums.pair_terms(g)
    e = [sums.lin_seg(g, sums.D_res, o) - 0.5 * Q[:, :, :, :o + 1, :o + 1].sum(axis=(1, 2, 3, 4)) - ex for o in range(3)]
    amp, ph, f, fd = ev["tracks"]
    strong = (np.abs(amp0) >= 1e-2 * np.abs(amp0).max(axis=0, keepdims=True))
    dfT = np.where(strong, np.abs(f - f0) * su.T, 0).max(axis=(0, 1))
    dfdT = np.where(strong, np.abs(fd - fd0) * su.T ** 2, 0).max(axis=(0, 1))
    dph = np.where(strong, np.abs(np.angle(np.exp(1j * (ph - ph0)))), 0).max(axis=(0, 1))
    dla = np.where(strong, np.abs(np.log(np.abs(amp / np.where(amp0 == 0, 1, amp0)) + 1e-300)), 0).max(axis=(0, 1))
    t_hi2 = np.asarray(ev["source"].track_span()[1], dtype=float)
    print(f"\n=== {name} + {step:g}: proposal track end {(t_hi2.min() - 2e7) / 86400:.4f} d; modes differ from ref in "
          f"{int((ev['mode'] != ref['mode']).sum())} segments")
    print(" seg mode ok   <dh|dh>      err0      err1      err2      dfT   dfdT^2    dphi  dlnA  argc")
    worst = np.argsort(-np.abs(e[2]) * ok)[:8]
    for j in sorted(set(worst.tolist()) | set(range(126, 134))):
        c = int(np.argmax(np.where(strong[:, :, j], np.abs(f - f0)[:, :, j], 0).max(axis=1)))
        print(f"{j:4d} {ref['mode'][j]:4d} {int(ok[j]):2d} {qex[j]:9.2e} {e[0][j]:9.1e} {e[1][j]:9.1e} {e[2][j]:9.1e} "
              f"{dfT[j]:8.1e} {dfdT[j]:8.1e} {dph[j]:7.2f} {dla[j]:5.2f} {c:4d}")
    j = int(worst[0])
    print(f" worst segment {j}: per-component (channel 0) amp0/max, f0*T, fdot0*T^2, dfT, dfdT^2, dphi, amp/amp0")
    order = np.argsort(-np.abs(amp0[:, 0, j]))[:12]
    for c in order:
        print(f"   c{c:3d} {abs(amp0[c,0,j]) / np.abs(amp0[:,0,j]).max():8.1e} {f0[c,0,j]*su.T:8.2f} {fd0[c,0,j]*su.T**2:8.2f} "
              f"{(f-f0)[c,0,j]*su.T:9.2e} {(fd-fd0)[c,0,j]*su.T**2:9.2e} {np.angle(np.exp(1j*(ph-ph0)[c,0,j])):7.3f} {amp[c,0,j]/amp0[c,0,j]:8.4f}")

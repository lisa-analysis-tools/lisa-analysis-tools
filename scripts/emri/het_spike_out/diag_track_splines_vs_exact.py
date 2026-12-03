"""Are the track anomalies the amp/phase splines crossing a response null? Compare, per
segment, the exact per-harmonic series with the track signal rebuilt (a) from the amp and
phase splines (today) and (b) from a cubic spline of the complex envelope on the same knots."""
import sys, argparse, os
import numpy as np
from scipy.interpolate import CubicSpline
sys.path.insert(0, "scripts/emri")
import het_inner_products_spike as sp
cmp = sp.cmp
args = argparse.Namespace(preset="plunging", days=None, eps=1e-3, snr=50.0, stft_dt=21600.0, cubic_tol=0.03,
                          n_side=30, tdi_fallback=False, sparse_dt=float(os.environ.get("SPARSE_DT", 43200)))
su = sp.Setup(args)
names = cmp.PARAM_NAMES
theta0 = np.array([su.params[n] for n in names], dtype=float)
modes = su.modes_of(theta0, args.eps)
ref = su.evaluate(theta0, modes)
src = ref["source"]; out = src._out
x = sp.host(out.x); nk = x.shape[1]
print("sparse_dt", args.sparse_dt, "response grid", x.shape, "same grid for all subs:", np.allclose(x, x[0]),
      "median spacing [h]", np.median(np.diff(x[0])) / 3600, "last spacings [h]", np.diff(x[0])[-6:] / 3600)
S, nch = out.num_sub, out.nch
amp_k = sp.host(out._amp_spl.y_flat).reshape(S, nch, -1)[..., :nk]
res_k = sp.host(out._res_spl.y_flat).reshape(S, nch, -1)[..., :nk]
print("spline knot arrays", amp_k.shape, "amp sign changes on the grid (sub,ch pairs):", int((np.diff(np.sign(amp_k), axis=-1) != 0).any(axis=-1).sum()),
      " max |jump of r| between knots [rad]:", np.abs(np.diff(res_k, axis=-1)).max())
env = CubicSpline(x[0], amp_k * np.exp(-1j * res_k), axis=-1)
# (c) unwrap the phase modulo pi, moving each pi into the sign of the amplitude
dr = np.diff(res_k, axis=-1)
flips = np.rint(dr / np.pi)                     # nearest multiple of pi of each step
shift = np.concatenate([np.zeros(res_k.shape[:-1] + (1,)), np.cumsum(flips, axis=-1)], axis=-1)
res_u = res_k - np.pi * shift
amp_u = amp_k * np.where(shift % 2 == 0, 1.0, -1.0)
big = np.argwhere(np.abs(flips) > 0)
print("pi steps of r between knots:", len(big), "in (sub, ch) pairs:", len({(a, b) for a, b, _ in big}),
      "; subs:", sorted({int(a) for a, _, _ in big}))
for a, b, k in big[:12]:
    print(f"   sub {a} ch {b} between t = {(x[0][k] - 2e7) / 86400:.3f} and {(x[0][k + 1] - 2e7) / 86400:.3f} d: dr = {dr[a, b, k]:+.3f}, amp {amp_k[a, b, k]:+.2e} -> {amp_k[a, b, k + 1]:+.2e}")
print("after the fix: max |step of r| [rad]", np.abs(np.diff(res_u, axis=-1)).max(), "amp sign changes:", int((np.diff(np.sign(amp_u), axis=-1) != 0).sum()))
amp_s, res_s = CubicSpline(x[0], amp_u, axis=-1), CubicSpline(x[0], res_u, axis=-1)
offs = np.arange(su.nper) * su.dt
w = su.window
print(" seg mode | err amp/phase splines | err mod-pi unwrapped  | worst comp (amp/phase, complex) | min |A|/max|A| over strong comps")
for j in (20, 60, 98, 99, 100, 101, 103, 110, 120, 126, 128, 130, 131, 132):
    t = su.seg_start[j] + offs
    ex = sp.host(su.response.td_channels(src.items[0], t, sum_subs=False, stop_taper=src.stop_taper))   # (S, nch, n)
    a, r, car = (sp.host(v) for v in out.eval_spline_vals(t))
    tr_a = np.real(a * np.exp(-1j * (r + car[:, None, :])))
    tr_c = np.real(amp_s(t) * np.exp(-1j * (res_s(t) + car[:, None, :])))
    nrm = np.linalg.norm(ex * w)
    ea = np.linalg.norm((tr_a - ex) * w, axis=(1, 2)); ec = np.linalg.norm((tr_c - ex) * w, axis=(1, 2))
    print(f"{j:4d} {ref['mode'][j]:4d} | {np.linalg.norm(ea) / nrm:9.2e} | {np.linalg.norm(ec) / nrm:9.2e} | "
          f"c{int(np.argmax(ea)):3d} {ea.max() / nrm:8.1e}  c{int(np.argmax(ec)):3d} {ec.max() / nrm:8.1e} | "
          f"sum exact vs summed tracks: {np.linalg.norm((tr_a.sum(0) - ex.sum(0)) * w) / np.linalg.norm(ex.sum(0) * w):8.1e} / {np.linalg.norm((tr_c.sum(0) - ex.sum(0)) * w) / np.linalg.norm(ex.sum(0) * w):8.1e}")

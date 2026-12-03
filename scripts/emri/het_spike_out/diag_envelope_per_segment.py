"""Where in time does the residual error of the envelope model sit (plunging preset, exact fill)?"""
import sys, argparse, os
import numpy as np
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
snr = np.sqrt(su.inner_seg(ref["h"], ref["h"]).sum())
theta0[names.index("dist")] *= snr / args.snr
ref = su.evaluate(theta0, modes)
hetseg = ((ref["mode"] == 1) | (ref["mode"] == 2)) & ref["cover"]
frozen = np.where(hetseg, 2, ref["mode"])
h0 = su.evaluate(theta0, modes, frozen_mode=frozen)["h_frozen"]
P = 4
env0 = sp.Envelope(ref["source"])
H, sgn = sp.carrier_basis(su, env0, hetseg, P)
cc = sp.CarrierCoefficients(su, env0, sgn, P)
rng = np.random.default_rng(1)
noise = np.sqrt(0.5 / su.w_aet)[:, None, :] * (rng.normal(size=h0.shape) + 1j * rng.normal(size=h0.shape))
d = h0 + np.einsum("xa,atk->xtk", np.linalg.inv(su.M), noise)
u = np.einsum("xyk,ytk->xtk", su.Winv, d - h0)
D = np.einsum("xtk,pcxtk->pcxt", np.conj(u), H)
logl0 = su.inner_seg(d, h0) - 0.5 * su.inner_seg(h0, h0)
het = np.flatnonzero(hetseg)
print("sparse_dt", args.sparse_dt, "; het segments", het[0], "..", het[-1], "; pi steps", env0.pi_steps)
# how well does 'polynomial envelope x reference phase' represent the reference itself, per segment?
g0 = np.einsum("pn,cxtn->pcxt", cc.proj, (0.5 * cc.a0).reshape(cc.shape))
for deg in (2, 3):
    model = np.einsum("pcxt,pcxtk->xtk", g0[:deg + 1], H[:deg + 1])
    e = np.sqrt(su.inner_seg(model - h0, model - h0) / np.maximum(su.inner_seg(h0, h0), 1e-300))
    worst = np.argsort(-np.where(hetseg, e, 0))[:6]
    print(f"reference rebuilt from a degree-{deg} envelope vs exact reference, relative error per segment: "
          f"median {np.median(e[hetseg]):.1e}; last 8 het segments " + " ".join(f"{v:.1e}" for v in e[het[-8:]])
          + "; worst " + ", ".join(f"{j}:{e[j]:.1e}" for j in worst))
sig = dict(m1=1.18e-1, a=2.81e-7, p0=4.72e-7, dist=3.97e-1)
for name, scale in (("dist", 10), ("m1", 10), ("a", 1), ("p0", 1), ("a", 10)):
    th = theta0.copy(); th[names.index(name)] += scale * sig[name]
    ev = su.evaluate(th, modes, frozen_mode=frozen)
    ok = hetseg & ev["cover"]
    h = ev["h_frozen"]
    ex = su.inner_seg(d, h) - 0.5 * su.inner_seg(h, h) - logl0
    g = cc(sp.Envelope(ev["source"])); g[..., ~ok] = 0
    dh = np.einsum("pcxt,pcxtk->xtk", g, H)
    e3 = (su.inner_seg(d - h0, dh) - 0.5 * su.inner_seg(dh, dh) - ex) * ok
    rel = np.sqrt(su.inner_seg(dh - (h - h0), dh - (h - h0)) / np.maximum(su.inner_seg(h - h0, h - h0), 1e-300)) * ok
    tot = e3.sum()
    worst = np.argsort(-np.abs(e3))[:6]
    print(f"{name} x{scale}: total error {tot:+.1e}; from the last 2 / 4 / 8 het segments {e3[het[-2:]].sum():+.1e} / "
          f"{e3[het[-4:]].sum():+.1e} / {e3[het[-8:]].sum():+.1e}; all the others {e3[het[:-8]].sum():+.1e}")
    print("      worst segments (error; |dh_model - dh_exact| / |dh_exact|): " + ", ".join(f"{j}: {e3[j]:+.1e} ({rel[j]:.1e})" for j in worst)
          + f"; median relative error of dh over het segments {np.median(rel[ok]):.1e}")

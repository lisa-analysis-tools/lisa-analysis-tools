"""What does the track anomaly do to TODAY's sparse template? The modulo-pi unwrap is applied at
run time (the package is not edited) and the materialised template is compared with and without."""
import sys, argparse, os, time
import numpy as np
sys.path.insert(0, "scripts/emri")
import het_inner_products_spike as sp
import lisatools.sources.emri.sparse_tracks as st
cmp = sp.cmp
if os.environ.get("ORBITS", "equal") == "esa":
    import lisatools.detector as det
    det.EqualArmlengthOrbits = det.ESAOrbits

FIX = {"on": False}
_orig_init = st.SplinedTDIOutput.__init__


class _Unwrapped:
    """The kernel output with the pi steps of tdi_phase moved into the sign of tdi_amp."""

    def __init__(self, out):
        xp = out.xp
        n = xp.rint(xp.diff(out.tdi_phase, axis=-1) / np.pi)
        shift = xp.concatenate([xp.zeros_like(out.tdi_phase[..., :1]), xp.cumsum(n, axis=-1)], axis=-1)
        self._out = out
        self.tdi_phase = out.tdi_phase - np.pi * shift
        self.tdi_amp = out.tdi_amp * xp.where(shift % 2 == 0, 1.0, -1.0)

    def __getattr__(self, name):
        return getattr(self._out, name)


def _init(self, out, sub_mkn, sub_temp):
    _orig_init(self, _Unwrapped(out) if FIX["on"] else out, sub_mkn, sub_temp)


st.SplinedTDIOutput.__init__ = _init

args = argparse.Namespace(preset=os.environ.get("PRESET", "plunging"), days=None, eps=1e-3, snr=50.0, stft_dt=21600.0,
                          cubic_tol=float(os.environ.get("CUBIC_TOL", 0.03)), n_side=30, tdi_fallback=False, sparse_dt=43200.0)
su = sp.Setup(args)
names = cmp.PARAM_NAMES
theta0 = np.array([su.params[n] for n in names], dtype=float)
modes = su.modes_of(theta0, args.eps)
ev = su.evaluate(theta0, modes)
snr = np.sqrt(su.inner_seg(ev["h"], ev["h"]).sum())
theta0[names.index("dist")] *= snr / args.snr
print(f"orbits {type(su.wf.orbits).__name__}, preset {args.preset}, cubic_tol {args.cubic_tol:g}, SNR {args.snr:g}")


def mismatch(a, b, sel):
    ab, aa, bb = (su.inner_seg(x, y)[sel].sum() for x, y in ((a, b), (a, a), (b, b)))
    return 1.0 - ab / np.sqrt(aa * bb)


res = {}
for label, on in (("today", False), ("with the unwrap", True)):
    FIX["on"] = on
    t = time.perf_counter()
    ref = su.evaluate(theta0, modes)
    t_tot = time.perf_counter() - t
    het = ((ref["mode"] == 1) | (ref["mode"] == 2)) & ref["cover"]
    exact = su.evaluate(theta0, modes, frozen_mode=np.where(het, 2, ref["mode"]))["h_frozen"]
    res[label] = dict(ref=ref, het=het, exact=exact, t=t_tot)
    mode = ref["mode"]
    tr = (mode == 1) & het
    seg_mm = np.array([mismatch(ref["h"], exact, np.arange(mode.size) == j) if tr[j] else 0.0 for j in range(mode.size)])
    hh = su.inner_seg(exact, exact)
    worst = np.argsort(-seg_mm)[:6]
    print(f"\n{label}: segments filled from tracks {int((mode == 1).sum())}, from the exact series {int((mode == 2).sum())}; "
          f"template in {t_tot * 1e3:.0f} ms (front end {ref['t_front'] * 1e3:.0f} + fill {ref['t_fill'] * 1e3:.0f})")
    mm = mismatch(ref["h"], exact, het)
    print(f"  template vs all-exact fill: mismatch {mm:.2e} (SNR^2 x mismatch {args.snr ** 2 * mm:.3f}); "
          f"over its track segments {mismatch(ref['h'], exact, tr):.2e}")
    print("  worst track segments (mismatch, share of <h|h>): " + ", ".join(f"{j}: {seg_mm[j]:.1e} ({hh[j] / hh.sum():.3f})" for j in worst))
    res[label]["seg_mm"] = seg_mm
a, b = res["today"], res["with the unwrap"]
ma, mb = a["ref"]["mode"], b["ref"]["mode"]
chg = np.flatnonzero(ma != mb)
print(f"\nsegments whose fill changes with the unwrap: {chg.size}: "
      + ", ".join(f"{j}: {sp.cmp.MODE_NAMES[int(ma[j])]}->{sp.cmp.MODE_NAMES[int(mb[j])]}" for j in chg))
both = (ma == 1) & (mb == 1)
d_seg = np.array([mismatch(a["ref"]["h"], b["ref"]["h"], np.arange(ma.size) == j) if both[j] else 0.0 for j in range(ma.size)])
top = np.argsort(-d_seg)[:6]
print(f"track segments in both: mismatch today vs unwrapped, total {mismatch(a['ref']['h'], b['ref']['h'], both):.2e}; largest: "
      + ", ".join(f"{j}: {d_seg[j]:.1e}" for j in top) + f"; segments above 1e-8: {int((d_seg > 1e-8).sum())}")
# fill flips between nearby proposals (the template's own discontinuity)
steps = dict(p0=4.72e-7, a=2.81e-7, m1=1.18e-1) if args.preset == "plunging" else dict(p0=1.35e-5, a=5.91e-5, m1=1.97)
print("\nfill flips against the reference for a proposal one step away (<dh|dh> = 1), and the cubic phase error [rad] of the "
      "reference near the threshold:")
for label, on in (("today", False), ("with the unwrap", True)):
    FIX["on"] = on
    ref = res[label]["ref"]
    out = []
    for n, v in steps.items():
        th = theta0.copy(); th[names.index(n)] += v
        e2 = su.evaluate(th, modes)
        out.append(f"{n}: {int((e2['mode'] != ref['mode']).sum())}")
    print(f"  {label}: " + ", ".join(out))

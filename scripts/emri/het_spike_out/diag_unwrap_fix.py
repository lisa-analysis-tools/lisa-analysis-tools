"""Candidate fix for the track anomaly, tested outside the package.

The kernel's (amp, phase) at the response knots is exact; between knots a spline must follow
it. A missed TDI null leaves a pi step in the phase (and a V in |amp|). Candidate: after the
exact carrier is removed, unwrap the residual phase modulo pi and move each pi into the sign
of the amplitude. The step expected in an interval is its length times the median slope of
the neighbouring intervals (spacing-aware, no sequential dependence, robust to an isolated
step next door).

Oracle: the exact per-harmonic channel series (TDI-on-the-fly kernel) at every sample of
every segment the tracks cover, for the reference and for nearby proposals.
"""
import sys, argparse, os, time
import numpy as np
from scipy.interpolate import CubicSpline
sys.path.insert(0, "scripts/emri")
import het_inner_products_spike as sp
cmp = sp.cmp


def unwrap_mod_pi(x, amp, res, offsets=(-2, -1, 1, 2)):
    """``(amp, res, n)`` with the pi steps of ``res`` (..., N) moved into the sign of ``amp``."""
    h = np.diff(x)
    d = np.diff(res, axis=-1)
    s = d / h
    idx = np.arange(h.size)
    stack = np.stack([np.where((idx + o >= 0) & (idx + o < h.size), s[..., np.clip(idx + o, 0, h.size - 1)], np.nan)
                      for o in offsets])
    n = np.rint((d - np.nanmedian(stack, axis=0) * h) / np.pi)
    shift = np.concatenate([np.zeros(res.shape[:-1] + (1,)), np.cumsum(n, axis=-1)], axis=-1)
    return amp * np.where(shift % 2 == 0, 1.0, -1.0), res - np.pi * shift, n


def unwrap_on_tdi_phase(tdi_phase, amp, res):
    """Plain modulo-pi unwrap decided on the kernel's own ``tdi_phase`` (its reference phase
    is the carrier at the spacecraft-1 retarded time, so the Doppler drift is already out),
    applied to ``(amp, res)``. Also the distance of every step from a multiple of pi."""
    d = np.diff(tdi_phase, axis=-1)
    n = np.rint(d / np.pi)
    shift = np.concatenate([np.zeros(res.shape[:-1] + (1,)), np.cumsum(n, axis=-1)], axis=-1)
    return amp * np.where(shift % 2 == 0, 1.0, -1.0), res - np.pi * shift, n, np.abs(d - np.pi * n)


def knots(source):
    out = source._out
    x = sp.host(out.x)[0]
    S, nch, nk = out.num_sub, out.nch, x.size
    amp = sp.host(out._amp_spl.y_flat).reshape(S, nch, -1)[..., :nk].copy()
    res = sp.host(out._res_spl.y_flat).reshape(S, nch, -1)[..., :nk].copy()
    return x, amp, res


def main():
    args = argparse.Namespace(preset=os.environ.get("PRESET", "plunging"), days=None, eps=1e-3, snr=50.0, stft_dt=21600.0,
                              cubic_tol=0.03, n_side=30, tdi_fallback=False, sparse_dt=float(os.environ.get("SPARSE_DT", 43200)))
    if os.environ.get("ORBITS", "equal") == "esa":       # realistic arms: nulls are only near-zeros
        import lisatools.detector as det
        det.EqualArmlengthOrbits = det.ESAOrbits
    su = sp.Setup(args)
    print("orbits:", type(su.wf.orbits).__name__)
    names = cmp.PARAM_NAMES
    theta0 = np.array([su.params[n] for n in names], dtype=float)
    modes = su.modes_of(theta0, args.eps)
    offs = np.arange(su.nper) * su.dt
    w = su.window
    steps = dict(a=2.81e-7, p0=4.72e-7) if args.preset == "plunging" else dict(a=5.91e-5, p0=1.35e-5)
    cases = [("reference", theta0)]
    for n, v in steps.items():
        th = theta0.copy(); th[names.index(n)] += v
        cases.append((f"{n} + {v:g}", th))
    print(f"preset {args.preset}, sparse_dt {args.sparse_dt:g}")
    for label, th in cases:
        ev = su.evaluate(th, modes, fill=False)
        src = ev["source"]
        x, amp, res = knots(src)
        variants = {"package splines": (amp, res)}
        a2, r2, n = unwrap_mod_pi(x, amp, res)
        variants["median-slope unwrap"] = (a2, r2)
        dense, par = su.response._dense_kernel([src.items[0]], x[None, :])[:2]
        raw = dense(par, return_spline=False)
        tph = sp.host(raw.tdi_phase)
        a3, r3, n3, margin = unwrap_on_tdi_phase(tph, amp, res)
        variants["unwrap decided on tdi_phase"] = (a3, r3)
        strong = (np.abs(amp)[..., 1:] + np.abs(amp)[..., :-1]) >= 2e-3 * np.abs(amp).max()
        print(f"\n{label}: steps of tdi_phase between knots: {int((n3 != 0).sum())} multiples of pi removed; distance of a step "
              f"from a multiple of pi: median {np.median(margin):.1e}, 99% {np.percentile(margin, 99):.2f}, max {margin.max():.2f} rad "
              f"(limit pi/2 = 1.57); above 0.5 rad: {int((margin > 0.5).sum())} of {margin.size} "
              f"({int(((margin > 0.5) & strong).sum())} on components above 1e-3 of the largest amplitude)")
        d_res = np.abs(np.diff(res, axis=-1))
        print(f"  for comparison, largest step of the splined residual (carrier without delay): {d_res.max():.2f} rad, "
              f"99% {np.percentile(d_res, 99):.2f}")
        env = sp.Envelope(src)
        segs = np.flatnonzero(ev["cover"])
        spl = {k: (CubicSpline(x, a, axis=-1), CubicSpline(x, r, axis=-1)) for k, (a, r) in variants.items()}
        spl["spike's sequential unwrap"] = (env._amp, env._res)
        err = {k: np.zeros(segs.size) for k in spl}          # per-harmonic error, per segment
        err_sum = {k: np.zeros(segs.size) for k in spl}      # error of the summed signal
        worst_c = {k: np.zeros(segs.size) for k in spl}
        t0 = time.perf_counter()
        for a in range(0, segs.size, 12):
            js = segs[a:a + 12]
            t = (su.seg_start[js][:, None] + offs[None, :]).reshape(-1)
            ex = sp.host(su.response.td_channels(src.items[0], t, sum_subs=False, stop_taper=0.0))
            ex = ex.reshape(ex.shape[0], ex.shape[1], js.size, su.nper) * w
            car = sp.host(src._out.carrier(src._out.xp.asarray(t)))[:, None, :]
            nrm = np.sqrt((ex ** 2).sum(axis=(0, 1, 3)))
            nrm_sum = np.sqrt((ex.sum(axis=0) ** 2).sum(axis=(0, 2)))
            for k, (sa, sr) in spl.items():
                tr = np.real(sa(t) * np.exp(-1j * (sr(t) + car))).reshape(ex.shape) * w
                dlt = tr - ex
                err[k][a:a + js.size] = np.sqrt((dlt ** 2).sum(axis=(0, 1, 3))) / nrm
                err_sum[k][a:a + js.size] = np.sqrt((dlt.sum(axis=0) ** 2).sum(axis=(0, 2))) / nrm_sum
                worst_c[k][a:a + js.size] = np.sqrt((dlt ** 2).sum(axis=(1, 3))).max(axis=0) / nrm
        print(f"{label}: {x.size} knots, {segs.size} segments covered, {int((n != 0).sum())} pi steps moved by the "
              f"median-slope unwrap ({env.pi_steps} by the spike's sequential one)   [{time.perf_counter() - t0:.0f} s]")
        print(f"  {'relative error of the track signal vs exact':46s} {'median':>9} {'95%':>9} {'max':>9}  worst segments")
        for k in spl:
            e = err_sum[k]
            top = np.argsort(-e)[:5]
            print(f"  {k:46s} {np.median(e):9.1e} {np.percentile(e, 95):9.1e} {e.max():9.1e}  "
                  + ", ".join(f"{segs[j]}:{e[j]:.1e}" for j in top)
                  + f" | segments above 1e-4: {int((e > 1e-4).sum())}, above 1e-5: {int((e > 1e-5).sum())}")


if __name__ == "__main__":
    main()

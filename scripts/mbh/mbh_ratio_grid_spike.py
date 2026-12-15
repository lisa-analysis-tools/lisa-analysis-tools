"""SPIKE (throwaway): where to put the nodes of an MBHB proposal's ratio to a reference.

Follow-up of ``mbh_ratio_spike.py`` (same setting: ``PhenomTHMTDIOnFlyWaveform``, per mode s and
TDI channel X a complex envelope ``c`` and a carrier ``phi``; a proposal is described by its
envelope relative to the reference's carrier, ``zeta = c exp(-i (phi - phi0))``, on sparse nodes).

Node placements compared (one grid shared by all modes):

* ``phentax / q``: every q-th node of phentax's coarse-grained grid (the reference's own nodes);
* ``march x a``: the forward-marching grid of Cornish, arXiv:2609.28316, Sec. II.3, built on the
  REFERENCE's carriers. An interval [q0, q1] of width dq is accepted when, for every carrier and
  at the delays 0, L, 2L, 4L,
      |f1 - f0| / fs <= 0.05 a,    dfm / fs <= 0.02 a,    (pi / 2) dfm dq <= 0.25 a,
  fs = max(|f0|, |fm|, |f1|, f_floor), dfm = |fm - (f0 + f1) / 2| (fm at the midpoint), and the
  intrinsic amplitude passes the same midpoint test (0.02 a of its largest of the three values,
  with a floor of 1e-3 of the mode's largest amplitude: my choices, the paper gives no numbers). A passing step may grow by 1.2, a failing one is
  bisected to the largest passing width; steps are capped at 1e4 s times a. ``a = 1`` is the
  paper's setting (made for a track on its own); larger ``a`` loosens it for the ratio. The
  paper's extra points at TDI nulls and its full-cadence merger segment are NOT reproduced.

Forms of the rebuilt template, all from the same nodes with cubic splines:

* ``ratio``: ``zeta / c0`` times the dense reference; nodes where ``|c0|`` is below ``--lo`` of
  its LOCAL maximum (over +-16 reference nodes) are left out;
* ``hybrid``: the ratio where ``|c0|`` is above ``--hi`` of its local maximum, the difference
  ``zeta - c0`` added to the reference below ``--lo``, a smooth blend in between;
* ``diff``: the difference everywhere;
* ``alone``: the proposal's own ``c`` and ``phi`` from the same nodes (no reference).

Reported: sqrt(<delta|delta>), delta the error of the template against the proposal's own
(all phentax nodes), i.e. the standard deviation of the error of logL over noise; worst over the
11 parameters and random directions. Inner product: a rough TDI-X noise shape on each channel.

    PYTHONPATH=<phentax src> .venv/bin/python scripts/mbh/mbh_ratio_grid_spike.py
"""
import argparse
import os
import sys
import time

sys.modules.setdefault("scienceplots", None)
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mbh_onfly_vs_pyresponse_repro as rep  # noqa: E402

DAY, T0, DT = rep.DAY, rep.T0, rep.DT
NAMES = ("m1", "m2", "s1z", "s2z", "dist", "phi", "inc", "psi", "ra", "dec", "t_merge")
THIN = (1, 4, 8, 16, 32, 64)
MARCH = (0.5, 1, 2, 4, 8, 16)
FORMS = ("ratio", "hybrid", "diff", "alone")
ARM = 2.5e9 / 299792458.0


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--m1", type=float, default=1.0e6)
    p.add_argument("--m2", type=float, default=5.0e5)
    p.add_argument("--s1z", type=float, default=0.3)
    p.add_argument("--s2z", type=float, default=-0.2)
    p.add_argument("--dist", type=float, default=3.0e4)
    p.add_argument("--tmerge-days", type=float, default=20.0)
    p.add_argument("--data-days", type=float, default=30.0)
    p.add_argument("--start-freq", type=float, default=2e-4)
    p.add_argument("--scales", type=float, nargs="+", default=[1, 10])
    p.add_argument("--num-random", type=int, default=2)
    p.add_argument("--lo", type=float, default=0.03)
    p.add_argument("--hi", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--precision", action="store_true",
                   help="single-precision check on the grids 'phentax / 1' and 'march x 2': the columns become "
                        "ratio (double) | dev32: ratio - 1 at the nodes, its spline evaluation and the reference "
                        "tracks it multiplies in single, h0 in double | all32: the ratio, its evaluation and the "
                        "reference tracks in single, no h0 | phase32: double arithmetic, but phi - phi0 taken "
                        "between single-precision carriers. dev32, all32 and phase32 are reported as what they "
                        "ADD to the double ratio result.")
    return p.parse_args()


def spline32(xn, yn, t):
    """Cubic spline through ``(xn, yn)`` (1-D complex ``yn``): coefficients from scipy in double,
    then the coefficients and the offsets from the interval starts cast to single for the evaluation."""
    from scipy.interpolate import CubicSpline

    c = CubicSpline(xn, yn).c.astype(np.complex64)                                            # (4, n - 1)
    i = np.clip(np.searchsorted(xn, t, side="right") - 1, 0, xn.size - 2)
    dx = (np.clip(t, xn[0], xn[-1]) - xn[i]).astype(np.float32)
    return ((c[0, i] * dx + c[1, i]) * dx + c[2, i]) * dx + c[3, i]


def main():
    args = parse_args()
    from scipy.interpolate import CubicSpline

    import lisatools.sources.waveformbase as wb
    from lisatools.detector import EqualArmlengthOrbits
    from lisatools.domains import TDSettings
    from lisatools.sources.bbh.waveform import PhenomTHMTDIOnFlyWaveform

    class Rec(wb.TDTDIonTheFly):
        last = None

        def __call__(self, *a, **k):
            out = super().__call__(*a, **k)
            Rec.last = out
            return out

    wb.TDTDIonTheFly = Rec

    N = int(round(args.data_days * DAY / DT))
    td = TDSettings(N, DT, t0=T0, force_backend="cpu")
    B = PhenomTHMTDIOnFlyWaveform(
        waveform_kwargs={**rep.BASE_PHENTAX, "coarse_grain": True}, Tobs=args.data_days * DAY, waveform_t0=T0,
        data_td_settings=td, tdi_generation="2nd generation", tdi_channels="XYZ", sampling_frequency=1.0 / DT,
        orbits=EqualArmlengthOrbits(force_backend="cpu"), start_freq=args.start_freq, use_reference_time=True,
        force_backend="cpu", merger_response="onfly", response_epoch=None)
    theta0 = np.array([args.m1, args.m2, args.s1z, args.s2z, args.dist, 0.7, 1.0, 0.4, 1.3, -0.35,
                       args.tmerge_days * DAY])
    times = T0 + np.arange(N) * DT
    f = np.fft.rfftfreq(N, DT)
    wgt = np.where((f >= 1e-5) & (f <= 0.1), 1.0 / rep.lisa_psd_x(np.maximum(f, 1e-6)), 0.0) * 4.0 * DT / N

    def inner(a, b):
        return float(np.sum((np.fft.rfft(a, axis=-1) * np.conj(np.fft.rfft(b, axis=-1))).real * wgt))

    class Tracks:
        def __init__(self, theta, intrinsic=False):
            pr = [np.atleast_1d(v) for v in theta]
            B.get_td_signals(*pr, td_settings=td)
            o = Rec.last
            self.x = rep.host(o.x)
            self.c = rep.host(o._tdi_amp) * np.exp(-1j * rep.host(o._tdi_phase))
            self.phi = rep.host(o._phase_ref)
            self.S, self.n = self.x.shape
            self.c_spl = [CubicSpline(self.x[s], self.c[s], axis=-1) for s in range(self.S)]
            self.phi_spl = [CubicSpline(self.x[s], self.phi[s]) for s in range(self.S)]
            self.lo, self.hi = float(self.x[:, 0].max()), float(self.x[:, -1].min())
            if intrinsic:
                amp = np.abs(rep.host(B.get_amp_phase(*pr)[1])).reshape(self.S, -1)          # (S, n) at the same nodes
                self.amp_spl = [CubicSpline(self.x[s], amp[s]) for s in range(self.S)]

        def dense(self, i0, i1):
            t = times[i0:i1]
            return sum((self.c_spl[s](t) * np.exp(-1j * self.phi_spl[s](t))).real for s in range(self.S))

    def span(a, b=None):
        lo, hi = (a.lo, a.hi) if b is None else (max(a.lo, b.lo), min(a.hi, b.hi))
        return int(np.searchsorted(times, lo, side="left")), int(np.searchsorted(times, hi, side="right"))

    ref = Tracks(theta0, intrinsic=True)
    r0, r1 = span(ref)
    h0 = np.zeros((3, N))
    h0[:, r0:r1] = ref.dense(r0, r1)
    print(f"reference: {ref.S} modes x 3 channels, {ref.n} phentax nodes per mode, signal from day "
          f"{(ref.lo - T0) / DAY:.2f} to {(ref.hi - T0) / DAY:.2f}, merger at day {args.tmerge_days:g}; SNR {np.sqrt(inner(h0, h0)):.0f}")

    # ---- the forward-marching grid on the reference's carriers
    dphi = [s.derivative() for s in ref.phi_spl]
    # amplitude floor of the midpoint test: 1e-3 of each mode's largest intrinsic amplitude (the
    # onset ramp starts from zero and the ringdown decays to zero; a purely relative test never passes there)
    amp_floor = 1e-3 * np.array([np.abs(s(ref.x[k])).max() for k, s in enumerate(ref.amp_spl)])

    def march(a, cap=1.0e4, grow=1.2, f_floor=1e-5, amp_tol=0.02, dq_min=0.25):
        def passes(q0, dq):
            q = np.array([q0, q0 + 0.5 * dq, q0 + dq])
            for delay in (0.0, ARM, 2 * ARM, 4 * ARM):
                qq = np.clip(q - delay, ref.lo, ref.hi)
                fr = np.abs(np.array([d(qq) for d in dphi])) / (2 * np.pi)                   # (S, 3)
                fs = np.maximum(fr.max(axis=1), f_floor)
                dfm = np.abs(fr[:, 1] - 0.5 * (fr[:, 0] + fr[:, 2]))
                if ((np.abs(fr[:, 2] - fr[:, 0]) / fs > 0.05 * a).any() or (dfm / fs > 0.02 * a).any()
                        or (0.5 * np.pi * dfm * dq > 0.25 * a).any()):
                    return False
            A = np.array([s(np.clip(q, ref.lo, ref.hi)) for s in ref.amp_spl])               # (S, 3)
            scale = np.maximum(A.max(axis=1), amp_floor)                                     # as f_floor: no relative test near zero
            return not (np.abs(A[:, 1] - 0.5 * (A[:, 0] + A[:, 2])) > amp_tol * a * scale).any()

        nodes, dq = [ref.lo], cap * a
        while nodes[-1] < ref.hi - 1e-6:
            q0 = nodes[-1]
            trial = min(dq * grow, cap * a, ref.hi - q0)
            if not passes(q0, trial):
                lo_, hi_ = dq_min, trial
                if passes(q0, lo_):
                    for _ in range(40):
                        mid = 0.5 * (lo_ + hi_)
                        lo_, hi_ = (mid, hi_) if passes(q0, mid) else (lo_, mid)
                trial = lo_
            dq = trial
            nodes.append(q0 + dq)
        return np.array(nodes)

    forms = ("ratio", "dev32", "all32", "phase32") if args.precision else FORMS
    grids = [(f"phentax / {q}", ref.x[0][::q]) for q in ((1,) if args.precision else THIN)]
    tic = time.perf_counter()
    for a in ((2,) if args.precision else MARCH):
        g = march(float(a))
        grids.append((f"march x {a}", g))
    print(f"marching grids built in {time.perf_counter() - tic:.1f} s. Nodes, and their smallest / median / largest spacing [s]:")
    for label, g in grids:
        d = np.diff(g)
        last_hour = int((g > T0 + args.tmerge_days * DAY - 3600).sum())
        print(f"  {label:>13s}: {g.size:5d} nodes, {d.min():8.2f} / {np.median(d):8.1f} / {d.max():9.0f}; "
              f"{last_hour} of them from one hour before the merger on")

    # local maximum of the reference envelope (per mode, channel) over +-16 reference nodes
    K = 16
    absc = np.abs(ref.c)                                                                      # (S, 3, n)
    pad = np.pad(absc, ((0, 0), (0, 0), (K, K)), mode="edge")
    loc = np.max(np.stack([pad[..., k:k + ref.n] for k in range(2 * K + 1)]), axis=0)        # (S, 3, n)

    def full(tr):
        h = np.zeros((3, N))
        i0, i1 = span(tr)
        h[:, i0:i1] = tr.dense(i0, i1)
        return h

    sigma = {}
    for i, n in enumerate(NAMES):
        step = 1e-8 * max(abs(theta0[i]), 1.0)
        for _ in range(5):
            th = theta0.copy()
            th[i] += step
            d = full(Tracks(th)) - h0
            n2 = inner(d, d)
            if 0.05 < n2 < 1.0:
                break
            step *= 0.3 / np.sqrt(max(n2, 1e-30))
        sigma[n] = step / np.sqrt(n2)

    rng = np.random.default_rng(args.seed)
    trials = []
    for s in args.scales:
        for i, n in enumerate(NAMES):
            th = theta0.copy()
            th[i] += s * sigma[n]
            trials.append((n, s, th))
        for k in range(args.num_random):
            th = theta0.copy()
            for i, n in enumerate(NAMES):
                th[i] += s * sigma[n] * rng.normal() / np.sqrt(len(NAMES))
            trials.append((f"random {k}", s, th))

    worst = {s: np.zeros((len(grids), len(FORMS))) for s in args.scales}
    tic = time.perf_counter()
    for label, s, th in trials:
        tr = Tracks(th)
        i0, i1 = span(tr, ref)
        t = times[i0:i1]
        own = np.zeros((3, N))
        own[:, i0:i1] = tr.dense(i0, i1)
        out = np.zeros((len(grids), len(FORMS), 3, N))
        for m in range(ref.S):
            E0 = np.exp(-1j * ref.phi_spl[m](t))
            c0t = ref.c_spl[m](t)                                                             # (3, n_t)
            rel_t = np.abs(c0t) / np.maximum(np.stack([np.interp(t, ref.x[m], loc[m, ch]) for ch in range(3)]), 1e-300)
            u = np.clip((rel_t - args.lo) / (args.hi - args.lo), 0.0, 1.0)
            w = u * u * (3 - 2 * u)                                                           # 1: ratio, 0: difference
            for gi, (_, g) in enumerate(grids):
                xn = np.unique(np.concatenate([[t[0]], g[(g > t[0]) & (g < t[-1])], [t[-1]]]))
                c0n = ref.c_spl[m](xn)
                cn, pn = tr.c_spl[m](xn), tr.phi_spl[m](xn)
                zeta = cn * np.exp(-1j * (pn - ref.phi_spl[m](xn)))
                diff = c0t + CubicSpline(xn, zeta - c0n, axis=-1)(t)                          # (3, n_t) envelope on the reference carrier
                rel_n = np.abs(c0n) / np.maximum(np.stack([np.interp(xn, ref.x[m], loc[m, ch]) for ch in range(3)]), 1e-300)
                ratio = np.empty_like(diff)
                for ch in range(3):
                    ok = rel_n[ch] > args.lo
                    if ok.sum() < 4:
                        ratio[ch] = diff[ch]
                        continue
                    ratio[ch] = CubicSpline(xn[ok], zeta[ch, ok] / c0n[ch, ok])(np.clip(t, xn[ok][0], xn[ok][-1])) * c0t[ch]
                out[gi, 0, :, i0:i1] += (ratio * E0).real
                if args.precision:
                    zeta_bad = cn * np.exp(-1j * (pn.astype(np.float32) - ref.phi_spl[m](xn).astype(np.float32)).astype(float))
                    for ch in range(3):
                        ok = rel_n[ch] > args.lo
                        if ok.sum() < 4:
                            for fi in (1, 2, 3):
                                out[gi, fi, ch, i0:i1] += (ratio[ch] * E0).real
                            continue
                        track32 = (c0t[ch] * E0).astype(np.complex64)                        # dense reference track, single
                        rho_n = zeta[ch, ok] / c0n[ch, ok]
                        out[gi, 1, ch, i0:i1] += (c0t[ch] * E0).real + (spline32(xn[ok], rho_n - 1.0, t) * track32).real
                        out[gi, 2, ch, i0:i1] += (spline32(xn[ok], rho_n, t) * track32).real
                        bad = CubicSpline(xn[ok], zeta_bad[ch, ok] / c0n[ch, ok])(np.clip(t, xn[ok][0], xn[ok][-1])) * c0t[ch]
                        out[gi, 3, ch, i0:i1] += (bad * E0).real
                    continue
                out[gi, 1, :, i0:i1] += ((w * ratio + (1 - w) * diff) * E0).real
                out[gi, 2, :, i0:i1] += (diff * E0).real
                out[gi, 3, :, i0:i1] += (CubicSpline(xn, cn, axis=-1)(t) * np.exp(-1j * CubicSpline(xn, pn)(t))).real
        # with --precision the last three columns are measured against the double ratio result
        base = [(own if (fi == 0 or not args.precision) else None) for fi in range(len(forms))]
        err = np.array([[np.sqrt(max(inner(out[gi, fi] - (own if base[fi] is not None else out[gi, 0]),
                                           out[gi, fi] - (own if base[fi] is not None else out[gi, 0])), 0.0))
                         for fi in range(len(forms))] for gi in range(len(grids))])
        worst[s] = np.maximum(worst[s], err)
    print(f"{len(trials)} proposals in {time.perf_counter() - tic:.0f} s")

    for s in args.scales:
        print(f"\n=== {s:g} step(s) from the reference: sqrt(<delta|delta>), worst over {len(NAMES)} parameters and "
              f"{args.num_random} random directions"
              f"\n{'grid':>13s} {'nodes':>6s} | " + " ".join(f"{name:>9s}" for name in forms))
        for gi, (label, g) in enumerate(grids):
            print(f"{label:>13s} {g.size:6d} | " + " ".join(f"{e:9.1e}" for e in worst[s][gi]))


if __name__ == "__main__":
    main()

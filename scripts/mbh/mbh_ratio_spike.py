"""SPIKE (throwaway): MBHB modes heterodyned with a reference, on the TDI-on-the-fly output.

``PhenomTHMTDIOnFlyWaveform`` holds, per mode s and TDI channel X, a complex envelope ``c`` and a
carrier ``phi`` on sparse nodes (``TDTDIOutput``); the template is ``sum_s Re[c exp(-i phi)]`` with
both splined to the data rate. Idea under test (user, 2026-12-03, as for the EMRI harmonics): keep
a REFERENCE's carrier dense, and describe a proposal by its envelope relative to that carrier,

    zeta_sX(t) = c_sX(t) exp(-i (phi_s(t) - phi0_s(t))),        template = h0 + sum_s Re[(zeta - c0) exp(-i phi0)]

where ``zeta - c0`` is interpolated (cubic spline) from FEWER nodes than the tracks themselves
need. No amplitude ratio is formed (an envelope passes through zero at a response null and for the
(2,1) mode). Nodes: every q-th node of the reference's own grid, which is dense at the merger.

Compared, for the same thinning q and the same interpolation, against the proposal's own
template (all its nodes):

* difference: ``zeta - c0`` from every q-th node (template = h0 + the interpolated difference);
* ratio: ``zeta / c0`` from every q-th node, times the DENSE reference ``c0 exp(-i phi0)`` (the
  user's multiplicative form); nodes where ``|c0|`` is below ``--null`` of its largest value are
  left out, since the ratio is not defined at a zero of the reference envelope;
* track alone: the proposal's own ``c`` and ``phi`` from every q-th of its nodes (no reference).

Inner product: frequency domain, a rough TDI-X noise shape on each channel (the harness's
``lisa_psd_x``; no cross terms), 1e-5 - 0.1 Hz. One step of a parameter: ``<dh|dh> = 1``.
Reported: sqrt(<delta|delta>), delta the error of the template: it is the standard deviation of
the error of ``logL`` over noise, and bounds the other error terms.

    PYTHONPATH=<phentax src> .venv/bin/python scripts/mbh/mbh_ratio_spike.py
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
THIN = (1, 2, 4, 8, 16, 32, 64, 128)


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
    p.add_argument("--scales", type=float, nargs="+", default=[1, 10, 100])
    p.add_argument("--num-random", type=int, default=2)
    p.add_argument("--null", type=float, default=1e-3,
                   help="ratio form: nodes where the reference envelope is below this share of its largest value are left out")
    p.add_argument("--seed", type=int, default=1)
    return p.parse_args()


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
    band = (f >= 1e-5) & (f <= 0.1)
    wgt = np.where(band, 1.0 / rep.lisa_psd_x(np.maximum(f, 1e-6)), 0.0) * 4.0 * DT / N

    def inner(a, b):
        return float(np.sum((np.fft.rfft(a, axis=-1) * np.conj(np.fft.rfft(b, axis=-1))).real * wgt))

    class Tracks:
        """The per-mode envelope and carrier of one template, with scipy splines of both."""

        def __init__(self, theta):
            B.get_td_signals(*[np.atleast_1d(v) for v in theta], td_settings=td)
            o = Rec.last
            self.x = rep.host(o.x)                                                         # (S, n)
            self.c = rep.host(o._tdi_amp) * np.exp(-1j * rep.host(o._tdi_phase))           # (S, 3, n)
            self.phi = rep.host(o._phase_ref)                                              # (S, n)
            self.S, self.n = self.x.shape
            self.c_spl = [CubicSpline(self.x[s], self.c[s], axis=-1) for s in range(self.S)]
            self.phi_spl = [CubicSpline(self.x[s], self.phi[s]) for s in range(self.S)]
            self.lo, self.hi = float(self.x[:, 0].max()), float(self.x[:, -1].min())

        def dense(self, i0, i1):
            """(3, i1 - i0): the template on the data samples i0..i1 from all nodes."""
            t = times[i0:i1]
            return sum((self.c_spl[s](t) * np.exp(-1j * self.phi_spl[s](t))).real for s in range(self.S))

    def span(a, b=None):
        lo, hi = (a.lo, a.hi) if b is None else (max(a.lo, b.lo), min(a.hi, b.hi))
        return int(np.searchsorted(times, lo, side="left")), int(np.searchsorted(times, hi, side="right"))

    tic = time.perf_counter()
    ref = Tracks(theta0)
    Tracks(theta0)
    tic = time.perf_counter()
    Tracks(theta0)
    t_call = time.perf_counter() - tic
    r0, r1 = span(ref)
    h0 = np.zeros((3, N))
    h0[:, r0:r1] = ref.dense(r0, r1)
    snr = np.sqrt(inner(h0, h0))
    dx = np.diff(ref.x[0])
    print(f"reference: {ref.S} modes x 3 channels, {ref.n} nodes per mode (spacing {dx.min():.1f} - {dx.max():.0f} s), "
          f"signal from day {(ref.lo - T0) / DAY:.2f} to {(ref.hi - T0) / DAY:.2f}, merger at day {args.tmerge_days:g}; "
          f"{N} samples of {DT:g} s; SNR {snr:.0f}; one template {t_call:.2f} s (CPU)")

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
    print("step with <dh|dh> = 1: " + ", ".join(f"{n} {sigma[n]:.2e}" for n in NAMES))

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

    print(f"\nsqrt(<delta|delta>) of the template (std of the logL error over noise), by nodes per mode"
          f"\n{'':>9s} {'':>5s} {'':>9s} {'outside':>8s} | ratio to the dense reference (complex, per mode and channel) "
          f"{'':>18s} | difference of envelopes relative to the reference carrier"
          f"\n{'direction':>9s} {'scale':>5s} {'<dh|dh>':>9s} {'common':>8s} | "
          + " ".join(f"{ref.n // q:>8d}" for q in THIN) + " | " + " ".join(f"{ref.n // q:>8d}" for q in THIN))
    worst = {}
    for label, s, th in trials:
        tr = Tracks(th)
        i0, i1 = span(tr, ref)
        t = times[i0:i1]
        dh_full = full(tr) - h0
        own = np.zeros((3, N))
        own[:, i0:i1] = tr.dense(i0, i1)
        dh = own - np.where((np.arange(N) >= i0) & (np.arange(N) < i1), h0, 0.0)
        n2 = inner(dh_full, dh_full)
        outside = np.sqrt(max(inner(dh_full - dh, dh_full - dh), 0.0))
        het = [np.zeros((3, N)) for _ in THIN]
        rat = [np.zeros((3, N)) for _ in THIN]
        alone = [np.zeros((3, N)) for _ in THIN]
        for m in range(ref.S):
            ph0 = ref.phi_spl[m](t)
            E0 = np.exp(-1j * ph0)
            c0t = ref.c_spl[m](t)                                                           # (3, n_t), the dense reference
            floor = args.null * np.abs(c0t).max(axis=-1)                                     # per channel
            for k, q in enumerate(THIN):
                # difference: (zeta - c0) at every q-th reference node inside the common span
                xn = ref.x[m][::q]
                xn = np.unique(np.concatenate([[t[0]], xn[(xn > t[0]) & (xn < t[-1])], [t[-1]]]))
                c0n = ref.c_spl[m](xn)
                zeta = tr.c_spl[m](xn) * np.exp(-1j * (tr.phi_spl[m](xn) - ref.phi_spl[m](xn)))
                het[k][:, i0:i1] += (CubicSpline(xn, zeta - c0n, axis=-1)(t) * E0).real
                # ratio: zeta / c0 on the same nodes, those where the reference envelope is near zero left out
                for ch in range(3):
                    ok = np.abs(c0n[ch]) > floor[ch]
                    if ok.sum() < 4:
                        rat[k][ch, i0:i1] += (c0t[ch] * E0).real
                        continue
                    rho = CubicSpline(xn[ok], zeta[ch, ok] / c0n[ch, ok])(np.clip(t, xn[ok][0], xn[ok][-1]))
                    rat[k][ch, i0:i1] += (rho * c0t[ch] * E0).real
                # track alone: the proposal's own envelope and carrier from every q-th of its nodes
                xo = tr.x[m][::q]
                if xo[-1] != tr.x[m][-1]:
                    xo = np.append(xo, tr.x[m][-1])
                sel = np.searchsorted(tr.x[m], xo)
                ca = CubicSpline(xo, tr.c[m][:, sel], axis=-1)(t)
                pa = CubicSpline(xo, tr.phi[m][sel])(t)
                alone[k][:, i0:i1] += (ca * np.exp(-1j * pa)).real
        e_het = [np.sqrt(max(inner(h - dh, h - dh), 0.0)) for h in het]
        e_rat = [np.sqrt(max(inner(h - own, h - own), 0.0)) for h in rat]
        e_alone = [np.sqrt(max(inner(h - own, h - own), 0.0)) for h in alone]
        print(f"{label:>9s} {s:5g} {n2:9.2f} {outside:8.1e} | " + " ".join(f"{e:8.1e}" for e in e_rat)
              + " | " + " ".join(f"{e:8.1e}" for e in e_het))
        w = worst.setdefault(s, [np.zeros(len(THIN)), np.zeros(len(THIN)), np.zeros(len(THIN))])
        w[0], w[1], w[2] = np.maximum(w[0], e_rat), np.maximum(w[1], e_het), np.maximum(w[2], e_alone)
    print("\nworst over the directions, by nodes per mode: " + " ".join(f"{ref.n // q:>8d}" for q in THIN))
    for s, (wr, wh, wa) in worst.items():
        print(f"scale {s:5g}  ratio to the dense reference   " + " ".join(f"{e:8.1e}" for e in wr))
        print(f"scale {s:5g}  difference of envelopes        " + " ".join(f"{e:8.1e}" for e in wh))
        print(f"scale {s:5g}  track alone (no reference)     " + " ".join(f"{e:8.1e}" for e in wa))


if __name__ == "__main__":
    main()

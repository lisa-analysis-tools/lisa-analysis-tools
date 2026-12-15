"""Reproduce the PhenomTHMTDIWaveform (reference) vs PhenomTHMTDIOnFlyWaveform mismatch.

A = PhenomTHMTDIWaveform      phentax h+/hx on the data dt grid -> pyResponseTDI (Lagrange, order N)
B = PhenomTHMTDIOnFlyWaveform phentax per-mode amp/phase -> TDTDIonTheFly (sparse TDI eval + spline)

Both are evaluated through ``get_td_signals(td_settings=<data grid>)`` so they land on the same
samples. Reports, per channel, the peak |B-A| and where it sits relative to merger, plus the
white-noise and PSD-weighted mismatch in frequency bands. Optionally saves the arrays (.npz) and a
merger-zoom plot.

Usage (from anywhere; needs the overlay env, see the job's ``wtpy`` wrapper):
    wtpy scripts/mbh/mbh_onfly_vs_pyresponse_repro.py [--m1 1e6 --m2 5e5 ...] [--out DIR]
                                                     [--onfly-kw '{"zero_inclination": true}']
                                                     [--phentax-kw '{"coarse_grain": true}']

``--onfly-kw`` / ``--phentax-kw`` are JSON dicts merged into the on-the-fly wrapper kwargs and its
phentax ``waveform_kwargs`` so hypotheses can be tested without editing this file.

``--backend`` (default ``cpu``) puts the data settings, the orbits, A and B on a lisatools backend
(``cuda12x``, ``cuda11x``, ...); results are copied to the host for the metrics, and the timings
include that copy, so they cover the device work.

``--ref-onset`` picks how the reference treats the template onset:
* ``ramp`` (default): A starts early (``--ref-start-freq``, so its own zeroed ``buffer_time`` lies
  before B's onset) and its h+/hx get B's raised-cosine onset ramp from B's first node. A and B then
  describe the same truncated signal and the numbers measure B's error over the whole signal.
* ``zeroed``: A as built. Its first ``buffer_time`` after the onset is zeroed while B ramps, so the
  onset dominates the full-band numbers (1e-10 white on the heavy default, 2.8e-7 light).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.modules.setdefault("scienceplots", None)

import numpy as np

from lisatools.detector import EqualArmlengthOrbits
from lisatools.domains import TDSettings
from lisatools.sources.bbh.waveform import PhenomTHMTDIOnFlyWaveform, PhenomTHMTDIWaveform
from lisatools.utils.constants import YRSID_SI

T0 = 97729089.327664  # awkward non-integer data start (mojito reference time), as in the tests
DT = 5.0
DAY = 86400.0

BASE_PHENTAX = dict(
    higher_modes=[21, 33, 44],
    include_negative_modes=True,
    t_low_fit=True,
    coarse_grain=False,
    atol=1e-12,
    rtol=1e-12,
)


def parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--m1", type=float, default=1.0e6)
    p.add_argument("--m2", type=float, default=5.0e5)
    p.add_argument("--s1z", type=float, default=0.3)
    p.add_argument("--s2z", type=float, default=-0.2)
    p.add_argument("--dist", type=float, default=3.0e4, help="luminosity distance [Mpc]")
    p.add_argument("--phi", type=float, default=0.7)
    p.add_argument("--inc", type=float, default=1.0)
    p.add_argument("--psi", type=float, default=0.4)
    p.add_argument("--ra", type=float, default=1.3)
    p.add_argument("--dec", type=float, default=-0.35)
    p.add_argument("--tmerge-days", type=float, default=20.0, help="merger time after T0 [days]")
    p.add_argument("--data-days", type=float, default=30.0, help="data window length [days]")
    p.add_argument("--tobs-days", type=float, default=30.0, help="phentax T (waveform duration) [days]")
    p.add_argument("--start-freq", type=float, default=2e-4, help="7e-5 gives a ~200 d inspiral, longer than --tobs-days")
    p.add_argument("--order", type=int, default=30)
    p.add_argument("--backend", type=str, default="cpu",
                   help="lisatools backend for the data settings, orbits, A and B (cpu, cuda12x, ...)")
    p.add_argument("--buffer-time", type=float, default=15_000)
    p.add_argument("--onfly-kw", type=str, default="{}")
    p.add_argument("--phentax-kw", type=str, default="{}")
    p.add_argument("--ref-phentax-kw", type=str, default="{}")
    p.add_argument("--ref-onset", choices=("ramp", "zeroed"), default="ramp",
                   help="reference onset: B's ramp on an early-started A, or A as built")
    p.add_argument("--ref-start-freq", type=float, default=1e-5,
                   help="start frequency of A with --ref-onset ramp [Hz] (capped by --tobs-days)")
    p.add_argument("--out", type=str, default=None, help="directory for npz + png (optional)")
    p.add_argument("--tag", type=str, default="run")
    return p.parse_args()


class RampedOnsetReference(PhenomTHMTDIWaveform):
    """A started early, with B's raised-cosine onset ramp applied to h+/hx from ``t_on``.

    ``t_on`` (B's first node, phentax frame) and ``taper`` (``B.onset_taper_time``) are set before
    the first call. The early start puts A's zeroed first ``buffer_time`` before B's onset.
    """

    t_on = None
    taper = None

    def wave_gen_batch(self, *args, **kwargs):
        t, hp, hc, *rest = super().wave_gen_batch(*args, **kwargs)
        xp = self.xp
        num_pad = rest[0] if rest else xp.zeros(t.shape[0], dtype=int)
        first = host(t[xp.arange(t.shape[0]), xp.asarray(num_pad, dtype=int)])
        # A zeroes its first buffer_time; its retarded reads reach ~600 s further
        if np.any(first + self.buffer_time + 600.0 >= self.t_on):
            raise ValueError(
                f"reference starts at {first.min():.0f} s, too late for B's onset at {self.t_on:.0f} s "
                f"(needs buffer_time + 600 s before it): lower --ref-start-freq or raise --tobs-days"
            )
        x = xp.clip((t - self.t_on) / self.taper, 0.0, 1.0)
        w = 0.5 * (1.0 - xp.cos(np.pi * x))
        return (t, hp * w, hc * w, *rest)


def host(x):
    """``x`` as a NumPy array (copied from the device for a CuPy array)."""
    return x.get() if hasattr(x, "get") else np.asarray(x)


def first_signal(s):
    """The channels of the first (only) source of a ``get_td_signals`` result, on the host."""
    return host(s[0].arr if hasattr(s, "__getitem__") else s.arr)


def build(args):
    N = int(round(args.data_days * DAY / DT))
    td = TDSettings(N, DT, t0=T0, force_backend=args.backend)
    orbits = EqualArmlengthOrbits(force_backend=args.backend)
    tobs = args.tobs_days * DAY

    common = dict(
        waveform_t0=T0,
        data_td_settings=td,
        tdi_generation="2nd generation",
        tdi_channels="XYZ",
        sampling_frequency=1.0 / DT,  # the wrappers' 0.4 Hz default disagrees with dt=5 s
        orbits=orbits,
        start_freq=args.start_freq,
        use_reference_time=True,
        force_backend=args.backend,
    )
    ref_wk = {**BASE_PHENTAX, **json.loads(args.ref_phentax_kw)}
    if args.ref_onset == "ramp":
        A = RampedOnsetReference(
            waveform_kwargs=ref_wk, Tobs=tobs, order=args.order, buffer_time=args.buffer_time,
            **{**common, "start_freq": args.ref_start_freq},
        )
    else:
        A = PhenomTHMTDIWaveform(
            waveform_kwargs=ref_wk, Tobs=tobs, order=args.order, buffer_time=args.buffer_time, **common
        )
    onfly_wk = {**BASE_PHENTAX, **json.loads(args.phentax_kw)}
    B = PhenomTHMTDIOnFlyWaveform(
        waveform_kwargs=onfly_wk, Tobs=tobs, **common,
        **{"merger_response": "onfly", "response_epoch": None, **json.loads(args.onfly_kw)},
    )
    return td, A, B


def params(args):
    p = [args.m1, args.m2, args.s1z, args.s2z, args.dist, args.phi, args.inc, args.psi, args.ra, args.dec,
         args.tmerge_days * DAY]
    return [np.atleast_1d(np.asarray(x, dtype=float)) for x in p]


def lisa_psd_x(f):
    """Rough TDI-X-like noise shape (SciRDv1 OMS + acc, no TDI transfer) for band weighting only."""
    f = np.maximum(f, 1e-6)
    L, c = 2.5e9, 299792458.0
    soms = (15e-12) ** 2 * (1 + (2e-3 / f) ** 4) * (2 * np.pi * f / c) ** 2
    sacc = (3e-15) ** 2 * (1 + (0.4e-3 / f) ** 2) * (1 + (f / 8e-3) ** 4) / (2 * np.pi * f * c) ** 2
    x = 2 * np.pi * f * L / c
    return 16 * np.sin(x) ** 2 * (soms + (3 + np.cos(2 * x)) * sacc)


def mismatch(a, b, f, w, lo, hi):
    m = (f >= lo) & (f < hi)
    if not m.any():
        return np.nan
    aa = np.sum(np.abs(a[..., m]) ** 2 * w[m])
    bb = np.sum(np.abs(b[..., m]) ** 2 * w[m])
    ab = np.sum((a[..., m] * np.conj(b[..., m])).real * w[m])
    if aa == 0 or bb == 0:
        return np.nan
    return 1 - ab / np.sqrt(aa * bb)


def main():
    args = parse()
    td, A, B = build(args)
    pr = params(args)
    if args.ref_onset == "ramp":
        A.t_on = float(host(B.get_amp_phase(*pr)[0])[0, 0])
        A.taper = B.onset_taper_time

    # the copy to the host waits for the device, so the timings cover the GPU work
    t = time.perf_counter()
    xa = first_signal(A.get_td_signals(*pr, td_settings=td))
    ta = time.perf_counter() - t
    t = time.perf_counter()
    xb = first_signal(B.get_td_signals(*pr, td_settings=td))
    tb = time.perf_counter() - t
    times = T0 + np.arange(td.N) * DT
    t_merge_abs = T0 + args.tmerge_days * DAY

    print(f"# {args.tag}: gen A {ta:.1f}s  B {tb:.1f}s   N={td.N}  dt={DT}  backend={args.backend}")
    print(f"# masses {args.m1:.3g},{args.m2:.3g}  inc={args.inc}  onfly_kw={args.onfly_kw}  phentax_kw={args.phentax_kw}")
    if args.ref_onset == "ramp":
        print(f"# reference: A from {args.ref_start_freq:g} Hz with B's {A.taper:.0f} s onset ramp from "
              f"t-tm={A.t_on:.0f} s (source frame)")
    else:
        print("# reference: A as built (first buffer_time after its onset zeroed)")
    res = xb - xa
    for ch, name in enumerate("XYZ"):
        amax = np.max(np.abs(xa[ch]))
        k = int(np.argmax(np.abs(res[ch])))
        ka = int(np.argmax(np.abs(xa[ch])))
        print(
            f"  {name}: max|A|={amax:.3e} at t-tm={times[ka]-t_merge_abs:+9.1f}s | max|B-A|={abs(res[ch,k]):.3e} "
            f"({abs(res[ch,k])/amax:.2e} rel) at t-tm={times[k]-t_merge_abs:+9.1f}s | "
            f"nonzero A [{np.flatnonzero(xa[ch])[[0,-1]] if xa[ch].any() else '-'}] "
            f"B [{np.flatnonzero(xb[ch])[[0,-1]] if xb[ch].any() else '-'}]"
        )

    fa = np.fft.rfft(xa, axis=-1)
    fb = np.fft.rfft(xb, axis=-1)
    f = np.fft.rfftfreq(td.N, DT)
    w_white = np.ones_like(f)
    w_psd = np.where(f > 0, 1 / lisa_psd_x(f), 0.0)
    bands = [(1e-5, 1e-4), (1e-4, 1e-3), (1e-3, 1e-2), (1e-2, 0.1), (1e-5, 0.1)]
    print("  mismatch 1-Re<A|B>/|A||B|  (white / PSD-weighted):")
    for lo, hi in bands:
        print(f"    [{lo:.0e},{hi:.0e}) Hz: {mismatch(fa, fb, f, w_white, lo, hi):.3e} / "
              f"{mismatch(fa, fb, f, w_psd, lo, hi):.3e}")

    if args.out:
        os.makedirs(args.out, exist_ok=True)
        np.savez(os.path.join(args.out, f"{args.tag}.npz"), times=times, A=xa, B=xb, t_merge=t_merge_abs)
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(3, 1, figsize=(11, 9))
        for i, win in enumerate([(-4000, 1500), (-400, 300)]):
            m = (times - t_merge_abs > win[0]) & (times - t_merge_abs < win[1])
            ax[i].plot(times[m] - t_merge_abs, xa[0, m], label="A pyResponse (ref)")
            ax[i].plot(times[m] - t_merge_abs, xb[0, m], "--", label="B on-the-fly")
            ax[i].plot(times[m] - t_merge_abs, res[0, m], label="B-A")
            ax[i].set_xlabel("t - t_merge [s]")
            ax[i].legend()
        ax[2].loglog(f, np.abs(fa[0]), label="|A|")
        ax[2].loglog(f, np.abs(fb[0] - fa[0]), label="|B-A|")
        ax[2].set_xlim(1e-5, 0.1)
        ax[2].legend()
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, f"{args.tag}.png"), dpi=110)
        print(f"  saved {args.out}/{args.tag}.npz/.png")


if __name__ == "__main__":
    main()

"""THROWAWAY SPIKE: heterodyned inner products for the summed-tracks EMRI template.

Not package code. Measures whether "relative binning in time, per component" reproduces the
inner products of the materialised track template (``EMRISparseSTFTWaveform.__call__``).

Model. With a reference template h0 (the best walker) whose components (harmonics) have the
tracks ``(amp0, phase0, f0, fdot0)`` per (component c, channel X, segment t), a proposal's
component is the reference's times a slow complex ratio. In a segment, with tau the time from
the segment midpoint,

    H_cX(theta) ~= r0 * [ H0_cX + x * H1_cX + (x^2 / 2 + i pi dfdot) * H2_cX ]
    r0 = (amp / amp0) exp i (phase - phase0),   x = 2 pi i (f - f0),   dfdot = fdot - fdot0

where ``Hp_cX`` is the windowed transform of ``tau^p`` times the reference component, computed
once per reference:

* track segments: H0 from the Fresnel kernel, H1 from its amplitude slope, H2 from a central
  difference in fdot;
* dense segments (the linear chirp fails for the reference, its tracks still cover the
  segment): window + FFT of ``tau^p`` times the exact per-harmonic time series.

Segments the reference's tracks do not cover (the plunge) are left out: they stay exact.
"Order" below is the highest p kept. The likelihood is expanded about the reference,

    logL - logL0 = <d - h0 | dh> - 1/2 <dh | dh>,      dh = h - h0 = sum g_p Hp

so the data enter through sums ``D_p = <d - h0 | Hp>`` per (c, X, t) and the quadratic term
through pair sums ``B_pq = <Hp_cX | Hq_c'Y>`` per segment, both computed once per reference.

Second model (``--model carrier``, the default). The ratio above is built from
``(amp, phase, f, fdot)`` and breaks where a channel's response has a null (the phase swings,
``f`` and ``fdot`` spike). Instead the reference supplies only its phase, and the proposal
enters through the difference of the complex envelopes, which is smooth through nulls:

    positive-frequency signal of (c, X) = z_cX(t) exp(i s (Phi0_c(t) + r0_cX(t))),
    z_cX = (amp / 2) exp(i s ((Phi_c - Phi0_c) + (r - r0))),      z0_cX = amp0 / 2  (real)
    dh_cX = FT[w (z - z0) exp(i s (Phi0_c + r0_cX))]

``Phi_c`` is the exact carrier of the harmonic, ``amp`` (signed) and ``r`` the splined TDI
amplitude and residual phase of the track source, ``s`` the sign of the carrier rate.
``z - z0`` is fitted per segment by Legendre polynomials of degree < P from a few nodes, and
the basis is ``Hp_cX = FT[w L_p(u) exp(i s (Phi0_c + r0_cX))]`` by FFT: no Fresnel kernel, no
``f``/``fdot``, track and dense segments alike. The residual phase must be in the basis: near
a plunge it runs through several radians per segment (Doppler delay times a fast ``f``). The
amplitude and phase splines are rebuilt here with the phase unwrapped modulo pi (a pi step of
the phase at a TDI null becomes a sign change of the amplitude), which the package's splines
do not do.

The script scans proposals away from the reference and compares with the exact numbers from
the materialised template, for orders 0/1/2 and for restricted pair lists.

    python scripts/emri/het_inner_products_spike.py                       # 8 d, no plunge
    python scripts/emri/het_inner_products_spike.py --preset plunging
"""

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_sparse_stft_vs_dense as cmp  # noqa: E402

DAY = 86400.0
SCAN = ("m1", "m2", "a", "p0", "e0", "dist", "qK", "phiK", "Phi_phi0", "Phi_r0", "ra", "dec")
GAPS = (-1, 0, 2, 5, 10)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--preset", choices=sorted(cmp.PRESETS), default="nonplunging")
    p.add_argument("--days", type=float, default=None)
    p.add_argument("--eps", type=float, default=1e-3, help="FEW mode_selection_threshold of the reference")
    p.add_argument("--snr", type=float, default=50.0, help="the distance is rescaled to this SNR")
    p.add_argument("--stft-dt", type=float, default=21600.0)
    p.add_argument("--cubic-tol", type=float, default=0.03)
    p.add_argument("--n-side", type=int, default=30)
    p.add_argument("--sparse-dt", type=float, default=43200.0, help="largest spacing of the response grid [s]")
    p.add_argument("--tdi-fallback", action="store_true",
                   help="dense segments of the exact template from the per-harmonic TDI-on-the-fly "
                        "kernel (default: modes -> h+, hx -> production response, 20x cheaper)")
    p.add_argument("--model", choices=("carrier", "ratio"), default="carrier")
    p.add_argument("--degree", type=int, default=3, help="carrier model: highest polynomial degree of the envelope")
    p.add_argument("--exact-fill", action="store_true",
                   help="reference and 'exact' templates filled from the exact time series in every het "
                        "segment (no Fresnel fill): the pure error of the expansion")
    p.add_argument("--params", nargs="+", default=list(SCAN), choices=SCAN)
    p.add_argument("--scales", type=float, nargs="+", default=[0.3, 1, 3, 10, 30, 100, 300, 1000])
    p.add_argument("--num-random", type=int, default=4, help="random all-parameter directions per scale")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--out", default=None, help="npz with the table (default: none)")
    return p.parse_args()


def host(a):
    return a.get() if hasattr(a, "get") else np.asarray(a)


class Setup:
    """The sparse waveform, its grid and the noise matrix in XYZ."""

    def __init__(self, args):
        from lisatools.detector import EqualArmlengthOrbits
        from lisatools.domains import TDSettings
        from lisatools.sources.emri.response import EMRI_INSPIRAL_KWARGS, EMRI_SUM_KWARGS
        from lisatools.sources.emri.waveform import EMRISparseSTFTWaveform
        from lisatools.stft_tracks import STFTTrackAccumulator
        from lisatools.utils.utility import AET, tukey

        preset = cmp.PRESETS[args.preset]
        self.params = dict(cmp.PARAM_DEFAULTS)
        self.params.update({k: v for k, v in preset.items() if k != "days"})
        days = args.days or preset["days"]
        dt, t0, alpha = 10.0, 2.0e7, 0.5
        self.wf = wf = EMRISparseSTFTWaveform(
            orbits=EqualArmlengthOrbits(force_backend="cpu"),
            waveform_class="FastKerrEccentricEquatorialFlux",
            waveform_kwargs=dict(inspiral_kwargs=dict(EMRI_INSPIRAL_KWARGS), sum_kwargs=dict(EMRI_SUM_KWARGS)),
            waveform_t0=t0 - DAY, data_td_settings=TDSettings(N=int(round(days * DAY / dt)), dt=dt, t0=t0),
            sampling_frequency=1.0 / dt, tdi_generation="2nd generation", tdi_channels="XYZ",
            tukey_alpha=alpha, stft_dt=args.stft_dt, freq_min=1e-4, freq_max=3e-2,
            cubic_tol=args.cubic_tol, n_side=args.n_side, sparse_dt=args.sparse_dt,
            fallback_via_polarizations=not args.tdi_fallback, force_backend="cpu",
            linear_envelope=False)   # as recorded: the constant-amplitude template and accumulator
        self.response, self.acc = wf._sparse_setup()
        acc = self.acc
        self.acc_slope = STFTTrackAccumulator(acc.window_length, acc.f_min, acc.num_freqs, acc.window_alpha,
                                              window_samples=acc.window_samples, linear_envelope=True)
        self.T, self.dt, self.nper = acc.window_length, dt, wf.nperseg
        self.num_seg = wf.domain_settings.N // wf.nperseg
        self.seg_start = wf._sample_times(np.arange(self.num_seg) * wf.nperseg)
        self.t_mid = self.seg_start + 0.5 * self.T
        self.window = host(tukey(self.nper, alpha=alpha))
        self.freqs = acc.f_min + acc.df * np.arange(acc.num_freqs)
        self.bin_lo = int(round(acc.f_min * self.T))
        # noise: diagonal A/E/T pixel weights -> a 3x3 matrix per bin in XYZ
        ns = argparse.Namespace(tdi_generation="2nd", stft_dt=self.T)
        w_aet = cmp.noise_weights(ns, self.freqs, self.window)[:, 0, :]                 # (3, NF)
        eye = np.eye(3)
        self.M = np.stack(AET(eye[0], eye[1], eye[2]))                                  # (A, X)
        self.w_aet = w_aet
        self.Winv = np.einsum("ax,ay,ak->xyk", self.M, self.M, w_aet)                   # (X, Y, NF)

    def inner_seg(self, a, b):
        """Re <a|b> per segment, (NT,), of (3, NT, NF) arrays in XYZ (factor 2 as in the
        comparison script)."""
        return 2.0 * np.real(np.einsum("xtk,xyk,ytk->t", np.conj(a), self.Winv, b))

    def modes_of(self, params, eps):
        m1, m2, a, p0, e0, x0, dist, qK, phiK, Pp, Pt, Pr, ra, dec = params
        qS, phiS = self.wf.convert_sky_coords(ra, dec)
        H = self.response.few_holder((m1, m2, a, p0, e0, x0, dist, qS, phiS, qK, phiK, Pp, Pt, Pr),
                                     mode_selection_threshold=eps)
        return [(int(l), int(m), int(k), int(n)) for l, m, k, n in zip(H.ls, H.ms, H.ks, H.ns)]

    def evaluate(self, params, modes, fill=True, frozen_mode=None):
        """Tracks at the segment midpoints (and the materialised template) of one proposal.

        ``frozen_mode`` (NT,): also ``h_frozen``, the template with every segment filled the
        way the reference fills it (1 tracks, 2 exact series), whatever the proposal's own
        classification says; ``flips`` counts the segments where the two differ.
        """
        from lisatools.stft_tracks import stft_templates_from_tracks, track_half_width

        wf = self.wf
        t = time.perf_counter()
        source, _, _ = wf._track_source(*params, mode_selection=modes)
        tracks = tuple(host(v) for v in source.eval_tracks(wf.xp.asarray(self.t_mid)))
        t_front = time.perf_counter() - t
        t_lo, t_hi = (np.asarray(host(v), dtype=float) for v in source.track_span())
        cover = (self.seg_start >= t_lo.max()) & (self.seg_start + self.T <= t_hi.min())
        cover &= np.all([np.isfinite(v).all(axis=(0, 1)) for v in tracks], axis=0)
        out = dict(tracks=tracks, source=source, t_front=t_front, cover=cover)
        if fill:
            t = time.perf_counter()
            h, info = stft_templates_from_tracks(
                source, self.acc, self.seg_start, wf.dt, n_side=wf.n_side, cubic_tol=wf.cubic_tol,
                max_half_width=wf.max_half_width, window=wf.xp.asarray(self.window), return_info=True)
            out.update(h=host(h)[0], mode=info["mode"][0], half_width=info["half_width"],
                       t_fill=time.perf_counter() - t)
        if fill and frozen_mode is not None:
            mode = out["mode"]
            hf = out["h"].copy()
            to_tracks = np.flatnonzero((frozen_mode == 1) & (mode == 2) & cover)
            to_dense = np.flatnonzero((frozen_mode == 2) & (mode == 1))
            if to_tracks.size:
                amp, ph, f, fd = tracks
                hw = np.full(amp.shape[::2], -1, dtype=np.int32)
                hw[:, to_tracks] = track_half_width(fd, self.T, wf.n_side)[:, to_tracks]
                hf[:, to_tracks] = host(self.acc(amp, ph, f, fd, half_width=hw))[0][:, to_tracks]
            if to_dense.size:
                offs = np.arange(self.nper) * self.dt
                tt = (self.seg_start[to_dense][:, None] + offs[None, :]).reshape(-1)
                x = host(source.td_channels(0, wf.xp.asarray(tt))).reshape(3, to_dense.size, self.nper)
                spec = self.dt * np.fft.rfft(x * self.window, axis=-1)
                hf[:, to_dense] = spec[..., self.bin_lo:self.bin_lo + self.acc.num_freqs]
            out.update(h_frozen=hf, flips=int(to_tracks.size + to_dense.size))
        return out


def exact_component_spectra(su, source, segs, orders=(0, 1, 2)):
    """``(len(orders), C, 3, len(segs), NF)``: window + FFT of ``tau^p`` times the exact
    per-harmonic channel series (TDI-on-the-fly kernel) in the segments ``segs``."""
    offs = np.arange(su.nper) * su.dt
    tau = offs - 0.5 * su.T
    t = (su.seg_start[segs][:, None] + offs[None, :]).reshape(-1)
    x = host(su.response.td_channels(source.items[0], t, sum_subs=False, stop_taper=source.stop_taper))
    x = x.reshape(x.shape[0], x.shape[1], len(segs), su.nper)
    out = []
    for p in orders:
        spec = su.dt * np.fft.rfft(x * (su.window * tau ** p), axis=-1)
        out.append(spec[..., su.bin_lo:su.bin_lo + su.acc.num_freqs])
    return np.stack(out)


def reference_basis(su, ref, hetseg):
    """``H[p, c, X, t, k]`` for p = 0, 1, 2 in the segments ``hetseg`` of the reference."""
    amp, ph, f, fd = ref["tracks"]
    C = amp.shape[0]
    rows = np.arange(C, dtype=np.int32)
    hw = ref["half_width"]
    kw = dict(component_row=rows, num_rows=C, half_width=hw)
    H0 = host(su.acc(amp, ph, f, fd, **kw))
    s = 1.0 / su.T
    H1 = (host(su.acc_slope(amp, ph, f, fd, slope=np.full_like(amp, s), **kw)) - H0) / s
    eps = 1e-2 / (np.pi * (0.5 * su.T) ** 2)
    sgn = np.where(f < 0, -1.0, 1.0)[..., None]
    H2 = host(su.acc(amp, ph, f, fd + eps, **kw))
    H2 -= host(su.acc(amp, ph, f, fd - eps, **kw))
    H2 /= 2j * np.pi * eps * sgn
    H = np.stack([H0, H1, H2])
    del H0, H1, H2
    dense = np.flatnonzero(hetseg & (ref["mode"] == 2))
    t_dense = 0.0
    if dense.size:
        t = time.perf_counter()
        H[:, :, :, dense, :] = exact_component_spectra(su, ref["source"], dense)
        t_dense = time.perf_counter() - t
    return H, t_dense


def coefficients(tracks, tracks0):
    """``g[p, c, X, t]`` with dh_cX = sum_p g_p Hp_cX."""
    amp, ph, f, fd = tracks
    amp0, ph0, f0, fd0 = tracks0
    s = np.where(f0 < 0, -1.0, 1.0)
    ok = amp0 != 0
    r0 = np.where(ok, amp / np.where(ok, amp0, 1.0), 0.0) * np.exp(1j * s * (ph - ph0))
    x = 2j * np.pi * s * (f - f0)
    y = 0.5 * x * x + 1j * np.pi * s * (fd - fd0)
    return np.stack([r0 - 1.0, r0 * x, r0 * y])


class Envelope:
    """Signed amplitude and residual phase of every (component, channel) of a track source,
    re-splined on its response grid with the phase unwrapped modulo pi: each step is taken
    relative to the linear extrapolation of the two knots before it, and a multiple of pi is
    moved into the sign of the amplitude."""

    def __init__(self, source):
        from scipy.interpolate import CubicSpline

        out = self.out = source._out
        x = host(out.x)
        if not np.allclose(x, x[0]):
            raise RuntimeError("one response grid per template expected")
        x = x[0]
        S, nch, nk = out.num_sub, out.nch, x.size
        amp = host(out._amp_spl.y_flat).reshape(S, nch, -1)[..., :nk].copy()
        res = host(out._res_spl.y_flat).reshape(S, nch, -1)[..., :nk].copy()
        self.pi_steps = 0
        for k in range(1, nk):
            pred = res[..., k - 1]
            if k > 1:
                pred = pred + (res[..., k - 1] - res[..., k - 2]) * (x[k] - x[k - 1]) / (x[k - 1] - x[k - 2])
            n = np.rint((res[..., k] - pred) / np.pi)
            self.pi_steps += int((n != 0).sum())
            res[..., k:] -= np.pi * n[..., None]
            amp[..., k:] *= np.where(n % 2 == 0, 1.0, -1.0)[..., None]
        self.x = x
        self._amp, self._res = CubicSpline(x, amp, axis=-1), CubicSpline(x, res, axis=-1)

    def __call__(self, t):
        """``(amp (C, nch, M), r (C, nch, M), carrier (C, M))`` at the absolute times ``t``."""
        t = np.clip(np.asarray(t, dtype=float), self.x[0], self.x[-1])
        return self._amp(t), self._res(t), host(self.out.carrier(self.out.xp.asarray(t)))


def legendre(P, u):
    return np.stack([np.polynomial.legendre.Legendre.basis(p)(u) for p in range(P)])


def carrier_basis(su, env0, hetseg, P):
    """``H[p, c, X, t, k] = FT[w L_p(u) exp(i s (Phi0_c + r0_cX))]`` and the sign ``s[c, t]`` of
    the carrier rate."""
    offs = np.arange(su.nper) * su.dt
    L = legendre(P, (offs - 0.5 * su.T) / (0.5 * su.T)) * su.window
    C, nch = env0.out.num_sub, env0.out.nch
    H = np.zeros((P, C, nch, su.num_seg, su.acc.num_freqs), dtype=np.complex128)
    sgn = np.ones((C, su.num_seg))
    for j in np.flatnonzero(hetseg):
        _, r0, car = env0(su.seg_start[j] + offs)
        sgn[:, j] = np.where(car[:, -1] < car[:, 0], -1.0, 1.0)
        E = np.exp(1j * sgn[:, j, None, None] * (car[:, None, :] + r0))
        H[:, :, :, j, :] = su.dt * np.fft.fft(L[:, None, None, :] * E[None], axis=-1)[..., su.bin_lo:su.bin_lo + su.acc.num_freqs]
    return H, sgn


class CarrierCoefficients:
    """``g[p, c, X, t]``: Legendre coefficients of the envelope difference ``z - z0``."""

    def __init__(self, su, env0, sgn, P, num_nodes=None):
        self.env0, self.P = env0, P
        u, w = np.polynomial.legendre.leggauss(num_nodes or P + 2)
        self.t_nodes = (su.t_mid[:, None] + 0.5 * su.T * u[None, :]).reshape(-1)        # (NT * n,)
        self.proj = (2 * np.arange(P)[:, None] + 1) / 2 * w[None, :] * legendre(P, u)   # (P, n)
        self.s = np.repeat(sgn, u.size, axis=1)[:, None, :]                             # (C, 1, NT * n)
        self.a0, self.r0, self.car0 = env0(self.t_nodes)
        self.shape = (sgn.shape[0], self.a0.shape[1], sgn.shape[1], u.size)

    def __call__(self, env):
        a, r, car = env(self.t_nodes)
        z = 0.5 * a * np.exp(1j * self.s * ((r - self.r0) + (car - self.car0)[:, None, :]))
        return np.einsum("pn,cxtn->pcxt", self.proj, (z - 0.5 * self.a0).reshape(self.shape))


def carrier_self_checks(su, ref, env0, H, sgn, hetseg):
    """Conventions and track accuracy: the exact per-harmonic series against the track signal
    of the package's splines and of the unwrapped ones; the envelope model against the
    template in dense segments."""
    offs = np.arange(su.nper) * su.dt
    src = ref["source"]
    het = np.flatnonzero(hetseg)
    picks = sorted({int(het[len(het) // 4]), int(het[len(het) // 2]), int(het[-8]), int(het[-3]), int(het[-1])})
    print(f"  unwrapped splines: {env0.pi_steps} pi steps of the residual phase moved into the amplitude sign")
    print("  relative error of the track signal against the exact per-harmonic series (all components):")
    for j in picks:
        t = su.seg_start[j] + offs
        ex = host(su.response.td_channels(src.items[0], t, sum_subs=False, stop_taper=src.stop_taper))
        a, r, car = (host(v) for v in src._out.eval_spline_vals(src._out.xp.asarray(t)))
        pk = np.real(a * np.exp(-1j * (r + car[:, None, :])))
        a, r, car = env0(t)
        mine = np.real(a * np.exp(-1j * (r + car[:, None, :])))
        nrm = np.linalg.norm(ex * su.window)
        spec = su.dt * np.fft.fft(su.window * 0.5 * a * np.exp(1j * sgn[:, j, None, None] * (r + car[:, None, :])), axis=-1)
        spec = spec[..., su.bin_lo:su.bin_lo + su.acc.num_freqs].sum(axis=0)
        print(f"    segment {j:3d} (mode {ref['mode'][j]}): package splines {np.linalg.norm((pk - ex) * su.window) / nrm:.1e}, "
              f"unwrapped {np.linalg.norm((mine - ex) * su.window) / nrm:.1e}; envelope model vs template "
              f"{np.linalg.norm(spec - ref['h'][:, j]) / np.linalg.norm(ref['h'][:, j]):.1e}")


def self_checks(su, ref, H, hetseg):
    """Conventions: sum of H0 == template; H0/H1/H2 against a dense synthesis of one chirp;
    the expansion against the kernel for a perturbed track; the kernel against the exact
    per-harmonic spectrum."""
    amp, ph, f, fd = ref["tracks"]
    tr = ref["mode"] == 1
    de = hetseg & (ref["mode"] == 2)
    summed = H[0].sum(axis=0)
    scale = np.abs(ref["h"]).max()
    print(f"  sum_c H0 vs template: track segments {np.abs(summed[:, tr] - ref['h'][:, tr]).max() / scale:.1e}"
          + (f", dense segments {np.abs(summed[:, de] - ref['h'][:, de]).max() / scale:.1e}" if de.any() else ""))
    print(f"  components with f0 < 0: {int((f < 0).any(axis=(1, 2)).sum())} of {amp.shape[0]}")
    c = int(np.argmax(np.abs(amp).max(axis=(1, 2))))
    t = int(np.flatnonzero(tr)[len(np.flatnonzero(tr)) // 2])
    X = 0
    tau = np.arange(su.nper) * su.dt - 0.5 * su.T
    sg = -1.0 if f[c, X, t] < 0 else 1.0
    z = amp[c, X, t] * np.exp(1j * sg * (ph[c, X, t] + 2 * np.pi * f[c, X, t] * tau + np.pi * fd[c, X, t] * tau ** 2))
    for p in range(3):
        S = 0.5 * su.dt * np.fft.fft(su.window * z * tau ** p)[su.bin_lo:su.bin_lo + su.acc.num_freqs]
        band = np.abs(H[0, c, X, t]) > 0
        print(f"  H{p} of component {c}, segment {t} vs dense synthesis of the chirp: "
              f"{np.abs(H[p, c, X, t] - S)[band].max() / np.abs(S).max():.1e}")
    # the kernel's moments against the exact per-harmonic series, in one track segment
    E = exact_component_spectra(su, ref["source"], np.array([t]))[:, :, :, 0, :]
    num = np.linalg.norm((H[:, :, :, t, :] - E).reshape(3, -1), axis=1)
    print(f"  kernel vs exact per-harmonic series, segment {t}, all components: relative error H0/H1/H2 = "
          + " / ".join(f"{v:.1e}" for v in num / np.linalg.norm(E.reshape(3, -1), axis=1)))
    # expansion against the kernel itself
    rng = np.random.default_rng(0)
    rows = np.arange(amp.shape[0], dtype=np.int32)
    for dfT in (1e-3, 1e-2, 1e-1):
        tr2 = (amp * 1.01, ph + 0.3, f + dfT / su.T * rng.uniform(-1, 1, f.shape),
               fd + 0.3 * dfT / su.T ** 2 * rng.uniform(-1, 1, f.shape))
        K = host(su.acc(*tr2, component_row=rows, num_rows=amp.shape[0], half_width=ref["half_width"]))
        g = coefficients(tr2, ref["tracks"])
        errs = []
        for order in range(3):
            approx = H[0] + np.einsum("pcxt,pcxtk->cxtk", g[:order + 1], H[:order + 1])
            errs.append(np.linalg.norm((approx - K)[:, :, tr]) / np.linalg.norm(K[:, :, tr]))
        print(f"  expansion vs kernel, |df| T <= {dfT:g} bins: relative error order 0/1/2 = "
              + " / ".join(f"{e:.1e}" for e in errs))


class Sums:
    """Everything precomputed per reference: data sums and pair sums over the het segments."""

    def __init__(self, su, H, hetseg, d, h0, tracks0):
        self.su, self.hetseg = su, hetseg
        P, C = H.shape[:2]
        self.P, self.C = P, C
        t = time.perf_counter()
        u = lambda a: np.einsum("xyk,ytk->xtk", su.Winv, a)                    # noqa: E731
        self.D_res = np.einsum("xtk,pcxtk->pcxt", np.conj(u(d - h0)), H)
        self.t_data = time.perf_counter() - t
        self.D_d = np.einsum("xtk,pcxtk->pcxt", np.conj(u(d)), H)
        self.D_h0 = np.einsum("xtk,pcxtk->pcxt", np.conj(u(h0)), H)
        t = time.perf_counter()
        NT = H.shape[3]
        self.B = np.zeros((NT, 3, 3, P, C, P, C), dtype=np.complex128)
        for j in np.flatnonzero(hetseg):
            V = H[:, :, :, j, :].reshape(P * C, 3, -1)
            for X in range(3):
                for Y in range(3):
                    self.B[j, X, Y] = (np.conj(V[:, X]) @ (su.Winv[X, Y] * V[:, Y]).T).reshape(P, C, P, C)
        self.t_pairs = time.perf_counter() - t
        # distance between the bands of two components in a segment, in bins (0: they touch)
        f0, fd0 = tracks0[2], tracks0[3]
        fb = np.abs(f0).mean(axis=1) * su.T                                    # (C, NT)
        sw = 0.5 * np.abs(fd0).max(axis=1) * su.T ** 2
        gap = np.maximum(np.abs(fb[:, None] - fb[None, :]) - sw[:, None] - sw[None, :], 0.0)       # (C, C, NT)
        self.gap = np.moveaxis(gap, -1, 0)                                     # (NT, C, C)
        self.dh0 = su.inner_seg(d, h0)
        self.hh0 = su.inner_seg(h0, h0)

    def pair_terms(self, g):
        """``Q[t, c, c', p, q]``: the (c, c') term of <dh|dh> in segment t from orders (p, q)."""
        return 2.0 * np.real(np.einsum("pcxt,txypcqd,qdyt->tcdpq", np.conj(g), self.B, g))

    def pair_mask(self, pair_gap):
        if pair_gap < 0:
            return np.broadcast_to(np.eye(self.C, dtype=bool), self.gap.shape)
        return self.gap <= pair_gap

    def lin_seg(self, g, D, order):
        return 2.0 * np.real(np.sum(g[:order + 1] * D[:order + 1], axis=(0, 1, 2)))


def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    su = Setup(args)
    names = cmp.PARAM_NAMES
    theta0 = np.array([su.params[n] for n in names], dtype=float)
    print(f"preset {args.preset}: {su.num_seg} segments of {su.T:g} s, {su.acc.num_freqs} bins, eps {args.eps:g}, "
          f"n_side {args.n_side}, cubic_tol {args.cubic_tol:g}")

    modes = su.modes_of(theta0, args.eps)
    ref = su.evaluate(theta0, modes)
    snr = np.sqrt(su.inner_seg(ref["h"], ref["h"]).sum())
    theta0[names.index("dist")] *= snr / args.snr
    ref = su.evaluate(theta0, modes)
    hetseg = ((ref["mode"] == 1) | (ref["mode"] == 2)) & ref["cover"]
    frozen = np.where(hetseg, 2, ref["mode"]) if args.exact_fill else ref["mode"]
    if args.exact_fill:
        ref["h"] = su.evaluate(theta0, modes, frozen_mode=frozen)["h_frozen"]
        print("exact fill: every het segment of the reference and of the 'exact' templates is filled from the "
              "exact time series")
    h0 = ref["h"]
    hh_seg = su.inner_seg(h0, h0)
    snr = np.sqrt(hh_seg.sum())
    C = ref["tracks"][0].shape[0]
    kinds = dict(tracks=ref["mode"] == 1, dense=hetseg & (ref["mode"] == 2), exact=(ref["mode"] == 2) & ~hetseg)
    print(f"reference: {len(modes)} FEW modes, {C} components, SNR {snr:.1f} "
          f"(dist {theta0[names.index('dist')]:.4g}); zero segments {int((ref['mode'] == 0).sum())}")
    for k, sel in kinds.items():
        note = dict(tracks="heterodyned, Fresnel basis", dense="heterodyned, exact per-harmonic basis",
                    exact="not heterodyned (tracks do not cover the segment)")[k]
        print(f"  {k:6s} segments: {int(sel.sum()):4d}, share of <h|h> {hh_seg[sel].sum() / snr ** 2:.4f}  ({note})")
    print(f"timing of one exact template: front end (FEW + sparse response + tracks) "
          f"{ref['t_front'] * 1e3:.0f} ms, fill {ref['t_fill'] * 1e3:.0f} ms")

    swapped = np.where(ref["mode"] == 1, 2, ref["mode"])
    chk = su.evaluate(theta0, modes, frozen_mode=swapped if not args.exact_fill else ref["mode"])
    print(f"today's template, Fresnel fill vs exact fill of its track segments: mismatch "
          f"{1 - su.inner_seg(chk['h_frozen'], h0)[hetseg].sum() / np.sqrt(su.inner_seg(h0, h0)[hetseg].sum() * su.inner_seg(chk['h_frozen'], chk['h_frozen'])[hetseg].sum()):.2e}"
          f" over the het segments ({chk['flips']} segments swapped)")
    del chk

    t = time.perf_counter()
    if args.model == "ratio":
        H, t_dense = reference_basis(su, ref, hetseg)
        H[:, :, :, ~hetseg, :] = 0.0
        t_basis = time.perf_counter() - t
        print(f"reference basis {H.shape} ({H.nbytes / 1e6:.0f} MB) in {t_basis:.2f} s "
              f"(of which exact per-harmonic series {t_dense:.2f} s); self-checks:")
        self_checks(su, ref, H, hetseg)
        P = 3
        coeffs = lambda ev: coefficients(ev["tracks"], ref["tracks"])              # noqa: E731
    else:
        P = args.degree + 1
        env0 = Envelope(ref["source"])
        Hc, sgn = carrier_basis(su, env0, hetseg, P)
        t_basis = time.perf_counter() - t
        print(f"carrier basis {Hc.shape} ({Hc.nbytes / 1e6:.0f} MB) in {t_basis:.2f} s (reference phase only, no kernel); "
              f"components with a negative carrier rate: {int((sgn < 0).any(axis=1).sum())}; self-checks:")
        carrier_self_checks(su, ref, env0, Hc, sgn, hetseg)
        H = Hc
        cc = CarrierCoefficients(su, env0, sgn, P)
        coeffs = lambda ev: cc(Envelope(ev["source"]))                             # noqa: E731

    def exact_delta(theta):
        ev = su.evaluate(theta, modes, frozen_mode=frozen)
        return ev, su.inner_seg(ev["h_frozen"] - h0, ev["h_frozen"] - h0)[hetseg].sum()

    # the step of each parameter at which <dh|dh> = 1
    sigma = {}
    for n in SCAN:
        i = names.index(n)
        step = 1e-7 * max(abs(theta0[i]), 1.0)
        for _ in range(6):
            th = theta0.copy()
            th[i] += step
            n2 = exact_delta(th)[1]
            if 1e-3 <= n2 <= 0.3:
                break
            step *= 0.3 / np.sqrt(max(n2, 1e-12)) if n2 > 0 else 10.0
        sigma[n] = step / np.sqrt(n2)
    print("step with <dh|dh> = 1: " + ", ".join(f"{n} {sigma[n]:.2e}" for n in SCAN))

    # data: an injection about one such step away from the reference, plus noise
    inj = theta0.copy()
    for n in SCAN:
        inj[names.index(n)] += sigma[n] * rng.normal() / np.sqrt(len(SCAN))
    h_inj = su.evaluate(inj, modes, frozen_mode=frozen)["h_frozen"]
    var = 1.0 / su.w_aet                                                    # (A, NF)
    noise_aet = np.sqrt(0.5 * var)[:, None, :] * (rng.normal(size=h0.shape) + 1j * rng.normal(size=h0.shape))
    d = h_inj + np.einsum("xa,atk->xtk", np.linalg.inv(su.M), noise_aet)
    print(f"data: injection with <h_inj - h0|h_inj - h0> = {su.inner_seg(h_inj - h0, h_inj - h0).sum():.2f}, "
          f"<d - h0|d - h0> / pixels = {su.inner_seg(d - h0, d - h0).sum() / (2 * h0.size):.3f}")

    sums = Sums(su, H, hetseg, d, h0, ref["tracks"])
    logl0_seg = sums.dh0 - 0.5 * sums.hh0
    pairs = {gp: sums.pair_mask(gp)[hetseg] for gp in GAPS}
    print(f"sums: data sums {sums.t_data:.2f} s, pair sums {sums.t_pairs:.2f} s ({sums.B.nbytes / 1e6:.0f} MB, all pairs)")
    print("  partners per component and segment (itself included): " + ", ".join(
        f"gap<={gp}: {pairs[gp].sum() / (C * hetseg.sum()):.1f}" if gp >= 0 else f"same: 1.0" for gp in GAPS)
        + f", all: {C}")

    # proposals
    proposals = []
    for n in args.params:
        for s in args.scales:
            th = theta0.copy()
            th[names.index(n)] += s * sigma[n]
            proposals.append((n, s, th))
    for s in args.scales:
        for r in range(args.num_random):
            th = theta0.copy()
            for n in SCAN:
                th[names.index(n)] += s * sigma[n] * rng.normal() / np.sqrt(len(SCAN))
            proposals.append((f"random{r}", s, th))

    is_dense = ref["mode"] == 2
    head = (f"{'direction':>10} {'scale':>6} {'<dh|dh>':>9} {'dlogL':>10} | "
            + " ".join(f"{'err o' + str(o):>9}" for o in range(P)) + f" | {'top dense':>9} | "
            + " ".join(f"{'q gap' + str(gp):>9}" for gp in GAPS)
            + f" | {'dfT':>8} {'dphi':>5} {'drop':>4} {'flip':>4} {'jump':>8}")
    print("\nerr: heterodyned minus exact logL - logL0 (all pairs), by order; 'top dense': the part of the "
          "highest order's error from the dense segments;\nq gap: error of <dh|dh> at the highest order with the pair list restricted (-1: same component "
          "only); dfT: largest |f - f0| T [bins];\ndrop: het segments the proposal's tracks do not cover "
          "(left out here, exact in production)\n" + head)
    rows, t_het = [], []
    for label, s, th in proposals:
        try:
            ev = su.evaluate(th, modes, frozen_mode=frozen)
        except Exception as exc:                                            # FEW domain, etc.
            print(f"{label:>10} {s:6g}  failed: {repr(exc)[:80]}")
            continue
        h = ev["h_frozen"]
        ok = hetseg & ev["cover"]
        dlogl_ex = su.inner_seg(d, h) - 0.5 * su.inner_seg(h, h) - logl0_seg
        jump = (su.inner_seg(d, ev["h"]) - 0.5 * su.inner_seg(ev["h"], ev["h"]) - logl0_seg - dlogl_ex)[ok].sum()
        quad_ex = su.inner_seg(h - h0, h - h0)
        t = time.perf_counter()
        g = coeffs(ev)
        t_coef = time.perf_counter() - t
        g[..., ~ok] = 0.0
        t = time.perf_counter()
        Q = sums.pair_terms(g)                                               # (NT, C, C, P, P)
        lin = [sums.lin_seg(g, sums.D_res, o) for o in range(P)]
        t_het.append((t_coef, time.perf_counter() - t))
        err, err_dense = [], []
        for o in range(P):
            e_seg = lin[o] - 0.5 * Q[:, :, :, :o + 1, :o + 1].sum(axis=(1, 2, 3, 4)) - dlogl_ex
            err.append(e_seg[ok].sum())
            err_dense.append(e_seg[ok & is_dense].sum())
        Qcc = Q.sum(axis=(3, 4))
        e_q = [(Qcc * sums.pair_mask(gp)).sum(axis=(1, 2))[ok].sum() - quad_ex[ok].sum() for gp in GAPS]
        amp0 = ref["tracks"][0]
        strong = (np.abs(amp0) >= 1e-2 * np.abs(amp0).max(axis=0, keepdims=True)) & ok
        dfT = np.abs(ev["tracks"][2] - ref["tracks"][2])[strong].max() * su.T
        dphi = np.abs(np.angle(np.exp(1j * (ev["tracks"][1] - ref["tracks"][1]))))[strong].max()
        drop = int((hetseg & ~ok).sum())
        rows.append((label, s, quad_ex[ok].sum(), dlogl_ex[ok].sum(), *err, err_dense[-1], *e_q, dfT, dphi, drop,
                     ev["flips"], jump))
        print(f"{label:>10} {s:6g} {quad_ex[ok].sum():9.3g} {dlogl_ex[ok].sum():10.3f} | "
              + " ".join(f"{e:9.1e}" for e in err) + f" | {err_dense[-1]:9.1e} | "
              + " ".join(f"{e:9.1e}" for e in e_q) + f" | {dfT:8.1e} {dphi:5.2f} {drop:4d} {ev['flips']:4d} {jump:8.1e}", flush=True)

    t_het = np.mean(t_het, axis=0) * 1e3
    print(f"\nnumpy cost of one heterodyned logL on top of the front end: coefficients {t_het[0]:.1f} ms, sums (all pairs, "
          f"all orders) {t_het[1]:.1f} ms; exact: front end {ref['t_front'] * 1e3:.0f} ms + fill {ref['t_fill'] * 1e3:.0f} ms")
    if args.out:
        np.savez(args.out, rows=np.array([r[1:] for r in rows], dtype=float), labels=np.array([r[0] for r in rows]),
                 columns=np.array(["scale", "quad", "dlogl", *[f"err{o}" for o in range(P)], "err_top_dense",
                                   *[f"q_gap{gp}" for gp in GAPS], "dfT", "dphi", "drop", "flips", "jump"]))


if __name__ == "__main__":
    main()

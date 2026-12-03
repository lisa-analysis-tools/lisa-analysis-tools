"""SPIKE (throwaway): how slowly do the harmonic RATIOS of a proposal to a reference vary?

Idea under test (user, 2026-12-03): heterodyne the time-domain harmonics with a dense reference.
Per harmonic s the proposal is the reference times a ratio,

    component_s(t) = c_s(t) exp(-i mkn_s . Phi(t)),      R_s(t) = component_s / component0_s
    R_s = rho_s exp(-i delta_s),   rho_s = |c_s| / |c0_s|,   delta_s = mkn_s . (Phi - Phi0) - arg(c_s conj(c0_s))

and ``rho_s``, ``delta_s`` are evaluated on a sparse grid and interpolated LINEARLY. This script
measures, at the source level (no response), from FEW's own sparse description of a template (the
trajectory knots, the DOPR853 dense output of the three phases, the amplitude cubics):

* the differences of the fundamental phases and the amplitude ratios against time;
* the error of the linearly interpolated ratio for uniform node spacings;
* the number of nodes an adaptive linear grid needs for a tolerance, for the RATIO and, for
  comparison, for the phase of a TRACK ALONE. Column ``bulk``: the nodes of the tightest
  tolerance that lie more than a day before the end of the common span (the rest sit in the
  last day, where one of the two plunges).

"Distance" of a proposal: ``d^2 = SNR^2 sum_s int |c0_s|^2 |R_s - 1|^2 dt / sum_s int |c0_s|^2 dt``,
a white-noise, source-level stand-in for ``<dh|dh>`` (cross terms between harmonics average out).
One "step" is ``d = 1``. Directions: one parameter at a time, and the eigen-directions of the
matrix of that distance over (m1, m2, a, p0, e0, Phi_phi0, Phi_r0), weakest first: along those
the parameters move far and the phase differences nearly cancel.

    FEW_FILE_ALLOW_DOWNLOAD=0 FEW_FILE_EXTRA_PATHS=... .venv/bin/python scripts/emri/harmonic_ratio_spike.py
    ... --preset plunging
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_sparse_stft_vs_dense as cmp  # noqa: E402

DAY = 86400.0
FREE = ("m1", "m2", "a", "p0", "e0", "Phi_phi0", "Phi_r0")
SPACINGS_DAYS = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0)
STRONG = 0.03          # a harmonic counts at a time when its amplitude is this share of the largest


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--preset", choices=sorted(cmp.PRESETS), default="nonplunging")
    p.add_argument("--days", type=float, default=None)
    p.add_argument("--p0", type=float, default=None)
    p.add_argument("--eps", type=float, default=1e-3, help="FEW mode_selection_threshold of the reference")
    p.add_argument("--snr", type=float, default=50.0)
    p.add_argument("--dt-fine", type=float, default=120.0, help="grid the ratios are compared on [s]")
    p.add_argument("--scales", type=float, nargs="+", default=[1, 3, 10, 30, 100, 300, 1000])
    p.add_argument("--tols", type=float, nargs="+", default=[1e-2, 1e-3])
    p.add_argument("--outdir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "ratio_spike_out"))
    p.add_argument("--no-plot", action="store_true")
    return p.parse_args()


class Setup:
    """The sparse waveform: only its FEW front end is used."""

    def __init__(self, args):
        from lisatools.detector import EqualArmlengthOrbits
        from lisatools.domains import TDSettings
        from lisatools.sources.emri.response import EMRI_INSPIRAL_KWARGS, EMRI_SUM_KWARGS
        from lisatools.sources.emri.waveform import EMRISparseSTFTWaveform

        preset = cmp.PRESETS[args.preset]
        self.params = dict(cmp.PARAM_DEFAULTS)
        self.params.update({k: v for k, v in preset.items() if k != "days"})
        if args.p0 is not None:
            self.params["p0"] = args.p0
        self.days = args.days or preset["days"]
        dt, t0 = 10.0, 2.0e7
        self.wf = EMRISparseSTFTWaveform(
            orbits=EqualArmlengthOrbits(force_backend="cpu"),
            waveform_class="FastKerrEccentricEquatorialFlux",
            waveform_kwargs=dict(inspiral_kwargs=dict(EMRI_INSPIRAL_KWARGS), sum_kwargs=dict(EMRI_SUM_KWARGS)),
            waveform_t0=t0 - DAY, data_td_settings=TDSettings(N=int(round(self.days * DAY / dt)), dt=dt, t0=t0),
            sampling_frequency=1.0 / dt, tdi_generation="2nd generation", tdi_channels="XYZ",
            tukey_alpha=0.5, stft_dt=21600.0, freq_min=1e-4, freq_max=3e-2, force_backend="cpu")
        self.response, _ = self.wf._sparse_setup()

    def few_args(self, params):
        m1, m2, a, p0, e0, x0, dist, qK, phiK, Pp, Pt, Pr, ra, dec = params
        qS, phiS = self.wf.convert_sky_coords(ra, dec)
        return (m1, m2, a, p0, e0, x0, dist, qS, phiS, qK, phiK, Pp, Pt, Pr), ra, dec

    def modes_of(self, params, eps):
        few_args, _, _ = self.few_args(params)
        H = self.response.few_holder(few_args, mode_selection_threshold=eps)
        return [(int(l), int(m), int(k), int(n)) for l, m, k, n in zip(H.ls, H.ms, H.ks, H.ns)]


class Source:
    """FEW's sparse description of one template (the item of the dense kernels)."""

    def __init__(self, su, params, modes):
        from lisatools.sources.emri import sparse_tracks as st

        self._st = st
        few_args, ra, dec = su.few_args(params)
        item, _ = su.response.template_inputs(few_args, lam=ra, beta=dec, mode_selection=modes)
        (t_k, C, mkn, amp_re, amp_im), _ = item
        self.t_k = np.asarray(t_k, dtype=float)
        self.C = np.asarray(C, dtype=float)                                            # (G, 3, 8)
        self.mkn = np.asarray(mkn, dtype=float)                                        # (S, 3)
        self.amp = np.transpose(np.asarray(amp_re) + 1j * np.asarray(amp_im), (1, 0, 2))   # (G, S, 4)
        self.t_end = float(self.t_k[-1])

    def _knot(self, t):
        g = np.clip(np.searchsorted(self.t_k, t, side="right") - 1, 0, self.t_k.size - 2)
        return g, t - self.t_k[g]

    def phases(self, t):
        """(n, 3): Phi_phi, Phi_theta, Phi_r."""
        return self._st.dense_phase_eval(self.t_k, self.C, t)

    def phase_second_derivative(self, t):
        """(n, 3): the second time derivative of the fundamental phases [rad / s^2]."""
        g, dx = self._knot(t)
        h = np.diff(self.t_k)[g]
        _, _, d2 = self._st.dense_eval_derivs(self.C[g], (dx / h)[:, None])
        return d2 / h[:, None] ** 2

    def amplitudes(self, t):
        """(n, S) complex c_s(t)."""
        g, dx = self._knot(t)
        V = np.stack([np.ones_like(dx), dx, dx ** 2, dx ** 3], axis=-1)
        return np.einsum("nsp,np->ns", self.amp[g], V)


def ratio(src, ref, t):
    """``rho`` (n, S), ``delta`` (n, S) [rad] and the fundamental phase differences (n, 3)."""
    c, c0 = src.amplitudes(t), ref.amplitudes(t)
    dPhi = src.phases(t) - ref.phases(t)
    with np.errstate(divide="ignore", invalid="ignore"):
        rho = np.abs(c) / np.abs(c0)
    darg = np.unwrap(np.angle(c * np.conj(c0)), axis=0)
    return rho, dPhi @ ref.mkn.T - darg, dPhi


def distance2(rho, delta, w, snr):
    return snr ** 2 * float((w * np.abs(np.nan_to_num(rho) * np.exp(-1j * delta) - 1.0) ** 2).sum() / w.sum())


def interp_error(t, nodes, rho, delta, strong, w):
    """Errors of the ratio rebuilt from ``nodes`` by linear interpolation of rho and delta.

    Returns (largest phase error over the strong harmonics [rad], largest relative amplitude
    error, relative L2 error of the rebuilt sum of harmonics, per-sample largest error)."""
    idx = np.searchsorted(t, nodes)
    idx = np.clip(idx, 0, t.size - 1)
    tn = t[idx]
    lo = np.clip(np.searchsorted(tn, t, side="right") - 1, 0, tn.size - 2)
    x = ((t - tn[lo]) / (tn[lo + 1] - tn[lo]))[:, None]
    rho_l = rho[idx][lo] * (1 - x) + rho[idx][lo + 1] * x
    del_l = delta[idx][lo] * (1 - x) + delta[idx][lo + 1] * x
    e_ph = np.where(strong, np.abs(del_l - delta), 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        e_am = np.where(strong, np.abs(rho_l - rho) / rho, 0.0)
    e_am = np.nan_to_num(e_am)
    R, Rl = np.nan_to_num(rho) * np.exp(-1j * delta), np.nan_to_num(rho_l) * np.exp(-1j * del_l)
    l2 = float(np.sqrt((w * np.abs(Rl - R) ** 2).sum() / (w * np.abs(R) ** 2).sum()))
    return float(e_ph.max()), float(e_am.max()), l2, np.maximum(e_ph, e_am).max(axis=1)


def adaptive_nodes(t, rho, delta, strong, w, tol, max_iter=40):
    """Nodes (indices of ``t``) of a grid, shared by all harmonics, on which linear interpolation
    of rho and delta stays within ``tol`` (rad, and relative amplitude): intervals that violate
    it are halved until none does."""
    idx = np.array([0, t.size - 1])
    for _ in range(max_iter):
        err = interp_error(t, t[idx], rho, delta, strong, w)[3]
        lo = np.clip(np.searchsorted(idx, np.arange(t.size), side="right") - 1, 0, idx.size - 2)
        bad = np.unique(lo[err > tol])
        mid = (idx[bad] + idx[bad + 1]) // 2
        mid = mid[(mid > idx[bad]) & (mid < idx[bad + 1])]
        if mid.size == 0:
            break
        idx = np.unique(np.concatenate([idx, mid]))
    return idx


def track_nodes(ref, t, strong, tol):
    """Nodes a linear grid needs for the phase of the harmonics THEMSELVES (no reference), shared
    by all strong harmonics: spacing sqrt(8 tol / max_s |phi_s''|)."""
    d2 = np.abs(ref.phase_second_derivative(t) @ ref.mkn.T)          # (n, S)
    worst = np.where(strong, d2, 0.0).max(axis=1)
    return 1.0 + float(np.sum(np.sqrt(worst / (8.0 * tol))) * (t[1] - t[0]))


def main():
    args = parse_args()
    tic = time.perf_counter()
    su = Setup(args)
    names = list(cmp.PARAM_NAMES)
    theta0 = np.array([su.params[n] for n in names], dtype=float)
    modes = su.modes_of(theta0, args.eps)
    tic_few = time.perf_counter()
    ref = Source(su, theta0, modes)
    t_few = time.perf_counter() - tic_few
    S = ref.mkn.shape[0]
    print(f"preset {args.preset}: {su.days:g} d of data, eps {args.eps:g}: {len(modes)} FEW modes, {S} harmonics, "
          f"{ref.t_k.size} trajectory knots, signal ends at {ref.t_end / DAY:.3f} d (FEW time); "
          f"one FEW call + kernel inputs {1e3 * t_few:.0f} ms; setup {time.perf_counter() - tic:.1f} s")

    def proposal(theta):
        try:
            src = Source(su, theta, modes)
        except Exception as exc:                                   # outside FEW's domain
            return None, type(exc).__name__
        if not np.array_equal(src.mkn, ref.mkn):
            return None, "harmonic list differs"
        return src, ""

    def grid(src):
        t_end = min(src.t_end, ref.t_end)
        t = np.arange(ref.t_k[0], t_end, args.dt_fine)
        c0 = np.abs(ref.amplitudes(t))
        return t, c0 ** 2, c0 >= STRONG * c0.max(axis=1, keepdims=True)

    # ---- the step of every free parameter with d = 1, and the matrix of the distance
    free = [names.index(n) for n in FREE]
    sigma, dR = {}, []
    for i in free:
        step = 1e-7 * max(abs(theta0[i]), 1.0)
        for _ in range(4):
            th = theta0.copy()
            th[i] += step
            src, why = proposal(th)
            if src is None:
                step *= 0.3
                continue
            t, w, _ = grid(src)
            rho, delta, _ = ratio(src, ref, t)
            d = np.sqrt(distance2(rho, delta, w, args.snr))
            if 0.1 < d < 1.0:
                break
            step *= 0.3 / max(d, 1e-9)
        sigma[names[i]] = step / d
        t, w, _ = grid(ref)
        rho, delta, _ = ratio(src, ref, t[t < src.t_end])
        r1 = np.zeros((t.size, S), dtype=complex)
        r1[:rho.shape[0]] = (np.nan_to_num(rho) * np.exp(-1j * delta) - 1.0) / step
        dR.append(r1)
    print("step with d = 1, one parameter at a time: " + ", ".join(f"{n} {sigma[n]:.2e}" for n in FREE))
    t, w, _ = grid(ref)
    gamma = np.array([[args.snr ** 2 * float((w * (np.conj(a) * b).real).sum() / w.sum()) for b in dR] for a in dR])
    sig = np.array([sigma[n] for n in FREE])
    lam, vec = np.linalg.eigh(gamma * np.outer(sig, sig))           # in units of the one-parameter steps
    print("eigenvalues of the distance matrix (one-parameter-step units): " + " ".join(f"{x:.2e}" for x in lam))

    directions = [(n, {n: sigma[n]}) for n in FREE if n not in ("Phi_phi0", "Phi_r0")]
    for k in range(len(FREE)):
        if lam[k] <= 0:
            continue
        directions.append((f"eig{k} (lam {lam[k]:.1e})",
                           {n: sig[j] * vec[j, k] / np.sqrt(lam[k]) for j, n in enumerate(FREE)}))

    strong_ref = grid(ref)[2]
    print(f"\nthe tracks alone (no reference), linear phase interpolation shared by the strong harmonics: "
          + ", ".join(f"tol {tol:g} rad: {track_nodes(ref, t, strong_ref, tol):.0f} nodes" for tol in args.tols)
          + f"; FEW's own description: {ref.t_k.size} knots (DOPR853 dense output, cubic amplitudes)")

    head = (f"\n{'direction':>22s} {'scale':>6s} {'d':>8s} {'dt_end[h]':>9s} {'max|dPhi_phi|':>13s} {'max|dPhi_r|':>11s} "
            f"{'max|rho-1|':>10s} | " + " ".join(f"{'n@' + format(tol, 'g'):>7s}" for tol in args.tols)
            + f" {'bulk':>5s} | relative L2 error of the rebuilt sum, uniform spacing [d]: "
            + " ".join(f"{h:>7g}" for h in SPACINGS_DAYS))
    print(head)
    rows, curves = [], {}
    for label, step in directions:
        for s in args.scales:
            th = theta0.copy()
            for n, v in step.items():
                th[names.index(n)] += s * v
            src, why = proposal(th)
            if src is None:
                print(f"{label:>22s} {s:6g}  -- {why}")
                continue
            t, w, strong = grid(src)
            if t.size < 8:
                print(f"{label:>22s} {s:6g}  -- no common span")
                continue
            rho, delta, dPhi = ratio(src, ref, t)
            d = np.sqrt(distance2(rho, delta, w, args.snr))
            grids = [adaptive_nodes(t, rho, delta, strong, w, tol) for tol in args.tols]
            n_ad = [g.size for g in grids]
            n_bulk = int((t[grids[-1]] < t[-1] - DAY).sum())      # tightest tolerance, last day left out
            l2 = []
            for h in SPACINGS_DAYS:
                nodes = np.arange(t[0], t[-1] + h * DAY, h * DAY)
                nodes[-1] = t[-1]
                l2.append(interp_error(t, nodes, rho, delta, strong, w)[2] if nodes.size >= 2 else np.nan)
            amp_dev = float(np.where(strong, np.abs(np.nan_to_num(rho, nan=1.0) - 1.0), 0.0).max())
            print(f"{label:>22s} {s:6g} {d:8.2f} {(src.t_end - ref.t_end) / 3600:9.3f} {np.abs(dPhi[:, 0]).max():13.3e} "
                  f"{np.abs(dPhi[:, 2]).max():11.3e} {amp_dev:10.2e} | " + " ".join(f"{n:7d}" for n in n_ad)
                  + f" {n_bulk:5d} | " + " ".join(f"{x:7.1e}" for x in l2))
            rows.append((label, s, d, n_ad))
            curves[(label, s)] = (t, dPhi, rho, strong)

    if args.no_plot:
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(args.outdir, exist_ok=True)
    labels = [lab for lab, _ in directions]
    show = [lab for lab in ("p0", labels[len(FREE) - 2] if len(labels) > len(FREE) - 2 else "p0") if lab in labels]
    show += [labels[-1]] if labels[-1] not in show else []
    fig, axes = plt.subplots(3, len(show), figsize=(5.2 * len(show), 9.5), squeeze=False)
    strongest = np.argsort(-(grid(ref)[1]).sum(axis=0))[:3]
    for j, lab in enumerate(show):
        for s in args.scales:
            if (lab, s) not in curves or s not in (1, 10, 100, 1000):
                continue
            t, dPhi, rho, _ = curves[(lab, s)]
            axes[0, j].plot(t / DAY, dPhi[:, 0], label=f"{s:g} steps")
            axes[1, j].plot(t / DAY, dPhi[:, 2], label=f"{s:g} steps")
            axes[2, j].plot(t / DAY, rho[:, strongest[0]] - 1.0, label=f"{s:g} steps")
        axes[0, j].set_title(f"direction {lab}")
        axes[0, j].set_ylabel("Phi_phi - Phi_phi0 [rad]")
        axes[1, j].set_ylabel("Phi_r - Phi_r0 [rad]")
        axes[2, j].set_ylabel(f"amplitude ratio - 1, harmonic (m,k,n) = {tuple(int(x) for x in ref.mkn[strongest[0]])}")
        for ax in axes[:, j]:
            ax.set_yscale("symlog", linthresh=1e-3)
            ax.set_xlabel("time [d]")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)
    fig.suptitle(f"EMRI harmonic ratios to a reference, preset {args.preset} ({su.days:g} d), SNR {args.snr:g}")
    fig.tight_layout()
    out = os.path.join(args.outdir, f"{args.preset}_{su.days:g}d_ratios.png")
    fig.savefig(out, dpi=110)
    print(f"\nplot: {out}")

    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    for lab in labels:
        pts = [(s, n[-1]) for (l, s, _, n) in rows if l == lab]
        if pts:
            ax.loglog(*zip(*pts), marker="o", ms=3, label=lab)
    ax.axhline(track_nodes(ref, grid(ref)[0], strong_ref, args.tols[-1]), color="k", ls="--", label="track alone")
    ax.axhline(ref.t_k.size, color="k", ls=":", label="FEW knots")
    ax.set_xlabel("distance from the reference [steps of d = 1]")
    ax.set_ylabel(f"linear nodes for {args.tols[-1]:g} (rad, relative amplitude)")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    out = os.path.join(args.outdir, f"{args.preset}_{su.days:g}d_nodes.png")
    fig.savefig(out, dpi=110)
    print(f"plot: {out}")


if __name__ == "__main__":
    main()

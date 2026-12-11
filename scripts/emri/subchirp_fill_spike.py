"""SPIKE (throwaway): can a few linear sub-chirps per STFT segment replace the exact time series?

In the segments where one linear chirp per harmonic is not enough (fast chirp before the plunge,
the plunge), ``EMRISparseSTFTWaveform`` fills the template from the exact time series. This script
measures the alternative: split the segment into K pieces and give every harmonic, in every
piece, its own quadratic phase and linear complex amplitude, expanded at the piece midpoint from
the exact trajectory (DOPR853 dense output) and the amplitude cubics. A closed-form kernel (DFFR's
bounded sub-interval Fresnel integrals) would integrate that model; here it is sampled on the data
grid and windowed + FFT'd, so only the MODEL is tested, not a kernel.

Two levels, against the exact mode sum of the same holder:
  * source: h+, hx (no response);
  * tdi:    both pushed through the production response (``_fallback_channels``), XYZ.

Per segment: relative L2 error of the windowed band-limited spectra (mismatch <= error^2 / 2).

    FEW_FILE_ALLOW_DOWNLOAD=0 FEW_FILE_EXTRA_PATHS=... .venv/bin/python scripts/emri/subchirp_fill_spike.py
"""
import argparse
import time

import numpy as np

DAY = 86400.0
FIXED_K = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32)
ADAPTIVE_TOL = (0.03, 0.01, 0.003)
K_CAP = 256


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--m1", type=float, default=1e6)
    p.add_argument("--m2", type=float, default=100.0)
    p.add_argument("--a", type=float, default=0.9)
    p.add_argument("--p0", type=float, default=7.0)
    p.add_argument("--e0", type=float, default=0.4)
    p.add_argument("--days", type=float, default=36.0)
    p.add_argument("--dt", type=float, default=10.0)
    p.add_argument("--stft-dt", type=float, default=21600.0)
    p.add_argument("--tukey-alpha", type=float, default=0.5)
    p.add_argument("--eps", type=float, default=1e-3)
    p.add_argument("--cubic-tol", type=float, default=0.03)
    p.add_argument("--no-tdi", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    from lisatools.detector import EqualArmlengthOrbits
    from lisatools.domains import TDSettings
    from lisatools.sources.emri import sparse_tracks as st
    from lisatools.sources.emri.response import EMRI_INSPIRAL_KWARGS, EMRI_SUM_KWARGS
    from lisatools.sources.emri.waveform import EMRISparseSTFTWaveform
    from lisatools.utils.utility import tukey

    t0, dt = 2.0e7, args.dt
    N = int(round(args.days * DAY / dt))
    wf = EMRISparseSTFTWaveform(
        orbits=EqualArmlengthOrbits(force_backend="cpu"), cubic_tol=args.cubic_tol,
        fallback_via_polarizations=True, linear_envelope=False,   # as recorded: constant amplitude
        waveform_class="FastKerrEccentricEquatorialFlux",
        waveform_kwargs=dict(inspiral_kwargs=dict(EMRI_INSPIRAL_KWARGS), sum_kwargs=dict(EMRI_SUM_KWARGS)),
        waveform_t0=t0 - DAY, data_td_settings=TDSettings(N=N, dt=dt, t0=t0), sampling_frequency=1 / dt,
        tdi_generation="2nd generation", tdi_channels="XYZ", tukey_alpha=args.tukey_alpha,
        stft_dt=args.stft_dt, freq_min=1e-4, freq_max=3e-2, force_backend="cpu")
    par = (args.m1, args.m2, args.a, args.p0, args.e0, 1.0, 1.0, 0.5, 2.0, 0.3, 0.0, 1.2, 1.1, 0.4)
    kw = dict(mode_selection_threshold=args.eps)

    tic = time.perf_counter()
    wf(*par, **kw)
    mode = np.asarray(wf.last_segment_mode[0]).copy()          # 0 zero, 1 tracks, 2 exact
    print(f"sparse template: {time.perf_counter() - tic:.2f} s; segments: {int((mode == 1).sum())} tracks, "
          f"{int((mode == 2).sum())} exact, {int((mode == 0).sum())} empty")

    resp, _ = wf._sparse_setup()
    qS, phiS = wf.convert_sky_coords(par[12], par[13])
    item = resp.template_inputs((*par[:7], qS, phiS, *par[7:12]), lam=par[12], beta=par[13], **kw)[0]
    (t_k, C, mkn, amp_re, amp_im), (psi, _lam, _beta) = item
    t_k = np.asarray(t_k, dtype=float)
    C = np.asarray(C, dtype=float)                               # (G, 3, 8)
    mkn = np.asarray(mkn, dtype=float)                           # (S, 3)
    amp = np.transpose(np.asarray(amp_re) + 1j * np.asarray(amp_im), (1, 0, 2))   # (G, S, 4)
    S, G = mkn.shape[0], t_k.size - 1
    h_k = np.diff(t_k)
    n_signal, n_prod = wf._production_samples(par[0], par[1], t_k[0], t_k[-1])
    t_end = (n_signal - 1) * dt
    print(f"{S} components, {G + 1} trajectory knots, signal ends at FEW t = {t_end / DAY:.3f} d "
          f"(data day {(t_end - DAY) / DAY:.3f})")

    from lisatools.sources.emri.emritdionfly import EMRITDIonFly

    c2p, s2p = np.cos(2 * psi), np.sin(2 * psi)
    A_p = complex(-2 * c2p, 2 * s2p) * EMRITDIonFly.AMP_FACTOR
    A_c = complex(-2 * s2p, -2 * c2p) * EMRITDIonFly.AMP_FACTOR

    def knot(t):
        g = np.clip(np.searchsorted(t_k, t, side="right") - 1, 0, G - 1)
        return g, t - t_k[g]

    def exact(t):
        """(n, S) complex components c_s(t) exp(-i mkn_s . Phi(t))."""
        g, dx = knot(t)
        Phi = st.dense_phase_eval(t_k, C, t)                    # (n, 3)
        V = np.stack([np.ones_like(dx), dx, dx ** 2, dx ** 3], axis=-1)        # (n, 4)
        return np.einsum("nsp,np->ns", amp[g], V) * np.exp(-1j * (Phi @ mkn.T))

    def expand(tm):
        """Phase, its first two time derivatives, amplitude and its slope at ``tm``: each (K, S)."""
        g, dx = knot(tm)
        v, d1, d2 = st.dense_eval_derivs(C[g], (dx / h_k[g])[:, None])        # (K, 3)
        d1, d2 = d1 / h_k[g][:, None], d2 / h_k[g][:, None] ** 2
        V = np.stack([np.ones_like(dx), dx, dx ** 2, dx ** 3], axis=-1)
        dV = np.stack([np.zeros_like(dx), np.ones_like(dx), 2 * dx, 3 * dx ** 2], axis=-1)
        return (v @ mkn.T, d1 @ mkn.T, d2 @ mkn.T,
                np.einsum("ksp,kp->ks", amp[g], V), np.einsum("ksp,kp->ks", amp[g], dV))

    def model(t, a, b, K, linear_amp=True):
        """(n, S): K[s] equal pieces of [a, b] for component s, quadratic phase per piece."""
        out = np.zeros((t.size, S), dtype=complex)
        K = np.broadcast_to(np.asarray(K, dtype=int), (S,))
        for k in np.unique(K):
            cols = np.flatnonzero(K == k)
            edges = np.linspace(a, b, k + 1)
            tm = 0.5 * (edges[:-1] + edges[1:])
            ph, om, omd, c, dc = (x[:, cols] for x in expand(tm))
            i = np.clip(np.floor((t - a) / (b - a) * k).astype(int), 0, k - 1)
            tau = (t - tm[i])[:, None]
            env = c[i] + (dc[i] * tau if linear_amp else 0.0)
            out[:, cols] = env * np.exp(-1j * (ph[i] + om[i] * tau + 0.5 * omd[i] * tau ** 2))
        return out

    def pieces_for(a, b, tol):
        """Pieces per component so that the phase left out at a piece edge stays below ``tol``."""
        tq = np.linspace(a, b, 17)
        omd = expand(tq)[2]                                     # (17, S)
        third = np.abs(np.diff(omd, axis=0)).max(axis=0) / (tq[1] - tq[0])     # max |psi'''|
        edge = third * (0.5 * (b - a)) ** 3 / 6.0               # one piece
        sweep = np.abs(omd).mean(axis=0) / (2 * np.pi) * (b - a) * args.stft_dt   # bins swept in [a, b]
        return np.clip(np.ceil(np.cbrt(edge / tol)), 1, K_CAP).astype(int), edge, sweep

    # ---- sanity: my exact components against the package's mode sum
    tt = (np.arange(20000, 20500) * dt).astype(float)
    Z = exact(tt).sum(axis=1)
    hp_ref, hc_ref = st.polarizations_from_item(item, tt, t_end=t_end)
    print(f"sanity (exact components vs polarizations_from_item): "
          f"{max(np.abs((A_p * Z).real - hp_ref).max(), np.abs((A_c * Z).real - hc_ref).max()) / np.abs(hp_ref).max():.1e}")

    nper = wf.nperseg
    nseg = N // nper
    k0 = int(round(DAY / dt))                                   # FEW sample of data sample 0
    w = np.asarray(tukey(nper, alpha=args.tukey_alpha, xp=np))
    freqs = np.fft.rfftfreq(nper, dt)
    band = slice(int(np.searchsorted(freqs, 1e-4)), int(np.searchsorted(freqs, 3e-2, side="right")))

    def spectra(x):                                             # (nch, nper) -> (nch, nf)
        return dt * np.fft.rfft(x * w, axis=-1)[..., band]

    configs = [("K%d" % k, k) for k in FIXED_K] + [("K%d const" % k, k) for k in (1, 4, 16)] \
        + [("tol %g" % tol, tol) for tol in ADAPTIVE_TOL]
    # Z summed over components on the FEW sample grid, per configuration (exact outside the data)
    Zx = np.zeros(n_prod, dtype=complex)
    kk = np.arange(n_signal)
    for lo in range(0, n_signal, 20000):
        hi = min(lo + 20000, n_signal)
        Zx[lo:hi] = exact(kk[lo:hi] * dt).sum(axis=1)
    Zm = {name: Zx.copy() for name, _ in configs}
    npieces = {name: np.zeros(nseg, dtype=int) for name, _ in configs}
    edge_max = np.zeros(nseg)
    N_SIDE = 30
    pixels = {name: np.zeros(nseg) for name, _ in configs}   # sum over components of K * band
    for j in np.flatnonzero(mode > 0):
        ks = k0 + j * nper + np.arange(nper)
        ks = ks[ks < n_signal]
        t = ks * dt
        a, b = t[0], min(t[0] + nper * dt, t_end)
        for name, val in configs:
            if name.startswith("tol"):
                K, edge, sweep = pieces_for(a, b, val)
                edge_max[j] = edge.max()
            else:
                K = np.full(S, val)
                sweep = pieces_for(a, b, 1.0)[2]
            Zm[name][ks] = model(t, a, b, K, linear_amp="const" not in name).sum(axis=1)
            npieces[name][j] = int(np.sum(K))
            pixels[name][j] = float(np.sum(K * (sweep + 2 * N_SIDE + 1)))

    def pol(Zarr):
        return np.stack([(A_p * Zarr).real, (A_c * Zarr).real])

    def seg_spectra(x):                                         # (nch, >= k0 + nseg nper) on the FEW grid
        return np.stack([spectra(x[:, k0 + j * nper:k0 + (j + 1) * nper]) for j in range(nseg)], axis=1)

    def report(level, ref, vals):
        power = (np.abs(ref) ** 2).sum(axis=(0, 2))             # per segment
        total = power.sum()
        err = {n: np.sqrt((np.abs(v - ref) ** 2).sum(axis=(0, 2)) / np.where(power > 0, power, 1)) for n, v in vals.items()}
        dense = np.flatnonzero(mode == 2)
        show = np.r_[np.flatnonzero(mode == 1)[[0, len(np.flatnonzero(mode == 1)) // 2]],
                     np.arange(max(dense[0] - 3, 0), dense[-1] + 1)] if dense.size else np.flatnonzero(mode > 0)[::8]
        names = ["K%d" % k for k in FIXED_K] + ["tol %g" % tol for tol in ADAPTIVE_TOL]
        print(f"\n=== {level}: relative L2 error of the windowed spectra per segment (mismatch <= err^2 / 2)")
        print("seg  h-to-end mode edge[rad] | " + " ".join(f"{n:>8}" for n in names))
        for j in show:
            hrs = (t_end - (k0 + j * nper) * dt) / 3600.0
            print(f"{j:3d} {hrs:9.1f} {mode[j]:4d} {edge_max[j]:9.2e} | " + " ".join(f"{err[n][j]:8.1e}" for n in names))
        print("\nconstant against linear amplitude per piece (same K), worst over exact-fill segments:")
        for k in (1, 4, 16):
            print(f"  K={k:2d}: linear {err['K%d' % k][dense].max():.1e}, constant {err['K%d const' % k][dense].max():.1e}")
        print("\nall exact-fill segments replaced by the model: mismatch of the WHOLE template "
              "(sum |dX|^2 / (2 sum |X|^2)), pieces summed over (component, segment)")
        base = S * dense.size
        for n in names:
            d2 = sum((np.abs(vals[n][:, j] - ref[:, j]) ** 2).sum() for j in dense)
            print(f"  {n:>8}: mismatch {d2 / (2 * total):.2e}; worst segment error {err[n][dense].max():.1e}; "
                  f"pieces {int(npieces[n][dense].sum())} = {npieces[n][dense].sum() / base:.2f} x (components x exact segments)")
        tr = np.flatnonzero(mode == 1)
        d2 = sum((np.abs(vals['K1'][:, j] - ref[:, j]) ** 2).sum() for j in tr)
        print(f"  (track segments with ONE piece, for scale: mismatch contribution {d2 / (2 * total):.2e})")
        print(f"  exact-fill segments carry {power[dense].sum() / total:.3f} of the template's power; "
              f"{dense.size} of {int((mode > 0).sum())} segments; "
              f"all-segment pieces at tol 0.03: {int(npieces['tol 0.03'][mode > 0].sum())} "
              f"vs {S * int((mode > 0).sum())} (one per component and segment)")

    dense = np.flatnonzero(mode == 2)
    tr = np.flatnonzero(mode == 1)
    print(f"\ncost counts (n_side {N_SIDE}; a pixel = one (component, piece, bin), before the 3 channels / spacecraft):")
    print(f"  track segments, one piece: {pixels['K1'][tr].sum():.3g} pixels in {tr.size} segments "
          f"({pixels['K1'][tr].sum() / tr.size:.3g} per segment)")
    for n in ['K1'] + ['tol %g' % tol for tol in ADAPTIVE_TOL]:
        print(f"  exact-fill segments as {n:>9}: {pixels[n][dense].sum():.3g} pixels "
              f"({pixels[n][dense].sum() / dense.size:.3g} per segment)")
    print(f"  exact fill today: {nper} samples x {S} components = {nper * S:.3g} complex exponentials per segment, "
          f"{nper * S * dense.size:.3g} in all, plus the response and an FFT per segment")
    ref_src = seg_spectra(pol(Zx))
    report("source (h+, hx)", ref_src, {n: seg_spectra(pol(Zm[n])) for n in Zm})

    if not args.no_tdi:
        t_data = t0 + np.arange(nseg * nper) * dt
        orig = st.polarizations_from_item

        def channels(Zarr):
            h = pol(Zarr)

            def from_table(_item, t_few, **_kw):
                k = np.rint(np.asarray(t_few) / dt).astype(int)
                return h[0][k], h[1][k]

            st.polarizations_from_item = from_table
            try:
                x = np.asarray(wf._fallback_channels(item, t_data, n_signal, n_prod))
            finally:
                st.polarizations_from_item = orig
            return np.stack([spectra(x[:, j * nper:(j + 1) * nper]) for j in range(nseg)], axis=1)

        tic = time.perf_counter()
        ref_tdi = channels(Zx)
        check = np.asarray(wf._fallback_channels(item, t_data, n_signal, n_prod))
        check = np.stack([spectra(check[:, j * nper:(j + 1) * nper]) for j in range(nseg)], axis=1)
        print(f"\nsanity (table-fed response vs the package's): {np.abs(ref_tdi - check).max() / np.abs(check).max():.1e}; "
              f"one response pass {0.5 * (time.perf_counter() - tic):.1f} s")
        names = ["K%d" % k for k in FIXED_K] + ["K%d const" % k for k in (1, 4, 16)] + ["tol %g" % tol for tol in ADAPTIVE_TOL]
        report("tdi (XYZ, 2nd generation, production response)", ref_tdi, {n: channels(Zm[n]) for n in names})


if __name__ == "__main__":
    main()

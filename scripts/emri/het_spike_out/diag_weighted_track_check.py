"""Prototype (no package edit): an amplitude-weighted track check for the sparse EMRI template.

Today a segment is filled from the exact time series as soon as ONE harmonic's linear chirp
leaves out more than cubic_tol [rad] at the segment edge in ANY channel, however weak that
harmonic or channel is there. Tried here: per segment, the amplitude-weighted RMS of the
per-(harmonic, channel) edge phase errors (each capped at 2 rad),

    E = sqrt( sum_cX amp_cX^2 min(phi_cX, 2)^2 / sum_cX amp_cX^2 )  <=  cubic_tol,

which bounds the same relative error of the segment and is never stricter than today's rule.

For Mojito sources at the grid of the user's GPU run (CPU, ESA orbits): the exact-fill template
(cubic_tol = -1) as the reference, today's rule, and the weighted rule; segment counts, runs of
exact segments and white-noise mismatches. Run from the sparse worktree root.

Usage: probe_weighted_criterion.py <source index> [more]
"""
import sys
import time

import h5py
import numpy as np

import lisatools.sources.emri.sparse_tracks as st
import lisatools.stft_tracks as trk
from lisatools.detector import ESAOrbits
from lisatools.domains import TDSettings
from lisatools.sources.emri.waveform import EMRISparseSTFTWaveform

CAT = "/Volumes/as_storage/mojito/mojito_light_2p5s/catalogues/emri_cat_mojito_lite_processed_MT.hdf5"
REF = 97729089.327664
DT, N = 5.0, 12335239
T0 = REF + 720000.0
STFT_DT, EPS, CUBIC_TOL = 28800.0, 1e-4, 1e-2

STATE = dict(rule="today", amp=None)
_orig_eval = st.EMRITrackSource.eval_tracks
_orig_cubic = trk.cubic_phase_error


def _eval_tracks(self, t_anchor):
    out = _orig_eval(self, t_anchor)
    STATE["amp"] = out[0]
    return out


def _cubic(fdot, t_anchor, window_length, valid=None, xp=np):
    if STATE["rule"] == "today":
        return _orig_cubic(fdot, t_anchor, window_length, valid=valid, xp=xp)
    C, nch, NT = fdot.shape
    valid = xp.ones((C, NT), dtype=bool) if valid is None else xp.asarray(valid, dtype=bool)
    t = xp.asarray(t_anchor, dtype=float)
    step = xp.abs(xp.diff(fdot, axis=-1) / xp.diff(t))                               # (C, nch, NT - 1)
    ok = (valid[:, 1:] & valid[:, :-1])[:, None, :] & xp.isfinite(step)
    step = xp.where(ok, step, -1.0)
    fdd = xp.full((C, nch, NT), -1.0)
    fdd[..., :-1] = step
    fdd[..., 1:] = xp.maximum(fdd[..., 1:], step)
    unchecked = (fdd < 0).all(axis=1)                                                # (C, NT): today's inf
    phi = (np.pi / 3.0) * xp.where(fdd < 0, 0.0, fdd) * (0.5 * window_length) ** 3   # (C, nch, NT)
    amp = xp.abs(xp.asarray(STATE["amp"]))
    amp = xp.where(xp.isfinite(amp), amp, 0.0)
    num = (amp ** 2 * xp.minimum(phi, 2.0) ** 2).sum(axis=(0, 1))                    # (NT,)
    den = xp.maximum((amp ** 2).sum(axis=(0, 1)), 1e-300)
    E = xp.sqrt(num / den)                                                           # one value per segment
    out = xp.broadcast_to(E[None, :], (C, NT)).copy()
    return xp.where(unchecked, xp.inf, out)


st.EMRITrackSource.eval_tracks = _eval_tracks
trk.cubic_phase_error = _cubic


def source_params(i):
    with h5py.File(CAT, "r") as f:
        b = {k: float(f["Binaries"][k][i]) for k in f["Binaries"]}
    return np.array([
        b["PrimaryMassSSBFrame"], b["SecondaryMassSSBFrame"], b["PrimarySpinParameter"], b["SemiLatusRectum"],
        b["Eccentricity"], np.cos(b["InclinationAngle"]), b["LuminosityDistance"] * 1e-3,
        b["PolarAnglePrimarySpin"], b["AzimuthalAnglePrimarySpin"], b["AzimuthalPhase"], b["PolarPhase"],
        b["RadialPhase"], b["RightAscension"], b["Declination"]])


def runs_of(idx):
    return np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1) if idx.size else []


def mismatch(a, b):
    return 1.0 - np.vdot(a, b).real / np.sqrt(np.vdot(a, a).real * np.vdot(b, b).real)


wf = EMRISparseSTFTWaveform(
    orbits=ESAOrbits(force_backend="cpu"), waveform_class="FastKerrEccentricEquatorialFlux",
    waveform_kwargs=dict(sum_kwargs={"pad_output": True},
                         inspiral_kwargs={"DENSE_STEPPING": 0, "buffer_length": int(1e3), "err": 1e-8},
                         amplitude_kwargs={}),
    waveform_t0=REF, data_td_settings=TDSettings(N=N, dt=DT, t0=T0), sampling_frequency=1.0 / DT,
    tdi_generation="2nd generation", tdi_channels="XYZ", order=30, tukey_alpha=0.116, buffer_time=15000,
    stft_dt=STFT_DT, freq_min=1e-4, freq_max=1e-1, cubic_tol=CUBIC_TOL, fallback_via_polarizations=True,
    linear_envelope=False, force_backend="cpu")  # as recorded: constant amplitude
kw = dict(mode_selection_threshold=EPS)

for i in (int(v) for v in sys.argv[1:]):
    theta = source_params(i)
    print(f"\n=== source {i}", flush=True)
    STATE["rule"], wf.cubic_tol = "today", -1.0
    tic = time.perf_counter()
    exact = np.asarray(wf(*theta, **kw)[0][0])
    print(f"  exact-fill reference: {time.perf_counter() - tic:.0f} s on the CPU", flush=True)
    seg_norm = np.sqrt((np.abs(exact) ** 2).sum(axis=(0, 2)))                      # (NT,)
    out = {}
    for rule in ("today", "weighted"):
        STATE["rule"], wf.cubic_tol = rule, CUBIC_TOL
        tic = time.perf_counter()
        h = np.asarray(wf(*theta, **kw)[0][0])
        mode = wf.last_segment_mode[0].copy()
        ex = np.flatnonzero(mode == 2)
        tr = np.flatnonzero(mode == 1)
        err_seg = np.sqrt((np.abs(h - exact) ** 2).sum(axis=(0, 2))) / np.maximum(seg_norm, 1e-300)
        worst = tr[np.argsort(err_seg[tr])[::-1][:3]] if tr.size else []
        out[rule] = (mode, err_seg)
        print(f"  {rule:8s}: {tr.size} tracks, {ex.size} exact in {len(runs_of(ex))} runs "
              f"({', '.join(f'{r[0]}-{r[-1]}' for r in runs_of(ex))}); mismatch to the exact fill {mismatch(h, exact):.3e}; "
              f"worst track segments (relative error) " + ", ".join(f"{j}: {err_seg[j]:.1e}" for j in worst)
              + f"; CPU {time.perf_counter() - tic:.0f} s", flush=True)
    moved = np.flatnonzero((out["today"][0] == 2) & (out["weighted"][0] == 1))
    if moved.size:
        e = out["weighted"][1][moved]
        share = (seg_norm[moved] ** 2).sum() / (seg_norm ** 2).sum()
        print(f"  segments moved from exact to tracks by the weighted rule: {moved.size}, carrying {share:.2e} of the "
              f"template's power; their relative error: median {np.median(e):.1e}, max {e.max():.1e} "
              f"(mismatch about half its square)", flush=True)
    del exact

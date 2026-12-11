"""Why are segments filled from the exact time series? For every exact segment of a sparse
template: which harmonics fail the track checks, for which reason, and how strong they are.

The block between the markers can be pasted into gf_dev/emri_dense_vs_sparse.py on the GPU box
(after the imports); call ``report_exact_reasons()`` after a sparse template was generated.
Tried here on the CPU with the 36 d plunging preset at the box's grid.
"""
import sys

import numpy as np

sys.path.insert(0, "scripts/emri")
import compare_sparse_stft_vs_dense as cmp  # noqa: E402
from lisatools.detector import EqualArmlengthOrbits  # noqa: E402
from lisatools.domains import TDSettings  # noqa: E402
from lisatools.sources.emri.response import EMRI_INSPIRAL_KWARGS, EMRI_SUM_KWARGS  # noqa: E402
from lisatools.sources.emri.waveform import EMRISparseSTFTWaveform  # noqa: E402

# ---------------------------------------------------------------- paste from here ...
import lisatools.stft_tracks as _trk

_EXACT = {}
_orig_templates = _trk.stft_templates_from_tracks


def _capturing_templates(source, accumulator, segment_start, data_dt, **kwargs):
    out = _orig_templates(source, accumulator, segment_start, data_dt, **kwargs)
    _EXACT.update(source=source, accumulator=accumulator, segment_start=segment_start,
                  cubic_tol=kwargs.get("cubic_tol", 0.03), info=out[1] if kwargs.get("return_info") else None)
    return out


_trk.stft_templates_from_tracks = _capturing_templates


def report_exact_reasons(row=0, thresholds=(0.01, 0.03, 0.1)):
    """Print, for the last sparse template, why its exact segments are exact."""
    def host(a):
        return a.get() if hasattr(a, "get") else np.asarray(a)

    src, acc, info = _EXACT["source"], _EXACT["accumulator"], _EXACT["info"]
    seg = np.asarray(host(_EXACT["segment_start"]), dtype=float).reshape(-1)
    T, tol = acc.window_length, _EXACT["cubic_tol"]
    xp = acc.xp
    amp, phase, f, fdot = (host(v) for v in src.eval_tracks(xp.asarray(seg + 0.5 * T)))
    rows = np.asarray(host(src.component_row)).reshape(-1)
    sel = rows == row
    amp, phase, f, fdot = amp[sel], phase[sel], f[sel], fdot[sel]
    t_lo, t_hi = (np.asarray(host(v), dtype=float).reshape(-1, 1)[sel] for v in src.track_span())
    in_track = (seg[None, :] >= t_lo) & (seg[None, :] + T <= t_hi)
    finite = np.isfinite(amp).all(1) & np.isfinite(phase).all(1) & np.isfinite(f).all(1) & np.isfinite(fdot).all(1)
    cubic = np.asarray(info["cubic"])[sel]
    bad_cubic = in_track & finite & ~(cubic <= tol)
    bad = ~in_track | ~finite | bad_cubic
    mode = np.asarray(info["mode"])[row]
    exact = np.flatnonzero(mode == 2)
    a = np.abs(np.where(np.isfinite(amp), amp, 0.0)).max(axis=1)              # (C, NT) strongest channel
    rel = a / np.maximum(a.max(axis=0, keepdims=True), 1e-300)                # relative to the segment's strongest
    power = a ** 2 / np.maximum((a ** 2).sum(axis=0, keepdims=True), 1e-300)   # share of sum of amp^2
    runs = np.split(exact, np.flatnonzero(np.diff(exact) > 1) + 1) if exact.size else []
    print(f"exact segments: {exact.size} of {int((mode > 0).sum())} with signal, in {len(runs)} runs; "
          f"{int(sel.sum())} harmonics; cubic_tol {tol:g}; segment {T:g} s")
    print("  runs (first-last segment): " + ", ".join(f"{r[0]}-{r[-1]}" for r in runs))
    if not exact.size:
        return
    only_cubic = np.array([bad_cubic[:, j].any() and not (~in_track[:, j] | ~finite[:, j]).any() for j in exact])
    uncovered = np.array([(~in_track[:, j]).any() for j in exact])
    print(f"  reason: only the cubic check {int(only_cubic.sum())}, a track not covering the segment "
          f"{int(uncovered.sum())}, non-finite track values {int(np.array([(~finite[:, j] & in_track[:, j]).any() for j in exact]).sum())}")
    n_bad = np.array([bad[:, j].sum() for j in exact])
    strongest = np.array([rel[bad[:, j], j].max() for j in exact])
    share = np.array([power[bad[:, j], j].sum() for j in exact])
    print(f"  failing harmonics per exact segment: median {int(np.median(n_bad))}, max {int(n_bad.max())}")
    print("  strongest failing harmonic, relative to the segment's strongest harmonic: "
          f"median {np.median(strongest):.2e}, 90% {np.quantile(strongest, 0.9):.2e}, max {strongest.max():.2e}")
    print(f"  share of sum |amp|^2 carried by the failing harmonics: median {np.median(share):.2e}, "
          f"90% {np.quantile(share, 0.9):.2e}, max {share.max():.2e}")
    for thr in thresholds:
        keep = np.array([(bad[:, j] & (rel[:, j] >= thr)).any() for j in exact])
        left = exact[keep]
        nrun = len(np.split(left, np.flatnonzero(np.diff(left) > 1) + 1)) if left.size else 0
        print(f"  if failing harmonics below {thr:g} of the strongest did not count: "
              f"{left.size} exact segments in {nrun} runs")
# ---------------------------------------------------------------- ... to here

DAY = 86400.0
DT = 5.0
days, t0 = 36.0, 2.0e7
params = dict(cmp.PARAM_DEFAULTS)
params.update({k: v for k, v in cmp.PRESETS["plunging"].items() if k != "days"})
wf = EMRISparseSTFTWaveform(
    orbits=EqualArmlengthOrbits(force_backend="cpu"), waveform_class="FastKerrEccentricEquatorialFlux",
    waveform_kwargs=dict(inspiral_kwargs=dict(EMRI_INSPIRAL_KWARGS), sum_kwargs=dict(EMRI_SUM_KWARGS)),
    waveform_t0=t0 - DAY, data_td_settings=TDSettings(N=int(round(days * DAY / DT)), dt=DT, t0=t0),
    sampling_frequency=1.0 / DT, tdi_generation="2nd generation", tdi_channels="XYZ", tukey_alpha=0.5,
    stft_dt=DAY / 3, freq_min=1e-4, freq_max=1e-1, cubic_tol=1e-2, fallback_via_polarizations=True,
    buffer_time=15000, linear_envelope=False, force_backend="cpu")  # as recorded
theta = [params[n] for n in cmp.PARAM_NAMES]
wf(*theta, mode_selection_threshold=1e-4)
report_exact_reasons()

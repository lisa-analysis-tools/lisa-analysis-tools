"""Accuracy metrics shared by every source benchmark.

The noise model, the run box and the mojito helpers live in :mod:`.harness`
(the public module the per-source scripts share); they are re-exported here so
the source modules import their metrics from one place.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from .harness import DAY, RunBox, harness_sensitivity, noise_record

__all__ = [
    "DAY",
    "host",
    "fval",
    "flat_mismatch",
    "flat_mismatch_ratio",
    "harness_sensitivity",
    "noise_record",
    "RunBox",
    "waveform_summary",
]


def host(x) -> np.ndarray:
    """``x`` as a host numpy array (device arrays are copied off)."""
    return x.get() if hasattr(x, "get") else np.asarray(x)


def fval(x) -> float:
    """Host float of a (possibly device, possibly complex) scalar."""
    return float(np.real(host(x)))


def flat_mismatch(a, b, t_slice: slice = slice(None)) -> list:
    """Per-channel flat mismatch ``1 - <a,b> / sqrt(<a,a><b,b>)`` of two
    ``(nch, Nf, Nt)`` arrays over the time layers ``t_slice`` (no maximisation)."""
    out = []
    for c in range(len(a)):
        x = np.asarray(host(a[c]), dtype=float)[:, t_slice]
        y = np.asarray(host(b[c]), dtype=float)[:, t_slice]
        out.append(float(1.0 - np.sum(x * y) / np.sqrt(np.sum(x * x) * np.sum(y * y))))
    return out


def flat_mismatch_ratio(a, b) -> tuple:
    """``(1 - Re(O), sqrt(<a,a>/<b,b>))`` of two arrays, flattened (one channel)."""
    a = np.asarray(host(a), float).ravel()
    b = np.asarray(host(b), float).ravel()
    aa, bb, ab = float(a @ a), float(b @ b), float(a @ b)
    return 1.0 - ab / np.sqrt(aa * bb), float(np.sqrt(aa / bb))


def _pool(a: np.ndarray, nf_max: int, nt_max: int) -> np.ndarray:
    """Block-sum ``a`` (Nf, Nt) down to at most ``(nf_max, nt_max)`` (ragged tail dropped)."""
    nf, nt = a.shape
    kf, kt = max(1, -(-nf // nf_max)), max(1, -(-nt // nt_max))
    nf2, nt2 = (nf // kf) * kf, (nt // kt) * kt
    if nf2 == 0 or nt2 == 0:
        return a
    return a[:nf2, :nt2].reshape(nf2 // kf, kf, nt2 // kt, kt).sum(axis=(1, 3))


def waveform_summary(ref, new, layer_df: float, layer_dt: float, t0: float = 0.0,
                     names: Sequence[str] = ("reference", "new"), nf_max: int = 160,
                     nt_max: int = 360, floor: float = 1e-8, f_offset: int = 0) -> dict:
    """Compact, plottable comparison of two ``(nch, Nf, Nt)`` WDM templates.

    Power ``P = sum_c h_c^2`` per pixel, cropped to the pixels where the
    reference carries power (above ``floor`` x its maximum profile, one layer of
    margin), then block-summed to at most ``(nf_max, nt_max)``: the reference map,
    the difference map ``sum_c (new_c - ref_c)^2`` (relative to the reference
    peak), the frequency and time power profiles of both, and the per-channel flat
    mismatch. Everything is a small host array (a few hundred kB as ``.npz``).
    ``f_offset`` is the absolute layer index of row 0 (an active-band array starts at
    ``ind_min_f``); ``t0`` the time of column 0.
    """
    r = np.asarray(host(ref), dtype=float)
    n = np.asarray(host(new), dtype=float)
    if r.shape != n.shape:
        raise ValueError(f"shape mismatch {r.shape} vs {n.shape}")
    p_r = np.sum(r * r, axis=0)
    p_n = np.sum(n * n, axis=0)
    p_d = np.sum((n - r) ** 2, axis=0)
    prof_f = p_r.sum(axis=1)
    prof_t = p_r.sum(axis=0)

    def span(prof):
        on = np.nonzero(prof > floor * max(float(prof.max()), 1e-300))[0]
        if on.size == 0:
            return 0, prof.size
        return max(0, int(on[0]) - 1), min(prof.size, int(on[-1]) + 2)

    f0, f1 = span(prof_f)
    t0i, t1i = span(prof_t)
    crop = (slice(f0, f1), slice(t0i, t1i))
    ref_map = _pool(p_r[crop], nf_max, nt_max)
    diff_map = _pool(p_d[crop], nf_max, nt_max)
    kf = max(1, -(-(f1 - f0) // nf_max))
    kt = max(1, -(-(t1i - t0i) // nt_max))
    peak = float(ref_map.max()) if ref_map.size else 1.0
    return dict(
        names=np.array([str(names[0]), str(names[1])]),
        ref_map=(ref_map / peak).astype(np.float32),
        diff_map=(diff_map / peak).astype(np.float32),
        f_edges=((f_offset + np.arange(f0, f0 + (ref_map.shape[0] + 1) * kf, kf)) * layer_df
                 ).astype(float),
        t_edges=(t0 + np.arange(t0i, t0i + (ref_map.shape[1] + 1) * kt, kt) * layer_dt
                 ).astype(float),
        freq=(f_offset + np.arange(f0, f1) + 0.5) * layer_df,
        prof_f_ref=p_r[f0:f1].sum(axis=1), prof_f_new=p_n[f0:f1].sum(axis=1),
        prof_f_diff=p_d[f0:f1].sum(axis=1),
        time=t0 + (np.arange(t0i, t1i) + 0.5) * layer_dt,
        prof_t_ref=p_r[:, t0i:t1i].sum(axis=0), prof_t_new=p_n[:, t0i:t1i].sum(axis=0),
        prof_t_diff=p_d[:, t0i:t1i].sum(axis=0),
        mismatch=np.array(flat_mismatch(r, n)),
        norm_ratio=np.array([float(np.sqrt(np.sum(n[c] ** 2) / np.sum(r[c] ** 2)))
                             if np.sum(r[c] ** 2) > 0 else np.nan for c in range(len(r))]),
    )

"""What the production on-the-fly MBHB tracks do at their two ends (onset and end), STFT domain.

The question. For an STFT target, ``TDTDIOnFlyWaveformBase._build_rows`` (step 5.5) adds to every
track a zero anchor one sample ``dt`` outside its first and its last node: envelope 0 there, both
phases repeated. ``evaluate_tdi_tracks`` evaluates the not-a-knot cubic splines through these knots
at every data sample (``TDTDIOutput.eval_tdi``: the complex envelope ``c = tdi_amp exp(-i
tdi_phase)`` as real and imaginary parts, and the carrier ``phase_ref``, splined separately). If
``|c|`` at the first node is not small and the next node is far, the cubic through ``(x0 - dt, 0),
(x0, a0), (x1, a1)`` overshoots in ``[x0, x1]`` by roughly ``(x1 - x0) / (4 dt)`` times ``a0``.
This probe measures the knots and the production evaluation at both ends of real tracks.

Two steps::

    py scripts/mbh/direct_stft_onset_probe.py --dump OUT.npz [--system NAME] [--full-check]
    py scripts/mbh/direct_stft_onset_probe.py --dump OUT.npz --mojito-row I [--mojito-root PATH]
    py scripts/mbh/direct_stft_onset_probe.py --analyse OUT.npz [--out FILE.txt]

``--dump`` (HEAVY: phentax + JAX) builds one binary's tracks and stores the knots (anchors
included) and, near each end, production's evaluation at the samples of production's dense grid.
``--system``: a system of ``direct_stft_validation.py`` with the settings of ``PhentaxTest``
(30 days at 5 s, 1-day segments). ``--mojito-row``: MBHB row ``I`` of mojito-light through
``scripts/validation/mojito_sources.py`` (data folder: ``--mojito-root`` or ``MOJITO_DATA_PATH``;
``--start-freq F``, ``--sampling-dt DT``: of its ``mbh_waveform``, e.g. 2e-4 Hz for an onset
inside the window, and the template's spacing, which is the anchor's distance from the first node).
``--full-check`` also runs ``evaluate_tdi_tracks`` in full (memory of a whole dense template) and
compares its mode sum with the stored windows. ``--analyse`` is light (NumPy, SciPy).

Columns of ``--analyse``: one row per end, sub-source (mode) and channel. ``x0, x1, x2`` are the
first three signal knots counted from that end; the anchor is one ``dt`` outside ``x0``.

* ``x0-t0``, ``idx``, ``seg``: ``x0`` from the data start [s], as a sample index, and the STFT
  segment holding it (``out``: outside the STFT segments; the data may end with a partial one).
* ``g1``, ``g2``: ``|x1 - x0|``, ``|x2 - x1|`` [s]; ``g1/4dt``: the rough overshoot estimate.
* ``cA, c0, c1, c2``: ``|c|`` at the anchor, ``x0``, ``x1``, ``x2`` over a reference level ``S``,
  the median of ``|c|`` over signal knots 5 to 20 from that end. ``S`` is the settled level only
  when the nodes are far apart; for closely spaced nodes it lies inside the onset transient.
* ``P1/m``, ``P1/S``: largest ``|c|`` of production's envelope spline at the dense samples of
  ``[anchor, x1]``, over ``m = max(|c(x0)|, |c(x1)|)`` (the overshoot factor: 1 means none) and
  over ``S``; ``P2/m``, ``P2/S``: the same over ``[x1, x2]``, ``m = max(|c(x1)|, |c(x2)|)``.
* ``N1/m`` ... ``N2/S``: the same for SciPy not-a-knot splines through the knots WITHOUT anchors
  (``N1`` over ``[x0, x1]``, where they are defined), at the same samples.
* ``dphi``: largest change of the carrier ``phase_ref`` over ``[x0, x1]`` that the anchor (a
  repeated phase) makes [rad], from the two SciPy mirrors.
* ``E1``: share of the energy (sum of ``series**2``) of the segment holding ``x0`` that lies in
  ``[anchor, x1]``, for the production series of that sub-source and channel.

P, N and ``dphi`` are maxima over production's dense samples: an interval shorter than ``dt``
holds 0 to 2 of them (a factor below 1 then only says where they fall), and ``-`` marks one that
holds none. ``E1`` is ``-`` for an ``x0`` outside the STFT segments, and the two summary lines
rank only the rows whose ``x0`` lies inside them.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
from scipy.interpolate import CubicSpline

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_SYSTEM = "mbh_1e6_5e5_tm20"
REFERENCE = slice(6, 22)  # signal knots 5 to 20 from an end (index 0 is the anchor)


# ------------------------------------------------------------------------------------------------
# --dump (HEAVY)
# ------------------------------------------------------------------------------------------------
def collect(output, eval_times, dense_times, *, t0, dt, nperseg, seg_start, labels, source, theta):
    """Everything ``--analyse`` reads, as a dict for ``np.savez`` (host NumPy arrays: CPU only).

    Args:
        output: Production's ``TDTDIOutput`` with its splines, zero anchors included:
            ``x`` (R, K + 2), ``tdi_amp``, ``tdi_phase`` (R, nch, K + 2), ``phase_ref`` (R, K + 2).
        eval_times: (R, K) the nodes without the anchors (``OnFlyTracks.eval_times``).
        dense_times: (R, n) production's dense grid, ``waveform.get_dense_times(eval_times)``.
        t0, dt, nperseg, seg_start: the data start and spacing and the segment grid
            (``segment_grid(waveform)``: samples per segment, first sample of each segment).
        labels, source, theta: a label per sub-source, a description of the source, its params.

    Near each end the window runs over the samples of ``dense_times`` from ``anchor - 2 dt`` to the
    fourth signal knot (one index range for all rows); the segment energy is that of the segment
    of the dense grid (aligned with the data's) holding the end node.
    """
    x, dense = np.asarray(output.x), np.asarray(dense_times)
    num_rows, num_dense = dense.shape
    gaps, amp = np.stack([x[:, 1] - x[:, 0], x[:, -1] - x[:, -2]]), np.asarray(output.tdi_amp)
    if not np.allclose(gaps, dt) or np.any(amp[..., 0]) or np.any(amp[..., -1]):
        raise ValueError("the tracks have no zero anchors one dt outside their first and last node")
    d = dict(
        source=np.array(source), theta=np.asarray(theta, dtype=float), labels=np.asarray(labels),
        t0=float(t0), dt=float(dt), nperseg=int(nperseg), seg_start=np.asarray(seg_start),
        x=x, tdi_amp=np.asarray(output.tdi_amp), tdi_phase=np.asarray(output.tdi_phase),
        phase_ref=np.asarray(output.phase_ref), eval_times=np.asarray(eval_times),
        dense_t0=dense[:, 0],
    )  # fmt: skip
    ends = {  # (window from, window to, end node)
        "onset": (x[:, 0] - 2 * dt, x[:, 4], x[:, 1]),
        "end": (x[:, -5], x[:, -1] + 2 * dt, x[:, -2]),
    }
    for end, (lo, hi, node) in ends.items():
        i0 = min(np.searchsorted(row, v, "left") for row, v in zip(dense, lo))
        i1 = max(np.searchsorted(row, v, "right") for row, v in zip(dense, hi))
        series, env = _production(output, dense[:, i0:i1])
        j = np.clip(np.floor((node - dense[:, 0]) / (nperseg * dt)), 0, num_dense // nperseg - 1)
        index = j.astype(np.int64)[:, None] * nperseg + np.arange(nperseg)
        t_seg = dense[np.arange(num_rows)[:, None], index]
        seg_series, _ = _production(output, t_seg, envelope=False)
        d.update({
            f"{end}_i0": i0, f"{end}_t": dense[:, i0:i1], f"{end}_series": series,
            f"{end}_env": env, f"{end}_seg_t0": t_seg[:, 0],
            f"{end}_seg_energy": np.sum(seg_series**2, axis=-1),
        })  # fmt: skip
    return d


def _production(output, t, envelope=True):
    """Production's evaluation at the times ``t`` (R, L): the series ``eval_tdi`` returns
    (R, nch, L) and (``envelope``) its envelope spline ``tdi_envelope_spl`` (R, nch, L) complex.

    Zero outside the knots, as ``evaluate_tdi_tracks`` (``error_out_of_bounds=False``). Those
    samples are clipped into the knots first: gpubackendtools' ``searchsorted2d_vec`` offsets the
    rows by the larger of the two spans, so a short window beyond the last knot would be searched
    in the next row (an IndexError on the last). Samples inside are evaluated as they are."""
    nch, x = output.tdi_amp.shape[-2], np.asarray(output.x)
    inside = ((t >= x[:, :1]) & (t <= x[:, -1:]))[:, None, :]
    t = np.clip(t, x[:, :1], x[:, -1:])
    series = np.asarray(output.eval_tdi(t, error_out_of_bounds=False)) * inside
    if not envelope:
        return series, None
    t_env = np.repeat(t[:, None, :], 2 * nch, axis=1)
    e = np.asarray(output.tdi_envelope_spl(t_env, error_out_of_bounds=False))
    return series, (e[:, :nch] + 1j * e[:, nch:]) * inside


def _labels(modes, num_modes):
    """``(l,m)`` per mode in phentax's order (``m >= 0`` modes, then their partners)."""

    def both(name, negative):
        return [*np.ravel(getattr(modes, name)), *np.ravel(getattr(modes, negative, []))]

    ell, em = both("ells", "negative_ls"), both("mms", "negative_mms")
    if len(ell) != num_modes or len(em) != num_modes:
        return [f"mode{k}" for k in range(num_modes)]
    return [f"({int(a)},{int(b)})" for a, b in zip(ell, em)]


def full_check(d, summed):
    """Largest difference between :func:`collect`'s windows summed over the modes and production's
    dense template ``summed`` (nch, n) of the binary (``evaluate_tdi_tracks``), over its largest
    value in the windows."""
    worst = 0.0
    for end in ("onset", "end"):
        window = d[f"{end}_series"].sum(axis=0)
        ref = summed[:, d[f"{end}_i0"] :][:, : window.shape[-1]]
        worst = max(worst, np.abs(window - ref).max() / np.abs(ref).max())
    return worst


def dump(args):
    """HEAVY: build the waveform and one binary's tracks, and write :func:`collect`'s arrays."""
    tic = time.perf_counter()
    sys.path.insert(0, HERE)
    from direct_stft_validation import SYSTEMS, peak_memory_mb, stft_waveform

    from lisatools.reftemplate import segment_grid

    if args.mojito_row is None:
        if args.system not in SYSTEMS:
            sys.exit(f"unknown system {args.system!r}; known: {sorted(SYSTEMS)}")
        wf = stft_waveform(1, 0.1)  # PhentaxTest.setUpClass: 1-day segments, Tukey 0.1
        theta, source = SYSTEMS[args.system], f"system {args.system} (PhentaxTest settings)"
    else:
        sys.path.insert(0, os.path.join(HERE, os.pardir, "validation"))
        import mojito_sources as ms

        try:
            src = ms.load_source(args.mojito_root, "mbh", args.mojito_row)
            orbit = ms.orbits(args.mojito_root, src.orbit_span())
        except FileNotFoundError:  # its message holds the path: not printed
            sys.exit("mojito data not found: give --mojito-root or set MOJITO_DATA_PATH")
        wf = ms.mbh_waveform(src, orbit, start_freq=args.start_freq, sampling_dt=args.sampling_dt)
        theta, source = src.theta, f"mojito-light MBHB row {args.mojito_row} (mojito_sources)"
        if args.start_freq is not None:  # the template then starts inside the window for some rows
            source += f", start_freq {args.start_freq:g} Hz"
        if args.sampling_dt is not None:  # the anchor sits one TEMPLATE sample outside the node
            source += f", sampling_dt {args.sampling_dt:g} s"
    params = [np.atleast_1d(np.asarray(v, dtype=float)) for v in theta]
    tracks = wf.build_tdi_tracks(*params)
    if tracks.parts is not None or tracks.num_binaries != 1:
        raise RuntimeError("expected one binary built in one part")
    grid = segment_grid(wf)
    d = collect(
        tracks.output, tracks.eval_times, wf.get_dense_times(tracks.eval_times),
        t0=wf.data_t0, dt=wf.dt, nperseg=grid.nperseg, seg_start=grid.start,
        labels=_labels(wf.waveform, tracks.num_modes), source=source, theta=theta,
    )  # fmt: skip
    if args.full_check:  # the whole dense template: memory of a production call
        d["full_check"] = full_check(d, np.asarray(wf.evaluate_tdi_tracks(tracks)[1])[0])
    np.savez(args.dump, **d)
    print(f"{source}: {d['x'].shape[0]} sub-sources, {d['x'].shape[1] - 2} nodes each")
    print(f"windows: onset {d['onset_t'].shape[-1]}, end {d['end_t'].shape[-1]} samples")
    took, peak = time.perf_counter() - tic, peak_memory_mb()
    print(f"-> {os.path.basename(args.dump)} ({took:.0f} s, peak {peak:.0f} MB)")


# ------------------------------------------------------------------------------------------------
# --analyse (light)
# ------------------------------------------------------------------------------------------------
def mirror(x, env, ref, t):
    """Production's splines mirrored with SciPy: not-a-knot cubics of the envelope ``env``
    (nch, K) complex (real and imaginary parts) and of the carrier ``ref`` (K,) through ``x``
    (K,), at ``t`` (L,); the envelope is zero outside ``[x[0], x[-1]]``. Returns
    ``(envelope (nch, L) complex, carrier (L,))``."""
    inside = (t >= x[0]) & (t <= x[-1])
    e = CubicSpline(x, np.concatenate([env.real, env.imag]), axis=-1)(t) * inside
    nch = env.shape[0]
    return e[:nch] + 1j * e[nch:], CubicSpline(x, ref)(t)


def _peak(a, mask):
    """Largest ``|a|`` per channel over the samples ``mask`` (NaN when there is none)."""
    return np.abs(a[:, mask]).max(axis=-1) if mask.any() else np.full(a.shape[0], np.nan)


def _cell(value, spec=".2e"):
    """A table cell: ``value`` formatted, ``-`` for NaN (nothing measured)."""
    return "-" if np.isnan(value) else format(value, spec)


def _segment(starts, seg_len, x0):
    """The STFT segment holding ``x0`` as a string, ``out`` outside the STFT segments."""
    s = int(np.searchsorted(starts, x0, "right")) - 1
    return str(s) if 0 <= s < starts.size and x0 < starts[s] + seg_len else "out"


def end_row(d, end, r):
    """Sub-source ``r`` at ``end`` (``"onset"`` | ``"end"``): ``(cells (nch, 20) strings,
    P1/m (nch,), P1/S (nch,), mirror differences (envelope, series) over the largest |c|, whether
    x0 lies inside the STFT segments)``."""
    x, dt, t0 = d["x"][r], float(d["dt"]), float(d["t0"])
    env, ref = d["tdi_amp"][r] * np.exp(-1j * d["tdi_phase"][r]), d["phase_ref"][r]
    t, prod, series = d[f"{end}_t"][r], d[f"{end}_env"][r], d[f"{end}_series"][r]
    seg_len, starts = int(d["nperseg"]) * dt, t0 + d["seg_start"] * dt
    flip = slice(None, None, -1) if end == "end" else slice(None)
    k, c = x[flip], np.abs(env[:, flip])  # knots and |c| from this end, the anchor first

    c_a, ref_a = mirror(x, env, ref, t)
    c_n, ref_n = mirror(x[1:-1], env[:, 1:-1], ref[1:-1], t)
    scale = np.abs(prod).max() or 1.0
    s_a = c_a.real * np.cos(ref_a) + c_a.imag * np.sin(ref_a)
    errors = (np.abs(c_a - prod).max() / scale, np.abs(s_a - series).max() / scale)

    x0, g1, g2 = k[1], abs(k[2] - k[1]), abs(k[3] - k[2])
    seg = _segment(starts, seg_len, x0)
    iv1 = (t >= min(k[0], k[2])) & (t <= max(k[0], k[2]))  # [anchor, x1]
    iv2 = (t >= min(k[2], k[3])) & (t <= max(k[2], k[3]))  # [x1, x2]
    in_n = iv1 & (t >= x[1]) & (t <= x[-2])  # [x0, x1]: where the spline without anchors lives
    level = np.median(c[:, REFERENCE], axis=-1)
    m1, m2 = np.maximum(c[:, 1], c[:, 2]), np.maximum(c[:, 2], c[:, 3])  # each interval's ends
    seg_t0 = d[f"{end}_seg_t0"][r]
    in_seg = iv1 & (t >= seg_t0) & (t < seg_t0 + seg_len - dt / 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        share = np.sum(series[:, in_seg] ** 2, axis=-1) / d[f"{end}_seg_energy"][r]
        peaks = ((prod, iv1, m1), (prod, iv2, m2), (c_n, in_n, m1), (c_n, iv2, m2))
        factors = [_peak(a, iv) / norm for a, iv, top in peaks for norm in (top, level)]
        levels = c[:, :4] / level[:, None]
    if seg == "out":  # that segment never enters a comparison
        share = np.full_like(share, np.nan)
    dphi = np.abs(ref_a - ref_n)[in_n].max() if in_n.any() else np.nan

    common = [f"{x0 - t0:.0f}", f"{(x0 - t0) / dt:.1f}", seg, f"{g1:.1f}", f"{g2:.1f}"]
    cells = [
        common
        + [_cell(v) for v in levels[ch]]
        + [f"{g1 / (4 * dt):.1f}"]
        + [_cell(f[ch]) for f in factors]
        + [_cell(dphi), _cell(share[ch])]
        for ch in range(c.shape[0])
    ]
    return cells, factors[0], factors[1], errors, seg != "out"


def analyse(path, out=None):
    """The table of the module docstring, the check of the mirror and two summary lines."""
    d = np.load(path)
    labels, (num_rows, nch, num_knots) = d["labels"], d["tdi_amp"].shape
    if labels.size != num_rows:
        raise ValueError(f"{labels.size} mode labels for {num_rows} sub-sources")
    names = "x0-t0 idx seg g1 g2 cA c0 c1 c2 g1/4dt P1/m P1/S P2/m P2/S N1/m N1/S N2/m N2/S dphi E1"
    table = [f"{'end':5s} {'mode':7s} ch " + " ".join(f"{n:>9s}" for n in names.split())]
    summary, errors = [], np.zeros(2)
    for end in ("onset", "end"):
        worst = []  # (P1/m, P1/S, label) of the rows whose node lies inside the STFT segments
        for r in range(num_rows):
            cells, f_m, f_s, err, inside = end_row(d, end, r)
            errors = np.maximum(errors, err)
            for ch in range(nch):
                name = f"{labels[r]:7s} {'XYZ'[ch]}"
                table.append(f"{end:5s} {name}  " + " ".join(f"{v:>9s}" for v in cells[ch]))
                if inside:
                    worst.append((f_m[ch], f_s[ch], f"{labels[r]} {'XYZ'[ch]}"))
        node = "first" if end == "onset" else "last"
        if not worst:
            summary.append(f"{end}: not ranked, no {node} node lies inside the STFT segments")
            continue
        by_m = max(worst, key=lambda w: np.nan_to_num(w[0], nan=-1.0))
        by_s = max(worst, key=lambda w: np.nan_to_num(w[1], nan=-1.0))
        summary.append(
            f"worst overshoot factor at the {end} (rows whose {node} node lies inside the STFT "
            f"segments): P1/m {_cell(by_m[0], '.3g')} ({by_m[2]}; there P1/S "
            f"{_cell(by_m[1], '.3g')}); largest P1/S {_cell(by_s[1], '.3g')} ({by_s[2]})"
        )
    flag = "" if errors.max() < 1e-9 else "  <-- NOT at rounding level"
    full = f"{float(d['full_check']):.1e}" if "full_check" in d else "not run (--full-check)"
    dt, num_seg = float(d["dt"]), d["seg_start"].size
    lines = [
        f"source: {d['source']}; theta {np.array2string(d['theta'], precision=6)}",
        f"dt {dt:g} s, nperseg {int(d['nperseg'])}, {num_seg} STFT segments, {num_rows} "
        f"sub-sources x {nch} channels, {num_knots - 2} signal knots + 2 anchors per track",
        "columns: see the module docstring of scripts/mbh/direct_stft_onset_probe.py",
        f"mirror (SciPy, anchors included) vs production at the stored samples, largest "
        f"difference over the window's largest |c|: envelope {errors[0]:.1e}, series "
        f"{errors[1]:.1e}{flag}",
        f"stored windows (mode sum) vs evaluate_tdi_tracks, largest relative difference: {full}",
        "",
        *table,
        "",
        *summary,
    ]
    text = "\n".join(lines)
    print(text)
    if out:
        with open(out, "w") as f:
            f.write(text + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    step = p.add_mutually_exclusive_group(required=True)
    step.add_argument("--dump", metavar="PATH.npz", help="HEAVY: build the tracks, write PATH.npz")
    step.add_argument("--analyse", metavar="PATH.npz", help="light: the table of a dump")
    p.add_argument("--system", default=DEFAULT_SYSTEM, help=f"default {DEFAULT_SYSTEM}")
    p.add_argument("--mojito-row", type=int, default=None, help="MBHB row of mojito-light")
    p.add_argument("--mojito-root", default=None, help="mojito folder (else MOJITO_DATA_PATH)")
    p.add_argument("--start-freq", type=float, default=None, help="mojito row: its start_freq [Hz]")
    p.add_argument("--sampling-dt", type=float, default=None, help="mojito row: template dt [s]")
    p.add_argument("--full-check", action="store_true", help="also the full evaluate_tdi_tracks")
    p.add_argument("--out", default=None, help="--analyse: also write the table to this file")
    args = p.parse_args()
    if args.mojito_row is None and (args.start_freq is not None or args.sampling_dt is not None):
        p.error("--start-freq and --sampling-dt set a mojito row's waveform: give --mojito-row")
    if args.dump:
        dump(args)
    else:
        analyse(args.analyse, args.out)


if __name__ == "__main__":
    main()

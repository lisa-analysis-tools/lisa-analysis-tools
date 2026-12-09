"""Direct STFT templates of mojito-light MBHBs against the production dense template (CPU, NumPy).

The question: on mojito-light MBHB rows (0, 15, 18 by default, through
``scripts/validation/mojito_sources.py``: the global fit's 47.5-day window at 2.5 s, 1-day Tukey
segments, the template starting before the window), is ``MBHDirectSTFT(wf, tol, max_depth=depth)``
within ``tol`` per segment of the production dense template ``wf(*theta)`` placed on the data grid,
at what cost and CPU time, and does it match the mojito signal as the dense template does?

HEAVY (phentax, JAX, the orbits; 7 to 10 GB per row), one row at a time. From the worktree, the
data folder from ``--mojito-root`` or ``MOJITO_DATA_PATH``::

    .claude/pyoverlay/py scripts/mbh/direct_stft_mojito.py --mojito-root <folder> --out <dir>

Untimed first calls: production (the reference), the hand-over ``MBHDirectSTFT.tracks`` (the tracks
of ``dense_stft``, the cost denominators, and of ``direct_stft`` alone), per ``(tol, depth)`` the
adapter with ``stats=True`` (template, counters, warm-up). Times: best of ``--repeat`` more calls of
each, the adapter without ``stats`` (CPU wall time). Depth ``full``: ``plan.FULL``, whatever the
core's default (``max_depth=None``) is.

Columns (``package_mojito_row<i>.txt``; ``package_mojito_headline.txt`` repeats the main ones):

* ``rel all``, ``worst seg``, ``w / tol``: relative L2 of direct - dense over channels and kept
  bins, over all segments and on the worst one (dense norm at least ``FLOOR`` of the largest), and
  worst / tol (`` !``: above 1).
* ``sqrt<d|d>``: noise-weighted norm of direct - dense: ``<a|b> = 2 Re sum conj(a) W b``, ``W = 1 /
  (0.5 lisa_psd_x(f) T mean(w^2))`` (the "mojito at" weight of
  ``scripts/validation/heterodyned_templates.py``, mirrored) over ``f <= F_NOISE_MAX`` only.
* ``evals``, ``full``, ``FFT``: member-sample pairs (all, at full cadence) and (2 x complex + real)
  FFT points over those of ``dense_stft`` on the same splines; ``cells``, ``redone``, ``rounds``,
  ``pairs`` (full-cadence (row, segment) pairs), ``dropped``, ``loops`` (the planner's host
  iterations over tree levels in all its passes, 1 at depth 0; not the depth reached): its stats.
* ``t adapter``: hand-over + ``direct_stft``; ``t direct``: ``direct_stft`` alone on the tracks.
* Sanity: ``mm = 1 - <h|s> / sqrt(<h|h> <s|s>)`` against the mojito signal's STFT on the same grid
  (at the signal's spacing only), flat and noise-weighted; ``d``: direct minus dense; ``noise all``
  (dense only): the other team's uncapped weight, to compare with their tables.
* Per segment: days from the window start, kind (``describe``), share of ``|h|^2``, rel L2.
"""

from __future__ import annotations

import argparse
import gc
import os
import re
import sys
import time
import traceback
import warnings
from dataclasses import dataclass
from functools import partial

import numpy as np

from lisatools.direct_stft import dense_stft, direct_stft
from lisatools.direct_stft.plan import FULL, full_depth
from lisatools.reftemplate import segment_grid
from lisatools.utils.utility import asnumpy

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, os.pardir, "validation")]
import mojito_sources as ms  # noqa: E402  (builds nothing on import)
from direct_stft_validation import (  # noqa: E402  (the validation script's helpers)
    DAY,
    Case,
    chunks,
    describe,
    errors,
    inner,
    lisa_psd_x,
    peak_memory_mb,
    power,
    sub_grid,
    timing_label,
)

OUT = os.path.join(HERE, "direct_stft_out")
HOST_LABEL = "this machine"
#: Member-sample pairs per call of ``dense_stft`` (about 365 B each), run in chunks of segments.
CORE_PAIRS = 1_000_000
#: Noise-weighted sums stop below the first zero of ``lisa_psd_x``, c / 2L = 0.05996 Hz, inside the
#: 0.1 Hz band: there the nearest pixel would outweigh a 3 mHz one 2.4e3 times, so content that is
#: not TDI-shaped (leakage a decimated cell drops, a spline tail) would dominate the sums.
F_NOISE_MAX = 0.05
NOISE_NOTE = (
    f"noise weight W = 1 / (0.5 lisa_psd_x(f) T mean(w^2)) per channel over f <= {F_NOISE_MAX:g} Hz"
    " (lisa_psd_x is zero at 0.05996 Hz, inside the band); 'noise all': the other team's uncapped W"
)
_DIRS = re.compile(r"(?<![\w.])(?:/[^/\s\"':]+)+/")  # the folders of an absolute path


# ---- small helpers (light) ---------------------------------------------------------------------
def without_dirs(text):
    """``text`` with every absolute path cut to its file name (no home, user or data folder)."""
    return _DIRS.sub("", text)


def depth_token(text):
    """A ``--max-depth`` token: ``full`` (``plan.FULL``, printed as itself) or an integer >= 0
    (the core clamps it to the full depth)."""
    if text == FULL:
        return FULL
    if not text.isdigit():
        raise argparse.ArgumentTypeError(f"{text!r}: an integer >= 0 or {FULL!r}")
    return int(text)


def best_time(fn, repeat):
    """Best wall time [s] of ``repeat`` calls of ``fn`` (after an untimed call by the caller);
    the results are dropped at once."""
    best = np.inf
    for _ in range(repeat):
        tic = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - tic)
    return best


def pixel_weights(grid):
    """``{name: (NF,) W}``: flat; the noise weight over ``f <= F_NOISE_MAX``; and "noise all", the
    noise weight over the whole band (``heterodyned_templates.pixel_weights`` for an MBHB)."""
    freqs = (grid.bin_lo + np.arange(grid.num_freqs)) / grid.duration
    noise = 1.0 / (0.5 * lisa_psd_x(freqs) * grid.duration * np.mean(grid.window**2))
    capped = noise * (freqs <= F_NOISE_MAX)
    return {"flat": np.ones(freqs.size), "noise": capped, "noise all": noise}


def norm(a, w):
    """``sqrt(<a|a>)``, ``<a|b> = 2 Re sum conj(a) W b`` over channels, segments and bins."""
    return np.sqrt(2.0 * inner(a, a, w))


def mismatches(h, signal, weights):
    """``{name: 1 - <h|s> / sqrt(<h|h> <s|s>)}`` of a ``(nch, NT, NF)`` template; empty without a
    signal."""
    if signal is None:
        return {}
    return {
        name: 1.0 - inner(h, signal, w) / np.sqrt(inner(h, h, w) * inner(signal, signal, w))
        for name, w in weights.items()
    }


def signal_pixels(src, grid):
    """The mojito signal on the template's grid, ``(nch, NT, NF)``; None when the template is not
    sampled as the signal (``--sampling-dt``): the signal is not resampled."""
    if abs(grid.dt - src.dt) > 1e-9 * src.dt or abs(grid.t0 - src.t0) > 1e-3 * src.dt:
        return None
    return grid.transform(src.data[:, grid.start[:, None] + np.arange(grid.nperseg)])


def cost(stats, core):
    """The adapter's counters; evaluations and FFT points as fractions of ``dense_stft``'s."""
    points = 2 * sum(stats["fft_points"].values()) + stats["rfft_points"]
    return dict(
        evals=stats["evaluations"] / max(core["evaluations"], 1),
        full=stats["evaluations_full"] / max(core["evaluations"], 1),
        fft=points / max(core["rfft_points"], 1),
        cells=int(stats["cells"]),
        redone=int(stats["redone"]),
        rounds=int(stats["check_rounds"]),
        pairs=int(stats["full_buffers"]),
        dropped=int(stats["dropped_pairs"][0].size),
        loops=int(stats["host_steps"]["tree_levels"]),
    )


def write(path, lines):
    """Write the lines and print them; only the file name is printed (no path of this machine)."""
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines) + f"\n-> {os.path.basename(path)}\n", flush=True)


# ---- one row (HEAVY) ---------------------------------------------------------------------------
@dataclass
class Row:
    """What every ``(tol, depth)`` of a row is compared with."""

    theta: list  # the waveform's parameters, one-element arrays
    tracks: object  # CubicTracks of the untimed hand-over
    reference: np.ndarray  # (1, nch, NT, NF) production dense template on the grid
    norm2: np.ndarray  # (1, NT) power(reference)
    core: dict  # dense_stft's evaluations and rfft_points
    signal: np.ndarray | None  # (nch, NT, NF) mojito signal; None: another spacing
    weights: dict  # pixel_weights
    mm: dict  # weight name -> mismatch of the reference with the signal


@dataclass
class Run:
    """One ``(tol, depth)`` of a row."""

    tol: float
    depth: int | str  # an integer or plan.FULL
    rel: np.ndarray  # (1, NT) relative L2 per segment
    worst: float
    overall: float
    dd: float  # sqrt<d|d>
    cost: dict
    seconds: tuple  # whole adapter call, direct_stft alone
    mm: dict  # weight name -> mismatch with the signal (empty without one)


def load(args, index):
    """Row ``index`` of mojito-light and its waveform. A data file that cannot be read exits
    without its path (the loader's messages hold it)."""
    try:
        src = ms.load_source(args.mojito_root, "mbh", index)
        orbit = ms.orbits(args.mojito_root, src.orbit_span(args.start_freq))
    except OSError as exc:  # FileNotFoundError, h5py's errors
        sys.exit(
            f"mojito row {index}: {type(exc).__name__} reading the data (path not printed); "
            "give --mojito-root or set MOJITO_DATA_PATH"
        )
    wf = ms.mbh_waveform(src, orbit, start_freq=args.start_freq, sampling_dt=args.sampling_dt)
    return src, wf


def core_dense(tracks, grid, reference):
    """``dense_stft`` on the tracks' splines by chunks of segments: ``(its evaluations and real
    FFT points, (worst, overall) relative L2 of it from the production template)``."""
    count = dict(evaluations=0, rfft_points=0)
    diff2 = power(reference)  # outside the chunks dense_stft is zero
    for part in chunks(tracks, grid, CORE_PAIRS):  # script: a loop over chunks of segments
        stats = {}
        got = asnumpy(dense_stft(tracks, sub_grid(grid, part), stats=stats))
        diff2[:, part] = power(got - reference[:, :, part])
        for key in count:
            count[key] += int(stats[key])
    worst, overall, _ = errors(diff2, power(reference))
    return count, (worst, overall)


def run_config(row, adapter, repeat):
    """The direct template of ``adapter`` (made with ``stats=True``): its errors, cost and sanity
    mismatch; then the best times of the same adapter without ``stats`` and of ``direct_stft``
    alone on its grid (both warmed up by the first call)."""
    direct = asnumpy(adapter(*row.theta)[0])  # untimed: builds the grid's constants
    if direct.shape != row.reference.shape:
        raise RuntimeError(f"direct {direct.shape} and dense {row.reference.shape} differ")
    counters = cost(adapter.last_stats, row.core)  # before the timed calls reset last_stats
    d = direct - row.reference
    worst, overall, rel = errors(power(d), row.norm2)
    dd, mm = norm(d, row.weights["noise"]), mismatches(direct[0], row.signal, row.weights)
    del direct, d
    adapter.stats = False  # timed as in production
    tol, depth = adapter.tol, adapter.max_depth
    alone = partial(direct_stft, row.tracks, adapter.grid, tol, max_depth=depth)
    seconds = (best_time(partial(adapter, *row.theta), repeat), best_time(alone, repeat))
    return Run(tol, depth, rel, worst, overall, dd, counters, seconds, mm)


def run_row(index, args):
    """HEAVY: row ``index`` -> ``(lines of its file, its headline rows)``."""
    from lisatools.sources.bbh.direct_stft import MBHDirectSTFT

    src, wf = load(args, index)
    theta = [np.atleast_1d(np.asarray(v, dtype=float)) for v in src.theta]
    grid = segment_grid(wf)

    def production():
        template, _, start_times = wf(*theta)
        return asnumpy(grid.place(template, start_times, xp=wf.xp))

    reference = production()  # the untimed call: the reference
    times = {"production": best_time(production, args.repeat)}
    handover = MBHDirectSTFT(wf).tracks
    tracks = handover(*theta)  # the untimed call: the tracks of dense_stft and direct_stft alone
    times["hand-over"] = best_time(partial(handover, *theta), args.repeat)
    core, core_err = core_dense(tracks, grid, reference)
    signal, weights = signal_pixels(src, grid), pixel_weights(grid)
    mm = mismatches(reference[0], signal, weights)
    row = Row(theta, tracks, reference, power(reference), core, signal, weights, mm)
    configs = [(tol, depth) for tol in args.tols for depth in args.max_depth]
    adapters = (MBHDirectSTFT(wf, tol, max_depth=depth, stats=True) for tol, depth in configs)
    runs = [run_config(row, adapter, args.repeat) for adapter in adapters]

    source = "MBHDirectSTFT.tracks (STFT domain: zero anchors)"
    window, n_data = f"Tukey {wf.tukey_alpha:g}", int(wf.domain_settings.N)
    case = Case(f"mojito_row{index}", source, "own, contiguous", window, tracks, grid, n_data)
    head, kinds = describe(case, row.norm2[0] > 0)
    start = "3 d before the window" if args.start_freq is None else f"{args.start_freq:g} Hz"
    lines = [
        f"mojito-light MBHB row {index} (scripts/validation/mojito_sources.py); columns: see the "
        "module docstring of scripts/mbh/direct_stft_mojito.py",
        *(f"  {note}" for note in src.notes if not note.startswith("brick")),
        "  theta: " + ", ".join(f"{n} {float(v):.6g}" for n, v in zip(src.names, src.theta)),
        f"  template: mojito_sources.mbh_waveform, start {start}, spacing {grid.dt:g} s",
        *head,
        f"depth {FULL}: plan.FULL = {full_depth(grid.nperseg)} levels on this grid "
        "(plan.full_depth); the stats do not give the depth a span reached",
        NOISE_NOTE,
        "production dense template (the reference): waveform(*theta) placed on the grid; "
        f"sqrt<h|h> = {norm(reference, weights['noise']):.5g}",
        f"dense_stft on the same splines (the cost denominators): {core['evaluations']} "
        f"evaluations, {core['rfft_points']} real FFT points; against production: all "
        f"{core_err[1]:.1e}, worst seg {core_err[0]:.1e}",
        f"times: {timing_label(args.host_label)}; best of {args.repeat} after one untimed call: "
        + ", ".join(f"{name} {t:.2f} s" for name, t in times.items()),
        f"peak resident memory of this process so far (rows up to here): {peak_memory_mb():.0f} MB",
        *config_table(runs),
        *sanity(row, runs, grid.dt, src.dt),
        *per_segment(grid, kinds, row.norm2, runs),
    ]
    return lines, headline_rows(index, runs, times, mm)


# ---- tables (light) ----------------------------------------------------------------------------
def config_table(runs):
    """Accuracy, cost and times per ``(tol, depth)`` against the production dense template."""
    lines = [
        "",
        "DIRECT (MBHDirectSTFT, stats=True) AGAINST THE PRODUCTION DENSE TEMPLATE",
        f"    tol depth loops | {'rel all':>8s} {'worst seg':>9s} {'w / tol':>7s} | "
        f"{'sqrt<d|d>':>9s} | {'evals':>7s} {'full':>7s} {'FFT':>6s} | {'cells':>6s} "
        f"{'redone':>6s} {'rounds':>6s} {'pairs':>5s} {'dropped':>7s} | {'t adapter':>9s} "
        f"{'t direct':>8s}",
    ]
    for run in runs:
        c, flag = run.cost, " !" if run.worst > run.tol else ""
        lines.append(
            f"  {run.tol:5.0e} {run.depth!s:>5s} {c['loops']:5d} | "
            f"{run.overall:8.1e} {run.worst:9.1e} {run.worst / run.tol:7.2f} | {run.dd:9.1e} | "
            f"{c['evals']:7.4f} {c['full']:7.4f} {c['fft']:6.3f} | {c['cells']:6d} "
            f"{c['redone']:6d} {c['rounds']:6d} {c['pairs']:5d} {c['dropped']:7d} | "
            f"{run.seconds[0]:9.2f} {run.seconds[1]:8.2f}{flag}"
        )
    return lines


def sanity(row, runs, template_dt, signal_dt):
    """Mismatch of the dense and of each direct template against the mojito signal."""
    title = "SANITY: against the mojito signal (its STFT on the same grid)"
    if row.signal is None:
        why = f"the template's spacing {template_dt:g} s is not the signal's {signal_dt:g} s"
        return ["", f"{title}: not computed, {why} (the signal is not resampled)"]
    h, s = row.reference[0], row.signal
    dense = "; ".join(
        f"{name} mm {row.mm[name]:.3e}, |h| {norm(h, w):.5g}, |s| {norm(s, w):.5g}"
        for name, w in row.weights.items()
    )
    keys = ("flat", "noise")  # 'noise all' only on the dense line
    columns = " | ".join(f"{k + ' mm':>10s} {'d':>9s}" for k in keys)
    lines = ["", title, f"  dense: {dense}", f"    tol depth | {columns}"]
    for run in runs:
        cells = " | ".join(f"{run.mm[k]:10.3e} {run.mm[k] - row.mm[k]:9.1e}" for k in keys)
        lines.append(f"  {run.tol:5.0e} {run.depth!s:>5s} | {cells}")
    return lines


def per_segment(grid, kinds, norm2, runs):
    """Relative L2 of each segment with signal per ``(tol, depth)``."""
    share = norm2[0] / max(norm2[0].sum(), 1e-300)
    keys = " ".join(f"{f'{run.tol:.0e}/{run.depth}':>10s}" for run in runs)
    lines = [
        "",
        "PER SEGMENT (the binary): relative L2 of each segment against its own dense norm",
        f"  {'seg':>4s} {'days':>13s} {'kind':9s} {'share|h|^2':>10s} | {keys}",
    ]
    for k in np.flatnonzero(norm2[0] > 0):
        first = grid.start[k] * grid.dt / DAY
        lines.append(
            f"  {k:4d} {first:6.2f}-{first + grid.duration / DAY:6.2f} {kinds[k]:9s} "
            f"{share[k]:10.2e} | " + " ".join(f"{run.rel[0, k]:10.1e}" for run in runs)
        )
    return lines


def headline_rows(index, runs, times, dense_mm):
    """One headline row per ``(tol, depth)``; ``d noise mm``: direct minus dense, noise weight."""
    rows = []
    for run in runs:
        delta = run.mm["noise"] - dense_mm["noise"] if dense_mm else np.nan
        rows.append(
            f"  {index:4d} | {run.tol:5.0e} {run.depth!s:>5s} | {run.overall:8.1e} "
            f"{run.worst:9.1e} {run.worst / run.tol:7.2f} | {run.cost['evals']:7.4f} "
            f"{run.cost['fft']:6.3f} | {times['production']:7.2f} {times['hand-over']:7.2f} "
            f"{run.seconds[0]:9.2f} {run.seconds[1]:8.2f} | {delta:11.1e}"
            + (" !" if run.worst > run.tol else "")
        )
    return rows


def headline_lines(rows, args):
    return [
        "HEADLINE: MBHDirectSTFT against the production dense template, mojito-light MBHBs; "
        f"times {timing_label(args.host_label)}, best of {args.repeat} after one untimed call "
        "(t prod: production call, t hand: tracks hand-over); columns: module docstring of "
        "scripts/mbh/direct_stft_mojito.py; per-row tables in package_mojito_row<i>.txt",
        f"  {NOISE_NOTE}",
        f"  {'row':>4s} | {'tol':>5s} {'depth':>5s} | {'rel all':>8s} {'worst seg':>9s} "
        f"{'w / tol':>7s} | {'evals':>7s} {'FFT':>6s} | {'t prod':>7s} {'t hand':>7s} "
        f"{'t adapter':>9s} {'t direct':>8s} | {'d noise mm':>11s}",
        *rows,
    ]


# ---- command line ------------------------------------------------------------------------------
def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--rows", type=int, nargs="+", default=[0, 15, 18], help="default 0 15 18")
    p.add_argument("--tols", type=float, nargs="+", default=[1e-4, 1e-5], help="default 1e-4 1e-5")
    depths = f"integers >= 0 (clamped) or {FULL!r} (plan.FULL); default 0 {FULL}"
    p.add_argument("--max-depth", type=depth_token, nargs="+", default=[0, FULL], help=depths)
    p.add_argument("--repeat", type=int, default=2, help="timed calls of each (>= 1); default 2")
    p.add_argument("--start-freq", type=float, help="[Hz]; default: 3 d before the window")
    p.add_argument("--sampling-dt", type=float, help="template [s]; default 2.5 s (else no sanity)")
    p.add_argument("--mojito-root", help="mojito-light folder; default MOJITO_DATA_PATH")
    p.add_argument("--out", default=OUT, help="folder of the tables; default direct_stft_out here")
    p.add_argument("--host-label", default=HOST_LABEL, help=f"default {HOST_LABEL!r}")
    args = p.parse_args(argv)
    if args.repeat < 1:
        p.error("--repeat must be >= 1")
    return args


def main():
    # warnings and tracebacks name their source files: print them without the folders
    warnings.formatwarning = lambda message, category, filename, lineno, line=None: without_dirs(
        f"{filename}:{lineno}: {category.__name__}: {message}\n"
    )
    sys.excepthook = lambda *exc: sys.stderr.write(
        without_dirs("".join(traceback.format_exception(*exc)))
    )
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    headline = []
    for index in args.rows:  # one row at a time: its arrays are freed before the next
        lines, rows = run_row(index, args)
        write(os.path.join(args.out, f"package_mojito_row{index}.txt"), lines)
        headline += rows
        gc.collect()
    write(os.path.join(args.out, "package_mojito_headline.txt"), headline_lines(headline, args))
    print(f"peak resident memory of this process: {peak_memory_mb():.0f} MB")


if __name__ == "__main__":
    main()

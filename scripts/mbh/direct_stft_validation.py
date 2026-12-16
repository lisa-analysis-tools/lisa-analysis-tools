"""Accuracy and cost of ``lisatools.direct_stft`` against the dense construction (CPU, NumPy).

For each system x grid x ``tol`` x ``max_depth``, ``direct_stft`` against ``dense_stft`` on the same
splines: the relative L2 difference over all segments and on the worst (row, segment), next to
``tol``; ``sqrt(<d|d>)`` next to ``sqrt(<h|h>)`` (noise shape ``lisa_psd_x`` on every channel,
overlap-aware weights, as in the prototype ``direct_stft_spike.py``); the cost as fractions of
dense (evaluations = member-sample pairs; FFT = (2 x complex + real) points over dense real
points, the prototype's measure); cells, cells redone, check rounds, (row, segment) pairs at full
cadence; CPU wall times, after one untimed call of each (labelled with ``--host-label``).

Sources:

* default (light): the prototype's three MBHB systems from their cached knots
  (``direct_stft_out/cache``; made in the TD domain, so without zero anchors) on its three grids;
* ``--synthetic``: also a lighter synthetic binary and the envelope-null fixture of
  ``tests/_direct_stft_synthetic.py`` (8 days) on that module's three grids;
* ``--from-waveform`` (HEAVY: phentax and a JAX compile per segment length; measured on a laptop
  CPU: 5.4 GB for one system on one grid, 7.3 GB and 3 min for all systems and grids): the
  same three systems through ``MBHDirectSTFT.tracks`` with the waveform in the STFT domain (zero
  anchors), also compared with the PRODUCTION dense path, ``waveform(*params)`` placed on the data
  grid as ``lisatools.sources.bbh.reftemplate`` does (contiguous grids with the waveform's own
  window only; the Hann grid is compared with ``dense_stft`` alone).

Memory: the segments that hold signal are processed in chunks of at most ``--max-pairs``
member-sample pairs at full cadence (about 365 B each). A segment's result does not depend on the
other segments of the grid (bitwise on NumPy), so errors and counters are those of one call per
grid; the wall times add the set-up of a call (knot summary, plan: column ``t plan``) once per
chunk (column ``calls``). ``--max-pairs 0``: one call per grid. The floor is one segment per call
(the direct path needs a whole (row, segment)): the light run peaks at about 1.1 GB, on the
lighter cached system's 7-day segments.

Tables: ``package_<system>__<grid>.txt`` and one headline file of the cases run, in ``--out``
(default ``direct_stft_out``, where the committed tables are: rerun a few cases elsewhere), all
printed::

    .claude/pyoverlay/py scripts/mbh/direct_stft_validation.py --synthetic   # the committed tables
    .claude/pyoverlay/py scripts/mbh/direct_stft_validation.py --systems mbh_1e6_5e5_tm20 \\
        --grids hann_1d_hop4 --tols 1e-4 --out /tmp/direct_stft_check
    .claude/pyoverlay/py scripts/mbh/direct_stft_validation.py --from-waveform     # heavy
"""

from __future__ import annotations

import argparse
import os
import resource
import sys
import time
from dataclasses import dataclass

import numpy as np
from scipy.signal.windows import hann, tukey

from lisatools.direct_stft import CubicTracks, cubic_tracks, dense_stft, direct_stft, knot_summary
from lisatools.direct_stft.stft import DEFAULT_MAX_PAIRS
from lisatools.direct_stft.plan import FULL, live_pairs
from lisatools.reftemplate.grid import SegmentGrid
from lisatools.utils.utility import asnumpy

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "direct_stft_out")
CACHE = os.path.join(OUT, "cache")
TESTS = os.path.join(HERE, os.pardir, os.pardir, "tests")

DAY, DT, T0 = 86400.0, 5.0, 97729089.327664  # the prototype's
DATA_DAYS = 30
N_DATA = int(round(DATA_DAYS * DAY / DT))
F_MIN, F_MAX = 5e-5, 5e-2
#: The prototype's on-the-fly settings and systems: (m1, m2, s1z, s2z, dist, phi, inc, psi, ra,
#: dec, t_merge); the cached knots of a system are ``cache/tracks_<system>_30d.npz``.
PHENTAX = dict(
    higher_modes=[21, 33, 44],
    include_negative_modes=True,
    t_low_fit=True,
    coarse_grain=True,
    atol=1e-12,
    rtol=1e-12,
)
START_FREQ = 2e-4
_ANGLES = (0.7, 1.0, 0.4, 1.3, -0.35)
SYSTEMS = {
    "mbh_1e6_5e5_tm20": (1e6, 5e5, 0.3, -0.2, 3e4, *_ANGLES, 20.0 * DAY),
    "mbh_1e6_5e5_tm19.6": (1e6, 5e5, 0.3, -0.2, 3e4, *_ANGLES, 19.6 * DAY),
    "mbh_3e5_1.5e5_tm20": (3e5, 1.5e5, 0.3, -0.2, 3e4, *_ANGLES, 20.0 * DAY),
}
#: ``--synthetic``: keyword arguments of ``merger_tracks``. "light": a lighter binary (ringdown at
#: 0.03 Hz, family 1 at 0.045 Hz, a faster chirp); "null": channel 2's envelope changes sign
#: during the inspiral.
SYNTHETIC = {
    "synthetic_light": dict(f_ringdown=0.03, tau_ringdown=45.0),
    "synthetic_null": dict(null=3 * DAY),
}
SYNTHETIC_SAMPLES = 8 * 17280  # the data of the fixture's grids
#: A (row, segment) whose dense norm is below this fraction of its row's largest holds nothing
#: but the last ringing of a spline: it is left out of the worst segment (as in the core tests).
FLOOR = 1e-13
#: The machine named in the tables, unless ``--host-label`` says otherwise (the host name is
#: never read: the tables are committed).
HOST_LABEL = "local machine"


def timing_label(host):
    """How the wall times are labelled."""
    return f"CPU, NumPy, {host}"


def depth_value(text):
    """``--max-depth`` item: ``full`` (``plan.FULL``, the full depth of ``plan.full_depth``) or
    an integer >= 0 (clamped to the full depth by the core)."""
    if text == FULL:
        return FULL
    value = int(text)
    if value < 0:
        raise ValueError(text)
    return value


def depth_label(depth):
    """How a depth is printed: ``full`` or the integer."""
    return str(depth)


# ------------------------------------------------------------------------------------------------
# systems and grids
# ------------------------------------------------------------------------------------------------
@dataclass
class Case:
    """One system on one grid, and what to compare its direct template with."""

    system: str
    source: str  # where the tracks come from, in words
    grid_name: str
    window: str  # the grid's window, in words
    tracks: CubicTracks
    grid: SegmentGrid
    n_data: int  # samples of the data (for the overlap-aware inner product)
    production: np.ndarray | None = None  # (R, nch, NT, NF) production dense template, if any
    production_seconds: float = np.nan


def prototype_grids(alpha=0.1, n_data=N_DATA):
    """The prototype's three grids by name (its ``make_grids``): contiguous Tukey segments of 1
    and 7 days from sample 0 to past the end of the data, periodic Hann segments of 1 day every
    quarter day; band ``[F_MIN, F_MAX]``."""

    def grid(nper, start, window):
        T = nper * DT
        bin_lo = int(np.ceil(F_MIN * T - 1e-9))
        bin_hi = min(int(np.floor(F_MAX * T + 1e-9)), nper // 2)
        return SegmentGrid(T0, DT, start, nper, window, bin_lo, bin_hi - bin_lo + 1)

    day, week = int(round(DAY / DT)), int(round(7 * DAY / DT))
    hop = day // 4
    return {
        f"tukey{alpha:g}_1d_contig": grid(day, np.arange(0, n_data, day), tukey(day, alpha)),
        f"tukey{alpha:g}_7d_contig": grid(week, np.arange(0, n_data, week), tukey(week, alpha)),
        "hann_1d_hop4": grid(day, np.arange(0, n_data - day + hop, hop), hann(day, sym=False)),
    }


def load_cached(system, xp=np) -> CubicTracks:
    """The cached knots of a system as one row: 8 sub-sources, families ``s % 4`` (sub-sources
    ``s`` and ``s + 4`` are a mode and its negative-m partner)."""
    data = np.load(os.path.join(CACHE, f"tracks_{system}_{DATA_DAYS}d.npz"))
    num = data["x"].shape[0]
    return cubic_tracks(
        data["x"], data["c"], data["phi"], np.zeros(num, int), np.arange(num) % 4, xp=xp
    )


def cached_cases(alpha, systems, grid_names):
    """The cached systems on the prototype's grids named in ``grid_names`` (all when None)."""
    grids = pick_grids(prototype_grids(alpha), grid_names, strict=False)
    for system in systems:
        tracks = load_cached(system)
        for name, grid in grids.items():
            window = "Hann (periodic)" if name.startswith("hann") else f"Tukey {alpha:g}"
            source = "cached knots (TD domain: no zero anchors)"
            yield Case(system, source, name, window, tracks, grid, N_DATA)


def synthetic_grids(alpha):
    """The three grids of ``tests/_direct_stft_synthetic.py`` (8 days) by name: ``(grid, window
    in words)``."""
    sys.path.insert(0, os.path.abspath(TESTS))
    from _direct_stft_synthetic import grids

    made = grids(n_data=SYNTHETIC_SAMPLES, alpha=alpha)
    return {
        f"tukey{alpha:g}_1d_contig": (made["tukey"], f"Tukey {alpha:g}"),
        f"tukey{alpha:g}_4d_contig": (made["tukey_long"], f"Tukey {alpha:g}"),
        "hann_1d_hop4": (made["hann_hop4"], "Hann (periodic)"),
    }


def synthetic_cases(alpha, grid_names):
    """The ``SYNTHETIC`` fixtures on the synthetic grids named in ``grid_names`` (all when
    None)."""
    grids = pick_grids(synthetic_grids(alpha), grid_names, strict=False)
    from _direct_stft_synthetic import merger_tracks  # on the path since synthetic_grids

    for system, kwargs in SYNTHETIC.items():
        nodes = merger_tracks(**kwargs)
        tracks = cubic_tracks(nodes.knots, nodes.envelope, nodes.phase, nodes.row, nodes.family)
        settings = ", ".join(f"{k}={v:g}" for k, v in kwargs.items())
        for name, (grid, window) in grids.items():
            source = f"synthetic, merger_tracks({settings})"
            yield Case(system, source, name, window, tracks, grid, SYNTHETIC_SAMPLES)


def stft_waveform(segment_days, alpha, backend="cpu", **kwargs):
    """The prototype's on-the-fly MBHB waveform in the STFT domain (zero anchors at the ends of
    the tracks): 30 days at 5 s, segments of ``segment_days``, Tukey ``alpha``, band ``[F_MIN,
    F_MAX]``, with the recorded on-the-fly merger on the absolute response clock
    (``response_epoch=None``). HEAVY (phentax, JAX)."""
    sys.modules.setdefault("scienceplots", None)
    from lisatools.detector import EqualArmlengthOrbits
    from lisatools.domains import TDSettings
    from lisatools.sources.bbh.waveform import PhenomTHMTDIOnFlyWaveform

    return PhenomTHMTDIOnFlyWaveform(
        waveform_kwargs=dict(PHENTAX),
        Tobs=DATA_DAYS * DAY,
        waveform_t0=T0,
        data_td_settings=TDSettings(N_DATA, DT, t0=T0, force_backend=backend),
        tdi_generation="2nd generation",
        tdi_channels="XYZ",
        sampling_frequency=1.0 / DT,
        orbits=EqualArmlengthOrbits(force_backend=backend),
        start_freq=START_FREQ,
        use_reference_time=True,
        stft_dt=segment_days * DAY,
        tukey_alpha=alpha,
        freq_min=F_MIN,
        freq_max=F_MAX,
        force_backend=backend,
        merger_response="onfly",
        response_epoch=None,
        **kwargs,
    )


def waveform_grid_specs(alpha):
    """The prototype's grids as ``MBHDirectSTFT`` settings: name -> (segment days, overlap,
    window: None for the waveform's own Tukey window, "hann" for a periodic Hann window)."""
    return {
        f"tukey{alpha:g}_1d_contig": (1, 1, None),
        f"tukey{alpha:g}_7d_contig": (7, 1, None),
        "hann_1d_hop4": (1, 4, "hann"),
    }


def waveform_cases(alpha, systems, grid_names):
    """HEAVY. The systems through ``MBHDirectSTFT.tracks``; on the waveform's own (contiguous,
    Tukey) grids also the production dense template, ``waveform(*params)`` on the data grid."""
    from lisatools.sources.bbh.direct_stft import MBHDirectSTFT

    specs = pick_grids(waveform_grid_specs(alpha), grid_names, strict=False)
    waves = {days: stft_waveform(days, alpha) for days in {s[0] for s in specs.values()}}
    for system in systems:
        params = [np.atleast_1d(v) for v in SYSTEMS[system]]
        for name, (days, overlap, window) in specs.items():
            wf = waves[days]
            hann_window = None if window is None else hann(wf.nperseg, sym=False)
            adapter = MBHDirectSTFT(wf, overlap=overlap, window=hann_window)
            grid = adapter.grid
            case = Case(
                system + "_waveform",
                "MBHDirectSTFT.tracks (STFT domain: zero anchors)",
                name,
                f"Tukey {alpha:g}" if window is None else "Hann (periodic)",
                adapter.tracks(*params),
                grid,
                int(wf.domain_settings.N),
            )
            if window is None and overlap == 1:  # the waveform's own grid
                tic = time.perf_counter()
                template, _, start_times = wf(*params)
                case.production = asnumpy(grid.place(template, start_times, xp=wf.xp))
                case.production_seconds = time.perf_counter() - tic
                del template
            yield case


def pick_grids(table, names, strict=True):
    """The entries of a table of grids named in ``names`` (all when None). A name the table does
    not have exits (``strict``) or is passed over (the caller checked it against another
    table)."""
    if not names:
        return table
    unknown = set(names) - set(table)
    if unknown and strict:
        raise SystemExit(f"unknown grid(s) {sorted(unknown)}; known: {sorted(table)}")
    return {name: table[name] for name in names if name in table}


def sub_grid(grid, segments):
    """The grid restricted to some of its segments (any subset: the core takes any starts)."""
    return SegmentGrid(
        grid.t0, grid.dt, grid.start[segments], grid.nperseg, grid.window, grid.bin_lo,
        grid.num_freqs,
    )  # fmt: skip


# ------------------------------------------------------------------------------------------------
# measures
# ------------------------------------------------------------------------------------------------
def lisa_psd_x(f):
    """Rough TDI-X-like noise shape (SciRDv1 OMS + acc): the prototype's."""
    f = np.maximum(f, 1e-6)
    L, c = 2.5e9, 299792458.0
    soms = (15e-12) ** 2 * (1 + (2e-3 / f) ** 4) * (2 * np.pi * f / c) ** 2
    sacc = (3e-15) ** 2 * (1 + (0.4e-3 / f) ** 2) * (1 + (f / 8e-3) ** 4) / (2 * np.pi * f * c) ** 2
    x = 2 * np.pi * f * L / c
    return 16 * np.sin(x) ** 2 * (soms + (3 + np.cos(2 * x)) * sacc)


def inner_weights(grid, n_data):
    """(NF,) weights of ``<a|b> = sum Re(a conj b) W`` over rows, channels, segments and bins:
    ``4 df / S(f)``, divided by the mean over the data of ``sum_k window_k(t)^2`` so that
    overlapping segments are not counted twice (the prototype's ``inner_weights``)."""
    cover = np.zeros(max(n_data, int(grid.start[-1]) + grid.nperseg))
    for start in grid.start:  # set-up, once per grid
        cover[start : start + grid.nperseg] += grid.window**2
    freqs = (grid.bin_lo + np.arange(grid.num_freqs)) / grid.duration
    return 4.0 / grid.duration / lisa_psd_x(freqs) / cover[:n_data].mean()


def inner(a, b, W):
    return float(np.sum((a * np.conj(b)).real * W))


def power(a, xp=np):
    """(R, NT) ``sum |a|^2`` over channels and bins of a ``(R, nch, NT, NF)`` template."""
    return xp.sum(a.real**2 + a.imag**2, axis=(1, 3))


def errors(err2, norm2):
    """``(worst, overall, rel)`` from (R, NT) ``|direct - dense|^2`` and ``|dense|^2``.

    ``rel`` (R, NT): relative L2 of each (row, segment) against its own dense norm; NaN where
    both are zero, inf where only the dense one is. ``worst``: the largest over the pairs whose
    dense norm is at least ``FLOOR`` of their row's largest (and the inf ones); ``overall``: over
    everything.
    """
    norm = np.sqrt(norm2)
    rel = np.where(norm > 0, np.sqrt(err2) / np.where(norm > 0, norm, 1.0), np.nan)
    rel = np.where((norm == 0) & (err2 > 0), np.inf, rel)
    measured = ((norm >= FLOOR * norm.max(axis=1, keepdims=True)) & (norm > 0)) | np.isinf(rel)
    worst = float(rel[measured].max()) if measured.any() else 0.0
    overall = float(np.sqrt(err2.sum() / norm2.sum())) if norm2.sum() > 0 else 0.0
    return worst, overall, rel


def peak_memory_mb():
    """Peak resident memory of this process [MB] (``ru_maxrss``: bytes on macOS, KiB on Linux)."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 2**20 if sys.platform == "darwin" else peak / 2**10


# ------------------------------------------------------------------------------------------------
# the comparison
# ------------------------------------------------------------------------------------------------
@dataclass
class Dense:
    """``dense_stft`` summed over the chunks."""

    norm2: np.ndarray  # (R, NT) |dense|^2
    prod2: np.ndarray | None  # (R, NT) |dense - production|^2
    hh: float = 0.0
    seconds: float = 0.0
    evaluations: int = 0
    rfft_points: int = 0
    calls: int = 0


@dataclass
class Run:
    """``direct_stft`` at one ``(tol, max_depth)``, summed over the chunks."""

    err2: np.ndarray  # (R, NT) |direct - dense|^2
    prod2: np.ndarray | None  # (R, NT) |direct - production|^2
    dd: float = 0.0
    seconds: float = 0.0
    plan_seconds: float = 0.0
    evaluations: int = 0
    evaluations_full: int = 0
    complex_points: int = 0
    rfft_points: int = 0
    cells: int = 0
    redone: int = 0
    rounds: int = 0  # the largest over the chunks: that of one call
    pairs: int = 0
    dropped: int = 0
    missing: str | None = None  # why the core did not run it


def chunks(tracks, grid, max_pairs):
    """The segments that hold signal (overlap a family's active span), in chunks of at most
    ``max_pairs // (components x nperseg)`` segments; one chunk when ``max_pairs <= 0``."""
    _, segment = live_pairs(knot_summary(tracks), grid, tracks.xp)
    live = np.unique(asnumpy(segment))
    size = max_pairs // (tracks.num_components * grid.nperseg) if max_pairs > 0 else live.size
    size = max(size, 1)
    return [live[i : i + size] for i in range(0, live.size, size)]


def validate(case, tols, depths, max_pairs, core_max_pairs=DEFAULT_MAX_PAIRS):
    """Dense and direct templates chunk by chunk (memory of one chunk), summed into a
    :class:`Dense` and a :class:`Run` per ``(tol, max_depth)``."""
    tracks, grid = case.tracks, case.grid
    shape = (tracks.num_rows, grid.start.size)
    W = inner_weights(grid, case.n_data)
    has_production = case.production is not None
    # outside the chunks dense and direct are zero: there the difference is all of production
    outside = power(case.production) if has_production else None

    def against_production():
        return None if outside is None else outside.copy()

    dense = Dense(np.zeros(shape), against_production())
    runs = {
        (tol, depth): Run(np.zeros(shape), against_production()) for tol in tols for depth in depths
    }
    parts = chunks(tracks, grid, max_pairs)
    if parts:  # one untimed call of each first: the constants per tol, the FFT plans, the pools
        warm = sub_grid(grid, parts[0])
        dense_stft(tracks, warm, max_pairs=core_max_pairs)
        for (tol, depth), run in runs.items():
            try:
                direct_stft(tracks, warm, tol, max_depth=depth, max_pairs=core_max_pairs)
            except NotImplementedError as exc:  # a depth the core does not have yet
                run.missing = str(exc)
    for part in parts:  # script: a loop over chunks of segments
        sub = sub_grid(grid, part)
        stats = {}
        tic = time.perf_counter()
        ref = dense_stft(tracks, sub, stats=stats, max_pairs=core_max_pairs)
        dense.seconds += time.perf_counter() - tic
        dense.calls += 1
        dense.norm2[:, part] = power(ref)
        dense.hh += inner(ref, ref, W)
        dense.evaluations += stats["evaluations"]
        dense.rfft_points += stats["rfft_points"]
        production = case.production[:, :, part] if has_production else None
        if has_production:
            dense.prod2[:, part] = power(ref - production)
        for (tol, depth), run in runs.items():
            if run.missing:
                continue
            stats = {}
            tic = time.perf_counter()
            got = direct_stft(tracks, sub, tol, max_depth=depth, stats=stats, max_pairs=core_max_pairs)
            run.seconds += time.perf_counter() - tic
            run.plan_seconds += stats["seconds"]["plan"]
            d = got - ref
            run.err2[:, part] = power(d)
            run.dd += inner(d, d, W)
            if has_production:
                run.prod2[:, part] = power(got - production)
            run.evaluations += stats["evaluations"]
            run.evaluations_full += stats["evaluations_full"]
            run.complex_points += sum(stats["fft_points"].values())
            run.rfft_points += stats["rfft_points"]
            run.cells += stats["cells"]
            run.redone += stats["redone"]
            run.rounds = max(run.rounds, stats["check_rounds"])
            run.pairs += stats["full_buffers"]
            run.dropped += int(stats["dropped_pairs"][0].size)
            del got, d
        del ref
    return dense, runs


# ------------------------------------------------------------------------------------------------
# tables
# ------------------------------------------------------------------------------------------------
def describe(case, live):
    """Header lines (the grid; the tracks of row 0) and the kind of every segment of row 0:
    "merger" (holds the largest envelope), "tail" (after it), "onset" (the track starts inside
    it), "inspiral" (the other segments with signal), "-" (no signal)."""
    grid, tracks = case.grid, case.tracks
    s = knot_summary(tracks)
    mine = np.flatnonzero((asnumpy(s.row) == 0) & asnumpy(s.live))
    knots, amp = asnumpy(s.knots)[mine], asnumpy(s.amp)[mine]
    f, i = np.unravel_index(np.argmax(amp), amp.shape)
    t_peak = knots[f, i]
    t_on = knots[np.arange(mine.size), asnumpy(s.edge_lo)[mine]].min()
    t_off = knots[np.arange(mine.size), asnumpy(s.edge_hi)[mine]].max()
    first = grid.t0 + grid.start * grid.dt
    end = first + grid.duration
    kinds = np.select(
        [~live, (first <= t_peak) & (t_peak < end), first > t_peak, (first < t_on) & (t_on < end)],
        ["-", "merger", "tail", "onset"],
        "inspiral",
    )
    hop = int(np.median(np.diff(grid.start))) if grid.start.size > 1 else grid.nperseg
    on, off, peak = ((t - grid.t0) / DAY for t in (t_on, t_off, t_peak))
    counts = ", ".join(f"{k} {np.sum(kinds == k)}" for k in ("onset", "inspiral", "merger", "tail"))
    lines = [
        f"grid {case.grid_name}: {grid.start.size} segments of {grid.nperseg} samples "
        f"({grid.duration / DAY:g} d), hop {hop}, window {case.window}, bins [{grid.bin_lo}, "
        f"{grid.bin_lo + grid.num_freqs}) = {grid.num_freqs} bins; {int(live.sum())} with signal",
        f"system {case.system}: {case.source}; {tracks.num_components} components in "
        f"{mine.size} families x {tracks.num_channels} channels, {tracks.knots.shape[1]} knots; "
        f"row 0 from day {on:.3f} to {off:.3f}, largest envelope at day {peak:.4f}",
        f"segments by kind: {counts}",
    ]
    return lines, kinds


def grid_tables(case, dense, runs, max_pairs, host=HOST_LABEL):
    """The lines of ``package_<system>__<grid>.txt`` and the headline rows of the case."""
    label = timing_label(host)
    live = dense.norm2[0] > 0
    lines, kinds = describe(case, live)
    chunking = (
        "one call per grid"
        if max_pairs <= 0
        else f"the segments with signal in chunks of at most {max_pairs:g} member-sample pairs"
    )
    lines += [
        f"dense_stft (the reference): sqrt(<h|h>) = {np.sqrt(dense.hh):.4g}; "
        f"{dense.evaluations} evaluations (member-sample pairs); FFT {dense.rfft_points} real "
        f"points; {dense.seconds:.2f} s",
        f"times: {label}, after one untimed call of each; {chunking}: {dense.calls} calls (errors "
        "and counters are those of one call; the times add the set-up of a call once per chunk)",
        f"peak resident memory of this process so far: {peak_memory_mb():.0f} MB",
        "",
        "ACCURACY AND COST: direct_stft against dense_stft (same splines)",
        "  rel L2 = |direct - dense| / |dense| over channels and kept bins: all segments | the"
        " worst (row, segment) | worst / tol; the worst is taken over the (row, segment) pairs"
        f" whose dense norm is at least FLOOR = {FLOOR:g} of their row's largest",
        "  sqrt<d|d>, sqrt<h|h>: noise-weighted norms of direct - dense and of dense (lisa_psd_x"
        " on every channel, overlap-aware; the synthetic tracks are O(1), not strains: only"
        " their ratio means something)",
        "  evals = member-sample pairs evaluated / dense; full = those at full cadence / dense"
        " (dense_stft evaluates every sample of a segment that overlaps a family's span; the"
        " prototype counted the samples inside the span only)",
        "  FFT = (2 x complex + real points) / dense real points (the prototype's measure)",
        "  cells planned; redone over all rounds; rounds = check rounds; pairs = (row, segment)"
        " pairs with a full-cadence buffer; dropped = pairs with a cell dropped by the band rule",
        f"  t = wall time [s] ({label}); t plan = the direct's knot summary + plan, once per call",
        "",
        f"    tol depth | {'rel all':>8s} {'worst seg':>9s} {'w / tol':>7s} | {'sqrt<d|d>':>9s}"
        f" {'sqrt<h|h>':>9s} | {'evals':>7s} {'full':>7s} {'FFT':>6s} | {'cells':>5s}"
        f" {'redone':>6s} {'rounds':>6s} {'pairs':>5s} {'dropped':>7s} | {'t dense':>7s}"
        f" {'t direct':>8s} {'t plan':>6s} {'calls':>5s}",
    ]
    headline, measured = [], {}
    for (tol, depth), run in runs.items():
        if run.missing:
            lines.append(f"  {tol:5.0e} {depth_label(depth):>5s} | not run: {run.missing}")
            continue
        worst, overall, rel = errors(run.err2, dense.norm2)
        measured[(tol, depth)] = rel
        fft = (2 * run.complex_points + run.rfft_points) / max(dense.rfft_points, 1)
        evals = run.evaluations / max(dense.evaluations, 1)
        flag = " !" if worst > tol else ""
        row = (
            f"{tol:5.0e} {depth_label(depth):>5s} | {overall:8.1e} {worst:9.1e} "
            f"{worst / tol:7.2f} | "
            f"{np.sqrt(max(run.dd, 0.0)):9.1e} {np.sqrt(dense.hh):9.4g} | {evals:7.4f} "
            f"{run.evaluations_full / max(dense.evaluations, 1):7.4f} {fft:6.3f} | "
            f"{run.cells:5d} {run.redone:6d} {run.rounds:6d} {run.pairs:5d} {run.dropped:7d} | "
            f"{dense.seconds:7.2f} {run.seconds:8.2f} {run.plan_seconds:6.2f} {dense.calls:5d}"
        )
        lines.append("  " + row + flag)
        headline.append(
            f"  {case.system:20s} {case.grid_name:20s} {np.sqrt(dense.hh):9.4g} | {tol:5.0e} "
            f"{depth_label(depth):>5s} | {overall:8.1e} {worst:9.1e} {worst / tol:7.2f} "
            f"{np.sqrt(max(run.dd, 0.0)):9.1e} | {evals:7.4f} {fft:6.3f} {run.rounds:6d} | "
            f"{dense.seconds:7.2f} {run.seconds:8.2f} {dense.calls:5d}{flag}"
        )
    if case.production is not None:
        lines += _production_table(case, dense, runs, label)
    lines += _per_segment(case.grid, kinds, dense, measured)
    return lines, headline


def _production_table(case, dense, runs, label):
    """Direct and ``dense_stft`` against the production dense template (``--from-waveform``)."""
    norm2 = power(case.production)
    worst, overall, _ = errors(dense.prod2, norm2)
    lines = [
        "",
        "AGAINST THE PRODUCTION DENSE PATH: waveform(*params) placed on the data grid "
        f"({case.production_seconds:.2f} s, response included; {label})",
        f"  dense_stft (same splines) vs production: all {overall:.1e}, worst seg {worst:.1e} "
        "(its sample times t0 + (start + n) dt against the production's: rounding, a few 1e-13)",
        f"    tol depth | {'rel all':>8s} {'worst seg':>9s} {'w / tol':>7s}   direct vs production",
    ]
    for (tol, depth), run in runs.items():
        if run.missing is None:
            worst, overall, _ = errors(run.prod2, norm2)
            lines.append(
                f"  {tol:5.0e} {depth_label(depth):>5s} | {overall:8.1e} {worst:9.1e} "
                f"{worst / tol:7.2f}"
            )
    return lines


def _per_segment(grid, kinds, dense, measured):
    """Relative L2 of every segment with signal (row 0), per (tol, max_depth)."""
    if not measured:
        return []
    norm2 = dense.norm2[0]
    share = norm2 / max(norm2.sum(), 1e-300)
    keys = list(measured)
    lines = [
        "",
        "PER SEGMENT (row 0): relative L2 of each segment with signal against its own dense norm",
        f"  {'seg':>4s} {'days':>13s} {'kind':9s} {'share|h|^2':>10s} | "
        + " ".join(f"{f'{tol:.0e}/{depth_label(depth)}':>10s}" for tol, depth in keys),
    ]
    for k in np.flatnonzero(norm2 > 0):
        first = grid.start[k] * grid.dt / DAY
        lines.append(
            f"  {k:4d} {first:6.2f}-{first + grid.duration / DAY:6.2f} {kinds[k]:9s} "
            f"{share[k]:10.2e} | " + " ".join(f"{measured[key][0, k]:10.1e}" for key in keys)
        )
    return lines


def headline_lines(rows, alpha, source, label):
    return [
        f"HEADLINE: lisatools.direct_stft against dense_stft, {source} (Tukey alpha {alpha:g}); "
        f"{label}; the per-grid files package_<system>__<grid>.txt hold the full tables",
        "  worst seg = the worst (row, segment), its relative L2 next to tol (w / tol), over the"
        f" pairs whose dense norm is at least FLOOR = {FLOOR:g} of their row's largest; evals,"
        " FFT: fractions of dense; ' !' = above tol; t [s] after one untimed call, summed over"
        " the calls of chunks of segments (each adds a call's set-up)",
        f"  {'system':20s} {'grid':20s} {'sqrt<h|h>':>9s} | {'tol':>5s} {'depth':>5s} | "
        f"{'rel all':>8s} {'worst seg':>9s} {'w / tol':>7s} {'sqrt<d|d>':>9s} | {'evals':>7s} "
        f"{'FFT':>6s} {'rounds':>6s} | {'t dense':>7s} {'t direct':>8s} {'calls':>5s}",
        *rows,
    ]


def write(path, lines):
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines) + f"\n-> {path}\n")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument(
        "--systems",
        nargs="+",
        default=list(SYSTEMS),
        choices=list(SYSTEMS),
        help="the prototype's systems (default: all three)",
    )
    p.add_argument("--grids", nargs="+", default=None, help="grid names (default: all)")
    p.add_argument("--tols", type=float, nargs="+", default=[1e-4, 1e-5], help="tolerances")
    p.add_argument(
        "--max-depth",
        type=depth_value,
        nargs="+",
        default=[0, 1, FULL],
        help="partition depths: integers, or full for the full depth (default: 0 1 full)",
    )
    p.add_argument("--tukey-alpha", type=float, default=0.1, help="taper of the Tukey windows")
    p.add_argument("--max-pairs", type=float, default=1e6, help="member-sample pairs per call")
    p.add_argument("--synthetic", action="store_true", help="also the synthetic fixtures")
    p.add_argument("--from-waveform", action="store_true", help="HEAVY: tracks from phentax")
    p.add_argument("--out", default=OUT, help=f"directory of the tables (default {OUT})")
    p.add_argument(
        "--host-label",
        default=HOST_LABEL,
        help="label of the machine printed in headers and tables; the host name is never read",
    )
    p.add_argument("--core-max-pairs", type=int, default=DEFAULT_MAX_PAIRS,
                   help="member-sample workspace cap inside the executor, 0 for unbounded")
    args = p.parse_args()
    if args.core_max_pairs < 0:
        p.error("--core-max-pairs must be nonnegative")
    core_max_pairs = args.core_max_pairs or None
    print(f"executor max_pairs: {core_max_pairs}")
    alpha, max_pairs = args.tukey_alpha, int(args.max_pairs)
    known = set(waveform_grid_specs(alpha)) | (
        set(synthetic_grids(alpha)) if args.synthetic else set()
    )
    unknown = set(args.grids or ()) - known
    if unknown:
        p.error(f"unknown grid(s) {sorted(unknown)}; known: {sorted(known)}")
    os.makedirs(args.out, exist_ok=True)

    groups = []
    if args.from_waveform:
        groups.append(("waveform", waveform_cases(alpha, args.systems, args.grids)))
    else:
        groups.append(("cache", cached_cases(alpha, args.systems, args.grids)))
    if args.synthetic:
        groups.append(("synthetic", synthetic_cases(alpha, args.grids)))
    headline = []
    for source, cases in groups:
        for case in cases:  # one system on one grid at a time: memory of one case
            dense, runs = validate(case, args.tols, args.max_depth, max_pairs, core_max_pairs)
            lines, rows = grid_tables(case, dense, runs, max_pairs, args.host_label)
            write(os.path.join(args.out, f"package_{case.system}__{case.grid_name}.txt"), lines)
            headline += rows
            del case, dense, runs
    tag = "waveform_" if args.from_waveform else ""
    sources = " + ".join(source for source, _ in groups)
    path = os.path.join(args.out, f"package_headline_{tag}tukey{alpha:g}.txt")
    write(path, headline_lines(headline, alpha, sources, timing_label(args.host_label)))


if __name__ == "__main__":
    main()

"""Timing of ``lisatools.direct_stft`` against the dense construction, on the CPU or a GPU: the
script to run on the GPU box.

Per configuration (a batch, a grid, ``tol``, ``max_depth``):

* DIRECT: ``direct_stft`` timed as it runs in production (no ``stats``), then again with
  ``stats`` for the stages of ``stats["seconds"]`` (the core synchronises the current CUDA stream
  before and after each stage, which may itself cost a little on a GPU): plan; decimated cells
  split into evaluation and FFT; check; accumulation; full cadence split into evaluation and
  rfft; what no stage covers (allocation, bookkeeping) is printed as the remainder. With
  ``--source waveform`` also the tracks hand-over (``MBHDirectSTFT.tracks``: the response on the
  sparse nodes, then the spline coefficients) and the whole adapter call (hand-over and
  ``direct_stft``, without ``stats``, as in production);
* DENSE: the core's ``dense_stft`` on the same splines ("core dense"), and with ``--source
  waveform`` the production dense path (``waveform(*params)`` placed on the data grid) as shipped
  (its FFT loops over rows, ``fft_batch_size=1``) and with one batched FFT (``fft_batch_size`` =
  the batch), and by stage: ``build_tdi_tracks``, ``evaluate_tdi_tracks``, ``build_common_grid``,
  ``transform_to_domain`` at ``fft_batch_size`` 1 and B, the placement on the data grid;
* the measured error of the direct template next to ``tol``; one line with the host steps the
  direct call took; one with its cost against dense; the device memory the configuration took.

Every time is the best and the median of ``--repeat`` calls after one warm-up call, the whole
device synchronised before every timestamp.

Sources:

* ``cache`` (light): the prototype's cached knots, fitted on the host once and moved to the
  device before any timing. ``--batch R`` repeats each system R times, row ``r`` with its knots
  ``r * SHIFT`` later (no waveform parameter involved); ``--batch NAME ...`` puts the named
  systems in one batch (distinct systems; shorter rows left-padded with zero-envelope knots, as
  the on-the-fly response pads them). ``--segments a:b`` keeps those segments of every grid. Needs
  CuPy only: without a lisatools CUDA backend, ``--backend cuda`` runs on plain CuPy.
* ``waveform`` (HEAVY: phentax and JAX; on a GPU it needs a lisatools CUDA backend): the
  prototype's parameter sets through ``MBHDirectSTFT`` with the waveform in the STFT domain;
  ``--batch R`` shifts ``t_merge`` by ``r * SHIFT``, ``--batch NAME ...`` stacks the named
  systems. The Hann grid has no production path (the waveform's own STFT is the contiguous Tukey
  grid).

Examples::

    .claude/pyoverlay/py scripts/mbh/direct_stft_benchmark.py --systems mbh_1e6_5e5_tm20 \\
        --grids tukey0.1_1d_contig --segments 15:21 --repeat 3       # CPU, light (0.8 GB)
    python scripts/mbh/direct_stft_benchmark.py --backend cuda --batch 8 --repeat 5
    python scripts/mbh/direct_stft_benchmark.py --backend cuda --source waveform --batch 4
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import scipy
from scipy.signal.windows import hann

import lisatools
from lisatools.direct_stft import CubicTracks, dense_stft, direct_stft
from lisatools.direct_stft.stft import DEFAULT_MAX_PAIRS
from lisatools.utils.utility import asnumpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from direct_stft_validation import (  # noqa: E402  (the validation script's helpers)
    DT,
    HOST_LABEL,
    SYSTEMS,
    depth_label,
    depth_value,
    errors,
    load_cached,
    peak_memory_mb,
    pick_grids,
    power,
    prototype_grids,
    stft_waveform,
    sub_grid,
    waveform_grid_specs,
)

#: Rows of a batch of one system: row ``r`` is ``r * SHIFT`` [s] later (its knots, or its
#: ``t_merge``). Not a multiple of dt: every row samples its track at other points.
SHIFT = 37.3
#: The core's stages (keys of ``stats["seconds"]``) and what they hold; the indented ones are the
#: two parts of the stage above them, whose time is their sum.
STAGES = (
    ("plan", "plan: knot summary + cells"),
    ("decimated", "decimated cells (all rounds)"),
    ("decimated_evaluate", "  evaluation: samples, weights, tracks, FFT input"),
    ("decimated_fft", "  FFT, energies, fold"),
    ("check", "check + redo planning (escalate)"),
    ("accumulate", "accumulation of the decimated spectra"),
    ("full_cadence", "full cadence"),
    ("full_cadence_evaluate", "  evaluation: samples, tracks, buffers"),
    ("full_cadence_rfft", "  rfft, added to the template"),
)
#: The stages that partition a call (the others are parts of these).
TOP_STAGES = ("plan", "decimated", "check", "accumulate", "full_cadence")
CUDA_NAMES = ("cuda13x", "cuda12x", "cuda11x")


class Backend(NamedTuple):
    """The array module of the run and how it was found."""

    name: str  # printed in the header
    xp: Any  # NumPy or CuPy
    force: str | None  # force_backend of a lisatools waveform; None: no lisatools backend


class Waveform(NamedTuple):
    """What ``--source waveform`` adds to a configuration."""

    wf: Any  # the STFT waveform (production dense path)
    adapter: Any  # adapter(tol, max_depth) -> MBHDirectSTFT on the grid
    params: list  # host parameter arrays of the batch
    own_grid: bool  # the grid is the waveform's own STFT grid (else no production path)


# ------------------------------------------------------------------------------------------------
# backend, timing
# ------------------------------------------------------------------------------------------------
def resolve_backend(name, source):
    """``cpu``, a named lisatools CUDA backend, or ``cuda`` = the first of ``CUDA_NAMES`` that
    loads. Without a lisatools CUDA backend, ``--source cache`` runs on plain CuPy (the core needs
    nothing else); ``--source waveform`` needs one."""
    reason = None
    for candidate in CUDA_NAMES if name == "cuda" else (name,):
        try:
            backend = lisatools.get_backend(candidate)
            backend.xp.zeros(1)
            return Backend(backend.name, backend.xp, backend.name.split("_")[-1])
        except Exception as exc:  # noqa: BLE001  (unavailable: try the next one)
            reason = exc
    if name != "cpu" and source == "cache":
        try:
            import cupy

            cupy.zeros(1).sum().item()
            return Backend(f"plain CuPy (no lisatools CUDA backend: {reason})", cupy, None)
        except Exception as exc:  # noqa: BLE001
            reason = exc
    raise SystemExit(f"backend {name!r} is not available for --source {source}: {reason}")


def synchronize(xp):
    """Wait for the whole device (CuPy); nothing on NumPy."""
    if xp is not np:
        xp.cuda.Device().synchronize()


def release(xp):
    """What the CuPy memory pool holds [GB], then give it back to the device; None on NumPy.
    The pool keeps every block it allocated, so before the release this is about the peak of
    the configuration (plus the batch's tracks, allocated before it)."""
    if xp is np:
        return None
    pool = xp.get_default_memory_pool()
    held = pool.total_bytes() / 1e9
    pool.free_all_blocks()
    return held


def time_calls(call, xp, repeat, setup=None):
    """``call(*setup())`` once to warm up, then ``repeat`` times, the device synchronised before
    every timestamp; ``setup`` (untimed) makes fresh arguments for every call. Returns the wall
    times [s] of the repeats and the last result."""

    def once():
        args = () if setup is None else setup()
        synchronize(xp)
        tic = time.perf_counter()
        result = call(*args)
        synchronize(xp)
        return time.perf_counter() - tic, result

    _, result = once()
    seconds = []
    for _ in range(repeat):
        elapsed, result = once()
        seconds.append(elapsed)
    return seconds, result


def row(label, seconds):
    """One timing row [ms]: best and median."""
    best, median = 1e3 * min(seconds), 1e3 * statistics.median(seconds)
    return f"  {label:60s} {best:10.2f} {median:10.2f}"


def speedup(slow, fast):
    """Median of ``slow`` over median of ``fast``."""
    return statistics.median(slow) / statistics.median(fast)


# ------------------------------------------------------------------------------------------------
# batches
# ------------------------------------------------------------------------------------------------
def batches(spec, systems):
    """The batches to time, each a list of ``(system, shift index)`` rows: one batch of ``R``
    shifted copies per system when ``spec`` is ``[R]``, else one batch of the named systems."""
    if len(spec) == 1 and spec[0].isdigit():
        return [[(system, r) for r in range(int(spec[0]))] for system in systems]
    unknown = set(spec) - set(SYSTEMS)
    if unknown:
        raise SystemExit(f"--batch: unknown system(s) {sorted(unknown)}; known: {list(SYSTEMS)}")
    return [[(system, 0) for system in spec]]


def batch_label(rows):
    names = [name for name, _ in rows]
    if len(set(names)) == 1:
        return f"{names[0]} x {len(rows)} (row r shifted by r * {SHIFT:g} s)"
    return f"{len(rows)} systems: " + ", ".join(names)


def left_pad(tracks, n):
    """Single-row host tracks left-padded to ``n`` knots, ``DT`` apart: zero envelope, carrier
    continued with its first slope. Coefficients, not node values, so the row's interpolant is
    unchanged (outside its knots a component is zero anyway)."""
    extra = n - tracks.knots.shape[1]
    if extra <= 0:
        return tracks
    x0 = tracks.knots[:, :1]
    pad = x0 - DT * np.arange(extra, 0, -1)  # (K, extra)
    y, c1, c2, c3 = tracks.phase
    zeros = np.zeros_like(pad)
    phase = (
        np.concatenate([y[:, :1] + c1[:, :1] * (pad - x0), y], axis=-1),
        np.concatenate([zeros + c1[:, :1], c1], axis=-1),
        np.concatenate([zeros, c2], axis=-1),
        np.concatenate([zeros, c3], axis=-1),
    )
    blank = np.zeros(tracks.envelope[0].shape[:2] + (extra,), dtype=complex)
    envelope = tuple(np.concatenate([blank, a], axis=-1) for a in tracks.envelope)
    knots = np.concatenate([pad, tracks.knots], axis=-1)
    return replace(tracks, knots=knots, envelope=envelope, phase=phase)


def cached_batch(rows, xp) -> CubicTracks:
    """The batch of cached systems on ``xp``: row ``r`` is ``rows[r] = (system, k)`` with its
    knots ``k * SHIFT`` later. Fitted on the host (once per system), then moved to the device."""
    singles = {name: load_cached(name) for name in dict(rows)}
    n = max(t.knots.shape[1] for t in singles.values())
    parts = [left_pad(singles[name], n) for name, _ in rows]

    def stack(arrays):
        return xp.asarray(np.concatenate(arrays))

    return CubicTracks(
        knots=stack([t.knots + k * SHIFT for t, (_, k) in zip(parts, rows)]),
        envelope=tuple(stack([t.envelope[i] for t in parts]) for i in range(4)),
        phase=tuple(stack([t.phase[i] for t in parts]) for i in range(4)),
        row=stack([np.full(t.num_components, r) for r, t in enumerate(parts)]),
        family=stack([t.family for t in parts]),
        num_rows=len(parts),
    )


def waveform_params(rows):
    """Host parameter arrays of a batch: the systems' parameters, ``t_merge`` + ``k * SHIFT``."""
    table = np.array([SYSTEMS[name] for name, _ in rows], dtype=float)
    table[:, -1] += SHIFT * np.array([k for _, k in rows])
    return [np.ascontiguousarray(column) for column in table.T]


def waveform_configurations(rows, names, alpha, backend, max_pairs=DEFAULT_MAX_PAIRS):
    """HEAVY. ``(grid name, grid, Waveform)`` per grid; one waveform per segment length."""
    from lisatools.sources.bbh.direct_stft import MBHDirectSTFT

    params = waveform_params(rows)
    specs = pick_grids(waveform_grid_specs(alpha), names)
    waves = {}
    for name, (days, overlap, window) in specs.items():
        if days not in waves:
            waves[days] = stft_waveform(days, alpha, backend=backend.force)
        wf = waves[days]
        hann_window = None if window is None else hann(wf.nperseg, sym=False)

        def adapter(
            tol=1e-4,
            depth=None,
            *,
            family_backend="array",
            wf=wf,
            overlap=overlap,
            window=hann_window,
        ):
            return MBHDirectSTFT(
                wf,
                tol,
                overlap=overlap,
                window=window,
                max_depth=depth,
                max_pairs=max_pairs,
                family_backend=family_backend,
            )

        own = overlap == 1 and window is None
        yield name, adapter().grid, Waveform(wf, adapter, params, own)


# ------------------------------------------------------------------------------------------------
# one configuration
# ------------------------------------------------------------------------------------------------
def bench(
    tracks,
    grid,
    tol,
    depth,
    xp,
    repeat,
    waveform=None,
    max_pairs=DEFAULT_MAX_PAIRS,
    *,
    family_backend="array",
):
    """Time one configuration and print its block."""

    def direct(stats=None):
        return direct_stft(
            tracks,
            grid,
            tol,
            max_depth=depth,
            stats=stats,
            max_pairs=max_pairs,
            family_backend=family_backend,
        )

    total, out = time_calls(direct, xp, repeat)
    runs = []

    def direct_with_stats():
        runs.append({})
        return direct(runs[-1])

    staged, _ = time_calls(direct_with_stats, xp, repeat)
    stats, runs = runs[-1], runs[1:]  # the last call; the repeats without the warm-up
    counters = {}

    def dense():  # the warm-up call fills the counters, the timed ones run without stats
        return dense_stft(
            tracks,
            grid,
            stats=None if counters else counters,
            max_pairs=max_pairs,
            family_backend="array",
        )

    dense_seconds, reference = time_calls(dense, xp, repeat)

    worst, overall, _ = errors(asnumpy(power(out - reference, xp)), asnumpy(power(reference, xp)))
    print(
        f"  measured error, direct vs core dense: worst (row, segment) {worst:.1e} = "
        f"{worst / tol:.2f} tol, all segments {overall:.1e}; tol {tol:.0e}"
    )
    print(f"  {'[ms]':60s} {'best':>10s} {'median':>10s}")
    print(row("DIRECT direct_stft (no stats)", total))
    print(row("DIRECT direct_stft with stats (stages synchronised)", staged))
    covered = np.zeros(len(runs))
    for key, label in STAGES:
        seconds = np.array([s["seconds"][key] for s in runs])
        covered += seconds if key in TOP_STAGES else 0.0
        print(row("  " + label, seconds))
    print(row("  not in a stage (allocation, bookkeeping)", np.array(staged) - covered))
    if waveform is None:
        print(f"  {'  tracks hand-over':60s} {'n/a':>10s}  (cache: fitted and moved before timing)")
    else:
        adapter = waveform.adapter(tol, depth, family_backend=family_backend)
        hand_over, _ = time_calls(lambda: adapter.tracks(*waveform.params), xp, repeat)
        print(row("  tracks hand-over (sparse response + coefficients)", hand_over))
        whole, placed = time_calls(lambda: adapter(*waveform.params), xp, repeat)
        adapter_worst, _, _ = errors(
            asnumpy(power(placed[0] - reference, xp)), asnumpy(power(reference, xp))
        )
        print(f"  measured error, placed adapter vs array core dense: worst {adapter_worst:.3g}")
        print(row("DIRECT whole adapter call (hand-over + direct_stft, no stats)", whole))
    print(row("DENSE core dense_stft (same splines)", dense_seconds))
    print(f"  direct (no stats) is {speedup(dense_seconds, total):.2f} x faster than core dense")
    if waveform is not None:
        _production(waveform, grid, xp, repeat, out, whole)
    steps = stats["host_steps"]
    print(
        f"  host steps of one direct call: FFT lengths {sorted(stats['fft_points'])} "
        f"({steps['fft_lengths']} distinct-length groups summed over rounds), "
        f"{steps['chunks']} spline evaluation tiles, "
        f"{steps['check_rounds']} check rounds, {steps['tree_levels']} iterations over tree "
        "levels (the planner's); "
        "read-backs: not counted (listed in docs/direct_stft/porting.md)"
    )
    complex_points = sum(stats["fft_points"].values())
    print(
        f"  cost of one direct call: evaluations {stats['evaluations']} = "
        f"{stats['evaluations'] / max(counters['evaluations'], 1):.4f} of dense; FFT "
        f"{(2 * complex_points + stats['rfft_points']) / max(counters['rfft_points'], 1):.3f} of "
        f"dense (2 x complex + real points); cells {stats['cells']}, redone {stats['redone']}, "
        f"full-cadence (row, segment) pairs {stats['full_buffers']}"
    )

    elapsed = dict(direct=total, instrumented=staged, same_tracks_dense=dense_seconds)
    if waveform is not None:
        elapsed.update(tracks=hand_over, adapter=whole)
    return dict(
        status="measured",
        seconds=elapsed,
        within_tol=bool(worst <= tol and (waveform is None or adapter_worst <= tol)),
        adapter_worst_segment_l2=(
            adapter_worst if waveform is not None and np.isfinite(adapter_worst) else None
        ),
        worst_segment_l2=worst if np.isfinite(worst) else None,
        overall_l2=overall if np.isfinite(overall) else None,
        evaluations=stats["evaluations"],
        dense_evaluations=counters["evaluations"],
        host_steps=steps,
    )


def _production(waveform, grid, xp, repeat, direct, whole):
    """The production dense path (``--source waveform``): the whole call as shipped and with one
    batched FFT, and its stages, each timed on the output of the one before (made untimed)."""
    if not waveform.own_grid:
        print("  production dense path: n/a (the waveform's own STFT is its contiguous Tukey grid)")
        return
    wf, params, batch = waveform.wf, waveform.params, len(waveform.params[0])

    def production():
        template, _, start_times = wf(*params)
        return grid.place(template, start_times, xp=xp)

    def common_grid():
        wf._common_grid_hint = None  # as __call__ does: no hint left by an earlier call
        return wf.build_common_grid(times, channels)

    def transform(signal):
        return wf.transform_to_domain(left, signal)

    def fresh():
        return (padded.copy(),)  # transform_to_domain windows its input in place

    original = wf.fft_batch_size
    try:
        wf.fft_batch_size = 1
        shipped, reference = time_calls(production, xp, repeat)
        tracks_seconds, on_fly = time_calls(lambda: wf.build_tdi_tracks(*params), xp, repeat)
        evaluate_seconds, (times, channels) = time_calls(
            lambda: wf.evaluate_tdi_tracks(on_fly), xp, repeat
        )
        grid_seconds, (left, padded) = time_calls(common_grid, xp, repeat)
        one_fft, (template, _, start_times) = time_calls(transform, xp, repeat, fresh)
        place, _ = time_calls(lambda: grid.place(template, start_times, xp=xp), xp, repeat)
        wf.fft_batch_size = batch
        batched_fft, _ = time_calls(transform, xp, repeat, fresh)
        batched, _ = time_calls(production, xp, repeat)
    finally:
        wf.fft_batch_size = original
    print(row("DENSE production path as shipped (fft_batch_size=1)", shipped))
    print(row("  build_tdi_tracks: the response on the sparse nodes", tracks_seconds))
    print(row("  evaluate_tdi_tracks: the splines at every sample", evaluate_seconds))
    print(row("  build_common_grid: padding to the segments", grid_seconds))
    print(row("  transform_to_domain, fft_batch_size=1 (window, rfft)", one_fft))
    print(row(f"  transform_to_domain, fft_batch_size={batch} (one batched rfft)", batched_fft))
    print(row("  placement on the data grid (SegmentGrid.place)", place))
    print(row(f"DENSE production path, one batched FFT (fft_batch_size={batch})", batched))
    print(
        f"  the adapter call is {speedup(shipped, whole):.2f} x faster than the production path "
        f"as shipped, {speedup(batched, whole):.2f} x than with one batched FFT"
    )
    worst, overall, _ = errors(
        asnumpy(power(direct - reference, xp)), asnumpy(power(reference, xp))
    )
    print(f"  measured error, direct vs production: worst {worst:.1e}, all segments {overall:.1e}")


# ------------------------------------------------------------------------------------------------
# main
# ------------------------------------------------------------------------------------------------
def header(args, backend):
    xp = backend.xp
    if xp is np:
        device = (
            f"the host CPU ({platform.machine()}, {os.cpu_count()} cores): CPU, NOT a GPU result"
        )
        cupy = "-"
    else:
        props = xp.cuda.runtime.getDeviceProperties(xp.cuda.Device().id)
        name = props["name"].decode() if isinstance(props["name"], bytes) else props["name"]
        device = f"{name} (CUDA runtime {xp.cuda.runtime.runtimeGetVersion()})"
        cupy = xp.__version__
    try:
        commit = subprocess.run(
            ["git", "-C", os.path.dirname(os.path.abspath(__file__)), "describe", "--always",
             "--dirty"], capture_output=True, text=True, check=True,
        ).stdout.strip()  # fmt: skip
    except (OSError, subprocess.CalledProcessError):
        commit = "unknown"
    print(
        f"direct STFT benchmark | backend {backend.name} on {device} | host {args.host_label}\n"
        f"source {args.source} | batch {' '.join(args.batch)} | tol {args.tol} | max_depth "
        f"{' '.join(depth_label(d) for d in args.max_depth)} | repeat {args.repeat} after 1 "
        "warm-up\n"
        f"python {platform.python_version()}, numpy {np.__version__}, scipy {scipy.__version__}, "
        f"cupy {cupy}, lisatools {lisatools.__version__} (commit {commit})"
    )


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument(
        "--backend",
        default="cpu",
        choices=("cpu", "cuda") + CUDA_NAMES,
        help="cpu (NumPy), a lisatools CUDA backend, or cuda: the first that loads (default cpu)",
    )
    p.add_argument(
        "--source",
        default="cache",
        choices=("cache", "waveform"),
        help="cache: the cached knots (light); waveform: phentax through MBHDirectSTFT (heavy)",
    )
    p.add_argument(
        "--systems",
        nargs="+",
        default=list(SYSTEMS),
        choices=list(SYSTEMS),
        help="the prototype's systems to time (default: all three)",
    )
    p.add_argument("--grids", nargs="+", default=None, help="grid names (default: all three)")
    p.add_argument("--tol", type=float, nargs="+", default=[1e-4], help="tolerances")
    p.add_argument(
        "--max-depth",
        type=depth_value,
        nargs="+",
        default=[0, 1, "full"],
        help="partition depths: integers, or full for the full depth (default: 0 1 full)",
    )
    p.add_argument("--batch", nargs="+", default=["1"], help="R, or the systems of one batch")
    p.add_argument("--repeat", type=int, default=3, help="timed calls after one warm-up (>= 1)")
    p.add_argument("--segments", default=None, help="a:b, those segments of each grid (cache)")
    p.add_argument("--tukey-alpha", type=float, default=0.1, help="taper of the Tukey windows")
    p.add_argument(
        "--host-label",
        default=HOST_LABEL,
        help="label of the machine printed in headers and tables; the host name is never read",
    )
    p.add_argument("--core-max-pairs", type=int, default=DEFAULT_MAX_PAIRS,
                   help="member-sample workspace cap inside the executor, 0 for unbounded")
    p.add_argument(
        "--family-backend",
        choices=("array", "native", "jax"),
        default="array",
        help="Direct family sampler for both the frozen transform and waveform adapter",
    )
    p.add_argument("--require-measured", action="store_true",
                   help="exit nonzero after reporting if any case was skipped or none were measured")
    p.add_argument("--out", type=Path, help="optional fresh JSONL results file")
    args = p.parse_args()
    if args.core_max_pairs < 0:
        p.error("--core-max-pairs must be nonnegative")
    core_max_pairs = args.core_max_pairs or None
    print(f"executor max_pairs: {core_max_pairs}")
    if args.repeat < 1:
        p.error("--repeat must be at least 1")
    if args.segments and args.source == "waveform":
        p.error("--segments: the production path always builds the whole grid")
    backend = resolve_backend(args.backend, args.source)
    if args.family_backend == "native":
        from lisatools.direct_stft._family import native_kernel

        native_kernel(backend.xp)
    elif args.family_backend == "jax":
        import jax

        dev = jax.device_put(np.float64(0)).device
        if backend.xp is np and dev.platform != "cpu":
            p.error("Set JAX_PLATFORMS=cpu for the NumPy benchmark")
        if backend.xp is not np and (
            dev.platform != "gpu" or dev != jax.local_devices()[backend.xp.cuda.Device().id]
        ):
            p.error("JAX and CuPy must use the same GPU")
    header(args, backend)
    print(f"direct family sampler: {args.family_backend}; dense family sampler: array")
    with args.out.open("x") if args.out else nullcontext() as output:
        measured, total = run_cases(args, backend, core_max_pairs, output)
    if args.require_measured and (total == 0 or measured != total):
        raise SystemExit(f"--require-measured: measured {measured} of {total} benchmark cases")


def run_cases(args, backend, core_max_pairs, output):
    xp = backend.xp
    alpha = args.tukey_alpha
    measured = total = 0
    for rows in batches(args.batch, args.systems):
        if args.source == "cache":
            tracks = cached_batch(rows, xp)
            grids = pick_grids(prototype_grids(alpha), args.grids)
            configurations = ((name, grid, None) for name, grid in grids.items())
        else:
            configurations = waveform_configurations(rows, args.grids, alpha, backend, core_max_pairs)
        for name, grid, waveform in configurations:
            if args.segments:
                bounds = [int(v) if v else None for v in args.segments.split(":")]
                grid = sub_grid(grid, np.arange(grid.start.size)[slice(*bounds)])
            if waveform is not None:  # built before timing; the hand-over is timed apart
                tracks = waveform.adapter(family_backend=args.family_backend).tracks(
                    *waveform.params
                )
            for tol in args.tol:
                for depth in args.max_depth:
                    print(
                        f"\n== {batch_label(rows)} | grid {name}: {grid.start.size} segments of "
                        f"{grid.nperseg} samples, {grid.num_freqs} bins | tol {tol:.0e} | "
                        f"max_depth {depth_label(depth)}"
                    )
                    try:
                        record = bench(
                            tracks,
                            grid,
                            tol,
                            depth,
                            xp,
                            args.repeat,
                            waveform,
                            core_max_pairs,
                            family_backend=args.family_backend,
                        )
                    except MemoryError as exc:  # CuPy's OutOfMemoryError is one: go on
                        print(f"  out of memory, configuration skipped: {exc}")
                        record = dict(status="out_of_memory")
                    total += 1
                    measured += record["status"] == "measured"
                    if output is not None:
                        record.update(
                            family_backend=args.family_backend,
                            dense_family_backend="array",
                            backend=backend.name,
                            max_pairs=core_max_pairs,
                            source=args.source,
                            batch=rows,
                            grid=name,
                            segments=args.segments,
                            tol=tol,
                            depth=depth,
                        )
                        print(json.dumps(record, allow_nan=False), file=output, flush=True)
                    held = release(xp)
                    memory = f"  peak resident memory of this process: {peak_memory_mb():.0f} MB"
                    if held is not None:
                        memory += f"; the device memory pool held {held:.2f} GB (about its peak)"
                    print(memory)
    return measured, total


if __name__ == "__main__":
    main()

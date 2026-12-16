"""Compare three MBHB templates on the same Mojito source and contiguous XYZ STFT grid.

    full    PhenomTHMTDIWaveform: dense h+/hx, pyResponseTDI, standard STFT (Run 2).
    onfly   PhenomTHMTDIOnFlyWaveform: on-the-fly TDI tracks, dense sum, standard STFT.
    direct  MBHDirectSTFT: the same on-the-fly generator, direct STFT of the tracks.

direct/full is the end-to-end comparison. direct/onfly isolates the transform
approximation. onfly/full includes mode sampling, interpolation and response differences.
The three residual norms do not add linearly. No time, phase or amplitude is fitted.

From this worktree with its Python environment and MOJITO_DATA_PATH set:

    python scripts/mbh/compare_direct_stft_pyresponse.py --rows 15 --out row15.json
    python scripts/mbh/compare_direct_stft_pyresponse.py --all --backend cuda12x --out all.json

Use .claude/pyoverlay/py in place of python with this laptop's worktree overlay.
--onfly-buffer selects the on-the-fly configuration (as scripts/mbh/direct_stft_run2.py):
"defaults" (default) keeps the configured buffer_time and uses the waveform defaults,
the bounded merger on each source's merger-day clock; "production" keeps the buffer and
"historical" drops it, both with the on-the-fly merger on the absolute response clock.
Run one source at a time. JSON contains settings, synchronized waveform-call timings,
fixed-parameter mismatch, noise-weighted residual norm, relative L2 and a breakdown
for every complete segment. The full model's time includes polarizations, response
and STFT. Direct time includes building the sparse response. Setup, compilation
warm-up, host copies and diagnostics are outside timings. Timings cover each public
waveform call as shipped. The two standard STFT calls return local segments; their
subsequent zero-padding to the direct template's full data grid is excluded.

The comparison uses the validation loader's per-source observation window. Grid,
band, Tukey taper, waveform settings and instrument noise come from mojito_run_2.
Weights use the full XYZ covariance convolved with that same Tukey window. This
compares generated templates at analysis cadence. No raw-data preprocessing,
injected-data mismatch, alias model or preprocessing filter response is included.
"""

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS / "validation"))
import mojito_sources as ms

from lisatools.direct_stft.plan import DEFAULT_DEPTH
from lisatools.domains import STFTSettings, TDSettings
from lisatools.globalfit.stock.l2d.io import read_yaml
from lisatools.globalfit.stock.l2d.typing import _to_seconds
from lisatools.reftemplate import segment_grid
from lisatools.sensitivity import XYZSensitivityBackend
from lisatools.sources.bbh.direct_stft import MBHDirectSTFT
from lisatools.sources.bbh.waveform import PhenomTHMTDIOnFlyWaveform, PhenomTHMTDIWaveform
from lisatools.utils.utility import asnumpy

ONFLY_BUFFERS = ("defaults", "production", "historical")


def read_config(folder):
    def read(name):
        return read_yaml(folder / name)

    cfg = read("global.yaml")
    mbh = read("blocks/mbh.yaml")
    psd = read("blocks/psd.yaml")["injection"]
    if (cfg["domain"]["type"], cfg["window"]["type"], mbh["waveform"]["class"]) != (
        "stft",
        "tukey",
        "PhenomTHMTDIWaveform",
    ):
        raise ValueError("Expected the Run 2 Tukey STFT and PhenomTHMTDIWaveform.")
    if mbh["time_reference"] != "mojito" or cfg["data"]["orbits"]["frame"] != "icrs":
        raise ValueError("The catalogue loader uses the Mojito reference epoch and ICRS sky.")
    sens = cfg["sensitivity"]
    if sens["class"] != "XYZSensitivityBackend" or not sens["kwargs"]["convolve_window"]:
        raise ValueError("Expected the window-convolved XYZ covariance.")
    if read("blocks/galfor.yaml")["injection"] is not None:
        raise ValueError("This comparison supports Run 2's instrument-only injection.")
    noise = [10.0 ** psd["logS_oms"], 10.0 ** psd["logS_tm"]]
    return cfg, mbh["waveform"], noise


def build(src, orbit, cfg, model, args):
    domain = cfg["domain"]
    dt = float(_to_seconds(cfg["data"]["dt"]))
    seg = float(_to_seconds(domain["segment_duration"]))
    taper = cfg["window"]["taper_duration"]
    taper = 1.0 / domain["min_freq"] if taper == "auto" else _to_seconds(taper)
    duration = src.num * src.dt
    n = round(duration / dt)
    if abs(n * dt - duration) > 1e-6 * dt or n * dt < seg:
        raise ValueError(
            "Source window must span a complete segment and a whole number of samples."
        )
    if abs(cfg["data"]["reference_time"] - src.ref_epoch) > 1e-6:
        raise ValueError("Configured epoch differs from the catalogue epoch.")
    common = dict(
        waveform_t0=src.ref_epoch,
        data_td_settings=TDSettings(n, dt, t0=src.t0, force_backend=args.backend),
        sampling_frequency=1 / dt,
        orbits=orbit,
        force_backend=args.backend,
        tukey_alpha=taper / seg,
        stft_dt=seg,
        freq_min=domain["min_freq"],
        freq_max=domain["max_freq"],
    )
    kw = dict(model["kwargs"])
    modes = kw.pop("waveform_kwargs")
    full = PhenomTHMTDIWaveform(waveform_kwargs=dict(modes), **kw, **common)
    # order and run_async configure the Lagrange response only. Copy all common
    # physical settings, including start_freq, reference convention and phentax Tobs.
    for name in ("order", "run_async"):
        kw.pop(name, None)
    # On-the-fly configuration, as direct_stft_run2.generators: "defaults" keeps the
    # configured buffer and leaves the merger and response clock to the waveform
    # (bounded merger, merger-day clock); "production" keeps the buffer and
    # "historical" drops it, both on the on-the-fly merger and the absolute clock.
    if args.onfly_buffer == "historical":
        kw.pop("buffer_time", None)
    if args.onfly_buffer != "defaults":
        kw.update(merger_response="onfly", response_epoch=None)
    onfly = PhenomTHMTDIOnFlyWaveform(
        waveform_kwargs={**modes, "coarse_grain": True, "coarse_graining_scale_factor": args.scale},
        **kw,
        **common,
    )
    direct = MBHDirectSTFT(onfly, tol=args.tol, max_depth=args.depth)
    return full, onfly, direct


def weights(grid, orbit, cfg, amplitudes, backend):
    # Half-bin boundaries select exactly the FFT bins kept by the waveform.
    T = grid.duration
    settings = STFTSettings(
        t0=grid.t0,
        dt=T,
        df=1 / T,
        NT=len(grid.start),
        NF=grid.nperseg // 2 + 1,
        min_freq=(grid.bin_lo - 0.5) / T,
        max_freq=(grid.bin_lo + grid.num_freqs - 0.5) / T,
        sample_cadence=grid.dt,
        force_backend=backend,
    )
    if (settings.ind_min, settings.NF_active) != (grid.bin_lo, grid.num_freqs):
        raise ValueError("Noise and waveform frequency bins differ.")
    kw = dict(cfg["sensitivity"]["kwargs"])
    kw.pop("galactic_grid_kwargs", None)  # instrument-only noise
    noise = XYZSensitivityBackend(
        orbits=orbit,
        settings=settings,
        window_values=orbit.xp.asarray(grid.window),
        force_backend=backend,
        **kw,
    )
    inv = asnumpy(noise("comparison", orbit.xp.asarray(amplitudes), galfor_params=None).invC)
    return (4 / T) * inv  # one-sided 4 df, applied to all three complex XYZ channels jointly


def measured(call, theta, repeat, xp, runtime):
    result = call(*theta, **runtime)  # warm up shapes and any FFT plans
    if xp is not np:
        xp.cuda.Device().synchronize()
    seconds = []
    for _ in range(repeat):
        del result
        if xp is not np:
            xp.cuda.Device().synchronize()
        tic = time.perf_counter()
        result = call(*theta, **runtime)
        if xp is not np:
            xp.cuda.Device().synchronize()
        seconds.append(time.perf_counter() - tic)
    return result, seconds


def pixels(result, grid, xp):
    template, freqs, starts = result
    if template.shape[:2] != (1, 3) or template.shape[-1] != grid.num_freqs:
        raise ValueError(f"Unexpected XYZ template shape {template.shape}")
    np.testing.assert_allclose(asnumpy(freqs) * grid.duration, grid.bin_lo, rtol=0, atol=1e-8)
    offsets = (asnumpy(starts) - grid.t0) / grid.duration
    np.testing.assert_allclose(offsets, np.rint(offsets), rtol=0, atol=1e-8)
    return asnumpy(grid.place(template, starts, xp=xp)[0])


def compare(h, ref, w, grid):
    def inner(a, b):
        return np.einsum("itf,ijtf,jtf->t", a.conj(), w, b).real

    delta = h - ref
    rr, hh, dd = inner(ref, ref), inner(h, h), inner(delta, delta)
    if not np.isfinite([rr, hh, dd]).all() or min(rr.sum(), hh.sum()) <= 0 or np.any(dd < 0):
        raise ValueError(
            "Nonpositive template norm or negative residual power; check the covariance."
        )
    # For nearly identical waveforms this avoids subtracting two numbers close to one.
    normalized_delta = h / np.sqrt(hh.sum()) - ref / np.sqrt(rr.sum())
    mismatch = 0.5 * float(inner(normalized_delta, normalized_delta).sum())
    ref2 = np.sum(abs(ref) ** 2, axis=(0, 2))
    err2 = np.sum(abs(delta) ** 2, axis=(0, 2))
    rel = np.sqrt(np.divide(err2, ref2, out=np.zeros_like(err2), where=ref2 > 0))
    # A quiet segment has an ill-conditioned relative error. Report its absolute
    # weighted error anyway, and exclude it from the worst relative error statistic.
    active = ref2 > (1e-13**2) * ref2.max()
    return dict(
        mismatch=mismatch,
        residual_norm=float(np.sqrt(dd.sum())),
        reference_snr=float(np.sqrt(rr.sum())),
        relative_l2=float(np.sqrt(err2.sum() / ref2.sum())),
        worst_active_segment_l2=float(rel[active].max()),
        segments=[
            dict(
                index=i,
                start_s=float(grid.t0 + k * grid.dt),
                residual_norm=float(np.sqrt(dd[i])),
                relative_l2=float(rel[i]) if active[i] else None,
            )
            for i, k in enumerate(grid.start)
        ],
    )


def run_row(index, args, cfg, model, amplitudes):
    src = ms.load_source(args.mojito_root, "mbh", index)
    # Cover the full generated waveform as well as every analysis segment and response delay.
    pad = ms.DAY
    span = (
        min(src.t0, src.t_event - model["kwargs"]["Tobs"]) - pad,
        max(src.t_end, src.t_event) + pad,
    )
    orbit = ms.orbits(
        args.mojito_root,
        span,
        force_backend=args.backend,
        armlength=cfg["data"]["orbits"]["armlength"],
    )
    full, onfly, direct = build(src, orbit, cfg, model, args)
    grid = direct.grid
    refgrid = segment_grid(full)
    for attr in ("t0", "dt", "nperseg", "start", "window", "bin_lo", "num_freqs"):
        np.testing.assert_array_equal(getattr(refgrid, attr), getattr(grid, attr))
    theta = tuple(orbit.xp.asarray([x], dtype=np.float64) for x in src.theta)
    waves, seconds = {}, {}
    for name, gen in (("full", full), ("onfly", onfly), ("direct", direct)):
        print(f"row {index}: {name} warm-up + {args.repeat} timed calls", flush=True)
        result, seconds[name] = measured(gen, theta, args.repeat, orbit.xp, model["runtime_kwargs"])
        waves[name] = pixels(result, grid, orbit.xp)
        del result
    w = weights(grid, orbit, cfg, amplitudes, args.backend)
    pairs = {
        (a + "/" + b): compare(waves[a], waves[b], w, grid)
        for a, b in (("direct", "full"), ("onfly", "full"), ("direct", "onfly"))
    }
    for name, metrics in pairs.items():
        print(
            f"  {name:13} mismatch {metrics['mismatch']:.6g}, "
            f"residual norm {metrics['residual_norm']:.6g}, rel L2 {metrics['relative_l2']:.6g}"
        )
    medians = {k: float(np.median(v)) for k, v in seconds.items()}
    speed = medians["full"] / medians["direct"]
    print(f"  median s {medians}; full/direct time ratio {speed:.3g}", flush=True)
    return dict(
        row=index,
        params=dict(zip(src.names, map(float, src.theta))),
        grid=dict(
            t0=grid.t0,
            dt=grid.dt,
            segments=len(grid.start),
            samples_per_segment=grid.nperseg,
            first_bin=grid.bin_lo,
            bins=grid.num_freqs,
            tukey_alpha=full.tukey_alpha,
        ),
        seconds=seconds,
        median_seconds=medians,
        full_over_direct=speed,
        comparisons=pairs,
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--mojito-root", default=os.environ.get("MOJITO_DATA_PATH"))
    parser.add_argument("--config", type=Path, default=SCRIPTS.parent / "mojito_input/mojito_run_2")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--rows", nargs="+", type=int, default=[15])
    group.add_argument("--all", action="store_true", help="all MBHB IDs in global.yaml")
    parser.add_argument(
        "--backend", default="cpu", choices=("cpu", "cuda11x", "cuda12x", "cuda13x")
    )
    parser.add_argument(
        "--scale", type=float, default=12, help="on-the-fly phentax coarse-graining factor"
    )
    parser.add_argument(
        "--onfly-buffer",
        default="defaults",
        choices=ONFLY_BUFFERS,
        help="on-the-fly configuration: the waveform defaults, or a recorded setting",
    )
    parser.add_argument(
        "--depth", default=str(DEFAULT_DEPTH), help="nonnegative maximum partition depth or full"
    )
    parser.add_argument(
        "--tol", type=float, default=1e-4, help="direct transform relative L2 tolerance"
    )
    parser.add_argument(
        "--repeat", type=int, default=3, help="timed calls after one warm-up per method"
    )
    parser.add_argument(
        "--out", type=Path, required=True, help="fresh JSON file, checkpointed after each row"
    )
    args = parser.parse_args()
    if args.depth != "full":
        if not args.depth.isdigit():
            parser.error("--depth must be a nonnegative integer or full")
        args.depth = int(args.depth)
    if (
        args.repeat < 1
        or not 0 <= args.tol <= 1e-2
        or not np.isfinite(args.scale)
        or args.scale <= 0
    ):
        parser.error("require --repeat >= 1, 0 <= --tol <= 1e-2 and a finite positive --scale")
    cfg, model, amplitudes = read_config(args.config)
    ids = cfg["data"]["source_ids"]["mbhb"]
    rows = ids if args.all else args.rows
    if any(i not in ids for i in rows) or len(set(rows)) != len(rows):
        parser.error("--rows must contain distinct MBHB IDs from the run configuration")
    if args.out.exists():
        parser.error(f"{args.out} already exists; choose a fresh report path")
    report = dict(
        backend=args.backend,
        tol=args.tol,
        depth=args.depth,
        coarse_graining_scale=args.scale,
        onfly_buffer=args.onfly_buffer,
        reference_model=model,
        noise_model=cfg["sensitivity"],
        noise_amplitudes=amplitudes,
        domain=cfg["domain"],
        window=cfg["window"],
        requested_rows=rows,
        results=[],
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for i in rows:
        report["results"].append(run_row(i, args, cfg, model, amplitudes))
        tmp = args.out.with_suffix(args.out.suffix + ".tmp")
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        tmp.replace(args.out)
        gc.collect()


if __name__ == "__main__":
    main()

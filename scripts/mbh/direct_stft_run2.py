"""Measure reference-free MBHB STFTs on Run 2 source windows. See docs/direct_stft/run2.md."""

import argparse
import hashlib
import json
from itertools import product
import os
import resource
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "validation"))

from mbh_stft_preset import RUN2_YAML, load_stft_preset
from mojito_run2_noise import run2_noise_weights
from mojito_run2_orbits import orbits
from mojito_sources import DAY, load_source

from lisatools.direct_stft import dense_stft, direct_stft
from lisatools.domains import TDSettings
from lisatools.globalfit.stock.l2d.io import read_yaml
from lisatools.utils.utility import asnumpy


def segment_inner(a, b, weights):
    """4 df Re(a* invC b) for each complete segment. The weights include 2 df."""
    return 2 * np.einsum("itf,ijtf,jtf->t", a.conj(), weights, b).real


def compare(h, ref, weights):
    if h.shape != ref.shape or weights.shape != (3, 3, *ref.shape[1:]):
        raise ValueError("XYZ pixels and inverse covariance must share the same grid")
    delta = h - ref
    h2 = segment_inner(h, h, weights).sum()
    ref2 = segment_inner(ref, ref, weights).sum()
    residual = segment_inner(delta, delta, weights)
    if not np.all(np.isfinite([h2, ref2, *residual])) or min(h2, ref2, residual.min()) < 0:
        raise ValueError("Invalid weighted template power")
    if min(h2, ref2) > 0:
        diff = h / np.sqrt(h2) - ref / np.sqrt(ref2)
        mismatch = float(0.5 * segment_inner(diff, diff, weights).sum())
    else:
        mismatch = 0.0 if h2 == ref2 == 0 else None
    ref_norm = np.linalg.norm(ref, axis=(0, 2))
    error = np.linalg.norm(delta, axis=(0, 2))
    live = (ref_norm > 0) & (ref_norm >= 1e-13 * ref_norm.max())
    ratios = np.divide(error, ref_norm, out=np.zeros_like(error), where=live)
    return dict(
        err_vs_ref=float(np.sqrt(residual.sum())),
        mismatch=mismatch,
        ref_snr=float(np.sqrt(ref2)),
        worst_segment_l2=float(ratios.max()),
        empty_segments_exact=bool(np.all(h[:, ref_norm == 0] == ref[:, ref_norm == 0])),
        segment_l2=[float(r) if ok else None for r, ok in zip(ratios, live)],
        segment_weighted_error=np.sqrt(residual).tolist(),
    )


def integration_control(path, index, grid, refs, weights, production_sha):
    """Compare every placed pixel against an independent integration reference cache."""
    with np.load(path, allow_pickle=False) as cache:
        for key, expected in (
            ("row", index),
            ("t0", grid.t0),
            ("dt", grid.dt),
            ("nperseg", grid.nperseg),
            ("bin_lo", grid.bin_lo),
        ):
            if cache[key].item() != expected:
                raise ValueError(f"Integration cache has a different {key}")
        production = cache["production"]
        if (
            production.shape != refs["pyresponse"].shape
            or hashlib.sha256(np.ascontiguousarray(production)).hexdigest() != production_sha
        ):
            raise ValueError("Integration cache has different production pixels")
        del production
        if not np.array_equal(cache["weights"], weights):
            raise ValueError("Integration cache has different noise weights")
        refined = cache["onfly"]
        return dict(
            commit=str(cache["integration_head"].item()),
            catalogue_record_sha256=str(cache["direct_record_sha256"].item()),
            refined_onfly_pixel_sha256=hashlib.sha256(np.ascontiguousarray(refined)).hexdigest(),
            onfly_vs_integration=compare(refs["onfly"], refined, weights),
            dense_vs_integration=compare(refs["same_tracks_dense"], refined, weights),
        )


def measure(call, sync, repeat, *, placement=None):
    """Release each completed output before starting the next measured waveform."""
    times, placed_times = [], []
    for _ in range(repeat + 1):
        sync(None)
        start = perf_counter()
        result = call()
        sync(result)
        times.append(perf_counter() - start)
        if placement is not None:
            placed = placement(result)
            sync(placed)
            placed_times.append(perf_counter() - start)
            del placed
        if len(times) <= repeat:
            del result
    record = dict(warmup=times[0], repeats=times[1:])
    if placed_times:
        record["including_placement"] = dict(warmup=placed_times[0], repeats=placed_times[1:])
    return result, record


def place(result, grid, xp, *, whole_grid=False):
    pixels, freqs, starts = result
    if not all(isinstance(a, xp.ndarray) for a in result):
        raise ValueError("Waveform outputs are on a different array backend")
    if not xp.issubdtype(pixels.dtype, xp.complexfloating):
        raise ValueError(f"Expected complex XYZ pixels, got {pixels.dtype}")
    if pixels.shape[:2] != (1, 3) or pixels.ndim != 4 or pixels.shape[-1] != grid.num_freqs:
        raise ValueError(f"Unexpected XYZ output shape {pixels.shape}")
    freq, start = asnumpy(freqs), asnumpy(starts)
    if freq.shape != (1,) or start.shape != (1,) or not np.isfinite([freq, start]).all():
        raise ValueError("Expected one frequency and time label per row")
    np.testing.assert_allclose(freq * grid.duration, grid.bin_lo, rtol=0, atol=1e-8)
    offset = (start - grid.t0) / grid.duration
    np.testing.assert_allclose(offset, np.rint(offset), rtol=0, atol=1e-8)
    if whole_grid:
        if start[0] != grid.t0 or pixels.shape[2] != len(grid.start):
            raise ValueError("Direct adapter returned an incorrect segment label or count")
        return np.array(asnumpy(pixels[0]), copy=True)
    return asnumpy(grid.place(pixels, starts, xp=xp)[0])


ONFLY_BUFFERS = ("historical", "production", "defaults")


def generators(src, orbit, preset, block, backend, scale, onfly_buffer="historical"):
    """Return the production pyResponse model and the on-the-fly model.

    ``onfly_buffer`` selects the on-the-fly configuration. ``"historical"`` drops the
    production buffer and ``"production"`` keeps it; both pin the recorded on-the-fly
    merger on the absolute response clock (``response_epoch=None``). ``"defaults"`` keeps
    the buffer and leaves the merger and response epoch to the waveform defaults.
    """
    from lisatools.sources.bbh.waveform import PhenomTHMTDIOnFlyWaveform, PhenomTHMTDIWaveform

    if onfly_buffer not in ONFLY_BUFFERS:
        raise ValueError("onfly_buffer must be 'historical', 'production' or 'defaults'")
    if block["waveform"]["class"] != "PhenomTHMTDIWaveform" or block["time_reference"] != "mojito":
        raise ValueError("Expected the configured Run 2 MBHB pyResponse model and Mojito epoch")
    duration = src.num * src.dt
    n = round(duration / preset.sampling_dt)
    if not np.isclose(n * preset.sampling_dt, duration, atol=1e-6, rtol=0):
        raise ValueError("The source window must contain a whole number of analysis samples")
    td = TDSettings(n, preset.sampling_dt, t0=src.t0, force_backend=backend)
    kwargs = dict(
        block["waveform"]["kwargs"],
        waveform_t0=src.ref_epoch,
        data_td_settings=td,
        sampling_frequency=1 / td.dt,
        orbits=orbit,
        force_backend=backend,
        **preset.waveform_kwargs(),
    )
    full = PhenomTHMTDIWaveform(**kwargs)
    if onfly_buffer == "historical":
        kwargs.pop("buffer_time", None)
    if onfly_buffer != "defaults":
        kwargs.update(merger_response="onfly", response_epoch=None)
    for key in ("order", "run_async"):
        kwargs.pop(key, None)  # pyResponse options
    kwargs["waveform_kwargs"] = dict(
        kwargs["waveform_kwargs"], coarse_grain=True, coarse_graining_scale_factor=scale
    )
    return full, PhenomTHMTDIOnFlyWaveform(**kwargs)


def run_row(index, args, xp, sync, emit):
    from lisatools.sources.bbh.direct_stft import MBHDirectSTFT

    preset = load_stft_preset("run2")
    block = read_yaml(RUN2_YAML.parent / "blocks" / "mbh.yaml")
    src = load_source(args.mojito_root, "mbh", index)
    data = read_yaml(RUN2_YAML)["data"]
    if data["reference_time"] != src.ref_epoch:
        raise ValueError("Run 2 and the source catalogue have different reference epochs")
    span = (
        min(src.t0, src.t_event - block["waveform"]["kwargs"]["Tobs"]) - DAY,
        max(src.t_end, src.t_event) + DAY,
    )
    arm = data["orbits"]["armlength"]
    orbit = orbits(args.mojito_root, span, armlength=arm, force_backend=args.backend)
    full, onfly = generators(src, orbit, preset, block, args.backend, args.scale, args.onfly_buffer)
    grid = preset.checked_grid(onfly)
    other = preset.checked_grid(full)
    if other.t0 != grid.t0 or not np.array_equal(other.start, grid.start):
        raise ValueError("pyResponse and on-the-fly grids have different segment times")
    cpu_orbit = orbit if xp is np else orbits(args.mojito_root, (grid.t0, src.t_end), armlength=arm)
    weights, noise = run2_noise_weights(grid, cpu_orbit, input_dt=src.dt)
    del cpu_orbit
    theta = tuple(xp.array([v], dtype=np.float64) for v in src.theta)
    runtime = block["waveform"].get("runtime_kwargs") or {}
    emit(
        dict(
            kind="source",
            row=index,
            params=dict(zip(src.names, map(float, src.theta))),
            grid=preset.metadata(grid),
            noise=noise,
            production=block["waveform"],
            onfly_scale=args.scale,
            orbit_span_s=span,
        )
    )
    refs, timings = {}, {}
    for name, wf in (("pyresponse", full), ("onfly", onfly)):
        if wf.xp is not xp:
            raise RuntimeError(f"{name} did not select the requested backend")
        result, timings[name] = measure(
            lambda: wf(*theta, **runtime),
            sync,
            args.repeat,
            placement=lambda r: grid.place(r[0], r[2], xp=xp),
        )
        refs[name] = place(result, grid, xp)
        del result
    handover = MBHDirectSTFT(onfly)
    tracks, timings["tracks"] = measure(
        lambda: handover.tracks(*theta, **runtime), sync, args.repeat
    )
    if tracks.xp is not xp:
        raise ValueError("On-the-fly track arrays are on a different backend")
    support = getattr(tracks, "sample_support", None)
    if args.onfly_buffer != "historical" and support is None:
        raise ValueError(
            "The configured production buffer produced no detector-time sample support"
        )
    workspace = dict(max_pairs=args.max_pairs or None)
    oracle = dict(**workspace, family_backend="array")
    reference, timings["same_tracks_dense"] = measure(
        lambda: dense_stft(tracks, grid, **oracle), sync, args.repeat
    )
    refs["same_tracks_dense"] = np.array(asnumpy(reference[0]), copy=True)
    del reference
    counts = {}
    dense_stft(tracks, grid, stats=counts, **oracle)
    if counts["evaluations"] <= 0 or counts["rfft_points"] <= 0:
        raise ValueError(f"Row {index} has no live dense transform on this grid")
    production_sha = hashlib.sha256(np.ascontiguousarray(refs["pyresponse"])).hexdigest()
    control = {}
    if args.integration_cache is not None:
        control["integration"] = integration_control(
            args.integration_cache / f"response-{index}.npz",
            index,
            grid,
            refs,
            weights,
            production_sha,
        )
        # Count response nodes before the STFT zero anchors in an untimed single-source build.
        geometry = onfly.build_tdi_tracks(*theta, fill_splines=False, **runtime)
        control["intrinsic_nodes_per_mode"] = geometry.mode_times.shape[-1]
        control["response_nodes_per_mode"] = geometry.eval_times.shape[-1]
        control["modes"] = geometry.num_modes
        del geometry
    emit(
        dict(
            kind="baseline",
            row=index,
            dense_family_backend="array",
            pyresponse_pixel_sha256=production_sha,
            detector_sample_support_s=None if support is None else asnumpy(support).tolist(),
            seconds=timings,
            dense_evaluations=counts["evaluations"],
            dense_rfft_points=counts["rfft_points"],
            onfly_vs_pyresponse=compare(refs["onfly"], refs["pyresponse"], weights),
            dense_vs_onfly=compare(refs["same_tracks_dense"], refs["onfly"], weights),
            dense_vs_pyresponse=compare(refs["same_tracks_dense"], refs["pyresponse"], weights),
            **control,
        )
    )
    passed = True
    for tol, depth in product(args.tols, args.depths):
        array_adapter = array_core = None
        for sampler in args.family_backend:
            selected = dict(**workspace, max_depth=depth, family_backend=sampler)
            adapter = MBHDirectSTFT(onfly, tol, **selected)
            result, elapsed = measure(lambda: adapter(*theta, **runtime), sync, args.repeat)
            candidate = place(result, grid, xp, whole_grid=True)
            del result
            core, core_time = measure(
                lambda: direct_stft(tracks, grid, tol, **selected),
                sync,
                args.repeat,
            )
            from_tracks = asnumpy(core[0])
            del core
            stats = {}
            direct_stft(tracks, grid, tol, stats=stats, **selected)
            metrics = {name: compare(candidate, ref, weights) for name, ref in refs.items()}
            transform = compare(from_tracks, refs["same_tracks_dense"], weights)
            checked = [transform, metrics["same_tracks_dense"], metrics["onfly"]]
            vs_array = None
            if sampler == "array" and len(args.family_backend) > 1:
                array_adapter = candidate
                array_core = np.array(from_tracks, copy=True)
            elif array_adapter is not None:
                vs_array = dict(
                    adapter=compare(candidate, array_adapter, weights),
                    core=compare(from_tracks, array_core, weights),
                )
                checked.extend(vs_array.values())
            ok = all(m["empty_segments_exact"] and m["worst_segment_l2"] <= tol for m in checked)
            passed &= ok
            dropped = [asnumpy(v).tolist() for v in stats.pop("dropped_pairs")]
            emit(
                dict(
                    kind="comparison",
                    row=index,
                    depth=depth,
                    tol=tol,
                    seconds=elapsed,
                    core_seconds=core_time,
                    stats=stats,
                    dropped_pairs=dropped,
                    evaluation_fraction=stats["evaluations"] / counts["evaluations"],
                    fft_fraction=(2 * sum(stats["fft_points"].values()) + stats["rfft_points"])
                    / counts["rfft_points"],
                    direct_vs=metrics,
                    core_vs_dense=transform,
                    family_backend=sampler,
                    dense_family_backend="array",
                    vs_array_direct=vs_array,
                    within_tol=ok,
                    host_peak_rss_bytes=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
                    * (1 if sys.platform == "darwin" else 1024),
                    cupy_pool_reserved_bytes=(
                        None if xp is np else xp.get_default_memory_pool().total_bytes()
                    ),
                )
            )
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mojito-root", help="local Mojito data folder, defaults to MOJITO_DATA_PATH"
    )
    parser.add_argument("--rows", nargs="+", type=int, default=[0, 15, 18])
    parser.add_argument(
        "--integration-cache",
        type=Path,
        help="directory of integration response-{row}.npz files for untimed pixel and node checks",
    )
    parser.add_argument(
        "--depths", nargs="+", choices=["0", "1", "full"], default=["0", "1", "full"]
    )
    parser.add_argument("--tols", nargs="+", type=float, default=[1e-4, 1e-5])
    parser.add_argument("--max-pairs", type=int, help="executor workspace limit, 0 for unbounded")
    parser.add_argument(
        "--backend", choices=["cpu", "cuda11x", "cuda12x", "cuda13x"], default="cpu"
    )
    parser.add_argument(
        "--family-backend",
        nargs="+",
        choices=("array", "native", "jax"),
        default=["array"],
        help="Direct samplers to compare on shared tracks. Including array also scores each port against array direct.",
    )
    parser.add_argument(
        "--onfly-buffer",
        choices=ONFLY_BUFFERS,
        default="historical",
        help="historical: recorded on-the-fly settings without the buffer; production: the same "
        "with the configured production buffer; defaults: the buffer and the waveform defaults",
    )
    parser.add_argument("--scale", type=float, default=12)
    parser.add_argument("--repeat", type=int, default=2)
    parser.add_argument("--out", type=Path, required=True, help="fresh JSONL path")
    args = parser.parse_args()
    if args.onfly_buffer == "defaults" and args.integration_cache is not None:
        parser.error(
            "--onfly-buffer defaults cannot be combined with --integration-cache: under the "
            "waveform's default bounded (production) merger there are no on-the-fly tracks "
            "for the integration cache's node checks"
        )
    if len(set(args.family_backend)) != len(args.family_backend):
        parser.error("--family-backend must name each sampler only once")
    args.family_backend.sort(key=lambda name: name != "array")
    args.depths = [x if x == "full" else int(x) for x in args.depths]
    if (
        args.repeat < 1
        or args.max_pairs is not None
        and args.max_pairs < 0
        or not all(0 < t <= 1e-2 for t in args.tols)
        or not 0 < args.scale < float("inf")
    ):
        parser.error("invalid repeat, workspace limit, tolerance or waveform scale")
    from lisatools import get_backend
    from lisatools.direct_stft.stft import DEFAULT_MAX_PAIRS

    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    import jax

    if args.max_pairs is None:
        args.max_pairs = DEFAULT_MAX_PAIRS
    try:
        backend = get_backend(args.backend)
        xp = backend.xp
        if xp.__name__ != ("numpy" if args.backend == "cpu" else "cupy"):
            raise RuntimeError(f"unexpected backend {backend.name}")
        jax.config.update("jax_enable_x64", True)
        xp.zeros(1).sum().item()
        device = jax.device_put(np.float64(0)).block_until_ready().device
        if xp is np and device.platform != "cpu":
            raise RuntimeError("set JAX_PLATFORMS=cpu for an all-CPU comparison")
        if xp is not np and (
            device.platform != "gpu" or device != jax.local_devices()[xp.cuda.Device().id]
        ):
            raise RuntimeError("phentax JAX and the LAT CUDA backend must use the same GPU")
    except Exception as exc:
        parser.error(
            f"Cannot use {args.backend}: {exc}. Check JAX_PLATFORMS, CUDA_VISIBLE_DEVICES, "
            "and the installed JAX, CuPy and LAT backends."
        )

    if "native" in args.family_backend:
        from lisatools.direct_stft._family import native_kernel

        native_kernel(xp)
    if "jax" in args.family_backend:
        from lisatools.direct_stft import (
            _jax,
        )  # verify optional implementation before waveform setup

    def sync(result):
        jax.block_until_ready(result)
        jax.effects_barrier()
        if xp is not np:
            xp.cuda.Device().synchronize()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    passed = True
    with args.out.open("x") as output:

        def emit(record):
            print(json.dumps(record, allow_nan=False), file=output, flush=True)

        emit(
            dict(
                kind="run",
                commit=subprocess.check_output(
                    ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
                ).strip(),
                requested_backend=args.backend,
                family_backends=args.family_backend,
                onfly_buffer=args.onfly_buffer,
                dense_family_backend="array",
                backend=backend.name,
                jax_backend=device.platform,
                jax_x64=jax.config.x64_enabled,
                jax_device=str(device),
                device_kind=device.device_kind,
                jax_version=jax.__version__,
                array_module=xp.__name__,
                array_version=xp.__version__,
                cuda_device=None if xp is np else int(xp.cuda.Device().id),
                max_pairs=args.max_pairs,
                rows=args.rows,
                depths=args.depths,
                tols=args.tols,
                repeat=args.repeat,
            )
        )
        row_results = {}
        for index in args.rows:
            row_results[index] = run_row(index, args, xp, sync, emit)
            passed &= row_results[index]
        emit(dict(kind="complete", within_tol=passed, row_within_tol=row_results))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

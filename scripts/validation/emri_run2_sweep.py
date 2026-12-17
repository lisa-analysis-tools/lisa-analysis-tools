"""One catalogue EMRI at a time on the source-local 36-day Run 2 XYZ grid.

Run the dense phase and then the compare phase in separate processes with the
same arguments. The scratch file contains the independent production pixels.
"""

import argparse
from copy import deepcopy
import gc
import hashlib
import importlib.metadata
import inspect
import json
import os
import resource
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

import heterodyned_templates as h
import mojito_sources as ms
from mbh_stft_preset import RUN2_YAML, load_stft_preset

ROOT = RUN2_YAML.parents[2]
POLICIES = [(60, 64800), (30, 64800), (60, 0)]


def proposals(src, coverage="pilot"):
    from types import SimpleNamespace

    archive = ROOT / f"scripts/validation/heterodyned_out/mojito/S1_emri{src.index}.txt"
    line = next(s for s in archive.read_text().splitlines() if s.startswith("(b) step"))
    sigma = dict((k, float(v)) for k, v in (p.split() for p in line.split(": ", 1)[1].split(",")))
    if set(sigma) != set(h.EMRI_SCAN) or not all(np.isfinite(v) and v > 0 for v in sigma.values()):
        raise ValueError(f"Incomplete archived steps in {archive}")
    ctx = SimpleNamespace(theta0=list(src.theta), names=list(ms.EMRI_NAMES), scan=h.EMRI_SCAN)
    rng = np.random.default_rng(1)
    rng.normal(size=len(ctx.scan))  # S1 consumed a simulated injection before making directions
    rows = h.make_trials(ctx, sigma, (1, 10), 3, rng)
    chosen = [
        ("reference", 0, ctx.theta0),
        *(r for r in rows if (r[0] == "random 0") == (coverage == "pilot")),
    ]
    return chosen, dict(
        step_table=str(archive.relative_to(ROOT)),
        printed_steps=sigma,
        seed=1,
        step_precision="four significant figures, historical S1 analytic norm",
    )


def host(a):
    return a.get() if hasattr(a, "get") else np.asarray(a)


def fields(out, grid):
    pixels, freqs, starts = map(host, out)
    # All eight complete nonplunging windows start at segment zero. The dense FFT
    # divides bin_lo by duration; sparse rfftfreq multiplies by its reciprocal.
    # Both binary64 labels must denote the same bin, including at the band edges.
    expected_freq = grid.bin_lo / grid.duration
    if (
        pixels.ndim != 4
        or pixels.shape[1:] != (3, len(grid.start), grid.num_freqs)
        or starts.shape != (len(pixels),)
        or freqs.shape != starts.shape
        or not np.all(starts == grid.t0)
        or not np.all(np.abs(freqs - expected_freq) <= np.spacing(expected_freq))
    ):
        raise ValueError(f"Unaligned waveform labels {freqs}, {starts}, shape {pixels.shape}")
    placed = pixels.copy()  # independent immutable snapshot, including reusable GPU/CPU buffers
    if not np.isfinite(placed).all():
        raise ValueError("Nonfinite waveform pixels")
    return placed, freqs.copy(), starts.copy()


def evaluate(wf, theta, grid, sync, **kwargs):
    sync()
    tic = perf_counter()
    out = wf(*theta, **kwargs)
    sync(out)
    elapsed = perf_counter() - tic
    return fields(out, grid), elapsed


def peak_rss():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(rss if sys.platform == "darwin" else rss * 1024)


def prepare(args):
    from lisatools.domains import TDSettings
    from lisatools.globalfit.stock.l2d.io import read_yaml
    from lisatools.sources.emri.waveform import EMRISparseSTFTWaveform, EMRITDIWaveform

    p = load_stft_preset("run2")
    src = ms.load_source(args.mojito, "emri", args.index)
    catalogue_polar_phase = src.theta[10]
    src.theta = (*src.theta[:10], 0.0, *src.theta[11:])  # Run 2 prior fills Phi_theta0
    theta, steps = proposals(src, args.coverage)
    block = read_yaml(RUN2_YAML.parent / "blocks/emri.yaml")["waveform"]
    if block["class"] != "EMRITDIWaveform":
        raise ValueError("Expected the production dense EMRI waveform")
    dt = p.sampling_dt
    td = TDSettings(round(src.num * src.dt / dt), dt, t0=src.t0, force_backend=args.backend)
    orbit = ms.orbits(args.mojito, src.orbit_span(), force_backend=args.backend, **p.orbit_kwargs())
    kw = dict(
        **deepcopy(block["kwargs"]),
        **p.waveform_kwargs(),
        orbits=orbit,
        waveform_t0=src.ref_epoch,
        data_td_settings=td,
        sampling_frequency=1 / dt,
        force_backend=args.backend,
    )
    cls = EMRITDIWaveform if args.phase == "dense" else EMRISparseSTFTWaveform
    if args.phase == "compare":
        # Explicit: the receipts without --linear-envelope (and every driver whose args lack
        # it) were recorded with the constant-amplitude transform, the waveform's default
        # before the signed moment became the default.
        kw.update(cubic_tol=-1.0, fallback_via_polarizations=True,
                  linear_envelope=bool(getattr(args, "linear_envelope", False)))
    wf = cls(**kw)
    grid = p.checked_grid(wf)
    if grid.start.size != 36:
        raise ValueError("Expected the complete archived 36-day source window")

    def sync(result=None):
        if args.backend != "cpu":
            wf.xp.cuda.runtime.deviceSynchronize()

    meta = dict(
        index=src.index,
        backend=args.backend,
        brick=Path(src.brick).name,
        **steps,
        **p.metadata(grid),
        waveform_config=block,
        ref_epoch=src.ref_epoch,
        catalogue_polar_phase=catalogue_polar_phase,
        physical_spin_offsets=True,
        origin_after_ref_s=src.t0 - src.ref_epoch,
        armlength_m=orbit.armlength,
        names=ms.EMRI_NAMES,
        rows=[
            dict(direction=d, scale=s, theta=t, offset=(np.asarray(t) - src.theta).tolist())
            for d, s, t in theta
        ],
    )
    return src, wf, grid, theta, block["runtime_kwargs"], sync, meta


def dense_phase(args, wf, grid, rows, kw, sync, meta, emit):
    pixels = {}
    for i, (direction, scale, theta) in enumerate(rows):
        (h0, freq, start), elapsed = evaluate(wf, theta, grid, sync, **kw)
        pixels[f"row{i}"] = h0[0]
        emit(
            dict(
                kind="dense",
                direction=direction,
                scale=scale,
                call_s=elapsed,
                start_freq=freq.tolist(),
                start_time=start.tolist(),
                peak_rss_bytes=peak_rss(),
            )
        )
    with args.cache.open("xb") as f:
        np.savez(f, setup=json.dumps(meta, sort_keys=True), **pixels)


def save_direct_reference(path, pixels):
    """Archive the host snapshot of the existing positive-cubic-tolerance reference call."""
    with path.open("xb") as stream:
        np.save(stream, pixels, allow_pickle=False)


def equal_fields(batch, i, singleton):
    return all(
        a[i : i + 1].shape == b.shape
        and a.dtype == b.dtype
        and a[i : i + 1].tobytes() == b.tobytes()
        for a, b in zip(batch, singleton, strict=True)
    )


def correction_options(factory, backend):
    """The frozen scientific oracle predates correction_backend and only supports arrays."""
    if "correction_backend" in inspect.signature(factory).parameters:
        return {"correction_backend": backend}
    if backend in ("array", "auto"):
        return {}
    raise ValueError(f"The legacy array package cannot run correction backend {backend!r}")


def reference_list_options(factory):
    """The receipts predate the 2026-12-17 margin on the reference's harmonic list: keep the
    call's own list. The frozen oracle has neither the margin nor the keyword."""
    if "reference_threshold_factor" in inspect.signature(factory).parameters:
        return {"reference_threshold_factor": 1}
    return {}


def implementation(het, options):
    corr = het.correction
    if not options:
        tables = nodes = "legacy_array"
    elif options["correction_backend"] == "jax":
        tables = nodes = "jax"
    else:
        tables = "native" if callable(getattr(corr, "_native_kernel", None)) else "array"
        carrier = getattr(het.tracks_of, "carrier_tracks", None)
        kernel = getattr(carrier, "keywords", {}).get("native_kernel")
        nodes = "native" if callable(kernel) else "array"
    return dict(
        segment_table_backend=tables,
        carrier_node_backend=nodes,
        correction_class=f"{type(corr).__module__}.{type(corr).__qualname__}",
    )


def compare_phase(args, src, wf, grid, rows, kw, sync, meta, emit):
    from emri_direct_control import direct_control
    from mbh_knot_sweep import norm
    from lisatools.sources.emri.reftemplate import emri_heterodyned_template, _ReferenceModeTracks

    p = load_stft_preset("run2")
    orbit = (
        wf.orbits
        if args.backend == "cpu"
        else ms.orbits(args.mojito, src.orbit_span(), force_backend="cpu", **p.orbit_kwargs())
    )
    tic = perf_counter()
    weights, noise = p.noise_weights(grid, orbit, input_dt=src.dt)
    inner = h.make_inner(weights)
    emit(dict(kind="noise", noise=noise, weight_bytes=weights.nbytes, setup_s=perf_counter() - tic))
    options = correction_options(emri_heterodyned_template, args.correction_backend)
    if args.correction_backend == "jax":
        from mbh_knot_timing import runtime

        xp, sync, metadata = runtime(args.backend)
        if wf.xp is not xp:
            raise RuntimeError("The JAX runtime and FEW owner use different array backends")
        emit(dict(kind="correction_runtime", **metadata))
    sync()
    reader = _ReferenceModeTracks(wf)
    ref_modes = reader._modes_of(rows[0][2], kw)
    policies = POLICIES if args.coverage == "pilot" else POLICIES[:1]
    # Build one policy at a time. Pilot controls may be reused across widths/tails.
    # Stream the broad sweep one proposal at a time, retaining just two parity rows.
    with np.load(args.cache, allow_pickle=False) as cache:
        if str(cache["setup"]) != json.dumps(meta, sort_keys=True):
            raise ValueError("Dense reference provenance or physical proposals differ")
        control_cache = {}
        ref = None
        for ipolicy, (side, tail) in enumerate(policies):
            label = f"side{side}_tail{tail}"
            sync()
            tic = perf_counter()
            het = emri_heterodyned_template(
                wf, n_side=side, tail=tail, precision="single", pin_fallback_modes=True,
                **reference_list_options(emri_heterodyned_template),
                **options,
            )
            corr = het.correction
            corr.max_elements = args.max_elements
            adapter = implementation(het, options)
            sync()
            factory_s = perf_counter() - tic
            try:
                het.set_reference(*rows[0][2], **kw)
            except ValueError as exc:
                if "No segment can use tables" not in str(exc):
                    raise
                emit(
                    dict(
                        kind="unsupported",
                        policy=label,
                        reason=str(exc),
                        segments=len(grid.start),
                        **adapter,
                    )
                )
                het = None
            if het is not None:
                sync((het._reference, corr.tables, corr.X_ref, corr.E0, corr.Psi0))
                if het.tracks_of.modes != ref_modes:
                    raise RuntimeError(
                        "Reference mode selection disagrees with independent FEW call"
                    )
                emit(
                    dict(
                        kind="method_setup",
                        policy=label,
                        setup_s=perf_counter() - tic,
                        factory_s=factory_s,
                        **adapter,
                        **table_metadata(corr, het, grid, side, tail),
                    )
                )
            singles, routes, direct_singles = {}, {}, {}
            for i, (direction, scale, theta) in enumerate(rows):
                dense = cache[f"row{i}"]
                if ipolicy == 0:
                    modes = ref_modes if i == 0 else reader._modes_of(theta, kw)
                    wf.cubic_tol = -1.0
                    pinned, pin_s = evaluate(wf, theta, grid, sync, mode_selection=ref_modes, **kw)
                    free, free_s = evaluate(wf, theta, grid, sync, **kw)
                    exact_counts = counts(wf.last_segment_mode)
                    if exact_counts[1]:
                        raise RuntimeError("The exact-fill control used the track kernel")
                    wf.cubic_tol = 0.03
                    candidate, direct_s = evaluate(wf, theta, grid, sync, **kw)
                    wf.cubic_tol = -1.0
                    if i in (1, 2):
                        direct_singles[i] = candidate
                    a, b, c = pinned[0][0], free[0][0], candidate[0][0]
                    if i == 0:
                        ref = a, b, dense
                        if args.direct_reference_output is not None:
                            save_direct_reference(args.direct_reference_output, c)
                    emit(
                        dict(
                            kind="baseline",
                            direction=direction,
                            scale=scale,
                            modes=modes,
                            reference_modes_match=set(modes) == set(ref_modes),
                            exact_counts=exact_counts,
                            direct_counts=counts(wf.last_segment_mode),
                            direct_cubic_tol=0.03,
                            start_freq=candidate[1].tolist(),
                            start_time=candidate[2].tolist(),
                            direct_n_side=wf.n_side,
                            exact_pin_s=pin_s,
                            exact_free_s=free_s,
                            direct_s=direct_s,
                            pin_vs_free=direct_control(inner, a, b),
                            free_vs_dense=direct_control(inner, b, dense),
                            direct_vs_dense=direct_control(inner, c, dense),
                            direct_vs_exact_free=direct_control(inner, c, b),
                            step_pin=norm(inner, a - ref[0]),
                            step_free=norm(inner, b - ref[1]),
                            step_dense=norm(inner, dense - ref[2]),
                            peak_rss_bytes=peak_rss(),
                        )
                    )
                    if len(policies) > 1:
                        control_cache[i] = pinned, free
                else:
                    pinned, free = control_cache[i]
                if het is None:
                    continue
                out, elapsed = evaluate(het, theta, grid, sync, **kw)
                reason = str(het.last_reason[0])
                if i in (1, 2):
                    singles[i], routes[i] = out, reason
                result = direct_control(inner, out[0][0], pinned[0][0])
                drift = float(het.last_drift[0])
                emit(
                    dict(
                        kind="heterodyne",
                        policy=label,
                        direction=direction,
                        scale=scale,
                        reason=reason,
                        accepted=bool(het.last_heterodyned[0]),
                        drift=drift if np.isfinite(drift) else None,
                        call_s=elapsed,
                        pin=result,
                        free=direct_control(inner, out[0][0], free[0][0]),
                        dense=direct_control(inner, out[0][0], dense),
                        within_pinned_budget=result["err"] <= 0.1,
                        exact_pinned_fields=equal_fields(out, 0, pinned),
                    )
                )
            if ipolicy == 0:
                wf.cubic_tol = 0.03
                check_batch(wf, grid, rows, direct_singles, sync, kw, "direct", emit)
                wf.cubic_tol = -1.0
            if het is not None:
                check_batch(het, grid, rows, singles, sync, kw, label, emit, routes)
            del het, corr
            gc.collect()


def table_metadata(corr, het, grid, side, tail):
    types = counts(corr.segment_mode)
    _, comp, ch, _, width = corr.tables.shape
    held = {
        k: int(v.nbytes)
        for k, v in vars(corr).items()
        if isinstance(getattr(v, "nbytes", None), (int, np.integer))
    }
    return dict(
        segment_counts=types,
        n_side=side,
        tail_s=tail,
        tail_has_exact=bool(types[2]),
        mode=corr.segment_mode.tolist(),
        nodes=len(corr.nodes),
        table_shape=list(corr.tables.shape),
        width_bins=width,
        bandwidth_hz=width / grid.duration,
        max_width=corr.max_width,
        min_block_exceeds_target=comp * ch * grid.nperseg > corr.max_elements,
        max_elements=corr.max_elements,
        step_segments=corr._step,
        table_bytes=corr.tables.nbytes,
        elements_per_day=int(comp * ch * grid.nperseg),
        array_bytes=held,
        reference_pixel_bytes=het._reference[0].nbytes,
        peak_rss_bytes=peak_rss(),
    )


def counts(mode):
    return np.bincount(host(mode).ravel(), minlength=3).tolist()


def check_batch(generator, grid, rows, singles, sync, kwargs, label, emit, routes=None):
    for order in ((1, 2), (2, 1)):
        theta = np.asarray([rows[i][2] for i in order]).T
        batch, elapsed = evaluate(generator, theta, grid, sync, **kwargs)
        identical = [equal_fields(batch, j, singles[i]) for j, i in enumerate(order)]
        reasons = generator.last_reason.tolist() if routes is not None else None
        emit(
            dict(
                kind="batch",
                policy=label,
                order=order,
                identical=identical,
                call_s=elapsed,
                route_equal=(reasons == [routes[i] for i in order]) if routes else None,
            )
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("dense", "compare"), required=True)
    parser.add_argument("--index", type=int, required=True, choices=range(8))
    parser.add_argument(
        "--correction-backend", choices=("array", "native", "jax", "auto"), default="array"
    )
    parser.add_argument("--backend", default="cpu", choices=("cpu", "cuda12x", "cuda13x"))
    parser.add_argument("--mojito", default=os.environ.get("MOJITO_DATA_PATH"))
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--direct-reference-output",
        type=Path,
        help="optional .npy scratch output of the free direct sparse reference (compare phase)",
    )
    parser.add_argument(
        "--max-elements", type=int, default=2**20, help="reference table block target"
    )
    parser.add_argument("--coverage", choices=("pilot", "remaining"), default="pilot")
    parser.add_argument(
        "--linear-envelope",
        action="store_true",
        help="compare: signed first Fresnel moment (the waveform default; without the flag the "
        "direct EMRI keeps the recorded constant-amplitude transform)",
    )
    args = parser.parse_args()
    if args.linear_envelope and args.phase != "compare":
        parser.error("--linear-envelope selects the direct EMRI of the compare phase")
    if args.direct_reference_output is not None:
        if args.phase != "compare" or args.direct_reference_output.exists():
            parser.error("--direct-reference-output requires --phase compare and a new path")
    if not args.mojito:
        parser.error("Pass --mojito or set MOJITO_DATA_PATH")
    with args.out.open("x") as stream:

        def emit(row):
            print(json.dumps(row, allow_nan=False), file=stream, flush=True)

        tic = perf_counter()
        src, wf, grid, rows, kw, sync, meta = prepare(args)
        sync()
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        import lisatools
        from lisatools.reftemplate import segment_tables

        emit(
            dict(
                kind="setup",
                phase=args.phase,
                correction_backend=args.correction_backend,
                linear_envelope=args.linear_envelope,
                coverage=args.coverage,
                git_head=head,
                setup_s=perf_counter() - tic,
                package_path=lisatools.__file__,
                segment_tables_sha256=hashlib.sha256(
                    Path(segment_tables.__file__).read_bytes()
                ).hexdigest(),
                few_version=importlib.metadata.version("fastemriwaveforms"),
                driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                **meta,
            )
        )
        if args.phase == "dense":
            dense_phase(args, wf, grid, rows, kw, sync, meta, emit)
        else:
            compare_phase(args, src, wf, grid, rows, kw, sync, meta, emit)
        emit(dict(kind="complete", elapsed_s=perf_counter() - tic, peak_rss_bytes=peak_rss()))


if __name__ == "__main__":
    main()

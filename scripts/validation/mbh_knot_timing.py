r"""Time complete MBHB proposals on the Mojito window in the MBHB validation environment.

    python scripts/validation/mbh_knot_timing.py --backend cuda12x --stage S4 --index 19 \
        --stride 8 --keep 7 --batches 4 --repeat 3 --out timing.jsonl

Set MOJITO_DATA_PATH or pass --mojito. Run one source and one device per process
(use CUDA_VISIBLE_DEVICES to select a card). All methods see the same archived
trials. The default STFT uses Run 2's cadence, segment, band and taper on the
source window. Use --stft-preset historical for the earlier grid.
Each batch size covers every selected trial, cycling from the beginning
for the last partial batch. Row IDs in the JSONL index the setup record's trials.

Wall times include the waveform, response, gating, fallback dispatch and final
STFT placement. Each call ends at a JAX/CUDA barrier. Reference setup, warmup
and validation are separate. Absolute error and normalized mismatch use the same
Run 2 inner product and independent full-waveform singleton. Mismatch is null
if either waveform has zero weighted power. Structural checks compare all fields
and routes across singleton, forward and reversed batches. Every row must match
the full singleton's frequency and time labels. Fallback pixels must also match
byte for byte. Structural failures exit nonzero. Add --require-budget to also
fail when any heterodyned row exceeds the absolute error budget of 0.1.
"""

import argparse
import json
import os
import resource
import sys
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter
from typing import NamedTuple

import numpy as np

import mbh_native_hermite as H
from mbh_knot_sweep import norm, normalized_mismatch, squared_norm
from mbh_stft_preset import add_stft_preset_argument, load_stft_preset

BATCHES = (1, 4, 8, 16)
METHODS = ("sparse", "stride", "native")


class ValidationResult(NamedTuple):
    """Truth tests retain the structural parity verdict. Counts cover forward batch rows."""

    bitwise_row_parity: bool
    accepted_rows: int
    accepted_over_budget: int

    def __bool__(self):
        return self.bitwise_row_parity


def runtime(requested):
    """Resolve the actual LAT and intrinsic JAX backends before loading the catalogue."""
    gpu = requested != "cpu"
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    if gpu:
        os.environ.setdefault("JAX_PLATFORMS", "cuda")
    else:
        os.environ["JAX_PLATFORMS"] = "cpu"
    try:
        import jax

        if gpu:
            import cupy as cp

            cp.cuda.runtime.deviceSynchronize()  # initializes the current CUDA device
        jax.config.update("jax_enable_x64", True)
        device = jax.device_put(np.float64(0)).block_until_ready().device
        import lisatools

        backend = lisatools.get_backend(f"lisatools_{requested}")
        xp = backend.xp
        if gpu and (
            xp is not cp
            or device.platform != "gpu"
            or device != jax.local_devices()[cp.cuda.runtime.getDevice()]
        ):
            raise RuntimeError(
                f"JAX device {device}, LAT {backend.name}, CuPy device {cp.cuda.Device()}"
            )
        if not gpu and (xp is not np or device.platform != "cpu"):
            raise RuntimeError(f"CPU requested, got {device} and {backend.name}")
    except Exception as exc:
        if gpu:
            raise SystemExit(
                f"Requested {requested} is unavailable: {exc}. Check CUDA_VISIBLE_DEVICES, "
                "JAX_PLATFORMS, CUDA-enabled JAX, CuPy and the LAT CUDA backend installation."
            ) from None
        raise

    def sync(result=None):
        jax.block_until_ready(result)
        jax.effects_barrier()
        if gpu:
            cp.cuda.runtime.deviceSynchronize()  # includes other streams used by native libraries

    metadata = dict(
        requested_backend=requested,
        lat_backend=backend.name,
        array_module=xp.__name__,
        array_version=xp.__version__,
        jax_version=jax.__version__,
        jax_device=str(device),
        jax_platform=device.platform,
        device_kind=device.device_kind,
        lisatools_path=lisatools.__file__,
    )
    if gpu:
        metadata.update(
            cuda_device=cp.cuda.runtime.getDevice(),
            cuda_runtime_version=cp.cuda.runtime.runtimeGetVersion(),
        )
    return xp, sync, metadata


def production_configuration():
    """Read the unchanged dense waveform constructor from the Run 2 block."""
    from mbh_stft_preset import RUN2_YAML
    from lisatools.globalfit.stock.l2d.io import read_yaml

    block = read_yaml(RUN2_YAML.parent / "blocks/mbh.yaml")
    waveform = block["waveform"]
    if block["time_reference"] != "mojito" or waveform["class"] != "PhenomTHMTDIWaveform":
        raise ValueError("This timing stage expects the Mojito PhenomTHM production block")
    if waveform.get("runtime_kwargs"):
        raise ValueError("The benchmark expects the Run 2 waveform's empty runtime_kwargs")
    return dict(waveform["kwargs"])


def production_options(src):
    """Use the same Phenom settings, detector support and orbit span as the Run 2 comparison."""
    options = production_configuration()
    for key in ("order", "run_async"):
        options.pop(key, None)  # pyResponse-only constructor arguments
    options["waveform_kwargs"] = dict(
        options["waveform_kwargs"], coarse_grain=True, coarse_graining_scale_factor=12
    )
    day = H.ms.DAY
    return options, [min(src.t0, src.t_event - options["Tobs"]) - day, max(src.t_end, src.t_event) + day]


def placed_production(wf, src, args, xp):
    from lisatools.sources.bbh.waveform import PhenomTHMTDIWaveform

    preset = load_stft_preset(args.stft_preset)
    model = PhenomTHMTDIWaveform(
        **production_configuration(), **preset.waveform_kwargs(), waveform_t0=src.ref_epoch,
        data_td_settings=wf.domain_settings, sampling_frequency=1 / wf.dt,
        orbits=wf.orbits, force_backend=args.backend,
    )
    grid = preset.checked_grid(model)

    def call(*params):
        pixels, freqs, starts = model(*params)
        return grid.place(pixels, starts, xp=xp), freqs, xp.full(len(starts), grid.t0)

    return call


def prepare(args, src, xp):
    """Build the selected waveform and its matching CPU noise orbit."""
    preset = load_stft_preset(args.stft_preset)
    options = dict(
        force_backend=args.backend,
        waveform_kwargs={**H.ms.MBH_PHENTAX, "coarse_graining_scale_factor": 12},
        **preset.waveform_kwargs(),
    )
    if args.stage == "production":
        waveform_options, span = production_options(src)
        options.update(waveform_options)
    elif args.stage == "S2":
        options["lead"] = H.ms.verified_mbh_lead(src, preset.sampling_dt, **options)
        span = src.orbit_span(lead=options["lead"])
    else:
        options["start_freq"] = 2e-4
        span = src.orbit_span(start_freq=options["start_freq"])
    merger_response = getattr(args, "merger_response", "onfly")
    if merger_response == "production":
        options["merger_response"] = merger_response
        options["merger_backend"] = getattr(args, "merger_backend", "array")
    response_epoch = getattr(args, "response_epoch", None)
    if response_epoch is not None:
        options["response_epoch"] = response_epoch
    orbit_kwargs = preset.orbit_kwargs()
    orbit = H.ms.orbits(args.mojito, span, force_backend=args.backend, **orbit_kwargs)
    wf = H.ms.mbh_waveform(src, orbit, sampling_dt=preset.sampling_dt, **options)
    if any(obj.xp is not xp for obj in (wf, wf.domain_settings, wf.orbits)):
        raise RuntimeError(f"Waveform, TDSettings and orbit must all use {xp.__name__}")
    grid = preset.checked_grid(wf)
    noise_orbit = orbit
    if xp is not np:
        noise_orbit = H.ms.orbits(args.mojito, span, force_backend="cpu", **orbit_kwargs)
    weights, noise_meta = preset.noise_weights(grid, noise_orbit, input_dt=src.dt)
    meta = dict(
        waveform_backend=wf.backend_name,
        td_backend=wf.domain_settings.backend_name,
        orbit_backend=wf.orbits.backend_name,
        orbit_span_s=span,
        lead_s=options.get("lead"),
        buffer_time_s=options.get("buffer_time"),
        merger_response=merger_response,
        merger_backend=options.get("merger_backend"),
        response_epoch=response_epoch,
        start_freq_hz=float(wf.start_freq),
        noise=noise_meta,
        noise_orbit_backend=noise_orbit.backend_name,
        **preset.metadata(grid),
    )
    return wf, H.h.make_inner(weights), meta


def batches(n, size):
    for first in range(0, n, size):
        yield [(first + j) % n for j in range(size)]


def measure(call, params, sync, warmup, repeat, adapter):
    warmup_s, elapsed_s = [], []
    fallback_counts = []
    for i in range(warmup + repeat):
        sync()
        start = perf_counter()
        result = call(*params)
        sync(result)
        (warmup_s if i < warmup else elapsed_s).append(perf_counter() - start)
        if i >= warmup:
            fallback_counts.append(
                len(params[0])
                if adapter is None
                else int(np.count_nonzero(~adapter.last_heterodyned))
            )
        if i + 1 < warmup + repeat:
            del result  # release full outputs before allocating the next batch
    return result, warmup_s, elapsed_s, fallback_counts


def host_fields(result, size, xp):
    """Snapshot all fields before the next generator call can reuse its buffers."""
    if len(result) != 3 or any(not isinstance(a, xp.ndarray) or a.shape[0] != size for a in result):
        raise RuntimeError(f"Expected three {xp.__name__} output arrays for {size} rows")
    return tuple(a.copy(order="C") if xp is np else a.get() for a in result)


def same_bits(a, b):
    return (
        a.shape == b.shape
        and a.dtype == b.dtype
        and np.array_equal(a.ravel().view(np.uint8), b.ravel().view(np.uint8))
    )


def routes(adapter, size, baseline="full_fallback"):
    if adapter is None:
        return [baseline] * size
    if len(adapter.last_reason) != size:
        raise ValueError("Incomplete route diagnostics for the measured batch")
    if not np.array_equal(adapter.last_reason == "heterodyned", adapter.last_heterodyned):
        raise ValueError("Inconsistent route diagnostics for the measured batch")
    return adapter.last_reason.tolist()


def reversed_parity(call, adapter, params, fields, reasons, xp, sync):
    """Check the same proposals in reverse order. Report in forward row order."""
    size = len(reasons)
    if size == 1:
        return [None]
    result = call(*(xp.ascontiguousarray(p[::-1]) for p in params))
    sync(result)
    reverse = host_fields(result, size, xp)
    forward_order = tuple(a[::-1] for a in reverse)
    reverse_reasons = routes(adapter, size, reasons[0])[::-1]
    return [
        reason == reverse_reasons[i]
        and all(same_bits(a[i], b[i]) for a, b in zip(fields, forward_order, strict=True))
        for i, reason in enumerate(reasons)
    ]


def benchmark_method(
    name, call, adapter, trials, xp, sync, args, inner, gold, fallback_times, emit
):
    # Cache one untimed singleton per distinct trial. Keep only the baseline cache
    # across methods. A repeated B=16 batch does not copy its pixels on every repeat.
    singles = {}
    parity_ok = True
    accepted_rows = over_budget = 0
    for size in args.batches:
        for ids in batches(len(trials), size):
            params = tuple(xp.asarray(col) for col in trials[ids].T)
            result, warmup, elapsed, counts = measure(
                call, params, sync, args.warmup, args.repeat, adapter
            )
            fields = host_fields(result, size, xp)
            del result
            reasons = routes(adapter, size, name)  # singleton calls overwrite this state
            median = float(np.median(elapsed))
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            key = (size, tuple(ids))
            if name == "full_fallback":
                fallback_times[key] = median
            emit(
                dict(
                    kind="timing",
                    method=name,
                    batch_size=size,
                    trial_ids=ids,
                    warmup_s=warmup,
                    repeat_s=elapsed,
                    median_s=median,
                    rows_per_s=size / median,
                    host_peak_rss_bytes=int(rss if sys.platform == "darwin" else 1024 * rss),
                    cupy_pool_reserved_bytes=(None if xp is np else xp.get_default_memory_pool().total_bytes()),
                    speedup_vs_fallback=fallback_times[key] / median,
                    fallback_counts=None if name == "pyresponse" else counts,
                    fallback_fraction=None if name == "pyresponse" else sum(counts) / (size * args.repeat),
                    reasons=reasons,
                )
            )
            reversed_ok = reversed_parity(call, adapter, params, fields, reasons, xp, sync)
            parity, singles_ok, labels_ok, fallback_ok = [], [], [], []
            errors, mismatches, within_budget = [], [], []
            for i, idx in enumerate(ids):
                if idx not in singles:
                    single = call(*(p[i : i + 1] for p in params))
                    sync(single)
                    singles[idx] = host_fields(single, 1, xp), routes(adapter, 1, name)[0]
                    del single
                    if name == "full_fallback":
                        single_fields, _ = singles[idx]
                        gold[idx] = single_fields, squared_norm(inner, single_fields[0][0])
                single_fields, reason = singles[idx]
                row = tuple(field[i : i + 1] for field in fields)
                singles_ok.append(
                    reason == reasons[i]
                    and all(same_bits(a, b) for a, b in zip(row, single_fields, strict=True))
                )
                full_fields, full_power = gold[idx]
                labels_ok.append(
                    all(same_bits(a, b) for a, b in zip(row[1:], full_fields[1:], strict=True))
                )
                heterodyned = reasons[i] == "heterodyned"
                fallback_ok.append(None if heterodyned or reason == "pyresponse"
                                   else same_bits(row[0], full_fields[0]))
                parity.append(
                    singles_ok[-1]
                    and labels_ok[-1]
                    and fallback_ok[-1] is not False
                    and reversed_ok[i] is not False
                )
                pixels, full = row[0][0], full_fields[0][0]
                if pixels.shape != full.shape:
                    raise ValueError(f"{name} and the full fallback returned different STFT shapes")
                diff = pixels - full
                err = norm(inner, diff)
                errors.append(err)
                mismatches.append(normalized_mismatch(inner, pixels, full, diff, err, full_power))
                within_budget.append(err <= H.h.MBH_ERROR_BUDGET if heterodyned else None)
            failures = within_budget.count(False)
            accepted_rows += size - within_budget.count(None)
            over_budget += failures
            emit(
                dict(
                    kind="validation",
                    method=name,
                    batch_size=size,
                    trial_ids=ids,
                    err_vs_full=errors,
                    mismatch_vs_full=mismatches,
                    singleton_parity=singles_ok,
                    reversed_batch_parity=reversed_ok,
                    full_labels_equal=labels_ok,
                    fallback_pixels_equal=fallback_ok,
                    bitwise_row_parity=parity,
                    within_budget=within_budget,
                    accepted_over_budget=failures,
                )
            )
            parity_ok &= all(parity)
            del fields, row, pixels
    return ValidationResult(parity_ok, accepted_rows, over_budget)


def run(args, emit, xp, sync, backend):
    from lisatools.reftemplate import NativeKnotGrid
    from lisatools.sources.bbh.reftemplate import mbh_heterodyned_template

    case = f"{args.stage}_mbh{args.index}"
    step_stage = "S2" if args.stage == "production" else args.stage
    table, sigma = H.archived_steps(f"{step_stage}_mbh{args.index}")
    src = H.ms.load_source(args.mojito, "mbh", args.index)
    rows = H.selected_trials(src.theta, sigma, args.directions, args.scales)
    trials = np.asarray([theta for _, _, theta in rows])
    wf, inner, settings = prepare(args, src, xp)
    emit(
        dict(
            kind="setup",
            case=case,
            stage=args.stage,
            index=args.index,
            **backend,
            **settings,
            names=H.h.MBH_NAMES,
            theta0=src.theta,
            step_table=table,
            sigma=sigma,
            seed=1,
            trials=[dict(direction=d, scale=s, theta=t) for d, s, t in rows],
            batches=args.batches,
            warmup=args.warmup,
            repeat=args.repeat,
            methods=args.methods,
            correction_backend=args.correction_backend,
            stride=args.stride,
            keep=args.keep,
            edge_seconds=args.edge_seconds,
            error_budget=H.h.MBH_ERROR_BUDGET,
            require_budget=args.require_budget,
        )
    )

    gold, fallback_times = {}, {}
    parity_ok = True
    accepted_rows = over_budget = 0
    for name in ("full_fallback", *args.methods):
        sync()
        start = perf_counter()
        if name == "full_fallback":
            # Use the independent waveform on the same analysis grid as the correction.
            adapter = None
            options = dict(method="sparse")
            if args.merger_response == "production":
                options = dict(method="native_hermite", correction_backend=args.correction_backend)
            call = mbh_heterodyned_template(wf, **options).fallback
        elif name == "pyresponse":
            adapter = None
            call = placed_production(wf, src, args, xp)
        else:
            options = dict(method="sparse") if name == "sparse" else dict(method="native_hermite")
            options["correction_backend"] = args.correction_backend
            if name == "stride":
                options["response_grid"] = NativeKnotGrid(
                    args.stride, args.edge_seconds, keep=args.keep
                )
            adapter = mbh_heterodyned_template(wf, **options)
            adapter.set_reference(*src.theta)
            call = adapter
        sync()
        setup_s = perf_counter() - start
        setup = dict(
            kind="method_setup",
            method=name,
            setup_s=setup_s,
            adapter=type(getattr(call, "__self__", call)).__name__,
        )
        if name in ("stride", "native"):
            project = getattr(wf.backend, "mbh_hermite_project", None)
            if args.correction_backend == "jax":
                setup["hermite_projection"] = "jax"
            elif args.correction_backend == "array" or not callable(project):
                setup["hermite_projection"] = f"{xp.__name__} array"
            else:
                setup["hermite_projection"] = f"{project.__module__}.{project.__name__}"
        emit(setup)
        method_parity, accepted, failures = benchmark_method(
            name, call, adapter, trials, xp, sync, args, inner, gold, fallback_times, emit
        )
        parity_ok &= method_parity
        accepted_rows += accepted
        over_budget += failures
        del call, adapter
    result = ValidationResult(parity_ok, accepted_rows, over_budget)
    emit(
        dict(
            kind="complete",
            case=case,
            **result._asdict(),
            within_budget=(over_budget == 0) if accepted_rows else None,
        )
    )
    return result


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--backend", choices=("cpu", "cuda", "cuda11x", "cuda12x", "cuda13x"), default="cpu"
    )
    p.add_argument("--stage", choices=("S2", "S4", "production"), default="S2",
                   help="waveform setup: archived lead (S2), fixed start (S4), or Run 2 MBHB block")
    p.add_argument("--merger-response", choices=("onfly", "production"), default="onfly",
                   help="production replays the finite-cadence merger; use --stage production --methods stride native")
    p.add_argument("--merger-backend", choices=("array", "jax"), default="array",
                   help="finite-cadence merger receiver implementation")
    p.add_argument("--response-epoch", type=float,
                   help="fixed absolute origin in seconds for the on-the-fly delayed response")
    p.add_argument("--correction-backend", choices=("auto", "array", "native", "jax"),
                   default="auto", help="implementation of the proposal correction")
    p.add_argument("--index", type=int, required=True)
    p.add_argument(
        "--directions",
        nargs="+",
        choices=("mixed", *H.MIXED, *H.h.MBH_NAMES),
        default=["t_merge", "random 2"],
    )
    p.add_argument("--scales", nargs="+", type=int, choices=H.SCALES, default=H.SCALES)
    p.add_argument(
        "--methods",
        nargs="+",
        choices=(*METHODS, "pyresponse"),
        default=METHODS,
        help="candidates to time alongside the full fallback; pyresponse benchmarks Run 2 dense production",
    )
    p.add_argument("--stride", type=int, default=4)
    p.add_argument(
        "--keep",
        type=int,
        default=1,
        help="keep the first N of each stride's interior knots (default 1)",
    )
    p.add_argument("--edge-seconds", type=float, default=3600)
    p.add_argument("--batches", type=int, nargs="+", choices=BATCHES, default=BATCHES)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument(
        "--require-budget",
        action="store_true",
        help="exit nonzero if any heterodyned row exceeds the 0.1 weighted error budget",
    )
    add_stft_preset_argument(p)
    p.add_argument("--mojito", default=os.environ.get("MOJITO_DATA_PATH"))
    p.add_argument("--out", type=Path, help="write a new JSONL file (default stdout)")
    args = p.parse_args()
    if not args.mojito or args.index < 0 or args.warmup < 0 or args.repeat < 1:
        p.error("Supply a Mojito directory, nonnegative index and warmup, and positive repeat")
    if not 1 <= args.keep <= args.stride:
        p.error("Require 1 <= --keep <= --stride")
    if not np.isfinite(args.edge_seconds) or args.edge_seconds < 0:
        p.error("Supply a finite nonnegative edge window")
    if "pyresponse" in args.methods and args.stage != "production":
        p.error("Use --stage production to time the configured dense pyResponse waveform")
    if args.merger_response == "production" and (
        args.stage != "production" or "sparse" in args.methods
    ):
        p.error("The production merger requires --stage production and supports the "
                "stride, native and pyresponse methods")
    if args.merger_backend == "jax" and args.merger_response != "production":
        p.error("--merger-backend jax requires --merger-response production")
    xp, sync, backend = runtime(args.backend)
    with args.out.open("x") if args.out else nullcontext(sys.stdout) as stream:

        def emit(row):
            print(json.dumps(row, default=H.json_scalar, allow_nan=False), file=stream, flush=True)

        result = run(args, emit, xp, sync, backend)
        if not result:
            raise SystemExit("Structural parity failed. See validation records.")
        if args.require_budget and result.accepted_over_budget:
            raise SystemExit("Weighted error budget exceeded. See validation records.")


if __name__ == "__main__":
    main()

"""Compare cached catalogue-reference templates with the filtered Mojito L1 source brick."""

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np

from emri_direct_control import direct_control
from heterodyned_templates import make_inner
from mbh_stft_preset import RUN2_YAML, load_stft_preset
from mojito_sources import DAY, _file_grid, load_source, orbits
from lisatools.domains import TDSettings
from lisatools.globalfit.preprocessing import BaseProcessingStep
from lisatools.globalfit.stock.l2d.io import DataSection, read_yaml


def brick_pixels(source, grid, data, extra_days, *, left_days=None):
    """Filter with context and crop to the analysis sample clock.

    The default starts at the file origin. A source-local left context can
    also align the decimator to a window starting on an odd input sample.
    """
    origin, input_dt, size, laser = _file_grid(source.brick)
    if source.t0 != grid.t0 or grid.dt != data.dt:
        raise ValueError("Source and analysis clocks differ")
    start = 0
    if left_days is not None:
        if not np.isfinite(left_days) or left_days < 0:
            raise ValueError("left_days must be finite and nonnegative")
        analysis_start = round((grid.t0 - origin) / input_dt)
        stride = round(grid.dt / input_dt)
        if (
            analysis_start < 0
            or stride < 1
            or grid.dt != stride * input_dt
            or origin + analysis_start * input_dt != grid.t0
        ):
            raise ValueError("The analysis clock must lie on the input lattice")
        context = min(analysis_start // stride, round(left_days * DAY / grid.dt))
        start = analysis_start - context * stride
    stop = int(round((source.t_end + extra_days * DAY - origin) / input_dt))
    if stop > size:
        raise ValueError("Insufficient data beyond the analysis window for the filter check")
    with h5py.File(source.brick, "r") as f:
        channels = np.stack([f[f"tdis/{ch}"][start:stop] for ch in ("X2", "Y2", "Z2")])
    channels /= laser
    proc = BaseProcessingStep(
        origin + input_dt * np.arange(start, stop), channels, 1.0 / input_dt, verbose=False
    )
    proc.process(
        highpass_kwargs=data.highpass.model_dump(),
        lowpass_kwargs=data.lowpass.model_dump(),
        downsample_kwargs=dict(target_fs=1.0 / data.dt, window=data.downsample.window),
        upstream_aafilter_kwargs=data.aafilter.model_dump(),
        alias_correction=data.alias_correction,
        trim_kwargs=dict(duration=0, trimming_type="discard_from_start"),
    )
    first = int(round((grid.t0 - proc.times[0]) / grid.dt))
    count = len(grid.start) * grid.nperseg
    sample_times = grid.t0 + np.arange(count) * grid.dt
    if not np.array_equal(proc.times[first : first + count], sample_times):
        raise ValueError("Filtered brick samples do not lie on the waveform grid")
    series = proc.data[:, first : first + count].reshape(3, len(grid.start), grid.nperseg)
    return grid.transform(series)


def versus_brick(template, truth, weights):
    full = direct_control(make_inner(weights), template, truth)
    later_weights = weights[:, :, 1:] if weights.ndim == 4 and weights.shape[2] > 1 else weights
    after = direct_control(make_inner(later_weights), template[:, 1:], truth[:, 1:])
    return dict(
        err=full["err"],
        mismatch=full["mismatch"],
        template_snr=full["direct_norm"],
        brick_snr=full["dense_norm"],
        after_first_day_err=after["err"],
        after_first_day_mismatch=after["mismatch"],
    )


def compare_source(index, cache_dir, mojito, direct_dir=None, response_td=None):
    src = load_source(mojito, "emri", index)
    p = load_stft_preset("run2")
    with np.load(cache_dir / f"dense{index}.npz", allow_pickle=False) as archive:
        meta = json.loads(str(archive["setup"]))
        dense = archive["row0"]
    if (
        meta["index"] != index
        or meta["rows"][0]["scale"] != 0
        or meta["brick"] != Path(src.brick).name
    ):
        raise ValueError("Expected this source's zero-offset production template")
    td = TDSettings(
        meta["segments"] * meta["nperseg"], p.sampling_dt, t0=src.t0, force_backend="cpu"
    )
    wf = SimpleNamespace(
        analysis_domain="STFT",
        domain_settings=td,
        data_t0=td.t0,
        dt=td.dt,
        nperseg=meta["nperseg"],
        **p.waveform_kwargs(),
    )
    grid = p.checked_grid(wf)
    for key, value in p.metadata(grid).items():
        if meta[key] != value:
            raise ValueError(f"Dense cache has a different {key}")
    data = DataSection.model_validate(read_yaml(RUN2_YAML)["data"])
    orbit = orbits(mojito, src.orbit_span(), force_backend="cpu", **p.orbit_kwargs())
    weights, _ = p.noise_weights(grid, orbit, input_dt=src.dt)
    inner = make_inner(weights)
    shorter = brick_pixels(src, grid, data, 4)
    truth = brick_pixels(src, grid, data, 8)
    context_error = direct_control(inner, shorter, truth)["err"]
    if context_error > 1e-4:
        raise ValueError(
            f"Doubling the right filter context changed the weighted pixels by {context_error:g}"
        )
    record = dict(
        index=index,
        brick=meta["brick"],
        t0=grid.t0,
        segments=meta["segments"],
        template_backend=meta["backend"],
        filter_context_days=[4, 8],
        filter_context_error=context_error,
        dense_vs_brick=versus_brick(dense, truth, weights),
    )
    if direct_dir:
        direct = np.load(direct_dir / f"direct{index}-reference.npy", allow_pickle=False)
        if direct.shape != truth.shape:
            raise ValueError("Direct template and source brick shapes differ")
        record["direct_vs_brick"] = versus_brick(direct, truth, weights)
        record["direct_vs_dense"] = direct_control(inner, direct, dense)
    if response_td is not None:
        # emri_response_parity saves both independently projected XYZ series
        # on this source's detector samples, before the analysis window.
        pair = np.load(response_td, mmap_mode="r", allow_pickle=False)
        if pair.shape != (2, 3, len(grid.start), grid.nperseg):
            raise ValueError(f"Unexpected response-pair shape {pair.shape}")
        for channels, name in zip(pair, ("onfly", "windowed_pyresponse"), strict=True):
            pixels = grid.transform(channels)
            record[f"{name}_vs_brick"] = versus_brick(pixels, truth, weights)
            record[f"{name}_vs_dense"] = direct_control(inner, pixels, dense)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mojito", default=os.environ.get("MOJITO_DATA_PATH"))
    parser.add_argument("--indices", nargs="+", type=int, choices=range(8), default=range(8))
    parser.add_argument(
        "--cache-dir", type=Path, required=True, help="contains dense0.npz … dense7.npz"
    )
    parser.add_argument(
        "--direct-dir", type=Path, help="optional zero-offset direct waveform pixels"
    )
    parser.add_argument(
        "--response-td", type=Path,
        help="paired time series from emri_response_parity.py --td for one source",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not args.mojito:
        parser.error("Supply --mojito or set MOJITO_DATA_PATH")
    if args.response_td is not None and len(args.indices) != 1:
        parser.error("--response-td requires exactly one --indices entry")
    with args.out.open("x") as stream:
        for i in args.indices:
            result = compare_source(i, args.cache_dir, args.mojito, args.direct_dir, args.response_td)
            print(json.dumps(result, allow_nan=False), file=stream, flush=True)


if __name__ == "__main__":
    main()

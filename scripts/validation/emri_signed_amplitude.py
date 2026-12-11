"""Measure the public direct signed-amplitude waveform against independent production pixels."""

import argparse
import gc
import hashlib
import json
import os
from importlib.util import find_spec
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np

import emri_run2_sweep as sweep
from emri_direct_control import direct_control

HERE = Path(__file__).resolve().parent


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest()


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def catalogue(args):
    args.phase, args.coverage = "compare", "pilot"
    src, wf, grid, rows, kw, sync, meta = sweep.prepare(args)
    cache = args.cache_dir / f"dense{src.index}.npz"
    with np.load(cache, allow_pickle=False) as data:
        if json.loads(data["setup"].item()) != json.loads(json.dumps(meta)):
            raise ValueError("Physical parameters or grid differ from the dense cache")
        targets = [data[f"row{i}"] for i in range(len(rows))]
    scales = [r[1] for r in rows]
    if scales != [0, 1, 10]:
        raise ValueError("Expected both archived scales")
    hist = records(HERE / f"emri_run2_results/compare{src.index}.jsonl")
    modes = [r["modes"] for r in hist if r["kind"] == "baseline"]
    for i, scale in enumerate(scales[1:], 1):
        mixed = records(HERE / f"emri_response_results/mixed{src.index}_s{scale}.jsonl")[0]
        if (
            mixed["config"]["rows"] != meta["rows"]
            or not mixed["mode_sets_equal"]
            or sorted(modes[i]) != sorted(mixed["production_duration_selection"])
        ):
            raise ValueError("Dense production and the pinned FEW lists differ")
    archived = next(
        r
        for r in records(HERE / f"emri_response_results/after{src.index}.jsonl")
        if r["kind"] == "direct" and r["polarization_fallback"]
    )
    preset = sweep.load_stft_preset("run2")
    weights, _ = preset.noise_weights(grid, wf.orbits, input_dt=src.dt)
    dense_times = [
        r["call_s"]
        for r in records(HERE / f"emri_run2_results/dense{src.index}.jsonl")
        if r["kind"] == "dense"
    ]
    return wf, grid, [r[2] for r in rows], kw, sync, targets, weights, modes, archived, dense_times


def plunge(args):
    import compare_sparse_stft_vs_dense as cmp
    from lisatools.reftemplate import segment_grid
    from lisatools.sources.emri.reftemplate import _ReferenceModeTracks

    p = cmp.PRESETS["plunging"]
    t0, dt = 2e7, 10.0
    n = round(p["days"] * sweep.h.DAY / dt)
    theta = [{**cmp.PARAM_DEFAULTS, **p}[k] for k in cmp.PARAM_NAMES]
    wf = sweep.h.emri_waveform("sparse", t0, dt, n)
    grid = segment_grid(wf)
    kw = dict(mode_selection_threshold=1e-3)
    modes = _ReferenceModeTracks(wf)._modes_of(theta, kw)
    dense_file = args.scratch / "plunge-dense.npy"
    dense_time = None
    if args.phase_name == "baseline":
        dense_wf = sweep.h.emri_waveform("dense", t0, dt, n)
        start = perf_counter()
        dense_out = dense_wf(*theta, mode_selection=modes)
        dense_time = perf_counter() - start
        target = sweep.h.on_grid(dense_out, grid)
        with dense_file.open("xb") as f:
            np.save(f, target, allow_pickle=False)
    else:
        target = np.load(dense_file, allow_pickle=False)
    weights = sweep.h.pixel_weights("emri", grid)[:, :, None, :]
    return wf, grid, [theta], kw, lambda *a: None, [target], weights, [modes], None, [dense_time]


def measure(args, emit):
    from lisatools import stft_tracks
    from lisatools.sources.emri import sparse_tracks, waveform

    is_plunge = args.index == "plunge"
    linear = args.phase_name == "moment"
    # The two existing factories import this public constructor locally and pass the
    # constant-amplitude setting of their receipts explicitly. Force the variant's setting
    # at construction (over theirs) and retain every other archived factory setting.
    factory = waveform.EMRISparseSTFTWaveform

    def construct(*a, **k):
        return factory(*a, **{**k, "linear_envelope": linear})

    with patch.object(waveform, "EMRISparseSTFTWaveform", construct):
        wf, grid, thetas, kw, sync, targets, weights, modes, archived, dense_times = (
            plunge(args) if is_plunge else catalogue(args)
        )
    wf.cubic_tol = 0.03
    response, acc = wf._sparse_setup()
    if acc.linear_envelope != linear or not wf.fallback_via_polarizations or wf.n_side != 30:
        raise ValueError("Wrong public projector or fallback settings")
    original_holder = response.few_holder
    native = acc._fresnel
    observed_modes, ends, moments = [], [], []

    def holder(*a, **k):
        h = original_holder(*a, **k)
        observed_modes.append(np.column_stack([h.ls, h.ms, h.ks, h.ns]).tolist())
        ends.append(float(response.t_start + h.t_arr[-1]))
        return h

    class NativeCall:
        """Observe the final CPU binding arguments and forward them unmodified."""

        def sum_tracks(self, *args):
            derivative = args[14]
            absolute = len(args) == 16 and args[15] is True
            if absolute != linear or bool(derivative.size) != linear:
                raise ValueError("Unexpected amplitude arguments at the native binding")
            # The binding packs (component, channel, segment) into flat arrays.
            # Count nonzero absolute slopes on bands that actually intersect the
            # output crop, using the native midpoint and nearest-bin convention.
            if absolute:
                _, _, nch, nt, nf, fmin, _, nc, _, widths, _, _, freq, _, slope, _ = args
                d = slope.reshape(nc, nch, nt)
                width = widths.reshape(nc, 1, nt)
                centre = np.floor((np.abs(freq.reshape(d.shape)) - fmin) / acc.df + 0.5)
                active = (width >= 0) & (centre + width >= 0) & (centre - width < nf)
                if not np.isfinite(d[active]).all():
                    raise ValueError("Nonfinite absolute derivatives inside a projected band")
                moments.append(int(np.count_nonzero(active & (d != 0))))
            else:
                moments.append(0)
            return native.sum_tracks(*args)

    def evaluate(theta, expected, options):
        observed_modes.clear()
        ends.clear()
        moments.clear()
        with (
            patch.object(response, "few_holder", holder),
            patch.object(acc, "_fresnel", NativeCall()),
        ):
            out, seconds = sweep.evaluate(wf, theta, grid, sync, **options)
        if observed_modes != [np.asarray(modes[i]).tolist() for i in expected]:
            raise ValueError("The actual FEW mode order changed")
        if len(moments) != 1 or (moments[0] > 0) != linear:
            raise ValueError(f"Unexpected active signed derivative count {moments}")
        return out, seconds, np.asarray(wf.last_segment_mode).copy(), moments[0]

    so = Path(find_spec("lisatools_backend_cpu.pycppdetector").origin)
    emit(
        dict(
            kind="setup",
            case=args.index,
            variant=args.phase_name,
            revision=args.revision,
            extension_sha256=hashlib.sha256(so.read_bytes()).hexdigest(),
            waveform_sha256=hashlib.sha256(Path(waveform.__file__).read_bytes()).hexdigest(),
            projector_sha256=hashlib.sha256(Path(stft_tracks.__file__).read_bytes()).hexdigest(),
            tracks_sha256=hashlib.sha256(Path(sparse_tracks.__file__).read_bytes()).hexdigest(),
            implementation=acc.implementation,
            n_side=wf.n_side,
            cubic_tol=wf.cubic_tol,
            dt=grid.dt,
            start=grid.t0,
            segments=len(grid.start),
            bins=grid.num_freqs,
            bin_lo=grid.bin_lo,
            segment_duration=grid.duration,
        )
    )
    inner = sweep.h.make_inner(weights)
    singles = []
    for i, (theta, target, selection) in enumerate(zip(thetas, targets, modes, strict=True)):
        out, seconds, mode, count = evaluate(theta, [i], dict(kw, mode_selection=selection))
        px = out[0][0]
        metric = direct_control(inner, px, target)
        routes = sweep.counts(mode)
        if not routes[1] or not routes[2]:
            raise ValueError(f"Expected both track and exact segments: {routes}")
        plunge_control = {}
        if is_plunge:
            segment_times = grid.t0 + grid.start * grid.dt
            if not (segment_times[0] < ends[0] < segment_times[-1] and routes[0] > 0):
                raise ValueError(
                    f"Expected a physical plunge and zero tail: end={ends[0]}, routes={routes}"
                )
            edge = int(np.searchsorted(segment_times, ends[0], side="right") - 1)
            if mode[0, edge] != 2 or np.any(px[:, mode[0] == 0]):
                raise ValueError("The plunge segment or the zero tail took the wrong route")
            plunge_control = dict(
                plunge_segment=edge,
                plunge_segment_vs_dense=direct_control(
                    inner, px[:, edge : edge + 1], target[:, edge : edge + 1]
                ),
                zero_tail_dense_norm=direct_control(
                    inner, px[:, mode[0] == 0], target[:, mode[0] == 0]
                )["dense_norm"],
            )
        if archived and i == 0 and not linear:
            if routes != archived["counts"] or not np.isclose(
                metric["err"], archived["err"], rtol=2e-10, atol=1e-12
            ):
                raise ValueError(f"Historical reference differs: {metric} vs {archived}")
        path = args.scratch / f"constant-{args.index}-{i}.npz"
        vs_constant = None
        if args.phase_name == "baseline":
            with path.open("xb") as f:
                np.savez(
                    f,
                    pixels=px,
                    mode=mode,
                    target=digest(target),
                    modes=digest(np.array(selection, dtype=np.int64)),
                )
        else:
            with np.load(path, allow_pickle=False) as data:
                old = data["pixels"]
                if (
                    str(data["target"]) != digest(target)
                    or str(data["modes"]) != digest(np.array(selection, dtype=np.int64))
                    or not np.array_equal(data["mode"], mode)
                ):
                    raise ValueError("Baseline inputs or segment routes changed")
                shared = mode[0] != 1
                if old[:, shared].tobytes() != px[:, shared].tobytes():
                    raise ValueError("Exact or zero pixels changed")
                vs_constant = direct_control(inner, px, old)
                if linear and vs_constant["err"] <= 0:
                    raise ValueError("The active physical moment produced no waveform change")
                if not linear and px.tobytes() != old.tobytes():
                    raise ValueError("The staged default differs from the frozen baseline")
        emit(
            dict(
                kind="single",
                scale=[0, 1, 10][i],
                call_s=seconds,
                theta=theta,
                **plunge_control,
                selected_modes=len(selection),
                modes_sha256=digest(np.array(selection, dtype=np.int64)),
                routes=routes,
                mode_sha256=digest(mode),
                active_nonzero_derivatives=count,
                trajectory_end=ends[0],
                exact_days=np.flatnonzero(mode[0] == 2).tolist(),
                zero_days=np.flatnonzero(mode[0] == 0).tolist(),
                dense_call_s=dense_times[i],
                full_grid=metric,
                vs_constant=vs_constant,
                dense_sha256=digest(target),
                pixels_sha256=digest(px),
            )
        )
        singles.append((out, mode))
    order = [2, 0, 1] if not is_plunge else [0, 0]
    batch, seconds, batch_mode, count = evaluate(
        np.asarray([thetas[i] for i in order]).T, order, kw
    )
    if not all(
        sweep.equal_fields(batch, j, singles[i][0])
        and np.array_equal(batch_mode[j], singles[i][1][0])
        for j, i in enumerate(order)
    ):
        raise ValueError("Reordered public batch disagrees with pinned singletons")
    emit(
        dict(
            kind="batch",
            order=order,
            call_s=seconds,
            active_nonzero_derivatives=count,
            all_fields_and_routes_bitwise=True,
        )
    )
    emit(dict(kind="complete"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index", required=True, choices=["plunge", *map(str, range(8))])
    p.add_argument(
        "--phase-name", choices=["baseline", "constant", "moment", "staged"], required=True
    )
    p.add_argument("--backend", choices=["cpu"], default="cpu")
    p.add_argument("--cache-dir", type=Path, required=True)
    p.add_argument("--scratch", type=Path, required=True)
    p.add_argument("--revision", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--mojito", default=os.environ.get("MOJITO_DATA_PATH"))
    args = p.parse_args()
    args.index = args.index if args.index == "plunge" else int(args.index)
    with args.out.open("x") as stream:
        variants = ("constant", "moment") if args.phase_name == "staged" else (args.phase_name,)
        for args.phase_name in variants:
            measure(args, lambda r: print(json.dumps(r, allow_nan=False), file=stream, flush=True))
            gc.collect()

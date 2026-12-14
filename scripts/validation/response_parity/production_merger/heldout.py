"""Measure held-out MBHB proposals against one independent original waveform per draw.

The default evaluates bounded-merger native Hermite corrections on full, stride-2,
and keep-7-of-8 grids. Each fresh process handles a single Run 2 catalogue source.
"""

import argparse
from contextlib import contextmanager
from hashlib import file_digest, sha256
from importlib.util import find_spec
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

VALIDATION = Path(__file__).resolve().parents[2]
ROOT = VALIDATION.parents[1]
sys.path.insert(0, str(VALIDATION))
import mbh_knot_timing as timing
import mbh_native_hermite as H
from mbh_knot_sweep import norm, normalized_mismatch, squared_norm

POLICIES = (("full", 1, 1), ("stride2", 2, 1), ("keep7of8", 8, 7))
SEED = 20261210
BUDGET = 0.1


def heldout(src, sigma, row, count):
    names = H.h.MBH_NAMES
    context = SimpleNamespace(theta0=src.theta, names=names, scan=names)
    rng = np.random.default_rng(np.random.SeedSequence([SEED, row]))
    trials = H.h.make_trials(context, sigma, (1, 10), count, rng)
    return [(label, scale, theta) for label, scale, theta in trials if label.startswith("random ")]


def array_key(value):
    a = value.get() if hasattr(value, "get") else np.asarray(value)
    return a.dtype.str, a.shape, a.tobytes()


@contextmanager
def shared_waveform(waveform):
    """Memoize the original public waveform for one exact argument tuple at a time."""
    original = type(waveform).__call__
    key, result = None, None
    stats = dict(evaluations=0, hits=0)

    def evaluate(instance, *params, **kwargs):
        nonlocal key, result
        if instance is not waveform:
            return original(instance, *params, **kwargs)
        request = (
            tuple(map(array_key, params)),
            tuple((k, array_key(v)) for k, v in sorted(kwargs.items())),
        )
        if request != key:
            result = tuple(a.copy() for a in original(instance, *params, **kwargs))
            key = request
            stats["evaluations"] += 1
        else:
            stats["hits"] += 1
        return result

    with patch.object(type(waveform), "__call__", evaluate):
        yield stats


@contextmanager
def fitted_counts(adapter):
    """Count the detector times in actual fitted rows, excluding the two synthetic anchors."""
    fit = adapter._row
    counts = []

    def observe(*args, **kwargs):
        row = fit(*args, **kwargs)
        counts.append(int(row.x.size) - 2)
        return row

    with patch.object(adapter, "_row", observe):
        yield counts


def digest(a):
    return sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest()


def source_digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def run(args, emit, *, waveform_control=None):
    xp, sync, backend = timing.runtime(args.backend)

    from lisatools.reftemplate import NativeKnotGrid
    from lisatools.sources.bbh.reftemplate import mbh_heterodyned_template

    if Path(backend["lisatools_path"]).resolve().parent != ROOT / "src/lisatools":
        raise RuntimeError("The imported LAT package and held-out driver must share a checkout")
    src = H.ms.load_source(args.mojito, "mbh", args.index)
    wf, inner, settings = timing.prepare(args, src, xp)
    table, sigma = H.archived_steps(f"S2_mbh{args.index}")
    trials = heldout(src, sigma, args.index, args.draws)
    core = [("reference", 0, src.theta), *trials]
    params = [tuple(xp.asarray([v], dtype=xp.float64) for v in theta) for _, _, theta in core]
    archive = Path(__file__).with_name(f"row-{args.index:02d}.jsonl")
    control = [json.loads(line) for line in archive.read_text().splitlines()]
    receipt = next(r for r in control if r["kind"] == "comparison" and r["scale"] == 0)
    if json.loads(json.dumps(settings["noise"])) != control[0]["noise"]:
        raise ValueError("Held-out and archived reference weights use different settings")
    reference_hash = receipt["candidate_sha256"]
    controls = {}
    if waveform_control is not None:
        wf, controls = waveform_control(wf, src, core, inner, control, settings)
        reference_hash = controls["independent_local_reference_sha256"]
        settings = {**settings, "response_epoch": wf.response_epoch}
    paths = [
        "src/lisatools/sources/bbh/reftemplate.py",
        "src/lisatools/sources/bbh/native_heterodyne.py",
        "src/lisatools/sources/bbh/waveform.py",
        "src/lisatools/sources/bbh/merger_response.py",
        "src/lisatools/sources/waveformbase.py",
        "src/lisatools/response/ragged_tdi.py",
        "src/lisatools/response/tdionfly.py",
        "src/lisatools/reftemplate/marching.py",
        "scripts/validation/mbh_knot_timing.py",
        "scripts/validation/heterodyned_templates.py",
    ]
    paths.extend(
        ["src/lisatools/jax/reftemplate/native.py", "src/lisatools/jax/reftemplate/mbh.py"]
    )
    binary_name = f"lisatools_backend_{args.backend}.pycppdetector"
    spec = find_spec(binary_name)
    emit(
        dict(
            kind="setup",
            row=args.index,
            head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            source_sha256={p: source_digest(ROOT / p) for p in paths},
            driver_sha256=source_digest(Path(__file__)),
            binary_sha256=source_digest(Path(spec.origin)) if spec else None,
            backend=backend,
            settings=settings,
            seed=SEED,
            draws_per_scale=args.draws,
            proposal_names=src.names,
            reference_params=list(map(float, src.theta)),
            step_table=table,
            step_table_sha256=source_digest(ROOT / table),
            sigma=sigma,
            heldout=[dict(label=k, scale=s, theta=t) for k, s, t in trials],
            correction_backend=args.correction_backend,
            paired_jax=args.paired_jax,
            budget=BUDGET,
            edge_seconds=3600,
            reference_sha256=reference_hash,
            archive_sha256=source_digest(archive),
            **({"clock_control": controls} if controls else {}),
        )
    )
    adapters = {}
    for name, stride, keep in POLICIES:
        selector = None if stride == 1 else NativeKnotGrid(stride, edge_seconds=3600, keep=keep)
        implementations = (
            [args.correction_backend, "jax"] if args.paired_jax else [args.correction_backend]
        )
        for impl in implementations:
            key = name if impl == args.correction_backend else "jax_" + name
            adapters[key] = mbh_heterodyned_template(
                wf, method="native_hermite", correction_backend=impl, response_grid=selector
            )
            if controls:
                fits = (adapters[key].waveform, adapters[key]._full_reference_waveform)
                for fit in fits:
                    if fit is not None and fit.response_epoch != wf.response_epoch:
                        raise ValueError(f"{key}: correction or full reference lost its fixed epoch")
    # This independent entry point always calls the original waveform with its full node grid.
    oracle = adapters["full"].fallback
    outcomes = {p: dict(accepted=0, fallback=0, accepted_over_budget=0) for p in adapters}
    with shared_waveform(wf) as calls:
        for i, (label, scale, _) in enumerate(core):
            p = params[i]
            start = perf_counter()
            result = oracle(*p)
            sync(result)
            gold = timing.host_fields(result, 1, xp)
            oracle_s = perf_counter() - start
            pixels = gold[0][0]
            power = squared_norm(inner, pixels)
            pixel_hash = digest(pixels)
            if calls["evaluations"] != i + 1:
                raise RuntimeError("Unexpected number of original waveform evaluations")
            emit(
                dict(
                    kind="oracle",
                    label=label,
                    scale=scale,
                    pixel_sha256=pixel_hash,
                    weighted_norm=float(np.sqrt(power)),
                    elapsed_s=oracle_s,
                )
            )
            if (
                i == 0
                and args.merger_response == "production"
                and xp is np
                and pixel_hash != reference_hash
            ):
                raise ValueError(
                    "Original bounded reference differs from the archived physical pixels"
                )

            full = previous = None
            previous_reason = None
            for name, adapter in adapters.items():
                with fitted_counts(adapter) as knots:
                    if i == 0:
                        adapter.set_reference(*p)
                        sync()
                        if len(knots) != 1:
                            raise ValueError(f"{name}: expected one correction reference fit")
                        knots.clear()
                    start = perf_counter()
                    result = adapter(*p)
                    sync(result)
                    elapsed = perf_counter() - start
                fields = timing.host_fields(result, 1, xp)
                reason = timing.routes(adapter, 1)[0]
                accepted = reason == "heterodyned"
                labels_ok = all(
                    timing.same_bits(a, b) for a, b in zip(fields[1:], gold[1:], strict=True)
                )
                exact = timing.same_bits(fields[0], gold[0])
                if not labels_ok or (i == 0 or not accepted) and not exact:
                    raise RuntimeError(
                        f"{name} {label} {scale}: output identity failure ({reason})"
                    )
                candidate = fields[0][0]
                if not np.isfinite(candidate).all() or len(knots) > 1 or (accepted and not knots):
                    raise RuntimeError(f"{name}: nonfinite pixels or missing correction fit")
                diff = candidate - pixels
                err = norm(inner, diff)
                if name == "full":
                    full = candidate
                paired = name.startswith("jax_")
                if paired and previous_reason != reason:
                    raise RuntimeError(f"Native and JAX routing differ on {name}, {label}, {scale}")
                if i:
                    counts = outcomes[name]
                    counts["accepted" if accepted else "fallback"] += 1
                    counts["accepted_over_budget"] += int(accepted and err > BUDGET)
                emit(
                    dict(
                        kind="correction",
                        policy=name,
                        label=label,
                        scale=scale,
                        reason=reason,
                        selected_knots=knots[0] if knots else None,
                        accepted=accepted,
                        weighted_error=err,
                        error_vs_full_hermite=norm(inner, candidate - full),
                        paired_jax_error=norm(inner, candidate - previous) if paired else None,
                        mismatch=normalized_mismatch(inner, candidate, pixels, diff, err, power),
                        labels_equal=labels_ok,
                        pixels_equal=exact,
                        over_budget=accepted and err > BUDGET,
                        exact_phase_samples=int(adapter.last_exact_phase_samples[0]),
                        elapsed_s=elapsed,
                    )
                )
                if not paired:
                    previous, previous_reason = candidate, reason
            if calls["evaluations"] != i + 1:
                raise RuntimeError("A correction used a different original waveform input")
    for counts in outcomes.values():
        counts["fallback_fraction"] = counts["fallback"] / len(trials)
    emit(
        dict(
            kind="complete",
            row=args.index,
            physical_proposals=len(trials),
            outcomes=outcomes,
            original_waveform_evaluations=calls["evaluations"],
            original_waveform_cache_hits=calls["hits"],
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=int, required=True, choices=range(20))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--backend", default="cpu", choices=("cpu", "cuda12x", "cuda13x"))
    parser.add_argument(
        "--correction-backend", default="native", choices=("native", "array", "jax")
    )
    parser.add_argument("--merger-response", default="production", choices=("production", "onfly"))
    parser.add_argument(
        "--paired-jax",
        action="store_true",
        help="Also score JAX for each policy against the same physical oracle and corresponding native output.",
    )
    parser.add_argument("--draws", type=int, default=2)
    parser.add_argument("--mojito", default=os.environ.get("MOJITO_DATA_PATH"))
    args = parser.parse_args()
    args.stage, args.stft_preset = "production", "run2"
    if args.paired_jax and args.correction_backend != "native":
        parser.error("--paired-jax compares against --correction-backend native")
    if args.draws < 1:
        parser.error("--draws must be positive")
    with args.out.open("x") as stream:

        def emit(row):
            print(json.dumps(row, default=H.json_scalar, allow_nan=False), file=stream, flush=True)

        run(args, emit)

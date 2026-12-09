"""Mojito single-source correction parity on the Run 2 XYZ grid.

Run once per source class and device, serially, against one build exposing all
three correction backends. Output JSONL is flushed after each comparison.
"""

import argparse
from functools import partial
import gc
import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np

import emri_run2_sweep as emri
from emri_direct_control import direct_control
import mbh_knot_timing as mbh


def emri_fixture(args, xp):
    from lisatools.sources.emri.reftemplate import emri_heterodyned_template

    args.index, args.phase, args.coverage = 0, "compare", "pilot"
    src, wf, grid, rows, kw, _, meta = emri.prepare(args)
    if wf.xp is not xp:
        raise ValueError("FEW and the requested runtime must use the same device")
    preset = emri.load_stft_preset("run2")
    orbit = (
        wf.orbits
        if xp is np
        else emri.ms.orbits(
            args.mojito, src.orbit_span(), force_backend="cpu", **preset.orbit_kwargs()
        )
    )
    weights, noise = preset.noise_weights(grid, orbit, input_dt=src.dt)
    assert rows[1][:2] == ("random 0", 1)
    factory = partial(
        emri_heterodyned_template,
        wf,
        tail=64800.0,
        n_side=60,
        pin_fallback_modes=True,
        precision="single",
    )
    return (
        factory,
        emri.h.make_inner(weights),
        (src.theta, rows[1][2]),
        kw,
        dict(index=src.index, noise=noise, step_table=meta["step_table"], **preset.metadata(grid)),
    )


def mbhb_fixture(args, xp):
    from lisatools.reftemplate import NativeKnotGrid
    from lisatools.sources.bbh.reftemplate import mbh_heterodyned_template

    args.stage, args.stft_preset = "S4", "run2"
    ms = mbh.H.ms
    day = ms.DAY
    merger = ms.catalogue(args.mojito, "mbh")[18]["t_merge"]
    window = ((int(merger // day) - 1) * day, 3 * day)
    src = ms.load_source(args.mojito, "mbh", 18, window=window)
    wf, inner, meta = mbh.prepare(args, src, xp)
    table, sigma = mbh.H.archived_steps("S4_mbh18")
    [(_, _, mixed)] = mbh.H.selected_trials(src.theta, sigma, ["random 0"], [1])
    mixed = list(mixed)
    mixed[-1] += 30.0  # Move both sampled edges while retaining common native support.
    factory = partial(
        mbh_heterodyned_template,
        wf,
        method="native_hermite",
        response_grid=NativeKnotGrid(4, keep=3),
    )
    return (
        factory,
        inner,
        (src.theta, mixed),
        {},
        dict(
            index=18,
            stage="S4",
            step_table=table,
            extra_merger_shift_s=30.0,
            stride=4,
            keep=3,
            window_from_file_s=window,
            **meta,
        ),
    )


def support(ref, prop):
    lo, hi = max(ref.first, prop.first), min(ref.stop, prop.stop)
    n = max(0, hi - lo)
    same = 0
    if n:
        rt = ref.times[lo - ref.first : hi - ref.first]
        pt = prop.times[lo - prop.first : hi - prop.first]
        same = int((rt == pt).sum())
    return dict(
        reference_only=ref.stop - ref.first - n,
        proposal_only=prop.stop - prop.first - n,
        common_clock=same,
        unequal_clock=n - same,
    )


def compare(inner, fields, other):
    bits = [mbh.same_bits(a, b) for a, b in zip(fields, other, strict=True)]
    if not all(bits[1:]):
        raise ValueError(f"Different frequency/time labels: {fields[1:]}, {other[1:]}")
    a, b = fields[0][0], other[0][0]
    return dict(
        equal_fields=bits, max_abs=float(np.max(np.abs(a - b))), **direct_control(inner, a, b)
    )


def measure(model, theta, grid, sync, kw, *, observe_edges):
    """Capture native support from the real fit before the generator releases it."""
    edges = {}
    if observe_edges:
        make_row = model._row
        ref = model._reference[0]

        def row(*args):
            proposal = make_row(*args)
            edges.update(support(ref, proposal))
            return proposal

        with patch.object(model, "_row", row):
            out, _ = emri.evaluate(model, theta, grid, sync, **kw)
    else:
        out, _ = emri.evaluate(model, theta, grid, sync, **kw)
    return out, edges


def run(args, emit):
    xp, sync, runtime = mbh.runtime(args.backend)
    runtime.pop("lisatools_path", None)
    is_emri = args.source == "emri"
    fixture = emri_fixture if is_emri else mbhb_fixture
    factory, inner, theta, kw, meta = fixture(args, xp)
    emit(
        dict(
            kind="setup", source=args.source, reference=theta[0], mixed=theta[1], **meta, **runtime
        )
    )
    baseline = {}
    ok = True
    identical_repeats = identical_references = 0
    for impl in ("array", "native", "jax"):
        model = factory(correction_backend=impl)
        if is_emri:
            model.correction.max_elements = 1 << 20
        model.set_reference(*theta[0], **kw)
        correction = model.correction if is_emri else model
        details = dict(
            correction_class=f"{type(correction).__module__}.{type(correction).__name__}"
        )
        segment_mode = None
        if is_emri:
            segment_mode = emri.host(correction.segment_mode)
            counts = emri.counts(segment_mode)
            details.update(segment_counts=counts, reference_modes=model.tracks_of.modes)
            ok &= min(counts[1:3]) > 0
            grid = correction.grid
        else:
            ref = model._reference[0]
            grid = model.grid
            details.update(
                mode_ids=ref.mode_ids, knots=len(ref.x), full_knots=len(ref.full_reference[0].x)
            )
            ok &= details["knots"] < details["full_knots"]
            del ref
        emit(dict(kind="method", implementation=impl, **details))
        for i, label in enumerate(("reference", "mixed")):
            out, edges = measure(model, theta[i], grid, sync, kw, observe_edges=not is_emri)
            reason = mbh.routes(model, 1)[0]
            drift = float(model.last_drift[0])
            guarded = None if is_emri else int(model.last_exact_phase_samples[0])
            repeat, _ = emri.evaluate(model, theta[i], grid, sync, **kw)
            same = compare(inner, out, repeat)
            ok &= reason == mbh.routes(model, 1)[0] == "heterodyned" and all(same["equal_fields"])
            identical_repeats += all(same["equal_fields"])
            fallback, _ = emri.evaluate(model.fallback, theta[i], grid, sync, **kw)
            full = compare(inner, out, fallback)
            if i == 0:
                ok &= all(full["equal_fields"])
                identical_references += all(full["equal_fields"])
            elif not is_emri:
                ok &= min(edges[k] for k in ("reference_only", "proposal_only", "common_clock")) > 0
            if impl == "array":
                baseline[label] = out
            across = compare(inner, out, baseline[label])
            if segment_mode is not None:
                diff = np.abs(out[0][0] - baseline[label][0][0])
                across["exact_max_abs"] = float(diff[:, segment_mode == 2].max(initial=0.0))
            emit(
                dict(
                    kind="comparison",
                    implementation=impl,
                    proposal=label,
                    reason=reason,
                    drift=drift if np.isfinite(drift) else None,
                    guarded_mode_samples=guarded,
                    support=edges,
                    repeat=same,
                    fallback=full,
                    versus_array=across,
                )
            )
        del correction, model
        gc.collect()
    emit(
        dict(
            kind="complete",
            structural_parity=bool(ok),
            identical_repeats_of_six=identical_repeats,
            identical_reference_fallbacks_of_three=identical_references,
        )
    )
    if not ok:
        raise ValueError("Route, coverage or within-backend byte identity failed; see rows")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, choices=("emri", "mbhb"))
    parser.add_argument("--backend", default="cpu", choices=("cpu", "cuda12x", "cuda13x"))
    parser.add_argument("--mojito", default=os.environ.get("MOJITO_DATA_PATH"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not args.mojito:
        parser.error("Supply --mojito or MOJITO_DATA_PATH")
    with args.out.open("x") as f:

        def emit(row):
            print(json.dumps(row, allow_nan=False, default=lambda x: x.item()), file=f, flush=True)

        run(args, emit)


if __name__ == "__main__":
    main()

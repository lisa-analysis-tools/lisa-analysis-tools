"""Mojito single-source correction parity on the Run 2 XYZ grid.

Run once per source class and device, serially, against one build exposing all
three correction backends. Output JSONL is flushed after each comparison.
Each cross-backend residual must be below 1e-5 of the array proposal step plus
64 binary64 epsilons of the reference, both in the Run 2 norm and in maximum
absolute pixel amplitude. The same pixel test applies to EMRI exact segments.
These are implementation tolerances for the two fixtures.
For MBHB, --mbhb-grid full takes all intrinsic response knots. The default
intermediate grid keeps three knots out of four on the same physical proposal.
"""

import argparse
from functools import partial
import gc
from hashlib import sha256
from importlib.util import find_spec
import json
import os
from pathlib import Path
import subprocess
from unittest.mock import patch

import numpy as np

import emri_run2_sweep as emri
from emri_direct_control import direct_control
import mbh_knot_timing as mbh

STEP_RTOL = 1e-5
REFERENCE_RTOL = 64 * np.finfo(np.float64).eps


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
        reference_threshold_factor=1,  # its recorded results predate the 2026-12-17 margin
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
    policy = NativeKnotGrid(4, keep=3) if args.mbhb_grid == "intermediate" else None
    factory = partial(
        mbh_heterodyned_template,
        wf,
        method="native_hermite",
        response_grid=policy,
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
            mbhb_grid=args.mbhb_grid,
            stride=policy.stride if policy else 1,
            keep=policy.keep if policy else 1,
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


def parity_check(inner, residual, pixels, oracle, h0, mixed, exact):
    """Scale to the displacement on the tested grid, including a reference roundoff floor."""
    step = oracle - h0
    weighted_step = mbh.norm(inner, step)
    weighted_floor = REFERENCE_RTOL * mbh.norm(inner, h0)
    pixel_step = float(np.abs(step).max())
    pixel_floor = REFERENCE_RTOL * float(np.abs(h0).max())
    weighted_limit = weighted_floor + STEP_RTOL * weighted_step
    pixel_limit = pixel_floor + STEP_RTOL * pixel_step
    result = dict(
        weighted_step=weighted_step,
        max_pixel_step=pixel_step,
        weighted_limit=weighted_limit,
        pixel_limit=pixel_limit,
        weighted_ok=residual["err"] <= weighted_limit,
        pixel_ok=residual["max_abs"] <= pixel_limit,
        resolved_step=not mixed or (weighted_step > weighted_floor and pixel_step > pixel_floor),
    )
    if exact is not None:
        exact_limit = REFERENCE_RTOL * np.abs(h0[:, exact]).max(initial=0.0) + STEP_RTOL * np.abs(
            step[:, exact]
        ).max(initial=0.0)
        exact_error = float(np.abs(pixels[:, exact] - oracle[:, exact]).max(initial=0.0))
        result.update(
            exact_max_abs=exact_error,
            exact_pixel_limit=exact_limit,
            exact_pixel_ok=exact_error <= exact_limit,
        )
    return result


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
            kind="setup",
            source=args.source,
            reference=theta[0],
            mixed=theta[1],
            step_rtol=STEP_RTOL,
            reference_rtol=REFERENCE_RTOL,
            **meta,
            **runtime,
        )
    )
    baseline = {}
    ok = numerical_ok = True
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
            if impl == "array":
                array_mode = segment_mode.copy()
            details["segment_mode_matches_array"] = np.array_equal(segment_mode, array_mode)
            ok &= details["segment_mode_matches_array"]
            grid = correction.grid
        else:
            ref = model._reference[0]
            grid = model.grid
            thinned = ref.full_reference is not None
            details.update(
                mode_ids=ref.mode_ids,
                knots=len(ref.x),
                full_knots=len(ref.full_reference[0].x) if thinned else len(ref.x),
            )
            ok &= thinned == (args.mbhb_grid == "intermediate")
            if thinned:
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
            projection = direction_ok = None
            if i == 0:
                reference_fields = fallback
                reference, full_reference = out[0][0], fallback[0][0]
                ok &= all(full["equal_fields"])
                identical_references += all(full["equal_fields"])
            else:
                projection = float(inner(out[0][0] - reference, fallback[0][0] - full_reference))
                direction_ok = projection > 0
                ok &= direction_ok
                if not is_emri:
                    ok &= (
                        min(
                            edges.get(k, 0)
                            for k in ("reference_only", "proposal_only", "common_clock")
                        )
                        > 0
                    )
            if impl == "array":
                baseline[label] = out
            across = compare(inner, out, baseline[label])
            check = parity_check(
                inner,
                across,
                out[0][0],
                baseline[label][0][0],
                baseline["reference"][0][0],
                bool(i),
                array_mode == 2 if is_emri else None,
            )
            numerical_ok &= all(check[k] for k in ("resolved_step", "weighted_ok", "pixel_ok"))
            numerical_ok &= check.get("exact_pixel_ok", True)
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
                    **(
                        {"within_physical_budget": full["err"] <= 0.1}
                        if not is_emri and reason == "heterodyned"
                        else {}
                    ),
                    versus_array=across,
                    step_inner_with_fallback=projection,
                    step_direction_ok=direction_ok,
                    parity_check=check,
                )
            )
        if is_emri and impl == "jax":
            # The exact-segment reference discrepancy occurred intermittently.
            # Revisit the reference after the mixed row with the original FEW holder.
            for attempt in range(1, 6):
                result, _ = emri.evaluate(model, theta[0], grid, sync, **kw)
                check = compare(inner, result, reference_fields)
                reason = mbh.routes(model, 1)[0]
                ok &= all(check["equal_fields"]) and reason == "heterodyned"
                emit(
                    dict(
                        kind="reference_recheck",
                        implementation=impl,
                        attempt=attempt,
                        reason=reason,
                        fallback=check,
                    )
                )
        del correction, model
        gc.collect()
    emit(
        dict(
            kind="complete",
            structural_parity=bool(ok),
            numerical_parity=bool(numerical_ok),
            identical_repeats_of_six=identical_repeats,
            identical_reference_fallbacks_of_three=identical_references,
        )
    )
    if not (ok and numerical_ok):
        raise ValueError("Correction parity failed; see comparison and complete records")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, choices=("emri", "mbhb"))
    parser.add_argument("--mbhb-grid", choices=("intermediate", "full"), default="intermediate")
    parser.add_argument("--backend", default="cpu", choices=("cpu", "cuda12x", "cuda13x"))
    parser.add_argument("--mojito", default=os.environ.get("MOJITO_DATA_PATH"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.source != "mbhb" and args.mbhb_grid == "full":
        parser.error("--mbhb-grid full needs --source mbhb")
    if not args.mojito:
        parser.error("Supply --mojito or MOJITO_DATA_PATH")
    with args.out.open("x") as f:
        last = {}

        def emit(row):
            print(json.dumps(row, allow_nan=False, default=lambda x: x.item()), file=f, flush=True)
            last.clear()
            last.update({k: row[k] for k in ("kind", "implementation", "proposal") if k in row})

        try:
            module = f"lisatools_backend_{args.backend}.pycppdetector"
            spec = find_spec(module)
            if spec is None or spec.origin is None:
                raise RuntimeError(f"Missing native extension {module}")
            head = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, text=True
            ).strip()
            emit(
                dict(
                    kind="build",
                    git_head=head,
                    module=module,
                    binary_sha256=sha256(Path(spec.origin).read_bytes()).hexdigest(),
                )
            )
            run(args, emit)
        except (Exception, SystemExit) as exc:
            if last.get("kind") != "complete":
                emit(dict(kind="failure", after=last.copy(), error=f"{type(exc).__name__}: {exc}"))
            raise


if __name__ == "__main__":
    main()

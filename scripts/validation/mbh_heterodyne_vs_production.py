"""Compare public MBHB templates at a fixed Run 2 reference and archived mixed proposals.

The production-anchored result is a diagnostic: retain the production reference
and add the change predicted by the heterodyne. Each generator uses its own
support, including samples that appear or disappear at a proposal.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from correction_backend_results.mbhb19_response_baseline import prepare
from mbh_native_hermite import archived_steps, selected_trials
from mbh_response_parity import comparison, evaluate
from lisatools.sources.bbh.reftemplate import mbh_heterodyned_template
from lisatools.response import tdionfly
from lisatools.sources import waveformbase
from lisatools.sources.bbh import native_heterodyne, reftemplate, waveform


def metrics(reference, proposal, weights):
    values = comparison(reference, proposal, weights)
    return {k: values[k] for k in ("weighted_error", "mismatch", "relative_error")}


def response_controls(production, onfly, theta, runtime, grid):
    """Keep the modes fixed while changing the projection and output interpolation."""
    from response_parity.mbhb_interior import direct, polarizations, spectra

    args = tuple(np.asarray([v]) for v in theta)
    modes = onfly.get_amp_phase(*args, **runtime)
    t, _, _, pad = production.wave_gen_batch(*args, **runtime)
    hp, hx = polarizations(modes, t[0], float(theta[7]))
    py = spectra(grid, *production._apply_response(t, hp, hx, *args[-3:], num_pad=pad))
    raw, _ = direct(onfly, args, modes, grid)
    return py, raw


def measure(record, index, methods, emit, *, controls_at_samples=False):
    src, production, onfly, grid, weights, runtime, setup, _ = prepare(
        record, index, production_buffer=True
    )
    table, steps = archived_steps(f"S2_mbh{index}")
    modules = (tdionfly, waveformbase, waveform, reftemplate, native_heterodyne)
    emit(
        dict(
            setup,
            step_table=table,
            directions="S2 random 0, scales 1 and 10, seed 1",
            source_sha256={
                m.__name__: sha256(Path(m.__file__).read_bytes()).hexdigest() for m in modules
            },
        )
    )
    a0, _ = evaluate(production, src.theta, runtime, grid)
    b0, _ = evaluate(onfly, src.theta, runtime, grid)
    if controls_at_samples:
        p0, r0 = response_controls(production, onfly, src.theta, runtime, grid)
        emit(
            dict(
                kind="response_control",
                scale=0,
                intrinsic=metrics(a0, p0, weights),
                projection=metrics(p0, r0, weights),
                output_fit=metrics(r0, b0, weights),
            )
        )
    proposals = selected_trials(src.theta, steps, ["random 0"], [1, 10])
    controls = []
    for label, scale, theta in proposals:
        a, _ = evaluate(production, theta, runtime, grid)
        b, _ = evaluate(onfly, theta, runtime, grid)
        controls.append((label, scale, theta, a, b))
        if controls_at_samples:
            p, r = response_controls(production, onfly, theta, runtime, grid)
            emit(
                dict(
                    kind="response_control",
                    scale=scale,
                    intrinsic=metrics(a, p, weights),
                    projection=metrics(p, r, weights),
                    output_fit=metrics(r, b, weights),
                    intrinsic_change=metrics(a - a0, p - p0, weights),
                    projection_change=metrics(p - p0, r - r0, weights),
                    output_fit_change=metrics(r - r0, b - b0, weights),
                )
            )
        emit(
            dict(
                kind="baseline",
                scale=scale,
                direction=label,
                onfly_vs_production=metrics(a, b, weights),
                baseline_change=metrics(a - a0, b - b0, weights),
            )
        )

    for method in methods:
        template = mbh_heterodyned_template(onfly, method=method)
        template.set_reference(*(np.asarray([v]) for v in src.theta), **runtime)
        href, _ = evaluate(template, src.theta, runtime, grid)
        emit(
            dict(
                kind="reference",
                method=method,
                equals_onfly=bool(np.array_equal(href, b0)),
                route=str(template.last_reason[0]),
                vs_onfly=metrics(b0, href, weights),
                vs_production=metrics(a0, href, weights),
            )
        )
        for label, scale, theta, a, b in controls:
            h, _ = evaluate(template, theta, runtime, grid)
            emit(
                dict(
                    kind="proposal",
                    method=method,
                    scale=scale,
                    direction=label,
                    route=str(template.last_reason[0]),
                    vs_onfly=metrics(b, h, weights),
                    vs_production=metrics(a, h, weights),
                    production_anchored=metrics(a, a0 + (h - href), weights),
                )
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", required=True, type=int, choices=range(20))
    parser.add_argument("--direct-record", required=True, type=Path)
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=("native_hermite", "sparse"),
        default=("native_hermite", "sparse"),
    )
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--response-controls",
        action="store_true",
        help="Also project the same intrinsic modes through both responses.",
    )
    args = parser.parse_args()
    with args.out.open("x") as stream:
        measure(
            args.direct_record,
            args.index,
            args.methods,
            lambda row: print(json.dumps(row, allow_nan=False), file=stream, flush=True),
            controls_at_samples=args.response_controls,
        )

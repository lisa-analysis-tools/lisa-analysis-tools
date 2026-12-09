r"""Oracle diagnostic for thinning the MBHB complex envelope and carrier independently.

All four combinations use Hermite4 on the full reference/proposal knot union.
Each row uses its own anchored detector-time splines. Full fields come from a
full TDI build for that row. The additional normal_thinned control uses the
ordinary thinned mesh. The independent fallback supplies the target pixels.
This measures errors only. It does not estimate the cost of a phase-only path.

    python scripts/validation/mbh_carrier_ablation.py --mojito "$MOJITO_DATA_PATH" \
        --stage S2 --index 19 --directions 'random 0' --scales 1 10 \
        --strides 2 8 --edge-seconds 3600 --out ablation.jsonl
"""

import argparse
import copy
import json
import os
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import mbh_knot_sweep as sweep
import mbh_native_hermite as H


def translate(fields, parent, child):
    """Rebase each parent cubic at its child's left knot, without fitting new data."""
    i = H.interval(parent, child[:-1])
    d = child[:-1] - parent[i]
    y, a, b, c = (v[..., i] for v in fields)
    shifted = (y + a * d + b * d**2 + c * d**3, a + 2 * b * d + 3 * c * d**2, b + 3 * c * d, c)
    # GBT stores one entry per knot. Only y is meaningful in the last slot.
    return tuple(np.concatenate((v, field[..., -1:]), axis=-1) for v, field in zip(shifted, fields))


def on_full_mesh(coarse, full):
    if (coarse.modes != full.modes or coarse.first != full.first
            or not np.array_equal(coarse.times, full.times)
            or not np.array_equal(coarse.x[[0, -1]], full.x[[0, -1]])
            or not np.isin(coarse.x, full.x).all()):
        raise ValueError("Thinned knots must nest exactly and share anchors, modes and sample clock")
    row = copy.copy(full)
    row.env = translate(coarse.env, coarse.x, full.x)
    row.phase = translate(coarse.phase, coarse.x, full.x)
    return row


def paired(grid, ref, prop, cache):
    return H.spectrum(grid, ref, prop, cache, 4)


def run(args, emit):
    from lisatools.reftemplate import NativeKnotGrid, segment_grid

    case = f"{args.stage}_mbh{args.index}"
    table, sigma = H.archived_steps(case)
    src = H.ms.load_source(args.mojito, "mbh", args.index)
    theta0 = list(map(float, src.theta))
    trials = H.selected_trials(theta0, sigma, args.directions, args.scales)
    wf, orbit, lead = H.source_waveform(src, args.stage, args.mojito)
    wf.node_grid = None
    grid = segment_grid(wf)
    if not len(grid.start) or grid.start[0] != 0 or np.any(np.diff(grid.start) != grid.nperseg):
        raise ValueError("Expected complete contiguous data segments")
    count = int(grid.start[-1]) + grid.nperseg
    noise = SimpleNamespace(noise="backend", galfor=None)
    weights, _ = H.h.noise_weights(noise, "mbh", grid, orbit)
    inner = H.h.make_inner(weights)

    def build(model, theta):
        return H.SplineRow(H.NativeRow(model, theta, grid), count)

    emit(dict(kind="setup", case=case, oracle_only=True, seed=1, names=H.h.MBH_NAMES,
              theta0=theta0, sigma=sigma, step_table=table, directions=args.directions,
              scales=args.scales, strides=args.strides, edge_seconds=args.edge_seconds,
              subdivisions=4, lead_s=lead, t0=grid.t0, dt=grid.dt, nperseg=grid.nperseg,
              segments=len(grid.start), noise=H.h.noise_description(noise)))
    ref = build(wf, theta0)
    ref_cache = H.phase_cache(ref, grid.nperseg)
    h0 = H.h.on_grid(wf(*theta0), grid)
    policies = []
    for stride in dict.fromkeys(args.strides):
        model = copy.copy(wf)
        model.node_grid = NativeKnotGrid(stride, args.edge_seconds)
        coarse = build(model, theta0)
        policies.append((stride, model, coarse, on_full_mesh(coarse, ref)))

    zero_ok = True
    for direction, scale, theta in [("reference", 0, theta0), *trials]:
        # Independently build both sorts of proposal and the target even for zero.
        prop = build(wf, theta)
        target = H.h.on_grid(wf(*theta), grid)
        target_power = sweep.squared_norm(inner, target)
        full_delta, full_clocks = paired(grid, ref, prop, ref_cache)
        native4 = h0 + full_delta
        common = dict(case=case, direction=direction, scale=scale, theta=theta,
                      offset=(np.asarray(theta) - theta0).tolist(),
                      edge_seconds=args.edge_seconds, oracle_only=True,
                      ref_full_knots=len(ref.x)-2, prop_full_knots=len(prop.x)-2)
        for stride, model, coarse_ref, lifted_ref in policies:
            coarse_prop = build(model, theta)
            lifted_prop = on_full_mesh(coarse_prop, prop)
            baseline, base_clocks = paired(grid, coarse_ref, coarse_prop,
                                           H.phase_cache(coarse_ref, grid.nperseg))
            normal = h0 + baseline

            def record(method, mesh, delta, clocks, pixels):
                result = sweep.comparison(pixels, delta, dict(status="oracle"), target, native4,
                                          h0, scale, inner, target_power)
                emit(dict(kind="comparison", **common, stride=stride, method=method, mesh=mesh,
                          ref_coarse_knots=len(coarse_ref.x)-2, prop_coarse_knots=len(coarse_prop.x)-2,
                          unequal_clock_samples=clocks, err_vs_normal_thinned=sweep.norm(inner, pixels-normal),
                          **result))
                return scale != 0 or (result["zero_delta"] and result["equals_h0"] and result["err_vs_full"] == 0)

            zero_ok &= record("normal_thinned", "thinned_union", baseline, base_clocks, normal)
            zero_ok &= record("full_env_full_carrier", "full_union", full_delta, full_clocks, native4)
            # Share the reference carrier cache across envelope choices at fixed carrier.
            for ref_phi, prop_phi, phase_name in ((lifted_ref, lifted_prop, "coarse"), (ref, prop, "full")):
                cache = ref_cache if phase_name == "full" else H.phase_cache(ref_phi, grid.nperseg)
                for ref_env, prop_env, env_name in ((lifted_ref, lifted_prop, "coarse"), (ref, prop, "full")):
                    if phase_name == env_name == "full":
                        continue  # computed once per proposal above
                    r, p = copy.copy(ref_phi), copy.copy(prop_phi)
                    r.env, p.env = ref_env.env, prop_env.env
                    delta, clocks = paired(grid, r, p, cache)
                    zero_ok &= record(f"{env_name}_env_{phase_name}_carrier", "full_union",
                                      delta, clocks, h0 + delta)
    emit(dict(kind="complete", case=case, zero_ok=zero_ok))
    return zero_ok


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=("S2", "S4"), default="S2")
    parser.add_argument("--index", type=int, default=19)
    parser.add_argument("--directions", nargs="+", choices=("mixed", *H.MIXED, *H.h.MBH_NAMES), default=["random 0"])
    parser.add_argument("--scales", nargs="+", type=int, choices=H.SCALES, default=H.SCALES)
    parser.add_argument("--strides", nargs="+", type=int, default=[2, 8])
    parser.add_argument("--edge-seconds", type=float, default=3600.)
    parser.add_argument("--mojito", default=os.environ.get("MOJITO_DATA_PATH"))
    parser.add_argument("--out", type=Path, help="new JSONL file; default stdout")
    args = parser.parse_args()
    if not args.mojito or min(args.strides) < 1 or not np.isfinite(args.edge_seconds) or args.edge_seconds < 0:
        parser.error("Supply a Mojito directory, positive strides and a finite nonnegative edge span")
    os.environ.update(JAX_PLATFORMS="cpu", JAX_ENABLE_X64="1")
    with args.out.open("x") if args.out else nullcontext(sys.stdout) as stream:
        def emit(row):
            print(json.dumps(row, default=H.json_scalar, allow_nan=False), file=stream, flush=True)

        if not run(args, emit):
            raise SystemExit("A zero-offset control failed; see comparison records")


if __name__ == "__main__":
    main()

"""The MBHB on-the-fly defaults against the frozen bounded-local receipts of one Run 2 row.

The default waveform (``merger_response="production"``, order 20,
``response_epoch="merger_day"``) pinned to the frozen origin must give the frozen
bounded-local pixels at every scale; unpinned it must give them at the reference and wherever a proposal's own
merger day is the reference's. Elsewhere the per-row versus per-reference difference is
measured, not checked. Exit status 0 only if every hard check holds.
"""
import argparse
import json
from hashlib import sha256
from pathlib import Path
import resource
import sys
from time import perf_counter

import numpy as np

from mbhb_output_changes import digest, measure_residual
from mbh_heterodyne_vs_production import archived_steps, evaluate, prepare, selected_trials

ORIGINS = {17: 148348800.0, 19: 132796800.0}
FROZEN_19 = {
    0: "95458660aeb7c5f194943ea9930bb3d1813423978d91e81a918ba3829ed67c54",
    1: "31dc2c7c1bb6142a4a90461315a822be2a85384451c69327c8b1dc9794cbd7d6",
    10: "0d6e07eeaffa2e5875754f8b4734d2ba9e376396ddc50953e00c4722754a7459",
}
SETTINGS = ("response_epoch", "merger_response", "merger_backend", "merger_order")


def run(row, records, frozen_file, emit):
    start = perf_counter()
    failures = []

    def check(ok, what):
        if not ok:
            failures.append(what)
        return bool(ok)

    frozen = list(map(json.loads, frozen_file.read_text().splitlines()))
    frozen_setup = next(r for r in frozen if r["kind"] == "setup")
    points = {r["scale"]: r for r in frozen if r["kind"] == "point"}
    if frozen_setup["row"] != row or sorted(points) != [0, 1, 10]:
        raise ValueError(f"{frozen_file} is not the frozen three-scale receipt of row {row}")
    if row == 19 and {s: p["bounded_local_sha256"] for s, p in points.items()} != FROZEN_19:
        raise ValueError(f"{frozen_file} does not hold the frozen row-19 bounded-local digests")
    local_origin_s = frozen_setup["local_origin_s"]

    src, _, ordinary, grid, weights, kw, setup, _ = prepare(
        records / f"row-{row:02d}.jsonl", row, production_buffer=True)
    options = {k: v for k, v in ordinary.kwargs.items() if k not in SETTINGS}
    options["waveform_kwargs"] = dict(
        options["waveform_kwargs"],
        coarse_graining_scale_factor=ordinary.waveform.coarse_graining_scale_factor)
    default = type(ordinary)(**options)
    assert default.response_epoch == "merger_day"
    assert default.merger_response == "production"
    assert default.merger_order == 20
    assert default.waveform.coarse_graining_scale_factor == setup["onfly_scale"]
    pinned = default.with_response_epoch(local_origin_s)

    def origin(theta):
        return float(default._response_origins(np.atleast_1d(theta[-1]), 1)[0])

    reference_origin = origin(src.theta)
    origin_ok = check(local_origin_s == ORIGINS.get(row), "frozen origin is not the recorded one")
    origin_ok &= check(local_origin_s == reference_origin,
                       "frozen origin is not the default reference-row origin")

    _, steps = archived_steps(f"S2_mbh{row}")
    trials = [(0, src.theta)] + [(s, t) for _, s, t in selected_trials(src.theta, steps, ["random 0"], [1, 10])]
    assert [s for s, _ in trials] == [0, 1, 10]
    from lisatools.response import local_clock, tdionfly
    from lisatools.sources import waveformbase
    from lisatools.sources.bbh import merger_response, waveform
    modules = (local_clock, tdionfly, waveformbase, waveform, merger_response)
    emit(dict(kind="setup", row=row, integration_head=setup["integration_head"],
              source_sha256={m.__name__: sha256(Path(m.__file__).read_bytes()).hexdigest() for m in modules},
              binary_sha256=setup["binary_sha256"], direct_record_sha256=setup["direct_record_sha256"],
              defaults={k: getattr(default, k) for k in SETTINGS},
              local_origin_s=local_origin_s, reference_origin_s=reference_origin,
              origin_ok=origin_ok, frozen_sha256=sha256(frozen_file.read_bytes()).hexdigest(),
              grid_sha256=digest(grid.times(np.arange(len(grid.start))))))

    for scale, theta in trials:
        expected = points[scale]
        check(digest(theta) == expected["theta_sha256"], f"different proposal at {scale}x")
        fit, info = evaluate(default, theta, kw, grid)
        pinned_fit, pinned_info = evaluate(pinned, theta, kw, grid)
        row_origin = origin(theta)
        frozen_sha = expected["bounded_local_sha256"]
        record = dict(kind="point", scale=scale, theta_sha256=digest(theta),
                      row_origin_s=row_origin, local_origin_s=local_origin_s,
                      frozen_sha256=frozen_sha, pinned_sha256=pinned_info["pixel_sha256"],
                      default_sha256=info["pixel_sha256"],
                      pinned_ok=check(pinned_info["pixel_sha256"] == frozen_sha,
                                      f"pinned pixels differ from the frozen receipt at {scale}x"))
        if scale == 0 or row_origin == local_origin_s:
            record["default_ok"] = check(info["pixel_sha256"] == frozen_sha,
                                         f"default pixels differ from the frozen receipt at {scale}x")
        else:
            record["per_row_vs_reference"] = measure_residual(
                fit - pinned_fit, weights, [expected["merger_day"]])
        emit(record)
    emit(dict(kind="complete", passed=not failures, failures=failures, elapsed_s=perf_counter()-start,
              peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss *
              (1 if sys.platform == "darwin" else 1024)))
    return not failures


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=int, required=True, choices=sorted(ORIGINS))
    parser.add_argument("--records", type=Path, default=Path(".claude/worktrees/mbh-direct-stft/docs/direct_stft/catalogue-fac6446c"))
    parser.add_argument("--frozen", type=Path, required=True,
                        help="the frozen combined receipt, mbhb_output_results/combined/row-NN.jsonl")
    parser.add_argument("--out", type=Path, required=True)
    ns = parser.parse_args()
    with ns.out.open("x") as stream:
        passed = run(ns.index, ns.records, ns.frozen,
                     lambda r: print(json.dumps(r, allow_nan=False), file=stream, flush=True))
    sys.exit(0 if passed else 1)

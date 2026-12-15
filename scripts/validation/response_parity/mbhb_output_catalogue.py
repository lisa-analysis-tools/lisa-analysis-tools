"""Public response_epoch at native density, joined to frozen Run 2 comparisons."""
import argparse
import json
from hashlib import sha256
from pathlib import Path
import resource
import sys
from time import perf_counter

import numpy as np

from mbhb_output_changes import VALIDATION, digest, measure_residual
from mbh_heterodyne_vs_production import archived_steps, evaluate, prepare, selected_trials


def run(row, records, cache, emit, bounded_all=False):
    start = perf_counter()
    src, production, ordinary, grid, weights, kw, setup, _ = prepare(
        records / f"row-{row:02d}.jsonl", row, production_buffer=True)
    survey = list(map(json.loads, (VALIDATION / "mbh_response_results" / "after" /
                                  f"row-{row:02d}.jsonl").read_text().splitlines()))
    archived = survey[0]
    for key in ("params", "row", "production", "grid", "noise", "direct_record_sha256", "onfly_scale"):
        if json.loads(json.dumps(setup[key])) != archived[key]:
            raise ValueError(f"Different {key} in archived ordinary comparison")
    by_scale = {r["scale"]: r for r in survey[1:] if "onfly" in r}
    changes = {r["scale"]: r for r in survey if r["kind"].startswith("differential")}
    epoch = float(np.rint((ordinary.waveform_t0 + src.theta[-1]) / 86400) * 86400)
    options = dict(ordinary.kwargs, response_epoch=epoch)
    options["waveform_kwargs"]["coarse_graining_scale_factor"] = ordinary.waveform.coarse_graining_scale_factor
    local = type(ordinary)(**options)
    assert local.response_epoch == local.kwargs["response_epoch"] == epoch
    assert local.waveform.coarse_graining_scale_factor == local.kwargs["waveform_kwargs"]["coarse_graining_scale_factor"] == setup["onfly_scale"]
    bounded = type(ordinary)(**{**options, "merger_response": "production"}) if bounded_all or row in (17, 19) else None
    if bounded is not None:
        assert bounded.response_epoch == epoch and bounded.merger_backend == "array"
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
              local_origin_s=epoch, grid_sha256=digest(grid.times(np.arange(len(grid.start)))),
              archive_head=archived["integration_head"]))
    for scale, theta in trials:
        frozen = by_scale[scale]
        point = archived[{0:"params", 1:"mixed", 10:"mixed10"}[scale]]
        np.testing.assert_array_equal(theta, [point[k] for k in archived["params"]])
        cache_file = cache / f"response-{row}.npz" if cache else None
        cached = bool(scale == 0 and cache_file and cache_file.is_file())
        if cached:
            with np.load(cache_file, allow_pickle=False) as data:
                for key in ("t0", "dt", "nperseg", "bin_lo"):
                    np.testing.assert_array_equal(data[key], getattr(grid, key))
                np.testing.assert_array_equal(data["weights"], weights)
                assert data["row"].item() == row and data["direct_record_sha256"].item() == setup["direct_record_sha256"]
                oracle = data["production"]
                if digest(data["onfly"]) != frozen["onfly"]["pixel_sha256"]:
                    raise ValueError("Frozen ordinary reference differs")
        else:
            oracle, _ = evaluate(production, theta, kw, grid)
        if digest(oracle) != frozen["pyresponse"]["pixel_sha256"]:
            raise ValueError("Independent production has different pixels")
        fit, info = evaluate(local, theta, kw, grid)
        args = tuple(np.asarray([v]) for v in theta[-3:])
        merger = local.waveform_t0 + theta[-1] + local.detector_frame_delay(*args).item()
        day = int(np.floor((merger - grid.t0)/grid.duration))
        if not 0 <= day < len(grid.start):
            raise ValueError("Merger day outside observation")
        if scale == 0:
            ref_oracle, ref_fit, ref_day = oracle, fit, day
        days = sorted({ref_day, day})
        def archived_score(record, segments):
            norm = np.asarray(record["segment_error"])
            return dict(full=record["weighted_error"], before_merger=float(np.linalg.norm(norm[:min(segments)])),
                        merger_days=float(np.linalg.norm(norm[segments])))
        combined = {}
        if bounded is not None:
            bounded_fit, bounded_info = evaluate(bounded, theta, kw, grid)
            if scale == 0:
                ref_bounded = bounded_fit
            combined = dict(bounded_local=measure_residual(bounded_fit-oracle, weights, [day]),
                            bounded_local_change=measure_residual(
                                (bounded_fit-ref_bounded)-(oracle-ref_oracle), weights, days) if scale else None,
                            bounded_local_sha256=bounded_info["pixel_sha256"])
        emit(dict(kind="point", scale=scale, theta_sha256=digest(theta), merger_day=day, **combined,
                  production_cached=cached, production_sha256=digest(oracle),
                  ordinary_sha256=frozen["onfly"]["pixel_sha256"], local_sha256=info["pixel_sha256"],
                  ordinary=archived_score(frozen, [day]), local=measure_residual(fit-oracle, weights, [day]),
                  ordinary_change=archived_score(changes[scale], days) if scale else None,
                  local_change=measure_residual((fit-ref_fit)-(oracle-ref_oracle), weights, days) if scale else None))
    emit(dict(kind="complete", elapsed_s=perf_counter()-start,
              peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss *
              (1 if sys.platform == "darwin" else 1024)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=int, required=True)
    parser.add_argument("--records", type=Path, default=Path(".claude/worktrees/mbh-direct-stft/docs/direct_stft/catalogue-fac6446c"))
    parser.add_argument("--reference-cache", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bounded-all", action="store_true",
                        help="build the local-clock bounded merger for every row, not just 17 and 19")
    ns = parser.parse_args()
    with ns.out.open("x") as stream:
        run(ns.index, ns.records, ns.reference_cache,
            lambda r: print(json.dumps(r, allow_nan=False), file=stream, flush=True), ns.bounded_all)

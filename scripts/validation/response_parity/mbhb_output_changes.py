"""Cross output-knot density with the delayed-response clock on real Run 2 MBHBs.

Run one source per locked CPU process from the integration checkout. The direct
control evaluates each supported detector tick with the same signed modes and
clock as its fitted counterpart. All fits use the public dense waveform entry.
"""
import argparse
from contextlib import nullcontext
from hashlib import sha256
import json
from pathlib import Path
import resource
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np

VALIDATION = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VALIDATION))
from mbh_heterodyne_vs_production import archived_steps, evaluate, prepare, selected_trials
from response_parity.mbhb_output_density import MoreKnots
from response_parity.mbhb_output_epoch import direct_samples, translated_response


def digest(array):
    return sha256(np.ascontiguousarray(array).view(np.uint8)).hexdigest()


def measure_residual(error, weights, merger_segments):
    power = 2 * np.einsum("itf,ijtf,jtf->t", error.conj(), weights, error).real
    if not np.all(np.isfinite(power) & (power >= 0)):
        raise ValueError("Invalid weighted residual")
    return dict(full=float(np.sqrt(power.sum())),
                before_merger=float(np.sqrt(power[:min(merger_segments)].sum())),
                merger_days=float(np.sqrt(power[merger_segments].sum())))


def public_fit(waveform, theta, kw, grid, factor):
    geometry = {}
    evaluate_tracks = waveform.evaluate_tdi_tracks

    def observe(tracks):
        nodes = np.asarray(tracks.output.x)
        support = np.asarray(tracks.output.sample_support)
        np.testing.assert_array_equal(nodes, np.broadcast_to(nodes[:1], nodes.shape))
        np.testing.assert_array_equal(support, np.broadcast_to(support[:1], support.shape))
        geometry.update(knot_count=nodes.shape[1], knots_sha256=digest(nodes[0]),
                        support_s=support[0].tolist())
        return evaluate_tracks(tracks)

    # Every original knot is retained. The stride qualifier in the waveform's
    # onset guard is for thinning and must not remove subdivisions near onset.
    node_grid = None if factor == 1 else MoreKnots(factor, keep=factor)
    with patch.object(waveform, "node_grid", node_grid), patch.object(
            waveform, "evaluate_tdi_tracks", observe):
        pixels, info = evaluate(waveform, theta, kw, grid)
    if not geometry:
        raise RuntimeError("The public waveform bypassed the observed track evaluation")
    return pixels, info, geometry


def sampled(waveform, args, kw, grid, span):
    pixels = np.zeros((3, len(grid.start), grid.num_freqs), dtype=np.complex128)
    for j, t in enumerate(grid.times(np.arange(len(grid.start)))):
        if t[-1] >= span[0] and t[0] <= span[1]:
            pixels[:, j] = grid.transform(direct_samples(waveform, args, t, kw).sum(axis=0))
    return pixels


def run(row, records, factors, emit):
    start_time = perf_counter()
    src, production, waveform, grid, weights, kw, setup, _ = prepare(
        records / f"row-{row:02d}.jsonl", row, production_buffer=True)
    table, steps = archived_steps(f"S2_mbh{row}")
    trials = [(0, src.theta)] + [(s, t) for _, s, t in selected_trials(src.theta, steps, ["random 0"], [1, 10])]
    if [s for s, _ in trials] != [0, 1, 10]:
        raise ValueError("Missing physical proposal")
    after = VALIDATION / "mbh_response_results" / "after" / f"row-{row:02d}.jsonl"
    archive = {r["scale"]: r for r in map(json.loads, after.read_text().splitlines()) if "pyresponse" in r}
    epoch = float(np.rint((waveform.waveform_t0 + src.theta[-1]) / 86400) * 86400)
    emit(dict({k: v for k, v in setup.items() if k != "params"}, local_origin_s=epoch,
              factors=factors, step_table=table, after_sha256=sha256(after.read_bytes()).hexdigest(),
              detector_grid_sha256=digest(grid.times(np.arange(len(grid.start))))))

    references = {}
    for scale, theta in trials:
        args = tuple(np.asarray([v]) for v in theta)
        oracle, info = evaluate(production, theta, kw, grid)
        if info["pixel_sha256"] != archive[scale]["pyresponse"]["pixel_sha256"]:
            raise ValueError(f"Independent production differs from the archived pixels at {scale}x")
        modes = waveform.get_amp_phase(*args, **kw)
        delay = float(waveform.detector_frame_delay(*args[-3:]).item())
        merger = waveform.waveform_t0 + theta[-1] + delay
        merger_day = int(np.floor((merger - grid.t0) / grid.duration))
        if not 0 <= merger_day < len(grid.start):
            raise ValueError("Merger day outside observation")
        span = modes[0][0, [0, -1]] + theta[-1] + waveform.waveform_t0 + delay
        if scale == 0:
            ref_merger = merger_day
            references["production"] = oracle
        days = sorted({ref_merger, merger_day})
        emit(dict(kind="point", scale=scale, theta_sha256=digest(theta),
                  intrinsic_sha256=[digest(field) for field in modes],
                  intrinsic_knots=modes[0].shape[-1], merger_segment=merger_day,
                  production=info, production_change=measure_residual(
                      oracle - references["production"], weights, days)))

        with patch.object(waveform, "get_amp_phase", return_value=modes):
            geometry = {}
            for clock in ("ordinary", "local"):
                hook = (patch.object(waveform, "_response_at_nodes", translated_response(waveform, epoch))
                        if clock == "local" else nullcontext())
                with hook:
                    raw = sampled(waveform, args, kw, grid, span)
                    if scale == 0:
                        references[clock] = raw
                    delta_raw = raw - references[clock]
                    delta_oracle = oracle - references["production"]
                    emit(dict(kind="sampled", scale=scale, clock=clock, pixel_sha256=digest(raw),
                              vs_production=measure_residual(raw - oracle, weights, [merger_day]),
                              change_vs_production=measure_residual(delta_raw - delta_oracle, weights, days)))
                    for factor in factors:
                        fit, info, geom = public_fit(waveform, theta, kw, grid, factor)
                        if clock == "ordinary":
                            geometry[factor] = geom
                        elif geom != geometry[factor]:
                            raise ValueError("Clock shift changed the physical output knots or support")
                        if scale == 0:
                            references[clock, factor] = fit
                        change = fit - references[clock, factor]
                        emit(dict(kind="fit", scale=scale, clock=clock, factor=factor, **geom,
                                  pixel_sha256=info["pixel_sha256"], evaluation_s=info["elapsed_s"],
                                  after_ordinary_match=(info["pixel_sha256"] == archive[scale]["onfly"]["pixel_sha256"]
                                                        if clock == "ordinary" and factor == 1 else None),
                                  vs_sampled=measure_residual(fit - raw, weights, [merger_day]),
                                  vs_production=measure_residual(fit - oracle, weights, [merger_day]),
                                  change_vs_sampled=measure_residual(change - delta_raw, weights, days),
                                  change_vs_production=measure_residual(change - delta_oracle, weights, days)))
    emit(dict(kind="complete", elapsed_s=perf_counter() - start_time,
              peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss *
              (1 if sys.platform == "darwin" else 1024)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=int, required=True)
    parser.add_argument("--records", type=Path, default=Path(".claude/worktrees/mbh-direct-stft/docs/direct_stft/catalogue-fac6446c"))
    parser.add_argument("--factors", nargs="+", type=int, default=[1, 2, 4, 8])
    parser.add_argument("--out", type=Path, required=True)
    ns = parser.parse_args()
    if ns.factors != sorted(set(ns.factors)) or ns.factors[0] != 1:
        parser.error("Use increasing, unique factors starting at 1")
    with ns.out.open("x") as stream:
        run(ns.index, ns.records, ns.factors, lambda r: print(json.dumps(r, allow_nan=False), file=stream, flush=True))

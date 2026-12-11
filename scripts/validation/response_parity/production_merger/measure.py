"""One real CPU source, evaluated through both public waveform constructors.

Run from a detached checkout of the tested revision with its src on PYTHONPATH.
The shared acceptance-process wrapper belongs before the Python executable.
Supply the fac6446c direct record, a fresh JSONL output, and a scratch directory
for the reference pixels and weights used by the independent injection join.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import resource
import subprocess
import sys
from unittest.mock import patch

import numpy as np

VALIDATION = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(VALIDATION))
from correction_backend_results.mbhb19_response_baseline import prepare
from mbh_native_hermite import archived_steps, selected_trials
from mbh_response_parity import comparison, evaluate
from lisatools.response import tdionfly
from lisatools.sources import waveformbase
from lisatools.sources.bbh import merger_response, waveform


def compact(reference, candidate, weights):
    score = comparison(reference, candidate, weights, reference_name="reference", candidate_name="candidate")
    return {key: score[key] for key in ("weighted_error", "mismatch", "relative_error", "reference_norm",
                                         "candidate_norm", "segment_error")}


def public_pixels(candidate, theta, runtime, grid):
    spans = []
    build = candidate._production_tracks

    def observe(*args, **kwargs):
        tracks, merger = build(*args, **kwargs)
        spans.append([int(merger.first), int(merger.stop)] if merger is not None else None)
        return tracks, merger

    with patch.object(candidate, "_production_tracks", observe):
        pixels, metadata = evaluate(candidate, theta, runtime, grid)
    if len(spans) != 1:
        raise ValueError(f"Expected one public merger evaluation, observed {len(spans)}")
    return pixels, metadata, spans[0]


def reusable(path, index, setup, table, waveform_hashes):
    """Reuse measured public proposals only with an exact independent pixel replay."""
    if path is None:
        return {}
    public = [json.loads(line) for line in path.read_text().splitlines()]
    replay_path = VALIDATION / "response_parity" / f"row{index:02d}-bounded-proposals.jsonl"
    replay = [json.loads(line) for line in replay_path.read_text().splitlines()]
    fields = ("row", "direct_record_sha256", "binary_sha256", "grid", "noise", "production",
              "onfly_scale", "onfly_buffer_kwarg_s", "reference_epoch_s")
    for records in (public, replay):
        if records[-1].get("kind") != "complete" or records[0]["step_table"] != table:
            raise ValueError("Existing physical control is incomplete or used a different step table")
        for key in fields:
            # Settings such as the Kaiser window are runtime tuples. Compare
            # their receipt representation, preserving all numerical values.
            if records[0][key] != json.loads(json.dumps(setup[key], allow_nan=False)):
                raise ValueError(f"Existing physical control differs in {key}")
    names = ("lisatools.sources.bbh.waveform", "lisatools.sources.bbh.merger_response", "lisatools.sources.waveformbase")
    for name in names:
        if public[0]["source_sha256"][name] != waveform_hashes["src/" + name.replace(".", "/") + ".py"]:
            raise ValueError(f"Existing public measurement differs in {name}")
    reused = {}
    for row in public:
        if row.get("kind") != "proposal":
            continue
        scale = row["scale"]
        if row["pixel_max_vs_replay"] != 0 or row["public_vs_replay"] != 0:
            continue
        scores = {}
        for key in ("absolute", "change") if scale else ("absolute",):
            score = next(r for r in replay if r["kind"] == key and r["scale"] == scale and r["method"] == "taper")
            public_norm = row["public_vs_production" if key == "absolute" else "public_change_error"]
            if score["weighted_error"] != public_norm:
                raise ValueError("Existing physical errors differ between the public call and its replay")
            scores[key] = {k: score[k] for k in ("weighted_error", "mismatch", "relative_error", "reference_norm",
                                                  "candidate_norm", "segment_error")}
        geometry = next(r for r in replay if r["kind"] == "geometry" and r["scale"] == scale)
        first, last = geometry["index_span"]
        reused[scale] = (row["params"], scores, [first, last + 1])
    return reused


def measure(index, record, cache, revision, public_receipt, emit):
    src, production, original, grid, weights, runtime, setup, _ = prepare(record, index, production_buffer=True)
    if setup["integration_head"] != revision:
        raise ValueError(f"Expected immutable revision {revision}, found {setup['integration_head']}")
    modules = (tdionfly, waveformbase, waveform, merger_response)
    root = VALIDATION.parents[1]
    hashes = {}
    for module in modules:
        path = Path(module.__file__).resolve()
        name = path.relative_to(root).as_posix()
        committed = subprocess.check_output(["git", "show", f"{revision}:{name}"], cwd=root)
        if path.read_bytes() != committed:
            raise ValueError(f"Working source differs from {revision} for {name}")
        hashes[name] = sha256(committed).hexdigest()

    settings = original.kwargs
    settings["waveform_kwargs"]["coarse_graining_scale_factor"] = setup["onfly_scale"]
    candidate = type(original)(**{**settings, "merger_response": "production"})
    if (candidate.waveform.coarse_graining_scale_factor != original.waveform.coarse_graining_scale_factor
            or candidate.merger_response != "production" or candidate.xp is not np):
        raise ValueError("Unexpected candidate configuration")
    table, steps = archived_steps(f"S2_mbh{index}")
    proposals = selected_trials(src.theta, steps, ["random 0"], [1, 10])
    if [(label, scale) for label, scale, _ in proposals] != [("random 0", 1), ("random 0", 10)]:
        raise ValueError(f"Incomplete archived proposal table for source {index}")
    reuse = reusable(public_receipt, index, setup, table, hashes)
    emit(dict({k: v for k, v in setup.items() if k != "params"}, source_sha256=hashes,
              driver_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
              step_table=table, step_table_sha256=sha256((root / table).read_bytes()).hexdigest(),
              public_receipt_sha256=sha256(public_receipt.read_bytes()).hexdigest() if public_receipt else None,
              merger_response="production", directions="S2 random 0, scales 1 and 10, seed 1"))
    for label, scale, theta in [("reference", 0, src.theta), *proposals]:
        oracle, p = evaluate(production, theta, runtime, grid)
        if scale in reuse and dict(zip(src.names, map(float, theta), strict=True)) != reuse[scale][0]:
            raise ValueError("Archived public call used different parameters")
        reused = bool(scale and scale in reuse)
        if reused:
            absolute = reuse[scale][1]["absolute"]
            differential = reuse[scale][1]["change"]
            span = None  # The public receipt measured pixels without recording its clipped patch bounds.
            candidate_hash = None  # The original public comparison saved exact replay equality.
        else:
            supplied, c, span = public_pixels(candidate, theta, runtime, grid)
            candidate_hash = c["pixel_sha256"]
            absolute = compact(oracle, supplied, weights)
            differential = compact(oracle - oracle0, supplied - candidate0, weights) if scale else None
        if scale == 0:
            if 0 in reuse and absolute != reuse[0][1]["absolute"]:
                raise ValueError("Independent public reference metrics differ from the physical receipt")
            oracle0, candidate0 = oracle, supplied
            with cache.open("xb") as file:
                np.savez(file, candidate=supplied, weights=weights, production_sha256=p["pixel_sha256"],
                         candidate_sha256=c["pixel_sha256"], row=index, t0=grid.t0, dt=grid.dt,
                         nperseg=grid.nperseg, bin_lo=grid.bin_lo, revision=revision)
        emit(dict(kind="comparison", scale=scale, direction=label, absolute=absolute, change=differential,
                  theta_sha256=sha256(np.asarray(theta, dtype="<f8").tobytes()).hexdigest(),
                  production_sha256=p["pixel_sha256"], candidate_sha256=candidate_hash, merger_sample_range=span, reused_public=reused,
                  replay_sample_range=reuse[scale][2] if scale in reuse else None))
    emit(dict(kind="complete", row=index, peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", required=True, type=int, choices=range(20))
    parser.add_argument("--revision", required=True)
    parser.add_argument("--direct-record", required=True, type=Path)
    parser.add_argument("--public-receipt", type=Path, help="Verified public and replay fixtures for source 2 or 3")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--cache", required=True, type=Path)
    args = parser.parse_args()
    with args.out.open("x") as stream:
        measure(args.index, args.direct_record, args.cache, args.revision, args.public_receipt,
                lambda r: print(json.dumps(r, allow_nan=False), file=stream, flush=True))

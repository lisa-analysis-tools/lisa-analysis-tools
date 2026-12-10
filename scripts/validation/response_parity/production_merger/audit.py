"""Join independent public-waveform and filtered-injection receipts by source and grid.

Uses only NumPy and the same Run 2 weighted norm as the physical drivers. The
reference pixel hashes bind the independently generated arrays to the source.
A missing control or a failed join is recorded explicitly.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from mbh_response_parity import comparison


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def pixel_hash(array):
    return sha256(array.tobytes()).hexdigest()


def independent_hashes(row, setup, comparisons, survey):
    verified = {}
    kinds = {"reference": (0, "params"), "mixed": (1, "mixed"), "mixed10": (10, "mixed10")}
    for label in ("before", "after"):
        path = survey / label / f"row-{row:02d}.jsonl"
        if not path.exists():
            continue
        records = read(path)
        source = records[0]
        if any(source[key] != setup[key] for key in ("row", "production", "grid", "noise", "direct_record_sha256")):
            raise ValueError(f"{label} public waveform uses different source, grid or production settings")
        matches = {}
        for r in records[1:]:
            if r["kind"] not in kinds:
                continue
            scale, params = kinds[r["kind"]]
            v = np.asarray([source[params][k] for k in source["params"]], dtype="<f8")
            matches[scale] = (
                pixel_hash(v) == comparisons[scale]["theta_sha256"]
                and r["pyresponse"]["pixel_sha256"] == comparisons[scale]["production_sha256"]
            )
        verified[label] = matches
    return verified


def injection(row, setup, reference, cache, truth):
    if not truth.is_file():
        return dict(status="missing filtered injection")
    with np.load(cache, allow_pickle=False) as waves, np.load(truth, allow_pickle=False) as independent:
        for key in ("t0", "dt", "nperseg", "bin_lo"):
            np.testing.assert_array_equal(waves[key], independent[key], err_msg=key)
            np.testing.assert_array_equal(waves[key], setup["grid"][key], err_msg=key)
        candidate = waves["candidate"]
        weights = waves["weights"]
        data = independent["injection"]
        production = independent["production"]
        if not (row == waves["row"] and waves["revision"].item() == setup["integration_head"]
                and candidate.shape == data.shape == production.shape
                and weights.shape == (3, *candidate.shape)):
            raise ValueError("Incompatible reference source, revision or pixel shapes")
        if pixel_hash(candidate) != reference["candidate_sha256"] or pixel_hash(production) != reference["production_sha256"]:
            raise ValueError("Saved candidate or independent production pixel digest differs")
        result = dict(status="matched", injection_sha256=pixel_hash(data))
        for name, pixels in (("candidate", candidate), ("production", production)):
            score = comparison(data, pixels, weights)
            result[name] = {k: score[k] for k in ("weighted_error", "mismatch", "relative_error", "segment_error")}
        return result


def audit(row, results, survey, cache_dir, truth_dir):
    records = read(results / f"row-{row:02d}.jsonl")
    setup = records[0]
    comparisons = {r["scale"]: r for r in records if r["kind"] == "comparison"}
    if records[-1].get("kind") != "complete" or set(comparisons) != {0, 1, 10} or setup["row"] != row:
        raise ValueError("Incomplete physical receipt")
    matches = independent_hashes(row, setup, comparisons, survey)
    joined = injection(row, setup, comparisons[0], cache_dir / f"row-{row:02d}.npz", truth_dir / f"response-{row}.npz")
    after = matches.get("after", {})
    issues = [f"after scale {scale} absent or unequal" for scale in (0, 1, 10) if not after.get(scale)]
    if not all(all(v.values()) for v in matches.values()):
        issues.append("production pixel or parameter digest differs")
    if joined["status"] != "matched":
        issues.append(joined["status"])
    return dict(row=row, independent_production_matches=matches, injection=joined, issues=issues)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("results", "survey", "cache-dir", "truth-dir", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--rows", nargs="+", type=int, default=range(20))
    args = parser.parse_args()
    failed = []
    with args.out.open("x") as stream:
        for row in args.rows:
            try:
                record = audit(row, args.results, args.survey, args.cache_dir, args.truth_dir)
                if record["issues"]:
                    failed.append(row)
            except (OSError, KeyError, ValueError, AssertionError) as error:
                record = dict(row=row, error=type(error).__name__, detail=str(error).replace(str(args.cache_dir), "cache")
                              .replace(str(args.results), "results").replace(str(args.truth_dir), "injection"))
                failed.append(row)
            print(json.dumps(record, allow_nan=False), file=stream, flush=True)
    if failed:
        raise SystemExit(f"Unverified or mismatched rows: {failed}")

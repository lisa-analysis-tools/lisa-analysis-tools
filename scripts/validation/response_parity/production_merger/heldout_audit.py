"""Audit a held-out catalogue directory and summarize measured policy and route counts."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path


def audit(directory, indices):
    summaries, violations = [], []
    signature = None
    for i in indices:
        path = directory / f"row-{i:02d}.jsonl"
        with path.open() as stream:
            setup, *body, done = [json.loads(line) for line in stream]
        if (
            setup["kind"] != "setup"
            or done["kind"] != "complete"
            or setup["row"] != i
            or done["row"] != i
        ):
            raise ValueError(f"{path}: incomplete or misidentified receipt")
        configuration = {
            key: setup[key]
            for key in (
                "seed",
                "draws_per_scale",
                "correction_backend",
                "budget",
                "edge_seconds",
                "source_sha256",
                "binary_sha256",
                "driver_sha256",
            )
        }
        configuration["merger_response"] = setup["settings"]["merger_response"]
        configuration["backend"] = setup["backend"]["requested_backend"]
        if signature is None:
            signature = configuration
        if signature != configuration:
            raise ValueError(f"{path}: executable or settings changed within the cohort")
        all_draws = {(r["label"], r["scale"]) for r in setup["heldout"]}
        if len(all_draws) != 2 * setup["draws_per_scale"] or len(
            {tuple(r["theta"]) for r in setup["heldout"]}
        ) != len(all_draws):
            raise ValueError(f"{path}: duplicate or missing held-out draw")
        expected = all_draws | {("reference", 0)}
        oracles = [r for r in body if r["kind"] == "oracle"]
        if (
            {(r["label"], r["scale"]) for r in oracles} != expected
            or len(oracles) != len(expected)
            or done["original_waveform_evaluations"] != len(expected)
        ):
            raise ValueError(f"{path}: wrong independent waveform count")
        reference = next(r for r in oracles if r["scale"] == 0)
        if (
            configuration["backend"] == "cpu"
            and configuration["merger_response"] == "production"
            and reference["pixel_sha256"] != setup["reference_sha256"]
        ):
            raise ValueError(f"{path}: archived bounded reference pixels changed")
        corrections = [r for r in body if r["kind"] == "correction"]
        policies = ("full", "stride2", "keep7of8")
        if setup["paired_jax"]:
            policies += tuple("jax_" + p for p in policies)
        if {r["policy"] for r in corrections} != set(policies):
            raise ValueError(f"{path}: unexpected policy coverage")
        primary = {(r["policy"], r["label"], r["scale"]): r for r in corrections}
        full_knots = {}
        for policy in policies:
            paired = policy.startswith("jax_")
            corr = [r for r in corrections if r["policy"] == policy]
            if {(r["label"], r["scale"]) for r in corr} != expected or len(corr) != len(expected):
                raise ValueError(f"{path}: missing correction for {policy}")
            for r in corr:
                trial = r["label"], r["scale"]
                if r["accepted"] != (r["reason"] == "heterodyned") or not r["labels_equal"]:
                    raise ValueError(f"{path}: invalid route or labels")
                if (r["scale"] == 0 or not r["accepted"]) and not (
                    r["pixels_equal"] and r["weighted_error"] == 0
                ):
                    raise ValueError(f"{path}: reference or fallback is not exact")
                n = r["selected_knots"]
                if paired:
                    partner = primary[policy.removeprefix("jax_"), *trial]
                    if (
                        r["reason"] != partner["reason"]
                        or n != partner["selected_knots"]
                        or r["paired_jax_error"] is None
                        or r["paired_jax_error"] < 0
                    ):
                        raise ValueError(f"{path}: unmatched JAX/native route or knots")
                if policy == "full":
                    full_knots[trial] = n
                    if r["error_vs_full_hermite"] != 0:
                        raise ValueError(f"{path}: inconsistent full baseline")
                elif n is not None and full_knots[trial] is not None and n > full_knots[trial]:
                    raise ValueError(f"{path}: thinned fit has more detector knots than full fit")
                if r["over_budget"] != bool(
                    r["accepted"] and r["weighted_error"] > setup["budget"]
                ):
                    raise ValueError(f"{path}: inconsistent budget")
                if r["over_budget"] and r["scale"]:
                    violations.append(
                        dict(
                            row=i,
                            policy=policy,
                            scale=r["scale"],
                            label=r["label"],
                            weighted_error=r["weighted_error"],
                        )
                    )
            draws = [r for r in corr if r["scale"]]
            counts = done["outcomes"][policy]
            accepted = sum(r["accepted"] for r in draws)
            if (
                counts["accepted"],
                counts["fallback"],
                counts["accepted_over_budget"],
                counts["fallback_fraction"],
            ) != (
                accepted,
                len(draws) - accepted,
                sum(r["over_budget"] for r in draws),
                (len(draws) - accepted) / len(draws),
            ):
                raise ValueError(f"{path}: inconsistent routing counts for {policy}")
            for scale in (1, 10):
                selected = [r for r in draws if r["scale"] == scale]
                ok = [r for r in selected if r["accepted"]]
                knots = [r["selected_knots"] for r in selected if r["selected_knots"] is not None]
                ref = next(r for r in corr if not r["scale"])
                summaries.append(
                    dict(
                        row=i,
                        policy=policy,
                        scale=scale,
                        draws=len(selected),
                        accepted=len(ok),
                        fallback=len(selected) - len(ok),
                        accepted_over_budget=sum(r["over_budget"] for r in ok),
                        fallback_fraction=(len(selected) - len(ok)) / len(selected),
                        max_accepted_error=max((r["weighted_error"] for r in ok), default=None),
                        max_vs_full_hermite=max(r["error_vs_full_hermite"] for r in selected),
                        max_paired_jax_error=(
                            max(r["paired_jax_error"] for r in selected) if paired else None
                        ),
                        reference_knots=ref["selected_knots"],
                        min_proposal_knots=min(knots, default=None),
                        max_proposal_knots=max(knots, default=None),
                        routes=dict(Counter(r["reason"] for r in selected)),
                    )
                )
    return summaries, violations


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--rows", type=int, nargs="+", default=list(range(20)))
    p.add_argument("--out", type=Path, help="New CSV for per-source, per-scale summaries")
    args = p.parse_args()
    rows, failures = audit(args.directory, args.rows)
    if args.out:
        with args.out.open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            for row in rows:
                writer.writerow(dict(row, routes=json.dumps(row["routes"], sort_keys=True)))
    print(json.dumps(dict(rows=len(args.rows), violations=failures), allow_nan=False))

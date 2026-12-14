"""Audit the recorded comparisons without loading FEW, then print a Markdown summary."""

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def read(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    require(len(rows) >= 2 and rows[-1]["kind"] == "complete", f"Incomplete {path}")
    return rows


def of(rows, kind):
    return [r for r in rows if r["kind"] == kind]


def key(row):
    return row["direction"], row["scale"]


def source(directory, index, pilot):
    baseline, methods, setup, batches, unsupported, calls, phases = [], [], [], [], [], [], []
    for coverage in ["pilot"] if pilot else ["pilot", "remaining"]:
        suffix = str(index) if coverage == "pilot" else f"_remaining{index}"
        cc = read(directory / f"compare{suffix}.jsonl")
        dd = read(directory / f"dense{suffix}.jsonl")
        for r in [cc[0], dd[0]]:
            require(r["index"] == index and r.get("coverage", "pilot") == coverage, suffix)
            require(
                (r["segments"], r["dt"], r["nperseg"], r["bin_lo"], r["bin_hi_inclusive"])
                == (36, 5, 17280, 9, 8639),
                suffix,
            )
        require(cc[0]["rows"] == dd[0]["rows"], f"Physical coordinates differ in {suffix}")
        expected = [key(r) for r in cc[0]["rows"]]
        require(len(expected) == (3 if coverage == "pilot" else 29), suffix)
        require(
            [key(r) for r in of(cc, "baseline")] == expected == [key(r) for r in of(dd, "dense")],
            suffix,
        )
        (noise,) = of(cc, "noise")
        require(
            noise["noise"]["alias_correction"]
            and noise["noise"]["sensitivity_kwargs"]["convolve_window"],
            suffix,
        )
        policies = ["side60_tail64800"]
        if coverage == "pilot":
            policies += ["side30_tail64800", "side60_tail0"]
        for p in policies:
            ss = [r for r in cc if r.get("policy") == p]
            unavailable = of(ss, "unsupported")
            if unavailable:
                require(len(unavailable) == 1 and not of(ss, "heterodyne"), suffix)
                unsupported.extend(unavailable)
                continue
            (m,) = of(ss, "method_setup")
            require(
                sum(m["segment_counts"]) == 36 and m["mode"].count(2) == m["segment_counts"][2],
                suffix,
            )
            if coverage == "pilot":
                setup.append(m)
            hr = of(ss, "heterodyne")
            require([key(r) for r in hr] == expected, suffix)
            require(
                hr[0]["exact_pinned_fields"] and hr[0]["pin"]["err"] == 0,
                f"Reference differs on {suffix} {p}",
            )
            require(
                all(r["exact_pinned_fields"] for r in hr if not r["accepted"]),
                f"Fallback differs on {suffix} {p}",
            )
            if m["tail_s"]:
                require(m["mode"][-1] == 2, f"Last day is not exact on {suffix} {p}")
            methods.extend(r for r in hr if r["scale"])
        for p in [
            "direct",
            *(p for p in policies if any(r.get("policy") == p for r in of(cc, "method_setup"))),
        ]:
            group = [r for r in of(cc, "batch") if r["policy"] == p]
            require([r["order"] for r in group] == [[1, 2], [2, 1]], suffix)
            require(
                all(
                    r["identical"] == [True, True] and r["route_equal"] is not False for r in group
                ),
                f"Batch identity failed on {suffix} {p}",
            )
            batches.extend(group)
        br = of(cc, "baseline")
        require(
            all(r["exact_counts"] == [0, 0, 36] and sum(r["direct_counts"]) == 36 for r in br),
            suffix,
        )
        if coverage == "remaining":
            require(
                br[0]["direct_vs_dense"] == baseline[0]["direct_vs_dense"],
                f"Repeated reference differs on {index}",
            )
        baseline.extend(br if coverage == "pilot" else br[1:])
        calls.extend(of(dd, "dense"))
        phases.extend([dd[-1], cc[-1]])
    keys = [key(r) for r in baseline[1:]]
    counts = Counter(s for d, s in keys)
    require(
        len(keys) == len(set(keys)) and counts == {1: 1 if pilot else 15, 10: 1 if pilot else 15},
        index,
    )
    return dict(
        baseline=baseline,
        methods=methods,
        setup=setup,
        batches=batches,
        unsupported=unsupported,
        calls=calls,
        phases=phases,
    )


def print_report(results):
    print(
        "| Source | Scale | Accepted / tried | Max accepted error, pinned | Max accepted error, free |"
        " Max accepted error, dense | Free mode changes | Direct vs dense, max | Exact free vs dense, max |"
    )
    print("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for i, data in results.items():
        for scale in [1, 10]:
            base = [r for r in data["baseline"] if r["scale"] == scale]
            hr = [
                r
                for r in data["methods"]
                if r["policy"] == "side60_tail64800" and r["scale"] == scale
            ]
            accepted = [r for r in hr if r["accepted"]]
            metrics = [
                f'{max(r[k]["err"] for r in accepted):.6g}' if accepted else "—"
                for k in ["pin", "free", "dense"]
            ]
            nmode = sum(not r["reference_modes_match"] for r in base)
            print(
                f'| {i} | {scale} | {len(accepted)} / {len(base)} | {" | ".join(metrics)} | {nmode} | '
                f'{max(r["direct_vs_dense"]["err"] for r in base):.6g} | {max(r["free_vs_dense"]["err"] for r in base):.3g} |'
            )
    print(
        "\n| Source | Reference direct error | Reference mismatch | Table width (bins) |"
        " Zero / table / exact days | Complex values per day | Table bytes | Highest phase RSS (GiB) |"
    )
    print("|---:|---:|---:|---:|---:|---:|---:|---:|")
    for i, d in results.items():
        m = next((r for r in d["setup"] if r["policy"] == "side60_tail64800"), None)
        r = d["baseline"][0]["direct_vs_dense"]
        vals = (
            [
                m["width_bins"],
                "/".join(map(str, m["segment_counts"])),
                m["elements_per_day"],
                m["table_bytes"],
            ]
            if m
            else ["—"] * 4
        )
        largest = max(r["peak_rss_bytes"] for r in d["phases"]) / 2**30
        print(
            f'| {i} | {r["err"]:.6g} | {r["mismatch"]:.3g} | {" | ".join(map(str,vals))} | {largest:.2f} |'
        )
    bases = [r for d in results.values() for r in d["baseline"] if r["scale"]]
    methods = [
        r for d in results.values() for r in d["methods"] if r["policy"] == "side60_tail64800"
    ]
    accepted = [r for r in methods if r["accepted"]]
    print(
        "\n| Scale | Comparison | Cases | Errors above 0.1 | Error range | Max normalized mismatch |"
    )
    print("|---:|---|---:|---:|---:|---:|")
    for scale in [1, 10]:
        base = [r for r in bases if r["scale"] == scale]
        ranked = [r for r in accepted if r["scale"] == scale]
        declined = [r for r in methods if r["scale"] == scale and not r["accepted"]]
        for name, group, control in [
            ("Accepted vs pinned", ranked, "pin"),
            ("Accepted vs free", ranked, "free"),
            ("Guard fallback vs free", declined, "free"),
            ("Direct vs dense", base, "direct_vs_dense"),
            ("Exact free vs dense", base, "free_vs_dense"),
        ]:
            if group:
                errors = [r[control]["err"] for r in group]
                angles = [
                    r[control]["mismatch"] for r in group if r[control]["mismatch"] is not None
                ]
                angle = f"{max(angles):.5g}" if angles else "undefined"
                print(
                    f"| {scale} | {name} | {len(group)} | {sum(e>.1 for e in errors)} | "
                    f"{min(errors):.5g}–{max(errors):.5g} | {angle} |"
                )
    print(
        "\n| Nominal scale | Pinned displacement range | Free displacement range | Dense displacement range |"
    )
    print("|---:|---:|---:|---:|")
    for scale in [1, 10]:
        base = [r for r in bases if r["scale"] == scale]
        bounds = [
            f"{min(r[k] for r in base):.5g}–{max(r[k] for r in base):.5g}"
            for k in ["step_pin", "step_free", "step_dense"]
        ]
        print(f'| {scale} | {" | ".join(bounds)} |')
    den = [r["call_s"] for d in results.values() for r in d["calls"] if r["scale"]]
    timing = [
        ("Independent dense", den),
        ("All-exact pinned", [r["exact_pin_s"] for r in bases]),
        ("All-exact free", [r["exact_free_s"] for r in bases]),
        ("Direct sparse", [r["direct_s"] for r in bases]),
        ("Accepted heterodyne", [r["call_s"] for r in accepted]),
        ("Guard fallback", [r["call_s"] for r in methods if not r["accepted"]]),
    ]
    print("\n| Non-reference singleton | Calls | Min / median / max (s) |\n|---|---:|---:|")
    for label, vals in timing:
        if vals:
            print(
                f"| {label} | {len(vals)} | {min(vals):.3g} / {median(vals):.3g} / {max(vals):.3g} |"
            )
    print(
        "\n| Policy | Pilot accepted / scored | Max accepted pinned error | Max accepted free error |"
    )
    print("|---|---:|---:|---:|")
    for p in ["side60_tail64800", "side30_tail64800", "side60_tail0"]:
        rows = [
            r
            for d in results.values()
            for r in d["methods"]
            if r["policy"] == p and r["direction"] == "random 0"
        ]
        a = [r for r in rows if r["accepted"]]
        val = [f'{max(r[k]["err"] for r in a):.6g}' if a else "—" for k in ["pin", "free"]]
        print(f'| {p} | {len(a)} / {len(rows)} | {" | ".join(val)} |')
    print(
        f"\n{len(accepted)}/{len(bases)} proposals accepted on the default policy, "
        f'{sum(r["pin"]["err"] > .1 for r in accepted)} accepted pinned errors and '
        f'{sum(r["free"]["err"] > .1 for r in accepted)} accepted free errors above 0.1. '
        f'{sum(len(d["unsupported"]) for d in results.values())} unsupported reference setups. '
        f'{sum(len(d["batches"]) for d in results.values())} reordered or forward batch calls checked.'
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory", type=Path, default=Path(__file__).parent)
    p.add_argument("--indices", nargs="+", type=int, choices=range(8), default=range(8))
    p.add_argument(
        "--pilot",
        action="store_true",
        help="audit the mixed pilot without the remaining directions",
    )
    args = p.parse_args()
    print_report({i: source(args.directory, i, args.pilot) for i in args.indices})

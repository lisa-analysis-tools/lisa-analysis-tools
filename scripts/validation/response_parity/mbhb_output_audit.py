"""Audit matched physical pixels and report all-source weighted errors from JSONL receipts."""
import argparse
import json
import math
from pathlib import Path
from statistics import median


def read(path):
    records = list(map(json.loads, path.read_text().splitlines()))
    if records[-1]["kind"] != "complete":
        raise ValueError(f"{path.name}: incomplete physical run")
    return records


def verify(folder):
    columns = {s: [[], []] for s in (0, 1, 10)}
    for row in range(20):
        data = read(folder / "catalogue" / f"row-{row:02d}.jsonl")
        setup = data[0]
        points = data[1:-1]
        assert setup["row"] == row and [p["scale"] for p in points] == [0, 1, 10]
        if row in (17, 19):
            detailed = read(folder / f"row-{row:02d}.jsonl")
            assert detailed[0]["local_origin_s"] == setup["local_origin_s"]
            assert detailed[0]["detector_grid_sha256"] == setup["grid_sha256"]
            merger_archive = read(Path(__file__).resolve().parent / "production_merger" / f"row-{row:02d}.jsonl")
            merger_points = {r["scale"]: r for r in merger_archive if r["kind"] == "comparison"}
            for point in points:
                scale = point["scale"]
                bounded = merger_points[scale]
                assert bounded["theta_sha256"] == point["theta_sha256"]
                assert bounded["production_sha256"] == point["production_sha256"]
                assert len(point["bounded_local_sha256"]) == 64
                assert point["bounded_local"]["full"] >= 0
                assert not scale or point["bounded_local_change"]["full"] >= 0
                ref = next(p for p in detailed if p["kind"] == "point" and p["scale"] == scale)
                assert ref["production"]["pixel_sha256"] == point["production_sha256"]
                assert ref["theta_sha256"] == point["theta_sha256"]
                for clock in ("ordinary", "local"):
                    fit = next(p for p in detailed if p["kind"] == "fit" and p["scale"] == scale
                               and p["factor"] == 1 and p["clock"] == clock)
                    assert fit["pixel_sha256"] == point[clock+"_sha256"], (row, scale, clock)
        values = []
        for point in points:
            scale = point["scale"]
            suffix = "_change" if scale else ""
            for i, clock in enumerate(("ordinary", "local")):
                v = point[clock+suffix]["full"]
                columns[scale][i].append(v)
                values.append(f"{v:.5g}")
        print("|", row, "|", " | ".join(values), "|")
    for scale, (ordinary, local) in columns.items():
        gains = [i for i in range(20) if local[i] < ordinary[i]]
        print(f"scale {scale}: medians {median(ordinary):.6g} / {median(local):.6g}, "
              f"maxima {max(ordinary):.6g} / {max(local):.6g}, improved {len(gains)}/20")


VARIANTS = ("a ordinary+default", "b local+default", "c ordinary+bounded", "d local+bounded")
PARTS = ("full", "before_merger", "merger_days")


def split_segments(record, segments):
    """Full / before-merger / merger-day errors from a production_merger per-day error list."""
    power = [e * e for e in record["segment_error"]]
    full = math.sqrt(sum(power))
    if not math.isclose(full, record["weighted_error"], rel_tol=1e-9):
        raise ValueError("Per-day errors do not add up to the weighted error")
    return dict(full=record["weighted_error"], before_merger=math.sqrt(sum(power[:min(segments)])),
                merger_days=math.sqrt(sum(power[s] for s in segments)))


def verify_combined(folder):
    """Four clock/merger variants per row from the frozen, step-2, production_merger and combined receipts."""
    merger_dir = Path(__file__).resolve().parent / "production_merger"
    table = {}
    same_local = []
    for row in range(20):
        data = read(folder / "combined" / f"row-{row:02d}.jsonl")
        step2 = read(folder / "catalogue" / f"row-{row:02d}.jsonl")
        setup, points, old_points = data[0], data[1:-1], step2[1:-1]
        assert setup["row"] == row and [p["scale"] for p in points] == [0, 1, 10]
        for key in ("local_origin_s", "grid_sha256", "direct_record_sha256", "source_sha256"):
            assert setup[key] == step2[0][key], (row, key)
        merger_points = {r["scale"]: r for r in read(merger_dir / f"row-{row:02d}.jsonl")
                         if r["kind"] == "comparison"}
        ref_day = points[0]["merger_day"]
        for point, old in zip(points, old_points):
            scale = point["scale"]
            bounded = merger_points[scale]
            assert bounded["theta_sha256"] == point["theta_sha256"] == old["theta_sha256"], (row, scale)
            assert bounded["production_sha256"] == point["production_sha256"] == old["production_sha256"], (row, scale)
            for key in ("merger_day", "ordinary_sha256", "ordinary", "ordinary_change"):
                assert point[key] == old[key], (row, scale, key)
            assert len(point["bounded_local_sha256"]) == 64
            if "bounded_local_sha256" in old:
                assert point["bounded_local_sha256"] == old["bounded_local_sha256"], (row, scale, "bounded_local")
            same_local.append(point["local_sha256"] == old["local_sha256"]
                              and all(point[k] == old[k] for k in ("local", "local_change")))
            suffix = "_change" if scale else ""
            days = sorted({ref_day, point["merger_day"]}) if scale else [point["merger_day"]]
            values = (old["ordinary" + suffix], old["local" + suffix],
                      split_segments(bounded["change" if scale else "absolute"], days),
                      point["bounded_local" + suffix])
            for variant, value in zip(VARIANTS, values):
                for part in PARTS:
                    table.setdefault((scale, part, variant), []).append(value[part])
    for scale in (0, 1, 10):
        label = "reference" if scale == 0 else f"{scale}x change"
        print(f"\n{label}: a ordinary+default / b local+default / c ordinary+bounded / d local+bounded")
        print("| Source | " + " | ".join(PARTS) + " |")
        for row in range(20):
            cells = (" / ".join(f"{table[(scale, part, v)][row]:.4g}" for v in VARIANTS) for part in PARTS)
            print(f"| {row} | " + " | ".join(cells) + " |")
        for part in PARTS:
            for variant in VARIANTS:
                values = table[(scale, part, variant)]
                worst = max(range(20), key=values.__getitem__)
                above = [i for i in range(20) if values[i] > 0.1]
                print(f"{label} {part} {variant}: median {median(values):.4g}, "
                      f"max {values[worst]:.4g} (source {worst}), above 0.1: {len(above)} {above}")
    if not all(same_local):
        raise ValueError("Local-clock pixels or errors differ from the step-2 receipts")
    print("\nAll 60 parameter and production digests match production_merger and step 2; "
          "local-clock pixels and errors match step 2 at all 60 points.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--combined", action="store_true",
                   help="audit FOLDER/combined (local clock + bounded merger) against the other three variants")
    ns = p.parse_args()
    (verify_combined if ns.combined else verify)(ns.folder)

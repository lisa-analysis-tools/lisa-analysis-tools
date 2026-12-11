"""Audit matched physical pixels and report all-source weighted errors from JSONL receipts."""
import argparse
import json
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


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    verify(p.parse_args().folder)

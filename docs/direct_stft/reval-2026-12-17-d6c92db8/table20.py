"""Tabulate all MBHB re-validation receipts (read-only): one line per source and tol."""
import json
import re
import sys
from pathlib import Path

TMP = Path("/Users/alessandrosantini/.claude/jobs/c75107a3/tmp/reval")
D = Path(sys.argv[1])

walls = {}
for out in sorted(TMP.glob("stage*-mbh*.out")):
    for m in re.finditer(r"row (\d+): exit (\d+), wall (\d+) s", out.read_text()):
        walls[int(m.group(1))] = (int(m.group(2)), int(m.group(3)))


def peak_rss(row):
    log = TMP / "logs" / f"mbh-row-{row:02d}.log"
    m = re.search(r"(\d+)\s+maximum resident set size", log.read_text()) if log.exists() else None
    return int(m.group(1)) if m else None


print("| row | tol | within_tol | worst-seg L2 | err vs same-track dense (worst seg) | direct vs py | onfly vs py "
      "| evals/dense | repl segs | mm vs py | exit | wall s | peak RSS GiB | gate 1e-5 |")
print("|---" * 14 + "|")
for path in sorted(D.glob("row-*.jsonl")):
    recs = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    kinds = [r["kind"] for r in recs]
    row = int(path.stem.split("-")[1])
    base = next(r for r in recs if r["kind"] == "baseline")
    comp = next(r for r in recs if r["kind"] == "complete") if "complete" in kinds else None
    exit_code, wall = walls.get(row, (None, None))
    rss = peak_rss(row)
    for r in sorted((r for r in recs if r["kind"] == "comparison"), key=lambda r: r["tol"]):
        dv = r["direct_vs"]
        same = dv["same_tracks_dense"]
        checked = [r["core_vs_dense"], same, dv["onfly"]]
        l2 = max(m["worst_segment_l2"] for m in checked)
        segs = same["segment_weighted_error"]
        worst = max(range(len(segs)), key=segs.__getitem__)
        err = same["err_vs_ref"]
        gate = ""
        if r["tol"] == 1e-5:
            gate = "PASS" if (r["within_tol"] and err <= 0.1) else "FAIL"
        print(f"| {row} | {r['tol']:g} | {r['within_tol']} | {l2:.3g} | {err:.4g} ({worst}) "
              f"| {dv['pyresponse']['err_vs_ref']:.4g} | {base['onfly_vs_pyresponse']['err_vs_ref']:.4g} "
              f"| {r['evaluation_fraction']:.4f} | {r['stats'].get('replacement_segments')} "
              f"| {dv['pyresponse'].get('mismatch', float('nan')):.2g} | {exit_code} | {wall} "
              f"| {rss / 2**30 if rss else float('nan'):.2f} | {gate} |")
    if comp is None:
        print(f"| {row} | INCOMPLETE receipt |")

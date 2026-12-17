"""Tabulate the phase-2 EMRI receipts of one folder: dense<i>.jsonl, direct<i>.jsonl, band<i>.jsonl,
brick<i>.jsonl. Per source: a setup line, the dense rows, the default rows (gate: weighted error vs
dense production <= 0.1), batch, control, band, brick, and one PASS/FAIL line (budget on every
default row + the enforced checks the driver records in "failures")."""
import json
import sys
from pathlib import Path

D = Path(sys.argv[1])
BUDGET = 0.1


def rows(p):
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def g(x, fmt=".4g"):
    return "None" if x is None else format(x, fmt)


def gib(b):
    return "?" if b is None else f"{b / 2**30:.2f} GiB"


for i in range(8):
    dense, direct, band, brick = (rows(D / f"{k}{i}.jsonl") for k in ("dense", "direct", "band", "brick"))
    if not (dense or direct or band or brick):
        continue
    print(f"=== source {i}")
    for r in dense:
        if r["kind"] == "dense":
            print(f"  dense    scale {r['scale']:2d} ({r['direction']}) call {r['call_s']:.2f} s, peak {gib(r['peak_rss_bytes'])}")
        elif r["kind"] == "complete":
            print(f"  dense    complete: {r['elapsed_s']:.0f} s, peak {gib(r['peak_rss_bytes'])}")
    if dense and not any(r["kind"] == "complete" for r in dense):
        print("  dense    INCOMPLETE")
    for name, rs in (("direct", direct), ("band", band)):
        setup = next((r for r in rs if r["kind"] == "setup"), None)
        if setup:
            eq = setup.get("archived_hashes_equal", {})
            print(f"  {name:6s} setup: head {setup['git_head'][:8]} settings {setup['settings']} "
                  f"acc.linear_envelope {setup['accumulator_linear_envelope']} "
                  f"ext {setup['extension_sha256'][:12]} proj {setup.get('projector_sha256', '?')[:12]} "
                  f"tracks {setup.get('tracks_sha256', '?')[:12]} equal-04ea049f {eq}")
    control = {r["row"]: r for r in direct if r["kind"] == "control"}
    for r in (r for r in direct if r["kind"] == "default"):
        c = control.get(r["row"], {})
        print(f"  default  scale {r['scale']:2d}: err {g(r['vs_dense']['err'])} "
              f"{'OK' if r['within_budget'] else 'OVER'} mm {g(r['vs_dense']['mismatch'], '.3g')} "
              f"day0 {g(r['day_err'][0], '.3g')} routes {r['routes']} modes {r['selected_modes']} "
              f"=pinned {r['modes_equal_archived_pinned']} theta= {r['theta_equals_archived']} "
              f"dense= {r['dense_equals_archived']} | recorded fill {g(c.get('vs_dense', {}).get('err'))} "
              f"(archived {g(r['archived_recorded_fill_err'])}) reproduces {c.get('reproduces_archived_pixels')} "
              f"default-vs-recorded {g(c.get('default_vs_control', {}).get('err'), '.3g')} | call {r['call_s']:.2f} s")
    for r in (r for r in direct if r["kind"] == "batch"):
        print(f"  batch    {r['order']} bitwise {r['bitwise']} call {r['call_s']:.2f} s")
    defaults = {r["row"]: r["pixels_sha256"] for r in direct if r["kind"] == "default"}
    for r in (r for r in band if r["kind"] == "band_reference"):
        same = defaults.get(r["row"]) == r["pixels_sha256"] if defaults else None
        print(f"  band ref scale {r['scale']:2d}: err {g(r['vs_dense']['err'])} pixels = direct{i} default: {same}")
    for r in (r for r in band if r["kind"] == "band"):
        print(f"  band     n_side {r['n_side']} scale {r['scale']:2d}: err {g(r['vs_dense']['err'])} "
              f"vs default {g(r['vs_default']['err'], '.3g')} call {r['call_s']:.2f} s routes {r['routes']}")
    for b in brick:
        print(f"  brick    dense {b['dense_vs_brick']['err']:.3f}, direct {g(b.get('direct_vs_brick', {}).get('err'), '.3f')}, "
              f"direct vs dense {g(b.get('direct_vs_dense', {}).get('err'))}; after day 1: dense "
              f"{b['dense_vs_brick']['after_first_day_err']:.3f} direct "
              f"{g(b.get('direct_vs_brick', {}).get('after_first_day_err'), '.3f')}")
    verdicts = []
    for name, rs in (("direct", direct), ("band", band)):
        if not rs:
            continue
        done = next((r for r in rs if r["kind"] == "complete"), None)
        if done is None:
            verdicts.append(f"{name} INCOMPLETE")
            continue
        fails = done.get("failures", [])
        print(f"  {name:6s} complete: {done['elapsed_s']:.0f} s, peak {gib(done['peak_rss_bytes'])}, "
              f"budget_ok {done.get('budget_ok')}, failures {fails}")
        if name == "direct":
            why = [w for w, bad in (("budget", not done.get("budget_ok")), ("enforced checks", fails)) if bad]
            verdicts.append("direct PASS" if not why else f"direct FAIL ({', '.join(why)})")
        else:
            verdicts.append(f"band checks {'ok' if not fails else 'FAILED'} (budget not gated)")
    print(f"  verdict  {'; '.join(verdicts) or 'no direct receipt'}")

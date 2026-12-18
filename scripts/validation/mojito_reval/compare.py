"""Tabulate a Mojito re-validation run next to the 2026-12-17 CPU receipts and apply their gate.

    compare.py [--mbh DIR] [--emri DIR] [--cpu-mbh DIR] [--cpu-emri DIR]

DIR is the ``--out`` of ``run_mbh.sh`` / ``run_emri.sh``; the CPU receipts default to the tracked
as-run folders. Markdown on stdout; exit 1 on a gate failure, 2 on a usage error.

Gate (the CPU run's; README.md here):

* MBHB, per source and sampler: at ``tol=1e-5``, ``within_tol`` and the noise-weighted error
  against the dense template of the same backend on the same tracks <= 0.1; a complete receipt.
* EMRI, per source: the noise-weighted error of every default row against the dense production
  template of the same backend <= 0.1 (``budget_ok``); the driver's enforced checks (``failures``
  empty), re-derived here from the records under the backend's check policy; complete dense,
  direct and brick receipts.

Each error is shown with its difference from the CPU receipt (this run minus CPU; native and JAX
samplers against the CPU array receipt). The differences are reported, never gated.
"""

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
from emri_direct_defaults import BACKEND_INDEPENDENT_CHECKS, BUDGET, CPU_ARCHIVE_CHECKS  # noqa: E402

CPU_MBH = ROOT / "docs/direct_stft/reval-2026-12-17-d6c92db8"
CPU_EMRI = ROOT / "scripts/validation/emri_run2_results/reval-2026-12-17-d6c92db8"
GATE_TOL = 1e-5  # the MBHB tolerance the CPU run gated; 1e-4 is a diagnostic


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def first(recs, kind):
    return next((r for r in recs if r.get("kind") == kind), None)


def delta(new, old):
    return None if new is None or old is None else new - old


def num(x, spec=".4g"):
    return "n/a" if x is None else format(x, spec)


def cell(new, old):
    d = delta(new, old)
    return f"{num(new)} ({'n/a' if d is None else '0' if d == 0 else format(d, '+.2e')})"


class Deltas:
    """The largest |this run - CPU| of each error, with where it occurs."""

    def __init__(self):
        self.worst = {}

    def add(self, metric, where, new, old):
        d = delta(new, old)
        if d is not None and (metric not in self.worst or abs(d) > abs(self.worst[metric][0])):
            self.worst[metric] = (d, where)

    def report(self):
        print("\n## Largest |this run - CPU receipt| per error (reported, not gated)\n")
        print("| error | this run - CPU | where |\n|---|---|---|")
        for metric, (d, where) in self.worst.items():
            print(f"| {metric} | {d:+.3e} | {where} |")
        if self.worst:
            metric, (d, where) = max(self.worst.items(), key=lambda kv: abs(kv[1][0]))
            print(f"\nmax |this run - CPU| over all errors: {abs(d):.3e} ({metric}, {where})")


# ------------------------------------------------------------------------------------------------
# MBHB
# ------------------------------------------------------------------------------------------------
def mbh_metrics(comparison, baseline):
    dv = comparison["direct_vs"]
    same, core = dv["same_tracks_dense"], comparison["core_vs_dense"]
    return {
        "err vs same-track dense": same["err_vs_ref"],
        "worst-segment L2": max(m["worst_segment_l2"] for m in (core, same, dv["onfly"])),
        "direct err vs pyResponse": dv["pyresponse"]["err_vs_ref"],
        "direct mismatch vs pyResponse": dv["pyresponse"]["mismatch"],
        "direct err vs on-the-fly": dv["onfly"]["err_vs_ref"],
        "core err vs dense": core["err_vs_ref"],
        "on-the-fly err vs pyResponse": baseline["onfly_vs_pyresponse"]["err_vs_ref"],
        "dense err vs on-the-fly": baseline["dense_vs_onfly"]["err_vs_ref"],
    }


def compare_mbh(new_dir, cpu_dir, deltas, failures):
    files = sorted(new_dir.glob("row-*.jsonl"))
    print(f"# MBHB direct STFT: {new_dir}\n")
    if not files:
        failures.append(f"MBHB: no row-RR.jsonl in {new_dir}")
        return
    runs = [first(records(p), "run") or {} for p in files]
    print(f"backend {sorted({str(r.get('requested_backend')) for r in runs})}, commit "
          f"{sorted({str(r.get('commit'))[:8] for r in runs})}, CPU receipts {cpu_dir}\n")
    print("Cells: this run (this run - CPU array receipt at the same tol). Gate at tol 1e-5: "
          "within_tol and err vs same-track dense <= 0.1.\n")
    print("| row | sampler | tol | within_tol (CPU) | err vs same-track dense | worst-seg L2 | direct vs py "
          "| on-the-fly vs py | mm vs py | evals/dense (CPU) | pyResponse pixels = CPU | gate |")
    print("|---" * 12 + "|")
    for path, run in zip(files, runs):
        recs = records(path)
        row = int(path.stem.split("-")[1])
        base, done = first(recs, "baseline"), first(recs, "complete")
        cpu = records(cpu_dir / path.name)
        cpu_base = first(cpu, "baseline")
        cpu_by_tol = {r["tol"]: r for r in cpu if r.get("kind") == "comparison" and r["family_backend"] == "array"}
        if done is None:
            failures.append(f"MBHB row {row}: no complete record (crash or still running)")
        samplers = run.get("family_backends") or []
        comps = [r for r in recs if r.get("kind") == "comparison"]
        for sampler in samplers:
            if not any(r["family_backend"] == sampler and r["tol"] == GATE_TOL for r in comps):
                failures.append(f"MBHB row {row} {sampler}: no comparison at tol {GATE_TOL:g}")
        if base is None:
            failures.append(f"MBHB row {row}: no baseline record")
            continue
        same_pixels = (cpu_base is not None
                       and base["pyresponse_pixel_sha256"] == cpu_base["pyresponse_pixel_sha256"])
        order = {name: k for k, name in enumerate(samplers)}
        for r in sorted(comps, key=lambda r: (order.get(r["family_backend"], 99), r["tol"])):
            sampler, tol = r["family_backend"], r["tol"]
            m = mbh_metrics(r, base)
            c = cpu_by_tol.get(tol)
            mc = mbh_metrics(c, cpu_base) if c is not None and cpu_base is not None else {}
            for key, value in m.items():
                deltas.add(f"MBHB {key}", f"row {row} {sampler} tol {tol:g}", value, mc.get(key))
            gate = ""
            if tol == GATE_TOL:
                err = m["err vs same-track dense"]
                ok = bool(r["within_tol"]) and err is not None and err <= BUDGET
                gate = "PASS" if ok else "FAIL"
                if not ok:
                    failures.append(f"MBHB row {row} {sampler}: within_tol {r['within_tol']}, "
                                    f"err vs same-track dense {num(err)} (budget {BUDGET})")
            print(f"| {row} | {sampler} | {tol:g} | {r['within_tol']} ({c['within_tol'] if c else 'n/a'}) "
                  f"| {cell(m['err vs same-track dense'], mc.get('err vs same-track dense'))} "
                  f"| {cell(m['worst-segment L2'], mc.get('worst-segment L2'))} "
                  f"| {cell(m['direct err vs pyResponse'], mc.get('direct err vs pyResponse'))} "
                  f"| {cell(m['on-the-fly err vs pyResponse'], mc.get('on-the-fly err vs pyResponse'))} "
                  f"| {cell(m['direct mismatch vs pyResponse'], mc.get('direct mismatch vs pyResponse'))} "
                  f"| {r['evaluation_fraction']:.4f} ({num(c['evaluation_fraction'] if c else None)}) "
                  f"| {same_pixels} | {gate} |")


# ------------------------------------------------------------------------------------------------
# EMRI
# ------------------------------------------------------------------------------------------------
def emri_checks(direct):
    """Each check of the direct driver, re-derived from its records: name -> results."""
    checks = {name: [] for name in (*BACKEND_INDEPENDENT_CHECKS, *CPU_ARCHIVE_CHECKS)}
    setup = first(direct, "setup")
    if setup is not None:
        for key in ("extension_sha256", "projector_sha256", "tracks_sha256"):
            checks[key].append(bool(setup["archived_hashes_equal"][key]))
    for r in direct:
        if r.get("kind") == "default":
            checks["theta"].append(bool(r["theta_equals_archived"]))
            checks["dense_pixels"].append(bool(r["dense_equals_archived"]))
        elif r.get("kind") == "batch":
            checks["batch_bitwise"].append(bool(r["all_bitwise"]))
        elif r.get("kind") == "control":
            checks["control_pixels"].append(bool(r["reproduces_archived_pixels"]))
    return checks


def policy_of(backend):
    return {**{n: "enforced" for n in BACKEND_INDEPENDENT_CHECKS},
            **{n: "enforced" if backend == "cpu" else "reported" for n in CPU_ARCHIVE_CHECKS}}


def show_checks(checks, names):
    return ", ".join(f"{n} {sum(checks[n])}/{len(checks[n])}" if checks[n] else f"{n} not run" for n in names) or "-"


def compare_emri(new_dir, cpu_dir, deltas, failures):
    print(f"\n# EMRI direct STFT at the library defaults: {new_dir}\n")
    sources = sorted({int(p.stem[len(k):]) for k in ("dense", "direct", "brick")
                      for p in new_dir.glob(f"{k}[0-9].jsonl")})
    if not sources:
        failures.append(f"EMRI: no dense<i>/direct<i>/brick<i>.jsonl in {new_dir}")
        return
    print(f"CPU receipts {cpu_dir}. Cells: this run (this run - CPU receipt). Gate: every default "
          f"err <= {BUDGET}, enforced checks hold, receipts complete. Check columns: passed/run.\n")
    print("| src | backend | default err, scale 0 / 1 / 10 | budget_ok | enforced checks | CPU-archive checks "
          "| control err, scale 0 / 1 / 10 | default - control err (max) | dense / direct vs L1 | default pixels = CPU "
          "| gate |")
    print("|---" * 11 + "|")
    for i in sources:
        dense, direct, brick = (records(new_dir / f"{k}{i}.jsonl") for k in ("dense", "direct", "brick"))
        cpu_direct, cpu_brick = (records(cpu_dir / f"{k}{i}.jsonl") for k in ("direct", "brick"))
        setup, done = first(direct, "setup"), first(direct, "complete")
        dense_setup = first(dense, "setup") or {}
        backend = (setup or {}).get("backend", dense_setup.get("backend"))
        policy = policy_of(backend)
        bad = []
        if first(dense, "complete") is None:
            bad.append("dense receipt incomplete")
        if done is None:
            bad.append("direct receipt incomplete")
        if not brick:
            bad.append("brick receipt missing")
        if setup is not None and "check_policy" in setup and setup["check_policy"] != policy:
            bad.append(f"driver check policy {setup['check_policy']} differs from {policy}")
        if dense_setup and setup is not None and dense_setup.get("backend") != backend:
            bad.append(f"dense backend {dense_setup.get('backend')} differs from direct backend {backend}")
        if done is not None and done["failures"]:
            bad.append(f"driver failures {done['failures']}")
        checks = emri_checks(direct)
        enforced = [n for n in checks if policy[n] == "enforced"]
        reported = [n for n in checks if policy[n] == "reported"]
        for n in enforced:
            if not checks[n] or not all(checks[n]):
                bad.append(f"enforced check {n}: {sum(checks[n])}/{len(checks[n])}")
        defaults = sorted((r for r in direct if r.get("kind") == "default"), key=lambda r: r["row"])
        cpu_defaults = {r["row"]: r for r in cpu_direct if r.get("kind") == "default"}
        if len(defaults) != 3:
            bad.append(f"{len(defaults)} default rows, expected 3")
        over = [r["scale"] for r in defaults if not r["vs_dense"]["err"] <= BUDGET]
        if over or not (done or {}).get("budget_ok"):
            bad.append(f"budget: budget_ok {(done or {}).get('budget_ok')}, over {BUDGET} at scales {over}")
        cells = []
        for r in defaults:
            c = cpu_defaults.get(r["row"], {})
            where = f"src {i} scale {r['scale']}"
            for key in ("err", "mismatch"):
                deltas.add(f"EMRI default {key} vs dense", where, r["vs_dense"][key], c.get("vs_dense", {}).get(key))
            cells.append(cell(r["vs_dense"]["err"], c.get("vs_dense", {}).get("err")))
        cpu_controls = {r["row"]: r for r in cpu_direct if r.get("kind") == "control"}
        control_cells, gap = [], None
        for r in sorted((r for r in direct if r.get("kind") == "control"), key=lambda r: r["row"]):
            c = cpu_controls.get(r["row"], {})
            where = f"src {i} scale {r['scale']}"
            deltas.add("EMRI control err vs dense", where, r["vs_dense"]["err"], c.get("vs_dense", {}).get("err"))
            deltas.add("EMRI default - control err", where, r["default_vs_control"]["err"],
                       c.get("default_vs_control", {}).get("err"))
            control_cells.append(cell(r["vs_dense"]["err"], c.get("vs_dense", {}).get("err")))
            gap = max(gap or 0.0, r["default_vs_control"]["err"])
        brick_cell = "missing"
        if brick:
            b, cb = brick[0], (cpu_brick[0] if cpu_brick else {})
            for key in ("dense_vs_brick", "direct_vs_brick"):
                for sub in ("err", "after_first_day_err"):
                    deltas.add(f"EMRI {key} {sub}", f"src {i}", b.get(key, {}).get(sub), cb.get(key, {}).get(sub))
            deltas.add("EMRI direct vs dense (brick record) err", f"src {i}",
                       b.get("direct_vs_dense", {}).get("err"), cb.get("direct_vs_dense", {}).get("err"))
            brick_cell = (f"{cell(b['dense_vs_brick']['err'], cb.get('dense_vs_brick', {}).get('err'))} / "
                          f"{cell(b.get('direct_vs_brick', {}).get('err'), cb.get('direct_vs_brick', {}).get('err'))}")
        same_pixels = sum(r["pixels_sha256"] == cpu_defaults.get(r["row"], {}).get("pixels_sha256") for r in defaults)
        failures.extend(f"EMRI src {i}: {why}" for why in bad)
        print(f"| {i} | {backend} | {' / '.join(cells) or 'none'} | {(done or {}).get('budget_ok')} "
              f"| {show_checks(checks, enforced)} | {show_checks(checks, reported)} "
              f"| {' / '.join(control_cells) or 'none'} | {num(gap, '.3g')} | {brick_cell} "
              f"| {same_pixels}/{len(defaults)} | {'FAIL' if bad else 'PASS'} |")
        if done is not None and done.get("reported"):
            print(f"|  | reported only: {'; '.join(done['reported'])} |")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mbh", type=Path, help="run_mbh.sh output directory")
    p.add_argument("--emri", type=Path, help="run_emri.sh output directory")
    p.add_argument("--cpu-mbh", type=Path, default=CPU_MBH, help="CPU MBHB receipts (default: as-run)")
    p.add_argument("--cpu-emri", type=Path, default=CPU_EMRI, help="CPU EMRI receipts (default: as-run)")
    args = p.parse_args()
    if args.mbh is None and args.emri is None:
        p.error("give --mbh and/or --emri")
    for path in (args.mbh, args.emri, args.cpu_mbh, args.cpu_emri):
        if path is not None and not path.is_dir():
            p.error(f"{path} is not a directory")
    deltas, failures = Deltas(), []
    if args.mbh is not None:
        compare_mbh(args.mbh, args.cpu_mbh, deltas, failures)
    if args.emri is not None:
        compare_emri(args.emri, args.cpu_emri, deltas, failures)
    deltas.report()
    print(f"\n## Gate: {'FAIL' if failures else 'PASS'}\n")
    for why in failures:
        print(f"- {why}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())

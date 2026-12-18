"""Tabulate a Mojito re-validation run next to the 2026-12-17 CPU receipts and apply their gate.

    compare.py [--mbh DIR ...] [--emri DIR ...] [--allow-partial] [--cpu-mbh DIR] [--cpu-emri DIR]

DIR is the ``--out`` of ``run_mbh.sh`` / ``run_emri.sh``; repeat ``--mbh`` / ``--emri`` to merge
the directories of one census (a rerun of the remaining sources after a crash or a refusal). The
CPU receipts default to the tracked as-run folders. Markdown on stdout; exit 1 on a gate failure,
2 on a usage error.

Gate (the CPU run's; README.md here):

* Every source of the CPU receipts (MBHB rows 0-19, EMRI 0-7) is present; ``--allow-partial``
  lists the missing ones without failing.
* MBHB, per source and sampler: at ``tol=1e-5``, ``within_tol`` and the noise-weighted error
  against the dense template of the same backend on the same tracks <= 0.1; a complete receipt.
* EMRI, per source: the noise-weighted error of every default row against the dense production
  template of the same backend <= 0.1 (``budget_ok``); the driver's enforced checks (``failures``
  empty), re-derived here from the records under the backend's check policy; complete dense,
  direct and brick receipts.
* One backend per family across the merged directories.

Merging, per source: the copy holding the source's terminal record is used (MBHB: the driver's
``complete`` record, passing or not; EMRI: the brick record, or a direct receipt completed with
enforced-check failures, where ``run_emri.sh`` stops with exit 4). Copies without it (a crash or a
refused step) are not used, and are listed. With no terminal copy the source fails as incomplete.
Terminal copies of one source in two directories are refused (a gate failure, ``--allow-partial``
or not): a rerun never replaces a finished receipt, passing or failing; compare one copy only.

Each error is shown with its difference from the CPU receipt (this run minus CPU; native and JAX
samplers against the CPU array receipt). The differences are reported, never gated, and so is
whether each source's inputs equal the CPU receipt's (MBHB source grid and noise; EMRI brick file,
origin, start and segments): the CPU run read the ``mojito_light_2p5s`` release, and on other data
every difference from the CPU receipts is a data difference.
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


def merge(family, label, dirs, found, terminal, expected, allow_partial, failures):
    """Source -> the copy compared, over the directories of one census (module docstring: Merging).

    ``found(dir)`` maps each source in ``dir`` to its copy; ``terminal(source, copy)`` says whether
    the copy holds the source's terminal record. Prints the census of the family.
    """
    copies = {}
    for d in dirs:
        here = found(d)
        if not here:
            failures.append(f"{family}: no receipts in {d}")
        for source, copy in here.items():
            copies.setdefault(source, []).append(copy)
    chosen, notes = {}, []
    for source in sorted(copies):
        candidates = copies[source]
        done = [c for c in candidates if terminal(source, c)]
        if len(done) > 1:
            failures.append(f"{family} {label} {source}: refused, terminal receipts in "
                            f"{', '.join(map(str, done))}; compare one copy only")
            continue
        chosen[source] = done[0] if done else candidates[-1]
        rest = [str(c) for c in candidates if c is not chosen[source]]
        if rest:
            how = "the terminal copy" if done else "no copy is terminal: fails as incomplete"
            notes.append(f"{label} {source}: using {chosen[source]} ({how}); not used: {', '.join(rest)}")
    if not expected:
        failures.append(f"{family}: the CPU receipts hold no sources: the census cannot be checked")
    missing = sorted(set(expected) - set(copies))
    print(f"Census: {len(chosen)} of the {len(expected)} sources of the CPU receipts compared, "
          f"from {len(dirs)} director{'y' if len(dirs) == 1 else 'ies'}.\n")
    for note in notes:
        print(f"- {note}")
    if missing:
        listing = (f"{family}: {len(missing)} of {len(expected)} {label}s missing: "
                   f"{', '.join(map(str, missing))}")
        if allow_partial:
            print(f"- {listing} (allowed by --allow-partial)")
        else:
            failures.append(f"{listing} (run them, or pass --allow-partial)")
    if notes or missing:
        print()
    return chosen


def one_backend(family, backends, failures):
    known = {b for b in backends if b is not None}
    if len(known) > 1:
        failures.append(f"{family}: mixed backends {sorted(known)} in one census")


def input_diffs(entries):
    """Over (name, this run's dict, the CPU receipt's dict): ``name (no record)`` when either is
    missing, else ``name.key`` for every key whose value differs."""
    out = []
    for name, new, old in entries:
        if new is None or old is None:
            out.append(f"{name} (no record)")
        else:
            out.extend(f"{name}.{k}" for k in sorted(set(new) | set(old)) if new.get(k) != old.get(k))
    return out


def pick(record, keys):
    return None if record is None else {k: record.get(k) for k in keys}


def report_inputs(family, what, inputs):
    """Whether each source ran on the CPU run's data: reported, never gated (a different Mojito
    release makes every difference from the CPU receipts a data difference)."""
    differing = {where: d for where, d in inputs.items() if d}
    print(f"\n{family} inputs ({what}) vs the CPU receipts, reported only: "
          f"{len(inputs) - len(differing)} of {len(inputs)} sources equal.")
    for where, d in differing.items():
        print(f"- {where}: {', '.join(d)}")


# ------------------------------------------------------------------------------------------------
# MBHB
# ------------------------------------------------------------------------------------------------
def mbh_receipts(d):
    return {int(p.stem.split("-")[1]): p for p in d.glob("row-[0-9][0-9].jsonl")}


def mbh_terminal(row, path):
    return first(records(path), "complete") is not None


def vs_array_l2(comparison):
    """Worst-segment L2 of a native or JAX sampler against the array sampler (adapter and core),
    part of its ``within_tol``; None for the array sampler."""
    vs = comparison.get("vs_array_direct") or {}
    return max((m["worst_segment_l2"] for m in vs.values()), default=None)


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


def compare_mbh(dirs, cpu_dir, allow_partial, deltas, failures):
    print(f"# MBHB direct STFT: {', '.join(map(str, dirs)) or 'not given'}\n")
    chosen = merge("MBHB", "row", dirs, mbh_receipts, mbh_terminal, mbh_receipts(cpu_dir),
                   allow_partial, failures)
    files = [chosen[row] for row in sorted(chosen)]
    if not files:
        return
    runs = [first(records(p), "run") or {} for p in files]
    one_backend("MBHB", [r.get("requested_backend") for r in runs], failures)
    print(f"backend {sorted({str(r.get('requested_backend')) for r in runs})}, commit "
          f"{sorted({str(r.get('commit'))[:8] for r in runs})}, CPU receipts {cpu_dir}\n")
    print("Cells: this run (this run - CPU array receipt at the same tol). Gate at tol 1e-5: "
          "within_tol and err vs same-track dense <= 0.1. within_tol: exact empty segments and every "
          "worst-segment L2 <= tol, over core, same-track dense and on-the-fly (worst-seg L2) and, for "
          "native and JAX, the array sampler (vs array; - for array).\n")
    print("| row | sampler | tol | within_tol (CPU) | err vs same-track dense | worst-seg L2 | vs array "
          "| direct vs py | on-the-fly vs py | mm vs py | evals/dense (CPU) | pyResponse pixels = CPU | gate |")
    print("|---" * 13 + "|")
    inputs = {}
    for path, run in zip(files, runs):
        recs = records(path)
        row = int(path.stem.split("-")[1])
        base, done = first(recs, "baseline"), first(recs, "complete")
        cpu = records(cpu_dir / path.name)
        cpu_base = first(cpu, "baseline")
        src, cpu_src = first(recs, "source"), first(cpu, "source")
        inputs[f"row {row}"] = input_diffs((name, (src or {}).get(name), (cpu_src or {}).get(name))
                                           for name in ("grid", "noise"))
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
                  f"| {'-' if vs_array_l2(r) is None else num(vs_array_l2(r))} "
                  f"| {cell(m['direct err vs pyResponse'], mc.get('direct err vs pyResponse'))} "
                  f"| {cell(m['on-the-fly err vs pyResponse'], mc.get('on-the-fly err vs pyResponse'))} "
                  f"| {cell(m['direct mismatch vs pyResponse'], mc.get('direct mismatch vs pyResponse'))} "
                  f"| {r['evaluation_fraction']:.4f} ({num(c['evaluation_fraction'] if c else None)}) "
                  f"| {same_pixels} | {gate} |")
    report_inputs("MBHB", "source grid and noise", inputs)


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


def emri_receipts(d):
    """Source -> its directory: a source's dense, direct and brick receipts are one unit."""
    return {int(p.stem[len(k):]): d for k in ("dense", "direct", "brick") for p in d.glob(f"{k}[0-9].jsonl")}


def emri_terminal(i, d):
    """The brick record, or a direct receipt completed with failures (run_emri.sh exit 4)."""
    done = first(records(d / f"direct{i}.jsonl"), "complete")
    return done is not None and (bool(done["failures"]) or bool(records(d / f"brick{i}.jsonl")))


def compare_emri(dirs, cpu_dir, allow_partial, deltas, failures):
    print(f"\n# EMRI direct STFT at the library defaults: {', '.join(map(str, dirs)) or 'not given'}\n")
    chosen = merge("EMRI", "source", dirs, emri_receipts, emri_terminal, emri_receipts(cpu_dir),
                   allow_partial, failures)
    if not chosen:
        return
    backends, inputs = [], {}
    print(f"CPU receipts {cpu_dir}. Cells: this run (this run - CPU receipt). Gate: every default "
          f"err <= {BUDGET}, enforced checks hold, receipts complete. Check columns: passed/run.\n")
    print("| src | backend | default err, scale 0 / 1 / 10 | budget_ok | enforced checks | CPU-archive checks "
          "| control err, scale 0 / 1 / 10 | default - control err (max) | dense / direct vs L1 | default pixels = CPU "
          "| gate |")
    print("|---" * 11 + "|")
    for i in sorted(chosen):
        dense, direct, brick = (records(chosen[i] / f"{k}{i}.jsonl") for k in ("dense", "direct", "brick"))
        cpu_direct, cpu_brick = (records(cpu_dir / f"{k}{i}.jsonl") for k in ("direct", "brick"))
        setup, done = first(direct, "setup"), first(direct, "complete")
        dense_setup = first(dense, "setup") or {}
        backend = (setup or {}).get("backend", dense_setup.get("backend"))
        backends.append(backend)
        cpu_dense_setup = first(records(cpu_dir / f"dense{i}.jsonl"), "setup")
        inputs[f"src {i}"] = input_diffs([
            ("dense setup", pick(dense_setup or None, ("brick", "origin_after_ref_s")),
             pick(cpu_dense_setup, ("brick", "origin_after_ref_s"))),
            ("brick", pick(brick[0] if brick else None, ("brick", "t0", "segments")),
             pick(cpu_brick[0] if cpu_brick else None, ("brick", "t0", "segments"))),
        ])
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
    report_inputs("EMRI", "dense setup brick and origin_after_ref_s; brick record brick, t0, segments", inputs)
    one_backend("EMRI", backends, failures)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mbh", type=Path, action="append", default=[],
                   help="run_mbh.sh output directory; repeat to merge one census")
    p.add_argument("--emri", type=Path, action="append", default=[],
                   help="run_emri.sh output directory; repeat to merge one census")
    p.add_argument("--allow-partial", action="store_true",
                   help="list the sources of the CPU receipts that were not run instead of failing")
    p.add_argument("--cpu-mbh", type=Path, default=CPU_MBH, help="CPU MBHB receipts (default: as-run)")
    p.add_argument("--cpu-emri", type=Path, default=CPU_EMRI, help="CPU EMRI receipts (default: as-run)")
    args = p.parse_args()
    if not args.mbh and not args.emri:
        p.error("give --mbh and/or --emri")
    for path in (*args.mbh, *args.emri, args.cpu_mbh, args.cpu_emri):
        if not path.is_dir():
            p.error(f"{path} is not a directory")
    for flag, dirs in (("--mbh", args.mbh), ("--emri", args.emri)):
        real = [d.resolve() for d in dirs]
        if len(set(real)) != len(real):
            p.error(f"a {flag} directory is given twice")
    deltas, failures = Deltas(), []
    compare_mbh(args.mbh, args.cpu_mbh, args.allow_partial, deltas, failures)
    compare_emri(args.emri, args.cpu_emri, args.allow_partial, deltas, failures)
    deltas.report()
    print(f"\n## Gate: {'FAIL' if failures else 'PASS'}\n")
    for why in failures:
        print(f"- {why}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())

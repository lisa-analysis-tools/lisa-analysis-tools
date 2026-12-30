"""Command line of the speed / accuracy monitor.

    # measure (one GPU) and write RESULTS_DIR + RESULTS_DIR.html
    python -m lisatools.globalfit.speedmonitor run [--sources emri,mbh,sobbh] \\
        [--days 180,360,720] [--backend cuda13x] [--<source>-<knob> VALUE ...]

    # (re)draw the page from a results directory, e.g. one copied off the cluster
    python -m lisatools.globalfit.speedmonitor page RESULTS_DIR [OUT.html] \\
        [--baseline OLD_RESULTS_DIR]

    # the page from the per-source scripts' own outputs (directories or zips; no measuring)
    python -m lisatools.globalfit.speedmonitor ingest OUT_DIR [--emri DIR] [--mbh DIR] \\
        [--sobbh DIR.zip] [--discover DROP_DIR] [--manifest runs.json] [--baseline OLD_DIR]

``run --help`` lists every knob: the common block, then one group per source
(``--emri-*``, ``--mbh-*``, ``--sobbh-*``) carrying every option of the scripts
each source replaces. ``--preset laptop`` selects each source's CPU smoke.
Exit status of ``run``: 0, or 3 with ``--strict`` when a gating check fails or
a step errors.
"""

from __future__ import annotations

import argparse
import sys

from .config import CommonConfig, add_knob_arguments, config_from_namespace
from .sources import get_source, source_names


def _run_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m lisatools.globalfit.speedmonitor run",
                                 description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    add_knob_arguments(ap, CommonConfig, "", "common")
    for name in source_names():
        try:
            cls = get_source(name)
        except ImportError as exc:      # one broken source module must not block the others
            print(f"[speedmonitor] WARNING: source {name!r} unavailable ({exc}); its flags are "
                  "not accepted", file=sys.stderr)
            continue
        add_knob_arguments(ap, cls.Config, name, f"{name}: {cls.title}")
    return ap


def _page_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m lisatools.globalfit.speedmonitor page",
                                 description="Draw the page of a results directory.")
    ap.add_argument("results_dir")
    ap.add_argument("out", nargs="?", default=None,
                    help="output .html (default: <RESULTS_DIR>.html, beside the directory)")
    ap.add_argument("--baseline", default=None,
                    help="a previous results directory to compare against")
    return ap


def _ingest_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m lisatools.globalfit.speedmonitor ingest",
                                 description="Results directory + page from the per-source "
                                             "scripts' outputs (directories or archives).")
    ap.add_argument("out_dir", help="results directory to write (the page lands beside it)")
    for name in source_names():
        ap.add_argument(f"--{name}", default=None, action="append",
                        help=f"{name} script output directory, .zip / .tar(.gz) or one .jsonl; "
                             "repeat to merge (a later one overrides the same measurement)")
    ap.add_argument("--discover", action="append", default=[], metavar="DIR",
                    help="find the newest <source>_speed_durations_* run of each source (and a "
                         "loose mojito.jsonl) in DIR (repeatable); explicit --<source> wins")
    ap.add_argument("--manifest", default=None,
                    help="JSON {run name: {exclude: [...], notes: {source: [...]}}} applied to "
                         "the runs used")
    ap.add_argument("--baseline", default=None, help="a previous results directory")
    ap.add_argument("--exclude", action="append", default=[],
                    help="drop known-invalid measurements: SOURCE[:DAYS[:LABEL_PREFIX]] "
                         "(repeatable; e.g. emri:720, sobbh:360:src5)")
    ap.add_argument("--note", action="append", default=[],
                    help="SOURCE:TEXT -- a warning at the top of that source's section "
                         "(repeatable; e.g. 'mbh:pre-fix: run before dev c1663c25')")
    ap.add_argument("--tag", default="", help="label stamped on the records and the page")
    ap.add_argument("--no-page", action="store_true", help="records only")
    return ap


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    cmd = "run"
    if argv and argv[0] in ("run", "page", "ingest"):
        cmd = argv.pop(0)
    if cmd == "ingest":
        from .ingest import ingest_outputs

        from .ingest import apply_manifest, discover_outputs

        a = _ingest_parser().parse_args(argv)
        outputs = discover_outputs(a.discover) if a.discover else {}
        outputs.update({n: getattr(a, n) for n in source_names() if getattr(a, n)})
        if not outputs:
            raise SystemExit("ingest: no inputs (give --discover DIR or --emri/--mbh/--sobbh)")
        for n, paths in outputs.items():
            print(f"[speedmonitor] {n}: " + ", ".join(paths))
        notes, exclude, run_excludes, run_drop = {}, list(a.exclude), {}, {}
        if a.manifest:
            import json

            with open(a.manifest) as fh:
                run_excludes, m_notes, run_drop = apply_manifest(json.load(fh), outputs)
            for src, texts in m_notes.items():
                notes.setdefault(src, []).extend(texts)
        for n in a.note:
            src, _, text = n.partition(":")
            notes.setdefault(src.strip(), []).append(text.strip())
        counts = ingest_outputs(a.out_dir, outputs, page=not a.no_page, baseline=a.baseline,
                                tag=a.tag, exclude=exclude, notes=notes,
                                run_excludes=run_excludes, run_drop_metrics=run_drop)
        print("[speedmonitor] imported " + ", ".join(f"{n}: {c} records"
                                                     for n, c in counts.items()))
        return 0
    if cmd == "page":
        from .page import build_page

        a = _page_parser().parse_args(argv)
        print(f"[speedmonitor] wrote {build_page(a.results_dir, a.out, a.baseline)}")
        return 0

    ns = _run_parser().parse_args(argv)
    common = config_from_namespace(CommonConfig, ns)
    sources = {name: config_from_namespace(get_source(name).Config, ns, name, common.preset)
               for name in common.sources}
    from .runner import run_monitor

    result = run_monitor(common, sources)
    return 3 if (common.strict and result.failures) else 0


if __name__ == "__main__":
    sys.exit(main())

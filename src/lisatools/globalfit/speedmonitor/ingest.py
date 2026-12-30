"""Draw the page from the per-source scripts' own outputs (no measurement runs).

    python -m lisatools.globalfit.speedmonitor ingest OUT_DIR \\
        [--emri emri_speed_durations_<date>] [--mbh mbh_speed_durations_<date>] \\
        [--sobbh sobbh_speed_durations_<date>.zip] [--baseline OLD_RESULTS_DIR]

Each path is a script output directory, a ``.zip`` / ``.tar(.gz)`` of one (as copied
off the cluster), or a single output ``.jsonl`` (e.g. a ``mojito.jsonl`` written into a
checkout root; appended runs resolve to the last record per source and duration).
``--discover DIR`` finds the newest ``<source>_speed_durations_<date>`` run (directory or
archive) of every source in the given directories, plus a loose ``mojito.jsonl`` for
SOBBH (:func:`discover_outputs`); a ``--manifest`` JSON attaches notes / exclusions to
runs by name, so known-invalid parts of a run stay out of every rebuilt page.

Every source module converts its scripts' JSON lines into the
monitor's records (:meth:`~.sources.base.SourceBench.ingest`), so the checks,
headlines, tables and speed / accuracy figures are the same as for an in-process
run. What only an in-process run has: the compact waveform snapshots (the scripts
do not save templates) and the run environment (taken from the lines where they
carry it, e.g. MBH's GPU name and git snapshot).
"""

from __future__ import annotations

import os
import shutil
import tarfile
import tempfile
import time
import zipfile
from typing import Mapping, Optional, Sequence

from .config import CommonConfig, config_dict, resolve_config
from .records import RecordWriter, write_run
from .sources import get_source

__all__ = ["ingest_outputs", "open_output_dir", "discover_outputs", "apply_manifest"]

_ARCHIVE_EXT = (".zip", ".tar.gz", ".tgz", ".tar")


def _run_stamp(path: str) -> tuple:
    """Sort key of a run: the ``YYYYMMDD_HHMM`` in its name, then its modification time."""
    import re

    m = re.search(r"(\d{8})_(\d{4})", os.path.basename(path))
    return (m.group(1) + m.group(2) if m else "", os.path.getmtime(path))


def run_name(path: str) -> str:
    """``<source>_speed_durations_<date>`` of a run path (archive extension dropped)."""
    b = os.path.basename(os.path.normpath(path))
    for ext in _ARCHIVE_EXT:
        if b.endswith(ext):
            return b[: -len(ext)]
    return b


def discover_outputs(search_dirs: Sequence[str]) -> dict:
    """``{source: [paths]}``: per source EVERY ``<source>_speed_durations_*`` run (directory
    or archive) found directly in ``search_dirs``, oldest first -- they merge with a later run
    overriding the same measurement, so a run split over several jobs (e.g. 180 / 360 d in one,
    720 d in another) assembles into one section; drop superseded parts of an older run with a
    run-scoped manifest exclude. SOBBH also gets the newest loose ``mojito.jsonl`` when it is
    newer than its newest run (it overrides the runs' mojito records). Sources with nothing
    found are absent. A directory and its archive with the same run name count once (the
    directory)."""
    import glob

    out = {}
    for name in ("emri", "mbh", "sobbh"):
        cands = []
        for d in search_dirs:
            for pth in glob.glob(os.path.join(os.path.expanduser(d), f"{name}_speed_durations_*")):
                if os.path.isdir(pth) or pth.endswith(_ARCHIVE_EXT):
                    cands.append(pth)
        if cands:
            by_run = {}
            for pth in sorted(cands, key=lambda q: (not os.path.isdir(q), q)):
                by_run.setdefault(run_name(pth), pth)          # a directory beats its archive
            out[name] = sorted(by_run.values(), key=_run_stamp)
    moj = [p for d in search_dirs for p in glob.glob(os.path.join(os.path.expanduser(d),
                                                                  "mojito.jsonl"))]
    if moj:
        newest = max(moj, key=os.path.getmtime)
        base = out.get("sobbh")
        if not base or os.path.getmtime(newest) > os.path.getmtime(base[-1]):
            out.setdefault("sobbh", []).append(newest)
    return out


def apply_manifest(manifest: Mapping, outputs: Mapping[str, Sequence[str]]) -> tuple:
    """``(run_excludes, notes, run_drop_metrics)`` for the runs in ``outputs`` from a manifest
    ``{run name: {"exclude": [patterns], "drop_metrics": {pattern: [metric keys]},
    "notes": {source: [text]}}}``: excludes and metric drops stay scoped to their run, the
    notes collect per source. ``drop_metrics`` keeps a measurement but removes some of its
    numbers (e.g. a run's timing is valid while the accuracy it carries is superseded)."""
    run_excludes, notes, run_drop = {}, {}, {}
    for paths in outputs.values():
        for pth in paths:
            ent = manifest.get(run_name(pth)) or manifest.get(os.path.basename(pth)) or {}
            if ent.get("exclude"):
                run_excludes.setdefault(run_name(pth), []).extend(ent["exclude"])
            if ent.get("drop_metrics"):
                run_drop.setdefault(run_name(pth), {}).update(ent["drop_metrics"])
            for src, texts in (ent.get("notes") or {}).items():
                notes.setdefault(src, []).extend(texts if isinstance(texts, list) else [texts])
    return run_excludes, notes, run_drop


def open_output_dir(path: str, scratch: str) -> str:
    """A directory holding the outputs: ``path`` itself, or an archive unpacked into
    ``scratch`` (descending into a single top-level directory)."""
    if os.path.isdir(path):
        return path
    dest = tempfile.mkdtemp(prefix="ingest_", dir=scratch)
    if os.path.isfile(path) and path.endswith(".jsonl"):
        # one output file on its own (e.g. a mojito.jsonl from a checkout root)
        shutil.copy(path, dest)
        return dest
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            z.extractall(dest)
    elif tarfile.is_tarfile(path):
        with tarfile.open(path) as t:
            t.extractall(dest, filter="data")
    else:
        raise ValueError(f"{path}: neither a directory nor a zip / tar archive")
    entries = [e for e in os.listdir(dest) if not e.startswith(("__MACOSX", "."))]
    if len(entries) == 1 and os.path.isdir(os.path.join(dest, entries[0])):
        return os.path.join(dest, entries[0])
    return dest


def _excluded(rec: dict, patterns) -> Optional[str]:
    """The first ``source[:days[:label prefix]]`` pattern matching ``rec``, or None."""
    for pat in patterns or ():
        parts = str(pat).split(":", 2)
        if parts[0] != rec.get("source"):
            continue
        if len(parts) > 1 and parts[1] and (rec.get("days") is None
                                            or abs(float(parts[1]) - float(rec["days"])) > 1e-6):
            continue
        if len(parts) > 2 and parts[2] and not str(rec.get("label", "")).startswith(parts[2]):
            continue
        return pat
    return None


def ingest_outputs(out_dir: str, outputs: Mapping[str, object], page: bool = True,
                   baseline: Optional[str] = None, tag: str = "",
                   exclude: Sequence[str] = (), notes: Optional[Mapping[str, Sequence[str]]] = None,
                   run_excludes: Optional[Mapping[str, Sequence[str]]] = None,
                   run_drop_metrics: Optional[Mapping[str, Mapping[str, Sequence[str]]]] = None
                   ) -> dict:
    """Convert ``{source: output path or [paths]}`` into a results directory ``out_dir`` (and
    its page). Several paths for one source merge, a later one overriding the same
    measurement (step, duration, label) -- e.g. a run's directory plus a newer mojito.jsonl.
    A path ending ``.log`` / ``.txt`` is a driver's console copy (``ingest_console``).
    ``exclude`` drops known-invalid measurements: ``source[:days[:label prefix]]`` patterns
    (``emri:720``, ``sobbh:360:src5``); ``run_excludes`` (``{run name: [patterns]}``) apply
    to that run's records only, before the merge. The page lists what was dropped. ``notes`` puts a
    warning at the top of a source's section (e.g. "pre-fix: run before dev c1663c25").

    Returns ``{source: number of records}``; a source whose outputs cannot be read gets an
    ``error`` record, the others are unaffected.
    """
    from .records import make_record

    # never touch an existing page for inputs that are not there: check first, build into a
    # sibling directory, and swap it in only when something was imported
    missing = [p for v in outputs.values() for p in ([v] if isinstance(v, str) else v)
               if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError("ingest: input(s) not found (nothing written): "
                                + ", ".join(missing))
    final_dir = os.path.normpath(out_dir)
    out_dir = final_dir + ".ingest-tmp"
    shutil.rmtree(out_dir, ignore_errors=True)
    os.makedirs(out_dir)
    writer = RecordWriter(out_dir, tag=tag or "imported")
    names = [n for n in ("emri", "mbh", "sobbh") if n in outputs] + \
        [n for n in outputs if n not in ("emri", "mbh", "sobbh")]
    common = CommonConfig(sources=tuple(names), page=page, baseline=baseline or "",
                          tag=tag or "imported", out_dir=out_dir)
    counts, env = {}, dict(backend=None, hostname="(imported script outputs)", imported_from={})
    dropped = {}
    scratch = tempfile.mkdtemp(prefix="speedmonitor_ingest_")
    try:
        for name in names:
            cls = get_source(name)
            paths = outputs[name]
            paths = [paths] if isinstance(paths, str) else list(paths)
            env["imported_from"][name] = [os.path.abspath(p) for p in paths]
            merged = {}
            for src_path in paths:          # a later path overrides the same measurement
                try:
                    if os.path.isfile(src_path) and src_path.endswith((".log", ".txt")):
                        got = cls.ingest_console(src_path)
                    else:
                        got = cls.ingest(open_output_dir(src_path, scratch))
                    scoped = list((run_excludes or {}).get(run_name(src_path)) or [])
                    drops = dict((run_drop_metrics or {}).get(run_name(src_path)) or {})
                    for r in got:
                        pat = _excluded(r, scoped)
                        if pat is not None:
                            dropped.setdefault(f"{run_name(src_path)}: {pat}", []).append(
                                f"{r['step']} {r.get('days')} d {r['label']}")
                            continue
                        for dpat, keys in drops.items():
                            if _excluded(r, [dpat]) is None:
                                continue
                            gone = [k for k in keys if r.get("metrics", {}).pop(k, None)
                                    is not None]
                            if gone:
                                dropped.setdefault(f"{run_name(src_path)}: {dpat} metrics "
                                                   f"{','.join(keys)}", []).append(
                                    f"{r['step']} {r.get('days')} d {r['label']}")
                        merged[(r["step"], r.get("days"), r["label"])] = r
                except Exception as exc:  # noqa: BLE001 - the other paths / sources still import
                    writer(make_record(name, "error", None, "ingest", status="error",
                                       message=f"{type(exc).__name__}: {exc} ({src_path})"))
            recs = []
            for r in merged.values():
                pat = _excluded(r, exclude)
                if pat is None:
                    recs.append(r)
                else:
                    dropped.setdefault(pat, []).append(f"{r['step']} {r.get('days')} d "
                                                       f"{r['label']}")
            for r in recs:
                writer(r)
                p = r.get("params") or {}
                env["backend"] = env["backend"] or p.get("backend")
                for k in ("gpu_name", "slurm_job_id"):
                    if p.get(k) and not env.get(k):
                        env[k] = p[k]
                if p.get("git") and not env.get("git"):
                    env["git"] = dict(describe=str(p["git"]))
            counts[name] = len(recs)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    run = dict(started=time.strftime("%Y-%m-%dT%H:%M:%S"), imported=True,
               common=config_dict(common),
               sources={n: config_dict(resolve_config(get_source(n).Config, {})) for n in names},
               env=env, finished=time.strftime("%Y-%m-%dT%H:%M:%S"), counts=counts,
               excluded=dropped, notes={k: list(v) for k, v in (notes or {}).items()})
    write_run(out_dir, run)
    if not any(counts.values()):
        shutil.rmtree(out_dir, ignore_errors=True)
        raise RuntimeError("ingest: no record imported from any input; the existing results "
                           f"and page at {final_dir} are left as they were")
    shutil.rmtree(final_dir, ignore_errors=True)
    os.replace(out_dir, final_dir)
    if page:
        from .page import build_page

        print(f"[speedmonitor] page: {build_page(final_dir, baseline=baseline)}")
    return counts

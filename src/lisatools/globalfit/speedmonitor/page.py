"""The speed / accuracy page: one self-contained HTML file from a results directory.

    python -m lisatools.globalfit.speedmonitor page RESULTS_DIR [OUT.html] [--baseline OLD_DIR]

Everything on the page is derived from ``run.json``, ``records.jsonl`` and
``waveforms/`` (no GPU, no waveform code runs), so a directory copied off the
cluster renders anywhere. Each source module draws its own section
(:meth:`~.sources.base.SourceBench.render`); this module adds the header, the
status overview, the baseline comparison, the error log and the environment.
The page lands BESIDE the results directory (``<RESULTS_DIR>.html``), as the
global-fit monitor's page lands beside its run folder.
"""

from __future__ import annotations

import json
import math
import os
import time
import traceback
from typing import Optional

from ._html import (chip, details, esc, fnum, panel, table, STATUS_CLASS)
from .config import resolve_config
from .records import load_waveforms, read_records, read_run, select
from .sources import get_source, source_names

__all__ = ["build_page", "default_page_path", "source_status", "evaluate"]


def default_page_path(out_dir: str) -> str:
    return os.path.normpath(out_dir).rstrip(os.sep) + ".html"


def _stored_config(cls, run: dict, name: str):
    """The knob block the run used (unknown / renamed keys from another version dropped)."""
    from dataclasses import fields

    stored = dict((run.get("sources") or {}).get(name) or {})
    known = {f.name for f in fields(cls.Config)}
    return resolve_config(cls.Config, {k: v for k, v in stored.items() if k in known})


def _regression_checks(headlines: list, base_heads: dict) -> list:
    """Gating checks for speed / memory numbers that got worse than the baseline run by more
    than their tolerance (accuracy is gated absolutely by each source, not relatively)."""
    from .records import Check

    out = []
    for h in headlines:
        b = base_heads.get(h.key)
        if h.kind not in ("speed", "memory") or b is None or h.value is None or not b.value:
            continue
        v, bv = float(h.value), float(b.value)
        if v != v or bv != bv or v == 0:
            continue
        worse = v / bv if h.better == "lower" else bv / v     # > 1: worse than the baseline
        out.append(Check(source=h.source, days=h.days, name=f"vs baseline: {h.name}",
                         value=worse, limit=1.0 + h.tol, op="<=", gating=True,
                         note=f"{bv:.4g}{h.unit} -> {v:.4g}{h.unit} (worse-by factor)"))
    return out


def evaluate(out_dir: str, run: Optional[dict] = None, records: Optional[list] = None,
             baseline: Optional[str] = None) -> dict:
    """``{source: dict(cls, cfg, records, checks, headlines, error)}`` of a results directory.

    With ``baseline`` (a previous results directory) every speed / memory headline that got
    worse than there by more than its tolerance adds a gating ``vs baseline`` check."""
    run = read_run(out_dir) if run is None else run
    records = read_records(out_dir) if records is None else records
    names = list((run.get("common") or {}).get("sources") or [])
    for r in records:
        if r.get("source") not in names and r.get("source") in source_names():
            names.append(r["source"])
    out = {}
    for name in names:
        ent = dict(records=select(records, source=name), checks=[], headlines=[], error=None)
        try:
            cls = get_source(name)
            ent["cls"] = cls
            ent["cfg"] = _stored_config(cls, run, name)
            ent["checks"] = cls.checks(ent["records"], ent["cfg"])
            ent["headlines"] = cls.headlines(ent["records"], ent["cfg"])
        except Exception as exc:  # noqa: BLE001 - the page must still render
            ent["error"] = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
        out[name] = ent
    if baseline and os.path.isdir(baseline):
        try:
            base_heads = {h.key: h for e in evaluate(baseline).values() for h in e["headlines"]}
            for ent in out.values():
                ent["checks"] = ent["checks"] + _regression_checks(ent["headlines"], base_heads)
        except Exception:  # noqa: BLE001 - an unreadable baseline must not break the page
            pass
    return out


def source_status(records: list, checks: list, days: Optional[float] = None) -> str:
    """``pass`` / ``fail`` / ``error`` / ``partial`` / ``ok`` / ``not run`` for one source
    (one duration when ``days`` is given)."""
    recs = [r for r in records if days is None or r.get("days") == days]
    chks = [c for c in checks if days is None or c.days == days]
    if not recs:
        return "not run"
    if any(r.get("status") == "error" for r in recs):
        return "error"
    gating = [c for c in chks if c.gating]
    if any(c.passed is False for c in gating):
        return "fail"
    if any(r.get("status") == "oom" for r in recs) or any(c.passed is None for c in gating):
        return "partial"
    return "pass" if gating else "ok"


_CSS = """
:root {
  --bg:#0A0E14; --panel:#10161F; --line:#223041; --fg:#B8C6D4; --dim:#67788A;
  --cyan:#4FD8EB; --amber:#F5A623; --green:#58C48A; --red:#E5484D; --violet:#9B7BFF;
}
:root[data-theme="light"] {
  --bg:#EEF1F5; --panel:#FFFFFF; --line:#D4DBE3; --fg:#25313D; --dim:#5D6B7A;
}
* { box-sizing:border-box; }
body { background:var(--bg); color:var(--fg); font:14px/1.5 ui-monospace,SFMono-Regular,Menlo,monospace; margin:0; }
header { position:sticky; top:0; background:var(--bg); border-bottom:1px solid var(--line);
  padding:10px 20px; z-index:5; display:flex; flex-wrap:wrap; gap:8px 18px; align-items:baseline; }
header h1 { font-size:15px; margin:0; letter-spacing:.06em; color:var(--cyan); text-transform:uppercase; }
header .stamp { color:var(--dim); font-size:12px; }
nav { display:flex; flex-wrap:wrap; gap:6px; padding:8px 20px; border-bottom:1px solid var(--line); }
nav a { color:var(--dim); text-decoration:none; font-size:12px; padding:2px 8px; border:1px solid var(--line); border-radius:3px; }
nav a:hover, nav a:focus { color:var(--cyan); border-color:var(--cyan); outline:none; }
main { max-width:1240px; margin:0 auto; padding:16px 20px 60px; }
section { margin-top:28px; }
h2 { font-size:13px; letter-spacing:.1em; text-transform:uppercase; color:var(--fg);
  border-bottom:1px solid var(--line); padding-bottom:6px; }
h3 { font-size:12px; letter-spacing:.06em; text-transform:uppercase; color:var(--dim); margin:18px 0 4px; }
p, li { font-size:13px; }
.panel { background:var(--panel); border:1px solid var(--line); border-radius:4px; padding:12px; margin-top:12px; overflow-x:auto; }
.panel img { max-width:100%; display:block; margin:0 auto; }
.caption { color:var(--dim); font-size:12px; margin-top:6px; }
.chip { display:inline-block; border:1px solid var(--line); border-radius:3px; padding:2px 9px; font-size:12px; color:var(--dim); margin-right:4px; }
.chip.ok { color:var(--green); border-color:var(--green); }
.chip.bad { color:var(--red); border-color:var(--red); }
.chip.warn { color:var(--amber); border-color:var(--amber); }
.kpi { display:flex; flex-wrap:wrap; gap:10px; margin-top:12px; }
.kpi div { background:var(--panel); border:1px solid var(--line); border-radius:4px; padding:8px 14px; min-width:150px; }
.kpi b { display:block; font-size:18px; color:var(--cyan); font-variant-numeric:tabular-nums; }
.kpi span { font-size:11px; color:var(--dim); text-transform:uppercase; letter-spacing:.05em; }
.tblwrap { overflow-x:auto; margin-top:8px; }
table { border-collapse:collapse; font-size:12px; font-variant-numeric:tabular-nums; }
th, td { border-bottom:1px solid var(--line); padding:3px 9px; text-align:right; white-space:nowrap; }
th { color:var(--dim); font-weight:normal; text-transform:uppercase; font-size:11px; letter-spacing:.04em; }
td:first-child, th:first-child { text-align:left; }
td.ok { color:var(--green); } td.bad { color:var(--red); font-weight:bold; }
td.warn { color:var(--amber); } td.dim { color:var(--dim); }
td.left { text-align:left; }
.missing { color:var(--amber); border:1px dashed var(--amber); border-radius:4px; padding:10px; font-size:12px; }
.alert { background:color-mix(in srgb, var(--red) 12%, var(--panel)); border:1px solid var(--red);
  border-radius:4px; padding:12px 14px; margin-top:14px; font-size:13px; }
details { margin-top:8px; } summary { cursor:pointer; color:var(--dim); font-size:12px; }
.detail-body { margin-top:6px; }
pre { background:var(--panel); border:1px solid var(--line); border-radius:4px; padding:10px; font-size:11px; overflow-x:auto; white-space:pre-wrap; }
code { color:var(--cyan); }
button { background:var(--panel); color:var(--fg); border:1px solid var(--line); border-radius:3px;
  padding:2px 8px; font:11px ui-monospace,monospace; cursor:pointer; margin-left:auto; }
"""

_JS = """
const t = document.getElementById('theme');
t.addEventListener('click', () => {
  const r = document.documentElement;
  r.dataset.theme = r.dataset.theme === 'light' ? 'dark' : 'light';
});
"""


def _days_list(ent_map: dict) -> list:
    ds = set()
    for ent in ent_map.values():
        for r in ent["records"]:
            if r.get("days") is not None:
                ds.add(float(r["days"]))
    return sorted(ds)


def _overview(ent_map: dict) -> str:
    days = _days_list(ent_map)
    rows = []
    for name, ent in ent_map.items():
        cells = [f'<a href="#{name}">{esc(getattr(ent.get("cls"), "title", name) or name)}</a>']
        for d in days:
            st = source_status(ent["records"], ent["checks"], d)
            # a duration this source does not run (MBH: one merger-centred grid) is a dash
            cells.append(("&ndash;", "dim") if st == "not run"
                         else (esc(st), STATUS_CLASS.get(st, "dim")))
        n_chk = [c for c in ent["checks"] if c.gating]
        n_ok = sum(1 for c in n_chk if c.passed)
        cells.append(f"{n_ok}/{len(n_chk)}")
        st = source_status(ent["records"], ent["checks"])
        cells.append((esc(st), STATUS_CLASS.get(st, "dim")))
        rows.append(cells)
    tbl = table(["source"] + [f"{d:g} d" for d in days] + ["gating checks", "overall"], rows,
                caption="Per source and duration: <b>pass</b> = every gating check held; "
                        "<b>fail</b> = a gating check failed; <b>error</b> = a step raised; "
                        "<b>partial</b> = an out-of-memory configuration or a gating number "
                        "that was not measured; <b>ok</b> = ran, no gating checks apply.")
    tiles = []
    for ent in ent_map.values():
        for h in ent["headlines"]:
            if h.kpi and h.value is not None:
                tiles.append(f"<div><b>{fnum(h.value, '.3g')}{esc(h.unit)}</b>"
                             f"<span>{esc(h.key)}</span></div>")
    kpi = f'<div class="kpi">{"".join(tiles)}</div>' if tiles else ""
    return kpi + panel(tbl)


def _checks_table(checks: list) -> str:
    """The checks: all of them when few; else the problems (failed / not measured gating
    checks) on top with a one-line tally, and the complete list folded below."""
    from ._html import check_cell

    if not checks:
        return ""

    def rows_of(cs):
        rows = []
        for c in cs:
            txt, klass = check_cell(c)
            rows.append([esc(c.name), fnum(c.days, "g"), (txt, klass),
                         "gating" if c.gating else "info", (esc(c.note), "left dim")])
        return rows

    head = ["check", "days", "value vs limit", "kind", "note"]
    if len(checks) <= 24:
        return table(head, rows_of(checks))
    gating = [c for c in checks if c.gating]
    bad = [c for c in gating if c.passed is not True]
    tally = (f"{len(gating) - len(bad)}/{len(gating)} gating checks pass"
             + (f"; {len(bad)} failed or not measured" if bad else "")
             + f"; {len(checks) - len(gating)} information checks")
    top = (table(head, rows_of(bad)) if bad else "")
    return (f'<p class="caption">{esc(tally)}</p>' + top
            + details(f"all {len(checks)} checks", table(head, rows_of(checks))))


def _baseline_section(ent_map: dict, base_dir: str) -> str:
    base_map = evaluate(base_dir)
    base_run = read_run(base_dir)
    cur = {h.key: h for ent in ent_map.values() for h in ent["headlines"]}
    old = {h.key: h for ent in base_map.values() for h in ent["headlines"]}
    rows = []
    for key in list(cur) + [k for k in old if k not in cur]:
        h, b = cur.get(key), old.get(key)
        ref = h or b
        v, bv = (h.value if h else None), (b.value if b else None)
        verdict, klass, change = "", "dim", "&ndash;"
        if v is not None and bv is not None and bv != 0 and v == v and bv == bv:
            r = float(v) / float(bv)
            change = f"&times;{r:.3g}"
            lower = ref.better == "lower"
            if (r < 1.0 / (1.0 + ref.tol)) if lower else (r > 1.0 + ref.tol):
                verdict, klass = "improved", "ok"
            elif (r > 1.0 + ref.tol) if lower else (r < 1.0 / (1.0 + ref.tol)):
                verdict, klass = "regressed", "bad"
            else:
                verdict = "same"
        elif v is None and bv is not None:
            verdict, klass = "missing now", "warn"
        elif bv is None and v is not None:
            verdict = "new"
        rows.append([esc(key), esc(ref.kind), fnum(bv, ".4g"), fnum(v, ".4g"), esc(ref.unit),
                     change, (verdict, klass)])
    if not rows:
        return panel("No comparable numbers in either run.")
    benv = base_run.get("env") or {}
    stamp = (f"{esc(os.path.basename(os.path.normpath(base_dir)))} &middot; "
             f"{esc(base_run.get('started', ''))} &middot; git "
             f"{esc((benv.get('git') or {}).get('describe') or '?')} &middot; "
             f"{esc(benv.get('gpu_name') or benv.get('backend') or '')}")
    return panel(table(["number", "kind", "baseline", "now", "unit", "change", "verdict"], rows,
                       caption=f"Baseline: {stamp}. Speed / memory: a change beyond each number's "
                               "tolerance (10 % by default; EMRI 15 %, MBH memory 20 %) -- a "
                               "regression is a GATING check in its source's section; accuracy: "
                               "beyond a factor 2, information (the sources gate accuracy "
                               "absolutely). Compare like with like: the same GPU model and grid."))


def _provenance(run: dict) -> str:
    """Where an imported page's numbers came from, and what was dropped as invalid."""
    if not run.get("imported"):
        return ""
    src = (run.get("env") or {}).get("imported_from") or {}
    rows = [[esc(n), ("<br>".join(esc(p) for p in (v if isinstance(v, list) else [v])), "left")]
            for n, v in src.items()]
    for n, texts in (run.get("notes") or {}).items():
        for t in texts:
            rows.append([f"note: {esc(n)}", (esc(t), "left warn")])
    exc = run.get("excluded") or {}
    for pat, what in exc.items():
        rows.append([f"excluded <code>{esc(pat)}</code>",
                     (esc("; ".join(what[:12])) + (" ..." if len(what) > 12 else ""), "left dim")])
    return panel(table(["imported from", ""], rows,
                       caption="Drawn from the per-source scripts' outputs (no measurement ran "
                               "here): no waveform snapshots; console copies carry rounded numbers "
                               "and no stage split. Excluded = measurements known to be invalid."))


def _errors(records: list) -> str:
    bad = [r for r in records if r.get("status") in ("error", "oom")]
    if not bad:
        return panel("No step raised.")
    parts = []
    for r in bad:
        head = (f"{esc(r.get('source'))} &middot; {esc(r.get('step'))} &middot; "
                f"{fnum(r.get('days'), 'g')} d &middot; {esc(r.get('label'))} &middot; "
                f"<b>{esc(r.get('status'))}</b>: {esc((r.get('message') or '').splitlines()[0][:200] if r.get('message') else '')}")
        parts.append(details(head, f"<pre>{esc(r.get('message', ''))}</pre>"))
    return panel("".join(parts))


def _environment(run: dict) -> str:
    env = dict(run.get("env") or {})
    git = env.pop("git", {}) or {}
    rows = [[esc(k), (esc(v), "left")] for k, v in env.items() if k != "argv"]
    rows += [[esc(f"git {k}"), (esc(v), "left")] for k, v in git.items()]
    rows.append(["argv", (esc(" ".join(map(str, env.get("argv") or []))), "left")])
    rows += [["started", (esc(run.get("started", "")), "left")],
             ["finished", (esc(run.get("finished", "(running or killed)")), "left")],
             ["wall", (fnum(run.get("wall_s"), ".4g") + " s", "left")]]
    cfg = json.dumps({"common": run.get("common"), "sources": run.get("sources")}, indent=1)
    return panel(table(["", ""], rows)) + details("every knob of this run",
                                                    f"<pre>{esc(cfg)}</pre>")


def build_page(out_dir: str, out: Optional[str] = None, baseline: Optional[str] = None) -> str:
    """Write the page for ``out_dir``; returns its path."""
    out = out or default_page_path(out_dir)
    run = read_run(out_dir)
    records = read_records(out_dir)
    common = run.get("common") or {}
    baseline = baseline or common.get("baseline") or None
    if baseline and not os.path.isdir(baseline):
        baseline = None
    ent_map = evaluate(out_dir, run, records, baseline=baseline)
    env = run.get("env") or {}

    chips = "".join(chip(f"{name}: {source_status(e['records'], e['checks'])}",
                         source_status(e["records"], e["checks"])) for name, e in ent_map.items())
    nav = ['<a href="#overview">overview</a>']
    sections = []
    for name, ent in ent_map.items():
        cls = ent.get("cls")
        title = getattr(cls, "title", name) or name
        nav.append(f'<a href="#{name}">{esc(name)}</a>')
        if ent["error"]:
            body = f'<div class="alert">section failed to evaluate</div><pre>{esc(ent["error"])}</pre>'
        else:
            try:
                wfs = load_waveforms(out_dir, name)
                body = cls.render(ent["records"], ent["cfg"], wfs, ent["checks"])
            except Exception as exc:  # noqa: BLE001
                body = (f'<div class="alert">section failed to render: {esc(type(exc).__name__)}: '
                        f"{esc(exc)}</div><pre>{esc(traceback.format_exc())}</pre>")
        desc = getattr(cls, "description", "") or ""
        for note in (run.get("notes") or {}).get(name) or []:
            desc = f'<div class="alert">{esc(note)}</div>' + desc
        repl = getattr(cls, "replaces", ()) or ()
        repl_html = ("<p class='caption'>Installed port of " + ", ".join(
            f"<code>{esc(s)}</code>" for s in repl) + ".</p>") if repl else ""
        sections.append(
            f'<section id="{name}"><h2>{esc(title)} '
            f'{chip(source_status(ent["records"], ent["checks"]), source_status(ent["records"], ent["checks"]))}'
            f"</h2>{desc}{repl_html}<h3>checks</h3>{_checks_table(ent['checks']) or panel('No checks evaluated.')}"
            f"{body}</section>")
    if baseline:
        nav.append('<a href="#baseline">baseline</a>')
        sections.append(f'<section id="baseline"><h2>Against the baseline run</h2>'
                        f"{_baseline_section(ent_map, baseline)}</section>")
    nav += ['<a href="#errors">errors</a>', '<a href="#environment">environment</a>']
    sections.append(f'<section id="errors"><h2>Errors and out-of-memory</h2>'
                    f"{_errors(records)}</section>")
    sections.append(f'<section id="environment"><h2>Environment</h2>{_environment(run)}</section>')

    gpu = env.get("gpu_name") or env.get("backend") or "?"
    git = (env.get("git") or {}).get("describe") or "?"
    tag = common.get("tag") or ""
    stamp = (f"{esc(os.path.basename(os.path.normpath(out_dir)))} &middot; "
             f"{esc(run.get('started', time.strftime('%Y-%m-%d')))} &middot; {esc(gpu)} &middot; "
             f"{esc(env.get('hostname', ''))} &middot; git {esc(git)}"
             + (f" &middot; {esc(tag)}" if tag else ""))
    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Speed &amp; Accuracy Monitor</title>
<style>{_CSS}</style></head>
<body>
<header>
  <h1>LISA Analysis Tools &middot; Speed &amp; Accuracy</h1>
  <span class="stamp">{stamp}</span>
  <span>{chips}</span>
  <button id="theme" type="button">theme</button>
</header>
<nav>{''.join(nav)}</nav>
<main>
<section id="overview"><h2>Overview</h2>
<p>One-GPU speed and accuracy of each source&rsquo;s fast likelihood path against its production
reference, per duration. Speed numbers are device-synchronised wall times after a warm-up call;
accuracy numbers compare templates with no time or phase maximisation. Each section below states
its new path, its baseline and its gating checks.</p>
{_overview(ent_map)}
{_provenance(run)}
</section>
{''.join(sections)}
</main>
<script>{_JS}</script>
</body></html>
"""
    tmp = out + ".tmp"
    with open(tmp, "w") as fh:
        fh.write(html)
    os.replace(tmp, out)
    return out

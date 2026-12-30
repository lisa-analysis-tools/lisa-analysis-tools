"""Results of a monitor run: JSON-lines records, waveform snapshots, checks.

A results directory holds::

    run.json          the environment, every knob block, start / end times
    records.jsonl     one line per measurement (appended as it is made)
    waveforms/*.npz   compact reference-vs-new waveform summaries (optional)
    monitor.log       the run's console output

A record is a flat envelope around two free-form dicts::

    {"source": "emri", "step": "speed", "days": 180.0, "label": "sparse/kernel",
     "status": "ok", "message": "", "params": {...}, "metrics": {...},
     "tag": "...", "time": "2026-10-02T15:30:00"}

``step`` is ``speed`` / ``accuracy`` / ``data`` / ``error``; ``status`` is ``ok`` /
``error`` / ``oom`` / ``skipped``. ``params`` says what was run (grid,
threshold, rows per call, ...), ``metrics`` what was measured. Units are part
of the metric name (``_ms``, ``_s``, ``_gb``) or stated by the source module
that writes them; each source module documents its own keys.
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import asdict, dataclass, field
from typing import Iterable, Optional

import numpy as np

__all__ = [
    "make_record",
    "RecordWriter",
    "read_records",
    "read_run",
    "save_waveform",
    "load_waveforms",
    "Check",
    "Headline",
    "select",
]

RECORDS = "records.jsonl"
RUN = "run.json"
WAVEFORMS = "waveforms"


def _clean(o):
    """JSON-strict copy: NaN/inf -> None, numpy scalars/arrays -> python."""
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        v = float(o)
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if o is None or isinstance(o, (str, int, bool)):
        return o
    if hasattr(o, "get") and hasattr(o, "shape"):          # a device array
        return _clean(o.get())
    return repr(o)


def make_record(source: str, step: str, days: Optional[float], label: str, *,
                metrics: Optional[dict] = None, params: Optional[dict] = None,
                status: str = "ok", message: str = "") -> dict:
    return dict(source=source, step=step, days=None if days is None else float(days),
                label=str(label), status=status, message=message,
                params=dict(params or {}), metrics=dict(metrics or {}))


class RecordWriter:
    """Appends records to ``<out_dir>/records.jsonl``, one flushed line each, and
    keeps them in memory (``self.records``) for the end-of-run checks."""

    def __init__(self, out_dir: str, tag: str = ""):
        self.out_dir = out_dir
        self.path = os.path.join(out_dir, RECORDS)
        self.tag = tag
        self.records = []
        os.makedirs(out_dir, exist_ok=True)

    def __call__(self, rec: dict) -> dict:
        rec = dict(rec)
        rec.setdefault("tag", self.tag)
        rec.setdefault("time", time.strftime("%Y-%m-%dT%H:%M:%S"))
        rec = _clean(rec)
        with open(self.path, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        self.records.append(rec)
        return rec


def read_records(out_dir: str) -> list:
    """Every record of a results directory (a torn last line is skipped)."""
    path = os.path.join(out_dir, RECORDS)
    out = []
    if not os.path.isfile(path):
        return out
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def read_run(out_dir: str) -> dict:
    path = os.path.join(out_dir, RUN)
    if not os.path.isfile(path):
        return {}
    with open(path) as fh:
        return json.load(fh)


def write_run(out_dir: str, run: dict) -> None:
    tmp = os.path.join(out_dir, RUN + ".tmp")
    with open(tmp, "w") as fh:
        json.dump(_clean(run), fh, indent=1)
    os.replace(tmp, os.path.join(out_dir, RUN))


def _slug(s: str) -> str:
    return "".join(c if (c.isalnum() or c in "-_.") else "_" for c in str(s))


def save_waveform(out_dir: str, source: str, days: float, label: str, summary: dict) -> str:
    """Store a :func:`~._metrics.waveform_summary` as ``waveforms/<source>_<days>d_<label>.npz``."""
    d = os.path.join(out_dir, WAVEFORMS)
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f"{_slug(source)}_{days:g}d_{_slug(label)}.npz")
    np.savez_compressed(path, source=np.array(source), days=np.array(float(days)),
                        label=np.array(str(label)), **summary)
    return path


def load_waveforms(out_dir: str, source: Optional[str] = None) -> list:
    """``[dict]`` of every stored waveform summary (optionally of one source), by days."""
    d = os.path.join(out_dir, WAVEFORMS)
    if not os.path.isdir(d):
        return []
    out = []
    for fn in sorted(os.listdir(d)):
        if not fn.endswith(".npz"):
            continue
        try:
            with np.load(os.path.join(d, fn), allow_pickle=False) as z:
                w = {k: z[k] for k in z.files}
        except Exception:  # noqa: BLE001 - a torn file must not break the page
            continue
        w["source"] = str(w["source"])
        w["label"] = str(w["label"])
        w["days"] = float(w["days"])
        if source is None or w["source"] == source:
            out.append(w)
    out.sort(key=lambda w: (w["source"], w["days"], w["label"]))
    return out


def select(records: Iterable[dict], **match) -> list:
    """Records whose top-level fields equal every ``match`` item."""
    return [r for r in records if all(r.get(k) == v for k, v in match.items())]


@dataclass
class Check:
    """One pass/fail statement about a measurement.

    ``gating`` checks decide the source's verdict; the others are information.
    ``value`` None (not measured) never passes a gating check.
    """

    source: str
    days: Optional[float]
    name: str
    value: Optional[float]
    limit: float
    op: str = "<="
    gating: bool = True
    note: str = ""

    @property
    def passed(self) -> Optional[bool]:
        if self.value is None or (isinstance(self.value, float) and math.isnan(self.value)):
            return None
        v, lim = float(self.value), float(self.limit)
        return {"<=": v <= lim, "<": v < lim, ">=": v >= lim, ">": v > lim,
                "==": v == lim}[self.op]

    def to_dict(self) -> dict:
        d = asdict(self)
        d["passed"] = self.passed
        return d


@dataclass
class Headline:
    """A number worth comparing across runs (``better`` = ``"lower"`` | ``"higher"``)."""

    source: str
    days: Optional[float]
    name: str
    value: Optional[float]
    unit: str = ""
    better: str = "lower"
    kind: str = "speed"           # speed | accuracy | memory
    #: relative change that counts as a regression / improvement against a baseline
    tol: float = 0.10
    #: shown as a tile in the page's overview
    kpi: bool = False

    @property
    def key(self) -> str:
        d = "" if self.days is None else f"{self.days:g} d / "
        return f"{self.source} / {d}{self.name}"

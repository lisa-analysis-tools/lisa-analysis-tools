"""The contract every source benchmark implements.

A source module (``emri.py``, ``mbh.py``, ``sobbh.py``) defines a knob block
(a :class:`~..config.SourceConfig` subclass: every option of the scripts it
replaces) and a :class:`SourceBench` subclass with two halves:

* **measure** (instance, on the compute host): :meth:`SourceBench.speed`,
  :meth:`SourceBench.accuracy` and (optionally) :meth:`SourceBench.data` run one
  duration each and emit records through ``self.emit``; heavy objects (waveform generators, lookup tables) are built
  lazily and cached on the instance across durations where the grid allows.
* **report** (class methods, anywhere): :meth:`checks`, :meth:`headlines` and
  :meth:`render` work from the records and the stored knob block alone, so a
  page can be rebuilt from a downloaded results directory without a GPU.
"""

from __future__ import annotations

import time
import traceback
from dataclasses import dataclass
from typing import Callable, ClassVar, Optional

from .._timing import Device, MemProbe, is_oom, rss_peak_gb
from ..config import CommonConfig, SourceConfig
from ..records import Check, Headline, make_record, save_waveform

__all__ = ["RunContext", "SourceBench"]


@dataclass
class RunContext:
    """What a running benchmark needs from the runner."""

    common: CommonConfig
    backend: str
    device: Device
    emit: Callable[[dict], dict]
    out_dir: str
    mem: Optional[MemProbe] = None
    t_start: float = 0.0
    log_file: Optional[object] = None

    def log(self, tag: str, msg: str) -> None:
        line = (f"[{time.perf_counter() - self.t_start:7.1f} s | RSS peak {rss_peak_gb():5.2f} GB]"
                f" [{tag}] {msg}")
        print(line, flush=True)
        if self.log_file is not None:
            try:
                self.log_file.write(line + "\n")
                self.log_file.flush()
            except Exception:  # noqa: BLE001
                pass


class SourceBench:
    """Base class of the per-source benchmarks (see the module docstring)."""

    #: registry key, used for flags (``--<name>-<knob>``) and records
    name: ClassVar[str] = ""
    #: page heading
    title: ClassVar[str] = ""
    #: the knob block
    Config: ClassVar[type] = SourceConfig
    #: HTML paragraph(s) for the page: what is measured, which path is new, which is the baseline
    description: ClassVar[str] = ""
    #: the original scripts this module replaces (shown on the page)
    replaces: ClassVar[tuple] = ()

    def __init__(self, ctx: RunContext, cfg):
        self.ctx = ctx
        self.cfg = cfg
        self.common = ctx.common
        self.backend = ctx.backend
        self.device = ctx.device

    # ---- measure ---------------------------------------------------------------
    def durations(self) -> list:
        return [float(d) for d in (self.cfg.days or self.common.days)]

    @property
    def reps(self) -> int:
        return int(self.cfg.reps or self.common.reps)

    def log(self, msg: str) -> None:
        self.ctx.log(self.name, msg)

    def emit(self, step: str, days: Optional[float], label: str, *, metrics=None, params=None,
             status: str = "ok", message: str = "") -> dict:
        return self.ctx.emit(make_record(self.name, step, days, label, metrics=metrics,
                                         params=params, status=status, message=message))

    def guarded(self, step: str, days: Optional[float], label: str, fn: Callable[[], object],
                params: Optional[dict] = None):
        """``fn()``; an exception becomes an ``error`` / ``oom`` record and ``None``."""
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - recorded, the sweep continues
            oom = is_oom(exc)
            self.log(f"{step} {label}: {'OOM' if oom else 'ERROR'} -- "
                     f"{type(exc).__name__}: {str(exc)[:300]}")
            self.emit(step, days, label, params=params, status="oom" if oom else "error",
                      message=f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}")
            if self.device.gpu:
                try:
                    self.device.pool_reset()
                except Exception:  # noqa: BLE001
                    pass
            return None

    def save_waveform(self, days: float, label: str, summary: dict) -> Optional[str]:
        if not self.common.waveforms:
            return None
        return save_waveform(self.ctx.out_dir, self.name, days, label, summary)

    def speed(self, days: float) -> None:
        raise NotImplementedError

    def accuracy(self, days: float) -> None:
        raise NotImplementedError

    def data(self, days: float) -> None:
        """Score templates against the mojito L1 data (sources that have such a step)."""
        raise NotImplementedError

    def has_step(self, step: str) -> bool:
        """Whether this source implements ``step`` (``speed`` / ``accuracy`` / ``data``)."""
        return getattr(type(self), step) is not getattr(SourceBench, step)

    def close(self) -> None:
        """Drop cached generators / tables and free the device pool."""
        for k in list(vars(self)):
            if k.startswith("_cache"):
                setattr(self, k, None)
        import gc

        gc.collect()
        try:
            self.device.pool_reset()
        except Exception:  # noqa: BLE001
            pass

    # ---- import ----------------------------------------------------------------
    @classmethod
    def ingest(cls, path: str) -> list:
        """Records (this module's schema) from the output directory of the scripts it
        replaces, so a run made with the scripts draws the same page. Each source documents
        which files it reads; a source without an importer raises."""
        raise NotImplementedError(f"{cls.name}: no importer for script outputs")

    @classmethod
    def ingest_console(cls, path: str) -> list:
        """Records parsed from a script driver's CONSOLE log (when only the terminal copy of a
        run exists): whatever the printed summary lines carry (rounded, no stage split); the
        records say so (``params.from_console``)."""
        raise NotImplementedError(f"{cls.name}: no console-log importer")

    # ---- report ----------------------------------------------------------------
    @classmethod
    def checks(cls, records: list, cfg) -> list:
        """Pass/fail statements from this source's records."""
        return []

    @classmethod
    def headlines(cls, records: list, cfg) -> list:
        """Numbers to compare against a baseline run."""
        return []

    @classmethod
    def render(cls, records: list, cfg, waveforms: list, checks: list) -> str:
        """This source's HTML section body (the page adds the heading)."""
        return ""


def _check(source, days, name, value, limit, op="<=", gating=True, note="") -> Check:
    return Check(source=source, days=days, name=name, value=value, limit=limit, op=op,
                 gating=gating, note=note)


def _headline(source, days, name, value, unit="", better="lower", kind="speed", tol=None,
              kpi=False) -> Headline:
    if tol is None:
        tol = 0.10 if kind in ("speed", "memory") else 1.0
    return Headline(source=source, days=days, name=name, value=value, unit=unit, better=better,
                    kind=kind, tol=tol, kpi=kpi)

"""Run the selected source benchmarks in-process and write a results directory.

Order: source by source (a source builds its heavy objects once and reuses them
across durations), duration by duration, speed, accuracy, then the mojito-data step
(the sources that have one). Every step is
guarded: an exception becomes an ``error`` (or ``oom``) record and the sweep
moves on, so one broken path never costs the other measurements. The page is
rewritten after every duration, so a long cluster job has a current page at any
moment and a killed job keeps everything it measured.
"""

from __future__ import annotations

import os
import time
import traceback
from dataclasses import dataclass, field
from typing import Mapping, Optional

from ._env import configure_process, env_info, resolve_backend
from ._timing import Device, MemProbe, is_oom, start_watchdog
from .config import CommonConfig, config_dict, resolve_config
from .records import RecordWriter, make_record, write_run
from .sources import get_source
from .sources.base import RunContext

__all__ = ["RunResult", "run_monitor", "default_source_configs"]


@dataclass
class RunResult:
    out_dir: str
    page: Optional[str]
    records: list
    failures: list = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.failures


def default_source_configs(common: CommonConfig) -> dict:
    """Each selected source's knob block at the common preset."""
    return {n: resolve_config(get_source(n).Config, {}, common.preset) for n in common.sources}


def _failures(ent_map: dict) -> list:
    out = []
    for name, ent in ent_map.items():
        if ent.get("error"):
            out.append(f"{name}: report failed: {ent['error'].splitlines()[0]}")
        for r in ent["records"]:
            if r.get("status") == "error":
                out.append(f"{name} {r.get('step')} {r.get('days')} d {r.get('label')}: "
                           f"{(r.get('message') or '').splitlines()[0][:200]}")
        for c in ent["checks"]:
            if c.gating and c.passed is False:
                out.append(f"{name} {c.days} d: {c.name} = {c.value:.3g} (limit {c.op} {c.limit:g})")
    return out


def run_monitor(common: Optional[CommonConfig] = None,
                sources: Optional[Mapping[str, object]] = None) -> RunResult:
    """Run ``common.sources`` with their knob blocks (``sources[name]``; a missing
    block is the source's defaults at ``common.preset``)."""
    from .page import build_page, evaluate

    common = common or CommonConfig()
    configure_process("cpu" if common.backend == "cpu" else "gpu")
    backend = resolve_backend(common.backend)
    cfgs = default_source_configs(common)
    cfgs.update({k: v for k, v in (sources or {}).items() if k in cfgs})
    out_dir = common.resolved_out_dir()
    os.makedirs(out_dir, exist_ok=True)
    start_watchdog(common.mem_cap_gb)

    t_start = time.perf_counter()
    device = Device(backend)
    mem = MemProbe(device, common.sample_ms / 1e3)
    writer = RecordWriter(out_dir, tag=common.tag)
    log_file = open(os.path.join(out_dir, "monitor.log"), "a")
    ctx = RunContext(common=common, backend=backend, device=device, emit=writer,
                     out_dir=out_dir, mem=mem, t_start=t_start, log_file=log_file)
    run = dict(started=time.strftime("%Y-%m-%dT%H:%M:%S"), backend=backend,
               common=config_dict(common), sources={n: config_dict(c) for n, c in cfgs.items()},
               env=env_info(backend, common.git_snapshot))
    write_run(out_dir, run)
    ctx.log("monitor", f"backend {backend} ({device.name() or 'host'}); sources "
                       f"{', '.join(common.sources)}; results -> {out_dir}")
    page = None

    def refresh_page():
        nonlocal page
        if not common.page:
            return
        try:
            page = build_page(out_dir, baseline=common.baseline or None)
        except Exception as exc:  # noqa: BLE001 - a page bug must not stop the measurements
            ctx.log("monitor", f"page FAILED ({type(exc).__name__}: {exc})")

    try:
        for name in common.sources:
            cls = get_source(name)
            try:
                bench = cls(ctx, cfgs[name])
            except Exception as exc:  # noqa: BLE001
                writer(make_record(name, "error", None, "setup", status="error",
                                   message=f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"))
                ctx.log(name, f"setup FAILED: {type(exc).__name__}: {exc}")
                continue
            for days in bench.durations():
                for step, on in (("speed", common.speed), ("accuracy", common.accuracy),
                                 ("data", common.data)):
                    if not on or not bench.has_step(step):
                        continue
                    ctx.log(name, f"=== {days:g} d: {step}")
                    t0 = time.perf_counter()
                    try:
                        getattr(bench, step)(days)
                    except Exception as exc:  # noqa: BLE001 - recorded; the sweep continues
                        oom = is_oom(exc)
                        writer(make_record(name, step, days, "(step)",
                                           status="oom" if oom else "error",
                                           message=f"{type(exc).__name__}: {exc}\n"
                                                   f"{traceback.format_exc()}"))
                        ctx.log(name, f"{days:g} d {step} {'OOM' if oom else 'FAILED'}: "
                                      f"{type(exc).__name__}: {str(exc)[:300]}")
                        try:
                            device.pool_reset()
                        except Exception:  # noqa: BLE001
                            pass
                    ctx.log(name, f"{days:g} d {step} done in {time.perf_counter() - t0:.1f} s")
                refresh_page()
            bench.close()
            del bench
    finally:
        run["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        run["wall_s"] = time.perf_counter() - t_start
        write_run(out_dir, run)
        mem.close()
        refresh_page()
        log_file.close()

    failures = _failures(evaluate(out_dir, baseline=common.baseline or None))
    if page:
        print(f"[speedmonitor] page: {page}", flush=True)
    print(f"[speedmonitor] {'FAIL' if failures else 'PASS'}"
          + (": " + "; ".join(failures[:20]) if failures else ""), flush=True)
    return RunResult(out_dir=out_dir, page=page, records=writer.records, failures=failures)

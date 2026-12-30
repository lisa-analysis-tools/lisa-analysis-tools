"""One-GPU speed and accuracy monitor of the source likelihood paths.

The installed counterpart of the per-source speed / accuracy scripts
(``scripts/emri/emri_speed_durations.sh``, ``scripts/sobbh/sobbh_speed_durations.sh``,
``scripts/mbh/mbh_batched_gpu_benchmark.py`` and the scripts they drive). The
measurements run IN-PROCESS through the library objects the global fit uses
(no subprocess around a script), write a results directory, and draw one HTML
page in the global-fit monitor's style: per source, the new fast path against
its production reference -- speed per template / per row, the stage split,
memory, accuracy (mismatch, dlogL, SNR) with pass/fail gates, compact waveform
comparisons -- per duration, plus an optional comparison with a previous run.

Command line::

    python -m lisatools.globalfit.speedmonitor run --sources emri,sobbh --days 180,365 \\
        --backend cuda13x --emri-table wdm_lookup_emri_cx_NF1440_DT2p5_TL32_fd8x0p01_nld2.h5
    python -m lisatools.globalfit.speedmonitor page RESULTS_DIR --baseline OLD_RESULTS_DIR

Python::

    from lisatools.globalfit import speedmonitor as sm
    common = sm.CommonConfig(sources=("sobbh",), days=(180.0,), backend="cuda13x")
    res = sm.run_monitor(common, {"sobbh": sm.config_for("sobbh", rows=(8, 32))})
    sm.build_page(res.out_dir, baseline="speed_monitor_20261001_0900")

Layout: :mod:`.config` (knob blocks), :mod:`.runner` (the in-process run),
:mod:`.records` (results directory format), :mod:`.page` (HTML), the shared
:mod:`._timing` / :mod:`._metrics` helpers, and one module per source under
:mod:`.sources` (knobs + measurement + checks + page section).
"""

from __future__ import annotations

from .config import CommonConfig, resolve_config
from .page import build_page, default_page_path
from .records import Check, Headline, read_records, read_run
from .runner import RunResult, run_monitor
from .sources import get_source, source_names

__all__ = [
    "CommonConfig",
    "RunResult",
    "run_monitor",
    "build_page",
    "default_page_path",
    "config_for",
    "get_source",
    "source_names",
    "read_records",
    "read_run",
    "Check",
    "Headline",
]


def config_for(source: str, preset: str = "production", **knobs):
    """The knob block of ``source`` at ``preset`` with ``knobs`` overriding it."""
    return resolve_config(get_source(source).Config, knobs, preset)

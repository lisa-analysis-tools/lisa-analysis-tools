"""How long the named stages of a computation take: ``with stage("name"): ...``.

The timer itself is :mod:`gpubackendtools.stagetimer`, the same for every package of the family.
Import its names from here or from there. This module adds where lisatools takes the switch from:

- A global fit sets it from ``general.stage_timing`` when it starts, or else from the environment
  setting ``GF_STAGE_TIMING``.
- In a script without a global fit the first stage reads the same setting, unless the script has
  called :func:`set_mode`. The table is then also printed when a queue stops the script.

``GF_STAGE_TIMING`` is ``off`` (the default), ``on`` (the time on the host) or ``exact`` (every
stage waits for the GPUs, so that it carries the time of its own kernels). The results are the same
for all three. The four settings that there were before still work, see
:func:`mode_from_environment`.

Written by Maria Rosell for the TDI-on-the-fly response
(:mod:`lisatools.response.tdionfly`), and later made the timer of the whole family.

Example:
    >>> from lisatools.utils.stagetimer import report, set_mode, stage
    >>> set_mode("on")
    >>> with stage("build"):
    ...     x = sum(range(10))
    >>> "build" in report()
    True
    >>> set_mode("off")
"""

import collections
import os
import warnings

from gpubackendtools import stagetimer as _timer
from gpubackendtools.stagetimer import (
    MODES,
    StageTimer,
    add,
    get_mode,
    report,
    report_on_sigterm,
    reset,
    set_devices,
    set_first_mode,
    set_mode,
    summary,
    wait,
)
from lisatools.utils.env_register import read_env

__all__ = [
    "MODES",
    "StageTimer",
    "add",
    "get_mode",
    "mode_from_environment",
    "report",
    "report_on_sigterm",
    "reset",
    "set_devices",
    "set_mode",
    "stage",
    "summary",
    "wait",
]


def mode_from_environment() -> str:
    """The value of ``GF_STAGE_TIMING``, or what the earlier settings stand for.

    There was one setting for each of four timers. They are now other names for the one switch, and
    deprecated. Without ``GF_STAGE_TIMING``, the strongest of them counts:

    - ``GF_MOVE_TIMING=1`` is ``on``;
    - ``GF_MOVE_TIMING_SYNC=1`` together with it, ``GB_PROP_TIMING_SYNC=1`` or ``all``, and
      ``MBHTDIONFLY_TIMING=1`` are ``exact``.

    Raises:
        ValueError: ``GF_STAGE_TIMING`` has another value than the three.
    """
    mode = read_env("GF_STAGE_TIMING", "").strip().lower()
    if mode:
        if mode not in MODES:
            raise ValueError(f"GF_STAGE_TIMING is one of {', '.join(MODES)}, not {mode!r}")
        return mode

    no = ("", "0", "off", "false")
    moves = read_env("GF_MOVE_TIMING") == "1"
    earlier = {
        "GF_MOVE_TIMING": "on" if moves else None,
        "GF_MOVE_TIMING_SYNC": (
            "exact" if moves and read_env("GF_MOVE_TIMING_SYNC") == "1" else None
        ),
        "GB_PROP_TIMING_SYNC": (
            "exact"
            if read_env("GB_PROP_TIMING_SYNC").strip().lower() not in no
            else None
        ),
        "MBHTDIONFLY_TIMING": (
            "exact" if read_env("MBHTDIONFLY_TIMING").strip() not in no else None
        ),
    }
    earlier = {name: mode for name, mode in earlier.items() if mode is not None}
    if not earlier:
        return "off"
    mode = "exact" if "exact" in earlier.values() else "on"
    warnings.warn(
        f"{', '.join(earlier)}: use GF_STAGE_TIMING={mode} instead. There is one switch for all "
        "timers; the old names still work for now.",
        DeprecationWarning,
        stacklevel=2,
    )
    return mode


def _first_mode() -> str:
    """For a script without a global fit: read the environment at the first stage."""
    mode = mode_from_environment()
    if mode != "off":
        report_on_sigterm()
    return mode


set_first_mode(_first_mode)


def stage(name: str, xp=None):
    """``with stage("name"): ...``, see :func:`gpubackendtools.stagetimer.stage`.

    ``xp`` is not used. The first version of this module had it, and BBHx 2.0.0b1 passes it.
    """
    return _timer.stage(name)


# The names of the first version of this module. BBHx 2.0.0b1 imports all of them, and adds to the two
# dictionaries only if TIMING is true. Its stages are in the one report.
TIMING = False
TIMERS = collections.defaultdict(float)
TIMER_COUNTS = collections.defaultdict(int)


def record(name: str, dt: float) -> None:
    """Earlier name of :func:`add`."""
    add(name, dt)


def report_timing(reset: bool = False) -> str:
    """Earlier name of :func:`report`; ``reset`` calls :func:`reset` afterwards."""
    text = report()
    if reset:
        _timer.reset()
    return text

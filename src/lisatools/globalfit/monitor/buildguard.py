"""THE BUILD GUARD: the monitor rank's page + snapshot build in a watched child.

INCIDENT (2026-10-20, 9mo job 795, 4 compute ranks on 2 nodes): node B --
compute ranks 1 and 3 and the dedicated monitor rank 5 -- was SIGKILLed by
the kernel OOM killer 80 s after a page + snapshot build started (after save
70; the builds after saves 40/50/60 of the same job had completed). Hydra
reported ranks 1 and 5 killed by signal 9, no traceback. The kernel kills
the LARGEST process, so a build that allocates too much takes down a ~70 GB
compute rank, not itself; and when the monitor rank itself dies, hydra
tears the whole job down. User request (Mike): "implement a guard against
that and audit the monitor so we can do smaller data reads"
(``docs/monitor-memory-audit.md`` is the audit).

WHAT THE GUARD DOES
-------------------
The monitor rank no longer builds in its own process. Each build runs in a
CHILD PROCESS (a fresh interpreter, not an MPI rank: the PMI/MPI environment
is scrubbed so a stray ``mpi4py`` import in the child initialises a harmless
singleton instead of contacting the job's process manager):

* the child raises its own ``oom_score_adj`` to 1000, so if the node does
  run short the kernel picks the BUILD before any compute rank;
* the child caps its data segment (``RLIMIT_DATA``; ``RLIMIT_AS`` on kernels
  before 4.7, see :func:`._memprobe.apply_child_limits`) at
  ``GF_MONITOR_MEM_LIMIT_GB`` (default ``min(48 GB, 25 % of the node's
  MemAvailable at build start)``), so an oversized read raises
  ``MemoryError`` inside the child;
* the parent (the monitor rank) polls the child's RSS and the node's
  ``MemAvailable`` every ``GF_MONITOR_POLL_S`` (1 s) and SIGKILLs the CHILD
  -- never itself -- when the RSS passes the limit or the node's available
  memory drops below ``GF_MONITOR_MIN_AVAIL_GB`` (32 GB);
* a wall limit, ``GF_MONITOR_BUILD_TIMEOUT`` (default twice
  ``GF_MONITOR_TIMEOUT``, i.e. 3600 s with the launchers' 1800; 0 = none),
  stops a wedged build (a hung NFS read). ``GF_MONITOR_TIMEOUT`` itself
  keeps its meaning for the page;
* the child's peak RSS (``wait4`` rusage, else the largest polled RSS) is
  reported on every completed build.

Every outcome other than success is a WARNING on the monitor rank, which
then carries on with the next build. Nothing here raises into the rank.

``GF_MONITOR_BUILD_CHILD=0`` restores the old in-process build on the
monitor rank (the CLI and the saver-rank hook never used this module).

Linux-only pieces (``/proc``, rlimits, ``oom_score_adj``, the parent-death
signal) are no-ops elsewhere; on macOS the watchdog reads the child's RSS
through ``ps`` so the laptop tests exercise it for real.
"""

from __future__ import annotations

import argparse
import logging
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

from . import _memprobe as mp

logger = logging.getLogger(__name__)

__all__ = [
    "BuildResult",
    "DEFAULT_TARGET",
    "CHILD_EXIT_NOTHING",
    "CHILD_EXIT_MEMORY",
    "build_child_enabled",
    "child_env",
    "child_command",
    "guard_settings",
    "run_build_child",
]

#: What the child calls with the run directory: the one shared builder.
DEFAULT_TARGET = "lisatools.globalfit.monitor.hooks:build_products"
#: Child exit code: both products switched off, nothing was built.
CHILD_EXIT_NOTHING = 10
#: Child exit code: a MemoryError escaped the build (the rlimit fired).
CHILD_EXIT_MEMORY = 11

#: Environment the child must NOT inherit: the job's process-manager
#: handles (hydra / PMI / PMIx / Open MPI). With them, an ``mpi4py`` import
#: in the child (``globalfit/run.py`` imports it at module level) would try
#: to join the job as rank N through a closed PMI file descriptor.
_SCRUB_PREFIXES = ("PMI_", "PMIX_", "HYDI_", "HYDRA_", "OMPI_", "OPAL_", "PRTE_")
_SCRUB_NAMES = ("MPI_LOCALRANKID", "MPI_LOCALNRANKS")


def _flag(env, name, default="1"):
    return str(env.get(name, default)).strip() not in ("0", "false", "False", "no", "off", "")


def _num(env, name, default):
    try:
        v = env.get(name, "")
        return float(v) if str(v).strip() else float(default)
    except (TypeError, ValueError):
        return float(default)


def build_child_enabled(environ=None) -> bool:
    """``GF_MONITOR_BUILD_CHILD`` (default ON): build in a guarded child."""
    return _flag(os.environ if environ is None else environ, "GF_MONITOR_BUILD_CHILD", "1")


def child_env(environ=None) -> dict:
    """The child's environment: the rank's, minus the process-manager handles."""
    env = dict(os.environ if environ is None else environ)
    for k in list(env):
        if k.startswith(_SCRUB_PREFIXES) or k in _SCRUB_NAMES:
            env.pop(k, None)
    # Unbuffered: the child shares the job's stdout, and a SIGKILLed child
    # would otherwise take its last buffered lines (the ones that say how far
    # it got) with it.
    env["PYTHONUNBUFFERED"] = "1"
    return env


def child_command(run_dir, *, target=DEFAULT_TARGET, limit_bytes=0, python=None):
    """argv of the build child."""
    return [python or sys.executable, "-m", "lisatools.globalfit.monitor.buildguard",
            "--child", str(run_dir), "--target", str(target),
            "--limit-bytes", str(int(limit_bytes or 0))]


def guard_settings(environ=None, *, avail=None) -> dict:
    """The guard's knobs, resolved once per build (``avail`` = MemAvailable now)."""
    env = os.environ if environ is None else environ
    limit = mp.default_mem_limit_bytes(env, avail=avail)
    page_to = _num(env, "GF_MONITOR_TIMEOUT", 1800.0)
    return dict(
        limit=int(limit),
        min_avail=int(_num(env, "GF_MONITOR_MIN_AVAIL_GB", 32.0) * mp.GB),
        timeout=_num(env, "GF_MONITOR_BUILD_TIMEOUT", 2.0 * page_to),
        poll_s=max(_num(env, "GF_MONITOR_POLL_S", 1.0), 0.01),
    )


@dataclass
class BuildResult:
    """What one guarded build did. ``status``: ``ok`` | ``nothing`` (both
    products off) | ``aborted`` (the watchdog killed the child) | ``timeout``
    | ``memory`` (MemoryError in the child) | ``failed`` (any other exit,
    including a kernel kill) | ``spawn_failed``."""

    status: str
    elapsed: float = 0.0
    peak_rss: Optional[int] = None
    returncode: Optional[int] = None
    limit: int = 0
    min_avail: int = 0
    avail_start: Optional[int] = None
    avail_end: Optional[int] = None
    abort_rss: Optional[int] = None
    abort_avail: Optional[int] = None
    reason: str = ""
    pid: Optional[int] = None
    notes: list = field(default_factory=list)


def _sigkill(pid):
    os.kill(int(pid), signal.SIGKILL)


def _maxrss_bytes(ru):
    """``ru_maxrss`` in bytes (Linux reports KiB, macOS bytes)."""
    try:
        v = int(ru.ru_maxrss)
    except (AttributeError, TypeError, ValueError):
        return None
    if v <= 0:
        return None
    return v if sys.platform == "darwin" else v * 1024


def _reap(pid, *, block_s, sleep, clock):
    """``(status, rusage)`` once ``pid`` has exited, waiting up to ``block_s``;
    ``(None, None)`` if it has not (a process in uninterruptible I/O dies only
    when the read returns)."""
    t0 = clock()
    while True:
        try:
            got, status, ru = os.wait4(int(pid), os.WNOHANG)
        except ChildProcessError:
            return 0, None
        if got:
            return status, ru
        if clock() - t0 >= block_s:
            return None, None
        sleep(0.05)


def _exitcode(status):
    try:
        return os.waitstatus_to_exitcode(status)
    except (ValueError, TypeError):
        return None


def run_build_child(run_dir, *, environ=None, target=DEFAULT_TARGET,
                    limit_bytes=None, min_avail_bytes=None, timeout=None,
                    poll_s=None, rss: Optional[Callable] = None,
                    avail: Optional[Callable] = None,
                    kill: Optional[Callable] = None,
                    on_poll: Optional[Callable] = None,
                    clock=time.monotonic, sleep=time.sleep,
                    popen=subprocess.Popen) -> BuildResult:
    """Run one page + snapshot build for ``run_dir`` in a watched child.

    Never raises. ``rss(pid)`` / ``avail()`` / ``kill(pid)`` are injectable
    (tests); by default they are ``/proc`` reads (``ps`` for the RSS off
    Linux) and SIGKILL. ``kill`` is only ever called with the CHILD's pid.
    ``on_poll()`` runs once per poll (the rank drains its notices there).
    """
    env = os.environ if environ is None else environ
    rss = rss if rss is not None else (lambda pid: mp.rss_bytes(pid))
    avail = avail if avail is not None else mp.mem_available_bytes
    kill = kill if kill is not None else _sigkill
    a0 = avail()
    s = guard_settings(env, avail=a0)
    limit = int(limit_bytes if limit_bytes is not None else s["limit"])
    min_avail = int(min_avail_bytes if min_avail_bytes is not None else s["min_avail"])
    timeout = float(timeout if timeout is not None else s["timeout"])
    poll_s = float(poll_s if poll_s is not None else s["poll_s"])
    res = BuildResult(status="failed", limit=limit, min_avail=min_avail, avail_start=a0)
    t0 = clock()
    try:
        proc = popen(child_command(run_dir, target=target, limit_bytes=limit),
                     env=child_env(env), close_fds=True)
    except Exception as e:  # noqa: BLE001 -- a failed spawn is a skipped build
        res.status, res.reason = "spawn_failed", f"{type(e).__name__}: {e}"
        res.elapsed = clock() - t0
        res.avail_end = avail()
        return res
    pid = int(proc.pid)
    res.pid = pid
    peak = None
    status = ru = None
    reaped_elsewhere = False
    while True:
        try:
            got, st, r = os.wait4(pid, os.WNOHANG)
        except ChildProcessError:
            # someone else reaped it (a SIGCHLD handler set to SIG_IGN): it is
            # gone, but how it ended is not known
            reaped_elsewhere = True
            break
        if got:
            status, ru = st, r
            break
        try:
            cur = rss(pid)
            av = avail()
        except Exception as e:  # noqa: BLE001 -- an unwatched child is not an option
            cur = av = None
            res.notes.append(f"probe failed ({type(e).__name__}: {e}); child killed")
            try:
                kill(pid)
            except Exception:  # noqa: BLE001
                pass
            status, ru = _reap(pid, block_s=120.0, sleep=sleep, clock=clock)
            res.status, res.reason = "failed", f"the watchdog's probe failed ({type(e).__name__})"
            res.elapsed = clock() - t0
            res.returncode = _exitcode(status) if status is not None else None
            return res
        if cur is not None:
            peak = cur if peak is None else max(peak, cur)
        why = None
        if cur is not None and limit > 0 and cur > limit:
            why = "rss"
        elif av is not None and min_avail > 0 and av < min_avail:
            why = "avail"
        elif timeout > 0 and (clock() - t0) > timeout:
            why = "timeout"
        if why is not None:
            res.abort_rss, res.abort_avail = cur, av
            try:
                kill(pid)
            except (ProcessLookupError, OSError) as e:
                res.notes.append(f"kill failed ({type(e).__name__}: {e})")
            status, ru = _reap(pid, block_s=120.0, sleep=sleep, clock=clock)
            res.status = "timeout" if why == "timeout" else "aborted"
            res.reason = {
                "rss": f"child RSS {mp.fmt_gb(cur)} GB over the {mp.fmt_gb(limit)} GB limit",
                "avail": (f"node MemAvailable {mp.fmt_gb(av)} GB below the "
                          f"{mp.fmt_gb(min_avail)} GB floor"),
                "timeout": f"build over {timeout:.0f} s (GF_MONITOR_BUILD_TIMEOUT)",
            }[why]
            if status is None:
                res.notes.append(f"child {pid} not yet reaped after SIGKILL "
                                 "(uninterruptible I/O?); it will exit when the read returns")
            break
        if on_poll is not None:
            try:
                on_poll()
            except Exception:  # noqa: BLE001
                pass
        sleep(poll_s)
    try:
        proc.returncode = _exitcode(status) if status is not None else -9
    except Exception:  # noqa: BLE001
        pass
    res.elapsed = clock() - t0
    res.returncode = _exitcode(status) if status is not None else None
    mx = _maxrss_bytes(ru) if ru is not None else None
    res.peak_rss = max([v for v in (peak, mx) if v is not None], default=None)
    res.avail_end = avail()
    if res.status in ("aborted", "timeout"):
        return res
    if reaped_elsewhere:
        res.status = "failed"
        res.reason = "exit status unknown (the child was reaped elsewhere)"
        return res
    rc = res.returncode
    if rc == 0:
        res.status = "ok"
    elif rc == CHILD_EXIT_NOTHING:
        res.status = "nothing"
    elif rc == CHILD_EXIT_MEMORY:
        res.status = "memory"
        res.reason = f"MemoryError in the child at the {mp.fmt_gb(limit)} GB limit"
    else:
        res.status = "failed"
        if rc is not None and rc < 0:
            res.reason = (f"child killed by signal {-rc}"
                          + (" (the kernel OOM killer, or an external kill)"
                             if -rc == signal.SIGKILL else ""))
        else:
            res.reason = f"child exited {rc}"
    return res


# ----------------------------------------------------------------------------
# THE CHILD SIDE: ``python -m lisatools.globalfit.monitor.buildguard --child``
# ----------------------------------------------------------------------------
def _resolve_target(spec):
    """``module:function`` or ``/path/file.py:function`` -> the callable."""
    mod, _, fn = str(spec).rpartition(":")
    if not mod or not fn:
        raise ValueError(f"build target {spec!r} is not 'module:function'")
    if mod.endswith(".py"):
        import importlib.util

        sp = importlib.util.spec_from_file_location("_gf_build_target", mod)
        m = importlib.util.module_from_spec(sp)
        sp.loader.exec_module(m)
    else:
        import importlib

        m = importlib.import_module(mod)
    return getattr(m, fn)


def _parent_death_signal():
    """Linux: SIGKILL this child if the monitor rank dies first (best effort)."""
    if not mp.is_linux():
        return False
    try:
        import ctypes

        libc = ctypes.CDLL(None, use_errno=True)
        PR_SET_PDEATHSIG = 1
        return libc.prctl(PR_SET_PDEATHSIG, int(signal.SIGKILL), 0, 0, 0) == 0
    except Exception:  # noqa: BLE001
        return False


def _child_main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="buildguard --child")
    ap.add_argument("--child", required=True, metavar="RUN_DIR")
    ap.add_argument("--target", default=DEFAULT_TARGET)
    ap.add_argument("--limit-bytes", type=int, default=0)
    a = ap.parse_args(argv)
    root = logging.getLogger()
    if not root.handlers:
        logging.basicConfig(
            level=logging.INFO, stream=sys.stdout,
            format="%(asctime)s - [monitor-build] %(name)s - %(levelname)s - %(message)s")
    info = mp.apply_child_limits(a.limit_bytes, log=lambda m: logger.warning(
        "[GF_MONITOR_BUILD] %s", m))
    pd = _parent_death_signal()
    logger.info("[GF_MONITOR_BUILD] child pid %d: oom_score_adj %s, rlimit %s, "
                "parent-death signal %s", os.getpid(), info["oom_score_adj"],
                info["rlimit"], "on" if pd else "off")
    try:
        fn = _resolve_target(a.target)
        out = fn(a.child)
    except MemoryError as e:
        logger.error("[GF_MONITOR_BUILD] MemoryError in the build child (limit %s GB): %s",
                     mp.fmt_gb(a.limit_bytes), e)
        return CHILD_EXIT_MEMORY
    except BaseException as e:  # noqa: BLE001 -- the parent reads the exit code
        import traceback

        logger.error("[GF_MONITOR_BUILD] build failed in the child (%s: %s)\n%s",
                     type(e).__name__, e, traceback.format_exc()[-4000:])
        return 1
    return 0 if out is not None else CHILD_EXIT_NOTHING


if __name__ == "__main__":
    sys.stdout.flush()
    sys.exit(_child_main(sys.argv[1:]))

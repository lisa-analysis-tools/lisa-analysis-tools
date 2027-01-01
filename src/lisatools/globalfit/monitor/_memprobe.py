"""Cheap host-memory probes, stdlib only (no numpy, no psutil).

WHY (2026-10-20, 9mo job 795): node B was SIGKILLed by the kernel OOM killer
80 s into a monitor page build. The job log could not say what had grown,
because nothing on any rank ever logged host memory. This module is the one
place that reads it, for three callers:

* the monitor rank's build guard (:mod:`.buildguard`): the build child's RSS
  and the node's ``MemAvailable``, polled while a page/snapshot builds;
* the build child itself (:func:`apply_child_limits`): ``oom_score_adj`` and
  the data rlimit, so a runaway read raises ``MemoryError`` in the child and,
  failing that, the kernel picks the BUILD before any compute rank;
* every compute rank (:class:`MemTelemetry`, from the fan-out serve path in
  ``moves/walkerfanout.py``): one ``[GF_MEM]`` line whenever its RSS or the
  node's available memory moved by more than 2 GB, or every ~10 min.

LINUX ONLY where it touches the kernel: ``/proc`` and ``setrlimit``. Off Linux
every probe returns ``None`` and every limit is a logged no-op, so the laptop
tests run; :func:`rss_bytes` alone falls back to ``ps -o rss=`` there (one
fork per poll, used only by the guard's watchdog, never by a compute rank).
"""

from __future__ import annotations

import os
import subprocess
import sys
import time

__all__ = [
    "GB",
    "is_linux",
    "rss_bytes",
    "mem_available_bytes",
    "fmt_gb",
    "default_mem_limit_bytes",
    "apply_child_limits",
    "MemTelemetry",
]

GB = 1024 ** 3


def is_linux(platform=None) -> bool:
    return str(platform if platform is not None else sys.platform).startswith("linux")


def _status_field(pid, key, proc_root="/proc"):
    """``key`` (e.g. ``VmRSS``) from ``/proc/<pid>/status`` in BYTES, or None."""
    try:
        with open(os.path.join(proc_root, str(pid), "status")) as fh:
            for line in fh:
                if line.startswith(key + ":"):
                    parts = line.split()
                    # "VmRSS:   123456 kB"
                    return int(parts[1]) * (1024 if len(parts) > 2 and parts[2].lower() == "kb" else 1)
    except (OSError, ValueError, IndexError):
        return None
    return None


def rss_bytes(pid=None, *, proc_root="/proc", allow_ps=True):
    """Resident set size of ``pid`` (default: this process) in bytes, or None.

    Linux: ``/proc/<pid>/status`` ``VmRSS``. Elsewhere: ``ps -o rss=`` when
    ``allow_ps`` (the laptop tests of the watchdog), else None.
    """
    pid = os.getpid() if pid is None else int(pid)
    if is_linux() or os.path.isdir(os.path.join(proc_root, str(pid))):
        return _status_field(pid, "VmRSS", proc_root)
    if not allow_ps:
        return None
    try:
        out = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True,
                             text=True, timeout=5)
        s = out.stdout.strip()
        return int(s) * 1024 if s else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def mem_available_bytes(*, meminfo="/proc/meminfo"):
    """The node's ``MemAvailable`` in bytes (Linux), or None."""
    try:
        with open(meminfo) as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        return None
    return None


def fmt_gb(nbytes, nd=1):
    """``"12.3"`` for bytes, ``"n/a"`` for None."""
    if nbytes is None:
        return "n/a"
    return f"{float(nbytes) / GB:.{nd}f}"


def _env_float(environ, name, default):
    try:
        v = environ.get(name, "")
        return float(v) if str(v).strip() else default
    except (TypeError, ValueError):
        return default


def default_mem_limit_bytes(environ=None, *, avail=None, cap_gb=48.0, frac=0.25):
    """The build child's memory limit in bytes.

    ``GF_MONITOR_MEM_LIMIT_GB`` when set (> 0); else ``min(cap_gb, frac x the
    node's MemAvailable)`` read at build start; ``cap_gb`` when MemAvailable is
    unknown (off Linux).
    """
    env = os.environ if environ is None else environ
    v = _env_float(env, "GF_MONITOR_MEM_LIMIT_GB", 0.0)
    if v > 0:
        return int(v * GB)
    if avail is None:
        avail = mem_available_bytes()
    cap = int(cap_gb * GB)
    if avail is None:
        return cap
    return int(min(cap, frac * float(avail)))


def _kernel_at_least(release, major, minor):
    try:
        bits = str(release).split(".")
        return (int(bits[0]), int("".join(c for c in bits[1] if c.isdigit()) or 0)) >= (major, minor)
    except (IndexError, ValueError):
        return False


def apply_child_limits(limit_bytes, *, platform=None, proc_root="/proc",
                       setrlimit=None, getrlimit=None, release=None, log=None):
    """IN THE BUILD CHILD: make it the OOM killer's first choice and cap its data.

    1. ``/proc/self/oom_score_adj`` <- 1000. An unprivileged process may
       RAISE its own score (lowering needs CAP_SYS_RESOURCE), so this works
       on every compute node. When the node does run out, the kernel then
       kills the build child -- the largest-score process -- instead of the
       ~70 GB compute rank it would otherwise pick by size.
    2. ``RLIMIT_DATA`` <- ``limit_bytes`` (soft). Since Linux 4.7 the data
       limit counts every private writable mapping, anonymous ``mmap``
       included -- which is where numpy puts every large array -- so an
       oversized read fails INSIDE the child with ``MemoryError`` long before
       the node is short. Kernels before 4.7 count only ``brk``; there
       ``RLIMIT_AS`` is used instead, set to ``limit_bytes`` PLUS the child's
       current ``VmSize``. The trade-off: AS counts every mapping, including
       read-only shared libraries and reserved-but-untouched address space
       (thread stacks, allocator arenas, a JAX/XLA or CUDA reservation), so
       the baseline is added to avoid tripping on address space that is not
       memory; a library that later reserves a large range can still trip it
       spuriously. That costs one build (a MemoryError), never the run.

    Returns a dict of what was applied (and why not). Never raises. Off Linux
    both steps are no-ops (macOS ignores ``RLIMIT_DATA`` for mmap and has no
    ``oom_score_adj``).
    """
    import resource

    plat = sys.platform if platform is None else platform
    setr = resource.setrlimit if setrlimit is None else setrlimit
    getr = resource.getrlimit if getrlimit is None else getrlimit
    out = {"oom_score_adj": None, "rlimit": None, "limit_bytes": int(limit_bytes or 0),
           "notes": []}

    def _note(msg):
        out["notes"].append(msg)
        if log is not None:
            try:
                log(msg)
            except Exception:  # noqa: BLE001
                pass

    if not is_linux(plat):
        _note(f"memory limits skipped: not Linux ({plat})")
        return out
    # 1. OOM score
    try:
        with open(os.path.join(proc_root, "self", "oom_score_adj"), "w") as fh:
            fh.write("1000")
        out["oom_score_adj"] = 1000
    except OSError as e:
        _note(f"oom_score_adj not raised ({type(e).__name__}: {e})")
    # 2. data rlimit
    lim = int(limit_bytes or 0)
    if lim <= 0:
        _note("no memory limit requested")
        return out
    rel = os.uname().release if release is None else release
    use_data = _kernel_at_least(rel, 4, 7) and hasattr(resource, "RLIMIT_DATA")
    which = "RLIMIT_DATA" if use_data else "RLIMIT_AS"
    res = getattr(resource, which, None)
    if res is None:
        _note(f"{which} unavailable; no rlimit set")
        return out
    soft = lim
    if not use_data:
        vms = _status_field("self", "VmSize", proc_root) or 0
        soft = lim + int(vms)
    try:
        _cur_soft, hard = getr(res)
        if hard not in (-1, getattr(resource, "RLIM_INFINITY", -1)) and soft > hard:
            soft = hard
        setr(res, (soft, hard))
        out["rlimit"] = (which, int(soft))
    except (OSError, ValueError) as e:
        _note(f"{which} not set ({type(e).__name__}: {e})")
    return out


class MemTelemetry:
    """Throttled ``[GF_MEM]`` lines for a long-lived rank.

    :meth:`maybe_line` returns a line (and records it) when this process's
    RSS or the node's ``MemAvailable`` moved by more than ``delta_gb`` since
    the last line (but not within ``min_s`` of it, so a rank whose RSS swings
    by a few GB between proposes does not log every call), or ``every_s`` has
    passed; otherwise ``None``. Off Linux (no ``/proc``) it is always
    ``None``: nothing to say, nothing to cost. One ``/proc/self/status`` + one
    ``/proc/meminfo`` read per call.
    """

    def __init__(self, delta_gb=2.0, every_s=600.0, min_s=30.0, *, rss=None, avail=None,
                 clock=time.monotonic):
        self.delta = float(delta_gb) * GB
        self.every = float(every_s)
        self.min_s = float(min_s)
        self._rss = rss if rss is not None else (
            lambda: rss_bytes(allow_ps=False) if is_linux() else None)
        self._avail = avail if avail is not None else mem_available_bytes
        self._clock = clock
        self.last = None            # (t, rss, avail) of the last line

    def maybe_line(self, label):
        r = self._rss()
        a = self._avail()
        if r is None and a is None:
            return None
        now = self._clock()
        if self.last is not None:
            t0, r0, a0 = self.last
            moved = ((r is not None and r0 is not None and abs(r - r0) > self.delta)
                     or (a is not None and a0 is not None and abs(a - a0) > self.delta))
            if not ((moved and now - t0 >= self.min_s) or now - t0 >= self.every):
                return None
        self.last = (now, r, a)
        return f"[GF_MEM] {label} rss {fmt_gb(r)} GB node_avail {fmt_gb(a)} GB"

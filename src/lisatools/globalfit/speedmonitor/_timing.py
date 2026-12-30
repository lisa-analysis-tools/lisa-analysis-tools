"""Device-synced timing and memory probes shared by every source benchmark.

GPU kernels are asynchronous, so every timer here synchronises the device
before it starts and before it stops: the cost lands on the call that launched
it. ``Device`` is bound to a backend name at construction (no backend kwargs on
the helpers); on the CPU every device operation is a no-op.
"""

from __future__ import annotations

import gc
import inspect
import resource
import sys
import threading
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

__all__ = [
    "Device",
    "Timing",
    "timed",
    "StageClock",
    "MemProbe",
    "rss_peak_gb",
    "is_oom",
    "start_watchdog",
]

_IS_MAC = sys.platform == "darwin"


def rss_peak_gb() -> float:
    """PEAK resident set size of this process (``ru_maxrss``), GB."""
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1e9 if _IS_MAC else r / 1e6


def _watchdog(cap: float) -> None:
    import os

    while True:
        if rss_peak_gb() > cap:
            print(f"[speedmonitor watchdog] RSS {rss_peak_gb():.2f} GB > cap {cap} GB -> exit 42",
                  flush=True)
            os._exit(42)
        time.sleep(0.3)


def start_watchdog(cap_gb: float) -> None:
    """Daemon thread: hard exit 42 once the PEAK RSS passes ``cap_gb`` (0 = off)."""
    if cap_gb and float(cap_gb) > 0:
        threading.Thread(target=_watchdog, args=(float(cap_gb),), daemon=True).start()


def is_oom(exc: BaseException) -> bool:
    """CuPy / JAX / host out-of-memory, by type or message."""
    name, msg = type(exc).__name__, str(exc)
    return (isinstance(exc, MemoryError) or "OutOfMemory" in name
            or "RESOURCE_EXHAUSTED" in msg or "out of memory" in msg.lower()
            or "cudaErrorMemoryAllocation" in msg or "CUDA_ERROR_OUT_OF_MEMORY" in msg)


class Device:
    """The compute device of one backend: sync, the CuPy pool, device memory."""

    def __init__(self, backend: str):
        self.backend = str(backend)
        self.gpu = self.backend != "cpu"

    @property
    def xp(self):
        if self.gpu:
            import cupy

            return cupy
        return np

    def sync(self) -> None:
        if self.gpu:
            import cupy

            cupy.cuda.Device().synchronize()

    def pool_reset(self) -> None:
        """Release the CuPy pools' cached blocks (no-op on the CPU)."""
        if self.gpu:
            import cupy

            self.sync()
            cupy.get_default_memory_pool().free_all_blocks()
            cupy.get_default_pinned_memory_pool().free_all_blocks()

    def pool_gb(self) -> tuple:
        """``(used, total)`` GB of the CuPy default pool (NaN on the CPU)."""
        if not self.gpu:
            return float("nan"), float("nan")
        import cupy

        pool = cupy.get_default_memory_pool()
        return pool.used_bytes() / 1e9, pool.total_bytes() / 1e9

    def name(self) -> Optional[str]:
        if not self.gpu:
            return None
        try:
            import cupy

            n = cupy.cuda.runtime.getDeviceProperties(cupy.cuda.Device().id)["name"]
            return n.decode() if isinstance(n, bytes) else str(n)
        except Exception:  # noqa: BLE001
            return None


@dataclass
class Timing:
    """One cold call, then ``repeats`` warm calls (seconds)."""

    cold: float
    warm: list = field(default_factory=list)

    @property
    def median(self) -> float:
        return float(np.median(self.warm)) if self.warm else self.cold

    @property
    def mean(self) -> float:
        return float(np.mean(self.warm)) if self.warm else self.cold


def timed(fn: Callable[[], object], sync: Callable[[], None], repeats: int = 0,
          keep: Optional[list] = None) -> Timing:
    """Time ``fn()`` once cold and ``repeats`` times warm, with a device sync around each.

    ``keep`` (a list) receives the cold call's return value.
    """
    sync()
    t0 = time.perf_counter()
    out = fn()
    sync()
    cold = time.perf_counter() - t0
    if keep is not None:
        keep.append(out)
    del out
    warm = []
    for _ in range(int(repeats)):
        sync()
        t0 = time.perf_counter()
        fn()
        sync()
        warm.append(time.perf_counter() - t0)
    return Timing(cold, warm)


_MISSING = object()


class StageClock:
    """Device-synced per-stage accumulators installed as method wrappers.

    ``wrap(owner, name, label)`` replaces ``owner.name`` (a class, an instance or
    a module) with a wrapper that synchronises before and after the call and
    adds the elapsed time to ``acc[label]``. Static methods stay static. Every
    wrap is undone by :meth:`restore` (also on leaving a ``with`` block), so the
    installed code is never left patched. ``order`` keeps the labels in the
    order they were wrapped (the print order of the original scripts).
    """

    def __init__(self, sync: Callable[[], None], recorder: Optional[Callable] = None):
        self._sync = sync
        self._recorder = recorder
        self.acc = defaultdict(float)
        self.cnt = defaultdict(int)
        self.order = []
        self._installed = []

    def wrap(self, owner, name: str, label: str) -> None:
        orig = getattr(owner, name)
        raw = owner.__dict__.get(name, _MISSING) if hasattr(owner, "__dict__") else _MISSING
        # a classmethod comes back from getattr already bound: re-install it static
        static = isinstance(owner, type) and isinstance(inspect.getattr_static(owner, name),
                                                       (staticmethod, classmethod))
        clock = self

        def stage_timed(*a, **k):
            clock._sync()
            t0 = time.perf_counter()
            try:
                return orig(*a, **k)
            finally:
                clock._sync()
                dt = time.perf_counter() - t0
                clock.acc[label] += dt
                clock.cnt[label] += 1
                if clock._recorder is not None:
                    clock._recorder(label, dt)

        try:
            stage_timed.__wrapped__ = orig
            stage_timed.__name__ = getattr(orig, "__name__", name)
        except (AttributeError, TypeError):
            pass
        setattr(owner, name, staticmethod(stage_timed) if static else stage_timed)
        self._installed.append((owner, name, raw))
        if label not in self.order:
            self.order.append(label)

    def clear(self) -> None:
        self.acc.clear()
        self.cnt.clear()

    def restore(self) -> None:
        for owner, name, raw in reversed(self._installed):
            try:
                if raw is _MISSING:
                    delattr(owner, name)
                else:
                    setattr(owner, name, raw)
            except AttributeError:
                pass
        self._installed = []

    def per(self, n: float, scale: float = 1.0) -> dict:
        """``{label: acc / n * scale}`` in wrap order (labels that ran only)."""
        return {lab.strip(): self.acc[lab] / n * scale for lab in self.order if lab in self.acc}

    def calls(self, n: float = 1.0) -> dict:
        return {lab.strip(): self.cnt[lab] / n for lab in self.order if lab in self.cnt}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.restore()
        return False


class MemProbe:
    """CuPy pool, JAX ``memory_stats`` and a device-level (``cudaMemGetInfo``) peak sampler.

    ``begin()`` frees the CuPy pools, records the device baseline and resets the
    sampler peak; ``end(start)`` reads everything back. On the CPU only the host
    peak RSS (process lifetime) is recorded.
    """

    def __init__(self, device: Device, period_s: float = 0.02):
        self.device = device
        self.period = float(period_s)
        self._lock = threading.Lock()
        self._peak = 0
        self._stop = False
        self.total_bytes = None
        if device.gpu:
            threading.Thread(target=self._loop, daemon=True).start()

    def close(self) -> None:
        self._stop = True

    def _loop(self) -> None:
        import cupy

        while not self._stop:
            try:
                free, total = cupy.cuda.runtime.memGetInfo()
            except Exception:  # noqa: BLE001 - transient driver hiccup
                time.sleep(self.period)
                continue
            self.total_bytes = int(total)
            used = int(total) - int(free)
            with self._lock:
                self._peak = max(self._peak, used)
            time.sleep(self.period)

    @staticmethod
    def jax_stats() -> Optional[dict]:
        if "jax" not in sys.modules:
            return None
        try:
            st = sys.modules["jax"].devices()[0].memory_stats()
        except Exception:  # noqa: BLE001
            return None
        if not st:
            return None
        return dict(in_use_gb=st.get("bytes_in_use", 0) / 1e9,
                    peak_gb=st.get("peak_bytes_in_use", 0) / 1e9,
                    limit_gb=(st.get("bytes_limit") or 0) / 1e9)

    def begin(self) -> dict:
        gc.collect()
        start = dict(jax=self.jax_stats(), rss_gb=rss_peak_gb())
        if self.device.gpu:
            import cupy

            self.device.pool_reset()
            free, total = cupy.cuda.runtime.memGetInfo()
            base = int(total) - int(free)
            with self._lock:
                self._peak = base
            start["device_base"] = base
        return start

    def end(self, start: dict) -> dict:
        """Never raises (a failed configuration may leave the device unhappy)."""
        try:
            out = dict(rss_peak_gb=rss_peak_gb())
            j1, j0 = self.jax_stats(), start.get("jax")
            out["jax_in_use_gb"] = None if j1 is None else j1["in_use_gb"]
            out["jax_peak_gb"] = None if j1 is None else j1["peak_gb"]
            out["jax_peak_increase_gb"] = (None if (j1 is None or j0 is None)
                                           else j1["peak_gb"] - j0["peak_gb"])
            if self.device.gpu:
                self.device.sync()
                used, total = self.device.pool_gb()
                out["cupy_pool_used_gb"], out["cupy_pool_total_gb"] = used, total
                time.sleep(3 * self.period)  # let the sampler see the tail
                with self._lock:
                    peak = self._peak
                base = start["device_base"]
                out["device_base_gb"] = base / 1e9
                out["device_peak_gb"] = peak / 1e9
                out["device_peak_delta_gb"] = (peak - base) / 1e9
                out["device_total_gb"] = (None if self.total_bytes is None
                                          else self.total_bytes / 1e9)
            return out
        except Exception as exc:  # noqa: BLE001
            return dict(error=f"{type(exc).__name__}: {exc}", rss_peak_gb=rss_peak_gb())

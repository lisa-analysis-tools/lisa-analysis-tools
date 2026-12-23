"""One persistent worker process per card: the process twin of the per-split thread pool.

The per-split threads of :class:`~lisatools.analysiscontainer.AnalysisContainerArray` share one interpreter
and one CUDA process, so whatever is serial in either (Python's lock held by a waveform generator, a wait
taken in turn in the driver) is paid once per card, one card after the other. A process per card shares
neither. :class:`CardWorkerPool` keeps the contract of ``AnalysisContainerArray._loop_operation``: one
operation per split, results aligned to the splits, empty splits give ``None``, a worker's exception is
raised in the caller.

What differs from threads, by necessity:

* An operation is a picklable callable (a module-level function) called in the worker as
  ``operation(ctx, *args, **kwargs)``. ``ctx`` is the worker's :class:`WorkerContext`; objects that must
  outlive a call (a waveform generator, a likelihood workspace) live in ``ctx.objects``.
* Arguments and results cross a pipe, so they are host values (numbers, numpy arrays). GPU objects of
  the main process cannot be sent: a worker builds its own (:meth:`CardWorkerPool.build`). A cupy array
  returned by an operation would be rebuilt on the *caller's* current device: return numpy.
* Each worker sees one card only, as device 0 (``CUDA_VISIBLE_DEVICES`` is set before its interpreter
  starts), so cupy and JAX both land on it without any pinning.

No MPI: plain :mod:`multiprocessing` with the ``spawn`` start method, one pipe per worker.
"""

from __future__ import annotations

import atexit
import logging
import multiprocessing
import os
import pickle
import signal
import sys
import threading
import time
import traceback
from dataclasses import dataclass, field
from multiprocessing.connection import wait as _wait_ready
from typing import Any, Callable, Optional, Sequence

__all__ = [
    "CardWorkerPool",
    "CardWorkerError",
    "WorkerContext",
    "visible_device_for",
    "cap_fft_plan_cache",
    "Rebuild",
    "as_recipe",
    "from_recipe",
    "build_from_recipe",
]

logger = logging.getLogger(__name__)

_ENV = "CUDA_VISIBLE_DEVICES"
_DEFAULT = object()
#: serializes the short window in which the parent's environment carries one child's device list
_START_LOCK = threading.Lock()


class CardWorkerError(RuntimeError):
    """A worker failed: its operation raised, it died, or its reply did not arrive.

    ``remote_traceback`` is the worker's traceback text when its operation raised; the original exception is
    the ``__cause__`` when it could be sent back.
    """

    def __init__(self, message: str, remote_traceback: Optional[str] = None):
        super().__init__(
            message
            if remote_traceback is None
            else f"{message}\n--- worker traceback ---\n{remote_traceback}"
        )
        self.remote_traceback = remote_traceback


@dataclass
class WorkerContext:
    """What an operation finds in its worker.

    Attributes:
        index: position of the worker in the pool (the split index).
        gpu: the card's id as the main process names it (an entry of ``gpus``); ``None`` on the CPU path.
            Inside the worker that card is device 0.
        objects: named objects kept between calls (see :meth:`CardWorkerPool.build`).
    """

    index: int
    gpu: Optional[int]
    objects: dict = field(default_factory=dict)


def visible_device_for(gpu: Optional[int], parent_value: Optional[str]) -> str:
    """The ``CUDA_VISIBLE_DEVICES`` of the worker that owns ``gpu``.

    ``gpu`` is a device id as the main process counts them, so an index into the main process's own
    ``CUDA_VISIBLE_DEVICES`` when that is set (a batch system usually sets it) and a plain id otherwise.
    ``None`` (CPU path) hides every card from the worker.
    """
    if gpu is None:
        return ""
    gpu = int(gpu)
    if gpu < 0:
        raise ValueError(f"Device id must not be negative: {gpu}.")
    if parent_value is None:
        return str(gpu)
    entries = [e.strip() for e in parent_value.split(",") if e.strip()]
    if gpu >= len(entries):
        raise ValueError(
            f"Device {gpu} is not among the {len(entries)} of {_ENV}={parent_value!r}."
        )
    return entries[gpu]


def cap_fft_plan_cache(ctx: WorkerContext) -> None:
    """Default worker initializer on a card: keep one cuFFT plan, as every transforming thread of a run does."""
    import cupy

    from .device import limit_fft_plan_cache

    limit_fft_plan_cache(cupy, [0])


@dataclass(frozen=True)
class Rebuild:
    """A device object as its class and recorded constructor arguments, to be built again in a worker."""

    cls: type
    args: tuple
    kwargs: dict
    configure: bool = False

    def build(self):
        obj = self.cls(*from_recipe(self.args), **from_recipe(self.kwargs))
        if self.configure:
            obj._ensure_configured()
        return obj


def as_recipe(value):
    """``value`` with every orbits and domain-settings object replaced by a :class:`Rebuild` of it.

    These hold device arrays of the process that made them; both record how they were constructed
    (``args`` / ``kwargs``), which is how the per-device replicas of a multi-card run are made already
    (:mod:`lisatools.utils.devicereplicas`). Containers are walked; anything else is kept and must pickle.
    """
    from ..detector import Orbits
    from ..domains import DomainSettingsBase

    if isinstance(value, Orbits):
        return Rebuild(type(value), tuple(value.args), dict(value.kwargs), configure=True)
    if isinstance(value, DomainSettingsBase):
        return Rebuild(type(value), as_recipe(tuple(value.args)), as_recipe(dict(value.kwargs)))
    if isinstance(value, dict):
        return {k: as_recipe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(as_recipe(v) for v in value)
    return value


def from_recipe(value):
    """The inverse of :func:`as_recipe`, run in the process that will own the objects."""
    if isinstance(value, Rebuild):
        return value.build()
    if isinstance(value, dict):
        return {k: from_recipe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(from_recipe(v) for v in value)
    return value


def build_from_recipe(cls, kwargs_recipe: dict):
    """``cls(**kwargs)`` from the :func:`as_recipe` form of its keyword arguments (a factory for ``build``)."""
    return cls(**from_recipe(kwargs_recipe))


def _resident_bytes() -> Optional[int]:
    """Resident memory of this process now, or ``None`` where there is no ``/proc`` (macOS).

    Not ``getrusage``: the peak it reports survives ``exec``, so in a fresh worker it shows the parent's.
    """
    try:
        with open("/proc/self/statm") as f:
            return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    except OSError:
        return None


def _describe(exc: BaseException) -> tuple:
    """``(text, traceback text, pickled exception or None)`` of an exception raised in a worker."""
    text = f"{type(exc).__name__}: {exc}"
    trace = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    try:
        payload = pickle.dumps(exc)
        pickle.loads(payload)
    except (
        Exception
    ):  # noqa: BLE001 -- an exception that does not survive pickling travels as text only
        payload = None
    return text, trace, payload


def _tie_to_parent(parent_pid: int, kill_with_parent: bool) -> None:
    """Make sure this worker does not outlive the main process, however that dies.

    A worker notices a closed pipe only when it next reads or writes it, so one that is busy (or stuck) when
    the main process is killed would stay, holding its card's memory. Two measures:

    * with ``kill_with_parent`` (Linux): the kernel kills the worker when the thread that started it ends
      (``PR_SET_PDEATHSIG``). That thread must live as long as the main process, which is why the pool asks
      for this only when it is created from the main thread;
    * always: a watch thread that leaves as soon as the worker has a new parent. It needs Python's lock, so
      it acts within about a second unless the worker is stuck inside a call that holds the lock.

    Either way the worker is gone without its exit handlers; the shared-memory segments it owned are removed
    by multiprocessing's resource tracker once every process of the run has exited.
    """
    if kill_with_parent and sys.platform.startswith("linux"):
        import ctypes

        ctypes.CDLL(None, use_errno=True).prctl(
            1, int(signal.SIGKILL), 0, 0, 0
        )  # 1: PR_SET_PDEATHSIG

    def watch():
        while True:
            if os.getppid() != parent_pid:
                os._exit(1)
            time.sleep(1.0)

    threading.Thread(target=watch, name="card-worker-parent-watch", daemon=True).start()


def _worker_main(
    conn,
    index: int,
    gpu: Optional[int],
    initializer: Optional[Callable],
    parent_pid: int,
    kill_with_parent: bool,
) -> None:
    # the main process decides; an interrupt must not land mid-kernel
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    _tie_to_parent(parent_pid, kill_with_parent)
    # A worker shares its card with the main process: JAX must never reserve most of the card when it
    # starts there. lisatools sets this when its JAX modules are imported, but anything that touches JAX
    # before that (a memory report, say) would start it without.
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    ctx = WorkerContext(index=index, gpu=gpu)
    try:
        info = {"pid": os.getpid(), "visible": os.environ.get(_ENV), "pci_bus_id": None}
        if gpu is not None:
            import cupy

            info["pci_bus_id"] = cupy.cuda.Device(0).pci_bus_id
        if initializer is not None:
            initializer(ctx)
        info["resident_bytes"] = _resident_bytes()
        conn.send((True, info))
    except (
        BaseException
    ) as exc:  # noqa: BLE001 -- reported to the main process, which stops the start-up
        conn.send((False, _describe(exc)))
        return
    while True:
        try:
            message = conn.recv()
        except (EOFError, OSError):  # the main process is gone
            return
        if message is None:
            return
        seq, operation, args, kwargs = message
        try:
            reply = (seq, True, operation(ctx, *args, **kwargs))
        except BaseException as exc:  # noqa: BLE001 -- raised again in the caller
            reply = (seq, False, _describe(exc))
        try:
            try:
                conn.send(reply)
            except (BrokenPipeError, ConnectionError):
                raise
            except (
                Exception
            ) as exc:  # noqa: BLE001 -- a result that cannot be pickled is the operation's error
                conn.send((seq, False, _describe(exc)))
        except (BrokenPipeError, ConnectionError):  # the main process is gone: nobody to tell
            return
        # an idle worker must not keep the last call's arguments or result alive
        del message, operation, args, kwargs, reply


def _op_build(ctx: WorkerContext, name: str, factory: Callable, *args, **kwargs) -> None:
    ctx.objects[name] = factory(*args, **kwargs)


def _op_drop(ctx: WorkerContext, name: str) -> bool:
    return ctx.objects.pop(name, None) is not None


class CardWorkerPool:
    """Persistent worker processes, one per card (or ``num_workers`` on the CPU path).

    Args:
        gpus: device ids as the main process names them, one worker each; ``None`` for the CPU path.
        num_workers: number of workers on the CPU path (ignored with ``gpus``).
        initializer: picklable ``initializer(ctx)`` run once in each worker before it reports ready.
            Default: :func:`cap_fft_plan_cache` with ``gpus``, nothing on the CPU path.
        start_timeout: seconds to wait for each worker to report ready.
        verify_devices: with ``gpus``, check that each worker's card is the one the main process calls
            ``gpus[i]`` (PCI bus ids compared) and fail otherwise.

    A pool is not picklable and belongs to the process that made it. After a failed exchange (a dead
    worker, a timeout, an interrupt between send and receive) it is ``broken`` and refuses further work:
    a late reply could otherwise be read as the answer to the next call.
    """

    def __init__(
        self,
        gpus: Optional[Sequence[int]] = None,
        num_workers: Optional[int] = None,
        initializer: Any = _DEFAULT,
        start_timeout: float = 900.0,
        verify_devices: bool = True,
    ):
        if gpus is None:
            if num_workers is None or int(num_workers) < 1:
                raise ValueError("Give `gpus`, or a positive `num_workers` for the CPU path.")
            self.gpus = None
            devices = [None] * int(num_workers)
        else:
            self.gpus = [int(g) for g in gpus]
            if len(set(self.gpus)) != len(self.gpus) or not self.gpus:
                raise ValueError(f"`gpus` must be distinct device ids, got {list(gpus)}.")
            devices = list(self.gpus)
        if initializer is _DEFAULT:
            initializer = cap_fft_plan_cache if self.gpus is not None else None

        self._lock = threading.Lock()
        self._seq = 0
        self._closed = False
        self._broken: Optional[str] = None
        self._processes: list = []
        self._conns: list = []
        self.worker_info: list[dict] = []

        ctx = multiprocessing.get_context("spawn")
        # the kernel ties a worker's life to the thread that starts it (see _tie_to_parent)
        from_main_thread = threading.current_thread() is threading.main_thread()
        parent_value = os.environ.get(_ENV)
        visible = [visible_device_for(device, parent_value) for device in devices]
        try:
            for index, device in enumerate(devices):
                parent_conn, child_conn = ctx.Pipe()
                process = ctx.Process(
                    target=_worker_main,
                    args=(child_conn, index, device, initializer, os.getpid(), from_main_thread),
                    name=f"card-worker-{index}",
                    daemon=True,
                )
                # The device list must be in the environment before the worker's interpreter starts:
                # importing this package there may already initialise CUDA.
                with _START_LOCK:
                    os.environ[_ENV] = visible[index]
                    try:
                        process.start()
                    finally:
                        if parent_value is None:
                            del os.environ[_ENV]
                        else:
                            os.environ[_ENV] = parent_value
                child_conn.close()  # the worker's end lives in the worker only, so its death reads as EOF here
                self._processes.append(process)
                self._conns.append(parent_conn)
            deadline = time.monotonic() + float(start_timeout)
            started = self._receive_all(range(len(devices)), deadline, what="start-up")
            for index in range(len(devices)):
                ok, info = started[index]
                if not ok:
                    text, trace, _ = info
                    raise CardWorkerError(f"{self._label(index)} failed to start: {text}", trace)
                self.worker_info.append(info)
            if self.gpus is not None and verify_devices:
                self._verify_devices()
        except BaseException:
            self._broken = "start-up failed"
            self.close()
            raise
        atexit.register(self.close)
        for index, info in enumerate(self.worker_info):
            resident = info["resident_bytes"]
            logger.info(
                f"{self._label(index)} ready: pid {info['pid']}, {_ENV}={info['visible']!r}, resident memory "
                + ("unknown" if resident is None else f"{resident / 2**30:.2f} GiB")
            )

    # ---- properties ----

    @property
    def num_workers(self) -> int:
        return len(self._processes)

    @property
    def broken(self) -> bool:
        return self._broken is not None

    @property
    def closed(self) -> bool:
        return self._closed

    def __reduce__(self):
        raise TypeError(
            "A CardWorkerPool belongs to the process that made it and cannot be pickled."
        )

    # ---- work ----

    def run(
        self,
        operation,
        operation_args_per_split: Optional[Sequence[tuple]] = None,
        operation_kwargs=None,
        positions_per_split=None,
        timeout: Optional[float] = None,
    ) -> list:
        """Run ``operation(ctx, *args, **kwargs)`` in every worker; results aligned to the workers.

        Mirrors ``AnalysisContainerArray._loop_operation``: ``operation`` and ``operation_kwargs`` are one
        value for all workers or a list with one per worker, ``operation_args_per_split`` is one tuple per
        worker, and a worker whose ``positions_per_split`` entry is empty is skipped (``None``).

        All workers are sent their request before any reply is read, so they compute at the same time.
        If operations raise, every reply is still collected (the pool stays usable) and the first error
        is raised as :class:`CardWorkerError`. ``timeout`` (seconds, for the whole call) breaks the pool.
        """
        n = self.num_workers
        operations = self._per_worker(operation, "operation", is_list=isinstance(operation, list))
        kwargs = self._per_worker(
            operation_kwargs or {}, "operation_kwargs", is_list=isinstance(operation_kwargs, list)
        )
        args = [()] * n if operation_args_per_split is None else list(operation_args_per_split)
        if len(args) != n:
            raise ValueError(f"operation_args_per_split has {len(args)} entries for {n} workers.")
        active = [
            i for i in range(n) if positions_per_split is None or len(positions_per_split[i]) > 0
        ]

        with self._lock:
            self._check_usable()
            self._seq += 1
            seq = self._seq
            results: list = [None] * n
            errors: list = []
            try:
                for i in active:
                    self._conns[i].send((seq, operations[i], tuple(args[i]), dict(kwargs[i])))
                deadline = None if timeout is None else time.monotonic() + float(timeout)
                replies = self._receive_all(active, deadline, what="reply")
                for i in active:
                    reply_seq, ok, value = replies[i]
                    if reply_seq != seq:
                        raise CardWorkerError(
                            f"{self._label(i)} answered request {reply_seq}, not {seq}."
                        )
                    if ok:
                        results[i] = value
                    else:
                        errors.append((i, value))
            except BaseException as exc:
                # some replies may still be on their way: nothing read from these pipes can be trusted again
                self._broken = f"{type(exc).__name__}: {exc}"
                raise
        if errors:
            i, (text, trace, payload) = errors[0]
            cause = pickle.loads(payload) if payload is not None else None
            more = (
                "" if len(errors) == 1 else f" ({len(errors)} workers failed; the first is shown)"
            )
            raise CardWorkerError(f"{self._label(i)} raised {text}{more}", trace) from cause
        return results

    def build(
        self,
        name: str,
        factory: Callable,
        args_per_split: Optional[Sequence[tuple]] = None,
        kwargs=None,
    ) -> None:
        """Make ``ctx.objects[name] = factory(*args, **kwargs)`` in every worker, each on its own card.

        ``factory`` is a picklable callable; its arguments are host values, from which the worker builds
        its own device objects (the recipe of ``create_waveform_gen_replicas``, executed in the worker).
        """
        n = self.num_workers
        per_split = [()] * n if args_per_split is None else list(args_per_split)
        self.run(_op_build, [(name, factory, *a) for a in per_split], kwargs)

    def drop(self, name: str) -> list:
        """Forget ``ctx.objects[name]`` in every worker; per worker, whether it was there."""
        return self.run(_op_drop, [(name,)] * self.num_workers)

    def close(self, timeout: float = 10.0) -> None:
        """Stop the workers, waiting at most ``timeout`` seconds in total before killing them. Idempotent."""
        if self._closed:
            return
        self._closed = True
        for conn in self._conns:
            try:
                conn.send(None)
            except (OSError, ValueError):  # already gone
                pass
        deadline = time.monotonic() + timeout
        for process in self._processes:
            process.join(max(0.0, deadline - time.monotonic()))
        for process in self._processes:
            if process.is_alive():
                process.kill()
                process.join(1.0)
        for conn in self._conns:
            conn.close()

    # ---- internals ----

    def _label(self, index: int) -> str:
        gpu = None if self.gpus is None else self.gpus[index]
        return f"worker {index}" if gpu is None else f"worker {index} (card {gpu})"

    def _per_worker(self, value, name: str, is_list: bool) -> list:
        if not is_list:
            return [value] * self.num_workers
        if len(value) != self.num_workers:
            raise ValueError(
                f"As a list, {name} needs one entry per worker ({self.num_workers}), got {len(value)}."
            )
        return list(value)

    def _check_usable(self) -> None:
        if self._closed:
            raise CardWorkerError("The worker pool is closed.")
        if self._broken is not None:
            raise CardWorkerError(
                f"The worker pool is broken by an earlier failure ({self._broken})."
            )

    def _receive_all(self, indices, deadline: Optional[float], what: str) -> dict:
        """The next message of each worker in ``indices``, as ``{index: message}``.

        Every pipe and every worker process is watched at once, so a worker that dies is reported
        immediately, also while the others are still computing. Raises if one died or ``deadline`` passed.
        """
        pending = set(indices)
        messages: dict = {}

        def died(index: int) -> CardWorkerError:
            process = self._processes[index]
            process.join(1.0)
            return CardWorkerError(
                f"{self._label(index)} died (exit code {process.exitcode}) before its {what}."
            )

        while pending:
            pipes = {self._conns[i]: i for i in pending}
            exits = {self._processes[i].sentinel: i for i in pending}
            timeout = None if deadline is None else max(0.0, deadline - time.monotonic())
            ready = _wait_ready(list(pipes) + list(exits), timeout)
            if not ready:
                late = ", ".join(self._label(i) for i in sorted(pending))
                raise CardWorkerError(f"{late} gave no {what} in time.")
            for pipe in (r for r in ready if r in pipes):
                index = pipes[pipe]
                try:
                    messages[index] = pipe.recv()
                except (EOFError, OSError):
                    raise died(index) from None
                pending.discard(index)
            for sentinel in (r for r in ready if r in exits):
                index = exits[sentinel]
                if index not in pending:
                    continue
                if not self._conns[index].poll(0):  # gone without an answer in its pipe
                    raise died(index)
        return messages

    def _verify_devices(self) -> None:
        import cupy

        for index, gpu in enumerate(self.gpus):
            here, there = cupy.cuda.Device(gpu).pci_bus_id, self.worker_info[index]["pci_bus_id"]
            if here != there:
                raise CardWorkerError(
                    f"{self._label(index)} is on the card at {there}, but the main process's device {gpu} is at {here}."
                )

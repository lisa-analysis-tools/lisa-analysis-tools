"""A container's residuals and noise, read by the workers of a :class:`CardWorkerPool`.

The main process stays the only owner of the residuals. Within one leaf of an add/remove move the residual
does not change (the leaf's source is taken out before the repeats and the accepted one is put back after
them), so a worker can score proposals against the residuals as the likelihood setup of the leaf left them:

* :meth:`CardSnapshot.load_noise` once per source block (the noise does not change within a block),
* :meth:`CardSnapshot.load_residuals` before each leaf, after the main process computed its data terms,
* :meth:`CardSnapshot.release` when the block is done: the workers let go of the arrays and free their memory.

On a card a worker reads the main process's own arrays in place (CUDA IPC: the main process exports the
allocation that holds an array, the worker on the same card maps it). So the main process must not write
them while a worker computes, and a worker operation that reads them returns only once its kernels are
done (its results are host arrays). Without cards the arrays are copied through host shared memory, and a
worker holds a snapshot until the next load. In each worker the arrays end up in a :class:`CardWorkspace`
in ``ctx.objects[name]``, whose ``group`` is the same per-card likelihood object the container builds for a
split (``STFTComputationGroup`` etc.).
"""

from __future__ import annotations

import atexit
import ctypes
import gc
import logging
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from multiprocessing import shared_memory
from typing import Any, Optional

import numpy as np

from .cardworkers import CardWorkerPool, WorkerContext, as_recipe

__all__ = ["CardSnapshot", "CardWorkspace", "WorkerSegment", "attached_segment", "read_entry"]

logger = logging.getLogger(__name__)


@dataclass
class CardWorkspace:
    """One card's residuals and noise inside its worker.

    Attributes:
        layout: what the main process sent with the noise (see :meth:`CardSnapshot.load_noise`).
        noise: this card's flat noise array, as ``AnalysisContainerArray.linear_psd_arr[split]``.
        data: this card's flat residual array, as ``linear_data_arr[split]``; ``None`` until loaded.
        group: the per-card likelihood object over ``data`` and ``noise``; ``None`` until residuals are loaded.
        opened: on a card, per array (``"noise"``, ``"data"``) the main process's allocation this worker has
            mapped for it. The driver counts the openings of an allocation per process, so each is closed
            once, also when the noise and the residuals share an allocation or two snapshots share a container.
    """

    layout: dict
    noise: Any = None
    data: Any = None
    group: Any = None
    opened: dict = field(default_factory=dict)

    def receive(self, role: str, spec: tuple) -> None:
        """Set ``role`` (``"noise"`` or ``"data"``) to the array ``spec`` describes (``CardSnapshot._export``).

        A ``"segment"`` spec is copied (into the present host array when it fits); a ``"card"`` spec is the main
        process's array on this worker's card, mapped in place of the previous one.
        """
        if spec[0] == "segment":
            setattr(self, role, _read_shared(spec, into=getattr(self, role)))
            return
        import cupy

        _, handle, offset, shape, dtype = spec
        setattr(self, role, None)
        self._close(role)
        self.opened[role] = cupy.cuda.runtime.ipcOpenMemHandle(handle)
        size = int(np.prod(shape)) * np.dtype(dtype).itemsize
        memory = cupy.cuda.UnownedMemory(self.opened[role] + offset, size, owner=None)
        setattr(self, role, cupy.ndarray(shape, dtype=dtype, memptr=cupy.cuda.MemoryPointer(memory, 0)))

    def close(self) -> None:
        """Drop the likelihood object and the arrays, then close what was mapped for them."""
        self.group = self.noise = self.data = None
        for role in list(self.opened):
            self._close(role)

    def _close(self, role: str) -> None:
        base = self.opened.pop(role, None)
        if base is not None:
            import cupy

            cupy.cuda.Device().synchronize()  # no kernel of this worker still reads it
            cupy.cuda.runtime.ipcCloseMemHandle(base)


def templates_segment_name(snapshot_name: str) -> str:
    """Key, in a worker's ``ctx.objects``, of the segment its templates for the main process go through."""
    return f"{snapshot_name}/templates"


class WorkerSegment:
    """A shared-memory segment a worker owns and reuses to hand arrays to the main process.

    The reverse direction of the snapshots: :meth:`write` copies device arrays into the segment (card ->
    host) and returns what the main process needs to read them back (:func:`attached_segment`,
    :func:`read_entry`). The segment grows when needed and is removed by :meth:`close`, at the latest when
    the worker exits.
    """

    def __init__(self):
        self._shm = None
        atexit.register(self.close)

    def write(self, arrays) -> tuple:
        """Copy ``arrays`` into the segment; returns ``(segment name, [(offset, shape, dtype), ...])``."""
        total = sum(int(a.nbytes) for a in arrays)
        if self._shm is None or self._shm.size < total:
            self.close()
            self._shm = shared_memory.SharedMemory(create=True, size=max(1, total))
        entries, offset = [], 0
        for array in arrays:
            view = np.ndarray(array.shape, dtype=array.dtype, buffer=self._shm.buf, offset=offset)
            if hasattr(array, "get"):
                array.get(out=view)
            else:
                view[...] = array
            del view
            entries.append((offset, tuple(array.shape), array.dtype.str))
            offset += int(array.nbytes)
        return self._shm.name, entries

    def close(self) -> None:
        if self._shm is not None:
            self._shm.close()
            self._shm.unlink()
            self._shm = None


@contextmanager
def attached_segment(name: str):
    """The buffer of another process's segment, for :func:`read_entry`; detached on exit."""
    shm = shared_memory.SharedMemory(name=name)
    try:
        yield shm.buf
    finally:
        shm.close()


def read_entry(buffer, entry: tuple, xp):
    """A copy, on ``xp``'s current device, of the array a :meth:`WorkerSegment.write` entry describes."""
    offset, shape, dtype = entry
    view = np.ndarray(shape, dtype=dtype, buffer=buffer, offset=offset)
    try:
        return xp.array(view)
    finally:
        del view


class _WorkspaceHost:
    """What a likelihood strategy reads from an ``AnalysisContainerArray``, for one card, from plain arrays."""

    external_noise_rows = False

    def __init__(self, settings, nchannels: int, num_data: int, data, noise, on_card: bool):
        self.settings = settings
        self.nchannels = nchannels
        self.gpus = [0] if on_card else None  # the worker's card is its device 0
        self.gpu_splits = [np.arange(num_data)]
        self.linear_data_arr = [data]
        self.linear_psd_arr = [noise]
        self.acs = np.empty(
            num_data, dtype=object
        )  # no containers here: the data terms are sent, not computed


def _snapshot_strategy(strategy_class):
    """``strategy_class`` without the per-container noise model: the signal likelihood reads the arrays only."""

    class SnapshotStrategy(strategy_class):
        def build_cpp_objects(self):
            self._orbits = None
            self._sensitivity_backend = None

    SnapshotStrategy.__name__ = "Snapshot" + strategy_class.__name__
    return SnapshotStrategy


def _array_module(ctx: WorkerContext):
    if ctx.gpu is None:
        return np
    import cupy

    return cupy


def _read_shared(spec: tuple, into=None) -> np.ndarray:
    """A host copy of the array ``spec = ("segment", name, shape, dtype)`` describes.

    Written into ``into`` when that is a host array of the same shape and dtype (no new allocation).
    """
    _, name, shape, dtype = spec
    shm = shared_memory.SharedMemory(name=name)
    view = None
    try:
        view = np.ndarray(shape, dtype=dtype, buffer=shm.buf)
        if isinstance(into, np.ndarray) and into.shape == tuple(shape) and into.dtype == np.dtype(dtype):
            into[...] = view
            return into
        return view.copy()  # the segment does not outlive this call
    finally:
        del view
        shm.close()


def _allocation_base(ptr: int) -> int:
    """Start of the device allocation that holds ``ptr`` (the CUDA driver's ``cuMemGetAddressRange``)."""
    driver = ctypes.CDLL("libcuda.so.1")
    base, size = ctypes.c_uint64(), ctypes.c_size_t()
    status = driver.cuMemGetAddressRange_v2(ctypes.byref(base), ctypes.byref(size), ctypes.c_uint64(ptr))
    if status != 0:
        raise RuntimeError(f"cuMemGetAddressRange failed with CUDA driver error {status} for {ptr:#x}.")
    return base.value


def _card_spec(array) -> tuple:
    """What the worker on ``array``'s card needs to read it in place: ``("card", handle, offset, shape, dtype)``.

    The CUDA IPC handle is of the whole allocation that holds the array, since cupy's pool carves arrays out
    of larger allocations. Taken after the card has finished the work queued on it, so the worker sees what
    the main process's kernels wrote. (That the worker is on this card, the pool checked when it started.)
    """
    import cupy

    if not array.flags.c_contiguous:
        raise ValueError("A worker can read only a contiguous array in place.")
    with array.device as card:
        card.synchronize()
        base = _allocation_base(array.data.ptr)
        handle = cupy.cuda.runtime.ipcGetMemHandle(base)
        return ("card", handle, array.data.ptr - base, tuple(array.shape), array.dtype.str)


def _op_load_noise(ctx: WorkerContext, name: str, spec: tuple, layout: dict) -> float:
    start = time.perf_counter()
    _op_release(ctx, name)
    # in ctx.objects before it maps anything, so that a release closes what a failed load opened
    workspace = ctx.objects[name] = CardWorkspace(layout=layout)
    workspace.receive("noise", spec)
    return time.perf_counter() - start


def _op_load_residuals(ctx: WorkerContext, name: str, spec: tuple, d_d: np.ndarray) -> float:
    start = time.perf_counter()
    workspace = ctx.objects.get(name)
    if workspace is None:
        raise RuntimeError(f"No noise loaded for snapshot {name!r}: call load_noise first.")
    xp, layout = _array_module(ctx), workspace.layout
    workspace.group = None  # the old group points into the arrays: gone before they are touched
    workspace.receive("data", spec)
    host = _WorkspaceHost(
        layout["settings"].build(),
        layout["nchannels"],
        layout["num_data"],
        workspace.data,
        workspace.noise,
        on_card=ctx.gpu is not None,
    )
    group = _snapshot_strategy(layout["strategy_class"])(
        host,
        split_index=0,
        force_backend=layout["backend_name"],
        **layout["strategy_kwargs"],
    )
    group.d_d = xp.asarray(d_d, dtype=xp.float64)
    workspace.group = group
    return time.perf_counter() - start


def _op_release(ctx: WorkerContext, name: str) -> int:
    """Drop the workspace and close its mappings, give the freed blocks back; bytes the pool still holds."""
    workspace = ctx.objects.pop(name, None)
    if workspace is not None:
        workspace.close()
    del workspace
    segment = ctx.objects.pop(templates_segment_name(name), None)
    if segment is not None:
        segment.close()
    gc.collect()
    if ctx.gpu is None:
        return 0
    import cupy

    pool = cupy.get_default_memory_pool()
    pool.free_all_blocks()
    return int(pool.total_bytes())


class CardSnapshot:
    """The residuals and noise of ``acs`` (an ``AnalysisContainerArray``) in the workers of ``pool``, one split
    per worker: on a card read in place, without cards copied.

    Args:
        pool: the worker pool; its workers must match the container's splits (same cards, same order).
        acs: the container whose residuals and noise the workers read. It is only read.
        name: key of the :class:`CardWorkspace` in each worker's ``ctx.objects``.
    """

    def __init__(self, pool: CardWorkerPool, acs, name: str = "likelihood"):
        if pool.num_workers != acs.num_splits:
            raise ValueError(
                f"The pool has {pool.num_workers} workers for {acs.num_splits} splits."
            )
        acs_gpus = None if acs.gpus is None else [int(g) for g in acs.gpus]
        if pool.gpus != acs_gpus:
            raise ValueError(f"The pool's cards {pool.gpus} are not the container's {acs_gpus}.")
        self._check_noise_layout(acs)
        self.pool, self.acs, self.name = pool, acs, name
        self._on_card = acs_gpus is not None
        # without cards: the shared-memory segments the arrays are copied through, by key (_export)
        self._segments: dict = {}
        self._noise_loaded = False
        self._current = False

    @property
    def current(self) -> bool:
        """Whether the workers hold the residuals as they are now: loaded, and not marked stale since."""
        return self._current

    def mark_stale(self) -> None:
        """The container's residuals changed: scoring needs a new :meth:`load_residuals` first."""
        self._current = False

    def require_current(self) -> None:
        """Raise unless the workers hold the current residuals (see :attr:`current`)."""
        if not self._current:
            raise RuntimeError(
                f"The workers' copy of the residuals of {self.name!r} is missing or out of date: "
                "load_residuals must follow every change of the residuals and precede the likelihoods."
            )

    @staticmethod
    def _check_noise_layout(acs) -> None:
        """Raise for a container whose noise is not one row per container, in container order.

        The workers index the noise by the containers' intra-split index. A container that reads rows of an
        external noise array (the GB band buffers do) needs the row of each container as well.
        """
        if getattr(acs, "external_noise_rows", False):
            raise NotImplementedError(
                "Snapshots of containers that share external noise rows are not supported."
            )

    # ---- the three calls of a source block ----

    def load_noise(self) -> None:
        """Hand every split's noise to its worker. Once per source block, before :meth:`load_residuals`."""
        # again: the layout can be switched after this object was made
        self._check_noise_layout(self.acs)
        strategy = self.acs.cpp_split(0)
        # rebuilt in the worker: the settings object can hold device arrays
        settings = as_recipe(self.acs.settings)
        num_workers = self.pool.num_workers
        exported = in_workers = 0.0
        # One split at a time. Without cards the splits share one segment, since the noise of all of them at
        # once would be a host transient of (splits x noise size); a worker copies its array out before it
        # returns, so the next split can overwrite it. On a card a round trip costs milliseconds.
        try:
            for split in range(self.acs.num_splits):
                start = time.perf_counter()
                spec = self._export("noise", self.acs.linear_psd_arr[split])
                layout = dict(
                    settings=settings,
                    nchannels=int(self.acs.nchannels),
                    num_data=len(self.acs.gpu_splits[split]),
                    strategy_class=type(strategy),
                    # The container's own backend, by its exact name. With the "gpu" alias the worker would
                    # try the CUDA backends in turn, and the backends manager keeps the exception of each
                    # one that is not installed, with its traceback: every frame of the workspace's
                    # construction, and so the workspace and its arrays, for the life of the worker.
                    backend_name=strategy.backend.name,
                    strategy_kwargs=dict(self.acs.domain_group_kwargs),
                )
                args = [()] * num_workers
                args[split] = (self.name, spec, layout)
                only_this_split = [[0] if i == split else [] for i in range(num_workers)]
                exported += time.perf_counter() - start
                in_workers += self.pool.run(
                    _op_load_noise, args, positions_per_split=only_this_split
                )[split]
        finally:
            # the noise is sent once per block: its segment is not worth keeping in host memory
            self._drop_segment("noise")
        self._noise_loaded = True
        logger.debug(
            f"snapshot {self.name!r}: noise to {num_workers} workers, one at a time, {exported:.2f} s out "
            f"of the main process and {in_workers:.2f} s into the workers"
        )

    def load_residuals(self, d_d=None) -> None:
        """Hand every split's residuals to its worker and (re)build the workers' likelihood objects.

        On a card the workers read the main process's residual arrays themselves, so this call is also what
        makes the main process's last writes to them visible (it waits for each card).

        Args:
            d_d: per split, the data terms of its containers (host arrays, in intra-split order).
                Default: the ones the container's own per-split objects hold, so call this after the
                container computed them for the current residuals (``compute_d_d_terms``).
        """
        if not self._noise_loaded:
            raise RuntimeError("load_noise must be called before load_residuals.")
        start = time.perf_counter()
        args = []
        for split in range(self.acs.num_splits):
            spec = self._export(("data", split), self.acs.linear_data_arr[split])
            terms = self.acs.cpp_split(split).d_d if d_d is None else d_d[split]
            if terms is None:
                raise RuntimeError(
                    "The container has no data terms yet: call compute_d_d_terms first."
                )
            terms = terms.get() if hasattr(terms, "get") else np.asarray(terms)
            args.append((self.name, spec, np.array(terms, dtype=np.float64)))
        exported = time.perf_counter() - start
        self._current = False
        in_workers = self.pool.run(_op_load_residuals, args)
        self._current = True
        logger.debug(
            f"snapshot {self.name!r}: residuals to {len(args)} workers, {exported:.2f} s out of the main "
            f"process, up to {max(in_workers):.2f} s into a worker"
        )

    def release(self) -> list:
        """Workers drop their arrays (closing what they mapped) and free their pools; host segments go.

        Returns per worker the bytes its cupy pool still holds (0 on the CPU path). Idempotent; a broken
        or closed pool is left alone (its workers are gone or going) and only the segments are removed.
        """
        held = []
        try:
            if self._noise_loaded and not self.pool.broken and not self.pool.closed:
                held = self.pool.run(_op_release, [(self.name,)] * self.pool.num_workers)
        finally:
            self._noise_loaded = False
            self._current = False
            for key in list(self._segments):
                self._drop_segment(key)
        return held

    # ---- internals ----

    def _export(self, key, array) -> tuple:
        """How a worker gets ``array`` (:meth:`CardWorkspace.receive`).

        On a card the worker maps the main process's array itself (:func:`_card_spec`); without cards it is
        copied into the host segment ``key``, which is kept and grows when needed.
        """
        if self._on_card:
            return _card_spec(array)
        segment = self._segments.get(key)
        if segment is None or segment.size < array.nbytes:
            self._drop_segment(key)
            segment = self._segments[key] = shared_memory.SharedMemory(
                create=True, size=max(1, array.nbytes)
            )
        view = np.ndarray(array.shape, dtype=array.dtype, buffer=segment.buf)
        view[...] = array
        del view
        return ("segment", segment.name, tuple(array.shape), array.dtype.str)

    def _drop_segment(self, key) -> None:
        segment = self._segments.pop(key, None)
        if segment is not None:
            segment.close()
            segment.unlink()

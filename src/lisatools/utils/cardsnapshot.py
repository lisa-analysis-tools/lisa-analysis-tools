"""Read-only copies of a container's residuals and noise in the workers of a :class:`CardWorkerPool`.

The main process stays the only owner of the residuals. Within one leaf of an add/remove move the residual
does not change (the leaf's source is taken out before the repeats and the accepted one is put back after
them), so a worker can score proposals against a snapshot taken in the likelihood setup of the leaf:

* :meth:`CardSnapshot.load_noise` once per source block (the noise does not change within a block),
* :meth:`CardSnapshot.load_residuals` before each leaf, after the main process computed its data terms,
* :meth:`CardSnapshot.release` when the block is done: the workers return the memory to the driver.

Arrays travel through host shared memory (card -> host in the main process, host -> card in the worker);
two processes cannot share a card's memory through cupy. In each worker the snapshot ends up as a
:class:`CardWorkspace` in ``ctx.objects[name]``, whose ``group`` is the same per-card likelihood object the
container builds for a split (``STFTComputationGroup`` etc.), over the worker's own copies.
"""

from __future__ import annotations

import atexit
import gc
import logging
import time
from contextlib import contextmanager
from dataclasses import dataclass
from multiprocessing import shared_memory
from typing import Any, Optional

import numpy as np

from .cardworkers import CardWorkerPool, WorkerContext

__all__ = ["CardSnapshot", "CardWorkspace", "WorkerSegment", "attached_segment", "read_entry"]

logger = logging.getLogger(__name__)


@dataclass
class CardWorkspace:
    """One card's snapshot inside its worker.

    Attributes:
        layout: what the main process sent with the noise (see :meth:`CardSnapshot.load_noise`).
        noise: this card's flat noise array, as ``AnalysisContainerArray.linear_psd_arr[split]``.
        data: this card's flat residual array, as ``linear_data_arr[split]``; ``None`` until loaded.
        group: the per-card likelihood object over ``data`` and ``noise``; ``None`` until residuals are loaded.
    """

    layout: dict
    noise: Any
    data: Any = None
    group: Any = None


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


def _read_shared(xp, spec: tuple, into=None):
    """The array described by ``spec = (segment name, shape, dtype)``, on the worker's device.

    Written into ``into`` when that is an array of the same shape and dtype (no new allocation).
    """
    name, shape, dtype = spec
    shm = shared_memory.SharedMemory(name=name)
    view = None
    try:
        view = np.ndarray(shape, dtype=dtype, buffer=shm.buf)
        if into is not None and into.shape == tuple(shape) and into.dtype == np.dtype(dtype):
            if xp is np:
                into[...] = view
            else:
                into.set(view)
            return into
        return xp.array(view)  # a copy: the segment does not outlive this call
    finally:
        del view
        shm.close()


def _free_upload_buffers(ctx: WorkerContext) -> None:
    """Give back the pinned host memory cupy staged an upload through: it would stay as large as the array."""
    if ctx.gpu is not None:
        import cupy

        cupy.get_default_pinned_memory_pool().free_all_blocks()


def _op_load_noise(ctx: WorkerContext, name: str, spec: tuple, layout: dict) -> float:
    start = time.perf_counter()
    _op_release(ctx, name)
    ctx.objects[name] = CardWorkspace(layout=layout, noise=_read_shared(_array_module(ctx), spec))
    _free_upload_buffers(ctx)
    return time.perf_counter() - start


def _op_load_residuals(ctx: WorkerContext, name: str, spec: tuple, d_d: np.ndarray) -> float:
    start = time.perf_counter()
    workspace = ctx.objects.get(name)
    if workspace is None:
        raise RuntimeError(f"No noise loaded for snapshot {name!r}: call load_noise first.")
    xp, layout = _array_module(ctx), workspace.layout
    workspace.group = None  # the old group points into the arrays: gone before they are touched
    workspace.data = _read_shared(xp, spec, into=workspace.data)
    _free_upload_buffers(ctx)
    settings_class, settings_args, settings_kwargs = layout["settings"]
    host = _WorkspaceHost(
        settings_class(*settings_args, **settings_kwargs),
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
    """Drop the snapshot and hand the freed blocks back to the driver; bytes the cupy pool still holds."""
    ctx.objects.pop(name, None)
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
    """Snapshots of ``acs`` (an ``AnalysisContainerArray``) in the workers of ``pool``, one split per worker.

    Args:
        pool: the worker pool; its workers must match the container's splits (same cards, same order).
        acs: the container whose residuals and noise are copied. It is only read.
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
        # split -> the shared-memory segment of its residuals, kept between leaves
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
        """Copy every split's noise to its worker. Once per source block, before :meth:`load_residuals`."""
        # again: the layout can be switched after this object was made
        self._check_noise_layout(self.acs)
        strategy = self.acs.cpp_split(0)
        settings = self.acs.settings
        num_workers = self.pool.num_workers
        copied = in_workers = 0.0
        # One split at a time through one reused segment: the noise of all cards at once would be a host
        # transient of (cards x noise size). A worker copies the array out of the segment before it
        # returns, so the next split can overwrite it.
        segment = None
        try:
            for split in range(self.acs.num_splits):
                start = time.perf_counter()
                array = self.acs.linear_psd_arr[split]
                if segment is None or segment.size < array.nbytes:
                    if segment is not None:
                        segment.close()
                        segment.unlink()
                        segment = None
                    segment = shared_memory.SharedMemory(create=True, size=max(1, array.nbytes))
                self._write(array, segment)
                layout = dict(
                    settings=(type(settings), tuple(settings.args), dict(settings.kwargs)),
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
                args[split] = (self.name, self._spec(segment, array), layout)
                only_this_split = [[0] if i == split else [] for i in range(num_workers)]
                copied += time.perf_counter() - start
                in_workers += self.pool.run(
                    _op_load_noise, args, positions_per_split=only_this_split
                )[split]
        finally:
            # the noise is sent once per block: its segment is not worth keeping in host memory
            if segment is not None:
                segment.close()
                segment.unlink()
        self._noise_loaded = True
        logger.debug(
            f"snapshot {self.name!r}: noise to {num_workers} workers, one at a time, {copied:.2f} s out "
            f"of the main process and {in_workers:.2f} s into the workers"
        )

    def load_residuals(self, d_d=None) -> None:
        """Copy every split's residuals to its worker and (re)build the workers' likelihood objects.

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
            array = self.acs.linear_data_arr[split]
            segment = self._segments.get(split)
            if segment is None or segment.size < array.nbytes:
                if segment is not None:
                    segment.close()
                    segment.unlink()
                segment = self._segments[split] = shared_memory.SharedMemory(
                    create=True, size=array.nbytes
                )
            self._write(array, segment)
            terms = self.acs.cpp_split(split).d_d if d_d is None else d_d[split]
            if terms is None:
                raise RuntimeError(
                    "The container has no data terms yet: call compute_d_d_terms first."
                )
            terms = terms.get() if hasattr(terms, "get") else np.asarray(terms)
            args.append((self.name, self._spec(segment, array), np.array(terms, dtype=np.float64)))
        copied = time.perf_counter() - start
        self._current = False
        in_workers = self.pool.run(_op_load_residuals, args)
        self._current = True
        logger.debug(
            f"snapshot {self.name!r}: residuals to {len(args)} workers, {copied:.2f} s out of the main process, "
            f"up to {max(in_workers):.2f} s into a worker"
        )

    def release(self) -> list:
        """Workers drop their snapshot and free their pools; the host segments are removed.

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
            for segment in self._segments.values():
                segment.close()
                segment.unlink()
            self._segments.clear()
        return held

    # ---- internals ----

    @staticmethod
    def _spec(segment, array) -> tuple:
        return segment.name, tuple(array.shape), array.dtype.str

    @staticmethod
    def _write(array, segment) -> None:
        view = np.ndarray(array.shape, dtype=array.dtype, buffer=segment.buf)
        if hasattr(array, "get"):
            array.get(out=view)  # card -> host, straight into the segment
        else:
            view[...] = array
        del view

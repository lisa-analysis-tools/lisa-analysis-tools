"""Workspace tiles for track evaluation, batched FFTs and the per-segment leakage check."""

import operator

import numpy as np

from ..utils.utility import asnumpy, get_array_module

DEFAULT_MAX_PAIRS = 262_144


class Workspace:
    """One executor call. Count actual spline-evaluation launches, including member subtiles."""

    def __init__(self, max_pairs, family_backend="array"):
        if family_backend not in ("array", "native", "jax"):
            raise ValueError(f"Unknown family_backend {family_backend!r}")
        self.family_backend = family_backend
        self.family_evaluator = None
        if max_pairs is not None:
            try:
                if isinstance(max_pairs, (bool, np.bool_)):
                    raise TypeError
                max_pairs = operator.index(max_pairs)
            except TypeError as exc:
                raise ValueError("max_pairs must be a positive integer or None") from exc
            if max_pairs < 1:
                raise ValueError("max_pairs must be a positive integer or None")
        self.limit = max_pairs
        self.chunks = 0

    def slices(self, size, width=1):
        """Tile equal-width items. An indivisible FFT or one sample may fill a tile alone."""
        step = size if self.limit is None else max(1, self.limit // width)
        for start in range(0, size, max(1, step)):
            yield slice(start, min(start + step, size))

    def check_tiles(self, cells, grid):
        """Keep all FFT outputs for a reference energy together, for at most one oversized
        (row, segment) at a time. Stable key order preserves that pair's order of additions."""
        if self.limit is None or cells.size * grid.nperseg <= self.limit:
            yield slice(None)
            return
        xp = cells.xp
        key = cells.row * grid.start.size + cells.segment
        order = xp.lexsort(xp.stack((xp.arange(cells.size), key)))
        _, counts = xp.unique(key, return_counts=True)
        ends = xp.cumsum(counts)
        # Two prefix sums, one host transfer: tile costs include zero padding of short spans.
        points = xp.cumsum(grid.nperseg // cells.D[order])[ends - 1]
        ends, points = asnumpy(xp.stack((ends, points)))
        first = 0
        while first < ends.size:
            begin = 0 if first == 0 else ends[first - 1]
            spent = 0 if first == 0 else int(points[first - 1])
            stop = max(first + 1, int(np.searchsorted(points, spent + self.limit, side="right")))
            yield order[begin : ends[stop - 1]]
            first = stop


def ordered_add_at(out, index, values):
    """Indexed addition in input order, including the previous value at each target.

    On CUDA each output has one writer. Sort contributions by target and original position,
    then sum each run serially on device. Seeding with the previous output also preserves
    order when a run crosses a tile boundary.
    """
    if get_array_module(out) is np:
        np.add.at(out, index, values)
    else:
        from ._cupy import add_at

        add_at(out, index, values)

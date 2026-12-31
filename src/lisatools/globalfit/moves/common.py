"""Small helpers for every move of the global fit: readers of settings, and arrays between
the GPU, the CPU and other processes.
"""

from __future__ import annotations

from typing import TYPE_CHECKING
import os
import logging
import numpy as np
from ...utils.utility import asnumpy, get_array_module

if TYPE_CHECKING:
    from typing import Optional

logger = logging.getLogger("lisatools.globalfit.moves.gbspecialstretch")


class _NoOpMempool:
    """CPU stand-in for cupy's default memory pool: calls become no-ops.

    Installed as the move's ``mempool`` by :class:`GBSpecialBase` when the backend does
    not use cupy (CPU runs and tests); a GPU run gets the real cupy pool.
    """

    def free_all_blocks(self):
        """Do nothing (the cupy method of the same name frees cached device blocks)."""
        return


# ``_to_numpy`` was the file-local cupy/numpy-agnostic ``.get()`` helper.
# Use the central :func:`lisatools.utils.utility.asnumpy` instead.
_to_numpy = asnumpy


def _compact_index_ranges(indices, max_groups: int = 12) -> str:
    """``[0-3, 17, 40-44, ...]`` -- collapse an index list into runs.

    The leaf-cap log used to print every incremented band; on the cap-cell
    grid that is ``K`` times as many numbers (hundreds to thousands per
    line). Runs stay readable and still identify exactly what moved. Used by
    the leaf-cap increment log (``_update_band_leaf_caps``; leaf caps are a
    stock default, off in the v9 launchers) and ``_log_stage_promotions``.

    Args:
        indices (array-like of int): Indices to collapse (sorted internally).
        max_groups: Runs shown before the tail is summarized. Default ``12``.

    Returns:
        str: e.g. ``"[0-3, 17, 40-44]"``, or ``"[..., ... +n more runs]"``; ``"[]"``
        for an empty input.
    """
    idx = np.asarray(indices, dtype=np.int64)
    if idx.size == 0:
        return "[]"
    idx = np.sort(idx)
    breaks = np.where(np.diff(idx) != 1)[0]
    starts = np.concatenate([[0], breaks + 1])
    ends = np.concatenate([breaks, [idx.size - 1]])
    groups = [
        f"{idx[s]}" if idx[s] == idx[e] else f"{idx[s]}-{idx[e]}"
        for s, e in zip(starts, ends)
    ]
    if len(groups) > max_groups:
        shown = ", ".join(groups[:max_groups])
        return f"[{shown}, ... +{len(groups) - max_groups} more runs]"
    return "[" + ", ".join(groups) + "]"


def _env_flag(name: str, default: bool = False) -> Optional[bool]:
    """Tri-state read of a boolean env knob (``None`` when unset/blank).

    Args:
        name: Environment variable name.
        default: Unused (kept for the signature); the caller applies its own
            fallback when ``None`` comes back.

    Returns:
        bool or None: ``True`` for ``1/true/yes/on`` (case-insensitive), ``False``
        for any other non-blank value, ``None`` when unset or blank.
    """
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return None
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _env_int(name, default):
    """``int`` from the environment, falling back loudly-enough on junk.

    Used for ``{BRANCH}_INMODEL_POST_GATE_NEWBORN`` (default 100) and
    ``{BRANCH}_INMODEL_POST_GATE_SURVIVOR`` (default 0) in
    ``GBSpecialBase._converge_state_for``; the launchers leave both unset.

    Args:
        name (str): Environment variable name.
        default (int): Value when unset, blank or not an integer (a warning is
            logged in the last case).

    Returns:
        int: The knob value.
    """
    v = os.environ.get(name)
    if v is None or not str(v).strip():
        return int(default)
    try:
        return int(str(v).strip())
    except ValueError:
        logger.warning("%s=%r is not an integer; using %s", name, v, default)
        return int(default)


def _gb_host(obj):
    """Host-numpy view of a reply value (arrays, dicts and sequences).

    Everything a rank sends back crosses ``mpi4py``'s pickle boundary, so it
    must not be a device array. Scalars and strings pass through; dicts and
    sequences are mapped recursively; anything else goes through
    :func:`_to_numpy` (``asnumpy``).

    A namedtuple is rebuilt POSITIONALLY (``type(obj)(*values)``) -- its
    constructor takes the fields, not one iterable, so the plain
    ``type(obj)(gen)`` a tuple takes would raise for it.

    Args:
        obj: Any reply value (scalar, str, dict, list/tuple, numpy or cupy array).

    Returns:
        object: The same structure with every array leaf converted to ``np.ndarray``.
    """
    if obj is None or isinstance(obj, (bool, int, float, str, np.generic)):
        return obj
    if isinstance(obj, dict):
        return {k: _gb_host(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        vals = [_gb_host(v) for v in obj]
        return type(obj)(*vals) if hasattr(obj, "_fields") else type(obj)(vals)
    return np.asarray(_to_numpy(obj))

def _bcast_dtype(arr):
    """The canonical wire dtype for one host row: complex128 or float64.

    ``AnalysisContainerArray`` allocates at python ``float`` / ``complex``
    width already (``data_dtype`` is ``float`` in the WDM basis and
    ``complex`` in FD; ``noise_dtype`` is complex whenever the sensitivity
    matrix is), so this is the identity in every run today. It exists so the
    F-stat reference-row broadcast NORMALIZES rather than assumes: the
    receiving ranks allocate from a single is-complex flag, and a float32 or
    complex64 row would otherwise make the owner's buffer and theirs
    disagree in size. It never crosses the real/complex boundary -- casting
    a complex residual down to float64 would discard the imaginary part of
    every sample, silently. Used by the collective F-stat reference-row
    broadcast (``_gb_serve_fstat_ref_row``).

    Args:
        arr (np.ndarray): The host row.

    Returns:
        type: ``np.complex128`` for complex input, else ``np.float64``.
    """
    return np.complex128 if np.iscomplexobj(arr) else np.float64


def _env_float(name: str, default: float) -> float:
    """Float knob; empty or unset means ``default``."""
    return float(os.environ.get(name, str(default)) or default)


def _take_rows(a, rows):
    """``a[rows]`` for a host (numpy) row index, whether ``a`` is numpy or cupy."""
    if isinstance(a, np.ndarray):
        return a[rows]
    return a[get_array_module(a).asarray(rows)]


def _regrow(old, n_filled: int, capacity: int, template, fill=None):
    """A new ``capacity``-row buffer holding the first ``n_filled`` rows of ``old``.

    Row shape and dtype come from ``old``, or from ``template`` when there is
    no ``old`` yet. The other rows are uninitialised, or ``fill`` if given.
    """
    like = template if old is None else old
    shape = (capacity,) + like.shape[1:]
    if fill is None:
        buf = np.empty(shape, dtype=like.dtype)
    else:
        buf = np.full(shape, fill, dtype=like.dtype)
    if old is not None:
        buf[:n_filled] = old[:n_filled]
    return buf

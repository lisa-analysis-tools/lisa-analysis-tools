"""Bucket external track widths before entering XLA kernels."""

import jax

jax.config.update("jax_enable_x64", True)

from ..array_exchange import device


def bucket(array, xp, fill=0):
    """Pad the trailing external track axis before XLA sees it."""
    n = array.shape[-1]
    capacity = 1 << (max(1, n) - 1).bit_length()
    if capacity != n:
        pad = [(0, 0)] * (array.ndim - 1) + [(0, capacity - n)]
        array = xp.pad(array, pad, constant_values=fill)
    return device(array)

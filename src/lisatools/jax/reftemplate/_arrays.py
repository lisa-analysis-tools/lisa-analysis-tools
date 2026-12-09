"""Transfers at the external waveform boundary."""

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np


def device(value):
    """Borrow CuPy storage on its owning GPU through DLPack."""
    if hasattr(value, "__cuda_array_interface__") and not isinstance(value, jax.Array):
        import cupy

        return jax.dlpack.from_dlpack(cupy.ascontiguousarray(value))
    return jnp.asarray(value)


def owner(value, xp):
    """Return a NumPy result or share device storage with the CuPy/pybind caller."""
    return np.asarray(value) if xp is np else xp.from_dlpack(value)


def bucket(array, xp, fill=0):
    """Pad the trailing external track axis before XLA sees it."""
    n = array.shape[-1]
    capacity = 1 << (max(1, n) - 1).bit_length()
    if capacity != n:
        pad = [(0, 0)] * (array.ndim - 1) + [(0, capacity - n)]
        array = xp.pad(array, pad, constant_values=fill)
    return device(array)

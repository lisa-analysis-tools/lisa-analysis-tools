"""
jaxbase.py
==========
Base class and utilities for JAX-based subclasses. It includes a mixin for
JAX-backed waveform/computation classes that (a) bridges host/cupy inputs
into JAX arrays on the caller's target GPU via DLPack, and (b) implements a threading-safety protocol by tracking a per-(callable, device)
compile-shape registry.

The mixin exists so `DomainComputationGroupArray` (DCGA) can dispatch a
JAX-tracing callable concurrently across multiple GPUs without tripping
XLA's per-device compile lock. Callers consult the protocol methods
(`supports_threaded`, `record_completion`) on the callable's owner before
every threaded dispatch and auto-falls-back to serial on novel shapes.
Non-JAX callables (cupy-only, C++, pure NumPy) do not need this mixin;
they are treated as default-safe.
The main consumer of the protocol is the :class:`DomainComputationGroupArray` in ``domaincomputation.py``.

Preconditions for correct JAX placement via DLPack:
  - JAX and cupy must enumerate CUDA devices in the same order. Defaults
    do (both follow ``CUDA_VISIBLE_DEVICES`` / PCI order). Breaks if
    ``JAX_PLATFORMS`` or ``XLA_FLAGS`` restricts JAX's visible devices
    differently from cupy's.
  - DLPack handoff assumes the producer stream has synchronized. For
    host -> cupy via ``cp.asarray(numpy_array)``, this is effectively
    synchronous (pageable memory). For device-resident cupy arrays
    produced on non-default streams, ``_jax_from_host`` syncs the array's
    device before the bridge as a defensive measure.
"""
from __future__ import annotations
import os
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"  # avoid preallocating every card's memory

from typing import Any, Tuple, Optional
import os

import numpy as np

try:
    import cupy as cp

    cupy_available = True
except (ImportError, ModuleNotFoundError):
    import numpy as cp  # type: ignore
    cupy_available = False

try:
    import jax
    import jax.numpy as jnp
    jax.config.update("jax_enable_x64", True)

    jax_available = True
except (ImportError, ModuleNotFoundError):
    jax = None  # type: ignore
    import numpy as jnp # type: ignore
    jax_available = False

# XLA imports a DLPack device buffer zero-copy only if its address is a multiple of this (bytes); a view at an
# odd offset (e.g. one column of a (1, ndim) coords array, which cupy.ascontiguousarray does not copy) fails
# inside the first JAX op with "Address of buffer ... must be a multiple of 10".
DLPACK_ALIGNMENT = 16


class JaxBase:
    """Base class for JAX-backed waveforms and computations.

    This provides common logic for JAX-based subclasses and their interaction with array libraries.
    """

    def __init__(self) -> None:
        """Initialize the JaxBase instance."""
        if not jax_available:
            raise ImportError("JAX is required for JaxBase but is not available.")
        
    def _to_jax(self, 
                x: float | np.ndarray | cp.ndarray, 
                device_id: Optional[int] = None, 
                do_synchronize: bool = False) -> jnp.ndarray:
        """Convert input to a JAX array, optionally synchronizing if it's a CuPy array.

        A JAX array, or a value traced by ``jax.grad`` / ``jax.jit``, is returned as it is.
        """
        if isinstance(x, (jax.Array, jax.core.Tracer)):
            return x

        if isinstance(x, cp.ndarray) and cupy_available:
            if do_synchronize:
                x.device.synchronize()
            if x.data.ptr % DLPACK_ALIGNMENT:
                x = x.copy()  # a fresh cupy allocation is aligned; aligned inputs stay zero-copy
            return jax.dlpack.from_dlpack(x)
    
        elif isinstance(x, (float, int, np.ndarray)):
            platform = jax.default_backend()
            # An explicit jax.default_device(...) context (e.g. device_context(None) pins
            # JAX to CPU) still wins: only fill in the device when none is set.
            if device_id is None and platform == "gpu" and jax.config.jax_default_device is None:
                # Host inputs follow the caller's cupy device, like cupy inputs do via
                # DLPack. Otherwise device_put(device=None) puts them on JAX's default
                # device (gpu0), and also switches the calling thread's CUDA current
                # device to 0, so a per-split thread inside cp.cuda.Device(k) would do
                # all of its subsequent cupy work on gpu0.
                device_id = self._current_cupy_device()
            device = jax.devices(platform)[device_id] if device_id is not None else None
            return jax.device_put(x, device=device)
           
        else:
            raise TypeError(f"Unsupported type for _to_jax: {type(x)}")
        
    @staticmethod
    def _current_cupy_device() -> Optional[int]:
        """Index of the calling thread's current cupy device in ``jax.devices("gpu")``.

        Relies on the module's precondition that JAX and cupy enumerate CUDA devices in
        the same order. Returns None (JAX default device) if cupy has no usable GPU or
        JAX cannot see that index.
        """
        if not cupy_available:
            return None
        try:
            dev = int(cp.cuda.runtime.getDevice())
        except Exception:  # noqa: BLE001 -- no CUDA runtime / no device
            return None
        return dev if dev < len(jax.devices("gpu")) else None

    def _from_jax(self, x: jnp.ndarray, do_synchronize: bool = False, to_host: bool = False) -> np.ndarray | cp.ndarray:
        """Convert a JAX array back to either a NumPy or CuPy array, depending on the backend.

        When the owner computes on the JAX backend (its ``xp`` is ``jax.numpy``) the array stays in
        JAX: there is nothing to hand over, and a traced value passes through. ``to_host`` still
        gives a NumPy array. A NumPy owner receives a host array even when CuPy is installed.
        """
        xp = getattr(self, "xp", None)
        if xp is jnp:
            return np.asarray(x) if to_host else x

        if do_synchronize:
            x.block_until_ready()

        if xp is np:
            return np.asarray(x)

        x_cp = cp.from_dlpack(x)
        if to_host and hasattr(x_cp, 'get'):
            return x_cp.get()  # Convert to NumPy array
        return x_cp

"""The one place where lisatools sets up JAX.

lisatools needs JAX in 64-bit mode, and JAX must not reserve most of the GPU memory for itself,
because CuPy uses the same GPU. Both are settings of the whole process. An import of lisatools
does not touch them: every part of lisatools that uses JAX calls :func:`configure_jax` first.

Call it yourself to choose the options, or before you use JAX directly next to lisatools::

    from lisatools.jax import configure_jax

    jax = configure_jax(memory_fraction=0.3)

JAX reads the memory and platform settings when it is first used, so choose them before that. Its
own environment variables (``XLA_PYTHON_CLIENT_PREALLOCATE``, ``XLA_PYTHON_CLIENT_MEM_FRACTION``,
``JAX_PLATFORMS``, ``JAX_COMPILATION_CACHE_DIR``) work too and are not overwritten.
"""

from __future__ import annotations

import logging
import os
import sys
import threading

import numpy as np
from lisatools.utils.env_register import read_env

logger = logging.getLogger(__name__)

_lock = threading.RLock()
_configured = False
_missing = False
_said: set = set()


def _in_use() -> bool:
    """Whether JAX has already started on a device (settings come too late then)."""
    bridge = sys.modules.get("jax._src.xla_bridge")
    return bool(getattr(bridge, "_backends", None))


def configure_jax(*, memory_fraction: float | None = None, platform: str | None = None,
                  cache_dir: str | os.PathLike | None = None):
    """Import JAX, set it up for lisatools, and return the ``jax`` module.

    Turns on 64-bit numbers. Turns off the reservation of GPU memory in advance, unless
    ``XLA_PYTHON_CLIENT_PREALLOCATE`` is set in the environment. Repeated calls are cheap.

    Args:
        memory_fraction: Largest part of the GPU memory that JAX may take (JAX's
            ``XLA_PYTHON_CLIENT_MEM_FRACTION``). ``None`` leaves it as it is.
        platform: ``"cpu"`` or ``"cuda"`` (JAX's ``JAX_PLATFORMS``). ``None`` lets JAX choose.
        cache_dir: Folder for compiled functions, kept between runs (JAX's
            ``JAX_COMPILATION_CACHE_DIR``). ``None`` leaves it as it is.

    Returns:
        types.ModuleType: ``jax``.

    Raises:
        ImportError: JAX is not installed.
    """
    global _configured
    if (_configured and memory_fraction is None and platform is None and cache_dir is None
            and sys.modules["jax"].config.jax_enable_x64):
        return sys.modules["jax"]
    with _lock:
        import jax

        os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
        if (memory_fraction is not None or platform is not None) and _in_use():
            logger.warning("JAX is in use already: its memory and platform settings stay as they are.")
        if memory_fraction is not None:
            os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = str(float(memory_fraction))
        jax.config.update("jax_enable_x64", True)
        if platform is not None:
            jax.config.update("jax_platforms", platform)
        if cache_dir is not None:
            jax.config.update("jax_compilation_cache_dir", os.fspath(cache_dir))
        _configured = True
    return jax


def jax_numpy():
    """``jax.numpy`` with JAX set up for lisatools, or NumPy where JAX is not installed.

    For formulas that run on either.
    """
    global _missing
    if _missing:
        return np
    try:
        configure_jax()
    except ImportError:
        _missing = True
        return np
    log_jax_devices()
    import jax.numpy as jnp

    return jnp


def log_jax_devices() -> None:
    """Write one line per process to the log that says what JAX runs on."""
    if "devices" in _said:
        return
    _said.add("devices")
    jax = configure_jax()
    try:
        devices = jax.devices()
    except RuntimeError as exc:
        logger.warning("JAX %s finds no device to run on: %s", jax.__version__, exc)
        return
    logger.info(
        "JAX %s runs on %s (%d device(s)), 64-bit; GPU memory reserved in advance: %s.",
        jax.__version__, devices[0].platform, len(devices),
        read_env("XLA_PYTHON_CLIENT_PREALLOCATE", "true"),
    )


def warn_once(key: str, message: str, *args) -> None:
    """Log ``message`` as a warning, once per process and ``key``."""
    if key not in _said:
        _said.add(key)
        logger.warning(message, *args)

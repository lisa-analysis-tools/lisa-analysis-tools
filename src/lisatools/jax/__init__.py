"""JAX backend for lisatools.

Mirrors :mod:`lisatools.cutils` for the CPU / CUDA backends but uses
``jax.numpy`` and pure-Python (jit / grad friendly) implementations. The
backend itself (:class:`~lisatools.jax.backend.LISAToolsJaxBackend`,
registered as ``lisatools_jax`` by ``lisatools/__init__`` when ``import jax``
succeeds) provides the orbits wrapper :class:`~lisatools.jax.orbits.OrbitsWrapJAX`
in its ``OrbitsWrap`` slot; the sensitivity-matrix wrapper has no JAX version.
Downstream JAX code (``gbgpu.jax``, ``bbhx.jax``) consumes this backend the
same way it consumes the CPU / CUDA ones, and builds on the two
subpackages:

- :mod:`lisatools.jax.response`: the LISA response (sky projection,
  ``get_tdi_Xf_single``, ``run_wave_tdi``), :class:`~lisatools.jax.response.tdi_config.TDIConfigWrapJAX`,
  amplitude / phase extraction and the :class:`~lisatools.jax.response.base.JaxAmpPhaseSource`
  source contract.
- :mod:`lisatools.jax.wdm`: the WDM settings / domain / wavelet-lookup
  wrappers, :func:`~lisatools.jax.wdm.fast_inner.fast_wdm_inner_jax`, and the chunked-heterodyne
  likelihood with its derivatives (:mod:`lisatools.jax.wdm.chunked_het`).

Per the backend implementation hierarchy (``docs/conventions.md``) the JAX
path may differ internally from the C++ one but must match it at the
inner-product level. The 9mo / 12mo runs compute on ``cuda13x``; the only
piece of this package they use is :class:`~lisatools.jax.jaxbase.JaxBase`
(the phentax MBH generator's mixin). Select the backend per object with
``force_backend="jax"`` or fetch it with ``lisatools.get_backend("jax")``.

JAX itself is imported, and set up by :func:`configure_jax`, when something here is
used; importing this package does neither.

Example:
    .. code-block:: python

        import lisatools
        backend = lisatools.get_backend("jax")   # requires jax
        backend.xp                                # jax.numpy
        orbits_wrap = backend.OrbitsWrap(*orbits.pycppdetector_args)
"""
from __future__ import annotations

import importlib

from .configure import configure_jax

__all__ = [
    "LISAToolsJaxBackend",
    "OrbitsWrapJAX",
    "configure_jax",
    "response",
    "wdm",
]


def __getattr__(name):
    """Import the classes and subpackages, and JAX with them, when they are asked for."""
    if name == "LISAToolsJaxBackend":
        return importlib.import_module(f"{__name__}.backend").LISAToolsJaxBackend
    if name == "OrbitsWrapJAX":
        return importlib.import_module(f"{__name__}.orbits").OrbitsWrapJAX
    if name in ("backend", "jaxbase", "l1orbits", "orbits", "response", "wdm"):
        return importlib.import_module(f"{__name__}.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

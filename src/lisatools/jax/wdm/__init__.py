"""JAX implementations for the wavelet (WDM) domain that are the same for every source.

* :class:`~lisatools.jax.wdm.wavelet_lookup.WaveletLookupTableWrapJAX` — JAX
  port of the C++ ``WaveletLookupTable``.
* :class:`~lisatools.jax.wdm.wdm_settings.WDMSettingsWrapJAX` — POD config
  (layer ``df`` / ``dt``, ``Nf``, ``Nt``, channels, active band).
* :class:`~lisatools.jax.wdm.wdm_domain.WDMDomainWrapJAX` — observed-data WDM
  coefficient container.
* :func:`~lisatools.jax.wdm.fast_inner.fast_wdm_inner_jax` — per-pixel
  projection + frequency estimator.
* :mod:`~lisatools.jax.wdm.chunked_het` — the chunked-heterodyne likelihood, its first and
  second derivatives, and templates. :mod:`~lisatools.jax.wdm.fast_inner_heterodyne` has the
  steps for one chunk, and :mod:`~lisatools.jax.wdm.computation_group` the interface of the C++
  classes.

What belongs to one kind of source is in its package: ``gbgpu.jax`` and ``bbhx.jax``. The
global-fit runs (CUDA WDM path) do not use this subpackage.
"""
from __future__ import annotations

from .wavelet_lookup import WaveletLookupTableWrapJAX
from .wdm_settings import WDMSettingsWrapJAX
from .wdm_domain import WDMDomainWrapJAX
from .fast_inner import fast_wdm_inner_jax
from .chunked_het import (
    wdm_het_fill_global_jax,
    wdm_het_get_ll_grad_jax,
    wdm_het_get_ll_jax,
    wdm_het_hessian_jax,
    wdm_het_swap_ll_grad_jax,
    wdm_het_swap_ll_jax,
)
from .computation_group import WDMHetComputationGroupJAX

__all__ = [
    "WaveletLookupTableWrapJAX",
    "WDMSettingsWrapJAX",
    "WDMDomainWrapJAX",
    "fast_wdm_inner_jax",
    "WDMHetComputationGroupJAX",
    "wdm_het_fill_global_jax",
    "wdm_het_get_ll_grad_jax",
    "wdm_het_get_ll_jax",
    "wdm_het_hessian_jax",
    "wdm_het_swap_ll_grad_jax",
    "wdm_het_swap_ll_jax",
]

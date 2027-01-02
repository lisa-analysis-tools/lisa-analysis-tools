"""The interface of the C++ chunked-heterodyne classes around the JAX functions, for any source.

In C++ every package compiles the templates of ``cutils/lat_chunked_het_kernels.hh`` for its source
and binds them in a class, ``GBComputationGroupWrap`` in GBGPU and ``SOBBHComputationGroupWrap`` in
BBHx. In JAX the package derives a class from :class:`WDMHetComputationGroupJAX` instead. It names
the source, and gives the methods the names that they have in C++::

    class GBComputationGroupWrapJAX(WDMHetComputationGroupJAX):
        _source_cls = JaxUCBSource
        gb_wdm_het_get_ll = WDMHetComputationGroupJAX.wdm_het_get_ll
        ...

The arguments are those of the C++ methods, in the same order. Those that only say how to
spread the work (layer groups, ``grid_dim``, logarithms, the spline caches ``N_cp_*``) are not used:
these functions always read the orbit tables themselves, like C++ with ``N_cp_orbit=0``.
Results are written into the numpy arrays that the caller gives.
"""
from __future__ import annotations

import sys

import jax
import jax.numpy as jnp
import numpy as np

from ..configure import configure_jax, warn_once
from ..response.tdi_on_the_fly import copy_into
from . import chunked_het as kernels


def as_jax(array):
    """``array`` as a JAX array: without a copy from CuPy if possible, else ``jax.numpy.asarray``."""
    cupy = sys.modules.get("cupy")
    if cupy is not None and isinstance(array, cupy.ndarray):
        array.device.synchronize()
        try:
            return jax.dlpack.from_dlpack(array)
        except Exception as exc:       # for example JAX without CUDA support
            warn_once("to_jax", "CuPy arrays go to JAX through the host, which is slow (%s: %s).",
                      type(exc).__name__, exc)
            array = array.get()
    return jnp.asarray(array)


def _padded_size(number):
    """The next power of two. Batches have these sizes only, so few functions are compiled."""
    return 1 << max(int(number) - 1, 0).bit_length()


def _pad(rows, size):
    """``rows`` with its first row repeated at the end until there are ``size``."""
    return jnp.concatenate([rows, jnp.broadcast_to(rows[:1], (size - len(rows),) + rows.shape[1:])])


def _given(index):
    """Whether an optional index array was given; C++ passes empty arrays for "off"."""
    return index is not None and index.size > 0


class WDMHetComputationGroupJAX:
    """Chunked-heterodyne methods with the arguments of the C++ classes, for one class of sources.

    Args:
        source_cls (type, optional): Subclass of
            :class:`~lisatools.jax.response.base.JaxAmpPhaseSource`, made with ``t_ref=``. Default:
            the ``_source_cls`` of the class.

    Example:
        .. code-block:: python

            from gbgpu.gbcomps import GBWDMComputations

            comp = GBWDMComputations(wdm_settings, t_ref, force_backend="jax")
            log_like = comp.get_ll_wdm(params, holder)        # calls wdm_het_get_ll below
            gradient = comp.get_ll_grad_wdm(params, holder)
    """

    _source_cls: type = None

    def __init__(self, source_cls=None):
        configure_jax()
        if source_cls is not None:
            self._source_cls = source_cls

    # ---- arguments -----------------------------------------------------
    def _config(self, tdi_config, wdm, Nt_sub, N_sparse, T_chunk, dt, t_ref, tukey_alpha, half_width,
                data_Nf, ind_min_t, tdi_type=kernels.TDI_XYZ, extra_layers=0):
        half_width = data_Nf + wdm.Nf if half_width is None else int(half_width)
        return kernels.ChunkedHetConfig(
            source=self._source_cls(t_ref=float(t_ref)), tdi_config=tdi_config, Nf=wdm.Nf,
            Nt_sub=int(Nt_sub), N_sparse=int(N_sparse), dt=float(dt), T_chunk=float(T_chunk),
            tukey_alpha=float(tukey_alpha), tdi_type=int(tdi_type), ind_min_t=ind_min_t, data_Nf=data_Nf,
            half_width=half_width, n_layers=min(2 * half_width + 1 + extra_layers, data_Nf))

    @staticmethod
    def _chunks(*geometry):
        return kernels.Chunks(*(jnp.asarray(a) for a in geometry))

    def _inner_product_args(self, tdi_config, wdm, data_index, noise_index, geometry, data_d, invC, sizes,
                            m_band_half_width, Nf_slab, slab_min_f, invC_Nf, invC_row, extra_layers=0):
        """What the functions that read the data have in common: where, what, the chunks, the config."""
        Nt_sub, N_sparse, nchannels, T_chunk, dt, t_ref, tdi_type, tukey_alpha = sizes
        data_Nf = int(Nf_slab) if Nf_slab else wdm.Nf_active
        noise_Nf = int(invC_Nf) if invC_Nf else data_Nf
        matrix = (nchannels, nchannels) if int(tdi_type) == kernels.TDI_XYZ else (nchannels,)
        slabs = kernels.Slabs(
            as_jax(data_d).reshape(-1, nchannels, data_Nf, wdm.Nt_active),
            as_jax(invC).reshape(-1, *matrix, noise_Nf, wdm.Nt_active))

        data_index, noise_index = jnp.asarray(data_index), jnp.asarray(noise_index)
        whole_band = jnp.full(len(data_index), wdm.ind_min_f, dtype=jnp.int32)
        data_min_f = jnp.asarray(slab_min_f)[data_index] if _given(slab_min_f) else whole_band
        place = kernels.Place(
            data_index, jnp.asarray(invC_row)[noise_index] if _given(invC_row) else noise_index,
            data_min_f, whole_band if invC_Nf else data_min_f)
        size = _padded_size(len(data_index))
        cfg = self._config(tdi_config, wdm, Nt_sub, N_sparse, T_chunk, dt, t_ref, tukey_alpha,
                           m_band_half_width, data_Nf, wdm.ind_min_t, tdi_type, extra_layers)
        return kernels.Place(*(_pad(row, size) for row in place)), slabs, self._chunks(*geometry), cfg

    @staticmethod
    def _params(params, num_bin, nparams):
        return _pad(jnp.asarray(params).reshape(num_bin, nparams), _padded_size(num_bin))

    # ---- one source against the data -----------------------------------
    def _one_source(self, function, cpp_orbits, cpp_tdi_config, cpp_wdm_settings,
                    params_in, data_index, noise_index,
                    chunk_t_starts, chunk_keep_lo, chunk_keep_hi, chunk_n_global_lo, wdm_window,
                    data_d, invC, n_chunks, num_bin, nparams,
                    Nt_sub, log2_Nt_sub, N_sparse, log2_N_sparse, nchannels, n_rfft_chunk,
                    T_chunk, dt, T, t_ref, tdi_type, tukey_alpha, grid_dim, N_cp_sig, N_cp_orbit,
                    binary_perm, group_starts, group_ends, group_m_lo, group_m_hi, n_groups,
                    m_band_half_width=None, Nf_slab=0, slab_min_f=None, d_h_im_out=None,
                    invC_Nf=0, invC_row=None):
        """Call one of the functions ``kernels.batched_*`` with the arguments of ``wdm_het_get_ll``."""
        place, slabs, chunks, cfg = self._inner_product_args(
            cpp_tdi_config, cpp_wdm_settings, data_index, noise_index,
            (chunk_t_starts, chunk_keep_lo, chunk_keep_hi, chunk_n_global_lo, wdm_window), data_d, invC,
            (Nt_sub, N_sparse, nchannels, T_chunk, dt, t_ref, tdi_type, tukey_alpha),
            m_band_half_width, Nf_slab, slab_min_f, invC_Nf, invC_row)
        return function(self._params(params_in, num_bin, nparams), place, slabs, chunks, cpp_orbits,
                        cfg=cfg), d_h_im_out, num_bin

    def wdm_het_get_ll(self, d_h_out, h_h_out, *args, **kwargs):
        """``<d|h>`` and ``<h|h>`` of each source, and ``<d|h>`` for ``phi0 + pi / 2`` if asked for."""
        (d_h, h_h, d_h_im), d_h_im_out, num = self._one_source(kernels.batched_ll_terms, *args, **kwargs)
        copy_into(d_h_out, d_h[:num])
        copy_into(h_h_out, h_h[:num])
        copy_into(d_h_im_out, d_h_im[:num])

    def wdm_het_get_ll_grad(self, grad_out, *args, **kwargs):
        """Gradient of ``<d|h> - <h|h> / 2``, ``(num_bin, nparams)``. The C++ classes do not have it."""
        gradient, _, num = self._one_source(kernels.batched_gradient, *args, **kwargs)
        copy_into(grad_out, gradient[:num])

    def wdm_het_hessian(self, hessian_out, *args, **kwargs):
        """Second derivatives of ``<d|h> - <h|h> / 2``, ``(num_bin, nparams, nparams)``. Only in JAX."""
        hessian, _, num = self._one_source(kernels.batched_hessian, *args, **kwargs)
        copy_into(hessian_out, hessian[:num])

    # ---- two sources against the data ----------------------------------
    def _two_sources(self, function, cpp_orbits, cpp_tdi_config, cpp_wdm_settings,
                     params_add_in, params_remove_in, data_index, noise_index,
                     chunk_t_starts, chunk_keep_lo, chunk_keep_hi, chunk_n_global_lo, wdm_window,
                     data_d, invC, n_chunks, num_bin, nparams,
                     Nt_sub, log2_Nt_sub, N_sparse, log2_N_sparse, nchannels, n_rfft_chunk,
                     T_chunk, dt, T, t_ref, tdi_type, tukey_alpha, grid_dim, N_cp_sig, N_cp_orbit,
                     binary_perm, group_starts, group_ends, group_m_lo, group_m_hi, n_groups,
                     pair_m_lo_b, pair_m_hi_b, m_band_half_width=None, Nf_slab=0, slab_min_f=None,
                     d_h_add_im_out=None, add_remove_im_out=None, invC_Nf=0, invC_row=None):
        """Call one of the functions ``kernels.batched_swap_*`` with the arguments of ``wdm_het_swap_ll``."""
        add, remove = (self._params(p, num_bin, nparams) for p in (params_add_in, params_remove_in))
        # Both templates are needed in the layers of both. How many more that is, in a few sizes.
        f0 = self._source_cls.f0_index
        layers = np.floor(np.asarray(jnp.stack([add[:, f0], remove[:, f0]])) * (2.0 * cpp_wdm_settings.Nf * dt))
        apart = int(np.abs(layers[0] - layers[1]).max()) + 1       # + 1: this floor is not the one in JAX
        place, slabs, chunks, cfg = self._inner_product_args(
            cpp_tdi_config, cpp_wdm_settings, data_index, noise_index,
            (chunk_t_starts, chunk_keep_lo, chunk_keep_hi, chunk_n_global_lo, wdm_window), data_d, invC,
            (Nt_sub, N_sparse, nchannels, T_chunk, dt, t_ref, tdi_type, tukey_alpha),
            m_band_half_width, Nf_slab, slab_min_f, invC_Nf, invC_row, extra_layers=_padded_size(apart))
        return (function(add, remove, place, slabs, chunks, cpp_orbits, cfg=cfg),
                (d_h_add_im_out, add_remove_im_out), num_bin)

    def wdm_het_swap_ll(self, d_h_add_out, d_h_remove_out, add_add_out, remove_remove_out,
                        add_remove_out, *args, **kwargs):
        """The five inner products of each pair, and the two with ``phi0 + pi / 2`` if asked for."""
        terms, more_out, num = self._two_sources(kernels.batched_swap_terms, *args, **kwargs)
        outs = (d_h_add_out, d_h_remove_out, add_add_out, remove_remove_out, add_remove_out, *more_out)
        for out, term in zip(outs, terms):
            copy_into(out, term[:num])

    def wdm_het_swap_ll_grad(self, grad_add_out, grad_remove_out, *args, **kwargs):
        """Two gradients for each pair, each ``(num_bin, nparams)``. The C++ classes do not have them.

        ``grad_add_out`` is that of ``<d - r|a> - <a|a> / 2`` by the parameters of the added source
        ``a``, and ``grad_remove_out`` that of ``<d - a|r> - <r|r> / 2`` by those of the removed ``r``.
        """
        terms, _, num = self._two_sources(kernels.batched_swap_jacobian, *args, **kwargs)
        dh_a, dh_r, aa, rr, ar = terms
        copy_into(grad_add_out, (dh_a[0] - ar[0] - 0.5 * aa[0])[:num])
        copy_into(grad_remove_out, (dh_r[1] - ar[1] - 0.5 * rr[1])[:num])

    # ---- templates -----------------------------------------------------
    def wdm_het_fill_global(self, templates, cpp_orbits, cpp_tdi_config, cpp_wdm_settings,
                            params_in, factors, data_index,
                            chunk_t_starts, chunk_keep_lo, chunk_keep_hi, chunk_n_global_lo, wdm_window,
                            n_chunks, num_bin, nparams,
                            Nt_sub, log2_Nt_sub, N_sparse, log2_N_sparse, nchannels, n_rfft_chunk,
                            T_chunk, dt, T, t_ref, tukey_alpha, grid_dim, N_cp_sig, N_cp_orbit,
                            m_band_half_width=None, active_band=False, Nf_slab=0, slab_min_f=None):
        """Add ``factors[i]`` times source ``i`` to template ``data_index[i]`` of the numpy array ``templates``."""
        wdm = cpp_wdm_settings
        if active_band:
            narrow = Nf_slab and _given(slab_min_f)
            shape = (nchannels, int(Nf_slab) if narrow else wdm.Nf_active, wdm.Nt_active)
            ind_min_f, ind_min_t = wdm.ind_min_f, wdm.ind_min_t
        else:
            narrow, shape, ind_min_f, ind_min_t = False, (nchannels, wdm.Nf, wdm.Nt), 0, 0
        size = _padded_size(num_bin)
        data_index = jnp.asarray(data_index)
        min_f = (jnp.asarray(slab_min_f)[data_index] if narrow
                 else jnp.full(num_bin, ind_min_f, dtype=jnp.int32))
        factors = jnp.concatenate([jnp.asarray(factors), jnp.zeros(size - num_bin)])
        cfg = self._config(cpp_tdi_config, wdm, Nt_sub, N_sparse, T_chunk, dt, t_ref, tukey_alpha,
                           m_band_half_width, shape[1], ind_min_t)
        copy_into(templates, kernels.batched_fill(
            jnp.asarray(templates).reshape(-1, *shape), self._params(params_in, num_bin, nparams), factors,
            _pad(data_index, size), _pad(min_f, size),
            self._chunks(chunk_t_starts, chunk_keep_lo, chunk_keep_hi, chunk_n_global_lo, wdm_window),
            cpp_orbits, cfg=cfg))


__all__ = ["WDMHetComputationGroupJAX", "as_jax"]

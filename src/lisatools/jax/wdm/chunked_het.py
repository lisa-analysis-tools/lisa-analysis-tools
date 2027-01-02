"""Chunked-heterodyne likelihood terms in the wavelet domain, for any source, in JAX.

The C++ counterparts are the ``wdm_het_*`` kernels of ``cutils/lat_chunked_het_kernels.hh``, which
every package compiles for its own source. Here the source is an argument, a
:class:`~lisatools.jax.response.base.JaxAmpPhaseSource`. GBGPU and BBHx add their source and their
backend (``gbgpu_jax``, ``bbhx_jax``); nothing of this file is repeated there.

The results agree with the C++ ones to about 1e-12 in the inner products. The code is not a copy of
them. It is written for one source, and JAX does the rest:

* ``jax.vmap`` runs it for a batch. What depends on the time only (the orbits) is computed once.
* ``jax.lax.scan`` goes through the chunks, so the memory does not grow with the observation time.
* ``jax.jacfwd`` gives the derivatives. Forward mode needs little memory, and the template is
  computed once for all of them.

Functions are compiled once for each :class:`ChunkedHetConfig` and number of sources, and kept.

There are two ways in. The functions ``wdm_het_*_jax`` take one data set and JAX arrays and are pure:
use them inside your own JAX code. :class:`~lisatools.jax.wdm.computation_group.WDMHetComputationGroupJAX`
has the interface of the C++ classes, for :class:`lisatools.chunked_het.WDMComputationsBase`.
"""
from __future__ import annotations

import dataclasses
import functools
from typing import NamedTuple, Optional, Tuple

import jax
import jax.numpy as jnp

from ..configure import configure_jax
from ..orbits import OrbitsWrapJAX
from ..response.base import JaxAmpPhaseSource
from ..response.projection import get_sky_vectors
from ..response.tdi_config import TDIConfigWrapJAX
from .fast_inner_heterodyne import ALPHA_AUTO, chunk_layers, chunk_spectrum

#: C++ tdi_type enum values (``TDI_XYZ`` / ``TDI_AET`` / ``TDI_AE``; ``backend.TDITypeDict``).
TDI_XYZ = 1
TDI_AET = 2
TDI_AE  = 3


@dataclasses.dataclass(frozen=True)
class ChunkedHetConfig:
    """Everything that is fixed in a compiled function.

    Attributes:
        source (JaxAmpPhaseSource): The source, without its parameters.
        tdi_config (TDIConfigWrapJAX): The TDI configuration.
        Nf (int): Layers of the whole grid.
        Nt_sub (int): Time pixels of a chunk.
        N_sparse (int): Samples of a chunk.
        dt (float): Sampling step of the data [s].
        T_chunk (float): Duration of a chunk [s].
        tukey_alpha (float): Tukey alpha over a chunk.
        tdi_type (int): ``TDI_XYZ``, with a full matrix over the channels, or a diagonal one.
        ind_min_t (int): First time pixel of the data.
        data_Nf (int): Layers that are stored of the data.
        half_width (int): Layers on each side of the carrier that count.
        n_layers (int): Layers that are computed. They have to hold those that count.
    """

    source: JaxAmpPhaseSource
    tdi_config: TDIConfigWrapJAX
    Nf: int
    Nt_sub: int
    N_sparse: int
    dt: float
    T_chunk: float
    tukey_alpha: float
    tdi_type: int
    ind_min_t: int
    data_Nf: int
    half_width: int
    n_layers: int


class Chunks(NamedTuple):
    """The chunks of the observation (:func:`lisatools.wdm_het.compute_chunk_geometry`).

    ``t_start`` [s], the kept pixels ``[keep_lo, keep_hi)`` and the place ``n_global_lo`` of the
    first of them on the whole grid, each ``(n_chunks,)``; ``window``, ``(Nt_sub,)``.
    """

    t_start: jnp.ndarray
    keep_lo: jnp.ndarray
    keep_hi: jnp.ndarray
    n_global_lo: jnp.ndarray
    window: jnp.ndarray


class Slabs(NamedTuple):
    """Data and inverse noise matrices, of one or more data sets.

    ``data`` is ``(num_data, nchannels, data_Nf, Nt_active)``. ``invC`` is ``(num_noise, nchannels,
    nchannels, invC_Nf, Nt_active)`` for XYZ, and ``(num_noise, nchannels, invC_Nf, Nt_active)``
    for AET and AE.
    """

    data: jnp.ndarray
    invC: jnp.ndarray


class Place(NamedTuple):
    """Where the data of each source are: the row in ``data`` and ``invC``, and their first layer."""

    data_row: jnp.ndarray
    invC_row: jnp.ndarray
    data_min_f: jnp.ndarray
    invC_min_f: jnp.ndarray


# ----------------------------------------------------------------------
# One source
# ----------------------------------------------------------------------
def _frequency(params, chunk_t_start, cfg):
    """Frequency of the source at the middle of a chunk, from its phase, as in the C++ kernels."""
    middle, eps = chunk_t_start + 0.5 * cfg.T_chunk, 0.5 * (cfg.T_chunk / cfg.N_sparse)
    turn = cfg.source.phase(middle + eps, params) - cfg.source.phase(middle - eps, params)
    return jax.lax.stop_gradient(turn / (4.0 * jnp.pi * eps))


def _layer_of(f0, cfg):
    """The layer that holds the frequency ``f0``."""
    return jnp.floor(f0 / (1.0 / (2.0 * cfg.Nf * cfg.dt))).astype(jnp.int32)


def _band(lowest, highest, first, size, cfg):
    """``n_layers`` layers of a slab, and which of them are within ``half_width`` of the carriers."""
    start = jnp.clip(lowest - cfg.half_width, first, first + size - cfg.n_layers)
    m = start + jnp.arange(cfg.n_layers)
    return m, ((m >= lowest - cfg.half_width) & (m <= highest + cfg.half_width)
               & (m >= first) & (m < first + size))


def _template(params, f0, m, t_start, window, orbits, cfg):
    """Complex coefficients of one chunk, ``(n_layers, Nt_sub, nchannels)`` (:func:`chunk_layers`)."""
    spectrum, k_f0 = chunk_spectrum(t_start, f0, params, cfg.source, orbits, cfg.tdi_config,
                                    get_sky_vectors(params, cfg.source), cfg.T_chunk, cfg.N_sparse,
                                    cfg.tukey_alpha)
    return chunk_layers(spectrum, k_f0, m, window, cfg.Nf, cfg.dt, cfg.T_chunk)


def _pixels(chunk, first_t, size_t, cfg):
    """Time pixels of a chunk in an array that starts at ``first_t``, and which of them are kept."""
    _, keep_lo, keep_hi, n_global_lo = chunk
    n = jnp.arange(cfg.Nt_sub)
    place = n + (n_global_lo - keep_lo - first_t)
    return jnp.clip(place, 0, size_t - 1), (n >= keep_lo) & (n < keep_hi) & (place >= 0) & (place < size_t)


def _read(slabs, place, m, n, kept, cfg):
    """Data ``(n_layers, Nt_sub, nchannels)`` and inverse noise matrix of these pixels, 0 if not kept."""
    row = jnp.clip(m - place.data_min_f, 0, slabs.data.shape[2] - 1)[:, None]
    data = slabs.data[place.data_row, :, row, n]
    row = jnp.clip(m - place.invC_min_f, 0, slabs.invC.shape[-2] - 1)[:, None]
    if cfg.tdi_type == TDI_XYZ:
        return data, jnp.where(kept[..., None, None], slabs.invC[place.invC_row, :, :, row, n], 0.0)
    return data, jnp.where(kept[..., None], slabs.invC[place.invC_row, :, row, n], 0.0)


def _times_noise(invC, x, cfg):
    """The inverse noise matrix of each pixel times ``x``."""
    return jnp.einsum("...ij,...j->...i", invC, x) if cfg.tdi_type == TDI_XYZ else invC * x


def _sum_over_chunks(one_chunk, n_terms, chunks):
    """Add up the ``n_terms`` numbers ``one_chunk(chunk)`` over the chunks."""
    def step(total, chunk):
        return total + jnp.stack(one_chunk(chunk)), None
    return tuple(jax.lax.scan(step, jnp.zeros(n_terms), chunks[:4])[0])


def _ll_terms(params, place, slabs, chunks, orbits, cfg) -> Tuple[jnp.ndarray, ...]:
    """``<d|h>``, ``<h|h>``, and ``<d|h>`` for ``phi0 + pi / 2``, of one source."""
    def one_chunk(chunk):
        f0 = _frequency(params, chunk[0], cfg)
        layer = _layer_of(f0, cfg)
        m, near = _band(layer, layer, place.data_min_f, cfg.data_Nf, cfg)
        n, kept = _pixels(chunk, cfg.ind_min_t, slabs.data.shape[-1], cfg)
        data, invC = _read(slabs, place, m, n, near[:, None] & kept, cfg)
        h = _template(params, f0, m, chunk[0], chunks.window, orbits, cfg)
        d_invC = _times_noise(invC, data, cfg)
        return (jnp.sum(d_invC * h.real), jnp.sum(h.real * _times_noise(invC, h.real, cfg)),
                jnp.sum(d_invC * h.imag))
    return _sum_over_chunks(one_chunk, 3, chunks)


def _swap_terms(add, remove, place, slabs, chunks, orbits, cfg) -> Tuple[jnp.ndarray, ...]:
    """``<d|a>``, ``<d|r>``, ``<a|a>``, ``<r|r>``, ``<a|r>``, and the first and last for ``phi0 + pi / 2`` of ``a``.

    As in C++, the carriers are the ``f0`` of the two sources in all chunks, and both templates are
    compared with the data in the layers of both.
    """
    f0_a, f0_r = (jax.lax.stop_gradient(p[cfg.source.f0_index]) for p in (add, remove))
    layers = _layer_of(f0_a, cfg), _layer_of(f0_r, cfg)
    m, near = _band(jnp.minimum(*layers), jnp.maximum(*layers), place.data_min_f, cfg.data_Nf, cfg)

    def one_chunk(chunk):
        n, kept = _pixels(chunk, cfg.ind_min_t, slabs.data.shape[-1], cfg)
        data, invC = _read(slabs, place, m, n, near[:, None] & kept, cfg)
        a = _template(add, f0_a, m, chunk[0], chunks.window, orbits, cfg)
        r = _template(remove, f0_r, m, chunk[0], chunks.window, orbits, cfg).real
        d_invC, r_invC = _times_noise(invC, data, cfg), _times_noise(invC, r, cfg)
        return (jnp.sum(d_invC * a.real), jnp.sum(d_invC * r),
                jnp.sum(a.real * _times_noise(invC, a.real, cfg)), jnp.sum(r * r_invC),
                jnp.sum(r_invC * a.real), jnp.sum(d_invC * a.imag), jnp.sum(r_invC * a.imag))
    return _sum_over_chunks(one_chunk, 7, chunks)


def _log_like(params, *args):
    """``<d|h> - <h|h> / 2`` of one source."""
    d_h, h_h, _ = _ll_terms(params, *args)
    return d_h - 0.5 * h_h


# ----------------------------------------------------------------------
# A batch of sources, compiled
# ----------------------------------------------------------------------
def _batched(one_source, n_mapped):
    """``one_source`` for a batch, compiled: the first ``n_mapped`` arguments have a row per source."""
    @functools.partial(jax.jit, static_argnames="cfg")
    def batched(*args, cfg):
        mapped, shared = args[:n_mapped], args[n_mapped:]
        return jax.vmap(lambda *rows: one_source(*rows, *shared, cfg))(*mapped)
    return batched


#: Each takes ``(params, place, slabs, chunks, orbits, cfg=cfg)``, or ``(add, remove, place, ...)``.
batched_ll_terms = _batched(_ll_terms, 2)
batched_gradient = _batched(jax.jacfwd(_log_like), 2)
batched_hessian = _batched(jax.jacfwd(jax.jacfwd(_log_like)), 2)
batched_swap_terms = _batched(_swap_terms, 3)
#: The derivatives of the first five terms: for each a pair, by ``add`` and by ``remove``.
batched_swap_jacobian = _batched(
    jax.jacfwd(lambda *args: _swap_terms(*args)[:5], argnums=(0, 1)), 3)


@functools.partial(jax.jit, static_argnames="cfg")
def batched_fill(templates, params, factors, rows, min_f, chunks, orbits, cfg):
    """Add ``factors[i]`` times source ``i`` to row ``rows[i]`` of ``templates``.

    ``templates`` is ``(num_templates, nchannels, data_Nf, number of times)``. Its first layer is
    ``min_f[i]`` and its first time pixel ``cfg.ind_min_t``. Pixels outside are left out.
    """
    def one_source(p, factor, first, chunk):
        f0 = _frequency(p, chunk[0], cfg)
        layer = _layer_of(f0, cfg)
        m, near = _band(layer, layer, first, cfg.data_Nf, cfg)
        n, kept = _pixels(chunk, cfg.ind_min_t, templates.shape[-1], cfg)
        h = _template(p, f0, m, chunk[0], chunks.window, orbits, cfg).real
        where = near[:, None] & kept
        return factor * jnp.where(where[..., None], h, 0.0), jnp.clip(m - first, 0, cfg.data_Nf - 1), n

    def step(total, chunk):
        h, m, n = jax.vmap(lambda *row: one_source(*row, chunk))(params, factors, min_f)
        return total.at[rows[:, None, None], :, m[:, :, None], n[:, None, :]].add(h), None

    return jax.lax.scan(step, templates, chunks[:4])[0]


# ----------------------------------------------------------------------
# One data set
# ----------------------------------------------------------------------
def _problem(data_d, invC, chunk_t_starts, chunk_keep_lo, chunk_keep_hi, chunk_n_global_lo,
             source, orbits, tdi_config, wdm_window, Nf, Nt, Nt_sub, N_sparse, dt, T_chunk,
             ind_min_f, ind_min_t, Nf_active, Nt_active, tdi_type=TDI_XYZ, tukey_alpha=ALPHA_AUTO,
             m_band_half_width=None, swap=False):
    """Turn the arguments of :func:`wdm_het_get_ll_jax` into those of the compiled functions.

    Returns:
        tuple: A function that gives the :class:`Place` of ``num_bin`` sources, the shared
        arguments ``(slabs, chunks, orbits)``, and the :class:`ChunkedHetConfig`.
    """
    configure_jax()
    data_Nf = int(Nf_active)
    half_width = data_Nf + int(Nf) if m_band_half_width is None else int(m_band_half_width)
    cfg = ChunkedHetConfig(
        source=source, tdi_config=tdi_config, Nf=int(Nf), Nt_sub=int(Nt_sub), N_sparse=int(N_sparse),
        dt=float(dt), T_chunk=float(T_chunk), tukey_alpha=float(tukey_alpha), tdi_type=int(tdi_type),
        ind_min_t=int(ind_min_t), data_Nf=data_Nf, half_width=half_width,
        n_layers=data_Nf if swap else min(2 * half_width + 1, data_Nf))
    slabs = Slabs(jnp.asarray(data_d)[None], jnp.asarray(invC)[None])
    chunks = Chunks(*(jnp.asarray(a) for a in (chunk_t_starts, chunk_keep_lo, chunk_keep_hi,
                                               chunk_n_global_lo, wdm_window)))

    def place(num_bin):
        row, first = jnp.zeros(num_bin, dtype=jnp.int32), jnp.full(num_bin, int(ind_min_f), dtype=jnp.int32)
        return Place(row, row, first, first)

    return place, (slabs, chunks, orbits), cfg


def wdm_het_get_ll_jax(
    params_batch: jnp.ndarray,
    data_d: jnp.ndarray, invC: jnp.ndarray,
    chunk_t_starts: jnp.ndarray,
    chunk_keep_lo: jnp.ndarray, chunk_keep_hi: jnp.ndarray,
    chunk_n_global_lo: jnp.ndarray,
    source: JaxAmpPhaseSource, orbits: OrbitsWrapJAX, tdi_config: TDIConfigWrapJAX,
    wdm_window: jnp.ndarray,
    Nf: int, Nt: int, Nt_sub: int, N_sparse: int,
    dt: float, T_chunk: float,
    ind_min_f: int, ind_min_t: int,
    Nf_active: int, Nt_active: int,
    tdi_type: int = TDI_XYZ,
    tukey_alpha: float = ALPHA_AUTO,
    m_band_half_width: Optional[int] = None,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """``<d|h>`` and ``<h|h>`` of each source with one data set.

    Data and noise are on the active part of the grid, as
    :class:`~lisatools.analysiscontainer.AnalysisContainerArray` stores them. Pixels of the
    template outside of it do not count.

    Args:
        params_batch: ``(num_bin, source.n_params)`` parameters.
        data_d: ``(nchannels, Nf_active, Nt_active)``.
        invC: Inverse noise matrix, ``(nchannels, nchannels, Nf_active, Nt_active)`` for
            ``TDI_XYZ`` and ``(nchannels, Nf_active, Nt_active)`` otherwise.
        chunk_t_starts: ``(n_chunks,)`` start times [s].
        chunk_keep_lo: ``(n_chunks,)`` first kept pixel of each chunk.
        chunk_keep_hi: ``(n_chunks,)`` one past the last kept pixel.
        chunk_n_global_lo: ``(n_chunks,)`` place of the first kept pixel on the whole grid.
        source: The amp / phase source.
        orbits: JAX orbits.
        tdi_config: JAX TDI configuration.
        wdm_window: ``(Nt_sub,)`` window of one chunk.
        Nf: WDM frequency layers.
        Nt: WDM time pixels of the full grid (unused here).
        Nt_sub: Time pixels per chunk.
        N_sparse: Sparse heterodyne samples per chunk.
        dt: Sampling cadence [s].
        T_chunk: Chunk duration [s].
        ind_min_f: First active frequency layer.
        ind_min_t: First active time pixel.
        Nf_active: Active frequency layers.
        Nt_active: Active time pixels.
        tdi_type: ``TDI_XYZ`` (1, full matrix over the channels) or diagonal otherwise. Default
            ``TDI_XYZ``.
        tukey_alpha: Per-chunk Tukey alpha; ``ALPHA_AUTO`` (-1) picks by ``N_sparse``.
        m_band_half_width: Layers on each side of the carrier that count. ``None`` (default) means
            all active layers, which takes much longer; the comps use 1.

    Returns:
        tuple[jnp.ndarray, jnp.ndarray]: ``(d_h, h_h)``, each ``(num_bin,)``; ln L is
        ``d_h - 0.5 * h_h`` up to the ``d_d`` constant.
    """
    place, shared, cfg = _problem(
        data_d, invC, chunk_t_starts, chunk_keep_lo, chunk_keep_hi, chunk_n_global_lo, source, orbits,
        tdi_config, wdm_window, Nf, Nt, Nt_sub, N_sparse, dt, T_chunk, ind_min_f, ind_min_t, Nf_active,
        Nt_active, tdi_type, tukey_alpha, m_band_half_width)
    params_batch = jnp.asarray(params_batch)
    return batched_ll_terms(params_batch, place(len(params_batch)), *shared, cfg=cfg)[:2]


def wdm_het_get_ll_grad_jax(params_batch: jnp.ndarray, *args, **kwargs) -> jnp.ndarray:
    """Gradient of ``<d|h> - <h|h> / 2`` of each source by its parameters, in forward mode.

    The arguments are those of :func:`wdm_het_get_ll_jax`.

    Returns:
        jnp.ndarray: ``(num_bin, n_params)``.
    """
    place, shared, cfg = _problem(*args, **kwargs)
    params_batch = jnp.asarray(params_batch)
    return batched_gradient(params_batch, place(len(params_batch)), *shared, cfg=cfg)


def wdm_het_hessian_jax(params_batch: jnp.ndarray, *args, **kwargs) -> jnp.ndarray:
    """Second derivatives of ``<d|h> - <h|h> / 2`` of each source by its parameters.

    The arguments are those of :func:`wdm_het_get_ll_jax`.

    Returns:
        jnp.ndarray: ``(num_bin, n_params, n_params)``, symmetric to rounding.
    """
    place, shared, cfg = _problem(*args, **kwargs)
    params_batch = jnp.asarray(params_batch)
    return batched_hessian(params_batch, place(len(params_batch)), *shared, cfg=cfg)


def wdm_het_swap_ll_jax(params_add: jnp.ndarray, params_rem: jnp.ndarray, *args, **kwargs
                        ) -> Tuple[jnp.ndarray, ...]:
    """The five inner products of a pair of sources, one to add and one to remove.

    The arguments after the two ``(num_bin, n_params)`` arrays are those of
    :func:`wdm_het_get_ll_jax`.

    Returns:
        tuple: ``(d_h_add, d_h_remove, add_add, remove_remove, add_remove)``, each ``(num_bin,)``.
    """
    place, shared, cfg = _problem(*args, **kwargs, swap=True)
    params_add, params_rem = jnp.asarray(params_add), jnp.asarray(params_rem)
    return batched_swap_terms(params_add, params_rem, place(len(params_add)), *shared, cfg=cfg)[:5]


def wdm_het_swap_ll_grad_jax(params_add: jnp.ndarray, params_rem: jnp.ndarray, *args, **kwargs) -> dict:
    """Gradients of the five terms of :func:`wdm_het_swap_ll_jax` by ``params_add``.

    Returns:
        dict: ``(num_bin, n_params)`` arrays ``grad_dh_add``, ``grad_dh_rem``, ``grad_aa``,
        ``grad_rr``, ``grad_ar``, and ``grad_L_add``, the gradient of
        ``<d - h_rem|h_add> - <h_add|h_add> / 2``.
    """
    place, shared, cfg = _problem(*args, **kwargs, swap=True)
    params_add, params_rem = jnp.asarray(params_add), jnp.asarray(params_rem)
    terms = batched_swap_jacobian(params_add, params_rem, place(len(params_add)), *shared, cfg=cfg)
    dh_add, dh_rem, aa, rr, ar = (by_add for by_add, _ in terms)
    return dict(grad_dh_add=dh_add, grad_dh_rem=dh_rem, grad_aa=aa, grad_rr=rr, grad_ar=ar,
                grad_L_add=dh_add - ar - 0.5 * aa)


def wdm_het_fill_global_jax(
    params_batch: jnp.ndarray,
    factors:      jnp.ndarray,
    chunk_t_starts: jnp.ndarray,
    chunk_keep_lo: jnp.ndarray, chunk_keep_hi: jnp.ndarray,
    chunk_n_global_lo: jnp.ndarray,
    source: JaxAmpPhaseSource, orbits: OrbitsWrapJAX, tdi_config: TDIConfigWrapJAX,
    wdm_window: jnp.ndarray,
    Nf: int, Nt: int, Nt_sub: int, N_sparse: int,
    dt: float, T_chunk: float,
    tukey_alpha: float = ALPHA_AUTO,
    m_band_half_width: Optional[int] = None,
) -> jnp.ndarray:
    """The sum of the templates of a batch, on the whole grid.

    Args:
        params_batch: ``(num_bin, source.n_params)`` parameters.
        factors: ``(num_bin,)`` multipliers (``+1`` add, ``-1`` remove).
        chunk_t_starts, chunk_keep_lo, chunk_keep_hi, chunk_n_global_lo, source, orbits,
            tdi_config, wdm_window, Nf, Nt_sub, N_sparse, dt, T_chunk, tukey_alpha,
            m_band_half_width: See :func:`wdm_het_get_ll_jax`.
        Nt: WDM time pixels of the full grid.

    Returns:
        jnp.ndarray: ``(nchannels, Nf, Nt)``.
    """
    nchannels = tdi_config.num_channels
    empty = jnp.zeros((nchannels, int(Nf), int(Nt)))
    place, (slabs, chunks, _), cfg = _problem(
        empty, jnp.zeros((1,) * 4), chunk_t_starts, chunk_keep_lo, chunk_keep_hi, chunk_n_global_lo,
        source, orbits, tdi_config, wdm_window, Nf, Nt, Nt_sub, N_sparse, dt, T_chunk, 0, 0, Nf, Nt,
        tukey_alpha=tukey_alpha, m_band_half_width=m_band_half_width)
    params_batch = jnp.asarray(params_batch)
    here = place(len(params_batch))
    return batched_fill(slabs.data, params_batch, jnp.asarray(factors), here.data_row, here.data_min_f,
                        chunks, orbits, cfg=cfg)[0]


__all__ = [
    "TDI_XYZ", "TDI_AET", "TDI_AE",
    "Chunks", "ChunkedHetConfig", "Place", "Slabs",
    "wdm_het_fill_global_jax",
    "wdm_het_get_ll_jax",
    "wdm_het_swap_ll_jax",
    "wdm_het_get_ll_grad_jax",
    "wdm_het_swap_ll_grad_jax",
    "wdm_het_hessian_jax",
]

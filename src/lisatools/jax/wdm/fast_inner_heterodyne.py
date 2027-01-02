"""One chunk of a source in the wavelet domain, for the chunked heterodyne, in JAX.

The C++ counterparts are ``fast_wdm_inner_heterodyne`` and ``gb_chunk_fd_to_wdm`` in
``cutils/lat_chunked_het_kernels.hh``. A chunk is sampled at ``N_sparse`` times, and the carrier,
the bin of the chunk's Fourier grid that is nearest to the frequency of the source, is divided
out::

    s(tau) = conj(M(tau)) * exp(-2j pi f0_grid tau)

with the complex TDI samples ``M``. The Fourier transform of ``s`` is the spectrum of the chunk on
the ``N_sparse`` bins around the carrier (:func:`chunk_spectrum`). Each wavelet layer needs
``Nt_sub`` bins of it (:func:`chunk_layers`).

:func:`chunk_fd_to_wdm_jax` computes all layers from the whole Fourier grid of the chunk, as
``FDSignal.wdmtransform`` of lisatools does. It is slower; use it to check the rest.

All functions are pure, so ``jax.jit``, ``jax.vmap`` and the derivatives of JAX work.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from ..orbits import OrbitsWrapJAX
from ..response.base import JaxAmpPhaseSource
from ..response.projection import get_tdi_Xf_single
from ..response.tdi_config import TDIConfigWrapJAX

#: Recommended Tukey alphas; they mirror the C++ #defines of the chunked-het kernels.
#: ``ALPHA_AUTO`` picks HET_WIDE for ``N_sparse >= 512`` and HET_NARROW otherwise.
ALPHA_TD          = 0.02
ALPHA_HET_WIDE    = 0.01
ALPHA_HET_NARROW  = 0.05
ALPHA_AUTO        = -1.0


def _resolve_alpha(alpha: float, N_sparse: int) -> float:
    """Resolve a Tukey alpha: ``ALPHA_AUTO`` picks by ``N_sparse``, anything else passes."""
    if alpha == ALPHA_AUTO:
        return ALPHA_HET_WIDE if N_sparse >= 512 else ALPHA_HET_NARROW
    return float(alpha)


def _tukey_window(N: int, alpha: float) -> jnp.ndarray:
    """Tukey window of length ``N``; alpha in [0, 1].

    Uses ``alpha * (N - 1) / 2`` as the taper-region length, as
    ``scipy.signal.windows.tukey`` and the C++ kernels do.
    """
    if alpha <= 0.0:
        return jnp.ones(N)
    n = jnp.arange(N)
    n_taper = 0.5 * alpha * (N - 1)
    to_edge = jnp.minimum(n, N - 1 - n)
    return 0.5 * (1.0 + jnp.cos(jnp.pi * (jnp.clip(to_edge / n_taper, 0.0, 1.0) - 1.0)))


def chunk_spectrum(chunk_t_start, f0, params, source: JaxAmpPhaseSource, orbits: OrbitsWrapJAX,
                   tdi_config: TDIConfigWrapJAX, sky, T_chunk: float, N_sparse: int,
                   tukey_alpha: float = ALPHA_AUTO):
    """The Fourier transform of one chunk of one source around its carrier, not scaled.

    Args:
        chunk_t_start: Chunk start time [s].
        f0: Frequency [Hz] near which the source is in this chunk.
        params: One source's parameters.
        source: The amp / phase source.
        orbits: JAX orbits.
        tdi_config: JAX TDI configuration.
        sky: ``(k, u, v)`` of :func:`lisatools.jax.response.projection.get_sky_vectors`.
        T_chunk: Chunk duration [s].
        N_sparse: Samples in the chunk, and bins of the result.
        tukey_alpha: Tukey alpha over the chunk. Default ``ALPHA_AUTO``.

    Returns:
        tuple[jnp.ndarray, jnp.ndarray]: ``(spectrum, k_f0)``: complex ``(N_sparse, nchannels)``
        in the order of ``numpy.fft``, and the integer bin of the carrier on the grid
        ``1 / T_chunk``. Times ``T_chunk / N_sparse / 2`` it is the ``rfft`` of the chunk times
        its sampling step.
    """
    tau = jnp.arange(N_sparse) * (T_chunk / N_sparse)
    tdi = get_tdi_Xf_single(chunk_t_start + tau, params, source, orbits, tdi_config, *sky)
    df_chunk = 1.0 / T_chunk
    k_f0 = jnp.floor(f0 / df_chunk + 0.5).astype(jnp.int32)
    phase = -2.0 * jnp.pi * (k_f0 * df_chunk) * tau
    window = _tukey_window(N_sparse, _resolve_alpha(tukey_alpha, N_sparse))
    carrier = window * jax.lax.complex(jnp.cos(phase), jnp.sin(phase))
    return jnp.fft.fft(jnp.conj(tdi) * carrier[:, None], axis=0), k_f0


def chunk_layers(spectrum: jnp.ndarray, k_f0, m: jnp.ndarray, wdm_window: jnp.ndarray,
                 Nf: int, dt: float, T_chunk: float) -> jnp.ndarray:
    """The wavelet coefficients of a chunk in the layers ``m``.

    The real part is the coefficient. The imaginary part is the coefficient of the same source
    with ``phi0 + pi / 2``, which a maximum over the phase needs.

    Args:
        spectrum: ``(N_sparse, nchannels)`` of :func:`chunk_spectrum`.
        k_f0: Carrier bin of :func:`chunk_spectrum`.
        m: ``(n_layers,)`` layers. Between 1 and ``Nf - 1``; the two rows at the edges of the
            band are not folded, as in the C++ kernels.
        wdm_window: ``(Nt_sub,)`` window of the transform, see
            :func:`lisatools.wdm_het.compute_wdm_window`.
        Nf: Layers of the grid.
        dt: Sampling step of the data [s].
        T_chunk: Chunk duration [s].

    Returns:
        jnp.ndarray: Complex ``(n_layers, Nt_sub, nchannels)``.
    """
    N_sparse, Nt_sub = spectrum.shape[0], wdm_window.shape[0]
    n = jnp.arange(Nt_sub)
    bins = (m[:, None] - 1) * (Nt_sub // 2) + n - k_f0
    inside = (bins >= -(N_sparse // 2)) & (bins < N_sparse // 2)
    weight = jnp.where(inside, wdm_window, 0.0) * (0.5 * (T_chunk / N_sparse) / dt)
    z = jnp.fft.ifft(spectrum[bins % N_sparse] * weight[..., None], axis=1)

    even = ((m[:, None] + n) % 2 == 0)[..., None]
    sign = (1 - 2 * (((m[:, None] + 1) * n) % 2))[..., None]
    kappa = 2.0 * jnp.sqrt(jnp.pi * dt) / Nf
    turned = jax.lax.complex(jnp.where(even, z.real, z.imag), jnp.where(even, z.imag, -z.real))
    return (kappa * sign) * turned


def fast_wdm_inner_heterodyne_jax(
    chunk_t_start: float,
    T_chunk: float,
    N_sparse: int,
    N_chunk_td: int,
    params: jnp.ndarray,
    source: JaxAmpPhaseSource,
    orbits: OrbitsWrapJAX,
    tdi_config: TDIConfigWrapJAX,
    k_sky: jnp.ndarray, u_sky: jnp.ndarray, v_sky: jnp.ndarray,
    tukey_alpha: float = ALPHA_AUTO,
):
    """:func:`chunk_spectrum` on the whole Fourier grid of the chunk, for :func:`chunk_fd_to_wdm_jax`.

    Args:
        chunk_t_start: Chunk start time [s].
        T_chunk: Chunk duration [s].
        N_sparse: Sparse samples (and FD bins) per chunk.
        N_chunk_td: Dense time samples of the chunk (``Nf * Nt_sub``).
        params: One source's parameters; the carrier is next to ``params[source.f0_index]``.
        source: The amp / phase source.
        orbits: JAX orbits.
        tdi_config: JAX TDI configuration.
        k_sky: Sky unit vector ``(3,)`` from
            :func:`lisatools.jax.response.projection.get_sky_vectors`.
        u_sky: Polarization basis vector ``(3,)``.
        v_sky: Polarization basis vector ``(3,)``.
        tukey_alpha: Tukey alpha over the chunk; ``ALPHA_AUTO`` picks by ``N_sparse``.
            Default ``ALPHA_AUTO``.

    Returns:
        tuple[jnp.ndarray, jnp.ndarray]: ``(chunk_fd, k_f0)``: ``chunk_fd`` complex
        ``(nchannels, N_chunk_td // 2 + 1)`` with ``N_sparse`` non-zero bins around
        ``k_f0``; ``k_f0`` int32 scalar, the bin of the carrier. Bins outside of the grid are
        dropped.
    """
    spectrum, k_f0 = chunk_spectrum(chunk_t_start, params[source.f0_index], params, source, orbits,
                                    tdi_config, (k_sky, u_sky, v_sky), T_chunk, N_sparse, tukey_alpha)
    n_rfft = N_chunk_td // 2 + 1
    bins = k_f0 + jnp.fft.fftfreq(N_sparse, d=1.0 / N_sparse).astype(jnp.int32)
    inside = (bins >= 0) & (bins < n_rfft)
    values = jnp.where(inside, spectrum.T * (0.5 * T_chunk / N_sparse), 0.0)
    empty = jnp.zeros((spectrum.shape[1], n_rfft), dtype=spectrum.dtype)
    return empty.at[:, jnp.where(inside, bins, 0)].add(values), k_f0


def chunk_fd_to_wdm_jax(
    chunk_fd: jnp.ndarray,                # (nch, n_rfft_chunk) complex
    wdm_window: jnp.ndarray,              # (Nt_sub,) real, host-precomputed
    Nf: int,
    Nt_sub: int,
    data_dt: float,
) -> jnp.ndarray:
    """All layers of a chunk from its whole Fourier grid, as ``FDSignal.wdmtransform`` does it.

    Per layer ``m`` it gathers the ``Nt_sub`` FD bins centred
    on ``m * Nt_sub / 2`` (Hermitian-wrapped at the edges), windows them, inverse-FFTs,
    applies the WDM parity / sign pattern and folds the ``m = 0`` / ``m = Nf`` rows.

    Args:
        chunk_fd: ``(nch, N_chunk_td // 2 + 1)`` complex chunk rfft
            (:func:`fast_wdm_inner_heterodyne_jax`).
        wdm_window: ``(Nt_sub,)`` real window, host-precomputed
            (:func:`lisatools.wdm_het.compute_wdm_window`).
        Nf: WDM frequency layers.
        Nt_sub: Time pixels per chunk.
        data_dt: Sampling cadence [s].

    Returns:
        jnp.ndarray: ``(nch, Nf, Nt_sub)`` real WDM coefficients for the chunk.
    """
    N_chunk_td = Nf * Nt_sub
    half_Nt_sub = Nt_sub // 2
    n_rfft_chunk = N_chunk_td // 2 + 1
    kappa = 2.0 * jnp.sqrt(jnp.pi * data_dt) / float(Nf)
    sqrt2 = jnp.sqrt(2.0)

    # Build per-layer FD slice indices once. For layer m, k_idx in [0,Nt_sub):
    #   k_global = m*half_Nt_sub + (k_idx - half_Nt_sub)
    # Hermitian wrap for k_global < 0 or > N_chunk_td/2.
    k_idx_arr = jnp.arange(Nt_sub)
    m_arr = jnp.arange(Nf + 1)
    k_global = (m_arr[:, None] * half_Nt_sub
                + (k_idx_arr[None, :] - half_Nt_sub))         # (Nf+1, Nt_sub)
    herm_lo = k_global < 0
    herm_hi = k_global > (N_chunk_td // 2)
    herm    = herm_lo | herm_hi
    k_safe  = jnp.where(herm_lo, -k_global,
              jnp.where(herm_hi, N_chunk_td - k_global, k_global))
    k_safe  = jnp.clip(k_safe, 0, n_rfft_chunk - 1)

    nch = chunk_fd.shape[0]

    def _layer(m_row_k_safe, herm_row):
        # gather + window
        fd_slice = chunk_fd[:, m_row_k_safe]                 # (nch, Nt_sub)
        fd_slice = jnp.where(herm_row[None, :], jnp.conj(fd_slice), fd_slice)
        fd_slice = (fd_slice / data_dt) * wdm_window[None, :]
        return jnp.fft.ifft(fd_slice, axis=-1)               # (nch, Nt_sub)

    after_ifft = jax.vmap(_layer)(k_safe, herm)              # (Nf+1, nch, Nt_sub)

    # Apply parity + Re/Im pick:
    #   (m+n) even: real_part = Re(after_ifft)
    #   (m+n) odd:  real_part = Im(after_ifft)
    #   sign = (-1)^((m+1)*n)
    #   boundary (m=0 or m=Nf) & (m+n) odd -> 0
    n_arr   = jnp.arange(Nt_sub)
    mn_par_even = (((m_arr[:, None] + n_arr[None, :]) & 1) == 0)
    boundary    = (m_arr[:, None] == 0) | (m_arr[:, None] == Nf)
    mask_keep   = ~(boundary & ~mn_par_even)
    sign        = jnp.where((((m_arr[:, None] + 1) * n_arr[None, :]) & 1) == 0,
                             1.0, -1.0)
    real_part = jnp.where(mn_par_even,
                           jnp.real(after_ifft.transpose(1, 0, 2)),
                           jnp.imag(after_ifft.transpose(1, 0, 2)))   # (nch, Nf+1, Nt_sub)
    val = kappa * sign[None, :, :] * real_part * mask_keep[None, :, :]

    # Folding: m=0 row holds DC (even n) and Nyquist (odd n).
    w_mn = jnp.zeros((nch, Nf, Nt_sub))
    # m in [1, Nf-1]: direct copy
    w_mn = w_mn.at[:, 1:Nf, :].set(val[:, 1:Nf, :])
    # m = 0, even n: w[0, n] = val[0, n] / sqrt(2)
    even_mask = (n_arr % 2 == 0)
    w_mn = w_mn.at[:, 0, :].set(jnp.where(even_mask, val[:, 0, :] / sqrt2,
                                          w_mn[:, 0, :]))
    # m = 0, odd n: w[0, n] = val[Nf, n-1] / sqrt(2)
    odd_mask = ~even_mask
    val_Nf_shifted = jnp.roll(val[:, Nf, :], 1, axis=-1)        # n-1
    w_mn = w_mn.at[:, 0, :].set(jnp.where(odd_mask, val_Nf_shifted / sqrt2,
                                          w_mn[:, 0, :]))
    return w_mn


__all__ = [
    "ALPHA_TD", "ALPHA_HET_WIDE", "ALPHA_HET_NARROW", "ALPHA_AUTO",
    "chunk_spectrum",
    "chunk_layers",
    "fast_wdm_inner_heterodyne_jax",
    "chunk_fd_to_wdm_jax",
]

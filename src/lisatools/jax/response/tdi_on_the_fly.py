"""The response on the fly for any source: :func:`run_wave_tdi` and the class around it.

The functions are pure: they return new arrays, so ``jax.jit``, ``jax.vmap`` and the
derivatives of JAX work. :class:`TDIonTheFlyWrapJAX` gives them the interface of the C++
classes ``GBTDIonTheFlyWrap`` and ``SOBBHTDIonTheFlyWrap``. Each package derives its own class
from it, which only names the source (``gbgpu.jax.wrappers``, ``bbhx.jax``).
"""
from __future__ import annotations

from typing import Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from ..configure import configure_jax
from ..orbits import OrbitsWrapJAX
from .amp_phase_extract import extract_and_unwrap
from .base import JaxAmpPhaseSource
from .projection import get_phase_ref, get_sky_vectors, get_tdi_Xf_single
from .tdi_config import TDIConfigWrapJAX


def _run_single_binary(params: jnp.ndarray, t_arr: jnp.ndarray,
                       source: JaxAmpPhaseSource,
                       orbits: OrbitsWrapJAX,
                       tdi_config: TDIConfigWrapJAX
                       ) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Generate the (M, tdi_amp, tdi_phase, phase_ref) block for one source.

    Returns:
        tuple: ``(M, tdi_amp, tdi_phase, phase_ref)``: ``M`` complex ``(nchannels, N)``,
        the raw complex TDI samples; ``tdi_amp`` real ``(nchannels, N)``, signed
        amplitudes; ``tdi_phase`` real ``(nchannels, N)``, unwrapped phases;
        ``phase_ref`` real ``(N,)``, the SC1 reference phase.
    """
    k, u, v = get_sky_vectors(params, source)
    M = get_tdi_Xf_single(t_arr, params, source, orbits, tdi_config, k, u, v).T
    phase_ref = get_phase_ref(t_arr, params, source, orbits)
    tdi_amp, tdi_phase = extract_and_unwrap(M, phase_ref)
    return M, tdi_amp, tdi_phase, phase_ref


def run_wave_tdi(params: jnp.ndarray, t_arr: jnp.ndarray,
                 source: JaxAmpPhaseSource,
                 orbits: OrbitsWrapJAX,
                 tdi_config: TDIConfigWrapJAX
                 ) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Functional analog of ``LISATDIonTheFly::run_wave_tdi``.

    Per binary (``jax.vmap``): the complex TDI samples ``M`` of the JAX projection,
    the spacecraft-1 reference phase, and the per-channel amplitude / unwrapped phase
    extracted from ``M`` (:func:`lisatools.jax.response.amp_phase_extract.extract_and_unwrap`).

    Args:
        params: Shape ``(num_bin, n_params)`` OR flat ``(num_bin * n_params,)``, in
            ``source``'s layout.
        t_arr: Times [s], shape ``(num_bin, N)``, ``(1, N)`` or ``(N,)`` (broadcast to
            every binary).
        source: The amp / phase source (``source.n_params`` columns).
        orbits: JAX orbits.
        tdi_config: JAX TDI configuration.

    Returns:
        tuple: ``(M, tdi_amp, tdi_phase, phase_ref)`` with shapes ``M`` complex
        ``(num_bin, nchannels, N)``, ``tdi_amp`` / ``tdi_phase`` real
        ``(num_bin, nchannels, N)`` (signed amplitudes, unwrapped phases) and
        ``phase_ref`` real ``(num_bin, N)``.

    Raises:
        ValueError: ``params`` or ``t_arr`` is not 1-D or 2-D.
        AssertionError: Shapes inconsistent with ``source.n_params`` / ``num_bin``.
    """
    configure_jax()
    n_params = source.n_params
    params = jnp.asarray(params)
    if params.ndim == 1:
        assert params.shape[0] % n_params == 0
        params = params.reshape(-1, n_params)
    elif params.ndim == 2:
        assert params.shape[1] == n_params
    else:
        raise ValueError(f"params must be 1D or 2D, got shape {params.shape}.")
    num_bin = params.shape[0]

    t_arr = jnp.asarray(t_arr)
    if t_arr.ndim == 1:
        t_arr = jnp.broadcast_to(t_arr, (num_bin, t_arr.shape[0]))
    elif t_arr.ndim == 2:
        if t_arr.shape[0] == 1:
            t_arr = jnp.broadcast_to(t_arr, (num_bin, t_arr.shape[1]))
    else:
        raise ValueError(f"t_arr must be 1D or 2D, got shape {t_arr.shape}.")
    assert t_arr.shape[0] == num_bin

    return jax.vmap(
        lambda p, t: _run_single_binary(p, t, source, orbits, tdi_config))(params, t_arr)


def copy_into(buf, value):
    """Copy a JAX result into the array ``buf`` of a caller, keeping its data type.

    The C++ functions write into arrays that they are given. JAX arrays cannot be written to, so
    the classes with the C++ interface do this with numpy arrays. ``None`` and an empty array
    mean that the caller does not want the result, as in C++.
    """
    if buf is None or buf.size == 0:
        return
    buf[...] = np.asarray(value).astype(buf.dtype, copy=False).reshape(buf.shape)


class TDIonTheFlyWrapJAX:
    """The interface of the C++ ``*TDIonTheFlyWrap`` classes for a JAX source.

    A subclass sets ``_source_cls``, a subclass of
    :class:`~lisatools.jax.response.base.JaxAmpPhaseSource` that is made with ``t_ref=``.

    Args:
        orbits_wrap (OrbitsWrapJAX): JAX orbits.
        tdi_config_wrap (TDIConfigWrapJAX): JAX TDI configuration.
        T: Observation time [s]. Kept, and not used.
        t_ref: Reference time of the source [s].

    Raises:
        TypeError: The orbits or the TDI configuration come from another backend.
    """

    _source_cls: type

    def __init__(self, orbits_wrap, tdi_config_wrap, T: float, t_ref: float):
        for name, value, cls in (("orbits_wrap", orbits_wrap, OrbitsWrapJAX),
                                 ("tdi_config_wrap", tdi_config_wrap, TDIConfigWrapJAX)):
            if not isinstance(value, cls):
                raise TypeError(f"{name} must be a {cls.__name__}; got {type(value).__name__}")
        self.orbits = orbits_wrap
        self.tdi_config = tdi_config_wrap
        self.T = float(T)
        self.t_ref = float(t_ref)
        self.source: JaxAmpPhaseSource = self._source_cls(t_ref=self.t_ref)

    def run_wave_tdi(self, params, t_arr,
                     source: Optional[JaxAmpPhaseSource] = None
                     ) -> "tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]":
        """Return the JAX arrays ``(M, tdi_amp, tdi_phase, phase_ref)`` of :func:`run_wave_tdi`."""
        return run_wave_tdi(params, t_arr, self.source if source is None else source,
                            self.orbits, self.tdi_config)

    def run_wave_tdi_wrap(self, tdi_channels_arr, tdi_amp, tdi_phase,
                          phase_ref, params, t_arr,
                          N, num_bin, n_params, nchannels,
                          source: Optional[JaxAmpPhaseSource] = None):
        """:meth:`run_wave_tdi` with the arguments of the C++ method; it fills numpy arrays.

        Flat arrays, as in C++: ``tdi_channels_arr`` (complex), ``tdi_amp`` and ``tdi_phase``
        have the length ``num_bin * nchannels * N``, ``phase_ref`` has ``num_bin * N``.
        """
        expected = (self.source if source is None else source).n_params
        if n_params != expected:
            raise ValueError(f"{type(self).__name__} expects n_params={expected}, got {n_params}.")
        results = self.run_wave_tdi(jnp.asarray(params).reshape(num_bin, n_params),
                                    jnp.asarray(t_arr).reshape(num_bin, N), source=source)
        for buf, value in zip((tdi_channels_arr, tdi_amp, tdi_phase, phase_ref), results):
            copy_into(buf, value)

    def run_fd_wave_tdi_wrap(self, *args, **kwargs):
        """Not written in JAX: raises ``NotImplementedError``."""
        raise NotImplementedError(
            f"{type(self).__name__}.run_fd_wave_tdi_wrap is not available in the JAX backend. "
            "Use force_backend='cpu' or one of the CUDA backends here.")


__all__ = ["TDIonTheFlyWrapJAX", "copy_into", "run_wave_tdi"]

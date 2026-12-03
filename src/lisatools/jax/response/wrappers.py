"""JAX classes for the response slots of the ``lisatools_jax`` backend.

:class:`LISAResponseWrapJAX` fills the ``LISAResponseWrap`` slot that the C++
``LISAResponseWrap`` fills on the CPU / CUDA backends. It binds the orbits and the TDI
configuration to the functions of :mod:`lisatools.jax.response.direct`, adds the batch axis and
compiles them. :class:`TDSplineTDIWaveformWrapJAX` and :class:`FDSplineTDIWaveformWrapJAX` do
the same for the spline-fed TDI on the fly (:mod:`lisatools.jax.response.tdi_on_the_fly`).

Unlike the C++ classes they return new arrays instead of filling buffers, so the calls can sit
inside ``jax.grad``. The orbit and spline tables are arguments of the compiled kernels, never
constants inside them.
"""

from __future__ import annotations

from typing import Callable, Dict, Tuple

import jax
import jax.numpy as jnp

from ..orbits import OrbitsWrapJAX
from . import direct, tdi_on_the_fly
from .tdi_config import TDIConfigWrapJAX


class LISAResponseWrapJAX:
    """Direct response on JAX: link projections and TDI for a batch of sources.

    Args:
        orbits_wrap: The JAX orbits (used for the projections and for the TDI delays).
        tdi_config_wrap: The JAX TDI configuration.

    Example:
        .. code-block:: python

            backend = lisatools.get_backend("jax")
            orbits_wrap = backend.OrbitsWrap(*orbits.pycppdetector_args)
            tdi_wrap = backend.TDIConfigWrap(*tdi_config.pytdiconfig_args)
            response = backend.LISAResponseWrap(orbits_wrap, tdi_wrap)
            y_gw = response.get_response(h, lam, beta, t0, t0_shift, t_rel,
                                         sampling_frequency=0.1, order=25,
                                         projections_start_ind=780)
    """

    def __init__(self, orbits_wrap: OrbitsWrapJAX, tdi_config_wrap: TDIConfigWrapJAX):
        if not isinstance(orbits_wrap, OrbitsWrapJAX):
            raise TypeError(f"orbits_wrap must be an OrbitsWrapJAX; got {type(orbits_wrap).__name__}")
        if not isinstance(tdi_config_wrap, TDIConfigWrapJAX):
            raise TypeError(
                f"tdi_config_wrap must be a TDIConfigWrapJAX; got {type(tdi_config_wrap).__name__}"
            )
        self.orbits = orbits_wrap
        self.tdi_config = tdi_config_wrap
        # Compiled kernels per (order, start index); jit itself caches per array shape.
        self._compiled: Dict[Tuple[str, int, int], Callable] = {}

    def projection_function(self, order: int, start_ind: int) -> Callable:
        """The batched projection kernel, not compiled.

        Signature ``(orbits, h, lam, beta, t0, t0_shift, t_rel, sampling_frequency)`` with a
        leading batch axis on ``h``, ``lam``, ``beta``, ``t0``, ``t0_shift``. The orbits are an
        argument so that their tables are inputs of the compiled function, not constants in it.
        """
        order, start_ind = int(order), int(start_ind)

        def one_source(orbits, h, lam, beta, t0, t0_shift, t_rel, sampling_frequency):
            return direct.get_projections(
                h, lam, beta, t0, t0_shift,
                orbits=orbits, dt=1.0 / sampling_frequency, order=order,
                start_ind=start_ind, sampling_frequency=sampling_frequency, t_rel=t_rel,
            )

        return jax.vmap(one_source, in_axes=(None, 0, 0, 0, 0, 0, None, None))

    def tdi_function(self, order: int, start_ind: int) -> Callable:
        """The batched TDI kernel, not compiled.

        Signature ``(orbits, y_gw, t0, t_rel, sampling_frequency)`` with a leading batch axis
        on ``y_gw`` and ``t0``.
        """
        order, start_ind = int(order), int(start_ind)

        def one_source(orbits, y_gw, t0, t_rel, sampling_frequency):
            return direct.get_tdi_delays(
                y_gw, t0,
                orbits=orbits, tdi_config=self.tdi_config, dt=1.0 / sampling_frequency,
                order=order, start_ind=start_ind, sampling_frequency=sampling_frequency,
                t_rel=t_rel,
            )

        return jax.vmap(one_source, in_axes=(None, 0, 0, None, None))

    def _compiled_kernel(self, kind: str, order: int, start_ind: int) -> Callable:
        key = (kind, int(order), int(start_ind))
        if key not in self._compiled:
            build = self.projection_function if kind == "projections" else self.tdi_function
            self._compiled[key] = jax.jit(build(order, start_ind))
        return self._compiled[key]

    def get_response(
        self, h, lam, beta, t0, t0_shift, t_rel, *,
        sampling_frequency: float, order: int, projections_start_ind: int,
    ) -> jnp.ndarray:
        """Link projections of a batch of sources (C++ ``get_response``).

        Args:
            h: Complex ``h_+ + i h_x``, shape ``(batch, n)``, first sample at ``t0``.
            lam: Sky longitudes [rad], shape ``(batch,)``.
            beta: Sky latitudes [rad], shape ``(batch,)``.
            t0: Start times [s], shape ``(batch,)``.
            t0_shift: Sub-sample shifts of the output grid [s], shape ``(batch,)``.
            t_rel: Sample times measured from the first one, shape ``(n,)``, shared.
            sampling_frequency: Sampling rate [Hz].
            order: Order of the Lagrangian interpolation.
            projections_start_ind: Samples left at zero on each side.

        Returns:
            Real array ``(batch, 6, n)``.
        """
        kernel = self._compiled_kernel("projections", order, projections_start_ind)
        return kernel(self.orbits, h, lam, beta, t0, t0_shift, t_rel, sampling_frequency)

    def get_tdi_delays(
        self, y_gw, t0, t_rel, *, sampling_frequency: float, order: int, tdi_start_ind: int
    ) -> jnp.ndarray:
        """TDI channels of a batch of sources from their link projections (C++ ``get_tdi_delays``).

        Args:
            y_gw: Link projections, shape ``(batch, 6, n)``.
            t0: Time of the first sample of each source's projections [s], shape ``(batch,)``.
            t_rel: Sample times measured from the first one, shape ``(n,)``, shared.
            sampling_frequency: Sampling rate [Hz].
            order: Order of the Lagrangian interpolation.
            tdi_start_ind: Samples left at zero on each side.

        Returns:
            Real array ``(batch, num_channels, n)``.
        """
        kernel = self._compiled_kernel("tdi", order, tdi_start_ind)
        return kernel(self.orbits, y_gw, t0, t_rel, sampling_frequency)


# --------------------------------------------------------------------------------------
# Spline-fed TDI on the fly
# --------------------------------------------------------------------------------------
def _spline_rows(spline) -> Tuple[jnp.ndarray, ...]:
    """``(x, y, c1, c2, c3)``, each ``(ninterps, length)``, from a backend ``CubicSplineWrap``."""
    shape = (int(spline.ninterps), int(spline.length))
    return tuple(
        jnp.asarray(a).reshape(shape)
        for a in (spline.x_flat, spline.y_flat, spline.c1_flat, spline.c2_flat, spline.c3_flat)
    )


def td_spline_function(orbits, amp_spline, phase_spline, params, t_arr, *, tdi_config):
    """TD spline-fed TDI on the fly for a batch of sources, not compiled.

    Args:
        orbits: The JAX orbits (an argument, so its tables are not compiled in).
        amp_spline: ``(x, y, c1, c2, c3)`` of the amplitude splines, each ``(num_bin, length)``.
        phase_spline: The same for the phase splines.
        params: ``(num_bin, 4)``: inclination, polarization, longitude, latitude.
        t_arr: Evaluation times, ``(num_bin, n)``.
        tdi_config: The JAX TDI configuration (static).

    Returns:
        ``(channels, tdi_amp, tdi_phase, phase_ref)`` with a leading ``num_bin`` axis.
    """

    def one(amp_rows, phase_rows, source_params, t):
        source = tdi_on_the_fly.TDSplineSource(amp_rows, phase_rows)
        return tdi_on_the_fly.run_single_source(source_params, t, source, orbits, tdi_config)

    return jax.vmap(one)(amp_spline, phase_spline, params, t_arr)


def fd_spline_function(orbits, freq_spline, params, t_arr, *, tdi_config):
    """FD spline-fed TDI on the fly for a batch of sources, not compiled.

    As :func:`td_spline_function` with a unit amplitude and the phase ``2 pi f(t) t`` of the
    frequency splines. The amplitude spline of the C++ class does not enter its output (see
    :func:`lisatools.jax.response.tdi_on_the_fly.fd_spline_tdi`), so it is not an argument.
    """

    def one(freq_rows, source_params, t):
        source = tdi_on_the_fly.FDSplineSource(freq_rows)
        return tdi_on_the_fly.run_single_source(source_params, t, source, orbits, tdi_config)

    return jax.vmap(one)(freq_spline, params, t_arr)


# Compiled once per TDI configuration and array shapes, whatever object calls them.
td_spline_kernel = jax.jit(td_spline_function, static_argnames=("tdi_config",))
fd_spline_kernel = jax.jit(fd_spline_function, static_argnames=("tdi_config",))


class _SplineTDIWaveformWrapJAX:
    """Shared constructor of the spline-fed on-the-fly wraps."""

    def __init__(self, orbits_wrap: OrbitsWrapJAX, tdi_config_wrap: TDIConfigWrapJAX,
                 first_spline, second_spline):
        if not isinstance(orbits_wrap, OrbitsWrapJAX):
            raise TypeError(f"orbits_wrap must be an OrbitsWrapJAX; got {type(orbits_wrap).__name__}")
        if not isinstance(tdi_config_wrap, TDIConfigWrapJAX):
            raise TypeError(
                f"tdi_config_wrap must be a TDIConfigWrapJAX; got {type(tdi_config_wrap).__name__}"
            )
        self.orbits = orbits_wrap
        self.tdi_config = tdi_config_wrap
        self.first_spline = _spline_rows(first_spline)
        self.second_spline = _spline_rows(second_spline)


class TDSplineTDIWaveformWrapJAX(_SplineTDIWaveformWrapJAX):
    """TD spline-fed TDI on the fly on JAX (the ``TDSplineTDIWaveformWrap`` slot).

    Args:
        orbits_wrap: The JAX orbits.
        tdi_config_wrap: The JAX TDI configuration.
        amp_spline: Backend ``CubicSplineWrap`` of the amplitudes against time.
        phase_spline: Backend ``CubicSplineWrap`` of the phases against time.
    """

    def run_wave_tdi(self, params, t_arr):
        """``(channels, tdi_amp, tdi_phase, phase_ref)`` for ``params (num_bin, 4)`` at ``t_arr (num_bin, n)``."""
        return td_spline_kernel(
            self.orbits, self.first_spline, self.second_spline, params, t_arr,
            tdi_config=self.tdi_config,
        )


class FDSplineTDIWaveformWrapJAX(_SplineTDIWaveformWrapJAX):
    """FD spline-fed TDI on the fly on JAX (the ``FDSplineTDIWaveformWrap`` slot).

    Args:
        orbits_wrap: The JAX orbits.
        tdi_config_wrap: The JAX TDI configuration.
        amp_spline: Backend ``CubicSplineWrap`` of the amplitudes against time (kept, unused:
            the C++ output does not contain it either).
        freq_spline: Backend ``CubicSplineWrap`` of the frequencies against time.
    """

    def run_wave_tdi(self, params, t_arr):
        """``(channels, tdi_amp, tdi_phase, phase_ref)`` for ``params (num_bin, 4)`` at ``t_arr (num_bin, n)``."""
        return fd_spline_kernel(
            self.orbits, self.second_spline, params, t_arr, tdi_config=self.tdi_config
        )

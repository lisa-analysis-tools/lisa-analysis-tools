"""JAX classes for the response slots of the ``lisatools_jax`` backend.

:class:`LISAResponseWrapJAX` fills the ``LISAResponseWrap`` slot that the C++
``LISAResponseWrap`` fills on the CPU / CUDA backends. It binds the orbits and the TDI
configuration to the functions of :mod:`lisatools.jax.response.direct`, adds the batch axis and
compiles them. Unlike the C++ class it returns new arrays instead of filling buffers, so the
calls can sit inside ``jax.grad``.
"""

from __future__ import annotations

from typing import Callable, Dict, Tuple

import jax
import jax.numpy as jnp

from ..orbits import OrbitsWrapJAX
from . import direct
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

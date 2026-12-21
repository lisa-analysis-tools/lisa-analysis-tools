"""JAX-native mirror of the C++ ``OrbitsWrap`` interpolation helpers.

Consumes the same flat tuple of arrays that the C++ wrapper takes
(``Orbits.pycppdetector_args``). On construction we convert all the
data buffers to ``jnp.ndarray``; the two methods downstream consumers
need are:

* ``get_pos(t, sc) -> Vec3`` -- spacecraft position (seconds) at time
  ``t``.
* ``get_light_travel_time(t, link) -> double`` -- LTT for ``link`` at
  ``t``.

Sparse TDI uses ``response_position`` for a continuous velocity at interior
knots. A response-local epoch can shift both input table origins while
preserving their separate sample spacings. The public position and LTT
accessors use linear interpolation on a uniform grid, matching the
C++ ``linear_interp_setup=True`` configuration. The methods are pure
functions of ``t`` so they JIT/grad cleanly.

Convention reminders (from ``Detector.cu`` and ``configure()``):

* Spacecraft are 1-indexed (1, 2, 3); positions array ``x`` is shape
  ``(N, NSC, 3)``, with ``NSC = 3``. We store internally as
  ``(N, 3, 3)`` and translate ``sc - 1`` at lookup time.
* Links are 6-arm objects with codes ``12, 23, 31, 13, 32, 21`` (the
  ``links`` array carries the actual order); LTTs and arm normals are
  shape ``(N, NLINKS)``, ``(N, NLINKS, 3)``. ``get_link_ind`` resolves
  a link-code to an index via the ``links`` array.
"""
from __future__ import annotations

from typing import Tuple

import jax.numpy as jnp
import numpy as np

NLINKS = 6
NSC = 3


def _to_jnp(arr) -> jnp.ndarray:
    """Convert numpy/cupy arrays to jnp.

    ``cupy`` arrays go through ``cp.asnumpy`` first so we don't
    force a JAX dependency on cupy.
    """
    try:
        import cupy as cp
        if isinstance(arr, cp.ndarray):
            arr = cp.asnumpy(arr)
    except (ImportError, ModuleNotFoundError):
        pass
    return jnp.asarray(np.asarray(arr))


class OrbitsWrapJAX:
    """Pure-JAX analog of the C++ ``OrbitsWrap`` class.

    Accepts the same 13-element tuple as ``OrbitsWrap(*pycppdetector_args)``:
        (sc_t0, sc_dt, sc_N, ltt_t0, ltt_dt, ltt_N,
         n_flat, ltt_flat, x_flat, links, sc_r, sc_e, armlength)
    """

    def __init__(
        self,
        sc_t0: float,
        sc_dt: float,
        sc_N: int,
        ltt_t0: float,
        ltt_dt: float,
        ltt_N: int,
        n_flat,
        ltt_flat,
        x_flat,
        links,
        sc_r,
        sc_e,
        armlength: float,
        *,
        epoch: float = 0.0,
    ):
        self.ltt_t0 = float(ltt_t0) - epoch
        self.ltt_dt = float(ltt_dt)
        self.ltt_N = int(ltt_N)
        self.sc_t0 = float(sc_t0) - epoch
        self.sc_dt = float(sc_dt)
        self.sc_N = int(sc_N)
        self.armlength = float(armlength)

        # Layouts (matches Detector.cu):
        #   n_flat   : (N, NLINKS, 3)
        #   ltt_flat : (N, NLINKS)
        #   x_flat   : (N, NSC, 3)
        n_arr = np.asarray(n_flat).reshape(self.sc_N, NLINKS, 3)
        ltt_arr = np.asarray(ltt_flat).reshape(self.ltt_N, NLINKS)
        x_arr = np.asarray(x_flat).reshape(self.sc_N, NSC, 3)

        self.n = _to_jnp(n_arr)
        self.ltt = _to_jnp(ltt_arr)
        self.x = _to_jnp(x_arr)

        # Ints stay as numpy (small fixed-size, used at trace time).
        self.links = np.asarray(links, dtype=np.int32).copy()
        self.sc_r = np.asarray(sc_r, dtype=np.int32).copy()
        self.sc_e = np.asarray(sc_e, dtype=np.int32).copy()

        # Reverse map: link-code -> index in ``links``. Same as
        # ``Orbits::get_link_ind`` in C++.
        self._link_to_ind = {int(c): i for i, c in enumerate(self.links)}

    # ---- index helpers ----
    def get_link_ind(self, link_code: int) -> int:
        return self._link_to_ind[int(link_code)]

    # ---- interpolation primitives ----
    @staticmethod
    def _linear_interp_scalar(t: jnp.ndarray, t0: float, dt: float, N: int,
                              values: jnp.ndarray) -> jnp.ndarray:
        """Linear interpolation along axis 0 of ``values``.

        Matches the C++ ``Orbits::interpolate`` (linear in a uniform grid)
        rather than the cubic-spline base path. The C++ wrapper uses the
        same linear path when ``linear_interp_setup=True`` was passed to
        ``configure()`` -- which is the only mode we accept.

        ``t`` is any shape ``S``; ``values`` is shape ``(N, ...)``. Returns
        shape ``S + values.shape[1:]``.
        """
        x = (t - t0) / dt
        # Clip indices to valid range; out-of-bounds is the caller's
        # problem (the C++ kernels return zero via the ``is_okay``
        # flag in ``get_tdi_Xf_single``; we just clip so the math
        # doesn't NaN).
        i0 = jnp.clip(jnp.floor(x).astype(jnp.int32), 0, N - 2)
        i1 = i0 + 1
        frac = x - i0.astype(x.dtype)
        # Broadcast frac to value shape.
        while frac.ndim < values[i0].ndim:
            frac = frac[..., None]
        return (1.0 - frac) * values[i0] + frac * values[i1]

    def get_pos(self, t: jnp.ndarray, sc: int) -> jnp.ndarray:
        """Spacecraft position at time(s) ``t``. ``sc`` is 1-indexed.

        Returns array of shape ``t.shape + (3,)``.
        """
        sc_idx = int(sc) - 1
        return self._linear_interp_scalar(
            t, self.sc_t0, self.sc_dt, self.sc_N, self.x[:, sc_idx, :]
        )

    def response_position(self, t: jnp.ndarray, sc: int) -> jnp.ndarray:
        """Hermite positions for sparse TDI, with one-sided slopes at the endpoints."""

        t = jnp.asarray(t)
        x = self.x[:, int(sc) - 1]
        window = ((t - self.sc_t0) / self.sc_dt).astype(jnp.int32)
        i = jnp.clip(window, 0, self.sc_N - 2)
        u = ((t - (self.sc_t0 + i * self.sc_dt)) / self.sc_dt)[..., None]
        step = x[i + 1] - x[i]
        left = jnp.where((i > 0)[..., None], 0.5 * (x[i + 1] - x[i - 1]), step)
        right = jnp.where((i + 2 < self.sc_N)[..., None], 0.5 * (x[i + 2] - x[i]), step)
        value = x[i] + u * (
            left + u * (3 * step - 2 * left - right + u * (left + right - 2 * step))
        )
        valid = (window >= 0) & (window < self.sc_N) & (self.sc_N >= 2)
        return jnp.where(valid[..., None], value, 0.0)

    def get_light_travel_time_and_rate(self, t: jnp.ndarray, link_code: int):
        """Return L and dL/dt from the same interval on the light-time grid."""
        li = self.get_link_ind(link_code)
        t = jnp.asarray(t)
        dt = self.ltt_dt
        window = ((t - self.ltt_t0) / dt).astype(jnp.int32)
        valid = (window >= 0) & (window < self.ltt_N) & (self.ltt_N >= 2)
        i = jnp.clip(window, 0, self.ltt_N - 2)
        down = self.ltt[i, li]
        rate = (self.ltt[i + 1, li] - down) / dt
        value = down + rate * (t - (self.ltt_t0 + dt * i))
        return jnp.where(valid, value, 0.0), jnp.where(valid, rate, 0.0)

    def get_light_travel_time(self, t: jnp.ndarray, link_code: int) -> jnp.ndarray:
        """Light travel time along ``link_code`` at time(s) ``t``."""
        return self.get_light_travel_time_and_rate(t, link_code)[0]

    def get_n(self, t: jnp.ndarray, link_code: int) -> jnp.ndarray:
        """Arm normal vector (3,) at time(s) ``t`` for ``link_code``."""
        li = self.get_link_ind(link_code)
        return self._linear_interp_scalar(
            t, self.sc_t0, self.sc_dt, self.sc_N, self.n[:, li, :]
        )

    # ---- bulk variants for jit/vmap convenience ----
    def get_pos_all(self, t: jnp.ndarray) -> jnp.ndarray:
        """Positions for all 3 spacecraft at ``t``. Shape ``t.shape + (3,3)``."""
        return self._linear_interp_scalar(
            t, self.sc_t0, self.sc_dt, self.sc_N, self.x
        )

    def get_ltt_all(self, t: jnp.ndarray) -> jnp.ndarray:
        """LTTs for all NLINKS arms at ``t``. Shape ``t.shape + (NLINKS,)``."""
        return self._linear_interp_scalar(
            t, self.ltt_t0, self.ltt_dt, self.ltt_N, self.ltt
        )

"""JAX-native mirror of the C++ ``OrbitsWrap`` interpolation helpers.

Consumes the same flat tuple of arrays that the C++ wrapper takes
(``Orbits.pycppdetector_args``). On construction we convert all the
data buffers to ``jnp.ndarray``; the two methods downstream consumers
need are:

* ``get_pos(t, sc) -> Vec3`` -- spacecraft position (seconds) at time
  ``t``.
* ``get_light_travel_time(t, link) -> double`` -- LTT for ``link`` at
  ``t``.

Both use linear interpolation on a uniform grid -- identical to the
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

from copy import copy
from typing import Tuple

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

from .array_exchange import device as _to_jnp

NLINKS = 6
NSC = 3


@jax.tree_util.register_pytree_node_class
class OrbitsWrapJAX:
    """Pure-JAX analog of the C++ ``OrbitsWrap`` class.

    Accepts the same 13-element tuple as the C++ ``OrbitsWrap`` and
    :attr:`lisatools.detector.Orbits.pycppdetector_args`, in the same order
    (spacecraft grid first, then the light-travel-time grid):
        (sc_t0, sc_dt, sc_N, ltt_t0, ltt_dt, ltt_N,
         n_flat, ltt_flat, x_flat, links, sc_r, sc_e, armlength)

    The positions and the arm normals live on the spacecraft grid, the
    light travel times on their own grid (as in ``Detector.cu``). The
    tables may be numpy or cupy arrays; they are copied to JAX once.

    The object is a JAX pytree whose leaves are the three tables. **Pass it
    as an argument to a jitted function** rather than closing over it: a
    closed-over table is compiled into the function as a constant (the
    stock tables have 3 million rows). Every lookup gathers only the rows
    it needs.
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
    ):
        self.ltt_t0 = float(ltt_t0)
        self.ltt_dt = float(ltt_dt)
        self.ltt_N = int(ltt_N)
        self.sc_t0 = float(sc_t0)
        self.sc_dt = float(sc_dt)
        self.sc_N = int(sc_N)
        self.armlength = float(armlength)

        # Layouts (matches Detector.cu):
        #   n_flat   : (N, NLINKS, 3)
        #   ltt_flat : (N, NLINKS)
        #   x_flat   : (N, NSC, 3)
        self.n = _to_jnp(n_flat).reshape(self.sc_N, NLINKS, 3)
        self.ltt = _to_jnp(ltt_flat).reshape(self.ltt_N, NLINKS)
        self.x = _to_jnp(x_flat).reshape(self.sc_N, NSC, 3)

        # Ints stay as numpy (small fixed-size, used at trace time).
        self.links = np.asarray(_to_jnp(links), dtype=np.int32).copy()
        self.sc_r = np.asarray(_to_jnp(sc_r), dtype=np.int32).copy()
        self.sc_e = np.asarray(_to_jnp(sc_e), dtype=np.int32).copy()

        # Reverse map: link-code -> index in ``links``. Same as
        # ``Orbits::get_link_ind`` in C++.
        self._link_to_ind = {int(c): i for i, c in enumerate(self.links)}

    # ---- pytree protocol: the tables are the leaves, everything else is static ----
    def tree_flatten(self):
        static = (
            self.sc_t0, self.sc_dt, self.sc_N, self.ltt_t0, self.ltt_dt, self.ltt_N,
            self.armlength,
            tuple(int(v) for v in self.links),
            tuple(int(v) for v in self.sc_r),
            tuple(int(v) for v in self.sc_e),
        )
        return (self.n, self.ltt, self.x), static

    @classmethod
    def tree_unflatten(cls, static, tables):
        obj = object.__new__(cls)
        (obj.sc_t0, obj.sc_dt, obj.sc_N, obj.ltt_t0, obj.ltt_dt, obj.ltt_N,
         obj.armlength, links, sc_r, sc_e) = static
        obj.n, obj.ltt, obj.x = tables
        obj.links = np.asarray(links, dtype=np.int32)
        obj.sc_r = np.asarray(sc_r, dtype=np.int32)
        obj.sc_e = np.asarray(sc_e, dtype=np.int32)
        obj._link_to_ind = {int(c): i for i, c in enumerate(obj.links)}
        return obj

    def with_table_origins(self, sc_t0: float, ltt_t0: float) -> "OrbitsWrapJAX":
        """A shallow copy with the spacecraft and light-travel-time table origins ``sc_t0`` and
        ``ltt_t0``: it shares every table (no device copy), only the two static origins differ."""
        moved = copy(self)
        moved.sc_t0 = float(sc_t0)
        moved.ltt_t0 = float(ltt_t0)
        return moved

    # ---- index helpers ----
    def get_link_ind(self, link_code: int) -> int:
        return self._link_to_ind[int(link_code)]

    # ---- interpolation primitives ----
    @staticmethod
    def _window(t: jnp.ndarray, t0: float, dt: float, N: int) -> jnp.ndarray:
        """Index of the table interval holding ``t`` (``Orbits::get_window``), clipped."""
        return jnp.clip(((t - t0) / dt).astype(jnp.int32), 0, N - 2)

    @staticmethod
    def _interpolate(t, t0: float, dt: float, window, down, up) -> jnp.ndarray:
        """``(up - down) / dt * (t - (t0 + dt * window)) + down`` (``Orbits::interpolate``).

        The distance to the left node is taken from ``t`` directly; forming
        it as the fractional part of ``(t - t0) / dt`` loses the last bits
        of a large window index and moved positions by up to a millimetre
        against the C++.
        """
        dx = t - (t0 + dt * window)
        while dx.ndim < down.ndim:
            dx = dx[..., None]
        return ((up - down) / dt) * dx + down

    @classmethod
    def _linear_interp_scalar(cls, t: jnp.ndarray, t0: float, dt: float, N: int,
                              values: jnp.ndarray) -> jnp.ndarray:
        """Linear interpolation along axis 0 of ``values``.

        ``t`` is any shape ``S``; ``values`` is shape ``(N, ...)``. Returns
        shape ``S + values.shape[1:]``. Only the rows around ``t`` are read.

        Outside the table the window is clipped, so the first / last
        interval is extrapolated. The C++ returns zero there instead (and
        its callers zero the output); callers that can leave the table
        must mask (:meth:`in_sc_table`, :meth:`in_ltt_table`).
        """
        window = cls._window(t, t0, dt, N)
        return cls._interpolate(t, t0, dt, window, values[window], values[window + 1])

    def interp_pos(self, t: jnp.ndarray, sc_index) -> jnp.ndarray:
        """Position of the spacecraft with 0-based index ``sc_index`` at ``t``; ``t.shape + (3,)``.

        ``sc_index`` may be a traced integer (for ``vmap`` / ``scan`` over links or units).
        """
        window = self._window(t, self.sc_t0, self.sc_dt, self.sc_N)
        return self._interpolate(
            t, self.sc_t0, self.sc_dt, window, self.x[window, sc_index], self.x[window + 1, sc_index]
        )

    def interp_ltt(self, t: jnp.ndarray, link_index) -> jnp.ndarray:
        """Light travel time of the link with 0-based index ``link_index`` at ``t``; ``t.shape``.

        ``link_index`` may be a traced integer.
        """
        window = self._window(t, self.ltt_t0, self.ltt_dt, self.ltt_N)
        return self._interpolate(
            t, self.ltt_t0, self.ltt_dt, window,
            self.ltt[window, link_index], self.ltt[window + 1, link_index],
        )

    @staticmethod
    def _in_table(t: jnp.ndarray, t0: float, dt: float, N: int) -> jnp.ndarray:
        """``True`` where the C++ ``Orbits::get_window`` finds a window (it returns -1 elsewhere)."""
        window = jnp.trunc((t - t0) / dt)
        return (window >= 0) & (window < N)

    def in_sc_table(self, t: jnp.ndarray) -> jnp.ndarray:
        """``True`` where ``t`` is inside the spacecraft-position table (same shape as ``t``)."""
        return self._in_table(t, self.sc_t0, self.sc_dt, self.sc_N)

    def in_ltt_table(self, t: jnp.ndarray) -> jnp.ndarray:
        """``True`` where ``t`` is inside the light-travel-time table (same shape as ``t``)."""
        return self._in_table(t, self.ltt_t0, self.ltt_dt, self.ltt_N)

    def get_pos(self, t: jnp.ndarray, sc: int) -> jnp.ndarray:
        """Spacecraft position at time(s) ``t``. ``sc`` is 1-indexed.

        Returns array of shape ``t.shape + (3,)``.
        """
        return self.interp_pos(t, int(sc) - 1)

    def get_light_travel_time(self, t: jnp.ndarray, link_code: int) -> jnp.ndarray:
        """Light travel time along ``link_code`` at time(s) ``t``."""
        return self.interp_ltt(t, self.get_link_ind(link_code))

    def get_n(self, t: jnp.ndarray, link_code: int) -> jnp.ndarray:
        """Arm normal vector (3,) at time(s) ``t`` for ``link_code``."""
        li = self.get_link_ind(link_code)
        window = self._window(t, self.sc_t0, self.sc_dt, self.sc_N)
        return self._interpolate(
            t, self.sc_t0, self.sc_dt, window, self.n[window, li], self.n[window + 1, li]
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

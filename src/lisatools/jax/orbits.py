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

:class:`OrbitsWrapJAX` is the ``OrbitsWrap`` / ``Orbits`` slot of the
``lisatools_jax`` backend (:mod:`lisatools.jax.backend`) and the orbits
object the GBGPU / BBHx JAX code reads. ``NLINKS`` / ``NSC`` are the link
and spacecraft counts (6 and 3).
"""
from __future__ import annotations

from typing import Tuple

import jax
import jax.numpy as jnp
import numpy as np

from .configure import configure_jax, log_jax_devices

NLINKS = 6
NSC = 3


def _to_jnp(arr) -> jnp.ndarray:
    """Convert numpy/cupy arrays to jnp (through the host).

    ``cupy`` arrays go through ``cp.asnumpy`` first so we don't
    force a JAX dependency on cupy.

    Args:
        arr (array-like): numpy, cupy or array-like input.

    Returns:
        jnp.ndarray: The data as a JAX array (on JAX's default device).
    """
    try:
        import cupy as cp
        if isinstance(arr, cp.ndarray):
            arr = cp.asnumpy(arr)
    except (ImportError, ModuleNotFoundError):
        pass
    return jnp.asarray(np.asarray(arr))


@jax.tree_util.register_pytree_node_class
class OrbitsWrapJAX:
    """Pure-JAX analog of the C++ ``OrbitsWrap`` class.

    Takes the 13 positional arguments of the C++ ``OrbitsWrap``, in the order of
    :attr:`lisatools.detector.Orbits.pycppdetector_args`: ``(sc_t0, sc_dt, sc_N,
    ltt_t0, ltt_dt, ltt_N, n_flat, ltt_flat, x_flat, links, sc_r, sc_e,
    armlength)``. The float tables become ``jnp`` arrays (``n``: ``(sc_N, 6,
    3)``, ``ltt``: ``(ltt_N, 6)``, ``x``: ``(sc_N, 3, 3)``); the integer link
    tables stay numpy. All lookups are linear interpolation on the uniform
    grids, and zero outside of them, as in the C++ code.

    It is a pytree: hand it to a function under ``jax.jit`` as an argument. The
    tables are then not copied into the compiled function.

    Args:
        sc_t0: Start of the grid of the spacecraft positions and arm normals [s].
        sc_dt: Step of that grid [s].
        sc_N: Points of that grid.
        ltt_t0: Start of the light-travel-time grid [s].
        ltt_dt: Step of the light-travel-time grid [s].
        ltt_N: Points of the light-travel-time grid.
        n_flat (array-like): Flattened arm unit normals, ``sc_N * 6 * 3``.
        ltt_flat (array-like): Flattened light travel times [s], ``ltt_N * 6``.
        x_flat (array-like): Flattened spacecraft positions, ``sc_N * 3 * 3``.
        links (array-like): The 6 link codes, in table order.
        sc_r (array-like): Receiving spacecraft of each link.
        sc_e (array-like): Emitting spacecraft of each link.
        armlength: Nominal arm length [m].

    Example:
        .. code-block:: python

            from lisatools.jax.orbits import OrbitsWrapJAX

            wrap = OrbitsWrapJAX(*orbits.pycppdetector_args)
            pos1 = wrap.get_pos(t, 1)                          # (len(t), 3)
            ltt12 = wrap.get_light_travel_time(t, 12)          # (len(t),)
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
        configure_jax()
        log_jax_devices()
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

    # ---- pytree: the tables are the leaves, the rest is fixed for a compiled function ----
    _GRID = ("sc_t0", "sc_dt", "sc_N", "ltt_t0", "ltt_dt", "ltt_N", "armlength")
    _LINK_TABLES = ("links", "sc_r", "sc_e")

    def tree_flatten(self):
        """The three tables, and everything else as a hashable tuple."""
        fixed = tuple(getattr(self, name) for name in self._GRID)
        tables = tuple(tuple(getattr(self, name).tolist()) for name in self._LINK_TABLES)
        return (self.n, self.ltt, self.x), (fixed, tables)

    @classmethod
    def tree_unflatten(cls, aux, leaves):
        """Inverse of :meth:`tree_flatten`; the leaves may be anything that JAX puts there."""
        new = object.__new__(cls)
        new.n, new.ltt, new.x = leaves
        for name, value in zip(cls._GRID, aux[0]):
            setattr(new, name, value)
        for name, value in zip(cls._LINK_TABLES, aux[1]):
            setattr(new, name, np.array(value, dtype=np.int32))
        new._link_to_ind = {int(c): i for i, c in enumerate(new.links)}
        return new

    # ---- index helpers ----
    def get_link_ind(self, link_code: int) -> int:
        """Return the table index of ``link_code`` (e.g. ``12``); ``KeyError`` if unknown."""
        return self._link_to_ind[int(link_code)]

    # ---- interpolation primitives ----
    @staticmethod
    def _interp_columns(t, t0, dt, N, values, column):
        """Linear interpolation of ``values[:, column]``, where ``t`` and ``column`` broadcast.

        Outside of the grid the first or the last interval goes on.
        """
        x = (t - t0) / dt
        row = jnp.clip(jnp.floor(x).astype(jnp.int32), 0, N - 2)
        down, up = values[row, column], values[row + 1, column]
        part = (x - row).reshape(x.shape + (1,) * (down.ndim - x.ndim))
        return (up - down) * part + down

    @staticmethod
    def _linear_interp_scalar(t: jnp.ndarray, t0: float, dt: float, N: int,
                              values: jnp.ndarray) -> jnp.ndarray:
        """Linear interpolation along axis 0 of ``values``.

        Matches the C++ ``Orbits::interpolate`` (linear in a uniform grid)
        rather than the cubic-spline base path. The C++ wrapper uses the
        same linear path when ``linear_interp_setup=True`` was passed to
        ``configure()``; this class assumes that mode (nothing checks it).

        ``t`` is any shape ``S``; ``values`` is shape ``(N, ...)``. Returns
        shape ``S + values.shape[1:]``. Outside of the grid the first or the
        last interval goes on in a straight line, as in
        ``Orbits::get_pos_extended``.
        """
        x = (t - t0) / dt
        i0 = jnp.clip(jnp.floor(x).astype(jnp.int32), 0, N - 2)
        i1 = i0 + 1
        frac = x - i0.astype(x.dtype)
        # Broadcast frac to value shape.
        while frac.ndim < values[i0].ndim:
            frac = frac[..., None]
        return (1.0 - frac) * values[i0] + frac * values[i1]

    @staticmethod
    def _interp_or_zero(t, t0, dt, N, values):
        """:meth:`_linear_interp_scalar`, but zero for times outside of the grid."""
        out = OrbitsWrapJAX._linear_interp_scalar(t, t0, dt, N, values)
        inside = OrbitsWrapJAX._in_grid(t, t0, dt, N)
        return jnp.where(inside[(...,) + (None,) * (out.ndim - inside.ndim)], out, 0.0)

    @staticmethod
    def _in_grid(t, t0, dt, N):
        """Whether the rows ``t0 + i * dt`` go from before ``t`` to after it, as in ``Orbits::get_window``.

        A thousandth of a step more is allowed at both ends, for times that were rounded.
        """
        x = (t - t0) / dt
        return (x > -1e-3) & (x < N - 1 + 1e-3)

    def has(self, t: jnp.ndarray) -> jnp.ndarray:
        """Whether both tables, positions and light travel times, hold the time(s) ``t``."""
        return (self._in_grid(t, self.sc_t0, self.sc_dt, self.sc_N)
                & self._in_grid(t, self.ltt_t0, self.ltt_dt, self.ltt_N))

    def get_pos_extended(self, t: jnp.ndarray, sc: int) -> jnp.ndarray:
        """:meth:`get_pos`, but outside of the grid the first or last interval goes on."""
        return self._linear_interp_scalar(
            t, self.sc_t0, self.sc_dt, self.sc_N, self.x[:, int(sc) - 1, :]
        )

    def get_light_travel_time_extended(self, t: jnp.ndarray, link_code: int) -> jnp.ndarray:
        """:meth:`get_light_travel_time`, but outside of the grid the first or last interval goes on."""
        return self._linear_interp_scalar(
            t, self.ltt_t0, self.ltt_dt, self.ltt_N, self.ltt[:, self.get_link_ind(link_code)]
        )

    def get_pos(self, t: jnp.ndarray, sc: int) -> jnp.ndarray:
        """Spacecraft position at time(s) ``t``. ``sc`` is 1-indexed.

        Args:
            t: Times [s], any shape.
            sc: Spacecraft 1, 2 or 3.

        Returns:
            jnp.ndarray: Positions, shape ``t.shape + (3,)``, in the units of
            the input table.
        """
        sc_idx = int(sc) - 1
        return self._interp_or_zero(
            t, self.sc_t0, self.sc_dt, self.sc_N, self.x[:, sc_idx, :]
        )

    def get_light_travel_time(self, t: jnp.ndarray, link_code: int) -> jnp.ndarray:
        """Light travel time [s] along ``link_code`` at time(s) ``t``; shape ``t.shape``."""
        li = self.get_link_ind(link_code)
        return self._interp_or_zero(
            t, self.ltt_t0, self.ltt_dt, self.ltt_N, self.ltt[:, li]
        )

    def get_n(self, t: jnp.ndarray, link_code: int) -> jnp.ndarray:
        """Arm unit normal of ``link_code`` at time(s) ``t``; shape ``t.shape + (3,)``.

        Interpolated on the grid of the spacecraft positions.
        """
        li = self.get_link_ind(link_code)
        return self._interp_or_zero(
            t, self.sc_t0, self.sc_dt, self.sc_N, self.n[:, li, :]
        )

    # ---- many links or spacecraft at once; outside of the grid the first or last interval goes on ----
    def get_pos_of(self, t: jnp.ndarray, sc_ind: np.ndarray) -> jnp.ndarray:
        """Positions of spacecraft ``sc_ind + 1`` at ``t``, whose last axis runs along ``sc_ind``.

        Returns shape ``t.shape + (3,)``.
        """
        return self._interp_columns(t, self.sc_t0, self.sc_dt, self.sc_N, self.x, sc_ind)

    def get_light_travel_time_of(self, t: jnp.ndarray, link_ind: np.ndarray) -> jnp.ndarray:
        """Light travel times of the links with the table indices ``link_ind`` at ``t``.

        The last axis of ``t`` runs along ``link_ind``, or has the length 1.
        """
        return self._interp_columns(t, self.ltt_t0, self.ltt_dt, self.ltt_N, self.ltt, link_ind)

    # ---- bulk variants for jit/vmap convenience ----
    def get_pos_all(self, t: jnp.ndarray) -> jnp.ndarray:
        """Positions for all 3 spacecraft at ``t``. Shape ``t.shape + (3,3)``."""
        return self._interp_or_zero(
            t, self.sc_t0, self.sc_dt, self.sc_N, self.x
        )

    def get_ltt_all(self, t: jnp.ndarray) -> jnp.ndarray:
        """LTTs for all NLINKS arms at ``t``. Shape ``t.shape + (NLINKS,)``."""
        return self._interp_or_zero(
            t, self.ltt_t0, self.ltt_dt, self.ltt_N, self.ltt
        )

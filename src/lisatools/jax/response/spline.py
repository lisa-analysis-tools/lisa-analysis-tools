"""Cubic splines in JAX whose fit can be differentiated.

The splines that feed the TDI on the fly (amplitude and phase of a source against time) are
fitted on the C++ side by GPUBackendTools (``CubicSplineInterpolant``). Its JAX path
(:mod:`gpubackendtools.jax.cubic_spline`) evaluates in JAX but fits with scipy on the host, so a
derivative with respect to the fitted samples stops there. The fit here is a tridiagonal solve
in JAX: derivatives pass through it, and it runs on the device.

Same spline as the C++ one (not-a-knot ends, coefficients of ``y0 + c1 dx + c2 dx^2 + c3 dx^3``
about the left node of each interval, stored with one unused entry at the end so every array has
the length of ``x``). Candidate to move into :mod:`gpubackendtools.jax`.
"""

from __future__ import annotations

from typing import Tuple

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp


def fit_cubic_spline(x: jnp.ndarray, y: jnp.ndarray, *, length=None) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Fit one not-a-knot cubic spline.

    Args:
        x: Increasing nodes, shape ``(n,)`` with ``n >= 4``.
        y: Values at the nodes, shape ``(n,)``.
        length: Number of active leading knots on a padded grid (at least four).

    Returns:
        ``(c1, c2, c3)``, each ``(n,)``: the coefficients of interval ``i`` about ``x[i]``;
        the last entry of each is zero and unused. Use ``jax.vmap`` for several splines.
    """
    n = x.shape[0]
    if n < 4:
        raise ValueError(f"A not-a-knot cubic spline needs at least 4 nodes; got {n}.")
    last = n - 1 if length is None else length - 1
    dx = jnp.where(jnp.arange(n - 1) < last, jnp.diff(x), 1.0)
    slope = jnp.diff(y) / dx

    # Tridiagonal system for the first derivative at the nodes (the scipy.CubicSpline one).
    span_start = x[2] - x[0]
    span_end = x[last] - x[last - 2]
    zero = jnp.zeros(1, dtype=dx.dtype)
    lower = jnp.concatenate([zero, dx[1:], span_end[None]])
    diag = jnp.concatenate([dx[1:2], 2.0 * (dx[:-1] + dx[1:]), dx[-2:-1]])
    upper = jnp.concatenate([span_start[None], dx[:-1], zero])
    rhs_start = ((dx[0] + 2.0 * span_start) * dx[1] * slope[0] + dx[0] ** 2 * slope[1]) / span_start
    rhs_end = (
        dx[last-1] ** 2 * slope[last-2] + (2.0 * span_end + dx[last-1]) * dx[last-2] * slope[last-1]
    ) / span_end
    rhs = jnp.concatenate(
        [rhs_start[None], 3.0 * (dx[1:] * slope[:-1] + dx[:-1] * slope[1:]), rhs_end[None]]
    )
    if length is not None:
        # Impose the true not-a-knot endpoint, then decouple the padding as identity rows.
        used = jnp.arange(n) <= last
        lower = jnp.where(used, lower.at[last].set(span_end), 0.)
        diag = jnp.where(used, diag.at[last].set(dx[last-2]), 1.)
        upper = jnp.where(jnp.arange(n) < last, upper, 0.)
        rhs = jnp.where(used, rhs.at[last].set(rhs_end), 0.)
    deriv = jax.lax.linalg.tridiagonal_solve(lower, diag, upper, rhs[:, None])[:, 0]

    t = (deriv[:-1] + deriv[1:] - 2.0 * slope) / dx
    c1 = deriv[:-1]
    c2 = (slope - deriv[:-1]) / dx - t
    c3 = t / dx
    return tuple(jnp.concatenate([c, zero]) for c in (c1, c2, c3))


def eval_cubic_spline(
    x: jnp.ndarray,
    y: jnp.ndarray,
    c1: jnp.ndarray,
    c2: jnp.ndarray,
    c3: jnp.ndarray,
    x_new: jnp.ndarray,
) -> jnp.ndarray:
    """Evaluate one cubic spline (the expression of the C++ ``CubicSplineSegment::eval``).

    Args:
        x: Nodes ``(n,)``.
        y: Values at the nodes ``(n,)``.
        c1: Coefficients from :func:`fit_cubic_spline`, ``(n,)``.
        c2: Coefficients ``(n,)``.
        c3: Coefficients ``(n,)``.
        x_new: Points to evaluate at, any shape.

    Returns:
        Values at ``x_new``, same shape. Outside ``[x[0], x[-1]]`` the first / last interval is
        extrapolated (the C++ raises on the CPU and clamps the interval on the GPU).
    """
    n = x.shape[0]
    seg = jnp.clip(jnp.searchsorted(x, x_new, side="right") - 1, 0, n - 2)
    dx = x_new - x[seg]
    return y[seg] + c1[seg] * dx + c2[seg] * dx * dx + c3[seg] * dx * dx * dx


# ``spline_type`` of GPUBackendTools for nodes with no assumed spacing.
CUBIC_SPLINE_GENERAL_SPACING = 3


class CubicSplineJAX:
    """A batch of cubic splines fitted in JAX.

    Stands in for :class:`gpubackendtools.interpolate.CubicSplineInterpolant` where derivatives
    must pass through the fit: same storage (flat ``x``, ``y``, ``c1``, ``c2``, ``c3`` of length
    ``ninterps * length``) and the same ``cpp_class_args`` tuple, which the backend's
    ``CubicSplineWrap`` accepts.

    Args:
        x: Increasing nodes, shape ``(..., length)``.
        y: Values at the nodes, same shape. Each leading index is one spline.
    """

    def __init__(self, x, y):
        x = jnp.asarray(x)
        y = jnp.asarray(y)
        if x.shape != y.shape:
            raise ValueError(f"x and y must have the same shape; got {x.shape} and {y.shape}.")
        self.reshape_shape = x.shape
        self.length = int(x.shape[-1])
        self.ninterps = int(x.size // self.length)
        self.spline_type = CUBIC_SPLINE_GENERAL_SPACING
        x_rows = x.reshape(self.ninterps, self.length)
        y_rows = y.reshape(self.ninterps, self.length)
        c1, c2, c3 = jax.vmap(fit_cubic_spline)(x_rows, y_rows)
        self.x_flat = x_rows.reshape(-1)
        self.y_flat = y_rows.reshape(-1)
        self.c1_flat = c1.reshape(-1)
        self.c2_flat = c2.reshape(-1)
        self.c3_flat = c3.reshape(-1)

    @property
    def cpp_class_args(self) -> tuple:
        """Arguments of the backend ``CubicSplineWrap``."""
        return (
            self.x_flat, self.y_flat, self.c1_flat, self.c2_flat, self.c3_flat,
            self.ninterps, self.length, self.spline_type,
        )

    def __call__(self, x_new) -> jnp.ndarray:
        """Evaluate every spline at its own points.

        Args:
            x_new: Shape ``leading + (m,)`` with the leading shape of the fitted ``x``.

        Returns:
            Values, same shape as ``x_new``.
        """
        x_new = jnp.asarray(x_new)
        if x_new.shape[:-1] != self.reshape_shape[:-1]:
            raise ValueError(
                f"x_new has leading shape {x_new.shape[:-1]}; the splines have {self.reshape_shape[:-1]}."
            )
        rows = tuple(
            a.reshape(self.ninterps, self.length)
            for a in (self.x_flat, self.y_flat, self.c1_flat, self.c2_flat, self.c3_flat)
        )
        out = jax.vmap(eval_cubic_spline)(*rows, x_new.reshape(self.ninterps, -1))
        return out.reshape(x_new.shape)

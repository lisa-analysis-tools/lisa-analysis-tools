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
import jax.numpy as jnp


def fit_cubic_spline(x: jnp.ndarray, y: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Fit one not-a-knot cubic spline.

    Args:
        x: Increasing nodes, shape ``(n,)`` with ``n >= 4``.
        y: Values at the nodes, shape ``(n,)``.

    Returns:
        ``(c1, c2, c3)``, each ``(n,)``: the coefficients of interval ``i`` about ``x[i]``;
        the last entry of each is zero and unused. Use ``jax.vmap`` for several splines.
    """
    n = x.shape[0]
    if n < 4:
        raise ValueError(f"A not-a-knot cubic spline needs at least 4 nodes; got {n}.")
    dx = jnp.diff(x)
    slope = jnp.diff(y) / dx

    # Tridiagonal system for the first derivative at the nodes (the scipy.CubicSpline one).
    span_start = x[2] - x[0]
    span_end = x[-1] - x[-3]
    zero = jnp.zeros(1, dtype=dx.dtype)
    lower = jnp.concatenate([zero, dx[1:], span_end[None]])
    diag = jnp.concatenate([dx[1:2], 2.0 * (dx[:-1] + dx[1:]), dx[-2:-1]])
    upper = jnp.concatenate([span_start[None], dx[:-1], zero])
    rhs_start = ((dx[0] + 2.0 * span_start) * dx[1] * slope[0] + dx[0] ** 2 * slope[1]) / span_start
    rhs_end = (
        dx[-1] ** 2 * slope[-2] + (2.0 * span_end + dx[-1]) * dx[-2] * slope[-1]
    ) / span_end
    rhs = jnp.concatenate(
        [rhs_start[None], 3.0 * (dx[1:] * slope[:-1] + dx[:-1] * slope[1:]), rhs_end[None]]
    )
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

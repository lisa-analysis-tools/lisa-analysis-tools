"""DOP853 dense-output phase of a FEW trajectory on its integrator knots."""

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp


def fundamental_phases(coeff, k, s):
    """DOP853 dense output on selected intervals. coeff has shape (3,8,K-1)."""
    c = coeff[..., k]
    value = c[:, 7]
    for j in range(6, -1, -1):
        value = c[:, j] + (s if j % 2 == 0 else 1 - s) * value
    return value


def locate(t, knots, n):
    k = jnp.clip(jnp.searchsorted(knots, t, side="right") - 1, 0, n - 2)
    dx = t - knots[k]
    return k, dx, dx / (knots[k + 1] - knots[k])

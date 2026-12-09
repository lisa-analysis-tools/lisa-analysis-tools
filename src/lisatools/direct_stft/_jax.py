"""JAX sampling of ordered mode families on their original cubic knots."""

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp

from ..jax.array_exchange import device, owner
from ..utils.utility import get_array_module


def _interval(knots, component, t):
    """Right-search each component in place, including its leading repeated knots."""
    n = knots.shape[1]

    def bisect(_, bounds):
        lo, hi = bounds
        mid = (lo + hi) // 2
        advance = knots[component, mid] <= t
        return jnp.where(advance, mid, lo), jnp.where(advance, hi, mid)

    lo = jnp.zeros_like(component)
    hi = jnp.full_like(component, n - 1)
    lo, _ = jax.lax.fori_loop(0, (n - 1).bit_length(), bisect, (lo, hi))
    return lo


def _horner(coeffs, dx):
    y, a, b, c = jnp.moveaxis(coeffs, -1, 0)
    return y + dx * (a + dx * (b + dx * c))


@jax.jit
def _sample(knots, envelope, phase, members, conjugate, sums, family, times, het, start, stop):
    """One bounded query block. Accumulate in member-slot order from the supplied carry."""

    def add(slot, sums):
        member = members[family, slot]
        component = jnp.maximum(member, 0)
        first, last = knots[component, 0], knots[component, -1]
        inside = (times >= first) & (times <= last)
        t = jnp.clip(times, first, last)
        interval = _interval(knots, component, t)
        dx = t - knots[component, interval]
        c = _horner(envelope[component, :, interval], dx[:, None])
        c = jnp.where(inside[:, None], c, 0j)
        phi = _horner(phase[component, interval], dx)
        conj = conjugate[component]
        if het is not None:
            phi = jnp.where(conj, phi - het, phi + het)
        angle = jnp.where(conj, phi, -phi)
        cos, sin = jnp.cos(angle)[:, None], jnp.sin(angle)[:, None]
        imag = jnp.where(conj[:, None], -c.imag, c.imag)
        re = c.real * cos - imag * sin
        if sums.shape[0] == 1:
            terms = re[None]
        else:
            terms = jnp.stack((re, c.real * sin + imag * cos))
        return sums + jnp.where(member[None, :, None] >= 0, terms, 0.0)

    return jax.lax.fori_loop(start, stop, add, sums)


def prepare_family_track(knots, envelope, phase, members, conj):
    """Import the immovable tracks once per executor call and retain their device buffers."""
    xp = get_array_module(knots)
    fits = tuple(device(v) for v in (knots, envelope, phase, members, conj))

    def eval_tile(sums, family, times, het, start, stop):
        # Split into powers of two no larger than the requested tile. This bounds
        # XLA shape variants while preserving the executor's max_pairs limit.
        remaining = family.size
        target = None
        first = 0
        while remaining:
            count = 1 << (remaining.bit_length() - 1)
            rows = slice(first, first + count)
            offset = None if het is None else device(het[rows])
            block = _sample(
                *fits,
                device(sums[:, rows]),
                device(family[rows]),
                device(times[rows]),
                offset,
                start,
                stop,
            )
            if count == family.size:
                return owner(block, xp)
            if target is None:
                target = xp.empty_like(sums)
            target[:, rows] = owner(block, xp)
            first += count
            remaining -= count
        return sums if target is None else target

    return eval_tile

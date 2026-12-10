"""JAX projection of midpoint linear chirps onto the direct STFT frequency band.

The bounded endpoint decomposition and rational coefficients follow the native
STFTFresnel (domains.cu and lat_fresnel.hh). Keeping its oscillating and stationary
terms separate avoids a phase proportional to 1/fdot for nearly monochromatic tracks.
"""

from functools import partial
from math import factorial, pi
import sys

import jax
import jax.numpy as jnp

from ..array_exchange import device, owner


def _poly(x, coefficients):
    p = coefficients[0]
    for c in coefficients[1:]:
        p = p * x + c
    return p


_C = tuple(
    (-1) ** n * (pi / 2) ** (2 * n) / (factorial(2 * n) * (4 * n + 1)) for n in reversed(range(17))
)
_S = tuple(
    (-1) ** n * (pi / 2) ** (2 * n + 1) / (factorial(2 * n + 1) * (4 * n + 3))
    for n in reversed(range(17))
)


def _aux(x):
    """Auxiliary Fresnel functions and their derivatives for positive x >= 1.6."""
    v = 1.0 / (x * x)
    fn = _poly(
        v,
        (
            -2.8568630009945513,
            -12.714841072845186,
            9.9741235553347174,
            16.530235844406874,
            5.6393336781284269,
            0.99999998788975186,
        ),
    )
    fd = _poly(
        v,
        (
            -6.5764635236542199,
            -8.5850028996594485,
            11.683893414197762,
            16.834326314502963,
            5.6393317184256810,
            1.0,
        ),
    )
    gn = _poly(
        v,
        (
            3.217768405926547,
            11.588596586401721,
            -21.885461791121589,
            14.001161175318936,
            22.643028376343988,
            5.6691485084817055,
            0.99999994455231545,
        ),
    )
    gd = _poly(
        v,
        (
            19.504389595032652,
            -19.482374004004097,
            5.8164191581105191,
            22.588896377169348,
            24.16356411283747,
            5.6691386346869024,
            1.0,
        ),
    )
    w = v / pi
    w2 = w * w
    f_series = _poly(w2, (2027025, -10395, 105, -3, 1))
    g_series = w * _poly(w2, (34459425, -135135, 945, -15, 1))
    f = jnp.where(x < 8, fn / fd, f_series)
    g = jnp.where(x < 8, w * gn / gd, g_series)
    dg = jnp.where(x < 8, fn / fd - 1, -w2 * _poly(w2, (654729075, -2027025, 10395, -105, 3)))
    return f / (pi * x), g / (pi * x), -g, dg


def _interval(f, fdot, bin_f, midpoint, start, end, with_moment):
    root = jnp.sqrt(2 * jnp.abs(fdot))
    sign = jnp.sign(fdot)
    offset = f - bin_f
    zeta = offset / fdot

    def endpoint(t):
        tau = t - midpoint
        x = root * (tau + zeta)
        small = jnp.abs(x) <= 1.6
        u = jnp.clip(x, -1.6, 1.6)
        series = u * _poly(u**4, _C) + 1j * sign * u**3 * _poly(u**4, _S)
        fa, ga, df, dg = _aux(jnp.maximum(jnp.abs(x), 1.6))
        aux = ga + 1j * sign * fa
        psi = pi * fdot * tau * tau + 2 * pi * offset * tau
        rotation = jnp.exp(1j * psi)
        outer_sign = jnp.where(small, 0.0, jnp.sign(x))
        oscillating = -outer_sign * rotation * aux
        moment = 0.0
        if with_moment:
            moment = jnp.where(
                small,
                0.0,
                rotation
                * (1j * root / (2 * pi * fdot) * (dg + 1j * sign * df) - outer_sign * tau * aux),
            )
        return oscillating, jnp.where(small, series, 0j), outer_sign, small, moment, psi

    right, s1, w1, small1, m1, psi1 = endpoint(end)
    left, s0, w0, small0, m0, psi0 = endpoint(start)
    bounded = small1 | small0 | (w0 != w1)
    z = jnp.where(bounded, zeta, 0.0)
    flat = s1 - s0 + 0.5 * (w1 - w0) * (1.0 + 1j * sign)
    kernel = (right - left) + jnp.exp(-1j * pi * fdot * z * z) * flat
    origin = jnp.exp(-2j * pi * bin_f * midpoint) / root
    value = origin * kernel
    moment = jnp.zeros_like(value)
    if with_moment:
        half = 0.5 * (psi1 - psi0)
        difference = 2j * jnp.sin(half) * jnp.exp(1j * (psi0 + half))
        moment = origin * jnp.where(
            bounded, root / (2j * pi * fdot) * difference - z * kernel, m1 - m0
        )

    half_length = (end - start) / 2
    tau_mid = (start - midpoint) + half_length
    linear = 2 * pi * half_length * (offset + fdot * tau_mid)
    quadratic = pi * fdot * half_length**2
    slow = jnp.abs(linear) + jnp.abs(quadratic) <= 0.125

    def short_interval(_):
        # Integral on [-1,1] with the same four symmetric node pairs as the native kernel.
        avg, odd = 0.0, 0.0
        for x, w in (
            (0.1834346424956498, 0.3626837833783620),
            (0.5255324099163290, 0.3137066458778873),
            (0.7966664774136267, 0.2223810344533745),
            (0.9602898564975363, 0.1012285362903763),
        ):
            pair = w * jnp.exp(1j * quadratic * x * x)
            avg = avg + jnp.cos(linear * x) * pair
            if with_moment:
                odd = odd + 1j * x * jnp.sin(linear * x) * pair
        phase = pi * fdot * tau_mid * tau_mid + 2 * pi * offset * tau_mid
        normal = (2 * half_length) * jnp.exp(1j * phase) * jnp.exp(-2j * pi * bin_f * midpoint)
        m = (
            jnp.where(slow, normal * (tau_mid * avg + half_length * odd), moment)
            if with_moment
            else moment
        )
        return jnp.where(slow, normal * avg, value), m

    return jax.lax.cond(jnp.any(slow), short_interval, lambda _: (value, moment), None)


def _window(f, fdot, bin_f, duration, span, alpha, slope, signed_amp=None):
    midpoint = duration / 2

    def integral(freq, start, end):
        value, moment = _interval(f, fdot, freq, midpoint, start, end, slope is not None)
        if signed_amp is not None:
            return signed_amp * value + slope * moment
        return value if slope is None else value + slope * moment

    whole = integral(bin_f, 0.0, span)
    if alpha == 0:
        return whole
    ramp = alpha * span / 2
    shift = 0.5 / ramp
    rotate = jnp.exp(-2j * pi * shift * span)
    dc = integral(bin_f, 0.0, ramp) + integral(bin_f, span - ramp, span)
    side = (
        integral(bin_f - shift, 0.0, ramp)
        + integral(bin_f + shift, 0.0, ramp)
        + rotate * integral(bin_f - shift, span - ramp, span)
        + rotate.conj() * integral(bin_f + shift, span - ramp, span)
    )
    return whole - 0.5 * dc - 0.25 * side


@partial(jax.jit, static_argnames=("duration", "span", "alpha", "band", "absolute_derivative"))
def _sum(
    out,
    rows,
    widths,
    amps,
    phases,
    freqs,
    fdots,
    slopes,
    bin_spacing,
    fmin,
    first_bin,
    scale,
    *,
    duration,
    span,
    alpha,
    band,
    absolute_derivative=False,
):
    _, nch, nt, nf = out.shape
    channels = jnp.arange(nch)[:, None, None]
    segments = jnp.arange(nt)[None, :, None]

    def add(i, result):
        a, p, f, d = (field[i, ..., None] for field in (amps, phases, freqs, fdots))
        slopes_i = None if slopes is None else slopes[i, ..., None]
        finite = jnp.isfinite(a) & jnp.isfinite(p) & jnp.isfinite(f) & jnp.isfinite(d)
        if absolute_derivative:
            finite &= (a != 0) | (slopes_i != 0)
        else:
            finite &= a != 0
            p = jnp.where(a < 0, p + pi, p)
        p, d = jnp.where(f < 0, -p, p), jnp.where(f < 0, -d, d)
        d = jnp.where(jnp.abs(d) < 1e-22, jnp.where(d < 0, -1e-22, 1e-22), d)
        f = jnp.abs(f)
        # A run-time divisor preserves binary64 division at a half-bin tie. With a
        # static day length XLA can multiply by a reciprocal and pick the next bin.
        centre = (f - fmin) / bin_spacing
        width = widths[i, None, :, None]
        nearest = jnp.floor(centre + 0.5) - first_bin
        active = finite & (width >= 0) & (nearest + width >= 0) & (nearest - width < nf)
        c = jnp.where(active, nearest, 0.0).astype(jnp.int64)
        bins = jnp.maximum(0, c - width) + jnp.arange(band)
        valid = active & (bins <= c + width) & (bins < nf)
        pixel = _window(
            f, d, fmin + (bins + first_bin) * bin_spacing, duration, span, alpha, slopes_i,
            signed_amp=a if absolute_derivative else None,
        )
        weight = scale if absolute_derivative else scale * jnp.abs(a)
        value = weight * jnp.exp(1j * p) * pixel
        return result.at[rows[i], channels, segments, jnp.where(valid, bins, nf)].add(
            jnp.where(valid, value, 0j), mode="drop"
        )

    return jax.lax.fori_loop(0, amps.shape[0], add, out)


def add_tracks(acc, out, rows, widths, amp, phase, f, fdot, slopes, scale, *, absolute_derivative=False):
    """Use one static band bucket, with a unique destination per live channel/segment/bin."""
    duration = acc.window_length
    span = duration
    if acc.window_alpha and acc.window_samples:
        span = (acc.window_samples - 1) * (duration / acc.window_samples)
    wanted = max(1, 2 * int(widths.max()) + 1)
    band = min(out.shape[-1], 1 << (wanted - 1).bit_length())
    offset = round(acc.f_min / acc.df)
    aligned = abs(acc.f_min - offset * acc.df) <= 2 * sys.float_info.epsilon * abs(acc.f_min)
    result = _sum(
        *(device(v) for v in (out, rows, widths, amp, phase, f, fdot)),
        device(slopes) if slopes.size else None,
        acc.df,
        0.0 if aligned else acc.f_min,
        float(offset) if aligned else 0.0,
        scale,
        duration=duration,
        span=span,
        alpha=acc.window_alpha,
        band=band,
        absolute_derivative=absolute_derivative,
    )
    out[...] = owner(result, acc.xp)
    return out

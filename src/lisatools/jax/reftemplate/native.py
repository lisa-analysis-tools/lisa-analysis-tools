"""Segment-wise Hermite correction on the two native detector clocks."""

from functools import partial
from typing import NamedTuple

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np

from ...sources.bbh.native_heterodyne import (
    NativeHermiteTemplate,
    _CELL_PHASE_LIMIT,
    _Unusable,
)
from ..array_exchange import device, owner
from ._arrays import bucket
from .corrections import transform


class _Fit(NamedTuple):
    knots: jax.Array
    n: int
    times: jax.Array
    first: int
    stop: int
    env: tuple
    phase: tuple


def _pack(row):
    xp = row.xp
    env = tuple(bucket(a[:, : row.nch] + 1j * a[:, row.nch :], xp) for a in row.env)
    return _Fit(
        bucket(row.x, xp, np.inf),
        row.x.size,
        bucket(row.times, xp),
        row.first,
        row.stop,
        env,
        tuple(bucket(a, xp) for a in row.phase),
    )


def _interval(fit, t, side="right"):
    return jnp.clip(jnp.searchsorted(fit.knots, t, side=side) - 1, 0, fit.n - 2)


@jax.custom_jvp
def _rounded(x):
    """Materialize an IEEE binary64 intermediate before a subsequent add/subtract."""
    # LLVM can contract across XLA's optimization_barrier during CPU lowering.
    # An adjacent-float round trip needs the actual rounded operand and
    # restores every finite value, including signed zeros and subnormals.
    return jnp.nextafter(jnp.nextafter(x, 0.0), x)


@_rounded.defjvp
def _rounded_jvp(primals, tangents):
    return _rounded(primals[0]), tangents[0]


def _poly(coeff, m, index, dx, *, phase=False):
    y, a, b, c = (v[m][..., index] for v in coeff)
    if phase:
        # NumPy rounds each array product before the next sum. Contracting
        # a multiply-add can change the strict phase guard by one spacing.
        slope = a + _rounded((2 * b) * dx) + _rounded((3 * c) * dx**2)
    else:
        slope = a + 2 * b * dx + 3 * c * dx**2
    return y + a * dx + b * dx**2 + c * dx**3, slope


def _endpoint(fit, m, index, t):
    dx = t - fit.knots[index]
    env, deriv = _poly(fit.env, m, index, dx)
    phase, rate = _poly(fit.phase, m, index, dx, phase=True)
    return env, deriv, phase, rate


def _direct(fit, m, t):
    index = _interval(fit, t)
    env, _, phi, _ = _endpoint(fit, m, index, t)
    return (env * jnp.exp(-1j * phi)).real


class _Patch(NamedTuple):
    first: int
    stop: int
    xyz: jax.Array


def _pack_patch(row):
    if row.merger is None:
        return _Patch(0, 0, jnp.zeros((row.nch, 1), dtype=jnp.float64))
    patch = row.merger
    return _Patch(patch.first, patch.stop, bucket(patch.xyz, row.xp))


def _merger_series(fit, patch, indices, detector_time):
    """Sample fitted modes, then overwrite the portion covered by the finite receiver."""
    i = jnp.clip(indices - fit.first, 0, fit.stop - fit.first - 1)
    live = (indices >= fit.first) & (indices < fit.stop)
    times = fit.times[i]
    signal = jax.lax.fori_loop(
        0, fit.env[0].shape[0], lambda m, total: total + _direct(fit, m, times),
        jnp.zeros((patch.xyz.shape[0], indices.size), dtype=jnp.float64),
    )
    inside = (indices >= patch.first) & (indices < patch.stop)
    values = patch.xyz[:, jnp.clip(indices - patch.first, 0, patch.xyz.shape[-1] - 1)]
    return (jnp.where(inside, values, jnp.where(live, signal, 0.0)),
            jnp.where(inside, detector_time, jnp.where(live, times, jnp.nan)))


def _cells(ref, prop, times):
    # A sample's interval in the knot union is the intersection of its two
    # native intervals. At the final common knot take the left interval of BOTH fits.
    end = jnp.minimum(ref.knots[ref.n - 1], prop.knots[prop.n - 1])

    def interval(fit):
        return jnp.where(times >= end, _interval(fit, times, "left"), _interval(fit, times))

    ir, ip = interval(ref), interval(prop)
    lo = jnp.maximum(ref.knots[ir], prop.knots[ip])
    hi = jnp.minimum(ref.knots[ir + 1], prop.knots[ip + 1])
    width = hi - lo
    sub = jnp.clip(jnp.floor(4 * ((times - lo) / width)), 0, 3)
    left = lo + width * (sub / 4)
    right = jnp.where(sub == 3, hi, lo + width * ((sub + 1) / 4))
    collapsed = right <= left
    left, right = jnp.where(collapsed, lo, left), jnp.where(collapsed, hi, right)
    return left, right, (times - left) / (right - left)


def _shared(ref, prop, mode, left, right, u, phasor):
    ir, ip = _interval(ref, left), _interval(prop, left)

    def residual(t):
        cr, dr, pr, vr = _endpoint(ref, mode, ir, t)
        cp, dp, pp, vp = _endpoint(prop, mode, ip, t)
        rate = vp - vr
        rotation = jnp.exp(-1j * (pp - pr))
        return cp * rotation - cr, (dp - 1j * rate * cp) * rotation - dr, rate

    z0, d0, rate0 = residual(left)
    z1, d1, rate1 = residual(right)
    width = right - left
    cubic = prop.phase[3][mode, ip] - ref.phase[3][mode, ir]
    middle = (rate0 + rate1 - _rounded((3 * cubic) * width**2)) / 2
    bound = width * jnp.maximum(jnp.maximum(abs(rate0), abs(rate1)), abs(middle))
    change = z1 - z0
    d0, d1 = width * d0, width * d1
    a, b = d0 + d1 - 2 * change, 3 * change - 2 * d0 - d1
    return ((((a * u + b) * u + d0) * u + z0) * phasor).real, bound


@partial(jax.jit, static_argnames=("bin_lo", "nf", "thinned"))
def native_delta(ref, prop, edge, phase_cache, h0, starts, window, dt, bin_lo, nf, thinned,
                 patches=None, t0=0.0):
    """Pure fixed-bucket kernel. Mode and segment loops bound temporary storage."""
    offsets = jnp.arange(window.size)
    has_common_knots = jnp.maximum(ref.knots[0], prop.knots[0]) < jnp.minimum(
        ref.knots[ref.n - 1], prop.knots[prop.n - 1]
    )

    def segment(inputs):
        start, reference_pixels = inputs
        indices = start + offsets
        ri, pi = indices - ref.first, indices - prop.first
        use_ref = (ri >= 0) & (indices < ref.stop)
        use_prop = (pi >= 0) & (indices < prop.stop)
        ri = jnp.clip(ri, 0, ref.stop - ref.first - 1)
        pi = jnp.clip(pi, 0, prop.stop - prop.first - 1)
        rt, pt = ref.times[ri], prop.times[pi]
        common = use_ref & use_prop & (rt == pt) & has_common_knots
        left, right, u = _cells(ref, prop, rt)
        valid = jnp.all(~common | ((u >= 0) & (u <= 1)))
        xyz = jnp.zeros((reference_pixels.shape[0], window.size), jnp.float64)

        def mode(m, carry):
            signal, peak, count = carry
            phasor = phase_cache[m, ri]
            ref_env, _, _, _ = _endpoint(ref, m, _interval(ref, rt), rt)
            ref_direct = (ref_env * phasor).real
            prop_direct = _direct(prop, m, pt)
            edge_direct = _direct(edge, m, edge.times[ri]) if thinned else ref_direct
            signal -= jnp.where(use_ref & ~common, edge_direct, 0.0)
            signal += jnp.where(use_prop & ~common, prop_direct, 0.0)
            interp, bound = _shared(ref, prop, m, left, right, u, phasor)
            guarded = bound > _CELL_PHASE_LIMIT
            shared = jnp.where(guarded, prop_direct - ref_direct, interp)
            signal += jnp.where(common, shared, 0.0)
            return (
                signal,
                jnp.maximum(peak, jnp.max(jnp.where(common, bound, 0.0))),
                count + jnp.sum(common & guarded),
            )

        def compute(_):
            series, drift, count = jax.lax.fori_loop(0, ref.env[0].shape[0], mode, (xyz, 0.0, 0))
            return transform(series, window, dt, bin_lo, nf), drift, count, valid

        def empty(_):
            # For thinned grids an empty proposal segment cancels the exact h0 pixels.
            cancel = thinned & jnp.any(use_ref)
            return jnp.where(cancel, -reference_pixels, 0j), 0.0, jnp.int64(0), True

        active = jnp.any(use_prop) | (jnp.any(use_ref) & (not thinned))
        def ordinary(_):
            return jax.lax.cond(active, compute, empty, None)

        if patches is None:
            return ordinary(None)

        ref_patch, prop_patch, edge_patch = patches

        def merger(_):
            clock = t0 + indices * dt
            rxyz, rclock = _merger_series(ref, ref_patch, indices, clock)
            pxyz, pclock = _merger_series(prop, prop_patch, indices, clock)
            if thinned:
                full, _ = _merger_series(edge, edge_patch, indices, clock)
                rxyz = jnp.where(jnp.isfinite(rclock) & (rclock != pclock), full, rxyz)
            delta = transform(pxyz - rxyz, window, dt, bin_lo, nf)
            if thinned:
                delta = jnp.where(jnp.isfinite(pclock).any(), delta, -reference_pixels)
            return delta, 0.0, jnp.int64(0), True

        def touches(patch):
            return (patch.stop > start) & (patch.first < start + window.size) & (patch.stop > patch.first)

        return jax.lax.cond(touches(ref_patch) | touches(prop_patch), merger, ordinary, None)

    pixels, peak, count, valid = jax.lax.map(segment, (starts, h0.swapaxes(0, 1)))
    return pixels.swapaxes(0, 1), peak.max(), count.sum(), valid.all()


class JaxNativeHermiteTemplate(NativeHermiteTemplate):
    """Reuse the production mode/support validation, external generator and fallback."""

    def set_reference(self, *params, **kwargs):
        self._packed = None
        self._reference_patches = None
        super().set_reference(*params, **kwargs)
        try:
            ref, cache, (h0, *_) = self._reference
            packed = _pack(ref)
            edge = packed if ref.full_reference is None else _pack(ref.full_reference[0])
            self._packed = packed, edge, bucket(cache, self.xp), device(h0[0])
            if getattr(self.waveform, "merger_response", "onfly") == "production":
                ref_patch = _pack_patch(ref)
                edge_patch = ref_patch if ref.full_reference is None else _pack_patch(ref.full_reference[0])
                self._reference_patches = ref_patch, edge_patch
        except Exception:
            self._clear_reference()
            raise

    def _correct(self, params, kwargs):
        ref, _, (h0, *extras) = self._reference
        prop = self._row(params, kwargs)
        if ref.mode_ids != prop.mode_ids or ref.nch != prop.nch:
            raise _Unusable("components")
        if min(ref.stop, prop.stop) <= max(ref.first, prop.first):
            raise _Unusable("span")
        packed, edge, cache, pixels = self._packed
        grid = self.grid
        patches = None
        if ref.merger is not None or prop.merger is not None:
            ref_patch, edge_patch = self._reference_patches
            patches = ref_patch, _pack_patch(prop), edge_patch
        delta, peak, count, valid = native_delta(
            packed,
            _pack(prop),
            edge,
            cache,
            pixels,
            device(grid.start),
            device(grid.window),
            grid.dt,
            grid.bin_lo,
            grid.num_freqs,
            ref.full_reference is not None,
            patches, grid.t0,
        )
        if not bool(valid):
            raise _Unusable("tracks")
        h = pixels + delta
        if not bool(jnp.isfinite(peak) & jnp.isfinite(h).all()):
            raise _Unusable("not finite")
        return (owner(h[None], self.xp), *(v.copy() for v in extras)), float(peak), int(count)

"""NumPy/CuPy implementation of the MBHB native-knot Hermite correction.

The native response gives an anchored complex envelope c and a real carrier phi
per mode. On common support interpolate c_p exp(-i (phi_p - phi_r)) - c_r
using its value and derivative at both ends of each subinterval. Remodulation
uses the reference carrier cached on its own detector-time sampling lattice.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
from functools import cached_property

import numpy as np

from ...response.tdionfly import waveform_stream as _waveform_stream
from ...reftemplate._native import resolve_kernel
from ...utils.utility import asnumpy, cp, is_jax_module

_CELL_PHASE_LIMIT = 0.6  # radians


class _Unusable(ValueError):
    """Reason a row needs the waveform's exact fallback."""


@contextmanager
def _finish_reads_on_error(xp):
    """Keep borrowed row/reference storage alive when a consuming call unwinds early."""
    try:
        yield
    except BaseException:
        if xp is not np:
            xp.cuda.get_current_stream().synchronize()
        raise


class _DeviceProjection:
    """Own the buffers of one asynchronous launch until the next blocking guard readback."""

    def __init__(self, binding):
        self.binding = binding
        self.buffers = ()

    def __call__(self, *buffers):
        # A blocking read in _shared_signal follows the preceding launch and precedes
        # this one. The row owns this object through its final finite check.
        self.buffers = buffers
        self.binding(*buffers)


def _resident(array, xp):
    """Require the waveform's actual storage, without an implicit device transfer."""
    if not isinstance(array, xp.ndarray):
        raise ValueError(f"native_hermite requires {xp.__name__} waveform arrays")
    if xp is not np and array.device.id != xp.cuda.runtime.getDevice():
        raise ValueError("native_hermite needs the waveform's owning CUDA device to be current")
    return array


class _Row:
    # On a thinned reference only: original native fit and full placed reference pixels.
    full_reference = None
    evaluate_signal = None

    def __init__(self, waveform, grid, params, kwargs):
        from ...domains import td_grid_offset

        self.xp = xp = waveform.xp
        self.merger = None
        if getattr(waveform, "merger_response", "onfly") == "production":
            tracks, self.merger = waveform._production_tracks(params, kwargs)
        else:
            tracks = waveform.build_tdi_tracks(
                *params, evaluation_times=None, fill_splines=True, **kwargs
            )
        out = tracks.output
        nodes = _resident(tracks.eval_times, xp)
        knots = _resident(out.x, xp)
        if tracks.num_binaries != 1:
            raise ValueError("native_hermite needs one binary per native spline fit")
        if (
            nodes.ndim != 2
            or not nodes.size
            or nodes.shape[0] != tracks.num_modes
            or knots.dtype != np.float64
            or knots.shape != (tracks.num_modes, nodes.shape[-1] + 2)
        ):
            raise _Unusable("tracks")
        # All comparisons run next to the arrays. Only the validity flag crosses to Python.
        valid = (
            (knots == knots[0]).all()
            & (knots[:, 1:-1] == nodes).all()
            & (knots[:, 0] == nodes[:, 0] - grid.dt).all()
            & (knots[:, -1] == nodes[:, -1] + grid.dt).all()
            & xp.isfinite(knots[0]).all()
            & (xp.diff(knots[0]) > 0).all()
        )
        if not valid:
            raise _Unusable("tracks")
        self.x = xp.ascontiguousarray(knots[0])
        self.modes = tracks.num_modes
        model = waveform.waveform
        ell = np.concatenate((asnumpy(model.ells), asnumpy(model.negative_ls)))
        m = asnumpy(waveform.mode_m)
        if ell.shape != (self.modes,) or m.shape != ell.shape:
            raise _Unusable("components")
        self.mode_ids = tuple(zip(ell.tolist(), m.tolist()))

        env, phase = out.tdi_envelope_spl, out.phase_ref_spl
        self.nch = out.tdi_amp.shape[1]
        if (
            env.degree != 3
            or phase.degree != 3
            or env.y.shape != (self.modes, 2 * self.nch, self.x.size)
            or phase.y.shape != knots.shape
        ):
            raise _Unusable("tracks")
        self.env = self._coefficients(env, xp)
        self.phase = self._coefficients(phase, xp)
        if not (
            (_resident(env.x, xp) == self.x).all()
            & (_resident(phase.x, xp) == self.x).all()
            & (self.env[0][..., 0] == 0).all()
            & (self.env[0][..., -1] == 0).all()
        ):
            raise _Unusable("tracks")

        lattice = _resident(waveform.get_dense_times(nodes[:1])[0], xp)
        first = td_grid_offset(lattice[0], grid.t0, grid.dt)
        end = int(grid.start[-1]) + grid.nperseg
        lower, upper = self.x[0], self.x[-1]
        support = getattr(out, "sample_support", None)
        if support is not None:
            # One uniform production clock per binary, shared by all its modes.
            lower = xp.maximum(lower, support[0, 0])
            upper = xp.minimum(upper, support[0, 1])
        lo = max(0, -first, int(xp.searchsorted(lattice, lower)))
        hi = min(end - first, int(xp.searchsorted(lattice, upper, side="right")))
        self.first = first + lo
        self.times = lattice[lo : max(lo, hi)].copy()
        self.stop = self.first + len(self.times)

    @staticmethod
    def _coefficients(spline, xp):
        fields = tuple(_resident(getattr(spline, key), xp) for key in ("y", "c1", "c2", "c3"))
        if any(a.dtype != np.float64 or a.shape != fields[0].shape for a in fields):
            raise _Unusable("tracks")
        # c1..c3 have an unused slot after the last interval.
        finite = xp.isfinite(fields[0]).all()
        for field in fields[1:]:
            finite = finite & xp.isfinite(field[..., :-1]).all()
        if not finite:
            raise _Unusable("not finite")
        return fields

    def inside(self, indices):
        return (indices >= self.first) & (indices < self.stop)

    @cached_property
    def packed_cubics(self):
        """One coefficient block per mode, shared by the endpoint and exact-sample kernels."""
        fields = [self.xp.concatenate((e, p[:, None, :]), axis=1)
                  for e, p in zip(self.env, self.phase, strict=True)]
        return self.xp.ascontiguousarray(self.xp.stack(fields, axis=1))


def _interval(x, t, xp):
    return xp.clip(xp.searchsorted(x, t, side="right") - 1, 0, len(x) - 2)


def _poly(coefficients, mode, idx, dx, slope=False):
    """Evaluate GBT's y + c1 dx + c2 dx² + c3 dx³ in its evaluation order."""
    y, a, b, c = (field[mode][..., idx] for field in coefficients)
    value = y + a * dx + b * dx**2 + c * dx**3
    if slope:
        return value, a + 2 * b * dx + 3 * c * dx**2
    return value


def _complex(stacked):
    nch = len(stacked) // 2
    return stacked[:nch] + 1j * stacked[nch:]


def _signal(row, mode, indices, cache=None):
    """Sample one fitted mode on this row's detector clock."""
    local = indices - row.first
    if row.evaluate_signal is not None:
        result = row.xp.empty((row.nch, indices.size), dtype=row.xp.float64)
        row.evaluate_signal(result, row.x, row.packed_cubics[mode], row.times,
                            local, None if cache is None else cache[mode])
        return result
    times = row.times[local]
    idx = _interval(row.x, times, row.xp)
    dx = times - row.x[idx]
    env = _complex(_poly(row.env, mode, idx, dx))
    carrier = (
        cache[mode, local]
        if cache is not None
        else row.xp.exp(-1j * _poly(row.phase, mode, idx, dx))
    )
    return (env * carrier).real


def _phase_cache(ref, chunk):
    xp = ref.xp
    result = xp.empty((ref.modes, len(ref.times)), np.complex128)
    for begin in range(0, len(ref.times), chunk):
        part = slice(begin, begin + chunk)
        times = ref.times[part]
        idx = _interval(ref.x, times, xp)
        dx = times - ref.x[idx]
        for mode in range(ref.modes):
            result[mode, part] = xp.exp(-1j * _poly(ref.phase, mode, idx, dx))
    return result


def _cells(breaks, times, xp):
    """Four subdivisions per union interval. Only construct cells containing a sample."""
    seg = _interval(breaks, times, xp)
    lo, hi = breaks[seg], breaks[seg + 1]
    sub = xp.floor(4 * ((times - lo) / (hi - lo))).astype(np.int64).clip(0, 3)
    ids, gather = xp.unique(4 * seg + sub, return_inverse=True)
    seg, sub = ids // 4, ids % 4
    lo, hi = breaks[seg], breaks[seg + 1]
    left = lo + (hi - lo) * (sub / 4)
    right = xp.where(sub == 3, hi, lo + (hi - lo) * ((sub + 1) / 4))
    # Adjacent representable native knots can leave no representable quarter.
    # In that cell a sample is at an endpoint of the parent polynomial.
    collapsed = right <= left
    left, right = xp.where(collapsed, lo, left), xp.where(collapsed, hi, right)
    u = (times - left[gather]) / (right - left)[gather]
    if ((u < 0) | (u > 1)).any():
        raise _Unusable("tracks")
    return left, right, gather, u


def _endpoint(row, mode, idx, t):
    dx = t - row.x[idx]
    c, dc = _poly(row.env, mode, idx, dx, slope=True)
    phi, rate = _poly(row.phase, mode, idx, dx, slope=True)
    return _complex(c), _complex(dc), phi, rate


def _phase_bound(width, rate0, rate1, cubic, xp=np):
    """Bound the total phase variation on a subcell of two native cubic pieces.

    In normalized time the relative phase rate is a quadratic Bézier curve.
    Its endpoint controls are rate0 and rate1, and its quadratic coefficient
    is 3 * cubic * width². Its range lies in the hull of its three controls.
    """
    middle = (rate0 + rate1 - 3 * cubic * width**2) / 2
    return width * xp.maximum(xp.maximum(abs(rate0), abs(rate1)), abs(middle))


def _project(xp, project, a, b, d0, z0, cell, u, phasor):
    """Project interpolated samples only. The optional in-place binding takes C-order arrays."""
    if project is None or a.shape[1] - 1 > np.iinfo(np.int32).max:
        dz = ((a[:, cell] * u + b[:, cell]) * u + d0[:, cell]) * u + z0[:, cell]
        return (dz * phasor).real
    result = xp.empty((a.shape[0], u.size), dtype=np.float64)
    project(
        result,
        *(xp.ascontiguousarray(v, dtype=np.complex128) for v in (a, b, d0, z0)),
        xp.ascontiguousarray(cell, dtype=np.int32),
        xp.ascontiguousarray(u, dtype=np.float64),
        xp.ascontiguousarray(phasor, dtype=np.complex128),
    )
    return result


def _hermite_cells(ref, prop, mode, left, right, ir, ip):
    xp = ref.xp
    if prop.prepare_cells is not None:
        out = xp.empty((4, ref.nch, len(left)), dtype=xp.complex128)
        bound = xp.empty(left.shape, dtype=xp.float64)
        prop.prepare_cells(out, bound, ref.x, ref.packed_cubics[mode], ir,
                           prop.x, prop.packed_cubics[mode], ip, left, right)
        return out, bound

    def residual(t):
        cr, dr, pr, vr = _endpoint(ref, mode, ir, t)
        cp, dp, pp, vp = _endpoint(prop, mode, ip, t)
        rotation = xp.exp(-1j * (pp - pr))
        rate = vp - vr
        return cp * rotation - cr, (dp - 1j * rate * cp) * rotation - dr, rate

    # ir and ip belong to this cell for *both* ends (one-sided derivatives).
    z0, d0, rate0 = residual(left)
    z1, d1, rate1 = residual(right)
    width = right - left
    cubic = prop.phase[3][mode, ip] - ref.phase[3][mode, ir]
    bound = _phase_bound(width, rate0, rate1, cubic, xp)
    d0, d1 = d0 * width, d1 * width
    change = z1 - z0
    return (d0 + d1 - 2 * change, 3 * change - 2 * d0 - d1, d0, z0), bound


def _shared_signal(ref, prop, mode, left, right, ir, ip, gather, u, indices, cache, project):
    xp = ref.xp
    (a, b, d0, z0), bound = _hermite_cells(ref, prop, mode, left, right, ir, ip)
    exact = (bound > _CELL_PHASE_LIMIT)[gather]
    # This blocking read on the launch stream also retires any preceding projection.
    peak, count = asnumpy(xp.stack((bound.max(), exact.sum())))
    if not np.isfinite(peak):
        raise _Unusable("not finite")
    count = int(count)
    if count:
        guarded = xp.flatnonzero(exact) if count < len(indices) else slice(None)
        ix = indices[guarded]
        direct = _signal(prop, mode, ix) - _signal(ref, mode, ix, cache)
        if count == len(indices):
            return direct, peak, count
        signal = xp.empty((ref.nch, len(indices)))
        signal[:, guarded] = direct
    use = xp.flatnonzero(~exact) if count else slice(None)
    interp = _project(
        xp, project, a, b, d0, z0, gather[use], u[use], cache[mode, indices[use] - ref.first]
    )
    if not count:
        return interp, peak, count
    signal[:, use] = interp
    return signal, peak, count


def _merger_segment(row, first, indices, grid):
    """Sample summed XYZ and the contributing detector times on one touched segment."""
    xp = row.xp
    live = row.inside(indices)
    xyz = xp.zeros((row.nch, grid.nperseg))
    clock = xp.full(grid.nperseg, xp.nan)
    if live.any():
        active = indices[live]
        xyz[:, live] = sum(_signal(row, m, active) for m in range(row.modes))
        clock[live] = row.times[active - row.first]
    patch = row.merger
    if patch is not None and patch.overlaps(first, first + grid.nperseg):
        patch.write(first, xyz)
        sl = slice(max(0, patch.first - first), min(grid.nperseg, patch.stop - first))
        clock[sl] = grid.t0 + indices[sl] * grid.dt
    return xyz, clock


def _delta(ref, prop, cache, grid, project):
    xp = ref.xp
    if ref.mode_ids != prop.mode_ids or ref.nch != prop.nch:
        raise _Unusable("components")
    if min(ref.stop, prop.stop) <= max(ref.first, prop.first):
        raise _Unusable("span")
    edge_ref, edge_cache = ref, cache
    if ref.full_reference is not None:
        edge_ref, ref_pixels = ref.full_reference
        edge_cache = None  # the carrier cache belongs to the correction grid
    union = xp.union1d(ref.x, prop.x)
    breaks = union[
        (union >= xp.maximum(ref.x[0], prop.x[0])) & (union <= xp.minimum(ref.x[-1], prop.x[-1]))
    ]
    pixels = xp.zeros((ref.nch, len(grid.start), grid.num_freqs), np.complex128)
    offsets = xp.arange(grid.nperseg)
    max_drift, exact_samples = 0.0, 0
    mergers = tuple(p for p in (getattr(ref, "merger", None), getattr(prop, "merger", None))
                    if p is not None)
    for seg, first in enumerate(grid.start):
        if mergers and any(p.overlaps(first, first + grid.nperseg) for p in mergers):
            # A local update belongs to summed XYZ and can extend beyond fitted
            # mode support. Each side supplies its own exact samples on this day.
            indices = first + offsets
            rxyz, rt = _merger_segment(ref, first, indices, grid)
            pxyz, pt = _merger_segment(prop, first, indices, grid)
            if ref.full_reference is not None:
                if not xp.isfinite(pt).any():
                    pixels[:, seg] = -ref_pixels[:, seg]
                    continue
                # Only equal-time samples carry a change relative to the thin fit.
                # Else subtract the reference that supplied h0, on its own clock.
                unmatched = xp.isfinite(rt) & (rt != pt)
                if unmatched.any():
                    full, _ = _merger_segment(edge_ref, first, indices, grid)
                    rxyz[:, unmatched] = full[:, unmatched]
            pixels[:, seg] = grid.transform(pxyz - rxyz, xp=xp)
            continue
        if first >= max(ref.stop, prop.stop) or first + grid.nperseg <= min(ref.first, prop.first):
            continue
        if ref.full_reference is not None and (
            first >= prop.stop or first + grid.nperseg <= prop.first
        ):
            # h0 + (-h0) is exactly zero, including the fallback's FFT rounding.
            pixels[:, seg] = -ref_pixels[:, seg]
            continue
        indices = offsets + first
        use_ref, use_prop = ref.inside(indices), prop.inside(indices)
        lo = max(0, max(ref.first, prop.first) - first)
        hi = max(0, min(ref.stop, prop.stop) - first)
        common = offsets[lo:hi]
        # A shared data index with different detector clocks goes through both
        # direct branches: full reference at its time, configured proposal at its time.
        rt = ref.times[indices[common] - ref.first]
        pt = prop.times[indices[common] - prop.first]
        overlap = common[rt == pt] if breaks.size >= 2 else common[:0]
        use_ref[overlap] = use_prop[overlap] = False
        if overlap.size:
            shared = indices[overlap]
            left, right, gather, u = _cells(breaks, ref.times[shared - ref.first], xp)
            ir, ip = (xp.ascontiguousarray(_interval(row.x, left, xp), dtype=xp.int64)
                      for row in (ref, prop))
        only_ref, only_prop = xp.flatnonzero(use_ref), xp.flatnonzero(use_prop)
        ref_indices, prop_indices = indices[only_ref], indices[only_prop]
        xyz = xp.zeros((ref.nch, grid.nperseg))
        for mode in range(ref.modes):
            if only_ref.size:
                xyz[:, only_ref] -= _signal(edge_ref, mode, ref_indices, edge_cache)
            if only_prop.size:
                xyz[:, only_prop] += _signal(prop, mode, prop_indices)
            if overlap.size:
                signal, drift, count = _shared_signal(
                    ref, prop, mode, left, right, ir, ip, gather, u, shared, cache, project
                )
                xyz[:, overlap] += signal
                max_drift = max(max_drift, drift)
                exact_samples += count
        pixels[:, seg] = grid.transform(xyz, xp=xp)
    return pixels, max_drift, exact_samples


class NativeHermiteTemplate:
    """NumPy/CuPy float64 Hermite correction, one native fit per proposal row.

    The reference pixels and exact fallback use the full waveform on the data STFT grid.
    With a separate correction grid, unmatched reference samples are subtracted using
    the full reference fit on its own clock. Unmatched proposal samples use the proposal's
    configured correction grid. Shared-clock corrections use both correction-grid fits.
    The public calls are set_reference, __call__ and fallback. last_reason and last_heterodyned
    record the route per row. last_drift is the largest phase-variation bound in radians
    among occupied common mode-cells (zero if none). last_exact_phase_samples counts the
    mode-samples evaluated directly because their cell bound exceeded 0.6 rad. A row sent
    to the full waveform records NaN and zero respectively. The bound concerns only the
    relative carrier of the fitted cubics. Waveform error still needs independent validation.
    With a ``reference_clock``, each set_reference binds it to the reference and takes its
    tracks and full reference waveform (the reference's merger day). A failed set_reference
    leaves no reference and the clock reset.
    """

    def __init__(self, waveform, grid, fallback, row_keywords, *, full_reference_waveform=None,
                 correction_backend="auto", reference_clock=None):
        self.xp = xp = waveform.xp
        if is_jax_module(xp):
            raise ValueError("native_hermite does not support a JAX response or traced evaluation")
        if xp is not np and (xp is not cp or xp.cuda.runtime.is_hip):
            raise ValueError("native_hermite requires a NumPy or CUDA CuPy waveform backend")
        if not grid.start.size:
            raise ValueError("native_hermite requires at least one complete STFT segment")
        self.waveform = waveform
        self._full_reference_waveform = full_reference_waveform
        self.grid = grid
        self._fallback = fallback
        self._project = resolve_kernel(waveform, correction_backend, "mbh_hermite_project")
        self._prepare_cells = resolve_kernel(waveform, correction_backend, "mbh_hermite_cells")
        self._evaluate_signal = resolve_kernel(waveform, correction_backend, "mbh_hermite_signal")
        self._row_keywords = row_keywords
        self._reference_clock = reference_clock
        self._reference = None
        self.last_reason = np.empty(0, dtype=object)
        self.last_heterodyned = np.empty(0, dtype=bool)
        self.last_drift = np.empty(0)
        self.last_exact_phase_samples = np.empty(0, dtype=np.int64)
        self.num_heterodyned = self.num_fallback = 0

    def _on_grid(self, *params, **kwargs):
        xp = self.xp
        with _waveform_stream(xp):
            fields = self._fallback(*params, **kwargs)
        fields = tuple(_resident(v, xp) for v in fields)
        if xp is not np and xp.cuda.get_current_stream().ptr != xp.cuda.Stream.null.ptr:
            # Return buffers owned by the caller's stream. Order the last read before
            # the legacy-stream memory pool can reuse the waveform's temporary buffers.
            with _finish_reads_on_error(xp):
                result = tuple(v.copy() for v in fields)
                xp.cuda.Stream.null.wait_event(xp.cuda.get_current_stream().record())
                return result
        return fields

    def _row(self, params, kwargs):
        with _waveform_stream(self.xp):
            row = _Row(self.waveform, self.grid, params, kwargs)
        row.evaluate_signal = self._evaluate_signal
        row.prepare_cells = self._prepare_cells
        return row

    def _rows(self, params, kwargs):
        # Broadcast physical row parameters only. Waveform configuration stays shared.
        if getattr(self.waveform, "merger_response", "onfly") == "production":
            from .merger_response import source_rows

            yield from source_rows(self.waveform, params, kwargs)
            return
        kw = kwargs.copy()
        for key in ("start_freq", "ref_freq"):
            if kw.get(key) is None and getattr(self.waveform, key, None) is not None:
                kw[key] = getattr(self.waveform, key)
        if self.waveform.use_reference_time:
            kw.pop("ref_freq", None)
        keys = [k for k in self._row_keywords if kw.get(k) is not None]
        xp = self.xp
        # Frequencies configured by Phentax can be JAX scalars. Only physical
        # parameters cross that boundary here; tracks must use the waveform's xp.
        values = (*params, *(kw[k] for k in keys))
        columns = xp.broadcast_arrays(
            *(
                xp.atleast_1d(xp.asarray(v if isinstance(v, xp.ndarray) else asnumpy(v)))
                for v in values
            )
        )
        if not columns or columns[0].ndim != 1 or not columns[0].size:
            raise ValueError("native_hermite expects scalar or one-dimensional binary parameters")
        for i in range(columns[0].size):
            # Keep zero-dimensional arrays. The PhenomTHM frequency conversion accepts
            # NumPy arrays, including float32 inputs, but only some NumPy scalar types.
            values = tuple(col[i] for col in columns)
            row_kw = dict(zip(keys, map(xp.asarray, values[len(params) :])))
            yield values[: len(params)], {**kw, **row_kw}

    def set_reference(self, *params, **kwargs):
        self._reference = None
        clock = self._reference_clock
        try:
            if clock is not None:
                clock.set(params, kwargs)
                self.waveform, self._full_reference_waveform = clock.tracks, clock.full
            self._set_reference(params, kwargs)
        except BaseException:
            self._clear_reference()
            raise

    def _clear_reference(self):
        """Leave no reference, with the clock (if any) back on each row's own day."""
        self._reference = None
        clock = self._reference_clock
        if clock is not None:
            clock.reset()
            self.waveform, self._full_reference_waveform = clock.tracks, clock.full

    def _set_reference(self, params, kwargs):
        rows = self._rows(params, kwargs)
        p, kw = next(rows)
        if next(rows, None) is not None:
            raise ValueError("The reference must be one template")
        ref = self._row(p, kw)
        if not ref.times.size and getattr(self.waveform, "merger_response", "onfly") != "production":
            raise ValueError("The reference has no sampled support on the data grid")
        with _finish_reads_on_error(self.xp):
            cache = _phase_cache(ref, self.grid.nperseg)
            h0 = self._on_grid(*p, **kw)
            if self._full_reference_waveform is not None:
                # h0 belongs to the original waveform. On unpaired data samples
                # subtract that fit at its own clock, independent of the thinned spline.
                with _waveform_stream(self.xp):
                    full = _Row(self._full_reference_waveform, self.grid, p, kw)
                if (full.first, full.stop, full.mode_ids, full.nch) != (
                    ref.first,
                    ref.stop,
                    ref.mode_ids,
                    ref.nch,
                ):
                    raise ValueError(
                        "The response grid must preserve sampled reference support and modes"
                    )
                full.evaluate_signal = self._evaluate_signal
                ref.full_reference = (full, h0[0][0])
            self._transform_grid = (
                self.grid
                if self.xp is np
                else replace(self.grid, window=self.xp.asarray(self.grid.window))
            )
            if not (self.xp.isfinite(cache).all() & self.xp.isfinite(h0[0]).all()):
                raise ValueError("The native_hermite reference is not finite")
        self._reference = ref, cache, h0

    def fallback(self, *params, **kwargs):
        """Evaluate the same native waveform on its own lattice for each row."""
        out = [self._on_grid(*p, **kw) for p, kw in self._rows(params, kwargs)]
        return out[0] if len(out) == 1 else tuple(self.xp.concatenate(field) for field in zip(*out))

    def _correct(self, params, kwargs):
        ref, cache, (h0, *extras) = self._reference
        prop = self._row(params, kwargs)
        project = self._project
        if self.xp is not np and project is not None:
            project = _DeviceProjection(project)
        with _finish_reads_on_error(self.xp):
            delta, drift, count = _delta(ref, prop, cache, self._transform_grid, project)
            h = h0 + delta
            fields = (h, *(v.copy() for v in extras))
            if not self.xp.isfinite(h).all():
                raise _Unusable("not finite")
        return fields, drift, count

    def __call__(self, *params, **kwargs):
        if self._reference is None:
            raise RuntimeError("native_hermite: call set_reference before asking templates")
        xp = self.xp
        _resident(self._reference[1], xp)
        out, reasons, drifts, counts = [], [], [], []
        for p, kw in self._rows(params, kwargs):
            try:
                fields, drift, count = self._correct(p, kw)
                reason = "heterodyned"
            except _Unusable as exc:
                reason = str(exc)
            if reason != "heterodyned":
                # Release the failed fit and its exception traceback before the full waveform.
                fields = self._on_grid(*p, **kw)
                drift, count = np.nan, 0
            out.append(fields)
            reasons.append(reason)
            drifts.append(drift)
            counts.append(count)
        self.last_reason = np.asarray(reasons, dtype=object)
        self.last_heterodyned = self.last_reason == "heterodyned"
        self.last_drift = np.asarray(drifts)
        self.last_exact_phase_samples = np.asarray(counts)
        self.num_heterodyned += int(self.last_heterodyned.sum())
        self.num_fallback += int((~self.last_heterodyned).sum())
        return out[0] if len(out) == 1 else tuple(xp.concatenate(field) for field in zip(*out))

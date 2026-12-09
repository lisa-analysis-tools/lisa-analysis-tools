"""CPU reference implementation of the MBHB native-knot Hermite correction.

The native response gives an anchored complex envelope c and a real carrier phi
per mode. On common support interpolate c_p exp(-i (phi_p - phi_r)) - c_r
using its value and derivative at both ends of each subinterval. Remodulation
uses the reference carrier cached on its own detector-time sampling lattice.
"""

from __future__ import annotations

import numpy as np

_CELL_PHASE_LIMIT = 0.6  # radians


class _Unusable(ValueError):
    """Reason a row needs the waveform's exact fallback."""


class _Row:
    def __init__(self, waveform, grid, params, kwargs):
        from ...domains import td_grid_offset

        tracks = waveform.build_tdi_tracks(
            *params, evaluation_times=None, fill_splines=True, **kwargs
        )
        out = tracks.output
        nodes = np.asarray(tracks.eval_times)
        knots = np.asarray(out.x)
        if tracks.num_binaries != 1:
            raise ValueError("native_hermite needs one binary per native spline fit")
        if (
            nodes.ndim != 2
            or not nodes.size
            or nodes.shape[0] != tracks.num_modes
            or knots.dtype != np.float64
            or knots.shape != (tracks.num_modes, nodes.shape[-1] + 2)
            or not np.all(nodes == nodes[0])
            or not np.all(knots == knots[0])
            or not np.array_equal(knots[:, 1:-1], nodes)
            or not np.array_equal(knots[:, [0, -1]], nodes[:, [0, -1]] + [-grid.dt, grid.dt])
            or not np.isfinite(knots).all()
            or not (np.diff(knots[0]) > 0).all()
        ):
            raise _Unusable("tracks")
        self.x = knots[0]
        self.modes = tracks.num_modes
        model = waveform.waveform
        ell = np.concatenate((model.ells, model.negative_ls))
        m = np.asarray(waveform.mode_m)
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
            or not np.all(env.x == self.x)
            or not np.all(phase.x == self.x)
            or np.any(env.y[..., [0, -1]] != 0)
        ):
            raise _Unusable("tracks")
        self.env = self._coefficients(env)
        self.phase = self._coefficients(phase)

        lattice = waveform.get_dense_times(nodes[:1])[0]
        first = td_grid_offset(lattice[0], grid.t0, grid.dt)
        end = int(grid.start[-1]) + grid.nperseg
        lo = max(0, -first, int(lattice.searchsorted(self.x[0])))
        hi = min(end - first, int(lattice.searchsorted(self.x[-1], side="right")))
        self.first = first + lo
        self.times = lattice[lo : max(lo, hi)].copy()
        self.stop = self.first + len(self.times)

    @staticmethod
    def _coefficients(spline):
        fields = tuple(np.asarray(getattr(spline, key)) for key in ("y", "c1", "c2", "c3"))
        if any(a.dtype != np.float64 or a.shape != fields[0].shape for a in fields):
            raise _Unusable("tracks")
        # c1..c3 have an unused slot after the last interval.
        if not np.isfinite(fields[0]).all() or not all(
            np.isfinite(a[..., :-1]).all() for a in fields[1:]
        ):
            raise _Unusable("not finite")
        return fields

    def inside(self, indices):
        return (indices >= self.first) & (indices < self.stop)


def _interval(x, t):
    return np.clip(np.searchsorted(x, t, side="right") - 1, 0, len(x) - 2)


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
    local = indices - row.first
    times = row.times[local]
    idx = _interval(row.x, times)
    dx = times - row.x[idx]
    env = _complex(_poly(row.env, mode, idx, dx))
    carrier = (
        cache[mode, local] if cache is not None else np.exp(-1j * _poly(row.phase, mode, idx, dx))
    )
    return (env * carrier).real


def _phase_cache(ref, chunk):
    result = np.empty((ref.modes, len(ref.times)), np.complex128)
    for begin in range(0, len(ref.times), chunk):
        part = slice(begin, begin + chunk)
        times = ref.times[part]
        idx = _interval(ref.x, times)
        dx = times - ref.x[idx]
        for mode in range(ref.modes):
            result[mode, part] = np.exp(-1j * _poly(ref.phase, mode, idx, dx))
    return result


def _cells(breaks, times):
    """Four subdivisions per union interval. Only construct cells containing a sample."""
    seg = _interval(breaks, times)
    lo, hi = breaks[seg], breaks[seg + 1]
    sub = np.clip(np.floor(4 * ((times - lo) / (hi - lo))).astype(np.int64), 0, 3)
    ids, gather = np.unique(4 * seg + sub, return_inverse=True)
    seg, sub = np.divmod(ids, 4)
    lo, hi = breaks[seg], breaks[seg + 1]
    left = lo + (hi - lo) * (sub / 4)
    right = np.where(sub == 3, hi, lo + (hi - lo) * ((sub + 1) / 4))
    # Adjacent representable native knots can leave no representable quarter.
    # In that cell a sample is at an endpoint of the parent polynomial.
    collapsed = right <= left
    left[collapsed], right[collapsed] = lo[collapsed], hi[collapsed]
    u = (times - left[gather]) / (right - left)[gather]
    if np.any((u < 0) | (u > 1)):
        raise _Unusable("tracks")
    return left, right, gather, u


def _endpoint(row, mode, idx, t):
    dx = t - row.x[idx]
    c, dc = _poly(row.env, mode, idx, dx, slope=True)
    phi, rate = _poly(row.phase, mode, idx, dx, slope=True)
    return _complex(c), _complex(dc), phi, rate


def _phase_bound(width, rate0, rate1, cubic):
    """Bound the total phase variation on a subcell of two native cubic pieces.

    In normalized time the relative phase rate is a quadratic Bézier curve.
    Its endpoint controls are rate0 and rate1, and its quadratic coefficient
    is 3 * cubic * width². Its range lies in the hull of its three controls.
    """
    middle = (rate0 + rate1 - 3 * cubic * width**2) / 2
    return width * np.maximum(np.maximum(abs(rate0), abs(rate1)), abs(middle))


def _shared_signal(ref, prop, mode, left, right, ir, ip, gather, u, indices, cache):
    def residual(t):
        cr, dr, pr, vr = _endpoint(ref, mode, ir, t)
        cp, dp, pp, vp = _endpoint(prop, mode, ip, t)
        rotation = np.exp(-1j * (pp - pr))
        rate = vp - vr
        return cp * rotation - cr, (dp - 1j * rate * cp) * rotation - dr, rate

    # ir and ip belong to this cell for *both* ends (one-sided derivatives).
    z0, d0, rate0 = residual(left)
    z1, d1, rate1 = residual(right)
    width = right - left
    cubic = prop.phase[3][mode, ip] - ref.phase[3][mode, ir]
    bound = _phase_bound(width, rate0, rate1, cubic)
    if not np.isfinite(bound).all():
        raise _Unusable("not finite")
    exact = (bound > _CELL_PHASE_LIMIT)[gather]
    count = int(exact.sum())
    signal = np.empty((ref.nch, len(indices)))
    if count:
        ix = indices[exact]
        signal[:, exact] = _signal(prop, mode, ix) - _signal(ref, mode, ix, cache)
    if count < len(indices):
        use = ~exact if count else slice(None)
        j, s = gather[use], u[use]
        d0, d1 = d0 * width, d1 * width
        change = z1 - z0
        a, b = d0 + d1 - 2 * change, 3 * change - 2 * d0 - d1
        dz = ((a[:, j] * s + b[:, j]) * s + d0[:, j]) * s + z0[:, j]
        signal[:, use] = (dz * cache[mode, indices[use] - ref.first]).real
    return signal, float(bound.max()), count


def _delta(ref, prop, cache, grid):
    if ref.mode_ids != prop.mode_ids or ref.nch != prop.nch:
        raise _Unusable("components")
    if min(ref.stop, prop.stop) <= max(ref.first, prop.first):
        raise _Unusable("span")
    union = np.union1d(ref.x, prop.x)
    breaks = union[(union >= max(ref.x[0], prop.x[0])) & (union <= min(ref.x[-1], prop.x[-1]))]
    pixels = np.zeros((ref.nch, len(grid.start), grid.num_freqs), np.complex128)
    offsets = np.arange(grid.nperseg)
    max_drift, exact_samples = 0.0, 0
    for seg, first in enumerate(grid.start):
        indices = first + offsets
        use_ref, use_prop = ref.inside(indices), prop.inside(indices)
        if not (use_ref.any() or use_prop.any()):
            continue
        common = np.flatnonzero(use_ref & use_prop)
        # When the two snapped lattices round a time differently, subtract the
        # exact two samples at that pixel, just as on one-sided support.
        rt = ref.times[indices[common] - ref.first]
        pt = prop.times[indices[common] - prop.first]
        overlap = common[rt == pt] if breaks.size >= 2 else common[:0]
        use_ref[overlap] = use_prop[overlap] = False
        if overlap.size:
            left, right, gather, u = _cells(breaks, ref.times[indices[overlap] - ref.first])
            ir, ip = _interval(ref.x, left), _interval(prop.x, left)
        xyz = np.zeros((ref.nch, grid.nperseg))
        for mode in range(ref.modes):
            if use_ref.any():
                xyz[:, use_ref] -= _signal(ref, mode, indices[use_ref], cache)
            if use_prop.any():
                xyz[:, use_prop] += _signal(prop, mode, indices[use_prop])
            if overlap.size:
                signal, drift, count = _shared_signal(
                    ref, prop, mode, left, right, ir, ip, gather, u, indices[overlap], cache
                )
                xyz[:, overlap] += signal
                max_drift = max(max_drift, drift)
                exact_samples += count
        pixels[:, seg] = grid.transform(xyz)
    return pixels, max_drift, exact_samples


class NativeHermiteTemplate:
    """Reference plus float64 Hermite correction on the CPU, one native fit per proposal row.

    The reference and exact fallback are the same waveform placed on the data STFT grid.
    The public calls are set_reference, __call__ and fallback. last_reason and last_heterodyned
    record the route per row. last_drift is the largest phase-variation bound in radians
    among occupied common mode-cells (zero if none). last_exact_phase_samples counts the
    mode-samples evaluated directly because their cell bound exceeded 0.6 rad. A row sent
    to the full waveform records NaN and zero respectively. The bound concerns only the
    relative carrier of the fitted cubics. Waveform error still needs independent validation.
    """

    def __init__(self, waveform, grid, fallback, row_keywords):
        if waveform.xp is not np:
            raise ValueError("native_hermite requires the NumPy CPU waveform backend")
        if not grid.start.size:
            raise ValueError("native_hermite requires at least one complete STFT segment")
        self.waveform = waveform
        self.grid = grid
        self._on_grid = fallback
        self._row_keywords = row_keywords
        self._reference = None
        self.last_reason = np.empty(0, dtype=object)
        self.last_heterodyned = np.empty(0, dtype=bool)
        self.last_drift = np.empty(0)
        self.last_exact_phase_samples = np.empty(0, dtype=np.int64)
        self.num_heterodyned = self.num_fallback = 0

    def _rows(self, params, kwargs):
        # Broadcast physical row parameters only. Waveform configuration stays shared.
        kw = kwargs.copy()
        for key in ("start_freq", "ref_freq"):
            if kw.get(key) is None and getattr(self.waveform, key, None) is not None:
                kw[key] = getattr(self.waveform, key)
        if self.waveform.use_reference_time:
            kw.pop("ref_freq", None)
        keys = [k for k in self._row_keywords if kw.get(k) is not None]
        columns = np.broadcast_arrays(
            *(np.atleast_1d(p) for p in (*params, *(kw[k] for k in keys)))
        )
        if not columns or columns[0].ndim != 1 or not columns[0].size:
            raise ValueError("native_hermite expects scalar or one-dimensional binary parameters")
        for values in zip(*columns):
            # Keep zero-dimensional arrays. The PhenomTHM frequency conversion accepts
            # NumPy arrays, including float32 inputs, but only some NumPy scalar types.
            row_kw = dict(zip(keys, map(np.asarray, values[len(params) :])))
            yield values[: len(params)], {**kw, **row_kw}

    def set_reference(self, *params, **kwargs):
        self._reference = None
        rows = self._rows(params, kwargs)
        p, kw = next(rows)
        if next(rows, None) is not None:
            raise ValueError("The reference must be one template")
        ref = _Row(self.waveform, self.grid, p, kw)
        if not ref.times.size:
            raise ValueError("The reference has no sampled support on the data grid")
        cache = _phase_cache(ref, self.grid.nperseg)
        h0 = self._on_grid(*p, **kw)
        if not np.isfinite(cache).all() or not np.isfinite(h0[0]).all():
            raise ValueError("The native_hermite reference is not finite")
        self._reference = ref, cache, h0

    def fallback(self, *params, **kwargs):
        """Evaluate the same native waveform on its own lattice for each row."""
        out = [self._on_grid(*p, **kw) for p, kw in self._rows(params, kwargs)]
        return out[0] if len(out) == 1 else tuple(np.concatenate(field) for field in zip(*out))

    def __call__(self, *params, **kwargs):
        if self._reference is None:
            raise RuntimeError("native_hermite: call set_reference before asking templates")
        ref, cache, (h0, *extras) = self._reference
        out, reasons, drifts, counts = [], [], [], []
        for p, kw in self._rows(params, kwargs):
            try:
                prop = _Row(self.waveform, self.grid, p, kw)
                delta, drift, count = _delta(ref, prop, cache, self.grid)
                h = h0 + delta
                if not np.isfinite(h).all():
                    raise _Unusable("not finite")
                out.append((h, *(v.copy() for v in extras)))
                reasons.append("heterodyned")
            except _Unusable as exc:
                out.append(self._on_grid(*p, **kw))
                reasons.append(str(exc))
                drift, count = np.nan, 0
            drifts.append(drift)
            counts.append(count)
        self.last_reason = np.asarray(reasons, dtype=object)
        self.last_heterodyned = self.last_reason == "heterodyned"
        self.last_drift = np.asarray(drifts)
        self.last_exact_phase_samples = np.asarray(counts)
        self.num_heterodyned += int(self.last_heterodyned.sum())
        self.num_fallback += int((~self.last_heterodyned).sum())
        return out[0] if len(out) == 1 else tuple(np.concatenate(field) for field in zip(*out))

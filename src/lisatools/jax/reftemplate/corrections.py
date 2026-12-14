"""JAX correction kernels on reference geometry and externally generated tracks."""

from functools import partial

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np

from ...reftemplate.core import NodeValues, _first_failure
from ...reftemplate.dense_tracks import DenseTracks
from ...reftemplate.segment_tables import SegmentTables
from ..array_exchange import device, owner


@jax.jit
def _relative(envelope, carrier, e0, psi0, frozen):
    dpsi = carrier.astype(jnp.float64) - psi0
    dz = envelope.astype(jnp.complex128) * jnp.exp(1j * dpsi) - e0
    finite = jnp.isfinite(envelope).all() & jnp.isfinite(carrier).all()
    moved = jnp.any(frozen[..., None] & (dz != 0))
    return dz, dpsi, finite, moved


@jax.jit
def _drift(dz, dpsi, e0, pairs, signal_floor):
    envelope = (dz + e0) * jnp.exp(-1j * dpsi)
    phase = dpsi + jnp.angle(envelope * e0.conj())
    i, j = pairs.T
    ref, prop = jnp.abs(e0), jnp.abs(envelope)
    floor = signal_floor * jnp.maximum(ref[..., i], ref[..., j]).max(axis=(0, 1))
    carries = (jnp.minimum(ref[..., i], ref[..., j]) > floor) & (
        jnp.minimum(prop[..., i], prop[..., j]) > floor
    )
    return jnp.max(jnp.where(carries, jnp.abs(phase[..., j] - phase[..., i]), 0.0))


class _NodeCorrection:
    """One compiled row shape per reference, including calls with mixed fallback rows."""

    def _forget_reference(self):
        super()._forget_reference()
        self._reference_nodes = None

    def relative_envelope(self, tracks):
        num = tracks.num_rows
        if self._reference_nodes is None:
            self._reference_nodes = device(self.E0), device(self.Psi0), device(self._pairs)
        e0, psi0, _ = self._reference_nodes
        tlo, thi = tracks.span()
        slo, shi = tracks.signal_span()
        same = tracks.num_components == e0.shape[0]
        rules = [
            ("tracks", tracks.ok),
            ("components", np.full(num, same)),
            ("span", (tlo <= self._need[0]) & (thi >= self._need[1])),
            ("limit", (slo >= self._limit[0]) & (shi <= self._limit[1])),
        ]
        if same:
            env, phase = device(tracks.envelope(self.nodes)), device(tracks.carrier(self.nodes))
            frozen = getattr(self, "frozen", None)
            frozen = device(False if frozen is None else frozen)
            results = [_relative(e, p, e0, psi0, frozen) for e, p in zip(env, phase)]
            dz, dpsi, finite, moved = map(jnp.stack, zip(*results))
            rules.extend([("not finite", np.asarray(finite)), ("limit", ~np.asarray(moved))])
        else:
            dz = jnp.zeros((num, *e0.shape), dtype=jnp.complex128)
            dpsi = jnp.zeros((num, *psi0.shape), dtype=jnp.float64)
        reason = _first_failure(rules, num)
        keep = device(reason == "")[:, None, None, None]
        return NodeValues(jnp.where(keep, dz, 0), jnp.where(keep, dpsi, 0), reason == "", reason)

    def drift(self, values):
        e0, _, pairs = self._reference_nodes
        drifts = [
            _drift(z, p, e0, pairs, self.signal_floor) for z, p in zip(values.dz, values.dpsi)
        ]
        return np.where(values.ok, np.asarray(jnp.stack(drifts)), np.inf)


@partial(jax.jit, static_argnames=("bin_lo", "nf"))
def transform(series, window, dt, bin_lo, nf):
    def cpu_rfft(x):
        # A batched CPU RFFT can choose different arithmetic paths for identical
        # inputs in different allocations. Give every channel and segment the
        # same 1-D transform, including during reference construction.
        n = x.shape[-1]
        rows = jax.lax.map(jnp.fft.rfft, x.reshape(-1, n))
        return rows.reshape(*x.shape[:-1], n // 2 + 1)

    spectrum = jax.lax.platform_dependent(window * series, cpu=cpu_rfft, default=jnp.fft.rfft)
    return dt * spectrum[..., bin_lo : bin_lo + nf]


@partial(jax.jit, static_argnames=("single",))
def _reference_tables(carrier, weights, bins, in_band, dt, single):
    # carrier (C, H, S, n), bins (S, C, W). Map over the three powers to
    # preserve the segment-block workspace of the reference builder.
    phasor = jnp.exp(1j * carrier)
    indices = jnp.moveaxis(bins, 0, 1)[:, None]

    def moment(weight):
        spectrum = dt * jnp.fft.fft(phasor * weight)
        picked = jnp.take_along_axis(spectrum, indices, axis=-1).transpose(2, 0, 1, 3)
        return jnp.where(in_band[:, :, None], picked, 0)

    result = jax.lax.map(moment, weights).transpose(1, 2, 3, 0, 4)
    return result.astype(jnp.complex64 if single else jnp.complex128)


@partial(jax.jit, static_argnames=("nt", "nf"))
def _table_row(dz, tables, nodes, segments, columns, nt, nf):
    """One (C,H,K) proposal. Clip the frequency band through scatter's drop mode."""

    def add(c, result):
        v = dz[c][..., nodes]
        lo, mid, hi = v[..., 0], v[..., 1], v[..., 2]
        q = (0.5 * jnp.stack((mid, (hi - lo) / 2, (hi + lo - 2 * mid) / 2))).astype(tables.dtype)
        m = tables[:, c].transpose(2, 1, 0, 3)
        a, b, d = q[..., None] * m
        return result.at[:, segments[:, None], columns[c]].add(
            (a + b + d).astype(jnp.complex128), mode="drop"
        )

    pixels = jnp.zeros((dz.shape[1], nt, nf), dtype=jnp.complex128)
    return jax.lax.fori_loop(0, dz.shape[0], add, pixels)


@partial(jax.jit, donate_argnums=(0,), static_argnames=("axis",))
def _put_block(target, block, start, axis):
    """Reuse the destination allocation while streaming FFT tiles or proposal rows."""
    return jax.lax.dynamic_update_slice_in_dim(target, block, start, axis)


class JaxSegmentTables(_NodeCorrection, SegmentTables):
    def _tables(self, tracks0, segments, band_lo, width, step):
        grid = self.grid
        u = (2 * np.arange(grid.nperseg) - grid.nperseg) / grid.nperseg
        weights = device(grid.window * u ** np.arange(3)[:, None])
        tables = None
        for part in self._blocks(len(segments), step):
            bins = band_lo[part, :, None] + np.arange(width)
            in_band = (bins >= grid.bin_lo) & (bins < grid.bin_lo + grid.num_freqs)
            carrier = device(self._carrier(tracks0, segments[part]))
            block = _reference_tables(
                carrier,
                weights,
                device(bins.clip(0, grid.nperseg - 1)),
                device(in_band),
                grid.dt,
                self.precision == "single",
            )
            if tables is None:
                tables = jnp.empty((len(segments), *block.shape[1:]), dtype=block.dtype)
            tables = _put_block(tables, block, part.start, 0)
        return tables

    def _exact_transform(self, tracks, row, segments, step):
        grid = self.grid
        target = jnp.empty((self.E0.shape[1], len(segments), grid.num_freqs), dtype=jnp.complex128)
        for part in self._blocks(len(segments), step):
            times = grid.times(segments[part])
            series = device(tracks.exact_channels(row, times.ravel())).astype(jnp.float64)
            block = transform(
                series.reshape(-1, *times.shape), self._window, grid.dt, grid.bin_lo, grid.num_freqs
            )
            target = _put_block(target, block, part.start, 1)
        return target

    def _anchor(self, ref):
        self._window = device(self.grid.window)
        self._table_segments = device(self._tabled)
        if self._exact.size:
            if getattr(ref, "exact_channels", None) is None:
                raise ValueError("The reference tracks lack exact_channels")
            self.X_ref = self._exact_transform(ref, 0, self._exact, self._step)
            if not bool(jnp.isfinite(self.X_ref).all()):
                raise ValueError("The reference's exact_channels are not finite")
        self._node_index, self._columns = device(self._node_index), device(self._columns)

    def delta(self, values, tracks, rows):
        if self._exact.size and getattr(tracks, "exact_channels", None) is None:
            raise ValueError("The proposal tracks lack exact_channels")
        grid = self.grid
        shape = (len(rows), self.E0.shape[1], grid.start.size, grid.num_freqs)
        result = jnp.empty(shape, dtype=jnp.complex128)
        for i, row in enumerate(rows):
            pixels = _table_row(
                values.dz[row],
                self.tables,
                self._node_index,
                self._table_segments,
                self._columns,
                grid.start.size,
                grid.num_freqs,
            )
            if self._exact.size:
                exact = self._exact_transform(tracks, int(row), self._exact, self._step)
                pixels = pixels.at[:, self._exact].set(exact - self.X_ref)
            result = _put_block(result, pixels[None], i, 0)
        return owner(result, self.xp)


@jax.jit
def _dense_term(y, operator, interval, offset, dense):
    # Apply the cached real not-a-knot operator in binary64 before casting coefficients.
    c = (y.real @ operator + 1j * (y.imag @ operator)).reshape(4, -1).astype(dense.dtype)
    a, b, d, e = c[:, interval]
    return ((((a * offset + b) * offset + d) * offset + e) * dense).real


class JaxDenseTracks(_NodeCorrection, DenseTracks):
    def _anchor(self, ref):
        super()._anchor(ref)
        # Multiple channels can use the same (potentially large) linear operator.
        splines = {}
        self._jax_terms = []
        for term in self._terms:
            s = term.spline
            if s not in splines:
                splines[s] = tuple(
                    device(a) for a in (s.index, s._operator, s._interval, s._offset)
                )
            divisor = None if term.divisor is None else device(term.divisor)
            self._jax_terms.append(
                (term.component, term.channel, splines[s], divisor, device(term.dense))
            )

    def _forget_reference(self):
        super()._forget_reference()
        self._jax_terms = None

    def delta(self, values, tracks, rows):
        result = jnp.empty((len(rows), self.E0.shape[1], self.times.size), dtype=self._real)
        for i, row in enumerate(rows):
            dz = values.dz[row]
            dh = jnp.zeros((dz.shape[1], self.times.size), dtype=self._real)
            for c, ch, (index, op, interval, offset), divisor, dense in self._jax_terms:
                y = dz[c, ch, index]
                if divisor is not None:
                    y = y / divisor
                dh = dh.at[ch].add(_dense_term(y, op, interval, offset, dense))
            result = _put_block(result, dh[None], i, 0)
        return self.to_domain(self.times, owner(result, self.xp))

"""Backend 2: a proposal's ``dh`` from the ratio of its envelope to the reference's, splined.

For signals with few components over short data and time-localised structure (MBHBs). The
reference's tracks are kept at every sample; a proposal gives ``rho = zeta / E0`` at sparse nodes,
a cubic spline of ``rho - 1`` carries it to the samples, and ``dh = Re[(rho - 1) E0 exp(i Psi0)]``.
The ratio is undefined where the reference vanishes: nodes where ``|E0|`` is small next to its
neighbourhood are left out, and a (component, channel) left with fewer than 4 nodes splines the
difference ``zeta - E0`` instead, on the reference's carrier. Where that carrier does not increase
(a component that is zero in the reference, say), the difference cannot be carried: a proposal
with signal there falls back.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import maximum_filter1d

from ..utils.utility import asnumpy, get_array_module
from .core import Correction, NodeValues

__all__ = ["DenseTracks"]


class DenseTracks(Correction):
    """Reference tracks at every sample, a proposal's ratio to them splined from the nodes.

    A proposal's tracks must cover the reference's span less ``edge_margin`` at each end, and its
    signal stay within that span plus ``edge_margin``. The drift is measured between consecutive
    nodes. A proposal whose ``zeta - E0`` is not exactly zero on a difference-form
    (component, channel) without a carrier (see :attr:`frozen`) is not ok, with reason
    ``"limit"``: its signal reaches where the backend cannot follow it.

    Args:
        sample_times: ``sample_times(tracks0) -> (M,)`` host times at which ``dh`` is built.
        node_grid: ``node_grid(tracks0) -> (K,)`` increasing host nodes, at least 2 (for
            instance a marching grid).
        to_domain: ``to_domain(times (M,), dh (R, nch, M)) -> (R, nch, ...)`` on the grid of
            ``h0``; ``times`` are the host sample times.
        lo: A node enters the ratio spline of a (component, channel) where ``|E0|`` exceeds
            ``lo`` times its local maximum.
        half_width: The local maximum is taken over ``+- half_width`` of the reference's
            ``native_nodes`` (of the node grid when it has none): one increasing ``(N,)`` host
            array shared by all components.
        edge_margin: [s] See above.
        precision, signal_floor, xp: As :class:`Correction`. ``"single"`` keeps the dense
            reference tracks, the spline coefficients and the sample offsets in single precision
            and accumulates ``dh`` in ``float32``.

    Attributes:
        usable: ``(C, nch, K)`` host bool, set with the reference: the nodes where the ratio is
            defined. A (component, channel) with fewer than 4 takes the difference form.
        frozen: ``(C, nch)`` host bool, set with the reference: the difference-form entries whose
            reference carrier does not increase strictly over the nodes.
    """

    def __init__(
        self,
        sample_times,
        node_grid,
        to_domain,
        *,
        lo=0.03,
        half_width=16,
        edge_margin=300.0,
        precision="single",
        signal_floor=1e-2,
        xp=np,
    ):
        super().__init__(precision=precision, signal_floor=signal_floor, xp=xp)
        self.sample_times = sample_times
        self.node_grid = node_grid
        self.to_domain = to_domain
        self.lo = float(lo)
        self.half_width = int(half_width)
        self.edge_margin = float(edge_margin)
        self._real = np.float32 if precision == "single" else np.float64
        self._complex = np.complex64 if precision == "single" else np.complex128
        self.times = self.usable = self.frozen = None  # host: sample times, (C, nch, K), (C, nch)
        # (C, nch, M) and (C, nch or 1, M) dense reference tracks, its native nodes and levels
        self._track0 = self._phase0 = self._native = None
        self._terms = None  # one _Term per (component, channel)

    def relative_envelope(self, tracks):
        """As :meth:`Correction.relative_envelope`, with the rows whose ``zeta - E0`` is not exactly
        zero on a :attr:`frozen` entry made not ok (reason ``"limit"``)."""
        values = super().relative_envelope(tracks)
        if self.frozen is None or not self.frozen.any() or not values.ok.any():
            return values
        xp = self.xp
        moved = asnumpy((values.dz[:, xp.asarray(self.frozen)] != 0).any(axis=(1, 2)))
        moved &= values.ok
        if not moved.any():
            return values
        reason = values.reason.copy()
        reason[moved] = "limit"
        keep = xp.asarray(~moved)[:, None, None, None]
        return NodeValues(
            dz=xp.where(keep, values.dz, 0.0),
            dpsi=xp.where(keep, values.dpsi, 0.0),
            ok=values.ok & ~moved,
            reason=reason,
        )

    def delta(self, values, tracks, rows):
        """``dh`` of the rows ``rows``: the sum of the (component, channel) terms, through
        ``to_domain``."""
        xp = self.xp
        dz = values.dz[xp.asarray(rows)]
        dh = xp.zeros((dz.shape[0], dz.shape[2], self.times.size), dtype=self._real)
        for term in self._terms:
            y = dz[:, term.component, term.channel, term.spline.index]
            if term.divisor is not None:
                y = y / term.divisor  # rho - 1 at the usable nodes, in double
            dh[:, term.channel] += (term.spline(y) * term.dense).real
        return self.to_domain(self.times, dh)

    def _forget_reference(self) -> None:
        super()._forget_reference()
        self.times = self.usable = self.frozen = None
        self._track0 = self._phase0 = self._native = self._terms = None

    def _prepare(self, tracks0):
        """The reference's dense tracks at the samples, and the hooks; return the nodes. A
        refused reference, here or later in :meth:`set_reference`, leaves the backend without
        one (:meth:`_forget_reference`)."""
        xp = self.xp
        times = np.asarray(asnumpy(self.sample_times(tracks0)), dtype=np.float64)
        nodes = np.asarray(asnumpy(self.node_grid(tracks0)), dtype=np.float64)
        if nodes.ndim != 1 or nodes.size < 2 or not (np.diff(nodes) > 0).all():
            raise ValueError(f"The node grid must hold at least 2 increasing times, got {nodes}.")
        t_lo, t_hi = (float(v[0]) for v in tracks0.span())
        native = _native_level(tracks0, t_lo, t_hi)
        inside = (times >= t_lo) & (times <= t_hi)
        envelope = xp.asarray(tracks0.envelope(times[inside])[0], dtype=xp.complex128)
        phase = xp.exp(1j * xp.asarray(tracks0.carrier(times[inside])[0], dtype=xp.float64))
        track0 = self._at_samples(envelope * phase, inside)  # (C, nch, M)
        phase0 = self._at_samples(phase, inside)  # (C, nch or 1, M)
        if not (xp.isfinite(track0).all() and xp.isfinite(phase0).all()):  # 0 x NaN is NaN
            raise ValueError("The reference's tracks are not finite at every sample of its span.")
        self.times, self._track0, self._phase0, self._native = times, track0, phase0, native
        self._pairs = np.stack([np.arange(nodes.size - 1), np.arange(1, nodes.size)], axis=1)
        self._need = (t_lo + self.edge_margin, t_hi - self.edge_margin)
        self._limit = (t_lo - self.edge_margin, t_hi + self.edge_margin)
        return nodes

    def _anchor(self, ref):
        """One term per (component, channel): the ratio through its usable nodes, or the
        difference through all of them; one spline operator per distinct set of nodes."""
        level = np.abs(asnumpy(self.E0))  # (C, nch, K)
        self.usable = usable = level > self.lo * self._local_peak(level)
        increasing = (np.diff(asnumpy(self.Psi0), axis=-1) > 0).all(axis=-1)  # (C, nch or 1)
        self.frozen = np.zeros(level.shape[:2], dtype=bool)
        splines, self._terms = {}, []
        for c, ch in np.ndindex(level.shape[:2]):
            use_ratio = np.count_nonzero(usable[c, ch]) >= 4
            mask = usable[c, ch] if use_ratio else np.ones(self.nodes.size, dtype=bool)
            key = mask.tobytes()
            if key not in splines:
                splines[key] = _NodeSpline(self.nodes, mask, self.times, self._real, self.xp)
            spline = splines[key]
            if use_ratio:
                term = _Term(c, ch, spline, self.E0[c, ch, spline.index], self._track0[c, ch])
            else:
                carrier_channel = ch if self._phase0.shape[1] > 1 else 0
                term = _Term(c, ch, spline, None, self._phase0[c, carrier_channel])
                self.frozen[c, ch] = not increasing[c, carrier_channel]
            self._terms.append(term)

    def _at_samples(self, values, inside):
        """``values`` on the samples inside the reference's span, zero on the others."""
        out = self.xp.zeros((*values.shape[:-1], inside.size), dtype=self._complex)
        out[..., self.xp.asarray(inside)] = values
        return out

    def _local_peak(self, level):
        """``(C, nch, K)``: the largest ``|E0|`` within ``+- half_width`` native nodes (of the
        node grid without them), at the nodes."""
        size = 2 * self.half_width + 1
        if self._native is None:
            return maximum_filter1d(level, size, axis=-1, mode="nearest")
        native, native_level = self._native
        peak = maximum_filter1d(native_level, size, axis=-1, mode="nearest")
        at_nodes = [np.interp(self.nodes, native, p) for p in peak.reshape(-1, native.size)]
        return np.reshape(at_nodes, level.shape)


class _Term(NamedTuple):
    """One (component, channel) of ``dh``: ``Re[spline(y) dense]``, with ``y = dz / divisor``
    (the ratio form) or ``y = dz`` (the difference form, ``divisor = None``)."""

    component: int
    channel: int
    spline: "_NodeSpline"
    divisor: Any  # (n,) complex128 E0 at the spline's nodes, or None
    dense: Any  # (M,) E0 exp(i Psi0), or exp(i Psi0) for the difference form


class _NodeSpline:
    """Not-a-knot cubic spline through the nodes ``nodes[mask]``, at ``times`` clipped to them.

    The map "node values -> coefficients" is linear and real: built once on the host by SciPy,
    applied per proposal to the real and imaginary parts (in double), then evaluated at the
    samples by Horner's rule. ``index`` holds the indices of the spline's nodes in the grid.
    """

    def __init__(self, nodes, mask, times, real_dtype, xp):
        x = nodes[mask]
        n = x.size
        coefficients = CubicSpline(x, np.eye(n), axis=0).c  # (4, n - 1, n)
        t = np.clip(times, x[0], x[-1])
        interval = np.clip(np.searchsorted(x, t, side="right") - 1, 0, n - 2)
        self.index = xp.asarray(np.flatnonzero(mask))
        self._operator = xp.asarray(np.ascontiguousarray(coefficients.reshape(4 * (n - 1), n).T))
        self._interval = xp.asarray(interval)
        self._offset = xp.asarray((t - x[interval]).astype(real_dtype))
        self._complex = np.result_type(real_dtype, np.complex64)

    def __call__(self, y):
        """``(R, M)`` values at the samples of the splines through the rows of ``y`` ``(R, n)``."""
        xp, op = get_array_module(y), self._operator
        # one (1, n) x (n, 4 (n - 1)) product per row, so that a row's coefficients do not depend
        # on the batch (a 2-D product of several rows takes another BLAS path than one row's)
        c = xp.matmul(y.real[:, None, :], op)[:, 0] + 1j * xp.matmul(y.imag[:, None, :], op)[:, 0]
        c = c.reshape(y.shape[0], 4, -1).astype(self._complex, copy=False)
        value = c[:, 0, self._interval]
        for k in (1, 2, 3):
            value = value * self._offset + c[:, k, self._interval]
        return value


def _native_level(tracks0, t_lo, t_hi):
    """``(native nodes, |E0| there (C, nch, N))`` within the reference's span, host; or None."""
    native = getattr(tracks0, "native_nodes", None)
    if native is None:
        return None
    native = np.asarray(asnumpy(native), dtype=np.float64)
    if native.ndim != 1 or not (np.diff(native) > 0).all():
        raise ValueError("native_nodes must be one increasing (N,) array shared by all components.")
    native = native[(native >= t_lo) & (native <= t_hi)]
    if native.size == 0:
        return None
    return native, np.abs(asnumpy(tracks0.envelope(native)[0]))

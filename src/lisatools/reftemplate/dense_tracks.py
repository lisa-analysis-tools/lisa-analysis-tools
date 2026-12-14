"""Backend 2: a proposal's ``dh`` from the ratio of its envelope to the reference's, splined.

For signals with few components over short data and time-localised structure (MBHBs). The
reference's tracks are kept at every sample; a proposal gives ``rho = zeta / E0`` at sparse nodes,
a cubic spline of ``rho - 1`` carries it to the samples, and ``dh = Re[(rho - 1) E0 exp(i Psi0)]``.
The ratio is undefined where the reference vanishes: nodes where ``|E0|`` is small next to its
neighbourhood are left out, and a (component, channel) left with fewer than 4 nodes splines the
difference ``zeta - E0`` instead, on the reference's carrier. Where that carrier does not increase
(a component that is zero in the reference, say), the difference cannot be carried: a proposal
with signal there falls back.

The ratio varies on the time scale of the reference's envelope itself, ``|E0| / |dE0/dt|``, which
a dip of ``|E0|`` (a near-null of the detector response, say) makes as short as the dip;
``refine`` adds sample times as nodes there (see :class:`DenseTracks`).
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
            ``native_nodes`` (of the node grid as given, before any refinement, when it has
            none): one increasing ``(N,)`` host array shared by all components.
        edge_margin: [s] See above.
        refine: ``None`` (default): the node grid as given. A tolerance ``k > 0``: once the
            reference's tracks are at the samples, every interval of the grid longer than
            ``k |E0| / |dE0/dt|`` at one of its samples gets sample times as extra nodes, spaced
            by that length (at least one sample apart, growing by at most half from one interval
            to the next). A (component, channel) counts at a sample where ``|E0|`` exceeds ``lo``
            times its local maximum and that maximum exceeds ``1e-3`` of the largest ``|E0|``, so
            an exact zero, a vanishing component or a weak stretch ask for nothing. Each extra
            node costs every proposal one response evaluation and enlarges the node splines
            (``32 K^2`` bytes per distinct set of usable nodes).
        max_nodes: Largest refined grid; :meth:`set_reference` raises ``ValueError`` beyond it.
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
        refine=None,
        max_nodes=4096,
        precision="single",
        signal_floor=1e-2,
        xp=np,
        native_kernel=None,
    ):
        super().__init__(precision=precision, signal_floor=signal_floor, xp=xp)
        if refine is not None and not refine > 0:
            raise ValueError(f"refine must be None or > 0, got {refine}.")
        self._native_kernel = native_kernel
        self._native_plan = None
        self.sample_times = sample_times
        self.node_grid = node_grid
        self.to_domain = to_domain
        self.lo = float(lo)
        self.half_width = int(half_width)
        self.edge_margin = float(edge_margin)
        self.refine = None if refine is None else float(refine)
        self.max_nodes = int(max_nodes)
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
        shape = (dz.shape[0], dz.shape[2], self.times.size)
        if self._native_kernel is not None:
            dh = xp.empty(shape, dtype=self._real)
            coeff = xp.concatenate([term.spline.coefficients(term.node_values(dz))
                                    for term in self._terms], axis=-1)
            self._native_kernel(dh, xp.ascontiguousarray(coeff), *self._native_plan)
            return self.to_domain(self.times, dh)
        dh = xp.zeros(shape, dtype=self._real)
        for term in self._terms:
            dh[:, term.channel] += (term.spline(term.node_values(dz)) * term.dense).real
        return self.to_domain(self.times, dh)

    def _forget_reference(self) -> None:
        super()._forget_reference()
        self.times = self.usable = self.frozen = None
        self._track0 = self._phase0 = self._native = self._terms = self._native_plan = None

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
        if self.refine is not None:
            if native is None:  # local maxima over the given grid, not over the refined one
                native = (nodes, np.abs(asnumpy(tracks0.envelope(nodes)[0])))
            nodes = _refined(nodes, times[inside], envelope, native, self)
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
        if self._native_kernel is not None:
            self._pack_native_plan(list(splines.values()))

    def _pack_native_plan(self, splines):
        xp = self.xp
        ids = {spline: i for i, spline in enumerate(splines)}
        shape = self._track0.shape
        grid_id = np.asarray([ids[t.spline] for t in self._terms], dtype=np.int64).reshape(shape[:2])
        sizes = [t.spline.index.size - 1 for t in self._terms]
        begin = xp.asarray(np.cumsum([0, *sizes], dtype=np.int64))
        # The full reference is already resident. Reuse its allocation for the native
        # multipliers. Only difference terms substitute a carrier, and only after the
        # reference's refinement and anchor calculations have completed.
        factor = self._track0
        for term in self._terms:
            if term.divisor is None:
                factor[term.component, term.channel] = term.dense
        def pack(field):
            arrays = [getattr(s, field) for s in splines]
            if len(arrays) == 1:
                return arrays[0][None, :]
            packed = xp.stack(arrays)
            for i, spline in enumerate(splines):
                setattr(spline, field, packed[i])  # retain views instead of duplicate sample arrays
            return packed
        self._native_plan = (factor, begin, xp.asarray(grid_id), pack("_interval"), pack("_offset"))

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

    def node_values(self, dz):
        y = dz[:, self.component, self.channel, self.spline.index]
        return y if self.divisor is None else y / self.divisor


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

    def coefficients(self, y):
        """Map (R, n) node residuals to (R, 4, n-1) polynomial coefficients."""
        xp, op = get_array_module(y), self._operator
        # one (1, n) x (n, 4 (n - 1)) product per row, so that a row's coefficients do not depend
        # on the batch (a 2-D product of several rows takes another BLAS path than one row's)
        c = xp.matmul(y.real[:, None, :], op)[:, 0] + 1j * xp.matmul(y.imag[:, None, :], op)[:, 0]
        return c.reshape(y.shape[0], 4, self.index.size - 1).astype(self._complex, copy=False)

    def __call__(self, y):
        c = self.coefficients(y)
        value = c[:, 0, self._interval]
        for k in (1, 2, 3):
            value = value * self._offset + c[:, k, self._interval]
        return value


#: A (component, channel) asks for nodes only where its local maximum exceeds this fraction of the
#: largest ``|E0|``.
_RELEVANT = 1e-3
#: The refined intervals grow by at most this fraction from one to the next: a cubic spline
#: carries the curvature of a short interval into a much longer neighbour, where it rings.
_GROWTH = 0.5


def _refined(nodes, times, envelope, native, backend):
    """``nodes`` plus the sample times the envelope rule of ``backend`` (a :class:`DenseTracks`
    with ``refine = k``) asks for. ``times`` ``(M,)``: the samples inside the reference's span;
    ``envelope`` ``(C, nch, M)``: its envelope there; ``native``: ``(times, |E0| (C, nch, N))``
    over which local maxima are taken."""
    if times.size < 2:
        return nodes
    native_times, native_level = native
    peak = maximum_filter1d(native_level, 2 * backend.half_width + 1, axis=-1, mode="nearest")
    floor = _RELEVANT * peak.max()
    need = np.full(times.size, np.inf)  # the longest interval the rule allows at each sample
    for c, ch in np.ndindex(envelope.shape[:2]):
        if not peak[c, ch].max() > floor:
            continue
        e = asnumpy(envelope[c, ch])
        level, local = np.abs(e), np.interp(times, native_times, peak[c, ch])
        rate = np.abs(np.gradient(e, times))
        counts = (level > backend.lo * local) & (local > floor) & (rate > 0)
        need[counts] = np.minimum(need[counts], backend.refine * level[counts] / rate[counts])
    step = np.gradient(times)
    need = np.maximum(need, step)  # at least one sample apart
    # graded: need(t) <= need(t') + _GROWTH |t - t'| (a forward and a backward running minimum)
    ramp = _GROWTH * (times - times[0])
    need = np.minimum.accumulate(need - ramp) + ramp
    need = np.minimum.accumulate((need + ramp)[::-1])[::-1] - ramp
    within = (times > nodes[0]) & (times < nodes[-1])
    t, step, need = times[within], step[within], need[within]
    interval = np.searchsorted(nodes, t, side="right") - 1
    shortest = np.full(nodes.size - 1, np.inf)
    np.minimum.at(shortest, interval, need)
    # one node per `need` along the samples, in the intervals longer than what the rule asks
    count = np.floor(np.cumsum(step / need))
    new = np.flatnonzero(np.diff(count, prepend=0.0) > 0)
    new = new[(np.diff(nodes) > shortest)[interval[new]]]
    gap = np.minimum(t[new] - nodes[interval[new]], nodes[interval[new] + 1] - t[new])
    refined = np.union1d(nodes, t[new[gap > 1e-3 * step[new]]])  # not on a given node
    if refined.size > backend.max_nodes:
        raise ValueError(
            f"The envelope refinement asks for {refined.size} nodes, more than max_nodes = "
            f"{backend.max_nodes}: raise max_nodes or loosen refine."
        )
    return refined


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

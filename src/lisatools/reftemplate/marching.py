"""Forward-marching node grid (Cornish, arXiv:2609.28316, Sec. II.3).

Nodes are placed along a set of carriers so that, between two nodes, every carrier's frequency
moves little and bends little and its amplitude stays nearly linear. The frequency tests are
repeated at the delays of the TDI response, so the grid also suits what the response sees. One
factor ``a`` scales every tolerance.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from numbers import Integral

import numpy as np
from scipy.interpolate import CubicSpline

__all__ = ["ARM_DELAY", "MarchingNodeGrid", "NativeKnotGrid", "marching_grid", "marching_node_grid"]


@dataclass(frozen=True)
class NativeKnotGrid:
    """Keep the first `keep` of each `stride` intrinsic knots for TDI evaluation.

    Both end pairs are always kept for the anchored cubic fits. Positive
    `edge_seconds` keeps every original knot within that duration of either
    end. Times are the binary's own SSB input times before the detector delay.
    """

    stride: int
    edge_seconds: float = 0.0
    keep: int = 1

    def __post_init__(self):
        if isinstance(self.stride, bool) or not isinstance(self.stride, Integral) or self.stride < 1:
            raise ValueError("stride must be a positive integer")
        if not np.isfinite(self.edge_seconds) or self.edge_seconds < 0:
            raise ValueError("edge_seconds must be finite and nonnegative")
        if (isinstance(self.keep, bool) or not isinstance(self.keep, Integral)
                or not 1 <= self.keep <= self.stride):
            raise ValueError("keep must be an integer between one and stride")

    def __call__(self, times, frequencies, amplitudes) -> np.ndarray:
        return self.select_times(np.asarray(times), xp=np)

    def select_times(self, times, *, xp):
        """Select knots on the array backend that owns the binary's times."""
        if times.ndim != 1 or times.size < 4:
            raise ValueError("The native grid must have at least four knots")
        if self.keep == self.stride or times.size == 4:
            return times
        index = xp.arange(times.size)
        edges = (times - times[0] <= self.edge_seconds) | (times[-1] - times <= self.edge_seconds)
        end_pairs = (index < 2) | (index >= times.size - 2)
        return times[edges | end_pairs | (index % self.stride < self.keep)]

#: Light travel time along one LISA arm [s].
ARM_DELAY = 2.5e9 / 299792458.0


def marching_grid(
    freq,
    amp,
    t_lo,
    t_hi,
    *,
    a=1.0,
    delays=(0.0, ARM_DELAY, 2 * ARM_DELAY, 4 * ARM_DELAY),
    cap=1.0e4,
    grow=1.2,
    f_floor=1e-5,
    amp_tol=0.02,
    amp_floor=1e-3,
    dq_min=0.25,
) -> np.ndarray:
    """Increasing nodes from ``t_lo`` to ``t_hi`` [s], marched forward one interval at a time.

    With 0, m, 1 the start, middle and end of an interval ``[q0, q0 + dq]``, it passes when, for
    every carrier and every delay ``d`` (frequencies at ``q - d``, clipped to the span),
    ``|f1 - f0| / fs <= 0.05 a``, ``dfm / fs <= 0.02 a`` and ``(pi / 2) dfm dq <= 0.25 a``, with
    ``fs = max(|f0|, |fm|, |f1|, f_floor)`` and ``dfm = |fm - (f0 + f1) / 2|``; and when the
    magnitude ``A = |amp|`` gives ``|A_m - (A_0 + A_1) / 2| <= amp_tol a max(A_0, A_m, A_1,
    amp_floor max_t A)``, the floor keeping an amplitude that starts or ends at zero from asking
    ever smaller steps. A passing step may grow by ``grow``, a failing one is bisected down to
    ``dq_min``; steps are capped at ``cap a``. The last node is ``t_hi``: a remainder shorter than
    ``dq_min`` joins the interval before it.

    Args:
        freq: ``freq(t) -> (S, len(t))`` frequencies [Hz] of the ``S`` carriers.
        amp: ``amp(t) -> (S, len(t))`` their amplitudes (signed or not); ``max_t A`` is taken
            over ``linspace(t_lo, t_hi, 2049)``.
        t_lo, t_hi: First and last node [s].
        a: Scale of every tolerance; ``a = 1`` is the paper's setting for a track on its own.
        delays: [s] Delays at which the frequency tests are repeated (0, L, 2L, 4L).
    """
    t_lo, t_hi = float(t_lo), float(t_hi)
    if not t_hi > t_lo:
        raise ValueError(f"marching_grid needs t_hi > t_lo; got t_lo={t_lo}, t_hi={t_hi}.")
    _check_steps(a, cap, grow, dq_min)
    delays = np.asarray(delays, dtype=np.float64)[:, None]  # (D, 1)
    level = amp_floor * np.abs(np.asarray(amp(np.linspace(t_lo, t_hi, 2049)))).max(axis=1)

    def passes(q0, dq):
        q = np.array([q0, q0 + 0.5 * dq, q0 + dq])
        f = np.abs(np.asarray(freq(np.clip(q - delays, t_lo, t_hi).ravel())))
        f = f.reshape(-1, delays.size, 3)  # (S, D, 3)
        fs = np.maximum(f.max(axis=-1), f_floor)
        dfm = np.abs(f[..., 1] - 0.5 * (f[..., 0] + f[..., 2]))
        if (
            (np.abs(f[..., 2] - f[..., 0]) / fs > 0.05 * a).any()
            or (dfm / fs > 0.02 * a).any()
            or (0.5 * np.pi * dfm * dq > 0.25 * a).any()
        ):
            return False
        A = np.abs(np.asarray(amp(np.clip(q, t_lo, t_hi))))  # (S, 3)
        scale = np.maximum(A.max(axis=1), level)
        return not (np.abs(A[:, 1] - 0.5 * (A[:, 0] + A[:, 2])) > amp_tol * a * scale).any()

    nodes, dq = [t_lo], cap * a
    while nodes[-1] < t_hi:
        q0 = nodes[-1]
        remaining = t_hi - q0
        dq = _largest_step(passes, q0, min(dq * grow, cap * a, remaining), dq_min)
        nodes.append(t_hi if remaining - dq < dq_min else q0 + dq)
    return np.array(nodes)


#: The keyword settings of :func:`marching_grid` other than ``a``, with their defaults.
_SETTINGS = {
    name: p.default
    for name, p in inspect.signature(marching_grid).parameters.items()
    if p.kind is p.KEYWORD_ONLY and name != "a"
}


class MarchingNodeGrid:
    """A ``node_grid`` for the on-the-fly response (``TDTDIOnFlyWaveformBase``): the marching grid
    of one source's modes, on cubic splines of their sampled frequencies and amplitudes (host
    arrays), from ``times[0]`` to ``times[-1]``.

    The response's output splines need 4 nodes: the steps are capped at a third of the span
    (``cap a <= span / 3``, ``dq_min <= span / 12``). These caps act on spans shorter than
    ``3 cap a`` only (30000 s at ``a = 1`` with the default ``cap``); a longer span's grid is
    :func:`marching_grid`'s.

    Args:
        a: Tolerance factor of :func:`marching_grid`.
        **marching_kwargs: Other keyword arguments of :func:`marching_grid`.

    Raises:
        TypeError: for a keyword that :func:`marching_grid` does not take.
        ValueError: for settings with which the marching would not end (as :func:`marching_grid`).
    """

    def __init__(self, a=1.0, **marching_kwargs):
        unknown = sorted(set(marching_kwargs) - set(_SETTINGS))
        if unknown:
            raise TypeError(f"MarchingNodeGrid: marching_grid takes no keyword {unknown}.")
        settings = {**_SETTINGS, **marching_kwargs}
        _check_steps(a, settings["cap"], settings["grow"], settings["dq_min"])
        self.a, self.marching_kwargs = a, marching_kwargs

    def __call__(self, times, frequencies, amplitudes) -> np.ndarray:
        """``(K,)`` nodes of the modes sampled at ``times (n,)``: ``frequencies``, ``amplitudes``
        ``(S, n)``."""
        span, kwargs = float(times[-1] - times[0]), {**_SETTINGS, **self.marching_kwargs}
        kwargs["cap"] = min(kwargs["cap"], span / (3 * self.a))
        kwargs["dq_min"] = min(kwargs["dq_min"], span / 12)
        freq = CubicSpline(times, frequencies, axis=-1)
        amp = CubicSpline(times, amplitudes, axis=-1)
        return marching_grid(freq, amp, times[0], times[-1], a=self.a, **kwargs)

    def __repr__(self) -> str:
        settings = ", ".join(f"{k}={v!r}" for k, v in {"a": self.a, **self.marching_kwargs}.items())
        return f"{type(self).__name__}({settings})"


def marching_node_grid(a=1.0, **marching_kwargs) -> MarchingNodeGrid:
    """A :class:`MarchingNodeGrid` with tolerance factor ``a`` and the other keyword arguments of
    :func:`marching_grid`."""
    return MarchingNodeGrid(a, **marching_kwargs)


def _check_steps(a, cap, grow, dq_min) -> None:
    """Raise ``ValueError`` unless the marching ends: ``a > 0``, ``cap > 0``, ``grow >= 1`` and
    ``dq_min > 0``."""
    if not (a > 0 and cap > 0 and grow >= 1 and dq_min > 0):
        raise ValueError(
            "marching_grid needs a > 0, cap > 0, grow >= 1 and dq_min > 0; got "
            f"a={a}, cap={cap}, grow={grow}, dq_min={dq_min}."
        )


def _largest_step(passes, q0, trial, dq_min):
    """``trial`` if it passes; else the largest passing step that 40 halvings find between
    ``dq_min`` and ``trial``, or ``dq_min`` itself when even that fails (the floor)."""
    if passes(q0, trial):
        return trial
    lo, hi = dq_min, trial
    if lo < hi and passes(q0, lo):
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if passes(q0, mid) else (lo, mid)
    return min(lo, trial)

"""Synthetic MBHB-like tracks and STFT grids for the ``lisatools.direct_stft`` tests (NumPy only).

:func:`merger_tracks` gives the node values of chirping tracks with a merger, laid out as the
on-the-fly response lays them out for an STFT target: rows shorter than the longest one are
left-padded with zero-envelope knots, and zero anchors (envelope 0, phase repeated) sit one data
sample outside both ends. :func:`grids` gives three STFT grids and :func:`dense_by_scipy` the
dense template through scipy's splines, an independent reference.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.signal.windows import hann
from scipy.special import expit

from lisatools.reftemplate.grid import SegmentGrid
from lisatools.utils.utility import tukey

DAY = 86400.0
DT = 5.0
T0 = 97729089.327664  # awkward non-integer data start, as in the prototype

#: Per family: carrier factor (``m / 2`` of a mode) and amplitude.
FAMILY_FACTOR = (1.0, 1.5)
FAMILY_AMPLITUDE = (1.0, 0.4)
#: Per member: amplitude. Member 0 has an increasing phase (its ``z`` sits at negative
#: frequency, a positive-m mode), member 1 the opposite one (its negative-m partner).
MEMBER_AMPLITUDE = (1.0, 0.35)
CHANNEL_GAIN = np.array([1.0, 0.7, -1.2])
#: Slow modulation of the envelopes: period [s] and depth [rad] of their rotation.
MODULATION_PERIOD = 5 * DAY
MODULATION_DEPTH = 0.8
#: Knot spacing ``clip(alpha (t_merge - t), smallest, largest)`` [s].
KNOT_ALPHA, KNOT_SMALLEST, KNOT_LARGEST = 0.02, 2.0, 0.1 * DAY
#: The tracks stop this many envelope e-folds after the merger.
RINGDOWN_EFOLDS = 25
#: Time scale [s] of the sign change of channel 2 at a null.
NULL_WIDTH = 0.5 * DAY


@dataclass(frozen=True, eq=False)
class TrackNodes:
    """Node values of ``K = 4 R`` components in ``R`` rows (what ``cubic_tracks`` takes), and
    the analytic quantities the tests compare with.

    Components of a row, in order: (member 0, family 0), (member 0, family 1), (member 1,
    family 0), (member 1, family 1); component ``k`` is ``c exp(-1j phi)``.

    Attributes:
        knots: (K, n) [s], strictly increasing.
        envelope: (K, 3, n) complex node values of ``c``.
        phase: (K, n) node values of ``phi`` [rad].
        row, family: (K,) int.
        num_rows: R.
        conj: (K,) bool, ``phi`` increases: ``z`` sits at negative frequency.
        real: (K, n) bool, a node of the signal (neither padding nor anchor).
        frequency: (K, n) [Hz] analytic ``|phi'| / 2 pi`` (meaningful at the real knots).
        rotation: (K, 3, n) [Hz] analytic ``d arg(c) / dt / 2 pi`` (idem).
    """

    knots: np.ndarray
    envelope: np.ndarray
    phase: np.ndarray
    row: np.ndarray
    family: np.ndarray
    num_rows: int
    conj: np.ndarray
    real: np.ndarray
    frequency: np.ndarray
    rotation: np.ndarray


def merger_tracks(
    t_merge=(5.3 * DAY,),
    t_start=(0.4 * DAY,),
    *,
    f_ringdown=0.01,
    tau_ringdown=130.0,
    tau_decay=3 * DT,
    onset=None,
    null=None,
    pad_fraction=0.0,
    pad_phase="linear",
    dt=DT,
    t0=T0,
) -> TrackNodes:
    """Two families x two members x three channels per row, one row per merger time.

    Carrier of family ``f``: ``FAMILY_FACTOR[f]`` times ``2 pi int f22``, with
    ``f22 = f_ringdown (1 + tau / tau_ringdown)^(-3/8)``, ``tau`` a smooth ``max(t_merge - t, 0)``:
    a chirp that saturates at the ringdown frequency. Envelope: ``(1 + tau / tau_ringdown)^(-1/4)``
    rising to the merger, then decaying with e-folding time ``tau_decay``; slow modulations of
    period ``MODULATION_PERIOD`` in size and phase per channel.

    Args:
        t_merge, t_start: (R,) merger time and first knot of each row [s after ``t0``].
        f_ringdown, tau_ringdown: Saturation frequency [Hz] and its time scale [s].
        tau_decay: Envelope e-folding time after the merger [s].
        onset: Length of a raised-cosine onset ramp [s]; None: the envelope jumps at ``t_start``
            (a hard edge, next to zero padding or to the anchor).
        null: Time [s after ``t0``] where channel 2's envelope changes sign; None: no null.
        pad_fraction: Every row is padded to at least this fraction of its knots (in [0, 1)).
        pad_phase: The phase at the padding knots: ``"linear"`` (continued with the first slope,
            as the waveform does) or ``"constant"`` (repeated, as the anchors are).
        dt: Data sampling interval: the padding knots are ``dt`` apart, the anchors ``dt`` out.
        t0: Time of data sample 0 [s].
    """
    t_merge, t_start = np.broadcast_arrays(np.atleast_1d(t_merge), np.atleast_1d(t_start))
    t_null = None if null is None else t0 + null
    rows = [
        _row(t0 + ts, t0 + tm, f_ringdown, tau_ringdown, tau_decay, onset, t_null, t0)
        for ts, tm in zip(t_start.astype(float), t_merge.astype(float))
    ]
    n = max(int(np.ceil(r["knots"].shape[-1] / (1.0 - pad_fraction))) for r in rows)
    linear = {"linear": True, "constant": False}[pad_phase]
    padded = [_left_pad(r, n - r["knots"].shape[-1], dt, linear) for r in rows]
    cat = {key: np.concatenate([p[key] for p in padded]) for key in padded[0]}
    # zero anchors one sample outside both ends: envelope 0, phase repeated
    knots = np.concatenate([cat["knots"][:, :1] - dt, cat["knots"], cat["knots"][:, -1:] + dt], -1)

    def anchored(a, repeat):
        left, right = a[..., :1], a[..., -1:]
        if not repeat:
            left, right = np.zeros_like(left), np.zeros_like(right)
        return np.concatenate([left, a, right], axis=-1)

    num_rows = len(rows)
    return TrackNodes(
        knots=knots,
        envelope=anchored(cat["envelope"], False),
        phase=anchored(cat["phase"], True),
        row=np.repeat(np.arange(num_rows), 4),
        family=np.tile([0, 1, 0, 1], num_rows),
        num_rows=num_rows,
        conj=np.tile([True, True, False, False], num_rows),
        real=anchored(cat["real"], False),
        frequency=anchored(cat["frequency"], False),
        rotation=anchored(cat["rotation"], False),
    )


def _row(t_start, t_merge, f_rd, tau_rd, tau_decay, onset, t_null, t0):
    """Node values of the four components of one row on its own knots."""
    x = _knots(t_start, t_merge, t_merge + RINGDOWN_EFOLDS * tau_decay)
    f22 = _frequency(x, t_merge, f_rd, tau_rd)
    phi22 = _carrier(x, t_merge, f_rd, tau_rd)
    level = (1.0 + _tau(x, t_merge, tau_rd) / tau_rd) ** -0.25 * expit((t_merge - x) / tau_decay)
    if onset is not None:
        level = level * 0.5 * (1.0 - np.cos(np.pi * np.clip((x - t_start) / onset, 0.0, 1.0)))
    omega_u = 2 * np.pi * (x - t0) / MODULATION_PERIOD
    ch = np.arange(3)[:, None]
    gain = CHANNEL_GAIN[:, None] * (1.0 + 0.3 * np.sin(omega_u + ch))  # (3, n)
    if t_null is not None:
        gain[2] = gain[2] * np.tanh((x - t_null) / NULL_WIDTH)
    envelope, phase, frequency, rotation = [], [], [], []
    for member in (0, 1):
        for family in (0, 1):
            arg = omega_u + 0.7 * ch + 0.4 * member + 0.2 * family
            theta = 1.1 * family + 0.5 * member + ch + MODULATION_DEPTH * np.sin(arg)
            size = MEMBER_AMPLITUDE[member] * FAMILY_AMPLITUDE[family] * level * gain
            envelope.append(size * np.exp(1j * theta))
            rotation.append(MODULATION_DEPTH * np.cos(arg) / MODULATION_PERIOD)
            phase.append((1.0 if member == 0 else -1.0) * FAMILY_FACTOR[family] * phi22)
            frequency.append(FAMILY_FACTOR[family] * f22)
    return dict(
        knots=np.tile(x, (4, 1)),
        envelope=np.array(envelope),
        phase=np.array(phase),
        real=np.ones((4, x.size), dtype=bool),
        frequency=np.array(frequency),
        rotation=np.array(rotation),
    )


def _left_pad(row, num, dt, linear):
    """``num`` knots ``dt`` apart before the first one: zero envelope, phase continued linearly
    with the first slope, or held constant."""
    x = row["knots"]
    pad_x = x[:, :1] - dt * np.arange(num, 0, -1)  # (4, num)
    sign = np.sign(row["phase"][:, 1] - row["phase"][:, 0])
    slope = sign * 2 * np.pi * row["frequency"][:, 0] * linear
    pad_phase = row["phase"][:, :1] + slope[:, None] * (pad_x - x[:, :1])
    zeros = np.zeros_like(pad_x)
    return dict(
        knots=np.concatenate([pad_x, x], -1),
        envelope=np.concatenate([np.zeros((4, 3, num), complex), row["envelope"]], -1),
        phase=np.concatenate([pad_phase, row["phase"]], -1),
        real=np.concatenate([zeros.astype(bool), row["real"]], -1),
        frequency=np.concatenate([zeros + row["frequency"][:, :1], row["frequency"]], -1),
        rotation=np.concatenate([np.zeros((4, 3, num)), row["rotation"]], -1),
    )


def _knots(t_start, t_merge, t_end):
    knots = [t_start]
    while knots[-1] < t_end:
        step = KNOT_ALPHA * (t_merge - knots[-1])
        knots.append(knots[-1] + min(max(step, KNOT_SMALLEST), KNOT_LARGEST))
    return np.array(knots)


def _tau(t, t_merge, tau_rd):
    """Smooth ``max(t_merge - t, 0)`` on the scale ``tau_rd``."""
    tau = t_merge - t
    return 0.5 * (tau + np.hypot(tau, tau_rd))


def _frequency(t, t_merge, f_rd, tau_rd):
    return f_rd * (1.0 + _tau(t, t_merge, tau_rd) / tau_rd) ** -0.375


def _carrier(x, t_merge, f_rd, tau_rd):
    """``2 pi int_{x[0]}^{x} f22`` at the knots ``x``: 8-point Gauss-Legendre per interval."""
    nodes, weights = np.polynomial.legendre.leggauss(8)
    mid, half = 0.5 * (x[1:] + x[:-1]), 0.5 * (x[1:] - x[:-1])
    steps = half * (
        _frequency(mid[:, None] + half[:, None] * nodes, t_merge, f_rd, tau_rd) @ weights
    )
    return 2 * np.pi * np.concatenate([[0.0], np.cumsum(steps)])


def grids(
    n_data=8 * 17280,
    nperseg=17280,
    *,
    long_factor=4,
    alpha=0.1,
    dt=DT,
    t0=T0,
    f_min=5e-5,
    f_max=5e-2,
) -> dict:
    """Three STFT grids over ``n_data`` samples, keyed by name.

    ``"tukey"``: contiguous segments of ``nperseg`` samples with a Tukey window of taper
    ``alpha``; ``"tukey_long"``: the same, ``long_factor`` times longer; ``"hann_hop4"``: periodic
    Hann window, a segment every ``nperseg // 4`` samples. The band is the one ``segment_grid``
    keeps for ``[f_min, f_max]``.
    """

    def grid(nper, hop, window):
        freqs = np.arange(nper // 2 + 1) / (nper * dt)
        bin_lo = int(np.searchsorted(freqs, f_min))
        bin_hi = int(np.searchsorted(freqs, f_max, side="right"))
        start = np.arange((n_data - nper) // hop + 1, dtype=np.int64) * hop
        return SegmentGrid(t0, dt, start, nper, np.asarray(window, float), bin_lo, bin_hi - bin_lo)

    long = long_factor * nperseg
    return {
        "tukey": grid(nperseg, nperseg, tukey(nperseg, alpha, xp=np)),
        "tukey_long": grid(long, long, tukey(long, alpha, xp=np)),
        "hann_hop4": grid(nperseg, nperseg // 4, hann(nperseg, sym=False)),
    }


def dense_by_scipy(nodes: TrackNodes, grid: SegmentGrid) -> np.ndarray:
    """``(R, 3, NT, NF)`` dense template: every component through scipy's not-a-knot splines at
    every data sample of its span (zero outside), summed per row, then ``grid.transform``."""
    n_data = int(grid.start[-1]) + grid.nperseg
    times = grid.t0 + np.arange(n_data) * grid.dt
    series = np.zeros((nodes.num_rows, nodes.envelope.shape[1], n_data))
    for k, x in enumerate(nodes.knots):
        i0, i1 = np.searchsorted(times, x[0], "left"), np.searchsorted(times, x[-1], "right")
        t = times[i0:i1]
        c = CubicSpline(x, nodes.envelope[k], axis=-1)(t)
        series[nodes.row[k], :, i0:i1] += (c * np.exp(-1j * CubicSpline(x, nodes.phase[k])(t))).real
    segments = series[:, :, grid.start[:, None] + np.arange(grid.nperseg)]
    return grid.transform(segments)

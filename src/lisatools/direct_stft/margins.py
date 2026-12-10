"""What a grid and a tolerance fix once for the direct STFT: leakage margins, crossfades, the
decimation ladder.

* **Leakage margins** (host NumPy / SciPy, once per grid and tolerance, cached):
  :func:`window_margin`, the bins beyond which a tone seen through the window leaks less than
  ``tol**2`` of its energy; :func:`design_crossfade`, the crossfade between cells and its own
  leakage. :func:`crossfade` and :func:`crossfade_margin` evaluate them on ``xp`` arrays in the
  hot path.
* **The decimation ladder**: :func:`decimation_ladder` lists the usable ``(D, M)`` of a segment
  length, thinned to limit the number of distinct FFT lengths; :func:`pick` gives each cell the
  shortest FFT that holds its band (``xp`` arrays, one ``searchsorted``).
* **Per grid**: :func:`plan_constants` prepares the above for a (grid, tol) on the host and copies
  them to the device once; ``_grid_arrays`` copies the grid's window and segment starts once.
"""

from __future__ import annotations

import hashlib
import warnings
import weakref
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np

__all__ = [
    "PlanConstants",
    "window_margin",
    "design_crossfade",
    "crossfade",
    "crossfade_margin",
    "divisors",
    "decimation_ladder",
    "pick",
    "plan_constants",
]

#: The a-posteriori check: a decimated cell fails when the energy in the outer eighth of its bins
#: exceeds ``KAPPA * tol**2`` times its share of what its (row, segment)'s decimated cells put on
#: the grid's kept bins (``band_energy`` summed over that pair's decimated cells, divided by their
#: number, both after the first pass). The reference energy is capped at the energy
#: of the coherent sum of those cells so destructive interference tightens the check.
#:
#: Known limit: what aliases into a cell is everything outside its M bins, not its outer eighth.
#: For a spectrum flat beyond the edge that is ``8 (D - 1)`` times the outer eighth, so a cell
#: with such a floor just under the threshold can be wrong by up to ``sqrt(8 KAPPA (D - 1))``
#: times its share of ``tol`` (about 1.1 at D = 8, 3.6 at D = 80); steeply falling tails (window
#: leakage, the usual case) alias far less. ``KAPPA`` is calibrated on the cases below, not a bound.
#:
#: Calibration: lowered from the prototype's 10 (through 1, 0.3, 0.15, 0.1, 0.03) to 0.02, where
#: two time-shifted smooth onsets on Hann hop 4 that 0.03 left at 1.05 and 1.51 tol come within
#: tol. Verified on: the synthetic fixtures (4 x 3 grids x tol 1e-3 to 1e-5), smooth onsets, a
#: narrow band, tones at f = 0 and Nyquist, tol 1e-6, the cached MBHB tracks (3 systems x the
#: prototype's 3 grids x tol 1e-4 and 1e-5), and one cached system and one fixture shifted in
#: time by 10 fractions of a segment.
KAPPA = 0.02

_MARGINS: dict = {}  # (window digest, window size, tol, pad) -> margin


def _tail_start(x, nfft, tol):
    """First bin of ``|rfft(x, nfft)|**2`` from which the spectrum, both sides counted, holds at
    most ``tol**2`` of the energy.

    None when no bin does, when ``tol <= 0``, or when the tail gets that small only in the upper
    half of the rfft range: there it is the spectrum wrapping round (every tail vanishes at the
    Nyquist bin), not a decay, and no decimated FFT could hold such a band anyway.
    """
    if tol <= 0:
        return None
    P = np.abs(np.fft.rfft(x, nfft)) ** 2
    ok = 2.0 * np.cumsum(P[::-1])[::-1] / (P[0] + 2.0 * P[1:].sum()) <= tol**2
    start = int(np.argmax(ok))
    return start if ok[start] and start < P.size // 2 else None


def window_margin(window, tol, pad=8):
    """Leakage half-width of the window [bins]: beyond it, a tone seen through ``window`` holds
    less than ``tol**2`` of its energy (spectrum zero-padded ``pad`` times, so between bins too).

    When there is no such half-width below ``N / 4`` (``tol = 0``, or a window whose leakage
    never gets small, such as a boxcar), the margin is ``window.size``, which forces full cadence
    downstream.

    Args:
        window: ``(N,)`` host array (the grid's window).
        tol: Tolerance on the leaked amplitude.

    Returns:
        int, cached by the window's bytes and size, ``tol`` and ``pad``.
    """
    w = np.ascontiguousarray(window, dtype=np.float64)
    key = (hashlib.sha1(w.tobytes()).hexdigest(), w.size, float(tol), pad)
    if key not in _MARGINS:
        start = _tail_start(w, pad * w.size, tol)
        _MARGINS[key] = w.size if start is None else -(-start // pad)
    return _MARGINS[key]


@lru_cache(maxsize=None)
def design_crossfade(tol, tau=4096, pad=16):
    """Crossfade between two cells: the running integral of a Kaiser window, ``beta`` chosen for
    ``tol``.

    A cell whose crossfades are ``tau`` samples long leaks less than ``tol**2`` of its energy beyond
    ``g * N / tau`` bins (worst case: the cell is nothing but its two crossfades); ``beta`` is the
    one with the smallest ``g``, scanned on ``2, 3, ..., 39``. A crossfade of half-width ``h``
    therefore has a margin of ``g * nperseg / (2 h)`` bins; since ``g`` may be ``inf``, callers
    must clamp it to ``nperseg`` in floating point before any integer cast (an infinite margin
    cast to int wraps round and would decimate silently): :func:`crossfade_margin` does that.

    Returns:
        ``(g, table)``: ``g`` float (``inf`` when no ``beta`` meets ``tol``, e.g. ``tol = 0``);
        ``table`` ``(2**16 + 1,)`` read-only host float64, the crossfade on a uniform grid of
        ``[0, 1]``, from 0 to 1. Cached per ``(tol, tau, pad)``.
    """
    from scipy.signal.windows import kaiser

    g, beta = np.inf, 2.0
    for b in np.arange(2.0, 40.0, 1.0):
        cf = np.cumsum(kaiser(tau, b))
        cf /= cf[-1]
        start = _tail_start(np.concatenate([cf, 1.0 - cf]), pad * 2 * tau, tol)
        if start is not None and start / (2.0 * pad) < g:
            g, beta = start / (2.0 * pad), b
    table = np.concatenate([[0.0], np.cumsum(kaiser(1 << 16, beta))])
    table /= table[-1]
    table.flags.writeable = False
    return float(g), table


def crossfade_margin(g, nperseg, h, xp):
    """Leakage margin [bins] of crossfades of half-width ``h``: ``ceil(min(g * nperseg / (2 h),
    nperseg))``, clamped in floating point before the integer cast (``g`` may be ``inf``).

    Args:
        g: From :func:`design_crossfade`.
        h: int ``xp`` array of any shape, crossfade half-widths [samples]; 0 means no crossfade on
            that side and gives 0.

    Returns:
        int64 ``xp`` array of the shape of ``h``.
    """
    h = xp.asarray(h)
    margin = xp.where(h > 0, g * nperseg / (2.0 * xp.maximum(h, 1)), 0.0)
    return xp.ceil(xp.minimum(margin, nperseg)).astype(xp.int64)


def crossfade(table, u, xp):
    """The crossfade at ``u`` (any shape): 0 for ``u <= 0``, 1 for ``u >= 1``, linear between the
    points of ``table`` (from :func:`design_crossfade`; pass it already on ``xp`` to copy it once).

    Across a cell boundary with crossfade half-width ``h``, sample ``n`` has ``u = (n - (a - h) +
    0.5) / (2 h)`` (``a`` the boundary): the cell on the right takes ``crossfade(table, u, xp)`` and
    the one on the left ``1 - crossfade(table, u, xp)`` at the same ``u``, so the two add to one
    exactly.
    """
    t = xp.asarray(table)
    x = xp.clip(u, 0.0, 1.0) * (t.size - 1)
    i = xp.minimum(xp.floor(x).astype(xp.int64), t.size - 2)
    return t[i] + (t[i + 1] - t[i]) * (x - i)


def divisors(n):
    """Divisors of ``n``, ascending, as a host int64 array."""
    d = np.arange(1, int(np.sqrt(n)) + 1)
    d = d[n % d == 0]
    return np.unique(np.concatenate([d, n // d]))


def decimation_ladder(nperseg, min_length=16, ratio=1.4):
    """The FFT lengths a cell may use: ``(D, M)`` with ``D`` a divisor of ``nperseg`` and
    ``M = nperseg // D``.

    The decimated lengths are divisors ``M`` with ``min_length <= M <= nperseg / ratio``: the
    shortest of them, then each next the shortest at least ``ratio`` times longer; the ladder
    always ends with full cadence, ``(1, nperseg)``. Consecutive lengths thus differ by at least
    ``ratio``, which bounds the number of distinct FFT lengths (one batched FFT each); a cell's FFT
    is longer than it needs by up to one ladder step ``M[k + 1] / M[k]``. Every ``nperseg`` is
    accepted: when no decimated length exists (a prime) the ladder is ``(1, nperseg)`` alone,
    every cell is at full cadence, and a warning says so.

    Returns:
        ``(D, M)``: ``(L,)`` host int64 each, ``M`` increasing (``D`` decreasing).
    """
    n = int(nperseg)
    lengths = []
    for m in divisors(n)[:-1]:  # proper divisors, ascending (host, once per grid)
        if min_length <= m and ratio * m <= n and (not lengths or m >= ratio * lengths[-1]):
            lengths.append(int(m))
    if not lengths:
        warnings.warn(
            f"nperseg = {n} allows no decimation (min_length = {min_length}, ratio = {ratio}):"
            " every cell will be at full cadence (the dense construction)",
            stacklevel=2,
        )
    M = np.array(lengths + [n], dtype=np.int64)
    return n // M, M


def pick(ladder, need, xp):
    """``(D, M)`` of the shortest ladder FFT with ``M >= need``; full cadence (``D = 1``) when
    none shorter than ``nperseg`` fits.

    Args:
        ladder: ``(D, M)`` from :func:`decimation_ladder` (pass it already on ``xp`` to copy it
            once).
        need: int ``xp`` array of any shape, the bins each cell needs.

    Returns:
        ``(D, M)``: ``xp`` arrays of the shape of ``need``.
    """
    D, M = (xp.asarray(a) for a in ladder)
    i = xp.minimum(xp.searchsorted(M, need), M.size - 1)
    return D[i], M[i]


@dataclass(frozen=True, eq=False)  # array fields: equality is identity
class PlanConstants:
    """What the planner and the executor need of a (grid, tol), prepared once on the host.

    Attributes:
        margin: :func:`window_margin` of the grid's window [bins].
        g: The crossfades' leakage constant of :func:`design_crossfade`.
        table: Its crossfade table, on ``xp``.
        ladder: :func:`decimation_ladder` of ``nperseg``, ``(D, M)`` on ``xp``.
        guard: Optional packed window response (table starts, last radii, guard powers and squared reconstruction errors),
            one row per ladder stride greater than two.
    """

    margin: int
    g: float
    table: Any
    ladder: tuple
    guard: tuple | None = None


#: Per grid (a ``SegmentGrid`` hashes by identity), for as long as it lives: its device arrays and
#: its :class:`PlanConstants` per tolerance, per array module and device.
_PER_GRID: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def _device(xp):
    """The cache key of an array module and its current device (the one NumPy / CuPy
    difference of this module)."""
    return xp, None if xp is np else xp.cuda.runtime.getDevice()


def _grid_arrays(grid, xp):
    """``(window (N,) float64, start (NT,) int64)`` of the grid on ``xp``, copied once per grid
    (and per GPU)."""
    cache = _PER_GRID.setdefault(grid, {})
    key = ("arrays", _device(xp))
    if key not in cache:
        cache[key] = (xp.asarray(grid.window), xp.asarray(grid.start))
    return cache[key]


def _integral(power, mid):
    """Antiderivative from mid, so small tails retain precision."""
    return np.concatenate(
        (
            -np.cumsum(power[:mid][::-1], axis=0)[::-1],
            np.zeros((1, power.shape[1])),
            np.cumsum(power[mid:], axis=0),
        )
    )


def _tone_response(window, stride, full_fft, norm, full_integral):
    """Worst guard energy and reconstruction error over integer and fractional offsets.

    Per tone, compare the complex folded spectrum against the full-rate window
    on the represented bins, and include the true power outside them. This counts
    coherent addition of aliased sidelobes. Each column shifts a tone by 1/8 bin.
    """
    N, pad = full_fft.shape
    M = N // stride
    coarse = stride * np.fft.fft(window[::stride], pad * M).reshape(M, pad)
    power = abs(coarse) ** 2
    energy = power.sum(axis=0)
    edge = 7 * M // 16
    if norm == 0 or np.any(energy == 0):
        return np.full(edge, np.inf), np.full(edge, np.inf)
    guard = _integral(power / energy, M // 2)
    bins = np.arange(-M, M)
    alias = _integral(abs(coarse[bins % M] - full_fft[bins % N]) ** 2 / norm, M)
    radius = np.arange(edge)

    def loss(shift):
        outer = guard[M - edge - shift + 1] - guard[edge - shift]
        lo = -(M // 2) - shift
        hi = lo + M
        inside = alias[M + hi] - alias[M + lo]
        outside = full_integral[N + lo] - full_integral[hi]
        return outer.max(axis=1), (inside + outside).max(axis=1)

    plus, minus = loss(radius), loss(-radius)
    return tuple(np.maximum.accumulate(np.maximum(a, b)) for a, b in zip(plus, minus))


@lru_cache(maxsize=8)
def _window_guards(window_bytes, strides):
    """Packed lookups shared by grids with the same window and FFT ladder."""
    window = np.frombuffer(window_bytes, dtype=np.float64)
    usable = [d for d in strides if d > 2]
    if not usable:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), np.empty(0), np.empty(0)
    N = window.size
    full = np.fft.fft(window, 8 * N).reshape(N, 8)
    norm = N * np.dot(window, window)
    integral = _integral(abs(full) ** 2 / (norm if norm else 1.0), N // 2)
    guards, errors = zip(*[_tone_response(window, d, full, norm, integral) for d in usable])
    sizes = np.asarray([t.size for t in guards], dtype=np.int64)
    return sizes.cumsum() - sizes, sizes - 1, np.concatenate(guards), np.concatenate(errors)


def plan_constants(grid, tol, xp) -> PlanConstants:
    """The :class:`PlanConstants` of a (grid, tol), computed on the host and copied to ``xp`` once
    per grid, tolerance and device. A grid whose ``nperseg`` allows no decimation warns here,
    once per grid and tolerance (:func:`decimation_ladder`)."""
    cache = _PER_GRID.setdefault(grid, {})
    key = ("constants", float(tol), _device(xp))
    if key not in cache:
        g, table = design_crossfade(float(tol))
        D, M = decimation_ladder(grid.nperseg)
        margin = window_margin(grid.window, float(tol))
        guard_key = ("window_guards", _device(xp))
        if guard_key not in cache:
            host = _window_guards(np.asarray(grid.window, dtype=np.float64).tobytes(), tuple(D))
            cache[guard_key] = tuple(xp.asarray(a) for a in host) if host[0].size else None
        cache[key] = PlanConstants(
            margin, g, xp.asarray(table), (xp.asarray(D), xp.asarray(M)), cache[guard_key]
        )
    return cache[key]

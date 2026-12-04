"""Planning of the direct STFT: how each piece of a segment is transformed.

A segment of ``N = nperseg`` samples is cut into *cells*, each weighted by ``window * crossfade``
(the crossfades of neighbouring cells add to one, so the cells sum to the windowed segment). A cell
is heterodyned to a bin ``j_c``, sampled every ``D``-th sample and transformed with an FFT of
``M = N / D`` points, whose outputs are the segment's bins ``j_c + m``; or, when no decimation
holds its band, it is done at full cadence (``D = 1``). This module holds the three pieces that
decide this:

* **Leakage margins** (host NumPy / SciPy, once per grid and tolerance, cached):
  :func:`window_margin`, the bins beyond which a tone seen through the window leaks less than
  ``tol**2`` of its energy; :func:`design_crossfade`, the crossfade between cells and its own
  leakage. :func:`crossfade` and :func:`crossfade_margin` evaluate them on ``xp`` arrays in the
  hot path.
* **The decimation ladder**: :func:`decimation_ladder` lists the usable ``(D, M)`` of a segment
  length, thinned to limit the number of distinct FFT lengths; :func:`pick` gives each cell the
  shortest FFT that holds its band (``xp`` arrays, one ``searchsorted``).
* **The planner** (``plan``): the cells of every live (row, family, segment), with their band,
  crossfades, ``D`` and ``j_c``, as a flat table of ``xp`` arrays.
"""

from __future__ import annotations

import hashlib
import warnings
from functools import lru_cache

import numpy as np

__all__ = [
    "window_margin",
    "design_crossfade",
    "crossfade",
    "crossfade_margin",
    "divisors",
    "decimation_ladder",
    "pick",
]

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

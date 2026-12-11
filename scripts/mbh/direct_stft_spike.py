"""SPIKE (feasibility prototype, CPU only): the STFT template of an MBHB built directly from its sparse
per-mode tracks, WITHOUT the full-cadence time series.

Short-time-Fourier analogue of the "templates without waveforms" of Cornish, arXiv:2609.28316 (Sec. II.6,
partitioned heterodyned FFT blocks, and Sec. II.5, the full-cadence endpoint), which targets the WDM basis.

Input
-----
``PhenomTHMTDIOnFlyWaveform`` (phentax modes, ``coarse_grain=True``) gives, per sub-source s (a mode or a
negative-m partner) and TDI channel X, on ~5000 sparse nodes: a slow complex envelope ``c_sX`` and a fast
real carrier phase ``phi_s`` (``TDTDIOutput``). The real channel is ``h_X(t) = sum_s Re z_sX(t)`` with
``z_sX = c_sX exp(-1j phi_s)``. Today these splines are evaluated at every data sample and the series is
windowed and Fourier transformed per segment (``dense_reference`` here). The per-mode output is not
returned by the wrapper: it is intercepted with a recording subclass (``generate_track_nodes``).

The STFT grid is an input (:class:`Grid`): segment start samples, ``nperseg`` = N, a window of N samples,
``dt``, a band, plus the time of sample 0 and the number of data samples. Reference transform of a real
series: ``dt * rfft(window * x[start : start + N])`` at the bins ``j / (N dt)`` inside the band, zero-padded
past the end of the data.

Method (``direct_stft_from_tracks``)
------------------------------------
* Sign convention. ``phi`` grows for the positive-m modes, so their ``z`` sits at NEGATIVE frequency and
  ``conj(z)`` at positive frequency; for the negative-m partners it is the other way round. Since
  ``Re z = Re conj(z)``, every sub-source is replaced by the one of ``z, conj(z)`` at positive frequency
  (``zt``), and a mode and its partner, which then share one frequency track, are summed into a *family*
  before any transform. The real channel needs ``(Z[j] + conj(Z[-j])) / 2`` with Z the DFT of ``window * zt``:
  bins computed at negative j (a track within the leakage margin of f = 0) are folded back, modulo N.
* Heterodyne + decimate (the suggested method). Over a stretch of a segment the track occupies the bins
  ``[nu_lo T, nu_hi T]`` (T = N dt; nu from the carrier's derivative plus the envelope's rotation). With a
  margin on both sides the band is M_need bins wide, centred on the integer bin ``j_c``. Multiply by
  ``exp(-2 pi i j_c n / N)``, keep every D-th sample (D the largest divisor of N with M = N / D >= M_need),
  FFT of length M: its outputs are the segment's bins ``j_c + m``, m in [-M/2, M/2), because the duration
  and hence the bin spacing are unchanged. The only error is the alias of what lies outside the band.
* Margin. From a tolerance ``tol``: the window's own leakage half-width (``window_margin``, from the
  zero-padded spectrum of the window array), an envelope term ``ln(1 / tol) * max|dc/dt| / max|c| / 2 pi``,
  and the leakage of the crossfades below. Or given in bins (``margin_bins``, the plain suggestion).
* Time partition (the improvement that makes long segments and the merger work). A segment is cut into
  cells whose weights are ``window * crossfade``, the crossfades of neighbours adding to one (running
  integral of a Kaiser window, chosen for ``tol``), so the cells sum to the segment exactly. Each cell gets
  its own band, ``j_c`` and D. Cells are found by bisection, halving a cell when that lowers
  ``evaluations + fft_weight * FFT points`` (``fft_weight`` is a guess of what an FFT point costs next to
  an evaluation, not a measurement). A cell that would need D = 1 (the merger, or the place where
  the track starts with a jump) is not heterodyned: all families add ``weight * Re zt`` at full cadence
  into ONE buffer per segment, transformed once per channel. That is the paper's "endpoint".
* A-posteriori check (``refine``). A cell whose outermost bins still hold energy was given too small a
  band (the a-priori band is unreliable near the merger): it is redone with twice the band.

What is measured (``main``; tables in ``direct_stft_out/``)
---------------------------------------------------------
Against the dense reference, per grid: relative L2 error overall and per segment, ``sqrt(<d|d>)`` next to
``sqrt(<h|h>)`` with a rough TDI-X noise shape (``lisa_psd_x``) on every channel, and two cost proxies:
*evaluations* (one sub-source at one time: 1 carrier + nch complex envelope cubic evaluations + 1 complex
exponential) and *FFT points* (summed lengths times channels; a complex point counted as two real ones in
the ratios). In a real implementation the heterodyne factor merges into the carrier's exponential and the
planner reads first derivatives at the nodes, which the cubics already hold; neither is counted. No timing
claim is made: the wall times printed are those of numpy with Python loops and say nothing about a device.

Grids: contiguous Tukey segments of 1 and 7 days, Hann segments of 1 day with hop N / 4.

Findings (1e6 + 5e5 solar masses, 30 d at 5 s, merger at day 20; the tables hold the numbers)
---------------------------------------------------------------------------------------------
* The plain suggestion (one heterodyned, decimated FFT per family and segment) is right on segments that
  hold only inspiral: with the margin at the window's leakage half-width its error is about ``tol``. It is
  wrong where the merger or the start of the track lies inside the segment: the band taken from the
  carrier's derivative is too narrow there, and the track starts with a jump.
* With the time partition and the check the error is about ``tol`` per segment on every grid tried, at a
  few percent of the dense evaluations. The summed FFT lengths do NOT drop much: a segment that holds the
  start or the merger still needs one full-length real FFT per channel, as the dense construction does.
* The plan (cells, D) is a discrete function of the track, so the error jumps by about its own size when
  the plan changes (table PLAN JITTER); the template itself stays within ``tol`` of the dense one.

    PYTHONPATH=<bbhx overlay>:<phentax src> .venv/bin/python scripts/mbh/direct_stft_spike.py
    ... --tukey-alpha 0.01            # a sharper window
    ... --tmerge-days 19.6            # merger inside a 1-day segment rather than on its edge
    ... --m1 3e5 --m2 1.5e5           # lighter: longer than the data, modes cross the TDI null at 0.03 Hz

The track nodes of a system are cached in ``direct_stft_out/cache/`` (the on-the-fly call needs ~5 GB and
a JAX compile; everything after it runs from the cache in a few hundred MB).
"""
import argparse
import os
import sys
import time
from dataclasses import dataclass
from functools import lru_cache

sys.modules.setdefault("scienceplots", None)
import numpy as np
from scipy.interpolate import CubicSpline

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "direct_stft_out")
DAY = 86400.0
T0 = 97729089.327664          # awkward non-integer data start, as in the other MBH spikes
DT = 5.0
BASE_PHENTAX = dict(higher_modes=[21, 33, 44], include_negative_modes=True, t_low_fit=True, coarse_grain=True,
                    atol=1e-12, rtol=1e-12)


def host(a):
    return a.get() if hasattr(a, "get") else np.asarray(a)


# ----------------------------------------------------------------------------------------------
# the tracks
# ----------------------------------------------------------------------------------------------
def generate_track_nodes(args):
    """Run ``PhenomTHMTDIOnFlyWaveform`` once and intercept its per-mode output (``TDTDIOutput``).

    Returns ``x`` (S, n) node times, ``c`` (S, nch, n) complex envelope and ``phi`` (S, n) carrier phase.
    """
    import lisatools.sources.waveformbase as wb
    from lisatools.detector import EqualArmlengthOrbits
    from lisatools.domains import TDSettings
    from lisatools.sources.bbh.waveform import PhenomTHMTDIOnFlyWaveform

    class Rec(wb.TDTDIonTheFly):
        last = None

        def __call__(self, *a, **k):
            out = super().__call__(*a, **k)
            Rec.last = out
            return out

    wb.TDTDIonTheFly = Rec
    N = int(round(args.data_days * DAY / DT))
    td = TDSettings(N, DT, t0=T0, force_backend="cpu")
    B = PhenomTHMTDIOnFlyWaveform(
        waveform_kwargs=dict(BASE_PHENTAX), Tobs=args.data_days * DAY, waveform_t0=T0, data_td_settings=td,
        tdi_generation="2nd generation", tdi_channels="XYZ", sampling_frequency=1.0 / DT,
        orbits=EqualArmlengthOrbits(force_backend="cpu"), start_freq=args.start_freq, use_reference_time=True,
        force_backend="cpu", merger_response="onfly", response_epoch=None)
    theta = [args.m1, args.m2, args.s1z, args.s2z, args.dist, 0.7, 1.0, 0.4, 1.3, -0.35, args.tmerge_days * DAY]
    tic = time.perf_counter()
    sig = B.get_td_signals(*[np.atleast_1d(v) for v in theta], td_settings=td)
    print(f"on-the-fly template call (with the JAX compile): {time.perf_counter() - tic:.1f} s")
    o = Rec.last
    x, c, phi = host(o.x), host(o._tdi_amp) * np.exp(-1j * host(o._tdi_phase)), host(o._phase_ref)
    # the wrapper's own full-cadence series against the same nodes through scipy's splines (what this
    # script calls the dense reference): they must agree for the comparison below to mean anything
    own = host(sig[0].arr if hasattr(sig, "__getitem__") else sig.arr)
    times = T0 + np.arange(N) * DT
    mine = np.zeros_like(own)
    for s in range(x.shape[0]):
        i0, i1 = np.searchsorted(times, x[s, 0], side="left"), np.searchsorted(times, x[s, -1], side="right")
        mine[:, i0:i1] += (CubicSpline(x[s], c[s], axis=-1)(times[i0:i1])
                           * np.exp(-1j * CubicSpline(x[s], phi[s])(times[i0:i1]))).real
    check = float(np.linalg.norm(mine - own) / np.linalg.norm(own))
    print(f"wrapper series against the scipy splines of its nodes: relative L2 difference {check:.2e}")
    return x, c, phi, check


class Tracks:
    """Per sub-source s: complex envelope ``c`` (nch curves) and carrier phase ``phi`` on sparse nodes.

    The complex track is ``z_s(t) = c_s(t) exp(-1j phi_s(t))`` and the real channel ``sum_s Re z_s``.
    Outside ``[x[s, 0], x[s, -1]]`` the sub-source is zero.

    Sub-sources are grouped into *families* that share one frequency track up to its sign (a mode and
    its negative-m partner). Since ``Re z = Re conj(z)``, a member whose ``z`` sits at negative frequency
    is replaced by its conjugate, and a family is the sum ``zt_F = sum_s zt_s`` of positive-frequency
    tracks with ``sum_s Re z_s = Re zt_F``.

    The frequencies and rates used to plan the transforms are taken at the nodes only (first derivatives
    of the cubics there: no extra spline evaluation is needed for them in a real implementation).
    """

    def __init__(self, x, c, phi):
        self.x, self.c, self.phi = x, c, phi
        self.S, self.nch, self.n = c.shape
        self.c_spl = [CubicSpline(x[s], c[s], axis=-1) for s in range(self.S)]
        self.phi_spl = [CubicSpline(x[s], phi[s]) for s in range(self.S)]
        self.lo, self.hi = x[:, 0].copy(), x[:, -1].copy()
        # at the nodes: signed frequency of z [Hz] (carrier, plus the rotation of the envelope where the
        # envelope is not small), |c| and |dc/dt|
        nu_c = np.array([-self.phi_spl[s].derivative()(x[s]) / (2 * np.pi) for s in range(self.S)])
        self.conj = np.median(nu_c, axis=1) < 0             # z at negative frequency: use conj(z)
        self.amp = np.abs(c)                                # (S, nch, n)
        self.damp = np.empty_like(self.amp)
        nu_lo, nu_hi = np.empty_like(nu_c), np.empty_like(nu_c)
        for s in range(self.S):
            dc = self.c_spl[s].derivative()(x[s])
            self.damp[s] = np.abs(dc)
            rate = (dc * np.conj(c[s])).imag / np.maximum(self.amp[s] ** 2, 1e-300) / (2 * np.pi)
            big = self.amp[s] > 1e-3 * self.amp[s].max(axis=-1, keepdims=True)
            lo_, hi_ = nu_c[s] + np.where(big, rate, 0.0).min(axis=0), nu_c[s] + np.where(big, rate, 0.0).max(axis=0)
            nu_lo[s], nu_hi[s] = (-hi_, -lo_) if self.conj[s] else (lo_, hi_)
        # families: same nodes and same |carrier frequency|
        self.families = []
        for s in range(self.S):
            for fam in self.families:
                r = fam[0]
                if (np.array_equal(x[s], x[r])
                        and np.allclose(np.abs(nu_c[s]), np.abs(nu_c[r]), rtol=1e-9, atol=1e-12)):
                    fam.append(s)
                    break
            else:
                self.families.append([s])
        self.fam_nu_lo = [np.min(nu_lo[f], axis=0) for f in self.families]      # (n,) each, positive tracks
        self.fam_nu_hi = [np.max(nu_hi[f], axis=0) for f in self.families]
        i_pk = np.unravel_index(np.argmax(self.amp), self.amp.shape)
        self.t_peak = float(x[i_pk[0], i_pk[2]])            # time of the largest envelope (the merger)

    def eval_family(self, f, t):
        """``zt_F`` at the times ``t``: (nch, len(t)) complex. Per member and per time: one carrier and nch
        envelope spline evaluations and one complex exponential."""
        out = 0.0
        for s in self.families[f]:
            z = self.c_spl[s](t) * np.exp(-1j * self.phi_spl[s](t))
            out = out + (np.conj(z) if self.conj[s] else z)
        return out

    def _nodes(self, f, ta, tb):
        xs = self.x[self.families[f][0]]
        return (max(int(np.searchsorted(xs, ta, side="right")) - 1, 0),
                min(int(np.searchsorted(xs, tb, side="left")), self.n - 1) + 1)

    def freq_range(self, f, ta, tb):
        """Smallest and largest frequency of ``zt_F`` over ``[ta, tb]`` [Hz], from the bracketing nodes."""
        i0, i1 = self._nodes(f, ta, tb)
        return float(self.fam_nu_lo[f][i0:i1].min()), float(self.fam_nu_hi[f][i0:i1].max())

    def am_rate(self, f, ta, tb):
        """Largest ``max |dc/dt| / max |c|`` over the members and channels on ``[ta, tb]`` [1/s]: the rate at
        which the envelope changes, in units of its own size there."""
        i0, i1 = self._nodes(f, ta, tb)
        fam = self.families[f]
        return float((self.damp[fam][..., i0:i1].max(axis=-1)
                      / np.maximum(self.amp[fam][..., i0:i1].max(axis=-1), 1e-300)).max())

    def edge_is_hard(self, f, t_edge, ta, tb, tol):
        """Whether the family's envelope at ``t_edge`` (where the track starts or stops inside a segment) is
        more than ``tol`` of its largest size on ``[ta, tb]``: the signal then jumps there."""
        i0, i1 = self._nodes(f, ta, tb)
        fam = self.families[f]
        big = self.amp[fam][..., i0:i1].max(axis=-1)                                       # (members, nch)
        at = np.array([np.abs(self.c_spl[s](t_edge)) for s in fam])
        return bool((at > tol * big).any())


# ----------------------------------------------------------------------------------------------
# the STFT grid, its reference transform and the inner product
# ----------------------------------------------------------------------------------------------
@dataclass
class Grid:
    """An STFT grid. Segment k holds the samples ``starts[k] .. starts[k] + nperseg - 1`` of a series
    sampled at ``t0 + n dt``, ``n < n_data`` (zero beyond); its spectrum is ``dt * rfft(window * x_k)``
    at the bins ``j / (nperseg dt)`` inside ``[f_min, f_max]``."""
    name: str
    starts: np.ndarray
    nperseg: int
    window: np.ndarray
    dt: float
    f_min: float
    f_max: float
    t0: float
    n_data: int

    @property
    def bins(self):
        T = self.nperseg * self.dt
        j_lo = int(np.ceil(self.f_min * T - 1e-9))
        j_hi = min(int(np.floor(self.f_max * T + 1e-9)), self.nperseg // 2)
        return j_lo, j_hi

    @property
    def freqs(self):
        j_lo, j_hi = self.bins
        return np.arange(j_lo, j_hi + 1) / (self.nperseg * self.dt)


def dense_reference(tracks, grid):
    """The dense construction: every sub-source's splines at every data sample inside its span, summed,
    then ``dt * rfft(window * x[start : start + nperseg])`` per segment.

    Returns the spectra (nch, nseg, nbins), the number of (sub-source, sample) evaluations, and the same
    number per segment (a sample is counted in every segment that holds it)."""
    h = np.zeros((tracks.nch, grid.n_data))
    times = grid.t0 + np.arange(grid.n_data) * grid.dt
    num = 0
    cover = np.zeros(grid.n_data + grid.nperseg, dtype=np.int64)        # sub-sources alive at each sample
    for s in range(tracks.S):
        i0 = int(np.searchsorted(times, tracks.lo[s], side="left"))
        i1 = int(np.searchsorted(times, tracks.hi[s], side="right"))
        h[:, i0:i1] += (tracks.c_spl[s](times[i0:i1]) * np.exp(-1j * tracks.phi_spl[s](times[i0:i1]))).real
        num += i1 - i0
        cover[i0:i1] += 1
    j_lo, j_hi = grid.bins
    out = np.zeros((tracks.nch, grid.starts.size, j_hi - j_lo + 1), dtype=complex)
    per_seg = np.zeros(grid.starts.size, dtype=np.int64)
    for k, st in enumerate(grid.starts):
        seg = np.zeros((tracks.nch, grid.nperseg))
        e = min(st + grid.nperseg, grid.n_data)
        if e > st:
            seg[:, :e - st] = h[:, st:e]
        out[:, k] = grid.dt * np.fft.rfft(seg * grid.window, axis=-1)[:, j_lo:j_hi + 1]
        per_seg[k] = cover[st:st + grid.nperseg].sum()
    return out, num, per_seg


def lisa_psd_x(f):
    """Rough TDI-X-like noise shape (SciRDv1 OMS + acc), as in ``mbh_onfly_vs_pyresponse_repro.py``."""
    f = np.maximum(f, 1e-6)
    L, c = 2.5e9, 299792458.0
    soms = (15e-12) ** 2 * (1 + (2e-3 / f) ** 4) * (2 * np.pi * f / c) ** 2
    sacc = (3e-15) ** 2 * (1 + (0.4e-3 / f) ** 2) * (1 + (f / 8e-3) ** 4) / (2 * np.pi * f * c) ** 2
    x = 2 * np.pi * f * L / c
    return 16 * np.sin(x) ** 2 * (soms + (3 + np.cos(2 * x)) * sacc)


def inner_weights(grid):
    """Weights ``W`` (nbins,) with ``<a|b> = sum_{ch, seg, bin} Re(a conj(b)) W``: ``4 df / S(f)``, divided
    by the mean over the data of ``sum_k window_k(t)^2`` so that overlapping segments are not counted twice."""
    cover = np.zeros(grid.n_data + grid.nperseg)
    for st in grid.starts:
        cover[st:st + grid.nperseg] += grid.window ** 2
    norm = cover[:grid.n_data].mean()
    return 4.0 / (grid.nperseg * grid.dt) / lisa_psd_x(grid.freqs) / norm


def inner(a, b, W):
    return float(np.sum((a * np.conj(b)).real * W))


# ----------------------------------------------------------------------------------------------
# leakage margins
# ----------------------------------------------------------------------------------------------
def window_margin(window, tol, pad=8):
    """Bins K beyond which the window's spectrum (zero-padded: between the bins too) holds less than
    ``tol**2`` of its energy: the leakage half-width of a tone seen through the window. A window whose
    tail never gets that small (a boxcar) returns ``window.size``, which forces full cadence."""
    P = np.abs(np.fft.rfft(window, pad * window.size)) ** 2
    ok = 2.0 * np.cumsum(P[::-1])[::-1] / (P[0] + 2.0 * P[1:].sum()) <= tol ** 2
    return int(np.ceil(np.argmax(ok) / pad)) if ok.any() else window.size


@lru_cache(maxsize=None)
def design_crossfade(tol, tau=4096, pad=16):
    """Crossfade between two cells: the running integral of a Kaiser window of parameter ``beta``.

    Returns ``(g, table)``: a cell whose crossfades are ``tau`` samples long leaks less than ``tol**2`` of
    its energy beyond ``g * nperseg / tau`` bins (worst case: the cell is nothing but its two crossfades);
    ``table`` holds the crossfade on ``[0, 1]``. ``beta`` is the one with the smallest ``g``.
    """
    from scipy.signal.windows import kaiser
    best = None
    for beta in np.arange(2.0, 40.0, 1.0):
        cf = np.cumsum(kaiser(tau, beta))
        cf /= cf[-1]
        P = np.abs(np.fft.rfft(np.concatenate([cf, 1.0 - cf]), pad * 2 * tau)) ** 2
        ok = 2.0 * np.cumsum(P[::-1])[::-1] / (P[0] + 2.0 * P[1:].sum()) <= tol ** 2
        g = np.argmax(ok) / (2.0 * pad) if ok.any() else np.inf
        if best is None or g < best[0]:
            best = (g, beta)
    g, beta = best
    table = np.concatenate([[0.0], np.cumsum(kaiser(1 << 16, beta))])
    return float(g), table / table[-1]


def crossfade(table, u):
    """The crossfade at ``u`` in [0, 1] (0 before, 1 after)."""
    return np.interp(u, np.linspace(0.0, 1.0, table.size), table)


# ----------------------------------------------------------------------------------------------
# the direct construction
# ----------------------------------------------------------------------------------------------
def divisors(n):
    d = [i for i in range(1, int(np.sqrt(n)) + 1) if n % i == 0]
    return np.array(sorted(set(d + [n // i for i in d])))


def plan_cells(a0, e0, cell_cost, min_block, exhaustive=False):
    """Cut the samples ``[a0, e0)`` of a segment into cells by bisection: a cell is halved when that lowers
    the summed ``cell_cost(a, e, h_l, h_r)`` (crossfade half-widths taken as half the cell, the most a cell
    allows), down to ``min_block`` samples. Top-down and greedy by default (a cell whose two halves are not
    cheaper is kept); ``exhaustive`` compares with the best partition of each half instead, which costs
    ``2 (e0 - a0) / min_block`` cost evaluations. Then cells more than twice as long as a neighbour are
    halved too, because a crossfade is half as long as the shorter of its two cells. Returns the boundaries."""

    def cost(a, e):
        L = e - a
        return cell_cost(a, e, L // 2 if a > a0 else 0, L // 2 if e < e0 else 0)

    def greedy(a, e, whole):
        if e - a < 2 * min_block:
            return [a]
        m = (a + e) // 2
        c1, c2 = cost(a, m), cost(m, e)
        return greedy(a, m, c1) + greedy(m, e, c2) if c1 + c2 < whole else [a]

    def best(a, e):
        whole = cost(a, e)
        if e - a < 2 * min_block:
            return whole, [a]
        m = (a + e) // 2
        (c1, k1), (c2, k2) = best(a, m), best(m, e)
        return (c1 + c2, k1 + k2) if c1 + c2 < whole else (whole, [a])

    cuts = (best(a0, e0)[1] if exhaustive else greedy(a0, e0, cost(a0, e0))) + [e0]
    while True:
        L = np.diff(cuts)
        fix = [i for i in range(L.size) if L[i] >= 2 * min_block
               and ((i > 0 and L[i] > 2 * L[i - 1]) or (i + 1 < L.size and L[i] > 2 * L[i + 1]))]
        if not fix:
            return cuts
        for i in reversed(fix):
            cuts.insert(i + 1, (cuts[i] + cuts[i + 1]) // 2)


def direct_stft_from_tracks(tracks, grid, tol=1e-4, *, margin_bins=None, split=True, refine=True,
                            am_factor=None, min_block=64, fft_weight=0.5, exhaustive=False, info=None):
    """STFT template (nch, nseg, nbins) of the tracks on the grid, without the full-cadence series.

    For a family F (see :class:`Tracks`) and a segment (N = nperseg samples, T = N dt), a *cell* is a
    stretch of the segment's samples with a weight ``q[n] = window[n] * crossfade``, the crossfades of
    neighbouring cells adding to one. A cell is transformed on its own:
      1. band of bins ``[floor((nu_lo - dnu) T) - K, ceil((nu_hi + dnu) T) + K]`` from the frequency range of
         the track over the cell, ``dnu = am_factor * am_rate / 2 pi`` for the envelope, and the leakage
         margin K of its edges (the window's, ``margin_bins`` or :func:`window_margin` at ``tol``, where the
         cell touches the segment's edge; the crossfade's elsewhere). Width M_need, centre ``j_c``;
      2. D = the largest divisor of N with ``M = N / D >= M_need``;
      3. ``u[k'] = q[D k'] zt_F(t_{D k'}) exp(-2 pi i j_c D k' / N)`` at the cell's samples ``n = D k'`` only,
         zero at the other k' < M;
      4. ``Z[j_c + m] = dt D fft(u)[m]``, m signed in [-M/2, M/2): the DFT of ``q * zt_F`` at the segment's
         own bins (same duration, so same bin spacing), up to the aliases of what lies outside the band;
      5. ``Re zt = (zt + conj zt) / 2``: ``Z[j] / 2`` is added to bin ``j`` and ``conj(Z[j]) / 2`` to bin
         ``-j`` (indices modulo N, kept when they fall in the rfft range and in ``[f_min, f_max]``).
    A cell with D = 1 is not heterodyned: ``q * Re zt_F`` is added to a full-cadence buffer of the segment,
    shared by all families and transformed once per channel (the "endpoint" of the paper). A cell where the
    track starts or stops with a jump is always of that kind.

    ``split=False``: one cell per (family, segment). ``split=True``: :func:`plan_cells` (``exhaustive``
    passed on) with the cost ``evaluations + fft_weight * complex FFT points`` of a cell (D = 1 when that is
    cheaper; the transform of the full-cadence buffer is charged ``fft_weight * nch * N / 2`` per cell on a
    first pass, and nothing on a second pass when the first one shows that the segment needs that buffer
    anyway).
    ``refine``: after the transforms, a cell whose outermost eighth of bins holds more than ten times its
    share of ``tol**2`` of the family's energy in the segment is redone with at least twice the band, or at
    full cadence when that has become the cheaper of the two.
    ``info`` (a dict), when given, receives the cost counters (per segment) and the cells.
    """
    N, dt = grid.nperseg, grid.dt
    T = N * dt
    j_lo, j_hi = grid.bins
    nseg, nch = grid.starts.size, tracks.nch
    div = divisors(N)
    K_win = int(margin_bins) if margin_bins is not None else window_margin(grid.window, tol)
    g_cf, cf_table = design_crossfade(tol)
    if am_factor is None:
        am_factor = np.log(1.0 / tol)
    out = np.zeros((nch, nseg, j_hi - j_lo + 1), dtype=complex)
    evals = np.zeros(nseg, dtype=np.int64)                  # (sub-source, time) evaluations
    fft_c = np.zeros(nseg, dtype=np.int64)                  # complex FFT points (all channels)
    fft_r = np.zeros(nseg, dtype=np.int64)                  # real FFT points (all channels)
    full_n = np.zeros(nseg, dtype=np.int64)                 # of the evaluations, those at full cadence
    redone = np.zeros(nseg, dtype=np.int64)
    candidates = np.zeros(nseg, dtype=np.int64)             # cell costs worked out by the planner
    cells_log = []
    touched = np.zeros((tracks.S, grid.n_data), dtype=bool)

    def largest_dec(need):
        ok = div[N // div >= need]
        return int(ok.max()) if ok.size else 1

    for k, st in enumerate(grid.starts):
        ts = grid.t0 + st * dt
        full = None                                         # (nch, N) full-cadence buffer of the segment

        def tm(n):
            return ts + n * dt

        def plan(f, fee):
            """Cells ``[a, e, h_l, h_r, D, j_c]`` of family ``f`` in this segment (None: nothing to do)."""
            members = len(tracks.families[f])
            lo, hi = tracks.lo[tracks.families[f]].max(), tracks.hi[tracks.families[f]].min()
            a0 = max(0, int(np.ceil((lo - ts) / dt)))
            e0 = min(N, int(np.floor((hi - ts) / dt)) + 1, grid.n_data - st)
            if e0 <= a0:
                return None
            hard_l = split and a0 > 0 and tracks.edge_is_hard(f, tm(a0), tm(a0), tm(e0 - 1), tol)
            hard_r = split and e0 < N and tracks.edge_is_hard(f, tm(e0 - 1), tm(a0), tm(e0 - 1), tol)

            def choose(a, e, h_l, h_r):
                """``(cost, D, j_c)`` of the cell ``[a, e)`` with crossfade half-widths ``h_l, h_r``."""
                candidates[k] += 1
                ta, tb = tm(max(a - h_l, a0)), tm(min(e + h_r, e0) - 1)
                nu_lo, nu_hi = tracks.freq_range(f, ta, tb)
                dnu = am_factor * tracks.am_rate(f, ta, tb) / (2 * np.pi)
                K = max([g_cf * N / (2 * h) for h in (h_l, h_r) if h] + [K_win if (a == 0 or e == N) else 0])
                b_lo, b_hi = int(np.floor((nu_lo - dnu) * T - K)), int(np.ceil((nu_hi + dnu) * T + K))
                ext = e + h_r - a + h_l
                c_full = ext * members + fee
                need = max(b_hi - b_lo + 1, 16)
                if (a == a0 and hard_l) or (e == e0 and hard_r) or need > N:
                    return c_full, 1, 0
                D = largest_dec(need)
                c_dec = -(-ext // D) * members + fft_weight * nch * (N // D)
                return (c_dec, D, (b_lo + b_hi) // 2) if (c_dec <= c_full or not split) else (c_full, 1, 0)

            cuts = plan_cells(a0, e0, lambda *a: choose(*a)[0], min_block, exhaustive) if split else [a0, e0]
            L = np.diff(cuts)
            cells = []
            for i in range(L.size):
                h_l = int(min(L[i - 1], L[i]) // 2) if i > 0 else 0
                h_r = int(min(L[i], L[i + 1]) // 2) if i + 1 < L.size else 0
                _, D, j_c = choose(int(cuts[i]), int(cuts[i + 1]), h_l, h_r)
                cells.append([int(cuts[i]), int(cuts[i + 1]), h_l, h_r, D, j_c])
            if max(abs(c[5]) + N // (2 * c[4]) for c in cells) < j_lo:
                return None                                 # everything below f_min
            return cells

        def transform(f, cell):
            """Evaluate one cell. Returns ``(j, Z)``; (None, None) for D = 1, which goes to ``full``."""
            nonlocal full
            a, e, h_l, h_r, D, j_c = cell
            n = np.arange(-(-(a - h_l) // D) * D, e + h_r, D)
            q = grid.window[n].astype(float)
            if h_l:
                q = q * crossfade(cf_table, (n - (a - h_l) + 0.5) / (2 * h_l))
            if h_r:
                q = q * (1.0 - crossfade(cf_table, (n - (e - h_r) + 0.5) / (2 * h_r)))
            z = tracks.eval_family(f, tm(n))
            evals[k] += n.size * len(tracks.families[f])
            touched[np.ix_(tracks.families[f], st + n)] = True
            if D == 1:
                if full is None:
                    full = np.zeros((nch, N))
                full[:, n] += q * z.real
                full_n[k] += n.size * len(tracks.families[f])
                return None, None
            M = N // D
            u = np.zeros((nch, M), dtype=complex)
            u[:, n // D] = q * z * np.exp(-2j * np.pi * ((j_c * n) % N) / N)
            fft_c[k] += M * nch
            return j_c + (np.arange(M) + M // 2) % M - M // 2, np.fft.fft(u, axis=-1) * (0.5 * dt * D)

        fee = fft_weight * nch * N / 2
        plans = {f: plan(f, fee) for f in range(len(tracks.families))}
        if split and any(c[4] <= 2 for cells in plans.values() if cells for c in cells):
            plans = {f: plan(f, 0.0) for f in range(len(tracks.families))}
        for f, cells in plans.items():
            if cells is None:
                continue
            res = [transform(f, c) for c in cells]
            while refine:
                energy = sum(float((np.abs(Z) ** 2).sum()) for _, Z in res if Z is not None)
                share = 10.0 * tol ** 2 * energy / len(cells)
                again = False
                for i, c in enumerate(cells):
                    j, Z = res[i]
                    if Z is None:
                        continue
                    M = N // c[4]
                    if float((np.abs(Z[:, np.abs(j - c[5]) >= (7 * M) // 16]) ** 2).sum()) > share:
                        D, ext, members = largest_dec(2 * M), c[1] + c[3] - c[0] + c[2], len(tracks.families[f])
                        if D <= 2 or (ext * members + (0.0 if full is not None else fee)
                                      <= -(-ext // D) * members + fft_weight * nch * (N // D)):
                            D = 1                           # cheaper at full cadence than with that band
                        c[4] = D
                        res[i] = transform(f, c)
                        redone[k] += 1
                        again = True
                if not again:
                    break
            for c, (j, Z) in zip(cells, res):
                if Z is not None:
                    for jj, val in ((j % N, Z), ((-j) % N, np.conj(Z))):
                        keep = (jj >= j_lo) & (jj <= j_hi)
                        out[:, k, jj[keep] - j_lo] += val[:, keep]
                cells_log.append((f, k, *c))
        if full is not None:
            out[:, k] += dt * np.fft.rfft(full, axis=-1)[:, j_lo:j_hi + 1]
            fft_r[k] += N * nch
    if info is not None:
        info.update(evals=evals, fft_c=fft_c, fft_r=fft_r, full_n=full_n, redone=redone, cells=cells_log,
                    candidates=candidates, unique_evals=int(touched.sum()), K_win=K_win, g_cf=g_cf)
    return out


# ----------------------------------------------------------------------------------------------
# the test: grids, comparisons, tables
# ----------------------------------------------------------------------------------------------
def make_grids(args, n_data):
    from scipy.signal.windows import hann, tukey
    grids = []
    for days in (1.0, 7.0):
        nper = int(round(days * DAY / DT))
        starts = np.arange(0, n_data, nper)
        grids.append(Grid(f"tukey{args.tukey_alpha:g}_{days:g}d_contig", starts, nper, tukey(nper, args.tukey_alpha),
                          DT, args.f_min, args.f_max, T0, n_data))
    nper = int(round(DAY / DT))
    hop = nper // 4
    starts = np.arange(0, n_data - nper + hop, hop)
    grids.append(Grid("hann_1d_hop4", starts, nper, hann(nper, sym=False), DT, args.f_min, args.f_max, T0, n_data))
    return grids


def segment_kinds(tracks, grid, live):
    """'merger' (holds the largest envelope), 'tail' (starts after it), 'onset' (the track starts inside
    it), 'inspiral' (the rest of the segments with signal), '-' (no signal)."""
    kinds = []
    t_on = float(tracks.lo.max())
    for k, st in enumerate(grid.starts):
        ta, tb = grid.t0 + st * grid.dt, grid.t0 + (st + grid.nperseg) * grid.dt
        if not live[k]:
            kinds.append("-")
        elif ta <= tracks.t_peak < tb:
            kinds.append("merger")
        elif ta > tracks.t_peak:
            kinds.append("tail")
        elif ta < t_on < tb:
            kinds.append("onset")
        else:
            kinds.append("inspiral")
    return np.array(kinds)


def run_grid(tracks, grid, args, tag):
    """All comparisons on one grid; writes ``<tag>__<grid>.txt`` and returns the headline rows."""
    tic = time.perf_counter()
    ref, n_dense, dense_seg = dense_reference(tracks, grid)
    t_dense = time.perf_counter() - tic
    W = inner_weights(grid)
    snr = np.sqrt(inner(ref, ref, W))
    seg_norm = np.sqrt((np.abs(ref) ** 2).sum(axis=(0, 2)))
    tot_norm = np.sqrt((seg_norm ** 2).sum())
    live = seg_norm > 0
    kinds = segment_kinds(tracks, grid, live)
    fft_dense_seg = np.where(live, grid.nperseg * tracks.nch, 0)
    fft_dense = int(fft_dense_seg.sum())
    N = grid.nperseg
    head = (f"grid {grid.name}: {grid.starts.size} segments of {N} samples ({N * grid.dt / DAY:g} d), "
            f"{int(live.sum())} with signal; band [{grid.f_min:g}, {grid.f_max:g}] Hz = {ref.shape[-1]} bins; "
            f"hop {int(np.median(np.diff(grid.starts))) if grid.starts.size > 1 else N} samples\n"
            f"system {tag}: {tracks.S} sub-sources in {len(tracks.families)} families x {tracks.nch} channels, "
            f"{tracks.n} nodes each; signal from day {(tracks.lo.max() - T0) / DAY:.3f} to "
            f"{(tracks.hi.min() - T0) / DAY:.3f}, largest envelope at day {(tracks.t_peak - T0) / DAY:.4f}\n"
            f"dense reference: sqrt(<h|h>) = {snr:.2f}; {n_dense} evaluations (sub-source x in-span sample); "
            f"FFT {fft_dense} real points ({int(live.sum())} segments x {tracks.nch} channels x {N}); "
            f"{t_dense:.2f} s in this numpy prototype\n"
            f"segments by kind: " + ", ".join(f"{kd} {int((kinds == kd).sum())}" for kd in ("onset", "inspiral", "merger", "tail")))
    print("\n=== " + head.replace("\n", "\n    "))

    rows, runs = [], {}

    def run(label, knob, keep=False, **kw):
        info = {}
        tic = time.perf_counter()
        tpl = direct_stft_from_tracks(tracks, grid, info=info, **kw)
        sec = time.perf_counter() - tic
        d = tpl - ref
        err2 = (np.abs(d) ** 2).sum(axis=(0, 2))
        err_seg = np.sqrt(err2) / np.maximum(seg_norm, 1e-300)
        insp = kinds == "inspiral"
        r = dict(label=label, knob=knob, K_win=info["K_win"], rel=np.sqrt(err2.sum()) / tot_norm,
                 rel_insp=(np.sqrt(err2[insp].sum() / (seg_norm[insp] ** 2).sum()) if insp.any() else np.nan),
                 worst=err_seg[live].max(), dd=np.sqrt(inner(d, d, W)), ev=info["evals"].sum() / n_dense,
                 uniq=info["unique_evals"] / n_dense, fc=int(info["fft_c"].sum()), fr=int(info["fft_r"].sum()),
                 fft=(2 * info["fft_c"].sum() + info["fft_r"].sum()) / fft_dense, cells=len(info["cells"]),
                 redone=int(info["redone"].sum()), nfull=int((info["fft_r"] > 0).sum()), err_seg=err_seg, info=info,
                 cand=int(info["candidates"].sum()), sec=sec)
        if keep:
            r["d"] = d
        rows.append(r)
        runs[(label, knob)] = r
        print(f"  {label:18s} {knob:10s}: rel L2 {r['rel']:.1e} (inspiral segs {r['rel_insp']:.1e}, worst seg "
              f"{r['worst']:.1e}), sqrt(<d|d>) {r['dd']:.1e}; evals {r['ev']:.4f} of dense (unique {r['uniq']:.4f}), "
              f"FFT {r['fft']:.3f} of dense  [{sec:.2f} s]")
        return r

    for K in args.margins:
        run("1 cell, margin", f"K={K}", margin_bins=K, split=False, refine=False, am_factor=0.0)
    for tol in args.tols:
        run("1 cell, tol", f"{tol:.0e}", tol=tol, split=False, refine=False)
    for tol in args.tols:
        run("1 cell + refine", f"{tol:.0e}", tol=tol, split=False, refine=True)
    for tol in args.tols:
        run("split", f"{tol:.0e}", tol=tol, split=True, refine=False, min_block=args.min_block, fft_weight=args.fft_weight)
    for tol in args.tols:
        run("split + refine", f"{tol:.0e}", keep=tol == args.tol_table, tol=tol, split=True, refine=True,
            min_block=args.min_block, fft_weight=args.fft_weight)
    # the plan (cells, D) is a discrete function of the track: how much does the ERROR move when the track does?
    jitter = []
    r0 = runs.get(("split + refine", f"{args.tol_table:.0e}"))
    for shift in (args.jitter if r0 is not None else []):
        moved = Tracks(tracks.x + shift, tracks.c, tracks.phi)
        info = {}
        d = direct_stft_from_tracks(moved, grid, tol=args.tol_table, split=True, refine=True, min_block=args.min_block,
                                    fft_weight=args.fft_weight, info=info) - dense_reference(moved, grid)[0]
        same = len(info["cells"]) == len(r0["info"]["cells"]) and all(
            a[2:7] == b[2:7] for a, b in zip(info["cells"], r0["info"]["cells"]))
        jitter.append((shift, np.sqrt(inner(d, d, W)), np.sqrt(inner(d - r0["d"], d - r0["d"], W)), same))
    knob_rows = []
    for fw, exhaustive in [(fw, False) for fw in args.fft_weights] + [(args.fft_weight, True)]:
        rows_before = len(rows)
        knob_rows.append((fw, exhaustive, run("split + refine", f"fw={fw:g}{' exh' if exhaustive else ''}", tol=args.tol_table,
                                              split=True, refine=True, min_block=args.min_block, fft_weight=fw,
                                              exhaustive=exhaustive)))
        del rows[rows_before:]

    lines = [head, ""]
    lines += ["ACCURACY AGAINST COST",
              "  1 cell, margin : the plain suggestion, one heterodyned + decimated FFT per (family, segment); band = the carrier's",
              "                   range over the segment +- K bins",
              "  1 cell, tol    : the same with K = the window's leakage half-width at tol (column K_win) + the envelope term",
              "  1 cell + refine: + a cell whose outer bins still hold energy is redone with twice the band (down to full cadence)",
              "  split          : + time partition of the segment (crossfaded cells, full-cadence buffer where D would be 1)",
              "  split + refine : both",
              "  rel L2 = |direct - dense| / |dense| over channels and bins: all segments | the 'inspiral' ones | the worst segment",
              "  evals = direct / dense evaluations; unique = if a sample needed by several (overlapping) segments were evaluated once",
              "  FFT   = (2 x complex points + real points) / dense real points; fullseg = segments with a full-cadence buffer",
              "  cand  = cell costs worked out by the planner; t = wall time of this numpy prototype [s] (for scale only: Python loops)",
              "",
              f"  {'method':16s} {'knob':>8s} {'K_win':>6s} | {'relL2 all':>9s} {'inspiral':>9s} {'worst seg':>9s} {'sqrt<d|d>':>9s} |"
              f" {'evals':>7s} {'unique':>7s} | {'FFT cplx':>9s} {'FFT real':>9s} {'FFT':>6s} | {'cells':>5s} {'redone':>6s} {'fullseg':>7s}"
              f" {'cand':>6s} {'t':>5s}"]
    for r in rows:
        lines.append(f"  {r['label']:16s} {r['knob']:>8s} {r['K_win']:6d} | {r['rel']:9.1e} {r['rel_insp']:9.1e} {r['worst']:9.1e} "
                     f"{r['dd']:9.1e} | {r['ev']:7.4f} {r['uniq']:7.4f} | {r['fc']:9d} {r['fr']:9d} {r['fft']:6.3f} | "
                     f"{r['cells']:5d} {r['redone']:6d} {r['nfull']:7d} {r['cand']:6d} {r['sec']:5.2f}")
    lines += ["", f"PLANNER KNOBS: split + refine at tol = {args.tol_table:.0e}, cost of a cell = evaluations + fft_weight x complex FFT points;",
              "  planner 'greedy' (top-down, the default) or 'exhaustive' (best partition of every half)",
              f"  {'fft_weight':>10s} {'planner':>10s} | {'relL2 all':>9s} {'worst seg':>9s} {'sqrt<d|d>':>9s} | {'evals':>7s} {'unique':>7s} | {'FFT':>6s} |"
              f" {'cells':>5s} {'cand':>6s} {'t':>5s}"]
    for fw, exhaustive, r in knob_rows:
        lines.append(f"  {fw:10g} {'exhaustive' if exhaustive else 'greedy':>10s} | {r['rel']:9.1e} {r['worst']:9.1e} {r['dd']:9.1e} | "
                     f"{r['ev']:7.4f} {r['uniq']:7.4f} | {r['fft']:6.3f} | {r['cells']:5d} {r['cand']:6d} {r['sec']:5.2f}")

    if jitter:
        lines += ["", f"PLAN JITTER: split + refine at tol = {args.tol_table:.0e}; the tracks are shifted in time and both the dense and the",
                  "  direct template are rebuilt. d = direct - dense. A plan that changes makes d jump although the template moved smoothly.",
                  f"  {'shift [s]':>10s} | {'sqrt<d|d>':>9s} {'sqrt<d - d0|d - d0>':>20s} | same cells and D as unshifted",
                  f"  {0.0:10g} | {r0['dd']:9.1e} {0.0:20.1e} | -"]
        lines += [f"  {sh:10g} | {dd:9.1e} {dj:20.1e} | {'yes' if same else 'no'}" for sh, dd, dj, same in jitter]
    key = ("split + refine", f"{args.tol_table:.0e}")
    base = ("1 cell, margin", f"K={args.margin_table}")
    one = ("1 cell + refine", f"{args.tol_table:.0e}")
    if key in runs:
        r = runs[key]
        info = r["info"]
        lines += ["", f"WHERE THE COST GOES: split + refine at tol = {args.tol_table:.0e}, by kind of segment",
                  "  (dense evaluations are per segment here: a sample is counted in every segment that holds it)",
                  f"  {'kind':9s} {'segs':>4s} | {'dense ev':>9s} {'direct ev':>9s} {'ratio':>7s} {'at full cadence':>15s} | "
                  f"{'dense FFT':>9s} {'FFT cplx':>9s} {'FFT real':>9s} {'ratio':>6s} | {'rel L2':>8s} {'share of |h|^2':>14s}"]
        for kd in ("onset", "inspiral", "merger", "tail", "all"):
            m = live if kd == "all" else kinds == kd
            if not m.any():
                continue
            e2 = (r["err_seg"][m] * seg_norm[m]) ** 2
            lines.append(f"  {kd:9s} {int(m.sum()):4d} | {int(dense_seg[m].sum()):9d} {int(info['evals'][m].sum()):9d} "
                         f"{info['evals'][m].sum() / max(dense_seg[m].sum(), 1):7.4f} {int(info['full_n'][m].sum()):15d} | "
                         f"{int(fft_dense_seg[m].sum()):9d} {int(info['fft_c'][m].sum()):9d} {int(info['fft_r'][m].sum()):9d} "
                         f"{(2 * info['fft_c'][m].sum() + info['fft_r'][m].sum()) / fft_dense_seg[m].sum():6.3f} | "
                         f"{np.sqrt(e2.sum() / (seg_norm[m] ** 2).sum()):8.1e} {(seg_norm[m] ** 2).sum() / tot_norm ** 2:14.2e}")
        cols = [c for c in (base, one, key) if c in runs]
        lines += ["", "PER SEGMENT: rel L2 of the segment for " + " | ".join(f"{a} {b}" for a, b in cols)
                  + f"; cost columns for {key[0]} {key[1]}",
                  f"  {'seg':>3s} {'days':>13s} {'kind':9s} {'share |h|^2':>11s} | "
                  + " ".join(f"{(a.split(',')[0] if ',' in a else a)[:9] + ' ' + b:>16s}" for a, b in cols)
                  + f" | {'dense ev':>8s} {'direct ev':>9s} {'full cad.':>9s} {'cells':>5s} {'FFT cplx':>8s} {'FFT real':>8s}"]
        ncell = np.bincount([c[1] for c in info["cells"]], minlength=grid.starts.size)
        for k in np.flatnonzero(live):
            st = grid.starts[k]
            lines.append(f"  {k:3d} {st * grid.dt / DAY:6.2f}-{(st + N) * grid.dt / DAY:6.2f} {kinds[k]:9s} "
                         f"{(seg_norm[k] / tot_norm) ** 2:11.2e} | " + " ".join(f"{runs[c]['err_seg'][k]:16.1e}" for c in cols)
                         + f" | {int(dense_seg[k]):8d} {int(info['evals'][k]):9d} {int(info['full_n'][k]):9d} {int(ncell[k]):5d} "
                           f"{int(info['fft_c'][k]):8d} {int(info['fft_r'][k]):8d}")
    path = os.path.join(OUT, f"{tag}__{grid.name}.txt")           # tag: the system
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"  -> {path}")
    return [(grid.name, snr, runs[c]) for c in (base, one, key, ("split + refine", f"{args.tol_table / 10:.0e}")) if c in runs]


def fmt_mass(m):
    return f"{m:.1e}".replace("e+0", "e").replace(".0e", "e")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--m1", type=float, default=1.0e6)
    p.add_argument("--m2", type=float, default=5.0e5)
    p.add_argument("--s1z", type=float, default=0.3)
    p.add_argument("--s2z", type=float, default=-0.2)
    p.add_argument("--dist", type=float, default=3.0e4)
    p.add_argument("--tmerge-days", type=float, default=20.0)
    p.add_argument("--data-days", type=float, default=30.0)
    p.add_argument("--start-freq", type=float, default=2e-4)
    p.add_argument("--tukey-alpha", type=float, default=0.1, help="taper fraction of the Tukey windows")
    p.add_argument("--f-min", type=float, default=5e-5)
    p.add_argument("--f-max", type=float, default=5e-2)
    p.add_argument("--margins", type=int, nargs="+", default=[8, 32, 128, 512, 2048], help="margins [bins], 1 cell")
    p.add_argument("--tols", type=float, nargs="+", default=[1e-2, 1e-3, 1e-4, 1e-5, 1e-6])
    p.add_argument("--tol-table", type=float, default=1e-4, help="tolerance of the per-segment and cost-split tables")
    p.add_argument("--margin-table", type=int, default=128, help="1-cell margin shown in the per-segment table")
    p.add_argument("--min-block", type=int, default=64, help="shortest cell [samples]")
    p.add_argument("--fft-weight", type=float, default=0.5,
                   help="cost of one complex FFT point in evaluations, for the planner (a guess, not a measurement)")
    p.add_argument("--fft-weights", type=float, nargs="*", default=[0.05, 0.2, 0.5, 2.0])
    p.add_argument("--jitter", type=float, nargs="*", default=[1e-3, 0.1, 2.5, 60.0],
                   help="time shifts of the tracks [s] for the plan-jitter table")
    p.add_argument("--no-cache", action="store_true", help="do not read or write the cache of the track nodes")
    args = p.parse_args()
    os.makedirs(os.path.join(OUT, "cache"), exist_ok=True)

    system = f"mbh_{fmt_mass(args.m1)}_{fmt_mass(args.m2)}_tm{args.tmerge_days:g}"
    if args.start_freq != 2e-4:
        system += f"_f{args.start_freq:g}"
    cache = os.path.join(OUT, "cache", f"tracks_{system}_{args.data_days:g}d.npz")
    if not args.no_cache and os.path.exists(cache):
        d = np.load(cache)
        x, c, phi = d["x"], d["c"], d["phi"]
        check = float(d["check"]) if "check" in d else np.nan
        print(f"track nodes read from {cache}")
    else:
        x, c, phi, check = generate_track_nodes(args)
        if not args.no_cache:
            np.savez(cache, x=x, c=c, phi=phi, check=check)
    tracks = Tracks(x, c, phi)
    n_data = int(round(args.data_days * DAY / DT))
    print(f"{system}: {tracks.S} sub-sources x {tracks.nch} channels, {tracks.n} nodes each, families {tracks.families}, "
          f"conjugated {np.flatnonzero(tracks.conj).tolist()}")

    head = []
    for grid in make_grids(args, n_data):
        head += run_grid(tracks, grid, args, system)
    lines = [f"HEADLINE, system {system} (Tukey alpha {args.tukey_alpha:g}); see the per-grid files for the full tables",
             f"  the wrapper's own full-cadence series against the scipy splines of its nodes (the dense reference here): "
             f"relative L2 difference {check:.1e}",
             f"  {'grid':22s} {'sqrt<h|h>':>9s} | {'method':16s} {'knob':>6s} | {'relL2 all':>9s} {'inspiral':>9s} {'worst seg':>9s} "
             f"{'sqrt<d|d>':>9s} | {'evals':>7s} {'unique':>7s} {'FFT':>6s}"]
    for name, snr, r in head:
        lines.append(f"  {name:22s} {snr:9.1f} | {r['label']:16s} {r['knob']:>6s} | {r['rel']:9.1e} {r['rel_insp']:9.1e} "
                     f"{r['worst']:9.1e} {r['dd']:9.1e} | {r['ev']:7.4f} {r['uniq']:7.4f} {r['fft']:6.3f}")
    path = os.path.join(OUT, f"{system}__headline_tukey{args.tukey_alpha:g}.txt")
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines) + f"\n-> {path}")


if __name__ == "__main__":
    main()

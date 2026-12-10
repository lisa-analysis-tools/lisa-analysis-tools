"""STFT templates of signals given as sums of slowly chirping tracks (source-agnostic).

A template row is a sum of *components*; per TDI channel a component is the real signal
``amp(t) * cos(phase(t))``. Within one STFT segment each component is modelled as a linear chirp
about the segment anchor and its windowed transform is evaluated in closed form by the backend's
``STFTFresnel`` (``cutils/lat_stft_track_sum.{hh,cu}``), then added into a dense template
``(row, channel, segment, bin)``. The dense inner product of that template carries all cross
terms between the components of a row.

Nothing here depends on the kind of source. A source takes part by implementing
:class:`SparseTrackSource`: harmonics of an EMRI, modes of a massive black hole binary, or one
track of a quasi-monochromatic source are all "components".

Conventions (those of ``STFTFresnel`` and the STFT likelihood): a pixel is ``dt * rfft(w * x)``
at ``f_min + k * df`` with ``df = 1 / window_length``, Fourier origin at the segment start, ``w``
the periodic Tukey window. The anchor of a segment is its midpoint. Segment start times never
enter the kernel, so the hop between segments need not equal the window length.
"""

from __future__ import annotations

from operator import index
from typing import Optional, Protocol, Tuple, runtime_checkable

import numpy as np

from . import get_backend

_INT32_MAX = np.iinfo(np.int32).max

__all__ = [
    "SparseTrackSource",
    "STFTTrackAccumulator",
    "stft_templates_from_tracks",
    "track_half_width",
    "cubic_phase_error",
    "periodic_tukey",
]


@runtime_checkable
class SparseTrackSource(Protocol):
    """What a source provides to be turned into STFT templates by track accumulation.

    Shapes: ``C`` components in total over all template rows, ``nch`` TDI channels. Arrays live
    on the array module of the accumulator's backend, except the spans (host).
    """

    #: Number of template rows.
    num_rows: int
    #: (C,) host int array, template row of each component.
    component_row: np.ndarray

    def eval_tracks(self, t_anchor) -> Tuple:
        """``(amp, phase, f, fdot)`` at the times ``t_anchor`` (NT,), each ``(C, nch, NT)``.

        ``amp * cos(phase)`` is the channel's time series, ``f = phase' / 2 pi`` and
        ``fdot = phase'' / 2 pi``. The amplitude may be signed. Must accept any time; values
        outside :meth:`track_span` are ignored.
        """
        ...

    def track_span(self) -> Tuple:
        """``(t_lo, t_hi)``, each ``(C,)``: the times between which the tracks are defined."""
        ...

    def signal_span(self) -> Tuple:
        """``(t_lo, t_hi)``, each ``(num_rows,)``: outside it the row's signal is zero."""
        ...

    def td_channels(self, row: int, t):
        """Exact time series ``(nch, len(t))`` of one row at the times ``t``, all components.

        Used for the segments the linear chirp cannot represent. A signal that stops inside
        ``t`` must be tapered to zero by the source.
        """
        ...


def track_half_width(fdot, window_length: float, n_side: int, xp=np):
    """Band half-width in bins, ``(C, NT)``, from ``fdot`` ``(C, nch, NT)``.

    Half the sweep of the widest channel, ``|fdot| * window_length**2 / 2`` bins, plus ``n_side``.
    """
    # Binary64 represents INT32_MAX exactly, including for single-precision input tracks.
    rate = xp.abs(xp.asarray(fdot, dtype=xp.float64)).max(axis=1)
    half_sweep = 0.5 * xp.where(xp.isfinite(rate), rate, 0.0) * window_length**2
    return xp.clip(xp.ceil(half_sweep) + n_side, -1, _INT32_MAX).astype(xp.int32)


def cubic_phase_error(fdot, t_anchor, window_length: float, valid=None, xp=np):
    """Phase the linear chirp leaves out at a segment edge, ``(C, NT)`` [rad].

    ``(pi / 3) * |fddot| * (window_length / 2)**3``, with ``|fddot|`` the larger of the two
    differences of ``fdot`` ``(C, nch, NT)`` to the neighbouring anchors ``t_anchor`` (NT,), and
    the largest channel. ``valid`` ``(C, NT)`` marks the anchors where ``fdot`` is defined: a
    difference to an anchor that is not valid is left out, and an anchor without any valid
    neighbour gets ``inf`` (its chirp rate cannot be checked).
    """
    num_comp, _, num_seg = fdot.shape
    if valid is None:
        valid = xp.ones((num_comp, num_seg), dtype=bool)
    valid = xp.asarray(valid, dtype=bool)
    fddot = xp.full((num_comp, num_seg), -1.0)
    if num_seg > 1:
        t_anchor = xp.asarray(t_anchor, dtype=float)
        step = xp.abs(xp.diff(fdot, axis=-1) / xp.diff(t_anchor)).max(axis=1)   # (C, NT - 1)
        step = xp.where(valid[:, 1:] & valid[:, :-1] & xp.isfinite(step), step, -1.0)
        fddot[:, :-1] = step
        fddot[:, 1:] = xp.maximum(fddot[:, 1:], step)
    fddot = xp.where(fddot < 0.0, xp.inf, fddot)
    return (np.pi / 3.0) * fddot * (0.5 * window_length) ** 3


def periodic_tukey(num: int, alpha: float, xp=np):
    """Periodic Tukey window of ``num`` samples and taper fraction ``alpha``: the window of
    ``STFTFresnel`` sampled at ``n / num`` of the segment (``scipy`` ``tukey(num, alpha,
    sym=False)``)."""
    u = xp.arange(num) / num
    if alpha <= 0.0:
        return xp.ones(num)
    half = 0.5 * alpha
    w = xp.ones(num)
    w = xp.where(u < half, 0.5 * (1.0 - xp.cos(np.pi * u / half)), w)
    w = xp.where(u > 1.0 - half, 0.5 * (1.0 - xp.cos(np.pi * (1.0 - u) / half)), w)
    return w


def _component_rows(rows, num_rows, xp):
    """Validate labels in their original dtype before narrowing to the native row ABI."""
    if rows.dtype.kind == "f":
        if not (xp.isfinite(rows) & (rows == xp.floor(rows))).all():
            raise ValueError("component_row must contain finite integer row IDs.")
    elif rows.dtype.kind not in "biu":
        raise ValueError("component_row must contain integer row IDs.")
    largest = int(rows.max()) if rows.size else -1
    if num_rows is None:
        num_rows = largest + 1 if rows.size else 1
    num_rows = index(num_rows)
    if not 0 <= num_rows <= _INT32_MAX:
        raise ValueError("component_row requires num_rows to fit in a signed 32-bit row count.")
    if largest >= num_rows or (rows.size and int(rows.min()) < 0):
        raise ValueError("component_row outside [0, num_rows).")
    return xp.ascontiguousarray(rows, dtype=xp.int32), num_rows


class STFTTrackAccumulator:
    """Adds chirping tracks into dense STFT templates on one backend.

    Args:
        window_length: Length of one STFT segment [s]; the bin spacing is its inverse.
        f_min: Frequency of bin 0 of the templates [Hz]. On an FFT-aligned grid the track centre
            rounds on the absolute FFT lattice before cropping. For an arbitrary origin it
            rounds on the supplied grid as ``floor((f_centre - f_min) / df + 0.5)``. An exact
            half-bin rounds up. Moving an off-FFT origin can change the binary64 tie decision.
        num_freqs: Number of bins of the templates.
        window_alpha: Taper fraction of the Tukey window (0 is a boxcar).
        window_samples: N, the samples of the data in one segment (``STFTFresnel``'s
            ``window_samples``; its ``sample_cadence`` is ``window_length / N``). Given, the window
            is the symmetric Tukey window of N points (``lisatools.utils.utility.tukey``, the
            window of the data), zero at the first and at the last sample. ``None``: the
            periodic window, which ends at the first sample of the next segment.
        linear_envelope: Use the amplitude slope of each track (``slope`` in :meth:`__call__`).
        implementation: Project the chirps using the native binding or JAX on the owner device.
        force_backend: Backend name (``"cpu"``, ``"cuda12x"``, ...).
    """

    def __init__(self, window_length: float, f_min: float, num_freqs: int, window_alpha: float = 0.0,
                 *, window_samples: Optional[int] = None, linear_envelope: bool = False,
                 force_backend: Optional[str] = None, implementation: str = "native"):
        self.backend = get_backend(force_backend or "cpu")
        if implementation not in ("native", "jax"):
            raise ValueError("implementation must be native or jax")
        self.implementation = implementation
        self.xp = self.backend.xp
        self.window_length = float(window_length)
        self.df = 1.0 / self.window_length
        self.f_min = float(f_min)
        self.num_freqs = int(num_freqs)
        self.window_alpha = float(window_alpha)
        self.linear_envelope = bool(linear_envelope)
        self.window_samples = None if window_samples is None else int(window_samples)
        if self.window_samples is not None and self.window_samples < 2:
            raise ValueError("window_samples must be at least 2.")
        f_max = self.f_min + (self.num_freqs - 1) * self.df
        # num_times, num_channels and t0 of the settings are not read by the track kernel
        # Symmetric window: N samples at h = window_length / N (the wrap checks N h = dt).
        self._fresnel = self.backend.STFTFresnelWrap(
            1, self.num_freqs, 3, 0.0, self.f_min, f_max, self.window_length, self.df,
            self.window_alpha, True, self.linear_envelope, self.window_samples or 0,
            self.window_length / self.window_samples if self.window_samples else 0.0)

    def __call__(self, amp, phase, f, fdot, *, component_row=None, num_rows: Optional[int] = None,
                 half_width=None, n_side: int = 30, slope=None, amp_derivative=None, out=None, scale: float = 0.5):
        """Add the tracks to ``out`` and return it.

        Args:
            amp, phase, f, fdot: ``(C, nch, NT)`` at the segment midpoints.
            component_row: ``(C,)`` integer row IDs in ``[0, num_rows)`` (default: all in row 0).
            num_rows: Number of rows (default: ``max(component_row) + 1``).
            half_width: ``(C, NT)`` finite bin counts on each side of the mid-segment frequency.
                Negative values skip the component in that segment. Nonnegative widths must
                fit in a signed 32-bit count. Default: :func:`track_half_width` with ``n_side``.
            slope: ``(C, nch, NT)`` fractional amplitude slope ``amp' / amp`` [1/s]; needs
                ``linear_envelope``.
            amp_derivative: Signed ``d(amp)/dt`` at the anchor, with the same shape as
                ``amp``. An alternative to ``slope`` that also represents crossings of zero.
            out: ``(num_rows, nch, NT, num_freqs)`` complex128, accumulated; allocated (zero)
                when omitted.
            scale: Multiplies every value; 0.5 is the transform of ``amp * cos(phase)``.
        """
        absolute_derivative = amp_derivative is not None
        if absolute_derivative:
            if slope is not None:
                raise ValueError("Supply only one of slope and amp_derivative.")
            slope = amp_derivative
        xp = self.xp
        if hasattr(xp, "cuda"):
            current = xp.cuda.runtime.getDevice()
            for value in (amp, phase, f, fdot, slope, component_row, half_width, out):
                if isinstance(value, xp.ndarray) and value.device.id != current:
                    raise ValueError("track arrays must reside on the current CUDA device")
            if out is not None and not isinstance(out, xp.ndarray):
                raise ValueError("out must be a CuPy array on the current CUDA device")
        elif out is not None and hasattr(out, "__cuda_array_interface__"):
            raise ValueError("out must reside on the accumulator's CPU backend")
        amp = xp.ascontiguousarray(xp.asarray(amp, dtype=xp.float64))
        if amp.ndim != 3:
            raise ValueError("amp, phase, f, fdot must have shape (components, channels, segments).")
        num_comp, nch, num_seg = amp.shape

        def track(a, name):
            a = xp.ascontiguousarray(xp.asarray(a, dtype=xp.float64))
            if a.shape != amp.shape:
                raise ValueError(f"{name} has shape {a.shape}, expected {amp.shape}.")
            return a

        phase, f, fdot = track(phase, "phase"), track(f, "f"), track(fdot, "fdot")
        if slope is None:
            slope = xp.zeros(0, dtype=xp.float64)
        else:
            if not self.linear_envelope:
                raise ValueError("slope needs an accumulator built with linear_envelope=True.")
            slope = track(slope, "slope")
        if component_row is None:
            component_row = xp.zeros(num_comp, dtype=xp.int32)
        component_row, num_rows = _component_rows(xp.asarray(component_row), num_rows, xp)
        if component_row.shape != (num_comp,):
            raise ValueError(f"component_row has shape {component_row.shape}, expected ({num_comp},).")
        if half_width is None:
            half_width = track_half_width(fdot, self.window_length, n_side, xp=xp)
        else:
            half_width = xp.asarray(half_width)
            if half_width.dtype != xp.int32 and half_width.size:
                # The kernel ABI takes signed 32-bit widths. A wrapped positive
                # width becomes the skip sentinel and silently drops a harmonic.
                if half_width.dtype.kind not in "biuf":
                    raise ValueError("half_width must contain real bin counts")
                if half_width.dtype.kind == "f" and half_width.dtype.itemsize < 8:
                    half_width = half_width.astype(xp.float64)
                invalid = ~xp.isfinite(half_width) | (half_width > _INT32_MAX)
                if bool(invalid.any()):
                    raise ValueError("half_width must be finite and fit in a signed 32-bit bin count")
                if half_width.dtype.kind in "if":
                    half_width = xp.where(half_width < 0, -1, half_width)
        half_width = xp.ascontiguousarray(xp.asarray(half_width, dtype=xp.int32))
        if half_width.shape != (num_comp, num_seg):
            raise ValueError(f"half_width has shape {half_width.shape}, expected {(num_comp, num_seg)}.")
        shape = (num_rows, nch, num_seg, self.num_freqs)
        if out is None:
            out = xp.zeros(shape, dtype=xp.complex128)
        elif out.shape != shape or out.dtype != xp.complex128 or not out.flags.c_contiguous:
            raise ValueError(f"out must be a C-contiguous complex128 array of shape {shape}.")
        if num_comp == 0 or num_seg == 0:
            return out
        if self.implementation == "jax":
            from .jax.reftemplate.fresnel import add_tracks
            return add_tracks(self, out, component_row, half_width, amp, phase, f, fdot, slope, scale,
                              absolute_derivative=absolute_derivative)
        args = (out.reshape(-1), num_rows, nch, num_seg, self.num_freqs, self.f_min, float(scale),
                num_comp, component_row, half_width.reshape(-1), amp.reshape(-1), phase.reshape(-1),
                f.reshape(-1), fdot.reshape(-1), slope.reshape(-1))
        if absolute_derivative:
            args += (True,)
        if hasattr(self.backend.xp, "cuda"):
            # The existing Fresnel binding launches on the legacy CUDA stream. Its output and
            # bandwidth arrays can just have been initialized on a nonblocking caller stream.
            from .response.tdionfly import waveform_stream
            with waveform_stream(self.backend.xp):
                self._fresnel.sum_tracks(*args)
        else:
            self._fresnel.sum_tracks(*args)
        return out


def stft_templates_from_tracks(source: SparseTrackSource, accumulator: STFTTrackAccumulator,
                               segment_start, data_dt: float, *, n_side: int = 30,
                               cubic_tol: float = 0.03, max_half_width: Optional[int] = None,
                               window=None, fallback_block: int = 20_000_000,
                               return_info: bool = False, with_amp_derivative: bool = False):
    """STFT templates of a :class:`SparseTrackSource`, any kind of source.

    Every (row, segment) is filled in one of three ways:

    * *tracks*: each component's linear chirp about the segment midpoint, through
      ``accumulator``;
    * *dense*: the window and FFT of the row's exact time series
      (:meth:`SparseTrackSource.td_channels`), where the linear chirp is not good enough for
      some component of the row: the phase it leaves out at the segment edge
      (:func:`cubic_phase_error`) exceeds ``cubic_tol``, the band needed is wider than
      ``max_half_width``, or the component's track does not cover the whole segment. A row
      without any component is dense wherever its signal is;
    * *zero*: the segment lies outside the row's signal span.

    Args:
        source: The source.
        accumulator: Grid, window and backend of the templates.
        segment_start: ``(NT,)`` start times of the segments [s], in the clock of the source.
            Any hop; each segment is ``accumulator.window_length`` long.
        data_dt: Sampling interval of the data [s]; the window length is a whole number of
            samples.
        n_side: Bins kept beyond half the sweep on each side (track segments).
        cubic_tol: Largest edge phase error of the linear chirp [rad].
        max_half_width: Largest band half-width of a track segment [bins]; ``None``: no cap.
        window: ``(samples per segment,)`` window of the dense segments; default the window of
            the accumulator (symmetric with ``window_samples``, periodic without).
        fallback_block: Largest number of (channel, sample) values of one dense evaluation.
        with_amp_derivative: Request a fifth track field, the signed amplitude derivative,
            from a source supporting ``eval_tracks(t_mid, with_amp_derivative=True)``.
        return_info: Also return a dict with ``mode`` ``(num_rows, NT)``, a host ``int8`` array
            (0 zero, 1 tracks, 2 dense), and ``cubic`` and ``half_width`` ``(C, NT)`` on the
            accumulator's array module (``half_width`` ``int32``, -1 where the component is not
            accumulated).

    Returns:
        ``(num_rows, nch, NT, accumulator.num_freqs)`` complex128 on the accumulator's backend
        (and the info dict with ``return_info``).
    """
    xp = accumulator.xp
    T = accumulator.window_length
    nper = int(round(T / data_dt))
    if nper < 2 or abs(nper * data_dt - T) > 1e-9 * T:
        raise ValueError("the window length must be a whole number of samples of data_dt.")
    bin_lo = int(round(accumulator.f_min / accumulator.df))
    if abs(bin_lo * accumulator.df - accumulator.f_min) > 1e-6 * accumulator.df:
        raise ValueError("f_min of the accumulator must be a multiple of 1 / window_length.")
    if accumulator.window_samples not in (None, nper):
        raise ValueError(f"the accumulator was built for {accumulator.window_samples} samples per "
                         f"segment, data_dt gives {nper}.")
    if bin_lo + accumulator.num_freqs > nper // 2 + 1:
        raise ValueError("the accumulator's band exceeds the Nyquist frequency of data_dt.")

    def host(a):
        return a.get() if hasattr(a, "get") else np.asarray(a)

    seg = np.asarray(host(segment_start), dtype=float).reshape(-1)
    labels = np.asarray(host(source.component_row)).reshape(-1)
    rows, num_rows = _component_rows(labels, source.num_rows, np)
    rows = xp.asarray(rows)
    seg_x = xp.asarray(seg)
    t_mid = seg_x + 0.5 * T
    if with_amp_derivative:
        amp, phase, f, fdot, derivative = source.eval_tracks(t_mid, with_amp_derivative=True)
    else:
        amp, phase, f, fdot = source.eval_tracks(t_mid)

    # --- classification, on the array module: only the (num_rows, NT) mode comes to the host
    t_lo, t_hi = (xp.asarray(np.asarray(host(v), dtype=float).reshape(-1, 1)) for v in source.track_span())
    s_lo, s_hi = (xp.asarray(np.asarray(host(v), dtype=float).reshape(-1, 1)) for v in source.signal_span())
    in_track = (seg_x[None, :] >= t_lo) & (seg_x[None, :] + T <= t_hi)            # (C, NT)
    in_signal = (seg_x[None, :] < s_hi) & (seg_x[None, :] + T > s_lo)             # (R, NT)
    half_width = track_half_width(fdot, T, n_side, xp=xp)
    cubic = cubic_phase_error(fdot, t_mid, T, valid=in_track, xp=xp)
    finite = (xp.isfinite(amp).all(axis=1) & xp.isfinite(phase).all(axis=1)
              & xp.isfinite(f).all(axis=1) & xp.isfinite(fdot).all(axis=1))
    if with_amp_derivative:
        finite &= xp.isfinite(derivative).all(axis=1)
    bad = ~in_track | ~finite | ~(cubic <= cubic_tol)
    if max_half_width is not None:
        bad |= half_width > int(max_half_width)
    # a row is bad where any of its components is (the product with the membership counts them)
    # and everywhere when it has none: such a row is dense
    member = rows[None, :] == xp.arange(num_rows)[:, None]                         # (R, C)
    row_bad = (member.astype(xp.float64) @ bad.astype(xp.float64)) > 0.0
    row_bad |= ~member.any(axis=1)[:, None]
    mode = xp.where(in_signal, xp.where(row_bad, 2, 1), 0).astype(xp.int8)       # 0 zero, 1 tracks, 2 dense
    half_width = xp.where(mode[rows] == 1, half_width, -1).astype(xp.int32)
    mode = host(mode)
    dense = mode == 2

    out = accumulator(amp, phase, f, fdot, component_row=rows, num_rows=num_rows,
                      half_width=half_width, **({"amp_derivative": derivative} if with_amp_derivative else {}))

    # --- dense segments: window + FFT of the exact time series, per row
    if dense.any():
        if window is not None:
            w = xp.asarray(window)
        elif accumulator.window_samples is None:
            w = periodic_tukey(nper, accumulator.window_alpha, xp=xp)
        elif 0.0 < accumulator.window_alpha < 1.0:
            from .utils.utility import tukey

            w = tukey(nper, accumulator.window_alpha, xp=xp)
        else:
            w = periodic_tukey(nper - 1, accumulator.window_alpha, xp=xp)   # alpha 0 or 1: closed forms
            w = xp.concatenate([w, w[:1]])
        if w.shape != (nper,):
            raise ValueError(f"window has shape {w.shape}, expected ({nper},).")
        offsets = xp.arange(nper) * data_dt
        nch = out.shape[1]
        per_call = max(1, int(fallback_block) // (nch * nper))
        for r in np.flatnonzero(dense.any(axis=1)):
            js = np.flatnonzero(dense[r])
            for i in range(0, js.size, per_call):
                jb = xp.asarray(js[i:i + per_call])     # once: the sample times and the write-back
                t = (seg_x[jb][:, None] + offsets[None, :]).reshape(-1)
                x = xp.asarray(source.td_channels(int(r), t)).reshape(nch, jb.size, nper)
                spec = data_dt * xp.fft.rfft(x * w, axis=-1)
                out[int(r)][:, jb] = spec[..., bin_lo:bin_lo + accumulator.num_freqs]
    if return_info:
        return out, dict(mode=mode, cubic=cubic, half_width=half_width)
    return out

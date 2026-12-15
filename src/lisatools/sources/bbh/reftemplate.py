"""MBHB templates heterodyned with a reference (:mod:`lisatools.reftemplate`).

The on-the-fly response gives, per mode (sub-source) and TDI channel, ``Re[c exp(-i phi)]`` with
``c = tdi_amp exp(-i tdi_phase)`` slow and ``phi = phase_ref`` the mode's carrier. The tracks
protocol wants an increasing carrier: per sub-source, ``E = conj(c)`` and ``Psi = phi`` when
``phi`` increases over its nodes, else ``E = c`` and ``Psi = -phi``. Rows are binaries,
components their modes.
"""

from __future__ import annotations

from copy import copy

import numpy as np
from scipy.interpolate import CubicSpline

from ...reftemplate import HeterodynedTemplate, NodeTracks, segment_grid
from ...reftemplate.dense_tracks import DenseTracks
from ...reftemplate.marching import NativeKnotGrid, marching_grid
from ...response.local_clock import MERGER_DAY, merger_day_origin
from ...utils.utility import asnumpy, get_array_module
from .native_heterodyne import NativeHermiteTemplate

__all__ = ["MBHCarrierTracks", "mbh_heterodyned_template"]


class _ReferenceClock:
    """The tracks, full reference and generator of a heterodyned template, on the reference's day.

    For a ``waveform`` with ``response_epoch="merger_day"``, :meth:`set` binds each of the three
    objects given whose own setting is ``"merger_day"`` to the day boundary nearest the
    reference's merger (a :meth:`with_response_epoch` copy), so the reference, every proposal
    and the fallback share one response clock. Any other object is kept as given; the objects
    given are never changed. Until the first :meth:`set`, and after :meth:`reset`, the
    attributes are the objects given.
    """

    def __init__(self, waveform, tracks, full, generator):
        self._waveform = waveform
        self._given = (tracks, full, generator)
        self.reset()

    def reset(self) -> None:
        """Back to the objects given: a merger-day object puts each row on its own day."""
        self.tracks, self.full, self.generator = self._given

    def set(self, params, kwargs) -> None:
        """Bind to the merger day of the reference ``params, kwargs`` (one template)."""
        if getattr(self._waveform, "response_epoch", None) != MERGER_DAY:
            return
        merger_time = kwargs.get("merger_time")
        if merger_time is None:
            merger_time = params[-1]
        origins = merger_day_origin(self._waveform.waveform_t0, merger_time)
        if origins.size != 1:
            raise ValueError("The reference must be one template")
        origin = float(origins[0])
        self.tracks, self.full, self.generator = (
            obj.with_response_epoch(origin)
            if getattr(obj, "response_epoch", None) == MERGER_DAY
            else obj
            for obj in self._given
        )


class _ReferenceDayTemplate(HeterodynedTemplate):
    """:class:`HeterodynedTemplate` whose tracks and fallback follow the reference's merger day
    (:class:`_ReferenceClock`). A failed :meth:`set_reference` leaves no reference and the
    clock reset."""

    def __init__(self, clock, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._reference_clock = clock

    def set_reference(self, *params, **kwargs) -> None:
        # No reference until this one is accepted (the core's own failures leave it None too).
        self._reference = None
        try:
            self._reference_clock.set(params, kwargs)
            super().set_reference(*params, **kwargs)
        except BaseException:
            self._reference_clock.reset()
            raise


class MBHCarrierTracks:
    """Carrier tracks of on-the-fly tracks built with their output splines: the reference,
    asked at any time. Its sub-sources must share their nodes (one binary).

    The envelope follows the output splines, which an STFT target anchors to zero one sample
    beyond the nodes; out of their range it is zero (``error_out_of_bounds=False``).
    :meth:`frequency` and :meth:`amplitude` are host splines of the carriers and of the mode
    amplitudes, for the marching node grid.

    Args:
        tracks: ``build_tdi_tracks(...)`` with ``fill_splines=True``; its array module is the
            one of the correction.
    """

    def __init__(self, tracks):
        out = tracks.output
        self.tracks, self.xp = tracks, get_array_module(out.tdi_amp)
        self.num_rows, self.num_components = tracks.num_binaries, tracks.num_modes
        self.ok = np.ones(self.num_rows, dtype=bool)
        self.native_nodes = nodes = _shared(tracks.eval_times)
        self._span = _response_span(tracks, tracks.eval_times)
        self._sign = _carrier_sign(out.phase_ref)
        # the spline knots are the nodes, with zero anchors at both ends for an STFT target
        knots = asnumpy(out.x[0])
        first = int(np.searchsorted(knots, nodes[0]))
        if not np.array_equal(knots[first : first + nodes.size], nodes):
            raise ValueError("The output splines of the tracks are not on their nodes.")
        carrier = asnumpy(self._sign * out.phase_ref[:, first : first + nodes.size])
        self._frequency = CubicSpline(nodes, carrier, axis=-1).derivative()
        amplitude = np.abs(asnumpy(tracks.mode_amplitudes))
        self._amplitude = CubicSpline(_shared(tracks.mode_times), amplitude, axis=-1)

    def envelope(self, t):
        """``(R, C, nch, len(t))`` complex ``E`` at the times ``t``."""
        out, xp = self.tracks.output, self.xp
        nch = out.tdi_amp.shape[-2]
        times = xp.tile(xp.asarray(t), (out.num_bin, 2 * nch, 1))
        env = out.tdi_envelope_spl(times, error_out_of_bounds=False)
        c = env[:, :nch] + 1j * env[:, nch:]
        if getattr(out, "sample_support", None) is not None:
            c = xp.where(out.in_sample_support(xp.asarray(t))[:, None], c, 0.0)
        return _oriented(c, self._sign).reshape(self.num_rows, self.num_components, nch, -1)

    def carrier(self, t):
        """``(R, C, 1, len(t))`` carriers ``Psi`` [rad] at the times ``t``."""
        out, xp = self.tracks.output, self.xp
        times = xp.tile(xp.asarray(t), (out.num_bin, 1))
        phi = out.phase_ref_spl(times, error_out_of_bounds=False)
        return (self._sign * phi).reshape(self.num_rows, self.num_components, 1, -1)

    def frequency(self, t) -> np.ndarray:
        """``(C, len(t))`` frequencies of the carriers ``Psi`` [Hz], host."""
        return self._frequency(t) / (2 * np.pi)

    def amplitude(self, t) -> np.ndarray:
        """``(C, len(t))`` magnitudes of the mode amplitudes, host."""
        return self._amplitude(t)

    def span(self):
        return self._span

    def signal_span(self):
        return self._span


class _SparseDefault:
    """The default ``value`` of an option of ``method="sparse"`` only, when the caller gives none.

    Not ``None``: ``refine=None`` is itself a sparse setting (no refinement).
    """

    __slots__ = ("value",)

    def __init__(self, value):
        self.value = value

    def __repr__(self) -> str:
        return repr(self.value)


def mbh_heterodyned_template(
    waveform,
    *,
    method="native_hermite",
    response_grid=None,
    fallback=None,
    max_drift=_SparseDefault(0.6),
    a=_SparseDefault(2.0),
    refine=_SparseDefault(0.1),
    lo=_SparseDefault(0.005),
    edge_margin=_SparseDefault(300.0),
    precision=_SparseDefault("single"),
    correction_backend="auto",
) -> HeterodynedTemplate | NativeHermiteTemplate:
    """Heterodyned template of an on-the-fly MBH ``waveform`` with an STFT target: a
    :class:`NativeHermiteTemplate` (default) or a :class:`HeterodynedTemplate` (``"sparse"``).

    The sparse correction is :class:`DenseTracks` on the reference's samples, with nodes marched along
    its mode carriers and refined where the reference's TDI envelope dips (``refine``: the
    (3,3) and (4,4) modes of light binaries cross the TDI-2 near-null at ``f ~ 1 / (4L)`` before
    the merger); a proposal's response runs on those nodes only. Every template, from the
    correction or the fallback, is put on the full data STFT grid (``start_times = data_t0``).
    With ``response_epoch="merger_day"``, every ``set_reference`` binds copies of the waveform,
    its correction tracks and the fallback to the day boundary nearest the reference's merger,
    so the reference, every proposal and the fallback share one response clock (the objects
    given are not changed; before the first reference each fallback row uses its own day).

    Args:
        waveform: A ``TDTDIOnFlyWaveformBase`` (``PhenomTHMTDIOnFlyWaveform``): the tracks.
        method: ``"native_hermite"`` (default) or ``"sparse"``. The former uses PhenomTHM's
            own anchored TDI output splines on NumPy or CuPy, four Hermite subdivisions
            per union interval and double precision. On unmatched samples this default
            method subtracts the full reference or adds the proposal from its configured
            correction grid, each on its own clock. In each occupied subcell it bounds total
            relative phase variation by the width times a Bernstein bound on the absolute phase rate.
            A bound above 0.6 rad selects direct native samples for that mode and subcell.
            See :class:`NativeHermiteTemplate` for the per-row diagnostics.
            Incompatible ordered modes, unusable tracks, disjoint sampled support and nonfinite
            corrections send the row to the waveform. Noise-weighted waveform error is measured
            separately. ``max_drift, a, refine, lo, edge_margin, precision``
            configure the sparse method only: giving any of them with ``"native_hermite"``
            raises ``ValueError``. ``merger_response="production"`` (the
            waveform's default) requires native Hermite, which samples the summed XYZ
            change on each segment touched by either merger window. A ``NativeKnotGrid``
            may thin the correction fits; the reference template and fallback keep all
            their knots and apply the same finite-cadence receiver.
        response_grid: Optional node selector for ``method="native_hermite"``. For example,
            ``NativeKnotGrid(4, edge_seconds=3600)`` retains every fourth intrinsic knot
            and the full first and last hour. The reference correction and each proposal
            use this policy on their own intrinsic times. The reference template and
            fallback still use the original waveform's configured response grid.
        fallback: Generator called as the waveform is, returning as ``TDWaveformBase.__call__``
            does ``(templates (B, nch, NT_loc, NF), start_freqs (B,), start_times (B,))`` on the
            waveform's STFT grid (default ``waveform``; the dense ``PhenomTHMTDIWaveform`` is the
            other option). Both generators must accept the call form and batch shapes used.
            The on-the-fly waveform takes its first six parameters positionally and the final five
            (``inclination``, ``psi``, ``ra``, ``dec``, ``merger_time``) together positionally
            or by keyword. Use positional parameter arrays for a batch with the dense fallback,
            which selects its batched path from the shape of ``ra``. These five keywords
            and ``start_freq`` and ``ref_freq`` follow the selected rows of a mixed batch.
            Custom fallback options are shared. Native Hermite requires ``fallback=None``
            or the very same ``waveform`` object, so its reference and correction are matched.
        max_drift: As :class:`HeterodynedTemplate`.
        a: Tolerance factor of :func:`marching_grid`.
        refine, lo: As :class:`DenseTracks`. The refined grid uses the nodes down to 0.5 % of
            the local maximum of ``|E0|`` (``lo = 0.005``): its nodes resolve the dips that
            ``lo = 0.03`` was there to step over. ``refine=None, lo=0.03`` is the earlier grid.
        edge_margin, precision: As :class:`DenseTracks`. A configured MBHB
            response buffer requires an unchanged sparse signal span (zero margin).
        correction_backend: `"auto"`, `"array"`, `"native"` or `"jax"`.
            Explicit ``"native"`` also selects the grouped delayed TDI response for standard
            on-the-fly tracks when the backend provides it. Each layout retains its original
            fitted knots. The waveform continues to own the external generator and fallback.

    Raises:
        ValueError: if the waveform's analysis domain is not STFT, if ``fallback`` has the
            settings of a waveform and its STFT grid is not the waveform's, or if any of
            ``max_drift, a, refine, lo, edge_margin, precision`` is given with
            ``method="native_hermite"``.
        AttributeError: if ``fallback`` has some of those settings but not all.
    """
    if waveform.analysis_domain != "STFT":
        raise ValueError(
            f"mbh_heterodyned_template needs an STFT waveform, got {waveform.analysis_domain}."
        )
    if method not in ("sparse", "native_hermite"):
        raise ValueError(f"Unknown MBHB heterodyne method {method!r}")
    sparse_options = dict(
        max_drift=max_drift, a=a, refine=refine, lo=lo, edge_margin=edge_margin, precision=precision
    )
    given = [name for name, v in sparse_options.items() if not isinstance(v, _SparseDefault)]
    if method == "native_hermite" and given:
        raise ValueError(
            "Options that apply only to method='sparse' were given with "
            f"method='native_hermite': {', '.join(given)}"
        )
    max_drift, a, refine, lo, edge_margin, precision = (
        value.value if isinstance(value, _SparseDefault) else value
        for value in sparse_options.values()
    )
    if response_grid is not None and (method != "native_hermite" or not callable(response_grid)):
        raise ValueError("response_grid must be a callable for method='native_hermite'")
    if method == "native_hermite" and fallback is not None and fallback is not waveform:
        raise ValueError("native_hermite requires the same waveform as its reference and fallback")
    if getattr(waveform, "merger_response", "onfly") == "production" and (
        method != "native_hermite"
        or (response_grid is not None and not isinstance(response_grid, NativeKnotGrid))
        or getattr(waveform, "node_grid", None) is not None
    ):
        raise ValueError("merger_response='production' requires native_hermite with a full-knot "
                         "fallback and an optional NativeKnotGrid for the correction")
    xp, grid = waveform.xp, segment_grid(waveform)
    generator = waveform if fallback is None else fallback
    if fallback is not None:
        _check_same_grid(fallback, grid)
    row_keywords = ("inclination", "psi", "ra", "dec", "merger_time", "start_freq", "ref_freq")
    if getattr(waveform, "buffer_time", None) is not None:
        row_keywords += ("t_min",)
    tracks_waveform = waveform
    if correction_backend == "jax":
        from ...jax.reftemplate.mbh import response_waveform

        tracks_waveform = response_waveform(waveform)
    elif correction_backend == "native":
        from ...response.ragged_tdi import with_ragged_response

        tracks_waveform = with_ragged_response(waveform)
    full_reference = None
    if response_grid is not None:  # method == "native_hermite", checked above
        tracks_waveform = copy(tracks_waveform)
        tracks_waveform.node_grid = response_grid
        full_reference = waveform
    # The reference, every proposal and the fallback share the reference's merger day.
    clock = _ReferenceClock(waveform, tracks_waveform, full_reference, generator)

    def on_grid(*params, **kwargs):
        template, start_freqs, start_times = clock.generator(*params, **kwargs)
        data_start = xp.full(template.shape[0], grid.t0)
        return grid.place(template, start_times, xp=xp), start_freqs, data_start

    if method == "native_hermite":
        template_type = NativeHermiteTemplate
        if correction_backend == "jax":
            from ...jax.reftemplate.native import JaxNativeHermiteTemplate

            template_type = JaxNativeHermiteTemplate
        return template_type(
            tracks_waveform,
            grid,
            on_grid,
            row_keywords,
            full_reference_waveform=full_reference,
            correction_backend="array" if correction_backend == "jax" else correction_backend,
            reference_clock=clock,
        )

    aligned_transform = None

    def to_domain(times, dh):
        if aligned_transform is not None:
            pixels = aligned_transform(times, dh)
            if pixels is not None:
                return pixels
        times = xp.broadcast_to(xp.asarray(times), (dh.shape[0], times.size))
        template, _, start_times = waveform.transform_to_domain(
            *waveform.build_common_grid(times, dh)
        )
        return grid.place(template, start_times, xp=xp)

    node_tracks = _node_tracks
    correction_type = DenseTracks
    if correction_backend == "jax":
        from ...jax.reftemplate.corrections import JaxDenseTracks
        from ...jax.reftemplate.tracks import mbh_node_tracks

        correction_type, node_tracks = JaxDenseTracks, mbh_node_tracks
        options = {}
    else:
        from ...reftemplate._native import resolve_kernel

        kernel = resolve_kernel(waveform, correction_backend, "reftemplate_dense_reconstruct")
        # A custom waveform can supply its own transform or sample placement.
        # Only bypass the standard methods, and only on a complete segment lattice.
        from ..waveformbase import TDWaveformBase

        if kernel is not None and all(
            getattr(getattr(waveform, name, None), "__func__", None) is method
            for name, method in (("transform_to_domain", TDWaveformBase.stft),
                                 ("fft", TDWaveformBase.fft),
                                 ("build_common_grid", TDWaveformBase.build_common_grid),
                                 ("find_bin_edges", TDWaveformBase.find_bin_edges))
        ):
            from ...reftemplate._fft import aligned_stft

            aligned_transform = aligned_stft(grid, xp)
        options = dict(native_kernel=kernel)

    def tracks_of(params, nodes, **kwargs):
        if nodes is None:
            return MBHCarrierTracks(clock.tracks.build_tdi_tracks(*params, **kwargs))
        tracks = clock.tracks.build_tdi_tracks(
            *params, evaluation_times=nodes, fill_splines=False, **kwargs
        )
        return node_tracks(tracks, nodes)

    correction = correction_type(
        sample_times=lambda ref: waveform.get_dense_times(ref.tracks.eval_times)[0],
        node_grid=lambda ref: marching_grid(
            ref.frequency, ref.amplitude, *(v[0] for v in ref.span()), a=a
        ),
        to_domain=to_domain,
        lo=lo,
        # A moving hard output edge cannot be interpolated across sparse nodes.
        # DenseTracks checks both span coverage and containment, so zero margin
        # sends such a proposal through the configured fallback.
        edge_margin=0.0 if getattr(waveform, "buffer_time", None) is not None else edge_margin,
        refine=refine,
        precision=precision,
        xp=xp,
        **options,
    )
    return _ReferenceDayTemplate(
        clock, on_grid, tracks_of, correction, max_drift=max_drift,
        row_keywords=row_keywords,
    )


def _node_tracks(tracks, nodes) -> NodeTracks:
    """A proposal's tracks at the caller's ``nodes`` (built without splines); its span is that of
    its mode samples. At a node outside it (``inside`` false) the proposal has no signal: its
    envelope is zero there, and its carrier the finite value of the span's edge."""
    out = tracks.output
    xp = get_array_module(out.tdi_amp)
    c = out.tdi_amp * xp.exp(-1j * out.tdi_phase)
    sign, (rows, modes) = _carrier_sign(out.phase_ref), (tracks.num_binaries, tracks.num_modes)
    envelope = xp.where(tracks.inside[:, None, :], _oriented(c, sign), 0.0)
    envelope = envelope.reshape(rows, modes, *c.shape[1:])
    carrier = (sign * out.phase_ref).reshape(rows, modes, 1, -1)
    # a row's first and last mode times are its own: a shorter row of a batch repeats its first
    # time at its start (TDTDIOnFlyWaveformBase.get_amp_phase) and is never padded at its end
    span = _response_span(tracks, tracks.mode_times)
    return NodeTracks(nodes, envelope, carrier, span, span)


#: The settings :func:`segment_grid` reads from a waveform; a fallback with none of them is a
#: plain generator, whose grid cannot be checked.
_GRID_SETTINGS = (
    "analysis_domain",
    "nperseg",
    "domain_settings",
    "dt",
    "data_t0",
    "tukey_alpha",
    "freq_min",
    "freq_max",
)


def _check_same_grid(fallback, grid) -> None:
    """Raise if the STFT grid (segments, window, band) of ``fallback`` is not ``grid``. Only a
    generator with none of a waveform's grid settings is not checked: one with some of them is
    read as a waveform, and a missing or failing setting raises."""
    if not any(hasattr(fallback, name) for name in _GRID_SETTINGS):
        return
    theirs = segment_grid(fallback)
    keys = ("t0", "dt", "nperseg", "bin_lo", "num_freqs")
    mine, other = (tuple(getattr(g, k) for k in keys) for g in (grid, theirs))
    same_arrays = all(
        np.array_equal(getattr(grid, k), getattr(theirs, k)) for k in ("start", "window")
    )
    if mine != other or not same_arrays:
        raise ValueError(
            f"The fallback's STFT grid {keys} = {other} (or its segments or window) is not the "
            f"waveform's {mine}."
        )


def _carrier_sign(phase_ref):
    """``(num_sub, 1)``: +1 where ``phase_ref`` does not decrease from its first node to its
    last, else -1."""
    xp = get_array_module(phase_ref)
    return xp.where(phase_ref[:, -1:] >= phase_ref[:, :1], 1.0, -1.0)


def _oriented(c, sign):
    """``E`` of ``c`` ``(num_sub, nch, M)``: ``conj(c)`` where ``sign`` is +1, else ``c``."""
    return get_array_module(c).where(sign[..., None] > 0, c.conj(), c)


def _response_span(tracks, times):
    lo, hi = _row_span(times, tracks.num_binaries)
    support = getattr(tracks.output, "sample_support", None)
    if support is not None:
        lower, upper = asnumpy(support[::tracks.num_modes]).T
        lo, hi = np.maximum(lo, lower), np.minimum(hi, upper)
    return lo, hi


def _row_span(times, num_rows):
    """``(t_lo, t_hi)``, each ``(R,)`` host, of times ``(R * C, n)`` shared by a row's modes."""
    times = times.reshape(num_rows, -1, times.shape[-1])[:, 0]
    return tuple(asnumpy(times[:, [0, -1]]).T)


def _shared(times) -> np.ndarray:
    """The ``(n,)`` host times shared by every sub-source of ``times`` ``(num_sub, n)``."""
    times = asnumpy(times)
    if not (times == times[:1]).all():
        raise ValueError("The sub-sources of the reference must share their nodes (one binary).")
    return times[0]

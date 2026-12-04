"""MBHB templates heterodyned with a reference (:mod:`lisatools.reftemplate`).

The on-the-fly response gives, per mode (sub-source) and TDI channel, ``Re[c exp(-i phi)]`` with
``c = tdi_amp exp(-i tdi_phase)`` slow and ``phi = phase_ref`` the mode's carrier. The tracks
protocol wants an increasing carrier: per sub-source, ``E = conj(c)`` and ``Psi = phi`` when
``phi`` increases over its nodes, else ``E = c`` and ``Psi = -phi``. Rows are binaries,
components their modes.
"""

from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline

from ...reftemplate import HeterodynedTemplate, NodeTracks, segment_grid
from ...reftemplate.dense_tracks import DenseTracks
from ...reftemplate.marching import marching_grid
from ...utils.utility import asnumpy, get_array_module

__all__ = ["MBHCarrierTracks", "mbh_heterodyned_template"]


class MBHCarrierTracks:
    """Carrier tracks of on-the-fly tracks built with their output splines: the reference,
    asked at any time. Its sub-sources must share their nodes (one binary).

    The envelope follows the output splines, which an STFT target anchors to zero one sample
    beyond the nodes; out of their range it is zero (``error_out_of_bounds=False``).
    :meth:`frequency` and :meth:`amplitude` are host splines of the carriers and of the mode
    amplitudes, for the marching node grid.

    Args:
        tracks: ``build_tdi_tracks(...)`` with ``fill_splines=True``.
        xp: Array module of the correction.
    """

    def __init__(self, tracks, xp=np):
        self.tracks, self.xp = tracks, xp
        self.num_rows, self.num_components = tracks.num_binaries, tracks.num_modes
        self.ok = np.ones(self.num_rows, dtype=bool)
        self.native_nodes = _shared(tracks.eval_times)
        self._span = _row_span(tracks.eval_times, self.num_rows)
        out, n = tracks.output, self.native_nodes.size
        self._sign = _carrier_sign(out.phase_ref)
        first = (out.x.shape[-1] - n) // 2  # past the STFT anchors, if any
        carrier = asnumpy(self._sign * out.phase_ref[:, first : first + n])
        self._frequency = CubicSpline(self.native_nodes, carrier, axis=-1).derivative()
        amplitude = np.abs(asnumpy(tracks.mode_amplitudes))
        self._amplitude = CubicSpline(_shared(tracks.mode_times), amplitude, axis=-1)

    def envelope(self, t):
        """``(R, C, nch, len(t))`` complex ``E`` at the times ``t``."""
        out, xp = self.tracks.output, self.xp
        nch = out.tdi_amp.shape[-2]
        times = xp.tile(xp.asarray(t), (out.num_bin, 2 * nch, 1))
        env = out.tdi_envelope_spl(times, error_out_of_bounds=False)
        c = env[:, :nch] + 1j * env[:, nch:]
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


def mbh_heterodyned_template(
    waveform,
    *,
    fallback=None,
    max_drift=0.6,
    a=2.0,
    lo=0.03,
    edge_margin=300.0,
    precision="single",
) -> HeterodynedTemplate:
    """:class:`HeterodynedTemplate` of an on-the-fly MBH ``waveform`` with an STFT target.

    The correction is :class:`DenseTracks` on the reference's samples, with nodes marched along
    its mode carriers; a proposal's response runs on those nodes only. Every template, from the
    correction or the fallback, is put on the full data STFT grid (``start_times = data_t0``).

    Args:
        waveform: A ``TDTDIOnFlyWaveformBase`` (``PhenomTHMTDIOnFlyWaveform``): the tracks.
        fallback: Generator with the waveform's signature and STFT settings (default
            ``waveform``; the dense ``PhenomTHMTDIWaveform`` is the other option).
        max_drift: As :class:`HeterodynedTemplate`.
        a: Tolerance factor of :func:`marching_grid`.
        lo, edge_margin, precision: As :class:`DenseTracks`.

    Raises:
        ValueError: if the waveform's analysis domain is not STFT.
    """
    if waveform.analysis_domain != "STFT":
        raise ValueError(
            f"mbh_heterodyned_template needs an STFT waveform, got {waveform.analysis_domain}."
        )
    xp, grid = waveform.xp, segment_grid(waveform)
    generator = waveform if fallback is None else fallback

    def on_grid(*params, **kwargs):
        template, start_freqs, start_times = generator(*params, **kwargs)
        data_start = xp.full(template.shape[0], grid.t0)
        return grid.place(template, start_times, xp=xp), start_freqs, data_start

    def to_domain(times, dh):
        times = xp.broadcast_to(xp.asarray(times), (dh.shape[0], times.size))
        template, _, start_times = waveform.transform_to_domain(
            *waveform.build_common_grid(times, dh)
        )
        return grid.place(template, start_times, xp=xp)

    def tracks_of(params, nodes, **kwargs):
        if nodes is None:
            return MBHCarrierTracks(waveform.build_tdi_tracks(*params, **kwargs), xp)
        tracks = waveform.build_tdi_tracks(
            *params, evaluation_times=nodes, fill_splines=False, **kwargs
        )
        return _node_tracks(tracks, nodes)

    correction = DenseTracks(
        sample_times=lambda ref: waveform.get_dense_times(ref.tracks.eval_times)[0],
        node_grid=lambda ref: marching_grid(
            ref.frequency, ref.amplitude, *(v[0] for v in ref.span()), a=a
        ),
        to_domain=to_domain,
        lo=lo,
        edge_margin=edge_margin,
        precision=precision,
        xp=xp,
    )
    return HeterodynedTemplate(on_grid, tracks_of, correction, max_drift=max_drift)


def _node_tracks(tracks, nodes) -> NodeTracks:
    """A proposal's tracks at the caller's ``nodes`` (built without splines); its span is that of
    its mode samples. A node outside the span was clipped to the edge (``inside`` false) and keeps
    the edge's values, not a zero envelope: the drift takes the phase of ``E conj(E0)``, which a
    zero does not have (0 or pi from the signs of zero)."""
    out = tracks.output
    xp = get_array_module(out.tdi_amp)
    c = out.tdi_amp * xp.exp(-1j * out.tdi_phase)
    sign, (rows, modes) = _carrier_sign(out.phase_ref), (tracks.num_binaries, tracks.num_modes)
    envelope = _oriented(c, sign).reshape(rows, modes, *c.shape[1:])
    carrier = (sign * out.phase_ref).reshape(rows, modes, 1, -1)
    span = _row_span(tracks.mode_times, rows)
    return NodeTracks(nodes, envelope, carrier, span, span)


def _carrier_sign(phase_ref):
    """``(num_sub, 1)``: +1 where ``phase_ref`` does not decrease from its first node to its
    last, else -1."""
    xp = get_array_module(phase_ref)
    return xp.where(phase_ref[:, -1:] >= phase_ref[:, :1], 1.0, -1.0)


def _oriented(c, sign):
    """``E`` of ``c`` ``(num_sub, nch, M)``: ``conj(c)`` where ``sign`` is +1, else ``c``."""
    return get_array_module(c).where(sign[..., None] > 0, c.conj(), c)


def _row_span(times, num_rows):
    """``(t_lo, t_hi)``, each ``(R,)`` host, of times ``(R * C, n)`` shared by a row's modes."""
    times = asnumpy(times).reshape(num_rows, -1, times.shape[-1])[:, 0]
    return times[:, 0], times[:, -1]


def _shared(times) -> np.ndarray:
    """The ``(n,)`` host times shared by every sub-source of ``times`` ``(num_sub, n)``."""
    times = asnumpy(times)
    if not (times == times[:1]).all():
        raise ValueError("The sub-sources of the reference must share their nodes (one binary).")
    return times[0]

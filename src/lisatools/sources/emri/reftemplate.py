"""EMRI templates heterodyned with a reference (:mod:`lisatools.reftemplate`).

The sparse track source gives channel ``X`` of harmonic ``c`` (a -m partner is a harmonic of its
own) as ``a cos(Phi + r)``: the signed amplitude ``a`` and the residual phase ``r`` of the response
splines, and the harmonic's exact carrier ``Phi``. As carrier tracks, ``E = a`` and
``Psi = s (Phi + r)``, with ``s`` the direction of ``Phi`` so that ``Psi`` increases. Rows are
templates, components their harmonics; a proposal is built with the reference's FEW modes, so
that it has the reference's harmonics.
"""

from __future__ import annotations

import numpy as np

from ...reftemplate import HeterodynedTemplate, segment_grid
from ...reftemplate.segment_tables import SegmentTables
from ...utils.utility import asnumpy

__all__ = ["EMRICarrierTracks", "emri_heterodyned_template"]


class EMRICarrierTracks:
    """Carrier tracks of an :class:`~.sparse_tracks.EMRITrackSource`, at any time.

    The source's harmonics are flat over its rows; here they are ``(R, C, ...)``. A row is ok
    when it has harmonics and their ``(m, k, n)`` list is ``expected_mkn``; the other rows hold
    a zero envelope and a zero carrier. Outside a row's span its envelope is zero and its carrier
    is held at the span's ends. ``s`` is taken between those ends: a harmonic whose rate changes
    sign inside the span does not get an increasing ``Psi``.

    Args:
        source: The track source of the ``R`` templates.
        expected_mkn: ``(C, 3)`` harmonics every row must have, in order (default: those of the
            first row that has harmonics).
    """

    def __init__(self, source, expected_mkn=None):
        self.source, xp = source, source.xp
        rows, mkn = source.component_row, source.component_mkn
        if expected_mkn is None:
            expected_mkn = mkn[rows == rows[0]] if rows.size else np.zeros((0, 3), np.int64)
        self.mkn = np.asarray(expected_mkn)
        self.num_rows, self.num_components = source.num_rows, len(self.mkn)
        self.ok = np.zeros(self.num_rows, dtype=bool)
        self._span = (np.full(self.num_rows, np.inf), np.full(self.num_rows, -np.inf))
        lo, hi = source.track_span()
        for r in np.unique(rows):
            mine = rows == r
            self.ok[r] = np.array_equal(mkn[mine], self.mkn)
            self._span[0][r], self._span[1][r] = lo[mine].max(), hi[mine].min()
        self._lo, self._hi = (xp.asarray(v)[:, None] for v in self._span)  # (R, 1)
        # the source's harmonic of every (ok row, component): harmonics are in row order
        self._ok_rows = xp.asarray(np.flatnonzero(self.ok))
        index = np.flatnonzero(self.ok[rows]).reshape(self._ok_rows.size, self.num_components)
        self._index = xp.asarray(index)
        # s: the direction of each carrier between the ends of its track span
        carrier = source.eval_envelope(np.array([-np.inf, np.inf]))[2]
        self._sign = xp.where(carrier[:, 1] < carrier[:, 0], -1.0, 1.0)[:, None, None]
        self._last = (None, None)  # (t, source.eval_envelope(t)) of the last call

    def envelope(self, t):
        """``(R, C, nch, M)`` complex ``E``: the signed amplitude, zero outside the row's span.
        The evaluation is kept for :meth:`carrier` at the same object ``t``, which must not be
        modified in place in between."""
        xp = self.source.xp
        times = xp.asarray(t, dtype=float)
        inside = (times >= self._lo) & (times <= self._hi)  # (R, M)
        amp = self._rows(self._evaluate(t)[0], complex)
        return xp.where(inside[:, None, None, :], amp, 0.0)

    def carrier(self, t):
        """``(R, C, nch, M)`` ``Psi = s (Phi + r)`` [rad]; shares the evaluation of
        :meth:`envelope` at the same object ``t``, which must not be modified in place in
        between."""
        _, residual, carrier = self._evaluate(t)
        return self._rows(self._sign * (carrier[:, None, :] + residual), float)

    def span(self):
        return self._span

    def signal_span(self):
        return self.source.signal_span()

    def exact_channels(self, row, t):
        """Exact ``(nch, len(t))`` channels of row ``row`` (the source's ``td_channels``)."""
        return self.source.td_channels(row, t)

    def _evaluate(self, t):
        """The source's ``eval_envelope(t)``, kept for a next call with the same object ``t``:
        the core asks the envelope and the carrier at the same nodes in turn."""
        if self._last[0] is not t:
            self._last = (t, self.source.eval_envelope(t))
        return self._last[1]

    def _rows(self, values, dtype):
        """``(R, C, ...)`` of the source's ``(C_all, ...)`` values, zero on the rows not ok."""
        xp = self.source.xp
        out = xp.zeros((self.num_rows, self.num_components, *values.shape[1:]), dtype=dtype)
        out[self._ok_rows] = values[self._index]
        return out


def emri_heterodyned_template(
    waveform,
    *,
    fallback=None,
    max_drift=0.6,
    tail=64800.0,
    n_side=60,
    precision="single",
    overlap=1,
    pin_fallback_modes=False,
) -> HeterodynedTemplate:
    """:class:`HeterodynedTemplate` of a sparse EMRI ``waveform``, corrected by segment tables.

    The reference's FEW modes are read at the reference, under the call's selection keywords,
    and every later source is built with them (``tracks_of.modes``). The sparse response starts
    every FEW call from a fresh stepper (``EMRISparseResponse.few_holder``), so the tracks and
    the default fallback do not depend on the calls before them, alone or inside a batch; a
    custom ``fallback`` (the dense class) is not reset here. Parameters are the waveform's 14,
    positionally.

    Args:
        waveform: An :class:`EMRISparseSTFTWaveform`: the tracks and the default fallback.
        fallback: Another generator with the waveform's signature (the dense
            :class:`EMRITDIWaveform`); its templates are placed on the data grid.
        max_drift: As :class:`HeterodynedTemplate`.
        tail: Duration kept exact before the end of the reference's tracks [s] (see
            :class:`SegmentTables`). 12 h left a plunging 36 d source at 3.7e-3 / 2.1e-2 (worst
            ``sqrt(<delta|delta>)`` at one / ten steps), 18 h gives 9.9e-4 / 2.9e-3; calibrated
            on that one source.
        n_side: Frequency bins kept on each side of a harmonic's track in the tables (not the
            waveform's own fill band ``waveform.n_side``). 60 is within a factor 1.5 of the
            full band on an 8 d source with a Tukey window of alpha = 0.5; calibrated on that one
            source, not for other windows (the boxcar of ``tukey_alpha = 0`` included).
        precision: As :class:`SegmentTables`.
        overlap: Of :func:`segment_grid`. The waveform makes the contiguous grid only: with
            ``overlap > 1`` a ``fallback`` must produce the overlapping grid (used as given).
        pin_fallback_modes: While a reference is set, call the fallback with the reference's
            FEW modes (``mode_selection=tracks_of.modes``), as the tracks are built, so that a
            row that falls back does not jump with a change of the selected harmonics (O(1) in
            ``sqrt(<d|d>)`` measured). The reference's own template keeps its free selection. A
            caller's ``mode_selection`` chooses the reference's list and is replaced by it
            afterwards, as for the tracks; a custom ``fallback`` must accept that keyword.

    Raises:
        ValueError: if ``waveform`` is not an :class:`EMRISparseSTFTWaveform`, or ``overlap > 1``
            comes without a ``fallback``.
    """
    from .waveform import EMRISparseSTFTWaveform  # imports FEW: not at this module's import

    if not isinstance(waveform, EMRISparseSTFTWaveform):
        raise ValueError(
            f"emri_heterodyned_template needs an EMRISparseSTFTWaveform, got {type(waveform)}."
        )
    if overlap != 1 and fallback is None:
        raise ValueError(
            f"overlap={overlap}: the waveform's templates are on the contiguous grid; pass a "
            "fallback that produces the overlapping grid."
        )
    xp = waveform.xp
    grid = segment_grid(waveform, overlap=overlap, window=asnumpy(waveform.stft_window))
    if fallback is None:
        fallback = waveform  # already on the data grid
    elif overlap == 1:
        fallback = _on_data_grid(fallback, grid, xp)
    correction = SegmentTables(grid, tail=tail, n_side=n_side, precision=precision, xp=xp)
    template = _ModePinnedTemplate if pin_fallback_modes else HeterodynedTemplate
    return template(fallback, _ReferenceModeTracks(waveform), correction, max_drift=max_drift)


class _ModePinnedTemplate(HeterodynedTemplate):
    """:class:`HeterodynedTemplate` whose fallback takes the reference's FEW modes while a
    reference is set (``pin_fallback_modes``): a new reference's template keeps its own free
    selection, and a failed ``set_reference`` leaves nothing pinned."""

    def __init__(self, fallback, tracks_of, correction, **kwargs):
        self._pin = _PinnedFallback(fallback, tracks_of)
        super().__init__(self._pin, tracks_of, correction, **kwargs)

    def set_reference(self, *params, **kwargs):
        self._pin.pinned = False
        super().set_reference(*params, **kwargs)
        self._pin.pinned = True


class _PinnedFallback:
    """``fallback``, called with ``mode_selection=tracks_of.modes`` while ``pinned``."""

    def __init__(self, fallback, tracks_of):
        self.fallback, self.tracks_of = fallback, tracks_of
        self.pinned = False

    def __call__(self, *params, **kwargs):
        if self.pinned:
            kwargs = {**kwargs, "mode_selection": self.tracks_of.modes}
        return self.fallback(*params, **kwargs)


class _ReferenceModeTracks:
    """``tracks_of`` of :func:`emri_heterodyned_template`: :class:`EMRICarrierTracks` of sources
    built with the reference's FEW ``modes`` (``(l, m, k, n)``), each row checked against the
    reference's harmonics ``mkn``. Both are read by the reference's call (``nodes=None``)."""

    def __init__(self, waveform):
        self.waveform = waveform
        self.modes = self.mkn = None

    def __call__(self, params, nodes, **kwargs):
        sky_keywords = sorted({"ra", "dec"} & kwargs.keys())
        if len(params) != 14 or sky_keywords:
            raise ValueError(
                "The heterodyned template takes the waveform's 14 parameters positionally "
                f"(..., ra, dec), as it splits a batch by position: got {len(params)} and the "
                f"keywords {sky_keywords}."
            )
        kwargs.pop("merger_time", None)  # ignored, as by the waveform
        if nodes is None:  # only HeterodynedTemplate.set_reference asks so: the reference
            self.modes, self.mkn = self._modes_of(params, kwargs), None
        source = self.waveform._track_source(*params, **{**kwargs, "mode_selection": self.modes})[0]
        tracks = EMRICarrierTracks(source, self.mkn)
        if self.mkn is None:
            self.mkn = tracks.mkn
        return tracks

    def _modes_of(self, params, kwargs):
        """FEW's modes of row 0 of ``params``: one ``few_holder`` call, as the source makes it."""
        wf = self.waveform
        m1, m2, a, p0, e0, x0, dist, qK, phiK, Pp, Pt, Pr, ra, dec = (
            float(asnumpy(p).ravel()[0]) for p in params
        )
        qS, phiS = wf.convert_sky_coords(ra, dec)
        holder = wf._sparse_setup()[0].few_holder(
            (m1, m2, a, p0, e0, x0, dist, qS, phiS, qK, phiK, Pp, Pt, Pr), **kwargs
        )
        modes = zip(holder.ls, holder.ms, holder.ks, holder.ns)
        return [tuple(int(v) for v in mode) for mode in modes]


def _on_data_grid(generator, grid, xp):
    """``generator`` with its templates placed on the data grid (``start_times = data_t0``)."""

    def placed(*params, **kwargs):
        template, start_freqs, start_times = generator(*params, **kwargs)
        data_start = xp.full(template.shape[0], grid.t0)
        return grid.place(template, start_times, xp=xp), start_freqs, data_start

    return placed

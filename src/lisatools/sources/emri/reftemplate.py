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
from .waveform import EMRISparseSTFTWaveform

__all__ = ["EMRICarrierTracks", "emri_heterodyned_template"]


class EMRICarrierTracks:
    """Carrier tracks of an :class:`~.sparse_tracks.EMRITrackSource`, at any time.

    The source's harmonics are flat over its rows; here they are ``(R, C, ...)``. A row is ok
    when it has harmonics and their ``(m, k, n)`` list is ``expected_mkn``; the other rows hold
    a zero envelope and a zero carrier.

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
        # the source's harmonic of every (ok row, component): harmonics are in row order
        self._ok_rows = xp.asarray(np.flatnonzero(self.ok))
        index = np.flatnonzero(self.ok[rows]).reshape(self._ok_rows.size, self.num_components)
        self._index = xp.asarray(index)
        # s: the direction of each carrier between the ends of its track span
        carrier = source.eval_envelope(np.array([-np.inf, np.inf]))[2]
        self._sign = xp.where(carrier[:, 1] < carrier[:, 0], -1.0, 1.0)[:, None, None]

    def envelope(self, t):
        """``(R, C, nch, M)`` complex ``E``: the signed amplitude."""
        return self._rows(self.source.eval_envelope(t)[0], complex)

    def carrier(self, t):
        """``(R, C, nch, M)`` ``Psi = s (Phi + r)`` [rad]."""
        _, residual, carrier = self.source.eval_envelope(t)
        return self._rows(self._sign * (carrier[:, None, :] + residual), float)

    def span(self):
        return self._span

    def signal_span(self):
        return self.source.signal_span()

    def exact_channels(self, row, t):
        """Exact ``(nch, len(t))`` channels of row ``row`` (the source's ``td_channels``)."""
        return self.source.td_channels(row, t)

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
    tail=43200.0,
    n_side=None,
    precision="single",
    overlap=1,
) -> HeterodynedTemplate:
    """:class:`HeterodynedTemplate` of a sparse EMRI ``waveform``, corrected by segment tables.

    The reference's FEW modes are read at the reference, under the call's selection keywords,
    and every later source is built with them (``tracks_of.modes``). Every FEW call of the
    object starts from a fresh stepper (:func:`_fresh_stepper`), so that equal parameters give
    equal templates. Parameters are the waveform's 14 positional ones.

    Args:
        waveform: An :class:`EMRISparseSTFTWaveform`: the tracks and the default fallback.
        fallback: Another generator with the waveform's signature (the dense
            :class:`EMRITDIWaveform`); its templates are placed on the data grid.
        max_drift: As :class:`HeterodynedTemplate`.
        tail, n_side, precision: As :class:`SegmentTables` (``n_side`` default:
            ``waveform.n_side``).
        overlap: Of :func:`segment_grid`. The waveform makes the contiguous grid only: with
            ``overlap > 1`` a ``fallback`` must produce the overlapping grid (used as given).

    Raises:
        ValueError: if ``waveform`` is not an :class:`EMRISparseSTFTWaveform`, or ``overlap > 1``
            comes without a ``fallback``.
    """
    if not isinstance(waveform, EMRISparseSTFTWaveform):
        raise ValueError(
            f"emri_heterodyned_template needs an EMRISparseSTFTWaveform, got {type(waveform)}."
        )
    if overlap != 1 and fallback is None:
        raise ValueError(
            f"overlap={overlap}: the waveform's templates are on the contiguous grid; pass a "
            "fallback that produces the overlapping grid."
        )
    xp, grid = waveform.xp, segment_grid(waveform, overlap=overlap)
    if fallback is None:
        fallback = _from_fresh_stepper(waveform)
    elif overlap == 1:
        fallback = _on_data_grid(fallback, grid, xp)
    n_side = waveform.n_side if n_side is None else n_side
    correction = SegmentTables(grid, tail=tail, n_side=n_side, precision=precision, xp=xp)
    return HeterodynedTemplate(
        fallback, _ReferenceModeTracks(waveform), correction, max_drift=max_drift
    )


class _ReferenceModeTracks:
    """``tracks_of`` of :func:`emri_heterodyned_template`: :class:`EMRICarrierTracks` of sources
    built with the reference's FEW ``modes`` (``(l, m, k, n)``), each row checked against the
    reference's harmonics ``mkn``. Both are read by the reference's call (``nodes=None``)."""

    def __init__(self, waveform):
        self.waveform = waveform
        self.modes = self.mkn = None

    def __call__(self, params, nodes, **kwargs):
        kwargs.pop("merger_time", None)  # ignored, as by the waveform
        if nodes is None:
            self.modes, self.mkn = self._modes_of(params, kwargs), None
        _fresh_stepper(self.waveform)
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
        _fresh_stepper(wf)
        holder = wf._sparse_setup()[0].few_holder(
            (m1, m2, a, p0, e0, x0, dist, qS, phiS, qK, phiK, Pp, Pt, Pr), **kwargs
        )
        modes = zip(holder.ls, holder.ms, holder.ks, holder.ns)
        return [tuple(int(v) for v in mode) for mode in modes]


def _fresh_stepper(waveform):
    """Start the next FEW trajectory as a fresh module would. DOPR853 keeps its step-size
    controller from one trajectory to the next (``few.trajectory.pool.reset_stepper``), which FEW
    documents can change a trajectory at the integrator's tolerance: starting fresh makes the
    templates a function of the parameters alone, so ``zeta - zeta0`` is exactly zero at the
    reference whatever came before."""
    from few.trajectory.pool import reset_stepper

    reset_stepper(waveform.waveform.waveform_generator.inspiral_generator)


def _from_fresh_stepper(waveform):
    """``waveform`` as a generator whose every call starts from a fresh stepper."""

    def generator(*params, **kwargs):
        _fresh_stepper(waveform)
        return waveform(*params, **kwargs)

    return generator


def _on_data_grid(generator, grid, xp):
    """``generator`` with its templates placed on the data grid (``start_times = data_t0``)."""

    def placed(*params, **kwargs):
        template, start_freqs, start_times = generator(*params, **kwargs)
        data_start = xp.full(template.shape[0], grid.t0)
        return grid.place(template, start_times, xp=xp), start_freqs, data_start

    return placed

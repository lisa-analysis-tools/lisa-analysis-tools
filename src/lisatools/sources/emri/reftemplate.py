"""EMRI templates heterodyned with a reference (:mod:`lisatools.reftemplate`).

The sparse track source gives channel ``X`` of harmonic ``c`` (a -m partner is a harmonic of its
own) as ``a cos(Phi + r)``: the signed amplitude ``a`` and the residual phase ``r`` of the response
splines, and the harmonic's exact carrier ``Phi``. As carrier tracks, ``E = a`` and
``Psi = s (Phi + r)``, with ``s`` the direction of ``Phi`` so that ``Psi`` increases. Rows are
templates, components their harmonics; a proposal is built with the reference's FEW modes, so
that it has the reference's harmonics.
"""

from __future__ import annotations

from functools import partial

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
    sign inside the span does not get an increasing ``Psi`` (``SegmentTables`` keeps the
    segments where it runs backwards exact).

    Args:
        source: The track source of the ``R`` templates.
        expected_mkn: ``(C, 3)`` harmonics every row must have, in order (default: those of the
            first row that has harmonics).
    """

    def __init__(self, source, expected_mkn=None, *, native_kernel=None):
        self.source, xp = source, source.xp
        self._eval_envelope = source.eval_envelope
        if native_kernel is not None and hasattr(source, "native_eval_envelope"):
            self._eval_envelope = partial(source.native_eval_envelope, kernel=native_kernel)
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
        self._last = (None, None)
        carrier = self._evaluate(np.array([-np.inf, np.inf]))[2]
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
            self._last = (t, self._eval_envelope(t))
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
    window=None,
    pin_fallback_modes=True,
    correction_backend="auto",
    reference_threshold_factor: float = 0.01,
) -> HeterodynedTemplate:
    """:class:`HeterodynedTemplate` of a sparse EMRI ``waveform``, corrected by segment tables.

    :meth:`~HeterodynedTemplate.set_reference` first reads the reference's FEW modes under the
    call's selection keywords (``tracks_of.modes``, one FEW call), then its harmonics from its
    tracks (``tracks_of.mkn``); every later source is built with those modes and its rows are
    checked against those harmonics. A failed ``set_reference`` leaves neither (nor a pinned
    fallback). The sparse response starts every FEW call from a fresh stepper
    (``EMRISparseResponse.few_holder``), so the tracks and the default fallback do not depend on
    the calls before them, alone or inside a batch; a custom ``fallback`` (the dense class) is
    not reset here. Parameters are the waveform's 14, positionally.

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
        correction_backend: `"auto"`, `"array"`, `"native"` or `"jax"`.
            Selects the correction implementation on the waveform's external tracks.
        overlap: Of :func:`segment_grid`. The waveform makes the contiguous grid only: with
            ``overlap > 1`` a ``fallback`` must produce the overlapping grid (used as given), and
            ``window`` is required.
        window: ``(nperseg,)`` window of the grid's segments, with which the tables are built
            (default: the waveform's ``stft_window``): the window of whatever makes ``h0``. With
            ``overlap > 1``, the window of the fallback that makes the overlapping grid; another
            window than the waveform's needs a ``fallback`` that uses it.
        pin_fallback_modes: Call the fallback, for the rows that fall back, with the reference's
            FEW modes (``mode_selection=tracks_of.modes``), as the tracks are built: a row that
            falls back does not jump with a change of the selected harmonics (O(1) in
            ``sqrt(<d|d>)`` measured), and ``het(*theta0)`` is ``het.fallback(*theta0)`` bit for
            bit. A caller's ``mode_selection`` chooses the reference's list and is replaced by it
            afterwards, as for the tracks. On by default (since 2026-12-16). Pass
            ``pin_fallback_modes=False`` for the free selection (the fallback picks its own
            harmonics per proposal, the default before 2026-12-16). Either way the reference's
            own template ``h0`` is made with the reference's modes (since 2026-12-17): the
            correction is relative to it, so it carries the tracks' harmonics. A custom
            ``fallback`` must therefore accept ``mode_selection`` with or without pinning; and
            unpinned, ``het(*theta0)`` is ``het.fallback(*theta0)`` only at
            ``reference_threshold_factor=1``.
        reference_threshold_factor: The reference's FEW modes are selected at this factor times
            the ``mode_selection_threshold`` of the :meth:`set_reference` call (the caller's
            keyword, else the FEW call's own default, read from the generator); a
            ``mode_selection`` given to :meth:`set_reference` is used as given. The reference's
            own template, the proposals and the pinned fallback are built with the reference's
            modes; with ``pin_fallback_modes=False`` the rows that fall back keep the call's own
            threshold. Default 0.01
            (since 2026-12-17): over 30 Run 2 proposals the list at 1/100 of the run's threshold
            always held the proposal's own list and gave a smaller error than the free selection
            on 30/30 (median ratio 0.099; at 1/10, 2/30 were still worse), see
            ``scripts/validation/emri_run2_results/mode_margin/README.md``. The cost on CPU:
            2.6x the harmonics, 1.6x the fast-path call, up to 2.75x the reference setup and up
            to 354 MB of reference tables (GPU unmeasured). Pass ``reference_threshold_factor=1``
            for the call's own list (the default before 2026-12-17).

    Raises:
        ValueError: if ``waveform`` is not an :class:`EMRISparseSTFTWaveform`, if ``overlap > 1``
            comes without a ``fallback`` or a ``window``, if a ``window`` other than the
            waveform's comes without a ``fallback``, or if ``reference_threshold_factor`` is not
            in ``(0, 1]``.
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
    if overlap != 1 and window is None:
        raise ValueError(
            f"overlap={overlap}: pass the window of the fallback that makes the overlapping grid; "
            "the tables must use it, as h0 is that fallback's."
        )
    xp = waveform.xp
    own_window = asnumpy(waveform.stft_window)
    window = own_window if window is None else asnumpy(window)
    if fallback is None and not np.array_equal(window, own_window):
        raise ValueError(
            "A window other than the waveform's stft_window needs the fallback that uses it: "
            "with the default fallback, h0 is made with the waveform's window."
        )
    grid = segment_grid(waveform, overlap=overlap, window=window)
    if fallback is None:
        fallback = waveform  # already on the data grid
    elif overlap == 1:
        fallback = _on_data_grid(fallback, grid, xp)
    options = dict(tail=tail, n_side=n_side, precision=precision, xp=xp)
    if correction_backend == "jax":
        from ...jax.reftemplate.corrections import JaxSegmentTables
        from ...jax.reftemplate.emri import response_waveform
        from ...jax.reftemplate.tracks import JaxEMRICarrierTracks

        correction = JaxSegmentTables(grid, **options)
        tracks_of = _ReferenceModeTracks(response_waveform(waveform), JaxEMRICarrierTracks)
    else:
        from ...reftemplate._native import resolve_kernel

        kernel = resolve_kernel(waveform, correction_backend, "reftemplate_segment_tables")
        correction = SegmentTables(grid, native_kernel=kernel, **options)
        nodes_kernel = resolve_kernel(waveform, correction_backend, "reftemplate_emri_nodes")
        tracks_of = _ReferenceModeTracks(waveform, partial(EMRICarrierTracks, native_kernel=nodes_kernel))
    return _EMRIHeterodynedTemplate(
        fallback,
        tracks_of,
        correction,
        max_drift=max_drift,
        pin_fallback_modes=pin_fallback_modes,
        reference_threshold_factor=reference_threshold_factor,
    )


class _EMRIHeterodynedTemplate(HeterodynedTemplate):
    """:class:`HeterodynedTemplate` of :func:`emri_heterodyned_template`, with an explicit
    reference step: :meth:`set_reference` fixes the reference's FEW modes (at
    ``reference_threshold_factor`` times the call's threshold), then sets the reference (its
    harmonics come with its tracks). The reference's own template is made with those modes; with
    ``pin_fallback_modes`` the rows that fall back take them too."""

    # the policies' defaults are the factory's (emri_heterodyned_template: True, 0.01), not these
    def __init__(
        self,
        fallback,
        tracks_of,
        correction,
        *,
        pin_fallback_modes=False,
        reference_threshold_factor=1.0,
        **kwargs,
    ):
        factor = float(reference_threshold_factor)
        if not 0.0 < factor <= 1.0:
            raise ValueError(
                f"reference_threshold_factor must be in (0, 1], got {reference_threshold_factor!r}."
            )
        self.reference_threshold_factor = factor
        self._pin = _PinnedFallback(fallback, tracks_of)
        self.pin_fallback_modes = bool(pin_fallback_modes)
        super().__init__(self._pin, tracks_of, correction, **kwargs)

    def set_reference(self, *params, **kwargs):
        """As :meth:`HeterodynedTemplate.set_reference`, the reference's FEW modes fixed first; on
        any error no reference, no modes, no harmonics and nothing pinned are left. The
        reference's own template is made with the reference's modes whatever the policy: the
        correction is relative to it, so it must carry the tracks' harmonics."""
        self._reference = None  # first, as the base does: _modes_of may already raise
        self._forget_modes()
        try:
            self.tracks_of.modes = self.tracks_of._modes_of(
                params, kwargs, self.reference_threshold_factor
            )
            self._pin.pinned = True  # the base's first call: the reference's own template
            super().set_reference(*params, **kwargs)
            self._pin.pinned = self.pin_fallback_modes  # the rows that fall back
        except Exception:
            self._forget_modes()
            raise

    def _reference_tracks(self, params, kwargs):
        tracks0 = super()._reference_tracks(params, kwargs)  # mkn is None: its own harmonics
        self.tracks_of.mkn = tracks0.mkn
        return tracks0

    def _forget_modes(self):
        self.tracks_of.modes = self.tracks_of.mkn = None
        self._pin.pinned = False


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
    reference's harmonics ``mkn`` (against its own while ``mkn`` is None). A call changes
    neither: the template's reference step sets both."""

    def __init__(self, waveform, carrier_tracks=EMRICarrierTracks):
        self.waveform = waveform
        self.carrier_tracks = carrier_tracks
        self.modes = self.mkn = None

    def __call__(self, params, nodes, **kwargs):
        kwargs = _few_keywords(params, kwargs)
        source = self.waveform._track_source(*params, **{**kwargs, "mode_selection": self.modes})[0]
        return self.carrier_tracks(source, self.mkn)

    def _modes_of(self, params, kwargs, threshold_factor=1.0):
        """FEW's modes of row 0 of ``params``: one ``few_holder`` call, as the source makes it,
        at ``threshold_factor`` times the call's ``mode_selection_threshold`` (an explicit
        ``mode_selection`` is used as given)."""
        kwargs = _few_keywords(params, kwargs)
        wf = self.waveform
        response = wf._sparse_setup()[0]
        if threshold_factor != 1.0 and kwargs.get("mode_selection") is None:
            if "mode_selection_threshold" in kwargs:
                threshold = kwargs["mode_selection_threshold"]
            else:
                threshold = _few_call_threshold(response.few_gen)
            if threshold is None:  # FEW then takes its mode selector's own
                threshold = response.few_gen.mode_selector.mode_selection_threshold
            kwargs["mode_selection_threshold"] = threshold_factor * threshold
        m1, m2, a, p0, e0, x0, dist, qK, phiK, Pp, Pt, Pr, ra, dec = (
            float(asnumpy(p).ravel()[0]) for p in params
        )
        qS, phiS = wf.convert_sky_coords(ra, dec)
        holder = response.few_holder(
            (m1, m2, a, p0, e0, x0, dist, qS, phiS, qK, phiK, Pp, Pt, Pr), **kwargs
        )
        modes = zip(holder.ls, holder.ms, holder.ks, holder.ns)
        return [tuple(int(v) for v in mode) for mode in modes]


def _few_keywords(params, kwargs) -> dict:
    """``kwargs`` without ``merger_time`` (ignored, as by the waveform); ``params`` must be the
    waveform's 14 parameters, given positionally."""
    sky_keywords = sorted({"ra", "dec"} & kwargs.keys())
    if len(params) != 14 or sky_keywords:
        raise ValueError(
            "The heterodyned template takes the waveform's 14 parameters positionally "
            f"(..., ra, dec), as it splits a batch by position: got {len(params)} and the "
            f"keywords {sky_keywords}."
        )
    return {key: value for key, value in kwargs.items() if key != "merger_time"}


def _few_call_threshold(few_gen):
    """The ``mode_selection_threshold`` of a FEW call that does not give one: the default of the
    generator's ``__call__``, else (a ``__call__`` that forwards ``**kwargs``, as
    ``FastKerrEccentricEquatorialFlux``'s) of its ``_generate_waveform`` (FEW's own value, not a
    copy of it; ``None`` there means the mode selector's)."""
    from inspect import signature

    for name in ("__call__", "_generate_waveform"):
        method = getattr(few_gen, name, None)
        if method is None:
            continue
        parameter = signature(method).parameters.get("mode_selection_threshold")
        if parameter is not None:
            return parameter.default
    raise ValueError(
        f"Cannot read FEW's default mode_selection_threshold of {type(few_gen).__name__}: "
        "pass mode_selection_threshold to set_reference, or reference_threshold_factor=1."
    )


def _on_data_grid(generator, grid, xp):
    """``generator`` with its templates placed on the data grid (``start_times = data_t0``)."""

    def placed(*params, **kwargs):
        template, start_freqs, start_times = generator(*params, **kwargs)
        data_start = xp.full(template.shape[0], grid.t0)
        return grid.place(template, start_times, xp=xp), start_freqs, data_start

    return placed

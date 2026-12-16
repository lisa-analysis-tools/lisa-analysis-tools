"""MBHB STFT templates built directly from the on-the-fly tracks (:mod:`lisatools.direct_stft`).

The on-the-fly response gives, per mode (sub-source ``b * num_modes + m``) and TDI channel,
``Re[c exp(-1j phase_ref)]``, the complex envelope ``c`` and the carrier ``phase_ref`` splined on
the mode's nodes (``TDTDIOutput.tdi_envelope_spl`` and ``phase_ref_spl``; an STFT target adds a
zero anchor one sample beyond each end). :class:`MBHDirectSTFT` hands the coefficients of those
very splines to :func:`~lisatools.direct_stft.direct_stft`, so that the direct template and the
waveform's dense one share one interpolant. Rows are binaries, components their modes, and a mode
and its negative-m partner (one frequency track, up to its sign) form a family.
"""

from __future__ import annotations

from copy import copy

import numpy as np

from ...direct_stft import CubicTracks, direct_stft
from ...direct_stft.stft import DEFAULT_MAX_PAIRS
from ...direct_stft.tracks import SampleReplacements
from ...reftemplate import segment_grid
from ...utils.utility import get_array_module

__all__ = ["MBHDirectSTFT"]


class MBHDirectSTFT:
    """STFT templates of an on-the-fly MBH waveform, built from its tracks to a tolerance.

    Called as the waveform is, it returns what an STFT waveform returns, ``(template (B, nch, NT,
    NF), start_freqs (B,), start_times (B,))``, on the whole grid :attr:`grid` (``start_times`` is
    its ``t0``). The transform of :meth:`tracks` targets relative L2 error ``tol``
    per segment against dense evaluation of the same splines. The noise-weighted
    error used by a likelihood depends on the source and covariance. Set ``tol=0``
    for full-cadence evaluation.

    With ``waveform.merger_response="production"`` (the waveform's default), the cached tracks
    also carry each binary's local, tapered summed XYZ on the detector data clock (the waveform's
    ``dt``) and waveform device; each binary is built alone, on the response clock the waveform
    gives it. Every window intersecting that block is transformed at full cadence; overlapping
    windows share one corrected sample series. Other windows use the chosen tolerance.

    It carries the settings ``segment_grid`` reads, taken from the waveform, so that as the
    ``fallback=`` of :func:`~lisatools.sources.bbh.reftemplate.mbh_heterodyned_template` its grid
    is checked. It can be that fallback only with ``method="sparse"`` and a waveform whose
    ``merger_response`` is not ``"production"`` (the default ``method="native_hermite"`` takes no
    fallback but the waveform itself, and a production-merger waveform requires that method), and
    only on the waveform's own grid: on another one (``overlap > 1`` or another window), which
    those settings cannot describe, its ``analysis_domain`` is not ``"STFT"`` but says why, so
    ``segment_grid`` and the fallback check refuse it with a ``ValueError``. As that fallback of a
    waveform with ``response_epoch="merger_day"`` it follows the reference's merger day: each
    ``set_reference`` binds a :meth:`with_response_epoch` copy to the day boundary nearest the
    reference's merger, and the template calls that copy. The copy keeps its own
    :attr:`last_stats`; the adapter given is not changed.

    Args:
        waveform: A ``TDTDIOnFlyWaveformBase`` with an STFT target and phentax's mode lists
            (``PhenomTHMTDIOnFlyWaveform``). Read: ``build_tdi_tracks`` (``_production_tracks``
            under the bounded merger), the settings ``segment_grid`` reads, and
            ``waveform.waveform``'s ``ells, mms, negative_ls, negative_mms``; for
            :meth:`with_response_epoch`, its ``with_response_epoch``.
        tol: Tolerance of :func:`~lisatools.direct_stft.direct_stft`: per segment, the relative L2
            difference from the dense template over channels and kept bins. Default ``1e-5``
            (since 2026-12-16; ``1e-4`` before): at ``1e-4``, Run 2 sources 7, 10 and 13 lose
            9.64, 1.01 and 0.023 log-likelihood units against the dense template of the same
            tracks; at ``1e-5`` the weighted residuals of all three fall below 0.007 (a loss
            below 2e-5; ``docs/direct_stft/weighted-fac6446c.md``).
        overlap, window: Of the grid (:func:`~lisatools.reftemplate.segment_grid`); the defaults
            give the waveform's own STFT grid.
        max_depth: Maximum partition depth. The default allows one split per active span.
        max_pairs: Executor workspace in member-sample pairs, or None for whole batches.
        family_backend: Family sampler of :func:`~lisatools.direct_stft.direct_stft`
            (``"array"``, ``"native"`` or ``"jax"``).
        stats: Keep the ``stats`` of each call in :attr:`last_stats` (on a GPU this synchronises
            the device around every stage and reads the counters back).

    Attributes:
        grid: The :class:`~lisatools.reftemplate.SegmentGrid` of the templates.
        mode_family: ``(num_modes,)`` host int64, the family label of each mode.
        last_stats: With ``stats=True``, the ``stats`` of
            :func:`~lisatools.direct_stft.direct_stft` in the last call of this object; else None.
        response_epoch: The waveform's response clock setting (read-only).
        analysis_domain: ``"STFT"`` on the waveform's own grid, else why the adapter is not.
        nperseg, domain_settings, dt, data_t0, tukey_alpha, freq_min, freq_max: The waveform's,
            read at construction.
    """

    def __init__(
        self,
        waveform,
        tol=1e-5,
        *,
        overlap=1,
        window=None,
        max_depth=None,
        max_pairs=DEFAULT_MAX_PAIRS,
        family_backend="array",
        stats=False,
    ):
        self.waveform, self.tol, self.max_depth, self.stats = waveform, tol, max_depth, stats
        self.family_backend = family_backend
        self.max_pairs = max_pairs
        self.grid = segment_grid(waveform, overlap, window)
        own = segment_grid(waveform)
        causes = []
        if not np.array_equal(self.grid.start, own.start):
            causes.append(f"overlap={overlap}")
        if not np.array_equal(self.grid.window, own.window):
            causes.append("another window")
        # what segment_grid reads: segment_grid(self) is self.grid, or refuses a grid that these
        # settings cannot describe (analysis_domain is then not "STFT" but says why)
        self.analysis_domain = "STFT"
        if causes:
            self.analysis_domain = f"STFT on its own grid ({', '.join(causes)}): not a fallback"
        self.nperseg = waveform.nperseg
        self.domain_settings = waveform.domain_settings
        self.dt = waveform.dt
        self.data_t0 = waveform.data_t0
        self.tukey_alpha = waveform.tukey_alpha
        self.freq_min, self.freq_max = waveform.freq_min, waveform.freq_max
        self.mode_family = _mode_families(waveform.waveform)
        self.last_stats = None

    @property
    def response_epoch(self):
        """The waveform's ``response_epoch`` (``"merger_day"``, a fixed origin in absolute
        seconds or ``None``); ``None`` for a waveform without one."""
        return getattr(self.waveform, "response_epoch", None)

    def with_response_epoch(self, setting) -> MBHDirectSTFT:
        """A shallow copy on ``self.waveform.with_response_epoch(setting)``: grid, tolerance and
        every other setting shared, its own :attr:`last_stats` (``None`` until it is called)."""
        bound = copy(self)
        bound.waveform = self.waveform.with_response_epoch(setting)
        bound.last_stats = None
        return bound

    def tracks(self, *params, **kwargs) -> CubicTracks:
        """The :class:`~lisatools.direct_stft.CubicTracks` of ``waveform.build_tdi_tracks(*params,
        **kwargs)``: component ``k`` is sub-source ``k`` (mode ``k % num_modes`` of binary
        ``k // num_modes``), on the knots and with the coefficients of its output splines (zero
        anchors included); rows are binaries, families :attr:`mode_family`.

        A batch built in parts (binaries of different layouts) is joined from the parts' splines,
        by a host loop over the parts: a shorter part's components are padded at their start to
        the common number of knots (:func:`_pad_start`), which changes no result of theirs.
        For the production merger response each source supplies its own singleton fit
        and corrected sample block, used by both ``direct_stft`` and ``dense_stft``.
        """
        wf = self.waveform
        if getattr(wf, "merger_response", "onfly") == "production":
            from .merger_response import source_rows

            parts, blocks = [], []
            num_modes = self.mode_family.size
            for i, (theta, runtime) in enumerate(source_rows(wf, params, kwargs)):
                fit, patch = wf._production_tracks(theta, runtime)
                if fit.num_modes != num_modes or fit.num_binaries != 1:
                    raise ValueError("Expected one native mode fit per bounded binary")
                parts.append((i * num_modes + np.arange(num_modes), fit))
                blocks.append(None if patch is None else (patch.first, patch.xyz))
            num_rows = len(parts)
            replacements = SampleReplacements(wf.data_t0, wf.dt, wf.domain_settings.N, tuple(blocks))
        else:
            on_fly = wf.build_tdi_tracks(*params, **kwargs)
            num_modes, num_rows = on_fly.num_modes, on_fly.num_binaries
            parts = on_fly.parts or [(np.arange(num_rows * num_modes), on_fly)]
            replacements = None
        if num_modes != self.mode_family.size:
            raise ValueError(
                f"The tracks have {num_modes} modes, the waveform's mode lists (ells + "
                f"negative_ls) give {self.mode_family.size}."
            )
        pieces = [_coefficients(part.output) for _, part in parts]  # host loop over the parts
        n = max(piece[0].shape[-1] for piece in pieces)
        xp = get_array_module(pieces[0][0])
        order = xp.asarray(np.argsort(np.concatenate([rows for rows, _ in parts])))  # batch order
        columns = zip(*(_pad_start(piece, n) for piece in pieces))
        knots, *coefficients = (xp.concatenate(column)[order] for column in columns)
        support = [getattr(part.output, "sample_support", None) for _, part in parts]
        bounds = None
        if any(s is not None for s in support):
            if any(s is None for s in support):
                raise ValueError("Only some track parts supplied detector-time sample support.")
            bounds = xp.concatenate(support)[order]
        sub = np.arange(knots.shape[0])
        return CubicTracks(
            knots=knots,
            envelope=tuple(coefficients[:4]),
            phase=tuple(coefficients[4:]),
            row=xp.asarray(sub // num_modes),
            family=xp.asarray(self.mode_family[sub % num_modes]),
            num_rows=num_rows,
            sample_support=bounds,
            replacements=replacements,
        )

    def __call__(self, *params, **kwargs):
        """``(template (B, nch, NT, NF) complex128 on grid, start_freqs (B,), start_times (B,))``
        of the binaries ``params`` (the waveform's arguments), on the waveform's array module.
        ``start_freqs`` is the frequency of the grid's first kept bin, as the waveform gives it."""
        tracks = self.tracks(*params, **kwargs)
        stats = {} if self.stats else None
        template = direct_stft(
            tracks,
            self.grid,
            self.tol,
            max_depth=self.max_depth,
            max_pairs=self.max_pairs,
            family_backend=self.family_backend,
            stats=stats,
        )
        self.last_stats = stats
        xp, num = tracks.xp, tracks.num_rows
        start_freqs = xp.full(num, self.grid.bin_lo / self.grid.duration)
        return template, start_freqs, xp.full(num, self.grid.t0)


def _mode_families(modes) -> np.ndarray:
    """``(num_modes,)`` host int64: a family label per output mode, in phentax's order (the
    ``m >= 0`` modes ``(ells, mms)``, then their partners ``(negative_ls, negative_mms)``). A mode
    ``(l, m)`` and its partner ``(l, -m)`` share a label; without negative modes every mode has its
    own.

    Args:
        modes: phentax's ``IMRPhenomTHM`` (the waveform's ``waveform``), or anything with its four
            lists.
    """
    ell = np.concatenate([np.asarray(modes.ells), np.asarray(modes.negative_ls)])
    m = np.concatenate([np.asarray(modes.mms), np.asarray(modes.negative_mms)])
    _, label = np.unique(np.stack([ell, np.abs(m)], axis=-1), axis=0, return_inverse=True)
    return label.reshape(-1).astype(np.int64)


def _coefficients(output) -> tuple:
    """An output's splines as they are: ``(knots (S, n), y, c1, c2, c3 of the envelope (S, nch, n)
    complex, y, c1, c2, c3 of the carrier (S, n))``; the envelope spline's ``[Re c; Im c]``
    curves joined into ``c``."""
    if not output.fill_splines:
        raise ValueError(
            "MBHDirectSTFT needs the output splines: build the tracks with fill_splines=True."
        )
    envelope, carrier = output.tdi_envelope_spl, output.phase_ref_spl
    nch = envelope.y.shape[-2] // 2
    curves = (envelope.y, envelope.c1, envelope.c2, envelope.c3)
    return (
        output.x,
        *(a[:, :nch] + 1j * a[:, nch:] for a in curves),
        carrier.y,
        carrier.c1,
        carrier.c2,
        carrier.c3,
    )


def _pad_start(piece, n) -> tuple:
    """The components of :func:`_coefficients` padded at their start to ``n`` knots: the first
    knot and the carrier's coefficients repeated (as the waveform's joined output repeats a
    shorter row's first entries), the envelope zero: the leading repeats that
    :class:`~lisatools.direct_stft.CubicTracks` accepts, which change no result of the components.
    """
    xp = get_array_module(piece[0])

    def pad(a, mode):
        return xp.pad(a, [(0, 0)] * (a.ndim - 1) + [(n - a.shape[-1], 0)], mode=mode)

    knots, envelope, carrier = piece[0], piece[1:5], piece[5:]
    return (
        pad(knots, "edge"),
        *(pad(a, "constant") for a in envelope),
        *(pad(a, "edge") for a in carrier),
    )

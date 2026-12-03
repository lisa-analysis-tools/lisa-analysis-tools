"""Synthetic source for the ``lisatools.reftemplate`` tests: linear chirps with known answers.

:class:`ChirpTracks` implements ``CarrierTracks`` in closed form, :func:`stub_waveform` stands in
for an STFT waveform where only its grid is read, and :func:`toy_fallback` is the exact template
generator of the chirps on a segment grid.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np


class ChirpTracks:
    """``C`` linear chirps seen in ``nch = 3`` channels, one row per offset from the reference.

    ``offsets`` ``(R, 3)``: relative amplitude change ``da``, frequency offset ``df`` [Hz] and phase
    offset ``dphi`` [rad] of each row. Envelope ``E_cX = amp_c g_X (1 + da) exp(i (X + c))``,
    constant in time; carrier ``Psi_c = 2 pi ((f0_c + df) tau + fdot_c tau^2 / 2) + dphi``,
    ``tau = t - t_lo``, the same in every channel. Given ``t_end``, the signal stops there: the
    spans end at ``t_end`` and :meth:`exact_channels` is tapered to zero over the last 600 s.
    """

    #: Channel gains ``g_X``.
    channel_gain = np.array([1.0, 0.7, -1.3])
    #: Length of the raised-cosine taper before ``t_end`` [s].
    taper_duration = 600.0

    def __init__(
        self,
        offsets,
        *,
        t_lo=0.0,
        t_hi=6 * 86400.0,
        t_end=None,
        f0=(2e-3, 3.1e-3, 4.7e-3),
        fdot=(2e-10, -1e-10, 5e-10),
        amp=(1.0, 0.6, 0.3),
        ok=None,
    ):
        self.offsets = np.atleast_2d(np.asarray(offsets, dtype=np.float64))
        self.f0, self.fdot, self.amp = (np.asarray(v, dtype=np.float64) for v in (f0, fdot, amp))
        self.t_lo = float(t_lo)
        self.t_end = t_end
        self.t_hi = float(t_hi if t_end is None else t_end)
        self.num_rows = self.offsets.shape[0]
        self.num_components = self.f0.size
        self.ok = np.ones(self.num_rows, bool) if ok is None else np.asarray(ok, dtype=bool)
        da = self.offsets[:, 0]
        phase = np.arange(3)[None, :] + np.arange(self.num_components)[:, None]  # X + c, (C, nch)
        reference = self.amp[:, None] * self.channel_gain * np.exp(1j * phase)  # (C, nch)
        self._envelope = reference[None] * (1.0 + da)[:, None, None]  # (R, C, nch)

    def envelope(self, t):
        """``(R, C, 3, M)`` complex128, constant in time."""
        return np.repeat(self._envelope[..., None], np.size(t), axis=-1)

    def carrier(self, t):
        """``(R, C, 1, M)`` float64 [rad]."""
        tau = np.asarray(t, dtype=np.float64) - self.t_lo
        df, dphi = self.offsets[:, 1, None, None], self.offsets[:, 2, None, None]
        f0, fdot = self.f0[:, None], self.fdot[:, None]
        psi = 2 * np.pi * ((f0 + df) * tau + fdot * tau**2 / 2) + dphi  # (R, C, M)
        return psi[:, :, None, :]

    def span(self):
        return np.full(self.num_rows, self.t_lo), np.full(self.num_rows, self.t_hi)

    def signal_span(self):
        return self.span()

    def exact_channels(self, row: int, t):
        """``(3, M)`` float64: the sum over components of ``Re[E exp(i Psi)]``, tapered at the end."""
        t = np.asarray(t, dtype=np.float64)
        wave = self._envelope[row][:, :, None] * np.exp(1j * self.carrier(t)[row])  # (C, 3, M)
        return wave.real.sum(axis=0) * self._taper(t)

    def frequency(self, t):
        """``(C, M)`` host: ``Psi' / 2 pi`` of row 0 [Hz]."""
        tau = np.asarray(t, dtype=np.float64) - self.t_lo
        return self.f0[:, None] + self.offsets[0, 1] + self.fdot[:, None] * tau

    def amplitude(self, t):
        """``(C, M)`` host: ``amp_c (1 + da)`` of row 0, without the channel gains."""
        level = self.amp * (1.0 + self.offsets[0, 0])
        return np.repeat(level[:, None], np.size(t), axis=1)

    def _taper(self, t):
        """1 until ``t_end - 600 s``, a raised cosine down to 0 at ``t_end``, 0 after."""
        if self.t_end is None:
            return np.ones_like(t)
        u = np.clip((self.t_end - t) / self.taper_duration, 0.0, 1.0)
        return 0.5 * (1.0 - np.cos(np.pi * u))


def stub_waveform(
    N, dt, nperseg, *, t0=0.0, tukey_alpha=0.5, freq_min=1e-4, freq_max=3e-2
) -> SimpleNamespace:
    """What :func:`lisatools.reftemplate.segment_grid` reads of an STFT waveform."""
    return SimpleNamespace(
        nperseg=nperseg,
        domain_settings=SimpleNamespace(N=N),
        dt=dt,
        data_t0=t0,
        tukey_alpha=tukey_alpha,
        freq_min=freq_min,
        freq_max=freq_max,
        analysis_domain="STFT",
    )


def toy_fallback(tracks_factory, grid):
    """Exact templates on every segment of ``grid``, as a waveform returns them.

    ``tracks_factory(params) -> ChirpTracks``. The generator returns ``(template (B, 3, NT, NF),
    start_freqs (B,), start_times (B,))``, the template being ``grid.transform`` of
    ``exact_channels``.
    """
    times = grid.times(np.arange(grid.start.size))  # (NT, nperseg)

    def generate(*params, **kwargs):
        tracks = tracks_factory(params)
        num = tracks.num_rows
        series = np.stack([tracks.exact_channels(r, times.ravel()) for r in range(num)])
        template = grid.transform(series.reshape(num, -1, *times.shape))
        start_freqs = np.full(num, grid.bin_lo / (grid.nperseg * grid.dt))
        return template, start_freqs, np.full(num, grid.t0)

    return generate

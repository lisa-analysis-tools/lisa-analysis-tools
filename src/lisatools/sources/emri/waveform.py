"""EMRI waveform classes wrapping ``few``'s :class:`GenerateEMRIWaveform` with the LISA TDI response."""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Optional, Tuple

from lisatools.utils.typing import NDArrayLike
import numpy as np
from few.waveform.waveform import GenerateEMRIWaveform

from ..waveformbase import AETTDIWaveform, TDPyResponseWaveformBase
from ..utils import icrs_to_ecliptic
from ...detector import EqualArmlengthOrbits
from ...response.directresponse import ResponseWrapper
from ...utils.constants import YRSID_SI
from ...utils.utility import get_array_module

# try:
#     import cupy as cp
# except ImportError:
#     pass


# _ = few.get_backend('cuda12x')


default_response_kwargs = dict(
    t0=30000.0,
    order=25,
    tdi="1st generation",
    tdi_chan="AET",
    orbits=EqualArmlengthOrbits(),
)


class LegacyEMRITDIWaveform(AETTDIWaveform):
    """Generate EMRI waveforms with the TDI LISA Response.

    Args:
        T: Observation time in years.
        dt: Time cadence in seconds.
        emri_waveform_args: Arguments for :class:`GenerateEMRIWaveforms`.
        emri_waveform_kwargs: Keyword arguments for :class:`GenerateEMRIWaveforms`.
        response_kwargs: Keyword arguments for :class:`ResponseWrapper`.

    """

    def __init__(
        self,
        T: Optional[float] = 1.0,
        dt: Optional[float] = 10.0,
        emri_waveform_args: Optional[tuple] = ("FastKerrEccentricEquatorialFlux",),
        emri_waveform_kwargs: Optional[dict] = {},
        response_kwargs: Optional[dict] = default_response_kwargs,
    ):

        # sky parameters in GenerateEMRIWaveform
        index_lambda = 8
        index_beta = 7

        for key in default_response_kwargs:
            response_kwargs[key] = response_kwargs.get(key, default_response_kwargs[key])
        gen_wave = GenerateEMRIWaveform(
            *emri_waveform_args,
            sum_kwargs=dict(pad_output=True),
            **emri_waveform_kwargs,
        )

        response_kwargs_in = deepcopy(response_kwargs)
        # parameters
        self.response = ResponseWrapper(
            gen_wave,
            T,
            dt,
            index_lambda,
            index_beta,
            flip_hx=True,  # set to True if waveform is h+ - ihx
            remove_sky_coords=False,
            is_ecliptic_latitude=False,
            **response_kwargs_in,
        )

    @property
    def dt(self) -> float:
        """Timestep in seconds."""
        return self.response.dt

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Generate the EMRI TDI waveform by delegating to the wrapped response.

        Args:
            *args: Positional arguments forwarded to :meth:`ResponseWrapper.__call__`.
            **kwargs: Keyword arguments forwarded to :meth:`ResponseWrapper.__call__`.

        Returns:
            The output of the underlying :class:`ResponseWrapper` call (TDI channels).
        """
        __doc__ = ResponseWrapper.__call__.__doc__
        try:
            return self.response(*args, **kwargs)
        except Exception as e:
            print(e)
            breakpoint()

class EMRITDIWaveform(TDPyResponseWaveformBase):
    """Generate EMRI waveforms with the TDI LISA Response.

    Args:
        waveform_class: The waveform class to use for generating the EMRI waveform. Propagated to :class:`few.waveform.waveform.GenerateEMRIWaveform`.
        waveform_kwargs: Keyword arguments for :class:`few.waveform.waveform.GenerateEMRIWaveform`.

        *args: Additional positional arguments forwarded to :class:`TDPyResponseWaveformBase`.
        **kwargs: Additional keyword arguments forwarded to :class:`TDPyResponseWaveformBase`.
    """

    #: Whether ``__call__`` takes arrays of parameters, one template per row in one call
    #: (:class:`~lisatools.globalfit.moves.emrispecialmove.EMRISpecialMove` then scores a split
    #: in one call). The dense time series is built per source.
    accepts_batch = False

    default_kwargs = {
        "frame": "detector",
        "return_list": False,
    }

    def __init__(
        self,
        waveform_class: str = "FastKerrEccentricEquatorialFlux",
        waveform_kwargs: Optional[dict] = None,
        *args: Any,
        **kwargs: Any
    ):
        if waveform_kwargs is None:
            waveform_kwargs = {}

        super().__init__(*args, **kwargs)

        # update the input kwargs with the default kwargs
        for key, value in self.default_kwargs.items():
            kwargs[key] = kwargs.get(key, value)

        self.waveform_class = waveform_class
        self.waveform_kwargs = waveform_kwargs

        self.waveform = GenerateEMRIWaveform(
            self.waveform_class,
            force_backend=self.force_backend,
            **self.waveform_kwargs,
        )

    @property
    def kwargs(self):
        wrapper_kwargs = self.wrapper_kwargs # get the TD TDI wrapper-specific kwargs

        return {
            "waveform_class": self.waveform_class,
            "waveform_kwargs": self.waveform_kwargs,
            **wrapper_kwargs,
        }
    
    def convert_sky_coords(self, ra_or_lambda: float, dec_or_beta: float) -> tuple[float, float]:
        """
        Convert sky from the frame required by the response to the one required by FEW. 
        
        If the orbits are in ecliptic coordinates, convert from ecliptic to polar and azimuthal.
        If the orbits are in ICRS coordinates, convert from ICRS to polar and azimuthal.

        Args:
            ra_or_lambda: Right ascension or ecliptic longitude in radians.
            dec_or_beta: Declination or ecliptic latitude in radians.
        
        Returns:
            tuple[float, float]: Polar angle (theta) and azimuthal angle (phi) in radians.
        """
        if self.orbits.frame == "icrs":
            ra_or_lambda, dec_or_beta = icrs_to_ecliptic(ra_or_lambda, dec_or_beta)
        
        # now go to polar angle 
        qS = np.pi / 2 - dec_or_beta
        phiS = ra_or_lambda
        return qS, phiS
    
    def wave_gen(
            self, 
            m1: float,
            m2: float,
            a: float,
            p0: float,
            e0: float,
            x0: float,
            distance: float,
            qK: float,
            phiK: float,
            Phi_phi0: float,
            Phi_theta0: float,
            Phi_r0: float,
            ra: float,
            dec: float,
            merger_time: float,
            **kwargs
            ) -> tuple[NDArrayLike, NDArrayLike, NDArrayLike]:
        """
        Generate the EMRI waveform's polarizations for a single source.

        Args:
            m1: Mass of the primary black hole in solar masses.
            m2: Mass of the secondary object in solar masses.
            a: Spin of the primary black hole (dimensionless).
            p0: Initial semi-latus rectum of the orbit.
            e0: Initial eccentricity of the orbit.
            x0: Initial inclination parameter.
            distance: Distance to the source in Gpc.
            qK: Polarization angle in radians.
            phiK: Azimuthal angle in radians.
            Phi_phi0: Initial phase of the azimuthal motion in radians.
            Phi_theta0: Initial phase of the polar motion in radians.
            Phi_r0: Initial phase of the radial motion in radians.
            ra: Right ascension of the source in radians.
            dec: Declination of the source in radians.
            merger_time: Time of merger in seconds.
            **kwargs: Additional keyword arguments forwarded to :class:`few.waveform.waveform.GenerateEMRIWaveform`.

        Returns:
            tuple[NDArrayLike, NDArrayLike, NDArrayLike]: The time array and the generated waveform polarizations.

        """

        qS, phiS = self.convert_sky_coords(ra, dec)

        kwargs["T"] = int(merger_time / self.dt) * self.dt / YRSID_SI  # convert to years
        kwargs["dt"] = self.dt

        wave_out = self.waveform(m1, m2, a, p0, e0, x0, distance, qS, phiS, qK, phiK, Phi_phi0, Phi_theta0, Phi_r0, **kwargs)

        times = self.xp.arange(0, wave_out.shape[0]) * self.dt
        hplus = wave_out.real
        hcross = -1 * wave_out.imag

        return times, hplus, hcross

    def wave_gen_batch(
            self, 
            m1: NDArrayLike,
            m2: NDArrayLike,
            a: NDArrayLike,
            p0: NDArrayLike,
            e0: NDArrayLike,
            x0: NDArrayLike,
            distance: NDArrayLike,
            qK: NDArrayLike,
            phiK: NDArrayLike,
            Phi_phi0: NDArrayLike,
            Phi_theta0: NDArrayLike,
            Phi_r0: NDArrayLike,
            ra: NDArrayLike,
            dec: NDArrayLike,
            merger_time: float,
            **kwargs
            ) -> tuple[NDArrayLike, NDArrayLike, NDArrayLike]:
        """
        Generate the EMRI waveform's polarizations for a batch of sources, looping over the batch dimension.

        Args:
            m1: Mass of the primary black hole in solar masses.
            m2: Mass of the secondary object in solar masses.
            a: Spin of the primary black hole (dimensionless).
            p0: Initial semi-latus rectum of the orbit.
            e0: Initial eccentricity of the orbit.
            x0: Initial inclination parameter.
            distance: Distance to the source in Gpc.
            qK: Polarization angle in radians.
            phiK: Azimuthal angle in radians.
            Phi_phi0: Initial phase of the azimuthal motion in radians.
            Phi_theta0: Initial phase of the polar motion in radians.
            Phi_r0: Initial phase of the radial motion in radians.
            ra: Right ascension of the source in radians.
            dec: Declination of the source in radians.
            merger_time: Time of merger in seconds.
            **kwargs: Additional keyword arguments forwarded to :class:`few.waveform.waveform.GenerateEMRIWaveform`.

        Returns:
            tuple[NDArrayLike, NDArrayLike, NDArrayLike]: The time array and the generated waveform polarizations.

        """

        times = []
        hplus = []
        hcross = []

        for i in range(len(m1)):
            t, hplus_i, hcross_i = self.wave_gen(
                m1[i], m2[i], a[i], p0[i], e0[i], x0[i], distance[i],
                qK[i], phiK[i], Phi_phi0[i], Phi_theta0[i], Phi_r0[i],
                ra[i], dec[i], merger_time, **kwargs
            )
            times.append(t)
            hplus.append(hplus_i)
            hcross.append(hcross_i)
        
        return self.xp.array(times), self.xp.array(hplus), self.xp.array(hcross)

    def compute_tdi_channels(
        self,
        *args,
        ra: float | NDArrayLike = None,
        dec: float | NDArrayLike = None,
        merger_time: float | NDArrayLike = None,
        **kwargs,
    ) -> Tuple[NDArrayLike, NDArrayLike]:
        """Time domain TDI channels computation. In the case of multiple sources, the TDI response is applied sequentially to each source and the results are stacked together.

        Args:
            *args: Arguments for the wave_gen / wave_gen_batch method.
            ra: Right ascension in radians.  Scalar for single source, 1-D array for batch.
            dec: Declination in radians.  Same shape as ``ra``.
            merger_time: Time of merger in seconds.  Same shape as ``ra``. Ignored for the moment in the emri case, the merger time is set to cover the emtire duration from t_ref to the end of the data time settings.
            **kwargs: Keyword arguments for the wave_gen / wave_gen_batch method.

        Returns:
            Tuple of (times, channels) where `times` is the time array after shifting and padding, and `channels` are the TDI variables with shape (num_channels, num_times) for single source or (num_bin, num_channels, num_times) for batch.
        """
        if ra is None or dec is None:
            *args, ra, dec = args
        
        merger_time = float(self.domain_settings.t_end - self.waveform_t0)

        if np.ndim(ra) >= 1:
            return self._call_batched(*args, ra=ra, dec=dec, merger_time=merger_time, **kwargs)
        return self._call_single(*args, ra=ra, dec=dec, merger_time=merger_time, **kwargs)

    def _apply_response(
        self,
        t_arr: NDArrayLike,
        h_plus: NDArrayLike,
        h_cross: NDArrayLike,
        ra: float | NDArrayLike,
        dec: float | NDArrayLike,
        merger_time: float | NDArrayLike,
        num_pad: NDArrayLike | None = None,
    ) -> Tuple[NDArrayLike, NDArrayLike]:
        """Apply the TDI response to a batch of sources.

        Args:
            t_arr: Time array relative to zero, shape (Ntimes,) or (Nbatch, Ntimes).
            h_plus: Plus polarization, shape (Ntimes,) or (Nbatch, Ntimes).
            h_cross: Cross polarization, shape (Ntimes,) or (Nbatch, Ntimes).
            ra: Right ascension in radians, float or shape (Nbatch,).
            dec: Declination in radians, float or shape (Nbatch,).
            merger_time: Time of merger in seconds (relative to waveform_t0), float or shape (Nbatch,). Ignored for emris, will be set to 0.0. 
            num_pad: Optional per-source number of leading padding samples (see the base class).

        Returns:
            Tuple of (times_batch, channels_batch) where times_batch is the time array after shifting and padding with shape (Nbatch, Ntimes), and channels_batch is the TDI response with shape (Nbatch, num_channels, num_times).
        """

        merger_time = 0.0 if isinstance(merger_time, float) else get_array_module(merger_time).zeros_like(merger_time)

        return super()._apply_response(t_arr, h_plus, h_cross, ra, dec, merger_time, num_pad=num_pad)


def _sample_runs(j, gap: int, xp):
    """Runs of the sample indices ``j`` (int64 on the array module ``xp``), with one read-back.

    Args:
        j: ``(n,)`` sample indices, ``n >= 1``.
        gap (int): Consecutive indices more than ``gap`` apart start a new run.
        xp: Array module of ``j``.

    Returns:
        ``(in_order, runs)``: whether ``j`` is non-decreasing, and ``(a, b, j[a], j[b - 1])``
        (Python ints) of each run ``j[a:b]``; for ``j`` out of order, one run of all of ``j``
        (sort it, then call again).
    """
    step = j[1:] - j[:-1]
    unsorted = (step < 0).any(keepdims=True)
    cuts = xp.flatnonzero((step > gap) & ~unsorted) + 1
    starts = xp.concatenate([xp.zeros(1, dtype=cuts.dtype), cuts])
    stops = xp.concatenate([cuts, xp.full(1, j.size, dtype=cuts.dtype)])
    packed = xp.concatenate([unsorted.astype(cuts.dtype), starts, stops, j[starts], j[stops - 1]])
    packed = packed.get() if hasattr(packed, "get") else packed
    bounds = packed[1:].reshape(4, -1).T
    return not packed[0], [tuple(int(v) for v in run) for run in bounds]


class EMRISparseSTFTWaveform(EMRITDIWaveform):
    """:class:`EMRITDIWaveform` whose likelihood templates are built from sparse harmonic tracks.

    ``__call__`` (the template of the STFT likelihood) no longer builds a dense time series:
    FEW's sparse holder goes through the sparse TDI response
    (:class:`~lisatools.sources.emri.sparse_tracks.EMRISparseResponse`) and each harmonic is
    added to the STFT template as a linear chirp per segment
    (:mod:`lisatools.stft_tracks`); segments where a harmonic chirps too fast, or where the
    inspiral ends, are filled from the exact time series. Same call signature and output as
    :class:`EMRITDIWaveform` in the STFT domain.

    The other outputs come from the same source, not from the dense production path:
    ``get_signals_for_residuals`` returns these templates in the analysis domain, and the time
    series (``compute_tdi_channels``, ``get_td_signals``, the other output domains) is the
    exact one that fills the dense segments, on every sample.

    The sky convention is that of :class:`EMRITDIWaveform`: ``(ra, dec)`` in the orbits' frame
    for the response, converted to the ecliptic for FEW.

    Args:
        *args: As :class:`EMRITDIWaveform`; ``stft_dt`` is required.
        n_side: Bins kept beyond half a harmonic's sweep, each side.
        linear_envelope: Include the signed response-amplitude spline derivative in each
            track's midpoint expansion, as the first Fresnel moment (default True). ``False``
            gives the constant-amplitude transform.
        cubic_tol: Largest phase [rad] the linear chirp may leave out at a segment edge before
            the segment is filled from the exact time series.
        max_half_width: Largest band half-width [bins] of a track segment (``None``: no cap).
        sparse_dt: Largest spacing of the sparse response grid [s].
        stop_taper: Taper [s] of the emission before the end of the inspiral, applied by the
            TDI-on-the-fly fallback (not used with ``fallback_via_polarizations``).
        fallback_via_polarizations: How the segments the tracks cannot represent are filled.
            ``False`` (default): the full TDI-on-the-fly response per harmonic
            (``TDDenseTDIonTheFly.channels``) with the emission ``stop_taper``. ``True``: the
            holder's modes are summed into h+, hx at every sample and the production response
            of this waveform (``pyResponseTDI``) is applied, as the dense path does, so those
            segments are the production template's; about 20x cheaper per sample on the CPU.
        **kwargs: As :class:`EMRITDIWaveform`.
    """

    #: One FEW call per row, then one response, one track evaluation and one fill for the rows.
    accepts_batch = True

    def __init__(self, *args: Any, n_side: int = 30, cubic_tol: float = 0.03,
                 max_half_width: Optional[int] = None, sparse_dt: float = 43200.0,
                 stop_taper: float = 120.0, fallback_via_polarizations: bool = False, linear_envelope: bool = True,
                 **kwargs: Any):
        super().__init__(*args, **kwargs)
        if self.analysis_domain != "STFT":
            raise ValueError("EMRISparseSTFTWaveform needs an STFT analysis domain (stft_dt).")
        self.n_side = int(n_side)
        self.linear_envelope = bool(linear_envelope)
        self.cubic_tol = float(cubic_tol)
        self.max_half_width = max_half_width
        self.sparse_dt = float(sparse_dt)
        self.stop_taper = float(stop_taper)
        self.fallback_via_polarizations = bool(fallback_via_polarizations)
        self._sparse_response = None
        self._accumulator = None
        #: per-(row, segment) fill of the last call: 0 zero, 1 tracks, 2 exact time series
        self.last_segment_mode = None

    @property
    def kwargs(self):
        out = super().kwargs
        out.update(n_side=self.n_side, cubic_tol=self.cubic_tol, max_half_width=self.max_half_width,
                   sparse_dt=self.sparse_dt, stop_taper=self.stop_taper, linear_envelope=self.linear_envelope,
                   fallback_via_polarizations=self.fallback_via_polarizations)
        return out

    @property
    def stft_window(self):
        """The ``(nperseg,)`` window of every STFT segment of the templates, on this waveform's
        array module: Tukey of ``tukey_alpha``, a boxcar for ``tukey_alpha = 0``."""
        from ...utils.utility import tukey

        if self.tukey_alpha:
            return tukey(self.nperseg, alpha=self.tukey_alpha, xp=self.xp)
        return self.xp.ones(self.nperseg)

    def _sparse_setup(self):
        """The sparse response and the track accumulator of this waveform's STFT grid."""
        if self._sparse_response is None:
            from ...stft_tracks import STFTTrackAccumulator
            from .sparse_tracks import EMRISparseResponse

            stft_dt = self.nperseg * self.dt
            num_seg = self.domain_settings.N // self.nperseg
            # the band of TDWaveformBase.fft on one segment
            freqs = np.fft.rfftfreq(self.nperseg, d=self.dt)
            lo = int(np.searchsorted(freqs, self.freq_min))
            hi = int(np.searchsorted(freqs, self.freq_max, side="right"))
            self._accumulator = STFTTrackAccumulator(
                stft_dt, float(freqs[lo]), hi - lo, self.tukey_alpha, window_samples=self.nperseg,
                force_backend=self.force_backend, linear_envelope=self.linear_envelope)
            t_lo = float(self.data_t0)
            self._sparse_response = EMRISparseResponse(
                self.waveform.waveform_generator, orbits=self.orbits, tdi_config=self.tdi_config,
                t_start=float(self.waveform_t0), t_window=(t_lo, t_lo + num_seg * stft_dt),
                data_dt=self.dt, sparse_dt=self.sparse_dt, force_backend=self.force_backend)
        return self._sparse_response, self._accumulator

    def with_jax(self):
        """Return a sparse STFT waveform with JAX delayed response and Fresnel projection.

        The copy shares the external FEW generator, observing geometry and owner
        array module. It keeps its own response, accumulator and segment diagnostics.
        """
        from copy import copy
        from ...jax.reftemplate.emri import response_waveform

        waveform = response_waveform(self)
        waveform._accumulator = copy(waveform._accumulator)
        waveform._accumulator.implementation = "jax"
        waveform.last_segment_mode = None
        return waveform

    def _production_samples(self, m1, m2, traj_first, traj_last):
        """``(n_signal, n_prod)`` of production's polarizations of one template.

        ``wave_gen`` returns h+, hx at ``waveform_t0 + k dt`` for ``k < n_prod`` (then the
        response sees zeros); the first ``n_signal`` samples carry the mode sum, the others are
        FEW's zero padding. Production's float expressions are reproduced literally, since a
        rounding moves either end by one sample:

        * ``wave_gen`` passes ``T = int(merger_time / dt) dt / YRSID_SI`` years, with
          ``merger_time = t_end - waveform_t0`` (``compute_tdi_channels``);
        * the trajectory ends at ``tmax_dimensionless * Msec`` (few.trajectory.integrate), or
          where it plunges first: then where the holder's does (``traj_last``);
        * the summation (``few.summation.base.SummationBase.__call__``) recomputes
          ``n_pts = int(T YRSID_SI / dt)``, which can lose a sample, sums
          ``int((min(n_pts dt, t_traj_end) - t0) / dt) + 1`` samples and pads with zeros to
          ``n_pts dt`` only with ``pad_output`` (and one more zero on an even length with
          ``odd_len``).

        Args:
            m1, m2 (float): Masses [Msun], as passed to FEW.
            traj_first, traj_last (float): First and last time of the holder's trajectory
                [s since ``waveform_t0``].
        """
        from few.utils.constants import MTSUN_SI as FEW_MTSUN_SI
        from few.utils.constants import YRSID_SI as FEW_YRSID_SI

        dt = float(self.dt)
        merger_time = float(self.domain_settings.t_end - self.waveform_t0)
        T = int(merger_time / dt) * dt / YRSID_SI                          # wave_gen [yr]
        # few.trajectory.integrate.run_inspiral
        mu = m1 * m2 / (m1 + m2)
        M = m1 + m2
        massratio = mu / M
        tmax_dimensionless = T * FEW_YRSID_SI / (M * FEW_MTSUN_SI) * massratio
        t_traj_end = min(float(traj_last), tmax_dimensionless * (FEW_MTSUN_SI * M / massratio))
        # few.summation.base.SummationBase.__call__
        summation = self.waveform.waveform_generator.create_waveform
        t0 = float(traj_first)
        T_s = int(T * FEW_YRSID_SI / dt) * dt
        if T_s < t_traj_end:
            n_signal, n_pad = int((T_s - t0) / dt) + 1, 0
        else:
            n_signal = int((t_traj_end - t0) / dt) + 1
            n_pad = int((T_s - t0) / dt) + 1 - n_signal if summation.pad_output else 0
        if summation.odd_len and (n_signal + n_pad) % 2 == 0:
            n_pad += 1
        return n_signal, n_signal + n_pad

    def _fallback_channels(self, item, t, n_signal, n_prod, *, mode_sum=None):
        """Production channels ``(nch, len(t))`` of one template at the data samples ``t``.

        The holder's modes are summed into h+, hx (:func:`.sparse_tracks.polarizations_from_item`:
        the compiled mode sum on this waveform's backend where that backend provides it, the
        Python implementation otherwise; the item is converted for it, on a GPU uploaded, once
        per call, not per window) on production's input grid and the production response is
        applied on windows of the data
        (:mod:`lisatools.sources.windowed_response`): the samples of ``t`` are sorted into
        runs, runs closer than the response's margins are merged (computing the gap costs less
        than a second window), and each run costs its own length plus those margins. The sample
        indices, their order and the runs stay on the array module: the host gets the run
        boundaries only (one read-back; unsorted input is sorted there after a first, short one).

        Args:
            item: The template item (:meth:`EMRISparseResponse.template_inputs`).
            t: Data sample times [s] (``data_t0 + j dt``), any order and grouping, on this
                waveform's array module (a host array is uploaded).
            n_signal, n_prod (int): Production's polarization samples
                (:meth:`_production_samples`).
        """
        from ..windowed_response import response_margins, response_on_window, window_input_range
        from .sparse_tracks import kernel_item, polarizations_from_item

        if mode_sum is None:
            mode_sum = polarizations_from_item

        xp = self.xp
        dt, t0 = float(self.dt), float(self.data_t0)
        t = xp.asarray(t, dtype=xp.float64).reshape(-1)
        out = xp.zeros((len(self.tdi_channels), t.size), dtype=xp.float64)
        if t.size == 0:
            return out
        left, _back, fwd = response_margins(self)
        j = xp.rint((t - t0) / dt).astype(xp.int64)
        in_order, runs = _sample_runs(j, left + fwd + 1, xp)
        order = None
        if not in_order:
            order = xp.argsort(j, kind="stable")
            j = j[order]
            _, runs = _sample_runs(j, left + fwd + 1, xp)
        w0 = float(self.waveform_t0)
        input_at_data_start = int(np.rint((t0 - w0) / dt))
        shift = t0 - w0 - input_at_data_start * dt
        # A half-sample tie can round oppositely at a subwindow's origin.
        # Its detector labels still lie on the same lattice but it can return
        # one too few/many at the right boundary. Supply one of production's
        # right-padding zeros and crop on the full-series detector indices.
        max_time = max(abs(t0), abs(w0), abs(w0 + n_prod * dt))
        half_tie = abs(abs(shift) - dt / 2) <= 2 * np.spacing(max_time)
        discard = int(self.buffer_time / self.response.dt) if half_tie else left
        span = (w0, int(n_prod) + int(half_tie))
        t_end = (int(n_signal) - 1) * dt         # FEW clock of production's last summed sample
        item = kernel_item(item, xp)             # once: every window reuses these arrays
        _psi, lam, beta = item[1]
        for a, b, j_lo, j_hi in runs:
            t_out = t0 + np.arange(j_lo, j_hi + 1) * dt
            k0, n_in, n_zero = window_input_range(self, span, t_out[0], t_out[-1])
            if half_tie and n_in and discard > left:
                # The reciprocal sampling frequency can round on the other
                # side of a buffer-length integer from the data cadence.
                extra = min(k0, discard - left)
                k0, n_in, n_zero = k0 - extra, n_in + extra, n_zero + extra
            n_sum = min(n_in, int(n_signal) - k0)    # summed samples of the window (then padding)
            if n_in == 0 or n_sum <= n_zero:
                continue                             # reads only zeros: production is 0 there
            hp = xp.zeros(n_in, dtype=xp.float64)
            hc = xp.zeros(n_in, dtype=xp.float64)
            # production's FEW clock: input sample k at k dt
            t_few = xp.arange(k0 + n_zero, k0 + n_sum, dtype=xp.float64) * dt
            hp[n_zero:n_sum], hc[n_zero:n_sum] = mode_sum(
                item, t_few, t_end=t_end, xp=xp, backend=self.backend)
            run = response_on_window(self, span, k0, hp, hc, lam, beta, t_out)
            # every sample takes the value at its own index (equal indices: the same value)
            take = run[:, j[a:b] - j_lo]
            if half_tie:
                k = j[a:b] + input_at_data_start
                take = xp.where((k >= discard) & (k < n_prod) & (j[a:b] >= 0), take, 0.0)
            out[:, slice(a, b) if order is None else order[a:b]] = take
        return out

    def _track_source(self, *args, ra=None, dec=None, **kwargs):
        """The templates as a track source: what every output of this waveform is built from.

        FEW's sparse holder of each template through the sparse response; the exact time series
        of the source (:meth:`EMRITrackSource.td_channels`) is production's with
        ``fallback_via_polarizations``, the TDI-on-the-fly kernel's otherwise.

        Returns:
            ``(source, num, batched)``: the :class:`~.sparse_tracks.EMRITrackSource`, its number
            of templates and whether the sky position was given as arrays.
        """
        from .sparse_tracks import EMRITrackSource

        if ra is None or dec is None:
            *args, ra, dec = args
        batched = np.ndim(ra) >= 1

        def host(v):
            v = v.get() if hasattr(v, "get") else v
            return np.atleast_1d(np.asarray(v, dtype=float))

        params = [host(v) for v in (*args, ra, dec)]
        if len(params) != 14:
            raise ValueError(f"expected 14 parameters (..., ra, dec), got {len(params)}.")
        num = max(p.size for p in params)
        params = [np.broadcast_to(p, (num,)) for p in params]

        response, _ = self._sparse_setup()
        items, holders = [], []
        for i in range(num):
            m1, m2, a, p0, e0, x0, dist, qK, phiK, Pp, Pt, Pr, ra_i, dec_i = (float(p[i]) for p in params)
            qS, phiS = self.convert_sky_coords(ra_i, dec_i)
            item, H = response.template_inputs(
                (m1, m2, a, p0, e0, x0, dist, qS, phiS, qK, phiK, Pp, Pt, Pr), lam=ra_i, beta=dec_i, **kwargs)
            items.append(item)
            holders.append(H)
        channels_fn = None
        if self.fallback_via_polarizations:
            samples = []
            for i, item in enumerate(items):
                t_k = item[0][0]
                t_k = np.asarray(t_k.get() if hasattr(t_k, "get") else t_k, dtype=float)
                samples.append(self._production_samples(
                    float(params[0][i]), float(params[1][i]), t_k[0], t_k[-1]))

            def channels_fn(row, t):
                return self._fallback_channels(items[row], t, *samples[row])

        source = EMRITrackSource(response, items, holders, stop_taper=self.stop_taper,
                                 channels_fn=channels_fn, detector_start=self._detector_start())
        return source, num, batched

    def _detector_start(self):
        """Earliest representation of production's first live sample on our two detector clocks."""
        dt = float(self.dt)
        origin_index = -int(np.rint((self.data_t0 - self.waveform_t0) / dt))
        first = origin_index + int(self.buffer_time / self.response.dt)
        # Grid.times uses the global index; the direct STFT adds the offset
        # within a segment to its start. Accept both labels of this exact sample
        # while continuing to evaluate genuinely off-grid times continuously.
        return min(float(self.data_t0) + first * dt, self._sample_times(first))

    def _sample_times(self, j):
        """Times [s] of the data samples ``j``, as the template's dense segments compute them
        (segment start plus offset), so both evaluate the exact time series at the same floats."""
        k = j // self.nperseg
        return (float(self.data_t0) + k * (self.nperseg * self.dt)) + (j - k * self.nperseg) * self.dt

    def __call__(self, *args, ra=None, dec=None, merger_time=None, **kwargs):
        """STFT templates ``(template (B, 3, NT, NF), start_freqs (B,), start_times (B,))``.

        The templates cover every segment of the data grid, so ``start_times`` is the data
        start for every source. ``merger_time`` is ignored, as in :class:`EMRITDIWaveform`.
        """
        from ...stft_tracks import stft_templates_from_tracks

        xp = self.xp
        source, num, _ = self._track_source(*args, ra=ra, dec=dec, **kwargs)
        accumulator = self._accumulator
        num_seg = self.domain_settings.N // self.nperseg
        segment_start = self._sample_times(np.arange(num_seg) * self.nperseg)
        template, info = stft_templates_from_tracks(
            source, accumulator, segment_start, self.dt, n_side=self.n_side, cubic_tol=self.cubic_tol,
            max_half_width=self.max_half_width, window=self.stft_window, return_info=True,
            with_amp_derivative=self.linear_envelope)
        self.last_segment_mode = info["mode"]
        start_freqs = xp.full(num, accumulator.f_min)
        start_times = xp.full(num, float(self.data_t0))
        return template, start_freqs, start_times

    def compute_tdi_channels(self, *args, ra=None, dec=None, merger_time=None, **kwargs):
        """Time-domain TDI channels of the templates, from the same source as :meth:`__call__`.

        The exact time series that fills the template's dense segments
        (:meth:`EMRITrackSource.td_channels`: production's sum-then-respond with
        ``fallback_via_polarizations``, the TDI-on-the-fly kernel with ``stop_taper`` otherwise),
        evaluated on the data samples of the segments the signal touches, with the same
        detector-start buffer as :meth:`EMRITDIWaveform.compute_tdi_channels`. ``get_td_signals`` and the
        time-series outputs of ``get_signals_for_residuals`` go through here.

        The windowed FFT of these channels is the template of :meth:`__call__` in its dense
        segments; in a track segment the template is the linear-chirp model of the same signal
        (``cubic_tol``).

        Args:
            *args, ra, dec, merger_time, **kwargs: As :meth:`__call__`.

        Returns:
            ``(times, channels)``: ``(n,)`` and ``(nch, n)`` for one source, ``(B, n)`` and
            ``(B, nch, n)`` for a batch (one span for the batch, zero outside a source's own).
        """
        xp = self.xp
        source, num, batched = self._track_source(*args, ra=ra, dec=dec, **kwargs)
        nper, N = self.nperseg, int(self.domain_settings.N)
        t0, dt = float(self.data_t0), float(self.dt)
        s_lo, s_hi = source.signal_span()
        spans = []
        for r in range(num):
            if not s_lo[r] < s_hi[r]:
                continue                                      # ends before the data: no signal
            # the whole segments the signal touches, as the template (and the data's tail)
            lo = max(int(np.floor((s_lo[r] - t0) / (nper * dt))), 0) * nper
            hi = min(int(np.ceil((s_hi[r] - t0) / (nper * dt))) * nper, N)
            if lo < hi:
                spans.append((r, lo, hi))
        lo_all = min((lo for _, lo, _ in spans), default=0)
        hi_all = max((hi for _, _, hi in spans), default=min(nper, N))
        channels = xp.zeros((num, len(self.tdi_channels), hi_all - lo_all), dtype=xp.float64)
        for r, lo, hi in spans:
            t = xp.asarray(self._sample_times(np.arange(lo, hi)))
            channels[r, :, lo - lo_all:hi - lo_all] = xp.asarray(source.td_channels(r, t))
        times = xp.asarray(t0 + np.arange(lo_all, hi_all) * dt)
        if batched:
            return xp.tile(times, (num, 1)), channels
        return times, channels[0]

    def get_signals_for_residuals(self, *args, output_domain=None, domain_kwargs=None, **kwargs):
        """Per-source signals for residual operations.

        In the analysis domain (``output_domain=None``) these are the templates of
        :meth:`__call__` themselves, on the STFT grid of the data: what is subtracted from a
        residual is what the likelihood scored. Any other output is transformed from the time
        series of :meth:`compute_tdi_channels`, as in the parent.

        Returns:
            A :class:`~lisatools.domains.STFTSignal` (or the requested domain's signal), or a
            :class:`~lisatools.domains.DomainBaseArray` of them for a batch.
        """
        if output_domain is not None:
            return super().get_signals_for_residuals(
                *args, output_domain=output_domain, domain_kwargs=domain_kwargs, **kwargs)
        from ...domains import DomainBaseArray, STFTSettings, STFTSignal

        ra = kwargs["ra"] if kwargs.get("ra") is not None else args[-2]
        template = self(*args, **kwargs)[0]
        stft_dt = self.nperseg * self.dt
        settings = STFTSettings(
            t0=float(self.data_t0), dt=stft_dt, df=1 / stft_dt, NT=template.shape[2],
            NF=self.nperseg // 2 + 1, min_freq=self.freq_min, max_freq=self.freq_max,
            sample_cadence=self.dt, force_backend=self.force_backend)
        if np.ndim(ra) >= 1:
            return DomainBaseArray([STFTSignal(template[i], settings) for i in range(template.shape[0])])
        return STFTSignal(template[0], settings)

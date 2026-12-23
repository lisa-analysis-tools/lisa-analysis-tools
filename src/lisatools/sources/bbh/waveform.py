"""Binary black hole waveform classes (frequency-domain SNR waveforms and PhenomTHM TDI waveforms)."""

from __future__ import annotations

import inspect
from copy import copy, deepcopy
from typing import Any, Optional, Tuple, TYPE_CHECKING

import numpy as np
from bbhx.waveformbuild import BBHWaveformFD

# stft_tof merge: fastlisaresponse is retired -- ResponseWrapper lives in
# lisatools.response.directresponse since Phase 3B.
from lisatools.response.directresponse import ResponseWrapper

from ...domains import DomainSettingsBase
from ...utils.constants import *
from ...utils.typing import NDArrayLike
from ...jax.jaxbase import JaxBase
from ...response.tdionfly import signed_amplitude_through_nulls
from ..waveformbase import SNRWaveform, TDPyResponseWaveformBase, TDTDIOnFlyWaveformBase

try:
    import jax.numpy as jnp
    import phentax

    phentax_available = True
except (ImportError, ModuleNotFoundError):
    phentax_available = False
    jnp = np  # type: ignore

if TYPE_CHECKING:
    try:
        import cupy as cp
        from jax import Device
    except (ImportError, ModuleNotFoundError):
        import numpy as cp  # type: ignore
        Device = Any  # type: ignore
        from ...utils.typing import NDArrayLike, ArrayModule


class BBHSNRWaveform(SNRWaveform):
    """Wrapper class for straightforward BBH SNR calculations.

    Calculates it for A and E channels in TDI2.

    Args:
        bbh_waveform_kwargs: ``amp_phase_kwargs`` for :class:`BBHWaveformFD`.
        response_kwargs: ``response_kwargs`` for :class:`BBHWaveformFD`.

    """

    def __init__(
        self,
        bbh_waveform_kwargs: Optional[dict] = {"run_phenomd": False},
        response_kwargs: Optional[dict] = {"TDItag": "AET", "tdi2": True},
    ) -> None:

        if "TDItag" not in response_kwargs:
            response_kwargs["TDItag"] = "AET"

        if "tdi2" not in response_kwargs:
            response_kwargs["tdi2"] = True

        # wave generating class
        self.wave_gen = BBHWaveformFD(
            amp_phase_kwargs=bbh_waveform_kwargs,
            response_kwargs=response_kwargs,
        )

    @property
    def f_arr(self) -> np.ndarray:
        """Frequency array."""
        return self._f_arr

    @f_arr.setter
    def f_arr(self, f_arr: np.ndarray) -> None:
        """Set frequency array."""
        self._f_arr = f_arr

    def __call__(
        self,
        *params: Any,
        return_array: Optional[bool] = False,
        mf_min: Optional[float] = 1e-4,
        mf_max: Optional[float] = 0.6,
        freqs: Optional[np.ndarray] = None,
        **kwargs: Any,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray] | np.ndarray:
        """Generate waveforms for SNR calculations.

        Args:
            *params: Parameters for the ``__call__`` function
                for :class:`BBHWaveformFD`.
            return_array: If ``True``, return ``array([A, E, T]).
                If ``False``, return (A, E, T).
            mf_min: Minimum dimensionless frequency to evaluate.
            mf_max: Maximum dimensionless frequency to evaluate.
            freqs: If ``None``, then default will be ``np.logspace(mf_min / M, mf_max / M, 1024)``.
                Otherwise, it will calulate frequencies based on this exact array.
            **kwargs: ``kwargs`` for the ``__call__`` function
                for :class:`BBHWaveformFD`.

        Returns:
            Output waveform.

        """

        # determine frequency array (sparse, log-spaced)
        m1 = params[0]
        m2 = params[1]

        if freqs is None:
            min_f = mf_min / (MTSUN_SI * (m1 + m2))
            max_f = mf_max / (MTSUN_SI * (m1 + m2))
            self.f_arr = np.logspace(np.log10(min_f), np.log10(max_f), 1024)

        else:
            assert isinstance(freqs, np.ndarray)
            self.f_arr = freqs

        # generate waveform with proper settings
        AET = self.wave_gen(
            *params,
            direct=True,
            combine=True,
            freqs=self.f_arr,
            **kwargs,
        )[0]

        # prepare output
        if return_array:
            return AET
        else:
            return (AET[0], AET[1], AET[2])

class PhenomTHMWaveformBase(JaxBase):
    """
    Base class for PhenomTHM waveforms.

        This class is not meant to be used directly, but it contains the common code for both :class:`PhenomTHMTDIWaveform` and :class:`PhenomTHMTDIOnFlyWaveform`. In particular, it contains the common code for handling the waveform generation and the reference and starting frequencies.
    
        Args:
            waveform_kwargs: Keyword arguments forwarded to :class:`phentax.waveform.IMRPhenomTHM`.
            Tobs: Observation time in years.
            start_freq: Starting frequency in Hz for the waveform generation. If `None`, it has to be explicitly provided in the waveform generation calls.
            ref_freq: Reference frequency in Hz for the waveform generation. If `None` and `start_freq` is provided, it will default to `start_freq`. Otherwise, it has to be explicitly provided in the waveform generation calls.
    """
    def __init__(
        self,
        waveform_kwargs: dict,
        Tobs: float,
        start_freq: float = None,
        ref_freq: float = None,
        use_reference_time: bool = True,
        use_coalescence_time: bool = True,
    ) -> None:
        
        JaxBase.__init__(self)

        if not phentax_available:
            raise ImportError(
                "PhenomTHM is not available. Please install phentax to use this waveform."
            )

        self.waveform = phentax.waveform.IMRPhenomTHM(T=Tobs, **waveform_kwargs)

        self.start_freq = jnp.asarray(start_freq) if start_freq is not None else None
        self.ref_freq = jnp.asarray(ref_freq) if ref_freq is not None else None
        self.use_reference_time = use_reference_time
        self.ref_time = jnp.asarray(0.0)  if use_coalescence_time else None

    @classmethod
    def phase_at_coalescence(cls, kwargs: dict) -> bool:
        """Whether this class built with ``kwargs`` takes the coalescence phase (phentax ``t_ref = 0``).

        True with ``use_reference_time`` and ``use_coalescence_time``, each missing one taking this class's default;
        otherwise the phase is at ``-merger_time`` (``waveform_t0``) or at a reference frequency.
        """
        params = inspect.signature(cls).parameters

        def value(name: str) -> bool:
            return bool(kwargs.get(name, params[name].default))

        return value("use_reference_time") and value("use_coalescence_time")

    @property
    def phenom_kwargs(self) -> dict:
        """Keyword arguments for the waveform generationDictionary of waveform settings used to initialize the waveform, for reproducibility and debugging."""

        waveform_kwargs = dict(
            higher_modes=self.waveform.higher_modes,
            include_negative_modes=self.waveform.include_negative_modes,
            coarse_grain=self.waveform.coarse_grain,
            t_low_fit=self.waveform.t_low == 0.0,
            atol=self.waveform.atol,
            rtol=self.waveform.rtol,
        )

        return {
            "waveform_kwargs": waveform_kwargs,
            "Tobs": self.waveform.T,
            "start_freq": self.start_freq,
            "ref_freq": self.ref_freq,
            "use_reference_time": self.use_reference_time,
            "use_coalescence_time": self.ref_time is not None,
            }
        
    
    @staticmethod
    def trim_and_shift_times(
        times: NDArrayLike,
        mask: NDArrayLike,
        *,
        xp: ArrayModule,
        dt: float,
    ) -> NDArrayLike:
        """
        Shift and trim the time arrays for each source according to its mask, so that the resulting time arrays have the same shape (Nbatch, max_valid_times). the initial time points can be different across sources.

        Args:
            times (Array): Time arrays for each source, shape (Nbatch, Ntimes).
            mask (Array): Boolean mask indicating valid time samples for each source, shape (Nbatch, Ntimes).
            xp: Array module (numpy or cupy).
            dt: Time step in seconds.

        Returns:
            Shifted time arrays, shape (Nbatch, max_valid_times).
        """
        valid_points = mask.sum(axis=1)
        max_valid_points = int(valid_points.max())

        times_out = times[:, -max_valid_points:]

        n_pad = max_valid_points - valid_points  # (Nbatch,)

        j = xp.arange(max_valid_points)  # (max_valid_points,)

        is_invalid = j[None, :] < n_pad[:, None]  # (Nbatch, max_valid_points)

        batch_idx = xp.arange(times_out.shape[0])
        first_valid_time = times_out[batch_idx, n_pad]  # (Nbatch,)

        replacement_times = first_valid_time[:, None] - (n_pad[:, None] - j[None, :]) * dt

        times_out = xp.where(is_invalid, replacement_times, times_out)

        return times_out  # shape (Nbatch, max_valid_points)
    
    @staticmethod
    def _leading_onset_ramp(num_points: int, num_pad: int, taper_length: int, xp: ArrayModule) -> NDArrayLike:
        """
        Get a leading onset ramp to smoothly turn on the waveform.
        This avoids the sharp jump from zero to the first valid point.

        Args:
            num_points: Total number of points in the output array.
            num_pad: Number of initial points that are invalid.
            taper_length: Length of the taper in number of points.
            xp: Array module (numpy or cupy).

        Returns:
            Ramp array of shape (num_points,).
        """
        rj = xp.arange(num_points)
        offset = rj[None, :] - xp.asarray(num_pad, dtype=int)[:, None]
        x = xp.clip(offset / float(taper_length), 0.0, 1.0)
        return 0.5 * (1.0 - xp.cos(xp.pi * x))

    @staticmethod
    def _leading_onset_ramp_in_time(times: NDArrayLike, num_pad: NDArrayLike, taper_time: float, xp: ArrayModule) -> NDArrayLike:
        """
        Time-based version of :meth:`_leading_onset_ramp`, for non-uniform (coarse-grained) time grids.

        The ramp rises over ``taper_time`` seconds from each source's first valid sample, whatever
        the sample spacing. On a uniform grid of spacing ``dt`` it equals
        ``_leading_onset_ramp(..., taper_length=taper_time / dt)``.

        Args:
            times: Time arrays, shape (Nbatch, num_points).
            num_pad: Number of initial points that are invalid, shape (Nbatch,).
            taper_time: Duration of the taper in seconds.
            xp: Array module (numpy or cupy).

        Returns:
            Ramp array of shape (Nbatch, num_points).
        """
        first_valid = times[xp.arange(times.shape[0]), xp.asarray(num_pad, dtype=int)]
        x = xp.clip((times - first_valid[:, None]) / float(taper_time), 0.0, 1.0)
        return 0.5 * (1.0 - xp.cos(xp.pi * x))

    def get_reference_quantities(self,
                                merger_time: float | NDArrayLike, 
                                start_freq: float | NDArrayLike = None,
                                ref_freq: float | NDArrayLike = None
                                ) -> dict:
        """
        Get the reference quantities for the waveform generation, depending on the settings of the class.

        Args:
            merger_time: Merger time in seconds, shape (Nbatch,).
            start_freq: Starting frequency in Hz. If `None`, it will default to `self.start_freq` if that is not `None`, otherwise it has to be explicitly provided.
            ref_freq: Reference frequency in Hz. If `None`, it will default to `self.ref_freq` if that is not `None`, otherwise it has to be explicitly provided.

        Returns:
            Dictionary of reference quantities for the waveform generation.
        """

        start_freq = self._to_jax(start_freq) if start_freq is not None else self.start_freq
        ref_freq = self._to_jax(ref_freq) if ref_freq is not None else self.ref_freq

        if self.use_reference_time:
            ref_time = self._to_jax(-merger_time) if self.ref_time is None else self.ref_time
            # f_ref is unused when t_ref is given, but phentax still evaluates the t(f_ref)
            # root solve (lax.cond under vmap runs both branches). Left at phentax's default
            # (1e-4 Hz) that solve has no root for heavy, low-ringdown-frequency sources and
            # crashes the batch. With f_ref = f_min it is identical to the t(f_min) solve.
            return {'t_ref': ref_time, 'f_min': start_freq, 'f_ref': start_freq}
        else:
            return {'f_min': start_freq, 'f_ref': ref_freq}

class PhenomTHMTDIWaveform(TDPyResponseWaveformBase, PhenomTHMWaveformBase):
    """
    Generate PhenomTHM waveforms with the TDI LISA Response.

    Args:
        waveform_kwargs: Keyword arguments forwarded to :class:`phentax.waveform.IMRPhenomTHM`.
        Tobs: Observation time in years.
        start_freq: Starting frequency in Hz for the waveform generation. If `None`, it has to be explicitly provided in the waveform generation calls.
        ref_freq: Reference frequency in Hz for the waveform generation. If `None` and `start_freq` is provided, it will default to `start_freq`. Otherwise, it has to be explicitly provided in the waveform generation calls.
        *args: Additional positional arguments forwarded to :class:`TDPyResponseWaveformBase`.
        **kwargs: Additional keyword arguments forwarded to :class:`TDPyResponseWaveformBase`.
    """

    def __init__(
        self,
        waveform_kwargs: dict,
        Tobs: float = 1.0,
        start_freq: float = None,
        ref_freq: float = None,
        use_reference_time: bool = True,
        use_coalescence_time: bool = False,
        *args: Any,
        **kwargs: Any,
    ) -> None:

        if "coarse_grain" in waveform_kwargs and waveform_kwargs["coarse_grain"] is True:
            raise ValueError("Applying the response through the `PyresponseTDI` class requires equispaced time arrays")

        TDPyResponseWaveformBase.__init__(
            self,
            *args,
            **kwargs,
        )
        
        PhenomTHMWaveformBase.__init__(
            self,
            waveform_kwargs=waveform_kwargs,
            Tobs=Tobs,
            start_freq=start_freq,
            ref_freq=ref_freq,
            use_reference_time=use_reference_time,
            use_coalescence_time=use_coalescence_time,
        )

    @property
    def kwargs(self) -> dict:
        """Dictionary of waveform settings used to initialize the waveform, for reproducibility and debugging."""

        phenom_kwargs = self.phenom_kwargs  # get the PhenomTHM-specific kwargs
        wrapper_kwargs = self.wrapper_kwargs # get the TD TDI wrapper-specific kwargs

        return {
            **phenom_kwargs,
            **wrapper_kwargs,
        }
        
    def wave_gen(
        self,
        m1: float,
        m2: float,
        s1z: float,
        s2z: float,
        distance: float,
        phi_ref: float,
        inclination: float,
        psi: float,
        ra: float = None,
        dec: float = None,
        merger_time: float = None,
        ref_freq: float = None,
        start_freq: float = None,
        synchronize: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Generate the waveform's polarizations for a single source.

        Args:
            m1: Source-1 mass in solar masses.
            m2: Source-2 mass in solar masses.
            s1z: Dimensionless spin of source 1.
            s2z: Dimensionless spin of source 2.
            distance: Luminosity distance in Mpc.
            phi_ref: Reference phase in radians.
            inclination: Inclination angle in radians.
            psi: Polarisation angle in radians.
            ra: Right ascension for the source in radians.
            dec: Declination for the source in radians.
            merger_time: Time of merger in seconds.
            ref_freq: Reference frequency in Hz. If `None`, it will default to `self.ref_freq` if that is not `None`, otherwise it has to be explicitly provided.
            start_freq: Starting frequency in Hz. If `None`, it will default to `self.start_freq` if that is not `None`, otherwise it has to be explicitly provided.
            synchronize: If `True`, it will call `block_until_ready()` on the waveform outputs. :meth:`self._from_jax` relies on `dlpack` to move data from JAX to Cupy, that should already handle CUDA streams correctly.

        Returns:
            t_arr, h_plus, h_cross

        """

        reference_kwargs = self.get_reference_quantities(merger_time=merger_time, start_freq=start_freq, ref_freq=ref_freq)

        times, mask, hplus, hcross = self.waveform.compute_polarizations_at_once(
            self._to_jax(m1),
            self._to_jax(m2),
            self._to_jax(s1z),
            self._to_jax(s2z),
            self._to_jax(distance),
            self._to_jax(phi_ref),
            self._to_jax(inclination),
            self._to_jax(psi),
            delta_t=self.dt,
            **reference_kwargs,
        )

        xp_mask = self._from_jax(mask, do_synchronize=synchronize)
        out_times = self._from_jax(times, do_synchronize=synchronize)[xp_mask]
        out_hplus = self._from_jax(hplus, do_synchronize=synchronize)[xp_mask]
        out_hcross = self._from_jax(hcross, do_synchronize=synchronize)[xp_mask]        

        return (
            out_times,
            out_hplus,
            out_hcross,
        )

    def wave_gen_batch(
        self,
        m1: NDArrayLike,
        m2: NDArrayLike,
        s1z: NDArrayLike,
        s2z: NDArrayLike,
        distance: NDArrayLike,
        phi_ref: NDArrayLike,
        inclination: NDArrayLike,
        psi: NDArrayLike,
        ra: NDArrayLike = None,
        dec: NDArrayLike = None,
        merger_time: NDArrayLike = None,
        ref_freq: float | NDArrayLike = None,
        start_freq: float | NDArrayLike = None,
        synchronize: bool = False,
        **kwargs,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Generate polarizations for a batch of sources using phentax's vectorised path.

        phentax uses JAX vmap internally, so all parameters must be broadcastable
        to the batch shape.  The returned arrays still carry the padded time axis;
        per-source masking is handled by the caller (:meth:`_call_batched`).

        Args:
            m1: Source-1 masses in solar masses, shape (Nbatch,).
            m2: Source-2 masses in solar masses, shape (Nbatch,).
            s1z: Dimensionless spin of source 1, shape (Nbatch,).
            s2z: Dimensionless spin of source 2, shape (Nbatch,).
            distance: Luminosity distance in Mpc, shape (Nbatch,).
            phi_ref: Reference phase in radians, shape (Nbatch,).
            inclination: Inclination angle in radians, shape (Nbatch,).
            psi: Polarisation angle in radians, shape (Nbatch,).
            ref_freq: Reference frequency in Hz, float.
            start_freq: Starting frequency in Hz, float.
            ra: Right ascension in radians, shape (Nbatch,).
            dec: Declination in radians, shape (Nbatch,).
            merger_time: Time of merger in seconds, shape (Nbatch,).
            synchronize: If `True`, it will call `block_until_ready()` on the waveform outputs. :meth:`self._from_jax` relies on `dlpack` to move data from JAX to Cupy, that should already handle CUDA streams correctly.
            **kwargs: Additional keyword arguments forwarded to
                ``compute_polarizations_at_once`` (e.g. ``T`` for observation time
                override, ``t_min``, ``t_ref``).

        Returns:
            Tuple of (times_batch, h_plus_batch, h_cross_batch, num_pad): the first three
            of shape (Nbatch, N_valid_times) as plain NumPy or Cupy arrays, left-padded to
            the longest source; ``num_pad`` (Nbatch,) is each source's number of leading
            padding samples.
        """

        reference_kwargs = self.get_reference_quantities(merger_time=merger_time, start_freq=start_freq, ref_freq=ref_freq)

        times, mask, hplus, hcross = self.waveform.compute_polarizations_at_once(
            self._to_jax(m1),
            self._to_jax(m2),
            self._to_jax(s1z),
            self._to_jax(s2z),
            self._to_jax(distance),
            self._to_jax(phi_ref),
            self._to_jax(inclination),
            self._to_jax(psi),
            delta_t=self.dt,
            **reference_kwargs,
            **kwargs,
        )
        
        times = self._from_jax(times, do_synchronize=synchronize)
        mask = self._from_jax(mask, do_synchronize=synchronize)
        hplus = self._from_jax(hplus, do_synchronize=synchronize)
        hcross = self._from_jax(hcross, do_synchronize=synchronize)

        times_out = self.trim_and_shift_times(times, mask, xp=self.xp, dt=self.dt)
        num_keep = times_out.shape[-1]

        num_pad = num_keep - mask.sum(axis=1).astype(int)  # (Nbatch,)
        taper_length = int(self.tdi_buffer_time * 5 / self.dt)
        ramp = self._leading_onset_ramp(num_points=num_keep, num_pad=num_pad, taper_length=taper_length, xp=self.xp)  # (Nbatch, num_keep)

        return (
            times_out,
            hplus[:, -num_keep:] * ramp,  # apply ramp to h_plus to avoid sharp jump at the beginning of the waveform, which can cause issues with the TDI response
            hcross[:, -num_keep:] * ramp,  # apply ramp to h_cross to avoid sharp jump at the beginning of the waveform, which can cause issues with the TDI response
            num_pad,  # per-source leading padding -> per-source edge zeroing in _apply_response
        )


class PhenomTHMTDIOnFlyWaveform(TDTDIOnFlyWaveformBase, PhenomTHMWaveformBase):
    """
    Generate PhenomTHM waveforms with the TDI LISA Response, on the fly.

    This class inherits from :class:`TDTDIOnFlyWaveformBase`, which means that it generates the waveform sparsely and evaluate the tdi delays on splined versions of each mode's amplitude and phase.

    The response always runs with zero inclination: phentax's strain components
    :math:`h_{lm}\\,{}_{-2}Y_{lm}(\\iota, \\pi/2 - \\phi_{\\rm ref})` already carry the
    inclination, and the on-the-fly response would otherwise apply the quadrupole factors
    :math:`(1+\\cos^2\\iota)/2` and :math:`\\cos\\iota` a second time.

    Args:
        order: Lagrange interpolation order for the production merger receiver.
        run_async: Forward asynchronous execution to the merger projection and
            delay kernels. The sparse mode projection still synchronizes its stream.
        merger_response: The default "production" projects the splined modes as
            polarizations at the data cadence within 512 total-mass times of
            detector merger. "onfly" uses the mode response throughout.
        buffer_time: Detector seconds discarded from the start of the corresponding
            uniform waveform, as in the direct response. Defaults to 10,000 s.
            Use None with "onfly" to retain the full detector-shifted fit.
        waveform_delta_t: Keyword-only. ``delta_t`` [s] passed to phentax for the mode amplitudes and
            phases. It is the node spacing of a uniform grid. With ``coarse_grain=True`` it is only
            the floor on the post-merger step (phentax uses ``max(C, delta_t)``). The nodes are
            splined, so they must resolve the waveform itself, not the data: when it equals a 5 s
            data cadence, the 33/44 ringdown of a 3e5 Msun binary (~0.1 Hz) aliases in the per-mode
            phase unwrap. ``None`` (default) gives 0.1 s with coarse graining (the post-merger step
            is then the mass-scaled ``C``) and the data ``dt`` without it.

    """

    def __init__(
        self,
        waveform_kwargs: dict,
        Tobs: float,
        start_freq: float = None,
        ref_freq: float = None,
        use_reference_time: bool = True,
        use_coalescence_time: bool = False,
        *args: Any,
        waveform_delta_t: Optional[float] = None,
        buffer_time: Optional[float] = 10000.0,
        merger_response: str = "production",
        order: int = 30,
        run_async: bool = False,
        **kwargs: Any,
    ) -> None:

        if not kwargs.pop("zero_inclination", True):
            raise ValueError(
                "PhenomTHMTDIOnFlyWaveform needs zero_inclination=True: phentax's mode amplitudes "
                "already include the spin-weighted spherical harmonics of the inclination."
            )
        if buffer_time is not None and (not np.isfinite(buffer_time) or buffer_time < 0):
            raise ValueError("buffer_time must be finite and nonnegative")
        if merger_response not in ("onfly", "production"):
            raise ValueError("merger_response must be 'onfly' or 'production'")
        if merger_response == "production" and not buffer_time:
            raise ValueError("Production merger sampling requires a positive buffer_time")
        if waveform_delta_t is not None and (
            not np.isfinite(waveform_delta_t) or waveform_delta_t <= 0
        ):
            raise ValueError("waveform_delta_t must be finite and positive")
        # pyResponseTDI builds its interpolation table from factorials 0..39.
        if (
            isinstance(order, bool)
            or not isinstance(order, (int, np.integer))
            or not 1 <= order <= 40
        ):
            raise ValueError("order must be an integer from 1 to 40")
        if not isinstance(run_async, (bool, np.bool_)):
            raise ValueError("run_async must be a boolean")
        self.order = int(order)
        self.run_async = bool(run_async)
        self.merger_response = merger_response
        self.buffer_time = buffer_time
        self.waveform_delta_t = waveform_delta_t

        TDTDIOnFlyWaveformBase.__init__(
            self,
            *args,
            zero_inclination=True,
            **kwargs,
        )

        if merger_response == "production":
            from .merger_response import minimum_receiver_buffer

            minimum = minimum_receiver_buffer(self.orbits, self.dt, self.order)
            if int(buffer_time / self.dt) < minimum:
                raise ValueError(
                    f"Production merger needs buffer_time >= {minimum * self.dt} s "
                    f"at dt={self.dt} s. Use merger_response='onfly' for mode-only projection."
                )

        PhenomTHMWaveformBase.__init__(
            self,
            waveform_kwargs=waveform_kwargs,
            Tobs=Tobs,
            start_freq=start_freq,
            ref_freq=ref_freq,
            use_reference_time=use_reference_time,
            use_coalescence_time=use_coalescence_time,
        )

    @property
    def kwargs(self) -> dict:
        """Dictionary of waveform settings used to initialize the waveform, for reproducibility and debugging."""

        phenom_kwargs = self.phenom_kwargs
        phenom_kwargs["waveform_kwargs"][
            "coarse_graining_scale_factor"
        ] = self.waveform.coarse_graining_scale_factor
        wrapper_kwargs = self.wrapper_kwargs  # get the TD TDI wrapper-specific kwargs

        return {
            **phenom_kwargs,
            **wrapper_kwargs,
            "waveform_delta_t": self.waveform_delta_t,
            "buffer_time": self.buffer_time,
            "merger_response": self.merger_response,
            "order": self.order,
            "run_async": self.run_async,
        }

    def _domain_channels(self, *args, **kwargs):
        # The low-level mode response always includes a batch axis. Cold-chain
        # updates pass scalar coordinates and expect one signal. A one-element
        # vector is still a batch, including for the stock SignalGen adapter.
        times, channels = self.compute_tdi_channels(*args, **kwargs)
        if times.shape[0] == 1 and all(np.ndim(v) == 0 for v in (*args, *kwargs.values())):
            return times[0], channels[0]
        return times, channels

    def _support_clock(self):
        """Uniform-grid twin of the Phentax waveform, built once.

        Phentax compiles its methods per waveform object: a twin made on every call
        would be compiled on every call.
        """
        cached = getattr(self, "_clock", None)
        if cached is None or cached[0] is not self.waveform:
            clock = copy(self.waveform)
            clock.coarse_grain = False
            self._clock = cached = (self.waveform, clock)
        return cached[1]

    def _sample_support(self, params, options):
        """Match the direct detector grid using one Phentax clock point, without strain."""
        if self.buffer_time is None:
            return None
        merger = params[-1]
        reference = self.get_reference_quantities(
            merger, start_freq=options.get("start_freq"), ref_freq=options.get("ref_freq")
        )
        clock = self._support_clock()
        state, *_ = clock.initial_processing(
            *(self._to_jax(x) for x in params[:8]), delta_t=self.dt, T=self.dt, **reference
        )
        # The uniform trajectory counts backwards from Mt_end. Compare the
        # adjacent candidate in mass units, including a possible duration cap.
        span = (state.Mt_end - state.Mt_min) / state.Mdelta_t
        last = jnp.minimum(
            jnp.floor(span).astype(jnp.int64) + 1, int(np.ceil(clock.T / self.dt)) - 1
        )
        last -= (state.Mt_end - last * state.Mdelta_t) < state.Mt_min
        first = state.Mt_end - last * state.Mdelta_t
        start = phentax.waveform.mass_to_second(first[:, None], state.total_mass)[:, 0]
        bounds = self._from_jax(jnp.stack([start, last], axis=-1))
        ssb = bounds[:, 0] + merger + self.waveform_t0
        index = self.xp.rint((ssb - self.data_t0) / self.dt)
        lo = self.xp.maximum(0, index + int(self.buffer_time / self.dt))
        return self.data_t0 + lo * self.dt, self.data_t0 + (index + bounds[:, 1]) * self.dt, ssb

    def _response_grid(self, times, delay, params):
        """Resolve the merger on detector ticks while keeping the inspiral sparse."""
        xp = self.xp
        merger = params[-1][0] + self.waveform_t0
        peak = merger + delay[0]
        half = 512 * (params[0][0] + params[1][0]) * MTSUN_SI + self.tdi_buffer_time
        nodes = self.get_evaluation_times(times)[0] + delay[0]
        lo = xp.maximum(peak - half, nodes[0])
        hi = xp.minimum(peak + half, nodes[-1])
        # These three values drive Python slicing. Transfer them together.
        bounds = xp.stack((
            xp.rint(merger / 86400.0),
            xp.ceil((lo - self.data_t0) / self.dt),
            xp.floor((hi - self.data_t0) / self.dt),
        ))
        day, first, last = map(int, bounds.tolist())
        epoch = day * 86400.0
        if last - first >= 3:
            ticks = self.data_t0 + self.dt * xp.arange(first, last + 1)
            # Replace the interior nodes. Keeping both grids can introduce
            # nearly coincident knots and ill-conditioned cubic intervals.
            left = nodes[nodes < ticks[0] - 0.25 * self.dt]
            right = nodes[nodes > ticks[-1] + 0.25 * self.dt]
            nodes = xp.concatenate((left, ticks, right))
        return nodes[None, :], epoch

    def _finish_response(self, rows, channels):
        if self.merger_response == "production":
            from .merger_response import project_mergers

            project_mergers(self, rows, channels)

    @property
    def phentax_delta_t(self) -> float:
        """``delta_t`` [s] handed to phentax (see ``waveform_delta_t``)."""
        if self.waveform_delta_t is not None:
            return self.waveform_delta_t
        return 0.1 if self.waveform.coarse_grain else self.dt

    @property
    def mode_m(self) -> NDArrayLike:
        """Signed azimuthal number ``m`` of each output mode, in phentax's order.

        The ``m >= 0`` modes (``waveform.mms``, the 22 mode first), then the ``m < 0`` partners
        when ``include_negative_modes`` is on (``waveform.negative_mms``).
        """
        ells, mms = np.asarray(self.waveform.ells), np.asarray(self.waveform.mms)
        if ells[0] != 2 or mms[0] != 2:
            raise ValueError(f"phentax's first mode must be the 22 mode, got ({ells[0]}, {mms[0]})")
        m = np.concatenate([mms, np.asarray(self.waveform.negative_mms)]).astype(float)
        return self.xp.asarray(m)

    @staticmethod
    def _sign_through_amplitude_zeros(
        amp: NDArrayLike, phase: NDArrayLike, m: NDArrayLike, xp: ArrayModule
    ) -> Tuple[NDArrayLike, NDArrayLike]:
        """Turn each step of pi at a zero of a mode amplitude into a sign change of the amplitude.

        Phentax returns ``(|A|, unwrap(arg))`` per mode, so where a mode amplitude passes through
        zero (the (2, 1) mode near merger for some mass ratios and spins) the amplitude has a kink
        and the phase a step of pi, which the on-the-fly splines ring on. The phase minus its
        carrier ``(m / 2) phi_22`` moves slowly, so the step stands out there and
        :func:`~lisatools.response.tdionfly.signed_amplitude_through_nulls` decides it. The complex
        mode ``amp exp(i phase)`` is unchanged at every node, and a mode without a zero is
        returned bit for bit.

        Args:
            amp: Mode amplitudes, shape (Nbatch, num_modes, num_points).
            phase: Mode phases, same shape; mode 0 is the 22 mode.
            m: Signed ``m`` per mode, shape (num_modes,).
            xp: Array module (numpy or cupy).

        Returns:
            ``(amp, phase)`` of the same shapes.
        """
        carrier = (xp.asarray(m) / 2.0)[None, :, None] * phase[:, :1, :]
        residual = phase - carrier
        amp_signed, residual_signed = signed_amplitude_through_nulls(amp, residual, xp=xp)
        # residual - residual_signed is pi times the flips so far (exactly 0 without a flip)
        return amp_signed, phase - (residual - residual_signed)

    def _mode_rows(self, params, options):
        # A custom mode provider need not implement Phentax's padding metadata.
        if type(self).get_amp_phase is not PhenomTHMTDIOnFlyWaveform.get_amp_phase:
            yield from super()._mode_rows(params, options)
            return
        times, amp, phase, pad = self.get_amp_phase(*params, **options, _return_padding=True)
        for i, first in enumerate([0] if pad.size == 1 else pad.tolist()):
            # Fit only the physical knots, as in an isolated call. Artificial
            # leading samples change the cubic boundary condition.
            yield (
                times[i : i + 1, first:],
                amp[i : i + 1, :, first:],
                phase[i : i + 1, :, first:],
            )

    def get_amp_phase(
        self,
        m1: NDArrayLike,
        m2: NDArrayLike,
        s1z: NDArrayLike,
        s2z: NDArrayLike,
        distance: NDArrayLike,
        phi_ref: NDArrayLike,
        inclination: NDArrayLike,
        psi: NDArrayLike,
        ra: NDArrayLike = None,
        dec: NDArrayLike = None,
        merger_time: NDArrayLike = None,
        ref_freq: NDArrayLike = None,
        start_freq: NDArrayLike = None,
        synchronize: bool = False,
        _return_padding: bool = False,
        **kwargs,
    ) -> tuple[NDArrayLike, ...]:
        """
        Get the waveform modes' amplitude and phase, already including the spherical harmonic contributions.

        Args:
            m1: Source-1 masses in solar masses, shape (Nbatch,).
            m2: Source-2 masses in solar masses, shape (Nbatch,).
            s1z: Dimensionless spin of source 1, shape (Nbatch,).
            s2z: Dimensionless spin of source 2, shape (Nbatch,).
            distance: Luminosity distance in Mpc, shape (Nbatch,).
            phi_ref: Reference phase in radians, shape (Nbatch,).
            inclination: Inclination angle in radians, shape (Nbatch,).
            psi: Polarisation angle in radians, shape (Nbatch,).
            ra: Right ascension for the sources in radians, shape (Nbatch,).
            dec: Declination for the sources in radians, shape (Nbatch,).
            merger_time: Time of merger in seconds, shape (Nbatch,).
            ref_freq: Reference frequency in Hz. If `None`, it will default to `self.ref_freq` if that is not `None`, otherwise it has to be explicitly provided.
            start_freq: Starting frequency in Hz. If `None`, it will default to `self.start_freq` if that is not `None`, otherwise it has to be explicitly provided.
            synchronize: If `True`, it will call `block_until_ready()` on the waveform outputs. :meth:`self._from_jax` relies on `dlpack` to move data from JAX to Cupy, that should already handle CUDA streams correctly.
            **kwargs: Additional keyword arguments forwarded to
                ``compute_strain_components_amp_phase``.

        Returns:
            times, mode amplitudes and mode phases
        """

        reference_kwargs = self.get_reference_quantities(merger_time=merger_time, start_freq=start_freq, ref_freq=ref_freq)

        times, mask, amplitude, phase = self.waveform.compute_strain_components_amp_phase(
            self._to_jax(m1),
            self._to_jax(m2),
            self._to_jax(s1z),
            self._to_jax(s2z),
            self._to_jax(distance),
            self._to_jax(phi_ref),
            self._to_jax(inclination),
            self._to_jax(psi),
            delta_t=self.phentax_delta_t,
            **reference_kwargs
        )
        # amplitude.block_until_ready()  # ensure all outputs are ready before moving to self.xp

        times = self._from_jax(times, do_synchronize=synchronize)
        mask = self._from_jax(mask, do_synchronize=synchronize)
        amplitude = self._from_jax(amplitude, do_synchronize=synchronize)
        phase = self._from_jax(phase, do_synchronize=synchronize)

        times_out = self.trim_and_shift_times(times, mask, xp=self.xp, dt=self.dt)

        num_keep = times_out.shape[-1]

        num_pad = num_keep - mask.sum(axis=1).astype(int)  # (Nbatch,)
        # Same taper duration as the reference's taper_length samples at the data dt, but defined
        # in time: with coarse graining the grid is far sparser than dt at the start, and a
        # sample-count ramp would stretch over hours.
        taper_time = int(self.tdi_buffer_time * 5 / self.dt) * self.dt
        ramp = self._leading_onset_ramp_in_time(times_out, num_pad, taper_time, xp=self.xp)  # (Nbatch, num_keep)

        # The onset ramp tapers the strain, i.e. each mode's amplitude (the reference applies it
        # to h+/hx); multiplying it into the phase would bend the frequency over the ramp.
        amplitude = amplitude[..., -num_keep:] * ramp[:, None, :]
        phase = self._extend_phase_into_padding(times_out, phase[..., -num_keep:], num_pad, xp=self.xp)

        # a zero of a mode amplitude reaches the splines as a sign change, not as a step of pi
        amplitude, phase = self._sign_through_amplitude_zeros(amplitude, phase, self.mode_m, xp=self.xp)

        if _return_padding:
            return times_out, amplitude, phase, num_pad
        return times_out, amplitude, phase

    @staticmethod
    def _extend_phase_into_padding(
        times: NDArrayLike, phase: NDArrayLike, num_pad: NDArrayLike, xp: ArrayModule
    ) -> NDArrayLike:
        """
        Continue each source's mode phases linearly into its leading batch padding.

        Sources shorter than the longest in a batch are left-padded (see :meth:`trim_and_shift_times`)
        where phentax's mask leaves the phase at 0 or pi. The amplitude there is zero, but the
        jump to the first valid phase within one padding step makes the phase spline overshoot
        over the first valid intervals, where the amplitude is not zero, and puts spurious
        high-frequency strain at the onset. A linear continuation with the first valid slope
        keeps the spline smooth, so a source gives the same template alone or in a batch.

        Args:
            times: Time arrays, shape (Nbatch, num_points).
            phase: Mode phases, shape (Nbatch, num_modes, num_points).
            num_pad: Number of leading padding points per source, shape (Nbatch,).
            xp: Array module (numpy or cupy).

        Returns:
            Phases of the same shape, with the padding entries replaced.
        """
        num_points = times.shape[-1]
        rows = xp.arange(times.shape[0])
        first = xp.asarray(num_pad, dtype=int)
        second = xp.minimum(first + 1, num_points - 1)
        t_first = times[rows, first]
        phase_first = phase[rows, :, first]  # (Nbatch, num_modes)
        step = times[rows, second] - t_first  # 0 only for a source with a single valid sample
        slope = (phase[rows, :, second] - phase_first) / xp.where(step > 0, step, 1.0)[:, None]
        continued = phase_first[:, :, None] + slope[:, :, None] * (times - t_first[:, None])[:, None, :]
        is_pad = (xp.arange(num_points)[None, :] < first[:, None])[:, None, :]
        return xp.where(is_pad, continued, phase)

    def process_amp_phase(
        self, amp: NDArrayLike, phase: NDArrayLike
    ) -> Tuple[NDArrayLike, NDArrayLike]:
        """
        Process the waveform amplitude and phase to align to the tdi on fly conventions.
        For this specific waveform, we need :math:`A \\to A/2` and :math:`\\phi \\to \\pi-\\phi`.

        Args:
            amp (Array): Waveform modes amplitude, already including the spherical harmonic contributions. Shape (num_binaries, num_modes, num_times).
            phase (Array): Waveform modes phase, already including the spherical harmonic contributions. Shape (num_binaries, num_modes, num_times).

        Returns:
            Tuple of (processed_amplitude, processed_phase), each of shape (num_binaries, num_modes, num_times).
        """

        return (amp / 2.0, self.xp.pi - phase)

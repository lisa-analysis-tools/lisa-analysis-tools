"""Binary black hole waveform classes (frequency-domain SNR waveforms and PhenomTHM TDI waveforms)."""

from __future__ import annotations

from contextlib import nullcontext
from copy import copy, deepcopy
from math import ceil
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
from ...response.tdionfly import signed_amplitude_through_nulls, waveform_stream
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
            dt: Time step in seconds of the entries that pad a shorter source at its start (0
                repeats its first valid time).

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

    With ``force_backend="jax"`` the polarizations, the response and the FFT / STFT are all computed
    with JAX (no DLPack hand-over in between) and the results are JAX arrays, so ``jax.grad`` passes
    through the class. ``output_backend`` (see :class:`TDWaveformBase`) hands the finished signal to
    another backend, e.g. ``force_backend="jax", output_backend="cuda12x"`` for a cupy result.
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
            of shape (Nbatch, N_valid_times) as plain NumPy or Cupy arrays (JAX arrays with
            ``force_backend="jax"``: nothing leaves JAX before the response), left-padded to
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


def _check_uniform_step(step_s: float, dt: float) -> None:
    """The bounded merger replays the receiver on Phentax's uniform clock, which must step by the
    data ``dt``: raise if its step ``step_s`` [s] differs from ``dt`` [s] beyond rounding."""
    if abs(step_s - dt) > 1e-9 * dt:
        raise ValueError(
            f"Phentax's uniform step {step_s!r} s differs from the data dt={dt!r} s "
            "of the bounded merger response"
        )


class PhenomTHMTDIOnFlyWaveform(TDTDIOnFlyWaveformBase, PhenomTHMWaveformBase):
    """
    Generate PhenomTHM waveforms with the TDI LISA Response, on the fly.

    This class inherits from :class:`TDTDIOnFlyWaveformBase`, which means that it generates the waveform sparsely and evaluate the tdi delays on splined versions of each mode's amplitude and phase.

    The response always runs with zero inclination: phentax's strain components
    :math:`h_{lm}\\,{}_{-2}Y_{lm}(\\iota, \\pi/2 - \\phi_{\\rm ref})` already carry the
    inclination, and the on-the-fly response would otherwise apply the quadrupole factors
    :math:`(1+\\cos^2\\iota)/2` and :math:`\\cos\\iota` a second time.

    On coarse intrinsic grids the default detector fit also samples the data clock
    within 120 total-mass times of merger plus the TDI delay buffer. It retains the
    native knots there even when a NativeKnotGrid thins the rest of the response.
    Very fine cadences use a data sublattice capped at 32 extra knots per local
    intrinsic interval on average. A thinned native grid with a configured production
    discard retains the source prefix through that discard and four further knots
    to condition the spline at the first live samples. Explicit detector times and custom marching
    grids use their own requested nodes.

    Defaults: the bounded merger response (``merger_response="production"``, order
    ``merger_order=20``, at the data ``dt``) and the merger-day response clock
    (``response_epoch="merger_day"``). The bounded merger needs ``buffer_time``, so pass it.
    Opt out with ``merger_response="onfly"`` and ``response_epoch=None``.

    Args:
        waveform_delta_t: Keyword-only. ``delta_t`` [s] passed to phentax for the mode amplitudes and
            phases. It is the node spacing of a uniform grid. With ``coarse_grain=True`` it is only
            the floor on the post-merger step (phentax uses ``max(C, delta_t)``). The nodes are
            splined, so they must resolve the waveform itself, not the data: when it equals a 5 s
            data cadence, the 33/44 ringdown of a 3e5 Msun binary (~0.1 Hz) aliases in the per-mode
            phase unwrap. ``None`` (default) gives 0.1 s with coarse graining (the post-merger step
            is then the mass-scaled ``C``) and the data ``dt`` without it.
        merger_response: ``"production"`` (default) replays the finite pyResponse receiver of
            order ``merger_order`` near merger, on the source's own uniform Phentax clock at
            the data ``dt``, and blends summed XYZ into the output splines through a raised
            cosine from 256 to 512 total-mass times. It needs ``buffer_time``. The raw track
            APIs (``build_tdi_tracks``, ``evaluate_tdi_tracks``) refuse it. ``"onfly"`` opts
            out: the ordinary output splines everywhere.

        merger_backend: Bounded response implementation. "array" uses the waveform's
            compiled CPU or CUDA receiver. "jax" fits the incident polarizations,
            evaluates the discrete receiver and blends XYZ in x64 JAX on that device.
            The on-fly tracks and public transform use the waveform's array backend.

        merger_order: Lagrange interpolation order of the bounded merger receiver, a
            positive ``int`` (default 20).

        buffer_time: The production pyResponse buffer in seconds. Required by default: with
            ``merger_response="production"`` the constructor raises without it, or when it
            is shorter than the receiver accepts at this ``dt`` and ``merger_order``
            (:func:`~lisatools.sources.bbh.merger_response.minimum_receiver_buffer`). It
            retains the pyResponse output samples on the detector data clock. With
            ``merger_response="onfly"`` it is optional: ``None`` gives output spanning the
            original detector-shifted mode fits.

        response_epoch: Origin of the delayed-response clock (see
            :class:`~lisatools.sources.waveformbase.TDTDIOnFlyWaveformBase`). Default
            ``"merger_day"``: each parameter row's day boundary nearest its own merger.
            ``None`` opts out (the ordinary absolute clock). A finite float fixes one origin
            in absolute seconds.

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
        buffer_time: Optional[float] = None,
        merger_response: str = "production",
        merger_backend: str = "array",
        merger_order: int = 20,
        response_epoch: float | str | None = "merger_day",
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
            raise ValueError(
                "PhenomTHMTDIOnFlyWaveform defaults to merger_response='production', which needs "
                "the production buffer: pass buffer_time=<the pyResponse buffer_time in seconds>, "
                "or opt out with merger_response='onfly'."
            )
        if merger_backend not in ("array", "jax"):
            raise ValueError("merger_backend must be 'array' or 'jax'")
        if merger_backend == "jax" and merger_response != "production":
            raise ValueError("merger_backend='jax' requires merger_response='production'")
        if isinstance(merger_order, bool) or not isinstance(merger_order, int) or merger_order < 1:
            raise ValueError(f"merger_order must be a positive int, got {merger_order!r}")
        self.merger_backend = merger_backend
        self.merger_response = merger_response
        self.merger_order = merger_order
        self.buffer_time = buffer_time
        self._canonical_sample_clock = buffer_time is not None
        self.waveform_delta_t = waveform_delta_t

        TDTDIOnFlyWaveformBase.__init__(
            self,
            *args,
            zero_inclination=True,
            response_epoch=response_epoch,
            **kwargs,
        )

        context = nullcontext()
        if merger_response == "production":
            import jax
            from .merger_response import merger_device, minimum_receiver_buffer

            # The receiver's own condition on its buffer at this dt and order: its first
            # projected sample must clear the light travel time and the interpolation stencils.
            minimum = minimum_receiver_buffer(self.orbits, self.dt, merger_order)
            if int(buffer_time / self.dt) * self.dt < minimum:
                raise ValueError(
                    f"buffer_time={buffer_time} s is too short for the order-{merger_order} "
                    f"bounded merger receiver at dt={self.dt} s: it needs buffer_time >= "
                    f"{minimum} s"
                )
            self._merger_device = merger_device(self.xp)
            context = jax.default_device(self._merger_device)

        with context:
            PhenomTHMWaveformBase.__init__(
                self,
                waveform_kwargs=waveform_kwargs,
                Tobs=Tobs,
                start_freq=start_freq,
                ref_freq=ref_freq,
                use_reference_time=use_reference_time,
                use_coalescence_time=use_coalescence_time,
            )

            if merger_response == "production":
                settings = self.wrapper_kwargs.copy()
                settings.pop("node_grid")
                settings.pop("zero_inclination")
                if merger_backend == "jax":
                    settings["force_backend"] = "jax"
                self._merger_receiver = TDPyResponseWaveformBase(
                    **settings, order=self.merger_order, buffer_time=buffer_time
                )

        if buffer_time is not None:
            # One uniform clock point suffices for Phentax to return the same
            # intrinsic bounds as production. No uniform polarizations are built.
            self._uniform_clock = copy(self.waveform)
            self._uniform_clock.coarse_grain = False

    def _production_support(self, intrinsic, merger_time, rows, ref_freq=None, start_freq=None,
                            t_min=None, T=None, with_clock=False):
        """Inclusive detector sample labels retained by the configured pyResponse wrapper."""
        xp = self.xp
        merger_time = xp.atleast_1d(xp.asarray(merger_time))
        reference = self.get_reference_quantities(merger_time, start_freq, ref_freq)
        if t_min is not None:
            reference["t_min"] = self._to_jax(xp.asarray(t_min))
        max_lag = ceil((self.waveform.T if T is None else T) / self.dt) - 1
        # Match the singleton parameter solve used by the on-fly mode generator.
        args = [xp.broadcast_to(xp.asarray(v), (rows,)) for v in intrinsic]
        clocks = []
        limits = []
        steps = []
        for i in range(rows):
            ref = {k: v[i:i + 1] if np.size(v) > 1 else v for k, v in reference.items()}
            params, *_ = self._uniform_clock.initial_processing(
                *(self._to_jax(v[i:i + 1]) for v in args), delta_t=self.dt, T=self.dt, **ref
            )
            # Phentax's uniform step of this row [s], read to the host once after the loop.
            row_step = phentax.waveform.mass_to_second(params.Mdelta_t, params.total_mass)
            steps.append(jnp.ravel(row_step))
            # The uniform grid counts backwards from Mt_end with t >= Mt_min.
            # Check the adjacent candidate in the same mass units as Phentax.
            last = jnp.floor((params.Mt_end - params.Mt_min) / params.Mdelta_t).astype(jnp.int64) + 1
            last = jnp.minimum(last, max_lag)
            first = params.Mt_end - last * params.Mdelta_t
            last -= first < params.Mt_min
            first = params.Mt_end - last * params.Mdelta_t
            seconds = phentax.waveform.mass_to_second(first[:, None], params.total_mass)[:, 0]
            if with_clock:
                limits.append((params, last))
            clocks.append(jnp.stack((seconds, last), axis=-1))
        for step in np.asarray(jnp.concatenate(steps), dtype=np.float64):
            _check_uniform_step(float(step), self.dt)
        clock = self._from_jax(jnp.concatenate(clocks))
        ssb_first = clock[:, 0] + xp.asarray(merger_time) + self.waveform_t0
        start = -xp.rint((self.data_t0 - ssb_first) / self.dt).astype(xp.int64)
        discard = int(self.buffer_time / (1.0 / self.sampling_frequency))
        indices = xp.stack((xp.maximum(0, start + discard), start + clock[:, 1].astype(xp.int64)), axis=-1)
        support = self.data_t0 + indices * self.dt
        return (support, limits) if with_clock else support

    def build_tdi_tracks(self, *args, inclination=None, psi=None, ra=None, dec=None,
                         merger_time=None, **kwargs):
        """Build the original response fits, retaining the configured output sample support.

        With a numeric buffer_time the output has sample_support (one inclusive pair
        of absolute detector seconds per mode). Raw spline coefficients and mode input
        samples retain the prehistory needed by the delayed response. Raw-coefficient
        consumers must apply this support when evaluating the summed response.
        """
        if getattr(self, "merger_response", "onfly") == "production":
            raise ValueError("The production merger response is defined on summed XYZ. "
                             "Use the waveform, its full native_hermite template or MBHDirectSTFT for corrected output.")
        if inclination is None:
            *args, inclination, psi, ra, dec, merger_time = args
        tracks = super().build_tdi_tracks(*args, inclination=inclination, psi=psi, ra=ra,
                                          dec=dec, merger_time=merger_time, **kwargs)
        if self.buffer_time is not None:
            support = self._production_support(
                (*args, inclination, psi), merger_time, tracks.num_binaries,
                ref_freq=kwargs.get("ref_freq"), start_freq=kwargs.get("start_freq"),
                t_min=kwargs.get("t_min"), T=kwargs.get("T"),
            )
            tracks.set_sample_support(self.xp.repeat(support, tracks.num_modes, axis=0))
        return tracks

    def _production_tracks(self, theta, runtime):
        """One source, sharing its fitted mode inputs across both response evaluations."""
        import jax
        from .merger_response import project_merger

        with jax.default_device(self._merger_device), waveform_stream(self.xp):
            modes = self.get_amp_phase(*theta, **runtime)
            tracks = super().build_tdi_tracks(*theta, _mode_samples=modes, **runtime)
            support, clocks = self._production_support(
                theta[:8], theta[-1], 1, **{k: runtime[k] for k in ("ref_freq", "start_freq", "t_min", "T")
                                           if k in runtime}, with_clock=True)
            tracks.set_sample_support(self.xp.repeat(support, tracks.num_modes, axis=0))
            patch = project_merger(self, theta, modes, tracks, support[0], *clocks[0])
            return tracks, patch

    def evaluate_tdi_tracks(self, tracks):
        if getattr(self, "merger_response", "onfly") == "production":
            raise ValueError("Raw mode tracks omit the production merger response. Use compute_tdi_channels.")
        return super().evaluate_tdi_tracks(tracks)

    def compute_tdi_channels(self, *args, **kwargs):
        if getattr(self, "merger_response", "onfly") != "production":
            return super().compute_tdi_channels(*args, **kwargs)

        from .merger_response import assemble_rows, source_rows

        rows = []
        for theta, runtime in source_rows(self, args, kwargs):
            tracks, patch = self._production_tracks(theta, runtime)
            # GBT evaluates the fitted envelope on its legacy CUDA stream.
            with waveform_stream(self.xp):
                times, xyz = super().evaluate_tdi_tracks(tracks)
            rows.append((times[0], xyz[0], patch))
        return assemble_rows(self, rows)

    @property
    def kwargs(self) -> dict:
        """Dictionary of waveform settings used to initialize the waveform, for reproducibility and debugging."""

        phenom_kwargs = self.phenom_kwargs  # get the PhenomTHM-specific kwargs
        wrapper_kwargs = self.wrapper_kwargs # get the TD TDI wrapper-specific kwargs

        if self.waveform.coarse_grain:
            phenom_kwargs["waveform_kwargs"]["coarse_graining_scale_factor"] = (
                self.waveform.coarse_graining_scale_factor
            )
        return {
            **phenom_kwargs,
            **wrapper_kwargs,
            "response_epoch": self.response_epoch,  # the setting ("merger_day"), not an origin
            "waveform_delta_t": self.waveform_delta_t,
            "buffer_time": self.buffer_time,
            "merger_response": self.merger_response,
            "merger_backend": self.merger_backend,
            "merger_order": self.merger_order,
        }

    @property
    def phentax_delta_t(self) -> float:
        """``delta_t`` [s] handed to phentax (see ``waveform_delta_t``)."""
        if self.waveform_delta_t is not None:
            return self.waveform_delta_t
        return 0.1 if self.waveform.coarse_grain else self.dt

    def _response_node_refiner(self, intrinsic, keywords, merger_time):
        """Resolve the delayed merger envelope on both full and thinned native knot grids."""
        from ...reftemplate.marching import NativeKnotGrid
        from ...utils.utility import asnumpy

        if not self.waveform.coarse_grain or (
            self.node_grid is not None and not isinstance(self.node_grid, NativeKnotGrid)
        ):
            return None

        xp = self.xp
        m1 = intrinsic[0] if intrinsic else keywords["m1"]
        m2 = intrinsic[1] if len(intrinsic) > 1 else keywords["m2"]
        mass_seconds = (xp.asarray(m1) + xp.asarray(m2)) * MTSUN_SI
        peak = merger_time + self.waveform_t0
        # The response delays sample both sides of the source's merger/ringdown region.
        # The same time buffer already covers the multi-link paths in the input padding.
        half_width = 120 * mass_seconds + self.tdi_buffer_time
        lower, upper = peak - half_width, peak + half_width

        protect_onset = (
            self.node_grid is not None and self.node_grid.keep < self.node_grid.stride
            and self.buffer_time is not None and self.buffer_time >= self.dt
        )

        def refine(binary, times, selected, delay):
            if protect_onset:
                # The pyResponse discard is measured from the unshifted incident
                # clock. Undo the detector shift and allow one sample for snapping.
                # Four further native knots condition the cubic across the first
                # retained samples before the stride resumes.
                edge = times[0] + self.buffer_time + self.dt - delay
                end = min(times.size, int(xp.searchsorted(times, edge, side="right")) + 4)
                selected = xp.concatenate((times[:end], selected[selected > times[end - 1]]))
            lo = xp.maximum(lower[binary], times[0])
            hi = xp.minimum(upper[binary], times[-1])
            intervals = xp.flatnonzero((times[1:] >= lo) & (times[:-1] <= hi))
            if not intervals.size:
                return selected

            # Construct actual detector sample labels, then undo the shift applied
            # by the common response code. Bound work also for very fine data dt.
            limits = (xp.stack((lo, hi)) + delay - self.data_t0) / self.dt
            first, last = asnumpy(xp.stack((xp.ceil(limits[0]), xp.floor(limits[1])))).astype(np.int64)
            stride = max(1, (last - first) // (32 * intervals.size) + 1)
            first += (-first) % stride  # keep the same sublattice as the proposal moves
            labels = self.data_t0 + xp.arange(first, last + 1, stride) * self.dt
            extra = labels - delay
            right = xp.clip(xp.searchsorted(times, extra), 1, times.size - 1)
            separation = xp.minimum(extra - times[right - 1], times[right] - extra)
            # Ignore a label indistinguishable from an intrinsic knot under the
            # SSB/detector round trip. A near-zero spline interval is ill conditioned.
            tolerance = 8 * np.finfo(float).eps * xp.maximum(1., xp.abs(extra) + xp.abs(delay))
            extra = extra[separation > tolerance]
            return xp.unique(xp.concatenate((selected, times[intervals], times[intervals + 1], extra)))

        return refine

    @property
    def onset_taper_time(self) -> float:
        """Duration [s] of the raised-cosine onset ramp on the mode amplitudes.

        Same duration as the reference's ``taper_length`` samples at the data dt, but defined in
        time: with coarse graining the grid is far sparser than dt at the start, and a sample-count
        ramp would stretch over hours.
        """
        return int(self.tdi_buffer_time * 5 / self.dt) * self.dt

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
        **kwargs,
    ) -> Tuple[NDArrayLike, NDArrayLike, NDArrayLike]:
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
            **kwargs: Additional caller options are ignored.

        Returns:
            times, mode amplitudes and mode phases
        """
        
        reference_kwargs = self.get_reference_quantities(
            merger_time=merger_time, start_freq=start_freq, ref_freq=ref_freq
        )
        time_kwargs = {}
        if self.buffer_time is not None:
            if kwargs.get("t_min") is not None:
                reference_kwargs["t_min"] = self._to_jax(self.xp.asarray(kwargs["t_min"]))
            if kwargs.get("T") is not None:
                time_kwargs["T"] = kwargs["T"]
        params = (m1, m2, s1z, s2z, distance, phi_ref, inclination, psi)

        def modes(args, reference):
            raw = self.waveform.compute_strain_components_amp_phase(
                *(self._to_jax(p) for p in args),
                delta_t=self.phentax_delta_t,
                **reference,
                **time_kwargs,
            )
            return tuple(self._from_jax(a, do_synchronize=synchronize) for a in raw)

        # Phentax's vmap over binaries changes the last bits of the modes. Use the
        # singleton kernel for each binary, then condition the fixed-width grids together.
        inputs = (*params, ra, dec, merger_time, *reference_kwargs.values())
        (num_binaries,) = np.broadcast_shapes((1,), *(np.shape(v) for v in inputs))
        if num_binaries == 1:
            times, mask, amplitude, phase = modes(params, reference_kwargs)
        else:
            def at_row(v, i):
                return v[i : i + 1] if np.size(v) > 1 else v

            rows = [
                modes(
                    tuple(at_row(p, i) for p in params),
                    {k: at_row(v, i) for k, v in reference_kwargs.items()},
                )
                for i in range(num_binaries)
            ]
            times, mask, amplitude, phase = (self.xp.concatenate(field) for field in zip(*rows))
            del rows

        # A source shorter than the longest of the batch starts by repeating its first time (dt=0):
        # those entries are not samples (see TDTDIOnFlyWaveformBase.get_amp_phase).
        times_out = self.trim_and_shift_times(times, mask, xp=self.xp, dt=0.0)

        num_keep = times_out.shape[-1]

        num_pad = num_keep - mask.sum(axis=1).astype(int)  # (Nbatch,)
        # The onset ramp is needed (round 4, 2026-11-26): an abrupt strain onset switches the
        # 2nd-generation TDI terms on one delay at a time, so the low-frequency cancellation is lost
        # for ~35 s and the template gets a broadband burst at ~8% of the merger peak.
        ramp = self._leading_onset_ramp_in_time(times_out, num_pad, self.onset_taper_time, xp=self.xp)  # (Nbatch, num_keep)

        # The onset ramp tapers the strain, i.e. each mode's amplitude (the reference applies it
        # to h+/hx); multiplying it into the phase would bend the frequency over the ramp.
        amplitude = amplitude[..., -num_keep:] * ramp[:, None, :]
        phase = self._hold_first_phase(phase[..., -num_keep:], num_pad, xp=self.xp)

        # a zero of a mode amplitude reaches the splines as a sign change, not as a step of pi
        amplitude, phase = self._sign_through_amplitude_zeros(amplitude, phase, self.mode_m, xp=self.xp)

        return times_out, amplitude, phase

    @staticmethod
    def _hold_first_phase(phase: NDArrayLike, num_pad: NDArrayLike, xp: ArrayModule) -> NDArrayLike:
        """Each source's mode phases with its leading batch padding set to its first valid phase.

        Phentax leaves 0 or pi in the padding (which the response ignores); holding the first phase
        there keeps :meth:`_sign_through_amplitude_zeros`, which counts the steps of pi from the
        start of the row, from seeing a step.

        Args:
            phase: Mode phases, shape (Nbatch, num_modes, num_points).
            num_pad: Number of leading padding points per source, shape (Nbatch,).
            xp: Array module (numpy or cupy).
        """
        pad_index = xp.asarray(num_pad)[:, None, None]
        first_phase = xp.take_along_axis(phase, pad_index, axis=-1)
        return xp.where(xp.arange(phase.shape[-1])[None, None, :] < pad_index, first_phase, phase)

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

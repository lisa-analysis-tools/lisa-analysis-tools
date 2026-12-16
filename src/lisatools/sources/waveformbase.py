# -*- coding: utf-8 -*-
# pylint: disable=too-many-arguments
# pyling: diable=too-many-keywords-arguments
# pylint: disable=too-many-instance-attributes
# pylint: disable=too-many-instance-attributes, too-few-public-methods, too-many-locals
# pylint: disable=too-many-positional-arguments, too-many-statements, line-too-long
"""
WaveformBase module

This module defines the base wrappers for waveform generation, including the application of the LISA response.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from copy import copy
from dataclasses import dataclass
import logging
import os
from typing import TYPE_CHECKING, Any, Callable, Tuple

import numpy as np

# stft_tof merge: fastlisaresponse is retired -- these live in
# lisatools.response since Phase 3B/3E.
from ..response import pyResponseTDI
from ..response.local_clock import (
    MERGER_DAY,
    epoch_setting,
    fixed_epoch,
    merger_day_origin,
    response_at_epoch,
)
from ..response.tdiconfig import TDIConfig
from ..response.tdionfly import TDTDIonTheFly, TDTDIOutput

from ..domains import (
    DomainSettingsBase,
    DomainBase,
    DomainBaseArray,
    FDSettings,
    TDSettings,
    TDSignal,
    WDMSettings,
    get_stft_settings,
    pad_td_signal,
    place_td_signal_on_grid,
    td_grid_offset,
)
from ..utils.constants import C_SI
from ..utils.parallelbase import LISAToolsParallelModule
from ..utils.typing import NDArrayLike, ArrayModule
from ..utils.utility import asnumpy, is_jax_module, tukey

if TYPE_CHECKING:
    try:
        import cupy as cp
    except (ImportError, ModuleNotFoundError):
        import numpy as cp

    from lisatools.detector import Orbits, EqualArmlengthOrbits

logger = logging.getLogger(__name__)

# Opt-in via LISATOOLS_WAVEFORM_DEBUG=1: full-array NaN/Inf scans in
# _apply_response (4 passes over the (batch, N) strain/time arrays plus device
# syncs on every call). The cheap orbit-range crash guard always runs.
DEBUG_MODE = os.environ.get("LISATOOLS_WAVEFORM_DEBUG", "0") not in ("0", "", "false", "False")

class AETTDIWaveform(ABC):
    """Base class for an AET TDI Waveform."""

    @property
    def dt(self) -> float:
        """Timestep in seconds."""
        return None

    @property
    def f_arr(self) -> np.ndarray:
        """Frequency array."""
        return None

    @property
    def df(self) -> float:
        """Frequency bin size."""
        return None


class SNRWaveform(ABC):
    """Base class for a waveform built in a simpler fashion for SNR calculations."""

    @property
    def dt(self) -> float:
        """Timestep in seconds."""
        return None

    @property
    def f_arr(self) -> np.ndarray:
        """Frequency array."""
        return None

    @property
    def df(self) -> float:
        """Frequency bin size."""
        return None


class TDWaveformBase(ABC, LISAToolsParallelModule):
    """
    Base class for a waveform built in the time domain.

    Args:
    waveform_t0: Initial time in seconds.
    dt: Time step in seconds.
    data_t0: Optional initial time for the data. If None, defaults to waveform_t0.
            If provided, the output time arrays will be shifted so that the first sample corresponds to a integer multiple of dt after data_t0.
            This allows for proper alignment of the waveform with an external time grid (e.g. from a loader) when data_t0 is set to the same reference time as the loader.
    response_kwargs: Keyword arguments for the TDI response.
    buffer_time: Time in seconds to add as buffer to the TDI response to ensure proper calculation at the beginning and end of the signal.
    tukey_alpha: Alpha parameter for the Tukey window applied to the output signal. Only applied if settings_class is not None.
    force_uniform_stft: If True, batched calls in STFT mode will force all signals onto a common STFT grid
        spanning the union of all source time ranges. If False (default), each source retains its natural
        STFT grid derived from its own time range. Only relevant for batched calls with output_domain='STFT'.
    output_domain_settings: Optional :class:`DomainSettingsBase` instance giving
        the analysis-domain target directly (sprint rule: domains are
        communicated by settings objects, not strings). Currently supports
        :class:`WDMSettings` — the per-source output of
        :meth:`get_signals_for_residuals` is placed on the full data grid and
        transformed through the canonical ``TDSignal.transform`` chain. FD and
        STFT targets continue to be configured via ``stft_dt`` / the frequency
        bounds until the domain plumbing is unified.
    output_backend: Backend on which :meth:`__call__`, :meth:`get_signals_for_residuals` and
        :meth:`get_td_signals` return their result. ``None`` (default): the compute backend
        (``force_backend``). With ``force_backend="jax"`` it may name another backend (``"cpu"``,
        ``"cuda12x"``, ``"gpu"``): the waveform, the response and the FFT / STFT are computed with
        JAX and the finished signal is handed over once, at the end. :meth:`compute_tdi_channels`
        always returns arrays of the compute backend.
    """

    def __init__(
        self,
        waveform_t0: float,
        data_td_settings: TDSettings,
        tdi_generation: str = "2nd generation",
        tdi_channels: str = "XYZ",
        sampling_frequency: float = 0.4,
        orbits: Orbits = None,
        tukey_alpha: float = 0.01,
        stft_dt: float = None,
        freq_min: float = 1e-5,
        freq_max: float = 1.0,
        fft_batch_size: int = 1,
        output_domain_settings: DomainSettingsBase = None,
        output_backend: str = None,
        force_backend: str = "cpu",
    ) -> None:

        LISAToolsParallelModule.__init__(self, force_backend=force_backend)
        self._set_output_backend(output_backend)

        self.waveform_t0 = waveform_t0
        self.domain_settings = data_td_settings
        self.tukey_alpha = tukey_alpha

        self.tdi_config = TDIConfig(tdi=tdi_generation, force_backend=force_backend)
        self.tdi_generation = tdi_generation # store for repr
        self.tdi_channels = tdi_channels
        self.sampling_frequency = sampling_frequency
        self.orbits = orbits

        if output_domain_settings is not None and not isinstance(
            output_domain_settings, WDMSettings
        ):
            raise NotImplementedError(
                "output_domain_settings currently supports WDMSettings only; "
                "FD / STFT targets are configured via stft_dt / the frequency "
                f"bounds. Got: {type(output_domain_settings).__name__}."
            )
        if self.is_jax and isinstance(output_domain_settings, WDMSettings):
            raise NotImplementedError(
                "WDM output is not available on the JAX backend yet (the WDM transform writes its "
                "arrays in place). Use an FD or STFT target, or a cpu / cuda backend."
            )
        self.output_domain_settings = output_domain_settings

        if stft_dt is None:
            if output_domain_settings is None:
                logger.info(
                    "No stft timestep provided. By default, the waveform will be transformed to the frequency domain"
                )
            else:
                logger.info(
                    "Output domain set by settings object: "
                    f"{type(output_domain_settings).__name__}"
                )
            self.transform_to_domain = self.fft
            self.nperseg = None

        else:
            assert output_domain_settings is None, (
                "Pass either stft_dt (STFT target) or output_domain_settings "
                "(settings-object target), not both."
            )
            assert self.dt <= stft_dt
            nperseg = round(stft_dt / self.dt)

            assert (
                abs(nperseg * self.dt - stft_dt) < 1e-10 * stft_dt
            ), f"stft_dt={stft_dt} must be an integer multiple of dt={self.dt}"

            logger.info(
                f"STFT timestep set to {stft_dt}. This corresponds to {nperseg} points per time segment"
            )
            self.nperseg = nperseg
            self.transform_to_domain = self.stft

        self.freq_min = freq_min
        self.freq_max = freq_max
        self.fft_batch_size = fft_batch_size

    @property
    def wrapper_kwargs(self) -> dict:
        """Dictionary of waveform settings used to initialize the waveform, for reproducibility and debugging."""
        return {
            "waveform_t0": self.waveform_t0,
            "data_td_settings": self.domain_settings,
            "tdi_generation": self.tdi_generation,
            "tdi_channels": self.tdi_channels,
            "sampling_frequency": self.sampling_frequency,
            "orbits": self.orbits,
            "tukey_alpha": self.tukey_alpha,
            "stft_dt": self.nperseg * self.dt if self.nperseg else None,
            "freq_min": self.freq_min,
            "freq_max": self.freq_max,
            "fft_batch_size": self.fft_batch_size,
            "output_domain_settings": self.output_domain_settings,
            "output_backend": self.output_backend,
            "force_backend": self.force_backend,
        }


    @property
    def force_backend(self) -> str:
        """Name of the backend to be passed to other classes."""
        return self.backend_name.split("_")[-1]

    @property
    def xp(self) -> ArrayModule:
        """Array module used for calculations."""
        return self.backend.xp

    @property
    def is_jax(self) -> bool:
        """Whether the waveform, the response and the transforms are computed with JAX."""
        return is_jax_module(self.xp)

    #: Name given as ``output_backend`` (``None``: results stay on the compute backend).
    output_backend = None
    #: Backend the results are handed to, when it differs from the compute backend.
    _output_backend = None

    def _set_output_backend(self, output_backend: str | None) -> None:
        """Record where :meth:`__call__`, :meth:`get_signals_for_residuals` and :meth:`get_td_signals`
        return their result. Only a JAX computation can be handed to another backend."""
        self.output_backend = output_backend
        self._output_backend = None
        if output_backend is None:
            return

        from lisatools import get_backend  # at call time: this module is imported by the package

        backend = get_backend(output_backend)
        if backend.name == self.backend_name:
            return
        if not self.is_jax:
            raise ValueError(
                f"output_backend='{output_backend}' differs from force_backend='{self.force_backend}': "
                "only a computation on the JAX backend can be handed to another backend."
            )
        self._output_backend = backend

    def _to_output_backend(self, out):
        """Hand a finished result (array, domain object, or a tuple / array of them) to ``output_backend``.

        One hand-over, after the last transform: to cupy by DLPack on the same device (no copy), to
        numpy by a copy (the no-copy view of a JAX array is read-only). Nothing happens when no other
        output backend was asked for.
        """
        backend = self._output_backend
        if backend is None:
            return out
        if isinstance(out, tuple):
            return tuple(self._to_output_backend(item) for item in out)
        if isinstance(out, DomainBaseArray):
            return DomainBaseArray([signal.with_backend(backend) for signal in out.signals])
        if isinstance(out, DomainBase):
            return out.with_backend(backend)
        if backend.uses_cupy:
            return backend.xp.from_dlpack(out)
        return np.array(out)

    @property
    def tdi_buffer_time(self) -> float:
        """Buffer time in seconds to ensure proper TDI response calculation at the boundaries."""
        return 600.0

    @property
    def dt(self):
        """Time step in seconds."""
        return self.domain_settings.dt

    @property
    def Tobs(self):
        """Observation time in seconds."""
        return self.domain_settings.N * self.domain_settings.dt

    @property
    def data_t0(self):
        """Start time of the data in seconds."""
        return self.domain_settings.t0

    @property
    def stft_t_arr(self):
        """Time array for the STFT segments, if applicable."""
        if self.nperseg:
            # Strided arange directly — bit-identical to
            # ``domain_settings.t_arr[::nperseg]`` without materializing the
            # full N-sample time array on every access.
            ds = self.domain_settings
            # on the waveform's array module: the data settings may live on another backend
            return ds.t0 + self.xp.arange(0, ds.N, self.nperseg) * ds.dt
        else:
            return None

    @property
    def data_times_array(self):
        """Complete time array on which the data live."""
        return self.domain_settings.t_arr

    @property
    def orbits(self):
        """Orbits object for on-the-fly response generation."""
        return self._orbits

    @orbits.setter
    def orbits(self, orbits: Orbits):
        """Set the Orbits object."""

        if orbits is None:
            # Runtime import: detector is only imported under TYPE_CHECKING
            # at module level (keeps import-time cost down).
            from lisatools.detector import EqualArmlengthOrbits

            orbits = EqualArmlengthOrbits(force_backend=self.force_backend)
            logger.warning("No Orbits object provided. Using default EqualArmlengthOrbits.")

        self._orbits = orbits  # configures lazily on first use

    @property
    def analysis_domain(self) -> str:
        """The domain in which the waveform is transformed for likelihood evaluation. Currently 'STFT', 'FD', or 'WDM' (settings-object target)."""
        if isinstance(self.output_domain_settings, WDMSettings):
            return "WDM"
        if self.nperseg:
            return "STFT"
        else:
            return "FD"

    def __repr__(self):
        return (
            f"{self.__class__.__name__}(waveform_t0={self.waveform_t0}, "
            f"data_td_settings={self.domain_settings}, "
            f"tdi_config={self.tdi_config}, "
            f"sampling_frequency={self.sampling_frequency}, "
            f"orbits={self.orbits}, "
            f"tukey_alpha={self.tukey_alpha}, "
            f"stft_dt={self.nperseg * self.dt if self.nperseg else None}, "
            f"freq_min={self.freq_min}, "
            f"freq_max={self.freq_max}, "
            f"force_backend='{self.force_backend}')"
        )

    @abstractmethod
    def compute_tdi_channels(
        self, *args, **kwargs
    ) -> Tuple[NDArrayLike, NDArrayLike]:
        """Time domain TDI channels computation. The output must be a tuple of (times, channels), where `times` can be a 1D array of shape (num_times,) or a 2D array of shape (num_bin, num_times) for batched generation, and `channels` is the corresponding TDI response with shape (num_channels, num_times) or (num_bin, num_channels, num_times) respectively."""

        raise NotImplementedError("compute_tdi_channels method must be implemented in subclass.")

    def get_grid_time(self, times: NDArrayLike) -> NDArrayLike:
        """
        For a given array of times, compute the closest points on the grid defined by the data time step.

        Args:
            times (Array): Array of times to be projected on the grid. Shape: (num_times,).

        Returns:
            Times on the target grid.  Shape: (num_times,).
        """
        dt = self.dt
        t0 = self.data_t0
        return t0 + self.xp.round((times - t0) / dt) * dt

    def get_output_settings(self, times: NDArrayLike) -> DomainSettingsBase:
        """
        Get the settings for the output domain based on the evaluation times and the chosen analysis domain (STFT or FD).

        Args:
            times (Array): Array of evaluation times. Shape: (num_times,).

        Returns:
            DomainSettingsBase: The settings for the output domain.
        """
        if self.analysis_domain == "STFT":
            return get_stft_settings(
                times,
                big_dt=self.nperseg * self.dt,
                min_freq=self.freq_min,
                max_freq=self.freq_max,
                dt=self.dt,  # the data's sample step: not measured from the time stamps
                force_backend=self.force_backend,
            )
        elif self.analysis_domain == "FD":
            data_N = self.domain_settings.N
            return FDSettings(
                N=data_N // 2 + 1,
                df=1 / (data_N * self.dt),
                min_freq=self.freq_min,
                max_freq=self.freq_max,
                force_backend=self.force_backend,
            )

        raise NotImplementedError(f"Unsupported analysis domain: {self.analysis_domain}")

    #: ``(times shape, left_edges, max_grid_length)`` of the common grid of the times a subclass is about to
    #: return from ``compute_tdi_channels``, worked out before its kernels are queued; used once by
    #: :meth:`build_common_grid`.
    _common_grid_hint = None

    def find_bin_edges(
        self, times: NDArrayLike
    ) -> Tuple[NDArrayLike, NDArrayLike]:
        """
        For a given array of times, compute the edges of the bins defined by the data time step that contain the times. This is used to determine the time segments for the STFT or the frequency bins for the FD transformation.

        Args:
            times (Array): Array of times. Shape: (num_times,) or (num_bin, num_times).

        Returns:
            Tuple of (left_edges, grid_length) where left_edges are the edges of the bins containing the times, and grid_length is the number of bins spanned by the times.
        """
        times = self.xp.atleast_2d(times)
        if times.shape[-1] == 0:
            # no sample inside the data (the sources end before data_t0): the first segment, with nothing in it
            times = self.xp.full((times.shape[0], 1), self.data_t0, dtype=float)

        start_times = times[:, 0]
        end_times = times[:, -1]

        if self.analysis_domain == "STFT":
            # Segment of the first and last stamp, counted in samples from data_t0 (the stamps sit on the
            # data grid) and clipped to the data's segments. A source that starts before data_t0, by whole
            # samples (a batch is cut at the earliest start of its rows) or by the last bit of a float,
            # belongs to the first segment: build_common_grid drops its samples before that edge. Comparing
            # the float stamps with the segment edges instead gives index -1 there, i.e. the last segment.
            stft_t_arr = self.stft_t_arr
            last_segment = stft_t_arr.shape[0] - 1

            def segment_of(stamps):
                samples = self.xp.rint((stamps - self.data_t0) / self.dt).astype(int)
                return self.xp.clip(samples // self.nperseg, 0, last_segment)

            left_segments = segment_of(start_times)
            right_segments = segment_of(end_times)
            left_edges = stft_t_arr[left_segments]
            grid_length = (right_segments - left_segments + 1) * self.nperseg
            
        elif self.analysis_domain == "FD":
            left_edges = self.xp.full(shape=start_times.shape, fill_value=self.data_t0)
            grid_length = self.xp.full(shape=start_times.shape, fill_value=self.domain_settings.N)

        else:
            raise NotImplementedError(
                f"The raw-array path (__call__ / build_common_grid) supports "
                f"FD and STFT only; for {self.analysis_domain} targets use "
                f"get_signals_for_residuals()."
            )

        return left_edges, grid_length

    def build_common_grid(
        self, times: NDArrayLike, channels: NDArrayLike
    ) -> Tuple[NDArrayLike, NDArrayLike]:
        """
        For a given array of times and corresponding channels, build a common grid for all sources based on the analysis domain (STFT or FD).

        Args:
            times (Array): Array of times. Shape: (num_bin, num_times).
            channels (Array): Array of channels corresponding to the input times. Shape: (num_bin, num_channels, num_times).
        Returns:
            Tuple of (left_edges, padded_signals) where left_edges are the edges of the bins containing the times, and padded_signals is the array of channels padded to the common-size grid.
        """
        if len(channels.shape) == 2:
            channels = channels[None, :, :]  # add a batch dimension
            times = times[None, :]

        # The grid a subclass found before it queued its kernels (``_common_grid_hint``), if it is of these
        # times: finding it here reads the longest grid length back from the device, which waits for those
        # kernels.
        hint, self._common_grid_hint = self._common_grid_hint, None
        if hint is not None and hint[0] == times.shape:
            _, left_edges, max_grid_length = hint
        else:
            left_edges, grid_length = self.find_bin_edges(times)
            max_grid_length = int(grid_length.max())
        num_bin = left_edges.shape[0]

        # STFT per-source safety mask: #todo not really sure we need this, will come back later
        safe_samples_per_source = None
        if self.analysis_domain == "STFT":
            NT = self.domain_settings.N // self.nperseg
            segment_dt = self.dt * self.nperseg
            t_idx = self.xp.rint(
                (left_edges - self.data_t0) / segment_dt
            ).astype(int)
            safe_samples_per_source = (
                self.xp.maximum(NT - t_idx, 0) * self.nperseg
            )[:, None, None]  # (num_bin, 1, 1) for broadcasting with grid_time_indices

        # create a common grid
        padded_signals = self.xp.zeros(
            (channels.shape[:-1] + (max_grid_length,)), dtype=channels.dtype
        )  # shape (num_bin, num_channels, max_grid_length)

        # Use rint() to guard against floating-point truncation
        grid_time_indices = self.xp.rint(
            (times[:, None, :] - left_edges[:, None, None]) / self.dt
        ).astype(int)

        # Mask off indices that would push out of bounds (just in case)
        valid = (grid_time_indices >= 0) & (grid_time_indices < max_grid_length)
        if safe_samples_per_source is not None:
            valid = valid & (grid_time_indices < safe_samples_per_source)

        batch_indices = self.xp.arange(num_bin)[:, None, None]
        channel_indices = self.xp.arange(channels.shape[1])[None, :, None]
        
        # Zero out channel values whose source time falls outside max_grid_length
        # BEFORE scattering.  valid has shape (num_bin, 1, num_times) and channels
        # has shape (num_bin, num_channels, num_times) — broadcasting works along
        # the channel axis.  This avoids a shape mismatch from applying where()
        # post-scatter on the (num_bin, num_channels, max_grid_length) output array.
        channels_to_scatter = self.xp.where(valid, channels, 0)

        # Clip indices so the scatter never writes outside the allocated array;
        # the zeroed channels above ensure those positions carry no signal.
        safe_time_indices = self.xp.clip(
            grid_time_indices, 0, max(max_grid_length - 1, 0)
        )
        if is_jax_module(self.xp):
            # JAX arrays are immutable, and the order of several writes to one index is not defined.
            # Out-of-grid samples were zeroed above and clipped onto an edge index, so adding into the
            # zero array keeps the one valid sample of every index.
            padded_signals = padded_signals.at[
                batch_indices, channel_indices, safe_time_indices
            ].add(channels_to_scatter)
        else:
            padded_signals[batch_indices, channel_indices, safe_time_indices] = channels_to_scatter

        return left_edges, padded_signals

    def _pad_td_signal(
        self,
        times: NDArrayLike,
        signals: NDArrayLike,
        align_samples: int,
        target_n: int = None,
    ) -> Tuple[NDArrayLike, NDArrayLike]:
        """Pad time-domain arrays so the start is aligned with data_t0 and reaches a target length.

        Thin delegate to the stock :func:`lisatools.domains.pad_td_signal`
        utility (kept as a method for subclass / call-site compatibility);
        see its docstring for the full semantics.
        """
        return pad_td_signal(
            times,
            signals,
            data_t0=self.data_t0,
            dt=self.dt,
            align_samples=align_samples,
            target_n=target_n,
        )

    def _td_to_output_domain(
        self,
        times_in: NDArrayLike,
        signal_in: NDArrayLike,
        output_domain: str = None,
        domain_kwargs: dict = None,
    ) -> DomainBase:
        """Transform a time-domain signal to the specified output domain. If output_domain is None, defaults to self.analysis_domain.

        Args:
            times_in: Time array of the input TDSignal.
            signal_in: Signal array of the input TDSignal.
            output_domain: Target domain ('TD', 'STFT', or 'FD'). If None, defaults to self.analysis_domain.
            domain_kwargs: Extra kwargs forwarded to the domain settings constructor. If None, it will be derived from the input times and self.analysis_domain.

        Returns:
            Signal in the requested output domain.
        """
        if len(times_in.shape) > 1:
            raise NotImplementedError(
                "Multi-dimensional time arrays are not supported yet. If going through the Domain interface, treat different sources separately."
            )
        if output_domain is not None:
            output_domain = output_domain.upper()  # allow case-insensitive domain names
            use_default_domain = False
        else:
            output_domain = self.analysis_domain.upper()
            use_default_domain = True

        if times_in.shape[-1] == 0:
            # no sample of the signal is inside the data (it ends before data_t0): one zero sample at the data
            # start, which the branches below pad as any other short signal
            times_in = self.xp.asarray([self.data_t0], dtype=float)
            signal_in = self.xp.zeros(signal_in.shape[:-1] + (1,), dtype=signal_in.dtype)

        t0_here = times_in[0]
        dt_here = self.dt #float(times_in[2] - times_in[0])

        if use_default_domain and isinstance(self.output_domain_settings, WDMSettings):
            # Settings-object target (sprint rule: no domain strings). Place
            # the signal on the full data grid, then run the canonical
            # lisatools transform chain (TDSignal -> FFT -> WDM).
            full_grid = TDSettings(
                N=self.domain_settings.N,
                dt=dt_here,
                t0=self.data_t0,
                force_backend=self.force_backend,
            )
            padded_td_signal = place_td_signal_on_grid(
                signal_in, full_grid, times=times_in
            )
            # Same treatment as the data side: full-length Tukey window
            # (alpha = 0 -> rectangular, skip the multiply).
            window = (
                tukey(full_grid.N, alpha=self.tukey_alpha, xp=self.xp)
                if self.tukey_alpha
                else None
            )
            return padded_td_signal.transform(self.output_domain_settings, window=window)

        if output_domain == "TD":
            return TDSignal(
                arr=signal_in,
                settings=TDSettings(
                    t0=t0_here, dt=dt_here, N=times_in.shape[-1], force_backend=self.force_backend
                ),
            )

        elif output_domain == "STFT":
            nperseg = (
                self.nperseg if use_default_domain else round(domain_kwargs["big_dt"] / dt_here)
            )

            # We must right-pad to a multiple of nperseg, otherwise the STFT
            # framing (NT = N // nperseg) will silently truncate the end of the
            # signal (which often contains the merger!)

            n_to_data_t0 = round(float((t0_here - self.data_t0) / dt_here))
            n_left = n_to_data_t0 % nperseg
            current_padded_len = times_in.shape[-1] + n_left
            target_n = current_padded_len + (nperseg - (current_padded_len % nperseg)) % nperseg

            padded_times, padded_signal = self._pad_td_signal(
                times_in, signal_in, align_samples=nperseg, target_n=target_n
            )

            if use_default_domain:
                out_settings = self.get_output_settings(padded_times)
            else:
                out_settings = get_stft_settings(
                    padded_times, **{"dt": dt_here, **domain_kwargs}, force_backend=self.force_backend
                )

            nperseg = out_settings.get_nperseg(dt_here)
            window = tukey(nperseg, alpha=self.tukey_alpha, xp=self.xp)

        elif output_domain == "FD":
            # Pad to full data length FIRST, then window at that length.
            # This matches the data-side processing (tukey(N_data) → FFT).
            if use_default_domain:
                df = 1 / self.Tobs
            else:
                df = domain_kwargs["df"]
            N_td_target = round(1 / (df * dt_here))
            padded_times, padded_signal = self._pad_td_signal(
                times_in, signal_in, align_samples=N_td_target, target_n=N_td_target
            )

            window = tukey(padded_times.shape[-1], alpha=self.tukey_alpha, xp=self.xp)
            if use_default_domain:
                out_settings = self.get_output_settings(padded_times)
            else:
                out_settings = FDSettings(**domain_kwargs, force_backend=self.force_backend)

        else:
            raise ValueError(
                f"output_domain must be either 'TD', 'STFT', or 'FD'. "
                f"'WDM' is not supported yet. Got: {output_domain}."
            )

        padded_td_signal = TDSignal(
            arr=padded_signal,
            settings=TDSettings(
                t0=padded_times[0],
                dt=dt_here,
                N=padded_times.shape[-1],
                force_backend=self.force_backend,
            ),
        )
        return padded_td_signal.transform(out_settings, window=window)

    def fft(
        self, start_times: NDArrayLike, signal_in: NDArrayLike
    ) -> Tuple[NDArrayLike, NDArrayLike]:
        """
        Transform pre-padded time domain data to the FD basis.

        Signals must be pre-padded (via build_common_grid) before calling this
        method — no inline padding is done here.

        Args:
            start_times (Array): Start time for each binary, shape `(num_binaries,)`.
                Not used in the FD transform but kept for signature consistency with `stft`.
            signal_in (Array): Time domain input signal with shape `(num_binaries, num_channels, num_times)`

        Returns:
            signal_out (Array): The transformed signal with shape `(num_binaries, num_channels, num_freqs)`
            start_freqs (Array): Starting frequencies for the likelihood calculation, shape `(num_binaries,)`
        """
        num_binaries = signal_in.shape[0]
        n = signal_in.shape[-1]
        
        outer_shape = signal_in.shape[:-1]

        window = tukey(n, alpha=self.tukey_alpha, xp=self.xp)
        # In-place windowing: avoids a (num_binaries, num_channels, N_data) copy.
        # signal_in is the padded array from build_common_grid and is not used after this call.
        signal_in *= window

        # Loop over sources instead of one batched rfft to prevent oom errors from large FFTs
        n_freqs_full = n // 2 + 1
        fft_batch_size = getattr(self, "fft_batch_size", 1)

        if is_jax_module(self.xp):
            # JAX arrays are immutable: the same chunks, joined instead of written into one array
            chunks = [
                self.xp.fft.rfft(signal_in[i:i + fft_batch_size], axis=-1) * self.dt
                for i in range(0, num_binaries, fft_batch_size)
            ]
            if len(chunks) == 1:
                signal_fd = chunks[0]
            elif chunks:
                signal_fd = self.xp.concatenate(chunks, axis=0)
            else:
                signal_fd = self.xp.zeros((*outer_shape, n_freqs_full), dtype=self.xp.complex128)
        else:
            signal_fd = self.xp.empty(
                (*outer_shape, n_freqs_full), dtype=self.xp.complex128
            )

            for i in range(0, num_binaries, fft_batch_size):
                start = i
                end = min(i + fft_batch_size, num_binaries)

                signal_fd[start:end] = self.xp.fft.rfft(signal_in[start:end], axis=-1) * self.dt

        # The frequency bounds are found on the host: they depend on n and dt alone, and a device scalar used
        # as a slice bound is read back, which waits for everything queued on the device (the response
        # kernels of this call). Same arithmetic as cupy.fft.rfftfreq, so the values are bit-identical.
        freqs = np.arange(0, n // 2 + 1, dtype=np.float64) / (n * self.dt)

        #keep = (freqs >= self.freq_min) & (freqs <= self.freq_max)

        # Find the integer indices corresponding to the frequency bounds
        start_idx = int(np.searchsorted(freqs, self.freq_min))
        end_idx = int(np.searchsorted(freqs, self.freq_max, side='right'))

        # Slicing creates a view, avoiding the copy
        signal_out = signal_fd[..., start_idx:end_idx]

        start_freqs = self.xp.full(shape=num_binaries, fill_value=float(freqs[start_idx]))

        return signal_out, start_freqs
        # signal_out = signal_fd[..., keep] #try to avoid this copy

        # start_freqs = self.xp.full(shape=num_binaries, fill_value=self.xp.min(freqs[keep]))

        # return signal_out, start_freqs

    def stft(
        self,
        start_times: NDArrayLike,
        signal_in: NDArrayLike,
    ) -> Tuple[NDArrayLike, NDArrayLike, NDArrayLike]:
        """
        Transform pre-padded time domain data to the STFT basis.

        Args:
            start_times (Array): Start time for each binary, shape `(num_binaries,)`.
            signal_in (Array): Time domain input signal with shape `(num_binaries, num_channels, num_times)`

        Returns:
            signal_out (Array): The transformed signal with shape `(num_binaries, num_channels, num_stft_times, num_freqs)`
            start_freqs (Array): Starting frequencies for the likelihood calculation, shape `(num_binaries,)`
            start_times (Array): Starting times for the likelihood calculation, shape `(num_binaries,)`
        """
        num_binaries, num_channels = signal_in.shape[:2]
        signal_in = signal_in.reshape(
            num_binaries, num_channels, -1, self.nperseg
        )  # (num_binaries, num_channels, num_segments, num_times_per_segment)

        signal_out, start_freqs = self.fft(start_times, signal_in)

        return signal_out, start_freqs, start_times

    def __call__(self, *args, **kwargs):
        """Generate the waveform and return the signal in the analysis domain.

        Sky/response parameters may be supplied either as explicit keyword
        arguments or as the last N positional arguments; ``compute_tdi_channels``
        on each subclass is responsible for peeling them off ``*args``.
        """
        self._common_grid_hint = None  # only a hint made by this call is used
        times, channels = self.compute_tdi_channels(*args, **kwargs)
        left_edges, padded = self.build_common_grid(times, channels)
        return self._to_output_backend(self.transform_to_domain(left_edges, padded))

    def get_signals_for_residuals(self, *args, output_domain: str | None = None, domain_kwargs: dict | None = None, **kwargs) -> DomainBaseArray:
        """Generate per-source domain-wrapped signals for residual operations.

        Sky/response parameters may be supplied either as explicit keyword
        arguments or as the last N positional arguments.

        Args:
            *args: Positional arguments for the waveform generation.
            **kwargs: Keyword arguments for the waveform generation.
            output_domain: Optional string specifying the target domain for the output signals. If None, defaults to the waveform's analysis domain.
            domain_kwargs: Optional dictionary of additional keyword arguments for the domain settings constructor. If None, the domain settings will be derived from the input times and the chosen output domain.
        

        Returns:
            :class:`DomainBaseArray` of per-source signals, or a single domain
            signal when ``times`` is 1-D (single-source path).
        """
        times, channels = self.compute_tdi_channels(*args, **kwargs)
        if times.ndim == 2:
            return DomainBaseArray([
                self._to_output_backend(
                    self._td_to_output_domain(times_in=times[i], signal_in=channels[i], output_domain=output_domain, domain_kwargs=domain_kwargs)
                )
                for i in range(channels.shape[0])
            ])
        return self._to_output_backend(
            self._td_to_output_domain(times_in=times, signal_in=channels, output_domain=output_domain, domain_kwargs=domain_kwargs)
        )

    def get_td_signals(
        self, *args, td_settings: TDSettings | None = None, **kwargs
    ) -> TDSignal | DomainBaseArray:
        """Per-source TDI signals in the time domain, unwindowed, on the data sampling grid.

        Args:
            *args: Waveform arguments, as for :meth:`get_signals_for_residuals`.
            td_settings: ``None`` keeps each source's own time span, clipped to the data span.
                A :class:`TDSettings` (the data grid or a sub-span of it, same ``dt``) places every
                source on that grid.
            **kwargs: Keyword arguments for the waveform generation.

        Returns:
            A :class:`TDSignal`, or a :class:`DomainBaseArray` of them for a batch.

        Raises:
            ValueError: if the sources' samples, or ``td_settings``, are not on the
                ``data_t0 + k * dt`` grid.
        """
        if td_settings is not None:
            if not np.isclose(td_settings.dt, self.dt):
                raise ValueError(f"td_settings.dt={td_settings.dt} differs from the data dt={self.dt}.")
            td_grid_offset(td_settings.t0, self.data_t0, self.dt)

        times, channels = self.compute_tdi_channels(*args, **kwargs)
        if times.ndim == 2:
            return DomainBaseArray([
                self._to_output_backend(self._td_signal_on_grid(times[i], channels[i], td_settings))
                for i in range(channels.shape[0])
            ])
        return self._to_output_backend(self._td_signal_on_grid(times, channels, td_settings))

    def _td_signal_on_grid(
        self, times: NDArrayLike, channels: NDArrayLike, td_settings: TDSettings | None
    ) -> TDSignal:
        """One source's ``(times, channels)`` as a :class:`TDSignal` on its span or on ``td_settings``."""
        data = self.domain_settings
        n = times.shape[-1]
        k0 = td_grid_offset(times[0], data.t0, data.dt)
        if td_grid_offset(times[-1], data.t0, data.dt) != k0 + n - 1:
            raise ValueError("get_td_signals needs samples uniformly spaced by the data dt.")

        if td_settings is None:
            # the source's own span, clipped to the data (no overlap: left as is; add_signal skips it)
            start, end = max(k0, 0), min(k0 + n, data.N)
            if start >= end:
                start, end = k0, k0 + n
            td_settings = TDSettings(
                N=end - start, dt=data.dt, t0=data.t0 + start * data.dt, force_backend=self.force_backend
            )
        k_out = td_grid_offset(td_settings.t0, data.t0, data.dt)

        lo, hi = max(k0, k_out), min(k0 + n, k_out + td_settings.N)
        if is_jax_module(self.xp) and lo < hi:
            # JAX arrays are immutable: the overlapping samples, zero-padded to the grid
            pad_width = [(0, 0)] * (channels.ndim - 1) + [(lo - k_out, k_out + td_settings.N - hi)]
            out = self.xp.pad(channels[..., lo - k0:hi - k0], pad_width)
        else:
            out = self.xp.zeros(channels.shape[:-1] + (td_settings.N,), dtype=channels.dtype)
            if lo < hi:
                out[..., lo - k_out:hi - k_out] = channels[..., lo - k0:hi - k0]
        return TDSignal(out, TDSettings(*td_settings.args, t0=td_settings.t0, force_backend=self.force_backend))


class TDPyResponseWaveformBase(TDWaveformBase):
    """
    Base class for a time-domain waveform that uses the `pyResponseTDI` class for the TDI response calculation.
    """

    def __init__(
        self,
        waveform_t0: float,
        data_td_settings: TDSettings,
        tdi_generation: str = "2nd generation",
        tdi_channels: str = "XYZ",
        sampling_frequency: float | None = None,
        orbits: Orbits = None,
        order: int = 35,
        tukey_alpha: float = 0.01,
        stft_dt: float = None,
        freq_min: float = 1e-5,
        freq_max: float = 1.0,
        fft_batch_size: int = 1,
        signal_duration: float = None,
        buffer_time: int = 10000,
        use_spline: bool = False,
        run_async: bool = False,
        output_domain_settings: DomainSettingsBase = None,
        output_backend: str = None,
        force_backend: str = "cpu",
    ) -> None:

        # pyResponseTDI must run at the data rate: wave_gen samples h+/hx at the data dt and
        # _apply_response pads, labels and trims in data samples. Any other rate makes the
        # kernels read the strain at the wrong rate (delays and orbit times rescaled) and puts
        # their t_buffer edge (tdi_start_ind, in response samples) off the num_buffer_ponts pad,
        # which silently zeroes the end of every signal, merger included.
        if sampling_frequency is None:
            sampling_frequency = 1.0 / data_td_settings.dt
        elif not np.isclose(sampling_frequency * data_td_settings.dt, 1.0, rtol=0.0, atol=1e-12):
            raise ValueError(
                f"sampling_frequency={sampling_frequency} must be 1 / data dt = "
                f"{1.0 / data_td_settings.dt} (or None to derive it from data_td_settings)."
            )

        super().__init__(
            waveform_t0=waveform_t0,
            data_td_settings=data_td_settings,
            tdi_generation=tdi_generation,
            tdi_channels=tdi_channels,
            sampling_frequency=sampling_frequency,
            orbits=orbits,
            tukey_alpha=tukey_alpha,
            stft_dt=stft_dt,
            freq_min=freq_min,
            freq_max=freq_max,
            fft_batch_size=fft_batch_size,
            output_domain_settings=output_domain_settings,
            output_backend=output_backend,
            force_backend=force_backend,
        )

        if signal_duration is None:
            signal_duration = self.Tobs

        num_points = int(signal_duration / self.dt)

        self.response = pyResponseTDI(
            sampling_frequency=sampling_frequency,
            num_pts=num_points,
            order=order,
            orbits=orbits,
            tdi=tdi_generation,
            tdi_chan=tdi_channels,
            use_spline=use_spline,
            force_backend=force_backend,
        )

        self.buffer_time = buffer_time
        self.run_async = run_async

    @property
    def wrapper_kwargs(self) -> dict:
        """Dictionary of waveform settings used to initialize the waveform, for reproducibility and debugging."""
        base_kwargs = super().wrapper_kwargs
        base_kwargs.update(
            {
                "order": self.response.order,
                "signal_duration": self.response.num_pts * self.dt,
                "buffer_time": self.buffer_time,
                "run_async": self.run_async,
                "use_spline": self.response.use_spline,
            }
        )
        return base_kwargs

    def wave_gen(
        self, *args, **kwargs
    ) -> Tuple[NDArrayLike, NDArrayLike, NDArrayLike]:
        """Generate the waveform for a single source.

        Returns:
            Tuple of (t_arr, h_plus, h_cross).

        """
        raise NotImplementedError("wave_gen method must be implemented in subclass.")

    def wave_gen_batch(self, *args, **kwargs) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Generate waveforms for a batch of sources.

        Subclasses that support batched waveform generation should override this
        method to return pre-masked, padded arrays. The batch loop in
        ``_call_batched`` will apply per-source masking and the TDI response.

        Returns:
            Tuple of (times_batch, h_plus_batch, h_cross_batch),
            each of shape (Nbatch, Ntimes), optionally followed by ``num_pad``
            (shape (Nbatch,)): the number of leading padding samples of each
            source (see :meth:`_apply_response`).

        """
        raise NotImplementedError(
            "wave_gen_batch is not implemented for this waveform. "
            "Batched calls require implementing wave_gen_batch in the subclass."
        )

    def _apply_response(
        self,
        t_arr: NDArrayLike,
        h_plus: NDArrayLike,
        h_cross: NDArrayLike,
        ra: float | NDArrayLike,
        dec: float | NDArrayLike,
        merger_time: float | NDArrayLike,
        num_pad: NDArrayLike | None = None,
        *,
        first_sample_index: int | NDArrayLike | None = None,
    ) -> Tuple[NDArrayLike, NDArrayLike]:
        """Apply the TDI response to a batch of sources.

        Every source's output depends only on its own parameters, never on its
        batch companions: the response edge zeroing (``buffer_time``) and the
        pre-``data_t0`` cut are applied per source, relative to that source's own
        first valid sample, so a source gives the same template alone, in a pair
        or inside any batch (up to the zero-filled extent of the shared array).

        Args:
            t_arr: Time array relative to zero, shape (Ntimes,) or (Nbatch, Ntimes).
            h_plus: Plus polarization, shape (Ntimes,) or (Nbatch, Ntimes).
            h_cross: Cross polarization, shape (Ntimes,) or (Nbatch, Ntimes).
            ra: Right ascension in radians, float or shape (Nbatch,).
            dec: Declination in radians, float or shape (Nbatch,).
            merger_time: Time of merger in seconds (relative to waveform_t0), float or shape (Nbatch,).
            num_pad: Optional number of leading padding samples per source, shape (Nbatch,).
                When sources of different lengths are stacked into a common array (see
                :meth:`PhenomTHMWaveformBase.trim_and_shift_times`), source ``b``'s own
                waveform starts at index ``num_pad[b]``. ``None`` means no padding (every
                source starts at index 0).
            first_sample_index: For a crop of an already aligned source, its first valid
                sample's signed data-grid index. This preserves the full source's
                nearest-even tie when reconstructing cropped labels introduces roundoff.

        Returns:
            Tuple of (times_batch, channels_batch) where times_batch is the time array after shifting and padding with shape (Nbatch, Ntimes), and channels_batch is the TDI response with shape (Nbatch, num_channels, num_times).
            For a scalar (single-source) call the batch axis is dropped: (Ntimes,) and (num_channels, Ntimes).
        """
        single_source = isinstance(ra, float)

        ra = self.xp.atleast_1d(ra)
        dec = self.xp.atleast_1d(dec)
        merger_time = self.xp.atleast_1d(merger_time)

        t_arr = self.xp.atleast_2d(t_arr)
        h_plus = self.xp.atleast_2d(h_plus)
        h_cross = self.xp.atleast_2d(h_cross)

        shifted_t_arr = t_arr + self.xp.asarray(merger_time)[:, None] + self.waveform_t0

        # pad with zeros by num_buffer_ponts: the same expression as the response's own
        # tdi_start_ind (int(t_buffer / response.dt)), the edge its kernels leave unfilled
        # at BOTH ends, so the right-hand unfilled samples are exactly the pad trimmed below.
        num_buffer_ponts = int(self.buffer_time / self.response.dt)

        pad_idx_right = self.xp.arange(1, num_buffer_ponts + 1)[None, :]
        # pad_idx_left = self.xp.arange(num_buffer_ponts, 0, -1)[None, :]

        shifted_t_arr = self.xp.concatenate(
            [
                #shifted_t_arr[:, 0:1] - self.dt * pad_idx_left,
                shifted_t_arr,
                shifted_t_arr[:, -1:] + self.dt * pad_idx_right,
            ],
            axis=-1,
        )

        # condition the signal with a small taper at the start to mitigate edge effects in the response
        # num_orig_pts = h_plus.shape[-1]
        
        # alpha = (self.tdi_buffer_time / self.dt) / num_orig_pts #todo check if this works with the new polarization padding!! 
        # window_orig = tukey(num_orig_pts, alpha=alpha, xp=self.xp)
        # window_orig[num_orig_pts//2:] = 1.0  # Only taper the start!

        # h_plus = h_plus * window_orig[None, :]
        # h_cross = h_cross * window_orig[None, :]

        # Pad zeros after the original signal to provide a buffer. There the signal is zero anyways
        h_plus = self.xp.pad(h_plus, ((0, 0), (0, num_buffer_ponts)), mode="constant", constant_values=0.0)
        h_cross = self.xp.pad(h_cross, ((0, 0), (0, num_buffer_ponts)), mode="constant", constant_values=0.0)

        num_pts = shifted_t_arr.shape[-1]
        self.response.num_pts = num_pts

        strain = h_plus + 1j * h_cross

        # Diagnostic + safety guard: the response CUDA kernel reads
        # input_in[batch_ind * num_inputs + jj] where `jj` derives from
        # delays computed via orbits.get_pos(t, ...). If `shifted_t_arr[:, 0]`
        # is outside the orbit time range (or contains NaN/Inf), the
        # extrapolated orbit positions yield huge delays → out-of-bounds
        # read → `cudaErrorIllegalAddress` at LISAResponse.cu:758.
        # _data_time_check only guards the upper bound; we add a symmetric
        # check here and log per-source diagnostics so the offending source
        # is identified at the Python level before the kernel ever fires.
        # The orbit extrema are constant per instance — cache them so the
        # always-on range check costs only the endpoint reductions of
        # shifted_t_arr. The full-array NaN/Inf scans are DEBUG_MODE-only.
        _extrema = getattr(self, "_orbit_t_extrema", None)
        if _extrema is None:
            try:
                _extrema = (
                    float(self.response.response_orbits.sc_t_base.min()),
                    float(self.response.response_orbits.sc_t_base.max()),
                    float(self.response.response_orbits.ltt_t.min()),
                    float(self.response.response_orbits.ltt_t.max()),
                )
            except Exception:
                _extrema = (None, None, None, None)
            self._orbit_t_extrema = _extrema
        _orbit_t_min, _orbit_t_max, _ltt_t_min, _ltt_t_max = _extrema

        if DEBUG_MODE:
            _t0_arr = shifted_t_arr[:, 0]
            _t_last_arr = shifted_t_arr[:, -1]
            _t0_min = float(_t0_arr.min())
            _t0_max = float(_t0_arr.max())
            _t_last_min = float(_t_last_arr.min())
            _t_last_max = float(_t_last_arr.max())
            
            _has_nan = bool(
                self.xp.isnan(strain).any() or self.xp.isnan(shifted_t_arr).any()
            )
            _has_inf = bool(
                self.xp.isinf(strain).any() or self.xp.isinf(shifted_t_arr).any()
            )

            if _has_nan or _has_inf:
                logger.debug(
                "_apply_response: batch=%d num_pts=%d t0=[%.6e, %.6e] t_last=[%.6e, %.6e] "
                "orbit_sc_t=[%s, %s] orbit_ltt_t=[%s, %s] merger_time=%s nan=%s inf=%s",
                int(shifted_t_arr.shape[0]), num_pts, _t0_min, _t0_max, _t_last_min, _t_last_max,
                f"{_orbit_t_min:.6e}" if _orbit_t_min is not None else "?",
                f"{_orbit_t_max:.6e}" if _orbit_t_max is not None else "?",
                f"{_ltt_t_min:.6e}" if _ltt_t_min is not None else "?",
                f"{_ltt_t_max:.6e}" if _ltt_t_max is not None else "?",
                merger_time.tolist() if hasattr(merger_time, "tolist") else merger_time,
                _has_nan, _has_inf,
            )

                raise ValueError(
                    f"_apply_response: NaN/Inf detected before response kernel "
                    f"(nan={_has_nan}, inf={_has_inf}, merger_time={merger_time}, t0=[{_t0_min}, {_t0_max}])."
                )

            if _orbit_t_min is not None and (
                _t0_min < _orbit_t_min or _t_last_max > _orbit_t_max
            ):
                raise ValueError(
                    f"_apply_response: requested time window [{_t0_min:.6e}, {_t_last_max:.6e}] "
                    f"falls outside orbit sc_t range [{_orbit_t_min:.6e}, {_orbit_t_max:.6e}]. "
                    f"This would cause the response CUDA kernel to read out-of-bounds. "
                    f"merger_time={merger_time}, t_arr[0]={float(t_arr[:, 0].min()):.6e}."
                )

        # Sub-dt grid alignment: the response builds an internal time array
        #     t_arr = arange(N) * dt + (t0 + t0_shift_to_data)
        # If shifted_t_arr[:, 0] is not on the data grid (data_t0 + k*dt),
        # h+/hx is sampled on a sub-dt-shifted grid and the resulting TDI
        # template is misaligned with the data — a O(1e-3) mismatch even when
        # all parameters are correct.  Compute t0_shift_to_data per source so
        # the response evaluates on the data grid (modulo integer offsets).
        # At a half-sample tie, rint selects the even grid index. Left padding
        # of odd length flips that parity, so choose the shift on the same
        # first physical sample that this source would present on its own.
        batch_size = shifted_t_arr.shape[0]
        if num_pad is None:
            first_valid = self.xp.zeros(batch_size, dtype=int)
            physical_start = shifted_t_arr[:, 0]
        else:
            first_valid = self.xp.asarray(num_pad, dtype=int).reshape(batch_size)
            physical_start = shifted_t_arr[self.xp.arange(batch_size), first_valid]
        delta = self.data_t0 - physical_start
        if first_sample_index is None:
            t0_shift_to_data = delta - self.xp.rint(delta / self.dt) * self.dt
        else:
            t0_shift_to_data = delta + self.xp.asarray(first_sample_index) * self.dt

        first_label = shifted_t_arr[:, 0] + t0_shift_to_data
        start_inds = self.xp.maximum(
            0, self.xp.rint((self.data_t0 - first_label) / self.dt).astype(int)
        )
        # Per-source leading-sample trim collapsed to ONE shared cut. Use the MIN
        # across sources, not the max: the max over-trims every source whose own
        # start_ind is smaller, silently discarding valid in-window signal from
        # later-starting sources in a heterogeneous batch. The min drops only
        # samples that are before data_t0 for *every* source; any per-source
        # remainder before data_t0 is zeroed below (as the single-source trim
        # would have removed it). For a single source min == max.
        start_ind = int(start_inds.min())

        # The common grid of the times returned below, found here, before the response kernels are queued:
        # afterwards the read-back of its longest length would wait for them (see build_common_grid). The
        # first and last returned labels are shifted_t_arr[:, start_ind] and the last one before the buffer.
        # No hint when nothing is returned (every source ends before data_t0): there is no first label, and
        # build_common_grid finds the grid of the empty times itself.
        n_times_out = shifted_t_arr.shape[1] - num_buffer_ponts - start_ind
        if self.analysis_domain in ("STFT", "FD") and n_times_out > 0:
            end_labels = self.xp.stack(
                (shifted_t_arr[:, start_ind], shifted_t_arr[:, -num_buffer_ponts - 1]), axis=1
            ) + t0_shift_to_data[:, None]
            left_edges_hint, grid_length_hint = self.find_bin_edges(end_labels)
            # 2-D shape: build_common_grid adds the batch axis of a single source before it compares
            times_shape = (shifted_t_arr.shape[0], n_times_out)
            self._common_grid_hint = (times_shape, left_edges_hint, int(grid_length_hint.max()))

        # pyResponseTDI's batched API (array lam/beta/t0 + run_async +
        # t0_shift_to_data) is fully implemented — call it directly.
        self.response.get_projections(
            strain, lam=ra, beta=dec, t0=shifted_t_arr[:, 0],
            t_buffer=self.buffer_time, run_async=self.run_async,
            t0_shift_to_data=t0_shift_to_data,
        )

        # get_tdi_delays returns one entry per channel, each (Ntimes,) for a batch
        # of one and (Nbatch, Ntimes) otherwise. Normalise to (Nbatch, num_channels,
        # Ntimes) so a batch of size 1 goes through exactly the same path as B > 1.
        tdis = self.xp.array(self.response.get_tdi_delays(run_async=self.run_async))
        if tdis.ndim == 2:
            tdis = tdis[None, :, :]
        else:
            tdis = tdis.transpose(1, 0, 2)

        tdis = tdis[..., :-num_buffer_ponts]  # remove the right-padded points
        shifted_t_arr = shifted_t_arr[:, :-num_buffer_ponts]

        # Apply the sub-dt shift to the time labels so they describe what the
        # response actually evaluated (arange*dt + t0_arr + t0_shift_to_data).
        # After this, shifted_t_arr[:, 0] == data_t0 - n*dt exactly (n integer),
        # i.e. the labels already sit on the data grid.
        shifted_t_arr += t0_shift_to_data[:, None]

        # NB: a post-hoc `(data_t0 - shifted_t_arr[:, 0]) % dt` re-alignment used
        # to live here. It was redundant (the line above already lands the labels
        # on the data grid) AND unsafe: numpy's `%` is discontinuous at multiples
        # of dt, so a tiny *negative* float residual maps to ~dt instead of ~0 and
        # shifts the whole template by a full sample vs. the data (a silent
        # e^{-i 2*pi f dt} phase ramp in FD; fired ~1% of evaluations when data_t0
        # is off-grid). The rint() below already absorbs the sub-ULP residual, so
        # the modulo step is dropped entirely.

        # Per-source edge zeroing. The response kernels only fill output samples
        # >= tdi_start_ind (= num_buffer_ponts) of the shared array: earlier samples
        # would need delayed/interpolated strain from before the start of the input
        # array. That garbage region is batch-common, but each source's own waveform
        # starts at its own first valid sample ``num_pad[b]``. Zero the first
        # ``buffer_time`` *of each source's own waveform* (plus its leading padding),
        # and everything before data_t0 for that source (what the single-source trim
        # removes), so the output never depends on the batch companions' lengths.
        n_out = tdis.shape[-1]
        zero_until = self.xp.maximum(first_valid + num_buffer_ponts, start_inds)
        keep = self.xp.arange(n_out)[None, :] >= zero_until[:, None]  # (Nbatch, Ntimes)
        # In place: ``tdis`` is a view of the fresh array built from the response
        # output above (output buffers are zero-initialised, so no NaN * 0).
        tdis *= keep[:, None, :]

        if start_ind > 0:
            shifted_t_arr = shifted_t_arr[:, start_ind:]
            tdis = tdis[..., start_ind:]

        # scalar (single-source) call: drop the batch axis -> (Ntimes,), (num_channels, Ntimes)
        if single_source:
            shifted_t_arr = shifted_t_arr[0]
            tdis = tdis[0]

        # if _saved_device is not None and _saved_device != _response_device_id:
        #     self.xp.cuda.runtime.setDevice(_saved_device)

        return shifted_t_arr, tdis

    def _call_single(
        self,
        *args,
        ra: float,
        dec: float,
        merger_time: float,
        **kwargs,
    ) -> Tuple[NDArrayLike, NDArrayLike]:
        """Handle single-source waveform generation and return a Tuple of times and channels."""

        t_arr, h_plus, h_cross = self.wave_gen(*args, ra, dec, merger_time, **kwargs)

        times, channels = self._apply_response(t_arr, h_plus, h_cross, ra, dec, merger_time)

        return times, channels

    def _call_batched(
        self,
        *args,
        ra: NDArrayLike,
        dec: NDArrayLike,
        merger_time: NDArrayLike,
        **kwargs,
    ) -> Tuple[NDArrayLike, NDArrayLike]:
        """Handle batched waveform generation and return a Tuple of times and channels.

        Loops over the batch dimension for the TDI response (which does not support
        batching natively), then optionally projects all signals onto a common STFT
        grid when ``self.force_uniform_stft`` is True.
        """
        # wave_gen_batch returns (times, h_plus, h_cross) or, when the sources were
        # left-padded to a common length, (times, h_plus, h_cross, num_pad).
        times_batch, hplus_batch, hcross_batch, *rest = self.wave_gen_batch(*args, ra, dec, merger_time, **kwargs)
        num_pad = rest[0] if rest else None

        return self._apply_response(
            times_batch, hplus_batch, hcross_batch, ra, dec, merger_time, num_pad=num_pad
        )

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
            merger_time: Time of merger in seconds.  Same shape as ``ra``.
            **kwargs: Keyword arguments for the wave_gen / wave_gen_batch method.

        Returns:
            Tuple of (times, channels) where `times` is the time array after shifting and padding, and `channels` are the TDI variables with shape (num_channels, num_times) for single source or (num_bin, num_channels, num_times) for batch.
        """
        if ra is None or dec is None or merger_time is None:
            *args, ra, dec, merger_time = args

        if np.ndim(ra) >= 1:
            return self._call_batched(*args, ra=ra, dec=dec, merger_time=merger_time, **kwargs)
        return self._call_single(*args, ra=ra, dec=dec, merger_time=merger_time, **kwargs)



@dataclass
class OnFlyTracks:
    """Per-mode TDI tracks of :meth:`TDTDIOnFlyWaveformBase.build_tdi_tracks`, before the dense
    evaluation.

    One row per sub-source, row ``b * num_modes + m`` for mode ``m`` of binary ``b``; ``N``
    response nodes, ``n`` mode samples. Times are absolute, in the detector frame.

    A batch whose binaries differ in their numbers of samples or buffer lengths is built in
    ``parts``, each a batch of binaries that share them. The joined arrays then fill a shorter row
    at its start by repeating its first entry, and ``output`` holds the node values only: its
    splines are those of the parts.
    """

    # x (num_sub, N'); tdi_amp, tdi_phase (num_sub, nch, N'); phase_ref (num_sub, N');
    # N' = N + 2 with the STFT zero anchors, else N
    output: TDTDIOutput
    num_binaries: int
    num_modes: int
    eval_times: Any  # (num_sub, N) response nodes, before the STFT zero anchors
    mode_times: Any  # (num_sub, n) times of the mode samples (input times + delay)
    mode_amplitudes: Any  # (num_sub, n) processed mode amplitudes at mode_times
    inside: Any = None  # (num_sub, N) bool, only with caller nodes: the node was not clipped
    parts: Any = None  # [(rows, OnFlyTracks)] of a batch built in parts (host int rows), else None

    def set_sample_support(self, support):
        """Set inclusive detector-time bounds per sub-source, including ragged parts."""
        self.output.sample_support = support
        if self.inside is not None:
            self.inside &= self.output.in_sample_support(self.eval_times)
        for rows, part in self.parts or ():
            part.set_sample_support(support[rows])


class TDTDIOnFlyWaveformBase(TDWaveformBase):
    """
    Base class for a time domain waveform that computes the LISA response with the "tdi on the fly" method.

    Args:
        waveform_t0: Initial time for the waveform in seconds. It will be added to the sampled merger time to get the absolute time for the waveform generation.
        dt: float,
        Tobs: float,
        data_t0: float = None,
        tukey_alpha: float = 0.01,
        force_backend: str = "cpu",
        response_epoch: Origin of the delayed-response clock. ``None`` (default): the ordinary
            absolute clock. A finite float: one fixed absolute time in seconds near the
            observation, for all parameter rows. ``"merger_day"``: each parameter row's own day
            boundary nearest its merger, ``rint((waveform_t0 + merger_time) / 86400) * 86400``;
            the rows of a batch are grouped by origin, one response call per distinct origin.
            Delayed mode and orbit evaluations subtract the origin. Detector output labels and
            support use the observation clock.
        node_grid: ``None`` (default) runs the response at the input times. Else a callable
            ``node_grid(times (n,), frequencies (S, n), amplitudes (S, n)) -> (K,)`` returning a
            binary's response nodes, increasing, from ``times[0]`` to ``times[-1]``, K >= 4, from
            the host times of its samples and the frequencies and amplitude magnitudes of its S
            modes (e.g. :func:`lisatools.reftemplate.marching.marching_node_grid`). A grid can
            implement ``select_times(times, *, xp)`` to select nodes from the binary's times
            directly on the waveform backend.
    """

    def __init__(
        self,
        waveform_t0: float,
        data_td_settings: TDSettings,
        tdi_generation: str = "2nd generation",
        tdi_channels: str = "XYZ",
        sampling_frequency: float | None = None,
        orbits: Orbits = None,
        tukey_alpha: float = 0.01,
        stft_dt: float = None,
        freq_min: float = 0.0,
        freq_max: float = 1.0,
        fft_batch_size: int = 1,
        zero_inclination: bool = False,
        output_domain_settings: DomainSettingsBase = None,
        output_backend: str = None,
        force_backend: str = "cpu",
        node_grid: Callable | None = None,
        response_epoch: float | str | None = None,
    ) -> None:

        if tdi_channels != "XYZ":
            raise NotImplementedError(
                "Only XYZ channels are supported for TDI on-the-fly waveforms for now."
            )

        # The on-the-fly kernel evaluates the response at the evaluation times themselves and
        # never reads this rate (TDTDIonTheFly overrides its dt from them). It is pinned to the
        # data rate anyway, as in TDPyResponseWaveformBase, so the two wrappers accept the same
        # settings and wrapper_kwargs never records a rate the data do not have.
        if sampling_frequency is None:
            sampling_frequency = 1.0 / data_td_settings.dt
        elif not np.isclose(sampling_frequency * data_td_settings.dt, 1.0, rtol=0.0, atol=1e-12):
            raise ValueError(
                f"sampling_frequency={sampling_frequency} must be 1 / data dt = "
                f"{1.0 / data_td_settings.dt} (or None to derive it from data_td_settings)."
            )

        super().__init__(
            waveform_t0=waveform_t0,
            data_td_settings=data_td_settings,
            tdi_generation=tdi_generation,
            tdi_channels=tdi_channels,
            sampling_frequency=sampling_frequency,
            orbits=orbits,
            tukey_alpha=tukey_alpha,
            stft_dt=stft_dt,
            freq_min=freq_min,
            freq_max=freq_max,
            fft_batch_size=fft_batch_size,
            output_domain_settings=output_domain_settings,
            output_backend=output_backend,
            force_backend=force_backend,
        )

        self.zero_inclination = zero_inclination
        self.node_grid = node_grid
        self._response_epoch = epoch_setting(response_epoch)

    @property
    def response_epoch(self):
        """Origin setting of the delayed-response clock: ``"merger_day"``, a fixed origin in
        absolute seconds or ``None`` (the ordinary clock)."""
        return getattr(self, "_response_epoch", None)

    def with_response_epoch(self, setting):
        """A shallow copy with the ``response_epoch`` ``setting``; everything else is shared."""
        waveform = copy(self)
        waveform._response_epoch = epoch_setting(setting)
        return waveform

    def _response_origins(self, merger_time, rows: int) -> np.ndarray | None:
        """Host origins ``(rows,)`` of the delayed-response clock, one per binary, from each
        binary's own ``merger_time``; ``None`` on the ordinary clock."""
        setting = self.response_epoch
        if setting is None:
            return None
        if setting == MERGER_DAY:
            return np.broadcast_to(merger_day_origin(self.waveform_t0, merger_time), (rows,))
        return np.full(rows, setting)

    @property
    def wrapper_kwargs(self):
        """Dictionary of waveform settings used to initialize the waveform, for reproducibility and debugging."""
        base_kwargs = super().wrapper_kwargs
        base_kwargs.update(
            {
                "zero_inclination": self.zero_inclination,
                "node_grid": self.node_grid,
            }
        )
        return base_kwargs

    @property
    def max_length(self) -> int:
        """
        Legacy cap on the number of evaluation times, no longer applied by this base class.

        The spline-TDI kernels place their per-sample scratch (``21 * N`` bytes per block) in
        tiers: default dynamic shared memory, opt-in shared memory, then per-block global memory
        (``spline_tdi_prepare_scratch``), so one call takes an evaluation grid of any length and
        :meth:`get_evaluation_times` keeps the whole signal.
        """
        return 2_000

    def get_amp_phase(
        self,
        *args,
        **kwargs,
    ) -> Tuple[NDArrayLike, NDArrayLike, NDArrayLike]:
        """
        Generate amplitude and phase arrays for each mode of a batch of sources.
        Returns also the time array.

        The rows of a batch end together: a source with fewer samples than the longest starts by
        repeating its first time. Those entries are not samples, and the response ignores them.

        Returns:
            Tuple of (t_arr, amp, phase).

        """
        raise NotImplementedError("amp_phase_gen method must be implemented in subclass.")

    def process_amp_phase(
        self, amp: NDArrayLike, phase: NDArrayLike
    ) -> Tuple[NDArrayLike, NDArrayLike]:
        """
        Process the amplitude and phase arrays to be fed to the TDI on-the-fly response generator.

        Parameters
        ----------
        amp: Amplitude array of shape (Nbatch, num_modes, num_times).
        phase: Phase array of shape (Nbatch, num_modes, num_times).

        Returns
        -------
        Tuple of (processed_amp, processed_phase).
        """

        raise NotImplementedError("process_amp_phase method must be implemented in subclass.")

    def stack_parameter(self, param: np.ndarray, num_modes: int) -> NDArrayLike:
        """
        Stack a parameter array for use in the TDI on-the-fly response generator.
        Given a parameter array of shape (Nbatch,), stack it to shape (Nbatch * num_modes,) by repeating each entry num_modes times. This is needed to match the expected input shape for the TDI on-the-fly response generator when using multiple modes per source.
        """
        param = self.xp.asarray(param)
        return self.xp.repeat(param, num_modes)

    def get_tdi_buffers(
        self, delta_t: NDArrayLike, buffer_time: float | NDArrayLike | None = None
    ) -> Tuple[np.ndarray, np.ndarray, NDArrayLike, NDArrayLike]:
        """
        Get the number of buffer points to add at the beginning and end of each row of a time
        array, from the TDI buffer time and the row's own first and last time steps.

        The point counts are rounded up, so the buffers span at least ``buffer_time`` on each side.

        Args:
            delta_t (Array): Array of time steps between consecutive time points, shape (num_binaries * num_modes, num_times - 1).
            buffer_time: Time each buffer must span, in seconds: a scalar or one per row.
                Defaults to ``tdi_buffer_time``.
        Returns:
            Tuple of (start_buffer, end_buffer, left_dt, right_dt), one entry per row: point
            counts (host ints) and time steps.
        """
        if buffer_time is None:
            buffer_time = self.tdi_buffer_time

        left_dt = delta_t[:, 0]
        right_dt = delta_t[:, -1]

        start_buffer = np.maximum(np.ceil(asnumpy(buffer_time / left_dt)).astype(int), 1)
        end_buffer = np.maximum(np.ceil(asnumpy(buffer_time / right_dt)).astype(int), 1)

        return start_buffer, end_buffer, left_dt, right_dt

    def pad(
        self,
        input_times: NDArrayLike,
        input_amplitudes: NDArrayLike,
        input_phases: NDArrayLike,
        buffer_time: float | None = None,
    ) -> Tuple[NDArrayLike, NDArrayLike, NDArrayLike]:
        """
        Extend the amplitude/phase input by ``buffer_time`` (default ``tdi_buffer_time``) on both
        sides, so the response can read the waveform at every delay it needs for any evaluation
        time inside the generated span.

        Outside the generated span there is no signal: the amplitude is padded with zeros (as the
        reference pads h+/hx) and the phase continues linearly with the edge slope, so the phase
        spline has no kink at the edges.

        Each row is padded with its own edge steps and ``buffer_time`` (:meth:`get_tdi_buffers`),
        so its pad does not depend on the other rows; rows padded together must therefore need
        the same numbers of pad points.

        Args:
            input_times (Array): input time array, shape (num_binaries * num_modes, num_times)
            input_amplitudes (Array): input amplitude array, shape (num_binaries * num_modes, num_times)
            input_phases (Array): input phase array, shape (num_binaries * num_modes, num_times)
            buffer_time: Time each pad must span, in seconds: a scalar or one per row. Defaults
                to ``tdi_buffer_time``.

        Returns:
            Padded time, amplitude and phase arrays with shape (num_binaries * num_modes, num_times + 2 * buffer_length).

        Raises:
            ValueError: if the rows need different numbers of pad points.
        """
        delta_t = self.xp.diff(input_times, axis=-1)

        pad_left, pad_right, left_dt, right_dt = self.get_tdi_buffers(delta_t, buffer_time)
        if np.ptp(pad_left) or np.ptp(pad_right):
            raise ValueError(
                "The rows need different numbers of pad points (their edge steps or buffer times "
                "differ): pad them separately."
            )
        pad_length_left, pad_length_right = int(pad_left[0]), int(pad_right[0])

        padded_times = self.xp.concatenate(
            [
                input_times[:, 0:1] - self.xp.arange(pad_length_left, 0, -1) * left_dt[:, None],
                input_times,
                input_times[:, -1:] + self.xp.arange(1, pad_length_right + 1) * right_dt[:, None],
            ],
            axis=-1,
        )

        padded_amplitudes = self.xp.pad(
            input_amplitudes, ((0, 0), (pad_length_left, pad_length_right)), mode="constant"
        )
        slope_left = (input_phases[:, 1:2] - input_phases[:, 0:1]) / delta_t[:, 0:1]
        slope_right = (input_phases[:, -1:] - input_phases[:, -2:-1]) / delta_t[:, -1:]
        padded_phases = self.xp.concatenate(
            [
                input_phases[:, 0:1] + slope_left * (padded_times[:, :pad_length_left] - input_times[:, 0:1]),
                input_phases,
                input_phases[:, -1:]
                + slope_right * (padded_times[:, padded_times.shape[-1] - pad_length_right :] - input_times[:, -1:]),
            ],
            axis=-1,
        )

        return padded_times, padded_amplitudes, padded_phases

    def get_evaluation_times(
        self,
        input_times: NDArrayLike,
        input_amplitudes: NDArrayLike = None,
        input_phases: NDArrayLike = None,
    ) -> NDArrayLike:
        """
        Get the time array on which to evaluate the TDI on-the-fly response: the input times
        themselves, or with a ``node_grid`` its grid on one binary's modes.

        The grid covers the whole generated span (SSB frame); :meth:`compute_tdi_channels` then
        shifts it into the detector frame (:meth:`detector_frame_delay`) and pads the input so
        every delayed read stays inside the input splines. Its length is not bounded:
        the kernel's tiered scratch takes any number of evaluation times.

        Args:
            input_times (Array): times used for amp/phase generation, shape (num_rows, num_times);
                with a ``node_grid`` the rows of one binary (its modes, which share their times).
            input_amplitudes, input_phases (Array): the modes at ``input_times``, same shape;
                needed by grids that use mode frequencies and magnitudes.

        Returns:
            evaluation times of shape (num_rows, num_eval_times).

        Raises:
            ValueError: if the ``node_grid``'s nodes are fewer than 4 (the output splines need 4
                knots), not increasing, or do not start and end at the first and last sample.
        """
        if self.node_grid is None:
            return input_times
        select_times = getattr(self.node_grid, "select_times", None)
        if callable(select_times):
            xp = self.xp
            times = xp.asarray(input_times[0])
            nodes = xp.asarray(select_times(times, xp=xp), dtype=float)
        else:
            xp = np
            times = asnumpy(input_times[0])
            frequencies = np.abs(np.gradient(asnumpy(input_phases), times, axis=-1)) / (2 * np.pi)
            amplitudes = np.abs(asnumpy(input_amplitudes))
            nodes = np.asarray(self.node_grid(times, frequencies, amplitudes), dtype=float)
        if nodes.ndim != 1 or nodes.size < 4:
            raise ValueError(f"node_grid must return K >= 4 increasing nodes, got {nodes.shape}.")
        covers_span = nodes is times or ((nodes[0] == times[0]) & (nodes[-1] == times[-1]))
        if not (xp.all(nodes[1:] > nodes[:-1]) & covers_span):
            raise ValueError(
                f"node_grid must return increasing nodes from times[0] = {times[0]!r} to "
                f"times[-1] = {times[-1]!r}, got endpoints {nodes[0]!r} and {nodes[-1]!r}."
            )
        if callable(select_times):
            return xp.broadcast_to(nodes, (input_times.shape[0], nodes.size))
        return self.xp.asarray(np.repeat(nodes[None], input_times.shape[0], axis=0))

    def detector_frame_delay(
        self, ra: NDArrayLike, dec: NDArrayLike, merger_time: NDArrayLike
    ) -> NDArrayLike:
        """SSB-to-spacecraft-1 arrival delay ``k . x_1(t_merger) / c`` of each source, in seconds.

        Uses the same propagation vector as the on-the-fly response
        (``LISATDIonTheFly::get_sky_vectors``, sky in the orbits frame): a plane wave reaches
        spacecraft 1 at detector time ``t`` with the SSB-frame phase of ``t - k . x_1 / c``.

        Args:
            ra: Right ascension (orbits-frame longitude), shape (Nbatch,).
            dec: Declination (orbits-frame latitude), shape (Nbatch,).
            merger_time: Merger time relative to ``waveform_t0``, shape (Nbatch,).

        Returns:
            Delay per source, shape (Nbatch,), on ``self.xp``.
        """

        def host(a):
            return np.atleast_1d(np.asarray(a.get() if hasattr(a, "get") else a, dtype=np.float64))

        ra, dec = host(ra), host(dec)
        t_merger = host(merger_time) + self.waveform_t0
        x1 = self.orbits.get_pos(self.orbits.xp.asarray(t_merger), 1)
        x1 = host(x1).reshape(-1, 3)
        k = -np.stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)], axis=-1)
        return self.xp.asarray(np.sum(k * x1, axis=-1) / C_SI)

    def get_dense_times(self, eval_times: NDArrayLike) -> NDArrayLike:
        """
        Get a dense time array on which to evaluate the TDI on-the-fly response. This can be used to ensure that the output response is sampled on a regular grid, even if the input amplitude and phase arrays are sampled irregularly.
        """

        t0 = self.data_t0
        dt = self.dt
        segment_dt = self.nperseg * dt if self.analysis_domain == "STFT" else dt

        # Use floor to ensure we don't truncate the start of the evaluation times,
        # which is crucial for not cutting off SNR in STFT block segmentations.
        start_times = t0 + self.xp.floor((eval_times[:, 0] - t0) / segment_dt) * segment_dt

        max_duration = self.xp.max(eval_times[:, -1] - start_times)
        num_times = int(self.xp.ceil(max_duration / self.dt)) + 1

        if self.analysis_domain == "STFT":
            # make sure num_times is a multiple of nperseg for the STFT case
            num_times = int(np.ceil(num_times / self.nperseg) * self.nperseg)

        if getattr(self, "_canonical_sample_clock", False):
            # A local segment origin plus a second floating-point offset can
            # miss an inclusive detector-grid endpoint by one ulp.
            start_index = self.xp.rint((start_times - t0) / dt).astype(self.xp.int64)
            return t0 + (start_index[:, None] + self.xp.arange(num_times)) * dt
        return start_times[:, None] + self.xp.arange(num_times)[None, :] * self.dt

    def compute_tdi_channels(
        self,
        *args,
        inclination: NDArrayLike = None,
        psi: NDArrayLike = None,
        ra: NDArrayLike = None,
        dec: NDArrayLike = None,
        merger_time: NDArrayLike = None,
        **kwargs,
    ) -> Tuple[NDArrayLike, NDArrayLike]:
        """
        Generate the on-the-fly response for a batch of sources, and return the computed TDI channels.

        Args:
            *args: positional arguments for the amplitude and phase generation method.
            inclination (Array): Inclination angles for the sources, shape (Nbatch,). If `self.zero_inclination`, this will be set to zero when passed to the response to avoid double-counting the spherical harmonic contribution.
            psi (Array): Polarization angles for the sources, shape (Nbatch,).
            ra (Array): Right ascension for the sources, shape (Nbatch,).
            dec (Array): Declination for the sources, shape (Nbatch,).
            merger_time (Array): merger time with respect to `waveform_t0`, shape (Nbatch,).
            **kwargs: keyword arguments for the amplitude and phase generation method.

        Returns:
            Tuple of (dense_times, tdi_channels) where `dense_times` has shape (Nbatch, num_times) and `tdi_channels` has shape (Nbatch, num_TDI_channels, num_times).
        """
        tracks = self.build_tdi_tracks(
            *args,
            inclination=inclination,
            psi=psi,
            ra=ra,
            dec=dec,
            merger_time=merger_time,
            **kwargs,
        )
        return self.evaluate_tdi_tracks(tracks)

    def build_tdi_tracks(
        self,
        *args,
        inclination: NDArrayLike = None,
        psi: NDArrayLike = None,
        ra: NDArrayLike = None,
        dec: NDArrayLike = None,
        merger_time: NDArrayLike = None,
        evaluation_times: NDArrayLike = None,
        fill_splines: bool = True,
        _mode_samples=None,
        **kwargs,
    ) -> OnFlyTracks:
        """
        Run the on-the-fly response of each mode on its nodes, without the dense evaluation.

        Steps 1 to 4 and 5.5 of :meth:`compute_tdi_channels`, which takes the same arguments. The
        nodes are :meth:`get_evaluation_times` in the detector frame, with zero anchors at both
        ends for an STFT target (step 5.5).

        A binary's tracks come from its own samples alone, whatever its batch companions: the
        binaries of a batch that differ in their numbers of samples, pad points or nodes (their
        layout) keep separate fits, the parts of :class:`OnFlyTracks`. The standard route calls
        the response per part. The optional native batch response evaluates several layouts
        together with each part's own input and output lengths.

        Args:
            evaluation_times: Strictly increasing detector-frame times (K,), K >= 4 (K >= 2
                with ``fill_splines=False``), to use as nodes for every sub-source instead of
                :meth:`get_evaluation_times`; no anchors are added. A node outside a
                sub-source's span is clipped to its edge (``inside`` marks the others), which
                needs ``fill_splines=False``: the clipped nodes repeat the edge time.
            fill_splines: Build the output splines :meth:`evaluate_tdi_tracks` needs. Without
                them only the values at the nodes are kept. For a batch built in parts the splines
                are those of the parts: the joined ``output`` holds the node values only.

        Returns:
            :class:`OnFlyTracks` with ``num_sub = Nbatch * num_modes`` rows; for a batch built in
            parts, its ``output`` has no splines (see :class:`OnFlyTracks`).
        """
        if evaluation_times is not None:  # checked before the waveform is generated
            evaluation_times = self.xp.asarray(evaluation_times)
            shape = evaluation_times.shape
            if len(shape) != 1:
                raise ValueError(f"evaluation_times must be 1-D, got shape {shape}.")
            if shape[0] < 2:
                raise ValueError(f"evaluation_times needs at least 2 nodes, got {shape[0]}.")
            if fill_splines and shape[0] < 4:  # a cubic spline is wrong at 3 knots, NaN at 2
                raise ValueError(
                    f"evaluation_times needs at least 4 nodes for the output splines, got "
                    f"{shape[0]} (or use fill_splines=False)."
                )
            if not bool(self.xp.all(self.xp.diff(evaluation_times) > 0)):
                raise ValueError("evaluation_times must be strictly increasing.")

        if inclination is None:
            *args, inclination, psi, ra, dec, merger_time = args

        # Ensure all inputs are at least 1-D for batch processing
        args = tuple(self.xp.atleast_1d(self.xp.asarray(a)) for a in args)
        inclination = self.xp.atleast_1d(self.xp.asarray(inclination))
        psi = self.xp.atleast_1d(self.xp.asarray(psi))
        ra = self.xp.atleast_1d(self.xp.asarray(ra))
        dec = self.xp.atleast_1d(self.xp.asarray(dec))
        merger_time = self.xp.atleast_1d(self.xp.asarray(merger_time))

        # step 1: generate the amplitude and phase arrays for each mode of each source:
        if _mode_samples is None:
            _mode_samples = self.get_amp_phase(*args, inclination, psi, ra, dec, merger_time, **kwargs)
        input_times, input_amplitudes, input_phases = _mode_samples

        input_amplitudes, input_phases = self.process_amp_phase(input_amplitudes, input_phases)

        input_times = (
            input_times + merger_time[:, None] + self.waveform_t0
        )  # add the waveform t0 to get the absolute time for the TDI response generation

        num_binaries, num_modes = input_amplitudes.shape[:2]
        num_sub = num_binaries * num_modes
        # A shared sky coordinate or merger time still needs one entry per binary
        # before computing detector delays and expanding the sky across modes.
        inclination, psi, ra, dec, merger_time = (
            self.xp.broadcast_to(p, (num_binaries,)) for p in (inclination, psi, ra, dec, merger_time)
        )

        if len(input_times.shape) == 2 and (input_times.shape[0] == num_binaries):
            input_times = self.xp.repeat(input_times, num_modes, axis=0)
        assert input_times.shape[0] == num_sub, "Time array mismatch"

        input_amplitudes = input_amplitudes.reshape(num_sub, -1)
        input_phases = input_phases.reshape(num_sub, -1)
        input_times = input_times.reshape(num_sub, -1)

        # The input nodes are SSB-frame times, dense around the SSB merger. The TDI is evaluated
        # at detector-frame times, where the merger arrives k.x/c (up to ~500 s) earlier or
        # later. Shift the nodes by that delay so the dense part lands on the detector-frame merger.
        delay = self.xp.repeat(self.detector_frame_delay(ra, dec, merger_time), num_modes)
        # A node t (shifted by D = k.x_1(t_merger)/c) reads the waveform at t - k.x(t)/c minus the
        # TDI delays, i.e. up to |D| + tdi_buffer_time from the SSB node it came from (k.x(t)/c
        # drifts away from D over a long signal): each row's input is padded by that much.
        buffer_time = self.tdi_buffer_time + self.xp.abs(delay)

        # the sky parameters, polarization and inclination of each sub-source (step 3)
        if self.zero_inclination:
            inclination_in = self.xp.zeros(num_sub)
        else:
            inclination_in = self.stack_parameter(inclination, num_modes)
        sky = (inclination_in, *(self.stack_parameter(p, num_modes) for p in (psi, ra, dec)))

        # A binary's tracks depend on its own samples alone: binaries that differ in their numbers
        # of samples or pad points (their layout) run as separate batches.
        samples = (input_times, input_amplitudes, input_phases)
        layout = self._row_layout(input_times[::num_modes], buffer_time[::num_modes])
        grids = None
        refine = self._response_node_refiner(args, kwargs, merger_time) if evaluation_times is None else None
        if evaluation_times is None and (self.node_grid is not None or refine is not None):
            # Each binary's selected and refined nodes determine its own response layout.
            if self.node_grid is None or callable(getattr(self.node_grid, "select_times", None)):
                grid_inputs = (input_times,)
            else:
                grid_inputs = tuple(asnumpy(a) for a in samples)  # one bulk read per array
            grids = []
            for b, num_samples in enumerate(layout[:, 0]):
                own = tuple(a[b * num_modes : (b + 1) * num_modes, -num_samples:] for a in grid_inputs)
                nodes = self.get_evaluation_times(*own)
                if refine is not None:
                    times = refine(b, own[0][0], nodes[0], delay[b * num_modes])
                    nodes = self.xp.broadcast_to(times, (num_modes, times.size))
                grids.append(nodes)
            layout = np.column_stack([layout, [g.shape[-1] for g in grids]])
        # Each binary's own delayed-response origin, if any: binaries with different origins run
        # as separate batches too, one response call per distinct origin.
        origins = self._response_origins(merger_time, num_binaries)
        if origins is not None:
            layout = np.column_stack([layout, np.unique(origins, return_inverse=True)[1]])
        keys, part_of = np.unique(layout, axis=0, return_inverse=True)
        settings = (num_modes, evaluation_times, fill_splines)
        if keys.shape[0] == 1:
            nodes = None
            if grids is not None:
                nodes = grids[0] if len(grids) == 1 else self.xp.concatenate(grids)
            epoch = None if origins is None else float(origins[0])
            return self._build_rows(samples, delay, buffer_time, sky, *settings, nodes,
                                    **_keyword("epoch", epoch))

        parts = []
        batched = getattr(self, "_batch_responses", None)
        prepared = []
        for k, num_samples in enumerate(keys[:, 0]):
            binaries = np.flatnonzero(part_of.ravel() == k)
            rows = (binaries[:, None] * num_modes + np.arange(num_modes)).ravel()
            index = self.xp.asarray(rows)
            own = tuple(a[index, -num_samples:] for a in samples)  # without a shorter row's repeats
            sky_rows = tuple(p[index] for p in sky)
            nodes = None if grids is None else self.xp.concatenate([grids[b] for b in binaries])
            per_row = (delay[index], buffer_time[index], sky_rows)
            epoch = None if origins is None else float(origins[binaries[0]])
            if batched is None:
                parts.append((rows, self._build_rows(own, *per_row, *settings, nodes,
                                                     **_keyword("epoch", epoch))))
            else:
                inputs, metadata = self._prepare_response_rows(own, *per_row, *settings, nodes)
                prepared.append((rows, inputs, metadata, epoch))
        if prepared:
            epochs = None if origins is None else [epoch for *_, epoch in prepared]
            outputs = batched(self, [inputs for _, inputs, _, _ in prepared], fill_splines,
                              **_keyword("epochs", epochs))
            for (rows, inputs, metadata, _), output in zip(prepared, outputs, strict=True):
                parts.append((rows, self._finish_response_rows(output, inputs[0], *metadata)))
        return _join_tracks(parts, self.xp)

    def _response_node_refiner(self, intrinsic, keywords, merger_time):
        """Optional per-binary refinement of selected SSB nodes before the detector shift."""
        return None

    def _row_layout(self, times: NDArrayLike, buffer_time: NDArrayLike) -> np.ndarray:
        """``(num_rows, 3)`` host ints: each row's number of samples (without the leading repeats of
        its first time, see :meth:`get_amp_phase`) and the numbers of points :meth:`pad` adds to
        them before and after, for one buffer time per row."""
        num_repeats = self.xp.sum(times == times[:, :1], axis=-1) - 1
        if bool(self.xp.any(num_repeats >= times.shape[-1] - 1)):
            raise ValueError("A source has fewer than 2 samples: no response can be built on it.")
        first = self.xp.take_along_axis(times, num_repeats[:, None], axis=-1)
        second = self.xp.take_along_axis(times, num_repeats[:, None] + 1, axis=-1)
        edge_steps = self.xp.concatenate([second - first, times[:, -1:] - times[:, -2:-1]], axis=-1)
        pad_left, pad_right, _, _ = self.get_tdi_buffers(edge_steps, buffer_time)
        return np.stack([times.shape[-1] - asnumpy(num_repeats), pad_left, pad_right], axis=-1)

    def _build_rows(
        self,
        samples: Tuple[NDArrayLike, NDArrayLike, NDArrayLike],
        delay: NDArrayLike,
        buffer_time: NDArrayLike,
        sky: Tuple[NDArrayLike, ...],
        num_modes: int,
        evaluation_times: NDArrayLike,
        fill_splines: bool,
        nodes: NDArrayLike = None,
        epoch: float = None,
    ) -> OnFlyTracks:
        """Steps 2 to 5.5 of :meth:`build_tdi_tracks` for sub-sources whose ``samples`` (times,
        amplitudes, phases), pads and nodes have the same lengths; ``delay``, ``buffer_time`` and
        ``sky`` (inclination, psi, ra, dec) hold one value per sub-source. ``nodes``: their
        ``node_grid`` nodes (SSB frame), else the input times. ``epoch``: their delayed-response
        origin in absolute seconds, ``None`` for the ordinary clock."""
        inputs, metadata = self._prepare_response_rows(
            samples, delay, buffer_time, sky, num_modes, evaluation_times, fill_splines, nodes)
        batched = getattr(self, "_batch_responses", None)
        if batched is None:
            output = self._response_at_nodes(*inputs, fill_splines, **_keyword("epoch", epoch))
        else:
            epochs = None if epoch is None else [epoch]
            output, = batched(self, [inputs], fill_splines, **_keyword("epochs", epochs))
        return self._finish_response_rows(output, inputs[0], *metadata)

    def _prepare_response_rows(self, samples, delay, buffer_time, sky, num_modes,
                               evaluation_times, fill_splines, nodes):
        input_times, input_amplitudes, input_phases = samples
        num_sub = input_times.shape[0]

        # step 2: the times at which the response is evaluated, taken from the unpadded input
        own_nodes = evaluation_times is None
        mode_times = input_times + delay[:, None]
        inside = None
        if own_nodes:
            evaluation_times = self.get_evaluation_times(input_times) if nodes is None else nodes
            evaluation_times = evaluation_times + delay[:, None]
        else:
            # The caller's nodes are detector-frame times already. A node outside a sub-source's
            # span is clipped to it: the kernel must not read beyond the padded input.
            nodes = self.xp.tile(evaluation_times, (num_sub, 1))
            inside = (nodes >= mode_times[:, :1]) & (nodes <= mode_times[:, -1:])
            if fill_splines and not bool(inside.all()):
                raise ValueError(
                    "evaluation_times reach outside the signal span: the nodes there are clipped to "
                    "the edge and repeat its time, so no output spline can be built on them. Use "
                    "fill_splines=False."
                )
            evaluation_times = self.xp.clip(nodes, mode_times[:, :1], mode_times[:, -1:])

        # Pad the input on both sides, by buffer_time (see build_tdi_tracks).
        padded_times, padded_amplitudes, padded_phases = self.pad(
            input_times,
            input_amplitudes,
            input_phases,
            buffer_time=buffer_time,
        )

        inputs = evaluation_times, padded_times, padded_amplitudes, padded_phases, sky
        metadata = num_modes, mode_times, input_amplitudes, inside, own_nodes
        return inputs, metadata

    def _finish_response_rows(self, tdi_spline, evaluation_times, num_modes, mode_times,
                              input_amplitudes, inside, own_nodes):
        num_sub = input_amplitudes.shape[0]
        # step 5.5 (STFT, own nodes only: caller-supplied evaluation_times get none): zero anchors,
        # envelope 0 one dt outside the first and last node, phases held. Added so that the dense
        # grid, which get_dense_times snaps back to a segment boundary, reads 0 beyond the nodes,
        # not an extrapolated spline; TDTDIOutput.eval_tdi(error_out_of_bounds=False) now does that
        # with or without them. Keep them: native_hermite (sources/bbh/native_heterodyne.py)
        # rejects tracks without them. Cost (scripts/mbh/direct_stft_onset_probe.py, tables in
        # direct_stft_out/): the start anchor makes the cubic overshoot in the first node interval,
        # 3.4-16x the larger of its two node values for onsets inside the data (at most 2.6x
        # without the anchors), and that interval then holds up to 0.94 of its STFT segment's
        # energy in one mode; the end anchor is negligible. The production merger (MBHB default)
        # drops that interval when buffer_time exceeds the detector delay (up to ~500 s) plus the
        # first node gap (up to ~960 s in the probes): its sample support starts buffer_time after
        # the source start (_production_support, sources/bbh/waveform.py). minimum_receiver_buffer
        # meets that for dt >= 2.5 s (~2050 s at 2.5 s), not necessarily at dt = 1 s (~940 s).
        # merger_response="onfly" without buffer_time keeps the overshoot. EMRI never comes here.
        if self.analysis_domain == "STFT" and own_nodes:
            anchor_time_end = tdi_spline.x[:, -1:] + self.dt  # (num_sub, 1)
            anchor_time_start = tdi_spline.x[:, 0:1] - self.dt

            tdi_spline.x = self.xp.concatenate(
                [anchor_time_start, tdi_spline.x, anchor_time_end], axis=-1
            )
            tdi_spline.tdi_amp = self.xp.concatenate(
                [
                    self.xp.zeros((num_sub, self.tdi_config.nchannels, 1)),
                    tdi_spline._tdi_amp,
                    self.xp.zeros((num_sub, self.tdi_config.nchannels, 1)),
                ],
                axis=-1,
            )
            tdi_spline.tdi_phase = self.xp.concatenate(
                [
                    tdi_spline._tdi_phase[:, :, 0:1],
                    tdi_spline._tdi_phase,
                    tdi_spline._tdi_phase[:, :, -1:],
                ],
                axis=-1,
            )
            tdi_spline.phase_ref = self.xp.concatenate(
                [
                    tdi_spline._phase_ref[:, 0:1],
                    tdi_spline._phase_ref,
                    tdi_spline._phase_ref[:, -1:],
                ],
                axis=-1,
            )

        return OnFlyTracks(
            output=tdi_spline,
            num_binaries=num_sub // num_modes,
            num_modes=num_modes,
            eval_times=evaluation_times,
            mode_times=mode_times,
            mode_amplitudes=input_amplitudes,
            inside=inside,
        )

    def _response_at_nodes(self, evaluation_times, padded_times, padded_amplitudes,
                           padded_phases, sky, fill_splines, epoch=None):
        """Delayed TDI response of one compatible mode layout on its detector-time nodes, on the
        local clock of origin ``epoch`` (absolute seconds), else on the ordinary clock."""
        epoch = fixed_epoch(epoch)
        if epoch is not None:
            return response_at_epoch(self, evaluation_times, padded_times, padded_amplitudes,
                                     padded_phases, sky, fill_splines, epoch)
        tdi_generator = TDTDIonTheFly(
            evaluation_times,
            padded_amplitudes,
            padded_phases,
            sampling_frequency=self.sampling_frequency,
            num_sub=evaluation_times.shape[0],
            t_input=padded_times,
            tdi_config=self.tdi_config,
            orbits=self.orbits,
            force_backend=self.force_backend,
        )

        # step 4: generate the TDI on-the-fly response for each source and mode
        return tdi_generator(*sky, return_spline=fill_splines)

    def evaluate_tdi_tracks(self, tracks: OnFlyTracks) -> Tuple[NDArrayLike, NDArrayLike]:
        """
        Evaluate the tracks of :meth:`build_tdi_tracks` (built with ``fill_splines=True``) on the
        dense data grid and sum the modes: steps 5 and 6 of :meth:`compute_tdi_channels`.

        A batch built in parts is evaluated part by part, each row on its own splines: a row
        equals its source's single call on the samples they share, and is zero on the others.

        Returns:
            Tuple of (dense_times, tdi_channels), shapes (Nbatch, num_times) and
            (Nbatch, num_TDI_channels, num_times).
        """
        parts = tracks.parts or [(None, tracks)]
        if not all(part.output.fill_splines for _, part in parts):
            raise ValueError(
                "evaluate_tdi_tracks needs the output splines: build the tracks with "
                "fill_splines=True."
            )
        num_binaries, num_modes = tracks.num_binaries, tracks.num_modes

        # step 5: get the desired dense time array on which to evaluate the response
        dense_times = self.get_dense_times(
            tracks.eval_times
        )  # shape nbinaries * num_modes, num_times

        # step 6: evaluate the TDI response on the dense time array
        if tracks.parts is None:
            tdi_out_raw = tracks.output.eval_tdi(dense_times, error_out_of_bounds=False)
        else:
            rows_out = [
                part.output.eval_tdi(dense_times[self.xp.asarray(rows)], error_out_of_bounds=False)
                for rows, part in parts
            ]
            tdi_out_raw = _in_batch_order(rows_out, parts, self.xp)

        tdi_out = tdi_out_raw.reshape(num_binaries, num_modes, self.tdi_config.nchannels, -1)

        tdi_channels = self.xp.sum(
            tdi_out, axis=1
        )  # sum over modes to get the total response for each binary
        dense_times = dense_times.reshape(num_binaries, num_modes, -1)[
            :, 0
        ]  # reshape and take the time array from the first mode (all modes share the same time array)

        return dense_times, tdi_channels


def _keyword(name, value):
    """``{name: value}``, or no keyword for ``None``: a response hook is given an origin only when
    one is in use, so a hook with the signature that predates it keeps the ordinary clock."""
    return {} if value is None else {name: value}


def _in_batch_order(arrays, parts, xp):
    """The per-part ``arrays`` (rows first) joined along their rows, in the batch's row order."""
    order = np.argsort(np.concatenate([rows for rows, _ in parts]))
    return xp.concatenate(arrays, axis=0)[xp.asarray(order)]


def _join_tracks(parts, xp) -> OnFlyTracks:
    """The :class:`OnFlyTracks` of a batch built in ``parts`` [(rows, OnFlyTracks)]: a shorter row
    is filled at its start by repeating its first entry, and the output keeps the node values only
    (the parts keep their splines)."""

    def join(arrays):
        n = max(a.shape[-1] for a in arrays)
        widths = [[(0, 0)] * (a.ndim - 1) + [(n - a.shape[-1], 0)] for a in arrays]
        filled = [xp.pad(a, w, mode="edge") for a, w in zip(arrays, widths)]
        return _in_batch_order(filled, parts, xp)

    tracks = [part for _, part in parts]
    first = tracks[0]
    fields = ("x", "tdi_amp", "tdi_phase", "phase_ref")
    output = TDTDIOutput(
        *(join([getattr(t.output, k) for t in tracks]) for k in fields),
        fill_splines=False,
        force_backend=first.output.backend.name.split("_")[-1],
    )
    return OnFlyTracks(
        output=output,
        num_binaries=sum(t.num_binaries for t in tracks),
        num_modes=first.num_modes,
        eval_times=join([t.eval_times for t in tracks]),
        mode_times=join([t.mode_times for t in tracks]),
        mode_amplitudes=join([t.mode_amplitudes for t in tracks]),
        inside=None if first.inside is None else join([t.inside for t in tracks]),
        parts=parts,
    )

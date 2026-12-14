from __future__ import annotations
from contextlib import contextmanager

import numpy as np
from typing import Optional, List
import warnings
from typing import Tuple
from copy import deepcopy
from gpubackendtools import wrapper
        
import time
import h5py
from .directresponse import ecliptic_to_icrs, warn_deprecated_frame_conversion
from .local_clock import orbit_arguments

try:
    import cupy as cp

except (ImportError, ModuleNotFoundError) as e:
    import numpy as cp

from scipy.interpolate import CubicSpline as CubicSpline_scipy
from gpubackendtools.interpolate import CubicSplineInterpolant


@contextmanager
def waveform_stream(xp):
    """Order the legacy-stream waveform/GBT calls with the caller's CuPy stream."""
    caller = None if xp is np else xp.cuda.get_current_stream()
    if caller is None or caller.ptr == xp.cuda.Stream.null.ptr:
        yield
    else:
        legacy = xp.cuda.Stream.null
        with legacy:
            legacy.wait_event(caller.record())
            try:
                yield
                caller.wait_event(legacy.record())
            except BaseException:
                # The handoff itself can also fail after a kernel has been queued.
                legacy.synchronize()
                raise


# ---------------------------------------------------------------------------
# Configured-orbits cache
# ---------------------------------------------------------------------------
# ``TDIonTheFly`` is constructed once per waveform evaluation, and its
# ``orbits`` setter used to ``deepcopy`` the incoming (unconfigured) Orbits and
# then trigger lazy configuration. ``Orbits._configure`` re-runs a scipy
# CubicSpline over every orbit table component, which profiling (job 12930220)
# measured at ~752 s of the 984 s spent in the MBH waveform call -- ~76% of the
# whole run, redone identically on every call.
#
# ``_configure`` writes only plain numpy state (_ltt/_x/_n/_v, t, dt,
# pycppdetector_args) and is backend-independent, so one configured instance is
# reusable everywhere the configuration inputs match. Entries are shared, not
# copied: copying a configured Orbits is itself GBs of memcpy. The response
# path treats orbits as read-only; set ``LISATOOLS_ORBITS_CACHE=0`` to restore
# the old per-instance deepcopy if you need to mutate them.
_ORBITS_CONFIGURED_CACHE: dict = {}


def _orbits_cache_key(orbits) -> Optional[tuple]:
    """Identity of everything ``Orbits._configure`` depends on, or None.

    Includes the BACKEND and the current DEVICE: the configured tables are arrays of the
    orbits' own backend, allocated on the device current at configuration. Without them a
    process that builds the same orbits on two backends (TDDenseGPUParityTest: cpu, then
    gpu) handed the numpy tables to ``OrbitsWrapGPU``, and a multi-GPU process would serve
    one device's tables to another."""
    from ..utils.device import current_device

    try:
        backend = getattr(orbits, "backend", None)
        parts = [
            type(orbits).__module__,
            type(orbits).__name__,
            getattr(backend, "backend_name", None),
            current_device(getattr(backend, "xp", None)),
            getattr(orbits, "frame", None),
            getattr(orbits, "armlength", None),
            getattr(orbits, "t0", None),
            getattr(orbits, "filename", None),
        ]
        for name, val in sorted(getattr(orbits, "_configure_kwargs", {}).items()):
            if isinstance(val, np.ndarray):
                # hash contents: t_arr defines the output grid exactly
                parts.append((name, val.shape, val.dtype.str, hash(val.tobytes())))
            else:
                parts.append((name, val))
        return tuple(parts)
    except Exception:
        # Anything unhashable / unexpected -> no caching, old behaviour.
        return None


def _get_configured_orbits(orbits):
    """Return a configured Orbits for ``orbits``, reusing an identical one."""
    import os

    if os.environ.get("LISATOOLS_ORBITS_CACHE", "1") == "0":
        out = deepcopy(orbits)
        out.pycppdetector_args
        return out

    if getattr(orbits, "configured", False):
        # Already configured by the caller: honour it, don't re-spline.
        return orbits

    key = _orbits_cache_key(orbits)
    if key is None:
        out = deepcopy(orbits)
        out.pycppdetector_args
        return out

    cached = _ORBITS_CONFIGURED_CACHE.get(key)
    if cached is None:
        cached = deepcopy(orbits)
        # Force the (expensive) lazy configuration exactly once per key.
        cached.pycppdetector_args
        _ORBITS_CONFIGURED_CACHE[key] = cached
    return cached

from lisatools.detector import EqualArmlengthOrbits, Orbits
from lisatools.utils.utility import AET
from lisatools.utils.constants import C_SI, YRSID_SI
from gpubackendtools import wrapper
            
from .parallelbase import FastLISAResponseParallelModule
from ..utils.stagetimer import TIMING, TIMERS, TIMER_COUNTS
from ..utils.stagetimer import stage as _stage
from .tdiconfig import TDIConfig

try:  # the JAX spline (differentiable fit) used on the JAX backend
    from lisatools.jax.response.spline import CubicSplineJAX
except (ImportError, ModuleNotFoundError):  # jax is optional
    CubicSplineJAX = None

def get_factorial(n):
    fact = 1

    for i in range(1, n + 1):
        fact = fact * i

    return fact


from math import factorial

factorials = np.array([factorial(i) for i in range(30)])

C_inv = 1. / C_SI


class CubicSpline:
    """Alias to cubic spline cython class."""
    pass

class TDIonTheFly(FastLISAResponseParallelModule):
    """Class container for LISA TDI on the fly.

    This class is also GPU-accelerated, which is very helpful for Bayesian inference
    methods.

    Args:
        tdi_config (str or list, optional): TDI setup. Currently, the stock options are
            :code:`'1st generation'` and :code:`'2nd generation'`. Or the user can provide
            a list of tdi_combinations of the form
            :code:`{"link": 12, "links_for_delay": [21, 13, 31], "sign": 1, "type": "delay"}`.
            :code:`'link'` (`int`) the link index (12, 21, 13, 31, 23, 32) for the projection (:math:`y_{ij}`).
            :code:`'links_for_delay'` (`list`) are the link indexes as a list used for delays
            applied to the link projections.
            ``'sign'`` is the sign in front of the contribution to the TDI observable. It takes the value of `+1` or `-1`.
            ``type`` is either ``"delay"`` or ``"advance"``. It is optional and defaults to ``"delay"``.
            (default: ``"1st generation"``)
        orbits (:class:`Orbits`, optional): Orbits class from LISA Analysis Tools. Works with LISA Orbits 
            outputs: ``lisa-simulation.pages.in2p3.fr/orbits/``.
            (default: :class:`EqualArmlengthOrbits`)
        tdi_chan (str, optional): Which TDI channel combination to return. Choices are :code:`'XYZ'`,
            :code:`AET`, or :code:`AE`. (default: :code:`'XYZ'`)
        force_backend (str, optional): If given, run this class on the requested backend. 
            Options are ``"cpu"``, ``"cuda11x"``, ``"cuda12x"``. (default: ``None``)
        
    """

    def __init__(
        self,
        sampling_frequency,
        num_sub,
        n_params=4,
        tdi_config: Optional[TDIConfig] = None,
        orbits: Optional[Orbits] = EqualArmlengthOrbits,
        tdi_chan="XYZ",
        force_backend=None,
        *, _orbit_epoch=None,
    ):

        # setup all quantities
        self.sampling_frequency = sampling_frequency
        self.dt = 1 / sampling_frequency
        self.n_params = n_params
        self.num_sub = num_sub

        # setup TDI information
        self.tdi_chan = tdi_chan
        self._orbit_epoch = _orbit_epoch
        super().__init__(force_backend=force_backend)

        # setup orbits
        with _stage("3a_orbits_setter", self.xp):
            self.orbits = orbits
        with _stage("3b_tdi_config_setter", self.xp):
            self.tdi_config = tdi_config
        # setup TDI info
        
    @property
    def tdi_config(self) -> TDIConfig:
        return self._tdi_config
    
    @tdi_config.setter
    def tdi_config(self, tdi_config: TDIConfig):
        if tdi_config is None:
            tdi_config = TDIConfig("1st generation")
        elif isinstance(tdi_config, str):
            tdi_config = TDIConfig(tdi_config)
        elif not isinstance(tdi_config, TDIConfig):
            raise ValueError("TDI Config needs to be a string or an instnace of TDIConfig.")
        self._tdi_config = tdi_config

        self.cpp_tdi_config = self.backend.TDIConfigWrap(*self._tdi_config.pytdiconfig_args)
       
    @property
    def xp(self) -> object:
        return self.backend.xp

    @property
    def is_jax(self) -> bool:
        """``True`` when this class runs on the JAX backend."""
        return self.backend.name.split("_")[-1] == "jax"

    @property
    def orbits(self) -> object:
        return self._orbits

    @orbits.setter
    def orbits(self, orbits: Orbits) -> None:
        """Set response orbits."""
        if orbits is None:
            orbits = EqualArmlengthOrbits()
        
        elif not isinstance(orbits, Orbits) and issubclass(orbits, Orbits):
            # assumed default arguments if not initialized as input
            orbits = orbits()

        else:
            assert isinstance(orbits, Orbits)

        # Reuses an identically-configured Orbits instead of re-splining the
        # orbit tables on every waveform call. See _get_configured_orbits.
        with _stage("3a1_get_configured_orbits", self.xp):
            self._orbits = _get_configured_orbits(orbits)

        # pycppdetector_args triggers lazy configuration if needed.
        with _stage("3a2_OrbitsWrap", self.xp):
            args = orbit_arguments(self._orbits.pycppdetector_args, self._orbit_epoch)
            self.cpp_orbits = self.backend.OrbitsWrap(*args)
    
    @property
    def citation(self):
        """Get citations for use of this code"""

        return """
        # TODO add
        """
    
    @classmethod
    def supported_backends(cls):
        # GPU_RECOMMENDED_WITH_JAX includes 'jax' so that GBTDIonTheFly and
        # SOBBHTDIonTheFly (which inherit this) can dispatch to the pure
        # JAX backend in fastlisaresponse.jax via force_backend='jax'.
        return [cls._BACKEND_PREFIX + "_" + _tmp for _tmp in cls.GPU_RECOMMENDED_WITH_JAX()]

    def __call__(self, inc, psi, lam, beta, return_spline: bool =False) -> TDIOutput:
        
        params = self.xp.asarray([inc, psi, lam, beta]).T.flatten().copy()

        assert len(params) == 4 * self.num_sub

        if self.is_jax:
            # JAX kernels (lisatools.jax.response.tdi_on_the_fly) return new arrays instead of
            # filling buffers, so this call can sit inside jax.grad.
            _, tdi_amp, tdi_phase, phase_ref = self.wave_gen.run_wave_tdi(
                params.reshape(self.num_sub, self.n_params), self.t_arr
            )
            return self.from_tdi_output(TDIOutput(
                self.t_arr, tdi_amp, tdi_phase, phase_ref,
                fill_splines=False, force_backend="jax",
            ), fill_splines=return_spline)

        tdi_channels_arr = self.xp.zeros((self.N * self.tdi_config.nchannels * self.num_sub), dtype=complex)
        tdi_amp = self.xp.zeros((self.N * self.tdi_config.nchannels * self.num_sub), dtype=float)
        tdi_phase = self.xp.zeros((self.N * self.tdi_config.nchannels * self.num_sub), dtype=float)
        phase_ref = self.xp.zeros((self.N * self.num_sub), dtype=float)
        assert int(np.prod(self.t_arr.shape)) == self.N * self.num_sub

        _wg = self.wave_gen
        with _stage("4b_run_wave_tdi_kernel", self.xp):
            _wg.run_wave_tdi_wrap(
                tdi_channels_arr,
                tdi_amp, tdi_phase,
                phase_ref,
                params, self.t_arr.flatten().copy(),
                self.N, self.num_sub, self.n_params, self.tdi_config.nchannels
            )
        
        reshape_shape = (self.num_sub, self.tdi_config.nchannels, self.N)
        # Propagate THIS generator's backend to the output object (as the four
        # sibling from_tdi_output constructors do): without it the TDIOutput
        # falls back to get_first_backend(supported_backends()), which resolves
        # to CUDA on any cupy-equipped box regardless of the generator's actual
        # backend -- so a CPU/numpy generator's arrays hit a cuda interpolant
        # in build_spline and raise the nanobind device mismatch.
        return self._timed_from_tdi_output(TDIOutput(
            self.t_arr,
            tdi_amp.reshape(reshape_shape),
            tdi_phase.reshape(reshape_shape),
            phase_ref.reshape(self.t_arr.shape),
            fill_splines=False,  # only the output returned by from_tdi_output fits its splines
            force_backend=self.backend.name.split("_")[-1],
        ), fill_splines=return_spline)
    
    def _timed_from_tdi_output(self, tdi_output, fill_splines=False):
        with _stage("4c_from_tdi_output_splines", self.xp):
            return self.from_tdi_output(tdi_output, fill_splines=fill_splines)

    def from_tdi_output(self, tdi_output: TDIOutput, fill_splines: Optional[bool] = False) -> FDTDIOutput:
        if fill_splines and not tdi_output.fill_splines:  # the same output, with its splines
            return TDIOutput(
                tdi_output.x, tdi_output.tdi_amp, tdi_output.tdi_phase, tdi_output.phase_ref,
                force_backend=tdi_output.backend.name.split("_")[-1],
            )
        return tdi_output


CUBIC_SPLINE_LINEAR_SPACING = 1
CUBIC_SPLINE_LOG10_SPACING = 2
CUBIC_SPLINE_GENERAL_SPACING = 3

class TDTDIonTheFly(TDIonTheFly):
    def __init__(self, 
        t: np.ndarray,
        amp: np.ndarray | CubicSpline_scipy | CubicSpline,
        phase: np.ndarray | CubicSpline_scipy | CubicSpline,
        *args, 
        t_input: Optional[np.ndarray] = None, 
        **kwargs
    ): 
        super().__init__(*args, **kwargs)

        self.phase_input = phase
        self.amp_input = amp

        if self.is_jax:
            # Fit the splines in JAX (derivatives pass through the fit); numpy or JAX inputs.
            assert t_input is not None, "t_input (the times of the amp / phase samples) is required."
            amp = self.xp.atleast_2d(self.xp.asarray(amp))
            phase = self.xp.atleast_2d(self.xp.asarray(phase))
            t_input = self.xp.atleast_2d(self.xp.asarray(t_input))
            if t_input.shape[0] == 1:
                t_input = self.xp.repeat(t_input, amp.shape[0], axis=0)
            self.spline_length = amp.shape[-1]
            amp = CubicSplineJAX(t_input, amp)
            phase = CubicSplineJAX(t_input, phase)

        elif isinstance(amp, np.ndarray) or isinstance(amp, cp.ndarray):
            if isinstance(amp, np.ndarray):
                assert isinstance(phase, np.ndarray) and isinstance(t, np.ndarray)
                assert t_input is not None and isinstance(t_input, np.ndarray)
            else:
                assert isinstance(phase, cp.ndarray) and isinstance(t, cp.ndarray)
                assert t_input is not None and isinstance(t_input, cp.ndarray)
            
            self.spline_length = len(phase)

            t_input = self.xp.atleast_2d(self.xp.asarray(t_input))
            
            if t_input.shape[0] == 1:
                t_input = self.xp.repeat(t_input, amp.shape[0], axis=0)

            amp = self.xp.atleast_2d(self.xp.asarray(amp))
            phase = self.xp.atleast_2d(self.xp.asarray(phase))

            # TODO: improve when gbt is fixed up
            with _stage("3c_ampphase_spline_build", self.xp):
                amp = CubicSplineInterpolant(t_input.copy(), amp, force_backend=self.backend.name.split("_")[-1])
                phase = CubicSplineInterpolant(t_input.copy(), phase, force_backend=self.backend.name.split("_")[-1])
            
        elif isinstance(amp, CubicSpline_scipy):
            raise NotImplementedError
            assert isinstance(phase, CubicSpline_scipy)

            self.spline_length = phase.c.shape[-1] + 1

            phase_y = phase.c[3, :].copy()
            phase_c1 = phase.c[2, :].copy()
            phase_c2 = phase.c[1, :].copy()
            phase_c3 = phase.c[0, :].copy()

            amp_y = amp.c[3, :].copy()
            amp_c1 = amp.c[2, :].copy()
            amp_c2 = amp.c[1, :].copy()
            amp_c3 = amp.c[0, :].copy()

            # convert to pointers
            targs, twkargs = wrapper(t, phase_y, phase_c1, phase_c2, phase_c3, amp_y, amp_c1, amp_c2, amp_c3)
            (_t, _phase_y, _phase_c1, _phase_c2, _phase_c3, _amp_y, _amp_c1, _amp_c2, _amp_c3) = targs
            phase = self.backend.pyCubicSplineWrap(_t, _phase_y, _phase_c1, _phase_c2, _phase_c3, self.num_sub, self.n_params, self.spline_length, CUBIC_SPLINE_LINEAR_SPACING)
            amp = self.backend.pyCubicSplineWrap(_t, _amp_y, _amp_c1, _amp_c2, _amp_c3, self.num_sub, self.n_params, self.spline_length, CUBIC_SPLINE_LINEAR_SPACING)

        elif isinstance(amp, CubicSplineInterpolant):
            assert isinstance(phase, CubicSplineInterpolant)
            raise NotImplementedError(
                "CubicSplineInterpolant amp/phase input is not yet wired into "
                "TDIonTheFly; pass scipy.CubicSpline objects (handled above) "
                "or pre-built pyCubicSplineWrap instances instead."
            )

        else:
            raise ValueError("# TODO: fix this.")
        
        self.t_arr = self.xp.atleast_2d(self.xp.asarray(t))

        self.N = self.t_arr.shape[1]

        if self.t_arr.shape[0] == 1:
            self.t_arr = self.xp.repeat(self.t_arr, self.num_sub, axis=0)

        self.dt = self.t_arr[:, 1] - self.t_arr[:, 0]
        
        self.amp = amp
        self.phase = phase

        # self.wave_gen = self.backend.pyTDSplineTDIWaveform()
        # self.wave_gen.add_orbit_information(*self.orbits.pycppdetector_args)
        # self.wave_gen.add_tdi_config(*self.tdi_config.pytdiconfig_args)
        # self.wave_gen.add_amp_spline(*self.amp.cpp_class_args)
        # self.wave_gen.add_phase_spline(*self.phase.cpp_class_args)
        
        # import time
        # time.sleep(1.0)
    @property
    def wave_gen(self) -> callable:
        with _stage("4a_wave_gen_wrap_build", self.xp):
            self.cpp_amp = self.backend.CubicSplineWrap(*self.amp.cpp_class_args)
            self.cpp_phase = self.backend.CubicSplineWrap(*self.phase.cpp_class_args)
            self._wave_gen = self.backend.TDSplineTDIWaveformWrap(self.cpp_orbits, self.cpp_tdi_config, self.cpp_amp, self.cpp_phase)
        return self._wave_gen
    
    def from_tdi_output(self, tdi_output: TDIOutput, fill_splines: Optional[bool] = False) -> FDTDIOutput:
        assert self.xp.allclose(tdi_output.x, self.t_arr)
        return TDTDIOutput(
            tdi_output.x, tdi_output.tdi_amp, tdi_output.tdi_phase, tdi_output.phase_ref,
            fill_splines=fill_splines, force_backend=self.backend.name.split("_")[-1],
        )


def signed_amplitude_through_nulls(amp, phase, xp=np):
    """``(amp, phase)`` made continuous through the zeros of a signed amplitude.

    Where a signed amplitude passes through zero, the same complex value ``amp exp(+-i phase)``
    can be written with a sign change of the amplitude or with a step of pi in the phase. A
    spline follows the first between two samples and not the second. Here every step of ``phase``
    between neighbouring samples is reduced by its nearest multiple of pi, and an odd multiple
    changes the sign of the amplitude from there on: the values at the samples describe the same
    complex quantity as before. This needs ``phase`` to move by less than pi / 2 between samples
    wherever the amplitude is not negligible; a non-finite step is left alone.

    Uses: the nulls of the TDI response of an EMRI harmonic on its uneven response grid
    (:class:`~lisatools.sources.emri.sparse_tracks.SplinedTDIOutput`), and the zeros of an MBH
    mode amplitude, decided on the mode phase minus its ``(m / 2) phi_22`` carrier
    (:class:`~lisatools.sources.bbh.waveform.PhenomTHMTDIOnFlyWaveform`).

    Args:
        amp, phase: ``(..., N)`` along the samples.
        xp: Array module of the inputs.

    Returns:
        ``(amp, phase)`` with the shapes of the inputs.
    """
    steps = xp.rint(xp.diff(phase, axis=-1) / np.pi)
    steps = xp.where(xp.isfinite(steps), steps, 0.0)     # a time without a phase stays local
    shift = xp.concatenate([xp.zeros_like(phase[..., :1]), xp.cumsum(steps, axis=-1)], axis=-1)
    return amp * (1.0 - 2.0 * (shift % 2)), phase - np.pi * shift


class TDIOutput(FastLISAResponseParallelModule):
    def __init__(self, x, tdi_amp, tdi_phase, phase_ref, fill_splines=True, **kwargs):
        
        self.x = x
        self.fill_splines = fill_splines
        if self.fill_splines:
            self._splines = {}
        
        super().__init__(**kwargs)

        # need to be after for proper setter
        self.tdi_amp, self.tdi_phase = tdi_amp, tdi_phase
        self.phase_ref = phase_ref
       
        
    def _get_spl(self, key: str) -> CubicSpline:
        assert self.fill_splines
        return self._splines[key]
    
    @property
    def phase_ref_spl(self) -> CubicSpline:
        return self._get_spl("phase_ref")
    
    def build_spline(self, x, y, **kwargs) -> CubicSplineInterpolant:
        if x.ndim == 2 and y.ndim == 3:
            x_in =  self.xp.repeat(x[:, None, :], y.shape[1], axis=1)
        else:
            x_in = x.copy()

        if self.backend.name.split("_")[-1] == "jax":
            return CubicSplineJAX(x_in, y)
        return CubicSplineInterpolant(x_in, y, force_backend=self.backend.name.split("_")[-1], **kwargs)
    
    @property
    def num_bin(self) -> int:
        if self.tdi_amp.ndim == 3:
            return self.tdi_amp.shape[0]
        elif self.tdi_amp.ndim == 2:
            return 1

    @classmethod
    def supported_backends(cls) -> list:
        return [cls._BACKEND_PREFIX + "_" + _tmp for _tmp in cls.GPU_RECOMMENDED_WITH_JAX()]

    @property
    def X(self) -> np.ndarray:
        return self.Xamp * self.xp.exp(-1j * (self.Xphase + self.phase_ref))
    @property
    def Y(self) -> np.ndarray:
        return self.Yamp * self.xp.exp(-1j * (self.Yphase + self.phase_ref))
    @property
    def Z(self) -> np.ndarray:
        return self.Zamp * self.xp.exp(-1j * (self.Zphase + self.phase_ref))
    @property
    def Xamp(self) -> np.ndarray:
        return self.tdi_amp[:, 0]
    @property
    def Yamp(self) -> np.ndarray:
        return self.tdi_amp[:, 1]
    @property
    def Zamp(self) -> np.ndarray:
        return self.tdi_amp[:, 2]
    @property
    def Xphase(self) -> np.ndarray:
        return self.tdi_phase[:, 0]
    @property
    def Yphase(self) -> np.ndarray:
        return self.tdi_phase[:, 1]
    @property
    def Zphase(self) -> np.ndarray:
        return self.tdi_phase[:, 2]
    
    @property
    def tdi_amp(self) -> np.ndarray:
        return self._tdi_amp
    
    @tdi_amp.setter
    def tdi_amp(self, tdi_amp: np.ndarray):
        if self.fill_splines:
            self._splines["tdi_amp"] = self.build_spline(self.x, tdi_amp)

        self._tdi_amp = tdi_amp

    @property
    def tdi_phase(self) -> np.ndarray:
        return self._tdi_phase
    
    @tdi_phase.setter
    def tdi_phase(self, tdi_phase: np.ndarray):
        if self.fill_splines:
            self._splines["tdi_phase"] = self.build_spline(self.x, tdi_phase)

        self._tdi_phase = tdi_phase

    @property
    def phase_ref(self) -> np.ndarray:
        return self._phase_ref
    
    @phase_ref.setter
    def phase_ref(self, phase_ref: np.ndarray):
        if self.fill_splines:
            self._splines["phase_ref"] = self.build_spline(self.x, phase_ref)

        self._phase_ref = phase_ref
    
    @property
    def tdi_amp_spl(self):
        return self._get_spl("tdi_amp")
    
    @property
    def tdi_phase_spl(self):
        return self._get_spl("tdi_phase")
    
    @property
    def Aamp(self):
        raise NotImplementedError
    @property
    def Aphase(self):
        raise NotImplementedError
    @property
    def Eamp(self):
        raise NotImplementedError
    @property
    def Ephase(self):
        raise NotImplementedError
    @property
    def Tamp(self):
        raise NotImplementedError
    @property
    def Tphase(self):
        raise NotImplementedError
    
    def eval_spline_vals(self, x_new: np.ndarray, **kwargs) -> np.ndarray:

        if x_new.ndim == 1:
            t_amp_phase = self.xp.tile(x_new, (self.num_bin, 3, 1))
            t_phase_ref = self.xp.tile(x_new, (self.num_bin, 1))
        elif x_new.ndim == 2:
            t_amp_phase = self.xp.repeat(x_new[:, None, :], 3, axis=1)
            t_phase_ref = x_new

        tdi_amp_new = self.tdi_amp_spl(t_amp_phase, **kwargs)
        tdi_phase_new = self.tdi_phase_spl(t_amp_phase, **kwargs)
        phase_ref_new = self.phase_ref_spl(t_phase_ref, **kwargs)
        return (tdi_amp_new, tdi_phase_new, phase_ref_new)
    
    def eval_tdi(self, x_new: np.ndarray, **kwargs) -> np.ndarray:
        raise NotImplementedError
    
class TDTDIOutput(TDIOutput):
    # Optional inclusive detector labels (sub-source, 2). The underlying mode
    # fits still include the complete history of the delayed links.
    sample_support = None

    def in_sample_support(self, times):
        lo, hi = self.sample_support.T
        return (times >= lo[:, None]) & (times <= hi[:, None])


    def from_tdi_output(self, tdi_output: TDIOutput, fill_splines: Optional[bool] = False) -> TDTDIOutput:
        return TDTDIOutput(
            tdi_output.x, tdi_output.tdi_amp, tdi_output.tdi_phase, tdi_output.phase_ref, fill_splines=fill_splines, force_backend=tdi_output.backend.name.split("_")[-1]
        )

    @property
    def tdi_envelope_spl(self) -> CubicSplineInterpolant:
        """Spline of the slowly varying complex TDI envelope ``c = tdi_amp * exp(-1j * tdi_phase)``.

        Real parts are stacked on the channel axis before the imaginary parts, so the spline
        holds ``2 * nchannels`` curves per sub-source. It is rebuilt whenever ``x``,
        ``tdi_amp`` or ``tdi_phase`` are replaced.

        ``c`` is what the response actually computes at each node once the carrier
        ``phase_ref`` is removed, and it passes smoothly through a TDI transfer-function null.
        The split into ``(tdi_amp, tdi_phase)`` does not: where a mode's frequency crosses a
        null (``f ~ n / (4 L)`` for 2nd-generation TDI, ~0.03 Hz steps, reached by the
        merger-ringdown of lighter MBHs) the amplitude dips to ~0 while the phase swings by ~pi
        within one node interval. A node next to the null then carries a phase that is off by
        up to ~pi/2, and the cubic phase spline rings around it.
        """
        src = (self.x, self._tdi_amp, self._tdi_phase)
        cached = getattr(self, "_envelope_cache", None)
        if cached is None or any(a is not b for a, b in zip(cached[0], src)):
            env = self._tdi_amp * self.xp.exp(-1j * self._tdi_phase)
            spl = self.build_spline(self.x, self.xp.concatenate([env.real, env.imag], axis=-2))
            self._envelope_cache = (src, spl)
        return self._envelope_cache[1]

    def eval_tdi(self, t_new: np.ndarray, **kwargs) -> np.ndarray:
        """Evaluate the real TDI channels at ``t_new``.

        The complex envelope ``c`` (see :attr:`tdi_envelope_spl`) and the carrier ``phase_ref``
        are splined separately, and ``Re(c * exp(-1j * phase_ref))`` is returned. At the nodes this
        equals ``tdi_amp * cos(tdi_phase + phase_ref)`` exactly. With
        ``error_out_of_bounds=False``, each mode returns zero outside its fitted
        interval. An optional detector sample gate also applies at evaluation.
        """
        nchannels = self.tdi_amp.shape[-2]
        times = self.xp.broadcast_to(t_new, (self.num_bin, t_new.size)) if t_new.ndim == 1 else t_new
        valid = self.in_sample_support(times) if self.sample_support is not None else None
        if not kwargs.get("error_out_of_bounds", True):
            # A batched spline search can cross into another curve if all its
            # queries lie far outside its knots. Look up a valid knot for those
            # entries, then zero them on the original query clock.
            kwargs.pop("error_out_of_bounds")
            in_fit = (times >= self.x[:, :1]) & (times <= self.x[:, -1:])
            times = self.xp.where(in_fit, times, self.x[:, :1])
            valid = in_fit if valid is None else valid & in_fit

        t_env = self.xp.repeat(times[:, None, :], 2 * nchannels, axis=1)
        env = self.tdi_envelope_spl(t_env, **kwargs)
        phase_ref = self.phase_ref_spl(times, **kwargs)[:, None, :]
        signal = env[:, :nchannels] * self.xp.cos(phase_ref) + env[:, nchannels:] * self.xp.sin(phase_ref)
        if valid is not None:
            signal = self.xp.where(valid[:, None], signal, 0.0)
        return signal

    @property
    def t_arr(self) -> np.ndarray:
        return self.x

    
class FDTDIOutput(TDIOutput):
    def eval_tdi(self, f_new: np.ndarray, **kwargs) -> np.ndarray:
        tdi_amp_new, tdi_phase_new, phase_ref_new = self.eval_spline_vals(f_new, **kwargs)
        tdi_output = tdi_amp_new * self.xp.exp(-1j * (tdi_phase_new + phase_ref_new[:, None, :]))
        return tdi_output
    
    @property
    def f_arr(self) -> np.ndarray:
        return self.x


# TODO: make it log spaced in frequency?

class FDTDIonTheFly(TDIonTheFly):
    def __init__(self, 
        t: np.ndarray,
        amp: np.ndarray | CubicSpline_scipy | CubicSplineInterpolant,
        freq: np.ndarray | CubicSpline_scipy | CubicSplineInterpolant,
        phase_ref: np.ndarray | CubicSpline_scipy | CubicSplineInterpolant,
        *args, 
        t_input: Optional[np.ndarray] = None, 
        spline_type: int = CUBIC_SPLINE_GENERAL_SPACING,
        force_backend: str = None,
        **kwargs
    ): 
        super().__init__(*args, force_backend=force_backend, **kwargs)

        self.freq_input = freq
        self.amp_input = amp
        self.phase_ref = phase_ref

        if self.is_jax:
            # Fit the splines in JAX (derivatives pass through the fit); numpy or JAX inputs.
            assert t_input is not None, "t_input (the times of the amp / freq samples) is required."
            amp = self.xp.atleast_2d(self.xp.asarray(amp))
            freq = self.xp.atleast_2d(self.xp.asarray(freq))
            t_input = self.xp.atleast_2d(self.xp.asarray(t_input))
            if t_input.shape[0] == 1:
                t_input = self.xp.repeat(t_input, amp.shape[0], axis=0)
            self.spline_length = amp.shape[-1]
            amp = CubicSplineJAX(t_input, amp)
            freq = CubicSplineJAX(t_input, freq)

        elif isinstance(amp, np.ndarray) or isinstance(amp, cp.ndarray):
            if isinstance(amp, np.ndarray):
                assert isinstance(freq, np.ndarray) and isinstance(t, np.ndarray)
                assert t_input is not None and isinstance(t_input, np.ndarray)
            else:
                assert isinstance(freq, cp.ndarray) and isinstance(t, cp.ndarray)
                assert t_input is not None and isinstance(t_input, cp.ndarray)
            
            self.spline_length = len(freq)

            t_input = self.xp.atleast_2d(self.xp.asarray(t_input))
            
            if t_input.shape[0] == 1:
                t_input = self.xp.repeat(t_input, amp.shape[0], axis=0)

            amp = self.xp.atleast_2d(self.xp.asarray(amp))
            freq = self.xp.atleast_2d(self.xp.asarray(freq))

            # TODO: improve when gbt is fixed up
            amp = CubicSplineInterpolant(t_input.copy(), amp, force_backend=self.backend.name.split("_")[-1])
            freq = CubicSplineInterpolant(t_input.copy(), freq, force_backend=self.backend.name.split("_")[-1])
            

        elif isinstance(amp, CubicSpline_scipy):
            assert isinstance(freq, CubicSpline_scipy)
            raise NotImplementedError
            self.spline_length = freq.c.shape[-1] + 1

            freq_y = freq.c[3, :].copy()
            freq_c1 = freq.c[2, :].copy()
            freq_c2 = freq.c[1, :].copy()
            freq_c3 = freq.c[0, :].copy()

            amp_y = amp.c[3, :].copy()
            amp_c1 = amp.c[2, :].copy()
            amp_c2 = amp.c[1, :].copy()
            amp_c3 = amp.c[0, :].copy()

            # convert to pointers
            targs, twkargs = wrapper(t, freq_y, freq_c1, freq_c2, freq_c3, amp_y, amp_c1, amp_c2, amp_c3)
            (_t, _freq_y, _freq_c1, _freq_c2, _freq_c3, _amp_y, _amp_c1, _amp_c2, _amp_c3) = targs
            freq = self.backend.pyCubicSplineWrap(_t, _freq_y, _freq_c1, _freq_c2, _freq_c3, self.num_sub, self.n_params, self.spline_length, CUBIC_SPLINE_LINEAR_SPACING)
            amp = self.backend.pyCubicSplineWrap(_t, _amp_y, _amp_c1, _amp_c2, _amp_c3, self.num_sub, self.n_params, self.spline_length, CUBIC_SPLINE_LINEAR_SPACING)

        elif isinstance(amp, CubicSplineInterpolant):
            assert isinstance(freq, CubicSplineInterpolant)
            # f = freq.y, t = freq.x

        else:
            raise ValueError("# TODO: fix this.")
        
        self.t_arr = self.xp.atleast_2d(self.xp.asarray(t))
        
        self.N = self.t_arr.shape[1]

        if self.t_arr.shape[0] == 1:
            self.t_arr = self.xp.repeat(self.t_arr, self.num_sub, axis=0)

        self.dt = self.t_arr[:, 1] - self.t_arr[:, 0]
        
        self.amp = amp
        self.freq = freq

    @property
    def wave_gen(self) -> callable:
        self.cpp_amp = self.backend.CubicSplineWrap(*self.amp.cpp_class_args)
        self.cpp_freq = self.backend.CubicSplineWrap(*self.freq.cpp_class_args)
        self._wave_gen = self.backend.FDSplineTDIWaveformWrap(self.cpp_orbits, self.cpp_tdi_config, self.cpp_amp, self.cpp_freq)
        return self._wave_gen
    
    @property
    def spline_type(self) -> int:
        return self._spline_type
    
    @spline_type.setter
    def spline_type(self, spline_type: int):
        assert isinstance(spline_type, int)
        assert spline_type in [CUBIC_SPLINE_LINEAR_SPACING, CUBIC_SPLINE_LOG10_SPACING, CUBIC_SPLINE_GENERAL_SPACING]
        self._spline_type = spline_type
    
    def from_tdi_output(self, tdi_output: TDIOutput, fill_splines: Optional[bool] = False) -> FDTDIOutput:
        # TODO: remove the freq spline?
        return FDTDIOutput(
            self.freq(tdi_output.x), tdi_output.tdi_amp, tdi_output.tdi_phase, tdi_output.phase_ref, fill_splines=fill_splines, force_backend=tdi_output.backend.name.split("_")[-1]
        )
    

class GBFDTDIonTheFly(FastLISAResponseParallelModule):
    # Phase 3L.7k: needs gbgpu_<flavor> backend (carries GBTDIonTheFlyWrap).
    _BACKEND_PREFIX = "gbgpu"
    """Heterodyned frequency-domain GB TDI on the fly.

    Generates the heterodyne-shifted GB TDI directly in the frequency domain
    using a power-of-two sparse time grid. The kernel keeps all (nchannels)
    channels of the slow positive-frequency complex signal in shared memory
    at the same time, FFTs them in place, and returns
    ``X_het[bin, channel, m]`` together with ``k_f0[bin]`` and
    ``f0_grid[bin]`` mapping each FFT bin back to the dense rfft grid:
    bin ``m`` (FFT order) lands on dense rfft bin ``k_f0 + m``.

    Args:
        T (float): Observation duration in seconds. The dense rfft grid is
            implicitly ``df = 1/T``.
        t_ref (float): GB phase reference time. Must equal ``t_start``
            (asserted in __call__) so the heterodyne phase factor at the
            time origin is unity.
        N_sparse (int): Length of the sparse time grid. Must be a power of
            two. The sparse Nyquist is ``N_sparse / (2 * T)``.
        nchannels (int): 1, 2 or 3 -- usually 3 for XYZ.
        tdi_config, orbits, tdi_chan, force_backend: as in
            :class:`GBTDIonTheFly`.
    """

    def __init__(
        self,
        T: float,
        t_ref: float,
        N_sparse: int,
        num_sub: int,
        nchannels: int = 3,
        tdi_config: Optional[TDIConfig] = None,
        orbits: Optional[Orbits] = EqualArmlengthOrbits,
        tdi_chan: str = "XYZ",
        force_backend: Optional[str] = None,
    ):
        if N_sparse < 1 or (N_sparse & (N_sparse - 1)) != 0:
            raise ValueError("N_sparse must be a power of two.")
        self.T = float(T)
        self.t_ref = float(t_ref)
        self.N_sparse = int(N_sparse)
        self.num_sub = int(num_sub)
        self.nchannels = int(nchannels)
        self.n_params = 9  # amp, f0, fdot, fddot, phi0, inc, psi, lam, beta

        self.tdi_chan = tdi_chan
        super().__init__(force_backend=force_backend)

        # Reuse TDIonTheFly's orbits / tdi_config setters via a private helper:
        # build a sibling GBTDIonTheFly and steal its cpp handles.
        self._td = GBTDIonTheFly(
            self.xp.linspace(t_ref, t_ref + T, 2),  # dummy 2 points
            T, t_ref, 1.0, num_sub,
            tdi_config=tdi_config, orbits=orbits,
            tdi_chan=tdi_chan, force_backend=force_backend,
        )
        # gb_wrap exposes run_fd_wave_tdi_wrap
        self.gb_wrap = self.backend.GBTDIonTheFlyWrap(
            self._td.cpp_orbits, self._td.cpp_tdi_config, self.T, self.t_ref
        )

    @property
    def xp(self):
        return self.backend.xp

    @classmethod
    def supported_backends(cls):
        return [cls._BACKEND_PREFIX + "_" + _tmp for _tmp in cls.GPU_RECOMMENDED()]

    def __call__(
        self,
        amp, f0, fdot0, fddot0, phi0, inc, psi, lam, beta,
        t_start: float,
        convert_to_ra_dec: Optional[bool] = None,
    ):
        """Generate the heterodyne FD GB TDI for ``num_sub`` sources.

        Args:
            amp, f0, fdot0, fddot0, phi0, inc, psi, lam, beta: arrays of
                length ``num_sub``.
            t_start (float): Start of the sparse observation window in
                seconds. Must equal ``t_ref`` -- the prototype assumes a
                local time origin at the first sparse sample.
            convert_to_ra_dec (bool, optional): **Deprecated.** Sky
                coordinates are consumed in the orbits frame directly
                (default ``None`` = no conversion). ``True`` still applies
                the legacy ecliptic -> ICRS conversion but emits a
                ``DeprecationWarning``.

        Returns:
            X_het (xp.ndarray): complex shape ``(num_sub, nchannels, N_sparse)``,
                values are ``0.5 * dt_sparse * FFT[s_c]`` in FFT order.
            k_f0  (xp.ndarray): int  shape ``(num_sub,)``, dense rfft bin.
            f0_grid (xp.ndarray): double shape ``(num_sub,)``, snapped
                carrier ``k_f0 * df`` in Hz.
        """
        if abs(float(t_start) - self.t_ref) > 1e-9:
            raise ValueError(
                "GBFDTDIonTheFly assumes t_start == t_ref so the heterodyne "
                "phase factor at the time origin is unity. "
                f"Got t_start={t_start}, t_ref={self.t_ref}."
            )
        if convert_to_ra_dec:
            warn_deprecated_frame_conversion()
            lam, beta = ecliptic_to_icrs(lam, beta)

        params = self.xp.asarray(
            [amp, f0, fdot0, fddot0, phi0, inc, psi, lam, beta]
        ).T.flatten().copy()
        if len(params) != self.n_params * self.num_sub:
            raise ValueError("params length does not match num_sub * n_params.")

        X_het = self.xp.zeros(
            self.num_sub * self.nchannels * self.N_sparse, dtype=complex
        )
        k_f0_out    = self.xp.zeros(self.num_sub, dtype=self.xp.int32)
        f0_grid_out = self.xp.zeros(self.num_sub, dtype=float)

        self.gb_wrap.run_fd_wave_tdi_wrap(
            X_het, k_f0_out, f0_grid_out, params,
            float(t_start), self.T,
            self.N_sparse, self.num_sub, self.n_params, self.nchannels,
        )

        return (
            X_het.reshape(self.num_sub, self.nchannels, self.N_sparse),
            k_f0_out, f0_grid_out,
        )


class GBTDIonTheFly(TDIonTheFly):
    # Phase 3L.7k: needs gbgpu_<flavor> backend (carries GBTDIonTheFlyWrap).
    _BACKEND_PREFIX = "gbgpu"
    def __init__(self,
        t: np.ndarray,
        T: float,
        t_ref: float,
        *args,
        **kwargs
    ):
        super().__init__(*args, n_params=9, **kwargs)

        self.t_arr = self.xp.atleast_2d(self.xp.asarray(t))
        self.T = T
        self.t_ref = t_ref
        self.N = self.t_arr.shape[1]

        if self.t_arr.shape[0] == 1:
            self.t_arr = self.xp.repeat(self.t_arr, self.num_sub, axis=0)

        self.dt = self.t_arr[:, 1] - self.t_arr[:, 0]
        
    @property
    def wave_gen(self) -> callable:
        return self._wave_gen
    
    @wave_gen.setter
    def wave_gen(self, wave_gen):
        self._wave_gen = wave_gen
    
    def from_tdi_output(self, tdi_output: TDIOutput, fill_splines: Optional[bool] = False) -> FDTDIOutput:
        assert self.xp.allclose(tdi_output.x, self.t_arr)
        return TDTDIOutput(
            tdi_output.x, tdi_output.tdi_amp, tdi_output.tdi_phase, tdi_output.phase_ref, fill_splines=fill_splines, force_backend=tdi_output.backend.name.split("_")[-1]
        )
    
    @property
    def wave_gen(self) -> callable:
        self._wave_gen = self.backend.GBTDIonTheFlyWrap(self.cpp_orbits, self.cpp_tdi_config, self.T, self.t_ref)
        return self._wave_gen
    
    def __call__(self, amp, f0, fdot0, fddot0, phi0, inc, psi, lam, beta, convert_to_ra_dec: Optional[bool] = None, return_spline: bool = False) -> TDIOutput:

        if convert_to_ra_dec:
            warn_deprecated_frame_conversion()
            lam, beta = ecliptic_to_icrs(lam, beta)
        params = self.xp.asarray([amp, f0, fdot0, fddot0, phi0, inc, psi, lam, beta]).T.flatten().copy()

        assert len(params) == 9 * self.num_sub
        reshape_shape = (self.num_sub, self.tdi_config.nchannels, self.N)

        # The JAX backend exposes a pure-functional wave_gen.run_wave_tdi
        # that returns (M, tdi_amp, tdi_phase, phase_ref) directly --
        # immutable arrays, no buffer mutation -- so jax.grad / jax.jit
        # work over the full pipeline. The C++ backends keep the
        # in-place buffer signature run_wave_tdi_wrap(buffer, ...).
        if self.backend.name == self._BACKEND_PREFIX + "_jax":
            params_2d = params.reshape(self.num_sub, self.n_params)
            t_2d = self.t_arr.reshape(self.num_sub, self.N)
            _, tdi_amp_arr, tdi_phase_arr, phase_ref_arr = self.wave_gen.run_wave_tdi(
                params_2d, t_2d,
            )
            # fill_splines=False on the inner TDIOutput: gpubackendtools
            # doesn't ship a 'jax' cubic-spline backend, so building one
            # on JAX arrays would crash. Splines are a CPU-only post-step
            # for now; users wanting them should pass force_backend='cpu'
            # or pull the JAX arrays out and feed them to a CPU
            # CubicSplineInterpolant manually.
            return self.from_tdi_output(TDIOutput(
                self.t_arr,
                tdi_amp_arr,                  # (num_sub, nchannels, N)
                tdi_phase_arr,                # (num_sub, nchannels, N)
                phase_ref_arr,                # (num_sub, N)
                fill_splines=False,
                force_backend=self.backend,
            ), fill_splines=False if return_spline is False else return_spline)

        # C++ in-place path (unchanged).
        tdi_channels_arr = self.xp.zeros((self.N * self.tdi_config.nchannels * self.num_sub), dtype=complex)
        tdi_amp = self.xp.zeros((self.N * self.tdi_config.nchannels * self.num_sub), dtype=float)
        tdi_phase = self.xp.zeros((self.N * self.tdi_config.nchannels * self.num_sub), dtype=float)
        phase_ref = self.xp.zeros((self.N * self.num_sub), dtype=float)
        assert int(np.prod(self.t_arr.shape)) == self.N * self.num_sub

        self.wave_gen.run_wave_tdi_wrap(
            tdi_channels_arr,
            tdi_amp, tdi_phase,
            phase_ref,
            params, self.t_arr.flatten().copy(),
            self.N, self.num_sub, self.n_params, self.tdi_config.nchannels
        )

        return self.from_tdi_output(TDIOutput(
            self.t_arr,
            tdi_amp.reshape(reshape_shape),
            tdi_phase.reshape(reshape_shape),
            phase_ref.reshape(self.t_arr.shape),
            force_backend=self.backend
        ), fill_splines=return_spline)


class SOBBHTDIonTheFly(TDIonTheFly):
    # Phase 3L.7k: needs bbhx_<flavor> backend (carries SOBBHTDIonTheFlyWrap).
    _BACKEND_PREFIX = "bbhx"
    """Stellar-origin black-hole binary TDI on the fly.

    Mirrors :class:`GBTDIonTheFly`. The underlying C++ kernel evaluates the
    SOBBH amplitude and phase point-wise from the PN intrinsic-quantity
    expressions and feeds them through the shared LISA TDI projection.

    Parameter order on ``__call__`` (length-``num_sub`` arrays each):
        ``m1``       -- primary mass [solar masses]
        ``m2``       -- secondary mass [solar masses]
        ``s1``       -- primary aligned spin [dimensionless]
        ``s2``       -- secondary aligned spin [dimensionless]
        ``distance`` -- luminosity distance [parsecs]
        ``f_low``    -- GW frequency at ``t_ref`` [Hz]
        ``phi_c``    -- reference orbital phase [rad]
        ``inc``      -- inclination [rad]
        ``psi``      -- polarization [rad]
        ``lam``      -- ecliptic longitude [rad]
        ``beta``     -- ecliptic latitude [rad]
    """

    def __init__(self,
        t: np.ndarray,
        T: float,
        t_ref: float,
        *args,
        **kwargs
    ):
        super().__init__(*args, n_params=11, **kwargs)

        self.t_arr = self.xp.atleast_2d(self.xp.asarray(t))
        self.T = T
        self.t_ref = t_ref
        self.N = self.t_arr.shape[1]

        if self.t_arr.shape[0] == 1:
            self.t_arr = self.xp.repeat(self.t_arr, self.num_sub, axis=0)

        self.dt = self.t_arr[:, 1] - self.t_arr[:, 0]

    @property
    def wave_gen(self) -> callable:
        self._wave_gen = self.backend.SOBBHTDIonTheFlyWrap(self.cpp_orbits, self.cpp_tdi_config, self.T, self.t_ref)
        return self._wave_gen

    def from_tdi_output(self, tdi_output: TDIOutput, fill_splines: Optional[bool] = False) -> FDTDIOutput:
        assert self.xp.allclose(tdi_output.x, self.t_arr)
        return TDTDIOutput(
            tdi_output.x, tdi_output.tdi_amp, tdi_output.tdi_phase, tdi_output.phase_ref, fill_splines=fill_splines, force_backend=tdi_output.backend.name.split("_")[-1]
        )

    def __call__(self, m1, m2, s1, s2, distance, f_low, phi_c, inc, psi, lam, beta,
                 convert_to_ra_dec: Optional[bool] = None, return_spline: bool = False) -> TDIOutput:

        if convert_to_ra_dec:
            warn_deprecated_frame_conversion()
            lam, beta = ecliptic_to_icrs(lam, beta)
        params = self.xp.asarray([m1, m2, s1, s2, distance, f_low, phi_c, inc, psi, lam, beta]).T.flatten().copy()

        assert len(params) == 11 * self.num_sub
        reshape_shape = (self.num_sub, self.tdi_config.nchannels, self.N)

        # JAX branch: functional wave_gen.run_wave_tdi (see GBTDIonTheFly).
        if self.backend.name == self._BACKEND_PREFIX + "_jax":
            params_2d = params.reshape(self.num_sub, self.n_params)
            t_2d = self.t_arr.reshape(self.num_sub, self.N)
            _, tdi_amp_arr, tdi_phase_arr, phase_ref_arr = self.wave_gen.run_wave_tdi(
                params_2d, t_2d,
            )
            return self.from_tdi_output(TDIOutput(
                self.t_arr,
                tdi_amp_arr,
                tdi_phase_arr,
                phase_ref_arr,
                fill_splines=False,
                force_backend=self.backend,
            ), fill_splines=False if return_spline is False else return_spline)

        # C++ in-place path (unchanged).
        tdi_channels_arr = self.xp.zeros((self.N * self.tdi_config.nchannels * self.num_sub), dtype=complex)
        tdi_amp = self.xp.zeros((self.N * self.tdi_config.nchannels * self.num_sub), dtype=float)
        tdi_phase = self.xp.zeros((self.N * self.tdi_config.nchannels * self.num_sub), dtype=float)
        phase_ref = self.xp.zeros((self.N * self.num_sub), dtype=float)
        assert int(np.prod(self.t_arr.shape)) == self.N * self.num_sub

        self.wave_gen.run_wave_tdi_wrap(
            tdi_channels_arr,
            tdi_amp, tdi_phase,
            phase_ref,
            params, self.t_arr.flatten().copy(),
            self.N, self.num_sub, self.n_params, self.tdi_config.nchannels
        )

        return self.from_tdi_output(TDIOutput(
            self.t_arr,
            tdi_amp.reshape(reshape_shape),
            tdi_phase.reshape(reshape_shape),
            phase_ref.reshape(self.t_arr.shape),
            force_backend=self.backend
        ), fill_splines=return_spline)

class TDDenseTDIonTheFly(TDIonTheFly):
    """Template-batched TD TDI on the fly for multi-harmonic sources (EMRIs), exact phases.

    For multi-harmonic sources sharing one trajectory (EMRIs), with EXACT
    phases from the integrator's 8th-order dense output.

    Per template ``b``: the evaluation times ``t[b]`` (one common length ``N``), the
    integrator knots ``t_knots[b, :n_knots[b]]`` and DOPR853 phase coefficients
    ``phase_coeffs[b, K-1, 3, 8]`` (conventions -- massratio scaling, sign(xI0), the backwards
    offset -- already applied). Per harmonic ``s`` (templates' harmonics contiguous,
    ``sub_offsets``): integers ``sub_mkn[s] = (m, k, n)`` and a complex amplitude cubic spline
    over its template's knots, ``amp_re/amp_im[s, K-1, 4]`` (monomial coefficients in
    ``t - t_knot``). The strain term is ``amp_factor * c_s(t) * exp(-i Phi_s(t))``.

    The kernel computes the link geometry once per (template, time) and reuses it for every
    harmonic; the output is a :class:`TDTDIOutput` over all harmonics (``phase_ref`` = the pure
    carrier ``Phi_s`` at spacecraft-1 time; the amplitude's phase lands in ``tdi_phase``).

    Production: the ``EMRI_DIRECT_RESPONSE=dense`` path of
    :class:`~lisatools.sources.emri.wdm_direct.EMRIDirectWDM` (both launchers), on a
    sparse time grid. All arrays are held on the instance because the backend
    ``TDDenseTDIWaveformWrap`` keeps raw pointers to them.

    Args:
        t (array-like): ``(n_temp, N)`` evaluation times [s].
        sub_offsets (array-like): ``(n_temp + 1,)`` int harmonic offsets; template
            ``b`` owns harmonics ``sub_offsets[b]:sub_offsets[b + 1]``, ``num_sub =
            sub_offsets[-1]`` (numpy or cupy).
        sub_mkn (array-like): ``(num_sub, 3)`` int ``(m, k, n)`` per harmonic.
        t_knots (array-like): ``(n_temp, K)`` integrator knot times [s].
        n_knots (array-like): ``(n_temp,)`` int valid knots per template.
        phase_coeffs (array-like): ``(n_temp, K - 1, 3, 8)`` DOPR853 dense-output
            coefficients of the three phases.
        amp_re (array-like): ``(num_sub, K - 1, 4)`` monomial cubic coefficients of
            the amplitude's real part.
        amp_im (array-like): Same for the imaginary part.
        amp_factor (float, optional): Overall amplitude factor. Default ``1.0``.
        tdi_config (optional): As in :class:`TDIonTheFly`. Default ``None``.
        orbits (optional): As in :class:`TDIonTheFly`. Default ``None``
            (equal-arm; the global fit passes its unequal-arm orbits).
        force_backend (str, optional): ``lisatools`` backend flavor.

    Raises:
        RuntimeError: The backend module has no ``TDDenseTDIWaveformWrap``.
    """

    def __init__(self, t, sub_offsets, sub_mkn, t_knots, n_knots, phase_coeffs, amp_re, amp_im,
                 amp_factor=1.0, tdi_config=None, orbits=None, force_backend=None):
        sub_offsets = np.asarray(sub_offsets.get() if hasattr(sub_offsets, "get") else sub_offsets, dtype=np.int32)
        num_sub = int(sub_offsets[-1])
        super().__init__(1.0, num_sub, n_params=4, tdi_config=tdi_config, orbits=orbits, force_backend=force_backend)
        if self.backend.TDDenseTDIWaveformWrap is None:
            raise RuntimeError("this lisatools backend module has no TDDenseTDIWaveformWrap; rebuild it")
        xp = self.xp
        self.t = xp.ascontiguousarray(xp.asarray(t, dtype=xp.float64))
        self.n_temp, self.N = self.t.shape
        self.sub_offsets = xp.asarray(sub_offsets, dtype=xp.int32)
        sub_temp = np.repeat(np.arange(self.n_temp, dtype=np.int32), np.diff(sub_offsets))
        self.sub_temp_host = sub_temp
        self.sub_temp = xp.asarray(sub_temp, dtype=xp.int32)
        self.sub_mkn = xp.ascontiguousarray(xp.asarray(sub_mkn, dtype=xp.int32).reshape(num_sub, 3))
        self.K = int(np.asarray(t_knots.shape)[-1])
        self.t_knots = xp.ascontiguousarray(xp.asarray(t_knots, dtype=xp.float64).reshape(self.n_temp, self.K))
        self.n_knots = xp.asarray(n_knots, dtype=xp.int32)
        self.phase_coeffs = xp.ascontiguousarray(xp.asarray(phase_coeffs, dtype=xp.float64).reshape(self.n_temp, self.K - 1, 3, 8))
        self.amp_re = xp.ascontiguousarray(xp.asarray(amp_re, dtype=xp.float64).reshape(num_sub, self.K - 1, 4))
        self.amp_im = xp.ascontiguousarray(xp.asarray(amp_im, dtype=xp.float64).reshape(num_sub, self.K - 1, 4))
        self.amp_factor = float(amp_factor)
        # the wrap keeps raw pointers: these arrays live on self
        self.wave_gen = self.backend.TDDenseTDIWaveformWrap(
            self.cpp_orbits, self.cpp_tdi_config, self.n_temp, self.K, num_sub, self.amp_factor,
            self.sub_temp, self.sub_mkn.ravel(), self.n_knots, self.t_knots.ravel(),
            self.phase_coeffs.ravel(), self.amp_re.ravel(), self.amp_im.ravel())

    def _run(self, params):
        """Run the full kernel; return flat ``(chans, amp, phase, phi_ref)`` buffers.

        ``params`` is reshaped to ``(n_temp, 4)`` = ``(inc, psi, lam, beta)``. The buffers
        are ``num_sub * nchannels * N`` long (``phi_ref``: ``num_sub * N``).
        """
        xp = self.xp
        params = xp.ascontiguousarray(xp.asarray(params, dtype=xp.float64).reshape(self.n_temp, 4))
        nch = self.tdi_config.nchannels
        S, N = self.num_sub, self.N
        chans = xp.zeros(S * nch * N, dtype=complex)
        amp = xp.zeros(S * nch * N, dtype=float)
        phase = xp.zeros(S * nch * N, dtype=float)
        phi_ref = xp.zeros(S * N, dtype=float)
        self.wave_gen.run_wave_tdi_wrap(chans, amp, phase, phi_ref, params.ravel(), self.t.ravel(),
                                        self.sub_offsets, N, 4, nch)
        return chans, amp, phase, phi_ref

    def channels(self, params, sum_subs=False, stop_taper=0.0):
        """Return the raw complex TDI channels at the evaluation times.

        The exact channel is the real part (no amplitude/phase representation, so a signal
        that stops -- an in-window plunge -- keeps the TDI combination's own structure). Runs
        the channel kernel only (no amplitude/phase extraction); a backend module without
        ``run_channels_wrap`` falls back to the full kernel.

        ``stop_taper`` [s] > 0 weights every delay term by a sin^2 window on its EMISSION time that
        falls to 0 at the last knot over that span: the same window for every term, so the TDI
        cancellation holds through the stop, and each term is smooth there. Without it, a sampled
        channel keeps a net area from the terms' abrupt cuts falling between samples, which
        aliases into the lowest frequencies (``tests/test_tdi_dense.py``).

        Args:
            params (array-like): ``(n_temp, 4)`` = ``(inc, psi, lam, beta)`` per template.
            sum_subs (bool, optional): Sum each template's harmonics. Default ``False``.
            stop_taper (float, optional): Taper span [s]; ``0`` (default) is off.

        Returns:
            xp.ndarray: Complex ``(num_sub, nch, N)``, or ``(n_temp, nch, N)`` with
            ``sum_subs``.

        Raises:
            RuntimeError: ``stop_taper > 0`` on a module without ``run_channels_wrap``, or
                a compiled ``run_channels_wrap`` that predates ``stop_taper``.
        """
        xp = self.xp
        nch = self.tdi_config.nchannels
        if not hasattr(self.wave_gen, "run_channels_wrap"):          # an older module
            if stop_taper > 0:
                raise RuntimeError("TDDenseTDIonTheFly.channels(stop_taper>0) needs the compiled "
                                   "run_channels_wrap: rebuild lisatools (pip install -e . --no-build-isolation)")
            chans = self._run(params)[0].reshape(self.num_sub, nch, self.N)
            if not sum_subs:
                return chans
            return xp.stack([chans[int(a):int(b)].sum(axis=0) for a, b in
                             zip(self.sub_offsets[:-1].tolist(), self.sub_offsets[1:].tolist())])
        params = xp.ascontiguousarray(xp.asarray(params, dtype=xp.float64).reshape(self.n_temp, 4))
        rows = self.n_temp if sum_subs else self.num_sub
        chans = xp.zeros(rows * nch * self.N, dtype=complex)
        try:
            self.wave_gen.run_channels_wrap(chans, params.ravel(), self.t.ravel(), self.sub_offsets,
                                            self.N, 4, nch, int(bool(sum_subs)), float(stop_taper))
        except TypeError as exc:                                     # a module without stop_taper
            raise RuntimeError("the compiled run_channels_wrap predates stop_taper: rebuild lisatools "
                               f"(pip install -e . --no-build-isolation) ({exc})") from exc
        return chans.reshape(rows, nch, self.N)

    def __call__(self, params, return_spline: bool = True) -> "TDTDIOutput":
        """Run the kernel and return the amplitude / phase output of every harmonic.

        Args:
            params (array-like): ``(n_temp, 4)`` = ``(inc, psi, lam, beta)`` per template
                (sky in the orbits' frame).
            return_spline: Build the output's splines. Default ``True``.

        Returns:
            TDTDIOutput: On the per-harmonic time grid ``t[sub_temp]`` ``(num_sub, N)``,
            ``tdi_amp`` / ``tdi_phase`` ``(num_sub, nch, N)``, ``phase_ref`` ``(num_sub, N)``.
        """
        nch = self.tdi_config.nchannels
        S, N = self.num_sub, self.N
        chans, amp, phase, phi_ref = self._run(params)
        x = self.t[self.sub_temp]
        return TDTDIOutput(x, amp.reshape(S, nch, N), phase.reshape(S, nch, N), phi_ref.reshape(S, N),
                           fill_splines=return_spline, force_backend=self.backend.name.split("_")[-1])

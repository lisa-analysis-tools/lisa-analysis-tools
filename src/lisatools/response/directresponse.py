"""The response in the time domain: from a sampled h+ and hx to the TDI channels X, Y, Z."""

__all__ = [
    "ecliptic_to_icrs", "icrs_to_ecliptic", "pyResponseTDI", "ResponseWrapper",
]

from multiprocessing.sharedctypes import Value
import numpy as np
from typing import Optional, List
import warnings
from typing import Tuple
from copy import deepcopy

import os
import time
import h5py

from scipy.interpolate import CubicSpline

from lisatools.detector import EqualArmlengthOrbits, Orbits
from lisatools.utils.utility import AET, asnumpy

from ..utils.citations import REFERENCE, Citable
from ..utils.parallelbase import LISAToolsParallelModule
from .tdiconfig import TDIConfig

from ..utils.constants import YRSID_SI  # lisaconstants ASTRONOMICAL_YEAR


def get_factorial(n):
    fact = 1

    for i in range(1, n + 1):
        fact = fact * i

    return fact


from math import factorial

factorials = np.array([factorial(i) for i in range(30)])

from ..utils.constants import C_SI as _C_SI

C_inv = 1.0 / _C_SI  # 3.3356409519815204e-09, the C side's C_inv


from ..utils.exceptions import BatchNotLaunchable
from ..utils.optional import optional_import

# ...existing code...
def ecliptic_to_icrs(lambda_ecl, beta_ecl):
    """
    Convert ecliptic coordinates (lambda, beta) in radians to ICRS (RA, Dec) in radians.

    Parameters
    ----------
    lambda_ecl, beta_ecl : float or array-like
        Ecliptic longitude (lambda) and latitude (beta) in radians.

    Returns
    -------
    ra, dec : tuple
        Right ascension and declination in radians (same shape as inputs).
    """
    SkyCoord = optional_import("astropy.coordinates", "globalfit").SkyCoord
    u = optional_import("astropy.units", "globalfit")

    ecl = SkyCoord(lon=lambda_ecl * u.rad, lat=beta_ecl * u.rad, frame='barycentrictrueecliptic')
    icrs = ecl.transform_to('icrs')
    return icrs.ra.rad, icrs.dec.rad


def icrs_to_ecliptic(ra, dec):
    """Convert ICRS coordinates (ra, dec) to ecliptic coordinates (lambda, beta)."""

    SkyCoord = optional_import("astropy.coordinates", "globalfit").SkyCoord
    u = optional_import("astropy.units", "globalfit")

    icrs_coord = SkyCoord(ra=ra * u.rad, dec=dec * u.rad, frame='icrs')
    ecliptic_coord = icrs_coord.barycentrictrueecliptic

    lambda_ecl = ecliptic_coord.lon.rad
    beta_ecl = ecliptic_coord.lat.rad

    return lambda_ecl, beta_ecl


def warn_deprecated_frame_conversion(stacklevel: int = 3) -> None:
    """Warn that per-call ``convert_to_ra_dec=True`` is deprecated.

    Sky coordinates are consumed in the orbits frame directly (matching
    the TDI-on-the-fly handling); the sprint runs everything in the SSB
    ecliptic frame with orbits loaded as ``frame="ecliptic"``. Callers
    that still sample in the ecliptic frame against ICRS-frame orbits can
    keep passing ``convert_to_ra_dec=True`` for now, but should migrate
    to orbit-frame coordinates (see ``Orbits.frame``).
    """
    warnings.warn(
        "convert_to_ra_dec=True is deprecated: sky coordinates are now "
        "consumed in the orbits frame directly (matching the "
        "TDI-on-the-fly handling). Load orbits in the frame you sample "
        "in (e.g. frame='ecliptic') and drop this kwarg.",
        DeprecationWarning,
        stacklevel=stacklevel,
    )


def _check_orbits(orbits, backend_name: Optional[str] = None) -> None:
    """A ``TypeError`` if ``orbits`` are no orbits, a ``ValueError`` if they are not on ``backend_name``."""
    if not isinstance(orbits, Orbits):
        what = f"the class {orbits.__name__}, without ()" if isinstance(orbits, type) else type(orbits).__name__
        raise TypeError(f"orbits must be orbits of lisatools.detector, for example EqualArmlengthOrbits(); got {what}.")
    if backend_name is not None and orbits.backend.name.split("_")[-1] != backend_name.split("_")[-1]:
        raise ValueError(f"The orbits are on the backend {orbits.backend.name!r} and the response is on "
                         f"{backend_name!r}. Make both with the same force_backend.")


class pyResponseTDI(LISAToolsParallelModule, Citable):
    """Class container for fast LISA response function generation.

    The class computes the generic time-domain response function for LISA.
    It takes LISA constellation orbital information as input and properly determines
    the response for these orbits numerically. This includes both the projection
    of the gravitational waves onto the LISA constellation arms and combinations \
    of projections into TDI observables. The methods and maths used can be found
    [here](https://arxiv.org/abs/2204.06633).

    This class is also GPU-accelerated, which is very helpful for Bayesian inference
    methods.

    Args:
        sampling_frequency (double): The sampling rate in Hz.
        num_pts (int): Number of points to produce for the final output template.
        order (int, optional): Order of Lagrangian interpolation technique. Lower orders
            will be faster. The user must make sure the order is sufficient for the
            waveform being used. (default: 25)
        tdi (str or list, optional): TDI setup. Currently, the stock options are
            :code:`'1st generation'` and :code:`'2nd generation'`. Or the user can provide
            a list of tdi_combinations of the form
            :code:`{"link": 12, "links_for_delay": [21, 13, 31], "sign": 1, "type": "delay"}`.
            :code:`'link'` (`int`) the link index (12, 21, 13, 31, 23, 32) for the projection (:math:`y_{ij}`).
            :code:`'links_for_delay'` (`list`) are the link indexes as a list used for delays
            applied to the link projections.
            ``'sign'`` is the sign in front of the contribution to the TDI observable. It takes the value of `+1` or `-1`.
            ``type`` is optional, and has to be ``"delay"``.
            (default: ``"1st generation"``)
        orbits (:class:`Orbits`, optional): Orbits class from LISA Analysis Tools. Works with LISA Orbits 
            outputs: ``lisa-simulation.pages.in2p3.fr/orbits/``.
            (default: :class:`EqualArmlengthOrbits`)
        tdi_chan (str, optional): Which TDI channel combination to return. Choices are :code:`'XYZ'`,
            :code:`AET`, or :code:`AE`. (default: :code:`'XYZ'`)
        tdi_orbits (:class:`Orbits`, optional): The orbits for the delays of the TDI. They have to be
            ``orbits``: the compiled code has one set of orbits. Other ones are an error.
        force_backend (str, optional): If given, run this class on the requested backend. 
            Options are ``"cpu"``, ``"cuda11x"``, ``"cuda12x"``, ``"cuda13x"``. (default: ``None``)

    Attributes:
        A_in (xp.ndarray): Array containing y values for linear spline of A
            during Lagrangian interpolation.
        buffer_integer (int): Self-determined buffer necesary for the given
            value for :code:`order`.
        channels_no_delays (2D np.ndarray): Carrier of link index and sign information
            for arms that do not get delayed during TDI computation.
        deps (double): The spacing between Epsilon values in the interpolant
            for the A quantity in Lagrangian interpolation. Hard coded to
            1/(:code:`num_A` - 1).
        dt (double): Inverse of the sampling_frequency.
        E_in (xp.ndarray): Array containing y values for linear spline of E
            during Lagrangian interpolation.
        half_order (int): Half of :code:`order` adjusted to be :code:`int`.
        link_inds (xp.ndarray): Link indexes for delays in TDI.
        link_space_craft_0_in (xp.ndarray): Link indexes for receiver on each
            arm of the LISA constellation.
        link_space_craft_1_in (xp.ndarray): Link indexes for emitter on each
            arm of the LISA constellation.
        nlinks (int): The number of links in the constellation. Typically 6.
        num_A (int): Number of points to use for A spline values used in the Lagrangian
            interpolation. This is hard coded to 1001.
        num_channels (int): 3.
        num_pts (int): Number of points to produce for the final output template.
        order (int): Order of Lagrangian interpolation technique.
        sampling_frequency (double): The sampling rate in Hz.
        tdi (str or list): TDI setup.
        tdi_buffer (int): The buffer necessary for all information needed at early times
            for the TDI computation. This is set to 200.
        xp (obj): Either Numpy or Cupy.

    """

    def __init__(
        self,
        sampling_frequency,
        num_pts,
        order=25,
        tdi="1st generation",
        orbits: Optional[Orbits] = None,
        tdi_orbits: Optional[Orbits] = None,
        tdi_chan="XYZ",
        force_backend=None,
    ):

        # setup all quantities
        self.sampling_frequency = sampling_frequency
        self.dt = 1 / sampling_frequency
        self.tdi_buffer = 200

        self.num_pts = num_pts

        # Lagrangian interpolation setup
        self.order = order
        self.buffer_integer = self.order * 2 + 1
        self.half_order = int((order + 1) / 2)

        # setup TDI information. ``_init_TDI_delays`` (and the C++ binding
        # below) expects ``self.tdi`` to be a :class:`TDIConfig` instance,
        # so promote string / list inputs here for backwards compatibility
        # with callers that still pass ``tdi="1st generation"``.
        if not isinstance(tdi, TDIConfig):
            tdi = TDIConfig(tdi, force_backend=force_backend)
        if tdi_chan not in ("XYZ", "AET", "AE"):
            raise ValueError(f"tdi_chan must be 'XYZ', 'AET' or 'AE'; got {tdi_chan!r}.")
        self.tdi = tdi
        self.tdi_chan = tdi_chan

        super().__init__(force_backend=force_backend)

        # prepare the interpolation of A and E in the Lagrangian interpolation
        self._fill_A_E()

        # setup orbits
        self.response_orbits = orbits

        if tdi_orbits is None:
            tdi_orbits = self.response_orbits

        self.tdi_orbits = tdi_orbits

        if self.num_pts * self.dt > self.response_orbits.t_base.max():
            warnings.warn(
                "Input number of points is longer in time than available orbital information. Trimming to fit orbital information."
            )
            self.num_pts = int(self.response_orbits.t_base.max() / self.dt)

        # setup spacecraft links indexes

        self.tdi_config = self.tdi
        
        # setup TDI info
        self._init_TDI_delays()

        # initialize the cpp holders of orbit and other information
        # self.cpp_response.add_orbit_information(*self.check_add_orbit_args(*self.response_orbits.pycppdetector_args))
        # self.cpp_response.add_tdi_config(*self.tdi_config.pytdiconfig_args)

        self.cpp_orbits = self.backend.OrbitsWrap(*self.response_orbits.pycppdetector_args)
        self.cpp_tdi_config = self.backend.TDIConfigWrap(*self.tdi_config.pytdiconfig_args)
        self.cpp_response = self.backend.LISAResponseWrap(self.cpp_orbits, self.cpp_tdi_config)

        # batched-response state (feat-batching, 2026-06). ``batch_size``
        # defaults to a single source; ``get_projections`` updates it (and
        # ``t0_arr``) per call. ``y_gw_flat``/``t_arr_proj`` start unset so
        # ``get_tdi_delays`` can detect "projections not yet computed".
        self.y_gw_flat = None
        self.t_arr_proj = None
        self.batch_size = 1
        self.t0_arr = self.xp.zeros(1, dtype=self.xp.float64)
        self.tdi_start_ind = int(10000.0 / self.dt)  # the default t_buffer of ``get_projections``

    def check_add_orbit_args(self, *args):
        """Check orbit arguments for adherence to cpp Orbits class.
        
        Args are supposed to be [dt, N,  n_arr, L_arr,  x_arr, links, sc_r,  sc_e, armlength].

        Args:
            *args (tuple): Arguments for cpp Orbits class.
            
        """
        num_links = len(self.response_orbits.LINKS)
        right = (
            len(args) == 9 and isinstance(args[0], float) and isinstance(args[1], int)
            and all(isinstance(arr, self.xp.ndarray) and arr.dtype == float for arr in args[2:5])
            and all(len(arr) == num_links for arr in args[5:8]) and isinstance(args[8], float)
        )
        if not right:
            raise ValueError("The arguments must be [dt, N, n_arr, L_arr, x_arr, links, sc_r, sc_e, armlength]: floats, "
                             f"an int, three float arrays, and {num_links} links; got "
                             f"{[type(arg).__name__ for arg in args]}.")

        return args
    
    @property
    def cpp_response(self):
        if self._cpp_response is None:
            raise ValueError("Must add cpp_response and add orbit information.")
        return self._cpp_response

    @cpp_response.setter
    def cpp_response(self, cpp_response):
        self._cpp_response = cpp_response

    @property
    def response_gen(self) -> callable:
        """CPU/GPU function for generating the projections."""
        return self.cpp_response.get_response_wrap

    @property
    def tdi_gen(self) -> callable:
        """CPU/GPU function for generating tdi."""
        return self.cpp_response.get_tdi_delays_wrap
    
    @property
    def xp(self) -> object:
        return self.backend.xp

    @property
    def response_orbits(self) -> Orbits:
        """Response function orbits."""
        return self._response_orbits

    @response_orbits.setter
    def response_orbits(self, orbits: Orbits) -> None:
        """Set response orbits."""

        if orbits is None:
            # Inherit THIS response's backend. A bare EqualArmlengthOrbits()
            # auto-selects a CUDA backend on any cupy-equipped machine, which
            # then mismatches a CPU response and trips the tdi_orbits
            # same-backend assertion below (it propagates here via
            # ``tdi_orbits = self.response_orbits`` when tdi_orbits is None).
            orbits = EqualArmlengthOrbits(force_backend=self.backend)

        _check_orbits(orbits)

        self._response_orbits = deepcopy(orbits)  # configures lazily on first use

    @property
    def tdi_orbits(self) -> Orbits:
        """TDI function orbits: those of the response."""
        return self._tdi_orbits

    @tdi_orbits.setter
    def tdi_orbits(self, orbits: Orbits) -> None:
        """Set TDI orbits. The compiled code knows only :attr:`response_orbits`, so they must be the same."""

        if orbits is None:
            # Match this response's backend (see response_orbits setter) so the
            # same-backend assertion below holds instead of auto-selecting CUDA.
            orbits = EqualArmlengthOrbits(force_backend=self.backend)

        _check_orbits(orbits, self.backend.name)
        ours = self.response_orbits
        if orbits is not ours and any(
            getattr(orbits, name, None) != getattr(ours, name, None) for name in ("filename", "t0", "armlength")
        ):
            raise ValueError(
                f"tdi_orbits ({type(orbits).__name__}, {os.path.basename(orbits.filename)}) are not the orbits of the response "
                f"({type(ours).__name__}, {os.path.basename(ours.filename)}). The delays of the TDI are computed with the orbits of the "
                "response; other ones would have no effect."
            )

        self._tdi_orbits = deepcopy(orbits)  # configures lazily on first use

    @property
    def tdi_channels(self) -> str:
        """The channels that come out: ``"XYZ"``, ``"AET"`` or ``"AE"``."""
        return self.tdi_chan

    @property
    def tdi_generation(self) -> Optional[int]:
        """The generation of the TDI, 1 or 2; ``None`` for a list of terms."""
        return self.tdi.generation

    @classmethod
    def module_references(cls):
        """The package, and the paper on the response."""
        return [REFERENCE.LISATOOLS_PACKAGE, REFERENCE.LISA_RESPONSE_KATZ_2022]

    @classmethod
    def supported_backends(cls):
        # Phase 3L.7l holdout (fixed 2026-06-05): switch from the stale
        # `fastlisaresponse_<flavor>` prefix to the canonical
        # `_BACKEND_PREFIX` ("lisatools" via LISAToolsParallelModule).
        return [cls._BACKEND_PREFIX + "_" + _tmp for _tmp in cls.GPU_RECOMMENDED()]

    def _fill_A_E(self):
        """Set up A and E terms inside the Lagrangian interpolant"""

        factorials = np.asarray([float(get_factorial(n)) for n in range(40)])

        # base quantities for linear interpolant over A
        self.num_A = 1001
        self.deps = 1.0 / (self.num_A - 1)

        eps = np.arange(self.num_A) * self.deps

        h = self.half_order

        denominator = factorials[h - 1] * factorials[h]

        # prepare A
        A_in = np.zeros_like(eps)
        for j, eps_i in enumerate(eps):
            A = 1.0
            for i in range(1, h):
                A *= (i + eps_i) * (i + 1 - eps_i)

            A /= denominator
            A_in[j] = A

        self.A_in = self.xp.asarray(A_in)

        # prepare E
        E_in = self.xp.zeros((self.half_order,))

        for j in range(1, self.half_order):
            first_term = factorials[h - 1] / factorials[h - 1 - j]
            second_term = factorials[h] / factorials[h + j]
            value = first_term * second_term
            value = value * (-1.0) ** j
            E_in[j - 1] = value

        self.E_in = self.xp.asarray(E_in)

    def _init_TDI_delays(self):
        """Initialize TDI specific information"""

        # setup the actual TDI combination
        # if self.tdi in ["1st generation", "2nd generation"]:
        #     # tdi 1.0
        #     tdi_combinations = [
        #         {"link": 13, "links_for_delay": [], "sign": +1},
        #         {"link": 31, "links_for_delay": [13], "sign": +1},
        #         {"link": 12, "links_for_delay": [13, 31], "sign": +1},
        #         {"link": 21, "links_for_delay": [13, 31, 12], "sign": +1},
        #         {"link": 12, "links_for_delay": [], "sign": -1},
        #         {"link": 21, "links_for_delay": [12], "sign": -1},
        #         {"link": 13, "links_for_delay": [12, 21], "sign": -1},
        #         {"link": 31, "links_for_delay": [12, 21, 13], "sign": -1},
        #     ]

        #     if self.tdi == "2nd generation":
        #         # tdi 2.0 is tdi 1.0 + additional terms
        #         tdi_combinations += [
        #             {"link": 12, "links_for_delay": [13, 31, 12, 21], "sign": +1},
        #             {"link": 21, "links_for_delay": [13, 31, 12, 21, 12], "sign": +1},
        #             {
        #                 "link": 13,
        #                 "links_for_delay": [13, 31, 12, 21, 12, 21],
        #                 "sign": +1,
        #             },
        #             {
        #                 "link": 31,
        #                 "links_for_delay": [13, 31, 12, 21, 12, 21, 13],
        #                 "sign": +1,
        #             },
        #             {"link": 13, "links_for_delay": [12, 21, 13, 31], "sign": -1},
        #             {"link": 31, "links_for_delay": [12, 21, 13, 31, 13], "sign": -1},
        #             {
        #                 "link": 12,
        #                 "links_for_delay": [12, 21, 13, 31, 13, 31],
        #                 "sign": -1,
        #             },
        #             {
        #                 "link": 21,
        #                 "links_for_delay": [12, 21, 13, 31, 13, 31, 12],
        #                 "sign": -1,
        #             },
        #         ]

        # elif isinstance(self.tdi, list):
        #     tdi_combinations = self.tdi

        # else:
        #     raise ValueError(
        #         "tdi kwarg should be '1st generation', '2nd generation', or a list with a specific tdi combination."
        #     )
        # self.tdi_combinations = tdi_combinations

        assert isinstance(self.tdi, TDIConfig)

    @property
    def y_gw(self):
        """Projections along the arms"""
        raw = self.y_gw_flat.reshape(self.batch_size, self.nlinks, -1)
        return raw[0] if self.batch_size == 1 else raw

    def _data_time_check(
        self, t_data: np.ndarray, input_in: np.ndarray, t0_arr: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:

        # remove input data that goes beyond orbital information. ``t_data`` is
        # the shared relative time array (starts at 0); the per-source absolute
        # time is ``t_data + t0_arr``. Trim to the worst-case across the batch.
        t_orbit_max = float(self.response_orbits.t.max())
        if bool(
            self.xp.any((t_data + t0_arr.reshape(-1, 1)).max(axis=-1) > t_orbit_max)
        ):
            warnings.warn(
                "Input waveform is longer than available orbital information. Trimming to fit orbital information."
            )

            # WORST CASE ACROSS THE BATCH, not "last True in row-major order".
            #
            # ``where`` on a 2-D array returns (rows, cols) in row-major order,
            # so ``[1][-1]`` was the last valid column of the LAST ROW that had
            # any -- which depends on how the rows happen to be ORDERED, not on
            # which row is most constrained. Two batches with the same members
            # in a different order trimmed to different lengths, and a walker's
            # likelihood then depended on its position in the batch: measured as
            # a 1.5625e-02 nat shift that appeared when a batch was reordered.
            # For a sampler that is fatal -- detailed balance requires a
            # proposal to score the same however it was grouped.
            #
            # ``t_data`` is increasing, so the condition is a prefix per row and
            # the row-wise count IS that row's valid length. The batch must fit
            # every row, hence the minimum.
            _fits = (t_data.reshape(1, -1) + t0_arr.reshape(-1, 1)) <= t_orbit_max
            max_ind = int(_fits.sum(axis=-1).min())

            t_data = t_data[:max_ind]
            input_in = input_in[:, :max_ind]
        return (t_data, input_in)

    def get_projections(self, input_in, lam, beta, t0_shift_to_data=0.0, t0=0.0, t_buffer=10000.0, run_async=False):
        """Compute projections of GW signal on to LISA constellation.

        Supports a single source or a batch (feat-batching, 2026-06): a true
        batched CUDA kernel processes all sources in parallel along the grid
        ``z`` dimension. A single source is just ``batch_size == 1``.

        Args:
            input_in (xp.ndarray): Input complex time-domain signal,
                :math:`h_+ + ih_x`. Shape ``(num_pts,)`` for a single source or
                ``(batch_size, num_pts)`` for a batch. CuPy array on the GPU.
            lam (double or array): Ecliptic Longitude in radians. Scalar, or an
                array of length ``batch_size`` for a batch.
            beta (double or array): Ecliptic Latitude in radians. Scalar or
                length-``batch_size`` array.
            t0 (double or array): Absolute start time(s) in seconds. Scalar or
                length-``batch_size`` array.
            t_buffer (double, optional): Buffer time from ``t0``. The start of
                the waveform is garbage because of the delays and interpolation
                towards earlier times; ``t_buffer`` says where to start.
            run_async (bool, optional): If True, use async device allocs/streams.
                (Default: ``False``)

        Raises:
            ValueError: If ``t_buffer`` is not large enough, the numbers of waveforms and sky
                positions differ, or a waveform (as far as the orbits go) is shorter than ``num_pts``.
        """
        # --- batch detection (scalar lam/beta -> batch_size 1) ---
        lam = self.xp.atleast_1d(self.xp.asarray(lam, dtype=self.xp.float64))
        beta = self.xp.atleast_1d(self.xp.asarray(beta, dtype=self.xp.float64))
        batch_size = len(lam)

        # ``t_arr`` below is ONE relative evaluation grid shared by the whole
        # batch, and t0_shift_to_data (the sub-sample data-grid alignment) has
        # to live on it -- it cannot be folded into the per-source ``t0_arr``,
        # because the kernel indexes the waveform array via ``delay - t0_arr``
        # and the shift would cancel itself out (see the note below). So a
        # batch can only be launched together if every source needs the SAME
        # sub-sample alignment. Callers hand us a per-source array; collapse it
        # when it is uniform and refuse when it is not, rather than silently
        # broadcasting a 2-D eval grid into code that indexes ``t_arr[0]``.
        _shift = np.atleast_1d(np.asarray(asnumpy(t0_shift_to_data), dtype=np.float64))
        # This refusal is the reason an MCMC-shaped batch cannot be launched:
        # t_merger varies continuously per walker, so every walker needs a
        # different sub-sample alignment and the batch is rejected. That costs
        # sampling the entire batched speedup, so the obvious shortcut was
        # tried and REFUTED -- do not retry it.
        #
        # MEASURED (8 sampler-shaped points, short config, SNR 3103): forcing
        # one shared shift (the batch mean) launches fine and gives
        # max |dlogL| = 3.6e+05 against the per-source serial answer, i.e.
        # 3.8e-2 of SNR^2. The observed shift spread was 9.62 s against
        # dt = 10 s -- the full (-dt/2, dt/2] range, because the offset is a
        # continuous function of t_merger. Bucketing walkers by shift is
        # equally useless for the same reason: one walker per bucket.
        #
        # The two options that survive both live upstream of here: generate
        # each waveform on a grid-ALIGNED time array so every shift is zero
        # (waveform stage), or split ``t0_arr`` into an evaluation offset and a
        # waveform-index offset in the kernel (LISAResponse.cu:557 and :606 are
        # the two use sites) so a per-source shift becomes expressible.
        if _shift.size > 1 and not np.allclose(_shift, _shift[0], rtol=0.0, atol=1e-12):
            # BatchNotLaunchable, not ValueError: this is a statement about
            # THIS batch's geometry, not about the arguments being wrong, and
            # callers need to distinguish it from a genuine failure so they can
            # fall back to per-source evaluation without masking real bugs.
            raise BatchNotLaunchable(
                "pyResponseTDI batched projections need one shared sub-sample "
                "alignment: t0_shift_to_data must be identical across the "
                f"batch, got spread {float(_shift.max() - _shift.min()):.6e} s "
                f"over {_shift.size} sources. Sources whose start times differ "
                "by a non-integer number of samples cannot share a launch -- "
                "evaluate them in separate calls."
            )
        t0_shift_to_data = float(_shift[0])

        if not np.abs(t0_shift_to_data) < self.dt:
            raise ValueError(
                f"t0_shift_to_data = {t0_shift_to_data} s must be less than the data time step, dt = {self.dt} s. Put "
                "whole steps into t0."
            )
        # t0_arr is the waveform/parameter reference time = the EXACT start of the input
        # waveform. t0_shift_to_data (the sub-sample data-grid alignment) must NOT be baked
        # in here; it belongs only on the evaluation grid (t_arr, below). The kernels index
        # the waveform array via ``delay - t0_arr``, so a shift baked into t0_arr cancels
        # against the same shift in the eval time and the waveform ends up sampled off the
        # data grid by t0_shift_to_data.
        # ascontiguousarray, NOT asarray. The kernels receive a bare base
        # pointer and read it at UNIT stride
        # (LISAResponse.cu:557 `t0_offset = t0_arr[batch_ind]`, :606
        # `t = t_data[i] + t0_arr[batch_ind]`), and the nanobind alias carries
        # no nb::c_contig (binding_flr.hpp:23) while the length check validates
        # only .size() (binding_flr.hpp:45-58). ``asarray`` on a float64 array
        # is a no-op, so a strided view was passed straight through.
        #
        # _apply_response hands us t0 = shifted_t_arr[:, 0]: a COLUMN of the
        # (batch, num_pts) time grid, stride num_pts*8. Read at unit stride
        # that is shifted_t_arr[0, 0:B] -- source 0's first B TIME SAMPLES --
        # so source k was evaluated at t0 + k*dt instead of its own t0. Source
        # 0 was correct (element 0 is at the same address for any stride) and
        # the error grew linearly with k because that row is a uniform time
        # grid. Measured: 1.245e-5 relative per source index in y_gw, which is
        # the constellation geometry retarded by k*dt.
        t0_arr = self.xp.ascontiguousarray(
            self.xp.atleast_1d(self.xp.asarray(t0, dtype=np.float64))
        )
        if t0_arr.ndim == 1 and t0_arr.shape[0] == 1:
            # broadcast a shared t0 across the batch
            t0_arr = t0_arr.repeat(batch_size)
        self.batch_size = batch_size

        self.tdi_start_ind = int(t_buffer / self.dt)
        # get necessary buffer for TDI
        self.check_tdi_buffer = int(100.0 * self.sampling_frequency) + 4 * self.order

        tmp_orbits = deepcopy(self.response_orbits.x_base)
        self.projection_buffer = (
            int(
                (
                    np.sum(
                        tmp_orbits.copy() * tmp_orbits.copy(),
                        axis=-1,
                    )
                    ** (1 / 2)
                ).max()
                * C_inv
            )
            + 4 * self.order
        )
        self.projections_start_ind = self.tdi_start_ind - 2 * self.check_tdi_buffer

        if self.projections_start_ind < self.projection_buffer:
            raise ValueError(
                "Need to increase t_buffer. The initial buffer is not large enough."
            )

        # --- promote input_in to (batch_size, num_pts) ---
        input_in = self.xp.asarray(input_in)
        if input_in.ndim == 1:
            input_in = input_in.reshape(1, -1)
        if input_in.shape[0] != batch_size:
            raise ValueError(f"There are {input_in.shape[0]} waveforms (input_in) and {batch_size} sky positions (lam).")
        num_inputs_per_source = num_given = input_in.shape[1]
        self.num_total_points = num_inputs_per_source

        # shared relative evaluation grid; per-source absolute eval time is t_arr + t0_arr
        # inside the kernel. t0_shift_to_data (data-grid alignment) lives HERE on the eval
        # grid -> the kernel evaluates arange(N)*dt + t0_arr + t0_shift_to_data, while still
        # indexing the waveform array relative to the unshifted t0_arr (its exact start).
        # (t_arr + t0_arr is numerically unchanged vs. the old split, so the output grid and
        # _data_time_check are unaffected; only the waveform-array sampling is corrected.)
        t_arr = (self.xp.arange(num_inputs_per_source, dtype=self.xp.float64) * self.dt
                 + t0_shift_to_data)
        t_arr, input_in = self._data_time_check(t_arr, input_in, t0_arr)
        # A waveform LONGER than the data grid is cut to num_pts (2026-10-19:
        # FEW on the 7.5 d all_sources_lite grid returns num_pts + 1 samples,
        # and the TDI stage requires the projection grid to be exactly num_pts
        # long -- "t_arr: ... Should be 129600. It's length is 129601"). Both
        # kernels only ever read EARLIER samples, so a trailing extra sample
        # could never have contributed to the output.
        t_arr = t_arr[: self.num_pts]
        input_in = input_in[:, : self.num_pts]
        num_inputs_per_source = input_in.shape[1]

        if num_inputs_per_source < self.num_pts:
            raise ValueError(
                f"The response needs num_pts = {self.num_pts} points of the waveform, and "
                + (f"the orbits end after {num_inputs_per_source} of them, at {self.response_orbits.t.max()} s. Use "
                   "longer orbits, or shorter data." if num_inputs_per_source < num_given
                   else f"there are only {num_given}.")
            )

        # --- batched sky vectors (flat: batch_size * 3) ---
        k_in = self.xp.zeros(batch_size * 3, dtype=self.xp.float64)
        u_in = self.xp.zeros(batch_size * 3, dtype=self.xp.float64)
        v_in = self.xp.zeros(batch_size * 3, dtype=self.xp.float64)

        cb = self.xp.cos(beta)
        sb = self.xp.sin(beta)
        cl = self.xp.cos(lam)
        sl = self.xp.sin(lam)

        v_in[0::3] = -sb * cl
        v_in[1::3] = -sb * sl
        v_in[2::3] = cb
        u_in[0::3] = sl
        u_in[1::3] = -cl
        u_in[2::3] = 0.0
        k_in[0::3] = -cb * cl
        k_in[1::3] = -cb * sl
        k_in[2::3] = -sb

        self.nlinks = 6
        input_flat = input_in.reshape(-1)  # (batch_size * num_inputs_per_source,)

        # Size y_gw by what the KERNEL indexes, not by self.num_pts. The kernel
        # is handed num_inputs_per_source as its num_delays (below) and writes
        # y_gw[batch_ind * NLINKS * num_delays + link_i * num_delays + i]
        # (LISAResponse.cu). The assert above only requires
        # num_inputs_per_source >= self.num_pts, so any config where they
        # differ overruns the buffer by 6 * batch_size * (difference) doubles --
        # linear in batch size, and silent on GPU, where
        # return_pointer_and_check_length skips its length check entirely under
        # __CUDA_COMPILATION__ (binding_flr.hpp).
        #
        # Measured equal in every config exercised here (stock 1 yr, 0.25 yr,
        # 0.125 yr: 264485/264485, 264485/264485, 238618/238618), so this is
        # byte-identical today and a guard against the case that is not.
        y_gw = self.xp.zeros(
            batch_size * self.nlinks * num_inputs_per_source, dtype=self.xp.float64
        )
        self.response_gen(
            y_gw,
            t_arr,
            k_in,
            u_in,
            v_in,
            self.dt,
            num_inputs_per_source,
            input_flat,
            num_inputs_per_source,
            self.order,
            self.sampling_frequency,
            self.buffer_integer,
            self.A_in,
            self.deps,
            len(self.A_in),
            self.E_in,
            self.projections_start_ind,
            t0_arr,
            batch_size,
            run_async,
        )

        self.t_arr_proj = t_arr
        self.t0_arr = t0_arr
        self.y_gw_flat = y_gw
        # The per-link stride the kernel above wrote y_gw with; TDI_delay reads
        # input_links at ``link * num_inputs + jj`` with this as num_inputs.
        self.y_gw_length = num_inputs_per_source

    @property
    def XYZ(self):
        """Return links as an array"""
        raw = self.delayed_links_flat.reshape(self.batch_size, 3, -1)
        return raw[0] if self.batch_size == 1 else raw

    def get_tdi_delays(self, t_arr=None, y_gw=None, run_async=False):
        """Get TDI combinations from projections.

        This functions generates the TDI combinations from the projections
        computed with ``get_projections``. It can return XYZ, AET, or AE depending
        on what was input for ``tdi_chan`` into ``__init__``. Batched
        (feat-batching, 2026-06): when ``get_projections`` was run on a batch,
        each returned channel has shape ``(batch_size, num_pts)``.

        Args:
            t_arr (xp.ndarray, optional): Time array. Only provide when entering
                ``y_gw`` directly; otherwise the projection time array is reused.
            y_gw (xp.ndarray, optional): Projections along the arms (single
                source), 2D with shape ``(nlinks, num_pts)``. The link order is
                ``orbits.LINKS``. (Default: ``None``) The first and the last ``t_buffer`` seconds
                of the last :meth:`get_projections` (10000 s before one) have no TDI.
            run_async (bool, optional): If True, use async device allocs/streams.
                (Default: ``False``)

        Returns:
            tuple: (X,Y,Z) or (A,E,T) or (A,E). Each entry is ``(num_pts,)`` for
            a single source or ``(batch_size, num_pts)`` for a batch.

        Raises:
            ValueError: If ``tdi_chan`` is not one of the options, or ``t_arr`` and ``y_gw`` do not have
                the shapes above.
        """
        # y_gw entered directly -> always a single source.
        if y_gw is not None:
            if y_gw.shape != (len(self.response_orbits.LINKS), self.num_pts):
                raise ValueError(f"y_gw must have the shape (link, time), {(len(self.response_orbits.LINKS), self.num_pts)}; "
                                 f"got {y_gw.shape}.")
            self.batch_size = 1
            self.t0_arr = self.xp.zeros(1, dtype=self.xp.float64)
            self.y_gw_flat = y_gw.flatten().copy()
            self.y_gw_length = self.num_pts
            if t_arr is None:
                raise ValueError("If entering y_gw directly, also need to enter t_arr directly.")
            if t_arr.shape != (self.num_pts,):
                raise ValueError(f"t_arr must have num_pts = {self.num_pts} times; got the shape {t_arr.shape}.")

        elif self.y_gw_flat is None:
            raise ValueError(
                "Need to either enter projection array or have this code determine projections."
            )
        else:
            assert self.t_arr_proj is not None      # get_projections sets it with y_gw_flat
            t_arr = self.t_arr_proj

        self.delayed_links_flat = self.xp.zeros(
            self.batch_size * 3 * self.num_pts, dtype=self.xp.float64
        )

        # NOTE: unit_starts / unit_lengths now live on the TDIConfig object
        # (passed to LISAResponse at construction), so they are no longer
        # threaded through tdi_gen here.

        # The projections (input_links / y_gw) live on the t_arr grid and BEGIN at
        # ``t_arr[0] + t0_arr`` (they were evaluated at t_arr[i] + t0_arr in get_projections).
        # The TDI kernel indexes them via ``delay - t0_arr``, i.e. it only subtracts
        # ``t0_arr[bin]`` -- so its reference must instead be the projection start
        # ``t0_arr[bin] + t_arr[0]``. For the standard get_projections path t_arr[0] equals
        # t0_shift_to_data (the data-grid alignment), so this is exactly
        # ``t0_arr[bin] + t0_shift_to_data``. Re-split the relative grid / absolute offset so
        # t0_arr carries the projection start and the relative grid starts at 0: the kernel
        # eval time (t_arr + t0_arr) is invariant, only the y_gw array reference is corrected.
        # (Pre-t0_shift_to_data fix, t_arr[0] was 0, so subtracting t0_arr alone sufficed.)
        t_arr_start = t_arr[0]
        t_arr_tdi = t_arr - t_arr_start
        t0_arr_tdi = self.t0_arr + t_arr_start

        self.tdi_gen(
            self.delayed_links_flat,
            self.y_gw_flat,
            self.y_gw_length,
            self.num_pts,
            t_arr_tdi,
            self.order,
            self.sampling_frequency,
            self.buffer_integer,
            self.A_in,
            self.deps,
            len(self.A_in),
            self.E_in,
            self.tdi_start_ind,
            t0_arr_tdi,
            self.batch_size,
            run_async,
        )

        xyz = self.XYZ  # (3, num_pts) if batch_size == 1, else (batch_size, 3, num_pts)
        if self.batch_size == 1:
            X, Y, Z = xyz
        else:
            X, Y, Z = xyz[:, 0, :], xyz[:, 1, :], xyz[:, 2, :]

        if self.tdi_chan == "XYZ":
            return X, Y, Z
        elif self.tdi_chan in ("AET", "AE"):
            A, E, T = AET(X, Y, Z)
            return (A, E, T) if self.tdi_chan == "AET" else (A, E)
        else:
            raise ValueError("tdi_chan must be 'XYZ', 'AET' or 'AE'.")


class ResponseWrapper(LISAToolsParallelModule, Citable):
    r"""Wrapper to produce LISA TDI from TD waveforms

    This class takes a waveform generator that produces :math:`h_+ \pm ih_x`.
    (:code:`flip_hx` is used if the waveform produces :math:`h_+ - ih_x`).
    It takes the complex waveform in the SSB frame and produces the TDI channels
    according to settings chosen for :class:`pyResponseTDI`.

    The waveform generator must have :code:`kwargs` with :code:`T` for the observation
    time in years and :code:`dt` for the time step in seconds. With ``Tobs=None`` it is
    given :code:`dt` only, and the length of what it returns sets the length of the response.

    Args:
        waveform_gen (obj): Function or class (with a :code:`__call__` function) that takes parameters and produces
            :math:`h_+ \pm h_x`.
        Tobs (double or None): Observation time in years. ``None`` takes the length of each
            waveform as it comes; the response is set up again only when the length changes.
        dt (double): Time between time samples in seconds. The inverse of the sampling frequency.
        index_lambda (int): The user will input parameters. The code will read these in
            with the :code:`*args` formalism producing a list. :code:`index_lambda`
            tells the class the index of the ecliptic longitude within this list of
            parameters.
        index_beta (int): The user will input parameters. The code will read these in
            with the :code:`*args` formalism producing a list. :code:`index_beta`
            tells the class the index of the ecliptic latitude (or ecliptic polar angle)
            within this list of parameters.
        t0 (double, optional): Initial time at which to start the waveform. (Default: 0.0)
        t_buffer (double, optional): Start of returned waveform in seconds (with respect to the start of the observation) leaving ample time for garbage at
            the beginning of the waveform. It also removed the same amount from the end. (Default: 10000.0)
        flip_hx (bool, optional): If True, :code:`waveform_gen` produces :math:`h_+ - ih_x`.
            :class:`pyResponseTDI` takes :math:`h_+ + ih_x`, so this setting will
            multiply the cross polarization term out of the waveform generator by -1.
            (Default: :code:`False`)
        remove_sky_coords (bool, optional): If True, remove the sky coordinates from
            the :code:`*args` list. This should be set to True if the waveform
            generator does not take in the sky information. (Default: :code:`False`)
        is_ecliptic_latitude (bool, optional): If True, the latitudinal sky
            coordinate is the ecliptic latitude. If False, thes latitudinal sky
            coordinate is the polar angle. In this case, the code will
            convert it with :math:`\beta=\pi / 2 - \Theta`. (Default: :code:`True`)
        force_backend (str, optional): If given, run this class on the requested backend. 
            Options are ``"cpu"``, ``"cuda11x"``, ``"cuda12x"``, ``"cuda13x"``. (default: ``None``)
        remove_garbage (bool or str, optional): If True, it removes everything before ``t_buffer``
            and after the end time - ``t_buffer``. If ``str``, it must be ``"zero"``. If ``"zero"``,
            it will not remove the points, but set them to zero. This is ideal for PE. (Default: ``True``)
        n_overide (int, optional): If not ``None``, this will override the determination of
            the number of points, ``n``, from ``int(T/dt)`` to the ``n_overide``. This is used
            if there is an issue matching points between the waveform generator and the response
            model. Not used with ``Tobs=None``.
        orbits (:class:`Orbits`, optional): Orbits class from LISA Analysis Tools. Works with LISA Orbits
            outputs: ``lisa-simulation.pages.in2p3.fr/orbits/``. ``None`` uses
            :class:`EqualArmlengthOrbits`. (default: ``None``)
        **kwargs (dict, optional): Keyword arguments passed to :class:`pyResponseTDI`. The default of
            ``tdi`` there is ``"1st generation"``; the noise must have the same.

    Raises:
        TypeError: If ``orbits`` are no orbits.
        ValueError: If the data (``t0`` and ``Tobs``) go beyond the orbits.

    Attributes:
        tdi_channels (str): The channels that come out: ``"XYZ"``, ``"AET"`` or ``"AE"``.
        tdi_generation (int or None): 1 or 2; ``None`` for a list of TDI terms. Give both to the signal that
            you make of the channels (``signal.tdi_channels``, ``signal.tdi_generation``), and it is refused
            with a noise for others.

    """

    def __init__(
        self,
        waveform_gen,
        Tobs,
        dt,
        index_lambda,
        index_beta,
        t0=0.0,
        t0_shift_to_data=0.0,
        t_buffer=10000.0,
        flip_hx=False,
        remove_sky_coords=False,
        is_ecliptic_latitude=True,
        force_backend=None,
        remove_garbage=True,
        n_overide=None,
        orbits: Optional[Orbits] = None,
        **kwargs,
    ):

        # store all necessary information
        self.waveform_gen = waveform_gen
        self.index_lambda = index_lambda
        self.index_beta = index_beta
        self.dt = dt
        self.t0 = t0
        self.t0_shift_to_data = t0_shift_to_data
        self.t_buffer = t_buffer
        self.sampling_frequency = 1.0 / dt
        super().__init__(force_backend=force_backend)

        if orbits is None:
            orbits = EqualArmlengthOrbits(force_backend=self.backend)

        _check_orbits(orbits)

        self.is_ecliptic_latitude = is_ecliptic_latitude
        self.remove_sky_coords = remove_sky_coords
        self.flip_hx = flip_hx
        self.remove_garbage = remove_garbage

        self._response_kwargs = dict(orbits=orbits, force_backend=force_backend, **kwargs)
        self.tdi_channels = kwargs.get("tdi_chan", "XYZ")
        tdi = kwargs.get("tdi", "1st generation")
        self.tdi_generation = (tdi if isinstance(tdi, TDIConfig)
                               else TDIConfig(tdi, force_backend=force_backend)).generation
        self.fixed_length = Tobs is not None
        if not self.fixed_length:
            self.n = self.Tobs = self.response_model = None
            return

        if Tobs * YRSID_SI > orbits.t_base.max():
            warnings.warn(
                f"Tobs is larger than available orbital information time array. Reducing Tobs to {orbits.t_base.max()}"
            )
            Tobs = orbits.t_base.max() / YRSID_SI
        if n_overide is not None:
            if not isinstance(n_overide, int):
                raise ValueError("n_overide must be an integer if not None.")
            self._set_length(n_overide)
        else:
            self._set_length(int(Tobs * YRSID_SI / dt))

    def _set_length(self, n: int) -> None:
        """Set up the response for waveforms of ``n`` points."""
        orbits = self._response_kwargs["orbits"]
        times = getattr(orbits, "sc_t_base", None)      # orbits of Mojito have their own times
        times = orbits.t_base if times is None else times
        start, end = self.t0 + self.t_buffer, self.t0 + (n - 1) * self.dt
        if start < times[0] or end > times[-1]:
            raise ValueError(
                f"The orbits go from {float(times[0])} s to {float(times[-1])} s, and the response from t0 = {self.t0} s "
                f"to {end} s, with the first {self.t_buffer} s (t_buffer) left out. Use orbits that cover the data. "
                "If t0 counts from another date than the orbits, give them their start time: "
                "EqualArmlengthOrbits(t0=...)."
            )
        self.n = n
        self.response_model = pyResponseTDI(self.sampling_frequency, n, **self._response_kwargs)
        self.Tobs = (n * self.response_model.dt) / YRSID_SI

    @staticmethod
    def get_t0_shift_to_data(t_arr: np.ndarray[float], dt: float, t_start: float) -> float:
        """How far after ``t_start`` the nearest sample of the data is [s], less than ``dt`` in size.

        Args:
            t_arr: The times of the data, in steps of ``dt``.
            dt: The time step [s].
            t_start: The start time of the waveform [s].
        """
        steps = np.rint((t_start - t_arr[0]) / dt)
        return steps * dt + t_arr[0] - t_start
    
    @property
    def xp(self) -> object:
        return self.backend.xp

    @classmethod
    def module_references(cls):
        """The package, and the paper on the response."""
        return [REFERENCE.LISATOOLS_PACKAGE, REFERENCE.LISA_RESPONSE_KATZ_2022]

    @classmethod
    def supported_backends(cls):
        # Phase 3L.7l holdout (fixed 2026-06-05): switch from the stale
        # `fastlisaresponse_<flavor>` prefix to the canonical
        # `_BACKEND_PREFIX` ("lisatools" via LISAToolsParallelModule).
        return [cls._BACKEND_PREFIX + "_" + _tmp for _tmp in cls.GPU_RECOMMENDED()]

    def __call__(self, *args, convert_to_ra_dec: Optional[bool] = None, **kwargs):
        """Run the waveform and response generation

        Sky coordinates are consumed **in the orbits frame** directly
        (matching the TDI-on-the-fly handling) — no frame conversion is
        applied. Load the orbits in the frame you sample in (see
        ``Orbits.frame``; the sprint convention is ``"ecliptic"``).

        Args:
            *args (list): Arguments to the waveform generator. This must include
                the sky coordinates, expressed in the orbits frame.
            convert_to_ra_dec (bool, optional): **Deprecated.** Legacy
                ecliptic -> ICRS conversion for setups that sample in the
                ecliptic frame against ICRS-frame orbits. Default ``None``
                (no conversion). Passing ``True`` still converts but emits
                a ``DeprecationWarning``.
            **kwargs (dict): kwargs necessary for the waveform generator.

        Return:
            list: TDI Channels.

        """

        args = list(args)

        # get sky coords
        beta = args[self.index_beta]
        lam = args[self.index_lambda]

        # remove them from the list if waveform generator does not take them
        if self.remove_sky_coords:
            args.pop(self.index_beta)
            args.pop(self.index_lambda)

        # transform polar angle
        if not self.is_ecliptic_latitude:
            beta = np.pi / 2.0 - beta

        # add the new Tobs and dt info to the waveform generator kwargs
        if self.fixed_length:
            kwargs["T"] = self.Tobs
        kwargs["dt"] = self.dt

        # get the waveform
        h = self.waveform_gen(*args, **kwargs)

        if not self.fixed_length and len(h) != self.n:
            t_max = self._response_kwargs["orbits"].t_base.max()
            if len(h) * self.dt > t_max:
                raise ValueError(
                    f"The waveform lasts {len(h) * self.dt} s, longer than the orbits ({t_max} s)."
                )
            self._set_length(len(h))

        if self.flip_hx:
            h = h.real - 1j * h.imag

        if convert_to_ra_dec:
            warn_deprecated_frame_conversion()
            lam, beta = ecliptic_to_icrs(lam, beta)

        # TODO: make this customizable
        self.response_model.get_projections(h, lam, beta, t0_shift_to_data=self.t0_shift_to_data, t0=self.t0, t_buffer=self.t_buffer)
        tdi_out = self.response_model.get_tdi_delays()  # will take care of t0 automatically to match projections

        out = list(tdi_out)
        if self.remove_garbage is True:  # bool
            for i in range(len(out)):
                out[i] = out[i][
                    self.response_model.tdi_start_ind : -self.response_model.tdi_start_ind
                ]

        elif isinstance(self.remove_garbage, str):  # bool
            if self.remove_garbage != "zero":
                raise ValueError("remove_garbage must be True, False, or 'zero'.")
            for i in range(len(out)):
                out[i][: self.response_model.tdi_start_ind] = 0.0
                out[i][-self.response_model.tdi_start_ind :] = 0.0

        return out

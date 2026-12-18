"""LISA PSD / sensitivity matrices, TDI noise channels, and PSD utilities.

The sensitivity code is heavily based on an original code by
Stas Babak and Antoine Petiteau for the LDC team.
"""

from __future__ import annotations

import functools
import math
import operator
import os
import warnings
from abc import ABC
from copy import deepcopy
from typing import Any, Callable, List, Optional, Sequence, Tuple, TYPE_CHECKING

from logging import getLogger
import matplotlib.pyplot as plt
import numpy as np
from scipy import interpolate
from scipy.ndimage import gaussian_filter1d as np_gaussian_filter1d
from scipy.signal import find_peaks

from .utils.utility import asnumpy, get_array_module

from . import domains

try:
    import cupy as cp
    from cupyx.scipy.ndimage import gaussian_filter1d as cp_gaussian_filter1d

except (ModuleNotFoundError, ImportError):
    import numpy as cp

    cp_gaussian_filter1d = np_gaussian_filter1d

from cudakima import AkimaInterpolant1D

from . import detector as lisa_models
from .detector import L1Orbits, Orbits, icrs_to_ecliptic
from .domains import DomainSettingsBase, WDMSettings, TDSettings
from .stochastic import (
    FittedHyperbolicTangentGalacticForeground,
    HyperbolicTangentGalacticForeground,
    StochasticContribution,
    check_stochastic,
)
from .utils.constants import *
from .utils.parallelbase import LISAToolsParallelModule
from . import convolution_helpers
from .convolution_helpers import WINDOW_CONVOLUTION_MODES
from .sgwb_response import IsotropicSGWBResponse
from .utils.utility import AET, get_array_module

if TYPE_CHECKING:
    from .utils.typing import NDArrayLike, ArrayModule
    try:
        from eryn.utils import TransformContainer
    except (ImportError, ModuleNotFoundError):
        class TransformContainer:
            def __init__(self, *args, **kwargs):
                pass

logger = getLogger(__name__)

#: Counts already reported by :func:`_warn_zeroed_invc`. The analytic noise
#: model diverges at f -> 0, so the same pixels are re-zeroed on every
#: sensitivity rebuild (per walker, per PSD proposal). Warn once per distinct
#: count -- a *changed* count is new information and warns again; a repeat is
#: demoted to debug so long runs aren't buried in identical warnings.
_INVC_ZEROED_REPORTED: set = set()


def _warn_zeroed_invc(n_bad: int) -> None:
    """Report zeroed non-finite inverse-covariance elements (once per count)."""
    msg = (
        "sensitivity invC: zeroed %d non-finite element(s) (infinite-noise / "
        "singular-covariance pixels -> zero weight; expected for the "
        "analytic-PSD f=0 WDM layer)."
    )
    if n_bad in _INVC_ZEROED_REPORTED:
        logger.debug(msg, n_bad)
    else:
        _INVC_ZEROED_REPORTED.add(n_bad)
        logger.warning(msg + " Further identical reports are logged at DEBUG.", n_bad)

NUM_SPLINE_THREADS = 256

class Sensitivity(ABC):
    """Base Class for PSD information.

    The initialization function is only needed if using a file input.

    """

    channel: str = None

    @staticmethod
    def get_xp(array: np.ndarray) -> object:
        """Numpy or Cupy (or float)"""
        try:
            return get_array_module(array)
        except ValueError:
            if isinstance(array, float):
                return np
            raise ValueError("array must be a numpy or cupy array (it can be a float as well).")

    @staticmethod
    def transform(
        f: float | np.ndarray,
        noise_levels: lisa_models.CurrentNoises,
        **kwargs: dict,
    ) -> float | np.ndarray:
        """Transform from the base sensitivity functions to the TDI PSDs.

        Args:
            f: Frequency array.
            noise_levels: Current noise levels at frequency ``f``.
            **kwargs: For interoperability.

        Returns:
            Transformed TDI PSD values.

        """
        raise NotImplementedError

    @classmethod
    def get_Sn(
        cls,
        f: float | np.ndarray,
        model: Optional[lisa_models.LISAModel | str] = lisa_models.sangria,
        include_instrument: bool = True,
        **kwargs: dict,
    ) -> float | np.ndarray:
        """Calculate the PSD

        Args:
            f: Frequency array.
            model: Noise model. Object of type :class:`lisa_models.LISAModel`.
                It can also be a string corresponding to one of the stock models.
                The model object must include attributes for ``Soms_d`` (shot noise)
                and ``Sa_a`` (acceleration noise) or a spline as attribute ``Sn_spl``.
                In the case of a spline, this must be a dictionary with
                channel names as keys and callable PSD splines. For example,
                if using ``scipy.interpolate.CubicSpline``, an input option
                can be:

                ```
                noise_model.Sn_spl = {
                    "A": CubicSpline(f, Sn_A)),
                    "E": CubicSpline(f, Sn_E)),
                    "T": CubicSpline(f, Sn_T))
                }
                ```
            include_instrument: If ``True`` (default), include the instrument
                noise term. If ``False``, return only the (transformed) stochastic
                contribution — ``model`` is then unused. Used to build
                stochastic-only covariance components (galactic foreground, SGWB).
            **kwargs: For interoperability.

        Returns:
            PSD values.

        """
        if include_instrument:
            # spline or stock computation
            if hasattr(model, "Sn_spl") and model.Sn_spl is not None:
                spl = model.Sn_spl
                if cls.channel not in spl:
                    raise ValueError("Calling a channel that is not available.")

                Sout = spl[cls.channel](f)

            else:
                model = lisa_models.check_lisa_model(model)
                # assert hasattr(model, "Soms_d") and hasattr(model, "Sa_a")

                # get noise values
                noise_levels = model.lisanoises(f)

                # transform as desired for TDI combination
                Sout = cls.transform(f, noise_levels, **kwargs)
        else:
            # stochastic-only: skip the instrument term entirely (no model needed)
            Sout = 0.0

        # will add zero if ignored
        stochastic_contribution = cls.stochastic_transform(
            f, cls.get_stochastic_contribution(f, **kwargs), **kwargs
        )

        Sout += stochastic_contribution
        return Sout

    @classmethod
    def get_stochastic_contribution(
        cls,
        f: float | np.ndarray,
        stochastic_params: Optional[tuple] = (),
        stochastic_kwargs: Optional[dict] = {},
        stochastic_function: Optional[StochasticContribution | str] = None,
    ) -> float | np.ndarray:
        """Calculate contribution from stochastic signal.

        This function directs and wraps the calculation of and returns
        the stochastic signal. The ``stochastic_function`` calculates the
        sensitivity contribution. The ``transform_factor`` can transform that
        output to the correct TDI contribution.

        This function has GPU capabilities if a Cupy frequency array is entered.

        Args:
            f: Frequency array. If a Cupy array is provided, the GPU is used.
            stochastic_params: Parameters (arguments) to feed to ``stochastic_function``.
            stochastic_kwargs: Keyword arguments to feeed to ``stochastic_function``.
            stochastic_function: Stochastic class or string name of stochastic class. Takes ``stochastic_args`` and ``stochastic_kwargs``.
                If ``None``, it uses :class:`FittedHyperbolicTangentGalacticForeground`.

        Returns:
            Contribution from stochastic signal.


        """
        xp = cls.get_xp(f)
        if isinstance(f, float):
            f = xp.ndarray([f])
            squeeze = True
        else:
            squeeze = False

        sgal = xp.zeros_like(f)

        if (
            (tuple(stochastic_params) != tuple() and stochastic_params is not None)
            or (stochastic_kwargs != {} and stochastic_kwargs is not None)
            or stochastic_function is not None
        ):
            if stochastic_function is None:
                stochastic_function = FittedHyperbolicTangentGalacticForeground
                assert len(stochastic_params) == 1

            stochastic_function = check_stochastic(stochastic_function)

            sgal[:] = stochastic_function.get_Sh(f, *stochastic_params, **stochastic_kwargs)

        if squeeze:
            sgal = sgal.squeeze()
        return sgal

    @staticmethod
    def stochastic_transform(
        f: float | np.ndarray, Sh: float | np.ndarray, **kwargs: dict
    ) -> float | np.ndarray:
        """Transform from the base stochastic functions to the TDI PSDs.

        **Note**: If not implemented, the transform will return the input.

        Args:
            f: Frequency array.
            Sh: Power spectral density in stochastic term.
            **kwargs: For interoperability.

        Returns:
            Transformed TDI PSD values.

        """
        return Sh


class X1TDISens(Sensitivity):
    """Sensitivity for the TDI 1.5 X channel."""

    channel: str = "X"

    @staticmethod
    def Cxx(f: float | np.ndarray) -> float | np.ndarray:
        """Common TDI 1.5 X auto-spectrum transfer factor.

        Args:
            f: Frequencyies to evaluate.

        Returns:
            Cxx: Transform factor.

        """
        x = 2 * np.pi * f * L_SI / C_SI
        return 16.0 * np.sin(x) ** 2

    @staticmethod
    def transform(
        f: float | np.ndarray,
        noise_levels: lisa_models.CurrentNoises,
        **kwargs: dict,
    ) -> float | np.ndarray:
        __doc__ = (
            "Transform from the base sensitivity functions to the XYZ TDI PSDs.\n\n"
            + Sensitivity.transform.__doc__.split("PSDs.\n\n")[-1]
        )

        assert noise_levels.units == "relative_frequency"
        Cxx = X1TDISens.Cxx(f)

        x = 2 * np.pi * f * L_SI / C_SI
        # TODO: need to check these
        isi_rfi_readout_transfer = Cxx
        tmi_readout_transfer = Cxx * (2.0 * (1.0 + np.cos(x) ** 2))
        tm_transfer = Cxx * (2.0 * (1.0 + np.cos(x) ** 2))
        rfi_backlink_transfer = Cxx
        tmi_backlink_transfer = Cxx * (2.0 * (1.0 + np.cos(x) ** 2))

        isi_oms_ffd = isi_rfi_readout_transfer * noise_levels.isi_oms_noise
        rfi_oms_ffd = isi_rfi_readout_transfer * noise_levels.rfi_oms_noise
        tmi_oms_ffd = tmi_readout_transfer * noise_levels.tmi_oms_noise
        tm_noise_ffd = tm_transfer * noise_levels.tm_noise

        rfi_backlink_ffd = rfi_backlink_transfer * noise_levels.rfi_backlink_noise
        tmi_backlink_ffd = tmi_backlink_transfer * noise_levels.tmi_backlink_noise

        total_noise = (
            tm_noise_ffd
            + isi_oms_ffd
            + rfi_oms_ffd
            + tmi_oms_ffd
            + rfi_backlink_ffd
            + tmi_backlink_ffd
        )
        return total_noise

    @staticmethod
    def stochastic_transform(
        f: float | np.ndarray, Sh: float | np.ndarray, **kwargs: dict
    ) -> float | np.ndarray:
        __doc__ = (
            "Transform from the base stochastic functions to the XYZ stochastic TDI information.\n\n"
            + Sensitivity.stochastic_transform.__doc__.split("PSDs.\n\n")[-1]
        )
        x = 2.0 * np.pi * lisaLT * f
        t = 4.0 * x**2 * np.sin(x) ** 2
        return Sh * t


class Y1TDISens(X1TDISens):
    channel: str = "Y"
    __doc__ = X1TDISens.__doc__
    pass


class Z1TDISens(X1TDISens):
    channel: str = "Z"
    __doc__ = X1TDISens.__doc__
    pass


class XY1TDISens(Sensitivity):
    """Sensitivity for the TDI 1.5 XY cross-spectrum channel."""

    channel: str = "XY"

    @staticmethod
    def Cxy(f: float | np.ndarray) -> float | np.ndarray:
        """Common TDI transform factor for CSD.

        Args:
            f: Frequencyies to evaluate.

        Returns:
            Cxy: Transform factor.

        """
        x = 2 * np.pi * f * L_SI / C_SI
        return -4.0 * np.sin(2 * x) * np.sin(x)

    @staticmethod
    def transform(
        f: float | np.ndarray,
        noise_levels: lisa_models.CurrentNoises,
        **kwargs: dict,
    ) -> float | np.ndarray:
        __doc__ = (
            "Transform from the base sensitivity functions to the XYZ TDI PSDs.\n\n"
            + Sensitivity.transform.__doc__.split("PSDs.\n\n")[-1]
        )

        assert noise_levels.units == "relative_frequency"
        Cxy = XY1TDISens.Cxy(f)

        isi_rfi_readout_transfer = Cxy
        tmi_readout_transfer = 4 * Cxy
        tm_transfer = 4 * Cxy
        rfi_backlink_transfer = Cxy
        tmi_backlink_transfer = 4 * Cxy

        isi_oms_ffd = isi_rfi_readout_transfer * noise_levels.isi_oms_noise
        rfi_oms_ffd = isi_rfi_readout_transfer * noise_levels.rfi_oms_noise
        tmi_oms_ffd = tmi_readout_transfer * noise_levels.tmi_oms_noise
        tm_noise_ffd = tm_transfer * noise_levels.tm_noise

        rfi_backlink_ffd = rfi_backlink_transfer * noise_levels.rfi_backlink_noise
        tmi_backlink_ffd = tmi_backlink_transfer * noise_levels.tmi_backlink_noise

        total_noise = (
            tm_noise_ffd
            + isi_oms_ffd
            + rfi_oms_ffd
            + tmi_oms_ffd
            + rfi_backlink_ffd
            + tmi_backlink_ffd
        )
        return total_noise

    @staticmethod
    def stochastic_transform(
        f: float | np.ndarray, Sh: float | np.ndarray, **kwargs: dict
    ) -> float | np.ndarray:
        __doc__ = (
            "Transform from the base stochastic functions to the XYZ stochastic TDI information.\n\n"
            + Sensitivity.stochastic_transform.__doc__.split("PSDs.\n\n")[-1]
        )
        x = 2.0 * np.pi * lisaLT * f
        # TODO: check these functions
        # GB = -0.5 of X
        t = -0.5 * (4.0 * x**2 * np.sin(x) ** 2)
        return Sh * t


class ZX1TDISens(XY1TDISens):
    channel: str = "ZX"
    __doc__ = XY1TDISens.__doc__
    pass


class YZ1TDISens(XY1TDISens):
    channel: str = "YZ"
    __doc__ = XY1TDISens.__doc__
    pass


class X2TDISens(Sensitivity):
    """Sensitivity for the TDI 2.0 X channel."""

    channel: str = "X"

    @staticmethod
    def Cxx(f: float | np.ndarray) -> float | np.ndarray:
        """Common TDI transform factor.

        `arXiv:2211.02539 <https://arxiv.org/pdf/2211.02539>`_.

        Args:
            f: Frequencyies to evaluate.

        Returns:
            Cxx: Transform factor.

        """
        x = 2 * np.pi * f * L_SI / C_SI
        return (
            16.0 * np.sin(x) ** 2 * np.sin(2 * x) ** 2
        )  # np.abs(1. - np.exp(-2j * np.pi * f * L_SI / C_SI) ** 2) ** 2

    @staticmethod
    def transform(
        f: float | np.ndarray,
        noise_levels: lisa_models.CurrentNoises,
        **kwargs: dict,
    ) -> float | np.ndarray:
        __doc__ = (
            "Transform from the base sensitivity functions to the XYZ TDI PSDs.\n\n"
            + Sensitivity.transform.__doc__.split("PSDs.\n\n")[-1]
        )

        assert noise_levels.units == "relative_frequency"
        Cxx = X2TDISens.Cxx(f)

        x = 2 * np.pi * f * L_SI / C_SI

        isi_rfi_readout_transfer = 4.0 * Cxx
        tmi_readout_transfer = Cxx * (3 + np.cos(2 * x))
        tm_transfer = 4 * Cxx * (3 + np.cos(2 * x))
        rfi_backlink_transfer = 4 * Cxx
        tmi_backlink_transfer = Cxx * (3 + np.cos(2 * x))

        isi_oms_ffd = isi_rfi_readout_transfer * noise_levels.isi_oms_noise
        rfi_oms_ffd = isi_rfi_readout_transfer * noise_levels.rfi_oms_noise
        tmi_oms_ffd = tmi_readout_transfer * noise_levels.tmi_oms_noise
        tm_noise_ffd = tm_transfer * noise_levels.tm_noise

        rfi_backlink_ffd = rfi_backlink_transfer * noise_levels.rfi_backlink_noise
        tmi_backlink_ffd = tmi_backlink_transfer * noise_levels.tmi_backlink_noise

        total_noise = (
            tm_noise_ffd
            + isi_oms_ffd
            + rfi_oms_ffd
            + tmi_oms_ffd
            + rfi_backlink_ffd
            + tmi_backlink_ffd
        )
        return total_noise

    @staticmethod
    def stochastic_transform(
        f: float | np.ndarray, Sh: float | np.ndarray, **kwargs: dict
    ) -> float | np.ndarray:
        __doc__ = (
            "Transform from the base stochastic functions to the XYZ stochastic TDI information.\n\n"
            + Sensitivity.stochastic_transform.__doc__.split("PSDs.\n\n")[-1]
        )
        x = 2.0 * np.pi * lisaLT * f
        # TODO: check these functions for TDI2
        t = 4.0 * x**2 * np.sin(x) ** 2
        return Sh * t


class Y2TDISens(X2TDISens):
    channel: str = "Y"
    __doc__ = X2TDISens.__doc__
    pass


class Z2TDISens(X2TDISens):
    channel: str = "Z"
    __doc__ = X2TDISens.__doc__
    pass


class XY2TDISens(Sensitivity):
    """
    Cross-spectral density (CSD) between X and Y channels for TDI2.

    From Table II of Nam et al. (2023) for uncorrelated noises:
    - Common factor: C_XY(ω) = -16 sin(ωL) sin³(2ωL)
    - Acceleration contribution: 4 * C_XY * S_pm
    - Optical path contribution (ISI/RFI): C_XY * S_op

    Total CSD: C_XY * (4*S_pm + S_op)

    Notes:
        - By circular symmetry, YZ and ZX CSDs have identical transfer functions
        - For equal armlengths, the CSD is real-valued
        - This implements the uncorrelated noise case
    """

    channel: str = "XY"

    @staticmethod
    def Cxy(f: float | np.ndarray) -> float | np.ndarray:
        """Common TDI transform factor for CSD.

        `arXiv:2211.02539 <https://arxiv.org/pdf/2211.02539>`_.

        Args:
            f: Frequencyies to evaluate.

        Returns:
            Cxy: Transform factor.

        """
        x = 2 * np.pi * f * L_SI / C_SI

        return -16.0 * np.sin(x) * np.sin(2.0 * x) ** 3

    @staticmethod
    def transform(
        f: float | np.ndarray,
        noise_levels: lisa_models.CurrentNoises,
        **kwargs: dict,
    ) -> float | np.ndarray:
        """
        Transform from base sensitivity functions (S_pm, S_op) to TDI2 XY CSD.

        Args:
            f: Frequency array [Hz].
            noise_levels: Current noise levels at frequency ``f``.
            **kwargs: For interoperability.

        Returns:
            Cross-spectral density between X and Y channels.

        Mathematical form:
            x = 2π(L/c)f  [dimensionless frequency]
            C_XY = -16 sin(x) sin³(2x)
            CSD_XY = C_XY * (4*S_pm + S_op)
        """
        assert noise_levels.units == "relative_frequency"
        Cxy = XY2TDISens.Cxy(f)

        isi_rfi_readout_transfer = Cxy
        tmi_readout_transfer = Cxy
        tm_transfer = 4 * Cxy
        rfi_backlink_transfer = Cxy
        tmi_backlink_transfer = Cxy

        isi_oms_ffd = isi_rfi_readout_transfer * noise_levels.isi_oms_noise
        rfi_oms_ffd = isi_rfi_readout_transfer * noise_levels.rfi_oms_noise
        tmi_oms_ffd = tmi_readout_transfer * noise_levels.tmi_oms_noise
        tm_noise_ffd = tm_transfer * noise_levels.tm_noise

        rfi_backlink_ffd = rfi_backlink_transfer * noise_levels.rfi_backlink_noise
        tmi_backlink_ffd = tmi_backlink_transfer * noise_levels.tmi_backlink_noise

        total_noise = (
            tm_noise_ffd
            + isi_oms_ffd
            + rfi_oms_ffd
            + tmi_oms_ffd
            + rfi_backlink_ffd
            + tmi_backlink_ffd
        )
        return total_noise

    @staticmethod
    def stochastic_transform(
        f: float | np.ndarray, Sh: float | np.ndarray, **kwargs: dict
    ) -> float | np.ndarray:
        """
        Transform stochastic background to TDI2 XY CSD.

        Note: For now, using same transform as TDI1 (placeholder).
        TODO: Verify correct stochastic transform for TDI2 CSDs.

        Args:
            f: Frequency array [Hz].
            Sh: Stochastic signal PSD.
            **kwargs: For interoperability.

        Returns:
            Stochastic contribution to CSD.
        """
        x = 2.0 * np.pi * lisaLT * f
        # Placeholder - using TDI1 form scaled by -0.5
        t = -0.5 * (4.0 * x**2 * np.sin(x) ** 2)
        return Sh * t


class YZ2TDISens(XY2TDISens):
    """
    Cross-spectral density (CSD) between Y and Z channels for TDI2.

    By circular symmetry of the LISA constellation (for equal armlengths),
    this has the same transfer function as XY2TDISens.
    """

    channel: str = "YZ"
    __doc__ = XY2TDISens.__doc__
    pass


class ZX2TDISens(XY2TDISens):
    """
    Cross-spectral density (CSD) between Z and X channels for TDI2.

    By circular symmetry of the LISA constellation (for equal armlengths),
    this has the same transfer function as XY2TDISens.
    """

    channel: str = "ZX"
    __doc__ = XY2TDISens.__doc__
    pass


class A1TDISens(X1TDISens, Sensitivity):
    """Sensitivity for the TDI 1.5 A channel (orthogonal A/E/T basis)."""

    channel: str = "A"

    @staticmethod
    def transform(
        f: float | np.ndarray,
        noise_levels: lisa_models.CurrentNoises,
        **kwargs: dict,
    ) -> float | np.ndarray:
        __doc__ = (
            "Transform from the base sensitivity functions to the A,E TDI PSDs.\n\n"
            + Sensitivity.transform.__doc__.split("PSDs.\n\n")[-1]
        )

        # these are WRONG
        if np.any(
            np.asarray(
                [
                    noise_levels.rfi_backlink_noise,
                    noise_levels.tmi_backlink_noise,
                    noise_levels.rfi_oms_noise,
                    noise_levels.tmi_oms_noise,
                ]
            )
            != 0.0
        ):
            raise NotImplementedError(
                "ExtendedLISAModel has not been implemented yet for A1/E1/T1."
            )

        assert noise_levels.units == "relative_frequency"
        Cxx = X1TDISens.Cxx(f)

        x = 2 * np.pi * f * L_SI / C_SI

        # these are WRONG
        tmi_readout_transfer = Cxx * (2.0 * (1.0 + np.cos(x) ** 2))
        rfi_backlink_transfer = Cxx
        tmi_backlink_transfer = Cxx * (2.0 * (1.0 + np.cos(x) ** 2))

        # these are right and were changed accordingly
        # Need to find a citation for these 1st gen stuff
        # all that is needed for old model type
        isi_rfi_readout_transfer = 1 / 2 * Cxx * (2.0 + np.cos(x))
        tm_transfer = Cxx * (3.0 + 2.0 * np.cos(x) + np.cos(2 * x))

        isi_oms_ffd = isi_rfi_readout_transfer * noise_levels.isi_oms_noise
        rfi_oms_ffd = isi_rfi_readout_transfer * noise_levels.rfi_oms_noise
        tmi_oms_ffd = tmi_readout_transfer * noise_levels.tmi_oms_noise
        tm_noise_ffd = tm_transfer * noise_levels.tm_noise

        rfi_backlink_ffd = rfi_backlink_transfer * noise_levels.rfi_backlink_noise
        tmi_backlink_ffd = tmi_backlink_transfer * noise_levels.tmi_backlink_noise

        total_noise = (
            tm_noise_ffd
            + isi_oms_ffd
            + rfi_oms_ffd
            + tmi_oms_ffd
            + rfi_backlink_ffd
            + tmi_backlink_ffd
        )
        return total_noise

    @staticmethod
    def stochastic_transform(
        f: float | np.ndarray, Sh: float | np.ndarray, **kwargs: dict
    ) -> float | np.ndarray:
        __doc__ = (
            "Transform from the base stochastic functions to the XYZ stochastic TDI information.\n\n"
            + Sensitivity.stochastic_transform.__doc__.split("PSDs.\n\n")[-1]
        )
        x = 2.0 * np.pi * lisaLT * f
        t = 4.0 * x**2 * np.sin(x) ** 2
        return 1.5 * (Sh * t)


class E1TDISens(A1TDISens):
    channel: str = "E"
    __doc__ = A1TDISens.__doc__
    pass


class T1TDISens(Sensitivity):
    """Sensitivity for the TDI 1.5 T channel (null channel of A/E/T basis)."""

    channel: str = "T"

    @staticmethod
    def transform(
        f: float | np.ndarray,
        noise_levels: lisa_models.CurrentNoises,
        **kwargs: dict,
    ) -> float | np.ndarray:
        __doc__ = (
            "Transform from the base sensitivity functions to the T TDI PSDs.\n\n"
            + Sensitivity.transform.__doc__.split("PSDs.\n\n")[-1]
        )

        assert noise_levels.units == "relative_frequency"

        Cxx = X1TDISens.Cxx(f)

        x = 2 * np.pi * f * L_SI / C_SI

        # these are WRONG
        if np.any(
            np.asarray(
                [
                    noise_levels.rfi_backlink_noise,
                    noise_levels.tmi_backlink_noise,
                    noise_levels.rfi_oms_noise,
                    noise_levels.tmi_oms_noise,
                ]
            )
            != 0.0
        ):
            raise NotImplementedError(
                "ExtendedLISAModel has not been implemented yet for A1/E1/T1."
            )
        tmi_readout_transfer = Cxx * (2.0 * (1.0 + np.cos(x) ** 2))
        rfi_backlink_transfer = Cxx
        tmi_backlink_transfer = Cxx * (2.0 * (1.0 + np.cos(x) ** 2))

        # these are right and were changed accordingly
        # Need to find a citation for these 1st gen stuff
        # all that is needed for old model type
        isi_rfi_readout_transfer = Cxx * (1 - np.cos(x))
        tm_transfer = 8.0 * Cxx * np.sin(x / 2.0) ** 4

        isi_oms_ffd = isi_rfi_readout_transfer * noise_levels.isi_oms_noise
        rfi_oms_ffd = isi_rfi_readout_transfer * noise_levels.rfi_oms_noise
        tmi_oms_ffd = tmi_readout_transfer * noise_levels.tmi_oms_noise
        tm_noise_ffd = tm_transfer * noise_levels.tm_noise

        rfi_backlink_ffd = rfi_backlink_transfer * noise_levels.rfi_backlink_noise
        tmi_backlink_ffd = tmi_backlink_transfer * noise_levels.tmi_backlink_noise

        total_noise = (
            tm_noise_ffd
            + isi_oms_ffd
            + rfi_oms_ffd
            + tmi_oms_ffd
            + rfi_backlink_ffd
            + tmi_backlink_ffd
        )
        return total_noise

    @staticmethod
    def stochastic_transform(
        f: float | np.ndarray, Sh: float | np.ndarray, **kwargs: dict
    ) -> float | np.ndarray:
        __doc__ = (
            "Transform from the base stochastic functions to the XYZ stochastic TDI information.\n\n"
            + Sensitivity.stochastic_transform.__doc__.split("PSDs.\n\n")[-1]
        )
        x = 2.0 * np.pi * lisaLT * f
        t = 4.0 * x**2 * np.sin(x) ** 2
        return 0.0 * (Sh * t)

class A2TDISens(X2TDISens, Sensitivity):
    """Sensitivity for the TDI 2.0 A channel."""

    channel: str = "A"

    @staticmethod
    def transform(
        f: float | np.ndarray,
        noise_levels: lisa_models.CurrentNoises,
        **kwargs: dict,
    ) -> float | np.ndarray:
        __doc__ = (
            "Transform from the base sensitivity functions to the XYZ TDI PSDs.\n\n"
            + Sensitivity.transform.__doc__.split("PSDs.\n\n")[-1]
        )

        assert noise_levels.units == "relative_frequency"
        Cxx = X2TDISens.Cxx(f)

        x = 2 * np.pi * f * L_SI / C_SI

        isi_rfi_readout_transfer = 2.0 * Cxx * (2 + np.cos(x))
        tmi_readout_transfer = Cxx * (3 + 2 * np.cos(x) + np.cos(2 * x))
        tm_transfer = 4 * Cxx * (3 + 2 * np.cos(x) + np.cos(2 * x))

        rfi_backlink_transfer = 2 * Cxx * (2 * np.cos(x))
        tmi_backlink_transfer = Cxx * (3 + 2 * np.cos(x) + np.cos(2 * x))

        isi_oms_ffd = isi_rfi_readout_transfer * noise_levels.isi_oms_noise
        rfi_oms_ffd = isi_rfi_readout_transfer * noise_levels.rfi_oms_noise
        tmi_oms_ffd = tmi_readout_transfer * noise_levels.tmi_oms_noise
        tm_noise_ffd = tm_transfer * noise_levels.tm_noise

        rfi_backlink_ffd = rfi_backlink_transfer * noise_levels.rfi_backlink_noise
        tmi_backlink_ffd = tmi_backlink_transfer * noise_levels.tmi_backlink_noise

        total_noise = (
            tm_noise_ffd
            + isi_oms_ffd
            + rfi_oms_ffd
            + tmi_oms_ffd
            + rfi_backlink_ffd
            + tmi_backlink_ffd
        )
        return total_noise

    @staticmethod
    def stochastic_transform(
        f: float | np.ndarray, Sh: float | np.ndarray, **kwargs: dict
    ) -> float | np.ndarray:
        __doc__ = (
            "Transform from the base stochastic functions to the XYZ stochastic TDI information.\n\n"
            + Sensitivity.stochastic_transform.__doc__.split("PSDs.\n\n")[-1]
        )
        x = 2.0 * np.pi * lisaLT * f
        # TODO: check these functions for TDI2
        t = 4.0 * x**2 * np.sin(x) ** 2
        return Sh * t


class E2TDISens(A2TDISens):
    channel: str = "E"
    __doc__ = A2TDISens.__doc__
    pass


class T2TDISens(X2TDISens, Sensitivity):
    """Sensitivity for the TDI 2.0 T (null) channel."""

    channel: str = "T"

    @staticmethod
    def transform(
        f: float | np.ndarray,
        noise_levels: lisa_models.CurrentNoises,
        **kwargs: dict,
    ) -> float | np.ndarray:
        __doc__ = (
            "Transform from the base sensitivity functions to the XYZ TDI PSDs.\n\n"
            + Sensitivity.transform.__doc__.split("PSDs.\n\n")[-1]
        )

        assert noise_levels.units == "relative_frequency"
        Cxx = X2TDISens.Cxx(f)

        x = 2 * np.pi * f * L_SI / C_SI

        isi_rfi_readout_transfer = 4.0 * Cxx * (1 - np.cos(x))
        tmi_readout_transfer = 8 * Cxx * np.sin(x / 2.0) ** 4
        tm_transfer = 32 * Cxx * np.sin(x / 2.0) ** 4
        rfi_backlink_transfer = 4.0 * Cxx * (1 - np.cos(x))
        tmi_backlink_transfer = 8 * Cxx * np.sin(x / 2.0) ** 4

        isi_oms_ffd = isi_rfi_readout_transfer * noise_levels.isi_oms_noise
        rfi_oms_ffd = isi_rfi_readout_transfer * noise_levels.rfi_oms_noise
        tmi_oms_ffd = tmi_readout_transfer * noise_levels.tmi_oms_noise
        tm_noise_ffd = tm_transfer * noise_levels.tm_noise

        rfi_backlink_ffd = rfi_backlink_transfer * noise_levels.rfi_backlink_noise
        tmi_backlink_ffd = tmi_backlink_transfer * noise_levels.tmi_backlink_noise

        total_noise = (
            tm_noise_ffd
            + isi_oms_ffd
            + rfi_oms_ffd
            + tmi_oms_ffd
            + rfi_backlink_ffd
            + tmi_backlink_ffd
        )
        return total_noise

    @staticmethod
    def stochastic_transform(
        f: float | np.ndarray, Sh: float | np.ndarray, **kwargs: dict
    ) -> float | np.ndarray:
        __doc__ = (
            "Transform from the base stochastic functions to the XYZ stochastic TDI information.\n\n"
            + Sensitivity.stochastic_transform.__doc__.split("PSDs.\n\n")[-1]
        )
        x = 2.0 * np.pi * lisaLT * f
        # TODO: check these functions for TDI2
        t = 4.0 * x**2 * np.sin(x) ** 2
        return Sh * t


class LISASens(Sensitivity):
    """Base sensitivity curve for LISA (sky-/polarisation-averaged strain)."""

    @classmethod
    def get_Sn(
        cls,
        f: float | np.ndarray,
        model: Optional[lisa_models.LISAModel | str] = lisa_models.sangria,
        average: bool = True,
        include_instrument: bool = True,
        **kwargs: dict,
    ) -> float | np.ndarray:
        """Compute the base LISA sensitivity function.

        Args:
            f: Frequency array.
            model: Noise model. Object of type :class:`lisa_models.LISAModel`. It can also be a string corresponding to one of the stock models.
            average: Whether to apply averaging factors to sensitivity curve.
                Antenna response: ``av_resp = np.sqrt(5) if average else 1.0``
                Projection effect: ``Proj = 2.0 / np.sqrt(3) if average else 1.0``
            include_instrument: If ``True`` (default), include the instrument
                noise term. If ``False``, return only the stochastic contribution
                (``model`` is then unused).
            **kwargs: Keyword arguments to pass to :func:`get_stochastic_contribution`. # TODO: fix

        Returns:
            Sensitivity array.

        """
        if include_instrument:
            model = lisa_models.check_lisa_model(model)

            if not isinstance(model, lisa_models.LISAModel):
                raise NotImplementedError(
                    "This function has not been implemented for ExtendedLISAModel yet."
                )

            # get noise values
            noise_values = model.lisanoises(f, unit="displacement")

            Sa_d = noise_values.tm_noise
            Sop = noise_values.isi_oms_noise

            all_m = np.sqrt(4.0 * Sa_d + Sop)
            ## Average the antenna response
            av_resp = np.sqrt(5) if average else 1.0

            ## Projection effect
            Proj = 2.0 / np.sqrt(3) if average else 1.0

            ## Approximative transfer function
            f0 = 1.0 / (2.0 * lisaLT)
            a = 0.41
            T = np.sqrt(1 + (f / (a * f0)) ** 2)
            sens = (av_resp * Proj * T * all_m / lisaL) ** 2
        else:
            # stochastic-only: skip the instrument term entirely (no model needed)
            sens = 0.0

        # will add zero if ignored
        sens += cls.get_stochastic_contribution(f, **kwargs)
        return sens


class CornishLISASens(LISASens):
    """PSD from https://arxiv.org/pdf/1803.01944.pdf

    Power Spectral Density for the LISA detector assuming it has been active for a year.
    I found an analytic version in one of Niel Cornish's paper which he submitted to the arXiv in
    2018. I evaluate the PSD at the frequency bins found in the signal FFT.

    PSD obtained from: https://arxiv.org/pdf/1803.01944.pdf

    """

    @staticmethod
    def get_Sn(f: float | np.ndarray, average: bool = True, **kwargs: dict) -> float | np.ndarray:
        """Cornish (2018) LISA PSD evaluated at ``f`` (Hz).

        Args:
            f: Frequency array in Hz.
            average: If ``True``, include the sky-averaging factor ``20/3``.
            **kwargs: Ignored; kept for interface compatibility.

        Returns:
            PSD values.
        """
        # TODO: documentation here
        sky_averaging_constant = 20.0 / 3.0 if average else 1.0

        L = 2.5 * 10**9  # Length of LISA arm
        f0 = 19.09 * 10 ** (-3)  # transfer frequency

        # Optical Metrology Sensor
        Poms = ((1.5e-11) * (1.5e-11)) * (1 + np.power((2e-3) / f, 4))

        # Acceleration Noise
        Pacc = (3e-15) * (3e-15) * (1 + (4e-4 / f) * (4e-4 / f)) * (1 + np.power(f / (8e-3), 4))

        # constants for Galactic background after 1 year of observation
        alpha = 0.171
        beta = 292
        k = 1020
        gamma = 1680
        f_k = 0.00215

        # Galactic background contribution
        Sc = (
            9e-45
            * np.power(f, -7 / 3)
            * np.exp(-np.power(f, alpha) + beta * f * np.sin(k * f))
            * (1 + np.tanh(gamma * (f_k - f)))
        )

        # PSD
        PSD = (sky_averaging_constant) * (
            (10 / (3 * L * L))
            * (Poms + (4 * Pacc) / (np.power(2 * np.pi * f, 4)))
            * (1 + 0.6 * (f / f0) * (f / f0))
            + Sc
        )

        return PSD


class FlatPSDFunction(LISASens):
    """White Noise PSD function."""

    @classmethod
    def get_Sn(cls, f: float | np.ndarray, val: float, **kwargs: dict) -> float | np.ndarray:
        """Return ``val`` broadcast to the shape of ``f`` (a flat / white PSD).

        Args:
            f: Frequency array (or scalar).
            val: The constant PSD value.
            **kwargs: Ignored; kept for interface compatibility.

        Returns:
            Either an array of shape ``f.shape`` filled with ``val``, or a
            Python ``float`` if ``f`` was a scalar.
        """
        # TODO: documentation here
        xp = cls.get_xp(f)
        out = xp.full_like(f, val)
        if isinstance(f, float):
            out = out.item()
        return out


class SensitivityMatrixBase:
    """Base Container to hold sensitivity information.

    Args:
        basis_settings: Frequency array in FD. Time array in TD. Wavelet basis in WDM. Etc.
        skip_inv_det: Whether to skip the determinant check when updating sensitivities. This is relevant for slicing operations.
    """

    def __init__(
        self,
        settings: domains.DomainSettingsBase,
        skip_inv_det: bool = False,
    ) -> None:
        self.basis_settings = settings
        self.data_shape = self.basis_settings.basis_shape_active

        self.do_inv_det = not skip_inv_det
        # invC / detC are evaluated lazily on first read; this flag tracks
        # whether sens_mat has changed since the last computation. Subsequent
        # in-place updates (``__setitem__``) and arithmetic ops (``__add__`` /
        # ``__sub__``) flip this back to True so the inverse is recomputed only
        # when the caller actually needs it.
        self._inv_det_dirty = False

    @property
    def basis_settings(self) -> domains.DomainSettingsBase:
        """Domain settings (frequency / time / TF) the matrix is evaluated on."""
        return self._basis_settings

    @basis_settings.setter
    def basis_settings(self, basis_settings: domains.DomainSettingsBase) -> None:
        """Set the domain settings (must be a :class:`~lisatools.domains.DomainSettingsBase`)."""
        assert isinstance(basis_settings, domains.DomainSettingsBase)
        self._basis_settings = basis_settings

    def check_update(self):
        """Raise if the original input was raw arrays (rather than callables) and cannot be re-evaluated."""
        if not self.can_redo:
            raise ValueError(
                "Cannot update sensitivities because original input was arrays rather than functions."
            )

    def update_basis_settings(self, basis_settings: domains.DomainSettingsBase) -> None:
        """Update class with new frequency array.

        Args:
            basis_settings: Domain information.

        """
        self.check_update()
        self.basis_settings = basis_settings
        self.sens_mat = self.sens_mat_input

    def update_model(self, model: lisa_models.LISAModel | list | np.ndarray) -> None:
        """Update class with new sensitivity model.

        Args:
            model: Noise model. Object of type :class:`lisa_models.LISAModel`. It can also be a string corresponding to one of the stock models.

        """
        self.check_update()
        for tmp_kwargs in self.sens_kwargs.flatten():
            tmp_kwargs["model"] = model
        self.sens_mat = self.sens_mat_input

    def update_stochastic(self, **kwargs: dict) -> None:
        """Update class with new stochastic function.

        Args:
            **kwargs: Keyword arguments update for :func:`lisatools.sensitivity.Sensitivity.get_stochastic_contribution`.
                This operation will combine the new and old kwarg dictionaries, updating any
                old information with any added corresponding new information. **Note**: any old information
                that is not updated will remain in place.

        """
        self.check_update()
        tmptmp = self.sens_kwargs.flatten()
        for i, tmp_kwargs in tmptmp:
            tmptmp[i] = {**tmp_kwargs, **kwargs}
        self.sens_kwargs = tmptmp.reshape(self.sens_kwargs.shape)
        self.sens_mat = self.sens_mat_input

    @property
    def sens_mat(self) -> np.ndarray:
        """Get sensitivity matrix."""
        return self._sens_mat

    @sens_mat.setter
    def sens_mat(
        self,
        sens_mat: (
            List[List[np.ndarray | Sensitivity]]
            | List[np.ndarray | Sensitivity]
            | np.ndarray
            | Sensitivity
        ),
    ) -> None:
        """Set sensitivity matrix."""
        
        if (isinstance(sens_mat, np.ndarray) or isinstance(
            sens_mat, cp.ndarray)
        ) and sens_mat.dtype != object:
            assert sens_mat.shape[-len(self.data_shape):] == self.data_shape
            
            self._sens_mat = sens_mat
            if not hasattr(self, "sens_mat_input"):
                self.can_redo = False
            else:
                self.can_redo = True

        elif isinstance(sens_mat, list) or (
            isinstance(sens_mat, np.ndarray) and sens_mat.dtype == object
        ):
            self.sens_mat_input = deepcopy(sens_mat)
            _run = True
            _layer = self.sens_mat_input
            outer_shape = [len(_layer)]
            while _run:
                _test_length = None
                _type_1 = None
                for tmp in _layer:
                    # check each entry is the same type
                    if _type_1 is None:
                        _type_1 = type(tmp)
                    else:
                        if _type_1 != type(tmp):
                            raise ValueError("List inputs must be all of the same type.")

                    if isinstance(tmp, list):
                        if _test_length is None:
                            _test_length = len(tmp)
                        else:
                            if len(tmp) != _test_length:
                                raise ValueError("Input list structure is not Rectangular.")
                    elif isinstance(tmp, np.ndarray) or isinstance(tmp, cp.ndarray):
                        if tmp.ndim > 1:
                            raise ValueError(
                                "If entering a list of arrays, arrays must be 1D on the last dimension of the list structure."
                            )
                        if _test_length is None:
                            _test_length = len(tmp)
                        else:
                            if len(tmp) != _test_length:
                                raise ValueError("Input list/array structure is not Rectangular.")

                if isinstance(_layer[0], list):
                    outer_shape.append(len(_layer[0]))
                    _layer = _layer[0]
                    continue
                        
                elif isinstance(_layer[0], np.ndarray) or isinstance(_layer[0], cp.ndarray):
                    # hit the array, must be last layer
                    _run = False
                    self.can_redo = False
                    self.is_array_base = True
                    continue

                # TODO: better way to do this?
                elif hasattr(_layer[0], "get_Sn"):
                    _run = False
                    self.can_redo = True
                    self.is_array_base = False
                    continue

                elif isinstance(_layer[0], str):
                    _run = False
                    self.can_redo = True
                    self.is_array_base = False
                    sensitivity = check_sensitivity(_layer[0])
                    assert hasattr(sensitivity, "get_Sn")
                    continue

                else:
                    raise ValueError(
                        "Matrix element must be Sensitivity object, string representing a sensitivity object, or an array with values."
                    )

            if isinstance(self.sens_kwargs, np.ndarray) or isinstance(self.sens_kwargs, list):
                tmp_kwargs = np.asarray(self.sens_kwargs, dtype=object)
                assert tmp_kwargs.shape == tuple(outer_shape)

            elif isinstance(self.sens_kwargs, dict):
                tmp_kwargs = np.full(outer_shape, self.sens_kwargs, dtype=object)
            else:
                raise ValueError("sens_kwargs Must be numpy object array, list, or dict.")

            # TODO: sens_kwargs property setup
            self.sens_kwargs = tmp_kwargs

            num_components = np.prod(outer_shape).item()
            xp = get_array_module(self.basis_settings.f_arr)
            # xp = np
            if self.is_array_base:
                _sens_mat = xp.asarray(sens_mat)

            else:
                _flattened_arr = np.asarray(sens_mat, dtype=object).flatten()
                _sens_mat = xp.zeros((num_components,) + self.basis_settings.basis_shape_active)
                for i, matrix_member in enumerate(_flattened_arr):
                    # calculate it
                    if hasattr(matrix_member, "get_Sn") or isinstance(matrix_member, str):
                        _sens_mat[i, :] = get_sensitivity(
                            self.basis_settings,
                            *self.sens_args,
                            sens_fn=matrix_member,
                            **self.sens_kwargs.flatten()[i],
                        )

                    else:
                        raise ValueError
            # setup in array form
            self._sens_mat = _sens_mat.reshape(tuple(outer_shape) + self.basis_settings.basis_shape_active)

        else:
            raise ValueError("Must input array or list.")

        self.channel_shape = self._sens_mat.shape[: -len(self.data_shape)]

        # Defer inv/det computation: a subsequent read of ``invC`` / ``detC``
        # will trigger ``_setup_det_and_inv`` once. This lets a chain like
        # ``A + B + C`` pay the inverse cost only at the final access, not
        # after every intermediate operation.
        self._inv_det_dirty = True

    @property
    def differential_component(self) -> float:
        """Pass-through to :attr:`basis_settings.differential_component` (df / dt / etc.)."""
        return self.basis_settings.differential_component

    # use the getitem to get a slice of the sensitivity matrix, then use that to get the corresponding slice of the determinant and inverse
    def get_slice(self, index: tuple | slice) -> SensitivityMatrixBase:
        """
        Get a time and frequency slice of the sensitivity matrix, and corresponding slices of the determinant and inverse.

        Args:
            index (tuple | slice): Slice, or tuple of slices, to apply to the sensitivity matrix.
                                   The slice(s) should select part of the time and frequency dimensions of the sensitivity matrix, which are the last dimensions of the array.

        Returns:
            A new SensitivityMatrixBase object with the sliced sensitivity matrix, and corresponding sliced determinant and inverse.
        """
        new_settings = self.basis_settings.get_slice(index)
        new_mat = SensitivityMatrixBase(new_settings, skip_inv_det=True)

        # Normalize index to a tuple so that multi-dimensional basis slices
        # (e.g. (time_slice, freq_slice) for STFT) unpack correctly when
        # combined with Ellipsis for the channel dimensions.
        basis_idx = index if isinstance(index, tuple) else (index,)

        new_mat.sens_mat = self.sens_mat[(Ellipsis,) + basis_idx]
        new_mat.detC = self.detC[basis_idx]
        new_mat.invC = self.invC[(Ellipsis,) + basis_idx]

        # now set skip_inv_det to False
        new_mat.do_inv_det = True

        return new_mat

    # def _setup_det_and_inv(self):
    #     """Determinant and inverse of TDI matrix."""

    #     # setup detC
    #     xp = get_array_module(self.sens_mat)

    #     # setup detC
    #     if self.sens_mat.ndim < 3:
    #         self.detC = xp.prod(self.sens_mat, axis=0)
    #         self.invC = 1 / self.sens_mat

    #     else:
    #         full_shape = tuple(range(len(self.sens_mat.shape)))

    #         basis_axes = full_shape[-len(self.data_shape) :]
    #         mat_axes = full_shape[: -len(self.data_shape)]
    #         transpose_shape = basis_axes + mat_axes
    #         self.detC = xp.linalg.det(self.sens_mat.transpose(transpose_shape))
    #         invC = xp.zeros_like(self.sens_mat.transpose(transpose_shape))
    #         invC[self.detC != 0.0] = xp.linalg.inv(
    #             self.sens_mat.transpose(transpose_shape)[self.detC != 0.0]
    #         )
    #         invC[self.detC == 0.0] = 1e-100

    #         # switch them after they were effectively switched above
    #         self.invC = invC.transpose(transpose_shape)
    def _setup_det_and_inv(self) -> None:
        """Determinant and inverse of TDI matrix. (Patched version)"""
        
        # Check if a custom array module is used (like cupy), fallback to numpy
        try:
            xp = get_array_module(self.sens_mat)
        except NameError:
            xp = np

        # setup detC
        if len(self.channel_shape) == 1:
            self._detC = xp.prod(self.sens_mat, axis=0)
            self._invC = 1 / self.sens_mat

        # TODO switch to Cholesky decomposition and inversion!
        else:
            assert len(self.channel_shape) == 2
            full_shape = tuple(range(len(self.sens_mat.shape)))

            basis_axes = full_shape[-len(self.data_shape):]
            mat_axes = full_shape[:-len(self.data_shape)]
            transpose_shape = basis_axes + mat_axes
            self._detC = xp.linalg.det(self.sens_mat.transpose(transpose_shape))

            tmp = self.sens_mat.transpose(transpose_shape).reshape((-1,) + self.channel_shape)

            _invC = xp.zeros_like(tmp)

            # adjust for nans in off-diagonals
            for i in range(3):
                for j in range(3):
                    if i != j:
                        tmp[np.isnan(tmp[:, i, j]), i, j] = 0.0

            batch = 100000
            inds = np.arange(0, tmp.shape[0], batch)
            if inds[0] < tmp.shape[0]:
                inds = np.concatenate([inds, np.array([tmp.shape[0]])])
            inds_bad = []
            for ind_st, ind_end in zip(inds[:-1], inds[1:]):
                try:
                    _invC[ind_st:ind_end] = xp.linalg.inv(tmp[ind_st:ind_end])
                except np.linalg.LinAlgError:
                    for i in range(ind_st, ind_end):
                        try:
                            _invC[i] = xp.linalg.inv(tmp[i])
                        except np.linalg.LinAlgError:
                            _invC[i] = 1e-100
                            inds_bad.append(i)
                # print(ind_st)

            inds_bad = np.asarray(inds_bad)

            invC = _invC.reshape(self.data_shape + self.channel_shape)

            # switch them after they were effectively switched above

            full_shape_rev = tuple(range(len(invC.shape)))

            basis_axes_rev = full_shape_rev[:len(self.data_shape)]
            mat_axes_rev = full_shape_rev[len(self.data_shape):]
            transpose_shape_rev = mat_axes_rev + basis_axes_rev
            self._invC = invC.transpose(transpose_shape_rev)

        # Sanitize pixels the noise model / matrix inverse cannot represent.
        # The analytic instrument-noise model diverges as f -> 0 (Sa_d ~
        # (2*pi*f)^-4, Soms_d ~ (2e-3/f)^4), so the WDM f=0 layer carries inf
        # covariance entries. ``xp.linalg.inv`` does NOT raise on inf/NaN
        # input -- it silently returns inf/NaN -- so the LinAlgError guard
        # above never fires and the non-finite inverse reaches the
        # likelihood as -inf. Physically these are infinite-noise pixels
        # carrying zero information: give them zero inverse-covariance
        # weight (and a unit determinant, i.e. no log-det contribution) so
        # the likelihood stays finite and they simply drop out. On empirical
        # (mojito NOISE-brick) PSDs every pixel is finite -> no-op.
        bad = ~xp.isfinite(self._invC)
        if bool(xp.any(bad)):
            n_bad = int(xp.count_nonzero(bad))
            self._invC = xp.where(bad, xp.zeros_like(self._invC), self._invC)
            _warn_zeroed_invc(n_bad)
        det_bad = ~xp.isfinite(self._detC)
        if bool(xp.any(det_bad)):
            self._detC = xp.where(det_bad, xp.ones_like(self._detC), self._detC)

        self._inv_det_dirty = False
            
    @property
    def invC(self) -> np.ndarray:
        """Inverse covariance Σ⁻¹.

        Computed lazily: a fresh ``sens_mat`` (from construction, ``__setitem__``,
        or an arithmetic op) just flips a dirty flag; the actual matrix inverse
        runs on the first read of ``invC`` (or ``detC``) afterwards. A chain
        ``A + B + C + …`` therefore pays the inverse cost exactly once, at the
        final access. ``do_inv_det=False`` (e.g. after slicing) suppresses the
        auto-recompute and returns whatever was last assigned.
        """
        if self._inv_det_dirty and self.do_inv_det:
            self._setup_det_and_inv()
        return self._invC

    @invC.setter
    def invC(self, value: np.ndarray) -> None:
        # Explicit assignment wins: clear the dirty flag so subsequent reads
        # return the just-assigned value rather than recomputing over it.
        self._invC = value
        self._inv_det_dirty = False

    @property
    def detC(self) -> np.ndarray:
        """Determinant det[Σ]. Lazily computed; see :attr:`invC` for semantics."""
        if self._inv_det_dirty and self.do_inv_det:
            self._setup_det_and_inv()
        return self._detC

    @detC.setter
    def detC(self, value: np.ndarray) -> None:
        self._detC = value
        self._inv_det_dirty = False

    def compute_inv_det(self) -> None:
        """Force-compute ``invC`` / ``detC`` now (rather than waiting for first read)."""
        self.do_inv_det = True
        if self._inv_det_dirty:
            self._setup_det_and_inv()

    def _combine(
        self,
        other: "SensitivityMatrixBase | np.ndarray | float",
        op: Callable,
    ) -> "SensitivityMatrixBase":
        """Combine ``self.sens_mat`` with ``other`` via ``op`` and return a new instance.

        The returned matrix shares ``basis_settings`` with ``self`` and starts
        out *dirty* — ``invC`` / ``detC`` are not computed until first read.
        """
        if isinstance(other, SensitivityMatrixBase):
            other_arr = other.sens_mat
        elif isinstance(other, (np.ndarray, cp.ndarray)):
            other_arr = other
        else:
            return NotImplemented

        if other_arr.shape != self.sens_mat.shape:
            raise ValueError(
                f"Shape mismatch combining SensitivityMatrixBase: "
                f"self.sens_mat.shape={self.sens_mat.shape} vs "
                f"other.shape={other_arr.shape}."
            )

        new = SensitivityMatrixBase(self.basis_settings)
        new.sens_mat = op(self.sens_mat, other_arr)
        return new

    def __add__(self, other):
        return self._combine(other, operator.add)

    def __sub__(self, other):
        return self._combine(other, operator.sub)

    def add(self, other) -> "SensitivityMatrixBase":
        """Object-oriented equivalent of ``self + other``. Returns a new matrix."""
        return self._combine(other, operator.add)

    def subtract(self, other) -> "SensitivityMatrixBase":
        """Object-oriented equivalent of ``self - other``. Returns a new matrix."""
        return self._combine(other, operator.sub)

    def __getitem__(self, index: Any) -> np.ndarray:
        """Indexing the class indexes the array."""
        return self.sens_mat[index]

    def __setitem__(self, index: Any, value: np.ndarray) -> np.ndarray:
        """Indexing the class indexes the array."""
        self.sens_mat[index] = value
        self._inv_det_dirty = True

    @property
    def ndim(self) -> int:
        """Dimensionality of sens mat array."""
        return self.sens_mat.ndim

    def flatten(self) -> np.ndarray:
        """Flatten sens mat array."""
        return self.sens_mat.reshape(-1, self.sens_mat.shape[-1])

    @property
    def shape(self) -> tuple:
        """Shape of sens mat array."""
        return self.sens_mat.shape

    def loglog(
        self,
        ax: Optional[plt.Axes] = None,
        fig: Optional[plt.Figure] = None,
        inds: Optional[int | tuple] = None,
        char_strain: Optional[bool] = False,
        **kwargs: dict,
    ) -> Tuple[plt.Figure, plt.Axes]:
        """Produce a log-log plot of the sensitivity.

        Args:
            ax: Matplotlib Axes objects to add plots. Either a list of Axes objects or a single Axes object.
            fig: Matplotlib figure object.
            inds: Integer index to select out which data to add to a single access.
                A list can be provided if ax is a list. They must be the same length.
            char_strain: If ``True``, plot in characteristic strain representation. **Note**: assumes the sensitivity
                is input as power spectral density.
            **kwargs: Keyword arguments to be passed to ``loglog`` function in matplotlib.

        Returns:
            Matplotlib figure and axes objects in a 2-tuple.


        """
        if (ax is None and fig is None) or (
            ax is not None and (isinstance(ax, list) or isinstance(ax, np.ndarray))
        ):
            if not isinstance(self.basis_settings, domains.FDSettings):
                raise NotImplementedError("Needs to be frequency domain for automatic plotting.")
            if ax is None and fig is None:
                outer_shape = self.shape[:-1]
                if len(outer_shape) == 2:
                    nrows = outer_shape[0]
                    ncols = outer_shape[1]
                elif len(outer_shape) == 1:
                    nrows = 1
                    ncols = outer_shape[0]

                fig, ax = plt.subplots(nrows, ncols, sharex=True, sharey=True)
                try:
                    ax = ax.ravel()
                except AttributeError:
                    ax = [ax]  # just one axis object, no list

            else:
                assert len(ax) == np.prod(self.shape[:-1])

            for i in range(np.prod(self.shape[:-1])):
                plot_in = self.flatten()[i]
                if char_strain:
                    plot_in = np.sqrt(self.basis_settings.f_arr * plot_in)
                ax[i].loglog(self.basis_settings.f_arr, plot_in, **kwargs)

        elif fig is not None:
            raise NotImplementedError

        elif isinstance(ax, plt.axes):
            if inds is None:
                raise ValueError(
                    "When passing a single axes object for `ax`, but also pass `inds` kwarg."
                )
            plot_in = self.sens_mat[inds]
            if char_strain:
                plot_in = np.sqrt(self.basis_settings.f_arr * plot_in)
            ax.loglog(self.basis_settings.f_arr, plot_in, **kwargs)

        else:
            raise ValueError("ax must be a list of axes objects or a single axes object.")

        return (fig, ax)


class SensitivityMatrix(SensitivityMatrixBase):
    """Container to hold sensitivity information.

    Args:
        basis_x: Frequency array in FD. Time array in TD. Wavelet basis in WDM. Etc.
        sens_mat: Input sensitivity list. The shape of the nested lists should represent the shape of the
            desired matrix. Each entry in the list must be an array, :class:`Sensitivity`-derived object,
            or a string corresponding to the :class:`Sensitivity` object.
        **sens_kwargs: Keyword arguments to pass to :func:`Sensitivity.get_Sn`.

    """

    def __init__(
        self,
        settings: domains.DomainSettingsBase,
        sens_mat: (
            List[List[np.ndarray | Sensitivity]]
            | List[np.ndarray | Sensitivity]
            | np.ndarray
            | Sensitivity
        ),
        *sens_args: tuple,
        sens_kwargs_mat=None,
        **sens_kwargs: dict,
    ) -> None:
        super().__init__(settings)
        self.sens_args = sens_args
        if sens_kwargs_mat is None:
            self.sens_kwargs = sens_kwargs
        else:
            self.sens_kwargs = sens_kwargs_mat

        self.sens_mat = sens_mat


class XYZ1SensitivityMatrix(SensitivityMatrix):
    """Default sensitivity matrix for XYZ (TDI 1)

    This is 3x3 symmetric matrix.

    Args:
        f: Frequency array.
        **sens_kwargs: Keyword arguments to pass to :func:`Sensitivity.get_Sn`.

    """

    def __init__(self, settings: domains.DomainSettingsBase, **sens_kwargs: dict) -> None:
        sens_mat = [
            [X1TDISens, XY1TDISens, ZX1TDISens],
            [XY1TDISens, Y1TDISens, YZ1TDISens],
            [ZX1TDISens, YZ1TDISens, Z1TDISens],
        ]
        super().__init__(settings, sens_mat, **sens_kwargs)


class XYZ2SensitivityMatrix(SensitivityMatrix):
    """
    Default sensitivity matrix for XYZ channels using TDI2 transfer functions.

    This creates a 3×3 Hermitian covariance matrix accounting for correlations
    between the X, Y, and Z TDI channels due to shared noise sources (S_pm and S_op).

    Matrix structure:
        Σ(f) = [ Σ_XX   Σ_XY   Σ_XZ ]
               [ Σ_YX   Σ_YY   Σ_YZ ]  at each frequency
               [ Σ_ZX   Σ_ZY   Σ_ZZ ]

    Args:
        f: Frequency array [Hz].
        **sens_kwargs: Keyword arguments to pass to Sensitivity.get_Sn()
            (e.g., model=lisa_models.sangria).

    Notes:
        - Inherits matrix inversion and determinant computation from SensitivityMatrix
        - The invC attribute provides Σ⁻¹(f) for likelihood computations
        - The detC attribute provides det[Σ(f)] for normalization
    """

    def __init__(self, settings: domains.DomainSettingsBase, **sens_kwargs: dict) -> None:
        """
        Initialize TDI2 sensitivity matrix.

        Args:
            settings: Domain settings containing frequency array and other parameters.
            **sens_kwargs: Keyword arguments for Sensitivity.get_Sn()
                Common kwargs:
                    - model: LISA noise model (e.g., sangria, sangria)
                    - stochastic_params: Parameters for galactic foreground
                    - stochastic_function: Custom stochastic function
        """
        # Define 3×3 matrix structure
        # Diagonal: X2, Y2, Z2 PSDs
        # Off-diagonal: XY2, YZ2, ZX2 CSDs
        sens_mat = [
            [X2TDISens, XY2TDISens, ZX2TDISens],
            [XY2TDISens, Y2TDISens, YZ2TDISens],
            [ZX2TDISens, YZ2TDISens, Z2TDISens],
        ]

        super().__init__(settings, sens_mat, **sens_kwargs)


class AET1SensitivityMatrix(SensitivityMatrix):
    """Default sensitivity matrix for AET (TDI 1)

    This is just an array because no cross-terms.

    Args:
        f: Frequency array.
        **sens_kwargs: Keyword arguments to pass to :func:`Sensitivity.get_Sn`.

    """

    def __init__(self, settings: domains.DomainSettingsBase, **sens_kwargs: dict) -> None:
        sens_mat = [A1TDISens, E1TDISens, T1TDISens]
        super().__init__(settings, sens_mat, **sens_kwargs)


class AET2SensitivityMatrix(SensitivityMatrix):
    """Default sensitivity matrix for AET (TDI 2)

    This is just an array because no cross-terms.

    Args:
        f: Frequency array.
        **sens_kwargs: Keyword arguments to pass to :func:`Sensitivity.get_Sn`.

    """

    def __init__(self, settings: domains.DomainSettingsBase, **sens_kwargs: dict) -> None:
        sens_mat = [A2TDISens, E2TDISens, T2TDISens]
        super().__init__(settings, sens_mat, **sens_kwargs)


class AE1SensitivityMatrix(SensitivityMatrix):
    """Default sensitivity matrix for AE (no T) (TDI 1)

    Args:
        f: Frequency array.
        **sens_kwargs: Keyword arguments to pass to :func:`Sensitivity.get_Sn`.

    """

    def __init__(self, settings: domains.DomainSettingsBase, **sens_kwargs: dict) -> None:
        sens_mat = [A1TDISens, E1TDISens]
        super().__init__(settings, sens_mat, **sens_kwargs)


class AE2SensitivityMatrix(SensitivityMatrix):
    """Default sensitivity matrix for AE (no T) (TDI 1)

    Args:
        f: Frequency array.
        **sens_kwargs: Keyword arguments to pass to :func:`Sensitivity.get_Sn`.

    """

    def __init__(self, settings: domains.DomainSettingsBase, **sens_kwargs: dict) -> None:
        sens_mat = [A2TDISens, E2TDISens]
        super().__init__(settings, sens_mat, **sens_kwargs)


class LISASensSensitivityMatrix(SensitivityMatrix):
    """Default sensitivity matrix adding :class:`LISASens` for the specified number of channels.

    Args:
        f: Frequency array.
        nchannels: Number of channels.
        **sens_kwargs: Keyword arguments to pass to :func:`Sensitivity.get_Sn`.

    """

    def __init__(
        self, settings: domains.DomainSettingsBase, nchannels: int, **sens_kwargs: dict
    ) -> None:
        sens_mat = [LISASens for _ in range(nchannels)]
        super().__init__(settings, sens_mat, **sens_kwargs)

def randc(shape):
    """Return complex Gaussian noise with the given ``shape`` (real + imaginary unit-variance)."""
    return np.random.randn(*shape) + 1j*np.random.randn(*shape)

def get_sensitivity(
    basis_settings: domains.DomainSettingsBase,
    *args: tuple,
    sens_fn: Optional[Sensitivity | str] = LISASens,
    return_type="PSD",
    fill_nans: float = np.nan,
    args_list: Optional[List[tuple]] = None,
    kwargs_list: Optional[List[dict]] = None,
    wdm_psd_method: str = "fold",
    stationary: bool = True,
    **kwargs,
) -> float | np.ndarray:
    """Generic sensitivity generator

    Same interface to many sensitivity curves.

    Args:
        f: Frequency array.
        *args: Any additional arguments for the sensitivity function ``get_Sn`` method.
        sens_fn: String or class that represents the name of the desired PSD function.
        return_type: Described the desired output. Choices are ASD,
            PSD, or char_strain (characteristic strain). Default is ASD.
        fill_nans: Value to fill nans in sensitivity (at 0 frequency).
            If ``None``, thens nans will be left in the array.
        wdm_psd_method: How to build the WDM (wavelet) noise PSD (ignored for
            non-WDM domains). ``"fold"`` (default) folds the full-resolution
            Fourier-domain PSD into the wavelet basis (matches the forward WDM
            transform; ``E[w_mn^2] == S_wdm[m]``). ``"layer_constant"`` is the
            faster approximation that treats the PSD as constant across a
            wavelet layer, ``S_wdm[m] = (1/2) Sn(f_layer_center)``.
        stationary: For WDM, whether the noise PSD is the same for every time
            pixel. When ``True`` (default) the Fourier-domain PSD is evaluated
            once and broadcast across all time pixels. When ``False``
            (time-varying noise) the stationary ``wdm_psd_method`` calculation is
            repeated per wavelet time column, each using its own Fourier-domain
            PSD supplied through ``args_list`` / ``kwargs_list`` (length ``Nt``).
        include_instrument: Forwarded to ``get_Sn`` (in ``kwargs``). ``True``
            (default) returns instrument + stochastic; ``False`` returns only the
            stochastic contribution (``model`` then unused) — folded through the
            same domain dispatch, so it works in FD, WDM, etc.
        **kwargs: Keyword arguments to pass to sensitivity function ``get_Sn`` method.

    Return:
        Sensitivity values.

    """

    if isinstance(sens_fn, str):
        sensitivity = check_sensitivity(sens_fn)

    elif hasattr(sens_fn, "get_Sn"):
        sensitivity = sens_fn

    else:
        raise ValueError(
            "sens_fn must be a string for a stock option or a class with a get_Sn method."
        )

    # Back-compat: callers from ``gbgpu`` (and other downstreams that pre-date
    # the DomainSettings-first signature) pass a raw frequency scalar/array
    # here. Dispatch straight to ``sensitivity.get_Sn`` on those inputs so
    # neighbouring packages don't break on the new contract.
    if not isinstance(basis_settings, domains.DomainSettingsBase):
        PSD = sensitivity.get_Sn(basis_settings, *args, **kwargs)
        if fill_nans is not None:
            PSD = np.nan_to_num(PSD, nan=fill_nans)
        if return_type == "PSD":
            return PSD
        if return_type == "ASD":
            return np.sqrt(PSD)
        if return_type == "char_strain":
            return np.sqrt(np.asarray(basis_settings) * PSD)
        raise ValueError(f"return_type {return_type!r} not supported.")

    if isinstance(basis_settings, domains.FDSettings):
        PSD = sensitivity.get_Sn(basis_settings.f_arr, *args, **kwargs)

    elif isinstance(basis_settings, domains.TDSettings):
        raise NotImplementedError
    elif isinstance(basis_settings, domains.STFTSettings):
        # Stationary-noise STFT PSD: evaluate the Fourier-domain PSD on the
        # active frequency bins (shape (NF_active,)) exactly as the FD branch
        # does, then replicate it across every STFT time segment so the result
        # matches basis_shape_active == (NT, NF_active). The noise is assumed
        # the same at each time bin; a time-varying STFT PSD would instead
        # supply a per-segment spectrum here.
        xp = get_array_module(basis_settings.f_arr)
        psd_f = sensitivity.get_Sn(basis_settings.f_arr, *args, **kwargs)
        PSD = xp.repeat(xp.asarray(psd_f)[None, :], basis_settings.NT, axis=0)
    elif isinstance(basis_settings, domains.WDMSettings):
        if kwargs_list is None:
            kwargs_list = [kwargs for _ in range(basis_settings.Nt)]
        else:
            assert isinstance(kwargs_list, list)
            assert len(kwargs_list) == basis_settings.Nt
            for tmp in kwargs_list:
                if not isinstance(tmp, dict):
                    raise ValueError(
                        "Value in kwargs_list is not a dictionary. Must be a dictionary."
                    )

        if args_list is None:
            args_list = [args for _ in range(basis_settings.Nt)]
        else:
            assert isinstance(args_list, list)
            assert len(args_list) == basis_settings.Nt
            for tmp in args_list:
                if not isinstance(tmp, tuple) and not isinstance(tmp, list):
                    raise ValueError("Value in args_list is not a tuple. Must be a tuple.")
            
        xp = get_array_module(basis_settings.f_arr)
        # equation for stationary noise (https://arxiv.org/pdf/2009.00043; eq. 19)
        # npts = 3
        # x = np.linspace(basis_settings.f_arr_edges[:-1],  basis_settings.f_arr_edges[1:], num=npts, axis=-1)
        # integrand = xp.asarray([sensitivity.get_Sn(x, *_args, **_kwargs) for _args, _kwargs in zip(args_list, kwargs_list)]).transpose(1, 0, 2)

        # # this is to match tyson's code. I have questions
        # h = 1.0
        # f0 = integrand[:, :, 0]
        # f1 = integrand[:, :, 1]
        # f2 = integrand[:, :, 2]
        # PSD = simpson_3_integral = h*(f0 + 4.0*f1 + f2)/6.0
        # 0.25 is fudge factor from tysons code
        # f_c = np.fft.rfftfreq(basis_settings.N, basis_settings.data_dt)
        # psd = sensitivity.get_Sn(f_c, *args_list[0], **kwargs_list[0])

        # psd_fd = domains.FDSignal(psd, settings=domains.FDSettings(f_c.shape[0], f_c[1] - f_c[0]))
        # PSD = psd_fd.wdmtransform(settings=basis_settings, is_psd=True)[0]

        if wdm_psd_method not in ("fold", "layer_constant"):
            raise ValueError(
                f"wdm_psd_method must be 'fold' or 'layer_constant', got {wdm_psd_method!r}."
            )

        def _wdm_layer_psd(_args, _kwargs):
            """Per-layer wavelet PSD column (length ``Nf_active``) for a single
            Fourier-domain noise spectrum. For locally stationary noise the
            folded PSD is independent of the wavelet time pixel, so one column
            fully describes it; the non-stationary path calls this once per
            time column with that column's own spectrum."""
            if wdm_psd_method == "layer_constant":
                # approximation: PSD constant across each wavelet layer,
                # evaluated at the layer centre frequencies.
                f_c = basis_settings.f_arr
                return 1 / 2 * sensitivity.get_Sn(f_c, *_args, **_kwargs)

            # exact: fold the full-resolution Fourier-domain PSD into the
            # wavelet basis. Validated so that E[w_mn^2] == S_wdm[m] against the
            # forward WDM transform (see wdm_noise_validation.py). The fold is
            # time-column independent, so we keep a single representative column.
            f_full = xp.fft.rfftfreq(basis_settings.N, basis_settings.data_dt)
            df = float(f_full[1] - f_full[0])
            psd_full = sensitivity.get_Sn(f_full, *_args, **_kwargs)
            psd_fd = domains.FDSignal(
                psd_full,
                domains.FDSettings(
                    f_full.shape[0], df, force_backend=basis_settings.backend
                ),
            )
            folded = xp.real(psd_fd.wdmtransform(settings=basis_settings, is_psd=True)[0])
            return folded[:, 0]

        if stationary:
            # STATIONARY: evaluate the Fourier-domain PSD once and broadcast the
            # single folded layer column across every wavelet time pixel.
            col = _wdm_layer_psd(args_list[0], kwargs_list[0])
            PSD = xp.repeat(col[:, None], basis_settings.Nt_active, axis=-1)

        else:
            # NON-STATIONARY (time-varying): repeat the stationary fold /
            # layer_constant calculation per wavelet time column, each with its
            # own Fourier-domain PSD supplied through args_list / kwargs_list
            # (both length Nt). active_slice_t selects the active columns.
            cols = [
                _wdm_layer_psd(args_list[g], kwargs_list[g])
                for g in range(basis_settings.ind_min_t, basis_settings.ind_max_t + 1)
            ]
            PSD = xp.stack(cols, axis=-1)

    else:
        raise ValueError(
            f"Domain type entered ({type(basis_settings)}). Needs to be one of {domains.get_available_domains()}"
        )

    if fill_nans is not None:
        assert isinstance(fill_nans, float)
        PSD[np.isnan(PSD)] = fill_nans

    if return_type == "PSD":
        return PSD

    elif return_type == "ASD":
        return PSD ** (1 / 2)

    elif return_type == "char_strain":
        return (basis_settings.f_arr * PSD) ** (1 / 2)

    else:
        raise ValueError("return_type must be PSD, ASD, or char_strain.")


__stock_sens_options__ = [
    "X1TDISens",
    "Y1TDISens",
    "Z1TDISens",
    "XY1TDISens",
    "YZ1TDISens",
    "ZX1TDISens",
    "A1TDISens",
    "E1TDISens",
    "T1TDISens",
    "X2TDISens",
    "Y2TDISens",
    "Z2TDISens",
    "XY2TDISens",
    "YZ2TDISens",
    "ZX2TDISens",
    "LISASens",
    "CornishLISASens",
    "FlatPSDFunction",
]


def get_stock_sensitivity_options() -> List[Sensitivity]:
    """Get stock options for sensitivity curves.

    Returns:
        List of stock sensitivity options.

    """
    return __stock_sens_options__


__stock_sensitivity_mat_options__ = [
    "XYZ1SensitivityMatrix",
    "XYZ2SensitivityMatrix",
    "AET1SensitivityMatrix",
    "AE1SensitivityMatrix",
]


def get_stock_sensitivity_matrix_options() -> List[SensitivityMatrix]:
    """Get stock options for sensitivity matrix.

    Returns:
        List of stock sensitivity matrix options.

    """
    return __stock_sensitivity_mat_options__


def get_stock_sensitivity_from_str(sensitivity: str) -> Sensitivity:
    """Return a LISA sensitivity from a ``str`` input.

    Args:
        sensitivity: Sensitivity indicated with a ``str``.

    Returns:
        Sensitivity associated to that ``str``.

    """
    if sensitivity not in __stock_sens_options__:
        raise ValueError(
            "Requested string sensitivity is not available. See lisatools.sensitivity documentation."
        )
    return globals()[sensitivity]


def check_sensitivity(sensitivity: Any) -> Sensitivity:
    """Check input sensitivity.

    Args:
        sensitivity: Sensitivity to check.

    Returns:
        Sensitivity checked. Adjusted from ``str`` if ``str`` input.

    """
    if isinstance(sensitivity, str):
        sensitivity = get_stock_sensitivity_from_str(sensitivity)

    if not issubclass(sensitivity, Sensitivity):
        raise ValueError("sensitivity argument not given correctly.")

    return sensitivity


# Number of epochs the FD transfer-function average is decimated to, spanning the
# full orbit. The constellation breathing is smooth on day-to-month scales (dominant
# period ~1 yr), so ~daily resolution (1024 pts over a ~2 yr orbit) reproduces the
# average over the full native LTT grid (~25M pts) to well below 0.1% -- while the
# full grid is infeasible to evaluate the transfer functions on.
_N_AVERAGE_EPOCHS = 1024

# Noise-amplitude layouts accepted by XYZSensitivityBackend(noise_symmetry=...).
# "asymmetric" uses one OMS and one TM amplitude per MOSA, in orbits.LINKS order.
NOISE_SYMMETRIES = {"symmetric": 1, "asymmetric": 6}
MOSA_NAMES = ["12", "23", "31", "13", "32", "21"]

# TM proxy parameters for the asymmetric model (scripts/notes/TM_PROXY_PARAMS.md).
# The per-MOSA TM PSDs P = b^2 are degenerate: the data constrain the arm sums P_ij + P_ji
# well, two arm asymmetries weakly, and the shift P_cw += t, P_ccw -= t of the clockwise
# MOSAs (12, 23, 31) against the counter-clockwise ones (13, 32, 21) not at all. Per arm
# k = 12, 23, 31 (ij the clockwise MOSA) the proxies are the arm ASD
# A_k = sqrt((P_ij + P_ji) / 2) and the asymmetry d_k = (P_ij - P_ji) / (P_ij + P_ji) in (-1, 1).
TM_PROXY_ARMS = ["12", "23", "31"]
TM_PROXY_NAMES = [f"A_tm_{k}" for k in TM_PROXY_ARMS] + [f"d_tm_{k}" for k in TM_PROXY_ARMS]


def tm_proxy_to_mosa(A_12, A_23, A_31, d_12, d_23, d_31):
    """Arm ASDs and asymmetries -> per-MOSA TM amplitudes, in ``MOSA_NAMES`` order.

    ``P_ij = A_k^2 (1 + d_k)`` and ``P_ji = A_k^2 (1 - d_k)``, ``b = sqrt(P)``. Inverse of
    :func:`tm_mosa_to_proxy`. Works elementwise on scalars or numpy/cupy arrays.
    """
    return (
        A_12 * (1 + d_12) ** 0.5,  # 12
        A_23 * (1 + d_23) ** 0.5,  # 23
        A_31 * (1 + d_31) ** 0.5,  # 31
        A_31 * (1 - d_31) ** 0.5,  # 13
        A_23 * (1 - d_23) ** 0.5,  # 32
        A_12 * (1 - d_12) ** 0.5,  # 21
    )


def tm_mosa_to_proxy(b_12, b_23, b_31, b_13, b_32, b_21):
    """Per-MOSA TM amplitudes (``MOSA_NAMES`` order) -> ``(A_12, A_23, A_31, d_12, d_23, d_31)``."""
    arms = [(b_12**2, b_21**2), (b_23**2, b_32**2), (b_31**2, b_13**2)]
    A = [((p + q) / 2) ** 0.5 for p, q in arms]
    d = [(p - q) / (p + q) for p, q in arms]
    return (*A, *d)


def make_tm_proxy_transform(ndim: int = 2 * len(MOSA_NAMES), tm_start: int = len(MOSA_NAMES)):
    """``TransformContainer`` mapping the TM proxies to per-MOSA TM amplitudes.

    The sampling vector keeps the asymmetric layout (6 OMS, then 6 TM slots, then any
    spline parameters); the TM slots hold ``TM_PROXY_NAMES`` and are mapped in place to
    the per-MOSA amplitudes that :meth:`XYZSensitivityBackend.split_psd_params` expects.
    """
    try:
        from eryn.utils import TransformContainer
    except (ImportError, ModuleNotFoundError):
        raise ImportError(
            "eryn is required for the TM proxy transform. Install with `pip install eryn`."
        )

    basis = list(range(ndim))
    return TransformContainer(
        input_basis=basis,
        output_basis=basis,
        parameter_transforms={tuple(range(tm_start, tm_start + len(MOSA_NAMES))): tm_proxy_to_mosa},
    )


class XYZSensitivityBackend(LISAToolsParallelModule, SensitivityMatrixBase):
    """3x3 XYZ TDI sensitivity matrix backed by the C++/CUDA detector kernels.

    Wraps :class:`LISAToolsParallelModule` (for backend dispatch) and
    :class:`SensitivityMatrixBase` (for the matrix interface). The matrix is
    computed at the basis frequencies via the native ``SensitivityMatrixWrap``
    using averaged light-travel-times derived from the supplied orbits, with
    optional spline interpolation and galactic-foreground contributions.
    Currently supports TDI generations 1 and 2, but only XYZ channels.

    Args:
        orbits: Configured :class:`~lisatools.detector.L1Orbits` instance providing
            light travel times and spacecraft positions.
        settings: Domain settings (frequency or time-frequency) the matrix is
            evaluated on.
        data_dt_settings: time domain settings for the data. If provided and the `settings` are frequency domain, 
            the time-domain settings will be used to compute the transfer functions. 
            Otherwise, the time array used for this will be derived from the orbits.
        tdi_generation: 1 for TDI 1.5 or 2 for TDI 2.0.
        use_splines: If ``True``, use Akima spline interpolation for the noise
            knots passed in :meth:`set_sensitivity_matrix`.
        spline_order: Order of the Akima interpolant (passed through to
            :class:`cudakima.AkimaInterpolant1D`).
        force_backend: Backend selector (``"cpu"`` or a CUDA name); see
            :class:`LISAToolsParallelModule`.
        mask_percentage: Fractional bandwidth around transfer-function dips that
            is masked out (defaults to ``0.05``).
        galactic_grid_kwargs: Optional dictionary of keyword arguments to set up
            the galactic grid for foreground contributions. If ``None`` or empty,
            the galactic grid is not included in the sensitivity matrix;
            otherwise the dictionary is passed to :meth:`_setup_galactic_grid`.
        window_values: Optional window applied to the time-domain data; used for
            normalising the resulting PSD (accounts for windowing-induced loss
            of power). If ``convolve_window`` is ``True``, the window values are
            convolved with the sensitivity matrix components along the main frequency diagonal. 
            Otherwise, only the amplitude is corrected.
        convolve_window: Whether to convolve the window with the sensitivity
            matrix components along the main frequency diagonal. Default is ``False``.
            If ``True``, the backend likelihood computation will be split in two steps, with the convolution applied in python.
        filters_response: Optional array of filter responses to apply to the sensitivity matrix. If provided, it should be of shape (n_freqs).
        alias_frequencies: Optional signed alias frequencies, shape ``(n_alias, n_freqs)``,
            to model the aliasing of the downsampling step. Decimating by ``D`` to the
            rate ``fs'`` folds whatever power the anti-aliasing filters leave at
            ``k fs' +- f`` (below the original Nyquist) onto ``f``; the filter response
            ``|H(f)|^2`` alone only accounts for the attenuation, not for this extra
            power, which biases the model near the new Nyquist and in the TDI notches.
            Each row is one alias, ``-(k fs' - f)`` (folded from a negative frequency,
            cross-spectra conjugated) or ``+(k fs' + f)``. The covariance then becomes
            ``C(f) = |H(f)|^2 S(f) + sum_a |H(|f_a|)|^2 S(f_a)``. Build both arrays with
            :meth:`~lisatools.globalfit.preprocessing.BaseProcessingStep.get_alias_response`.
            Requires ``alias_filters_response``; not supported with ``use_splines``.
        alias_filters_response: Filter power response ``|H(|f_a|)|^2`` at
            ``alias_frequencies``, same shape.
        average_transfer_functions: Whether to average the TDI transfer functions
            over the orbit (``True``) or use the values at a single average epoch
            (``False``), in the case of a frequency-domain basis. Default is
            ``False``.
        smoothing_sigma: Sigma for smoothing the sensitivity matrix around the
            zero dips. Default is ``1.0``. If ``None``, no smoothing is applied.
        noise_symmetry: ``"symmetric"`` (default) uses one OMS and one TM amplitude
            for all MOSAs. ``"asymmetric"`` uses one amplitude per MOSA (6 OMS + 6 TM,
            ordered as ``orbits.LINKS``: 12, 23, 31, 13, 32, 21) on the same
            spectral shapes. See :meth:`split_psd_params` for the parameter layout.
        fft_batch_size: Number of rows (one row = one PSD component in one time
            segment) per FFT batch in the window convolution. On a CUDA backend an
            integer is an upper bound: the batch is ``min(fft_batch_size,
            next_pow2(n_rows), budget)`` rows, padded, so the plan sizes stay few. ``"auto"`` (default) uses
            ``min(next_pow2(n_rows), prev_pow2(budget))`` rows: powers of two only, so at
            most ~log2(budget) cuFFT plans, and < 2x padding. The budget is
            ``max(1, mem // (64 N))`` rows (``N`` = window length, ~64 B of FFT scratch
            per sample and row), with ``mem`` half the device memory free (incl. the
            cupy pool's free blocks) at the call. If ``None``, all rows go through in one
            batch (one plan per distinct row count). On CPU batches are never padded and
            ``"auto"`` means all rows at once.
        psd_batch_size: Maximum number of PSDs (walkers) per backend call in
            :meth:`compute_log_like`. Bounds the per-call memory of the window
            convolution (~``num_psds`` x 6 covariance entries on the full grid);
            PSDs are independent, so results are identical to the unchunked call.
            ``None`` (default): all PSDs in one call.
        window_convolution_mode: How ``convolve_window`` is evaluated in
            :meth:`compute_log_like` and :meth:`compute_sensitivity_matrix` (see
            :mod:`lisatools.convolution_helpers`). ``"exact"`` (default): instrument noise
            from window-convolved bases built once, galactic foreground from one real
            convolution per walker; no per-walker covariance arrays. Equal to the full
            convolution up to FFT round-off. With splines there is no exact
            factorization and the full per-walker convolution is used.
            ``"factorized"``: as ``"exact"``, but with splines the per-walker spline
            factor is applied after the convolution, ``conv(10^spl T) ~= 10^spl conv(T)``
            -- an approximation, accurate for long observations (2 yr: |delta log L|
            <~ 0.5 above 1 mHz) but not for segments of a few days; see
            ``scripts/window_conv/agent5_error_budget.md``. ``"legacy"``: always the
            full per-walker convolution of every entry.
        galaxy_fmax: Frequency [Hz] above which the galactic foreground is treated as
            zero in the exact window convolution (checked per call against a rigorous
            bound; falls back to the full band with a warning). ``None`` (default):
            whole band.
<<<<<<< HEAD
        sgwb_kwargs: Isotropic SGWB with the full finite-arm response
            (:mod:`lisatools.sgwb_convolution`), e.g.
            ``dict(stochastic_fn=PowerLawSGWB)``; its parameters are passed per walker as
            ``compute_log_like(..., sgwb_params_all=...)``. Optional keys: ``stochastic_kwargs``
            (template keywords, e.g. ``dict(fref=1e-3)``), ``rank_tol``
            (low-rank tolerance, default 1e-10), ``psd_batch``, ``row_batch`` and the
            :class:`~lisatools.sgwb_response.IsotropicSGWBResponse` keywords. Requires
            ``convolve_window=True`` with the fast window convolution (``"exact"`` mode
            without splines, or ``"factorized"``). ``None`` (default): no SGWB.
=======
        device_galactic_grids: Map from device to its galactic grid, handed on by
            :attr:`kwargs` so that a backend and its copies hold one grid per device.
            Leave it out for a new backend.
>>>>>>> origin/l2d-dev
    """

    def __init__(
        self,
        orbits: Orbits | L1Orbits,
        settings: DomainSettingsBase,
        data_td_settings: Optional[TDSettings] = None,
        tdi_generation: int = 2,
        use_splines: bool = False,
        spline_order: Optional[str] = "cubic",
        force_backend: Optional[str] = "cpu",
        mask_percentage: Optional[float] = None,
        galactic_grid_kwargs: Optional[dict] = None,
        window_values: Optional[NDArrayLike] = None,
        convolve_window: bool = False,
        filters_response: Optional[NDArrayLike] = None,
        average_transfer_functions: bool = False,
        smoothing_sigma: Optional[float] = 1.0,
        noise_symmetry: str = "symmetric",
        fft_batch_size: Optional[int | str] = "auto",
        alias_frequencies: Optional[NDArrayLike] = None,
        alias_filters_response: Optional[NDArrayLike] = None,
        psd_batch_size: Optional[int] = None,
        window_convolution_mode: str = "exact",
        galaxy_fmax: Optional[float] = None,
<<<<<<< HEAD
        sgwb_kwargs: Optional[dict] = None,
=======
        device_galactic_grids: Optional[dict] = None,
>>>>>>> origin/l2d-dev
    ):
        LISAToolsParallelModule.__init__(self, force_backend=force_backend)
        if noise_symmetry not in NOISE_SYMMETRIES:
            raise ValueError(
                f"noise_symmetry must be one of {list(NOISE_SYMMETRIES)}, got {noise_symmetry!r}."
            )
        self.noise_symmetry = noise_symmetry
        SensitivityMatrixBase.__init__(self, settings)

        assert self.backend.xp == orbits.xp, "Orbits and Sensitivity backend mismatch."

        self.orbits = orbits  # configures lazily on first use

        self.tdi_generation = tdi_generation
        self.channel_shape = (3, 3)

        _use_gpu = force_backend != "cpu"

        self.use_splines = use_splines
        self.spline_order = spline_order
        self.spline_interpolant = AkimaInterpolant1D(
            use_gpu=_use_gpu, threadsperblock=NUM_SPLINE_THREADS, order=spline_order
        )

        self.mask_percentage = mask_percentage if mask_percentage is not None else 0.05
        self._smoothing_sigma = smoothing_sigma
        if not (fft_batch_size is None or fft_batch_size == "auto"
                or (isinstance(fft_batch_size, (int, np.integer)) and fft_batch_size > 0)):
            raise ValueError(f"fft_batch_size must be a positive int, 'auto' or None; got {fft_batch_size!r}.")
        self._fft_batch_size = fft_batch_size
        if psd_batch_size is not None and int(psd_batch_size) < 1:
            raise ValueError(f"psd_batch_size must be a positive int or None; got {psd_batch_size!r}.")
        self.psd_batch_size = None if psd_batch_size is None else int(psd_batch_size)
        if window_convolution_mode not in WINDOW_CONVOLUTION_MODES:
            raise ValueError(
                f"window_convolution_mode must be one of {WINDOW_CONVOLUTION_MODES}, got {window_convolution_mode!r}."
            )
        self.window_convolution_mode = window_convolution_mode
        self.galaxy_fmax = galaxy_fmax
        if sgwb_kwargs is not None and "stochastic_fn" not in sgwb_kwargs:
            raise ValueError("sgwb_kwargs needs 'stochastic_fn' (the SGWB spectral template).")
        self.sgwb_kwargs = sgwb_kwargs

        self.window_values = window_values
        self.convolve_window = convolve_window
        self.filters_response = filters_response
        if (alias_frequencies is None) != (alias_filters_response is None):
            raise ValueError("alias_frequencies and alias_filters_response must be given together.")
        if alias_frequencies is not None and use_splines:
            raise NotImplementedError("Downsampling aliasing is not supported with use_splines.")
        self.alias_frequencies = alias_frequencies
        self.alias_filters_response = alias_filters_response

        self.data_td_settings = data_td_settings
        self.average_transfer_functions = average_transfer_functions
        self._averaging_active = False   # set True by get_averaged_ltts() in FD averaged mode

        self._setup()

        self.galactic_grid_kwargs = galactic_grid_kwargs # for propagation to copies
        # * A grid takes device memory outside the pool, 87 MiB on the full band
        self.device_galactic_grids = {} if device_galactic_grids is None else device_galactic_grids
        include_galaxy = (isinstance(galactic_grid_kwargs, dict) and len(galactic_grid_kwargs) > 0)

        if include_galaxy:
            self._sanitize_galactic_grid_kwargs(galactic_grid_kwargs)
            self._setup_galactic_grid(**galactic_grid_kwargs)

    @property
    def kwargs(self):
        return {
            "orbits": self.orbits,
            "settings": self.basis_settings,
            "data_td_settings": self.data_td_settings,
            "tdi_generation": self.tdi_generation,
            "use_splines": self.use_splines,
            "spline_order": self.spline_order,
            "force_backend": self.backend.backend_name.split("_")[-1],
            "mask_percentage": self.mask_percentage,
            "filters_response": self.filters_response,
            "galactic_grid_kwargs": self.galactic_grid_kwargs,  # propagate to copies
            "window_values": self.window_values,
            "convolve_window": self.convolve_window,
            "average_transfer_functions": self.average_transfer_functions,
            "smoothing_sigma": self.smoothing_sigma,
            "noise_symmetry": self.noise_symmetry,
            "fft_batch_size": self._fft_batch_size,
            "alias_frequencies": self.alias_frequencies,
            "alias_filters_response": self.alias_filters_response,
            "psd_batch_size": self.psd_batch_size,
            "window_convolution_mode": self.window_convolution_mode,
            "galaxy_fmax": self.galaxy_fmax,
<<<<<<< HEAD
            "sgwb_kwargs": self.sgwb_kwargs,
=======
            "device_galactic_grids": self.device_galactic_grids,
>>>>>>> origin/l2d-dev
        }

    @property
    def n_noise_par(self) -> int:
        """Amplitudes per noise type: 1 (symmetric) or 6 (asymmetric, one per MOSA)."""
        return NOISE_SYMMETRIES[self.noise_symmetry]

    @property
    def psd_param_names(self) -> list:
        """Names of the amplitude parameters, in the order :meth:`split_psd_params` expects."""
        if self.n_noise_par == 1:
            return ["S_oms", "S_tm"]
        return [f"S_oms_{m}" for m in MOSA_NAMES] + [f"S_tm_{m}" for m in MOSA_NAMES]

    def split_psd_params(self, psd_params):
        """Split PSD parameters into OMS amplitudes, TM amplitudes and spline parameters.

        Layout of the last axis: ``n`` OMS amplitudes, ``n`` TM amplitudes, then any
        spline parameters, with ``n = n_noise_par``.

        Args:
            psd_params: Shape ``(ndim,)`` for one PSD or ``(num_psds, ndim)``.

        Returns:
            ``(Soms, Sa, spline_params)``. Soms and Sa have shape ``(..., n)`` for the
            asymmetric model and ``(...)`` for the symmetric one. ``spline_params``
            has shape ``(..., ndim - 2 n)``.
        """
        n = self.n_noise_par
        Soms, Sa, spline_params = psd_params[..., :n], psd_params[..., n : 2 * n], psd_params[..., 2 * n :]
        if n == 1:
            Soms, Sa = Soms[..., 0], Sa[..., 0]
        return Soms, Sa, spline_params

    @property
    def xp(self):
        """Array module."""
        return self.backend.xp

    @property
    def smoothing_sigma(self):
        """Sigma for smoothing the sensitivity matrix around the zero dips."""
        return self._smoothing_sigma

    @smoothing_sigma.setter
    def smoothing_sigma(self, x):
        """Set the smoothing sigma for the sensitivity matrix around the zero dips."""
        self._smoothing_sigma = x

    @property
    def time_indices(self):
        """Integer indices into the time axis used by the C++ backend."""
        return self._time_indices


    @time_indices.setter
    def time_indices(self, x):
        """Set the time-index array used by the C++ backend."""
        self._time_indices = x

    @property
    def window_kernel(self):
        """Window kernel for convolution with the sensitivity matrix."""
        if not hasattr(self, "_window_kernel"):
            raise AttributeError("Window kernel has not been set")
        return self._window_kernel

    @property
    def window_kernel_fft(self):
        """FFT of the window kernel for convolution with the sensitivity matrix."""
        if not hasattr(self, "_window_kernel_fft"):
            raise AttributeError("Window kernel FFT has not been set")
        return self._window_kernel_fft

    @window_kernel.setter
    def window_kernel(self, x):
        """Set the window kernel for convolution with the sensitivity matrix."""
        self._window_kernel = x
        self._window_kernel_fft = self.xp.fft.fft(self._window_kernel)
        # |W|^2 of a real window is real and even, so its FFT is real: the
        # convolution can run on rfft/irfft (see _convolve_matrix_components)
        self._window_kernel_fft_real = self.xp.ascontiguousarray(self._window_kernel_fft.real)
        # convolution response to a unit imaginary entry at DC / Nyquist, the only
        # bins where the one-sided input can break Hermitian symmetry
        N = len(x)
        self._window_kernel_dc = self.xp.ascontiguousarray(x[: N // 2 + 1])
        self._window_kernel_nyq = self.xp.ascontiguousarray(x[N // 2 :: -1]) if N % 2 == 0 else None

    @property
    def fft_batch_size(self):
        """Rows per FFT batch in the window convolution (``None``: all rows at once;
        ``"auto"``: from the memory budget, see the class docstring)."""
        return self._fft_batch_size

    def _fft_batch_rows(self, n_rows: int) -> int:
        """Rows of the FFT buffer used to convolve ``n_rows`` rows (in batches).

        GPU: the buffer size does not follow ``n_rows`` (fixed, or a power of two for
        ``"auto"``; padded with zero rows) so cuFFT plans and their workspaces are reused
        across walker counts, and it never exceeds the free-memory budget. CPU: no plan
        cache to protect, never padded.
        """
        bs = self._fft_batch_size
        if bs is None:
            return n_rows
        if self.xp is np:
            return n_rows if bs == "auto" else min(int(bs), n_rows)
        from cupy.cuda import runtime  # not `from cupy.cuda.runtime import ...`

        # half the free device memory at ~64 B per sample and row (complex input,
        # real irfft output, rfft output, cuFFT workspace)
        free = runtime.memGetInfo()[0] + self.xp.get_default_memory_pool().free_bytes()
        budget = max(1, int(0.5 * free) // (64 * len(self.window_values)))
        if bs == "auto":
            # powers of two only: at most ~log2(budget) distinct plans, < 2x padding
            return min(1 << (max(n_rows, 1) - 1).bit_length(), 1 << (budget.bit_length() - 1))
        return min(int(bs), 1 << (max(n_rows, 1) - 1).bit_length(), budget)

    @property
    def active_slice(self):
        """Slice object for the active frequency bins in the sensitivity matrix."""

        if hasattr(self.basis_settings, "active_slice"):
            return self.basis_settings.active_slice
        else:
            return slice(None)

    def get_averaged_ltts(self) -> tuple[np.ndarray, np.ndarray]:
        """Compute averaged and differential light-travel times across LISA links.

        Reads orbital light-travel times at the segment centre times (STFT/WDM) or
        at the appropriate FD epoch(s), then forms per-arm averages and differences
        needed by the C++ sensitivity kernel.

        Link ordering follows ``orbits.LINKS``: [12, 23, 31, 13, 32, 21].
        Averages are taken between opposite-direction pairs (12↔21, 23↔32, 31↔13).

        Returns:
            avg_ltts: Mean light-travel times per arm. Shape ``(n_epochs, 6)``.
            delta_ltts: Signed difference (forward − backward) per arm. Shape ``(n_epochs, 6)``.

        Note:
            ``n_epochs`` (the first axis of the returned arrays — it becomes the C++
            wrap's ``n_times`` in :meth:`_setup`) is **not** always equal to
            ``len(self.time_indices)``:

            * STFT/WDM and FD non-averaging: ``n_epochs == len(self.time_indices)``
              (one per segment, or 1 for FD).
            * **FD averaging mode** (``average_transfer_functions=True``): the returned
              arrays hold ``N ≈ _N_AVERAGE_EPOCHS`` decimated orbit epochs while
              ``self.time_indices == [0]``. This mismatch is deliberate. Those N epochs
              exist **only** to feed the one-time transfer-function average in
              :meth:`_build_and_attach_averaged_tfs` (which evaluates the 12 TFs at all
              N epochs via ``get_noise_tfs_wrap`` and means them). The likelihood and
              :meth:`compute_sensitivity_matrix` instead read the precomputed averaged
              TFs — ``get_noise_covariance`` indexes ``*_avg[f_idx]`` and ignores
              ``time_index`` — so they iterate a SINGLE effective time. Once the average
              is built, the wrap's N-epoch LTT array is no longer read in averaged mode.
        """
        # first, compute the average ltts and their differences.
        # check if we need multiple time points
        if hasattr(self.basis_settings, "t_arr"):
            t_arr = self.xp.asarray(self.basis_settings.t_arr)

            tiled_times = self.xp.tile(
                t_arr[:, self.xp.newaxis], (1, 6)
            ).flatten()  # compute ltts at these times with orbits

            links = self.xp.tile(self.xp.asarray(self.orbits.LINKS), (t_arr.shape[0],))

            ltts = self.orbits.get_light_travel_times(tiled_times, links).reshape(len(t_arr), 6)

            self.time_indices = self.xp.arange(len(t_arr), dtype=self.xp.int32)


        else:
            base_t_arr = self.data_td_settings.t_arr if self.data_td_settings is not None else self.orbits.ltt_t
            # Average the transfer functions over the td data support if available, else on the 
            # FULL orbit span. orbits.ltt_t is
            # the native LTT time grid (fine cadence, ~25M pts); the breathing is smooth
            # on day-to-month scales, so we decimate to ~daily resolution -> numerically
            # identical to the full-grid average but tractable. No user-provided
            # epoch count needed.
            t_full = self.xp.asarray(base_t_arr)
            stride = max(1, int(len(t_full) // _N_AVERAGE_EPOCHS))
            t_arr = t_full[::stride]

            tiled_times = self.xp.tile(t_arr[:, self.xp.newaxis], (1, 6)).flatten()
            links = self.xp.tile(self.xp.asarray(self.orbits.LINKS), (t_arr.shape[0],))
            ltts = self.orbits.get_light_travel_times(tiled_times, links).reshape(len(t_arr), 6)
            # single effective epoch: the orbit-averaged LTTs, i.e. C(E[L])
            if self.average_transfer_functions:
                self._averaging_active = True
            else:
                ltts = self.xp.mean(ltts, axis=0)[self.xp.newaxis, :]

            self.time_indices = self.xp.array([0], dtype=self.xp.int32)


        # with orbits.LINKS order: 12, 23, 31, 13, 32, 21, we need averages between pairs
        # pairs: (12,21), (23,32), (31,13)
        # Use direct indexing to avoid assignment issues with shape (1, 6) arrays
        indices = [0, 1, 2, 3, 4, 5]
        opposite_indices = indices[::-1]

        avg_ltts = 0.5 * (ltts[:, indices] + ltts[:, opposite_indices])
        delta_ltts = ltts[:, indices] - ltts[:, opposite_indices]

        return avg_ltts, delta_ltts

    def _setup(self):
        """Setup the arguments for the c++ backend."""

        avg_ltts, delta_ltts = self.get_averaged_ltts()

        self._setup_window()

        self.pycppsensmat_args = [
            self.xp.asarray(avg_ltts.flatten().copy()),
            self.xp.asarray(delta_ltts.flatten().copy()),
            avg_ltts.shape[0],  # n_times (= N decimated epochs in FD averaged mode; != len(time_indices) there)
            self.orbits.armlength,
            self.tdi_generation,
            self.use_splines,
            self.noise_normalization,
        ]

        # XYZBackend disabled (symbol issues on Linux): SensitivityMatrixWrap may be absent.
        _SensitivityMatrixWrap = getattr(self.backend, "SensitivityMatrixWrap", None)
        if _SensitivityMatrixWrap is None:
            self.pycpp_sensitivity_matrix = None
        else:
            self.pycpp_sensitivity_matrix = _SensitivityMatrixWrap(*self.pycppsensmat_args)
            self.pycpp_sensitivity_matrix.set_noise_symmetry_wrap(self.n_noise_par > 1)
            if self.n_alias > 0:
                n_grid = len(self.basis_settings.f_arr)
                # kept alive on self: the c++ object holds a raw pointer to it
                self._alias_freqs_flat = self.xp.ascontiguousarray(
                    self.xp.asarray(self.alias_frequencies, dtype=self.xp.float64).ravel()
                )
                self.pycpp_sensitivity_matrix.set_aliasing_wrap(self._alias_freqs_flat, self.n_alias, n_grid)

        self._init_basis_settings()

        if self._averaging_active:
            self._build_and_attach_averaged_tfs()
            if self.n_noise_par > 1:
                self._build_and_attach_averaged_mosa_tfs()

    def _build_and_attach_averaged_tfs(self):
        """Precompute epoch-averaged transfer functions and attach them to the
        c++ object so the in-kernel covariance assembly (and the diagnostic path)
        use E_t[C(f;L(t))].  Parameter-free -> computed once; arrays kept alive on
        self and shared across walker copies (like gal_R_avg)."""
        xp = self.xp
        # the epochs to average the transfer functions over (NOT likelihood time
        # points; the likelihood uses time_indices=[0]). See get_averaged_ltts docstring.
        N = self.pycppsensmat_args[2]
        f_arr = self._tf_frequency_grid()   # data grid + alias grids
        nf = len(f_arr)

        # order MUST match get_noise_tfs_wrap: oms_xx,xy,xz,yy,yz,zz, tm_xx,xy,xz,yy,yz,zz
        real_flags = (True, False, False, True, False, True,
                      True, False, False, True, False, True)
        acc = [xp.zeros(nf, dtype=xp.float64 if r else xp.complex128) for r in real_flags]

        # Accumulate the per-epoch transfer functions in CHUNKS: the materialised
        # (n_epochs x n_freqs) buffer would be tens of GB at production n_freqs, so we
        # bound the transient buffer to ~1 GB regardless of n_freqs / n_epochs.
        chunk = max(1, min(N, int(1e9 // (nf * 16 * 12))))
        for start in range(0, N, chunk):
            cs = int(min(chunk, N - start))
            bufs = [xp.empty(cs * nf, dtype=xp.float64 if r else xp.complex128) for r in real_flags]
            self.pycpp_sensitivity_matrix.get_noise_tfs_wrap(
                f_arr, *bufs, nf, cs, xp.arange(start, start + cs, dtype=xp.int32))
            for k in range(12):
                acc[k] += bufs[k].reshape(cs, nf).sum(axis=0)

        # epoch mean -> 12 contiguous (nf,) arrays, KEPT ALIVE on self (non-owned in c++)
        self._avg_tf_arrays = [xp.ascontiguousarray(a / N) for a in acc]
        self.pycpp_sensitivity_matrix.set_averaged_tfs_wrap(*self._avg_tf_arrays, nf)

    def _build_and_attach_averaged_mosa_tfs(self):
        """Per-MOSA counterpart of :meth:`_build_and_attach_averaged_tfs` for the
        asymmetric noise model: epoch-average the 24 auto + 12 cross basis TFs."""
        xp = self.xp
        N = self.pycppsensmat_args[2]
        f_arr = self._tf_frequency_grid()   # data grid + alias grids
        nf = len(f_arr)

        acc_auto = xp.zeros((24, nf), dtype=xp.float64)
        acc_cross = xp.zeros((12, nf), dtype=xp.complex128)
        chunk = max(1, min(N, int(1e9 // (nf * 16 * 36))))
        for start in range(0, N, chunk):
            cs = int(min(chunk, N - start))
            buf_auto = xp.empty(cs * 24 * nf, dtype=xp.float64)
            buf_cross = xp.empty(cs * 12 * nf, dtype=xp.complex128)
            self.pycpp_sensitivity_matrix.get_noise_tfs_mosa_wrap(
                f_arr, buf_auto, buf_cross, nf, cs, xp.arange(start, start + cs, dtype=xp.int32))
            acc_auto += buf_auto.reshape(cs, 24, nf).sum(axis=0)
            acc_cross += buf_cross.reshape(cs, 12, nf).sum(axis=0)

        # kept alive on self: the c++ object holds raw pointers to them
        self._avg_mosa_tf_arrays = [
            xp.ascontiguousarray(acc_auto / N).ravel(),
            xp.ascontiguousarray(acc_cross / N).ravel(),
        ]
        self.pycpp_sensitivity_matrix.set_averaged_mosa_tfs_wrap(*self._avg_mosa_tf_arrays, nf)

    def __deepcopy__(self, memo):
        """Custom deepcopy to handle unpicklable backend objects."""
        from copy import copy

        # Create a new instance without calling __init__
        cls = self.__class__
        new_obj = cls.__new__(cls)

        # Copy the memo to avoid infinite recursion
        memo[id(self)] = new_obj

        # Manually copy attributes
        for key, value in self.__dict__.items():
            if key in ("_backend", "pycpp_sensitivity_matrix", "_galactic_grid", "device_galactic_grids", "_avg_tf_arrays", "_avg_mosa_tf_arrays", "noise_normalization", "_alias_freqs_flat", "_spline_zeros") or key.startswith("_wconv_"):
                # Don't deepcopy backend objects - just reference.
                # _avg_tf_arrays is referenced by raw pointers inside the (shared)
                # pycpp_sensitivity_matrix, so copies MUST share these arrays.
                # _spline_zeros is a read-only zeros buffer (see _zero_spline_weights).
                # _wconv_* are the walker-independent window-convolution caches
                # (lisatools.convolution_helpers), read-only and up to GBs.
                setattr(new_obj, key, value)
            elif key == "orbits":
                # Shallow copy orbits (share the same backend)
                setattr(new_obj, key, copy(value))
            elif key == "spline_interpolant":
                # Shallow copy spline interpolant
                setattr(new_obj, key, copy(value))
            else:
                # Deepcopy everything else
                setattr(new_obj, key, deepcopy(value, memo))

        return new_obj

    def _get_window_kernel(self):
        return self.xp.abs(self.xp.fft.fft(self.window_values)) ** 2 / self.window_values.shape[0] ** 2

    def _setup_window(self):
        """Setup window values for the c++ backend."""
        if self.window_values is not None:
            assert isinstance(self.window_values, np.ndarray) or isinstance(self.window_values, cp.ndarray) or isinstance(self.window_values, list)
            self.window_values = self.xp.asarray(self.window_values)
            assert self.window_values.ndim == 1, "window_values must be a 1D array"

            num_points = self.window_values.shape[0]

            if self.convolve_window:
                self.window_kernel = self._get_window_kernel()
                window_normalization = 1.0  # normalization is handled by the convolution
            else:
                window_normalization = float(
                    self.xp.sum(self.window_values ** 2) / num_points
                ) # normalization factor for the windowed PSD. only the amplitude is corrected, and not the frequency features.
        else:
            window_normalization = 1.0

        if self.filters_response is not None:
            self.noise_normalization = window_normalization * self.xp.ascontiguousarray(self.xp.asarray(self.filters_response))
        else:
            self.noise_normalization = window_normalization * self.xp.ones(len(self.basis_settings.f_arr), dtype=self.xp.float64)

        if self.n_alias > 0:
            # the C++ covariance reads the alias grids at index a * n_freqs + f_idx
            alias_resp = self.xp.asarray(self.alias_filters_response, dtype=self.xp.float64).reshape(self.n_alias, -1)
            self.noise_normalization = self.xp.ascontiguousarray(
                self.xp.concatenate([self.noise_normalization, window_normalization * alias_resp.ravel()])
            )

    @property
    def n_alias(self) -> int:
        """Number of downsampling alias terms in the covariance (0: aliasing not modelled)."""
        if self.alias_frequencies is None:
            return 0
        return int(np.prod(np.shape(self.alias_frequencies))) // len(self.basis_settings.f_arr)

    def _tf_frequency_grid(self):
        """Frequencies of the (extended) grid the averaged TFs live on: the data grid,
        then the alias grids (|f_a|), matching the C++ grid index a * n_freqs + f_idx."""
        f_arr = self.xp.asarray(self.f_arr)
        if self.n_alias == 0:
            return f_arr
        return self.xp.concatenate([f_arr, self.xp.abs(self._alias_freqs_flat)])

    def _init_basis_settings(self):
        """Initialize basis settings from domain settings."""
        self.f_arr = self.xp.asarray(self.basis_settings.f_arr)

        if hasattr(self.basis_settings, "t_arr"):
            self.t_arr = self.xp.asarray(self.basis_settings.t_arr)

        self.num_times = len(self.t_arr) if hasattr(self, "t_arr") else 1
        self.num_freqs = len(self.f_arr)

        dips_indices = self._get_dips_indices()

        dips_mask = self.xp.zeros((self.num_times, self.num_freqs), dtype=bool)
        for t_idx in range(self.num_times):
            dips_mask[t_idx, dips_indices[t_idx]] = True

        self.dips_mask = dips_mask.flatten()

    def _find_dips_with_percentage(self, tf, mask_percentage=0.05):
        """Return indices of bins within ``mask_percentage`` of every transfer-function dip."""
        tf = asnumpy(tf)

        peaks = find_peaks(-tf)[0]

        all_indices = set()
        for peak in peaks:
            freq = self.f_arr[peak]
            df = self.f_arr[1] - self.f_arr[0]

            lower_freq = freq - mask_percentage * freq
            upper_freq = freq + mask_percentage * freq

            lower_idx = int(self.xp.searchsorted(self.f_arr, lower_freq - df / 2))
            upper_idx = int(self.xp.searchsorted(self.f_arr, upper_freq + df / 2))

            all_indices.update(range(lower_idx, upper_idx))

        return self.xp.array(sorted(all_indices), dtype=self.xp.int32)

    def _get_dips_indices(
        self,
    ):
        """Compute per-time-slice indices of frequency bins around transfer-function dips."""
        transfer_functions = self.compute_transfer_functions(self.f_arr)

        tf = transfer_functions[0]

        dips_indices = [
            self._find_dips_with_percentage(tf[t_idx], mask_percentage=self.mask_percentage)
            for t_idx in range(self.num_times)
        ]

        return dips_indices

    def _sanitize_galactic_grid_kwargs(self, kwargs: dict) -> None:
        """
        Check that the galactic grid kwargs are valid and contain the necessary parameters.

        Args:
            kwargs: Dictionary of galactic grid parameters to check. Expected keys include:
                - R_d: Disk radial scale length [kpc]
                - z_d: Disk vertical scale height [kpc]
                - t0: Reference time at which to compute the initial LISA orbital phase and rotation angle.
                - N_lambda: Number of ecliptic longitude points for quadrature (optional, default 90)
                - N_beta: Number of ecliptic latitude points for quadrature (optional, default 60)
                - f_b: Fraction of sources in the bulge, in [0, 1] (optional, default 0 = disk only)
                - r_b: Bulge scale radius [kpc] (optional, default 0.5)
                - los_center_half_width: Half width [kpc] of the refined line-of-sight interval around
                  R_sun (optional; default 5 r_b when f_b > 0, else 0 = single 16-node rule)
                - los_center_sub: Number of pieces of the refined interval (optional, default 4)
                - response: ``"orbits"`` (default) for the detector-tensor response built from the
                  orbit arms, or ``"analytic"`` for the legacy closed-form galaxy_XX..ZZ formulas
                - galactic_grid: Optional pre-computed galactic grid object (e.g., from another instance) to reuse
        """
        required_keys = ["R_d", "z_d", "t0"]
        for key in required_keys:
            if key not in kwargs:
                raise ValueError(f"Missing required galactic_grid_kwargs parameter: {key}")
            if not isinstance(kwargs[key], (int, float)):
                raise ValueError(f"Galactic grid parameter {key} must be a number (int or float).")

        optional_keys = ["N_lambda", "N_beta", "los_center_sub", "galactic_grid"]
        for key in optional_keys:
            if key in kwargs and key == "galactic_grid":
                # galactic_grid can be any object, so we won't check its type here
                continue
            elif key in kwargs:
                if not isinstance(kwargs[key], int):
                    raise ValueError(f"Galactic grid parameter {key} must be an integer.")

        for key in ["f_b", "r_b", "los_center_half_width"]:
            if key in kwargs and kwargs[key] is not None and not isinstance(kwargs[key], (int, float)):
                raise ValueError(f"Galactic grid parameter {key} must be a number (int or float).")
        if not 0.0 <= kwargs.get("f_b", 0.0) <= 1.0:
            raise ValueError(f"Galactic grid parameter f_b must be in [0, 1], got {kwargs['f_b']}.")
        if kwargs.get("f_b", 0.0) > 0.0 and kwargs.get("r_b", 0.5) <= 0.0:
            raise ValueError(f"Galactic grid parameter r_b must be > 0, got {kwargs['r_b']}.")
        if kwargs.get("response", "orbits") not in ("orbits", "analytic"):
            raise ValueError(f"Galactic grid parameter response must be 'orbits' or 'analytic', got {kwargs['response']!r}.")

    def _setup_galactic_grid(
            self,
            R_d: float,
            z_d: float,
            t0: float,
            N_lambda: Optional[int] = 90,
            N_beta: Optional[int] = 60,
            galactic_grid: Optional[Any] = None,
            f_b: float = 0.0,
            r_b: float = 0.5,
            los_center_half_width: Optional[float] = None,
            los_center_sub: int = 4,
            response: str = "orbits",
        ) -> None:
        """
        Compute the fixed galactic sky geometry if not provided, and attach it to the sensitivity backend.

        Called once during setup.  After this call, sensitivity_backend.pycpp_sensitivity_matrix
        has gal_R_avg wired in and will include the galactic foreground in every likelihood
        evaluation automatically, scaled by the per-walker spectral parameters passed via
        Amp_all, alpha_all, f_1_all, f_knee_all, f_2_all.

        Args:
            R_d: Disk radial scale length [kpc]
            z_d: Disk vertical scale height [kpc]
            t0: Reference time at which to compute the initial LISA orbital phase and rotation angle.
            N_lambda: Number of ecliptic longitude points for quadrature (default 90)
            N_beta: Number of ecliptic latitude points for quadrature (default 60)
            galactic_grid: Optional pre-computed galactic grid object (e.g., from another instance) to reuse.
                By default this device's grid in ``device_galactic_grids``, or a new one if it has none.
            f_b: Fraction of sources in a spherical Gaussian bulge ``exp(-r^2/r_b^2)``; the rest is in
                the exponential disk (mass-normalized mixture). ``0`` (default) is the disk-only model.
            r_b: Bulge scale radius [kpc] (default 0.5)
            los_center_half_width: Half width [kpc] of the refined line-of-sight interval around
                R_sun. ``None`` (default) uses ``5 r_b`` when ``f_b > 0`` and the legacy single
                16-node rule otherwise. The bulge is not resolved by the legacy rule.
            los_center_sub: Number of 16-node pieces of the refined interval (default 4)
            response: Galaxy response ``R_IJ = K (F+_I F+_J + Fx_I Fx_J)`` (long-wavelength limit,
                averaged over polarization and inclination, ``K = 16/5``).
                ``"orbits"`` (default): detector tensors built from the orbit arm unit vectors at
                each segment time. ``"analytic"``: closed-form trigonometric polynomials for the
                rigid cartwheel constellation, with phases ``alpha0, beta0`` fitted to the orbit
                arms (:meth:`_fit_cartwheel_phases`). The two agree to O(e) for realistic orbits.

        For either ``response``, ``R_IJ(t)`` is multiplied by ``s_I(t) s_J(t)``, the arm-length factors
        of the TDI channels from the orbit light travel times (:meth:`_arm_length_scales`). The
        response itself uses one arm length in the TDI transfer function, which alone gives
        ``X + Y + Z = 0`` exactly; with unequal arms the foreground has a small null-channel
        component (about 1e-5 of the power for 0.5-1% arm differences), comparable to the instrument
        noise in that channel at low frequency. The factors are 1 for equal-arm orbits.
        """
        if los_center_half_width is None:
            los_center_half_width = 5.0 * r_b if f_b > 0.0 else 0.0
        device = self.xp.cuda.runtime.getDevice() if self.backend.uses_cupy else None
        if galactic_grid is None:
            galactic_grid = self.device_galactic_grids.get(device)

        if galactic_grid is not None:
            self._galactic_grid = galactic_grid

            # logger.info("Using provided galactic grid object, skipping re-initialization.")

        else:
            if response == "analytic":
                # cartwheel phases in the convention of the closed forms, fitted to the orbit arms
                _t_fit = asnumpy(self.basis_settings.t_arr) if hasattr(self.basis_settings, "t_arr") else np.array([t0])
                alpha0, beta0 = self._fit_cartwheel_phases(_t_fit, t0)
            else:
                alpha0, beta0 = 0.0, 0.0  # not used by the orbit-based response

            # logger.debug(
            #     f"Initializing galactic grid: R_d={R_d} kpc, z_d={z_d} kpc, "
            #     f"alpha0={alpha0:.4f} rad, beta0={beta0:.4f} rad"
            # )

            # Build host-side quadrature geometry
            setup = self.backend.GalacticGridSetup()
            setup.compute(
                N_lambda=N_lambda,
                N_beta=N_beta,
                los_center_half_width=float(los_center_half_width),
                los_center_sub=int(los_center_sub),
            )

            # logger.debug(f"Galactic sky grid: N_sky={setup.N_sky}, N_quad={setup.N_quad}")

            if hasattr(self.basis_settings, "t_arr"):
                _t_arr = self.basis_settings.t_arr.copy()
            else:
                _t_arr = np.array([t0])
            #     logger.warning(
            #     f"FD domain detected — using t=t0={t0} for galactic sky average. "
            #     "This is correct only for stationary (non-cyclostationary) analyses."
            # )

            self._initialize_galactic_grid(
                times=self.xp.asarray(_t_arr),
                R_d=float(R_d),
                z_d=float(z_d),
                R_vals_quad=self.xp.asarray(setup.R_vals_quad),
                z_vals_quad=self.xp.asarray(setup.z_vals_quad),
                quad_weights=self.xp.asarray(setup.quad_weights),
                cos_beta_ecl=self.xp.asarray(setup.cos_beta_ecl),
                lam_ecl=self.xp.asarray(setup.lam_ecl),
                beta_ecl=self.xp.asarray(setup.beta_ecl),
                N_quad=setup.N_quad,
                N_sky=setup.N_sky,
                alpha0=float(alpha0),
                beta0=float(beta0),
                t0=float(t0),
                f_b=float(f_b),
                r_b=float(r_b),
                arms=self._orbit_arms(_t_arr) if response == "orbits" else None,
            )
            self.device_galactic_grids[device] = self._galactic_grid

            # logger.info("Galactic grid initialized.")

        self.pycpp_sensitivity_matrix.set_galactic_grid(self._galactic_grid)
        # logger.info("Galactic grid attached to sensitivity backend.")

    def _initialize_galactic_grid(
        self,
        times: np.ndarray,
        R_d: float,
        z_d: float,
        R_vals_quad: np.ndarray,
        z_vals_quad: np.ndarray,
        quad_weights: np.ndarray,
        cos_beta_ecl: np.ndarray,
        lam_ecl: np.ndarray,
        beta_ecl: np.ndarray,
        N_quad: int,
        N_sky: int,
        alpha0: float,
        beta0: float,
        t0: float,
        f_b: float = 0.0,
        r_b: float = 0.5,
        arms: Optional[np.ndarray] = None,
    ) -> None:
        """
        Build the GalacticGridWrap, compute fixed sky weights and R_avg, and
        attach to the C++ sensitivity matrix.  Call once before inference.

        The grid is stored on self and propagated to any copies made via __call__.

        Args:
            times:        Segment centre times (N_times,)
            R_d:          Disk radial scale length [kpc]
            z_d:          Disk vertical scale height [kpc]
            R_vals_quad:  (N_quad * N_sky,) galactocentric radii
            z_vals_quad:  (N_quad * N_sky,) heights above disk
            quad_weights: (N_quad,) Gauss-Legendre weights
            cos_beta_ecl: (N_sky,) cos(beta) for solid-angle weighting
            lam_ecl:      (N_sky,) ecliptic longitudes
            beta_ecl:     (N_sky,) ecliptic latitudes
            N_quad:       Number of line-of-sight quadrature nodes
            N_sky:        Number of sky pixels
            alpha0:       LISA orbit initial phase (rad)
            beta0:        LISA orbit inclination (rad)
            t0:           Reference time for constellation angles (s)
            f_b:          Fraction of sources in the bulge (0 = disk only)
            r_b:          Bulge scale radius [kpc]
            arms:         Optional (N_times, 3, 3) arm unit vectors u12, u13, u23 (ecliptic) at
                          ``times``; if given, the detector-tensor response is used
                          (see :meth:`_orbit_arms`), otherwise the analytic formulas.

        For either response, R_avg[t, IJ] is multiplied by s_I(t) s_J(t), the arm-length factors of
        the TDI channels at ``times`` (see :meth:`_arm_length_scales`).
        """
        GalWrap = self.backend.GalacticGridWrap

        self._galactic_grid = GalWrap(
            self.xp.asarray(R_vals_quad),
            self.xp.asarray(z_vals_quad),
            self.xp.asarray(quad_weights),
            self.xp.asarray(cos_beta_ecl),
            self.xp.asarray(lam_ecl),
            self.xp.asarray(beta_ecl),
            N_quad,
            N_sky,
            alpha0,
            beta0,
            t0,
            self.num_times,
            self.num_freqs,
        )

        if arms is not None:
            self._galactic_grid.set_detector_arms_wrap(
                self.xp.ascontiguousarray(self.xp.asarray(arms, dtype=self.xp.float64).ravel()), len(times)
            )

        # arm-length factors of the TDI channels: R_avg[t, IJ] -> s_I(t) s_J(t) R_avg[t, IJ]
        arm_scales = self.xp.asarray(self._arm_length_scales(times), dtype=self.xp.float64)
        self._galactic_grid.set_arm_scales_wrap(self.xp.ascontiguousarray(arm_scales.ravel()), len(times))

        self._galactic_grid.initialize_wrap(
            self.xp.asarray(times),
            R_d,
            z_d,
            len(times),
            f_b,
            r_b,
        )

    def _orbit_arms(self, times: np.ndarray) -> np.ndarray:
        """Arm unit vectors u12, u13, u23 from the orbits at ``times``, in the ecliptic frame.

        Args:
            times: (N_times,) times [s].

        Returns:
            (N_times, 3, 3) array (time, arm, xyz), on the host.
        """
        t = self.orbits.xp.asarray(np.asarray(asnumpy(times), dtype=np.float64))
        pos = np.stack([asnumpy(self.orbits.get_pos(t, sc=sc)) for sc in (1, 2, 3)], axis=1)  # (N, sc, xyz)
        if getattr(self.orbits, "frame", "ecliptic") == "icrs":
            pos = icrs_to_ecliptic(pos)
        unit = lambda v: v / np.linalg.norm(v, axis=-1, keepdims=True)
        return np.stack([unit(pos[:, 1] - pos[:, 0]), unit(pos[:, 2] - pos[:, 0]), unit(pos[:, 2] - pos[:, 1])], axis=1)

    def _arm_length_scales(self, times: np.ndarray) -> np.ndarray:
        """Arm-length factors ``s_X, s_Y, s_Z`` of the TDI channels at ``times``.

        In the long-wavelength limit the Michelson combination built on the arms ``(a, b)`` responds
        to ``h_a - h_b`` with an amplitude proportional to ``L_a L_b`` (TDI 1.5) or
        ``L_a L_b (L_a + L_b)`` (TDI 2.0), where ``L`` is the arm light travel time (mean of the two
        directions). The galaxy transfer function (``galaxy_common_tdi_factor``) uses the single
        reference length ``L_ref = orbits.armlength / c`` for all channels, i.e. ``L_ref^2`` or
        ``2 L_ref^3``. The factors are the ratio of the two:

            s_X = L_12 L_13 (L_12 + L_13) / (2 L_ref^3)      (TDI 2.0; arms 23, 12 for Y and 13, 23 for Z)
            s_X = L_12 L_13 / L_ref^2                        (TDI 1.5)

        They are frequency independent (long-wavelength limit, like the response itself) and equal
        to 1 for equal arms of length ``orbits.armlength``.

        Args:
            times: (N_times,) times [s].

        Returns:
            (N_times, 3) array (time, channel), on the host.
        """
        oxp = self.orbits.xp
        t = oxp.asarray(np.asarray(asnumpy(times), dtype=np.float64))
        links = list(self.orbits.LINKS)
        ltts = asnumpy(self.orbits.get_light_travel_times(
            oxp.repeat(t, len(links)), oxp.tile(oxp.asarray(links), len(t))
        )).reshape(len(t), len(links))
        arm = lambda a, b: 0.5 * (ltts[:, links.index(10 * a + b)] + ltts[:, links.index(10 * b + a)])
        L12, L23, L13 = arm(1, 2), arm(2, 3), arm(1, 3)
        L_ref = float(self.orbits.armlength) / C_SI
        pairs = ((L12, L13), (L23, L12), (L13, L23))  # arms of X, Y, Z
        if self.tdi_generation == 2:
            s = [La * Lb * (La + Lb) / (2.0 * L_ref ** 3) for La, Lb in pairs]
        else:
            s = [La * Lb / L_ref ** 2 for La, Lb in pairs]
        return np.stack(s, axis=1)

    @staticmethod
    def _cartwheel_arms(alpha: np.ndarray, beta0: float) -> np.ndarray:
        """Arm unit vectors of the rigid cartwheel constellation (model of the closed-form response).

        Spacecraft phases ``beta_j = 2 pi j / 3 + beta0`` (j = 0, 1, 2 for SC1, SC2, SC3), orbital phase
        ``alpha``; positions to first order in the eccentricity, ecliptic frame.

        Returns:
            (..., 3, 3) arm unit vectors in the order of :meth:`_orbit_arms` (u12, u13, u23), up to sign.
        """
        alpha = np.asarray(alpha, dtype=np.float64)
        v = []
        for j in range(3):
            bj = 2.0 * np.pi * j / 3.0 + beta0
            v.append(np.stack([np.cos(2 * alpha - bj) - 3 * np.cos(bj), np.sin(2 * alpha - bj) - 3 * np.sin(bj),
                               -2 * np.sqrt(3.0) * np.cos(alpha - bj)], axis=-1))
        norm = np.sqrt(48.0)  # |v_k - v_j| for the equilateral triangle
        return np.stack([(v[0] - v[1]) / norm, (v[2] - v[0]) / norm, (v[1] - v[2]) / norm], axis=-2)

    def _fit_cartwheel_phases(self, times: np.ndarray, t0: float) -> tuple[float, float]:
        """Phases ``(alpha0, beta0)`` of the cartwheel model that best match the orbit arms.

        Least squares on the arm dyads ``u u^T`` (sign-independent) over ``times``, with the model
        phase ``alpha0 + OMEGA_LISA (t - t0)``. The fit is stored in ``self.cartwheel_fit``.
        """
        from scipy.optimize import least_squares

        times = np.atleast_1d(np.asarray(asnumpy(times), dtype=np.float64))
        dyad = lambda u: np.einsum("...ki,...kj->...kij", u, u)
        target = dyad(self._orbit_arms(times))
        omega = 2.0 * np.pi / 3.154e7  # OMEGA_LISA in galactic_response.hpp

        def resid(x):
            return (dyad(self._cartwheel_arms(x[0] + omega * (times - t0), x[1])) - target).ravel()

        best = None
        for a_start in np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False):
            for b_start in np.linspace(0.0, 2.0 * np.pi, 6, endpoint=False):
                r = least_squares(resid, [a_start, b_start])
                if best is None or r.cost < best.cost:
                    best = r
        alpha0, beta0 = np.mod(best.x, 2.0 * np.pi)
        self.cartwheel_fit = dict(alpha0=float(alpha0), beta0=float(beta0),
                                  rms_dyad_residual=float(np.sqrt(np.mean(best.fun ** 2))))
        return float(alpha0), float(beta0)

    def disable_galactic_grid(self) -> None:
        """Detach the galactic foreground from all subsequent likelihood evaluations.

        Clears ``self._galactic_grid`` and instructs the C++ backend to stop adding
        the galactic foreground term to the covariance matrix.  To re-enable, call
        :meth:`_setup_galactic_grid` again with the appropriate parameters.
        """
        self._galactic_grid = None
        self.pycpp_sensitivity_matrix.disable_galactic_grid()

    def _compute_matrix_elements(
        self,
        freqs,
        Soms_d_in=15e-12,
        Sa_a_in=3e-15,
        Amp=0,
        alpha=0,
        f_1=0,
        kn=0,
        f_2=0,
        knots_position_all: NDArrayLike = None,
        knots_amplitude_all: NDArrayLike = None,
        run_async: bool = False,
        convolve_window: Optional[bool] = None,
    ):
        """Compute the 6 sensitivity matrix terms using the c++ backend.

        Noise parameters may be scalars or arrays of shape ``(num_psds,)`` (broadcast
        against each other); all ``num_psds`` covariances are computed in one kernel
        launch. With all-scalar inputs each returned term has shape ``(total_terms,)``
        (unchanged legacy behaviour); otherwise ``(num_psds, total_terms)``.

        When ``use_splines`` is set, every PSD carries its own knots, as in
        :meth:`compute_log_like`: ``knots_position_all`` / ``knots_amplitude_all`` have
        shape ``(2, num_psds, n_knots)`` (``(2, n_knots)`` for a single PSD), axis 0
        being the (ISI/OMS, test-mass) pair. Knots are never shared across PSDs; a
        batch size that does not match ``num_psds`` raises ``ValueError``.

        With ``run_async=True`` the CUDA backend returns before the kernel finishes
        (stream-ordered on the default stream); synchronize before reading on host.
        """

        xp = self.xp
        total_terms = self.basis_settings.total_terms
        num_freqs = len(freqs)
        n_par = self.n_noise_par

        # amplitudes: (num_psds,) symmetric, (num_psds, 6) asymmetric; a single PSD
        # may drop the leading axis
        amps = [xp.asarray(p, dtype=xp.float64) for p in (Soms_d_in, Sa_a_in)]
        amps = [a.reshape(-1, n_par) if n_par > 1 else xp.atleast_1d(a).ravel() for a in amps]
        galfor = [xp.atleast_1d(xp.asarray(p, dtype=xp.float64)).ravel() for p in (Amp, alpha, f_1, kn, f_2)]
        num_psds = max(len(p) for p in amps + galfor)
        # xp.array copies: broadcast views are read-only, which nanobind rejects
        amps = [xp.array(xp.broadcast_to(a, (num_psds,) + a.shape[1:])).ravel() for a in amps]
        galfor = [xp.array(xp.broadcast_to(p, (num_psds,))) for p in galfor]
        noise_params = amps + galfor

        c00 = xp.empty(num_psds * total_terms, dtype=xp.float64)
        c11 = xp.empty(num_psds * total_terms, dtype=xp.float64)
        c22 = xp.empty(num_psds * total_terms, dtype=xp.float64)
        c01 = xp.empty(num_psds * total_terms, dtype=xp.complex128)
        c02 = xp.empty(num_psds * total_terms, dtype=xp.complex128)
        c12 = xp.empty(num_psds * total_terms, dtype=xp.complex128)

        # per-PSD spline weights, layout [psd_i * num_freqs + f_idx] (same as compute_log_like)
        if self.use_splines:
            assert knots_position_all is not None and knots_amplitude_all is not None
            splines_out = self.spline_interpolant(xp.log10(freqs), knots_position_all, knots_amplitude_all)
            if splines_out[0].size != num_psds * num_freqs:
                raise ValueError(
                    f"Spline knots must be given per PSD, shape (2, num_psds={num_psds}, n_knots); "
                    f"got knots of shape {tuple(knots_position_all.shape)}."
                )
            splines_in_isi_oms = xp.ascontiguousarray(splines_out[0], dtype=xp.float64).ravel()
            spline_in_testmass = xp.ascontiguousarray(splines_out[1], dtype=xp.float64).ravel()
        else:
            splines_in_isi_oms = spline_in_testmass = self._zero_spline_weights(num_psds * num_freqs)

        if self.pycpp_sensitivity_matrix is None:
            raise RuntimeError("XYZBackend disabled (symbol issues on Linux): get_noise_covariance unavailable.")
        
        self.pycpp_sensitivity_matrix.get_noise_covariance_wrap(
            xp.asarray(freqs),
            self.time_indices,
            *noise_params,
            splines_in_isi_oms,
            spline_in_testmass,
            c00,
            c01,
            c02,
            c11,
            c12,
            c22,
            num_freqs,
            len(self.time_indices),
            num_psds,
            run_async,
        )

        c00, c11, c22, c01, c02, c12 = [
            c.reshape(num_psds, total_terms) for c in (c00, c11, c22, c01, c02, c12)
        ]

        convolve = self.convolve_window if convolve_window is None else convolve_window
        if convolve:
            # the entries were allocated above: convolve them in place
            c00, c11, c22, c01, c02, c12 = self._convolve_matrix_components(
                c00, c11, c22, c01, c02, c12, num_psds=num_psds, overwrite_input=True
            )

        return c00, c11, c22, c01, c02, c12

    def _zero_spline_weights(self, size: int):
        """Contiguous read-only zeros of length ``size`` (spline weights when splines are off).

        One buffer is grown on demand and shared (also with copies) instead of allocating
        two ``num_psds * num_freqs`` arrays per call. Never write into it.
        """
        buf = getattr(self, "_spline_zeros", None)
        if buf is None or buf.size < size:
            buf = self.xp.zeros(size, dtype=self.xp.float64)
            self._spline_zeros = buf
        return buf[:size]

    def _convolve_matrix_components(
        self, c00, c11, c22, c01, c02, c12, num_psds: int = 1, overwrite_input: bool = False
    ):
        """Convolve one-sided PSD entries with the window's two-sided spectral window.

        ``entries`` may live on the active band only; they are embedded into the full
        one-sided grid (out-of-band PSD assumed zero), convolved on the full length-N
        circle, and sliced back. Pass the full grid whenever you can.

        Returns the 6 convolved entries, shape ``(num_psds, -1)``: float64 for the
        diagonal (c00, c11, c22), complex128 for the cross terms. With
        ``overwrite_input=True`` (inputs contiguous, of those dtypes) the results are
        written into the input arrays, saving one copy of every entry; otherwise the
        inputs are left untouched.
        """
        xp = self.xp
        entries = [c00, c11, c22, c01, c02, c12]
        nf_active = self.basis_settings.basis_shape_active[-1]
        # one row per (psd, time segment); the convolution runs along frequency
        entries = [c.reshape(-1, nf_active) for c in entries]

        # guard the first entry to avoid NaN in the convolution (first frequency point
        # zero): column 0 is replaced by column 1 in the convolution input, for all
        # entries if any is non-finite there. The inputs themselves are not modified.
        guard_f0 = not all(bool(xp.isfinite(c[:, 0]).all()) for c in entries)

        N = len(self.window_values)
        nf_full = N // 2 + 1

        sl = self.active_slice
        lo, hi = sl.start or 0, nf_full if sl.stop is None else sl.stop
        kernel_fft = self._window_kernel_fft_real
        kernel_dc = self._window_kernel_dc[lo:hi]
        kernel_nyq = None if self._window_kernel_nyq is None else self._window_kernel_nyq[lo:hi]

        # The two-sided input S(-f) = conj(S(f)) is Hermitian, so its FFT is real and
        # convolving with the real, even |W|^2 reduces to rfft(irfft(S) * FFT(|W|^2)):
        # half the memory/work of the full complex FFT and no two-sided copy. irfft
        # drops Im at DC/Nyquist, so those parts are added back exactly.
        # Rows go through a buffer whose size does not follow the row count on GPU
        # (see _fft_batch_rows): a varying batch (walkers surviving the prior cut)
        # would otherwise cache a new plan + workspace per size and exhaust the pool.
        n_rows = entries[0].shape[0]
        rows = self._fft_batch_rows(n_rows)
        full = xp.empty((rows, nf_full), dtype=xp.complex128)
        out = []
        for i, c in enumerate(entries):
            diag = i < 3
            if overwrite_input:
                res = c
            else:
                res = xp.empty((n_rows, nf_active), dtype=xp.float64 if diag else xp.complex128)
            for s in range(0, n_rows, rows):
                n = min(rows, n_rows - s)
                blk = c[s : s + n]
                full[:n, lo:hi] = blk
                if guard_f0:
                    full[:n, lo] = blk[:, 1]
                # pad below / above the active band with the edge values
                full[:n, :lo] = full[:n, lo : lo + 1]
                full[:n, hi:] = blk[:, -1:]
                if n < rows:  # stale rows of the previous batch
                    full[n:] = 0.0
                conv = xp.fft.irfft(full, n=N, axis=-1)
                conv *= kernel_fft
                conv = xp.fft.rfft(conv, axis=-1)[:n, lo:hi]
                if diag:  # real input: no Im at DC / Nyquist
                    res[s : s + n] = conv.real
                else:
                    conv += 1j * (full[:n, 0:1].imag * kernel_dc)
                    if kernel_nyq is not None:
                        conv += 1j * (full[:n, N // 2 : N // 2 + 1].imag * kernel_nyq)
                    res[s : s + n] = conv
            out.append(res.reshape(num_psds, -1))
        return out

    def _fill_matrix(self, c00, c11, c22, c01, c02, c12, num_psds: int = 1):
        """Fill the full 3x3 sensitivity matrix from its 6 unique elements."""
        xp = self.xp
        shape = self.basis_settings.basis_shape_active if num_psds == 1 else (num_psds,) + self.basis_settings.basis_shape_active

        # Reshape views (no copy)
        c00 = c00.reshape(shape)
        c11 = c11.reshape(shape)
        c22 = c22.reshape(shape)
        c01 = c01.reshape(shape)
        c02 = c02.reshape(shape)
        c12 = c12.reshape(shape)

        # Direct assignment is faster than stack (no intermediate copies)
        matrix_shape = (num_psds,) + self.channel_shape + self.basis_settings.basis_shape_active
        matrix = xp.empty(matrix_shape, dtype=xp.complex128)
        matrix[:, 0, 0] = c00
        matrix[:, 1, 1] = c11
        matrix[:, 2, 2] = c22
        matrix[:, 0, 1] = c01
        matrix[:, 1, 0] = c01.conj()
        matrix[:, 0, 2] = c02
        matrix[:, 2, 0] = c02.conj()
        matrix[:, 1, 2] = c12
        matrix[:, 2, 1] = c12.conj()

        if num_psds == 1:
            matrix = matrix[0]  # remove the leading PSD axis for single-PSD case
        return matrix

    def _extract_matrix_elements(self, matrix_in, flatten=False):
        """Extract the 6 unique sensitivity matrix elements from the full 3x3 matrix."""

        if matrix_in.shape[:len(self.channel_shape)] != self.channel_shape:
            raise ValueError(f"Input matrix shape {matrix_in.shape} does not match expected channel shape {self.channel_shape}.")

        c00 = matrix_in[0, 0].real
        c11 = matrix_in[1, 1].real
        c22 = matrix_in[2, 2].real
        c01 = matrix_in[0, 1]
        c02 = matrix_in[0, 2]
        c12 = matrix_in[1, 2]

        if flatten:
            return (
                c00.flatten(),
                c11.flatten(),
                c22.flatten(),
                c01.flatten(),
                c02.flatten(),
                c12.flatten(),
            )

        return c00, c11, c22, c01, c02, c12

    def compute_sensitivity_matrix(
        self,
        Soms_d_in: float | NDArrayLike = 15e-12,
        Sa_a_in: float | NDArrayLike = 3e-15,
        Amp: float | NDArrayLike = 0.0,
        alpha: float | NDArrayLike = 0.0,
        f_1: float | NDArrayLike = 0.0,
        kn: float | NDArrayLike = 0.0,
        f_2: float | NDArrayLike = 0.0,
        knots_position_all: NDArrayLike = None,
        knots_amplitude_all: NDArrayLike = None,
        convolve_window: Optional[bool] = None,
        smooth: bool = False,
    ) -> NDArrayLike:
        """Compute the full 3×3 XYZ covariance matrix at arbitrary frequencies.

        Calls the C++ kernel to evaluate all six independent matrix elements
        (XX, YY, ZZ and the complex cross-terms XY, XZ, YZ) at ``freqs``, then
        assembles the full Hermitian matrix.  If the galactic grid has been
        initialised, the foreground contribution is added automatically via the
        stored ``gal_R_avg``.

        Unlike :meth:`set_sensitivity_matrix`, this method does **not** update the
        internal ``sens_mat`` attribute; it is for one-off evaluations (e.g.,
        diagnostics, likelihood calculations, plotting).

        Args:
            Soms_d_in: Displacement (OMS) noise amplitude ``S_oms`` [m/√Hz]. Default 15 pm/√Hz.
            Sa_a_in: Test-mass acceleration noise amplitude ``S_acc`` [m s⁻²/√Hz]. Default 3 fm s⁻²/√Hz.
            Amp: Galactic foreground spectral amplitude ``A`` [Hz⁻¹]. Pass 0 to omit.
            alpha: Galactic foreground spectral index ``α`` (dimensionless).
            f_1: Galactic foreground low-frequency roll-off scale ``f₁`` [Hz].
            kn: Galactic foreground knee frequency ``f_knee`` [Hz].
            f_2: Galactic foreground high-frequency roll-off scale ``f₂`` [Hz].
            knots_position_all: Log10-frequency positions of spline knots for
                noise residuals. Shape ``(2, n_knots)``. ``None`` if not using splines.
            knots_amplitude_all: Spline knot amplitudes for noise residuals.
                Shape ``(2, n_knots)``. ``None`` if not using splines.
            convolve_window: If ``True``, convolve the PSD with the window's two-sided spectral window before returning. Default ``None``, which uses the init ``convolve_window`` setting.
            smooth: If ``True``, apply Gaussian smoothing around the TDI notches
                (zeros of the transfer function) before returning. Default ``False``.

        Returns:
            Hermitian covariance matrix ``Σ(f)``. Shape ``(3, 3, n_times, n_freqs)``
            (or ``(3, 3, n_freqs)`` for FD analyses with a single time point),
            dtype ``complex128``.
        """
        convolve = self.convolve_window if convolve_window is None else convolve_window
        if convolve and self._fast_window_convolution():
            c00, c11, c22, c01, c02, c12 = self._window_matrix_elements(
                Soms_d_in, Sa_a_in, Amp, alpha, f_1, kn, f_2, knots_position_all, knots_amplitude_all
            )
        else:
            c00, c11, c22, c01, c02, c12 = self._compute_matrix_elements(
                self.f_arr,
                Soms_d_in,
                Sa_a_in,
                Amp,
                alpha,
                f_1,
                kn,
                f_2,
                knots_position_all,
                knots_amplitude_all,
                run_async=False,
                convolve_window=convolve_window
            )
        # batched inputs return (num_psds, total_terms) elements
        num_psds = c00.shape[0] if c00.ndim == 2 else 1
        matrix = self._fill_matrix(c00, c11, c22, c01, c02, c12, num_psds=num_psds)

        if smooth and self.smoothing_sigma > 0:
            matrix = self.smooth_sensitivity_matrix(matrix, sigma=self.smoothing_sigma)

        return matrix

    def set_sensitivity_matrix(
        self,
        Soms_d_in: float = 15e-12,
        Sa_a_in: float = 3e-15,
        knots_position_all: NDArrayLike = None,
        knots_amplitude_all: NDArrayLike = None,
        Amp: float = 0.0,
        alpha: float = 0.0,
        f_1: float = 0.0,
        kn: float = 0.0,
        f_2: float = 0.0,
    ) -> None:
        """Evaluate and store the covariance matrix at the domain's basis frequencies.

        Computes the 3×3 XYZ covariance matrix at ``self.f_arr`` via the C++ kernel,
        applies Gaussian smoothing around the TDI transfer-function notches, and
        stores the result in ``self.sens_mat``.  The inverse and log-determinant
        (``self.invC``, ``self.detC``) are recomputed immediately via
        :meth:`_setup_det_and_inv`.

        This is the method called by :meth:`__call__` to update a per-walker copy of
        the backend with new PSD/foreground parameters at each MCMC step.

        Args:
            Soms_d_in: Displacement (OMS) noise amplitude ``S_oms`` [m/√Hz]. Default 15 pm/√Hz.
            Sa_a_in: Test-mass acceleration noise amplitude ``S_acc`` [m s⁻²/√Hz]. Default 3 fm s⁻²/√Hz.
            knots_position_all: Log10-frequency positions of spline knots for noise
                residuals. Shape ``(2, n_knots)``. ``None`` if not using splines.
            knots_amplitude_all: Spline knot amplitudes for noise residuals.
                Shape ``(2, n_knots)``. ``None`` if not using splines.
            Amp: Galactic foreground spectral amplitude ``A`` [Hz⁻¹]. Pass 0 to omit.
            alpha: Galactic foreground spectral index ``α`` (dimensionless).
            f_1: Galactic foreground low-frequency roll-off scale ``f₁`` [Hz].
            kn: Galactic foreground knee frequency ``f_knee`` [Hz].
            f_2: Galactic foreground high-frequency roll-off scale ``f₂`` [Hz].
        """
        # this method only sets the internal matrix, and therefore cannot accept batched inputs (num_psds > 1).  Use compute_sensitivity_matrix for one-off evaluations.

        n_par = self.n_noise_par
        # np.ndim, not np.isscalar: 0-d numpy/cupy arrays (e.g. psd_params[..., 0],
        # or elements of a cupy galfor vector) count as scalars here.
        amps_ok = (
            np.ndim(Soms_d_in) == 0 and np.ndim(Sa_a_in) == 0
            if n_par == 1
            else np.size(Soms_d_in) == n_par and np.size(Sa_a_in) == n_par
        )
        assert amps_ok, f"set_sensitivity_matrix takes {n_par} OMS and {n_par} TM amplitude(s) for a single PSD."
        assert all(np.ndim(p) == 0 for p in (Amp, alpha, f_1, kn, f_2)), "set_sensitivity_matrix only accepts scalar inputs; use compute_sensitivity_matrix for batched evaluations."

        self.sens_mat = self.compute_sensitivity_matrix(
            Soms_d_in=Soms_d_in,
            Sa_a_in=Sa_a_in,
            knots_position_all=knots_position_all,
            knots_amplitude_all=knots_amplitude_all,
            Amp=Amp,
            alpha=alpha,
            f_1=f_1,
            kn=kn,
            f_2=f_2,
            smooth=True,  # always smooth when setting the internal matrix
            convolve_window=self.convolve_window  # use the init setting for internal matrix
        )

    def _setup_det_and_inv(self):
        """use the c++ backend to compute the log-determinant and inverse of the sensitivity matrix."""
        c00, c11, c22, c01, c02, c12 = self._extract_matrix_elements(self.sens_mat, flatten=True)
        invC, detC = self._inverse_det_wrapper(c00, c11, c22, c01, c02, c12)

        # Sanitize pixels the noise model / 3x3 inverse cannot represent.
        # The analytic instrument-noise model diverges as f -> 0 (Sa_d ~
        # (2*pi*f)^-4, Soms_d ~ (2e-3/f)^4), so the WDM f=0 layer inverts to
        # inf/NaN; a singular XYZ covariance does the same. Physically these
        # are infinite-noise pixels carrying zero information, so give them
        # zero inverse-covariance weight and a unit determinant (zero
        # log-det contribution) -- the likelihood stays finite and those
        # pixels simply don't contribute. On empirical (mojito NOISE-brick)
        # PSDs every pixel is finite, so this is a no-op there.
        xp = self.xp
        bad = ~xp.isfinite(invC)
        if bool(xp.any(bad)):
            n_bad = int(xp.count_nonzero(bad))
            invC = xp.where(bad, xp.zeros_like(invC), invC)
            _warn_zeroed_invc(n_bad)
        det_bad = ~xp.isfinite(detC) | (detC <= 0)
        if bool(xp.any(det_bad)):
            detC = xp.where(det_bad, xp.ones_like(detC), detC)

        self.invC, self.detC = invC, detC

    def _inverse_det_wrapper(
        self,
        c00: NDArrayLike,
        c11: NDArrayLike,
        c22: NDArrayLike,
        c01: NDArrayLike,
        c02: NDArrayLike,
        c12: NDArrayLike,
    ) -> tuple:
        """Wrapper to call c++ backend for inverse log-determinant computation."""

        xp = self.xp
        total_terms = self.basis_settings.total_terms

        i00 = xp.empty(total_terms, dtype=xp.float64)
        i11 = xp.empty(total_terms, dtype=xp.float64)
        i22 = xp.empty(total_terms, dtype=xp.float64)
        i01 = xp.empty(total_terms, dtype=xp.complex128)
        i02 = xp.empty(total_terms, dtype=xp.complex128)
        i12 = xp.empty(total_terms, dtype=xp.complex128)

        det = xp.empty(total_terms, dtype=xp.float64)

        if self.pycpp_sensitivity_matrix is None:
            raise RuntimeError("XYZBackend disabled (symbol issues on Linux): get_inverse_det unavailable.")
        self.pycpp_sensitivity_matrix.get_inverse_det_wrap(
            c00, c01, c02, c11, c12, c22, i00, i01, i02, i11, i12, i22, det, total_terms
        )

        inverse_matrix = self._fill_matrix(i00, i11, i22, i01, i02, i12)

        return inverse_matrix, det.reshape(self.basis_settings.basis_shape_active)

    def compute_inverse_det(self, matrix_in: NDArrayLike) -> tuple:
        """
        Invert the 3x3 sensitivity matrix and compute its log-determinant with the c++ backend.

        Args:
            matrix_in: Input sensitivity matrix. Shape (3, 3, ...)

        Returns:
            inverse_matrix: Inverted sensitivity matrix. Shape (3, 3, ...)
            det: Determinant of the sensitivity matrix. Shape (...)
        """
        c00, c11, c22, c01, c02, c12 = self._extract_matrix_elements(matrix_in, flatten=True)
        inverse_matrix, det = self._inverse_det_wrapper(c00, c11, c22, c01, c02, c12)
        return inverse_matrix, det

    def compute_transfer_functions(self, freqs: NDArrayLike) -> tuple[NDArrayLike]:
        """Compute the OMS and test-mass noise transfer functions at arbitrary frequencies.

        Evaluates the 12 independent transfer-function elements (6 OMS + 6 TM,
        covering XX, XY, XZ, YY, YZ, ZZ for each) at ``freqs`` using the C++
        kernel.  These are the pure geometric transfer functions without any noise
        amplitude applied; multiply by ``Soms_d`` / ``Sa_a`` to get the noise PSD
        contribution.  The results are also used internally to locate the TDI notches
        (zeros) that should be masked during smoothing.

        Args:
            freqs: Frequency array [Hz]. Shape ``(n_freqs,)``.

        Returns:
            12-tuple of arrays, each of shape ``(n_times, n_freqs)``:
            ``(oms_xx, oms_xy, oms_xz, oms_yy, oms_yz, oms_zz,
               tm_xx,  tm_xy,  tm_xz,  tm_yy,  tm_yz,  tm_zz)``.
            Diagonal elements (``*_xx``, ``*_yy``, ``*_zz``) are real-valued;
            off-diagonal elements are complex.
        """

        xp = self.xp
        num_freqs = len(freqs)

        total_shape = self.num_times * num_freqs

        oms_xx = xp.empty(shape=(total_shape,), dtype=xp.float64)
        oms_yy = xp.empty(shape=(total_shape,), dtype=xp.float64)
        oms_zz = xp.empty(shape=(total_shape,), dtype=xp.float64)
        oms_xy = xp.empty(shape=(total_shape,), dtype=xp.complex128)
        oms_xz = xp.empty(shape=(total_shape,), dtype=xp.complex128)
        oms_yz = xp.empty(shape=(total_shape,), dtype=xp.complex128)

        tm_xx = xp.empty(shape=(total_shape,), dtype=xp.float64)
        tm_yy = xp.empty(shape=(total_shape,), dtype=xp.float64)
        tm_zz = xp.empty(shape=(total_shape,), dtype=xp.float64)
        tm_xy = xp.empty(shape=(total_shape,), dtype=xp.complex128)
        tm_xz = xp.empty(shape=(total_shape,), dtype=xp.complex128)
        tm_yz = xp.empty(shape=(total_shape,), dtype=xp.complex128)

        if self.pycpp_sensitivity_matrix is None:
            raise RuntimeError("XYZBackend disabled (symbol issues on Linux): get_noise_tfs unavailable.")
        self.pycpp_sensitivity_matrix.get_noise_tfs_wrap(
            xp.asarray(freqs),
            oms_xx,
            oms_xy,
            oms_xz,
            oms_yy,
            oms_yz,
            oms_zz,
            tm_xx,
            tm_xy,
            tm_xz,
            tm_yy,
            tm_yz,
            tm_zz,
            num_freqs,
            self.num_times,
            self._time_indices,
        )

        return (
            oms_xx.reshape(self.num_times, num_freqs),
            oms_xy.reshape(self.num_times, num_freqs),
            oms_xz.reshape(self.num_times, num_freqs),
            oms_yy.reshape(self.num_times, num_freqs),
            oms_yz.reshape(self.num_times, num_freqs),
            oms_zz.reshape(self.num_times, num_freqs),
            tm_xx.reshape(self.num_times, num_freqs),
            tm_xy.reshape(self.num_times, num_freqs),
            tm_xz.reshape(self.num_times, num_freqs),
            tm_yy.reshape(self.num_times, num_freqs),
            tm_yz.reshape(self.num_times, num_freqs),
            tm_zz.reshape(self.num_times, num_freqs),
        )

    def compute_log_like(
        self,
        data_in_all: NDArrayLike,
        data_index_all: NDArrayLike,
        Soms_in_all: NDArrayLike,
        Sa_in_all: NDArrayLike,
        Amp_in_all: NDArrayLike,
        alpha_in_all: NDArrayLike,
        f_1_in_all: NDArrayLike,
        kn_in_all: NDArrayLike,
        f_2_in_all: NDArrayLike,
        knots_position_all: NDArrayLike = None,
        knots_amplitude_all: NDArrayLike = None,
        convolve_window: Optional[bool] = None,
        run_async: bool = False,
        sgwb_params_all: NDArrayLike = None,
    ) -> NDArrayLike:
        """
        Compute log-likelihood using the c++ backend.

        Args:
            data_in_all: Input data array, ``num_data`` blocks of shape (num_channels, num_times, num_freqs),
                flattened. The CPU binding requires ``num_data == num_psds``.
            data_index_all: Data block used by each PSD (int32). Shape (num_psds)
            Soms_in_all: Displacement noise levels for each walker. Shape (num_psds), or
                (num_psds, 6) per-MOSA amplitudes for ``noise_symmetry="asymmetric"``.
            Sa_in_all: Acceleration noise levels for each walker, same shape as ``Soms_in_all``.
            Amp_in_all: Galactic foreground amplitude for each walker. Shape (num_psds)
            alpha_in_all: Galactic foreground alpha for each walker. Shape (num_psds)
            f_1_in_all: First galactic foreground scale-frequency parameter for each walker. Shape (num_psds)
            kn_in_all: Galactic foreground knee frequency parameter for each walker. Shape (num_psds)
            f_2_in_all: Second galactic foreground scale-frequency parameter for each walker. Shape (num_psds)
            knots_position_all: Log10-frequency positions of spline knots for noise modeling, one set
                per walker (never shared). Shape (2, num_psds, num_knots), axis 0 = (ISI/OMS, test-mass).
            knots_amplitude_all: Amplitudes of spline knots for noise modeling. Shape (2, num_psds, num_knots)
            run_async: Whether to run the CUDA computation asynchronously. Default is False.
            sgwb_params_all: SGWB template parameters per walker, shape (num_psds, ndim)
                (needs ``sgwb_kwargs``); ``None``: no SGWB term.

        With ``psd_batch_size`` set, the PSDs are processed in chunks of at most that many
        (one backend call each, identical results).

        Returns:
            log_like_out: Computed log-likelihoods for each PSD. Shape (num_psds,)
        """

        xp = self.xp

        # sanitize input: nanobind accepts strided views but the kernel reads .data() as
        # contiguous, so e.g. a column params[:, j] would hand walker i>0 the wrong values
        def _sanitize(p):
            return xp.ascontiguousarray(xp.atleast_1d(xp.asarray(p)), dtype=xp.float64)

        # asymmetric noise: (num_psds, 6) amplitudes, flattened psd-major for the kernel
        Soms_in_all = _sanitize(Soms_in_all).ravel()
        Sa_in_all = _sanitize(Sa_in_all).ravel()
        galfor = [_sanitize(p) for p in (Amp_in_all, alpha_in_all, f_1_in_all, kn_in_all, f_2_in_all)]

        n_par = self.n_noise_par
        num_psds = len(Soms_in_all) // n_par
        if sgwb_params_all is not None:
            if self.sgwb_kwargs is None:
                raise ValueError("sgwb_params_all given but the backend has no sgwb_kwargs.")
            sgwb_params_all = asnumpy(xp.asarray(sgwb_params_all, dtype=xp.float64)).reshape(num_psds, -1)

        log_like_out = xp.zeros(shape=(num_psds,), dtype=xp.float64)

        if self.pycpp_sensitivity_matrix is None:
            raise RuntimeError("XYZBackend disabled (symbol issues on Linux): psd_likelihood unavailable.")

        convolve_window = self.convolve_window if convolve_window is None else convolve_window

        # data: (num_data, 3, num_times * num_freqs) walker blocks, indexed by data_index
        data_in_all = xp.ascontiguousarray(xp.asarray(data_in_all)).ravel()
        data_index_all = xp.ascontiguousarray(xp.asarray(data_index_all)).ravel()

        bs = self.psd_batch_size
        if bs is None or bs >= num_psds:
            self._log_like_batch(
                log_like_out, data_in_all, data_index_all, Soms_in_all, Sa_in_all, *galfor,
                knots_position_all, knots_amplitude_all, convolve_window, run_async, sgwb_params_all,
            )
            return log_like_out

        # Walker chunks: PSDs are independent, so each chunk is an exact sub-problem.
        # The CPU binding requires len(data) == k * 3 * T for a k-PSD call (the CUDA
        # build does not check), so each chunk gets exactly k data blocks: a view of k
        # consecutive blocks when its data indices fit in one (no copy; e.g. the
        # identity map), else the referenced blocks gathered; indices are remapped.
        blocks = data_in_all.reshape(-1, 3 * self.num_times * self.num_freqs)
        num_data = blocks.shape[0]
        index_host = np.asarray(asnumpy(data_index_all), dtype=np.int64)
        for s in range(0, num_psds, bs):
            e = min(s + bs, num_psds)
            k = e - s
            idx = index_host[s:e]
            lo = min(int(idx.min()), num_data - k)
            if lo >= 0 and int(idx.max()) < lo + k:
                data_chunk, idx_chunk = blocks[lo : lo + k], idx - lo
            else:
                u, idx_chunk = np.unique(idx, return_inverse=True)
                data_chunk = xp.empty((k, blocks.shape[1]), dtype=blocks.dtype)  # padding never read
                data_chunk[: len(u)] = blocks[xp.asarray(u)]
            knots = [
                None if a is None else xp.ascontiguousarray(a[:, s:e])
                for a in (knots_position_all, knots_amplitude_all)
            ]
            self._log_like_batch(
                log_like_out[s:e],
                data_chunk.ravel(),
                xp.asarray(idx_chunk.astype(np.int32)),
                Soms_in_all[s * n_par : e * n_par],
                Sa_in_all[s * n_par : e * n_par],
                *[p[s:e] for p in galfor],
                *knots,
                convolve_window,
                run_async,
                None if sgwb_params_all is None else sgwb_params_all[s:e],
            )
        return log_like_out

    def _fast_window_convolution(self) -> bool:
        """Whether ``convolve_window`` goes through :mod:`lisatools.convolution_helpers`
        (exact factorization: instrument bases + galaxy rows) instead of the full
        per-walker convolution. Splines multiply the transfer functions per walker and
        do not factorize exactly."""
        mode = self.window_convolution_mode
        return mode == "factorized" or (mode == "exact" and not self.use_splines)

    def _window_spline_weights(self, knots_position, knots_amplitude):
        """Factorized-mode spline weights ``10^spl`` ``(num_psds, 2, num_freqs)``, or
        ``None`` without splines."""
        if not self.use_splines:
            return None
        return convolution_helpers.factorized_spline_weights(self, knots_position, knots_amplitude)

    def _window_galaxy_rows(self, Amp, alpha, f_1, kn, f_2):
        """Exactly convolved galaxy rows ``(gal_conv, gal_ratios)``, or ``(None, None)``
        without a galactic grid (see :func:`convolution_helpers.galaxy_convolved_rows`)."""
        if getattr(self, "_galactic_grid", None) is None:
            return None, None
        return convolution_helpers.galaxy_convolved_rows(self, Amp, alpha, f_1, kn, f_2)

    def _window_matrix_elements(self, Soms, Sa, Amp, alpha, f_1, kn, f_2, knots_position=None, knots_amplitude=None):
        """The 6 window-convolved entries ``(num_psds, total_terms)`` from the
        instrument bases and galaxy rows; same values as
        ``_compute_matrix_elements(..., convolve_window=True)`` up to FFT round-off."""
        xp = self.xp
        n_par = self.n_noise_par
        Soms, Sa = [xp.asarray(a, dtype=xp.float64) for a in (Soms, Sa)]
        if n_par > 1:
            Soms, Sa = Soms.reshape(-1, n_par), Sa.reshape(-1, n_par)
        galfor = [xp.atleast_1d(xp.asarray(p, dtype=xp.float64)).ravel() for p in (Amp, alpha, f_1, kn, f_2)]
        coeffs = convolution_helpers.basis_coeffs(self, Soms, Sa)
        num_psds = max([coeffs.shape[0]] + [len(p) for p in galfor])
        coeffs = xp.broadcast_to(coeffs, (num_psds, coeffs.shape[1]))
        galfor = [xp.broadcast_to(p, (num_psds,)) for p in galfor]

        bases = convolution_helpers.get_instrument_bases(self)
        w = self._window_spline_weights(knots_position, knots_amplitude)
        if w is None:
            entries = [coeffs.astype(B.dtype) @ B for B in bases]
        else:
            # per-basis, per-frequency weights 10^spl of the basis' noise type
            wb = w[:, xp.arange(coeffs.shape[1]) // n_par, :] * coeffs[:, :, None]  # (P, n_basis, nf)
            entries = []
            for B in bases:
                Bt = B.reshape(B.shape[0], self.num_times, -1)
                entries.append(xp.einsum("pbf,btf->ptf", wb.astype(B.dtype), Bt).reshape(num_psds, -1))
        gal_conv, gal_ratios = self._window_galaxy_rows(*galfor)
        if gal_conv is not None:
            gal_conv = gal_conv.reshape(num_psds, self.num_times, -1)
            n_gal = gal_conv.shape[-1]
            for c, k in zip(entries, convolution_helpers._FUSED_GAL_K):
                c.reshape(num_psds, self.num_times, -1)[..., :n_gal] += gal_ratios[None, :, k, None] * gal_conv
        return entries

    def _log_like_matrix_elements(
        self, Soms, Sa, Amp, alpha, f_1, kn, f_2, knots_position, knots_amplitude, run_async
    ):
        """The 6 window-convolved covariance entries ``(num_psds, total_terms)`` consumed by
        the likelihood kernel when ``convolve_window`` (legacy path: full-grid FFTs of every
        entry). Single place to dispatch alternative convolution modes."""
        # splines are interpolated (and their per-walker shape validated) in here
        return self._compute_matrix_elements(
            self.f_arr, Soms, Sa, Amp, alpha, f_1, kn, f_2,
            knots_position, knots_amplitude, run_async=run_async, convolve_window=True,
        )

    def _log_like_batch(
        self, log_like_out, data, data_index, Soms, Sa, Amp, alpha, f_1, kn, f_2,
        knots_position, knots_amplitude, convolve_window, run_async, sgwb_params=None,
    ):
        """One ``psd_likelihood_wrap`` call for ``len(log_like_out)`` PSDs; writes into
        ``log_like_out`` (contiguous). Arguments are sanitized 1D arrays, see
        :meth:`compute_log_like`."""
        xp = self.xp
        num_psds = len(log_like_out)

        if sgwb_params is not None:
            if not (convolve_window and self._fast_window_convolution()):
                raise NotImplementedError(
                    "the SGWB term needs convolve_window=True with the fast window convolution "
                    "(window_convolution_mode 'exact' without splines, or 'factorized')."
                )
            self._log_like_batch_sgwb(
                log_like_out, data, data_index, Soms, Sa, Amp, alpha, f_1, kn, f_2,
                knots_position, knots_amplitude, sgwb_params,
            )
            return

        if convolve_window and self._fast_window_convolution():
            n_par = self.n_noise_par
            coeffs = convolution_helpers.basis_coeffs(
                self, Soms.reshape(num_psds, n_par) if n_par > 1 else Soms,
                Sa.reshape(num_psds, n_par) if n_par > 1 else Sa,
            )
            gal_conv, gal_ratios = self._window_galaxy_rows(Amp, alpha, f_1, kn, f_2)
            log_like_out[:] = convolution_helpers.fused_log_like(
                self, data, data_index, coeffs, gal_conv=gal_conv, gal_ratios=gal_ratios,
                spline_weights=self._window_spline_weights(knots_position, knots_amplitude),
            )
            return

        # Exactly one path consumes the splines / the external matrix; the kernel never
        # reads the other's arrays, so those are passed empty (the binding accepts it).
        empty_real = xp.empty(0, dtype=xp.float64)
        empty_cplx = xp.empty(0, dtype=xp.complex128)

        if convolve_window:
            splines_weights_isi_oms = splines_weights_testmass = empty_real
            c_all = self._log_like_matrix_elements(
                Soms, Sa, Amp, alpha, f_1, kn, f_2, knots_position, knots_amplitude, run_async
            )
            c00_all, c11_all, c22_all, c01_all, c02_all, c12_all = [
                xp.ascontiguousarray(c).ravel() for c in c_all
            ]
            del c_all
        else:
            c00_all = c11_all = c22_all = empty_real
            c01_all = c02_all = c12_all = empty_cplx

            if self.use_splines:
                splines_weights = self.spline_interpolant(
                    xp.log10(self.f_arr), knots_position, knots_amplitude
                )
                # the CUDA binding skips length checks: guard here so a mis-shaped
                # knot batch cannot read past the end of the spline buffer
                if splines_weights[0].size != num_psds * self.num_freqs:
                    raise ValueError(
                        f"Spline knots must be given per walker, shape (2, num_psds={num_psds}, n_knots); "
                        f"got knots of shape {tuple(knots_position.shape)}."
                    )
                splines_weights_isi_oms = xp.ascontiguousarray(splines_weights[0]).ravel()
                splines_weights_testmass = xp.ascontiguousarray(splines_weights[1]).ravel()
            else:
                splines_weights_isi_oms = splines_weights_testmass = self._zero_spline_weights(
                    num_psds * self.num_freqs
                )

        self.pycpp_sensitivity_matrix.psd_likelihood_wrap(
            log_like_out,
            self.f_arr,
            data,
            data_index,
            xp.asarray(self.time_indices),
            Soms,
            Sa,
            Amp,
            alpha,
            f_1,
            kn,
            f_2,
            splines_weights_isi_oms,
            splines_weights_testmass,
            self.basis_settings.differential_component,
            self.num_freqs,
            self.num_times,
            self.dips_mask,
            num_psds,
            c00_all,
            c11_all,
            c22_all,
            c01_all,
            c02_all,
            c12_all,
            convolve_window,
            run_async
        )

    def _log_like_batch_sgwb(
        self, log_like_out, data, data_index, Soms, Sa, Amp, alpha, f_1, kn, f_2,
        knots_position, knots_amplitude, sgwb_params,
    ):
        """Fused likelihood with the window-convolved SGWB (:mod:`lisatools.sgwb_convolution`),
        in walker chunks of ``psd_batch`` (each holds its full (t, f) SGWB covariance)."""
        from . import sgwb_convolution

        xp = self.xp
        num_psds = len(log_like_out)
        n_par = self.n_noise_par
        st = sgwb_convolution.get_sgwb_setup(self)
        coeffs = convolution_helpers.basis_coeffs(
            self, Soms.reshape(num_psds, n_par) if n_par > 1 else Soms,
            Sa.reshape(num_psds, n_par) if n_par > 1 else Sa,
        )
        gal_conv, gal_ratios = self._window_galaxy_rows(Amp, alpha, f_1, kn, f_2)
        spl = self._window_spline_weights(knots_position, knots_amplitude)
        for s in range(0, num_psds, st["psd_batch"]):
            e = min(s + st["psd_batch"], num_psds)
            log_like_out[s:e] = convolution_helpers.fused_log_like(
                self, data, data_index[s:e], coeffs[s:e],
                gal_conv=None if gal_conv is None else gal_conv[s:e], gal_ratios=gal_ratios,
                spline_weights=None if spl is None else spl[s:e],
                extra_cov=sgwb_convolution.sgwb_extra_cov(self, sgwb_params[s:e], st),
            )

    def smooth_sensitivity_matrix(
        self,
        matrix_in: NDArrayLike,
        sigma: float = 5.0,
    ) -> NDArrayLike:
        """Smooth the sensitivity matrix around TDI transfer-function notches.

        The TDI transfer functions have sharp zeros at multiples of ``f = c/(2L)``
        (~0.1 Hz for LISA).  Near these notches the covariance matrix becomes
        nearly singular, causing numerical issues in the inversion.  This method
        replaces the matrix values at the masked notch frequencies with values
        from a Gaussian-smoothed version of the matrix, leaving all other
        frequencies untouched.

        Smoothing is applied along the last axis (frequency) with
        ``scipy.ndimage.gaussian_filter1d`` (CPU) or its CuPy equivalent (GPU).

        Args:
            matrix_in: Input sensitivity matrix. Trailing axes match
                ``basis_shape_active`` — ``(num_freqs,)`` for FD,
                ``(num_freqs, num_times)`` for WDM. The array is not modified
                in-place.
            sigma: Width of the Gaussian smoothing kernel in frequency bins.
                Default 5.

        Returns:
            Smoothed sensitivity matrix, same shape and dtype as ``matrix_in``.
        """
        filter_func = np_gaussian_filter1d if self.xp == np else cp_gaussian_filter1d

        smoothed_matrix = matrix_in.copy()
        # ``dips_mask`` is stored flat as ``(num_times, num_freqs)`` rows;
        # the sensitivity matrix's trailing axes are
        # ``basis_shape_active`` which is ``(num_freqs,)`` for FD and
        # ``(num_freqs, num_times)`` for WDM. Reshape and transpose so the
        # mask matches the matrix layout.
        mask = self.dips_mask.reshape(self.num_times, self.num_freqs)
        if self.num_times == 1:
            # FD: squeeze the time axis; mask is (num_freqs,).
            mask = mask[0]
        elif isinstance(self.basis_settings, WDMSettings):
            # WDM: swap to (num_freqs, num_times) to match basis_shape_active.
            mask = mask.T

        _smoothed = filter_func(matrix_in, sigma=sigma, axis=-1)

        smoothed_matrix[..., mask] = _smoothed[..., mask]

        return smoothed_matrix

    def build_spline_arrays(self, spline_params: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Unpack interleaved spline parameters into separate position and amplitude arrays.

        The MCMC state stores spline parameters in an interleaved layout::

            [amp₀, pos₀, amp₁, pos₁, ...,   # OMS knots
             amp₀, pos₀, amp₁, pos₁, ...]   # TM knots

        This method splits that flat vector into two ``(2, n_walkers, n_knots)``
        arrays ready for the C++ Akima spline kernel.

        Args:
            spline_params: Interleaved spline parameters for one or more walkers.
                Shape ``(n_walkers, 2 * n_knots_oms + 2 * n_knots_tm)`` or
                ``(2 * n_knots_oms + 2 * n_knots_tm,)`` for a single walker.

        Returns:
            spline_knots_position: Log10-frequency positions of knots.
                Shape ``(2, n_walkers, n_knots)`` — axis 0 indexes [OMS, TM].
            spline_knots_amplitude: Knot amplitudes (multiplicative noise residuals).
                Shape ``(2, n_walkers, n_knots)`` — axis 0 indexes [OMS, TM].
        """
        
        spline_params = self.xp.atleast_2d(spline_params)

        spline_knots_position = spline_params[:, 1::2]
        spline_knots_amplitude = spline_params[:, 0:-1:2]
        half = spline_knots_position.shape[1] // 2
        spline_knots_amplitude = self.xp.stack((spline_knots_amplitude[:, :half], spline_knots_amplitude[:, half:]))
        spline_knots_position = self.xp.stack((spline_knots_position[:, :half], spline_knots_position[:, half:]))

        #todo should we sort the knots

        return spline_knots_position, spline_knots_amplitude

    def __call__(
        self,
        name: str,
        psd_params: np.ndarray,
        galfor_params: np.ndarray = None,
        transform_fn: Optional[TransformContainer] = None,
    ) -> "XYZSensitivityBackend":
        """Create a configured copy of this backend with updated noise parameters.

        Used by :class:`~lisatools.globalfit.moves.psdmove.PSDMove` to produce a
        per-walker sensitivity matrix at each MCMC step without re-initialising
        expensive objects (orbits, galactic grid, spline interpolant).

        The returned object shares the same C++ kernel and galactic grid as the
        parent but has its ``sens_mat``, ``invC``, and ``detC`` attributes set
        to the values implied by the supplied parameters.

        Args:
            name: Identifier label attached to the returned copy (``new_sens_mat.name``).
            psd_params: Noise parameters for this walker.

                - Without splines: ``[Soms_d, Sa_a]`` — shape ``(2,)``; for
                  ``noise_symmetry="asymmetric"``, 6 OMS then 6 TM amplitudes,
                  shape ``(12,)`` (see :meth:`split_psd_params`).
                - With splines: ``[Soms_d, Sa_a, amp₀, pos₀, amp₁, pos₁, ...]``
                  where the remaining elements are interleaved OMS + TM knot
                  amplitudes and positions; see :meth:`build_spline_arrays`.

            galfor_params: Galactic foreground parameters ``[Amp, alpha, f_1, kn, f_2]``
                in physical (not log) units.  If ``None``, the foreground contribution
                is zeroed out.
            transform_fn: Optional :class:`TransformContainer` mapping ``psd_params``
                from the sampling basis (e.g. the TM proxies of
                :func:`make_tm_proxy_transform`) to the layout above.

        Returns:
            A new :class:`XYZSensitivityBackend` instance with the sensitivity matrix,
            its inverse, and log-determinant set to reflect the supplied parameters.

        Notes:
            The copy is a **shallow** :func:`copy.copy`, not a re-construction.  All
            walker-independent state — orbits, spline interpolant, the C++ kernel
            (``pycpp_sensitivity_matrix``), the galactic grid, ``f_arr``, ``dips_mask``,
            window normalisation, basis settings — is shared by reference with the
            parent.  Only the per-walker arrays differ, and they are *rebound* (not
            mutated in place): :meth:`set_sensitivity_matrix` assigns a fresh
            ``sens_mat`` whose setter recomputes ``invC``/``detC`` into new arrays, so
            the parent's arrays are never touched.  This avoids re-allocating the C++
            kernel / interpolant and recomputing the (walker-independent) light-travel
            times and transfer-function dip mask on every MCMC step.
        """
        from copy import copy

        # Shallow copy: shares the kernel, interpolant, orbits, galactic grid and
        # all immutable basis arrays with the parent. set_sensitivity_matrix below
        # rebinds sens_mat/invC/detC, so the shared template is never mutated.
        new_sens_mat = copy(self)
        new_sens_mat.name = name

        if transform_fn is not None:
            psd_params = transform_fn.both_transforms(psd_params)
        Soms_d, Sa_a, spline_params = self.split_psd_params(psd_params)
        if self.use_splines:  # assume transformed input.
            spline_knots_position, spline_knots_amplitude = self.build_spline_arrays(spline_params)
        else:
            spline_knots_position = None
            spline_knots_amplitude = None

        if galfor_params is None:
            galfor_params = self.xp.zeros(5)

        new_sens_mat.set_sensitivity_matrix(
            Soms_d, Sa_a, spline_knots_position, spline_knots_amplitude, *galfor_params
        )

        return new_sens_mat


# =============================================================================
# Composite (additive, optionally time-modulated) sensitivity matrices.
# =============================================================================
#
# The total noise covariance is built as a sum of independent components. Each
# component contributes a covariance in the domain's basis; a component may also
# carry a per-element time modulation, so that
#
#     C_{ij}[basis] = sum_c ( base_{c,ij}[basis] ) * M_{c,ij}[time]
#
# where ``M_c`` is ``1`` for stationary components. This mirrors the GLASS noise
# model (``generate_full_dynamic_covariance_matrix``): a stationary instrument
# term, a time-modulated galactic foreground, and a stationary SGWB summed into
# one covariance.
#
# **Domain-agnostic by design.** The spectral part of every component goes
# through :func:`get_sensitivity`, which dispatches on the domain settings
# (FD -> ``Sn(f_arr)``, WDM -> folded wavelet PSD, ...), so the same component
# classes work in any domain ``get_sensitivity`` supports. A *constant*
# modulation works in every domain; a *time-varying* modulation requires the
# domain to have a time axis (WDM, STFT, TD) -- see :func:`_basis_time_axis`.
#
# The assembled ``(nch, nch, *basis_shape_active)`` array is handed to
# :class:`SensitivityMatrixBase`, which computes ``detC`` / ``invC`` -- so
# :func:`~lisatools.diagnostic.inner_product` and
# :func:`~lisatools.diagnostic.noise_likelihood_term` consume the result with no
# changes.

# Upper-triangle covariance elements, in the order used throughout this section.
ELEMENTS = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]
ELEMENT_NAMES = ["XX", "YY", "ZZ", "XY", "XZ", "YZ"]

# TDI XYZ element sensitivity classes per generation, matching ELEMENTS order.
_XYZ_ELEMENT_SENS = {
    1: [X1TDISens, Y1TDISens, Z1TDISens, XY1TDISens, ZX1TDISens, YZ1TDISens],
    2: [X2TDISens, Y2TDISens, Z2TDISens, XY2TDISens, ZX2TDISens, YZ2TDISens],
}


def _basis_time_axis(settings: domains.DomainSettingsBase) -> Optional[int]:
    """Index of the time axis within ``basis_shape_active``, or ``None``.

    Domains without a time axis (e.g. frequency-domain) return ``None``; only a
    constant modulation is meaningful for those.
    """
    if isinstance(settings, domains.WDMSettings):
        return 1  # basis_shape_active = (Nf, Nt)
    if isinstance(settings, domains.STFTSettings):
        return 0  # basis_shape_active = (NT, NF)
    if isinstance(settings, domains.TDSettings):
        return 0  # basis_shape_active = (N,)
    return None  # FDSettings and anything else with no time axis


def modulation_from_elements(
    elements: dict, nchannels: int = 3
) -> Callable[[np.ndarray], np.ndarray]:
    """Build a ``(nch, nch, Ntime)`` modulation callable from six per-element entries.

    Args:
        elements: Mapping from element name (``"XX"``, ``"YY"``, ``"ZZ"``,
            ``"XY"``, ``"XZ"``, ``"YZ"``) to a callable ``t_arr -> (Ntime,)`` or a
            precomputed length-``Ntime`` array (or a scalar).
        nchannels: Number of channels (3 for XYZ).

    Returns:
        A callable ``t_arr -> (nch, nch, Ntime)`` filling the symmetric matrix.
    """

    def _mod(t_arr):
        xp = get_array_module(t_arr)
        nt = t_arr.shape[0]
        M = xp.zeros((nchannels, nchannels, nt))
        for name, (i, j) in zip(ELEMENT_NAMES, ELEMENTS):
            val = elements[name]
            arr = val(t_arr) if callable(val) else xp.asarray(val)
            M[i, j] = arr
            M[j, i] = arr
        return M

    return _mod


class NoiseComponent:
    """Base class for an additive contribution to the noise covariance.

    Subclasses return the full ``(nch, nch, *basis_shape_active)`` contribution
    for the given domain settings. Use :class:`SeparableComponent` for the common
    factorised case (a base covariance times a per-element modulation).
    """

    name: str = "component"
    nchannels: int = 3

    def covariance(self, settings: domains.DomainSettingsBase) -> np.ndarray:
        raise NotImplementedError


class SeparableComponent(NoiseComponent):
    """A component whose covariance factorises as ``base_ij[basis] * M_ij[time]``.

    Subclasses provide :meth:`base_covariance` (the stationary covariance in the
    domain basis) and may override :meth:`time_modulation` (per-element factor;
    defaults to ``None`` = stationary). The modulation may be:

    * ``None`` — stationary (the base covariance is returned unchanged);
    * a ``(nch, nch)`` constant matrix — applied in any domain;
    * a ``(nch, nch, Ntime)`` array — requires a time axis; broadcast along it.
    """

    def base_covariance(self, settings: domains.DomainSettingsBase) -> np.ndarray:
        """Stationary covariance in the domain basis: ``(nch, nch, *basis_shape_active)``."""
        raise NotImplementedError

    def time_modulation(self, settings: domains.DomainSettingsBase):
        """Per-element modulation: ``None``, ``(nch,nch)``, or ``(nch,nch,Ntime)``."""
        return None

    def covariance(self, settings: domains.DomainSettingsBase) -> np.ndarray:
        base = self.base_covariance(settings)  # (nch, nch, *basis)
        mod = self.time_modulation(settings)
        if mod is None:
            return base

        xp = settings.xp
        mod = xp.asarray(mod)
        nbasis = len(settings.basis_shape_active)

        if mod.ndim == 2:
            # constant matrix: broadcast over all basis axes (works in any domain)
            idx = (slice(None), slice(None)) + (None,) * nbasis
            return base * mod[idx]

        if mod.ndim == 3:
            time_axis = _basis_time_axis(settings)
            if time_axis is None:
                raise ValueError(
                    f"{type(settings).__name__} has no time axis; a time-varying "
                    "modulation (nch, nch, Ntime) is not allowed — use a constant "
                    "(nch, nch) modulation instead."
                )
            ntime = mod.shape[2]
            if ntime != settings.basis_shape_active[time_axis]:
                raise ValueError(
                    f"modulation time length {ntime} != basis time length "
                    f"{settings.basis_shape_active[time_axis]}."
                )
            # place Ntime on the (channel-offset) time axis, size-1 elsewhere
            shape = list(base.shape[:2]) + [1] * nbasis
            shape[2 + time_axis] = ntime
            return base * mod.reshape(shape)

        raise ValueError("modulation must be 2D (nch,nch) or 3D (nch,nch,Ntime).")


class InstrumentNoise(SeparableComponent):
    """Stationary TDI instrument-noise covariance (no time modulation).

    Args:
        tdi_generation: 1 (TDI 1.5) or 2 (TDI 2.0).
        model: LISA noise model (name or :class:`~lisatools.detector.LISAModel`).
        fill_nans: Passed to :func:`get_sensitivity` (default ``np.nan``, matching
            the stock matrices, leaves the ``f=0`` bin non-finite).
    """

    name = "instrument"

    def __init__(self, tdi_generation: int = 2, model="sangria", fill_nans: float = np.nan):
        if tdi_generation not in _XYZ_ELEMENT_SENS:
            raise ValueError(f"tdi_generation must be 1 or 2, got {tdi_generation!r}.")
        self.tdi_generation = tdi_generation
        self.model = model
        self.fill_nans = fill_nans
        self.element_sens_fns = _XYZ_ELEMENT_SENS[tdi_generation]

    def base_covariance(self, settings: domains.DomainSettingsBase) -> np.ndarray:
        xp = settings.xp
        nch = self.nchannels
        elems = [
            get_sensitivity(settings, sens_fn=fn, model=self.model, fill_nans=self.fill_nans)
            for fn in self.element_sens_fns
        ]
        C = xp.zeros((nch, nch) + tuple(settings.basis_shape_active), dtype=elems[0].dtype)
        for (i, j), arr in zip(ELEMENTS, elems):
            C[i, j] = arr
            C[j, i] = arr
        return C


class GalacticForeground(SeparableComponent):
    """Galactic confusion foreground with a per-element time modulation.

    Base covariance : the foreground *magnitude*
    ``Sgal_mag[basis]`` — the auto-channel (XX) foreground in the domain basis —
    is placed on every element, computed domain-agnostically as the X-channel
    *stochastic-only* sensitivity (``include_instrument=False``), so no instrument
    term is included here. The per-element structure (including the off-diagonal
    sign) and the slow time variation live entirely in the modulation.

    Args:
        foreground_params: Parameters for ``stochastic_fn`` (for the default
            :class:`HyperbolicTangentGalacticForeground` these are
            ``(amp, fk, alpha, s1, s2)``).
        modulation: One of: ``None`` (the isotropic/stationary limit — diagonals
            ``1``, off-diagonals ``-1/2`` — which reproduces the stationary
            foreground); a ``(nch, nch)`` constant matrix; a ``(nch, nch, Ntime)``
            array; or a callable ``t_arr -> (nch, nch, Ntime)`` (build one from
            six per-element functions with :func:`modulation_from_elements`).
        tdi_generation: 1 or 2 (used to pick the X-channel sensitivity used to
            extract the foreground magnitude).
        stochastic_fn: Stochastic foreground model (class or name).
    """

    name = "galactic_foreground"

    def __init__(
        self,
        foreground_params: Sequence[float],
        modulation: Optional[object] = None,
        tdi_generation: int = 2,
        stochastic_fn=HyperbolicTangentGalacticForeground,
    ):
        if tdi_generation not in _XYZ_ELEMENT_SENS:
            raise ValueError(f"tdi_generation must be 1 or 2, got {tdi_generation!r}.")
        self.foreground_params = tuple(foreground_params)
        self._modulation = modulation
        self.tdi_generation = tdi_generation
        self.stochastic_fn = check_stochastic(stochastic_fn)

    def base_covariance(self, settings: domains.DomainSettingsBase) -> np.ndarray:
        xp = settings.xp
        nch = self.nchannels
        Xsens = _XYZ_ELEMENT_SENS[self.tdi_generation][0]
        # foreground magnitude in the domain basis: stochastic contribution only
        # (no instrument term), folded through the same domain dispatch.
        mag = get_sensitivity(
            settings,
            sens_fn=Xsens,
            stochastic_params=self.foreground_params,
            stochastic_function=self.stochastic_fn,
            include_instrument=False,
            fill_nans=0.0,
        )
        C = xp.zeros((nch, nch) + tuple(settings.basis_shape_active), dtype=mag.dtype)
        for (i, j) in ELEMENTS:
            C[i, j] = mag
            C[j, i] = mag
        return C

    def time_modulation(self, settings: domains.DomainSettingsBase):
        xp = settings.xp
        nch = self.nchannels

        if self._modulation is None:
            # isotropic / stationary limit: diag = 1, off-diag = -1/2 (constant)
            M = xp.full((nch, nch), -0.5)
            for i in range(nch):
                M[i, i] = 1.0
            return M

        if callable(self._modulation):
            time_axis = _basis_time_axis(settings)
            if time_axis is None:
                raise ValueError(
                    f"{type(settings).__name__} has no time axis; cannot evaluate a "
                    "callable (time-varying) foreground modulation here."
                )
            return self._modulation(settings.t_arr)

        return xp.asarray(self._modulation)


class SGWB(SeparableComponent):
    """Stochastic gravitational-wave background component (stationary by default).

    The SGWB spectral template ``Sgw(f)`` is folded through the equal-arm TDI
    response (``R_XX = 4 x^2 sin^2 x``, off-diagonals ``-1/2 R_XX``) and summed
    into the covariance. Like the galactic foreground, the *magnitude* — the
    auto-channel (XX) response in the domain basis — is extracted
    domain-agnostically as the X-channel *stochastic-only* sensitivity
    (``include_instrument=False``, no instrument term), and placed on every
    element; the per-element structure lives in the modulation. The isotropic
    default (diag ``1``, off-diag ``-1/2``) reproduces the equal-arm covariance
    ``C_XY = -1/2 C_XX``. Pass a ``modulation`` for an anisotropic / time-varying
    background.

    By default this uses the analytic equal-arm response (the equal-arm limit of
    GLASS's precomputed ``sgwb_response_xyz2.dat``). Pass ``response`` (an
    :class:`~lisatools.sgwb_response.IsotropicSGWBResponse`) for the full
    finite-arm response from the orbits, without the long-wavelength
    approximation: the covariance is then ``R_IJ(f, t) * Sgw(f)`` with the
    complex per-element kernel ``R_IJ`` (FD and STFT domains), and ``Sgw`` the
    PSD of each polarization (the convention of the templates in
    :mod:`lisatools.stochastic`).

    Args:
        sgwb_params: Parameters for ``stochastic_fn`` — e.g.
            :class:`~lisatools.stochastic.PowerLawSGWB` ``(log10_A, alpha)``,
            :class:`~lisatools.stochastic.LogNormalSGWB`
            ``(log10_A, log10_fstar, log10_D)``,
            :class:`~lisatools.stochastic.PhaseTransitionSGWB`
            ``(rb, b, log10_Ap, log10_fp)``.
        stochastic_fn: SGWB spectral template (class or stock name).
        modulation: ``None`` (stationary isotropic — the usual case); a
            ``(nch, nch)`` constant matrix; a ``(nch, nch, Ntime)`` array; or a
            callable ``t_arr -> (nch, nch, Ntime)``.
        tdi_generation: 1 or 2 (used to pick the X-channel sensitivity used to
            extract the SGWB magnitude).
        response: Optional :class:`~lisatools.sgwb_response.IsotropicSGWBResponse`
            (full finite-arm response). It caches its kernel per settings object,
            so share one instance across SGWB components with different
            parameters. Not combinable with ``modulation``.
    """

    name = "sgwb"

    def __init__(
        self,
        sgwb_params: Sequence[float],
        stochastic_fn,
        modulation: Optional[object] = None,
        tdi_generation: int = 2,
        response: Optional[IsotropicSGWBResponse] = None,
    ):
        if tdi_generation not in _XYZ_ELEMENT_SENS:
            raise ValueError(f"tdi_generation must be 1 or 2, got {tdi_generation!r}.")
        if response is not None:
            if modulation is not None:
                raise ValueError("SGWB: pass either a full `response` or a `modulation`, not both.")
            if response.tdi_generation != tdi_generation:
                raise ValueError(
                    f"SGWB: response is TDI {response.tdi_generation}, component is TDI {tdi_generation}."
                )
        self.sgwb_params = tuple(sgwb_params)
        self._modulation = modulation
        self.tdi_generation = tdi_generation
        self.stochastic_fn = check_stochastic(stochastic_fn)
        self.response = response

    def base_covariance(self, settings: domains.DomainSettingsBase) -> np.ndarray:
        xp = settings.xp
        nch = self.nchannels
        if self.response is not None:
            # full response: complex per-element kernel times the spectrum (f is the last basis axis)
            R = self.response.covariance_kernel(settings)
            # templates are numpy-only (np.where); Sgw is 1-D, so evaluate on the host
            Sgw = xp.asarray(self.stochastic_fn.get_Sh(asnumpy(settings.f_arr), *self.sgwb_params))
            return R * xp.nan_to_num(Sgw, nan=0.0)  # f = 0: the templates return NaN
        Xsens = _XYZ_ELEMENT_SENS[self.tdi_generation][0]
        # SGWB magnitude in the domain basis: stochastic contribution only
        # (no instrument term), folded through the same domain dispatch.
        mag = get_sensitivity(
            settings,
            sens_fn=Xsens,
            stochastic_params=self.sgwb_params,
            stochastic_function=self.stochastic_fn,
            include_instrument=False,
            fill_nans=0.0,
        )
        C = xp.zeros((nch, nch) + tuple(settings.basis_shape_active), dtype=mag.dtype)
        for (i, j) in ELEMENTS:
            C[i, j] = mag
            C[j, i] = mag
        return C

    def time_modulation(self, settings: domains.DomainSettingsBase):
        xp = settings.xp
        nch = self.nchannels

        if self.response is not None:
            return None  # the per-element structure is in the kernel

        if self._modulation is None:
            # isotropic / stationary limit: diag = 1, off-diag = -1/2 (constant)
            M = xp.full((nch, nch), -0.5)
            for i in range(nch):
                M[i, i] = 1.0
            return M

        if callable(self._modulation):
            time_axis = _basis_time_axis(settings)
            if time_axis is None:
                raise ValueError(
                    f"{type(settings).__name__} has no time axis; cannot evaluate a "
                    "callable (time-varying) SGWB modulation here."
                )
            return self._modulation(settings.t_arr)

        return xp.asarray(self._modulation)


class CompositeSensitivityMatrix(SensitivityMatrixBase):
    """Sensitivity matrix built as a sum of :class:`NoiseComponent` objects.

    Args:
        settings: Domain settings the matrix is evaluated on (FD, WDM, …).
        components: :class:`NoiseComponent` list to sum. All must produce the same
            ``(nch, nch, *basis_shape_active)`` shape.
        skip_inv_det: Skip determinant/inverse computation (e.g. for slicing).
    """

    def __init__(
        self,
        settings: domains.DomainSettingsBase,
        components: Sequence[NoiseComponent],
        skip_inv_det: bool = False,
    ):
        SensitivityMatrixBase.__init__(self, settings, skip_inv_det=skip_inv_det)
        self.components = list(components)
        if not self.components:
            raise ValueError("CompositeSensitivityMatrix needs at least one component.")
        # Per-component contribution cache: a param change only recomputes the
        # touched component before re-summing (the expensive det/inv runs once).
        self._contrib_cache: dict[int, np.ndarray] = {}
        self.rebuild()

    def rebuild(self, indices: Optional[Sequence[int]] = None) -> None:
        """(Re)compute component contributions and re-sum into ``sens_mat``.

        Args:
            indices: Component indices to recompute. ``None`` recomputes all;
                cached contributions are reused for the rest.
        """
        if indices is None:
            indices = range(len(self.components))
        for i in indices:
            self._contrib_cache[i] = self.components[i].covariance(self.basis_settings)

        # Object-oriented sum: every intermediate ``+`` returns a
        # :class:`SensitivityMatrixBase` with dirty ``invC`` / ``detC``, so the
        # matrix inverse runs exactly once -- when this method's caller (or the
        # likelihood code) first reads off the inverse.
        accum = SensitivityMatrixBase(self.basis_settings)
        accum.sens_mat = self._contrib_cache[0]
        for i in range(1, len(self.components)):
            accum = accum + self._contrib_cache[i]
        # adopt the summed array onto self; the assignment marks self dirty so
        # invC / detC will be lazily computed on first read off the composite.
        self.sens_mat = accum.sens_mat

    def update_component(self, index: int) -> None:
        """Recompute a single component (after changing its params) and re-sum."""
        self.rebuild(indices=[index])

    def draw_correlated_td_noise(
        self, dt: float, *, seed: Optional[int | np.random.Generator] = None
    ) -> np.ndarray:
        """Draw a ``(nchannels, N)`` real TD noise realization from this matrix.

        The matrix must be evaluated on an :class:`~lisatools.domains.FDSettings`
        rFFT grid. A per-frequency Cholesky factor of ``self.sens_mat`` (the
        ``(nch, nch, Nf)`` covariance) is applied to a unit complex-Gaussian draw
        and inverse-rFFT'd (LDC convention ``td = irfft(fd) / dt``). Frequencies
        whose covariance is not positive-definite (e.g. the ``f = 0`` bin) fall
        back to an independent diagonal-``sqrt`` draw.

        The realization is computed on the host (NumPy) so a fixed integer
        ``seed`` gives a reproducible, backend-independent stream.

        Args:
            dt: Time-domain sample spacing in seconds. ``N`` is derived as
                ``round(1 / (df * dt))`` from the grid ``df``.
            seed: Seed or :class:`numpy.random.Generator` for the draw.

        Returns:
            ``(nchannels, N)`` ``float64`` array of correlated TD noise.
        """
        if not isinstance(self.basis_settings, domains.FDSettings):
            raise ValueError(
                "draw_correlated_td_noise requires an FDSettings basis; got "
                f"{type(self.basis_settings).__name__}."
            )
        cov = asnumpy(self.sens_mat)  # (nch, nch, Nf_rfft)
        nch = cov.shape[0]
        df = self.basis_settings.df
        N = int(round(1.0 / (df * dt)))
        Nf_rfft = N // 2 + 1
        if cov.shape[-1] != Nf_rfft:
            raise ValueError(
                f"covariance length {cov.shape[-1]} != N//2+1 = {Nf_rfft} implied "
                f"by df={df!r}, dt={dt!r}."
            )

        rng = np.random.default_rng(seed)
        norm = 0.5 * (1.0 / df) ** 0.5
        z = rng.normal(0, norm, (nch, Nf_rfft)) + 1j * rng.normal(
            0, norm, (nch, Nf_rfft)
        )

        n_fd = np.zeros_like(z)
        eye = np.eye(nch) * 1e-60  # regularise the DC / non-PD bins
        for k in range(Nf_rfft):
            C_k = cov[..., k] + eye
            try:
                L = np.linalg.cholesky(C_k)
            except np.linalg.LinAlgError:
                diag = np.maximum(np.diag(cov[..., k]), 0.0)
                n_fd[:, k] = np.sqrt(diag) * z[:, k]
                continue
            n_fd[:, k] = L @ z[:, k]

        n_td = np.fft.irfft(n_fd, n=N, axis=-1) / dt
        return n_td.astype(np.float64)


def generate_correlated_instrument_noise_td(
    N: int,
    dt: float,
    *,
    Soms_d: float,
    Sa_a: float,
    tdi_generation: int,
    seed: Optional[int | np.random.Generator] = None,
    model_name: str = "synthetic_noise_model",
    orbits: Optional[Orbits] = None,
) -> np.ndarray:
    """Sample a ``(nchannels, N)`` TD instrument-noise realization.

    Builds an :class:`InstrumentNoise` covariance for a
    ``LISAModel(Soms_d**2, Sa_a**2, orbits, model_name)`` on an rFFT
    :class:`~lisatools.domains.FDSettings` grid and delegates to
    :meth:`CompositeSensitivityMatrix.draw_correlated_td_noise`.

    Args:
        N: Number of TD samples.
        dt: Sample spacing in seconds.
        Soms_d / Sa_a: Linear instrument-noise levels (the covariance uses the
            squared values internally, matching the stock model convention).
        tdi_generation: 1 (TDI 1.5) or 2 (TDI 2.0).
        seed: RNG seed / generator.
        model_name: Name recorded on the :class:`LISAModel` (does not affect the
            realization).
        orbits: Orbits carrier for the model (``DefaultOrbits()`` if ``None``;
            ``LISAModel.lisanoises`` only reads the noise levels).

    Returns:
        ``(nchannels, N)`` ``float64`` array of correlated TD noise.
    """
    Nf_rfft = N // 2 + 1
    df = 1.0 / (N * dt)
    fd_settings = domains.FDSettings(N=Nf_rfft, df=df, force_backend="cpu")
    if orbits is None:
        orbits = lisa_models.DefaultOrbits()
    model = lisa_models.LISAModel(Soms_d ** 2, Sa_a ** 2, orbits, model_name)
    instrument = InstrumentNoise(
        tdi_generation=tdi_generation, model=model, fill_nans=0.0
    )
    sens = CompositeSensitivityMatrix(fd_settings, [instrument])
    return sens.draw_correlated_td_noise(dt, seed=seed)


def annual_amplitude_envelope(
    t_arr, *, amp: float, phase0: float, period: float = YRSID_SI
) -> np.ndarray:
    """Per-sample amplitude envelope ``1 + amp*cos(2*pi*t/period + phase0)``."""
    return 1.0 + amp * np.cos(2.0 * np.pi * np.asarray(t_arr) / period + phase0)


def annual_modulation_matrix(
    t_arr, *, amp: float, phase0: float, period: float = YRSID_SI
) -> np.ndarray:
    """``(nch, nch, Nt)`` isotropic-foreground modulation with an annual envelope.

    Standard isotropic per-element pattern (diag ``1``, off-diag ``-1/2``) times
    the *power-domain* annual envelope (the square of
    :func:`annual_amplitude_envelope`, since the modulation multiplies the
    covariance / power, not the amplitude).
    """
    t_arr = np.asarray(t_arr)
    base = np.array(
        [
            [1.0, -0.5, -0.5],
            [-0.5, 1.0, -0.5],
            [-0.5, -0.5, 1.0],
        ]
    )
    env = (
        annual_amplitude_envelope(t_arr, amp=amp, phase0=phase0, period=period) ** 2
    )
    return base[:, :, None] * env[None, None, :]


class AnnualModulatedGalacticForeground(GalacticForeground):
    """:class:`GalacticForeground` with an annual amplitude modulation pre-bound.

    The per-element modulation is :func:`annual_modulation_matrix` with ``amp`` /
    ``phase0`` / ``period`` bound at construction, so the covariance acquires a
    ``(1 + amp*cos(...))**2`` annual envelope. ``foreground_params`` are forwarded
    to ``stochastic_fn`` (default
    :class:`~lisatools.stochastic.FittedHyperbolicTangentGalacticForeground`, for
    which ``(Tobs,)`` is the expected parameter tuple).
    """

    def __init__(
        self,
        foreground_params: Sequence[float],
        *,
        amp: float,
        phase0: float,
        tdi_generation: int = 2,
        period: float = YRSID_SI,
        stochastic_fn=None,
    ):
        if stochastic_fn is None:
            stochastic_fn = FittedHyperbolicTangentGalacticForeground
        modulation = functools.partial(
            annual_modulation_matrix, amp=amp, phase0=phase0, period=period
        )
        super().__init__(
            foreground_params=foreground_params,
            modulation=modulation,
            tdi_generation=tdi_generation,
            stochastic_fn=stochastic_fn,
        )


def generate_foreground_td(
    N: int,
    dt: float,
    *,
    Tobs: float,
    foreground_params: Optional[Sequence[float]],
    tdi_generation: int,
    seed: Optional[int | np.random.Generator] = None,
    stochastic_fn=None,
    envelope: Optional[Callable[[np.ndarray], np.ndarray]] = None,
) -> np.ndarray:
    """Sample a ``(nchannels, N)`` TD galactic-foreground realization.

    Builds a stationary :class:`GalacticForeground` covariance on an rFFT
    :class:`~lisatools.domains.FDSettings` grid, draws a correlated TD
    realization via
    :meth:`CompositeSensitivityMatrix.draw_correlated_td_noise`, and (optionally)
    multiplies each channel by a per-sample amplitude-domain ``envelope(t)``
    (e.g. ``sqrt`` of :func:`annual_amplitude_envelope`) to make the realization
    non-stationary in the same way an annual-modulated model covariance is.

    Args:
        N: Number of TD samples.
        dt: Sample spacing in seconds.
        Tobs: Observation span; used as the default ``foreground_params`` tuple
            ``(Tobs,)`` when ``foreground_params`` is ``None``.
        foreground_params: Parameters for ``stochastic_fn``; ``None`` -> ``(Tobs,)``.
        tdi_generation: 1 or 2.
        seed: RNG seed / generator.
        stochastic_fn: Stochastic foreground model (default
            :class:`~lisatools.stochastic.FittedHyperbolicTangentGalacticForeground`).
        envelope: Optional callable ``t_arr -> (N,)`` amplitude-domain multiplier.

    Returns:
        ``(nchannels, N)`` ``float64`` array of correlated TD foreground.
    """
    if stochastic_fn is None:
        stochastic_fn = FittedHyperbolicTangentGalacticForeground
    Nf_rfft = N // 2 + 1
    df = 1.0 / (N * dt)
    fd_settings = domains.FDSettings(N=Nf_rfft, df=df, force_backend="cpu")
    fg_params = foreground_params if foreground_params is not None else (Tobs,)
    fg = GalacticForeground(
        foreground_params=fg_params,
        modulation=None,  # stationary base; the envelope is applied in TD below
        tdi_generation=tdi_generation,
        stochastic_fn=stochastic_fn,
    )
    sens = CompositeSensitivityMatrix(fd_settings, [fg])
    n_td = sens.draw_correlated_td_noise(dt, seed=seed)
    if envelope is not None:
        t_arr = np.arange(N) * dt  # caller adds any t0 separately
        n_td = n_td * np.asarray(envelope(t_arr))[None, :]
    return n_td


_TDI_CHAN_TO_GENERATION = {
    "XYZ": 2,
    "AET": 2,
    "XYZ2": 2,
    "AET2": 2,
    "XYZ1": 1,
    "AET1": 1,
}


def tdi_generation_from_channel(tdi_chan: str) -> int:
    """Map a TDI channel label to its TDI generation (1 or 2).

    ``"XYZ"/"AET"/"XYZ2"/"AET2" -> 2``, ``"XYZ1"/"AET1" -> 1``. Raises
    :class:`ValueError` on an unrecognised label.
    """
    try:
        return _TDI_CHAN_TO_GENERATION[tdi_chan]
    except KeyError:
        raise ValueError(
            f"TDI channel {tdi_chan!r} not recognised; expected one of "
            f"{sorted(_TDI_CHAN_TO_GENERATION)}."
        )


class CompositeSensitivityBackend:
    """Callable wrapper that produces :class:`CompositeSensitivityMatrix` instances
    parameterised by per-walker PSD (and optional galactic-foreground / SGWB)
    coordinates.

    The call signature mirrors :meth:`XYZSensitivityBackend.__call__` so the
    object can be slotted into ``GeneralSetup.sensitivity_backend`` without any
    changes in the global-fit run/move code. Each call returns a fresh
    :class:`CompositeSensitivityMatrix` that sums an :class:`InstrumentNoise`
    component (rebuilt with the walker's Soms_d / Sa_a) and optionally a
    :class:`GalacticForeground` component (when ``galfor_params`` is supplied),
    plus any extra stationary components passed at construction.

    Args:
        settings: Domain settings the matrix is evaluated on (FD, WDM, ...).
        tdi_generation: 1 (TDI 1.5) or 2 (TDI 2.0).
        model_name: Name to record on the constructed :class:`LISAModel`.
        instrument_fill_nans: ``fill_nans`` value forwarded to
            :class:`InstrumentNoise`. Defaults to ``0.0`` so the WDM fold of
            the FD ``f=0`` divergence doesn't leave NaNs in the matrix; the
            zeroed cells get filtered by :func:`noise_likelihood_term`'s
            ``detC`` mask downstream.
        galfor_stochastic_fn: Stochastic-model class used for the optional
            :class:`GalacticForeground` component (only used when the caller
            supplies ``galfor_params``).
        extra_components: Additional :class:`NoiseComponent` instances added
            to every constructed matrix — e.g. a stationary SGWB. These are
            held by reference so they're built once and reused.
    """

    def __init__(
        self,
        settings: DomainSettingsBase,
        *,
        tdi_generation: int = 2,
        model_name: str = "sangria",
        instrument_fill_nans: float = 0.0,
        galfor_stochastic_fn=HyperbolicTangentGalacticForeground,
        extra_components: Optional[Sequence[NoiseComponent]] = None,
    ):
        self.basis_settings = settings
        self.tdi_generation = tdi_generation
        self.model_name = model_name
        self.instrument_fill_nans = instrument_fill_nans
        self.galfor_stochastic_fn = galfor_stochastic_fn
        self.extra_components = list(extra_components) if extra_components else []
        # ``LISAModel.lisanoises`` only reads Soms_d / Sa_a — the orbits field
        # is just a carrier here, so one shared instance is fine.
        self._orbits = lisa_models.DefaultOrbits()

    def __call__(
        self,
        name: str,
        psd_params,
        galfor_params=None,
        transform_fn: Optional[TransformContainer] = None,
    ) -> CompositeSensitivityMatrix:
        """Build a per-walker :class:`CompositeSensitivityMatrix`.

        Args:
            name: Identifier (e.g. ``"walker_3"``) recorded on the LISAModel.
            psd_params: ``[Soms_d, Sa_a]`` in linear (square-root) units, matching
                the convention used by :class:`XYZSensitivityBackend`.
            galfor_params: Optional galactic-foreground parameters. When given,
                a :class:`GalacticForeground` component is added.
            transform_fn: Optional :class:`TransformContainer`. Applied to
                ``psd_params`` first if provided.

        Returns:
            A freshly built :class:`CompositeSensitivityMatrix`.
        """
        params = np.asarray(psd_params, dtype=float)
        if transform_fn is not None:
            params = transform_fn.both_transforms(
                params, copy=True, return_transpose=False
            )
            params = np.atleast_1d(np.asarray(params).squeeze())
        Soms_d = float(params[0])
        Sa_a = float(params[1])
        model = lisa_models.LISAModel(
            Soms_d ** 2, Sa_a ** 2, self._orbits, f"{self.model_name}:{name}"
        )
        components: list[NoiseComponent] = [
            InstrumentNoise(
                tdi_generation=self.tdi_generation,
                model=model,
                fill_nans=self.instrument_fill_nans,
            ),
        ]
        if galfor_params is not None:
            components.append(
                GalacticForeground(
                    foreground_params=np.asarray(galfor_params, dtype=float),
                    tdi_generation=self.tdi_generation,
                    stochastic_fn=self.galfor_stochastic_fn,
                )
            )
        components.extend(self.extra_components)
        _tmp = CompositeSensitivityMatrix(self.basis_settings, components)
        return _tmp

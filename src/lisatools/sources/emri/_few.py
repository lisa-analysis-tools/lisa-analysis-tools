"""Access to FastEMRIWaveforms (``few``), which is imported when an EMRI is first needed.

Everything in lisatools that is not an EMRI works without ``few``. The EMRI code reaches it only
through this module, for two reasons:

- *A clear message.* The EMRI code uses functions that are not in the released packages, so a
  missing ``few`` and a released one both end in an :class:`ImportError` that says what to install.
- *Random numbers.* Importing ``few`` can reseed NumPy's global random state (its
  ``few.trajectory.dopr853`` calls ``np.random.seed(5)``). In the middle of a run that would give
  every rank the same random numbers. :func:`import_few` puts the state back as it was.
"""

from __future__ import annotations

import importlib
import sys

import numpy as np

FEW_HELP = (
    "EMRI waveforms need FastEMRIWaveforms built from the branch 'gpu_backend' of "
    "https://github.com/BlackHolePerturbationToolkit/FastEMRIWaveforms (install.sh builds it). "
    "The released packages on PyPI and conda-forge do not work with lisatools yet. A global fit "
    "runs without it when it has no EMRI branch: fit.remove_branch(\"emri\")."
)


def import_few(name: str = "few"):
    """Import a module of ``few`` and leave NumPy's global random state unchanged.

    Args:
        name: Full module name, e.g. ``"few.utils.utility"``.

    Returns:
        types.ModuleType: The module.

    Raises:
        ImportError: ``few`` is missing or cannot be imported; the message says what to install.
    """
    module = sys.modules.get(name)
    if module is not None:
        return module
    state = np.random.get_state()
    try:
        return importlib.import_module(name)
    except ImportError as exc:
        raise ImportError(f"{name} could not be imported ({exc}). {FEW_HELP}") from exc
    finally:
        np.random.set_state(state)


def require_few() -> None:
    """Import the parts of ``few`` that the EMRI code uses, or say what to install.

    The stock fits call this at the start of the build when an EMRI branch is configured, so that
    a missing package stops the run there and not in the middle of the sampling.

    Raises:
        ImportError: ``few`` is missing, or is a build without the functions used here.
    """
    if not hasattr(import_few("few.utils.utility"), "get_polarization_angle"):
        version = getattr(import_few("few"), "__version__", "unknown")
        raise ImportError(f"The installed FastEMRIWaveforms {version} does not fit. {FEW_HELP}")
    import_few("few.waveform.waveform")

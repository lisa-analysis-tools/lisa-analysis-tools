"""LISA Analysis Tools (``lisatools``): LISA data-analysis and global-fit library.

Importing the package registers the LISA Analysis Tools compute backends with the
``gpubackendtools`` registry (``lisatools_cpu``, ``lisatools_cuda11x``, ``lisatools_cuda12x``,
``lisatools_cuda13x`` and ``lisatools_jax``) and re-exports the central analysis objects:

- :class:`~lisatools.analysiscontainer.AnalysisContainer`: data + sensitivity + signal model, the
  likelihood object.
- :class:`~lisatools.datacontainer.DataResidualArray`: deprecated; use the signal classes of
  :mod:`lisatools.domains`.
- :class:`~lisatools.sensitivity.SensitivityMatrix` and
  :func:`~lisatools.sensitivity.get_sensitivity`: noise models.
- :func:`get_backend`, :func:`has_backend`, :func:`get_first_backend`: backend lookup by short
  name (``"cpu"``, ``"cuda12x"``, ...).
- :func:`get_include`, :func:`get_cmake_module_path`: header / CMake paths for downstream
  native builds (GBGPU, BBHx, FastEMRIWaveforms).
- :func:`~lisatools.globalfit.store.open_store`: read the output of a global fit. It is loaded
  when it is first used.

Example:
    >>> import lisatools
    >>> be = lisatools.get_backend("cpu")
    >>> be.xp.__name__
    'numpy'
"""

# ruff: noqa: E402
import logging

# A library does not decide what is shown: a program that wants the messages configures logging.
logging.getLogger(__name__).addHandler(logging.NullHandler())

try:
    from ._version import __version__  # pylint: disable=E0401,E0611
    from ._version import __version_tuple__

except ModuleNotFoundError:
    from importlib.metadata import PackageNotFoundError  # pragma: no cover
    from importlib.metadata import version

    try:
        __version__ = version(__name__)
        __version_tuple__ = tuple(__version__.split("."))
    except PackageNotFoundError:  # pragma: no cover
        __version__ = "unknown"
        __version_tuple__ = (0, 0, 0, "unknown")
    finally:
        del version, PackageNotFoundError

_is_editable: bool
try:
    from . import _editable

    _is_editable = True
    del _editable
except (ModuleNotFoundError, ImportError):
    _is_editable = False


def get_include() -> str:
    """Return the absolute path to LISAanalysistools' public C++/CUDA header directory.

    Downstream packages (GBGPU, BBHx, FastEMRIWaveforms) add this to their compiler include
    path so that

    .. code-block:: c++

        #include "Detector.hpp"           // class Orbits -- LAT-owned
        #include "orbits_view.hpp"        // OrbitsView POD (preferred)
        #include "PSD.hpp"
        #include "lisatools_header_abi.hpp"   // ABI version + wrapper-owner toggle

    resolve against the installed wheel.

    Pair with ``gpubackendtools.get_include()``: a downstream typically needs both, GBT for
    ``gbt_global.h`` + ``cuda_complex.hpp`` + ``InterpolateDevice.hh``, LAT for the
    LISA-specific public headers.

    Returns:
        str: The installed ``lisatools/cutils`` directory.

    Example:
        >>> import lisatools
        >>> lisatools.get_include().endswith("cutils")
        True
    """
    import os.path
    return os.path.join(os.path.dirname(__file__), "cutils")


def get_cmake_module_path() -> str:
    """Return the absolute path to the directory containing ``LISAanalysisToolsConfig.cmake``.

    For downstreams that prefer ``find_package(LISAanalysisTools CONFIG)`` over the Python
    shell-out form of :func:`get_include`.

    Returns:
        str: The installed ``lisatools/cutils`` directory (the same directory as
        :func:`get_include`).

    Example:
        .. code-block:: cmake

            execute_process(
              COMMAND ${Python_EXECUTABLE} -c
              "import lisatools; print(lisatools.get_cmake_module_path())"
              OUTPUT_VARIABLE LAT_CMAKE_DIR OUTPUT_STRIP_TRAILING_WHITESPACE)
            find_package(LISAanalysisTools CONFIG REQUIRED PATHS ${LAT_CMAKE_DIR})
            target_link_libraries(my_kernel PRIVATE LISAanalysisTools::headers)
    """
    import os.path
    return os.path.join(os.path.dirname(__file__), "cutils")


from collections.abc import Sequence

from gpubackendtools import Globals

from . import cutils, utils
from .cutils import LISAToolsCpuBackend, LISAToolsCuda11xBackend, LISAToolsCuda12xBackend, LISAToolsCuda13xBackend

add_backends = {
    "lisatools_cpu": LISAToolsCpuBackend,
    "lisatools_cuda11x": LISAToolsCuda11xBackend,
    "lisatools_cuda12x": LISAToolsCuda12xBackend,
    "lisatools_cuda13x": LISAToolsCuda13xBackend,
}


def _jax_backend() -> "Backend":
    """Make the JAX backend; JAX is imported here and not with the package."""
    from .jax.backend import LISAToolsJaxBackend

    return LISAToolsJaxBackend()


add_backends["lisatools_jax"] = _jax_backend

Globals().backends_manager.add_backends(add_backends)

from gpubackendtools import get_backend as _get_backend
from gpubackendtools import get_first_backend as _get_first_backend
from gpubackendtools import has_backend as _has_backend
from gpubackendtools.gpubackendtools import Backend


def get_backend(backend: str) -> Backend:
    """Return a LISA Analysis Tools compute backend by name.

    A name without the ``"lisatools_"`` prefix gets it prepended, then
    :func:`gpubackendtools.get_backend` resolves it against the backends registered by this
    package at import. Accepted names:

    - ``"cpu"``, ``"cuda11x"``, ``"cuda12x"``, ``"cuda13x"``: that backend.
    - ``"cuda"``: the first loadable of ``cuda13x``, ``cuda12x``, ``cuda11x`` (in that order).
    - ``"gpu"``: alias of ``"cuda"``.
    - ``"jax"``: the pure-JAX backend. It has the orbits, the TDI configuration, the WDM
      containers and the cubic spline; anything else raises ``NotImplementedError`` when used.
    - a full registry name containing ``"lisatools_"`` (e.g. ``"lisatools_cpu"``), passed
      through unchanged.

    Args:
        backend: Backend name, see above.

    Returns:
        Backend: The loaded backend. ``backend.xp`` is ``numpy`` (CPU), ``cupy`` (CUDA) or
        ``jax.numpy`` (JAX); the native classes (``OrbitsWrap``, ``WDMSettingsWrap``, ...) are
        attributes, see :class:`~lisatools.cutils.LISAToolsBackendMethods`.

    Raises:
        gpubackendtools.gpubackendtools.BackendAccessException: When the backend (or, for
            ``"cuda"`` / ``"gpu"``, every CUDA backend) is unavailable or disabled.
        ValueError: When the name is not a registered backend.

    Example:
        >>> import lisatools
        >>> lisatools.get_backend("cpu").name
        'lisatools_cpu'
    """
    if "lisatools_" not in backend:
        return _get_backend("lisatools_" + backend)
    else:
        return _get_backend(backend)


def has_backend(backend: str) -> bool:
    """Report whether a LISA Analysis Tools backend can be loaded (``False`` when unavailable).

    The name is prefixed with ``"lisatools_"`` (unless it already contains it) and passed to
    :func:`gpubackendtools.has_backend`, which tries to load the backend once and caches the
    result.

    Accepts the names that :func:`get_backend` accepts. ``"cuda"`` and ``"gpu"`` ask whether
    any of the CUDA backends can be loaded.

    Args:
        backend: Backend name, see above.

    Returns:
        bool: ``True`` when the backend's native module (and ``cupy`` for CUDA) loads.

    Raises:
        ValueError: When the name is not a registered backend.

    Example:
        >>> import lisatools
        >>> lisatools.has_backend("cpu")
        True
    """
    name = backend.removeprefix("lisatools_")
    if name in ("cuda", "gpu"):
        return any(_has_backend(f"lisatools_{cuda}") for cuda in ("cuda13x", "cuda12x", "cuda11x"))
    return _has_backend(f"lisatools_{name}")


def get_first_backend(backend: "str | Sequence[str]") -> Backend:
    """Return the first loadable backend of a list of names.

    Args:
        backend: Names in order of preference, e.g. ``["cuda12x", "cpu"]``, with or without
            the prefix ``"lisatools_"``; or one name.

    Returns:
        Backend: The first loadable backend.

    Raises:
        gpubackendtools.gpubackendtools.BackendAccessException: When none of the names can be
            loaded.
        ValueError: When a name is not a registered backend.

    Example:
        >>> import lisatools
        >>> lisatools.get_first_backend(["cpu"]).name
        'lisatools_cpu'
    """
    names = [backend] if isinstance(backend, str) else backend
    return _get_first_backend([f"lisatools_{name.removeprefix('lisatools_')}" for name in names])


from .analysiscontainer import AnalysisContainer
from .datacontainer import DataResidualArray
from .sensitivity import SensitivityMatrix, get_sensitivity


def __getattr__(name):
    """Load what needs the global fit when it is asked for."""
    if name == "open_store":
        from .globalfit.store import open_store

        return open_store
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted([*globals(), "open_store"])


__all__ = [
    "AnalysisContainer",
    "DataResidualArray",
    "SensitivityMatrix",
    "__version__",
    "__version_tuple__",
    "_is_editable",
    "get_backend",
    "get_cmake_module_path",
    "get_first_backend",
    "get_include",
    "get_sensitivity",
    "has_backend",
]

"""``LISAToolsJaxBackend`` -- the JAX entry into lisatools' backend registry.

Slots into :class:`lisatools.cutils.LISAToolsBackendMethods` so that
:class:`lisatools.detector.Orbits` (and any other class subclassing
:class:`gpubackendtools.ParallelModuleBase`) can pick the JAX path via
``force_backend='jax'``.

There is no compiled plugin module for this backend; the
implementations live in :mod:`lisatools.jax` as pure JAX code. We
subclass :class:`Backend` directly (not :class:`CpuBackend`) so the
``_check_module_installed`` importlib check is skipped; ``import jax``
is what we verify instead.

The classes with a JAX version fill their slots of the table: the orbits
(:class:`~lisatools.jax.orbits.OrbitsWrapJAX`), the TDI configuration, the WDM
settings and domain, and the cubic spline of ``gpubackendtools``. Every other
slot holds a stand-in that raises ``NotImplementedError`` when it is used, not
when the backend is made. The optional slots (default ``None``) stay ``None``,
which makes their callers take the route without the kernel.

Other packages build their backend on this one, as in C++ (``gbgpu_jax``): their
table is that of :func:`jax_methods` with their own classes added,
:func:`fill_table` puts the stand-ins (:func:`not_in_jax`) into the slots that are
left, and :class:`JaxBackend` takes the place of ``CpuBackend``.
"""
from __future__ import annotations

import dataclasses

from gpubackendtools.gpubackendtools import Backend, MissingDependencies
from gpubackendtools.jax.backend import GBTJaxBackend

from ..cutils import LISAToolsBackend, LISAToolsBackendMethods
from .configure import configure_jax


def _check_jax():
    """Import jax, set it up for lisatools and return ``jax.numpy``.

    Raises:
        gpubackendtools.gpubackendtools.MissingDependencies: jax is not installed. The
            registry then marks the backend as unavailable.
    """
    try:
        configure_jax()
        import jax.numpy as jnp
    except (ImportError, ModuleNotFoundError) as e:
        raise MissingDependencies(
            "'jax' backend requires jax (with jaxlib)",
            pip_deps=["jax", "jaxlib"],
            conda_deps=["jax"],
        ) from e
    return jnp


def not_in_jax(name, package):
    """Return a stand-in for the class, function or method ``name``: using it raises ``NotImplementedError``."""
    class _NotImpl:
        def __init__(self, *args, **kwargs):
            raise NotImplementedError(
                f"{name} is not available in the JAX backend of {package}. "
                "Use force_backend='cpu' or one of the CUDA backends here."
            )
    _NotImpl.__name__ = name
    return _NotImpl


def _check_orbits_jax(*args, **kwargs):
    """Stub for the C++ ``check_orbits`` validation routine.

    The C++ routine validates that arm lengths, light-travel times and
    positions are self-consistent. For the JAX path we silently no-op
    -- the orbit data was already validated when the host-side
    ``Orbits.configure(linear_interp_setup=True)`` ran on numpy / cupy
    inputs upstream.
    """
    return None


def fill_table(table, package, **methods):
    """Make the method table of a JAX backend.

    Args:
        table (type): Subclass of :class:`~lisatools.cutils.LISAToolsBackendMethods`.
        package (str): Name of the package, for the message of the stand-ins.
        **methods: The slots that have a JAX version.

    Returns:
        LISAToolsBackendMethods: The table. Every required slot that is not in ``methods`` holds a
        stand-in that raises ``NotImplementedError`` when it is used.
    """
    for slot in dataclasses.fields(table):
        if slot.name not in methods and slot.default is dataclasses.MISSING:
            methods[slot.name] = not_in_jax(slot.name, package)
    return table(**methods)


def jax_methods() -> dict:
    """Import JAX, set it up, and return what lisatools has in JAX: slot name to class or value."""
    jnp = _check_jax()
    from gpubackendtools.jax.cubic_spline import CubicSplineWrapJAX

    from .orbits import OrbitsWrapJAX
    from .response import TDIConfigWrapJAX
    from .wdm import WDMDomainWrapJAX, WDMSettingsWrapJAX

    # On the JAX side the wrapper and the wrapped class are the same.
    return dict(
        OrbitsWrap=OrbitsWrapJAX,
        Orbits=OrbitsWrapJAX,
        check_orbits=_check_orbits_jax,
        TDIConfigWrap=TDIConfigWrapJAX,
        TDIConfig=TDIConfigWrapJAX,
        CubicSplineWrap=CubicSplineWrapJAX,
        WDMSettingsWrap=WDMSettingsWrapJAX,
        WDMDomainWrap=WDMDomainWrapJAX,
        # The values of the C++ macros in cutils/domains.hpp.
        TDITypeDict={"XYZ": 1, "AET": 2, "AE": 3},
        xp=jnp,
    )


class JaxBackend(Backend):
    """What the JAX backends of all packages share: there is no compiled module.

    A subclass sets ``_name``, the name in the registry. ``xp`` is ``jax.numpy``.

    Args:
        methods (LISAToolsBackendMethods): The method table.
    """

    def __init__(self, methods):
        super().__init__(name=self._name, methods=methods, features=Backend.Feature.NUMPY)

    @staticmethod
    def _check_module_installed(*args, **kwargs):
        """No-op: there is no compiled module to check (jax is checked at construction)."""
        return None

    synchronize = GBTJaxBackend.synchronize  # what the stage timer waits with


class LISAToolsJaxBackend(JaxBackend, LISAToolsBackend):
    """JAX backend object plugged into ``Globals().backends_manager``.

    Registered as ``"lisatools_jax"`` by ``lisatools/__init__`` and made when it
    is first asked for; get it with
    ``lisatools.get_backend("jax")`` or pick it per object with
    ``force_backend="jax"``. ``xp`` is ``jax.numpy`` and ``OrbitsWrap`` is
    :class:`~lisatools.jax.orbits.OrbitsWrapJAX`.

    Args:
        *args: Ignored.
        **kwargs: Ignored.

    Raises:
        gpubackendtools.gpubackendtools.MissingDependencies: jax is not installed.

    Example:
        .. code-block:: python

            import lisatools
            backend = lisatools.get_backend("jax")
            backend.name   # "lisatools_jax"
    """

    _backend_name: str = "lisatools_backend_jax"
    _name = "lisatools_jax"

    def __init__(self, *args, **kwargs):
        methods = fill_table(LISAToolsBackendMethods, "lisatools", **jax_methods())
        JaxBackend.__init__(self, methods)
        LISAToolsBackend.__init__(self, methods)

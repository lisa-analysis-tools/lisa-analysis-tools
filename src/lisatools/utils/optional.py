"""Import a package that lisatools does not install by default, with a useful error."""

from __future__ import annotations

import importlib


def optional_import(name: str, extra: str):
    """Import an optional package, or say how to install it.

    Args:
        name: Module name, e.g. ``"astropy.coordinates"``.
        extra: The extra of ``lisaanalysistools`` that installs the package.

    Returns:
        types.ModuleType: The module.

    Raises:
        ImportError: The module cannot be imported.

    Example:
        >>> from lisatools.utils.optional import optional_import
        >>> optional_import("json", "globalfit").loads("[1]")
        [1]
    """
    try:
        return importlib.import_module(name)
    except ImportError as exc:
        raise ImportError(
            f"{name} is needed here and could not be imported ({exc}). "
            f'Install it with: pip install "lisaanalysistools[{extra}]"'
        ) from exc

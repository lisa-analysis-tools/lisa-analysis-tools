"""Transforms from sampled to physical parameters that a store can name.

A run stores the parameters it samples. The way to the physical ones is Python code
(:class:`~eryn.utils.TransformContainer`), which a file cannot hold. So the functions that build
the stock transforms have a name, and the store records that name with the arguments of the call
(:mod:`lisatools.globalfit.run_record`).
:func:`lisatools.open_store` calls the same function again. Only functions named here are ever
called: nothing in a file can name other code.

Example:
    >>> import pickle
    >>> from lisatools.globalfit.named_transforms import build_transform, transform_record
    >>> name, arguments = transform_record(build_transform("mbh", {}))
    >>> name, arguments
    ('mbh', {})
    >>> build_transform(name, arguments).physical_names[:2]
    ['m1', 'm2']
"""

from __future__ import annotations

import functools
import importlib
import inspect

import numpy as np

#: ``{name: function that builds the transform}``, filled by :func:`named_transform`.
BUILDERS: dict = {}

#: The modules with the stock functions, imported when one of them is asked for.
_STOCK_MODULES = ("lisatools.globalfit.stock.erebor.transforms",
                  "lisatools.globalfit.stock.erebor.noise")


#: ``{branch: {parameter: unit}}`` of stock branches without a transform, or with a store that holds
#: numbers or plot labels instead of names.
_PARAMETERS = {
    "psd": {"Soms_d": "m/sqrt(Hz)", "Sa_a": "m/s^2/sqrt(Hz)"},
    "galfor": {"amp": "", "fk": "Hz", "alpha": "", "f_1": "Hz", "f_2": "Hz"},
    "sgwb": {"log10_A": "", "alpha": ""},
    "vgb": {"dist": "kpc", "phi0": "rad", "cos_iota": "", "psi": "rad", "Mc": "solar mass",
            "fdot_astro_ratio": ""},
}


def named_transform(name: str, physical_names: dict | None = None, *,
                    sampled_units: dict | None = None, physical_units: dict | None = None):
    """Decorator that gives a function building a transform the name ``name``.

    The arguments of the function must be numbers, texts, arrays, or lists and dicts of them.

    Args:
        name: The name that goes into the store.
        physical_names: ``{name in the output basis: name of the physical parameter}`` where the
            two differ. The stock output bases keep some names of the sampling basis, such as
            ``cos_iota`` for a column that holds the inclination.
        sampled_units: ``{sampled parameter: unit}``; leave out what has none.
        physical_units: The same for the physical parameters.

    Returns:
        Callable: The decorator. The built transform has four more attributes, ``built_by``
        (the name and the arguments), ``physical_names`` (one name per output column),
        ``sampled_units`` and ``physical_units`` (one text per column, ``""`` for no unit).

    Example:
        .. code-block:: python

            @named_transform("line")
            def make_line_transform():
                return TransformContainer(["log10_amp"], ["amp"], {"amp": ten_to_the_x},
                                          key_map={"log10_amp": "amp"})
    """
    renamed = physical_names or {}

    def decorate(build):
        signature = inspect.signature(build)

        @functools.wraps(build)
        def wrapper(*args, **kwargs):
            transform = build(*args, **kwargs)
            transform.built_by = (name, dict(signature.bind(*args, **kwargs).arguments))
            transform.physical_names = [renamed.get(key, key) for key in transform.output_basis]
            transform.sampled_units = [(sampled_units or {}).get(key, "")
                                       for key in transform.input_basis]
            transform.physical_units = [(physical_units or {}).get(key, "")
                                        for key in transform.physical_names]
            return transform

        BUILDERS[name] = wrapper
        return wrapper

    return decorate


def _plain(value):
    """``value`` with NumPy arrays and scalars turned into lists and numbers, for JSON."""
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, (np.ndarray, np.generic)):
        return value.tolist()
    return value


def transform_record(transform) -> tuple[str, dict]:
    """What a store writes about a transform.

    Args:
        transform (TransformContainer | None): A branch's transform.

    Returns:
        tuple[str, dict]: Its name and arguments; the name is ``"none"`` when there is no
        transform and ``""`` when it was built by a function without a name.
    """
    if transform is None:
        return "none", {}
    name, arguments = getattr(transform, "built_by", ("", {}))
    return name, _plain(arguments)


def build_transform(name: str, arguments: dict):
    """Build the transform that :func:`transform_record` described.

    Args:
        name: The recorded name.
        arguments: The recorded arguments.

    Returns:
        TransformContainer | None: The transform, or ``None`` for the name ``"none"``.

    Raises:
        KeyError: No function has this name.
    """
    if name == "none":
        return None
    if name not in BUILDERS:
        for module in _STOCK_MODULES:
            importlib.import_module(module)
    return BUILDERS[name](**arguments)


def parameter_names(branch: str, stored, transform, ndim: int) -> tuple[list, list]:
    """The name and the unit of each sampled parameter.

    Args:
        branch: The name of the branch.
        stored: What the store has as names (``key_order``); some are numbers or plot labels.
        transform (TransformContainer | None): The transform of the branch.
        ndim: How many parameters there are.

    Returns:
        tuple[list, list]: Names and units; the unit is ``""`` where there is none, or none known.
    """
    if transform is not None:
        names = [str(name) for name in transform.input_basis]
        return names, list(getattr(transform, "sampled_units", [""] * len(names)))
    if all(isinstance(name, str) and "$" not in name for name in stored) and len(stored) == ndim:
        cosines = {"qS": "cosqS", "qK": "cosqK"} if branch == "emri" else {}
        names = [cosines.get(name, str(name)) for name in stored]
    elif len(_PARAMETERS.get(branch, ())) == ndim:
        names = list(_PARAMETERS[branch])
    else:
        names = [f"parameter_{i}" for i in range(ndim)]
    return names, [_PARAMETERS.get(branch, {}).get(name, "") for name in names]

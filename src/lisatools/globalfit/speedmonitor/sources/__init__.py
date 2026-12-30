"""Per-source benchmarks, imported lazily (``--sources emri`` never imports bbhx or phentax).

``SOURCES`` maps a source name to ``"module:Class"``; :func:`get_source` imports
it. A new source is one module here plus one line below.
"""

from __future__ import annotations

import importlib

__all__ = ["SOURCES", "get_source", "source_names"]

SOURCES = {
    "emri": "lisatools.globalfit.speedmonitor.sources.emri:EMRIBench",
    "mbh": "lisatools.globalfit.speedmonitor.sources.mbh:MBHBench",
    "sobbh": "lisatools.globalfit.speedmonitor.sources.sobbh:SOBBHBench",
}


def source_names() -> list:
    return list(SOURCES)


def get_source(name: str):
    """The :class:`~.base.SourceBench` subclass registered as ``name``.

    The knob blocks live in the same modules; importing one imports only
    light dependencies at module level (numpy), heavy ones inside methods.
    """
    try:
        mod, cls = SOURCES[name].split(":")
    except KeyError:
        raise KeyError(f"unknown source {name!r}: choose from {sorted(SOURCES)}") from None
    return getattr(importlib.import_module(mod), cls)

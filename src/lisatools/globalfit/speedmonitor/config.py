"""Knobs of the speed / accuracy monitor: plain dataclasses, one field per option.

Every field is declared with :func:`knob` and becomes a command-line flag of
``python -m lisatools.globalfit.speedmonitor run``: a field of
:class:`CommonConfig` as ``--<field>``, a field of a source block as
``--<source>-<field>`` (``--emri-chunks 1,2,4``, ``--sobbh-rows 8,32``,
``--mbh-batch-sizes 1,8,16``). Underscores become dashes; a sequence field takes
a comma (or space) separated list; a boolean field takes ``--x`` / ``--no-x``.

Resolution order, per field: explicit value (Python kwarg or flag) > the
selected preset (``CommonConfig.preset``; each source block declares its own
``PRESETS``) > the field default. The few defaults that the original scripts
read from the environment (``SOBBH_LOOKUP_TABLE_PATH``, ``MOJITO_LIGHT_PATH``)
are read the same way and say so in their help.
"""

from __future__ import annotations

import argparse
import dataclasses
import re
import time
from dataclasses import MISSING, dataclass, field, fields
from typing import Any, Mapping, Optional

__all__ = [
    "knob",
    "CommonConfig",
    "SourceConfig",
    "add_knob_arguments",
    "config_from_namespace",
    "resolve_config",
    "config_dict",
    "parse_knob_value",
]

_TYPES = {"int": int, "float": float, "str": str, "bool": bool}


def knob(default: Any, help: str, *, type: str = "str", seq: bool = False,
         choices: Optional[tuple] = None):
    """A documented dataclass field.

    ``type`` is the element type (``"int" | "float" | "str" | "bool"``); ``seq``
    marks a tuple of them (a comma list on the command line, ``""`` = empty).
    ``choices`` restricts every element.
    """
    if type not in _TYPES:
        raise ValueError(f"knob type {type!r}: choose one of {sorted(_TYPES)}")
    return field(default=default,
                 metadata=dict(help=help, type=type, seq=seq, choices=choices))


def parse_knob_value(f: dataclasses.Field, text: Any):
    """``text`` (a string from the command line, or an already-typed value) -> the
    field's value. Sequences split on commas and whitespace."""
    md = f.metadata
    conv = _TYPES[md["type"]]

    def one(v):
        if md["type"] == "bool" and isinstance(v, str):
            low = v.strip().lower()
            if low in ("1", "true", "yes", "on"):
                return True
            if low in ("0", "false", "no", "off"):
                return False
            raise ValueError(f"{f.name}: {v!r} is not a boolean")
        out = conv(v)
        if md["choices"] is not None and out not in md["choices"]:
            raise ValueError(f"{f.name}: {out!r} not in {md['choices']}")
        return out

    if text is None:
        return None
    if md["seq"]:
        if isinstance(text, str):
            parts = [p for p in re.split(r"[,\s]+", text.strip()) if p]
        else:
            parts = list(text)
        return tuple(one(p) for p in parts)
    if isinstance(text, str) and md["type"] != "str" and text.strip().lower() in ("none", ""):
        return None
    return one(text)


@dataclass
class SourceConfig:
    """Base of the per-source knob blocks.

    ``days`` (empty = :attr:`CommonConfig.days`) and ``reps`` (``0`` =
    :attr:`CommonConfig.reps`) exist on every source so one source can be swept
    on its own durations; the rest is source-specific.
    """

    #: preset name -> {field: value}; applied under explicit values
    PRESETS = {}

    days: tuple = knob((), "durations [days] for this source (empty: the common --days)",
                       type="float", seq=True)
    reps: int = knob(0, "timed repetitions (0: the common --reps)", type="int")


@dataclass
class CommonConfig:
    """Options shared by every source."""

    sources: tuple = knob(("emri", "mbh", "sobbh"), "sources to run, in order",
                          seq=True, choices=("emri", "mbh", "sobbh"))
    preset: str = knob("production",
                       "'production' (the scripts' cluster defaults: 6/12/24-month grids on one "
                       "GPU) or 'laptop' (each source's CPU smoke: tiny grids, a few minutes)",
                       choices=("production", "laptop"))
    backend: str = knob("auto", "cpu / cuda12x / cuda13x / auto (the first CUDA backend, else cpu)")
    days: tuple = knob((180.0, 360.0, 720.0), "durations [days] (production convention 15552000 s per 6 months; one-hour WDM layers)",
                       type="float", seq=True)
    reps: int = knob(3, "timed repetitions per measurement (median / mean as each source states)",
                     type="int")
    speed: bool = knob(True, "run the speed steps", type="bool")
    accuracy: bool = knob(True, "run the accuracy steps", type="bool")
    data: bool = knob(True, "run the mojito-data steps (sources that have one; they skip "
                            "themselves when no L1 brick is found)", type="bool")
    out_dir: str = knob("", "results directory (default speed_monitor_<date>_<time>)")
    tag: str = knob("", "free-form label stamped on every record and on the page")
    page: bool = knob(True, "write the HTML page when the run ends", type="bool")
    baseline: str = knob("", "a previous results directory: the page compares against it")
    strict: bool = knob(False, "exit 3 when a gating check fails or a step errors", type="bool")
    mem_cap_gb: float = knob(0.0, "host RSS watchdog: hard exit 42 above this peak (0: off)",
                             type="float")
    sample_ms: float = knob(20.0, "device-memory sampler period [ms] (GPU)", type="float")
    git_snapshot: bool = knob(True, "record `git stash create` of the lisatools checkout",
                              type="bool")
    waveforms: bool = knob(True, "store compact waveform snapshots (reference vs new) for the page",
                           type="bool")

    def resolved_out_dir(self) -> str:
        return self.out_dir or time.strftime("speed_monitor_%Y%m%d_%H%M")


def _flag(prefix: str, name: str) -> str:
    return "--" + (f"{prefix}-" if prefix else "") + name.replace("_", "-")


def _dest(prefix: str, name: str) -> str:
    return (f"{prefix}__" if prefix else "") + name


def _fmt_default(v) -> str:
    if isinstance(v, tuple):
        return ",".join(f"{x:g}" if isinstance(x, float) else str(x) for x in v) or '""'
    if isinstance(v, str):
        return repr(v)
    return str(v)


def add_knob_arguments(parser: argparse.ArgumentParser, cls: type, prefix: str = "",
                       title: Optional[str] = None) -> None:
    """One flag per knob of ``cls`` (every flag defaults to ``None`` = not given)."""
    group = parser.add_argument_group(title or (prefix or "common"),
                                      (cls.__doc__ or "").strip().split("\n\n")[0])
    for f in fields(cls):
        md = f.metadata
        if "help" not in md:
            continue
        default = f.default if f.default is not MISSING else None
        hlp = f"{md['help']} [default: {_fmt_default(default)}]"
        if md["choices"]:
            hlp += f" {{{', '.join(map(str, md['choices']))}}}"
        if md["type"] == "bool" and not md["seq"]:
            group.add_argument(_flag(prefix, f.name), dest=_dest(prefix, f.name), default=None,
                               action=argparse.BooleanOptionalAction, help=hlp)
        else:
            group.add_argument(_flag(prefix, f.name), dest=_dest(prefix, f.name), default=None,
                               metavar="LIST" if md["seq"] else md["type"].upper(), help=hlp)


def resolve_config(cls: type, explicit: Mapping[str, Any], preset: str = "production"):
    """``cls`` from ``explicit`` values (strings or typed) over ``cls.PRESETS[preset]``."""
    names = {f.name: f for f in fields(cls)}
    unknown = set(explicit) - set(names)
    if unknown:
        raise TypeError(f"{cls.__name__}: unknown knob(s) {sorted(unknown)}")
    values = {}
    for k, v in dict(getattr(cls, "PRESETS", {}).get(preset, {})).items():
        values[k] = parse_knob_value(names[k], v)
    for k, v in explicit.items():
        if v is not None:
            values[k] = parse_knob_value(names[k], v)
    return cls(**values)


def config_from_namespace(cls: type, ns: argparse.Namespace, prefix: str = "",
                          preset: str = "production"):
    """The knob block ``cls`` from parsed flags (see :func:`add_knob_arguments`)."""
    explicit = {}
    for f in fields(cls):
        if "help" not in f.metadata:
            continue
        v = getattr(ns, _dest(prefix, f.name), None)
        if v is not None:
            explicit[f.name] = v
    return resolve_config(cls, explicit, preset)


def config_dict(cfg) -> dict:
    """JSON-ready dict of a knob block (tuples -> lists)."""
    out = {}
    for f in fields(cfg):
        v = getattr(cfg, f.name)
        out[f.name] = list(v) if isinstance(v, tuple) else v
    return out

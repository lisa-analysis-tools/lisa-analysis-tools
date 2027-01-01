"""What a run writes about itself into its store.

:func:`write_run` is called once each time a run starts, after the checks that allow it to go on.
The parts that describe the whole chain (``data``, ``noise``, ``branches``) are written when the
store does not have them, which also completes the store of an earlier version. One session is
added at every start. Nothing that is there is changed.

The layout is described in :mod:`lisatools.globalfit.store_record`, which writes and reads each
part, and in the text ``record/README`` of every store.
"""

from __future__ import annotations

import dataclasses
import datetime
import functools
import hashlib
import importlib.metadata
import inspect
import json
import logging
import os
import pathlib
import platform
import re
import subprocess
import sys

import h5py
import numpy as np

from ..sampling.gb_two_groups import two_group_prior
from ..utils.stagetimer import get_mode
from .named_transforms import parameter_names, transform_record
from .store_record import (
    MUST_MATCH,
    RECORD,
    SECONDS,
    differences,
    fingerprint,
    is_complete,
    link_record,
    read_record,
    records,
    share_record,
    write_record,
)

logger = logging.getLogger(__name__)

README = """\
What this group says about the run. The samples are outside it, in chain, inds, log_like and
sub_backend.

data/                 the grid of the analysis and the data that were analysed (not the data)
noise/                the noise model and the tables that it needs
branches/NAME/        the parameters of a branch: names, units, priors, how they become physical ones
sessions/000, 001 ..  one for each start of the run: its first row, versions of the code, settings,
                      environment, ranks and devices, and what changed since the start before it
seconds/              how long each move took, for each row; only if the run measured it

The hot temperatures of a large branch may be kept only for every so many-th row and the latest: then
hot_rows/BRANCH (outside this group) says which. sessions/... has the number that was in force.

A row of samples was made by the last session whose first_row is not above it. Every part has a
description, a fingerprint, and says whether it must match when the run is continued.

In Python:         run = lisatools.open_store(FILE); print(run.record())
On a command line: lisatools_store FILE
"""

#: The packages whose version is recorded when they are loaded. The first ones are ours, and may
#: be used from a checkout, so their commit is recorded as well.
OWN_PACKAGES = ("lisatools", "eryn", "gbgpu", "bbhx", "few", "gpubackendtools", "phentax",
                "fastlisaresponse", "mojito")
OTHER_PACKAGES = ("lisaconstants", "lisaorbits", "numpy", "scipy", "h5py", "cupy", "jax",
                  "mpi4py", "pandas")

#: Environment variables of other programs that change how a run computes.
_OTHER_VARIABLES = ("OMP_", "MKL_", "OPENBLAS_", "VECLIB_", "CUDA_", "CUPY_", "JAX_", "XLA_",
                    "HDF5_", "FEW_", "GBT_")
_SECRET = {"KEY", "TOKEN", "SECRET", "PASSWORD", "PASSWD", "CREDENTIAL", "CREDENTIALS", "AUTH"}

#: Settings of a branch that say how its templates are computed.
_WAVEFORM = re.compile(r"(initialize_kwargs|waveform|likelihood|lookup|tdi_|use_tdi|t0$)")
#: The rms of two data sets that differs by less counts as the same. A Fourier transform in single
#: precision changes it by 4e-8, the same filter in another form by 4e-13; one more source with a
#: signal-to-noise ratio of 8 by 2e-5.
SAME_RMS = 1e-6
#: The log-likelihood of a stored row that differs by less when a run is continued counts as the same.
#: With the same data and templates, rounding and the small errors of the moves stay below this.
SAME_LOG_LIKE = 1.0
#: Files up to this size get a fingerprint in the list of all files.
_HASHED = 200e6


# ----------------------------------------------------------------------
# One start of a run
# ----------------------------------------------------------------------


def write_run(backend, run, noise_identity=None, seed=None):
    """Write what the store does not say yet, and add a session.

    Call it after the checks of a resume: it does not compare anything itself. What cannot be found
    out, or cannot be read any more, is left out with a warning: it is no reason to stop a run.

    Args:
        backend (GFHDFBackend): The open store of the run.
        run (GlobalFitSetup): The built fit.
        noise_identity (dict | None): The noise-model identity, already compared with the stored one.
        seed (int | None): The number that the random numbers of all ranks start from.
    """
    from .hdfbackend import _read_domain_settings

    general, branches = run.general_info, dict(run.source_info)
    first_row = int(backend.iteration)
    with backend.open("a") as file:
        group = file[backend.name]
        old = first_row > 0 and not _sessions(group)
        changes = []

        def write(path, content, *args, **kwargs):
            """Write a part that is not there, and note how one that is there differs."""
            if content is None:
                return
            stored = _attempt(path, read_record, group, path)
            if stored is not None:
                changes.extend(differences(stored, content, path))
            elif not is_complete(group, path):
                write_record(group, path, content, *args, **kwargs)

        write("README", README, "What is where")
        if old:
            # The rows were made on the grid that the older version recorded.
            write_grid(group, _read_domain_settings(group), write)
        write_grid(group, general.domain_settings, write)
        write("data/source", _attempt("data/source", _data_source, general),
              "The data that were analysed: enough to recognise them, and no data",
              units={"start": "s", "cadence": "s", "duration": "s"}, axes={"rms": "channel"})
        write("data/orbits", _attempt("data/orbits", _orbits, general, group),
              "Which orbits were used: about their file, no positions",
              units={"start": "s", "end": "s", "step": "s", "t0": "s", "armlength": "m"})
        _write_noise(group, write, general, branches, noise_identity)
        for name in backend.branch_names:
            _write_branch(group, write, str(name), branches.get(str(name)), backend)
        _add_session(group, run, first_row, seed, changes, old)


def _attempt(what, function, *args):
    """``function(*args)``, or ``None`` with a warning."""
    try:
        return function(*args)
    except Exception as exc:  # noqa: BLE001 -- see write_run
        logger.warning("The record of the run is without %s: %s: %s", what, type(exc).__name__, exc)
        return None


def _data_source(general):
    """Start, cadence, duration and rms of the data, and the names, without folders, of their files."""
    data = getattr(general, "input_data_residual_array", None)
    if data is None:
        return None
    array = data.arr.get() if hasattr(data.arr, "get") else np.asarray(data.arr)
    names = [f"{key}: {os.path.basename(text.rstrip(os.sep))}"
             for key, text in _texts(_describe(general.processor_init_kwargs or {}))
             if os.sep in text]
    return {
        "loaded_by": type(general.data_processor).__name__, "files": names or None,
        "start": float(general.data_t0), "cadence": float(general.data_dt),
        "duration": float(general.Tobs),
        "rms": np.array([np.sqrt(np.vdot(channel, channel).real / channel.size)
                         for channel in array]),
        "fingerprint_on_the_grid": fingerprint(array)}


def check_data(backend, general):
    """Stop a run that would continue a store with other data, or on another grid.

    The start, the cadence and the duration of the data must be equal, the rms of each channel up to
    :data:`SAME_RMS`, and so must the numbers that make the grid. A store without a record of its
    data is not checked for them; its noise-model identity has their start.

    Args:
        backend (GFHDFBackend): The store.
        general (GeneralSetup): The general settings of the run. With ``on_other_data="warn"`` it
            continues with a warning.

    Raises:
        ValueError: The data or the grid are others, and ``general.on_other_data`` is ``"refuse"``.
    """
    found = []
    grid = backend.read_domain_settings()
    if grid is not None and general.domain_settings is not None:
        old, new = _grid(grid), _grid(general.domain_settings)
        for part in (lambda content: content, lambda content: content["kwargs"]):
            # Not t0: the parts of a fit set it on the grid while they are built, to 0 or to the start
            # of the data, so it depends on which parts there are. The start is compared below.
            # A limit that only one of the two grids has counts as a difference.
            before, after = ({key: value for key, value in part(content).items() if np.ndim(value) == 0
                              and not isinstance(value, dict) and key != "t0"} for content in (old, new))
            found += [f"{key} {before.get(key)} -> {after.get(key)}" for key in {**before, **after}
                      if not _same(before.get(key), after.get(key), 1e-9)]
    old, new = backend.read_record("data/source"), _data_source(general)
    if old and new:
        found += [f"{key} {old[key]} -> {new[key]}" for key in ("start", "cadence", "duration")
                  if not _same(old[key], new[key], 1e-9)]
        if not _same(old["rms"], new["rms"], SAME_RMS):
            found.append(f"rms of the channels {old['rms']} -> {new['rms']}")
    if not found:
        return
    message = (f"{backend.filename} was made with other data or on another grid: "
               f"{'; '.join(found)} (stored -> now).")
    if getattr(general, "on_other_data", "refuse") == "warn":
        logger.warning("%s The run continues because on_other_data is 'warn'.", message)
        return
    raise ValueError(
        f"Cannot resume: {message} Its samples and new ones would not belong to one posterior. Use "
        "a new store, or restore the data. If you are sure, set general.on_other_data='warn' "
        "(ON_OTHER_DATA=warn).")


def check_log_like(backend, general, stored, now):
    """Compare the log-likelihood that a continued run begins with to the one in its store.

    A start makes the data and the templates anew and computes the log-likelihood of the last row with
    them. If anything in them is not as it was, it shows here. The largest difference is logged at every
    start, and as a warning when it is above :data:`SAME_LOG_LIKE`.

    The run stops only if the store has no record of its data (it is from an older version) and the
    data are synthetic: then lisatools made them, and it does not make the same ones in every version. In
    all other cases it goes on. The data were compared by :func:`check_data` or come from a file, and
    there are good reasons for a difference: templates that were made more accurate, or a source that a
    tool has moved in the store.

    To be called before :func:`write_run`, so that a refused start leaves the store as it was.

    Args:
        backend (GFHDFBackend): The store.
        general (GeneralSetup): The general settings of the run. With ``on_other_data="warn"`` it
            always goes on.
        stored (np.ndarray): The log-likelihood of each walker in the last row, ``(nwalkers,)``.
        now (np.ndarray): The same as this start computes it.

    Raises:
        ValueError: The data are synthetic, the store does not say which they were, and
            ``general.on_other_data`` is ``"refuse"``.
    """
    stored, now = (np.asarray(x, dtype=float) for x in (stored, now))
    with np.errstate(invalid="ignore"):
        change = np.nan_to_num(np.abs(now - stored), nan=np.inf)
    worst = int(np.argmax(change))
    found = (f"the log-likelihood of the last row is computed anew. The largest difference from the stored "
             f"one is {change[worst]:.3g}, for walker {worst}: {stored[worst]:.4f} -> {now[worst]:.4f}")
    if change[worst] <= SAME_LOG_LIKE:
        logger.info("%s: %s.", backend.filename, found)
        return
    found += (f" (stored -> now). Up to {SAME_LOG_LIKE:g} is normal. More means other data, other settings of "
              "the noise, templates that are computed in another way, or a store that a tool has changed.")
    if (getattr(general, "data_mode", None) == "synthetic" and backend.read_record("data/source") is None
            and getattr(general, "on_other_data", "refuse") != "warn"):
        raise ValueError(
            f"Cannot resume {backend.filename}: {found} This store is from a version that did not record "
            "its data, and synthetic data are not the same in every version. Use a new store, or finish the "
            "run with the version of lisatools that started it. If you are sure, set "
            "general.on_other_data='warn' (ON_OTHER_DATA=warn).")
    logger.warning("%s: %s The run goes on.", backend.filename, found)


def _same(old, new, tolerance):
    if isinstance(old, (int, float, np.ndarray)) and new is not None:
        return np.shape(old) == np.shape(new) and np.allclose(new, old, rtol=tolerance, atol=0)
    return old == new


def _orbits(general, group):
    """Which orbits the run used. Not the positions: those may belong to the data."""
    orbits = getattr(general, "orbits", None)
    if orbits is None:
        return None
    file, name = str(orbits.filename), os.path.basename(orbits.filename)
    size, ours = os.path.getsize(file), pathlib.Path(__file__).parents[1] / "orbit_files" / name
    stored = read_record(group, "data/orbits") or {"file": None, "bytes": None}
    known = (stored["file"], stored["bytes"]) == (name, size)       # not hashed at every start
    times = getattr(orbits, "sc_t_base", None)
    times = orbits.t_base if times is None else times
    return {
        "class": type(orbits).__name__, "file": name, "bytes": size,
        "sha256": stored["sha256"] if known else file_digest(file),
        "comes_with_lisatools": ours.is_file() and ours.samefile(file),
        "frame": orbits.frame, "start": float(times[0]), "end": float(times[-1]),
        "step": float(times[1] - times[0]), "t0": float(getattr(orbits, "t0", None) or 0.0),
        "armlength": float(orbits.armlength) if "EqualArm" in type(orbits).__name__ else None,
        "ltt_stride": getattr(orbits, "ltt_stride", None)}


def write_grid(group, settings, write=None):
    """Write the grid of the analysis, with its old name ``domain_settings`` as a link.

    Args:
        group (h5py.Group): The group of the run.
        settings (DomainSettingsBase): The grid.
        write: What writes; :func:`~lisatools.globalfit.store_record.write_record` if left out.
    """
    if settings is None:
        return
    (write or functools.partial(write_record, group))(
        "data/grid", _grid(settings), "The time-frequency grid of the analysis", must_match=True,
        units={"dt": "s", "df": "Hz"})
    link_old_name(group, "domain_settings", "data/grid")


def _grid(settings) -> dict:
    """The arguments that make the grid again, those by position also under their names."""
    content = {"class_name": type(settings).__name__,
               "args": dict(enumerate(map(_grid_value, settings.args))),
               "kwargs": {key: _grid_value(value) for key, value in settings.kwargs.items()
                          if value is not None and key != "force_backend"}}
    named = zip(inspect.signature(type(settings)).parameters, content["args"].values())
    return {**content, **{key: value for key, value in named if np.ndim(value) == 0}}


def _grid_value(value):
    if hasattr(value, "shape"):
        return np.asarray(value.get() if hasattr(value, "get") else value)
    return value if isinstance(value, (bool, int, float, str, np.generic)) else str(value)


def write_noise_model(group, identity, write=None):
    """Write the identity of the noise model, with its old name as a link. See :func:`write_grid`."""
    if identity:
        (write or functools.partial(write_record, group))(
            "noise/model", dict(identity),
            "What identifies the noise model, with the fingerprints of its tables", must_match=True)
        link_old_name(group, "noise_model_identity", "noise/model")


def link_old_name(group, name, path):
    """Let programs that read an older layout find the part ``path`` under ``name``."""
    if group.get(name, getlink=True) is None:
        group[name] = h5py.SoftLink(f"{group.name.rstrip('/')}/{RECORD}/{path}")


def _write_noise(group, write, general, branches, identity):
    from ..sensitivity import (
        UNEQUAL_ARM_LINKS,
        GalForTimeModulation,
        LinkDelayTable,
        UnequalArmInstrumentNoise,
    )

    write_noise_model(group, identity, write)
    settings = dict(getattr(general, "sensitivity_init_kwargs", None) or {})
    write("noise/settings", to_json(settings), "The arguments of the noise model, as JSON")
    fixed = getattr(general, "fixed_psd_kwargs", None) or {}
    levels = {name: fixed.get(f"{name}_params") for name in ("psd", "galfor", "sgwb")
              if name not in branches and fixed.get(f"{name}_params") is not None}
    if levels:
        write("noise/fixed_levels", {k: np.asarray(v, dtype=float) for k, v in levels.items()},
              "Physical noise parameters that were not sampled")

    delays = (settings.get("instrument_component_kwargs") or {}).get("ltts")
    if delays is not None and identity:
        grid = general.domain_settings
        used = np.asarray(UnequalArmInstrumentNoise(delays)._resolve_ltts(grid), dtype=float)
        start = float(getattr(delays, "data_t0", identity["data_t0"]))
        write("noise/light_travel_times", {
            "links": [str(link) for link in UNEQUAL_ARM_LINKS], "delays": used,
            "times": None if used.ndim == 1 else LinkDelayTable.slice_centres(grid) + start,
            "ltts_digest": identity["ltts_digest"]},
            "Light travel times of the six links, averaged over each time column of the grid",
            units={"delays": "s", "times": "s"},
            axes={"delays": "link" if used.ndim == 1 else "time, link", "times": "time"})
    modulation = settings.get("galfor_modulation")
    if isinstance(modulation, GalForTimeModulation):
        write("noise/foreground_modulation", {
            "file": os.path.basename(modulation.path), "t0": float(modulation.t0),
            "columns": ["t", "XX", "YY", "ZZ", "XY", "XZ", "YZ"],
            "table": np.asarray(modulation._table(), dtype=float)},
            "How the galactic foreground varies with time", units={"t0": "s"},
            axes={"table": "time, column"})
    write("noise/coarse_fiducial", getattr(general, "coarse_fiducial_params", None),
          "The noise parameters that the weights of the coarse likelihood were computed with")


def _write_branch(group, write, name, info, backend):
    def setting(key):
        return info.get(key) if isinstance(info, dict) else getattr(info, key, None)

    transform = setting("transform")
    transform_name, arguments = transform_record(transform)
    try:
        arguments = json.dumps(arguments)
    except (TypeError, ValueError) as exc:
        logger.warning("the store will not say how branch %r is transformed: %s", name, exc)
        transform_name, arguments = "", "{}"
    sub_backend = (backend.sub_backend or {}).get(name)
    where = f"branches/{name}"
    write(where, {"transform": transform_name,
                  "sub_backend": type(sub_backend).__name__ if sub_backend else ""},
          "How the samples are to be read: the class of the sub-store and the transform to physical "
          "parameters")
    write(f"{where}/transform_arguments", arguments, "The arguments of the transform, as JSON")

    stored = list(backend.key_order.get(name, []))
    names, units = parameter_names(name, stored, transform, int(backend.ndims[name]))
    write(f"{where}/parameters",
          _parameter_table(names, units, (setting("priors") or {}).get(name),
                           (setting("periodic") or {}).get(name)),
          "The sampled parameters, one row for each column of the chain")
    if transform is not None and hasattr(transform, "physical_names"):
        write(f"{where}/physical_parameters",
              [{"name": n, "unit": u} for n, u in
               zip(transform.physical_names, transform.physical_units)],
              "The parameters that the transform gives")
    waveform = {key: value for key, value in _fields(info).items()
                if _WAVEFORM.match(key) and value is not None and np.size(value)
                and not (isinstance(value, (dict, str)) and not value)}
    if waveform:
        write(f"{where}/waveform", to_json(waveform), "How the templates are computed, as JSON")
    if "band_edges" in group.get(f"sub_backend/{name}", ()):
        link_record(group, f"{where}/band_edges", f"sub_backend/{name}/band_edges")
    groups = two_group_prior((setting("priors") or {}).get(name))
    if groups is not None:
        write(f"{where}/two_group_prior", groups.record(),
              "The numbers of the prior on frequency, chirp mass and frequency-derivative ratio",
              must_match=True)
    if setting("table_record"):
        write_binaries(group, name, setting("table_record"), setting("fixed_params"), write)


def write_binaries(group, branch, table, fixed_params, write=None):
    """Write which binaries the leaves of a branch are. See :func:`write_grid`.

    Their frequency and position are fixed, so the samples mean nothing without them. A resume
    compares them (:func:`lisatools.globalfit.run.check_store_vgb_table`).

    Args:
        group (h5py.Group): The group of the run.
        branch: The name of the branch.
        table: ``{"source", "names"}`` (``VGBSettings.table_record``).
        fixed_params: One row per leaf: f0 (mHz), right ascension, sine of the declination and, in
            one basis, the chirp mass.
        write: What writes, as in :func:`write_grid`.
    """
    (write or functools.partial(write_record, group))(
        f"branches/{branch}/binaries",
        {**table, "fixed_params": np.asarray(fixed_params, dtype=float)},
        "Which binary each leaf is, and the parameters of it that are not sampled",
        must_match=True, axes={"fixed_params": "leaf, fixed parameter"})


def _parameter_table(names, units, prior, periodic):
    rows = [{"name": name, "unit": unit, "prior": "", "low": np.nan, "high": np.nan,
             "period": np.nan} for name, unit in zip(names, units)]
    try:
        order = list(prior.key_order)
        for key, part in prior.priors_in.items():
            keys = key if isinstance(key, tuple) else (key,)
            for column in (order.index(k) if k in order else int(k) for k in keys):
                rows[column].update(_describe_prior(part, [
                    rows[order.index(k) if k in order else int(k)]["name"] for k in keys]))
        for key, period in (periodic or {}).items():
            rows[order.index(key) if key in order else int(key)]["period"] = float(period)
    except (AttributeError, IndexError, TypeError, ValueError) as exc:
        logger.debug("the prior is recorded by its class only: %s", exc)
        for row in rows:
            row["prior"] = row["prior"] or type(prior).__name__
    return rows


def _describe_prior(part, names):
    kind = {"UniformDistribution": "uniform", "LogUniform": "uniform",
            "LogUniformLinear": "uniform in the logarithm"}.get(
                type(part).__name__, type(part).__name__)
    if len(names) > 1:
        kind += f" of ({', '.join(names)})"
    ends = {"low": getattr(part, "minimum", None), "high": getattr(part, "maximum", None)}
    return {"prior": kind,
            **{key: float(end) for key, end in ends.items() if end is not None and np.size(end) == 1}}


# ----------------------------------------------------------------------
# Sessions
# ----------------------------------------------------------------------


def _add_session(group, run, first_row, seed, changes, old):
    before = _sessions(group)
    here = f"sessions/{len(before):03d}"
    earlier = f"sessions/{before[-1]}" if before else None
    if f"{RECORD}/{here}" in group:
        del group[f"{RECORD}/{here}"]       # of a start that was cut off
    settings, files = _attempt("settings", _settings, run) or (None, None)
    parts = {
        "settings": (settings, "Every setting of the fit, as JSON"),
        "versions": (_attempt("versions", versions),
                     "The packages, with the commit of those used from a checkout"),
        "environment": (_attempt("environment", environment, run.source_info),
                        "The environment variables that a fit reads"),
        "ranks": (_attempt("ranks", _ranks, run), "What each rank of the run did, and where"),
        "files": (files, "The files named in the settings and the environment"),
    }
    for name, (content, description) in parts.items():
        if not content:
            continue
        last = _attempt(name, read_record, group, f"{earlier}/{name}") if before else None
        if last is not None and fingerprint(last) == fingerprint(content):
            share_record(group, f"{here}/{name}", f"{earlier}/{name}")
            continue
        write_record(group, f"{here}/{name}", content, description)
        if last is not None:
            changes = changes + differences(
                *((_by_name(c) if name != "settings" else c) for c in (last, content)), name)
    if before:
        write_record(group, f"{here}/changes", "\n".join(changes) or "nothing",
                     "What differs from the session before, and from the parts above")
    general = run.general_info
    write_record(group, here, {
        "first_row": first_row,
        "started": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "fit": getattr(run, "option_name", "") or type(run).__name__,
        "walkers": int(general.nwalkers),
        "seed": seed if seed is not None else getattr(general, "random_seed", None),
        "hot_rows_every": int(getattr(general, "hot_rows_every", 1)),
        "stage_timing": get_mode(),
        "earlier_rows": f"rows 0 to {first_row - 1} were made by a version that is not known"
                        if old else None},
        "One start of the run")


def _sessions(group):
    """The names of the complete sessions, in order."""
    return [name for name in sorted(group.get(f"{RECORD}/sessions", ()))
            if is_complete(group, f"sessions/{name}")]


def _by_name(content):
    """Lines ``NAME=value`` or rows of a table as a dict, to compare them by their names."""
    if isinstance(content, str):
        return dict(line.split("=", 1) for line in content.splitlines())
    first = next(iter(content[0]))
    return {str(row[first]): ", ".join(str(v) for v in list(row.values())[1:] if v != "")
            for row in content}


def versions() -> list:
    """Name, version, commit and state of the checkout of Python and of each loaded package.

    Returns:
        list[dict]: ``modified`` is ``"yes"`` when tracked files of the checkout differ from the
        commit, ``"no"`` when not, and ``""`` for a package that is not used from a checkout.
    """
    rows = [{"package": "python", "version": platform.python_version(), "commit": "",
             "modified": ""},
            {"package": "HDF5", "version": h5py.version.hdf5_version, "commit": "", "modified": ""}]
    compiled = [name for name in sys.modules
                if "." not in name and name.split("_backend_")[0] in OWN_PACKAGES
                and "_backend_" in name]
    for name in (*OWN_PACKAGES, *sorted(compiled), *OTHER_PACKAGES):
        module = sys.modules.get(name)
        if module is None:
            continue
        version = str(getattr(module, "__version__", "") or _installed_version(name))
        commit, modified = _checkout(module) if name not in OTHER_PACKAGES else ("", "")
        if not commit and "+g" in version:
            commit = re.split(r"[.\s]", version.split("+g")[1])[0]
        rows.append({"package": name, "version": version, "commit": commit, "modified": modified})
    return rows


def _installed_version(module):
    for package in importlib.metadata.packages_distributions().get(module, ()):
        return importlib.metadata.version(package)
    return ""


def _checkout(module):
    """The commit of the git checkout that ``module`` is loaded from, and whether it is modified."""
    file = getattr(module, "__file__", None)
    if not file:
        return "", ""

    def git(*arguments):
        return subprocess.run(["git", "-C", os.path.dirname(os.path.abspath(file)), *arguments],
                              capture_output=True, text=True, timeout=20, check=True).stdout.strip()

    try:
        git("ls-files", "--error-unmatch", os.path.basename(file))  # or it is another repository
        return git("rev-parse", "HEAD"), "yes" if git("status", "--porcelain", "-uno") else "no"
    except (OSError, subprocess.SubprocessError):
        return "", ""


@functools.lru_cache(maxsize=1)
def _names_in_code() -> frozenset:
    """Every text in capitals in the code of lisatools: among them the variables that it reads."""
    pattern, names = re.compile(r"""["']([A-Z][A-Z0-9_]{2,})["']"""), set()
    for file in pathlib.Path(__file__).resolve().parents[1].rglob("*.py"):
        names.update(pattern.findall(file.read_text(errors="ignore")))
    return frozenset(names)


def environment(branches=()) -> str:
    """The variables that a fit reads, as lines ``NAME=value``.

    These are the names that occur in the code of lisatools, those that begin with the name of a
    branch (also when they are misspelled and nothing reads them), and a few that steer the
    libraries. The rest of the environment is private and is left out, and so is every name with a
    word such as ``TOKEN`` in it.
    """
    prefixes = (*(f"{str(name).upper()}_" for name in branches), "GF_", *_OTHER_VARIABLES)
    return "\n".join(
        f"{name}={value}".replace("\n", "\\n") for name, value in sorted(os.environ.items())
        if (name in _names_in_code() - {"TMPDIR"} or name.startswith(prefixes))
        and not _SECRET & set(name.split("_")))


def _ranks(run):
    layout, gpus = getattr(run, "rank_layout", None), list(run.general_info.gpus or [])
    if layout is None:
        return None
    names = _gpu_names(gpus)
    return [{"rank": int(rank), "role": place.role.value,
             "device": ", ".join(f"GPU {d} {names.get(d, '')}".strip() for d in place.devices)
             or "CPU", "walkers": f"{place.w0} to {place.w1 - 1}" if place.w1 > place.w0 else ""}
            for rank, place in sorted(layout.placements.items())]


def _gpu_names(gpus):
    if not gpus:
        return {}
    try:
        import cupy

        return {gpu: cupy.cuda.runtime.getDeviceProperties(gpu)["name"].decode() for gpu in gpus}
    except Exception as exc:  # noqa: BLE001 -- a name is not worth a failed start
        logger.debug("the devices are recorded without their names: %s", exc)
        return {}


# ----------------------------------------------------------------------
# The warm start
# ----------------------------------------------------------------------


def _warm_start_path(run):
    """The file with the fit of an earlier run that new ``gb`` sources are drawn from, or ``None``."""
    info = run.source_info.get("gb")
    path = getattr(info, "warm_start_components", "") or os.environ.get("GB_WARM_START_COMPONENTS")
    return str(path).strip() if info is not None and path else None


def write_warm_start(backend, run):
    """Put the warm start of the ``gb`` branch into the store, once per run.

    To be called when the recipe has made or found its file. With it a restart needs neither that
    file nor the store of the earlier run (:func:`restore_warm_start`).
    """
    where, path = "branches/gb/warm_start", _warm_start_path(run)
    if path is None or not os.path.isfile(path) or backend.read_record(where) is not None:
        return
    with np.load(path, allow_pickle=False) as file:
        content = {name: file[name] for name in file.files}
    source = os.environ.get("GB_WARM_START_SOURCE_STORE", "").strip()
    if os.path.isfile(f"{path}.source"):
        source = pathlib.Path(f"{path}.source").read_text().strip()
    with backend.open("a") as file:
        write_record(file[backend.name], where, {
            "file": os.path.basename(path), "sha256": file_digest(path),
            "source": os.path.basename(source) or None,
            "source_sha256": file_digest(source) if os.path.isfile(source) else None,
            "content": content},
            "The fit of an earlier run that new sources are drawn from")


def restore_warm_start(run):
    """Write the file of the warm start again from the store, if it is missing."""
    path, store = _warm_start_path(run), run.general_info.main_file_path
    if path is None or os.path.exists(path) or not os.path.isfile(store):
        return
    from .hdfbackend import GFHDFBackend

    stored = GFHDFBackend(store).read_record("branches/gb/warm_start")
    if stored is None:
        return
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    unfinished = f"{path}.{os.getpid()}.npz"
    np.savez_compressed(unfinished, **stored["content"])
    os.replace(unfinished, path)            # every rank may do this, with the same content
    logger.info("the warm start %s was missing and was written again from the store", path)


# ----------------------------------------------------------------------
# Settings as JSON
# ----------------------------------------------------------------------


def _settings(run):
    """All settings of a built fit as JSON, and the files that they name."""
    settings = {
        "general": _fields(run.general_info),
        "branches": {name: _fields(info) for name, info in run.source_info.items()},
        "recipe": _recipe(run),
    }
    plain = {key: _describe(value) for key, value in settings.items()}
    named = [*_texts(plain), *(tuple(line.split("=", 1))
                               for line in environment(run.source_info).splitlines())]
    rows, seen = [], set()
    for where, text in named:
        if text in seen or not (os.sep in text and len(text) < 1000 and os.path.isfile(text)):
            continue
        seen.add(text)
        size = os.path.getsize(text)
        rows.append({"named_by": where, "file": os.path.basename(text), "bytes": size,
                     "sha256": file_digest(text) if size <= _HASHED else ""})
    return json.dumps(plain, indent=1), rows


def file_digest(path) -> str:
    """The SHA-256 of a file, as ``sha256sum`` prints it; ``""`` if it cannot be read."""
    digest = hashlib.sha256()
    try:
        with open(path, "rb") as file:
            while block := file.read(1 << 20):
                digest.update(block)
    except OSError:
        return ""
    return digest.hexdigest()


def _texts(value, path=""):
    """``(path, text)`` for every text in nested dicts and lists."""
    if isinstance(value, dict):
        for key, item in value.items():
            yield from _texts(item, f"{path}.{key}".lstrip("."))
    elif isinstance(value, list):
        for item in value:
            yield from _texts(item, path)
    elif isinstance(value, str):
        yield path, value


def _recipe(run):
    recipe = getattr(run, "recipe", None)
    stages = getattr(recipe, "stages", None) or []
    return [{"stage": str(getattr(stage, "name", "")), "kind": str(getattr(stage, "kind", "")),
             "moves": [str(move) for move in stage.move_names()]
             if hasattr(stage, "move_names") else [], **_steps(recipe, stage)} for stage in stages]


def _steps(recipe, stage) -> dict:
    """The steps that each noise and single-source move of a stage makes in one iteration.

    They are the ``num_prop_repeats`` of the branch, unless the stage declares a number of its own.
    A search for the best likelihood repeats its moves until nothing improves any more. How often is
    not known before, so its moves are under ``steps_per_repetition``; the acceptance counts in the
    store have all steps.
    """
    from .moves.globalfitmove import MaxLogLCombineMove
    from .recipe import iter_move_tree, move_branches

    built = {entry["name"]: entry["adjust"] for entry in getattr(recipe, "recipe", None) or []}
    step = built.get(getattr(stage, "name", None))
    own = getattr(step, "pe_repeats", None) or {}
    moves = list(iter_move_tree(getattr(step, "moves", None)))
    joint = {id(move) for search in moves if isinstance(search, MaxLogLCombineMove)
             for move in iter_move_tree(search.moves)}
    steps = {}
    for move in moves:
        if getattr(move, "num_repeats", None) is None or not move_branches(move):
            continue
        name = getattr(move, "gf_move_name", None) or getattr(move, "name", type(move).__name__)
        repeats = id(move) in joint or getattr(move, "max_logl_mode", False)
        steps.setdefault("steps_per_repetition" if repeats else "steps", {})[str(name)] = int(
            next((own[b] for b in move_branches(move) if b in own), move.num_repeats))
    return steps


def _fields(value) -> dict:
    """The settings in a dict, a dataclass or another object, without the catalogue of the data."""
    if isinstance(value, dict):
        fields = value
    elif dataclasses.is_dataclass(value):
        fields = {f.name: getattr(value, f.name, None) for f in dataclasses.fields(value)}
    else:
        fields = getattr(value, "__dict__", {})
    return {key: item for key, item in fields.items() if key != "catalogue" and key[:1] != "_"}


def to_json(value) -> str:
    """``value`` as JSON for people and programs to read."""
    return json.dumps(_describe(value), indent=1)


def _describe(value, depth=0):
    """``value`` as something JSON can hold. Large arrays become shape and fingerprint."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, os.PathLike):
        return os.fspath(value)
    if isinstance(value, np.generic):
        return _describe(value.item(), depth)
    if isinstance(value, complex):
        return str(value)
    if hasattr(value, "shape") and hasattr(value, "dtype"):
        array = np.asarray(value.get() if hasattr(value, "get") else value)
        if array.size <= 64 or array.dtype == object:
            return _describe(array.tolist(), depth)
        return {"array": list(array.shape), "dtype": str(array.dtype),
                "fingerprint": fingerprint(array)}
    if callable(value) and hasattr(value, "__qualname__"):
        return f"{value.__module__}.{value.__qualname__}"
    if depth > 6:
        return f"<{type(value).__name__}>"
    if isinstance(value, dict):
        return {str(key): _describe(item, depth + 1) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        if len(value) > 200:
            return f"<{len(value)} items>"
        return [_describe(item, depth + 1) for item in value]
    # Any other object: its class and the numbers and short texts that it holds.
    kept = {key: item for key, item in getattr(value, "__dict__", {}).items()
            if not key.startswith("_") and isinstance(item, (bool, int, float, str))}
    name = f"{type(value).__module__}.{type(value).__qualname__}"
    return {"class": name, **kept} if kept else f"<{name}>"


# ----------------------------------------------------------------------
# A copy for others
# ----------------------------------------------------------------------

#: What stands in a shared copy in place of a value.
LEFT_OUT = "(left out)"

_README_OF_A_COPY = """
THIS IS A COPY FOR OTHERS. Left out are what was read from the data files and what describes the
computer:
"""
#: ``{part: (what it is, whether it is left out because of its content)}``. The last name of a part of
#: a session or a branch stands for all of them.
_NOT_SHARED = {
    "environment": ("the environment variables", None),
    "files": ("the sizes and hashes of the input files", None),
    "warm_start": ("the fit of an earlier run that new sources were drawn from", None),
    "noise/light_travel_times": ("the light travel times (pass yours: noise_model(link_delays=...))",
                                 None),
    "noise/coarse_fiducial": ("the noise parameters behind the coarse likelihood", None),
    "noise/foreground_modulation": ("the table of the foreground modulation",
                                    lambda content: not _comes_with_lisatools(content)),
    "binaries": ("the table of the verification binaries",
                 lambda content: content["source"] != "public"),
}
#: Settings and other values that hold parameters of injected sources, or say something about the data.
_FROM_THE_DATA = re.compile(r"injection|table_record|fixed_params|fill_values|ltts_digest$|rms$|"
                            r"fingerprint_on_the_grid$|^files$|^bytes$|sha256$")

_FILE = re.compile(r"\.(h5|hdf5|npz|npy|dat|txt|csv|json|pkl|yaml|yml|toml|py)$")
_FOLDERS = re.compile(r"(?:~|(?<![\w.])/)[^\s\"',;:]+")


def copy_for_sharing(path, target):
    """Write a copy of a store without what comes from the data files or describes the computer.

    ``record/README`` of the copy lists what was left out: the light travel times, the fingerprint
    and the rms of the data, injected parameters and tables from a catalogue of the data, the
    environment variables, and the folders in all paths. The samples are in the copy. They are a
    result of the data, so whether they may be shared is for you to know.

    Args:
        path: The store. No run may be writing it.
        target: The new file.

    Raises:
        FileExistsError: ``target`` exists.
    """
    with h5py.File(path, "r", locking=False) as source, h5py.File(target, "x") as copy:
        for name, group in source.items():
            new = copy.create_group(name)
            new.attrs.update(group.attrs)
            for key in group:
                link = group.get(key, getlink=True)
                if isinstance(link, h5py.SoftLink):
                    new[key] = link
                elif key == "noise_model_identity":
                    new.create_group(key).attrs.update(_without_private(dict(group[key].attrs)))
                elif key != RECORD:
                    group.copy(key, new)
            _copy_record(group, new)


def _copy_record(group, new):
    # Written anew part by part: what is only deleted from a copy would stay readable in the file.
    missing = ["the fingerprint and the rms of the data, and injected parameters", "folders in paths"]
    dropped = []        # ``records`` lists the sessions last, so this is complete when they come
    table = read_record(group, "branches/vgb/binaries")
    fixed_from_data = {"emri", *(["vgb"] if table and table["source"] != "public" else [])}
    for part in records(group):
        path, content = part["path"], read_record(group, part["path"])
        what, reason = _NOT_SHARED.get(path) or _NOT_SHARED.get(path.split("/")[-1], (None, None))
        if what and (reason is None or reason(content)):
            missing.append(what)
            dropped.append(path)
            continue
        if path == "README":
            continue
        _, owner, *rest = [*path.split("/"), ""]
        if path.endswith("/transform_arguments") and owner in fixed_from_data:
            content = LEFT_OUT
            dropped.append(path)
            missing.append(f"the values of the {owner} sources that were not sampled (pass the "
                           f"transform: open_store(path, transforms={{'{owner}': ...}}))")
        if path.endswith("/changes"):
            content = "\n".join(line for line in content.split("\n")
                                if not line.startswith(tuple(dropped)))
        content = _without_private(content)
        if path.startswith("sessions/") and rest[0] and int(owner):
            before = f"sessions/{int(owner) - 1:03d}/{rest[0]}"
            earlier = read_record(new, before)
            if earlier is not None and fingerprint(earlier) == fingerprint(content):
                share_record(new, path, before)
                continue
        about = group[f"{RECORD}/{path}"]
        write_record(new, path, content, part["description"], must_match=part["use"] == MUST_MATCH,
                     units=_notes(about, "units"), axes=_notes(about, "axes"))
    if SECONDS in group:
        group.copy(SECONDS, new.require_group(RECORD))
    if RECORD in new:
        lines = "".join(f"- {what}\n" for what in dict.fromkeys(missing))
        write_record(new, "README", README + _README_OF_A_COPY + lines, "What is where")
    for branch in new.get("sub_backend", ()):
        if f"{RECORD}/branches/{branch}" in new and "band_edges" in new[f"sub_backend/{branch}"]:
            link_record(new, f"branches/{branch}/band_edges", f"sub_backend/{branch}/band_edges")


def _comes_with_lisatools(content):
    from ..sensitivity import GalForTimeModulation, packaged_galfor_modulation_path

    ours = packaged_galfor_modulation_path(content["file"])
    return os.path.isfile(ours) and np.array_equal(
        GalForTimeModulation(ours)._table(), content["table"])


def _notes(node, kind):
    """The units or axes that a part was written with."""
    if isinstance(node, h5py.Dataset):
        return node.attrs.get(kind)
    found = {name: node[name].attrs[kind] for name in node
             if isinstance(node.get(name, getlink=True), h5py.HardLink)
             and kind in node[name].attrs}
    if kind == "units":
        found.update({key[:-len(", unit")]: value for key, value in node.attrs.items()
                      if key.endswith(", unit")})
    return found


def _without_private(content):
    if isinstance(content, dict):
        return {key: LEFT_OUT if _FROM_THE_DATA.search(key) and np.size(item) and item is not None
                and not (isinstance(item, str) and item == "")
                else _without_private(item) for key, item in content.items()}
    if isinstance(content, list):
        return [_without_private(item) for item in content]
    if not isinstance(content, str):
        return content
    if content[:1] == "{" and content[-1:] == "}":
        try:
            return json.dumps(_without_private(json.loads(content)), indent=1)
        except ValueError:
            pass
    lines = [line for line in content.split("\n")          # "name: old -> new" in ``changes``
             if not line.startswith(("environment.", "files."))
             and not any(_FROM_THE_DATA.search(name) for name in line.split(":")[0].split("."))]
    return "\n".join(_without_folders(line) for line in lines)


def _without_folders(text):
    def name(path):
        return os.path.basename(path) if _FILE.search(path) else "(folder)"

    if text[:1] in ("/", "~"):
        return name(text)           # all of it is one path, also with spaces in it
    return _FOLDERS.sub(lambda found: name(found[0]), text)

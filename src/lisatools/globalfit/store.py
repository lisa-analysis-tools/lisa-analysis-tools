"""Read the output of a global fit: ``lisatools.open_store(path)``.

A run writes one HDF5 file, its *store*. :func:`open_store` opens it for reading and returns a
:class:`Store`, a mapping from branch names to :class:`Branch` objects. Everything comes back as
a :class:`pandas.DataFrame` with named columns, or as a lisatools object.

The numbers are read by the classes that a run uses to continue from its store
(:mod:`lisatools.globalfit.hdfbackend`); this module chooses them, names the columns and leaves
out empty source slots. What it does not cover is one step away in ``run.backend`` and
``run["gb"].backend``.

This interface is experimental and may still change.

Example:
    .. code-block:: python

        import lisatools

        run = lisatools.open_store("my_run_testing.h5")
        print(run)                                          # branches, walkers, stages, ...
        table = run["gb"].samples(discard=100, basis="physical")
        run.log_like().plot()                               # one line per walker
        print(run.convergence())                            # R-hat of every parameter
        data = run["mbh"].to_xarray(discard=100)            # for xarray; to_arviz for ArviZ
"""

from __future__ import annotations

import copy
import json
import os
import time
import warnings
from collections.abc import Mapping

import h5py
import numpy as np

from ..detector import EqualArmlengthOrbits, ESAOrbits, L1Orbits
from ..domains import DomainBase
from ..sensitivity import (
    UNEQUAL_ARM_LINKS,
    CompositeSensitivityBackend,
    GalForTimeModulation,
    LinkDelayTable,
    UnequalArmInstrumentNoise,
)
from ..utils.optional import optional_import
from .hdfbackend import (
    EMRIHDFBackend,
    ExternalBlockHDFBackend,
    GBHDFBackend,
    GFHDFBackend,
    MBHHDFBackend,
    ModuleSubBackend,
    PerLeafLadderHDFBackend,
    SOBBHHDFBackend,
)
from .named_transforms import build_transform, parameter_names
from .residual_snapshot import snapshot_path
from .row_storage import NotKept, kept_rows
from .run_record import LEFT_OUT, file_digest
from .store_record import read_record, read_seconds, records

__all__ = ["Branch", "NotInStore", "Store", "open_store"]

#: A file counts as at rest when nobody wrote for this many seconds.
QUIET = 1.0

#: Wait at most this many seconds for a run that is saving.
PATIENCE = 100.0

#: Tries of a read that fails although the file is at rest.
TRIES = 4

#: Numbers read in one go (100 MB); long chains are read in blocks of iterations.
_BLOCK_SIZE = 12_500_000

_SUB_BACKENDS = {cls.__name__: cls for cls in (
    ModuleSubBackend, PerLeafLadderHDFBackend, GBHDFBackend, MBHHDFBackend, EMRIHDFBackend,
    SOBBHHDFBackend, ExternalBlockHDFBackend)}

#: For stores that do not record the class.
_SUB_BACKEND_OF_BRANCH = {
    "gb": GBHDFBackend, "vgb": GBHDFBackend, "mbh": MBHHDFBackend, "emri": EMRIHDFBackend,
    "sobbh": SOBBHHDFBackend, "psd": ModuleSubBackend, "galfor": ModuleSubBackend,
    "sgwb": ModuleSubBackend}

#: Branches that describe noise: they have no template.
_NOISE = ("psd", "galfor", "sgwb")


class NotInStore(LookupError):
    """The store does not hold what was asked for. The message says what is missing."""


def open_store(path, *, transforms=None, sub_backends=None, force_backend="cpu") -> "Store":
    """Open the store of a global fit for reading.

    The run may still be writing the file: nothing here changes it or makes the run wait. The
    returned object shows the iterations that were complete when it was opened;
    :meth:`Store.refresh` takes in new ones.

    Args:
        path: The store, ``<base_file_name>_testing.h5`` (``fit.general_info.main_file_path``).
        transforms: ``{branch: TransformContainer or None}`` for branches whose way to physical
            parameters the store does not record (your own transforms, and some branches of older
            stores). ``None`` means that the sampled parameters are the physical ones.
        sub_backends: ``{branch: class}`` for branches of your own that store more than their
            parameters, with a class derived from
            :class:`~lisatools.globalfit.hdfbackend.ModuleSubBackend`.
        force_backend: Where signals and covariances are computed: ``"cpu"`` or a GPU backend such
            as ``"cuda12x"``.

    Returns:
        Store: The run. ``run["gb"]`` is the :class:`Branch` of that name.

    Raises:
        FileNotFoundError: There is no such file.
        ValueError: The file is not the store of a global fit.
        ImportError: pandas is not installed (it comes with ``lisaanalysistools[globalfit]``).

    Example:
        .. code-block:: python

            run = lisatools.open_store("my_run_testing.h5")
            run["mbh"].samples(walker=0, discard=100, thin=5)
    """
    return Store(path, transforms=transforms, sub_backends=sub_backends,
                 force_backend=force_backend)


# ----------------------------------------------------------------------
# Opening the file
# ----------------------------------------------------------------------


class _ReadFailed(Exception):
    """An ``OSError`` while reading. eryn would answer that by waiting 20 s, up to 100 times."""


class _File(h5py.File):
    """An open store whose failed reads leave the ``with`` block as :class:`_ReadFailed`."""

    def __exit__(self, kind, error, trace):
        super().__exit__(kind, error, trace)
        if isinstance(error, OSError):
            raise _ReadFailed(str(error)) from error


class _ReadOnly:
    """How the backends below open the file: to read, and without a lock.

    A run waits when its store is locked, so a reader must not lock it.
    """

    def open(self, mode="r"):
        if mode != "r":
            raise RuntimeError("open_store only reads.")
        try:
            return _File(self.filename, "r", locking=False)
        except OSError as exc:
            if "locking flag" not in str(exc):
                raise
            return _File(self.filename, "r")  # this process has the file open with a lock


def _reading_backend(path, name, sub_backends=None) -> GFHDFBackend:
    """The backend of the store at ``path`` and its sub-backends, for reading."""

    def reading(cls):
        return type(cls.__name__, (_ReadOnly, cls), {})

    # Made without the file name, because the constructor would open the file with a lock.
    backend = reading(GFHDFBackend)(
        None, name=name, read_only=True,
        sub_backend={branch: reading(cls) for branch, cls in (sub_backends or {}).items()})
    for each in (backend, *backend.sub_backend.values()):
        each.filename = path
    return backend


def _at_rest(path):
    """A mark that changes with every write to the file; ``None`` while a run is saving.

    A run that saves moves data within the file, and whoever reads at that moment can get wrong
    numbers without any error. The lock of the run would tell, but testing it can make the run
    wait, and on many clusters it is switched off. So the time of the last write has to do.
    """
    with open(path, "rb") as f:         # opened, because a network file system then asks its server
        status = os.fstat(f.fileno())
    if abs(time.time() - status.st_mtime) < QUIET:
        return None
    return status.st_mtime_ns, status.st_size


#: How a read fails in a damaged file. The backends say "not initialized" (AttributeError) when
#: they cannot open it.
_FAILURES = (_ReadFailed, OSError, KeyError, RuntimeError, AttributeError)


def _patiently(path, read):
    """``read()``, repeated until nobody wrote to ``path`` meanwhile.

    Raises:
        TimeoutError: A run was saving for :data:`PATIENCE` seconds.
        Exception: What ``read`` raises, with several tries for :data:`_FAILURES`.
    """
    deadline, tries = time.monotonic() + PATIENCE, 0
    while True:
        mark = _at_rest(path)
        if mark is not None:
            result, failure = None, None
            try:
                result = read()
            except Exception as exc:
                failure = exc
            if _at_rest(path) == mark:
                if failure is None:
                    return result
                tries += 1
                if tries == TRIES or not isinstance(failure, _FAILURES):
                    raise failure
        if time.monotonic() > deadline:
            raise TimeoutError(f"it was written all the time for {PATIENCE:.0f} s")
        time.sleep(0.05)


def _layout(path) -> tuple[str, list]:
    """The name of the run's group in the file, and the branches with a sub-store."""
    backend = _reading_backend(path, "global_fit")
    with backend.open() as f:
        name = next((n for n in (backend.name, backend.LEGACY_NAME) if n in f), None)
        return name, list(f[name].get("sub_backend", ())) if name else []


# ----------------------------------------------------------------------
# From sampled to physical parameters
# ----------------------------------------------------------------------


def _default_transform(branch, names, identity) -> tuple[str, dict]:
    """The transform of a stock branch in a store that does not record it.

    Raises:
        NotInStore: The branch name and the parameter names do not settle it.
    """
    if branch == "gb":
        return "gb", {"use_chirp_mass": "Mc" in names, "use_distance": "dist" in names,
                      "use_fdot_astro": "fdot_astro_ratio" in names}
    if branch in ("mbh", "sobbh"):
        return branch, {}
    if branch in _NOISE:
        return (f"{branch}_log" if identity.get(f"{branch}_log_sampling") else "none"), {}
    fixed = {"vgb": "f0, alpha and sin_delta", "emri": "xI0 and Phi_theta0"}.get(branch)
    raise NotInStore(
        f"This store does not record how the parameters of {branch!r} become physical ones. "
        + (f"They need the fixed values of each source ({fixed}), which are not in the file. "
           if fixed else "")
        + f"Pass the transform: open_store(path, transforms={{{branch!r}: ...}}), or None in "
        "its place if the sampled parameters are the physical ones.")


def _branch_record(backend, branch) -> dict | None:
    """How a branch is to be read, from its record. ``None`` for an older store."""
    record = backend.read_record(f"branches/{branch}")
    if record is not None:
        arguments = backend.read_record(f"branches/{branch}/transform_arguments")
        if arguments == LEFT_OUT:           # a copy for sharing
            record["transform"], arguments = "", "{}"
        record["transform_arguments"] = json.loads(arguments)
        record["parameters"] = backend.read_record(f"branches/{branch}/parameters")
    return record


def _names(record, branch, stored, transform, ndim) -> list:
    """The names of the sampled parameters: from the transform, the record, or what is usual."""
    if transform is None and record is not None:
        return [row["name"] for row in record["parameters"]]
    return parameter_names(branch, stored, transform, ndim)[0]


def _find_transform(branch, record, names, ndim, identity):
    """``(transform, None)``, or ``(None, NotInStore)`` with the reason to give when it is asked for."""
    try:
        if record is None:
            name, arguments = _default_transform(branch, names, identity)
        else:
            name, arguments = record["transform"], record["transform_arguments"]
        if name == "":
            raise NotInStore(
                f"{branch!r} was sampled with a transform that the store cannot name. Pass it: "
                f"open_store(path, transforms={{{branch!r}: ...}}).")
        try:
            transform = build_transform(name, arguments)
        except (KeyError, TypeError, ValueError) as exc:
            raise NotInStore(
                f"{branch!r} was sampled with the transform {name!r}, which this lisatools "
                f"cannot build ({type(exc).__name__}: {exc}). Import the module that defines it "
                f"before open_store, or pass it: open_store(path, transforms={{{branch!r}: ...}})."
            ) from None
        if (record is None and transform is not None and branch not in _NOISE
                and list(transform.input_basis) != names):
            raise NotInStore(
                f"This store does not record how the parameters of {branch!r} become physical "
                f"ones, and their names {names} are not the usual ones. Pass the transform: "
                f"open_store(path, transforms={{{branch!r}: ...}}).")
        if transform is not None and transform.ndim != ndim:
            raise NotInStore(
                f"The transform {name!r} takes {transform.ndim} parameters, but {branch!r} has "
                f"{ndim}. Pass the right one: open_store(path, transforms={{{branch!r}: ...}}).")
    except NotInStore as problem:
        return None, problem
    return transform, None


# ----------------------------------------------------------------------
# The run
# ----------------------------------------------------------------------


class Store(Mapping):
    """The output of one global fit, made by :func:`open_store`.

    ``run["gb"]`` is a :class:`Branch`; ``for name in run``, ``len(run)`` and ``"gb" in run``
    work as for a dict. ``print(run)`` gives an overview.

    In every method, iterations are numbered from 0 as they were stored. ``discard`` leaves out
    that many at the beginning, ``thin=k`` then keeps every ``k``-th, exactly as in eryn.
    Quantities of the whole run belong to the cold chain, the samples of the posterior.

    Attributes:
        path (str): The file.
        iterations (int): Complete iterations, counted when the file was opened or refreshed.
        nwalkers (int): Walkers. Each walker is a complete state of the fit.
        backend (GFHDFBackend): The reader underneath, for what this class does not cover.
    """

    def __init__(self, path, *, transforms=None, sub_backends=None, force_backend="cpu"):
        self._pandas = optional_import("pandas", "globalfit")
        self._force_backend = force_backend
        self._given_path = os.fspath(path)
        self.path = os.path.abspath(self._given_path)
        if os.path.isdir(self.path):
            stores = sorted(name for name in os.listdir(self.path) if name.endswith("_testing.h5"))
            raise FileNotFoundError(
                f"{self.path} is a folder. Give the file in it that ends in _testing.h5"
                + (f": {', '.join(stores)}." if stores else ". There is none.")
            )
        if not os.path.isfile(self.path):
            raise FileNotFoundError(f"There is no file {self.path}.")
        name, with_sub_store = _patiently(self.path, lambda: _layout(self.path))
        if name is None:
            raise ValueError(f"{self.path} is not the store of a global fit.")

        facts = _patiently(
            self.path, lambda: self._facts(_reading_backend(self.path, name)))
        self.nwalkers = facts["nwalkers"]
        self._identity = facts["identity"]
        records = {branch: record for branch, record in facts["records"].items() if record}
        own = sub_backends or {}
        for given in (transforms, sub_backends):
            if set(given or ()) - set(facts["branch_names"]):
                raise ValueError(f"This store has only the branches {facts['branch_names']}.")

        classes, self._no_sub_store = {}, {}
        for branch in with_sub_store:
            recorded = records.get(branch, {}).get("sub_backend")
            cls = own.get(branch) or (
                _SUB_BACKENDS.get(recorded) if recorded else _SUB_BACKEND_OF_BRANCH.get(branch))
            if cls is None:
                self._no_sub_store[branch] = (
                    f"{branch!r} was stored with the class {recorded or '(not recorded)'}, which "
                    f"is not part of lisatools. Pass it: open_store(path, "
                    f"sub_backends={{{branch!r}: ...}}).")
            else:
                classes[branch] = cls
        self.backend = _reading_backend(self.path, name, classes)

        self._branches = {}
        for branch in facts["branch_names"]:
            ndim, stored = facts["ndims"][branch], facts["key_order"].get(branch, [])
            if branch in (transforms or {}):
                transform, problem = transforms[branch], None
            else:
                transform, problem = _find_transform(
                    branch, records.get(branch), stored, ndim, self._identity)
            self._branches[branch] = Branch(
                self, branch, ndim=ndim, nleaves_max=facts["nleaves_max"][branch],
                parameters=_names(records.get(branch), branch, stored, transform, ndim),
                transform=transform, problem=problem)
        self.iterations = 0
        self.refresh()

    @staticmethod
    def _facts(backend) -> dict:
        """What does not change while a run writes."""
        return dict(
            branch_names=[str(b) for b in backend.branch_names], nwalkers=int(backend.nwalkers),
            ndims={k: int(v) for k, v in backend.ndims.items()}, key_order=backend.key_order,
            nleaves_max={k: int(v) for k, v in backend.nleaves_max.items()},
            identity=backend.read_noise_model_identity() or {},
            records={str(b): _branch_record(backend, str(b)) for b in backend.branch_names})

    # -- a mapping of branches ------------------------------------------

    def __getitem__(self, name) -> "Branch":
        try:
            return self._branches[name]
        except KeyError:
            raise KeyError(f"{name!r}; the branches are {', '.join(self._branches)}") from None

    def __iter__(self):
        return iter(self._branches)

    def __len__(self):
        return len(self._branches)

    def __repr__(self):
        lines = [f"Global fit {self._given_path}",
                 f"{self.iterations} iterations, {self.nwalkers} walkers", ""]
        sources = self.n_sources(discard=self.iterations - 1) if self.iterations else None
        rows = [("branch", "sources", "parameters", "temperatures")]
        for name, branch in self.items():
            counts = [0] if sources is None else sources[name].iloc[-1]
            low, high = min(counts), max(counts)
            rows.append((name, f"{low}" if low == high else f"{low} to {high}",
                         str(branch.ndim), str(branch.ntemps)))
        stages = self.stages()
        if len(stages):
            rows += [("",) * 4, ("stage", "first iteration", "end", "finished")]
            rows += [(name, *("-" if self._pandas.isna(v) else str(v) for v in
                              (row.first_iteration, row.end)), "yes" if row.finished else "no")
                     for name, row in stages.iterrows()]
        sessions = self.sessions()
        if len(sessions):
            rows += [("",) * 4, ("session", "first iteration", "started", "lisatools")]
            rows += [(str(number), str(row.first_iteration), row.started,
                      row.lisatools + (", modified" if row.modified == "yes" else ""))
                     for number, row in sessions.iterrows()]
        widths = [max(len(row[i]) for row in rows) for i in range(4)]
        lines += ["  ".join(cell.ljust(w) for cell, w in zip(row, widths)).rstrip()
                  for row in rows]
        return "\n".join(lines)

    # -- reading --------------------------------------------------------

    def _read(self, read, stop=None):
        """``read(backend)``, between two saves of a run that may be going on.

        Args:
            read: The function that reads.
            stop: One past the last iteration it needs. With this, the copy that a run keeps
                next to its store is used when the store itself cannot be read.
        """
        try:
            return _patiently(self.path, lambda: read(self.backend))
        except _FAILURES as exc:
            failure = exc
        copy_path = os.path.splitext(self.path)[0] + "_running_backup_copy.h5"
        if stop is not None and os.path.isfile(copy_path):
            spare = copy.copy(self.backend)
            spare.sub_backend = {k: copy.copy(v) for k, v in self.backend.sub_backend.items()}
            for each in (spare, *spare.sub_backend.values()):
                each.filename = copy_path
            try:
                rows, result = _patiently(copy_path, lambda: (spare.iteration, read(spare)))
            except _FAILURES:
                rows = 0
            if rows >= stop:
                warnings.warn(f"A part of {self.path} cannot be read; it was taken from "
                              f"{os.path.basename(copy_path)}.", stacklevel=4)
                return result
        raise OSError(
            f"A part of {self.path} cannot be read: {failure}. If a run is writing it, try "
            "again. If not, the file is damaged; other iterations may be readable, see "
            "discard and thin.") from failure

    def refresh(self) -> int:
        """Take in the iterations that a run has stored since the file was opened.

        Returns:
            int: The number of complete iterations.
        """
        saved = int(self._read(lambda backend: backend.iteration))
        # A run stores an iteration in two steps: first the cold chain, then the sub-stores.
        # In between, the last iteration is incomplete.
        if saved and self._halves_differ(saved - 1) and not (
                saved > 1 and self._halves_differ(saved - 2)):
            saved -= 1
        self.iterations = saved
        return saved

    def _halves_differ(self, row) -> bool:
        """Whether the sub-stores hold other live sources than the cold chain at ``row``."""
        def differ(backend):
            for branch, sub in backend.sub_backend.items():
                rows = slice(row, row + 1)
                live = backend.get_inds(branch_names=[branch], slice_vals=rows, temp_index=0)
                try:
                    mirrored = sub.get_value("inds", slice_vals=(rows, 0))
                except NotKept:         # the run was stopped before it saved this half
                    return True
                except ValueError:      # an old sub-store without it
                    continue
                if not np.array_equal(live[branch], mirrored):
                    return True
            return False

        return self._read(differ)

    def _rows(self, discard=0, thin=1) -> range:
        """The iterations that ``discard`` and ``thin`` select."""
        if not self.iterations:
            raise NotInStore(f"{self.path} holds no complete iteration yet.")
        if discard < 0 or thin < 1:
            raise ValueError("discard must be at least 0 and thin at least 1.")
        return range(discard + thin - 1, max(self.iterations, discard + thin - 1), thin)

    def _row(self, iteration) -> int:
        """One iteration as a number from 0, counted from the end when negative."""
        if not self.iterations:
            raise NotInStore(f"{self.path} holds no complete iteration yet.")
        row = iteration + self.iterations if iteration < 0 else iteration
        if not 0 <= row < self.iterations:
            raise IndexError(f"iteration {iteration}: the store has {self.iterations}.")
        return row

    def _check_walker(self, walker) -> int:
        if not 0 <= walker < self.nwalkers:
            raise IndexError(f"walker {walker}: the walkers are 0 to {self.nwalkers - 1}.")
        return walker

    def _walkers(self, walker=None) -> list:
        return list(range(self.nwalkers)) if walker is None else [self._check_walker(walker)]

    def _table(self, values, rows):
        """``values[iteration, walker]`` as a table."""
        pandas = self._pandas
        return pandas.DataFrame(values, index=pandas.Index(rows, name="iteration"),
                                columns=pandas.RangeIndex(self.nwalkers, name="walker"))

    def _by_branch(self, tables):
        return self._pandas.concat(tables, axis=1, names=["branch", "walker"])

    # -- the whole run ----------------------------------------------------

    def log_like(self, discard=0, thin=1):
        """The log-likelihood of every walker.

        Returns:
            pandas.DataFrame: One row per iteration, one column per walker.
        """
        rows = self._rows(discard, thin)
        return self._table(self._read(
            lambda b: b.get_log_like(slice_vals=_slice(rows), temp_index=0), rows.stop), rows)

    def log_prior(self, by_branch=False, discard=0, thin=1):
        """The log-prior of every walker: the sum over all branches and all their sources.

        Args:
            by_branch: Split it up. Some branches (``gb``, ``vgb`` and your own) do not store
                their part. What is left for them together is in one column, named for example
                ``"gb + vgb"``.

        Returns:
            pandas.DataFrame: One row per iteration, one column per walker. With ``by_branch``
            the columns have two levels, and ``table["mbh"]`` is the part of one branch.
        """
        rows = self._rows(discard, thin)
        total = self._table(self._read(
            lambda b: b.get_log_prior(slice_vals=_slice(rows), temp_index=0), rows.stop), rows)
        if not by_branch:
            return total
        parts, others = {}, []
        for name, branch in self.items():
            part = branch._stored_log_prior(rows)
            if part is None:
                others.append(name)
            else:
                parts[name] = self._table(part, rows)
                total = total - parts[name]
        if others:
            parts[" + ".join(others)] = total
        return self._by_branch(parts)

    def n_sources(self, discard=0, thin=1):
        """The number of sources of every branch.

        Returns:
            pandas.DataFrame: One row per iteration and two levels of columns, branch and
            walker: ``table["gb"]`` has one column per walker.
        """
        return self._by_branch({name: branch.n_sources(discard, thin)
                                for name, branch in self.items()})

    def stages(self):
        """The stages of the run (its recipe), in order.

        Returns:
            pandas.DataFrame: One row per stage: ``first_iteration``, ``end`` (one past its last
            iteration), ``finished`` and ``operators``. ``end`` is empty until a stage is finished,
            and what the run did not record is empty too.
        """
        def read(backend):
            recipe = backend.recipe if backend.has_recipe else {}
            return [(name, record, backend.stage_move_order(name))
                    for name, record in recipe.items()]

        rows, previous_end = [], 0
        for name, record, operators in self._read(read):
            end = record.get("completed_iteration")
            rows.append((name, record.get("start_iteration", previous_end), end,
                         bool(record["status"]), operators))
            previous_end = end
        table = self._pandas.DataFrame(
            rows, columns=["stage", "first_iteration", "end", "finished", "operators"])
        return table.astype({"first_iteration": "Int64", "end": "Int64"}).set_index("stage")

    def seconds_per_operator(self, discard=0, thin=1):
        """How long each operator took, if the run measured it (``general.stage_timing``).

        For example, ``run.seconds_per_operator().mean()`` compares the operators of a run, and the same of
        two stores two runs. ``run.record("sessions/000")["stage_timing"]`` says how it was measured:
        ``"on"`` or ``"exact"``.

        Returns:
            pandas.DataFrame: One row per iteration, one column per operator, in seconds. NaN where an
            operator did not run, or was not measured.

        Raises:
            NotInStore: The run did not measure it.
        """
        def read(backend):
            with backend.open() as f:
                return read_seconds(f[backend.name])

        rows = self._rows(discard, thin)
        moves, seconds = self._read(read, rows.stop)
        if not moves:
            raise NotInStore("This run did not measure its operators; set general.stage_timing to 'on'.")
        table = np.full((max(rows.stop, len(seconds)), len(moves)), np.nan, dtype="f4")
        table[:len(seconds)] = seconds
        return self._pandas.DataFrame(table[_slice(rows)], columns=moves,
                                      index=self._pandas.Index(rows, name="iteration"))

    # -- what the run recorded about itself -------------------------------

    def record(self, path=None):
        """What the run recorded about itself: data, noise model, branches, versions, settings.

        Args:
            path: A part, such as ``"noise/model"`` or ``"sessions/000/versions"``. Left out, the
                overview of all parts is returned.

        Returns:
            The content of the part (a dict, a text, an array, or a table), or the overview: one
            row per part with its description, whether it must match when the run is continued,
            and its size in bytes. The overview of a store from before the record is empty.

        Raises:
            NotInStore: The store does not have this part.
            ValueError: The part is damaged.
        """
        def read(backend):
            with backend.open() as f:
                group = f[backend.name]
                return records(group) if path is None else read_record(group, path)

        found = self._read(read)
        if path is None:
            return self._pandas.DataFrame(
                [{key: part[key] for key in ("path", "description", "use", "bytes")}
                 for part in found], columns=["path", "description", "use", "bytes"],
            ).set_index("path")
        if found is None:
            raise NotInStore(f"This store has no {path!r}; run.record() lists what it has.")
        return self._pandas.DataFrame(found) if _is_table(found) else found

    def sessions(self):
        """The starts of the run.

        Returns:
            pandas.DataFrame: One row per start: ``first_iteration``, ``started`` (UTC),
            ``lisatools`` (its version), ``commit`` and ``modified`` (of its checkout),
            ``walkers``, ``seed`` and ``hot_rows_every``. An iteration was made by the last session whose
            ``first_iteration`` is not above it. Empty for a store from before the record.
        """
        rows = []
        overview = self.record()
        for path in overview.index[overview.index.str.fullmatch(r"sessions/\d+")]:
            start, package = self.record(path), {"version": "", "commit": "", "modified": ""}
            if f"{path}/versions" in overview.index:
                package = self.record(f"{path}/versions").set_index("package").loc["lisatools"]
            rows.append((int(path.split("/")[1]), start["first_row"], start["started"],
                         package["version"], package["commit"], package["modified"],
                         start["walkers"], start["seed"], start["hot_rows_every"]))
        return self._pandas.DataFrame(rows, columns=[
            "session", "first_iteration", "started", "lisatools", "commit", "modified", "walkers",
            "seed", "hot_rows_every"]).set_index("session")

    def settings(self, session=-1) -> dict:
        """Every setting of the fit at one of its starts.

        Args:
            session: The number of the start; negative numbers count from the end.

        Returns:
            dict: ``"general"``, ``"branches"`` (one dict per branch) and ``"recipe"``. Objects
            are given by their class, and large arrays by their shape and fingerprint.
        """
        numbers = self.sessions().index
        if not -len(numbers) <= session < len(numbers):
            raise NotInStore(f"This store has {len(numbers)} sessions.")
        return json.loads(self.record(f"sessions/{numbers[session]:03d}/settings"))

    def to_csv(self, folder, discard=0, thin=1, basis="sampling") -> list:
        """Write the run as text tables.

        One file per branch with its :meth:`Branch.samples`, and ``log_like.csv``.

        Args:
            folder: Where to write; made if it does not exist.
            discard: See the class.
            thin: See the class.
            basis: ``"sampling"`` or ``"physical"``.

        Returns:
            list[str]: The files.
        """
        os.makedirs(folder, exist_ok=True)
        files = {name: os.path.join(folder, f"{name}.csv") for name in (*self, "log_like")}
        for name, branch in self.items():
            branch.to_csv(files[name], discard=discard, thin=thin, basis=basis)
        self.log_like(discard, thin).to_csv(files["log_like"])
        return list(files.values())

    def to_xarray(self, branches=None, walker=None, discard=0, thin=1, basis="sampling"):
        """The run as one dataset with named axes.

        Args:
            branches: The names of the branches. ``None`` means all. A dataset has a number for every slot,
                empty or not, so ``gb`` of a large fit may need more memory than you have: name
                the others, or use ``thin``.
            walker: One walker. ``None`` gives all of them.
            discard: See the class.
            thin: See the class.
            basis: ``"sampling"`` or ``"physical"``.

        Returns:
            xarray.Dataset: ``log_like`` and ``log_prior`` with the axes ``walker`` and ``iteration``,
            ``n_sources`` with the third axis ``branch``, and the parameters of every branch as in
            :meth:`Branch.to_xarray`. Their names begin with the branch: ``mbh_logM`` with the axis
            ``mbh_leaf``.

        Raises:
            ImportError: xarray is not installed (it comes with ``lisaanalysistools[arviz]``).
            NotInStore: See :meth:`Branch.samples`.
        """
        xarray = optional_import("xarray", "arviz")
        names = list(self) if branches is None else [branches] if isinstance(branches, str) \
            else list(branches)
        chosen = {name: self[name] for name in names}
        rows, walkers = self._rows(discard, thin), self._walkers(walker)
        axes = ("walker", "iteration")

        def whole(table):
            return table[walkers].to_numpy().T

        counts = self.n_sources(discard, thin)
        data = xarray.Dataset(
            {"log_like": (axes, whole(self.log_like(discard, thin)), {"long_name": "log-likelihood"}),
             "log_prior": (axes, whole(self.log_prior(discard=discard, thin=thin)),
                           {"long_name": "log-prior"}),
             "n_sources": ((*axes, "branch"), np.stack([whole(counts[name]) for name in self], axis=-1),
                           {"long_name": "number of sources"})},
            coords={"walker": walkers, "iteration": np.array(rows, dtype=int), "branch": list(self)},
            attrs={"basis": basis})
        for name, branch in chosen.items():
            part = branch.to_xarray(walker, discard, thin, basis)
            data.update(part.rename({each: f"{name}_{each}" for each in ("leaf", *part.data_vars)}))
        return data

    def to_arviz(self, branches=None, walker=None, discard=0, thin=1, basis="sampling"):
        """The run for `ArviZ <https://python.arviz.org>`_, version 1 or newer.

        ArviZ calls a walker a *chain* and an iteration a *draw*. Everything else is as in
        :meth:`to_xarray`, without the slots that are always empty.

        Args:
            branches: The names of the branches. ``None`` means all in which a slot is one source. That
                leaves out ``gb``, where the sources come and go: an R-hat of a slot means nothing
                there. A warning says so.
            walker: See :meth:`to_xarray`.
            discard: See :meth:`to_xarray`.
            thin: See :meth:`to_xarray`.
            basis: See :meth:`to_xarray`.

        Returns:
            xarray.DataTree: The group ``posterior`` has the parameters. The group ``sample_stats`` has
            ``lp``, which is the log-likelihood plus the log-prior, both of them, and ``n_sources``.

        Raises:
            ImportError: ArviZ is not installed (it comes with ``lisaanalysistools[arviz]``), or is
                older than version 1, which used a class of its own for its data.
            NotInStore: See :meth:`Branch.samples`.

        Example:
            .. code-block:: python

                import arviz as az

                data = run.to_arviz(discard=1000)
                az.summary(data, var_names=["mbh_logM", "mbh_Q"])
                az.plot_trace(data, var_names="mbh_logM")
        """
        arviz = optional_import("arviz", "arviz")
        if int(arviz.__version__.split(".")[0]) < 1:
            raise ImportError(f"to_arviz needs ArviZ 1 or newer, and this is {arviz.__version__}. Update "
                              'it with: pip install "lisaanalysistools[arviz]". to_xarray works with any.')
        if branches is None:
            branches, left_out = [], []
            for name, branch in self.items():
                counts = branch.n_sources(discard, thin).to_numpy()
                (branches if branch._slots_are_sources(counts) else left_out).append(name)
            if left_out:
                warnings.warn(f"{', '.join(left_out)} left out: the sources come and go, so a slot is not "
                              "one source. Name it in branches to have it all the same.", stacklevel=2)
        data = self.to_xarray(branches, walker, discard, thin, basis).rename(
            walker="chain", iteration="draw")
        whole = ["log_like", "log_prior", "n_sources"]
        posterior = data.drop_vars([*whole, "branch"])
        for axis in set(posterior.dims) - {"chain", "draw"}:
            posterior = posterior.dropna(axis, how="all")
        stats = data[whole].assign(lp=data.log_like + data.log_prior)
        xarray = optional_import("xarray", "arviz")
        return xarray.DataTree.from_dict(
            {"posterior": posterior, "sample_stats": stats})

    def convergence(self, walkers=None, discard=None, basis="sampling"):
        """How well the walkers agree, in one table: R-hat and the number of independent draws.

        Args:
            walkers: A list of walkers. ``None`` means all of them.
            discard: Leave out this many iterations at the beginning. By default, the second half of
                the last stage is used.
            basis: ``"sampling"`` or ``"physical"``.

        Returns:
            Convergence: ``print`` shows it, and ``table`` is the table;
            see :func:`lisatools.globalfit.compare.convergence`.
        """
        from .compare import convergence

        return convergence(self, walkers, discard=discard, basis=basis)

    # -- the noise and the grid -------------------------------------------

    def domain_settings(self):
        """The grid the run was analysed on.

        Returns:
            DomainSettingsBase: Usually :class:`~lisatools.domains.WDMSettings`.

        Raises:
            NotInStore: The store does not record it.
        """
        settings = self._read(
            lambda b: b.read_domain_settings(force_backend=self._force_backend))
        if settings is None:
            raise NotInStore("This store does not record the grid of the run.")
        return settings

    def orbits(self, file=None):
        """The orbits of the run, which its templates need.

        Args:
            file: The orbit file, if it does not come with lisatools. The store has its name and its
                sha256, not the positions.

        Returns:
            Orbits: An object of the class that the run used.

        Raises:
            NotInStore: The file is needed, or the store does not record the orbits.
            ValueError: ``file`` is not the one that the run used.
        """
        stored = self.record("data/orbits")
        cls = {c.__name__: c for c in (EqualArmlengthOrbits, ESAOrbits, L1Orbits)}.get(stored["class"])
        options = dict(frame=stored["frame"], force_backend=self._force_backend)
        if cls is not None and stored["comes_with_lisatools"]:
            if stored["armlength"] is not None:
                options["armlength"] = stored["armlength"]
            return cls(t0=stored["t0"], **options)
        if file is None or cls is None:
            raise NotInStore(f"The run used the orbits {self._orbit_file(stored)}, which are not in "
                             "the store. Pass that file: orbits(file=...)")
        if stored["sha256"] == LEFT_OUT:
            warnings.warn("This copy of a store does not say which orbit file the run used, so yours "
                          "is not checked.", stacklevel=2)
        elif file_digest(file) != stored["sha256"]:
            raise ValueError(f"{file} is not the orbit file of the run, which was "
                             f"{self._orbit_file(stored)}.")
        if stored["ltt_stride"] is not None:
            options["ltt_stride"] = stored["ltt_stride"]
        return cls(os.fspath(file), **options)

    @staticmethod
    def _orbit_file(stored):
        return f"{stored['class']} from the file {stored['file']!r} (sha256 {stored['sha256']})"

    def noise_model(self, link_delays=None, modulation=None, **kwargs):
        """The noise model of the run, rebuilt from what the store records.

        The store records the kind of instrument noise, the light travel times, the method for the
        wavelet variances, the TDI generation, and the spectral shape and the modulation of the
        galactic foreground. In a store from before the record, the TDI generation and the shapes
        are missing: then they are the defaults of the stock fits unless you pass others.

        Args:
            link_delays: Only for a run with unequal arms from before the store held the light
                travel times: what its noise model used, as a
                :class:`~lisatools.sensitivity.LinkDelayTable`, an array, or the L1 noise file. It
                is compared with the fingerprint in the store, and used in place of what the
                store holds.
            modulation: A :class:`~lisatools.sensitivity.GalForTimeModulation`, or its file, if
                the run used one that does not come with lisatools.
            **kwargs: Further arguments of
                :class:`~lisatools.sensitivity.CompositeSensitivityBackend`.

        Returns:
            CompositeSensitivityBackend: Called with a name and physical noise parameters, it
            returns the covariance. :meth:`sensitivity` does that for a walker.

        Raises:
            NotInStore: Something is needed that is not in the file.
            ValueError: ``link_delays`` or ``modulation`` is not what the run used, or the light
                travel times in the store are damaged.
        """
        from .engine import array_digest

        record = self._identity
        if not record:
            raise NotInStore("This store does not record its noise model.")
        kind = record["instrument_component"]
        if "instrument_component_cls" in kwargs:
            pass
        elif kind == "UnequalArmInstrumentNoise":
            if link_delays is None:
                link_delays = self._link_delays()
                if link_delays is None:
                    raise NotInStore(
                        "The run used the light travel times of unequal arms, which are not in "
                        "the store. Pass them: noise_model(link_delays=...), with a "
                        "LinkDelayTable, an array, or the L1 noise file.")
            else:
                if isinstance(link_delays, (str, os.PathLike)):
                    link_delays = LinkDelayTable.from_l1_file(
                        os.fspath(link_delays), stride=200, data_t0=record["data_t0"])
                tables = (link_delays.t, link_delays.ltts) \
                    if isinstance(link_delays, LinkDelayTable) else (link_delays,)
                if record["ltts_digest"] == LEFT_OUT:
                    warnings.warn("This copy of a store does not say which light travel times the "
                                  "run used, so yours are not checked.", stacklevel=2)
                elif array_digest(*tables) != record["ltts_digest"]:
                    raise ValueError(
                        "These light travel times are not the ones that the run used.")
            kwargs.update(instrument_component_cls=UnequalArmInstrumentNoise,
                          instrument_component_kwargs={"ltts": link_delays})
        elif kind != "InstrumentNoise":
            raise NotInStore(f"The run used the instrument noise {kind!r}, which the store "
                             "only names. Pass the class: instrument_component_cls=...")

        name = record.get("galfor_modulation")
        if name:
            if modulation is None:
                stored = self._read(lambda b: b.read_record("noise/foreground_modulation"))
                if stored is not None:
                    modulation = GalForTimeModulation(name, stored["t0"], table=stored["table"])
            if not isinstance(modulation, GalForTimeModulation):
                modulation = GalForTimeModulation(
                    os.fspath(modulation or name), t0=record["galfor_modulation_t0"])
            if modulation._given_table is None and not os.path.isfile(modulation.path):
                raise NotInStore(f"The run used the foreground modulation {name!r}, which does "
                                 "not come with lisatools. Pass it: modulation=...")
            if array_digest(modulation._table()) != record["galfor_modulation_digest"]:
                raise ValueError(f"{modulation.path} is not the modulation that the run used.")
            kwargs["galfor_modulation"] = modulation
        settings = json.loads(self._read(lambda b: b.read_record("noise/settings")) or "{}")
        for key in ("tdi_generation", "model_name", "instrument_fill_nans", "galfor_stochastic_fn",
                    "sgwb_stochastic_fn"):
            if isinstance(settings.get(key), (int, float, str)):
                value = settings[key]           # the shapes are known to lisatools by their name
                kwargs.setdefault(key, value.split(".")[-1] if isinstance(value, str) else value)
        return CompositeSensitivityBackend(
            self.domain_settings(), wdm_psd_method=record["wdm_psd_method"],
            force_backend=self._force_backend, **kwargs)

    def _link_delays(self):
        """The recorded light travel times, checked against the noise model they belong to."""
        stored = self._read(lambda b: b.read_record("noise/light_travel_times"))
        if stored is None:
            return None
        if (stored["ltts_digest"] != self._identity["ltts_digest"]
                or stored["links"] != [str(link) for link in UNEQUAL_ARM_LINKS]):
            raise ValueError(f"The light travel times in {self.path} do not belong to its noise "
                             "model.")
        return stored["delays"]

    def sensitivity(self, iteration=-1, walker=0, noise_model=None, **fixed):
        """The noise covariance of one walker at one iteration.

        Args:
            iteration: Counted from 0; negative numbers count from the end.
            walker: The walker.
            noise_model: The result of :meth:`noise_model`, which this calls when it is left out.
            **fixed: Physical parameters ``psd``, ``galfor`` or ``sgwb`` that the run did not
                sample, in place of those it recorded.

        Returns:
            SensitivityMatrix: The covariance on the grid of the run.

        Raises:
            NotInStore: The run did not sample the noise, or see :meth:`noise_model`.
        """
        row, walker = self._row(iteration), self._check_walker(walker)
        values = dict(fixed)
        for name in _NOISE:
            if name in self and name not in values:
                sampled = self[name]._source(row, walker, 0)
                values[name] = self[name]._to_physical(sampled[None], np.array([0]))[0]
        levels = self._read(lambda b: b.read_record("noise/fixed_levels")) or {}
        values = {**levels, **values}
        if "psd" not in values:
            raise NotInStore("The run kept the instrument noise fixed, and the store does not "
                             "record its level. Pass it: sensitivity(..., psd=[Soms_d, Sa_a]).")
        noise_model = noise_model or self.noise_model()
        return noise_model(f"walker_{walker}", values.pop("psd"),
                           **{f"{name}_params": value for name, value in values.items()})

    # -- the data and the residual ----------------------------------------

    def _snapshot(self):
        """The residual that the run wrote next to its store."""
        path = snapshot_path(self.path.replace("_extract.h5", ".h5"))   # or of a reduced copy
        if not os.path.isfile(path):
            raise NotInStore(
                "A store holds parameters, not data. The run writes its data and residual to "
                f"{os.path.basename(path)}, which is not next to the store.")
        return np.load(path)

    def data(self):
        """The data of the run, from the snapshot that it writes next to its store.

        Returns:
            DomainBase: The data in single precision, on the grid of :meth:`domain_settings`.

        Raises:
            NotInStore: There is no snapshot.
        """
        with self._snapshot() as snapshot:
            return self._signal(snapshot["data"])

    def _signal(self, array):
        settings = self.domain_settings()
        return settings.associated_class(array.astype(np.result_type(array, float)), settings)

    def residual(self, iteration=None, walker=None, data=None, signal_gen=None):
        """The data minus the template of every source of one walker.

        A run keeps the residual of one iteration in a snapshot next to its store. For another
        iteration, pass the data and the functions that make the templates.

        Args:
            iteration: Left out, it is the iteration of the snapshot. Negative numbers count from
                the end.
            walker: Left out, it is the walker with the highest likelihood in the snapshot.
            data: The data, a signal in any domain (:meth:`data` returns them).
            signal_gen: ``{branch: function}``; see :meth:`Branch.template`.

        Returns:
            DomainBase: The residual on the grid of :meth:`domain_settings`.

        Raises:
            NotInStore: The message says what is missing.
        """
        if signal_gen is None:
            with self._snapshot() as snapshot:
                row, best = int(snapshot["store_row"]), int(snapshot["walker"])
                if iteration is not None and self._row(iteration) != row:
                    raise NotInStore(
                        f"The snapshot holds iteration {row}, not {self._row(iteration)}. For "
                        "another one, pass data=run.data() and signal_gen={branch: function}.")
                walker = self._check_walker(best if walker is None else walker)
                walkers = list(snapshot["walkers"]) if "walkers" in snapshot else [best]
                if walker not in walkers:
                    raise NotInStore(f"The snapshot holds only walker {best}.")
                if row < self.iterations and not np.array_equal(
                        snapshot["lnl"], self.log_like(discard=row).loc[row]):
                    warnings.warn("The snapshot does not belong to this store: their "
                                  f"log-likelihoods at iteration {row} differ.", stacklevel=2)
                residual = snapshot["residuals"][walkers.index(walker)] \
                    if "residuals" in snapshot else snapshot["residual"]
            return self._signal(residual)

        row, walker = self._row(-1 if iteration is None else iteration), walker or 0
        settings = self.domain_settings()
        residual = copy.deepcopy(_on_grid(self.data() if data is None else data, settings))
        for name, branch in self.items():
            if name in _NOISE:
                continue
            for leaf in branch._live_leaves(row, self._check_walker(walker)):
                residual.add_signal(
                    branch.template(signal_gen.get(name), leaf, walker, row), sign=-1)
        return residual


# ----------------------------------------------------------------------
# One branch
# ----------------------------------------------------------------------


class Branch:
    """One type of source, or one part of the noise: ``run["gb"]``.

    A branch has a fixed number of *leaves*, the slots for its sources; a slot can be empty. In
    ``gb``, sources appear and disappear, so the same leaf is not the same source from one
    iteration to the next. In the other stock branches it is.

    Attributes:
        name (str): The branch.
        ndim (int): Sampled parameters per source.
        nleaves_max (int): Slots for sources.
        ntemps (int): Temperatures.
        backend (ModuleSubBackend | None): The reader of the branch's own part of the store,
            for what this class does not cover: ``run["gb"].backend.get_value("band_edges")``.
            ``None`` for a branch without one.
    """

    def __init__(self, run, name, *, ndim, nleaves_max, parameters, transform, problem):
        self.name, self.ndim, self.nleaves_max = name, ndim, nleaves_max
        self._run, self._parameters = run, parameters
        self._given_transform, self._problem = transform, problem
        self.backend = run.backend.sub_backend.get(name)
        self.ntemps = int(run._read(
            lambda b: b.sub_backend[name].reset_kwargs.get("ntemps", b.ntemps)
            if name in b.sub_backend else b.ntemps))

    def __repr__(self):
        return (f"Branch {self.name!r}: {self.ndim} parameters ({', '.join(self._parameters)}), "
                f"up to {self.nleaves_max} sources, {self.ntemps} temperatures")

    @property
    def transform(self):
        """The :class:`~eryn.utils.TransformContainer` to physical parameters.

        ``None`` when the sampled parameters are the physical ones. Raises :class:`NotInStore`
        when the store does not record it; pass it to :func:`open_store` then.
        """
        if self._problem is not None:
            raise NotInStore(str(self._problem))
        return self._given_transform

    def parameters(self, basis="sampling") -> list:
        """The names of the parameters, in the order of the columns.

        Args:
            basis: ``"sampling"`` for what the fit samples, ``"physical"`` for the input of the
                waveform. :meth:`units` gives their units.
        """
        if basis == "sampling":
            return list(self._parameters)
        if basis != "physical":
            raise ValueError(f"basis is 'sampling' or 'physical', not {basis!r}.")
        if self.transform is None:
            return list(self._parameters)
        return [str(name) for name in
                getattr(self.transform, "physical_names", self.transform.output_basis)]

    def units(self, basis="sampling") -> dict:
        """The unit of each parameter, ``""`` for those without one or without a known one.

        Args:
            basis: As for :meth:`parameters`.
        """
        names = self.parameters(basis)
        if basis == "physical" and self.transform is not None:
            units = getattr(self.transform, "physical_units", [""] * len(names))
        else:
            units = parameter_names(self.name, names, self._given_transform, self.ndim)[1]
        return dict(zip(names, units))

    def priors(self):
        """The prior of each sampled parameter.

        Returns:
            pandas.DataFrame: One row per parameter: ``unit``, ``prior`` (its kind; a joint prior
            names its parameters), ``low``, ``high`` and ``period``.

        Raises:
            NotInStore: The store is from before the record.
        """
        return self._run.record(f"branches/{self.name}/parameters").set_index("name")

    def _to_physical(self, values, leaves):
        """Sampled parameters ``[source, parameter]`` as physical ones."""
        if self.transform is None:
            return values
        if not len(values):
            return np.empty((0, len(self.parameters("physical"))))
        per_leaf = {} if self.transform.n_leaf_fills is None else {"leaf_inds": leaves}
        try:
            return self.transform.both_transforms(values, **per_leaf)
        except ModuleNotFoundError:
            optional_import("gbgpu", "gb")  # says how to install it
            raise

    def _source(self, row, walker, leaf):
        """The sampled parameters of one source."""
        chain, live = self._chain(range(row, row + 1), 0)
        if not (0 <= leaf < self.nleaves_max and live[0, walker, leaf]):
            raise NotInStore(f"{self.name!r} has no source in leaf {leaf} of walker {walker} at "
                             f"iteration {row}. There are sources in the leaves "
                             f"{np.flatnonzero(live[0, walker]).tolist()}.")
        return chain[0, walker, leaf]

    def _sub(self, read, stop=None):
        """``read(sub_backend)`` with the protection of :meth:`Store._read`."""
        if self.backend is None:
            raise NotInStore(self._run._no_sub_store.get(
                self.name, f"The branch {self.name!r} stores only its parameters."))
        try:
            return self._run._read(lambda b: read(b.sub_backend[self.name]), stop)
        except ValueError as exc:       # the backend says "No <name> in this backend."
            raise NotInStore(f"The store of {self.name!r}: {exc}") from None

    def _chain(self, rows, temperature):
        """``(chain, live)`` of these rows at one temperature: ``[row, walker, leaf(, par)]``."""
        if not 0 <= temperature < self.ntemps:
            raise IndexError(f"temperature {temperature}: {self.name!r} has {self.ntemps}.")
        pick = _slice(rows)
        if temperature and self.backend is not None:
            try:
                return self._sub(lambda sub: tuple(
                    sub.get_value(key, slice_vals=(pick, temperature)) for key in ("chain", "inds")),
                    rows.stop)
            except NotKept:
                kept = self.kept_iterations()
                raise NotInStore(
                    f"This store has the hot temperatures of {self.name!r} only for some iterations, "
                    f"among them the latest, {kept[-1]}. run[{self.name!r}].kept_iterations() lists "
                    "them" + (f"; with discard=0 and thin={kept[1] - kept[0]} you get evenly spaced "
                              "ones." if len(kept) > 2 else ".")) from None

        def read(backend):
            choice = dict(branch_names=[self.name], slice_vals=pick, temp_index=temperature)
            return backend.get_chain(**choice)[self.name], backend.get_inds(**choice)[self.name]

        chain, live = self._run._read(read, rows.stop)
        return chain, live & self._stored(rows, chain, live)[:, None, None]

    def kept_iterations(self) -> list:
        """The iterations that the store has at all temperatures.

        The cold chain, temperature 0, always has all. For the others, a run with
        ``general.hot_rows_every`` above 1 keeps only some and the latest.
        """
        def read(backend):
            with backend.open() as f:
                return kept_rows(f[backend.name], self.name, self._run.iterations).tolist()

        return self._run._read(read)

    def _stored(self, rows, chain, live):
        """Which rows have parameters. A copy that was made smaller lacks the older ones."""
        zero = np.flatnonzero(live.any(axis=(1, 2)) & ~chain.any(axis=(1, 2, 3)))
        stored = np.ones(len(chain), dtype=bool)
        if zero.size:
            def never_written(backend):
                with backend.open() as f:
                    data = f[backend.name]["chain"][self.name]
                    first = (0,) * (data.ndim - 1)
                    return [data.id.get_chunk_info_by_coord((rows[i], *first)).byte_offset is None
                            for i in zero]

            stored[zero] = ~np.array(self._run._read(never_written))
        if not stored.all():
            warnings.warn(
                f"The parameters of {self.name!r} are missing from {(~stored).sum()} iterations "
                "of this file. They are left out.", stacklevel=2)
        return stored

    def _live_leaves(self, row, walker):
        return np.flatnonzero(self._chain(range(row, row + 1), 0)[1][0, walker])

    def samples(self, walker=None, discard=0, thin=1, basis="sampling", temperature=0,
                inner_products=False):
        """The samples: one row per source, walker and iteration. Empty slots are left out.

        Args:
            walker: One walker. ``None`` gives all of them.
            discard: Leave out this many iterations at the beginning.
            thin: Then keep every ``thin``-th.
            basis: ``"sampling"`` for the parameters that the fit samples, ``"physical"`` for the
                ones that the waveform takes; see :meth:`parameters`.
            temperature: 0 is the cold chain, the samples of the posterior.
            inner_products: Add the columns ``d_h`` and ``h_h``, the inner products of the
                template with the data (without the other sources) and with itself. The square
                root of ``h_h`` is the optimal signal-to-noise ratio. They are NaN where the run
                did not record them, and belong to the cold chain.

        Returns:
            pandas.DataFrame: The columns ``iteration``, ``walker`` and ``leaf``, then one per
            parameter.

        Raises:
            NotInStore: The store does not record the way to physical parameters, or no
                iteration is complete.

        Example:
            .. code-block:: python

                table = run["mbh"].samples(discard=100, basis="physical")
                table[table.leaf == 0].groupby("walker")["m1"].mean()
        """
        rows, names, where, values = self._select(
            walker, discard, thin, basis, temperature, inner_products)
        table = self._run._pandas.DataFrame(values, columns=names)
        for i, (name, column) in enumerate(zip(
                ("iteration", "walker", "leaf"),
                (rows.start + rows.step * where[:, 0], where[:, 1], where[:, 2]))):
            table.insert(i, name, column)
        return table

    def _select(self, walker, discard, thin, basis, temperature, inner_products) -> tuple:
        """What :meth:`samples` and :meth:`to_xarray` return, before it gets its form.

        Returns:
            tuple: The iterations as a range, the names of the columns, the place ``[row, walker, leaf]``
            of every source, where ``row`` counts within the iterations, and its values ``[column]``.
        """
        names = self.parameters(basis)
        walkers = self._run._walkers(walker)
        if inner_products and temperature:
            raise ValueError("Inner products are stored for temperature 0 only.")
        rows = self._run._rows(discard, thin)
        extra = ["d_h", "h_h"] if inner_products else []
        step = max(1, _BLOCK_SIZE // (self._run.nwalkers * self.nleaves_max * self.ndim))
        where, parts = [np.empty((0, 3), dtype=int)], [np.empty((0, len(names + extra)))]
        for start in range(0, len(rows), step):
            block = rows[start:start + step]
            chain, live = self._chain(block, temperature)
            live = live & np.isin(np.arange(self._run.nwalkers), walkers)[:, None]
            index = np.argwhere(live)
            values = chain[live]
            if basis == "physical":
                values = self._to_physical(values, index[:, 2])
            if inner_products:
                stored = self._sub(lambda sub, pick=_slice(block): [
                    sub.get_value(key, slice_vals=pick) for key in extra], block.stop)
                values = np.column_stack([values, *(each[live] for each in stored)])
            index[:, 0] += start
            where.append(index)
            parts.append(values)
        return rows, names + extra, np.concatenate(where), np.concatenate(parts)

    def to_xarray(self, walker=None, discard=0, thin=1, basis="sampling", temperature=0,
                  inner_products=False):
        """The samples as a dataset with named axes, with the arguments of :meth:`samples`.

        Returns:
            xarray.Dataset: One variable per parameter, with the axes ``walker``, ``iteration`` and
            ``leaf``, and NaN where the slot of a source is empty. The attribute ``units`` of a
            variable is its unit.

        Raises:
            ImportError: xarray is not installed (it comes with ``lisaanalysistools[arviz]``).
            NotInStore: See :meth:`samples`.

        Example:
            .. code-block:: python

                data = run["mbh"].to_xarray(discard=100, basis="physical")
                data.m1.sel(leaf=0).mean("iteration")       # one number per walker
        """
        xarray = optional_import("xarray", "arviz")
        rows, names, where, values = self._select(
            walker, discard, thin, basis, temperature, inner_products)
        walkers, units = self._run._walkers(walker), self.units(basis)
        place = where[:, 1] - walkers[0], where[:, 0], where[:, 2]
        variables = {}
        for name, column in zip(names, values.T):
            full = np.full((len(walkers), len(rows), self.nleaves_max), np.nan)
            full[place] = column
            variables[name] = (("walker", "iteration", "leaf"), full,
                               {"units": units[name]} if units.get(name) else {})
        return xarray.Dataset(variables, attrs={"basis": basis}, coords={
            "walker": walkers, "iteration": np.array(rows, dtype=int),
            "leaf": np.arange(self.nleaves_max)})

    def to_csv(self, path, **selection):
        """Write :meth:`samples` as a text table.

        Args:
            path: The file.
            **selection: The arguments of :meth:`samples`.
        """
        self.samples(**selection).to_csv(path, index=False)

    def n_sources(self, discard=0, thin=1):
        """The number of sources.

        Returns:
            pandas.DataFrame: One row per iteration, one column per walker.
        """
        rows = self._run._rows(discard, thin)
        counts = self._run._read(lambda b: b.get_nleaves(
            branch_names=[self.name], slice_vals=_slice(rows), temp_index=0), rows.stop)
        return self._run._table(counts[self.name], rows)

    def _slots_are_sources(self, counts) -> bool:
        """Whether a slot is one source: not in ``gb``, unless all slots are full.

        Args:
            counts: The numbers of sources in the iterations and walkers in question.
        """
        return not isinstance(self.backend, GBHDFBackend) or bool((counts == self.nleaves_max).all())

    def _stored_log_prior(self, rows):
        """This branch's part of the log-prior ``[row, walker]``, or ``None`` if not stored."""
        per_leaf = isinstance(self.backend, PerLeafLadderHDFBackend)
        pick = (_slice(rows), slice(None), 0) if per_leaf else (_slice(rows), 0)
        try:
            values = self._sub(lambda sub: sub.get_value("log_prior", slice_vals=pick), rows.stop)
        except NotInStore:
            return None
        if not per_leaf:
            return values
        live = self._run._read(lambda b: b.get_inds(
            branch_names=[self.name], slice_vals=_slice(rows), temp_index=0), rows.stop)
        return np.where(live[self.name].swapaxes(1, 2), values, 0.0).sum(axis=1)

    def temperatures(self, iteration=-1):
        """The temperature ladder at one iteration.

        Args:
            iteration: Counted from 0; negative numbers count from the end.

        Returns:
            pandas.DataFrame: Inverse temperatures, 1 for the cold chain. One column per temperature;
            one row per source (``mbh``, ``emri``, ``sobbh``), per frequency band (``gb``,
            ``vgb``) or a single row.
        """
        row = self._run._row(iteration)
        rows = slice(row, row + 1)
        kind = self._ladder_of()
        if self.backend is None:
            betas = self._run._read(lambda b: b.get_betas(slice_vals=rows), row + 1)
        else:
            key = {"leaf": "betas_all", "band": "band_temps"}.get(kind, "betas")
            betas = np.atleast_2d(
                self._sub(lambda sub: sub.get_value(key, slice_vals=rows), row + 1)[0])
        pandas = self._run._pandas
        return pandas.DataFrame(betas, columns=pandas.RangeIndex(self.ntemps, name="temperature"),
                                index=pandas.RangeIndex(len(betas), name=kind)
                                if kind else pandas.Index(["all"]))

    def _ladder_of(self):
        """What has a temperature ladder of its own: ``"leaf"``, ``"band"`` or ``None`` (all)."""
        if isinstance(self.backend, PerLeafLadderHDFBackend):
            return "leaf"
        return "band" if isinstance(self.backend, GBHDFBackend) else None

    def acceptance(self, discard=0, split=False):
        """How often proposals were accepted, for every temperature.

        Args:
            discard: Leave out this many iterations at the beginning.
            split: One row per source or frequency band and temperature. Otherwise they are
                added up.

        Returns:
            pandas.DataFrame: For steps within the model (``in_model``), for sources added and
            removed (``rj``) and for swaps with the next hotter temperature (``swaps``): the
            number ``_proposed``, the number ``_accepted``, and the accepted fraction. The
            fraction is NaN where nothing was proposed.

        Raises:
            NotInStore: The branch does not store its own counts. ``run.backend.accepted`` has
                the accepted steps of the whole run.
        """
        rows = self._run._rows()
        band = self._ladder_of() == "band"
        keys = {"in_model": "band_num_{}", "rj": "band_num_{}_rj", "swaps": "band_swaps_{}"} \
            if band else {kind: kind + "_{}" for kind in ("in_model", "rj", "swaps")}
        columns = {}
        for kind, key in keys.items():
            proposed, accepted = (
                self._sub(lambda sub, name=key.format(what): sub.get_value(
                    name, slice_vals=_slice(rows)), rows.stop)
                for what in ("proposed", "accepted"))
            totals = _are_totals(proposed)
            for what, counts in (("proposed", proposed), ("accepted", accepted)):
                counts = np.atleast_2d(_added_up(counts, discard, totals))
                counts = counts if split else counts.sum(axis=0, keepdims=True)
                full = np.zeros((len(counts), self.ntemps), dtype=int)
                full[:, :counts.shape[1]] = counts      # the hottest has no partner to swap
                columns[f"{kind}_{what}"] = full
            with np.errstate(invalid="ignore", divide="ignore"):
                columns[kind] = columns[f"{kind}_accepted"] / columns[f"{kind}_proposed"]
        pandas = self._run._pandas
        index = pandas.RangeIndex(self.ntemps, name="temperature")
        if split and self._ladder_of():
            groups = pandas.RangeIndex(len(columns["in_model"]), name=self._ladder_of())
            index = pandas.MultiIndex.from_product([groups, index])
        return pandas.DataFrame({name: values.ravel() for name, values in columns.items()},
                                index=index)

    def template(self, signal_gen=None, leaf=0, walker=0, iteration=-1):
        """The template of one source on the grid of the run.

        Args:
            signal_gen: The function that makes the template from the sampled parameters, as the
                fit uses it: what you passed to ``add_branch``, or
                ``fit.source_info["mbh"].signal_gen`` of a built stock fit.
            leaf: The slot of the source.
            walker: The walker.
            iteration: Counted from 0; negative numbers count from the end.

        Returns:
            DomainBase: The template.

        Raises:
            NotInStore: ``signal_gen`` is missing, or the slot is empty.
        """
        if signal_gen is None:
            stored = self._run._read(lambda b: b.read_record("data/orbits"))
            raise NotInStore(
                f"A store holds parameters, not templates. Pass the function that makes the "
                f"template of {self.name!r} from its sampled parameters as signal_gen."
                + (f" The run used the orbits {self._run._orbit_file(stored)}; run.orbits() gives "
                   "them." if stored else ""))
        row, walker = self._run._row(iteration), self._run._check_walker(walker)
        values = self._source(row, walker, leaf)
        # As in the fit: only a transform with fixed values per source is applied beforehand.
        if self._problem is None and getattr(self.transform, "n_leaf_fills", None) is not None:
            signal = signal_gen(*self._to_physical(values[None], np.array([leaf]))[0],
                                apply_transform=False)
        else:
            signal = signal_gen(*values)
        return _on_grid(signal, self._run.domain_settings())


def _is_table(content) -> bool:
    return isinstance(content, list) and bool(content) and isinstance(content[0], dict)


def _slice(rows: range) -> slice:
    return slice(rows.start, rows.stop, rows.step)


def _on_grid(signal, settings) -> DomainBase:
    """``signal`` in the domain ``settings``."""
    return signal if signal.settings == settings else signal.transform(settings)


def _are_totals(proposed) -> bool:
    """Whether counters are running totals.

    A run with a separate process for saving stores running totals, any other run the counts of
    each iteration (:meth:`~lisatools.globalfit.state.ModuleSubState.reset_delta_counters`).
    Totals never go down and grow; counts of single iterations are equal or go up and down.
    """
    return bool(len(proposed) > 2 and (np.diff(proposed, axis=0) >= 0).all()
                and proposed[-1].sum() > proposed[0].sum())


def _added_up(counts, discard, totals):
    """The counts from iteration ``discard`` on."""
    if not totals:
        return counts[discard:].sum(axis=0)
    return counts[-1] - (counts[discard - 1] if discard else 0)

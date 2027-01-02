"""Will this fit run? Find out in minutes, before it waits in a queue or takes a GPU for hours.

:meth:`fit.check() <lisatools.globalfit.stock.base.StockGlobalFit.check>` and the command
``lisatools_globalfit --check`` go through a fit in the order of a real start, and say for each step
whether it is fine, and if not, what to do:

=============  ======================================================================================
settings       misspelt environment variables, settings that do not count, other settings on a rank
recipe         stages that are never reached, sources that no operator samples
ranks          which process computes which walkers, on which GPU
files          the folder of the run, the files it needs, the store of an earlier run
memory         what the residuals and the noise take, next to what is free
build          load the data, make the sources
start          residuals and log-likelihood of every walker; the sources are in synthetic data
operators      one iteration of every stage, with a check of the residuals after each operator
=============  ======================================================================================

The last three need the data and the GPU, and are left out with ``level="fast"``. They are a small run
of a copy of the fit (:class:`_Trial`), from where the real run would start, also when it goes on
from a store. The copy writes into a temporary folder in the place where the run will write. It is removed
at the end.

Under several MPI ranks every rank does its part. What the ranks found is put together after every
step, so the head prints one report, and all stop when one of them has failed. From the start of the
residuals on, a rank that fails cannot wait for the others, which are in the middle of a common
computation. Then it prints the report itself and ends the program on all ranks.
"""

from __future__ import annotations

import contextlib
import functools
import gc
import importlib.util
import io
import logging
import os
import shutil
import sys
import tempfile
import threading
import time
import traceback
import typing

import h5py
import numpy as np

from ..testing import Report
from ..utils import stagetimer
from ..utils.env_register import (
    FLAG,
    REGISTER,
    default_of,
    read_env,
    unknown_variables,
    without_effect,
)
from ..utils.utility import asnumpy
from .branchview import NOISE_BRANCHES, BranchView, allowed_difference, can_be_built, check_residual
from .communication.fakecomm import FakeAbort
from .communication.fanout import RemoteWorkerError
from .communication.ranks import RankRole, build_layout, prepare_rank, self_comm
from .hdfbackend import GFHDFBackend, _validate_resume_readable
from .memwatch import read_meminfo
from .moves import FunctionOperator
from .moves.globalfitmove import GFCombineMove, MaxLogLCombineMove
from .recipe import _named_branches, iter_move_tree
from .run import GlobalFit, _materialized_moves, _rss_mb, check_store_noise_model
from .run_record import SAME_LOG_LIKE, check_data, check_log_like
from .state import PerLeafLadderState

__all__ = ["CheckReport", "check_fit"]

GB = 1e9
LEVELS = ("all", "first", "fast")
#: A stage runs a second time if the first iteration took less than this many seconds. The first one also
#: compiles code and builds tables, so that the second gives the better time.
QUICK = 60.0
#: A source of a lower signal-to-noise ratio cannot be found in the noise.
FAINT = 8.0
#: Files that a run reads and does not make: the setting, and when it is used (``data_mode``).
_FILES = (("general.mojito_data_path", "mojito"), ("general.noise_file", "mojito"),
          ("general.ldc_source_file", "sangria"), ("general.past_file_for_start", None),
          ("general.galfor_modulation_path", None), ("gb.warm_start_components", None),
          ("mbh.source_warm_start_store", None), ("emri.source_warm_start_store", None),
          ("sobbh.source_warm_start_store", None))


class CheckReport(Report):
    """What :func:`check_fit` found. ``print(report)`` shows it, ``report.ok`` is false if something failed.

    Attributes:
        title (str): What was checked.
        findings (list): The lines, each a :class:`~lisatools.testing.Finding` with the status ``"ok"``,
            ``"warning"``, ``"FAILED"`` or ``"not checked"``.
        table (list): Lines of text: the time of every operator, the time and the room that the run needs.
        details (str): The traceback of what failed.
        seconds (dict): ``{stage: {operator: seconds of one run of it}}``.
    """

    _width = 11

    def __init__(self, title: str):
        super().__init__(title)
        self.table: typing.List[str] = []
        self.details = ""
        self.seconds: typing.Dict[str, typing.Dict[str, float]] = {}

    @property
    def verdict(self) -> str:
        """The last line: whether to start the run."""
        if not self.ok:
            return f"FAILED: {', '.join(self.failed())}. This run would stop or go wrong. Nothing was started."
        warnings = sum(f.status == "warning" for f in self.findings)
        said = f" Read the {f'{warnings} warnings' if warnings > 1 else 'warning'} first." if warnings else ""
        rest = _list(dict.fromkeys(f.check for f in self.findings if f.status == "not checked"))
        whole = any(f.check == "operators" and f.status == "ok" for f in self.findings)
        return ("This fit can run." if whole else "No problem found so far.") + said + (
            f" Not checked: {rest}." if rest else "")

    def __str__(self) -> str:
        return "\n".join([self.title, *(self._show(f) for f in self.findings), *self._end()])

    def __repr__(self) -> str:
        return f"<CheckReport: {self.verdict}>"

    def _end(self):
        """What is printed after the lines."""
        out = ["", *self.table] if self.table else []
        if self.details:
            out += ["", self.details.rstrip()]
        return [*out, "", f"{self.verdict} ({self._seconds:.0f} s)"]


class _Found(Exception):
    """Something is wrong; the message says what, in full."""


def check_fit(fit, comm=None, *, level: str = "all", keep: typing.Optional[str] = None, show=print) -> CheckReport:
    """Check whether a fit will run, without touching its store. See the top of this module.

    Args:
        fit (StockGlobalFit): The fit, as you would run it. It is not built: the check works on a
            copy. Under several ranks it gets its walkers and its GPU here, as in ``fit.run()``, which can
            be called afterwards. Or a function that makes the fit: an error in it is then part
            of the report.
        comm (mpi4py.MPI.Comm, optional): As in ``fit.run()``. Default: all ranks. Every rank calls
            this function.
        level (str): ``"all"``: everything. ``"first"``: of the operators only those of the stage in which the
            run would begin. ``"fast"``: stop before the data are loaded. It takes seconds, and needs
            neither data nor a GPU.
        keep (str, optional): Folder in which the files of the check stay, in a new folder for each check.
            Default: they are removed.
        show (callable, optional): Gets every line as soon as it is known, on the first rank. ``None``:
            say nothing.

    Returns:
        CheckReport: The same on every rank.

    Raises:
        ValueError: ``level`` is none of the three.
    """
    if level not in LEVELS:
        raise ValueError(f"level is one of {', '.join(LEVELS)}, not {level!r}")
    if comm is None:
        try:
            from mpi4py import MPI
        except (ImportError, RuntimeError):     # RuntimeError: there is no MPI library
            comm = self_comm()
        else:
            comm = MPI.COMM_WORLD
    return _Check(fit, comm, level, keep, show).run()


class _Check:
    """One check: the report so far, and what one step finds out for the next."""

    def __init__(self, fit, comm, level, keep, show):
        self.fit, self.comm, self.level, self.keep = fit, comm, level, keep
        # to the screen as it is now: during the trial, what is printed goes into a file
        self.show = functools.partial(print, file=sys.stdout, flush=True) if show is print else show
        self.rank, self.size = int(comm.Get_rank()), int(comm.Get_size())
        self.report = CheckReport("")
        self.layout = self.resolved = self.trial = self.folder = None
        self.store = None                   # the store that the run would go on from
        self.grid = None                    # of the data
        self.looks: typing.List[_Look] = []
        self.loops: typing.Dict[str, typing.Optional[int]] = {}
        self.seconds: typing.Dict[str, typing.List[dict]] = {}
        self.found: typing.List[tuple] = []     # during the trial, by this rank: name, status, text, details
        self.gpu = None

    # -- the steps, one after the other --------------------------------------------

    def run(self) -> CheckReport:
        from .stock import StockGlobalFit

        numbers = np.random.get_state()
        made = self.fit if isinstance(self.fit, StockGlobalFit) else None
        try:
            if made is None:
                self.step("settings", self.make_the_fit)
            if not self.report.failed():
                self.report.title = self.title()
                self.say(self.report.title)
                self.cheap_steps()
            self.long_steps()
        finally:
            self.clean_up()
            np.random.set_state(numbers)
        self.report._seconds = self.comm.bcast(time.perf_counter() - self.report._start, root=0)
        self.say("\n".join(self.report._end()))
        return self.report

    def cheap_steps(self):
        self.everybody = self.comm.allgather(_all_settings(self.fit))
        self.step("settings", self.settings)
        self.step("recipe", self.recipe)
        if any(settings != self.everybody[0] for settings in self.everybody):
            self.add("ranks, files, memory", [[("not checked", "the ranks have different settings")]])
            return          # what they do together needs the same ones
        self.step("ranks", self.ranks)
        self.step("settings", self.resolve)
        self.step("files", self.make_a_folder, head=True)
        self.folder = self.comm.bcast(self.folder, root=0)
        self.step("files", self.files)
        self.step("files", self.room, head=True)
        self.step("files", self.earlier_run, head=True)
        self.store = self.comm.bcast(self.store, root=0)
        if self.layout is not None:
            self.step("memory", self.memory)

    def long_steps(self):
        if self.report.failed() or self.level == "fast":
            why = "a step before this one failed" if self.report.failed() else "the fast check ends here"
            self.add("build, start, operators", [[("not checked", why)]])
            return
        self.gpu = _GpuMemory(self.gpus())
        with _quiet(os.path.join(self.folder, f"screen.rank{self.rank}.log")):
            self.step("build", self.build)
            if self.report.failed():
                self.add("start, operators", [[("not checked", "the build failed")]])
                return
            self.go()
        for line in self.comm.bcast(self.found, root=0):
            if self.rank != 0:      # the head has done it
                self.put(*line)
        if self.report.failed() == ["start"]:
            self.add("operators", [[("not checked", "the start failed")]])
        self.peaks = self.comm.allgather((_rss_mb() * 2**20, self.gpu.stop()))
        if not self.report.failed():
            self.step("operators", self.summarize, head=True)
            self.step("residuals", self.residuals, head=True)
            self.report.table, self.report.seconds = self.comm.bcast((self.report.table, self.report.seconds), root=0)

    def step(self, name, function, head=False):
        """Run one step on every rank, or on the head, and put into the report what they found.

        All ranks get the lines of all others here. So ``function`` must not wait for other ranks itself,
        unless it fails on all of them or on none.
        """
        lines = []
        try:
            if self.rank == 0 or not head:
                lines = function() or []
        except FakeAbort:
            raise
        except _Found as error:
            lines = [("FAILED", str(error))]
        except Exception as error:  # noqa: BLE001 - it is what the check is for
            lines = [("FAILED", _in_words(error), traceback.format_exc())]
        self.add(name, self.comm.allgather(lines), name_the_ranks=not head)

    def add(self, name, answers, name_the_ranks=True):
        """Add the lines of every rank: what is fine as the head says it, and every problem once.

        Args:
            name: The step.
            answers (list): For each rank a list of ``(status, text)`` or ``(status, text, details)``.
            name_the_ranks: Say which ranks have a problem, if it is not all of them.
        """
        who: typing.Dict[tuple, list] = {}
        for rank, lines in enumerate(answers):
            for status, text, *details in lines:
                if status != "ok" or rank == 0:
                    who.setdefault((status, text), ("".join(details), []))[1].append(rank)
        for (status, text), (details, ranks) in who.items():
            if name_the_ranks and status != "ok" and len(ranks) < len(answers):
                text = f"rank{_s(ranks)} {_list(ranks)}: {text}"
            self.put(name, status, text, details)

    def put(self, name, status, text, details=""):
        """Put a line into the report. The head says it."""
        self.report._add(name, status, text)
        self.report.details = self.report.details or details
        self.say(self.report._show(self.report.findings[-1]))

    def say(self, text):
        if self.rank == 0 and self.show is not None:
            self.show(text)

    def title(self):
        general, n = self.fit.general, self.size
        name = type(self.fit).option_name or type(self.fit).__name__
        return (f"Check of {name}: {n} process{'es' if n > 1 else ''}, {general.nwalkers} walkers, "
                f"{general.num_iterations} iterations")

    # -- 1. the settings -----------------------------------------------------------

    def make_the_fit(self):
        """Call the function that makes the fit. Of what it prints, only the warnings are for here."""
        with _quiet() as said:
            self.fit = self.fit()
        return [("warning", line.partition("WARNING")[2].lstrip(": ")) for line in said.getvalue().splitlines()
                if "WARNING" in line]

    def settings(self):
        """Variables that do nothing, settings that do not count, and ranks with other settings."""
        unknown = unknown_variables()
        found = [("FAILED", f"{why} Correct it, or unset it.") if name in unknown else ("warning", why)
                 for name, why in without_effect().items()]
        found += [("warning", text) for text in _settings_that_do_not_count(self.fit)]
        head, *others = self.everybody
        for rank, theirs in enumerate(others, start=1):
            other = [f"{name} is {theirs.get(name, 'not set')}, and {head.get(name, 'not set')} on rank 0"
                     for name in {**head, **theirs} if head.get(name) != theirs.get(name)]
            if other:
                more = f", and {len(other) - 4} more" if len(other) > 4 else ""
                found.append(("FAILED", (
                    f"rank {rank} has other settings: {'; '.join(other[:4])}{more}. Every process has to get the same "
                    "variables, also on another computer.")))
        if not any(status == "FAILED" for status, _ in found):
            found.append(("ok", f"the branches are {', '.join(self.fit.branches) or 'none'}. To see all settings: "
                                "fit.describe(full=True)"))
        return found

    def resolve(self):
        """Derive what the build derives from the settings: the source of the data, and the grid."""
        copy = self.fit()
        for name, value in (("use_gpu", False), ("gpus", None)):    # a look at the numbers is all
            if hasattr(copy.general, name):
                setattr(copy.general, name, value)
        self.resolved = general = copy.make_general_settings()
        spec, dt = general.domain_settings, general.dt
        if spec is None or general.Tobs is None or dt is None:
            return
        self.grid = spec
        if not hasattr(spec, "basis_shape_active"):
            self.grid = spec(times=np.arange(int(round(general.Tobs / dt))) * dt, dt=dt, force_backend="cpu")

    # -- 2. the recipe --------------------------------------------------------------

    def recipe(self):
        """Stages and sources that would wait in vain."""
        fit = self.fit()        # the default operators go into a copy
        missing = fit.recipe.add_default_operators(fit)
        stages, run = fit.recipe.stages, fit.recipe.stages_that_run()
        if not stages:
            raise _Found("The recipe has no stage. Add an operator: fit.add_operator(...).")
        found = [("FAILED", f"no operator samples {name!r}, which was added with fit.add_branch. Add one: "
                            f"fit.add_operator(..., branch={name!r}).") for name in missing]
        for stage in stages:
            if not stage.operators:
                found.append(("FAILED", f"the stage {stage.name!r} has no operators. Add one, or take the stage out: "
                                        f"fit.recipe.pop_stage({stage.name!r})."))
            found += [("FAILED", (
                f"the operator {op.name!r} in the stage {stage.name!r} samples {op.branch!r}, which this fit does not "
                f"have. Its branches: {', '.join(fit.branches) or 'none'}."))
                for op in stage.operators if op.branch is not None and op.branch not in fit.branches]
        if late := [stage.name for stage in stages[len(run):]]:
            found.append(("warning", (
                f"{', '.join(late)} never run{'' if _s(late) else 's'}: {run[-1].name!r} comes before, and a stage of "
                "kind 'pe' does not end. Put it last.")))
        sampled, silent = set(), []
        for op in (op for stage in run for op in stage.operators):
            names = _named_branches(op) | {name.split("_")[0] for name in getattr(op, "inner_names", ())}
            sampled |= names
            silent += [] if names else [op.name]
        if getattr(fit.general, "joint_noise_move", False) and sampled & set(NOISE_BRANCHES):
            sampled |= set(NOISE_BRANCHES)
        still = [name for name in fit.branches if name not in sampled and name not in missing]
        if still and silent:
            found.append(("not checked", (
                f"whether an operator samples {', '.join(still)}: {', '.join(silent)} do not say which branch they "
                "sample (branch=...)")))
        elif still:
            found.append(("warning", (
                f"no operator samples {', '.join(still)}: what is there stays where it starts, and its templates stay "
                "subtracted. Add an operator, or leave the branch out with fit.remove_branch(...).")))
        if not any(status == "FAILED" for status, _ in found):
            found.append(("ok", " -> ".join(f"{stage.name} ({_list(stage.operator_names(), 3)})" for stage in run)))
        return found

    # -- 3. who does what -------------------------------------------------------------

    def ranks(self):
        """The walkers and the GPUs of every process."""
        fit, general = self.fit, self.fit.general
        if self.level != "fast" and self.size > 1 and not fit.built:
            prepare_rank(fit, self.comm)        # before anything uses the GPU
        pool = list(getattr(general, "gpus", None) or [])
        self.layout = layout = getattr(fit, "rank_layout", None) or build_layout(
            self.comm, int(general.nwalkers), pool, gpus_per_rank=getattr(general, "gpus_per_rank", None),
            ranks_per_gpu=int(getattr(general, "ranks_per_gpu", None) or 1),
            ranks_per_block=getattr(general, "ranks_per_block", None), main_rank=int(fit.main_rank))
        found = [("warning", note) for note in layout.notes]
        idle = [r for r, place in layout.placements.items() if place.role == RankRole.SPARE]
        if idle:
            found.append(("warning", f"rank{_s(idle)} {_list(idle)} get no walkers and nothing to do. Unset "
                                     "GF_LEGACY_RANK_LAYOUT to let every process compute."))
        if (layout.n_compute > 1 and not pool and getattr(general, "use_gpu", None)
                and "," in (read_env("CUDA_VISIBLE_DEVICES") or ",")):      # not one that the queue has chosen
            found.append(("warning", (
                f"GPUS is not set, so all {layout.n_compute} processes that compute take the first GPU that they see. "
                "Name those of one computer: GPUS=0,1,2,3.")))
        if layout.is_single():
            gpus = self.gpus()
            unknown = not gpus and self.level == "fast" and getattr(general, "use_gpu", None) is None
            text = f"one process computes all {layout.nwalkers} walkers, on " + (
                f"GPU {_list(gpus)}" if gpus else
                "the CPU, or the first GPU if there is one" if unknown else "the CPU")
        else:
            text = f"{layout.n_compute} processes compute, with {layout.block} walker{_s([0] * layout.block)} each"
        if layout.saver_rank != layout.head_rank:
            text += f"; rank {layout.saver_rank} saves"
        if layout.size > 1:     # the table of the log, without the last two columns
            places = layout.describe().splitlines()[1:1 + layout.size]
            text += "\n" + "\n".join(line.strip().split(" block=")[0] for line in places)
        return [*found, ("ok", text)]

    def gpus(self):
        """The GPUs of this process, as it counts them: the first one if none is named, as in the build."""
        general = self.fit.general
        wanted, named = getattr(general, "use_gpu", None), list(getattr(general, "gpus", None) or [])
        if wanted is None and self.level != "fast":         # the fast check does not look for one
            from .stock.erebor.common import cupy_available

            wanted = cupy_available()
        return (named or [0]) if wanted else named if wanted is None else []

    # -- 4. files and folders ------------------------------------------------------------

    def make_a_folder(self):
        """Make the folder of the check where the one of the run will be, which tries that place."""
        if self.keep is not None:
            os.makedirs(self.keep, exist_ok=True)
            self.folder = tempfile.mkdtemp(prefix="check_", dir=os.path.abspath(self.keep))
            return [("ok", f"the files of this check stay in {self.folder}")]
        wanted = self.fit.general.file_store_dir
        place = _existing(wanted)
        if self.level == "fast" and place == os.path.abspath(os.sep):
            return [("warning", f"nothing of the folder of the run, {wanted!r}, is there on this machine")]
        try:
            self.folder = tempfile.mkdtemp(prefix="lisatools_check_", dir=place)
        except OSError as error:
            raise _Found(f"the folder of the run, {wanted!r}, cannot be made or written: {error}. Choose another one: "
                         "general.file_store_dir, FILE_STORE_DIR.") from error

    def files(self):
        """Does this process see the folder, and the files that the run reads?"""
        found = []
        if self.folder is not None and not os.path.isdir(self.folder):
            found.append(("FAILED", (
                f"this process does not see the folder that rank 0 has made in {os.path.dirname(self.folder)}. The "
                "folder of a run has to be on a disk that all computers share.")))
        missing, where = ("warning", " on this machine.") if self.level == "fast" else ("FAILED", ".")
        for setting, path in _missing_files(self.fit, self.resolved):
            found.append((missing, f"{setting} is {path!r}, which is not there{where}"))
        mode, folder = (getattr(self.fit.general, name, None) for name in ("data_mode", "mojito_data_path"))
        if self.resolved is not None and mode != getattr(self.resolved, "data_mode", mode):
            asked = folder != default_of("MOJITO_DATA_PATH")        # somebody has named the folder
            found.append((missing if asked else "warning", (
                f"the data would be {self.resolved.data_mode} ones, and not {mode}: there is no folder {folder!r}. Set "
                f"MOJITO_DATA_PATH, or DATA_MODE={self.resolved.data_mode} if that is what you want.")))
        return found

    def room(self):
        """How much room is there for the store? How much it needs is known after an iteration."""
        if self.folder is None:
            return
        free = shutil.disk_usage(self.folder).free
        if free < GB:
            raise _Found(f"only {_size(free)} are free in the folder of the run.")
        return [("ok", f"{self.fit.general.file_store_dir!r} can be written, {_size(free)} are free")]

    def earlier_run(self):
        """A store in the folder of the run: does the run go on from it?"""
        general = self.fit.general
        path = general.main_file_path
        if not os.path.exists(path):
            return [("ok", "a new run: there is no store yet")]
        try:
            _validate_resume_readable(path)
        except Exception as error:  # noqa: BLE001 - a damaged file fails in many ways
            backup = path[:-3] + "_running_backup_copy.h5"
            try:
                _validate_resume_readable(backup)
            except Exception:  # noqa: BLE001
                raise _Found(f"the store {path} is damaged ({type(error).__name__}: {error}), and there is no good "
                             "copy beside it. Move it away to start a new run.") from None
            self.store = backup
            return [("warning", (
                f"the store {path} is damaged ({type(error).__name__}). The run will go on from the copy beside it, "
                f"{os.path.basename(backup)}, and keep the damaged file."))]
        backend = GFHDFBackend(path)
        rows = int(backend.iteration) if backend.initialized else 0
        if not rows:
            return [("ok", f"a new run: {path} is there, and has no rows")]
        self.store = path
        stored = int(backend.nwalkers)
        if stored != int(general.nwalkers):     # the other numbers are known after the build
            raise _Found(f"{path} has {rows} rows with {stored} walkers, and this run has {general.nwalkers}. Set "
                         f"NWALKERS={stored} to continue it, or choose another folder (FILE_STORE_DIR).")
        return [("ok", f"the run goes on from row {rows} of {path}")]

    # -- 5. memory ------------------------------------------------------------------------

    def memory(self):
        """What the residuals and the noise take for the walkers of this process, and what is free.

        The numbers are those of the page "Memory and scaling": 3 numbers for each pixel for the residual, and 19
        for the noise.
        """
        from ..domains import WDMSettings

        place = self.layout.placements[self.rank]
        if place.w1 == place.w0:
            return
        if not isinstance(self.grid, WDMSettings):
            return [("not checked", "there is an estimate for a wavelet grid only")]
        pixels = int(np.prod(self.grid.basis_shape_active))
        channels = int(getattr(self.resolved, "nchannels", 3))
        each = 8 * pixels * (channels + 2 * channels**2 + 1)
        beside = [p for p in self.layout.placements.values() if p.node == place.node and p.w1 > p.w0]
        if place.devices:
            beside = [p for p in beside if set(p.devices) & set(place.devices)]
        walkers = sum(p.w1 - p.w0 for p in beside)
        need = each * walkers
        gpus = self.gpus()
        free = (None if self.level == "fast" else _free_on(gpus)) if gpus else _free_on_the_host()
        free, is_free = free if isinstance(free, tuple) else (free, "free")
        where = f"on GPU {_list(place.devices or gpus)}" if gpus else "in the main memory"
        text = (f"{pixels:,} pixels: {_size(each)} for the residual and the noise of a walker, {_size(need)} for the "
                f"{walkers} {where}, and for a moment twice that")
        text += f"; {is_free}: {_size(free)}" if free is not None else ""
        extra = []
        if "gb" in self.fit.branches:
            gb = self.fit.gb
            layers = getattr(gb, "wdm_band_slab_layers", None)
            if layers:
                arrays = 2 * channels + (0 if getattr(gb, "psd_shared_mirror", False) else channels**2)
                window = 8 * arrays * int(layers) * self.grid.basis_shape_active[-1]
                text += (f". The {gb.n_subbands} windows for galactic binaries (gb.n_subbands) can take another "
                         f"{_size(window * gb.n_subbands)}")
            else:
                extra.append("the windows for galactic binaries (gb.n_subbands)")
            extra.append("the map for their births")
        extra += ["5.1 GB of amplitudes for EMRIs in every process"] if "emri" in self.fit.branches else []
        text += f". Not in it: the data, waveforms and tables{', ' + ', '.join(extra) if extra else ''}."
        found = []
        if free is not None and 2 * need > free:
            found.append(("FAILED" if need > free and self.level != "fast" else "warning",
                          f"the residuals and the noise of {walkers} walkers take {_size(need)} {where}, for a moment "
                          f"twice that; {is_free}: {_size(free)}. Use fewer walkers on it, or a narrower band "
                          "(general.min_freq, general.max_freq)."))
        return [*found, ("ok", text)]

    # -- 6. the start -------------------------------------------------------------------------

    def build(self):
        """Load the data and make the sources, in a copy of the fit that writes into the folder of the check."""
        start = time.perf_counter()
        self.trial = trial = self.fit(file_store_dir=os.path.join(self.folder, "run"))
        for name in ("rank_layout", "rank", "rank_device_mode"):
            if name in vars(self.fit):
                vars(trial)[name] = vars(self.fit)[name]
        general = trial.general
        for name, value in dict(
                make_diagnostic_plots=False, submission_parent_folder=None, progress=False, verbose=False,
                stage_timing="exact" if self.gpus() else "on", num_iterations=2 * len(trial.recipe.stages) + 2).items():
            if hasattr(general, name):
                setattr(general, name, value)
        if getattr(getattr(trial, "gb", None), "fstat_fit_dir", ""):
            trial.gb.fstat_fit_dir = ""         # that of the run stays as it is
        self.put_looks_between_the_operators(trial)
        trial.build()
        info = trial.general_info
        return [("ok", f"{type(info.data_processor).__name__} loaded {info.Tobs / 86400:.3g} days of data "
                       f"({time.perf_counter() - start:.0f} s)")]

    def put_looks_between_the_operators(self, trial):
        """Let every operator run in every iteration, one after the other, and look at the residual after each."""
        trial.recipe.add_default_operators(trial)
        for stage in trial.recipe.stages:
            for option in ("random_choice", "weighted_cycle", "move_weights", "leg_ends", "move_every"):
                stage.combine_kwargs.pop(option, None)
            if "legs" in stage.step_kwargs:
                stage.step_kwargs["legs"] = False
            operators = []
            for op in stage.operators:
                op.every = 1
                operators.append(op)
                if not self.layout.replica_mode:        # a function does not run there
                    self.looks.append(_Look(stage.name, op.name, self.layout.block_of(self.rank)[0]))
                    operators.append(
                        FunctionOperator(self.looks[-1], name=f"look_after_{op.name}", sync_log_like=False))
            stage.operators[:] = operators

    def go(self):
        """The start and the operators. All ranks are in it together."""
        run = None
        try:
            run = _Trial(self.trial, self.comm, self)
            run.run_global_fit()
        except FakeAbort:
            raise
        except Exception as error:  # noqa: BLE001
            self.find(*self.what_failed(run, error, traceback.format_exc()))
            if self.size > 1 and not (run is not None and run.ready):
                self.stop_all()
            if self.size > 1:       # the others wait for the next command of the head
                run.fanout is None or run.fanout.stop()
                if run.results_rank != run.main_rank:
                    self.comm.send({"finish_run": True}, dest=run.results_rank)
        finally:
            if run is not None:
                with contextlib.suppress(Exception):
                    run._release_rank_gpu_pool()
                run.close("The check is over.")

    def what_failed(self, run, error, details):
        """One line for the report: where it was, and what happened."""
        rank = f"rank {self.rank}: " if self.size > 1 else ""
        if run is not None and run.role == RankRole.SAVER:
            return "operators", "FAILED", f"{rank}the process that saves has stopped: {_in_words(error)}", details
        if run is None or not run.started:
            first = self.first_log_like
            if first is not None and not np.all(np.isfinite(first)):     # which is why it went wrong later
                return "start", "FAILED", self.not_finite(run, first), ""
            return ("start", "FAILED", str(error), "") if isinstance(error, _Found) else (
                "start", "FAILED", rank + _in_words(error), details)
        text, known = _in_words(error), isinstance(error, _Found)
        if isinstance(error, RemoteWorkerError):
            rank, known = f"rank {error.rank}: ", error.error.get("type") == _Found.__name__
            text, details = f"{error.error.get('type')}: {error.error.get('msg')}", error.remote_traceback or details
        if known:
            return "operators", "FAILED", rank + (error.error["msg"] if hasattr(error, "error") else str(error)), ""
        stage = run.recipe.current_recipe_step["name"]
        one = next((look.operator for look in self.looks if look.stage == stage and not look.ran), None)
        return "operators", "FAILED", f"{rank}stage {stage}{f', operator {one}' if one else ''}: {text}", details

    first_log_like = None

    def not_finite(self, run, log_like):
        """Which walkers have no log-likelihood, and why, as far as this process can tell."""
        bad = np.flatnonzero(~np.isfinite(log_like))
        ranks = sorted({self.layout.owner_of(w)[0] for w in bad})
        text = (f"the log-likelihood of walker{_s(bad)} {_list(bad)} is not a finite number"
                + (f" (rank {_list(ranks)})" if self.size > 1 else ""))
        mine = [w - self.layout.block_of(self.rank)[0] for w in bad if self.layout.owner_of(w)[0] == self.rank]
        containers = getattr(run, "acs", None) or getattr(run, "containers", None)
        if mine and containers is not None:
            noise = containers[int(mine[0])].sens_mat
            residual = np.isfinite(asnumpy(containers[int(mine[0])].data.arr)).all()
            text += "" if residual else ": its residual has such numbers, so the data or a template has them"
            text += "" if np.isfinite(asnumpy(noise.invC)).all() else (
                ": the inverse of its noise has such numbers. Is min_freq too low, or a noise parameter zero?")
        return text + "."

    def look_at_the_start(self, run):
        """The log-likelihood of every walker, compared with the store or with what synthetic data have to give."""
        now = np.asarray(run.start_log_like)
        if not np.all(np.isfinite(now)):
            raise _Found(self.not_finite(run, now))
        text = f"log-likelihood of the walkers: {_range(now, '.1f')}"
        if run.stored is not None:
            backend, stored = run.stored
            check_log_like(backend, run.curr.general_info, stored, now)     # it stops some runs
            off = float(np.max(np.abs(now - stored)))
            if not off <= SAME_LOG_LIKE:
                self.find("start", "warning", (
                    f"the log-likelihood of the last stored row is another one now: the largest difference is "
                    f"{off:.3g}, and up to {SAME_LOG_LIKE:g} is normal. Have the data, the templates or lisatools "
                    "changed?"))
            text += f"; row {int(backend.iteration)} of the store gives the same up to {off:.2g}"
        elif getattr(run.curr.general_info, "data_mode", None) == "synthetic":
            shares, faint = {}, []
            for name, sources in _share_in_the_data(run).items():
                shares[name] = [share for share, snr in sources if snr >= FAINT]
                if not shares[name]:        # the noise alone can look like one of them, or like ten
                    faint.append(name)
                    del shares[name]
                for i, (share, snr) in enumerate(sources):
                    if snr >= FAINT and not abs(share - 1) <= 0.05 + 5 / snr:
                        self.find("start", "FAILED", (
                            f"source {i} of {name}: the data have {share:.2f} times the template of the parameters "
                            f"that it was injected with (SNR {snr:.0f}), and should have it once. Data and templates "
                            "are not made with the same conventions or settings."))
            if shares:
                text += "; the data have the injected sources, each of them this many times: " + ", ".join(
                    f"{name} {_range(found, '.3f')}" for name, found in shares.items())
            text += f"; too faint to find them in the data: {', '.join(faint)}" if faint else ""
        self.find("start", "ok", text)
        if self.report.failed():
            raise _Found("")        # it has been said

    def find(self, name, status, text, details=""):
        """Note a line during the trial. The head puts it into the report, and the other ranks get it afterwards.

        What another rank finds is an error that ends the program, see :meth:`stop_all`.
        """
        if text:
            self.found.append((name, status, text, details))
            if self.rank == 0:
                self.put(*self.found[-1])

    # -- 7. the operators -------------------------------------------------------------------------

    def after_an_iteration(self, run, step, iteration, state, sampler):
        """Takes the place of the rule that ends a stage: note the times, and go on to the next one."""
        name, times = step["name"], self.seconds.setdefault(step["name"], [])
        seconds = step["adjust"].moves[0]._gf_seconds
        times.append({op: each for op, each in seconds.items() if not op.startswith("look_after_")})
        if not np.all(np.isfinite(state.log_like[0])):
            raise _Found(f"stage {name}: {self.not_finite(run, np.asarray(state.log_like[0]))}")
        if len(times) < 2 and sum(times[0].values()) < QUICK:
            for look in self.looks:
                look.ran = look.ran and look.stage != name
            return False
        if name == run.last_stage:
            for other in run.recipe.recipe:
                other["status"] = True
        return True

    def summarize(self):
        """The times, the room in the store and the memory, as the table at the end."""
        general, table = self.fit.general, self.report.table
        stages, a_row = {stage.name: stage for stage in self.trial_stages()}, {}
        table.append(f"  {'stage':<16} {'operator':<24} {'runs per row':>12} {'first':>9} {'later':>9}")
        for stage, times in self.seconds.items():
            runs, later = _runs_per_row(stages[stage]), times[-1]
            a_row[stage], self.report.seconds[stage] = 0.0, dict(later)
            for i, (op, first) in enumerate(times[0].items()):
                often = runs.get(op, 1.0) * (self.loops.get(op, 1) or 1)
                a_row[stage] += often * later.get(op, first)
                second = _time(later[op]) if len(times) > 1 and op in later else ""
                table.append(f"  {stage if i == 0 else '':<16} {op:<24} {often:>12.3g} {_time(first):>9} {second:>9}")
        for stage, each in a_row.items():
            rounds = [self.loops[op] for op in self.seconds[stage][0] if op in self.loops]
            table.append(f"  A row of {stage} takes about {_time(each)}" + (
                "" if not rounds else ", or more: a search goes on until nothing improves" if None in rounds else
                ", or less: a search stops when nothing improves"))
        n, last = int(general.num_iterations or 0), list(a_row)[-1]      # the stage in which a long run stays
        table.append(f"  {n} iterations at the pace of {last}: about {_time(n * a_row[last])}" + (
            "" if len(self.seconds[last]) > 1 else
            ". Probably less: the first iteration also compiles code and builds tables"))
        each = _bytes_per_row(self.trial.general_info.main_file_path, int(getattr(general, "hot_rows_every", 1) or 1))
        free = shutil.disk_usage(self.folder).free
        table.append(f"  The store grows by about {_size(each)} with every row: {_size(n * each)} for {n}, and a copy "
                     f"of the same size. Free: {_size(free)}")
        gpus = [gpu for _, gpu in self.peaks if gpu]
        table.append(f"  Highest memory of a process: {_size(max(host for host, _ in self.peaks))}"
                     + (f"; in use on a GPU: {_size(max(gpus))}" if gpus else ""))
        found = [("ok", f"one or two iterations of {_list(self.seconds)}")]
        if 2 * n * each > free:
            found.append(("warning", f"the store and its copy need about {_size(2 * n * each)} for {n} rows, and "
                                     f"{_size(free)} are free."))
        return found

    def residuals(self):
        """Whether the looks after every operator could compare the residuals with the parameters."""
        if not self.looks:
            return [("not checked", "several ranks share a walker, where a function cannot look at the residuals")]
        if skipped := sorted({name for look in self.looks for name in look.skipped}):
            return [("not checked", (
                f"after each operator: the templates of {', '.join(skipped)} can only be built by their own operators "
                "in this fit"))]
        return [("ok", "after every operator they are the data minus the templates of the parameters")]

    def trial_stages(self):
        """The stages of the fit as it is, with the default operators."""
        fit = self.fit()
        fit.recipe.add_default_operators(fit)
        return fit.recipe.stages

    # -- the end -----------------------------------------------------------------------------------

    def stop_all(self):
        """This rank has failed, and the others wait for it in a common computation. End the program.

        It adds its lines to what the head has printed so far. So there is still one report.
        """
        before = len(self.report.findings)
        if self.rank != 0:
            for line in self.found:
                self.put(*line)
        self.report._seconds = time.perf_counter() - self.report._start
        if self.show is not None:
            self.show("\n".join([*map(self.report._show, self.report.findings[before:]), *self.report._end()]))
        self.clean_up(alone=True)
        self.comm.Abort(1)

    def clean_up(self, alone=False):
        """Close the log files of the trial, and remove its folder: the head does, or a rank that is ``alone``."""
        self.trial = None
        if self.folder is None:
            return
        for logger in [logging.root, *logging.root.manager.loggerDict.values()]:
            for handler in list(getattr(logger, "handlers", ())):
                if isinstance(handler, logging.FileHandler) and handler.baseFilename.startswith(
                        os.path.abspath(self.folder) + os.sep):
                    logger.removeHandler(handler)
                    handler.close()
        for once in logging.getLogger("py.warnings").filters:       # the run says its warnings again
            getattr(once, "seen", set()).clear()
        gc.collect()
        if self.keep is not None or not (alone or self.rank == 0):
            return
        for _ in range(10):         # another rank may just be writing a file
            shutil.rmtree(self.folder, ignore_errors=True)
            if not os.path.exists(self.folder):
                break
            time.sleep(0.2)


# ----------------------------------------------------------------------
# The trial run
# ----------------------------------------------------------------------


class _Trial(GlobalFit):
    """A run of a few iterations in a folder of its own. It starts where the real run would.

    The real start is used as it is. This class adds where the start comes from (the store of the run, which
    is only read), a look at it, and that every stage ends after one or two iterations.
    """

    ready = started = False     # the head has prepared everything; the operators have begun
    stored = None               # the store that the run goes on from, and the log-likelihood in it
    start_log_like = last_stage = containers = None

    def __init__(self, fit, comm, check):
        self.check = check
        super().__init__(fit, comm)

    def _store_to_continue(self):
        return self.check.store or super()._store_to_continue()

    def setup_acs(self, *args, **kwargs):
        self.containers = super().setup_acs(*args, **kwargs)
        return self.containers

    def _open_run_backend(self, state, priors):
        """On the head, after the residuals: open the store of the trial, and compare with that of the run."""
        self.check.first_log_like = np.array(state.log_like[0], copy=True)
        backend = super()._open_run_backend(state, priors)
        path = self.check.store
        if path is None:
            return backend
        store = GFHDFBackend(path, sub_backend=self.engine_info.branch_backends,
                             sub_state_bases=self.engine_info.branch_states)
        check_store_noise_model(store, self._noise_identity, path)
        check_data(store, self.curr.general_info)
        self.stored, self._stored_log_like = (store, self._stored_log_like), None
        with h5py.File(path, "r") as old, backend.open("a") as new:
            if "recipe" in old[store.name]:         # which stages are done
                old.copy(old[store.name]["recipe"], new[backend.name], name="recipe")
                new[backend.name].attrs["has_recipe"] = True
                for step in new[backend.name]["recipe"].values():
                    for stamp in ("start_iteration", "completed_iteration"):    # rows of the other store
                        step.attrs.pop(stamp, None)
        return backend

    def _build_acs_and_recipe(self, state, priors, **kwargs):
        out = super()._build_acs_and_recipe(state, priors, **kwargs)
        for move in iter_move_tree(_materialized_moves(self.recipe)):
            if isinstance(move, MaxLogLCombineMove):        # one round of a search, and not until nothing improves
                rounds = move.iters_per_step or int(read_env("MAXLOGL_ITERS_PER_STEP"))
                self.check.loops[getattr(move, "gf_move_name", "")] = rounds
                move.iters_per_step = 1
            elif getattr(move, "max_logl_mode", False):
                self.check.loops[getattr(move, "gf_move_name", "")] = None
                move.max_logl_mode = False
            if isinstance(move, GFCombineMove):             # all of them, and not one of several
                move._pe_rj_draw_one_plan = lambda model: None
        return out

    def _write_submission(self):
        """Nothing: a trial has no results."""

    def prepare_main(self):
        super().prepare_main()
        self.ready = True
        self.start_log_like = np.array(self.state.log_like[0], copy=True)
        self.check.look_at_the_start(self)
        self.started = True
        first = self.recipe.current_recipe_step["name"]
        self.last_stage = first if self.check.level == "first" else self.recipe.stages_that_run()[-1].name
        for step in self.recipe.recipe:
            step["adjust"].stopping_function = functools.partial(self.check.after_an_iteration, self, step)


class _Look:
    """A function operator that compares every residual with the data minus the templates, and changes nothing.

    It runs on every rank, for the walkers of that rank.
    """

    def __init__(self, stage, operator, first_walker):
        self.stage, self.operator, self.first_walker = stage, operator, first_walker
        self.ran, self.skipped = False, set()

    def __call__(self, model, state):
        containers, where = model.analysis_container_arr, f"stage {self.stage}, operator {self.operator}"
        names = [name for name, b in state.branches.items() if name not in NOISE_BRANCHES and b.inds[0].any()]
        skipped = {name for name in names if not can_be_built(containers, name)}
        sub_states = getattr(state, "sub_states", None) or {}
        # The operators of black holes subtract templates that are made in a faster way, slightly different.
        ready_made = any(isinstance(sub, PerLeafLadderState) for sub in sub_states.values())
        allowed = allowed_difference() or (1e-5 if ready_made else 1e-8)
        self.skipped |= skipped
        try:
            for name, sub in sub_states.items():
                if getattr(sub, "tempered_initialized", False):
                    sub.check_cold_row(state, name)
            if not skipped:
                check_residual(containers, state, allowed, self.first_walker)
        except ValueError as error:
            raise _Found(f"{where}, leaves something wrong. {error}") from None
        bad = np.flatnonzero(~np.isfinite(asnumpy(containers.likelihood(complex=False))))
        if len(bad):
            raise _Found(f"{where}: afterwards the log-likelihood of walker{_s(bad)} {_list(bad + self.first_walker)} "
                         "is not a finite number.")
        self.ran = True
        return state, None


def _share_in_the_data(run) -> dict:
    """How much of each source is in synthetic data, at the parameters that it was injected with.

    This is what ``NULL_CHECK_ONLY`` is for, without the need for data without noise: take all sources out of the
    data with their injected parameters, and see what is left of each of them. For the sources
    that lisatools has put into the data, and whose templates can be built outside of their operators.

    Returns:
        dict: ``{"mbh": [(share, signal-to-noise ratio), ...]}``. The share is 1, up to one over the ratio.
    """
    from ..diagnostic import inner_product

    containers, state, general = run.acs, run.state, run.curr.general_info
    own = set(getattr(run.curr, "_info_branches", None) or ())
    live, rest, sources = containers[0].data, None, []
    for name, branch in state.branches.items():
        rows = getattr(run.curr.source_info.get(name), "injection", None)
        if name in NOISE_BRANCHES or name in own or rows is None or not can_be_built(containers, name):
            continue
        rows = np.atleast_2d(np.asarray(asnumpy(rows), dtype=float))
        if len(rows) > branch.inds.shape[-1] or rows.shape[1] != branch.coords.shape[-1]:
            continue
        view = BranchView(containers, state, name)
        with view._device(0):
            rest = live.arr.copy() if rest is None else rest
            now = view._find(0, view._alive(0))[1]
            if now is not None:
                rest += now.arr.reshape(rest.shape)
            for i, row in enumerate(rows):
                sources.append((name, view, np.array([i]), row[None, :]))
                rest -= view._find(0, *sources[-1][2:])[1].arr.reshape(rest.shape)
    out, noise = {}, None
    for name, view, *source in sources:         # once more: all of them together can be too many for the memory
        with view._device(0):
            noise = general.sensitivity_backend("check", **general.fixed_psd_kwargs) if noise is None else noise
            signal = type(live)(view._find(0, *source)[1].arr.reshape(rest.shape), live.settings)
            power = float(np.real(inner_product(signal, signal, psd=noise)))
            left = float(np.real(inner_product(type(live)(rest, live.settings), signal, psd=noise)))
        out.setdefault(name, []).append((1 + left / power, power**0.5))
    return out


class _GpuMemory(threading.Thread):
    """The most memory that is in use on the GPUs of this process, looked at twice a second."""

    def __init__(self, gpus):
        super().__init__(daemon=True)
        self.gpus, self.highest, self._over = list(gpus or ()), 0, threading.Event()
        if self.gpus:
            self.start()

    def run(self):
        with contextlib.suppress(Exception):        # a watcher must not stop what it watches
            import cupy

            while not self._over.wait(0.5):
                for gpu in self.gpus:
                    free, total = cupy.cuda.Device(int(gpu)).mem_info
                    self.highest = max(self.highest, total - free)

    def stop(self) -> int:
        self._over.set()
        return self.highest


# ----------------------------------------------------------------------
# Small things
# ----------------------------------------------------------------------


_quiet_lock = threading.Lock()
_quiet_now = {"inside": 0, "before": None}


@contextlib.contextmanager
def _quiet(path=None):
    """Write what is printed into a file, or into memory: an operator prints a lot with the timer on.

    Afterwards the switch of the timer is as before, too. The ranks of a stand-in world are threads of one process, and
    have one screen and one timer: the first one in and the last one out change them.
    """
    with _quiet_lock:
        if not _quiet_now["inside"]:
            _quiet_now.update(before=sys.stdout, mode=stagetimer.get_mode(),
                              file=io.StringIO() if path is None else open(path, "w", buffering=1))  # noqa: SIM115
            sys.stdout = _quiet_now["file"]
        _quiet_now["inside"] += 1
    try:
        yield _quiet_now["file"]
    finally:
        with _quiet_lock:
            _quiet_now["inside"] -= 1
            if not _quiet_now["inside"]:
                sys.stdout = _quiet_now["before"]
                if path is not None:
                    _quiet_now["file"].close()
                stagetimer.set_mode(_quiet_now["mode"])
                if _quiet_now["mode"] == "off":
                    stagetimer.reset()


def _in_words(error) -> str:
    """An error as one sentence, with the line of code where it was raised."""
    frames = traceback.extract_tb(error.__traceback__)
    where = f" ({os.path.basename(frames[-1].filename)}, line {frames[-1].lineno})" if frames else ""
    text = str(error).strip()
    what = type(error).__name__
    hint = " There is not enough memory, see the page \"Memory and scaling\"." if "Memory" in what else ""
    return f"{what}: {text[:1500]}{where}{hint}"


def _s(items) -> str:
    """The ending of a word for these things."""
    return "s" if len(items) > 1 else ""


def _list(items, most=8) -> str:
    items = [str(item) for item in items]
    return ", ".join(items[:most]) + (f" and {len(items) - most} more" if len(items) > most else "")


def _range(numbers, form) -> str:
    """``"1.0 to 2.5"``, or one number if they are all the same."""
    ends = [format(x, form) for x in (min(numbers), max(numbers))]
    return " to ".join(dict.fromkeys(end if float(end) else end.lstrip("-") for end in ends))


def _size(number) -> str:
    for unit, size in (("GB", 1e9), ("MB", 1e6)):
        if number >= size:
            return f"{number / size:.3g} {unit}"
    return f"{number / 1e3:.3g} kB"


def _time(seconds) -> str:
    for unit, size in (("days", 86400.0), ("h", 3600.0), ("min", 60.0)):
        if seconds >= 1.5 * size:
            return f"{seconds / size:.1f} {unit}"
    return f"{seconds:.2g} s" if seconds < 10 else f"{seconds:.0f} s"


def _existing(folder) -> str:
    """The folder, or the nearest one above it that exists."""
    folder = os.path.abspath(folder)
    while not os.path.exists(folder):
        folder = os.path.dirname(folder)
    return folder if os.path.isdir(folder) else os.path.dirname(folder)


def _free_on(gpus):
    """Free memory of the fullest of these GPUs, in bytes, or ``None``."""
    try:
        import cupy

        return min(cupy.cuda.Device(int(gpu)).mem_info[0] for gpu in gpus)
    except Exception:  # noqa: BLE001 - no GPU here: the build says so
        return None


def _free_on_the_host():
    """Free memory of this computer, in bytes, and a word for it. All there is, where the system does not say more."""
    found = read_meminfo()
    if found is not None:
        return found[1], "free"
    try:
        return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"), "this computer has"
    except (ValueError, OSError):
        return None


def _all_settings(fit) -> dict:
    """``{name: value as text}``, to compare the ranks. Without what has another text in every process."""
    try:
        found = fit.all_settings()
    except Exception as error:  # noqa: BLE001 - all ranks wait for an answer
        return {"the list of settings": _in_words(error)}
    out = {f"fit.general.{key}": value for key, value in found["general"].items()
           if key != "gpus" or getattr(fit, "rank_layout", None) is None}
    out |= {f"fit.{name}.{key}": value for name, block in found["branches"].items() for key, value in block.items()}
    out |= {f"the stage {stage['stage']}": stage["operators"] for stage in found["recipe"]}
    out = {key: fit._describe_value(value) for key, value in out.items()}
    ours = {name for entry in REGISTER.values() if entry.section != "Other programs" for name in entry.names()}
    out |= {name: os.environ[name] for name in ours if name in os.environ}     # not the number of the rank, for example
    return {key: text for key, text in out.items() if " at 0x" not in text}


def _settings_that_do_not_count(fit) -> list:
    """Variables that are set, where the fit has another value, or no such branch."""
    from .stock.base import env_is_set, env_resolve

    absent, other = [], []
    for entry in REGISTER.values():
        if not entry.field or not (entry.kind in (int, float, bool, str) or entry.kind == FLAG):
            continue
        blocks, _, field = entry.field.partition(".")
        for name in entry.names():
            if not env_is_set(name):
                continue
            if entry.of:        # {BRANCH}_NTEMPS
                blocks = name[:len(name) - len(entry.name.split("}")[-1])].lower()
            here = [block for block in (fit.branches if "{" in blocks else blocks.split("|"))
                    if block == "general" or hasattr(getattr(fit, block, None), field)]
            if not here:
                absent.append(name)
                continue
            value = env_resolve(name, cast=bool if entry.kind == FLAG else None)
            for block in here:
                now = getattr(getattr(fit, block), field, value)        # not in the settings of this fit: no matter
                same = (bool(now) == value if entry.kind == FLAG else now == value
                        or (isinstance(value, float) and isinstance(now, (int, float)) and np.isclose(now, value)))
                if not same:
                    other.append(f"{name}={os.environ.get(name)!r} does not count: fit.{block}.{field} is {now!r}, "
                                 "which was set in Python or follows from another setting.")
    if absent:
        other.append(f"{_list(absent)} {'do' if _s(absent) else 'does'} not count: this fit has no such branch.")
    return other


def _missing_files(fit, resolved):
    """``(setting, path)`` of every file that the run reads and that is not there."""
    mode = getattr(fit.general, "data_mode", None)
    for setting, when in _FILES:
        block, _, field = setting.partition(".")
        path = getattr(getattr(fit, block, None) if block == "general" or block in fit.branches else None, field, None)
        if not isinstance(path, str) or path.strip() in ("", "auto", "none", "None") or when not in (None, mode):
            continue
        if field == "mojito_data_path" and resolved is not None and resolved.data_mode != mode:
            continue        # that the data would be others is the message
        if not os.path.exists(os.path.expanduser(path)):
            yield f"{'fit.' + setting}", path
    for name in ("MOJITO_COMBINED_FILE", "MOJITO_GALFOR_FILE"):
        path = read_env(name, "").strip()
        if path and mode == "mojito" and not os.path.exists(path):
            yield name, path


def _runs_per_row(stage) -> dict:
    """How often each operator of a stage runs for one stored row, on average: ``{name: number}``."""
    options, names = stage.combine_kwargs, stage.operator_names()
    runs = {op.name: 1.0 / int(getattr(op, "every", 1) or 1) for op in stage.operators}
    shares = GFCombineMove.pe_rj_shares(names) if stage.runtime_kind == "pe" else None
    if options.get("leg_ends") is not None:
        from .legs import leg_ends_from_names

        rows = len(leg_ends_from_names(names, options["leg_ends"]))
        return {name: each / rows for name, each in runs.items()}
    if shares:
        return {name: shares.get(name, each) for name, each in runs.items()}
    if options.get("weighted_cycle"):
        weights = options.get("move_weights")
        weights = np.ones(len(names)) if weights is None else np.asarray(weights, dtype=float)
        return dict(zip(names, len(names) * weights / weights.sum()))
    if options.get("random_choice"):
        return dict.fromkeys(names, 1.0 / len(names))
    return runs


def _bytes_per_row(path, hot_rows_every) -> float:
    """How much a store grows with every row: what the rows of the trial take, compressed."""
    total = 0.0
    with h5py.File(path, "r") as file:
        group = file["global_fit"]
        rows = int(group.attrs["iteration"])

        def visit(name, data):
            nonlocal total
            if not isinstance(data, h5py.Dataset) or not rows:
                return
            if name.startswith("hot_rows/") and name.rsplit("/", 1)[-1] in ("chain", "inds"):
                total += data.id.get_storage_size() / min(rows, 2) / hot_rows_every
            elif data.maxshape[:1] == (None,) and data.shape[0] >= rows:
                total += data.id.get_storage_size() / rows

        group.visititems(visit)
    return total

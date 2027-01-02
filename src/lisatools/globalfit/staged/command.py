"""What the command ``lisatools_globalfit`` and the script of the launchers do."""
from __future__ import annotations

import logging
import sys

from .compose import build_fit
from .describe import describe_recipe
from .settings import _apply_smoke_defaults, _env_flag, seed_environment


def print_recipe() -> int:
    """``--print-recipe``: compose (no data, no MPI) and print the recipe."""
    return _show(describe_recipe)


def print_settings() -> int:
    """``--describe``: compose (no data, no MPI) and print every setting of the fit."""
    return _show(lambda fit: fit.describe(full=True))


def check(level="all", keep=None) -> int:
    """``--check``: look whether the run would go well, see :mod:`lisatools.globalfit.check`. Returns 1 if not.

    Under ``mpiexec`` with as many ranks as the run. The rank that makes the status page (``GF_MONITOR_RANK=1``)
    has nothing to do here, and leaves.
    """
    seed_environment()      # before anything reads it
    if _env_flag("COMBINED_SMOKE"):
        _apply_smoke_defaults()
    from lisatools.globalfit.check import check_fit

    try:
        from mpi4py import MPI
    except (ImportError, RuntimeError):     # RuntimeError: there is no MPI library
        comm = None
    else:
        from lisatools.globalfit.monitor import rank as _monitor_rank

        comm, _ = _monitor_rank.split_monitor_rank(MPI.COMM_WORLD)
        _monitor_rank._reset_state()        # nobody waits for a page
        if comm is None:
            return 0
    return 0 if check_fit(build_fit, comm, level=level, keep=keep).ok else 1


def _show(text_of) -> int:
    seed_environment()
    if _env_flag("COMBINED_SMOKE"):
        _apply_smoke_defaults()
    # (one expression: tests/test_monitor_rank.py locates main()'s
    # build_fit assignment by its text, so this must not repeat it)
    print(text_of(build_fit()), flush=True)
    return 0


def main() -> int:
    """Compose the fit, give each MPI rank its part, build and run."""
    seed_environment()
    # Only configure logging if nothing else has: the global-fit framework
    # installs its own handler, and adding a second one duplicates EVERY
    # line (which is what the first full-band run did).
    if not logging.getLogger().handlers:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        )
    if _env_flag("COMBINED_SMOKE"):
        _apply_smoke_defaults()
        print("[combined] SMOKE mode: shrunk axes, GB_DEBUG on.",
              flush=True)

    # DEDICATED MONITOR RANK (GF_MONITOR_RANK=1, 2026-10-04). FIRST, before
    # anything else touches MPI: the highest world rank leaves the run and
    # builds the page + snapshot tar from disk, so the saver never stops
    # receiving for it. The run gets a communicator of the size it always
    # had (world order kept), so layout, placement and roles are unchanged.
    # Every run rank joins the closing barrier in __main__
    # (finish_run_ranks); the monitor rank leaves when it completes.
    from mpi4py import MPI
    from lisatools.globalfit.monitor import rank as _monitor_rank

    # HOST-MEMORY FLIGHT RECORDER on EVERY process of the run (head, compute
    # ranks, saver, monitor rank), started before the monitor split so the
    # monitor rank has it too: "[GF_MEM] w<rank> pid ... rss / children / node
    # avail" lines on change, the node's largest processes (+ shmem / slab
    # totals) every 10 min, and below 15 % available a table every 15 s plus a
    # faulthandler Python-stack dump (SIGWINCH) of the largest run process.
    # Why: the 9mo jobs 795 and 798 were both OOM-killed on node B after ~8 h
    # with nothing in the log naming the process that grew
    # (lisatools/globalfit/memwatch.py). GF_MEMWATCH=0 off.
    from lisatools.globalfit import memwatch as _memwatch

    _memwatch.start(f"w{MPI.COMM_WORLD.Get_rank()}")

    _run_comm, _mon = _monitor_rank.split_monitor_rank(MPI.COMM_WORLD)
    if _run_comm is None:
        print(f"[combined] rank {MPI.COMM_WORLD.Get_rank()} is the dedicated "
              f"MONITOR rank (GF_MONITOR_RANK=1): page + snapshot tar off the "
              f"saver.", flush=True)
        _monitor_rank.run_monitor_rank(MPI.COMM_WORLD)
        return 0
    if _mon is not None:
        print(f"[combined] GF_MONITOR_RANK=1: world rank {_mon} builds the "
              f"monitor; the run uses {_run_comm.Get_size()} ranks.",
              flush=True)

    fit = build_fit()
    print(f"[combined] branches: {list(fit.branches)}", flush=True)
    for st in fit.recipe.stages:
        print(f"[combined] stage {st.name:>13s} ({st.kind:>6s}): "
              f"{[m.name for m in st.operators]}", flush=True)
    print(f"[combined] source_types: {fit.general.source_types}", flush=True)

    if _env_flag("COMBINED_DRY_RUN"):
        print("[combined] COMBINED_DRY_RUN=1 -- composition only, not built.",
              flush=True)
        return 0

    print("[combined] fit.build() ...", flush=True)
    from lisatools.globalfit.communication.ranks import layout_dry_run, prepare_rank, RankRole

    # The RUN communicator from here on (== COMM_WORLD unless a monitor rank
    # was split off above).
    layout = prepare_rank(fit, _run_comm)
    # GF_LAYOUT_DRY_RUN=1: print every rank's placement and stop before the
    # build allocates anything (a bad layout still raises inside prepare_rank).
    if layout_dry_run(layout, _run_comm):
        print("[combined] GF_LAYOUT_DRY_RUN=1 -- layout only, not built.", flush=True)
        return 0
    fit.build()
    print("[combined] running", flush=True)
    fit.run(comm=_run_comm)
    # LOUD completion marker on stdout: "Residuals saved" goes to the
    # logger FILE only, so a finished run used to look exactly like a
    # silent death on the console.
    #
    # RANK-GUARDED (2026-08-15): under `mpiexec -n 3` (dedicated saver
    # rank) ONLY the main rank runs the MCMC -- run_global_fit gates it on
    # `rank == main_rank` and the spare/saver ranks return immediately.
    # Printed unconditionally, those ranks announced "RUN COMPLETE:
    # num_iterations=2000 reached" seconds after launch, while the real
    # run was still starting its first stage. Alarming and completely
    # false, so say which rank is talking and only claim completion from
    # the rank that actually sampled.
    _rank = _run_comm.Get_rank()
    role = layout.role_of(_rank)
    if role == RankRole.HEAD:
        if _env_flag("NULL_CHECK_ONLY"):
            # NULL_CHECK_ONLY stopped the run at the initial-lnL print
            # (run.py's null_check_only), so claiming "num_iterations
            # reached; residuals saved" would be flatly false.
            print(
                "[combined] NULL CHECK COMPLETE: initial lnL measured, no "
                "iterations run (NULL_CHECK_ONLY=1).",
                flush=True,
            )
        else:
            print(
                f"[combined] RUN COMPLETE: num_iterations="
                f"{fit.general.num_iterations} reached; residuals saved.",
                flush=True,
            )
    elif role == RankRole.COMPUTE:
        # under the walker-block layout a COMPUTE rank's fit.run() only
        # returns once the head has sent the fan-out STOP (review N-6) --
        # i.e. the run is over, not "still continuing on the head".
        print(
            f"[combined] rank {_rank} ({role.value}) released (head sent "
            f"STOP); run complete on the head.",
            flush=True,
        )
    elif role == RankRole.SAVER:
        # the saver's fit.run() returns only after it has handled the
        # head's {"finish_run": True} (review N-6).
        print(f"[combined] rank {_rank} ({role.value}) finished.", flush=True)
    else:  # legacy SPARE
        print(
            f"[combined] rank {_rank} ({role.value}) exiting; the run "
            f"continues on the head.",
            flush=True,
        )
    return 0


def command(argv=None) -> int:
    """Run the staged fit, or print its recipe or its settings. Returns the exit code.

    Args:
        argv: ``["--print-recipe"]``: the resolved recipe (also with ``GF_PRINT_RECIPE=1``);
            ``["--describe"]``: every setting of the fit. Both need no data and no MPI.
            ``["--check"]``, ``["--check=first"]`` or ``["--check=fast"]``, also with ``"--keep=FOLDER"``: see
            :func:`check`. Anything else runs the fit, under ``mpiexec`` on several ranks. ``None``: the command
            line.
    """
    argv = sys.argv[1:] if argv is None else argv
    # The resolved recipe and exit, BEFORE mpi4py is imported: no MPI, no data.
    if "--print-recipe" in argv or _env_flag("GF_PRINT_RECIPE"):
        return print_recipe()
    if "--describe" in argv:
        return print_settings()
    options = dict(option.partition("=")[::2] for option in argv)
    if "--check" in options:
        return check(options["--check"] or "all", options.get("--keep"))
    from mpi4py import MPI
    from lisatools.globalfit.communication.ranks import install_mpi_abort_on_error

    _comm = install_mpi_abort_on_error(MPI.COMM_WORLD)
    try:
        _rc = main()
        # Every RUN rank joins the closing barrier the dedicated monitor
        # rank waits on (a no-op without GF_MONITOR_RANK=1).
        if not _rc:
            from lisatools.globalfit.monitor import rank as _monitor_rank

            _monitor_rank.finish_run_ranks()
    except SystemExit:
        raise
    except BaseException:
        # The hook above handles the reporting + Abort; this only exists so
        # an exception escaping main() cannot fall through to a clean exit.
        sys.excepthook(*sys.exc_info())
        raise
    # A NONZERO return is also a failure: abort so no rank is left waiting.
    if _rc and _comm is not None:
        print(f"[MPI-ABORT] rank {_comm.Get_rank()} exiting with code {_rc}; "
              f"aborting all ranks.", file=sys.stderr, flush=True)
        _comm.Abort(_rc)
    return _rc

#!/usr/bin/env python
"""Run the staged global fit: ``mpiexec -n 6 python scripts/fstat_proposal/run_combined_staged.py``.

The launchers start this file. The code and the list of the settings are in the package,
``lisatools.globalfit.staged``. Its functions can still be used from here, as before.

    --print-recipe     the resolved recipe, without data and MPI
    --describe         every setting of the fit, without data and MPI
"""
import sys

from lisatools.globalfit.staged import command, compose, describe, moves, settings

# Before anything imports the stock fits, which read the environment once.
settings.seed_environment()


def __getattr__(name):
    for part in (settings, moves, compose, describe, command):
        if hasattr(part, name):
            return getattr(part, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


if __name__ == "__main__":
    sys.exit(command.command())

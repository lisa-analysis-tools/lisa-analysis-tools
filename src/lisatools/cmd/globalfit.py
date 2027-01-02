"""``lisatools_globalfit`` CLI: run the staged global fit, or show what it would do.

Wired as ``lisatools_globalfit = lisatools.cmd.globalfit:main`` in ``pyproject.toml``.

.. code-block:: bash

    lisatools_globalfit --run 9mo --print-recipe     # the stages of the 9-month run
    lisatools_globalfit --run 9mo --describe         # every setting of that run
    lisatools_globalfit --print-recipe               # the same for the settings in this shell
    lisatools_globalfit --check=fast                 # are they right? Seconds, without data and GPU
    mpiexec -n 6 lisatools_globalfit --check         # will it run? Minutes, in the job, before the run
    mpiexec -n 6 lisatools_globalfit                 # run with the settings in this shell

It does not start one of the launched runs. Their launcher, ``scripts/flagship/submit_gf_<run>.sh``,
first makes the warm start and checks the data and the allocation, and only that file can do it.

The settings are environment variables; :mod:`lisatools.globalfit.staged` lists them. Parts of
the package read them when they are imported, so this command only sets them and then starts
``python -m lisatools.globalfit.staged`` in its place.
"""
from __future__ import annotations

import argparse
import os
import pathlib
import re
import subprocess
import sys
from typing import Dict, List, Optional

from lisatools.utils.env_register import read_env

#: The launchers are in the repository, not in the installed package.
LAUNCHERS = pathlib.Path(__file__).resolve().parents[3] / "scripts" / "flagship"
_EXPORT = re.compile(r"export ([A-Z][A-Z0-9_]*)=")


def launcher_settings(run: str) -> Dict[str, str]:
    """What the launcher of a run exports, with the variables that are set in this shell.

    Raises:
        ValueError: There is no such launcher.
    """
    path = LAUNCHERS / f"submit_gf_{run}.sh"
    if not path.is_file():
        known = sorted(p.stem[len("submit_gf_"):] for p in LAUNCHERS.glob("submit_gf_*.sh"))
        raise ValueError(f"there is no run {run!r}; known: {', '.join(known)}" if known else
                         "--run needs a checkout of lisa-analysis-tools, with its folder scripts/flagship")
    lines = path.read_text().splitlines()
    exports = [line for line in lines if _EXPORT.match(line)]
    names = list(dict.fromkeys(_EXPORT.match(line).group(1) for line in exports))
    # bash fills in what a line refers to, such as ${NWALKERS:-4}
    script = [line for line in lines if line.startswith("STORE_DIR=")] + exports
    script += [f'printf "%s\\0%s\\0" {name} "${name}"' for name in names]
    out = subprocess.run(["bash", "-c", "\n".join(script)], capture_output=True, text=True,
                         check=True).stdout.split("\0")
    return dict(zip(out[0::2], out[1::2]))


def main(argv: Optional[List[str]] = None) -> int:
    """Entry point of ``lisatools_globalfit``. Does not return if the arguments are right."""
    parser = argparse.ArgumentParser(
        prog="lisatools_globalfit", description="Run the staged global fit with the settings in "
        "the environment, or show what it would do.")
    parser.add_argument("--run", metavar="NAME", help="take the settings from the launcher of this "
                        "run: 3mo, 6mo, 9mo, 12mo, 18mo or 24mo")
    show = parser.add_mutually_exclusive_group()
    show.add_argument("--print-recipe", action="store_true",
                      help="print the stages and their operators; needs no data")
    show.add_argument("--describe", action="store_true",
                      help="print every setting of the fit; needs no data")
    show.add_argument("--check", nargs="?", const="all", choices=("all", "first", "fast"),
                      help="find out whether the run would go well, and how long it takes, without "
                      "touching its store: all (the default), first (only the first stage), or fast "
                      "(the settings, files and ranks; needs no data and no GPU)")
    parser.add_argument("--keep", metavar="FOLDER", help="with --check: leave the files of the check there")
    options = parser.parse_args(argv)
    if options.keep and not options.check:
        parser.error("--keep belongs to --check")
    if options.run and options.check in ("all", "first"):
        parser.error("with --run, only --check=fast works: the rest needs the warm start, which the launcher of "
                     "the run makes")

    env, arguments = dict(os.environ), [
        flag for flag, wanted in (("--print-recipe", options.print_recipe),
                                  ("--describe", options.describe),
                                  (f"--check={options.check}", options.check),
                                  (f"--keep={os.path.abspath(options.keep or '')}", options.keep)) if wanted]
    if options.run:
        try:
            env.update(launcher_settings(options.run))
        except ValueError as problem:
            parser.error(str(problem))
        if not arguments:
            parser.error(f"to start this run, use its launcher, ./scripts/flagship/submit_gf_"
                         f"{options.run}.sh, because only that makes the warm start and checks the "
                         "data and the allocation; with --print-recipe, --describe or --check=fast, "
                         "this command shows the run")
        if read_env("GF_SEED_STORE", env=env) and not read_env("PSD_START_PARAMS", env=env):
            print("lisatools_globalfit: the launcher takes PSD_START_PARAMS from the store of the "
                  "previous run, which is not read here. Without it, the recipe has noise stages "
                  "that the run does not have. Set it to see the recipe of the run.",
                  file=sys.stderr, flush=True)
    os.execve(sys.executable, [sys.executable, "-m", "lisatools.globalfit.staged", *arguments], env)


if __name__ == "__main__":
    sys.exit(main())

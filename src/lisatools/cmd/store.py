"""``lisatools_store`` CLI: what is in the store of a global fit.

Wired as ``lisatools_store = lisatools.cmd.store:main`` in ``pyproject.toml``.

.. code-block:: bash

    lisatools_store run_testing.h5                             # overview
    lisatools_store run_testing.h5 --show sessions/000/settings
    lisatools_store run_testing.h5 --share public.h5           # a copy without paths and environment
    lisatools_store run_testing.h5 --convergence               # R-hat of every parameter
    lisatools_store run_testing.h5 --compare 0,1 2,3           # do these walkers agree with those?
    lisatools_store run_testing.h5 --compare-with other_testing.h5
"""
from __future__ import annotations

import argparse
import json
import sys
from typing import List, Optional


def main(argv: Optional[List[str]] = None) -> int:
    """Entry point of ``lisatools_store``. Returns the exit code."""
    parser = argparse.ArgumentParser(
        prog="lisatools_store", description="Show what is in the store of a global fit.")
    parser.add_argument("store", help="the file, <base_file_name>_testing.h5")
    parser.add_argument("--show", metavar="PART", help="print one part of the record, such as "
                        "noise/model or sessions/000/settings")
    parser.add_argument("--share", metavar="COPY", help="write a copy without folders, "
                        "environment variables and injected parameters")
    parser.add_argument("--compare", nargs=2, metavar="WALKERS", type=_walkers, help="compare two "
                        "sets of walkers, such as 0,1 2,3; with --compare-with, the second set is "
                        "of the other store")
    parser.add_argument("--compare-with", metavar="STORE", help="compare with a second store: all "
                        "walkers with all, unless --compare names them")
    parser.add_argument("--convergence", action="store_true", help="print R-hat and the number of "
                        "independent draws of every parameter")
    parser.add_argument("--discard", type=int, metavar="N", help="for --convergence and a comparison: leave "
                        "out the first N iterations (default: take the second half of the last stage)")
    options = parser.parse_args(argv)

    from lisatools.globalfit.run_record import copy_for_sharing
    from lisatools.globalfit.store import NotInStore, open_store

    try:
        if options.share:
            copy_for_sharing(options.store, options.share)
            print(f"wrote {options.share}")
            return 0
        if options.compare or options.compare_with:
            from lisatools.globalfit.compare import compare_walkers

            first, second = options.compare or (None, None)
            print(compare_walkers(options.store, first, options.compare_with, second,
                                  discard=options.discard))
            return 0
        run = open_store(options.store)
        if options.convergence:
            print(run.convergence(discard=options.discard))
            return 0
        if options.show:
            print(_text(run.record(options.show)))
            return 0
    except (IndexError, NotInStore, OSError, ValueError) as problem:
        print(f"lisatools_store: {problem}", file=sys.stderr)
        return 1
    print(run)
    record = run.record()
    if not len(record):
        print("\nThis store is from a version that did not record more about the run.")
        return 0
    for name, branch in run.items():
        print(f"\n{name}\n{_text(branch.priors().reset_index())}")
    print(f"\nThe record (--show PART prints one)\n{_text(record[['description', 'bytes']].reset_index())}")
    return 0


def _walkers(text) -> List[int]:
    try:
        return [int(walker) for walker in text.split(",")]
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a list of walkers such as 0,1") from None


def _text(content) -> str:
    if hasattr(content, "to_string"):
        return content.to_string(index=False, na_rep="", justify="left")
    if isinstance(content, dict):
        return json.dumps(content, indent=1, default=lambda a: getattr(a, "tolist", lambda: str(a))())
    return str(content)


if __name__ == "__main__":
    sys.exit(main())

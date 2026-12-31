"""``lisatools_store`` CLI: what is in the store of a global fit.

Wired as ``lisatools_store = lisatools.cmd.store:main`` in ``pyproject.toml``.

.. code-block:: bash

    lisatools_store run_testing.h5                             # overview
    lisatools_store run_testing.h5 --show sessions/000/settings
    lisatools_store run_testing.h5 --share public.h5           # a copy without paths and environment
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
    options = parser.parse_args(argv)

    from lisatools.globalfit.run_record import copy_for_sharing
    from lisatools.globalfit.store import NotInStore, open_store

    try:
        if options.share:
            copy_for_sharing(options.store, options.share)
            print(f"wrote {options.share}")
            return 0
        run = open_store(options.store)
        if options.show:
            print(_text(run.record(options.show)))
            return 0
    except (NotInStore, OSError, ValueError) as problem:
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


def _text(content) -> str:
    if hasattr(content, "to_string"):
        return content.to_string(index=False, na_rep="", justify="left")
    if isinstance(content, dict):
        return json.dumps(content, indent=1, default=lambda a: getattr(a, "tolist", lambda: str(a))())
    return str(content)


if __name__ == "__main__":
    sys.exit(main())

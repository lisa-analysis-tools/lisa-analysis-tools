"""Check that eryn and lisatools come from the worktrees, here and in a spawned process.

    source gf_dev/mode_whitening/wt_env.sh && $PY gf_dev/mode_whitening/check_imports.py
"""
import multiprocessing
import os
import sys


def paths():
    import eryn
    import lisatools

    return eryn.__file__, lisatools.__file__


if __name__ == "__main__":
    roots = (os.environ["WT_ERYN"], os.environ["WT_LAT"])
    with multiprocessing.get_context("spawn").Pool(1) as pool:
        child = pool.apply(paths)
    ok = True
    for where, found in (("parent", paths()), ("spawned child", child)):
        for path, root in zip(found, roots):
            good = path.startswith(root + os.sep)
            ok &= good
            print(f"{where}: {path} {'ok' if good else 'NOT under ' + root}")
    sys.exit(0 if ok else 1)

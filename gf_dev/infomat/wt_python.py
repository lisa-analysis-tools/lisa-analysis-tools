"""Run a script or module with this worktree's ``lisatools`` instead of the main checkout's editable install.

The shared venv installs lisatools editable from the main checkout through a scikit-build finder, which wins over
PYTHONPATH. This drops lisatools (only: the compiled ``lisatools_backend_*`` modules stay) from that finder and
puts the worktree's ``src`` first.

    python gf_dev/infomat/wt_python.py <script.py> [args...]
    python gf_dev/infomat/wt_python.py -m <module> [args...]
"""
import os
import runpy
import sys

SRC = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
ROOT = os.path.dirname(SRC)
for finder in sys.meta_path:
    for attribute in ("known_source_files", "known_wheel_files"):
        known = getattr(finder, attribute, None)
        if isinstance(known, dict):
            for name in [n for n in known if n == "lisatools" or n.startswith("lisatools.")]:
                del known[name]
    for attribute in ("submodule_search_locations",):
        known = getattr(finder, attribute, None)
        if isinstance(known, dict):
            for name in [n for n in known if n == "lisatools" or n.startswith("lisatools.")]:
                del known[name]
sys.path[:] = [p for p in sys.path if not p.rstrip("/").endswith("lisa-analysis-tools/src")]
sys.path[:0] = [SRC, ROOT]  # ROOT: the ``tests`` package, as ``python -m unittest`` from the repository root

del sys.argv[0]
if sys.argv[0] == "-m":
    del sys.argv[0]
    runpy.run_module(sys.argv[0], run_name="__main__", alter_sys=True)
else:
    sys.path.insert(0, os.path.dirname(os.path.abspath(sys.argv[0])))
    runpy.run_path(sys.argv[0], run_name="__main__")

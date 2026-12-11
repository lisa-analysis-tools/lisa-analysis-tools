"""Development only: make ``import lisatools`` resolve to this worktree, in this interpreter and in the
processes it spawns (they inherit PYTHONPATH, not a launcher's changes to ``sys.meta_path``).

    PYTHONPATH=gf_dev/card_workers/wt_site python -m unittest tests.test_cardworkers

The shared venv installs lisatools editable from the main checkout through a scikit-build finder that wins
over PYTHONPATH; this drops lisatools (only: the compiled ``lisatools_backend_*`` modules stay) from it.
"""
import os
import sys

SRC = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "src"))
for finder in sys.meta_path:
    for attribute in ("known_source_files", "known_wheel_files", "submodule_search_locations"):
        known = getattr(finder, attribute, None)
        if isinstance(known, dict):
            for name in [n for n in known if n == "lisatools" or n.startswith("lisatools.")]:
                del known[name]
sys.path[:] = [p for p in sys.path if not p.rstrip("/").endswith("lisa-analysis-tools/src")]
sys.path[:0] = [SRC, os.path.dirname(SRC)]

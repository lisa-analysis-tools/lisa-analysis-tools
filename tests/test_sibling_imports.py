"""Every module of the packages that build on lisatools can be imported beside this version of it.

A name that moves inside lisatools stays importable, because a user may have an older release of a
sibling package. The tests of the siblings run in their own repositories, and would notice too late.
"""

import importlib.util
import subprocess
import sys
import unittest

IMPORT_ALL = """
import importlib, pkgutil, sys

family = {"lisatools", "gpubackendtools", "eryn", "gbgpu", "bbhx"}
package = importlib.import_module(sys.argv[1])
problems, seen = [], 0
for module in pkgutil.walk_packages(package.__path__, package.__name__ + "."):
    last = module.name.rpartition(".")[2]
    if last == "__main__" or last.startswith("_version"):
        continue
    try:
        importlib.import_module(module.name)
        seen += 1
    except ModuleNotFoundError as error:
        if (error.name or "").partition(".")[0] in family:
            problems.append(f"{module.name}: {error}")      # else an optional package is not installed
    except ImportError as error:
        problems.append(f"{module.name}: {error}")
print(seen, "modules")
sys.exit("\\n".join(problems) or 0)
"""


class SiblingImportsTest(unittest.TestCase):
    """One process for each package, so that nothing stays loaded in this one."""

    def _import_all(self, package):
        if importlib.util.find_spec(package) is None:
            self.skipTest(f"{package} is not installed")
        run = subprocess.run(
            [sys.executable, "-W", "ignore", "-c", IMPORT_ALL, package], capture_output=True, text=True
        )
        self.assertEqual(run.returncode, 0, run.stderr[-3000:])
        self.assertGreater(int(run.stdout.split()[-2]), 3)

    def test_gbgpu(self):
        self._import_all("gbgpu")

    def test_bbhx(self):
        self._import_all("bbhx")


class EarlierTimerNamesTest(unittest.TestCase):
    """What BBHx 2.0.0b1 takes from the stage timer."""

    def test_stage_with_array_module(self):
        import numpy as np

        from lisatools.utils.stagetimer import get_mode, reset, set_mode, stage, summary

        before = get_mode()
        set_mode("on")
        try:
            reset()
            with stage("a stage of a sibling", np):
                pass
            self.assertIn("a stage of a sibling", str(summary()))
        finally:
            reset()
            set_mode(before)


if __name__ == "__main__":
    unittest.main()

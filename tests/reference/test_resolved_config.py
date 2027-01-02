"""R1: the 9-month and 24-month runs still resolve to the recorded configuration.

A failure lists every setting, move, export or default that changed. If the change is
meant, regenerate the records and let a reviewer read the diff::

    python -m tests.reference.resolved_config --write
"""

import importlib.util
import os
import tempfile
import unittest

from lisatools.utils import env_register
from tests.reference import env_reads
from tests.reference import resolved_config as rc


#: What the driver needs to compose a fit. A missing package skips the run records; a
#: package that is present and fails to import is a failure, not a skip.
_NEEDS = ("eryn", "gbgpu", "bbhx", "few", "phentax", "mpi4py", "mojito")


def _installed():
    return all(importlib.util.find_spec(name) is not None for name in _NEEDS)


class _Compare(unittest.TestCase):
    def compare(self, name, new):
        diffs = rc.differences(rc.load(name), new)
        if diffs:
            shown = "\n  ".join(d[:300] for d in diffs[:40])
            self.fail(f"{name}: {len(diffs)} difference(s) from the record\n  {shown}")


class KnobDefaultsTest(_Compare):
    def test_every_environment_default_is_unchanged(self):
        self.compare("knobs", env_reads.scan(register=env_register))


@unittest.skipUnless(_installed(), f"needs {', '.join(_NEEDS)}")
class ResolvedRunTest(_Compare):
    def test_9mo(self):
        self.compare("resolved_9mo", rc.resolve_run("9mo"))

    def test_24mo(self):
        self.compare("resolved_24mo", rc.resolve_run("24mo"))


class PackageTest(unittest.TestCase):
    """The records are compared with this checkout, not with another one."""

    def test_another_checkout_is_refused(self):
        rc.check_package(os.path.join(rc.ROOT, "src", "lisatools"))
        rc.check_package(os.path.join(os.sep, "env", "site-packages", "lisatools"))
        with tempfile.TemporaryDirectory() as other:
            folder = os.path.join(other, "src", "lisatools")
            os.makedirs(folder)
            with self.assertRaisesRegex(RuntimeError, "Install this checkout"):
                rc.check_package(folder)


class AnyComputerTest(unittest.TestCase):
    def test_home_folders_read_the_same_everywhere(self):
        for folder in (os.path.expanduser("~"), "/Users/somebody", "/home/runner"):
            self.assertEqual(rc.canonical(folder + "/data/file.h5"), "<HOME>/data/file.h5")
        self.assertEqual(rc.canonical("/data/home/x.h5"), "/data/home/x.h5")


class DifferencesTest(unittest.TestCase):
    """The comparison itself must notice a change of value, type, key or length."""

    def test_it_sees_changes(self):
        old = {"a": 1, "b": [1, 2], "c": {"d": "0.5"}}
        self.assertEqual(rc.differences(old, {"a": 1, "b": [1, 2], "c": {"d": "0.5"}}), [])
        for new in ({**old, "a": 2}, {**old, "b": [1, 2, 3]}, {**old, "b": [1, 3]},
                    {"a": 1, "b": [1, 2]}, {**old, "e": None}, {**old, "c": {"d": "0.50"}}):
            self.assertEqual(len(rc.differences(old, new)), 1, new)


if __name__ == "__main__":
    unittest.main()

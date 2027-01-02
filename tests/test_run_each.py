"""The tiers and the parts of tests/run_each.py."""

import pathlib
import subprocess
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent


def listed(*args):
    out = subprocess.run([sys.executable, str(HERE / "run_each.py"), "--list", *args],
                         capture_output=True, text=True, check=True)
    return {pathlib.Path(line).name for line in out.stdout.splitlines()}


class TiersTest(unittest.TestCase):
    def test_every_file_has_one_tier(self):
        tiers = [listed("--tier", name) for name in ("library", "globalfit", "cluster")]
        self.assertEqual(sum(map(len, tiers)), len(listed()))
        self.assertEqual(set().union(*tiers), listed())
        self.assertIn("test_sensitivity.py", tiers[0])
        self.assertIn("test_stock_globalfit.py", tiers[1])

    def test_the_named_files_exist(self):
        sys.path.insert(0, str(HERE))
        self.addCleanup(sys.path.remove, str(HERE))
        from run_each import CLUSTER, EMRI_FILES, LONG

        there = {p.name for p in HERE.glob("**/test_*.py")}
        self.assertEqual((CLUSTER | EMRI_FILES | set(LONG)) - there, set())

    def test_the_parts_together_are_all_files(self):
        parts = [listed("--part", name) for name in ("emri", "1/3", "2/3", "3/3")]
        self.assertEqual(sum(map(len, parts)), len(listed()))
        self.assertEqual(set().union(*parts), listed())


if __name__ == "__main__":
    unittest.main()

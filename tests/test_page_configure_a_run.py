"""The page "Configure a run": its table of settings, and the two commands with run_global.py.

The blocks of Python on the page are run by ``docs/run_pages.py``.
"""

import ast
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = pathlib.Path(__file__).resolve().parents[1]
PAGE = ROOT / "docs/source/howto/configure_a_run.md"
ROW = re.compile(r"^\| `(\w+)\.(\w+)`<br>(?:`(\w+)`|\(no variable\)) \| `([^`]+)` \|", re.MULTILINE)


def rows():
    """``(block, field, variable or None, default)`` for each line of the table."""
    return [(block, field, variable or None, ast.literal_eval(default))
            for block, field, variable, default in ROW.findall(PAGE.read_text(encoding="utf-8"))]


def other(value):
    """A value that differs from the default, as text for the environment."""
    if value is None or isinstance(value, bool):
        return "0" if value is not False else "1"
    if isinstance(value, (int, float)):
        return str(2 * value)
    return "synthetic"


class SettingsTableTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from lisatools.globalfit.stock import erebor

        cls.erebor = erebor
        names = {variable for _, _, variable, _ in rows() if variable}
        kept = {k: v for k, v in os.environ.items() if k not in names}
        cls.clean = mock.patch.dict(os.environ, kept, clear=True)

    def fit(self, **variables):
        with self.clean, mock.patch.dict(os.environ, variables):
            return self.erebor.get_stock("all_sources")

    def test_the_table_is_read(self):
        self.assertGreaterEqual(len(rows()), 20)

    def test_the_defaults(self):
        fit = self.fit()
        for block, field, _, default in rows():
            with self.subTest(f"{block}.{field}"):
                self.assertEqual(getattr(getattr(fit, block), field), default)

    def test_every_variable_has_its_effect(self):
        for block, field, variable, default in rows():
            if variable is None:
                continue
            with self.subTest(variable):
                fit = self.fit(**{variable: other(default)})
                self.assertNotEqual(getattr(getattr(fit, block), field), default)

    def test_settings_without_a_variable(self):
        """The page names the fits whose band cannot be set from outside."""
        with self.clean, mock.patch.dict(os.environ, MIN_FREQ="1e-3", MAX_FREQ="5e-3"):
            deaf = {name for name in self.erebor.__stock_globalfit_options__
                    if self.erebor.get_stock(name).general.max_freq != 5e-3}
        self.assertEqual({name.removesuffix("_lite") for name in deaf},
                         {"blank", "noise_only", "noise_sgwb", "vgb"})


class CommandTest(unittest.TestCase):
    """The settings file of the page, and a ready-made fit without a file."""

    def run_global(self, folder, *arguments, **variables):
        environment = {**os.environ, "MAKE_DIAGNOSTIC_PLOTS": "0", "USE_GPU": "0", **variables}
        out = subprocess.run([sys.executable, str(ROOT / "scripts/run_global.py"), *arguments],
                             cwd=folder, env=environment, capture_output=True, text=True, timeout=900)
        self.assertEqual(out.returncode, 0, out.stderr[-3000:])
        from lisatools.globalfit.hdfbackend import GFHDFBackend

        store = pathlib.Path(folder, "my_run", "noise_smoke_test_testing.h5")
        return GFHDFBackend(str(store)).iteration

    def test_the_settings_file(self):
        code = re.search(r"```py\n# my_settings.py\n(.*?)```", PAGE.read_text(encoding="utf-8"), re.S).group(1)
        with tempfile.TemporaryDirectory() as folder:
            pathlib.Path(folder, "my_settings.py").write_text(code)
            self.assertEqual(self.run_global(folder, "-sfp", "my_settings.py"), 5)

    def test_without_a_file(self):
        with tempfile.TemporaryDirectory() as folder:
            self.assertEqual(self.run_global(folder, "--stock", "noise_only_lite", DATA_MODE="synthetic",
                                             NUM_ITERATIONS="5", FILE_STORE_DIR="my_run"), 5)


if __name__ == "__main__":
    unittest.main()

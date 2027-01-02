"""The logging rules of docs/conventions.md ("Logging")."""

import ast
import logging
import pathlib
import re
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src" / "lisatools"

#: Only the run and the command-line tools configure logging.
MAY_CONFIGURE = {"__init__.py", "globalfit/loginfo.py", "globalfit/monitor/__main__.py",
                 "globalfit/monitor/_generator.py", "globalfit/monitor/rank.py",
                 "globalfit/staged/command.py", "globalfit/warmstart/para_search.py"}


def pattern(path, name):
    """The regular expression that ``path`` assigns to ``name``, without importing the file."""
    for node in ast.parse((ROOT / path).read_text()).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == name:
            return re.compile(*[eval(ast.unparse(a), {"re": re}) for a in node.value.args])
    raise AssertionError(f"{path} has no {name}")


class LoggingRulesTest(unittest.TestCase):
    def test_only_the_run_and_the_tools_configure_logging(self):
        found = {p.relative_to(SOURCE).as_posix() for p in SOURCE.rglob("*.py")
                 if re.search(r"\.addHandler\(|\.setLevel\(|basicConfig\(|captureWarnings\(", p.read_text())}
        self.assertEqual(found, MAY_CONFIGURE)

    def test_the_package_is_silent_until_logging_is_configured(self):
        code = ("import logging, lisatools\n"
                "log = logging.getLogger('lisatools.sensitivity')\n"
                "log.warning('one')\n"
                "logging.basicConfig(level='INFO')\n"
                "log.info('two')\n")
        out = subprocess.run([sys.executable, "-W", "ignore", "-c", code], capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(out.stderr.split(), ["INFO:lisatools.sensitivity:two"])


CODE = """
import logging, sys, warnings
from lisatools.globalfit.loginfo import setup_root_file_handler
from lisatools.utils.deprecation import deprecated
for _ in range(2):
    setup_root_file_handler(sys.argv[1], filename="run.log", rank="r2/c2")
log = logging.getLogger("lisatools.globalfit.moves.gb")
log.setLevel("INFO")
log.info("[GB_TIMING rj_prior] total=5.0s a=1.0s | n=3 | tail")
def noisy():
    warnings.warn("look here")
    deprecated("old name", "Use the new one.")
for _ in range(3):
    noisy()
    with warnings.catch_warnings():      # makes Python forget what it has shown
        warnings.simplefilter("ignore")
"""


class RunLogTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as folder:
            out = subprocess.run([sys.executable, "-c", CODE, folder], capture_output=True, text=True)
            assert out.returncode == 0, out.stderr
            cls.stderr = out.stderr
            cls.lines = (pathlib.Path(folder) / "run.log").read_text().splitlines()

    def test_every_record_names_the_rank(self):
        records = [line for line in self.lines if re.match(r"\d{4}-", line)]
        self.assertEqual(len(records), 3)
        for line in records:
            self.assertRegex(line, r"^\S+ \S+ - \S+@r2/c2 - [A-Z]+ - ")

    def test_a_warning_is_written_once_and_still_shown(self):
        for text in ("UserWarning: look here", "old name is deprecated and will be removed"):
            self.assertEqual(sum(text in line for line in self.lines), 1, text)
            self.assertEqual(self.stderr.count(text), 1, text)

    def test_the_tools_that_read_the_log_still_match(self):
        line = next(x for x in self.lines if "[GB_TIMING" in x)
        match = pattern("src/lisatools/globalfit/monitor/_generator.py", "TIM_RE").match(line)
        self.assertEqual(match.group(2, 3), ("rj_prior", "5.0"))
        digest = pathlib.Path("scripts/diagnostics/gf_run_log_digest.py")
        match = pattern(digest, "TS").match(line)
        self.assertEqual(match.group(3, 4), ("lisatools.globalfit.moves.gb@r2/c2", "INFO"))
        self.assertTrue(match.group(5).startswith("[GB_TIMING rj_prior]"))


if __name__ == "__main__":
    unittest.main()

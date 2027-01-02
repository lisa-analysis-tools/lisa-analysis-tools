"""The public names of the package are the ones in tests/data/public_names.txt.

A name that is added or removed on purpose is written there with

    python tests/test_public_names.py --write

so that a review sees the change of the interface as a change of that file. What the headings
mean is on the page docs/source/about/stability.md.
"""

import importlib
import os
import pathlib
import subprocess
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
SNAPSHOT = ROOT / "tests" / "data" / "public_names.txt"

MODULES = {
    "stable": [
        "lisatools",
        "lisatools.analysiscontainer",
        "lisatools.detector",
        "lisatools.domains",
        "lisatools.response",
        "lisatools.response.directresponse",
        "lisatools.response.tdiconfig",
        "lisatools.response.tdionfly",
        "lisatools.sensitivity",
        "lisatools.sources.bbh",
        "lisatools.sources.emri",
        "lisatools.sources.gb",
        "lisatools.sources.sobbh",
        "lisatools.sources.waveformbase",
        "lisatools.utils.constants",
    ],
    "experimental": [
        "lisatools.globalfit",
        "lisatools.globalfit.api",
        "lisatools.globalfit.compare",
        "lisatools.globalfit.hdfbackend",
        "lisatools.globalfit.stock.erebor",
        "lisatools.globalfit.store",
        "lisatools.testing",
    ],
}
#: Methods of a fit; the other attributes of the class are internal.
FIT = "lisatools.globalfit.stock.base.StockGlobalFit"
FIT_METHODS = ["add_block", "add_branch", "add_move", "add_operator", "build", "list_moves", "list_operators",
               "remove_branch", "run", "sample"]


def public_names():
    """The text of the snapshot, from the package as it is."""
    lines = []
    for level, modules in MODULES.items():
        for name in modules:
            lines += [f"[{level}] {name}"]
            lines += [f"    {x}" for x in sorted(importlib.import_module(name).__all__)]
    return "\n".join(lines + [f"[experimental] {FIT}"] + [f"    {x}" for x in FIT_METHODS]) + "\n"


class PublicNamesTest(unittest.TestCase):
    maxDiff = None

    def test_the_names_are_those_of_the_snapshot(self):
        self.assertEqual(public_names(), SNAPSHOT.read_text(),
                         "\nOn purpose? python tests/test_public_names.py --write")

    def test_every_name_exists(self):
        for name in sum(MODULES.values(), []):
            module = importlib.import_module(name)
            self.assertEqual(len(set(module.__all__)), len(module.__all__), name)
            for x in module.__all__:
                self.assertTrue(hasattr(module, x), f"{name}.{x}")
        from lisatools.globalfit.stock import StockGlobalFit

        for x in FIT_METHODS:
            self.assertTrue(callable(getattr(StockGlobalFit, x)), x)

    def test_the_page_names_every_module(self):
        page = (ROOT / "docs" / "source" / "about" / "stability.md").read_text()
        for name in sum(MODULES.values(), []):
            self.assertIn(f"`{name}`", page)


class ExperimentalWarningTest(unittest.TestCase):
    def output(self, code, **env):
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                             env={**{k: v for k, v in os.environ.items() if k != "SLURM_PROCID"}, **env})
        self.assertEqual(out.returncode, 0, out.stderr[-3000:])
        return out.stderr

    def test_it_comes_once_and_can_be_silenced(self):
        use = "from lisatools.globalfit import Recipe\nfrom lisatools.globalfit.stock import erebor\n"
        text = self.output(use)
        self.assertEqual(text.count("ExperimentalWarning"), 1)
        self.assertIn("<string>:1: ExperimentalWarning", text)  # the line that asked for it
        self.assertNotIn("ExperimentalWarning", self.output(use, SLURM_PROCID="1"))
        self.assertNotIn("ExperimentalWarning", self.output("import lisatools"))
        page = (ROOT / "docs" / "source" / "about" / "stability.md").read_text()
        silence = page.split("```python\n")[1].split("```")[0]
        self.assertNotIn("ExperimentalWarning", self.output(silence + use))


if __name__ == "__main__":
    if sys.argv[1:] == ["--write"]:
        SNAPSHOT.write_text(public_names())
    else:
        unittest.main()

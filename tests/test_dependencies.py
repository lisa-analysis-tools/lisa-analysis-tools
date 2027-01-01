"""What the code imports is declared in pyproject.toml, read from the source without importing it."""

import ast
import pathlib
import re
import sys
import tomllib
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src" / "lisatools"
PROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
IMPORT_NAME = {"mojito-processor": "MojitoProcessor", "pyyaml": "yaml"}

# Nothing imports these. They are old code that is to be removed.
OLD = {"globalfit/diagnosticplot.py", "globalfit/generatefuncs.py", "globalfit/mbhsearch.py",
       "globalfit/moves/gb_likelihood.py"}


def declared(requirements):
    names = {re.match(r"[\w.-]+", r).group() for r in requirements}
    return {IMPORT_NAME.get(name, name) for name in names}


def imports_at_the_top(path):
    """Third-party packages that ``path`` imports when it is imported itself."""
    found, todo = set(), list(ast.parse(path.read_text()).body)
    while todo:
        node = todo.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Try)):
            continue                      # imported on use, or optional
        if isinstance(node, ast.If) and re.search("TYPE_CHECKING|__main__", ast.unparse(node.test)):
            continue
        if isinstance(node, ast.Import):
            found |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and not node.level:
            found.add(node.module.split(".")[0])
        todo += ast.iter_child_nodes(node)
    return found - set(sys.stdlib_module_names) - {"lisatools"}


class DependenciesTest(unittest.TestCase):
    def test_imports_at_the_top_of_the_files_are_declared(self):
        library = declared(PROJECT["dependencies"])
        extras = {k: declared(v) for k, v in PROJECT["optional-dependencies"].items()}
        for path in sorted(SOURCE.rglob("*.py")):
            name = path.relative_to(SOURCE).as_posix()
            if name in OLD or name.startswith("globalfit/monitor/"):
                continue
            allowed = set(library)
            if name.startswith("globalfit/"):
                allowed |= extras["globalfit"]
            if name.startswith("jax/"):
                allowed.add("jax")
            if name == "globalfit/gathergalaxy.py":      # the galactic binaries import it on use
                allowed |= extras["gb"]
            with self.subTest(name):
                self.assertEqual(imports_at_the_top(path) - allowed, set())

    def test_packages_of_the_family_have_a_lower_limit(self):
        lists = [PROJECT["dependencies"], *PROJECT["optional-dependencies"].values()]
        family = [r for r in sum(lists, []) if declared([r]) & {"gpubackendtools", "eryn", "gbgpu", "bbhx"}]
        self.assertGreaterEqual(len(family), 4)
        for requirement in family:                      # without one pip takes an old version from PyPI
            self.assertIn(">=", requirement)

    def test_the_errors_name_an_extra_that_has_the_package(self):
        extras = {k: declared(v) for k, v in PROJECT["optional-dependencies"].items()}
        calls = [m for path in SOURCE.rglob("*.py") if path.name != "optional.py"
                 for m in re.findall(r'optional_import\("([\w.]+)", "(\w+)"\)', path.read_text())]
        self.assertGreater(len(calls), 5)
        for module, extra in calls:
            self.assertIn(module.split(".")[0], extras[extra])

    def test_no_wrong_or_retired_package(self):
        lists = [PROJECT["dependencies"], *PROJECT["optional-dependencies"].values()]
        for name in ("lisatools", "fastlisaresponse"):     # "lisatools" is another project on PyPI
            self.assertFalse(any(name in declared(requirements) for requirements in lists))
        self.assertNotIn("emri", PROJECT["optional-dependencies"])


if __name__ == "__main__":
    unittest.main()

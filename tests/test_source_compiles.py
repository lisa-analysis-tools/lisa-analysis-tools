r"""Every Python file compiles without a warning, and no docstring has lost a backslash.

``"\pm"`` in a normal string gives a warning, but only when Python compiles the file for the first
time. ``"\beta"`` gives none: it is the character "backspace" and then "eta".
"""

import ast
import pathlib
import re
import unittest
import warnings

ROOT = pathlib.Path(__file__).resolve().parents[1]
WITH_DOCSTRING = (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)


def files(*folders):
    return [path for folder in folders for path in sorted((ROOT / folder).rglob("*.py"))]


class SourceCompilesTest(unittest.TestCase):
    def test_no_file_gives_a_warning(self):
        paths = files("src", "scripts", "tests", "examples")
        self.assertGreater(len(paths), 100)
        for path in paths:
            with self.subTest(path.relative_to(ROOT)), warnings.catch_warnings():
                warnings.simplefilter("error")
                compile(path.read_text(encoding="utf-8"), str(path), "exec")

    def test_the_docstrings_have_their_backslashes(self):
        for path in files("src"):
            with self.subTest(path.relative_to(ROOT)), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                tree = ast.parse(path.read_text(encoding="utf-8"))
                texts = [ast.get_docstring(n, clean=False) or "" for n in ast.walk(tree) if isinstance(n, WITH_DOCSTRING)]
                lost = re.findall("[\a\b\v\f\r]\\w*|\t(?:heta|au|imes)\\b", "\n".join(texts))
                self.assertEqual(lost, [])


if __name__ == "__main__":
    unittest.main()

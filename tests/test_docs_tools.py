"""The two scripts behind the documentation: docs/fetch_latw.py and docs/run_pages.py."""

import contextlib
import glob
import importlib.util
import io
import os
import re
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

DOCS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docs")


def setUpModule():
    global fetch_latw, run_pages
    sys.path.insert(0, DOCS)
    try:
        import fetch_latw
        import run_pages
    finally:
        sys.path.remove(DOCS)


class FetchLATW(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.repo = os.path.join(tmp.name, "repo")
        self.folder = os.path.join(tmp.name, "latw")
        os.makedirs(os.path.join(self.repo, "tutorials"))
        for name in fetch_latw.NOTEBOOKS + ["09_NotForTheSite.ipynb"]:
            with open(os.path.join(self.repo, "tutorials", name), "w") as handle:
                handle.write("{}")
        self.git("init", "-q")
        self.commit = self.commit_all()

    def git(self, *args):
        who = ["-c", "user.name=test", "-c", "user.email=test@example.org"]
        return subprocess.run(
            ["git", "-C", self.repo, *who, *args], check=True, capture_output=True, text=True
        ).stdout.strip()

    def commit_all(self):
        self.git("add", "tutorials")
        self.git("commit", "-q", "-m", "tutorials")
        return self.git("rev-parse", "HEAD")

    def fetch(self, commit):
        with mock.patch.object(fetch_latw, "wanted_commit", return_value=commit):
            with contextlib.redirect_stdout(io.StringIO()):
                fetch_latw.fetch(self.folder, self.repo)

    def test_the_listed_notebooks_and_no_others(self):
        self.fetch(self.commit)
        self.assertEqual(sorted(os.listdir(self.folder)), sorted(fetch_latw.NOTEBOOKS + ["COMMIT"]))
        self.assertEqual(fetch_latw.fetched_commit(self.folder), self.commit)

    def test_an_unknown_commit_is_an_error(self):
        with self.assertRaises(subprocess.CalledProcessError):
            self.fetch("0" * 40)

    def test_a_missing_notebook_is_an_error_and_keeps_the_old_ones(self):
        self.fetch(self.commit)
        os.remove(os.path.join(self.repo, "tutorials", fetch_latw.NOTEBOOKS[3]))
        with self.assertRaisesRegex(FileNotFoundError, fetch_latw.NOTEBOOKS[3]):
            self.fetch(self.commit_all())
        self.assertEqual(fetch_latw.fetched_commit(self.folder), self.commit)

    def test_the_index_lists_what_is_fetched(self):
        with open(os.path.join(DOCS, "source", "index.rst")) as handle:
            index = handle.read()
        for name in fetch_latw.NOTEBOOKS:
            self.assertIn("latw/" + os.path.splitext(name)[0], index)
        self.assertRegex(fetch_latw.wanted_commit(), r"^[0-9a-f]{40}$")


class ApiPages(unittest.TestCase):
    def test_every_module_that_a_page_describes_exists(self):
        """A missing one leaves an empty place on the page, and only a warning in the build."""
        pages = glob.glob(os.path.join(DOCS, "source", "**", "*.rst"), recursive=True)
        named = {}
        for page in pages:
            with open(page, encoding="utf-8") as text:
                for module in re.findall(r"automodule:: ([\w.]+)", text.read()):
                    named[module] = os.path.basename(page)
        self.assertIn("lisatools.globalfit.monitor", named)
        missing = {m: page for m, page in named.items()
                   if m.startswith("lisatools.") and importlib.util.find_spec(m) is None}
        self.assertEqual(missing, {})


class RunPages(unittest.TestCase):
    def run_text(self, text, name="page.md"):
        with tempfile.TemporaryDirectory() as tmp:
            page = os.path.join(tmp, name)
            with open(page, "w") as handle:
                handle.write(text)
            script = os.path.join(DOCS, "run_pages.py")
            return subprocess.run([sys.executable, script, page], capture_output=True, text=True)

    def test_blocks_share_their_names_and_run_in_order(self):
        done = self.run_text("```python\na = 2\n```\ntext\n```sh\nfalse\n```\n```python\nprint(a * 21)\n```\n")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("42", done.stdout)

    def test_a_failing_block_fails_and_names_the_line_of_the_page(self):
        done = self.run_text("text\n\n```python\na = 1\nassert a == 2\n```\n")
        self.assertEqual(done.returncode, 1)
        self.assertIn("line 5", done.stderr)

    def test_restructured_text(self):
        page = ("Title\n=====\n\n.. code-block:: python\n\n    def f(x):\n\n        return 2 * x\n\ntext\n\n"
                ".. code-block:: sh\n\n    false\n\n.. code-block:: python\n\n    print(f(21))\n    assert f(1) == {}\n")
        done = self.run_text(page.format(2), "page.rst")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("42", done.stdout)
        done = self.run_text(page.format(3), "page.rst")
        self.assertEqual(done.returncode, 1)
        self.assertIn("line 19", done.stderr)

    def test_a_marked_block_is_not_run(self):
        done = self.run_text("<!-- not run: needs a GPU -->\n```python\nraise RuntimeError\n```\n")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("needs a GPU", done.stdout)

    def test_the_listed_pages_exist_and_have_blocks(self):
        for page in run_pages.PAGES:
            self.assertTrue(run_pages.blocks(os.path.join(DOCS, "..", page)), page)


if __name__ == "__main__":
    unittest.main()

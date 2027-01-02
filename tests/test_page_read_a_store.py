"""Every block of code on the page "Read the output of a fit" runs, in the order of the page."""

import importlib.util
import pathlib
import re
import subprocess
import sys
import tempfile
import unittest

PAGE = pathlib.Path(__file__).resolve().parents[1] / "docs/source/howto/read_a_store.md"


class ReadAStorePageTest(unittest.TestCase):
    def test_the_code_runs(self):
        blocks = re.findall(r"```python\n(.*?)```", PAGE.read_text(), re.S)
        self.assertIn("my_run_testing.h5", blocks[0])       # a file that the reader has
        self.assertGreater(len(blocks), 15)
        if importlib.util.find_spec("arviz") is None:       # an extra: lisaanalysistools[arviz]
            blocks = [block for block in blocks if not re.search("arviz|xarray", block)]
        code = "import matplotlib; matplotlib.use('Agg')\n" + "\n".join(blocks[1:])
        with tempfile.TemporaryDirectory() as folder:
            script = pathlib.Path(folder, "page.py")
            script.write_text(code)
            out = subprocess.run([sys.executable, "-W", "ignore", str(script)], cwd=folder,
                                 capture_output=True, text=True, timeout=900)
        self.assertEqual(out.returncode, 0, out.stderr[-3000:])
        for shown in ("300 iterations, 4 walkers", "iteration  walker  leaf  log10_amp     f_mhz",
                      "['logSoms_d', 'logSa_a'] ['Soms_d', 'Sa_a']", "64 64 5.0",
                      "ln(m/sqrt(Hz))", "sessions/000/settings", "WDMSignal (3, 4, 64)",
                      "These walkers belong to one run", "(300, 2, 4)", "rhat"):
            self.assertIn(shown, out.stdout)
        if "to_arviz" in code:
            self.assertIn("line_f_mhz[0]", out.stdout)


if __name__ == "__main__":
    unittest.main()

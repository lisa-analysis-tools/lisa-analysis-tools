"""Every block of code on the page "Use a block written for enchilada" runs, in the order of the page."""

import importlib.util
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
PAGE = ROOT / "docs/source/howto/use_an_enchilada_block.md"


@unittest.skipUnless(importlib.util.find_spec("enchilada"), "needs enchilada: pip install enchilada")
class EnchiladaBlockPageTest(unittest.TestCase):
    def test_the_code_runs(self):
        code = re.findall(r"```python\n(.*?)```", PAGE.read_text(), re.S)
        self.assertEqual(len(code), 4)
        with tempfile.TemporaryDirectory() as folder:
            script = pathlib.Path(folder, "page.py")
            script.write_text("\n".join(code))
            path = os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH", "")])
            out = subprocess.run([sys.executable, "-W", "ignore", str(script)], cwd=folder,
                                 env={**os.environ, "PYTHONPATH": path}, capture_output=True, text=True, timeout=900)
        self.assertEqual(out.returncode, 0, out.stderr[-3000:])

        number = r"(-?[\d.]+) \+- ([\d.]+)"
        found = re.findall(rf"walker (\d): a = {number}, b = {number}", out.stdout)
        self.assertEqual([w for w, *_ in found], list("0123"))
        for w, a, a_width, b, b_width in found:
            with self.subTest(walker=w):        # 3 and 0 are in the data
                self.assertLess(abs(float(a) - 3.0), 4 * 0.031)
                self.assertLess(abs(float(b)), 4 * 0.031)
                for width in (a_width, b_width):
                    self.assertTrue(0.015 < float(width) < 0.055, width)
        last = re.findall(r"variance \[(.*?)\] a \[(.*?)\]", out.stdout, re.S)[-1]
        for values, want, width in zip(last, (1e-44, 3e-23), (0.03, 0.15)):
            for value in map(float, values.split()):
                self.assertLess(abs(value / want - 1), width)


if __name__ == "__main__":
    unittest.main()

"""Every block of code on the page "Fit with blocks and one walker" runs, in the order of the page.

The blocks marked ```py need enchilada, and run when it is installed.
"""

import importlib.util
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
PAGE = ROOT / "docs/source/howto/one_walker.md"

#: What the page says that the reader has: data and two blocks of enchilada.
THEIRS = """
from enchilada import L1Data
from tests._single_walker_blocks import TheirSine, TheirWhite
observed = L1Data({"A": DATA}, sample_rate_hz=1 / DT, tdi_generation="2.0",
                  physical_observable="fractional_frequency")
their_noise, their_sine = TheirWhite(), TheirSine()
"""


class OneWalkerPageTest(unittest.TestCase):
    def test_the_code_runs(self):
        blocks = re.findall(r"```(python|py)\n(.*?)```", PAGE.read_text(), re.S)
        code = [text for kind, text in blocks if kind == "python"]
        self.assertEqual((len(code), len(blocks)), (4, 5))
        if importlib.util.find_spec("enchilada") is not None:
            code += [THEIRS] + [text for kind, text in blocks if kind == "py"]
        with tempfile.TemporaryDirectory() as folder:
            script = pathlib.Path(folder, "page.py")
            script.write_text("\n".join(code))
            path = os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH", "")])
            out = subprocess.run([sys.executable, "-W", "ignore", str(script)], cwd=folder,
                                 env={**os.environ, "PYTHONPATH": path}, capture_output=True, text=True, timeout=900)
        self.assertEqual(out.returncode, 0, out.stderr[-3000:])

        # two chains at the true frequency, and two that are stuck and look finished
        found = {int(seed): tuple(map(float, rest)) for seed, *rest in re.findall(
            r"seed (\d): ([\d.]+) \+- ([\d.]+) mHz, log-likelihood (-\d+)", out.stdout)}
        self.assertEqual(set(found), {3, 4, 5, 6})
        for seed, (f_mhz, spread, log_like) in found.items():
            with self.subTest(seed=seed):
                self.assertLess(spread, 0.003)
                self.assertEqual(abs(f_mhz - 4.0) < 0.001, seed in (5, 6))
                self.assertEqual(log_like > -5400, seed in (5, 6))


if __name__ == "__main__":
    unittest.main()

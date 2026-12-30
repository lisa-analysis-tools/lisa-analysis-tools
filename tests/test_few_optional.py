"""lisatools works without FastEMRIWaveforms, and importing it leaves the random numbers alone."""

import os
import subprocess
import sys
import tempfile
import textwrap
import unittest

# A stand-in for the package: like the real one, it reseeds NumPy when it is imported.
FAKE_FEW = {
    "few/__init__.py": "__version__ = '9.9'\nfrom .trajectory import dopr853\n",
    "few/trajectory/__init__.py": "",
    "few/trajectory/dopr853.py": "import numpy as np\nnp.random.seed(5)\n",
    "few/utils/__init__.py": "",
    "few/utils/utility.py": "def get_viewing_angles(*a):\n    return 0.0, 0.0\n",
    "few/waveform/__init__.py": "",
    "few/waveform/waveform.py": "GenerateEMRIWaveform = None\n",
}

# Put in front of the installed package, if there is one: only the stand-in in FOLDER, or nothing.
FINDER = """
import importlib.machinery, sys
FOLDER = {folder!r}
class _Few:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] != "few":
            return None
        if FOLDER is None:
            raise ModuleNotFoundError("No module named 'few'", name="few")
        return importlib.machinery.PathFinder.find_spec(name, path or [FOLDER])
sys.meta_path.insert(0, _Few())
"""


def run_child(code, fake=None):
    """Run ``code`` in a new process with the stand-in in the folder ``fake``, or without few."""
    code = FINDER.format(folder=fake) + textwrap.dedent(code)
    out = subprocess.run([sys.executable, "-W", "ignore", "-c", code],
                         capture_output=True, text=True, timeout=600)
    if out.returncode != 0:
        raise AssertionError(out.stderr[-4000:])
    return out.stdout


class FewIsOptionalTest(unittest.TestCase):
    def test_the_stock_fits_work_without_few(self):
        run_child("""
            from unittest import mock
            from lisatools.globalfit.stock import erebor
            from lisatools.globalfit.stock.base import StockGlobalFit

            assert "few" not in sys.modules
            for name, _ in erebor.get_stock_options():
                erebor.get_stock(name)
            with mock.patch.object(StockGlobalFit, "build_general", return_value="built"):
                fit = erebor.all_sources()
                for other in ("gb", "vgb", "mbh", "sobbh"):     # they need other packages
                    fit.remove_branch(other)
                try:
                    fit.build_general()
                except ImportError as exc:
                    assert "gpu_backend" in str(exc) and "remove_branch" in str(exc), exc
                else:
                    raise AssertionError("an EMRI branch was built without few")
                fit.remove_branch("emri")
                assert fit.build_general() == "built"
        """)

    def test_an_emri_waveform_without_few_says_what_to_install(self):
        run_child("""
            from lisatools.sources.emri import EMRITDIWaveform, emri_kerr_domain_mask
            from lisatools.sources.emri import few_domain_guard
            for call in (EMRITDIWaveform, lambda: emri_kerr_domain_mask(0.5, 12.0, 0.3)):
                try:
                    call()
                except ImportError as exc:
                    assert "install.sh" in str(exc), exc
                else:
                    raise AssertionError("no error")
            try:
                with few_domain_guard():
                    raise KeyError("passes through")
            except KeyError:
                pass
        """)


class RandomStateTest(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        for name, text in FAKE_FEW.items():
            path = os.path.join(self.folder.name, name)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w") as f:
                f.write(text)

    def test_the_first_import_keeps_the_random_state(self):
        run_child("""
            import numpy as np
            from lisatools.sources.emri._few import import_few

            np.random.seed(1234)
            np.random.randn(3)                      # an odd number: the spare normal is kept too
            before = np.random.get_state()
            import_few("few.waveform.waveform")
            assert "few.trajectory.dopr853" in sys.modules
            after = np.random.get_state()
            assert all(np.array_equal(a, b) for a, b in zip(before, after))
            np.random.seed(5)                       # what a plain import would have left behind
            assert not np.array_equal(before[1], np.random.get_state()[1])
        """, fake=self.folder.name)

    def test_a_released_few_is_refused_with_its_version(self):
        run_child("""
            from lisatools.sources.emri._few import require_few
            try:
                require_few()
            except ImportError as exc:
                assert "9.9" in str(exc) and "gpu_backend" in str(exc), exc
            else:
                raise AssertionError("no error")
        """, fake=self.folder.name)


if __name__ == "__main__":
    unittest.main()

"""CuPy is installed, but the machine has no GPU: a login node, or a laptop with a CUDA plug-in."""

import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

#: Stands for CuPy: it can be imported, and everything that needs a device raises what CuPy raises.
#: With DEVICES=1 in the environment it says that there is one.
CUPY = '''
import os
from types import SimpleNamespace

class ndarray:
    """No array is one of CuPy's."""

class CUDARuntimeError(RuntimeError):
    pass

def _no_device(*args, **kwargs):
    raise CUDARuntimeError("cudaErrorNoDevice: no CUDA-capable device is detected")

class _Runtime:
    asked = 0
    def runtimeGetVersion(self):
        return 12090
    def getDeviceCount(self):
        type(self).asked += 1
        return int(os.environ["DEVICES"]) if "DEVICES" in os.environ else _no_device()
    def __getattr__(self, name):
        return _no_device

cuda = SimpleNamespace(runtime=_Runtime(), Device=_no_device)

def __getattr__(name):
    if name.startswith("__"):
        raise AttributeError(name)
    return _no_device
'''


class CupyWithoutGPUTest(unittest.TestCase):
    def run_code(self, code, **env):
        with tempfile.TemporaryDirectory(prefix="gf_no_gpu_") as folder:
            Path(folder, "cupy").mkdir()
            Path(folder, "cupy", "__init__.py").write_text(CUPY)
            settings = {k: v for k, v in os.environ.items() if k not in ("USE_GPU", "GPUS", "GPU_BACKEND")}
            settings["PYTHONPATH"] = os.pathsep.join([folder, str(ROOT), settings.get("PYTHONPATH", "")])
            done = subprocess.run([sys.executable, "-W", "ignore", "-c", textwrap.dedent(code)], cwd=folder,
                                  capture_output=True, text=True, env={**settings, **env})
        self.assertEqual(done.returncode, 0, done.stderr[-3000:])
        return done

    def test_a_fit_goes_on_with_the_cpu_and_says_so_once(self):
        code = """
            import cupy
            from tests._line_fit import PRIORS, TRUTH, add_to_data, blank_fit, line_template
            for folder in ("one", "two"):
                fit = blank_fit(folder)
                fit.add_branch("line", ndim=2, priors=PRIORS, signal_gen=line_template,
                               injection=TRUTH[None, :])
                fit.build()
                add_to_data(fit, line_template(*TRUTH))
                for model, state in fit.sample(iterations=2, progress=False):
                    pass
                assert fit.general_info.gpus is None, fit.general_info.gpus
            assert cupy.cuda.runtime.asked == 1, cupy.cuda.runtime.asked
        """
        said = self.run_code(code)
        self.assertEqual((said.stdout + said.stderr).count("runs on the CPU"), 1, said.stderr)
        self.assertIn("no CUDA-capable device", said.stdout + said.stderr)

    def test_the_devices_decide(self):
        for devices, expected in (("1", ([0], "cuda12x")), ("0", (None, "cpu"))):
            with self.subTest(devices):
                self.run_code(f"""
                    from lisatools.globalfit.stock.erebor.common import resolve_compute
                    assert resolve_compute(None, "cuda12x", None) == {expected}
                    assert resolve_compute(True, "cuda12x", [2]) == ([2], "cuda12x")
                    assert resolve_compute(False, "cuda12x", None) == (None, "cpu")
                """, DEVICES=devices)

    def test_the_moves_of_galactic_binaries_make_arrays_that_fit(self):
        code = """
            import cupy, numpy
            from lisatools.globalfit.moves import gbbands, gbspecialstretch
            from lisatools.globalfit.stock.erebor.common import resolve_compute
            resolve_compute({use_gpu}, "cuda12x", None)
            assert gbbands.cp is gbspecialstretch.cp is {expected}, gbbands.cp
        """
        for use_gpu, devices, expected in ((None, {}, "numpy"), (False, {}, "numpy"),
                                           (None, {"DEVICES": "1"}, "cupy")):
            with self.subTest(use_gpu=use_gpu, devices=devices):
                self.run_code(code.format(use_gpu=use_gpu, expected=expected), **devices)

    def test_a_fit_that_wants_the_cpu_says_nothing(self):
        said = self.run_code("""
            from lisatools.globalfit.stock import erebor
            assert erebor.blank(nwalkers=2).make_general_settings().gpus is None
        """, USE_GPU="0")
        self.assertNotIn("CPU", said.stdout + said.stderr)

    def test_the_moves_of_single_sources_have_no_gpu_memory_to_free(self):
        self.run_code("""
            from lisatools.globalfit.moves import addremovemove
            assert addremovemove._xp_is_cupy
            addremovemove._free_pool()
        """, USE_GPU="0")


if __name__ == "__main__":
    unittest.main()

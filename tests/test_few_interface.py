"""The one module through which lisatools uses FastEMRIWaveforms (FEW)."""

import glob
import importlib.util
import os
import re
import subprocess
import sys
import unittest
from types import SimpleNamespace

import numpy as np

import lisatools
from lisatools.sources.emri import few_interface
from lisatools.utils.constants import YRSID_SI

PACKAGE = os.path.dirname(lisatools.__file__)
HAS_FEW = importlib.util.find_spec("few") is not None

#: Sky and spin angles, the last three in special directions: the same azimuth, a spin along the
#: pole, and a spin along the line of sight.
ANGLES = [(0.8, 2.0, 1.5, 1.2), (2.1, 5.1, 0.6, 3.9), (1.3, 0.7, 2.4, 4.4), (0.8, 1.2, 1.5, 1.2),
          (0.8, 2.0, 0.0, 0.0), (0.8, 2.0, 0.8, 2.0)]
PARAMS = (1e6, 30.0, 0.9, 8.0, 0.3, 1.0, 1.0, 0.8, 2.0, 1.5, 1.2, 0.1, 0.2, 0.3)


class OnlyDoorTest(unittest.TestCase):
    def test_no_other_module_reaches_into_few(self):
        """No import of FEW elsewhere, and none of the attributes that hold its objects."""
        inside = re.compile(
            r"^\s*(import|from) few\b|\bimport_few\b|[\"']few\.|\.waveform_generator\b"
            r"|\.inspiral_generator\b|\.integrator_\w+|\.eval_integrator|return_sparse_holder=", re.M)
        found = {}
        for path in glob.glob(os.path.join(PACKAGE, "**", "*.py"), recursive=True):
            if path == few_interface.__file__:
                continue
            with open(path) as f:       # double backticks: a docstring may name the things of FEW
                hits = [line.strip() for line in f if inside.search(line) and "``" not in line]
            if hits:
                found[os.path.relpath(path, PACKAGE)] = hits
        self.assertEqual(found, {})


class FakeModel:
    """Takes a call of FEW's model and keeps its arguments."""

    def __init__(self):
        self.inspiral_kwargs = {"err": 1e-11}
        self.calls = []

    def __call__(self, *args, fail=False, **kwargs):
        self.calls.append((args, kwargs))
        self.inspiral_kwargs.update(kwargs.get("inspiral_kwargs", {}))      # as FEW does
        if fail:
            raise ValueError("refused")
        x = np.zeros(1)
        return SimpleNamespace(t_arr=x, teuk_modes=x, ylms=x, ls=x, ms=x, ks=x, ns=x)


class ModeDataTest(unittest.TestCase):
    def setUp(self):
        self.model = FakeModel()

    def test_the_arguments(self):
        times = np.linspace(0, 1e5, 20)
        out = few_interface.mode_data(self.model, PARAMS, T=YRSID_SI / 2, dt=5.0, times=times,
                                      mode_selection_threshold=1e-3)
        (args, kwargs), = self.model.calls
        theta, phi = few_interface.viewing_angles(*PARAMS[7:11])
        self.assertEqual(args, PARAMS[:6] + (theta, phi))
        self.assertEqual((kwargs["dist"], kwargs["T"], kwargs["dt"]), (1.0, 0.5, 5.0))
        self.assertEqual([kwargs[f"Phi_{x}0"] for x in ("phi", "theta", "r")], list(PARAMS[11:]))
        self.assertEqual(kwargs["mode_selection_threshold"], 1e-3)
        self.assertIs(kwargs["inspiral_kwargs"]["new_t"], times)
        self.assertIsNone(out.phases)
        self.assertFalse(out.integrate_backwards)

    def test_a_shared_model_keeps_its_options(self):
        times = np.linspace(0, 1e5, 20)
        few_interface.mode_data(self.model, PARAMS, T=1e6, dt=5.0, times=times)
        with self.assertRaises(ValueError):
            few_interface.mode_data(self.model, PARAMS, T=1e6, dt=5.0, times=times, fail=True)
        self.assertEqual(self.model.inspiral_kwargs, {"err": 1e-11})


class AnglesTest(unittest.TestCase):
    def test_viewing_angles(self):
        # face on: the spin points away from the source position on the sky, to the observer
        self.assertAlmostEqual(few_interface.viewing_angles(1.0, 2.0, np.pi - 1.0, 2.0 + np.pi)[0], 0.0, places=7)
        np.testing.assert_allclose(few_interface.viewing_angles(np.pi / 2, 0.0, 0.0, 0.0), (np.pi / 2, -np.pi / 2))

    def test_polarization_angle(self):
        # a spin along the pole and a source on the equator
        self.assertEqual(few_interface.polarization_angle(np.pi / 2, 0.3, 0.0, 0.0), np.pi / 2)
        self.assertAlmostEqual(few_interface.polarization_angle(np.pi / 2, np.pi / 2, np.pi / 2, 0.0), 0.0)

    @unittest.skipUnless(HAS_FEW, "needs FastEMRIWaveforms")
    def test_the_formulas_are_those_of_few(self):
        few = few_interface.import_few("few.utils.utility")
        for angles in ANGLES:
            with self.subTest(angles):      # to the last digit; the last one can be nan in both
                np.testing.assert_array_equal(few_interface.viewing_angles(*angles),
                                              few.get_viewing_angles(*angles))
                self.assertEqual(few_interface.polarization_angle(*angles), few.get_polarization_angle(*angles))


@unittest.skipUnless(HAS_FEW, "needs FastEMRIWaveforms")
class RandomStateTest(unittest.TestCase):
    """The same as in test_few_optional.py, with the real package."""

    CODE = """
import sys
import numpy as np
{imports}
np.random.seed(1234)
before = np.random.get_state()[1].copy()
{call}
assert "few" in sys.modules
print("same" if np.array_equal(before, np.random.get_state()[1]) else "changed")
"""

    def run_child(self, imports, call):
        out = subprocess.run([sys.executable, "-W", "ignore", "-c", self.CODE.format(imports=imports, call=call)],
                             capture_output=True, text=True, timeout=600)
        self.assertEqual(out.returncode, 0, out.stderr[-3000:])
        return out.stdout.split()[-1]

    def test_the_first_use_of_few_leaves_the_random_numbers_alone(self):
        imports = "from lisatools.sources.emri import emri_kerr_domain_mask\nassert 'few' not in sys.modules"
        self.assertEqual(self.run_child(imports, "assert emri_kerr_domain_mask(0.5, 12.0, 0.3)[0]"), "same")

    def test_a_plain_import_does_not(self):
        """If this fails, FEW no longer reseeds NumPy and the guard can go."""
        self.assertEqual(self.run_child("", "import few.trajectory.dopr853"), "changed")


if __name__ == "__main__":
    unittest.main()

"""The one module through which lisatools uses FastEMRIWaveforms (FEW)."""

import glob
import importlib.util
import os
import re
import subprocess
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

import lisatools
from lisatools.sources.emri import _few2, _few3, few_domain_guard, few_interface
from lisatools.utils.constants import YRSID_SI
from lisatools.utils.exceptions import WaveformDomainError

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
            if path in (few_interface.__file__, _few2.__file__, _few3.__file__):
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


class FakeOrbit:
    """A trajectory of FEW 3: ``Phi_phi = 3 t``, ``Phi_r = 2 t``, and a last row that continues."""

    def __init__(self, t):
        self.t = np.asarray(t, dtype=float)
        self.npoints = self.t.size

    def state_element_index(self, name):
        return ("p", "e", "Phi_phi", "Phi_r").index(name)

    def interpolate_solution(self, t, order=0):
        rates = np.array([0.0, 0.0, 3.0, 2.0])
        states = np.multiply.outer(rates, t if order == 0 else np.ones_like(t))
        return SimpleNamespace(t=t, state_vector=states)

    def get_spline_coefficients_for_labels(self, names):
        C = np.zeros((self.npoints, len(names), 8))
        for i, name in enumerate(names):
            if name != "Phi_theta":
                C[:, i] = 1 + np.arange(self.npoints)[:, None]
        return C


class FakeFew3:
    """The two parts of FEW 3's model that the interface calls. It puts the modes ``m = 0`` first."""

    steps = (0.0, 10.0, 30.0, 100.0)

    def __init__(self):
        self.orbits, self.options = [], []

    def trajectory_generator(self, orbit, **options):
        self.orbits.append(orbit)
        self.options.append(options)
        return FakeOrbit(self.steps)

    def mode_generator(self, orbit, specific_modes, mode_selector_kwargs):
        modes = np.array([(2, 0, 0, 1), (2, 1, 0, 0), (2, 2, 0, 0)] if specific_modes is None
                         else sorted(specific_modes.tolist(), key=lambda mode: mode[1] != 0))
        value = modes @ [1.0, 10.0, 100.0, 1000.0]
        return SimpleNamespace(
            modes=dict(zip("lmkn", modes.T)), amplitudes=np.multiply.outer(np.ones(len(orbit.t)), value + 0j),
            harmonics=np.concatenate([value, -value]) + 0j, mass_distance_amplitude_scale_factor=0.5, xp=np)


class Few3Test(unittest.TestCase):
    """What the interface changes in the results of FEW 3, with a stand-in for that package."""

    def setUp(self):
        self.few = FakeFew3()
        self.model = _few3.Model(self.few)

    def ask(self, params=PARAMS, **options):
        return few_interface.mode_data(self.model, params, T=1e5, dt=5.0, **options)

    def test_sign_scale_and_order_of_the_modes(self):
        modes = [(2, 2, 0, 0), (2, 0, 0, 1), (2, 1, 0, 0)]
        value = np.array([22.0, 1002.0, 12.0])
        out = self.ask(mode_selection=modes)
        self.assertEqual(list(zip(out.ls, out.ms, out.ks, out.ns)), modes)
        np.testing.assert_array_equal(out.teuk_modes, np.tile(-0.5 * value, (4, 1)))
        np.testing.assert_array_equal(out.ylms, [*value, *-value])
        np.testing.assert_array_equal(out.phases, np.multiply.outer(self.few.steps, [3.0, 0.0, 2.0]))
        self.assertEqual(self.few.options, [dict(duration=1e5, abs_tol=1e-11, rel_tol=0.0, max_step_size=1e5 / 7.5)])

    def test_a_retrograde_orbit(self):
        out = self.ask(PARAMS[:5] + (-1.0,) + PARAMS[6:])
        orbit, = self.few.orbits
        self.assertEqual((orbit["chi1"], orbit["x"]), (-0.9, 1.0))
        self.assertAlmostEqual(orbit["theta"], np.pi - few_interface.viewing_angles(*PARAMS[7:11])[0])
        np.testing.assert_array_equal(out.ylms, [1002.0, -12.0, 22.0, -1002.0, 12.0, -22.0])

    def test_the_times_after_the_orbit_are_left_out(self):
        self.assertEqual(self.ask(times=np.linspace(0, 200, 21)).t_arr[-1], 100.0)

    def test_the_orbit(self):
        self.ask()
        orbit = few_interface.last_orbit(self.model)
        times, C = few_interface.dense_output(orbit)
        self.assertEqual((times.shape, C.shape), ((4,), (3, 3, 8)))
        self.assertEqual((C[2, 0, 0], np.abs(C[:, 1]).max()), (3.0, 0.0))
        np.testing.assert_array_equal(few_interface.orbit_phases(orbit, 50.0), [[150.0, 0.0, 100.0]])
        with self.assertRaises(ValueError):     # FEW 3 gives nan there
            few_interface.orbit_phases(orbit, 100.1)

    def test_a_source_that_does_not_start_is_outside_the_domain(self):
        self.few.steps = (0.0,)
        with self.assertRaises(WaveformDomainError), few_domain_guard():
            self.ask()
        for message in ("Parameter 'p' with value 1 lies outside the domain of [2, 3]", "p is out of bounds (1)",
                        "value(s) outside of bounds", "Cannot generate a waveform: the trajectory has a single point",
                        "State vector contains NaN values"):
            with self.assertRaises(WaveformDomainError), few_domain_guard():
                raise ValueError(message)

    def test_an_option_without_a_counterpart_is_refused(self):
        with self.assertRaisesRegex(TypeError, "odd_option"):
            _few3.build_generator(force_backend="cpu", inspiral_kwargs=dict(err=1e-10, odd_option=1),
                                  sum_kwargs={}, mode_selector_kwargs={})

    def test_trajectories_from_other_processes(self):
        def evolve(orbit, **options):
            if orbit["p"] < 5:
                raise ValueError("p is out of bounds")
            return FakeFew3.trajectory_generator(self.few, orbit, **options)

        class Executor:
            def submit(self, function, *args):
                return SimpleNamespace(result=lambda: function(*args))

        rows = [PARAMS, PARAMS[:3] + (9.0,) + PARAMS[4:], PARAMS[:3] + (4.0,) + PARAMS[4:]]
        pool, cache = few_interface.trajectory_cache(self.model, 2, Executor())
        with mock.patch.dict(_few3._EVOLVE, evolve=evolve):
            stats = cache.precompute(lambda *row: self.ask(row), rows, pool)
        self.assertEqual(stats, dict(rows=3, computed=2, errors=1))
        self.assertEqual(self.few.options, 2 * [self.model.trajectory_kwargs(1e5)])
        for row in rows:
            self.ask(row)
        self.assertEqual((cache.hits, cache.misses, len(self.few.orbits)), (2, 1, 3))
        few_interface.remove_trajectory_cache(self.model)
        self.ask()
        self.assertEqual((cache.hits, cache.misses), (2, 1))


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
        if few_interface._few() is _few3:
            self.skipTest("FEW 3 has other formulas, see tests/reference/few_versions.py")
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
        """If this fails, FEW 2 no longer reseeds NumPy, as FEW 3, and the guard can go."""
        few3 = few_interface._few() is _few3
        name = "few.waveform" if few3 else "few.trajectory.dopr853"
        self.assertEqual(self.run_child("", f"import {name}"), "same" if few3 else "changed")


if __name__ == "__main__":
    unittest.main()

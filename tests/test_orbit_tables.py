"""Orbits that need the same tables share them, and get the numbers they always had."""

import copy
import gc
import pickle
import unittest
from unittest import mock

import numpy as np
from scipy.interpolate import CubicSpline

from lisatools import detector
from lisatools.detector import EqualArmlengthOrbits, ESAOrbits, Orbits

STEP = dict(force_backend="cpu", linear_interp_setup=False, dt=86400.0)


class OrbitTables(unittest.TestCase):
    def test_the_numbers(self):
        """A cubic spline through each column of the file."""
        for cls in (EqualArmlengthOrbits, ESAOrbits):
            for frame in ("ecliptic", "icrs"):
                orbits = cls(frame=frame, **STEP)
                for name in ("ltt", "x", "n", "v"):
                    table = getattr(orbits, name + "_base")
                    want = CubicSpline(orbits.t_base, table)(orbits.t)
                    np.testing.assert_array_equal(getattr(orbits, name), want, f"{frame} {name}")
                args = orbits.pycppdetector_args
                for i, name in ((6, "n"), (7, "ltt"), (8, "x")):
                    np.testing.assert_array_equal(args[i], getattr(orbits, name).flatten())

    def test_the_same_orbits_share_them(self):
        a, b = EqualArmlengthOrbits(**STEP), EqualArmlengthOrbits(**STEP)
        self.assertIs(a.x, b.x)
        self.assertIs(copy.deepcopy(a).x, a.x)
        self.assertTrue(np.shares_memory(a.pycppdetector_args[8], a.x))
        self.assertIs(a.v, b.v)

    def test_other_orbits_do_not(self):
        a = EqualArmlengthOrbits(**STEP)
        for other in (
            EqualArmlengthOrbits(frame="icrs", **STEP),
            EqualArmlengthOrbits(**{**STEP, "dt": 43200.0}),
            EqualArmlengthOrbits(t0=10.0, **STEP),
            ESAOrbits(**STEP),
            a.in_frame("icrs"),
        ):
            self.assertFalse(np.shares_memory(a.x, other.x))
            self.assertFalse(np.array_equal(a.x, other.x) and np.array_equal(a.t, other.t))
        a.in_frame("icrs").x
        self.assertEqual(a.frame, "ecliptic")
        np.testing.assert_array_equal(a.x, EqualArmlengthOrbits(**STEP).x)

    def test_a_class_that_reads_its_tables_elsewhere_has_its_own(self):
        class Moved(EqualArmlengthOrbits):
            @property
            def x_base(self):
                return super().x_base + 1.0e9

        a, moved = EqualArmlengthOrbits(**STEP), Moved(**STEP)
        self.assertTrue(np.all(moved.x - a.x > 0.9e9))

    def test_they_go_away_with_the_last_orbits(self):
        with mock.patch.object(detector, "_TABLES", type(detector._TABLES)()):
            a = EqualArmlengthOrbits(**{**STEP, "dt": 90000.0})
            a.x
            b = copy.deepcopy(a)
            self.assertEqual(len(detector._TABLES), 1)
            del a
            gc.collect()
            self.assertEqual(len(detector._TABLES), 1)
            del b
            gc.collect()
            self.assertEqual(len(detector._TABLES), 0)

    def test_switched_off(self):
        with mock.patch.dict("os.environ", {"LISATOOLS_ORBITS_CACHE": "0"}):
            a, b = EqualArmlengthOrbits(**STEP), EqualArmlengthOrbits(**STEP)
            self.assertFalse(np.shares_memory(a.x, b.x))
            np.testing.assert_array_equal(a.x, b.x)

    def test_pickle(self):
        a = EqualArmlengthOrbits(**STEP)
        b = pickle.loads(pickle.dumps(a))
        np.testing.assert_array_equal(a.x, b.x)
        np.testing.assert_array_equal(a.x, EqualArmlengthOrbits(**STEP).x)
        self.assertIsInstance(b, Orbits)


if __name__ == "__main__":
    unittest.main()

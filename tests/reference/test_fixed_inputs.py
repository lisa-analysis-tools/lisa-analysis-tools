"""The comparison behind the R2 records must notice every kind of change."""

import contextlib
import unittest
from unittest import mock

import numpy as np

from tests.reference import fixed_inputs
from tests.reference.fixed_inputs import _plain, differences, elsewhere, scaled


class DifferencesTest(unittest.TestCase):
    old = {"a": [1.0, 0.0], "n": [1, 2], "s": _plain(scaled([1e-6, 1.0], 1.0))}

    def found(self, rtol=1e-12, **changes):
        return differences(self.old, {**self.old, **changes}, rtol)

    def test_equal(self):
        self.assertEqual(self.found(), [])
        self.assertEqual(self.found(a=[1.0 + 1e-13, 0.0]), [])

    def test_changes(self):
        for changes in (dict(a=[1.0 + 1e-11, 0.0]), dict(a=[1.0, 1e-300]), dict(a=[1.0]),
                        dict(a=[np.nan, 0.0]), dict(n=[1, 3]), dict(b=1.0)):
            with self.subTest(changes):
                self.assertEqual(len(self.found(**changes)), 1)
        self.assertEqual(len(differences(self.old, {"a": [1.0, 0.0], "n": [1, 2]}, 1e-12)), 1)

    def test_a_scaled_entry_is_compared_with_its_scale(self):
        self.assertEqual(self.found(s=_plain(scaled([1e-6 + 1e-13, 1.0], 1.0))), [])
        self.assertEqual(len(self.found(s=_plain(scaled([1e-6 + 1e-11, 1.0], 1.0)))), 1)


class ToleranceTest(fixed_inputs.ReferenceTest):
    """Another machine or JAX loosens the tolerance; another commit of ours does not."""

    @classmethod
    def setUpClass(cls):
        pass    # needs no other package

    def check(self, change, **machine):
        here = {"processor": "a", "jax": "1", "gbgpu": "1", "python": "3.12"}
        record = {"machine": here, "values": {"x": 1.0}}
        with mock.patch.object(fixed_inputs, "load", lambda engine: record), \
                mock.patch.object(fixed_inputs, "machine", lambda: {**here, **machine}):
            self.assert_matches_record("noise", {"x": 1.0 + change})

    def test_a_tolerance_of_their_own_elsewhere(self):
        def values(x=1.0, rough=2.0, steps=(3.0, 4.0)):
            return {"x": x, "rough": elsewhere(rough, 1e-3), "steps": elsewhere(steps, None)}

        record = {"machine": {"processor": "a"}, "values": {k: _plain(v) for k, v in values().items()}}
        changes = dict(x=1.0 + 1e-6), dict(rough=2.001), dict(steps=(1.0,)), dict(rough=2.01)
        for processor, fails in (("a", (1, 1, 1, 1)), ("b", (1, 0, 0, 1))):
            with mock.patch.object(fixed_inputs, "load", lambda engine: record), \
                    mock.patch.object(fixed_inputs, "machine", lambda: {"processor": processor}):
                self.assert_matches_record("noise", values())
                for change, fail in zip(changes, fails):
                    with self.subTest(processor=processor, **change):
                        with self.assertRaises(AssertionError) if fail else contextlib.nullcontext():
                            self.assert_matches_record("noise", values(**change))

    def test_tolerance(self):
        self.check(1e-13)
        self.check(1e-10, processor="b")
        self.check(1e-10, jax="2")
        for change, machine in ((1e-10, {}), (1e-10, {"gbgpu": "2", "python": "3.13"}),
                                (1e-8, {"processor": "b"})):
            with self.subTest(change=change, **machine), self.assertRaises(AssertionError):
                self.check(change, **machine)


if __name__ == "__main__":
    unittest.main()

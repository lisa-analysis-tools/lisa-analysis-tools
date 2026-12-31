"""The one switch for the timers, and where it comes from."""

import contextlib
import os
import unittest
import warnings
from unittest import mock

import lisatools
from lisatools.utils import stagetimer

NAMES = ("GF_STAGE_TIMING", "GF_MOVE_TIMING", "GF_MOVE_TIMING_SYNC", "GB_PROP_TIMING_SYNC",
         "MBHTDIONFLY_TIMING")


@contextlib.contextmanager
def environment(**values):
    """Only these settings of the timers."""
    with mock.patch.dict(os.environ):
        for name in NAMES:
            os.environ.pop(name, None)
        os.environ.update(values)
        yield


class TimerCase(unittest.TestCase):
    def setUp(self):
        self.addCleanup(stagetimer.set_mode, stagetimer.get_mode())
        self.addCleanup(stagetimer.set_devices, None)
        self.addCleanup(stagetimer.reset)
        stagetimer.reset()


class EnvironmentTest(TimerCase):
    def test_the_earlier_names(self):
        for values, expected in (
            ({}, "off"),
            ({"GF_MOVE_TIMING": "0", "GF_MOVE_TIMING_SYNC": "0", "GB_PROP_TIMING_SYNC": "0",
              "MBHTDIONFLY_TIMING": "0"}, "off"),
            ({"GF_MOVE_TIMING": "1", "GF_MOVE_TIMING_SYNC": "0"}, "on"),
            ({"GF_MOVE_TIMING": "1", "GF_MOVE_TIMING_SYNC": "1"}, "exact"),
            ({"GF_MOVE_TIMING_SYNC": "1"}, "off"),          # it did nothing alone
            ({"GB_PROP_TIMING_SYNC": "1"}, "exact"),
            ({"GF_MOVE_TIMING": "1", "GB_PROP_TIMING_SYNC": "all"}, "exact"),
            ({"MBHTDIONFLY_TIMING": "1"}, "exact"),
        ):
            with self.subTest(values), environment(**values), \
                    warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                self.assertEqual(stagetimer.mode_from_environment(), expected)
                self.assertEqual([w.category for w in caught],
                                 [DeprecationWarning] if expected != "off" else [])
                if caught:
                    self.assertIn(f"use GF_STAGE_TIMING={expected}", str(caught[0].message))

    def test_the_new_name_wins(self):
        with environment(GF_STAGE_TIMING=" Off ", GF_MOVE_TIMING="1"), warnings.catch_warnings():
            warnings.simplefilter("error")
            self.assertEqual(stagetimer.mode_from_environment(), "off")
        with environment(GF_STAGE_TIMING="exact"):
            self.assertEqual(stagetimer.mode_from_environment(), "exact")
        with environment(GF_STAGE_TIMING="1"), self.assertRaisesRegex(ValueError, "off, on, exact"):
            stagetimer.mode_from_environment()

    def test_the_names_of_the_first_version(self):
        stagetimer.set_mode("on")
        stagetimer.record("a", 2.0)
        self.assertIn("+ a", stagetimer.report_timing(reset=True))
        self.assertEqual(stagetimer.summary(), {})


class ResponseTest(TimerCase):
    def test_the_stages_of_the_response(self):
        from lisatools.response.tdionfly import TDIonTheFly
        from tests._orbits import small_orbits

        with environment(MBHTDIONFLY_TIMING="1"), warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            stagetimer.set_mode(stagetimer.mode_from_environment())
        TDIonTheFly(0.1, 1, orbits=small_orbits(), force_backend="cpu")
        self.assertEqual(
            {name: calls for name, (_, calls) in stagetimer.summary().items()},
            {"3a_orbits_setter": 1, "3a_orbits_setter/3a1_get_configured_orbits": 1,
             "3a_orbits_setter/3a2_OrbitsWrap": 1, "3b_tdi_config_setter": 1})

    def test_jax_is_waited_for(self):
        if not lisatools.has_backend("jax"):
            self.skipTest("JAX is not installed")
        from gpubackendtools.gpubackendtools import Backend

        backend = lisatools.get_backend("jax")
        self.assertIsNot(type(backend).synchronize, Backend.synchronize)
        with mock.patch("jax.block_until_ready") as wait:
            stagetimer.wait()
        wait.assert_called_once()


if __name__ == "__main__":
    unittest.main()

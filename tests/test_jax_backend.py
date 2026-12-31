"""The backend ``lisatools_jax``: it loads, and says what it does not have."""

import copy
import dataclasses
import pickle
import unittest

import numpy as np

import lisatools
from lisatools.cutils import LISAToolsBackendMethods
from lisatools.detector import EqualArmlengthOrbits
from tests.test_light_import import BLOCK, run_child

try:
    import jax.numpy as jnp
except ImportError:
    jnp = None


@unittest.skipIf(jnp is None, "needs jax")
class JaxBackendTest(unittest.TestCase):
    def setUp(self):
        self.backend = lisatools.get_backend("jax")

    def test_it_loads(self):
        self.assertTrue(lisatools.has_backend("jax"))
        self.assertEqual(self.backend.name, "lisatools_jax")
        self.assertIs(self.backend.xp, jnp)
        self.assertEqual(jnp.ones(1).dtype, np.float64)
        self.assertIs(pickle.loads(pickle.dumps(copy.deepcopy(self.backend))), self.backend)

    def test_the_table_is_full(self):
        cpu = lisatools.get_backend("cpu")
        have, lack = set(), set()
        for slot in dataclasses.fields(LISAToolsBackendMethods):
            entry = getattr(self.backend, slot.name)
            if slot.default is None:      # optional: None means "take the other route"
                self.assertIsNone(entry, slot.name)
                continue
            try:
                if callable(entry) and slot.name != "check_orbits":
                    entry()
            except NotImplementedError as exc:
                self.assertIn(slot.name, str(exc))
                lack.add(slot.name)
                continue
            except TypeError:             # a real class, called without its arguments
                pass
            have.add(slot.name)
        self.assertEqual(have, {
            "xp", "OrbitsWrap", "Orbits", "check_orbits", "TDIConfigWrap", "TDIConfig",
            "CubicSplineWrap", "WDMSettingsWrap", "WDMDomainWrap", "TDITypeDict"})
        self.assertIn("LISAResponseWrap", lack)
        self.assertEqual(self.backend.TDITypeDict, cpu.TDITypeDict)

    def test_orbits_with_this_backend(self):
        kwargs = dict(linear_interp_setup=False, dt=86400.0)
        on_jax = EqualArmlengthOrbits(force_backend="jax", **kwargs).pycppdetector
        on_cpu = EqualArmlengthOrbits(force_backend="cpu", **kwargs)
        t = np.linspace(1e6, 2e7, 50)
        for sc in (1, 2, 3):
            np.testing.assert_allclose(on_jax.get_pos(t, sc), on_cpu.get_pos(t, sc), rtol=1e-12)
        for link in (12, 31, 21):
            np.testing.assert_allclose(on_jax.get_light_travel_time(t, link),
                                       on_cpu.get_light_travel_times(t, link), rtol=1e-12)
            np.testing.assert_allclose(on_jax.get_n(t, link),
                                       on_cpu.get_normal_unit_vec(t, link), rtol=0, atol=1e-12)


class WithoutJaxTest(unittest.TestCase):
    def test_the_backend_is_unavailable(self):
        run_child("""
            import lisatools
            from gpubackendtools.gpubackendtools import BackendAccessException
            assert not lisatools.has_backend("jax")
            try:
                lisatools.get_backend("jax")
            except BackendAccessException as exc:
                assert "jax" in str(exc.__cause__), exc.__cause__
            else:
                raise AssertionError("no error")
        """, before=BLOCK.format(packages=("jax",)))


if __name__ == "__main__":
    unittest.main()

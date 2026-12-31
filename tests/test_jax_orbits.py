"""The JAX orbits give the numbers of the native ones, also with two different time grids."""

import unittest

import numpy as np

import lisatools

try:
    from lisatools.jax.orbits import OrbitsWrapJAX
except ImportError:
    OrbitsWrapJAX = None


@unittest.skipIf(OrbitsWrapJAX is None, "needs jax")
class JaxOrbitsTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7)
        sc_n, ltt_n = 50, 21                    # two grids that share neither start nor step
        links, sc_r, sc_e = [12, 23, 31, 13, 32, 21], [1, 2, 3, 1, 3, 2], [2, 3, 1, 3, 2, 1]
        self.args = [
            100.0, 40.0, sc_n, 60.0, 110.0, ltt_n,
            rng.normal(size=sc_n * 6 * 3), rng.normal(size=ltt_n * 6), rng.normal(size=sc_n * 3 * 3),
            *(np.array(a, dtype=np.int32) for a in (links, sc_r, sc_e)), 2.5e9,
        ]
        self.links = links
        self.native = lisatools.get_backend("cpu").OrbitsWrap(*self.args)
        self.jax = OrbitsWrapJAX(*self.args)
        self.t = np.linspace(110.0, 2000.0, 37)

    def vector(self, name, index):
        xyz = [np.zeros_like(self.t) for _ in range(3)]
        getattr(self.native, name)(*xyz, self.t, np.full(self.t.size, index, dtype=np.int32), self.t.size)
        return np.stack(xyz, axis=-1)

    def test_positions_normals_and_travel_times(self):
        for sc in (1, 2, 3):
            np.testing.assert_allclose(self.jax.get_pos(self.t, sc), self.vector("get_pos_wrap", sc),
                                       rtol=0, atol=1e-12)
        for link in self.links:
            np.testing.assert_allclose(self.jax.get_n(self.t, link),
                                       self.vector("get_normal_unit_vec_wrap", link), rtol=0, atol=1e-12)
            ltt = np.zeros_like(self.t)
            self.native.get_light_travel_time_wrap(
                ltt, self.t, np.full(self.t.size, link, dtype=np.int32), self.t.size)
            np.testing.assert_allclose(self.jax.get_light_travel_time(self.t, link), ltt,
                                       rtol=0, atol=1e-12)


if __name__ == "__main__":
    unittest.main()

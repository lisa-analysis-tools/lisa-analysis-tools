"""Ordered TDI delays on flexing ESA orbits, checked against a monochromatic link."""

import unittest

import numpy as np

from lisatools.detector import ESAOrbits
from lisatools.response.directresponse import pyResponseTDI
from lisatools.response.tdiconfig import TDIConfig
from lisatools.response.tdionfly import TDTDIonTheFly
from lisatools.utils.constants import C_SI

OMEGA = 2 * np.pi * 0.013
ANGLES = (np.pi / 2, 0.0, 0.0, 0.0)  # edge-on, psi = longitude = latitude = 0
TIMES = np.arange(4300.0, 4500.0, 5.0)
# A commutator vanishes identically if all delays are evaluated at the output time.
COMMUTATOR = [
    {"link": 12, "links_for_delay": [13, 12], "sign": +1},
    {"link": 12, "links_for_delay": [12, 13], "sign": -1},
]
COMBINATIONS = ("1st generation", "2nd generation", COMMUTATOR)


def reference_xyz(orbits, config):
    """Apply the ordered delays, then evaluate the analytic one-way response."""
    xyz = np.zeros((3, len(TIMES)), dtype=complex)
    for channel in range(3):

        def rotate(link):
            i, j = divmod(link, 10)
            return 10 * ((i - 1 + channel) % 3 + 1) + (j - 1 + channel) % 3 + 1

        for unit in config.tdi_combinations:
            tr = TIMES.copy()
            for link in unit["links_for_delay"]:
                tr -= orbits.get_light_travel_times(tr, rotate(link))
            base = rotate(unit["link"])
            te = tr - orbits.get_light_travel_times(tr, base)
            xr = orbits.get_pos(tr, base // 10)
            xe = orbits.get_pos(te, base % 10)
            n = xr - xe
            n /= np.linalg.norm(n, axis=1, keepdims=True)
            # k = -x, u = -y, v = z. Only h+ contributes for these angles.
            hp_rec = -np.exp(-1j * OMEGA * (tr + xr[:, 0] / C_SI))
            hp_em = -np.exp(-1j * OMEGA * (te + xe[:, 0] / C_SI))
            factor = 0.5 * (n[:, 1] ** 2 - n[:, 2] ** 2) / (1 + n[:, 0])
            xyz[channel] += unit["sign"] * factor * (hp_em - hp_rec)
    return xyz


class TestOrderedDelays(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.orbits = ESAOrbits(
            t_arr=np.arange(0.0, 10001.0, 1000.0), linear_interp_setup=False, force_backend="cpu"
        )

    def test_direct_xyz(self):
        grid = np.arange(8192.0)
        wave = -np.cos(OMEGA * grid).astype(complex)
        for tdi in COMBINATIONS:
            with self.subTest(tdi=tdi):
                config = TDIConfig(tdi, force_backend="cpu")
                response = pyResponseTDI(
                    1.0, len(grid), tdi=config, orbits=self.orbits, force_backend="cpu"
                )
                response.get_projections(wave, 0.0, 0.0, t_buffer=2000.0)
                actual = np.asarray(response.get_tdi_delays())[:, TIMES.astype(int)]
                expected = reference_xyz(self.orbits, config).real
                np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-12)

    def test_spline_xyz(self):
        knots = np.arange(0.0, 8193.0, 64.0)[None, :]
        for tdi in COMBINATIONS:
            with self.subTest(tdi=tdi):
                config = TDIConfig(tdi, force_backend="cpu")
                model = TDTDIonTheFly(
                    TIMES,
                    np.ones_like(knots),
                    OMEGA * knots,
                    t_input=knots,
                    sampling_frequency=1.0,
                    num_sub=1,
                    tdi_config=config,
                    orbits=self.orbits,
                    force_backend="cpu",
                )
                result = model(*ANGLES)
                actual = np.vstack((result.X, result.Y, result.Z))
                np.testing.assert_allclose(
                    actual, reference_xyz(self.orbits, config), rtol=0, atol=2e-12
                )

    def test_jax_xyz(self):
        try:
            import jax
        except ImportError:
            self.skipTest("JAX is optional")
        import jax.numpy as jnp

        from lisatools.jax.orbits import OrbitsWrapJAX
        from lisatools.jax.response.base import JaxAmpPhaseSource
        from lisatools.jax.response.projection import get_sky_vectors, get_tdi_Xf_single
        from lisatools.jax.response.tdi_config import TDIConfigWrapJAX

        class Tone(JaxAmpPhaseSource):
            inc_index, psi_index, lam_index, beta_index = range(4)

            def amplitude(self, t, params):
                return jnp.ones_like(t)

            def phase(self, t, params):
                return OMEGA * t

        with jax.enable_x64(True):
            source = Tone()
            params = jnp.array(ANGLES)
            sky = get_sky_vectors(params, source)
            orbits = OrbitsWrapJAX(*self.orbits.pycppdetector_args)
            for tdi in COMBINATIONS:
                with self.subTest(tdi=tdi):
                    config = TDIConfig(tdi, force_backend="cpu")
                    wrapped = TDIConfigWrapJAX(*config.pytdiconfig_args)
                    actual = get_tdi_Xf_single(TIMES, params, source, orbits, wrapped, *sky)
                    np.testing.assert_allclose(
                        actual.T, reference_xyz(self.orbits, config), rtol=0, atol=2e-12
                    )

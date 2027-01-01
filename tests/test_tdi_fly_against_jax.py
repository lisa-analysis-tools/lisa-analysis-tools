"""The response on the fly in C++ against the JAX port.

The port still evaluates the signal once for the real and once for the imaginary part, with the
phase moved by pi / 2, and every light travel time where it is needed. The C++ code does neither:
see ``LISATDIonTheFly::get_polarization_weights`` and ``get_all_light_travel_times``.
"""
import importlib.util
import unittest

import numpy as np

T_REF, YEAR = 9.7e7, 365.25 * 86400.0


@unittest.skipUnless(importlib.util.find_spec("gbgpu") and importlib.util.find_spec("jax"), "needs gbgpu and jax")
class CppAgainstJaxTest(unittest.TestCase):
    def signals(self, generation, params, t):
        """The complex channels of the C++ code, and those of the port."""
        import gbgpu  # noqa: F401  (registers its backends)
        from lisatools.detector import EqualArmlengthOrbits
        from lisatools.jax import configure_jax
        from lisatools.response.tdiconfig import TDIConfig
        from lisatools.response.tdionfly import GBTDIonTheFly

        configure_jax()
        from gbgpu.jax.tdi_on_the_fly import gb_run_wave_tdi
        from lisatools.jax.orbits import OrbitsWrapJAX
        from lisatools.jax.response.tdi_config import TDIConfigWrapJAX

        orbits, tdi = EqualArmlengthOrbits(force_backend="cpu"), TDIConfig(generation, force_backend="cpu")
        out = GBTDIonTheFly(t, YEAR, T_REF, 1.0, len(params), orbits=orbits, tdi_config=tdi,
                            force_backend="cpu")(*params.T)
        port = gb_run_wave_tdi(params, t, T_REF, OrbitsWrapJAX(*orbits.pycppdetector_args),
                               TDIConfigWrapJAX(*tdi.pytdiconfig_args))[0]
        return out.tdi_amp * np.exp(-1j * (out.tdi_phase + out.phase_ref[:, None])), np.asarray(port)

    def test_every_inclination_and_polarization(self):
        # amplitude, f0, fdot, fddot, phi0, inclination, psi, longitude, latitude
        params = np.array([[1e-22, 2e-3, 1e-17, 0.0, 0.4, 0.3, 0.2, 1.0, 0.5],
                           [1e-22, 5e-3, 2e-16, 0.0, 2.0, 1.5, 1.1, 3.0, -0.9],
                           [1e-22, 2e-2, 1e-14, 0.0, 5.0, 2.8, 2.9, 5.5, 0.1]])
        t = T_REF + np.linspace(0.1, 0.9, 40) * YEAR
        for generation in ("1st generation", "2nd generation"):
            with self.subTest(generation=generation):
                cpp, port = self.signals(generation, params, t)
                size = np.abs(port).max(axis=-1, keepdims=True)
                self.assertGreater(size.min(), 0.0)
                self.assertLess(np.abs((cpp - port) / size).max(), 1e-6)


if __name__ == "__main__":
    unittest.main()

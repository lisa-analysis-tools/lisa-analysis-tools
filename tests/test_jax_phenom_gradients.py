"""Derivatives through ``PhenomTHMTDIWaveform`` on the JAX backend (phentax + direct response + FFT).

Kept apart from ``tests/test_jax_phenom_waveform.py`` so that each module stays near 3 GB when run on
its own. Skipped when jax or phentax is missing.
"""

import unittest

from tests.test_jax_phenom_waveform import HAS_PHENTAX, SKY, SOURCE, mbh_generator
from tests.test_jax_phenom_waveform import tearDownModule  # noqa: F401  (releases the generators)

if HAS_PHENTAX:
    import jax
    import jax.numpy as jnp


@unittest.skipUnless(HAS_PHENTAX, "jax and phentax are needed")
class PhenomWaveformGradientTest(unittest.TestCase):
    """``jax.grad`` through the class on the JAX backend against central finite differences.

    Only the parameters whose gradient keeps the process near 3 GB are tested here. The gradients in the
    masses, the spins and the merger time were checked the same way by hand (they agree to 4e-8 or
    better) but take the process to 5 - 7 GB.
    """

    NAMES = ("m1", "m2", "s1z", "s2z", "distance", "phi_ref", "inclination", "psi", "ra", "dec", "merger_time")
    BASE = dict(zip(NAMES, SOURCE + (SKY["ra"], SKY["dec"], SKY["merger_time"])))

    def loss(self, method, name):
        """``x -> sum |signal|^2`` with parameter ``name`` set to ``x``, and its base value."""
        generator = mbh_generator("jax")

        def function(x):
            values = {**self.BASE, name: x}
            out = getattr(generator, method)(
                *[values[n] for n in self.NAMES[:8]], **{n: values[n] for n in self.NAMES[8:]}
            )
            signal = out[0] if method == "__call__" else out[1]
            return jnp.sum(jnp.abs(signal) ** 2) * 1e40

        return function, float(self.BASE[name])

    def assertGradientMatchesFiniteDifferences(self, method, name, step=1e-4):
        function, x0 = self.loss(method, name)
        gradient = float(jax.grad(function)(x0))
        finite = (float(function(x0 + step)) - float(function(x0 - step))) / (2 * step)
        self.assertNotEqual(finite, 0.0)
        self.assertLess(abs(gradient - finite) / abs(finite), 1e-6)

    def test_distance(self):
        # the signal is proportional to 1 / distance: the gradient of sum |signal|^2 is -2 loss / distance
        for method in ("compute_tdi_channels", "__call__"):
            with self.subTest(method=method):
                function, distance = self.loss(method, "distance")
                gradient = float(jax.grad(function)(distance))
                expected = -2.0 * float(function(distance)) / distance
                self.assertLess(abs(gradient / expected - 1.0), 1e-10)

    def test_through_the_tdi_channels(self):
        for name in ("phi_ref", "inclination", "ra", "dec"):
            with self.subTest(parameter=name):
                self.assertGradientMatchesFiniteDifferences("compute_tdi_channels", name)

    def test_through_the_fft(self):
        for name in ("inclination", "ra"):
            with self.subTest(parameter=name):
                self.assertGradientMatchesFiniteDifferences("__call__", name)


if __name__ == "__main__":
    unittest.main()

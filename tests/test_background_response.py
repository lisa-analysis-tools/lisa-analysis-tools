"""The response of TDI to a stochastic background that is given as an energy density.

``S_h`` is the one-sided spectrum of each polarization, summed over the sky, as in
``Omega_gw = 4 pi^2 f^3 S_h / (3 H0^2)``. The exact answer comes from plane waves here: they go
through the links of a triangle at rest, and the power in X is averaged over all directions.
"""

import unittest

import numpy as np

from lisatools import sensitivity
from lisatools.sensitivity import X1TDISens, X2TDISens, XY1TDISens, XY2TDISens
from lisatools.stochastic import (
    SGWB_HSCALE,
    HyperbolicTangentGalacticForeground,
    LogNormalSGWB,
    PhaseTransitionSGWB,
    PowerLawSGWB,
)
from lisatools.utils.constants import lisaLT as L

F = np.array([3e-4, 1e-3, 3e-3])
SPACECRAFT = L / np.sqrt(3) * np.array(
    [[np.cos(a), np.sin(a), 0.0] for a in 2 * np.pi * np.arange(3) / 3])


def plane_waves(f, n=24):
    """``<X X*>`` and ``<X Y*>`` for ``S_h = 1``, generation 1.5 and 2."""
    delay = np.exp(-2j * np.pi * f * L)
    power, cross = np.zeros(2), np.zeros(2)
    phi = 2 * np.pi * np.arange(2 * n) / (2 * n)
    for ct, weight in zip(*np.polynomial.legendre.leggauss(n)):
        st = np.sqrt(1 - ct**2)
        k = -np.array([st * np.cos(phi), st * np.sin(phi), np.full_like(phi, ct)])
        u = np.array([np.sin(phi), -np.cos(phi), 0 * phi])
        v = np.cross(k.T, u.T).T
        for polarization in (lambda a, b: a * a - b * b, lambda a, b: 2 * a * b):
            def link(receiver, sender):
                arm = (SPACECRAFT[receiver] - SPACECRAFT[sender]) / L
                there = np.exp(-2j * np.pi * f * (L + SPACECRAFT[sender] @ k))
                here = np.exp(-2j * np.pi * f * (SPACECRAFT[receiver] @ k))
                return polarization(arm @ u, arm @ v) * (there - here) / (2 * (1 - arm @ k))

            def michelson(a, b, c):
                """X of spacecraft ``a``: the round trip to ``b`` minus the one to ``c``."""
                trips = link(a, b) + delay * link(b, a) - link(a, c) - delay * link(c, a)
                return (1 - delay**2) * trips

            X, Y = michelson(0, 1, 2), michelson(1, 2, 0)
            for i, extra in enumerate((1.0, abs(1 - delay**4) ** 2)):
                power[i] += weight / 2 * np.mean(np.abs(X) ** 2) * extra
                cross[i] += weight / 2 * np.mean((X * Y.conj()).real) * extra
    return power, cross


def response(channel, function, *params):
    """What the noise model puts into ``channel``, over the spectrum of the background."""
    out = channel.get_Sn(F, include_instrument=False, stochastic_params=params,
                         stochastic_function=function)
    return out / function.get_Sh(F, *params)


class BackgroundResponseTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.power, cls.cross = np.moveaxis([plane_waves(f) for f in F], 1, 0)

    def test_templates_use_the_convention(self):
        f, omega = 1e-3, 1e-12
        self.assertAlmostEqual(PowerLawSGWB.get_Sh(np.array([f]), -12.0, 0.0)[0] / (SGWB_HSCALE * omega / f**3), 1.0)

    def test_background_against_plane_waves(self):
        for function, params in ((PowerLawSGWB, (-12.0, 2 / 3)), (LogNormalSGWB, (-2.0, -2.5, 0.0)),
                                 (PhaseTransitionSGWB, (0.4, 1.0, -11.0, -2.5))):
            for i, channel in enumerate((X1TDISens, X2TDISens)):
                with self.subTest(function=function.__name__, generation=(1.5, 2)[i]):
                    np.testing.assert_allclose(response(channel, function, *params), self.power[:, i], rtol=0.01)

    def test_cross_spectra_against_plane_waves(self):
        for i, channel in enumerate((XY1TDISens, XY2TDISens)):
            with self.subTest(generation=(1.5, 2)[i]):
                np.testing.assert_allclose(
                    response(channel, PowerLawSGWB, -12.0, 0.0), self.cross[:, i], rtol=0.02)

    def test_a_e_and_t_against_plane_waves(self):
        """``S_A = S_X - S_XY``, and ``S_T = S_X + 2 S_XY``, which nearly vanishes."""
        for i, generation in enumerate((1, 2)):
            A, T = self.power[:, i] - self.cross[:, i], self.power[:, i] + 2 * self.cross[:, i]
            for name in "AE":
                with self.subTest(channel=name, generation=generation):
                    channel = getattr(sensitivity, f"{name}{generation}TDISens")
                    np.testing.assert_allclose(response(channel, PowerLawSGWB, -12.0, 0.0), A, rtol=0.02)
            with self.subTest(channel="T", generation=generation):
                got = response(getattr(sensitivity, f"T{generation}TDISens"), PowerLawSGWB, -12.0, 0.0)
                np.testing.assert_allclose(got, 0.0, atol=0)
                self.assertLess(np.abs(T / A).max(), 0.02)

    def test_every_class_of_x_y_z_has_the_same_response(self):
        """Also those for unequal arms, which have a ``get_Sn`` of their own."""
        for names, like in (
            (("Y2TDISens", "Z2TDISens", "UnequalArmXX2TDISens", "UnequalArmYY2TDISens", "UnequalArmZZ2TDISens"),
             X2TDISens),
            (("YZ2TDISens", "ZX2TDISens", "UnequalArmXY2TDISens", "UnequalArmXZ2TDISens", "UnequalArmYZ2TDISens"),
             XY2TDISens),
            (("Y1TDISens", "Z1TDISens"), X1TDISens), (("YZ1TDISens", "ZX1TDISens"), XY1TDISens),
        ):
            for name in names:
                with self.subTest(channel=name):
                    np.testing.assert_allclose(
                        response(getattr(sensitivity, name), PowerLawSGWB, -12.0, 0.0),
                        response(like, PowerLawSGWB, -12.0, 0.0), rtol=1e-12)

    def test_the_foreground_keeps_its_response(self):
        """Its amplitude is a free number, and stored fits have been made with this response."""
        x = 2 * np.pi * F * L
        got = response(X2TDISens, HyperbolicTangentGalacticForeground, 1e-44, 2.5e-3, 1.2, 1.3e-3, 3e-4)
        np.testing.assert_allclose(got, 4 * x**2 * np.sin(x) ** 2 * np.sin(2 * x) ** 2, rtol=1e-12)


if __name__ == "__main__":
    unittest.main()

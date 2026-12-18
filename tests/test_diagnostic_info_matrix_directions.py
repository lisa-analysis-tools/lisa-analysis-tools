"""Information matrix along chosen directions (:func:`lisatools.diagnostic.info_matrix_along_directions` and
:func:`lisatools.diagnostic.refine_info_matrix`), on a toy whose true covariance is known."""

import unittest

import numpy as np

from lisatools import domains
from lisatools.diagnostic import (
    covariance,
    info_matrix,
    info_matrix_along_directions,
    inner_product,
    refine_info_matrix,
)
from lisatools.sensitivity import SensitivityMatrix
from tests.test_diagnostic_info_matrix import DF, N_FREQ, wave_packet

SNR = 50.0


def variance_ratios(cov, truth):
    """Smallest and largest variance ratio of ``cov`` to ``truth`` over all directions of parameter space."""
    sigma = np.sqrt(np.diag(truth))
    values, vectors = np.linalg.eigh(truth / np.outer(sigma, sigma))
    whiten = (vectors / np.sqrt(values)).T / sigma
    ratios = np.linalg.eigvalsh(whiten @ cov @ whiten.T)
    return ratios[0], ratios[-1]


class Toy:
    """A four-parameter packet seen through a linear mixing ``x`` of its parameters, ``theta = theta0 + mixing x``.

    With ``weak`` well below 1 the mixing is nearly singular: along the plain axes of ``x`` the weak direction is
    a near-cancellation between large derivatives. ``phase_noise`` is a pseudo-random phase error on every
    waveform, which stands in for the noise of a trajectory integrator. ``truth`` is the covariance in ``x``,
    from the clean packet in its own parameters.
    """

    def __init__(self, weak=3e-4, phase_noise=1e-4):
        self.settings = domains.FDSettings(N_FREQ, DF, force_backend="cpu")
        self.freqs = np.arange(N_FREQ) * DF
        self.psd = SensitivityMatrix(self.settings, [1.0 + (self.freqs / 0.02) ** 2] * 2)
        self.kwargs = dict(inner_product_kwargs=dict(psd=self.psd))

        self.theta0 = np.array([1.0, 0.03, 0.4, 20.0])
        unit = self.packet(*self.theta0)
        self.theta0[0] = SNR / np.sqrt(inner_product(unit, unit, psd=self.psd))
        info_theta = info_matrix(
            np.array([1e-4 * self.theta0[0], 1e-7, 1e-4, 1e-3]), self.packet, self.theta0, **self.kwargs
        )

        rng = np.random.default_rng(11)
        left, _ = np.linalg.qr(rng.standard_normal((4, 4)))
        right, _ = np.linalg.qr(rng.standard_normal((4, 4)))
        self.mixing = (left * np.array([1.0, 0.1, 0.01, weak])) @ right.T / np.sqrt(np.diag(info_theta))[:, None]
        self.unmix = np.linalg.inv(self.mixing)
        self.truth = self.unmix @ covariance(info_mat=info_theta, precision=True) @ self.unmix.T
        self.sigma = np.sqrt(np.diag(self.truth))
        self.phase_noise = phase_noise
        self.weights = rng.standard_normal(4)
        self.point = np.zeros(4)
        self.calls = []  # every x the waveform was asked for

    def packet(self, amp, f0, phi, tc):
        one = wave_packet(amp, f0, phi, tc, self.freqs)
        return domains.FDSignal(np.stack([one, 0.5j * one]), self.settings)

    def waveform(self, *x):
        x = np.asarray(x, dtype=float)
        self.calls.append(x)
        clean = self.packet(*(self.theta0 + self.mixing @ x))
        jitter = self.phase_noise * np.sin(1e9 * np.sum(self.weights * x / self.sigma))
        return domains.FDSignal(clean.arr * np.exp(1j * jitter), self.settings)


class AlongDirectionsTest(unittest.TestCase):
    def test_the_matrix_does_not_depend_on_the_directions(self):
        """A clean waveform in a mild mixing: any invertible set of directions gives the matrix of the plain
        axes, in the basis of the point."""
        toy = Toy(weak=0.3, phase_noise=0.0)
        plain = info_matrix(0.1 * toy.sigma, toy.waveform, toy.point, **toy.kwargs)
        directions = np.random.default_rng(5).standard_normal((4, 4)) * toy.sigma[:, None]

        result = info_matrix_along_directions(toy.waveform, toy.point, directions, **toy.kwargs)

        np.testing.assert_allclose(result["info"], plain, rtol=1e-4, atol=1e-4 * np.abs(plain).max())
        low, high = variance_ratios(result["cov"], toy.truth)
        self.assertGreater(low, 0.999)
        self.assertLess(high, 1.001)

    def test_the_matrix_returned_is_the_inverse_of_the_covariance_returned(self):
        """Also in the nearly singular mixing, where the matrix in the basis of the point is badly scaled."""
        toy = Toy(phase_noise=0.0)

        result = info_matrix_along_directions(
            toy.waveform, toy.point, toy.unmix, starts=np.full(4, 1e-3), **toy.kwargs
        )

        low, high = variance_ratios(covariance(info_mat=result["info"], precision=True), result["cov"])
        self.assertAlmostEqual(low, 1.0, places=6)
        self.assertAlmostEqual(high, 1.0, places=6)

    def test_the_directions_returned_are_one_waveform_distance_long(self):
        toy = Toy(weak=0.3, phase_noise=0.0)

        result = info_matrix_along_directions(toy.waveform, toy.point, 7.0 * np.eye(4) * toy.sigma, **toy.kwargs)

        np.testing.assert_allclose(np.diag(result["info_u"]), 1.0, rtol=0.05)
        # the columns keep their direction
        np.testing.assert_allclose(
            result["directions"] / np.diag(result["directions"]), np.eye(4), atol=1e-12
        )

    def test_a_point_outside_the_prior_is_refused(self):
        toy = Toy(weak=0.3, phase_noise=0.0)

        class Elsewhere:
            def logpdf(self, points):
                return np.where(np.all(points > 1.0, axis=1), 0.0, -np.inf)

        with self.assertRaisesRegex(ValueError, "outside the prior"):
            info_matrix_along_directions(toy.waveform, toy.point, np.eye(4) * toy.sigma, prior=Elsewhere(), **toy.kwargs)
        self.assertEqual(toy.calls, [])

    def test_a_point_on_a_prior_edge_is_refused(self):
        """No two-sided stencil fits along a direction that leaves the prior at the point itself."""
        toy = Toy(weak=0.3, phase_noise=0.0)

        class HalfSpace:
            def logpdf(self, points):
                return np.where(points[:, 0] >= 0.0, 0.0, -np.inf)

        with self.assertRaisesRegex(ValueError, "direction 0"):
            info_matrix_along_directions(toy.waveform, toy.point, np.eye(4) * toy.sigma, prior=HalfSpace(), **toy.kwargs)
        self.assertEqual(toy.calls, [])

    def test_a_step_where_the_parameter_transform_raises_is_shortened(self):
        """A first guess far too long lands where the transform raises (an EMRI trajectory that cannot be
        integrated): the step is shortened instead of the waveform being called there."""
        toy = Toy(weak=0.3, phase_noise=0.0)
        limit = 50.0 * toy.sigma

        class Raises:
            def both_transforms(self, points, **kwargs):
                if np.any(np.abs(points) > limit):
                    raise ValueError("the trajectory ended before the requested duration")
                return points

        result = info_matrix_along_directions(
            toy.waveform, toy.point, np.eye(4) * toy.sigma, parameter_transforms=Raises(),
            starts=np.full(4, 1e4), **toy.kwargs,
        )

        low, high = variance_ratios(result["cov"], toy.truth)
        self.assertGreater(low, 0.999)
        self.assertLess(high, 1.001)
        self.assertTrue(np.all(np.abs(np.array(toy.calls)) <= limit))


class RefineTest(unittest.TestCase):
    def test_refining_recovers_the_covariance_where_the_plain_axes_fail(self):
        toy = Toy()

        results = refine_info_matrix(toy.waveform, toy.point, passes=4, **toy.kwargs)

        first = variance_ratios(results[0]["cov"], toy.truth)
        self.assertFalse(0.97 < first[0] and first[1] < 1.03, f"the plain axes were expected to fail, got {first}")
        low, high = variance_ratios(results[-1]["cov"], toy.truth)
        self.assertGreater(low, 0.97)
        self.assertLess(high, 1.03)
        # the last pass is along nearly uncorrelated directions, and says so
        self.assertGreater(results[-1]["smallest_eigenvalue"], 0.1)
        self.assertLess(results[0]["smallest_eigenvalue"], 1e-4)

    def test_refining_stops_once_the_directions_are_uncorrelated(self):
        """The packet's own parameters as starting directions are correlated (phase against time shift) but far
        better than the plain axes: one more pass and no further one."""
        toy = Toy()

        results = refine_info_matrix(
            toy.waveform, toy.point, directions=toy.unmix, starts=np.full(4, 1e-3), passes=5, **toy.kwargs
        )

        self.assertEqual(len(results), 2)
        low, high = variance_ratios(results[-1]["cov"], toy.truth)
        self.assertGreater(low, 0.97)
        self.assertLess(high, 1.03)

    def test_every_pass_is_reported(self):
        toy = Toy()
        seen = []

        results = refine_info_matrix(
            toy.waveform, toy.point, passes=4, report=lambda number, result: seen.append((number, result)), **toy.kwargs
        )

        self.assertEqual([number for number, _ in seen], list(range(1, len(results) + 1)))
        self.assertTrue(all(reported is result for (_, reported), result in zip(seen, results)))

    def test_passes_bounds_the_number_of_passes(self):
        toy = Toy()

        results = refine_info_matrix(toy.waveform, toy.point, passes=1, **toy.kwargs)

        self.assertEqual(len(results), 1)

    def test_the_stencils_stay_inside_the_prior(self):
        """A prior that cuts two sigma from the point: no waveform is asked for outside it, and the answer holds."""
        toy = Toy()

        class Box:
            def logpdf(self, points):
                return np.where(np.all(np.abs(points) < 2.0 * toy.sigma, axis=1), 0.0, -np.inf)

        results = refine_info_matrix(toy.waveform, toy.point, passes=4, prior=Box(), **toy.kwargs)

        self.assertTrue(np.all(np.abs(np.array(toy.calls)) < 2.0 * toy.sigma))
        low, high = variance_ratios(results[-1]["cov"], toy.truth)
        self.assertGreater(low, 0.95)
        self.assertLess(high, 1.05)

    def test_the_three_point_stencil_is_passed_on(self):
        """``more_accurate=False`` reaches the derivatives: fewer waveforms per pass."""
        five, three = Toy(), Toy()

        refine_info_matrix(five.waveform, five.point, passes=1, **five.kwargs)
        refine_info_matrix(three.waveform, three.point, passes=1, more_accurate=False, **three.kwargs)

        self.assertLess(len(three.calls), len(five.calls))


if __name__ == "__main__":
    unittest.main()

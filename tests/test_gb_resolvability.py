"""The resolvability prior of the GB moves (``GBResolvabilitySettings`` in ``gbspecialmove``).

The source prior is pi_0 w(rho) / Z(C), with the Hill weight w = rho^k / (rho^k + rho_50^k) of the optimal SNR at the
walker's noise and Z the mean of w under pi_0 over the full prior. These tests check the weight, its closed-form mean
over a log-uniform amplitude and the value checks of the settings.
"""

import unittest

import numpy as np
from scipy.special import log_expit

from lisatools.globalfit.moves.gbspecialmove import (
    GBResolvabilitySettings,
    log_resolvability,
    resolvability_amplitude_mean,
)

# Amplitude range of the production GB prior (erebor-priors mojitolight): ln A uniform on [10^-23.5, 10^-20]
LOG_AMP_MIN, LOG_AMP_MAX = np.log(10**-23.5), np.log(10**-20.0)


class LogResolvabilityTest(unittest.TestCase):
    def setUp(self):
        self.settings = GBResolvabilitySettings(enabled=True)

    def test_matches_log_expit(self):
        snr = np.logspace(-3, 3, 2001)
        expected = log_expit(self.settings.slope * np.log(snr / self.settings.snr_50))
        np.testing.assert_allclose(log_resolvability(snr**2, self.settings), expected, rtol=0.0, atol=1e-12)

    def test_half_at_snr_50(self):
        value = log_resolvability(np.array([self.settings.snr_50**2]), self.settings)[0]
        self.assertAlmostEqual(value, np.log(0.5), places=14)

    def test_finite_at_zero_norm(self):
        # * A template the kernel dropped has h_h = 0; its ln w must stay finite.
        self.assertTrue(np.isfinite(log_resolvability(np.array([0.0]), self.settings)[0]))

    @unittest.skipUnless(
        __import__("importlib").util.find_spec("cupy") is not None, "cupy is not installed"
    )
    def test_cupy_matches_numpy(self):
        import cupy

        try:
            cupy.cuda.runtime.getDeviceCount()
        except cupy.cuda.runtime.CUDARuntimeError:
            self.skipTest("no CUDA device")
        h_h = np.logspace(-6, 6, 1001)
        np.testing.assert_allclose(
            cupy.asnumpy(log_resolvability(cupy.asarray(h_h), self.settings, xp=cupy)),
            log_resolvability(h_h, self.settings),
            rtol=0.0, atol=1e-12,
        )


class AmplitudeMeanTest(unittest.TestCase):
    def setUp(self):
        self.settings = GBResolvabilitySettings(enabled=True)

    def test_matches_monte_carlo(self):
        rng = np.random.default_rng(20261215)
        log_amp = rng.uniform(LOG_AMP_MIN, LOG_AMP_MAX, 2_000_000)
        # * rho_1 that puts rho_50 at the middle of the range, near the top and near the bottom
        for log_unit_snr in (np.log(3.5) + 21.5 * np.log(10), 54.1, 52.0):
            weights = np.exp(log_resolvability(np.exp(2.0 * (log_amp + log_unit_snr)), self.settings))
            standard_error = weights.std() / np.sqrt(weights.size)
            closed = resolvability_amplitude_mean(2.0 * log_unit_snr, self.settings, LOG_AMP_MIN, LOG_AMP_MAX)
            self.assertLess(abs(closed - weights.mean()), 4.0 * standard_error)

    def test_limits(self):
        # * Far below the range every draw has w = 0, far above w = 1.
        means = resolvability_amplitude_mean(np.array([0.0, 300.0]), self.settings, LOG_AMP_MIN, LOG_AMP_MAX)
        self.assertLess(means[0], 1e-100)
        self.assertAlmostEqual(means[1], 1.0, places=12)

    def test_step_limit(self):
        # * A steep weight is a step at rho_50: the mean is the share of the ln A range above the step.
        steep = GBResolvabilitySettings(enabled=True, slope=1e4)
        log_unit_snr = np.log(steep.snr_50) - 0.5 * (LOG_AMP_MIN + LOG_AMP_MAX)
        mean = resolvability_amplitude_mean(2.0 * log_unit_snr, steep, LOG_AMP_MIN, LOG_AMP_MAX)
        self.assertAlmostEqual(float(mean), 0.5, places=6)


class SettingsTest(unittest.TestCase):
    def test_defaults(self):
        settings = GBResolvabilitySettings()
        self.assertFalse(settings.enabled)
        self.assertEqual((settings.snr_50, settings.slope, settings.normalise), (3.5, 10.0, True))

    def test_value_checks(self):
        for bad in (
            dict(enabled=1), dict(normalise="yes"), dict(snr_50=0.0), dict(slope=-1.0), dict(slope=np.inf),
            dict(z_pilot_draws_per_band=1), dict(z_num_draws=2.5), dict(z_min_draws_per_band=1), dict(z_seed=-1),
        ):
            with self.subTest(**{key: repr(value) for key, value in bad.items()}):
                with self.assertRaises(ValueError):
                    GBResolvabilitySettings(**bad)


if __name__ == "__main__":
    unittest.main()

"""Bins without a usable noise matrix: left out of both terms of the likelihood, and reported.

The noise model diverges at zero frequency. On the grids of the fits, the bins it takes away
are the ones at zero frequency, and with the exact ("fold") noise of the WDM domain the
layer above them too. The ready-made fits start one layer higher (``test_min_freq_env_shadow.py``).
"""

import logging
import unittest

import numpy as np

from lisatools import sensitivity
from lisatools.diagnostic import inner_product, noise_likelihood_term
from lisatools.domains import FDSettings, STFTSettings, WDMSettings, WDMSignal
from lisatools.sensitivity import (
    AE2SensitivityMatrix, CompositeSensitivityBackend, SensitivityMatrixBase, XYZ2SensitivityMatrix,
)

NF, NT, DT = 720, 16, 5.0
LAYER = 1.0 / (2 * NF * DT)
LEVELS = [15e-12, 3e-15]


def wdm(min_freq):
    return WDMSettings(Nf=NF, Nt=NT, dt=DT, min_freq=min_freq, max_freq=2.5e-2, force_backend="cpu")


def noise(settings, **kwargs):
    return CompositeSensitivityBackend(settings, force_backend="cpu", **kwargs)("w", LEVELS)


class DroppedBinsTest(unittest.TestCase):
    def setUp(self):
        sensitivity._DROPPED_BINS_REPORTED.clear()

    def messages(self, matrix, level=logging.WARNING):
        """What is logged when the matrix is inverted."""
        with self.assertLogs(sensitivity.logger, logging.DEBUG) as log:
            sensitivity.logger.debug("so that there is a line")
            matrix.invC
        return [r.getMessage() for r in log.records[1:] if r.levelno == level]

    def test_nothing_is_dropped_from_two_layers_on(self):
        for method in ("fold", "layer_calibrated"):
            matrix = noise(wdm(2 * LAYER), wdm_psd_method=method)
            self.assertEqual(self.messages(matrix), [])
            self.assertTrue(np.all(matrix.detC > 0.0))

    def test_the_lowest_layer_is_reported_once(self):
        first, = self.messages(noise(wdm(LAYER)))
        self.assertIn(f"{NT} of", first)
        self.assertIn(f"{LAYER:.3e}", first)
        self.assertEqual(self.messages(noise(wdm(LAYER))), [])

    def test_a_dropped_bin_counts_in_neither_term(self):
        low, high = noise(wdm(LAYER)), noise(wdm(2 * LAYER))
        self.assertAlmostEqual(noise_likelihood_term(low) / noise_likelihood_term(high), 1.0, 12)
        data = np.full((3,) + low.basis_settings.basis_shape_active, 1e-20)
        data[:, 1:] = 0.0
        signal = WDMSignal(data, low.basis_settings)
        self.assertEqual(inner_product(signal, signal, psd=low), 0.0)

    def test_zero_frequency_is_no_reason_to_warn(self):
        settings = FDSettings(1001, 1e-5, force_backend="cpu")
        for matrix in (noise(settings), XYZ2SensitivityMatrix(settings), AE2SensitivityMatrix(settings)):
            sensitivity._DROPPED_BINS_REPORTED.clear()
            self.assertEqual(self.messages(matrix), [])

    def test_a_hole_inside_the_band(self):
        """In every domain, with the frequency of the hole."""
        grids = (FDSettings(1001, 1e-5, min_freq=1e-4, force_backend="cpu"), wdm(2 * LAYER),
                 STFTSettings(0.0, 1e5, 1e-5, NT, 1001, min_freq=1e-4, force_backend="cpu"))
        for settings in grids:
            with self.subTest(type(settings).__name__):
                shape = settings.basis_shape_active
                matrix = SensitivityMatrixBase(settings)
                values = np.ones((3,) + shape)
                stft = isinstance(settings, STFTSettings)
                values[(slice(None), slice(None), 7) if stft else (slice(None), 7)] = 0.0
                matrix.sens_mat = values
                message, = self.messages(matrix)
                self.assertIn(f"{settings.f_arr[7]:.3e} and {settings.f_arr[7]:.3e} Hz", message)


if __name__ == "__main__":
    unittest.main()

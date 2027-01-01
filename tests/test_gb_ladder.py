"""Galactic binaries with few temperatures: neighbours are close enough to exchange."""

import os
import unittest
import warnings
from unittest import mock

import numpy as np

from lisatools.globalfit.stock import base, erebor
from lisatools.globalfit.stock.erebor.variants.gb_no_fg import default_gb_ladder


class LadderTest(unittest.TestCase):

    def test_laptop_fits_have_four(self):
        for name in ("gb_no_fg_lite", "all_sources_lite"):
            with self.subTest(fit=name):
                self.assertEqual(erebor.get_stock(name).gb.ntemps, 4)
        np.testing.assert_allclose(default_gb_ladder(4), [1, 0.5, 0.2, 0.05])

    def test_it_can_be_changed(self):
        with mock.patch.dict(os.environ, GB_NTEMPS="6"):
            self.assertEqual(erebor.get_stock("gb_no_fg_lite").gb.ntemps, 6)

    def test_neighbours_can_exchange(self):
        """Falling from 1, with no gap that a binary at the detection limit cannot cross."""
        lnl = 0.5 * 8.0 ** 2                                        # gain of a binary of SNR 8
        for n in range(2, 30):
            with self.subTest(ntemps=n):
                betas = default_gb_ladder(n)
                self.assertEqual((len(betas), betas[0]), (n, 1.0))
                self.assertTrue((np.diff(betas) < 0).all())
                if n > 3:
                    self.assertLess((-np.diff(betas)).max() * lnl, 17)
                self.assertLess(betas[-1], 0.051)

    def test_one_temperature_is_the_cold_one(self):
        np.testing.assert_array_equal(default_gb_ladder(1), [1.0])

    def test_the_long_runs_keep_theirs(self):
        want = 1 / 1.2 ** np.arange(24)
        want[-1] = 1e-4
        np.testing.assert_array_equal(default_gb_ladder(24), want)

    def test_three_settings_of_old_launchers_are_named(self):
        """They never had an effect. A script that still sets them gets one warning for each."""
        old = {"GB_LADDER_HOT_RATIO": "1.35", "GB_LADDER_HOT_FROM": "10", "GB_LADDER_PIN_LAST": "0"}
        with mock.patch.dict(os.environ, old), mock.patch.object(base, "_REMOVED_ENV_WARNED", set()), \
                warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            erebor.get_stock("gb_no_fg")
        said = [str(w.message) for w in seen if "GB_LADDER_" in str(w.message)]
        self.assertEqual(len(said), 3, said)
        for name in old:
            self.assertTrue(any(s.startswith(f"{name}=") and "has no effect" in s for s in said), name)


if __name__ == "__main__":
    unittest.main()

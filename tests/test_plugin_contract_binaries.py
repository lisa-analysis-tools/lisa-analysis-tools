"""The checks of lisatools.testing on the operators of galactic binaries, in the small ready-made fits."""

import os
import unittest

from lisatools.globalfit.stock import erebor
from lisatools.testing import check_branch
from tests.test_plugin_contract_own_moves import OwnMoves


@unittest.skipUnless(os.environ.get("RUN_GF_GB_SMOKE", "0") != "0", "RUN_GF_GB_SMOKE=1 runs it: some minutes")
class BinariesTest(OwnMoves):
    def fit(self, make):
        fit = make(data_mode="synthetic")
        fit.general.fixed_psd_params = [15e-12, 3e-15]
        return fit

    def test_births_and_deaths(self):
        fit = self.fit(erebor.gb_no_fg_lite)
        self.assertTrue(check_branch("gb", fit=fit).ok)
        # a birth needs an SNR of 5, and there is none without data: nothing to compare with the prior
        self.check("rj_fstat_pe", "gb", ["walkers", "ranks", "no data", "data"], fit=fit, reads_other_walkers=True,
                   samples=False, steps=2)

    def test_binaries_of_a_fixed_number(self):
        fit = self.fit(erebor.vgb_lite)
        self.assertTrue(check_branch("vgb", fit=fit).ok)
        for operator, starts in (("vgb_ridge_gibbs", 200), ("vgb_pe", 30)):
            with self.subTest(operator):
                self.check(operator, "vgb", ["walkers", "ranks", "data"], fit=fit, reads_other_walkers=True, steps=2,
                           starts=starts)


if __name__ == "__main__":
    unittest.main()

"""The points in time of the signal heterodyne follow the length of the data, as in the long runs."""

import os
import sys
import unittest
from unittest import mock

from lisatools.domains import WDMSettings
from lisatools.globalfit.stock.erebor.gb import default_sighet_nt_layer
from lisatools.globalfit.stock.erebor.variants.gb_no_fg import GBNoFgGBSettings
from lisatools.globalfit.stock.erebor.vgb import VGBSettings

FLAGSHIP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "flagship")


def points(days):
    """What GBGPU makes of the default, on the grid of ``days`` of data."""
    from gbgpu.gbsignalhetcomputations import _resolve_nt_layer

    wdm = WDMSettings(Nf=1440, Nt=days * 24, dt=2.5)
    return _resolve_nt_layer(default_sighet_nt_layer(wdm), wdm.Nf, wdm.Nt, wdm.Nt - 40, wdm.data_dt,
                             v3_n_nodes=64, v4_knots=128, v4_band=16, m_half=2,
                             device_shared_limit=None)


class HeterodyneTimePointsTest(unittest.TestCase):

    def test_short_data_keep_64(self):
        for days, want in ((14, 56), (30, 60), (90, 60)):            # the next divisor of the grid
            with self.subTest(days=days):
                self.assertEqual(points(days), want)

    def test_long_data_as_in_the_long_runs(self):
        with mock.patch.object(sys, "path", [FLAGSHIP] + sys.path):
            from runs import RUNS
        runs = RUNS.values() if isinstance(RUNS, dict) else RUNS
        for run in runs:
            with self.subTest(days=run.days):
                self.assertEqual(points(run.days), run.sighet_nt_layer)

    def test_both_kinds_of_binaries_leave_it_open(self):
        with mock.patch.dict(os.environ):
            os.environ.pop("SIGHET_NT_LAYER", None)
            self.assertIsNone(GBNoFgGBSettings().sighet_nt_layer)
            self.assertIsNone(VGBSettings().sighet_nt_layer)


if __name__ == "__main__":
    unittest.main()

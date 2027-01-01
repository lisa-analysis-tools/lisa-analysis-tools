"""``run_settings.log`` in the artifacts folder holds the settings of the sources."""

import os
import tempfile
import unittest
from types import SimpleNamespace

from lisatools.globalfit.engine import RankInfo, Setup
from lisatools.globalfit.loginfo import dump_settings
from lisatools.globalfit.monitor._short import run_settings_t0
from lisatools.globalfit.stock.erebor.gb import GBSettings
from lisatools.globalfit.stock.erebor.noise import PSDSettings


class SourceSettingsAreWritten(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.run_dir = folder.name
        artifacts = os.path.join(self.run_dir, "fit_artifacts")
        os.mkdir(artifacts)
        grid = dict(Tobs=1.0e6, dt=5.0)
        self.psd = Setup(PSDSettings(num_prop_repeats=7, **grid))
        gb = Setup(GBSettings(t0=1234.5, **grid))
        settings = SimpleNamespace(general_info=None, rank_info=RankInfo(),
                                   source_info={"psd": self.psd, "gb": gb})
        dump_settings(settings, artifacts)
        with open(os.path.join(artifacts, "run_settings.log")) as log:
            self.log = log.read()

    def test_each_source_has_its_settings(self):
        psd = self.log.split("[psd]")[1].split("[gb]")[0]
        self.assertIn("    num_prop_repeats: 7\n", psd)
        self.assertNotIn("<Setup>", self.log)

    def test_the_values_are_those_in_use(self):
        # the setup rounds the length to whole samples and may change others
        self.assertIn(f"    Tobs: {self.psd.Tobs!r}\n", self.log)

    def test_the_monitor_page_finds_the_reference_time(self):
        """It looked for the reference time of the binaries and used a fixed one."""
        self.assertEqual(run_settings_t0(self.run_dir), 1234.5)


if __name__ == "__main__":
    unittest.main()

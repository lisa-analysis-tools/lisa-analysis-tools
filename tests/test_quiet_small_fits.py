"""A small fit in which nothing is wrong prints no warnings."""

import logging
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace

from eryn.priors import UniformDistribution

from lisatools.globalfit import recipe, run
from lisatools.globalfit.stock import erebor
from tests._orbits import small_orbits


def do_nothing(model, state):
    return state, None


class QuietSmallFitTest(unittest.TestCase):
    def blank(self):
        folder = tempfile.TemporaryDirectory(prefix="gf_quiet_")
        self.addCleanup(folder.cleanup)
        fit = erebor.blank(nwalkers=2, ntemps=1, nt=32, file_store_dir=folder.name,
                           make_diagnostic_plots=False)
        fit.general.orbits = fit.general.gpu_orbits = small_orbits()
        return fit

    def test_a_blank_fit_as_it_is(self):
        with self.assertNoLogs("lisatools", level="WARNING"):
            self.blank().prepare()

    def test_a_source_that_only_its_own_move_knows(self):
        fit = self.blank()
        fit.add_branch("line", ndim=1, priors={0: UniformDistribution(0.0, 1.0)}, moves=[do_nothing])
        with self.assertNoLogs("lisatools", level="WARNING"):
            fit.prepare()

    def test_a_source_whose_templates_are_missing_still_warns(self):
        fit = SimpleNamespace(_info_branches=["line"])
        for name, level in (("line", logging.INFO), ("gb", logging.INFO), ("vgb", logging.INFO),
                            ("emri", logging.WARNING)):
            with self.subTest(name), self.assertLogs(run.logger, level="INFO") as caught:
                run._report_no_templates(fit, name)
            self.assertEqual(caught.records[0].levelno, level)

    def test_only_mojito_data_should_have_a_catalogue(self):
        for mode, level in (("synthetic", logging.INFO), ("mojito", logging.WARNING)):
            curr = SimpleNamespace(general_info=SimpleNamespace(catalogue={}, data_mode=mode))
            with self.subTest(mode), self.assertLogs(recipe.logger, level="INFO") as caught:
                rows = recipe.select_gb_injection_subset_by_snr(curr, None, None, None)
            self.assertEqual(len(rows), 0)
            self.assertEqual(caught.records[0].levelno, level)

    def test_a_constant_that_nobody_uses(self):
        """lisaconstants compares itself with astropy when it is imported, and warns."""
        for names, said in ((["mu0"], False), (["M_sun"], True), (["mu0", "M_sun"], True)):
            code = ("import astropy.constants as a\n"
                    f"for name in {names}: setattr(a, name, 1.1 * getattr(a, name))\n"
                    "import lisatools.utils.constants\n")
            with self.subTest(names):
                done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                                      check=True)
                self.assertEqual("constants differ" in done.stderr, said, done.stderr)


if __name__ == "__main__":
    unittest.main()

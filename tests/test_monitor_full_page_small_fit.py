"""The full monitor page of a small synthetic fit with every branch that it needs.

Slow (about a minute): it runs with ``LAT_SLOW_TESTS=1``.
"""

import os
import tempfile
import unittest


@unittest.skipUnless(os.environ.get("LAT_SLOW_TESTS") == "1", "set LAT_SLOW_TESTS=1: it takes a minute")
class FullPageOfASmallFit(unittest.TestCase):
    def test_the_public_table_of_verification_binaries(self):
        """It has 40 binaries, and the page was written for the 55 of the mojito table."""
        from lisatools.globalfit import monitor
        from lisatools.globalfit.stock import erebor

        with tempfile.TemporaryDirectory() as folder:
            run = os.path.join(folder, "small_fit")
            fit = erebor.get_stock("all_sources_lite", data_mode="synthetic", nwalkers=2, num_iterations=1,
                                   file_store_dir=run, make_diagnostic_plots=False)
            for name in ("mbh", "emri", "sobbh"):
                fit.remove_branch(name)
            fit.vgb.table = "public"
            for _ in fit.sample():
                pass
            self.assertEqual(monitor.missing_for_full_page(run), ())
            with open(monitor.build_monitor(run), encoding="utf-8") as page:
                html = page.read()
        self.assertIn("of 40 catalogue verification binaries", html)
        self.assertNotIn("of 55", html)


if __name__ == "__main__":
    unittest.main()

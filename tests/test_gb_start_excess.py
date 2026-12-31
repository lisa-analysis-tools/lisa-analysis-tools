"""A galactic-binary proposal reports a residual that fits better than stored."""

import inspect
import unittest

import numpy as np

from lisatools.globalfit.moves.gbspecialstretch import GBSpecialBase, GBSpecialStretchMove

LOGGER = "lisatools.globalfit.moves.gbspecialstretch"


class StartExcessTest(unittest.TestCase):
    def _move(self):
        move = GBSpecialStretchMove.__new__(GBSpecialStretchMove)
        move.name, move.gf_rank = "in_model", 2
        return move

    def test_a_better_residual_than_stored_is_reported(self):
        diffs = np.array([1e-6, 0.25, 3e-5])
        with self.assertLogs(LOGGER, level="WARNING") as logs:
            self._move()._warn_start_excess(diffs)
        self.assertEqual(len(logs.output), 1)
        self.assertIn("[r2] in_model", logs.output[0])
        self.assertIn("2.500e-01 (walker 1)", logs.output[0])
        np.testing.assert_array_equal(diffs, [1e-6, 0.25, 3e-5])

    def test_the_threshold_is_that_of_the_other_sign(self):
        """A residual that is WORSE by d gives |check| = 2 d, tested against 1e-4."""
        with self.assertNoLogs(LOGGER, level="WARNING"):
            self._move()._warn_start_excess(np.array([4.9e-5]))
        with self.assertLogs(LOGGER, level="WARNING"):
            self._move()._warn_start_excess(np.array([5.1e-5]))

    def test_both_ways_to_propose_report_it(self):
        for name in ("_gb_serve_run_proposal", "_propose_legacy"):
            with self.subTest(name):
                source = inspect.getsource(getattr(GBSpecialBase, name))
                self.assertEqual(source.count("self._warn_start_excess(start_diffs)"), 1)


if __name__ == "__main__":
    unittest.main()

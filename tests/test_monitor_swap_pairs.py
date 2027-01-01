"""The monitor shows every pair of neighbouring temperatures, tried or not."""

import unittest

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from lisatools.globalfit.monitor._swaps import draw_swaps, swap_counts, swap_table

LINE = ("2026-10-20 - INFO - [GB_VERT {}] order=band pair AVAILABILITY 0.0% (0/0 rows had a "
        "partner over 0 sweeps) | proposed 9 accepted 4 (44.4%) over 25 repeats x 3 sources "
        "(1 sweep(s)) | cap-vetoed 0 (gate off) | per rung pair -- {}\n")
# a log of the time when every second pair was left out, and nothing said so
LOG = (LINE.format("in_model", "T0-T1: 2/5; T2-T3: 1/4") + LINE.format("in_model", "T0-T1: 1/5")
       + LINE.format("rj_prior_pe", "T0-T1: 1/2; T1-T2: 0/3; T2-T3: 2/2; T3-T4: 0/0"))


class SwapPairsTest(unittest.TestCase):

    def test_a_pair_missing_from_the_log_is_counted_as_never_tried(self):
        counts = swap_counts(LOG, ntemps=5)
        self.assertEqual(counts["in_model"][0].tolist(), [3, 0, 1, 0])
        self.assertEqual(counts["in_model"][1].tolist(), [10, 0, 4, 0])
        self.assertEqual(counts["rj_prior_pe"][1].tolist(), [2, 3, 2, 0])

    def test_without_the_length_of_the_ladder_the_log_decides(self):
        self.assertEqual(len(swap_counts(LOG)["in_model"][1]), 4)
        self.assertEqual(len(swap_counts(LINE.format("in_model", "T0-T1: 1/2"))["in_model"][1]), 1)
        self.assertEqual(swap_counts("nothing here"), {})

    def test_the_line_has_a_gap_and_a_mark_where_nothing_was_tried(self):
        fig, ax = plt.subplots()
        self.addCleanup(plt.close, fig)
        draw_swaps(ax, swap_counts(LOG, ntemps=5), red="red", dim="gray")
        lines = {line.get_label(): line for line in ax.get_lines()}
        np.testing.assert_array_equal(np.isnan(lines["in_model"].get_ydata()), [0, 1, 0, 1])
        np.testing.assert_array_equal(np.isnan(lines["rj_prior_pe"].get_ydata()), [0, 0, 0, 1])
        self.assertEqual(lines["rj_prior_pe"].get_ydata()[1], 0.0)      # tried, never accepted
        self.assertEqual(lines["never tried by a move"].get_xdata().tolist(), [1, 3])

    def test_the_table_has_every_pair_of_every_move(self):
        table = swap_table(swap_counts(LOG, ntemps=5))
        self.assertEqual(table.count("<th>"), 4)
        self.assertEqual(table.count(">never<"), 3)
        self.assertIn("<td>10</td>", table)
        self.assertEqual(swap_table({}), "")

    def test_an_empty_log_draws_a_note(self):
        fig, ax = plt.subplots()
        self.addCleanup(plt.close, fig)
        draw_swaps(ax, {}, red="red", dim="gray")
        self.assertIn("no [GB_VERT]", ax.texts[0].get_text())


class PageTest(unittest.TestCase):
    """The block of the generator that makes the section, on a small log."""

    def test_the_section_names_the_untried_pairs(self):
        import os
        import re

        import lisatools.globalfit.monitor as monitor
        from lisatools.globalfit.monitor import _swaps

        with open(os.path.join(os.path.dirname(monitor.__file__), "_generator.py"),
                  encoding="utf-8") as f:
            source = f.read()
        block = source[source.index("_GATE_SHUT = re.compile("):source.index("# gpu util CSVs")]
        figures = {}
        names = dict(
            re=re, np=np, plt=plt, _swaps=_swaps, log_text=LOG, GATE_WHY_PANEL="",
            g={"sub_backend/gb/band_temps": np.zeros((2, 7, 5))},
            fig_b64=lambda fig, key: figures.update({key: fig}), img=lambda key, alt: key)
        names.update({c: "gray" for c in
                      ("AMBER", "RED", "GREEN", "DIM", "CYAN", "VIOLET", "FG", "BLUE", "GRID")})
        exec(compile(block, "generator-block", "exec"), names)             # noqa: S102
        self.addCleanup(plt.close, figures["search_gates"])
        self.assertEqual(names["GATES_HTML"].count(">never<"), 3)
        self.assertIn("swaps tried between rungs", names["GATES_HTML"])
        labels = [line.get_label() for line in figures["search_gates"].axes[2].get_lines()]
        self.assertIn("never tried by a move", labels)


if __name__ == "__main__":
    unittest.main()

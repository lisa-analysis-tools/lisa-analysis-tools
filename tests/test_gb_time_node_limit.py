"""The GB block puts the f0 limit of the comp's time nodes ("auto") on a band edge of the run.

Below the limit a source takes its time-node layout, from the limit on the direct response. The run takes the
highest band edge at or below the comp's limit, so that no band lies across it: where it builds the comp
(``setup_gb_waveform``), before the subtraction of the start state, and again in every GB move.
"""

import math
import types
import unittest

import numpy as np

try:
    from gbgpu.gbcomps import STFTGBComputations

    from lisatools.globalfit.moves.gbspecialmove import GBSpecialBase, align_time_node_limit

    HAVE_GB_MOVE = hasattr(STFTGBComputations, "set_time_node_f0_limit")
except ImportError:
    HAVE_GB_MOVE = False

MOVE_LOGGER = "lisatools.globalfit.moves.gbspecialmove"
#: Band edges [Hz] around 10 mHz of a 713-day run, and the width class [bins] of each band between them.
EDGES = 1.0e-3 * np.array([9.4797, 9.5980, 9.7240, 9.8588, 10.0035, 10.1596, 10.3289])
CLASS_WIDTHS = np.array([64, 64, 64, 128, 128, 128])


def _move(comp, edges=EDGES, class_widths=CLASS_WIDTHS):
    """What ``_align_time_node_limit`` reads of a GB move."""
    windows = None if class_widths is None else types.SimpleNamespace(class_width=class_widths)
    return types.SimpleNamespace(name="gb move", gb_stft_comp=comp, band_edges=edges, stft_store_windows=windows)


@unittest.skipUnless(HAVE_GB_MOVE, "requires gbgpu with the f0 limit of the time nodes")
class TimeNodeLimitTest(unittest.TestCase):
    def _comp(self, degree="auto", **settings):
        return STFTGBComputations(None, 1.0, force_backend="cpu", time_node_degree=degree, **settings)

    def test_limit_moves_to_the_edge_at_or_below(self):
        """10 mHz lies in the band from 9.8588 to 10.0035 mHz: the limit takes its lower edge, once, and a replica
        built from the comp's recorded arguments holds it."""
        comp = self._comp()
        with self.assertLogs(MOVE_LOGGER, level="INFO") as logged:
            GBSpecialBase._align_time_node_limit(_move(comp))
        self.assertEqual(comp.time_node_f0_limit, EDGES[3])
        self.assertEqual(len(logged.records), 1)
        with self.assertNoLogs(MOVE_LOGGER, level="INFO"):
            GBSpecialBase._align_time_node_limit(_move(comp))
        self.assertEqual(comp.time_node_f0_limit, EDGES[3])
        self.assertEqual(STFTGBComputations(*comp.args, **comp.kwargs).time_node_f0_limit, EDGES[3])

    def test_setup_and_move_agree(self):
        """The setup aligns the comp from the band edges alone, before any template; the move's call then finds the
        limit on its edge and changes nothing. Without band edges the setup leaves the comp as it is."""
        comp = self._comp()
        align_time_node_limit(comp, None, name="gb setup")
        self.assertEqual(comp.time_node_f0_limit, comp._TIME_NODE_AUTO_F0_LIMIT)
        align_time_node_limit(comp, EDGES, name="gb setup")
        self.assertEqual(comp.time_node_f0_limit, EDGES[3])
        with self.assertNoLogs(MOVE_LOGGER, level="INFO"):
            GBSpecialBase._align_time_node_limit(_move(comp))
        self.assertEqual(comp.time_node_f0_limit, EDGES[3])

    def test_limit_outside_the_bands_stays(self):
        for limit in (math.inf, 5.0e-3):
            comp = self._comp(time_node_f0_limit=limit)
            GBSpecialBase._align_time_node_limit(_move(comp))
            self.assertEqual(comp.time_node_f0_limit, limit)

    def test_other_comps_are_left_alone(self):
        """One layout for every source (an integer degree) has no limit to align; neither has a move without a comp."""
        comp = self._comp(degree=8)
        GBSpecialBase._align_time_node_limit(_move(comp))
        self.assertEqual(comp.time_node_f0_limit, comp._TIME_NODE_AUTO_F0_LIMIT)
        GBSpecialBase._align_time_node_limit(_move(None))
        GBSpecialBase._align_time_node_limit(_move(self._comp(), class_widths=None))

    def test_warns_when_a_width_class_lies_across_the_limit(self):
        """A width class with bands on both sides of the limit launches twice per call: the move says so."""
        with self.assertLogs(MOVE_LOGGER, level="WARNING") as logged:
            GBSpecialBase._align_time_node_limit(_move(self._comp(), class_widths=np.array([64, 64, 64, 64, 128, 128])))
        self.assertIn("[64]", logged.output[-1])


if __name__ == "__main__":
    unittest.main()

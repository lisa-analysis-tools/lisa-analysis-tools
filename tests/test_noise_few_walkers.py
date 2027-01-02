"""The foreground of the ready-made fits moves in all its parameters, also with few walkers.

A stretch move stays in the plane through the walkers that it stretches between. Four walkers
span three dimensions, and the foreground has five parameters. Until January 2027 the four
walkers of the ready-made noise fits agreed on a place that was not the best one.
"""

import shutil
import tempfile
import unittest

import numpy as np

from lisatools.globalfit.moves import PSDMove
from lisatools.globalfit.stock import erebor


class KindOfStepTest(unittest.TestCase):

    def test_twice_as_many_walkers_as_parameters_for_a_stretch(self):
        for walkers, parameters, want in ((4, 2, "stretch"), (4, 5, "eigen"), (9, 5, "eigen"),
                                          (10, 5, "stretch"), (1, 1, "eigen"), (2, 1, "eigen")):
            with self.subTest(walkers=walkers, parameters=parameters):
                move = PSDMove.__new__(PSDMove)
                move.inner_move_kind, move._inner_kind_logged = None, True
                self.assertEqual(move._resolve_inner_kind(walkers, ndim=parameters), want)
                move.inner_move_kind = "stretch"          # an explicit choice stays
                if walkers > 1:
                    self.assertEqual(move._resolve_inner_kind(walkers, ndim=parameters), "stretch")


class AllParametersMoveTest(unittest.TestCase):

    def setUp(self):
        self.folder = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.folder, True)

    def test_the_chains_leave_the_plane_through_their_start(self):
        fit = erebor.noise_only_lite(data_mode="synthetic", num_iterations=8, file_store_dir=self.folder,
                                     make_diagnostic_plots=False)
        fit.galfor.ntemps = 1                  # exchange with other temperatures would hide it
        rows = np.concatenate([np.array(state.branches["galfor"].coords[0, :, 0])
                               for _, state in fit.sample(store=False)])
        self.assertEqual(rows.shape, (8 * 4, 5))
        rows = (rows - rows.mean(0)) / rows.std(0)
        size = np.linalg.svd(rows, compute_uv=False)
        self.assertGreater(size[-1] / size[0], 1e-6, f"the chains span {(size > 1e-6 * size[0]).sum()} of 5 dimensions")


if __name__ == "__main__":
    unittest.main()

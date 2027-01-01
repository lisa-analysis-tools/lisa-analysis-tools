"""A fit that is loaded with binaries in its state scores them as a fit from an empty start does.

A continued run, and a start at the catalogue, have binaries before the moves are
built, because the residual is made first. Until January 2027 the moves then kept
the plain engine of that step: no lookup table and no signal heterodyne, whatever
the settings said, and a fit that took 100 times longer.
"""

import os
import shutil
import tempfile
import unittest
from unittest import mock

import numpy as np


class EngineOfALoadedStateTest(unittest.TestCase):

    def setUp(self):
        self.folder = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.folder, True)
        for patch in (mock.patch.dict(os.environ, USE_GPU="0", GB_DEBUG="0"),
                      mock.patch("lisatools.detector.LINEAR_INTERP_TIMESTEP", 600.0)):   # memory
            patch.start()
            self.addCleanup(patch.stop)

    def _engine(self, in_the_state):
        from lisatools.globalfit.moves import Move
        from lisatools.globalfit.recipe import Recipe, Stage
        from lisatools.globalfit.stock.erebor.variants.gb_no_fg import GBNoForegroundGlobalFit

        fit = GBNoForegroundGlobalFit(debug=True, nwalkers=2, data_mode="synthetic",
                                      file_store_dir=self.folder + os.sep, make_diagnostic_plots=False)
        fit.general.num_iterations, fit.general.fixed_psd_params = 1, [15e-12, 3e-15]
        fit.general.gb_injection_params = [[6e-22, 7.5e-3, 5e-16, 0.0, 1.0, 1.2, 0.9, 1.0, 0.3]]
        fit.gb.ntemps, fit.gb.num_repeat_proposals, fit.gb.pe_rj_replace = 2, 1, False
        fit.recipe = Recipe([Stage(name="gb_pe", kind="pe", moves=[Move("rj_prior_pe", branch="gb")])])
        fit.build()
        info = fit.source_info["gb"]
        if in_the_state:
            # dist, f0 [mHz], Mc, phi0, cos_iota, psi, alpha, sin_delta, ratio
            info.injection = np.array([[3.0, 7.5, 0.3, 1.0, 0.4, 0.9, 1.0, 0.3, 0.0]])
        for _ in fit.sample(store=False):
            pass
        return info.gb_wdm_comp

    def test_lookup_and_heterodyne_with_and_without_binaries(self):
        from gbgpu.gblookupcomputations import GBLookupWDMComputations
        from gbgpu.gbsignalhetcomputations import GBSignalHetComputations

        for in_the_state in (False, True):
            with self.subTest(in_the_state=in_the_state):
                engine = self._engine(in_the_state)
                self.assertIsInstance(engine, GBSignalHetComputations)
                self.assertIsInstance(engine.chunked, GBLookupWDMComputations)


if __name__ == "__main__":
    unittest.main()

"""Old names say what replaces them, and nothing that runs today uses them."""

import importlib
import subprocess
import sys
import unittest
import warnings
from types import SimpleNamespace

import numpy as np

MODULES = [
    "lisatools.globalfit.generatefuncs",
    "lisatools.globalfit.mbhsearch",
    "lisatools.globalfit.moves.mbhspecialmove",
    "lisatools.globalfit.moves.multigpumove",
    "lisatools.globalfit.plot",
    "lisatools.sampling.likelihood",
    "lisatools.sources.emri.chebyshevwave",
]

STOCK_FITS = """
import warnings
warnings.filterwarnings("error", message=".* will be removed in lisatools")
from lisatools.globalfit.stock import erebor
for name, _ in erebor.get_stock_options():
    erebor.get_stock(name)
from lisatools.globalfit import engine, hdfbackend, recipe, run
from lisatools.globalfit.moves import addremovemove, gbspecialstretch, psdmove
"""


class DeprecationsTest(unittest.TestCase):
    def test_old_modules_warn_when_they_are_imported(self):
        for name in MODULES:
            sys.modules.pop(name, None)
            with self.subTest(name), warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                try:
                    importlib.import_module(name)
                except (ImportError, ValueError):  # a package or CuPy is missing
                    pass
                own = [w for w in caught if str(w.message).startswith(name + " is deprecated")]
                self.assertEqual(len(own), 1)
                self.assertIs(own[0].category, DeprecationWarning)
                self.assertNotIn("deprecation.py", own[0].filename)

    def test_old_classes_and_functions_warn_at_the_line_that_uses_them(self):
        from eryn.priors import UniformDistribution as uniform_dist

        from lisatools.datacontainer import DataResidualArray
        from lisatools.domains import FDSettings
        from lisatools.globalfit import recipe, utils
        from lisatools.globalfit.priors.gfpriors import BaseSourcePrior
        from lisatools.globalfit.state import GFBranchInfo

        grid = FDSettings(N=8, df=1e-3, force_backend="cpu")
        calls = {
            "DataResidualArray": lambda: DataResidualArray(np.zeros((3, 8), complex),
                                                           input_signal_domain=grid),
            "GBMoveBuilder": recipe.GBMoveBuilder,
            "VGBMoveBuilder": recipe.VGBMoveBuilder,
            "PSDMoveBuilder": recipe.PSDMoveBuilder,
            "SetupInfoTransfer": utils.SetupInfoTransfer,
            "NewSensitivityMatrix": lambda: utils.NewSensitivityMatrix(None, None, None),
            "GFBranchInfo": lambda: GFBranchInfo("gb", 8, 10, 0),
            "BaseSourcePrior": lambda: BaseSourcePrior("gb", ["x"], {"x": uniform_dist(0.0, 1.0)}),
        }
        for name, call in calls.items():
            with self.subTest(name), warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                call()
                own = [w for w in caught if str(w.message).startswith(name + " is deprecated")]
                self.assertEqual(len(own), 1)
                self.assertEqual(own[0].filename, __file__)

    def test_the_shared_table_of_information_matrices_warns_once(self):
        from lisatools.globalfit.moves.gbspecialstretch import GBSpecialBase

        move = object.__new__(GBSpecialBase)
        nothing = np.zeros(0, dtype=int)
        sources = SimpleNamespace(inds=nothing.astype(bool), temp_inds=nothing)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            for _ in range(3):  # one call in every proposal
                move._refresh_infomat_table(None, sources)
        self.assertEqual(len(caught), 1)
        self.assertIn("GB_INFOMAT_PER_BLOCK=1", str(caught[0].message))

    def test_the_stock_fits_use_none_of_them(self):
        out = subprocess.run([sys.executable, "-W", "ignore", "-c", STOCK_FITS],
                             capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stderr[-3000:])


if __name__ == "__main__":
    unittest.main()

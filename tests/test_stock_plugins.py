"""Ready-made fits of other packages: the entry points ``lisatools.stock``.

The packages are folders with the two files that an installed package has, its code and ``entry_points.txt``.
"""

import os
import pathlib
import sys
import tempfile
import textwrap
import unittest
import warnings
from unittest import mock

from lisatools.globalfit.stock import erebor
from lisatools.globalfit.stock.base import StockRegistry
from tests.test_light_import import run_child

LINE_FITS = '''
    from eryn.priors import UniformDistribution
    from lisatools.globalfit.stock import erebor


    def line_fit(nwalkers=4, **knobs):
        """A sine wave in a blank fit.

        Not in the list."""
        fit = erebor.blank(nwalkers=nwalkers, ntemps=1, **knobs)
        fit.add_branch("line", ndim=1, priors={0: UniformDistribution(0.0, 1.0)}, operators=[])
        return fit


    class NoiseFit(erebor.NoiseOnlyLiteGlobalFit):
        option_name = "noise_fit"
        description = "Noise, in another way."


    def no_fit():
        return 3


    A_NUMBER = 3
'''


class StockPluginsTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(prefix="lat_plugins_")
        self.addCleanup(folder.cleanup)
        self.folder = folder.name
        modules = set(sys.modules)
        self.addCleanup(lambda: [sys.modules.pop(name) for name in set(sys.modules) - modules
                                 if name.startswith("plug_")])
        patch = mock.patch.object(sys, "path", [self.folder, *sys.path])
        patch.start()
        self.addCleanup(patch.stop)

    def package(self, name, code, **fits):
        """Install a package with the module ``name``, which offers ``fits``."""
        pathlib.Path(self.folder, f"{name}.py").write_text(textwrap.dedent(code))
        info = pathlib.Path(self.folder, f"{name}-1.0.dist-info")
        info.mkdir()
        (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: 1.0\n")
        lines = [f"{fit} = {value}" for fit, value in fits.items()]
        (info / "entry_points.txt").write_text("\n".join(["[lisatools.stock]", *lines]) + "\n")

    def registry(self):
        """A new one with the fits of lisatools."""
        new = StockRegistry("erebor")
        for fit in erebor._registry._classes.values():
            new.register(fit)
        return new

    def test_a_fit_by_name(self):
        self.package("plug_line", LINE_FITS, line_fit="plug_line:line_fit", noise_fit="plug_line:NoiseFit")
        registry = self.registry()
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            options = dict(registry.options())
            fit = registry.get("line_fit", nwalkers=3)
            noise = registry.get("noise_fit", nwalkers=5)
        self.assertEqual(options["line_fit"], "A sine wave in a blank fit.")
        self.assertEqual(options["noise_fit"], "Noise, in another way.")
        self.assertEqual(set(options) - set(erebor.__stock_globalfit_options__), {"line_fit", "noise_fit"})
        self.assertEqual(registry.names(), sorted(options))
        self.assertEqual((fit.nwalkers, list(fit.branches)), (3, ["line"]))
        self.assertEqual((type(noise).__name__, noise.nwalkers), ("NoiseFit", 5))

    def test_what_is_broken_stops_nothing_else(self):
        self.package("plug_line", LINE_FITS, line_fit="plug_line:line_fit", a_number="plug_line:A_NUMBER",
                     a_class="plug_line:UniformDistribution", no_fit="plug_line:no_fit")
        self.package("plug_raises", "raise RuntimeError('no license')", broken="plug_raises:fit")
        self.package("plug_missing", "", missing="plug_missing:fit")
        registry = self.registry()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            names = registry.names()
            registry.options()  # no second warning
        text = {str(w.message).split("'")[1]: str(w.message) for w in caught}
        self.assertEqual(len(caught), 4, text)
        self.assertRegex(text["broken"], "'broken' of the package plug_raises .*left out. RuntimeError: no license")
        self.assertRegex(text["missing"], "'missing' of the package plug_missing .*left out. AttributeError.*'fit'")
        for name in ("a_number", "a_class"):
            self.assertRegex(text[name], "of the package plug_line .*neither a function nor a StockGlobalFit class")
        self.assertEqual(set(names) - set(erebor.__stock_globalfit_options__), {"line_fit", "no_fit"})
        self.assertEqual(registry.get("line_fit").nwalkers, 4)
        with self.assertRaisesRegex(ValueError, "'broken'.*left out. RuntimeError: no license.*Available.*line_fit"):
            registry.get("broken")
        with self.assertRaisesRegex(TypeError, "'no_fit' of another package has to return a fit.*not int"):
            registry.get("no_fit")

    def test_a_name_that_is_taken(self):
        self.package("plug_line", LINE_FITS, all_sources="plug_line:line_fit", mine="plug_line:line_fit")
        self.package("plug_more", LINE_FITS, mine="plug_more:NoiseFit")
        registry = self.registry()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            registry.names()
        text = sorted(str(w.message) for w in caught)
        self.assertEqual(len(text), 2, text)
        self.assertRegex(text[0], "'all_sources' of the package plug_line .*lisatools has a fit with this name")
        self.assertRegex(text[1], "'mine' of the package plug_(line|more) .*[Aa]nother package offers")
        self.assertIsInstance(registry.get("all_sources"), erebor.AllSourcesGlobalFit)

    def test_nothing_is_imported_before_somebody_asks(self):
        self.package("plug_line", LINE_FITS, line_fit="plug_line:line_fit")
        with mock.patch.dict(os.environ, PYTHONPATH=os.pathsep.join([self.folder, os.environ.get("PYTHONPATH", "")])):
            run_child("""
                import sys
                import lisatools
                from lisatools.globalfit.stock import erebor
                erebor.get_stock("blank")
                assert not hasattr(erebor, "line_fit")
                assert "plug_line" not in sys.modules
                assert "line_fit" in dict(erebor.get_stock_options())
                assert "plug_line" in sys.modules
                assert erebor.get_stock("line_fit").nwalkers == 4
            """, before="")


if __name__ == "__main__":
    unittest.main()

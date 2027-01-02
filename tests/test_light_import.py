"""What an import of lisatools loads, checked in a new Python process."""

import subprocess
import sys
import textwrap
import unittest

# Notes which optional package is imported by which module of lisatools, also when another
# package (gpubackendtools, lisaconstants) has loaded it before.
WATCH = """
import builtins, sys
asked, real_import = set(), builtins.__import__
def watched(name, globals=None, locals=None, fromlist=(), level=0):
    importer = str((globals or {}).get("__name__"))
    if level == 0 and importer.split(".")[0] == "lisatools":
        asked.add((name.split(".")[0], importer))
    return real_import(name, globals, locals, fromlist, level)
builtins.__import__ = watched

def check(*packages):
    found = sorted(pair for pair in asked if pair[0] in packages)
    assert not found, found
"""

# Behaves as if these packages were not installed.
BLOCK = """
import sys
class _Blocked:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in {packages!r}:
            raise ModuleNotFoundError(f"No module named {{name!r}}", name=name)
sys.meta_path.insert(0, _Blocked())
"""


def run_child(code, before=WATCH):
    out = subprocess.run([sys.executable, "-W", "ignore", "-c", before + textwrap.dedent(code)],
                         capture_output=True, text=True, timeout=600)
    if out.returncode != 0:
        raise AssertionError(out.stderr[-4000:])
    return out.stdout


class LightImportTest(unittest.TestCase):
    def test_the_package(self):
        run_child("""
            import os
            import gpubackendtools, lisaconstants
            others, environ = set(sys.modules), dict(os.environ)
            import lisatools
            check("jax", "matplotlib", "few", "bbhx", "gbgpu", "mpi4py", "eryn", "cudakima",
                  "mojito", "corner", "pandas", "astropy", "requests", "xarray", "arviz")
            for name in ("jax", "matplotlib", "few", "bbhx", "gbgpu", "mpi4py", "eryn"):
                assert name not in sys.modules or name in others, name
            assert dict(os.environ) == environ
            assert "lisatools.globalfit" not in sys.modules
            assert "open_store" in dir(lisatools)
            lisatools.open_store
            assert "lisatools.globalfit.store" in sys.modules
            check("jax", "few", "bbhx", "gbgpu", "mpi4py", "cudakima", "mojito", "astropy", "xarray", "arviz")
        """)

    def test_the_library_modules(self):
        run_child("""
            import lisatools.analysiscontainer, lisatools.detector, lisatools.diagnostic
            import lisatools.domaincomputation, lisatools.domains, lisatools.sensitivity
            import lisatools.response.directresponse, lisatools.response.tdionfly
            import lisatools.sources.gb, lisatools.sources.emri, lisatools.sources.sobbh
            import lisatools.sources.batching, lisatools.sources.bbh, lisatools.jax
            check("jax", "phentax", "matplotlib", "few", "bbhx", "gbgpu", "mpi4py", "eryn", "cudakima", "mojito",
                  "corner", "pandas", "astropy", "requests")
        """)

    def test_the_contract_and_its_checks(self):
        run_child("""
            import lisatools.testing
            assert "lisatools.globalfit" not in sys.modules
            import lisatools.globalfit
            before = set(sys.modules)
            import lisatools.globalfit.api
            assert set(sys.modules) - before == {"lisatools.globalfit.api"}
            check("jax", "few", "bbhx", "gbgpu", "mpi4py", "cudakima", "mojito", "astropy", "matplotlib")
        """)

    def test_the_stock_fits(self):
        run_child("""
            import os
            import gpubackendtools, eryn.utils
            path, environ = list(sys.path), dict(os.environ)
            from lisatools.globalfit.stock import erebor
            assert (sys.path, dict(os.environ)) == (path, environ)
            check("jax", "phentax", "few", "bbhx", "gbgpu", "mpi4py", "mojito",
                  "MojitoProcessor", "cudakima", "corner", "pandas", "astropy")
        """)


class MissingPackageTest(unittest.TestCase):
    def test_the_stock_fits_can_be_made(self):
        blocked = ("few", "bbhx", "gbgpu", "mpi4py", "mojito", "MojitoProcessor", "cudakima",
                   "jax", "phentax", "astropy")
        run_child("""
            from lisatools.globalfit.stock import erebor
            for name, _ in erebor.get_stock_options():
                erebor.get_stock(name)
            from lisatools.globalfit.communication.ranks import self_comm
            comm = self_comm()
            assert (comm.Get_rank(), comm.Get_size()) == (0, 1)
            from unittest import mock
            from lisatools.globalfit.stock.base import StockGlobalFit
            binaries = erebor.all_sources()
            for other in ("emri", "gb", "vgb"):
                binaries.remove_branch(other)
            with mock.patch.object(StockGlobalFit, "build_general"):
                for fit, extra in ((erebor.gb_no_fg(), "[gb]"), (erebor.vgb(), "[gb]"),
                                   (binaries, "[mbhb]"), (erebor.all_sources(), "gpu_backend")):
                    try:
                        fit.build_general()
                    except ImportError as exc:
                        assert extra in str(exc), exc
                    else:
                        raise AssertionError(extra)
                erebor.noise_only().build_general()
            try:
                erebor.blank().run()
            except ImportError as exc:
                assert "fit.sample" in str(exc), exc
            else:
                raise AssertionError("run() without mpi4py")
        """, before=BLOCK.format(packages=blocked))

    def test_the_error_names_the_extra(self):
        blocked = ("bbhx", "gbgpu", "astropy", "cudakima")
        run_child("""
            from lisatools.globalfit.stock import erebor
            from lisatools.response.directresponse import ecliptic_to_icrs
            from lisatools.sources.bbh import BBHSNRWaveform
            from lisatools.sources.gb import GBAETWaveform
            for call, extra in ((BBHSNRWaveform, "mbhb"), (GBAETWaveform, "gb"),
                                (lambda: erebor.SSB_to_LISA, "mbhb"),
                                (lambda: ecliptic_to_icrs(0.1, 0.2), "globalfit")):
                try:
                    call()
                except ImportError as exc:
                    assert f"lisaanalysistools[{extra}]" in str(exc), exc
                else:
                    raise AssertionError(extra)
        """, before=BLOCK.format(packages=blocked))


class LazyMovesTest(unittest.TestCase):
    def test_every_name_can_be_imported_and_pickled(self):
        import pickle

        from lisatools.globalfit import moves

        self.assertTrue(set(moves.__all__) <= set(dir(moves)))
        for name in moves.__all__:
            cls = getattr(moves, name)
            self.assertIs(pickle.loads(pickle.dumps(cls)), cls)
        for name in ("addremovemove", "gb", "psdmove"):
            self.assertEqual(getattr(moves, name).__name__, f"lisatools.globalfit.moves.{name}")
        with self.assertRaises(AttributeError):
            moves.no_such_move
        with self.assertRaises(ImportError):
            from lisatools.globalfit.moves import no_such_move  # noqa: F401

    def test_the_reason_of_a_failure_is_shown(self):
        # as when a file copy.py lies beside the user's script
        run_child("""
            import importlib
            from lisatools.globalfit import moves
            def fails(name, package=None):
                raise AttributeError("module 'copy' has no attribute 'deepcopy'")
            importlib.import_module = fails
            try:
                from lisatools.globalfit.moves import MBHSpecialMove
            except ImportError as error:
                assert "mbhspecialmove could not be loaded: module 'copy' has no" in str(error), error
            else:
                raise AssertionError("no error")
        """)

    def test_one_move_does_not_load_the_others(self):
        run_child("""
            from lisatools.globalfit import moves
            assert "lisatools.globalfit.moves.mbhspecialmove" not in sys.modules
            moves.MBHSpecialMove
            assert "lisatools.globalfit.moves.mbhspecialmove" in sys.modules
        """)


if __name__ == "__main__":
    unittest.main()

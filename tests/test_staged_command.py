"""The staged run as a package: its command, the old script, and what an import does."""

import importlib.util
import os
import pathlib
import pickle
import re
import subprocess
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "fstat_proposal" / "run_combined_staged.py"
#: Taken from the store of the previous run by the launcher; any value does here.
PIN = {"PSD_START_PARAMS": "1.5e-11,3e-15"}


def run(*arguments, **settings):
    """A new Python with only these settings. Returns the finished process."""
    env = {name: os.environ[name] for name in ("PATH", "HOME", "PYTHONPATH") if name in os.environ}
    return subprocess.run([sys.executable, "-W", "ignore", *map(str, arguments)], text=True,
                          capture_output=True, cwd=ROOT, env={**env, "MPLBACKEND": "Agg", **settings}, timeout=600)


def output(*arguments, **settings):
    done = run(*arguments, **settings)
    if done.returncode:
        raise AssertionError(done.stderr[-3000:])
    return done.stdout


class ImportTest(unittest.TestCase):
    def test_it_is_light_and_leaves_the_environment_alone(self):
        output("-c", """if True:
            import os, sys
            import lisatools.globalfit                       # not ours: eryn, numpy, ...
            before, environ = set(sys.modules), dict(os.environ)
            import lisatools.globalfit.staged.command
            assert dict(os.environ) == environ
            new = {name.split(".")[0] for name in set(sys.modules) - before}
            assert not new & {"mpi4py", "cupy", "bbhx", "gbgpu", "few", "mojito"}, new
            for name in ("mpi4py", "cupy", "bbhx", "gbgpu", "lisatools.globalfit.stock.erebor"):
                assert name not in sys.modules, name
        """)

    def test_the_defaults_of_the_run_come_before_those_of_the_stock_fits(self):
        code = """if True:
            import logging, sys
            logging.basicConfig(stream=sys.stdout, format="%(message)s")
            {first}
            from lisatools.globalfit import staged
            print("mode", staged.build_fit().gb.mode)
        """
        right = output("-c", code.format(first=""), GB_ONLY="1")
        self.assertIn("mode search", right)
        self.assertNotIn("imported first", right)
        late = output("-c", code.format(first="import lisatools.globalfit.stock.erebor"), GB_ONLY="1")
        self.assertIn("seed_environment()", late)

    def test_the_moves_have_a_home_that_every_process_can_import(self):
        from lisatools.globalfit.staged.moves import FixedIterationStop, JointMaxLogLSearch

        for thing in (FixedIterationStop(3), JointMaxLogLSearch("both", ["psd_pe", "galfor_pe"], branch="psd")):
            again = pickle.loads(pickle.dumps(thing))
            self.assertEqual(type(again).__module__, "lisatools.globalfit.staged.moves")
            self.assertEqual(vars(again), vars(thing))


class ScriptTest(unittest.TestCase):
    def test_it_has_the_functions_of_the_package(self):
        from lisatools.globalfit.staged import compose, settings

        spec = importlib.util.spec_from_file_location("the_script", SCRIPT)
        script = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(script)
        self.assertIs(script.build_fit, compose.build_fit)
        self.assertIs(script._source_ids_from_env, settings._source_ids_from_env)
        with self.assertRaisesRegex(AttributeError, "no_such_name"):
            script.no_such_name

    def test_niter_wins_over_the_smoke_default(self):
        for start in ([SCRIPT], ["-m", "lisatools.globalfit.staged"]):
            text = output(*start, "--print-recipe", GB_ONLY="1", COMBINED_SMOKE="1", NITER="7")
            self.assertIn("NUM_ITERATIONS=7 ", text)


if __name__ == "__main__":
    unittest.main()

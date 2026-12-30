"""The mid-iteration checkpoint is gone: what an old script or store still meets.

The last test builds and runs a small synthetic fit twice, so it needs RUN_GF_SMOKE=1.
"""

import glob
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import warnings
from unittest import mock

from lisatools.globalfit.run import warn_leftover_checkpoint
from lisatools.globalfit.stock import base, erebor

RUN_GF_SMOKE = os.environ.get("RUN_GF_SMOKE", "") not in ("", "0")


class RemovedKnobTest(unittest.TestCase):
    def test_a_set_knob_is_named_once(self):
        with mock.patch.dict(os.environ, {"MIDIT_CHECKPOINT": "1"}), \
                mock.patch.object(base, "_REMOVED_ENV_WARNED", set()), \
                warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            erebor.get_stock("gb_no_fg")
            erebor.get_stock("gb_no_fg")
        said = [str(w.message) for w in seen if "MIDIT_CHECKPOINT" in str(w.message)]
        self.assertEqual(len(said), 1, said)
        self.assertIn("has no effect", said[0])
        self.assertIn("last row of its store", said[0])

    def test_a_script_sees_it_with_the_default_filters(self):
        env = {**os.environ, "MIDIT_CHECKPOINT": "0"}
        env.pop("PYTHONWARNINGS", None)
        done = subprocess.run([sys.executable, "-c", "from lisatools.globalfit.stock import erebor"],
                              env=env, capture_output=True, text=True, timeout=300)
        self.assertEqual(done.returncode, 0, done.stderr[-2000:])
        self.assertEqual(done.stderr.count("MIDIT_CHECKPOINT='0' has no effect"), 1)

    def test_an_unset_knob_says_nothing(self):
        with mock.patch.dict(os.environ), warnings.catch_warnings(record=True) as seen:
            os.environ.pop("MIDIT_CHECKPOINT", None)
            warnings.simplefilter("always")
            base.warn_removed_env()
        self.assertEqual([w for w in seen if "MIDIT" in str(w.message)], [])


class LeftoverFileTest(unittest.TestCase):
    def test_a_leftover_file_is_named_and_kept(self):
        with tempfile.TemporaryDirectory() as folder:
            store = os.path.join(folder, "run_testing.h5")
            self.assertFalse(warn_leftover_checkpoint(store))
            leftover = os.path.join(folder, "run_testing_midit_checkpoint.pkl")
            with open(leftover, "wb") as fh:
                fh.write(b"not even a pickle")
            with self.assertLogs("lisatools.globalfit.run", "WARNING") as log:
                self.assertTrue(warn_leftover_checkpoint(store))
            self.assertEqual(len(log.output), 1)
            self.assertIn(leftover + " is ignored", log.output[0])
            self.assertTrue(os.path.exists(leftover))


def _keep(model, state):
    return state, None


@unittest.skipUnless(RUN_GF_SMOKE, "set RUN_GF_SMOKE=1 to build and run the small fit")
class ResumeBesideALeftoverTest(unittest.TestCase):
    def test_the_run_continues_from_its_store(self):
        from eryn.prior import uniform_dist

        from lisatools.globalfit.hdfbackend import GFHDFBackend

        folder = tempfile.mkdtemp(prefix="gf_leftover_")
        self.addCleanup(shutil.rmtree, folder, ignore_errors=True)

        def run():
            fit = erebor.blank(nwalkers=4, ntemps=2, file_store_dir=folder,
                               make_diagnostic_plots=False)
            fit.add_branch("line", ndim=2, moves=[_keep],
                           priors={0: uniform_dist(0.0, 1.0), 1: uniform_dist(0.0, 1.0)})
            for _ in fit.sample(iterations=2):
                pass

        run()
        store, = [f for f in glob.glob(os.path.join(folder, "*.h5")) if "backup" not in f]
        first = GFHDFBackend(store)
        self.assertEqual(int(first.iteration), 2)
        last = first.get_chain()["line"][-1]
        leftover = os.path.splitext(store)[0] + "_midit_checkpoint.pkl"
        with open(leftover, "wb") as fh:
            fh.write(b"written by an old version")
        run()
        second = GFHDFBackend(store)
        self.assertEqual(int(second.iteration), 4)
        # the move keeps every point, so the resumed rows repeat the stored one
        self.assertTrue((second.get_chain()["line"][2] == last).all())
        self.assertTrue(os.path.exists(leftover))


if __name__ == "__main__":
    unittest.main()

"""``scripts/postprocess_submission.py``: its arguments, the cards it makes visible, and what it asks of the library
in each of its two modes. CPU: the library pieces it calls are stand-ins."""

import importlib.util
import io
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def load_script():
    """The script as a module; it imports ``run_global`` from its own folder, as when it is run."""
    spec = importlib.util.spec_from_file_location("postprocess_submission_script", SCRIPTS / "postprocess_submission.py")
    module = importlib.util.module_from_spec(spec)
    with mock.patch.object(sys, "path", [str(SCRIPTS), *sys.path]):
        spec.loader.exec_module(module)
    return module


class CardsTest(unittest.TestCase):
    def setUp(self):
        self.script = load_script()

    def test_cards_are_read_from_the_command_line(self):
        cards = self.script._cards_from_argv
        self.assertEqual(cards(["x.py", "--config", "run", "--gpus", "5", "6", "--ess", "10"]), [5, 6])
        self.assertEqual(cards(["x.py", "--gpus", "7"]), [7])
        self.assertIsNone(cards(["x.py", "--config", "run"]))
        self.assertIsNone(cards(["x.py", "--gpus"]))

    def restricted(self, argv, parent=None, environ=None):
        self.said = io.StringIO()
        with mock.patch.object(self.script.sys, "argv", ["x.py", *argv]), mock.patch.dict(
            os.environ, environ or {}, clear=True
        ), mock.patch.object(self.script.multiprocessing, "parent_process", return_value=parent), mock.patch.object(
            self.script.sys, "stderr", self.said
        ):
            self.script._restrict_cards()
            return os.environ.get("CUDA_VISIBLE_DEVICES")

    def test_only_the_cards_asked_for_are_visible(self):
        self.assertEqual(self.restricted(["--gpus", "5", "6"]), "5,6")
        self.assertEqual(self.said.getvalue(), "")

    def test_gpus_wins_over_cards_already_restricted_and_says_so(self):
        self.assertEqual(self.restricted(["--gpus", "5"], environ={"CUDA_VISIBLE_DEVICES": "0,1"}), "5")
        self.assertIn("CUDA_VISIBLE_DEVICES=0,1", self.said.getvalue())

    def test_without_gpus_the_environment_is_left_alone(self):
        self.assertIsNone(self.restricted(["--config", "run"]))
        self.assertEqual(self.restricted(["--config", "run"], environ={"CUDA_VISIBLE_DEVICES": "3"}), "3")

    def test_spawned_children_keep_the_environment_they_inherit(self):
        self.assertIsNone(self.restricted(["--gpus", "5"], parent=object()))

    def test_overrides_renumber_the_visible_cards_and_drop_the_flow_card(self):
        args = self.script.make_parser().parse_args(["-c", "run", "--gpus", "5", "6"])
        self.assertEqual(self.script.config_overrides(args), {"compute": {"gpus": [0, 1], "flow_gpu": None}})

    def test_overrides_place_a_new_submission(self):
        args = self.script.make_parser().parse_args(["-c", "run", "--submission-dir", "results"])
        self.assertEqual(self.script.config_overrides(args), {"run": {"submission_dir": os.path.abspath("results")}})

    def test_no_override_by_default(self):
        self.assertEqual(self.script.config_overrides(self.script.make_parser().parse_args(["-c", "run"])), {})


class LikelihoodGapTest(unittest.TestCase):
    def test_rebuilt_minus_stored_for_the_walkers_built(self):
        script = load_script()
        acs = SimpleNamespace(likelihood=lambda complex=False: np.array([10.0, 21.0]))
        state = SimpleNamespace(log_like=np.array([[10.0, 20.0, 30.0], [0.0, 0.0, 0.0]]))  # (ntemps, nwalkers)
        np.testing.assert_array_equal(script.log_likelihood_gap(acs, state), [0.0, 1.0])


class _Recorder:
    """Stands in for the library pieces ``main`` calls, and records what it asks of them."""

    def __init__(self, submission_dir="/results", defer=("gb",), residual_walkers=None, gpus=None, stored=0.0, gap=0.0):
        self.calls = []
        self.gap = gap  # rebuilt minus stored log-likelihood, every walker
        self.cfg = SimpleNamespace(
            run=SimpleNamespace(
                submission_dir=submission_dir, defer_posteriors=list(defer), residual_walkers=residual_walkers
            ),
            sampler=SimpleNamespace(nwalkers=4),
            compute=SimpleNamespace(gpus=gpus),
        )
        self.curr = SimpleNamespace(
            engine_info=SimpleNamespace(branch_names=["gb", "mbh", "psd"], branch_backends={}, branch_states={}),
            general_info=SimpleNamespace(main_file_path="/runs/run_main.h5"),
        )
        self.state = SimpleNamespace(log_like=np.full((2, 4), stored))

    def load_run(self, path, overrides=None):
        self.calls.append(("load_run", path, overrides))
        return self.cfg

    def build_curr_info(self, cfg):
        self.calls.append(("build_curr_info",))
        return self.curr

    def backend(self, path, **kwargs):
        self.calls.append(("backend", path, kwargs.get("read_only", False)))
        return SimpleNamespace(get_last_sample=lambda: self.state)

    def build_acs(self, curr, state, rebuild_residuals=False, nwalkers=None):
        self.calls.append(("build_acs", rebuild_residuals, nwalkers))
        built = 4 if nwalkers is None else nwalkers
        return SimpleNamespace(likelihood=lambda complex=False: self.state.log_like[0, :built] + self.gap)

    def subtract_gb_branches(self, cfg, curr, acs, state):
        self.calls.append(("subtract_gb_branches",))

    def writer(self, curr=None, ess=None, run_metadata=None, residual_walkers=None):
        self.calls.append(("writer", ess, run_metadata is not None, residual_walkers))
        return SimpleNamespace(
            submission_folder="/results/new",
            write_submission=lambda acs, defer=None: self.calls.append(("write_submission", defer)),
            write_posteriors=lambda acs, branches=None: self.calls.append(("write_posteriors", branches)),
        )

    def named(self, name):
        return [call for call in self.calls if call[0] == name]


class MainTest(unittest.TestCase):
    def setUp(self):
        self.script = load_script()

    def run_main(self, recorder, *argv):
        from lisatools.globalfit import hdfbackend, postprocessing
        from lisatools.globalfit import run as run_module
        from lisatools.globalfit.stock.l2d import build_recipe, io, load_settings

        with mock.patch.object(io, "load_run", recorder.load_run), mock.patch.object(
            load_settings, "build_curr_info", recorder.build_curr_info
        ), mock.patch.object(hdfbackend, "GFHDFBackend", recorder.backend), mock.patch.object(
            run_module, "build_acs", recorder.build_acs
        ), mock.patch.object(
            build_recipe, "subtract_gb_branches", recorder.subtract_gb_branches
        ), mock.patch.object(
            postprocessing, "SubmissionWriter", recorder.writer
        ), mock.patch("builtins.print") as printed:
            try:
                return self.script.main(["--config", "run", *argv])
            finally:
                self.printed = "\n".join(str(call.args[0]) for call in printed.call_args_list if call.args)

    def test_a_new_submission_is_written_whole_with_the_run_s_branches_deferred(self):
        recorder = _Recorder()
        self.assertEqual(self.run_main(recorder), 0)
        self.assertEqual(
            [call[0] for call in recorder.calls],
            ["load_run", "build_curr_info", "backend", "build_acs", "subtract_gb_branches", "writer", "write_submission"],
        )
        # the file of a stopped run is all there is of it: nothing here may write to it
        self.assertEqual(recorder.named("backend"), [("backend", "/runs/run_main.h5", True)])
        self.assertEqual(recorder.named("build_acs"), [("build_acs", True, None)])
        self.assertEqual(recorder.named("writer"), [("writer", 20_000, False, None)])
        self.assertEqual(recorder.named("write_submission"), [("write_submission", ["gb"])])

    def test_residuals_that_reproduce_the_stored_likelihood_to_round_off_pass_quietly(self):
        self.run_main(_Recorder(stored=-1.7e9, gap=1e-6))  # as measured on the all-sources smoke run
        self.assertIn("Rebuilt minus stored log-likelihood", self.printed)
        self.assertNotIn("WARNING", self.printed)

    def test_one_source_left_in_the_residuals_is_flagged(self):
        # half the squared SNR of a source, whatever the size of the whole log-likelihood
        self.run_main(_Recorder(stored=-1.7e9, gap=-100.0))
        self.assertIn("WARNING: the rebuilt residuals do not reproduce", self.printed)

    def test_only_the_residual_walkers_are_built_and_saved(self):
        recorder = _Recorder()
        self.run_main(recorder, "--residual-walkers", "2")
        self.assertEqual(recorder.named("build_acs"), [("build_acs", True, 2)])
        self.assertEqual(recorder.named("writer"), [("writer", 20_000, False, 2)])

    def test_the_config_s_residual_walkers_are_the_default(self):
        recorder = _Recorder(residual_walkers=3)
        self.run_main(recorder)
        self.assertEqual(recorder.named("build_acs"), [("build_acs", True, 3)])

    def test_never_more_residual_walkers_than_the_run_has(self):
        recorder = _Recorder()
        self.run_main(recorder, "--residual-walkers", "10")
        self.assertEqual(recorder.named("build_acs"), [("build_acs", True, 4)])
        self.assertEqual(recorder.named("writer"), [("writer", 20_000, False, 4)])

    def test_every_walker_is_built_when_the_gb_posteriors_are_written(self):
        # the GB clustering picks the best of all the walkers; the residuals file still holds the ones asked for
        recorder = _Recorder(defer=())
        self.run_main(recorder, "--residual-walkers", "2")
        self.assertEqual(recorder.named("build_acs"), [("build_acs", True, None)])
        self.assertEqual(recorder.named("writer"), [("writer", 20_000, False, 2)])

    def test_the_cards_and_the_parent_folder_reach_the_config(self):
        recorder = _Recorder()
        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "5,6"}):
            self.run_main(recorder, "--gpus", "5", "6", "--submission-dir", "/scratch/out")
        self.assertEqual(
            recorder.named("load_run"),
            [("load_run", "run", {"compute": {"gpus": [0, 1], "flow_gpu": None}, "run": {"submission_dir": "/scratch/out"}})],
        )

    def test_a_new_submission_needs_a_parent_folder(self):
        recorder = _Recorder(submission_dir=None)
        with self.assertRaisesRegex(SystemExit, "submission-dir"):
            self.run_main(recorder)
        self.assertEqual(recorder.named("build_curr_info"), [])  # stopped before anything is built or written

    def test_a_submission_folder_that_does_not_match_its_metadata_is_refused(self):
        import json
        import tempfile

        with tempfile.TemporaryDirectory() as folder:
            with open(os.path.join(folder, "global_metadata.json"), "w") as f:
                json.dump({"global_fit_version": "test_v1", "submission_timestamp": "2026-01-01T000000"}, f)
            recorder = _Recorder()
            with self.assertRaisesRegex(SystemExit, "does not match its global_metadata.json"):
                self.run_main(recorder, "--submission", folder)
        self.assertEqual(recorder.named("build_curr_info"), [])

    def test_more_cards_than_walkers_built_is_refused(self):
        recorder = _Recorder(gpus=[0, 1, 2])
        with self.assertRaisesRegex(SystemExit, "fewer cards"):
            self.run_main(recorder, "--residual-walkers", "2")
        self.assertEqual(recorder.named("build_acs"), [])

    def refused(self, recorder, *argv):
        """The usage error ``main`` stops with."""
        stderr = io.StringIO()
        with mock.patch("sys.stderr", stderr), self.assertRaises(SystemExit):
            self.run_main(recorder, *argv)
        self.assertEqual(recorder.calls, [])  # before anything is loaded
        return stderr.getvalue()

    def test_gpus_that_were_not_made_visible_are_refused(self):
        # e.g. `--gpus=5`, or main() called from Python: the cards are restricted when the script starts
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertIn("--gpus was not applied", self.refused(_Recorder(), "--gpus", "5"))

    def test_arguments_of_the_other_mode_are_refused(self):
        self.assertIn("--branches needs --submission", self.refused(_Recorder(), "--branches", "gb"))
        for argv in (
            ["--submission", "/results/old", "--residual-walkers", "2"],
            ["--submission", "/results/old", "--submission-dir", "/scratch/out"],
        ):
            with self.subTest(argv=argv):
                self.assertIn("are for a new submission", self.refused(_Recorder(), *argv))


if __name__ == "__main__":
    unittest.main()

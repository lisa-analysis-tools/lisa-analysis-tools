"""The one switch for the timers: where it comes from, what it adds, and that it changes no result."""

import contextlib
import copy
import io
import os
import pickle
import shutil
import tempfile
import unittest
import warnings
from unittest import mock

import gpubackendtools.stagetimer
import h5py
import numpy as np

import lisatools
from lisatools.globalfit import store as store_module
from lisatools.globalfit.moves.gbspecialstretch import _ProposeTimer
from lisatools.globalfit.moves.globalfitmove import GFCombineMove
from lisatools.globalfit.run_record import copy_for_sharing
from lisatools.globalfit.store import NotInStore
from lisatools.globalfit.store_record import read_seconds, write_seconds
from lisatools.utils import stagetimer
from tests import _stores, test_open_store

NAMES = ("GF_STAGE_TIMING", "GF_MOVE_TIMING", "GF_MOVE_TIMING_SYNC", "GB_PROP_TIMING_SYNC",
         "MBHTDIONFLY_TIMING")


@contextlib.contextmanager
def environment(**values):
    """Only these settings of the timers."""
    with mock.patch.dict(os.environ):
        for name in NAMES:
            os.environ.pop(name, None)
        os.environ.update(values)
        yield


class TimerCase(unittest.TestCase):
    def setUp(self):
        self.addCleanup(stagetimer.set_mode, stagetimer.get_mode())
        self.addCleanup(stagetimer.set_devices, None)
        self.addCleanup(stagetimer.reset)
        stagetimer.reset()
        self.folder = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.folder)
        patch = mock.patch.object(store_module, "QUIET", 0.0)
        patch.start()
        self.addCleanup(patch.stop)


class EnvironmentTest(TimerCase):
    def test_the_earlier_names(self):
        for values, expected in (
            ({}, "off"),
            ({"GF_MOVE_TIMING": "0", "GF_MOVE_TIMING_SYNC": "0", "GB_PROP_TIMING_SYNC": "0",
              "MBHTDIONFLY_TIMING": "0"}, "off"),
            ({"GF_MOVE_TIMING": "1", "GF_MOVE_TIMING_SYNC": "0"}, "on"),
            ({"GF_MOVE_TIMING": "1", "GF_MOVE_TIMING_SYNC": "1"}, "exact"),
            ({"GF_MOVE_TIMING_SYNC": "1"}, "off"),          # it did nothing alone
            ({"GB_PROP_TIMING_SYNC": "1"}, "exact"),
            ({"GF_MOVE_TIMING": "1", "GB_PROP_TIMING_SYNC": "all"}, "exact"),
            ({"MBHTDIONFLY_TIMING": "1"}, "exact"),
        ):
            with self.subTest(values), environment(**values), \
                    warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                self.assertEqual(stagetimer.mode_from_environment(), expected)
                self.assertEqual([w.category for w in caught],
                                 [DeprecationWarning] if expected != "off" else [])
                if caught:
                    self.assertIn(f"use GF_STAGE_TIMING={expected}", str(caught[0].message))

    def test_the_new_name_wins(self):
        with environment(GF_STAGE_TIMING=" Off ", GF_MOVE_TIMING="1"), warnings.catch_warnings():
            warnings.simplefilter("error")
            self.assertEqual(stagetimer.mode_from_environment(), "off")
        with environment(GF_STAGE_TIMING="exact"):
            self.assertEqual(stagetimer.mode_from_environment(), "exact")
        with environment(GF_STAGE_TIMING="1"), self.assertRaisesRegex(ValueError, "off, on, exact"):
            stagetimer.mode_from_environment()

    def test_the_names_of_the_first_version(self):
        stagetimer.set_mode("on")
        stagetimer.record("a", 2.0)
        self.assertIn("+ a", stagetimer.report_timing(reset=True))
        self.assertEqual(stagetimer.summary(), {})

    def test_what_bbhx_imports(self):
        """The signal of a black hole binary on the fly (``USE_TDIONFLY=1``) needs it to start."""
        from lisatools.utils.stagetimer import TIMER_COUNTS, TIMERS, TIMING, report_timing, stage

        self.assertFalse(TIMING)
        stagetimer.set_mode("on")
        with stage("1_wave_gen_amp_phase", np):
            pass
        self.assertIn("1_wave_gen_amp_phase", report_timing(reset=True))
        self.assertEqual((TIMERS, TIMER_COUNTS), ({}, {}))


class RunTest(TimerCase):
    """The short fit of the store's tests: the noise, the foreground and a sine wave."""

    N, DT, line = 64 * 64, 5.0, test_open_store.ARunTest.__dict__["line"]
    make_fit, breathing = test_open_store.ARunTest.make_fit, test_open_store.ARunTest.breathing

    def run_it(self, iterations=2, **general):
        """Run the fit in :attr:`folder`; what it printed, and its store. Always the same draws."""
        out = io.StringIO()
        np.random.seed(20)
        with contextlib.redirect_stdout(out):
            fit = self.make_fit(**general)
            fit.build()
            for _ in fit.sample(iterations=iterations):
                pass
        path = fit.general_info.main_file_path
        return out.getvalue(), path, lisatools.open_store(path)

    def test_the_results_do_not_depend_on_it(self):
        whole, stores = tempfile.mkdtemp(dir=self.folder), {}
        waits = {}
        for mode in stagetimer.MODES:
            self.folder = os.path.join(whole, mode)
            stagetimer.reset()
            with environment(GF_STAGE_TIMING=mode), \
                    mock.patch.object(gpubackendtools.stagetimer, "wait") as wait:
                text, path, run = self.run_it()
            waits[mode], stores[mode] = wait.call_count, _stores.everything(path)
            self.assertEqual("[GF_TIMING]" in text, mode != "off")
            found = stagetimer.summary()
            if mode == "off":
                self.assertEqual(found, {})
                with self.assertRaisesRegex(NotInStore, "general.stage_timing"):
                    run.seconds_per_operator()
                continue

            # recipe stage / move / part of the proposal, and the levels add up
            stages = [path for path in found if "/" not in path]
            self.assertTrue(stages)
            moves = {path for path in found if path.count("/") == 1}
            self.assertIn("sample", {path.split("/")[-1] for path in found if path.count("/") == 2})
            for parent, (seconds, _) in found.items():
                inside = sum(s for path, (s, _) in found.items()
                             if path.rpartition("/")[0] == parent and "/+" not in path)
                self.assertLessEqual(inside, seconds)
            stage_seconds = sum(found[path][0] for path in stages)
            self.assertGreater(sum(found[path][0] for path in moves), 0.9 * stage_seconds)

            # the store has the same seconds as the table and as the log
            table = run.seconds_per_operator()
            self.assertEqual(list(table.index), [0, 1])
            self.assertEqual({f"{stages[0]}/{name}" for name in table}, moves)
            for name in table:
                self.assertAlmostEqual(table[name].sum(), found[f"{stages[0]}/{name}"][0], places=4)
                self.assertIn(f"move={name} it=2 wall_s={table[name][1]:.4f} ", text)
            self.assertEqual(run.record("sessions/000")["stage_timing"], mode)
        self.assertEqual((waits["off"], waits["on"]), (0, 0))
        self.assertGreater(waits["exact"], 10)
        self.assertEqual(stores["off"], stores["on"])
        self.assertEqual(stores["off"], stores["exact"])

    def test_the_setting_wins_over_the_environment_and_a_script(self):
        stagetimer.set_mode("exact")
        with environment():
            fit = self.make_fit()
            fit.build()
            with mock.patch.object(stagetimer, "set_devices") as devices:
                for _ in fit.sample(iterations=1):
                    self.assertEqual(stagetimer.get_mode(), "off")
            devices.assert_called_once_with(fit.general_info.gpus)
        with environment(GF_MOVE_TIMING="1"):
            self.assertIn("[GF_TIMING]", self.run_it(iterations=1)[0])
            self.assertNotIn("[GF_TIMING]", self.run_it(iterations=1, stage_timing="off")[0])

    def test_a_run_that_stops_to_measure(self):
        with environment():
            self.run_it(stage_timing="on")
            _, path, run = self.run_it(iterations=1)
            self.assertTrue(run.seconds_per_operator().loc[[0, 1]].notna().all(axis=None))
            self.assertTrue(run.seconds_per_operator().loc[2].isna().all())

    def test_a_rank_that_only_saves(self):
        from lisatools.globalfit.communication.fakecomm import FakeWorld
        from lisatools.globalfit.communication.ranks import prepare_rank
        from lisatools.globalfit.run import GlobalFit
        from tests._orbits import small_orbits

        small_orbits()                                  # made once, before the threads start
        paths = set()

        def rank_body(rank, comm):
            fit = self.make_fit(stage_timing="on")
            fit.general.num_iterations = 2
            prepare_rank(fit, comm)
            fit.build()
            paths.add(fit.general_info.main_file_path)
            GlobalFit(fit, comm).run_global_fit()

        FakeWorld(3, timeout=120.0).run(rank_body)
        (path,) = paths
        table = lisatools.open_store(path).seconds_per_operator()
        self.assertEqual(table.shape[0], 2)
        self.assertTrue((table > 0).all(axis=None))


class CombineTest(TimerCase):
    """The times of a recipe stage, with moves that do nothing."""

    def test_the_moves_go_to_the_state_of_the_stage(self):
        class Move:
            def __init__(self, name):
                self.gf_move_name = name

            def propose(self, model, state):
                return state, np.ones((1, 2))

        class State:
            sub_states = None

        inner = GFCombineMove(moves=[Move("a"), Move("b")], share_temperature_control=False)
        inner.gf_move_name = "pair"
        for option in ({}, {"weighted_cycle": True}, {"random_choice": True}):
            stage = GFCombineMove(moves=[inner, Move("c")], share_temperature_control=False, **option)
            stage.gf_stage_name, stage.gf_is_stage_combine = "pe", True
            model = mock.Mock(random=np.random.RandomState(1))
            stagetimer.set_mode("on")
            stagetimer.reset()
            total = {"pair": 0.0, "c": 0.0}
            with self.subTest(option), contextlib.redirect_stdout(io.StringIO()):
                for _ in range(8):
                    state, _ = stage.propose(model, State())
                    for name, seconds in state.gf_seconds.items():
                        total[name] += seconds          # a move can run twice in one iteration
                found = stagetimer.summary()
                self.assertEqual(set(found), {"pe", "pe/pair", "pe/c", "pe/pair/a", "pe/pair/b"})
                for name, seconds in total.items():
                    self.assertAlmostEqual(seconds, found[f"pe/{name}"][0], places=12)
                stagetimer.set_mode("off")
                state, _ = stage.propose(model, state)
                self.assertIsNone(state.gf_seconds)

    def test_a_proposal_timer_can_be_sent_to_another_rank(self):
        stagetimer.set_mode("exact")
        timer = _ProposeTimer()
        with timer.span("run_proposal"):
            timer.count("cells", 3)
            new = pickle.loads(pickle.dumps(copy.deepcopy({"timer": timer})))["timer"]
        self.assertIsInstance(new, _ProposeTimer)
        self.assertEqual((new.stages, new.counts), ({}, {"cells": 3}))
        new.add("fstat_nm_h2d", 1.0)                    # inside run_proposal: not in "tracked"
        self.assertIn("tracked=0.000s", new.report(2.0))
        self.assertIn("tracked=1.000s", new.report(2.0, top=("fstat_nm_h2d",)))


class SecondsTest(TimerCase):
    """The part of the store that grows with the rows."""

    def setUp(self):
        super().setUp()
        self.path = os.path.join(self.folder, "fit_testing.h5")

    def test_rows(self):
        with h5py.File(self.path, "w") as f:
            write_seconds(f, 0, None)
            self.assertEqual(list(f), [])               # nothing for a run without the switch
            self.assertEqual(read_seconds(f)[0], [])
            write_seconds(f, 1, {"a": 1.0, "b": 2.0})
            write_seconds(f, 3, {"c": 4.0, "a": 3.0})
            names, table = read_seconds(f)
            nan = np.nan
            self.assertEqual(names, ["a", "b", "c"])
            np.testing.assert_array_equal(
                table, [[nan] * 3, [1, 2, nan], [nan] * 3, [3, nan, 4]])
            write_seconds(f, 1, {"b": 5.0})             # a run that went back
            np.testing.assert_array_equal(read_seconds(f)[1], [[nan] * 3, [nan, 5, nan]])
            write_seconds(f, 3, {"c": 6.0})
            np.testing.assert_array_equal(read_seconds(f)[1][2:], [[nan] * 3, [nan, nan, 6]])
            write_seconds(f, 1, None)                   # one that went back and does not measure
            write_seconds(f, 2, None)
            np.testing.assert_array_equal(read_seconds(f)[1], [[nan] * 3])

    def test_a_store_with_fewer_or_more_rows(self):
        _stores.make_store(self.path, 3, ["psd"])
        run = lisatools.open_store(self.path)
        with h5py.File(self.path, "a") as f:
            write_seconds(f["global_fit"], 1, {"a": 1.0})
        self.assertEqual(run.seconds_per_operator().a.fillna(-1).tolist(), [-1, 1, -1])
        with h5py.File(self.path, "a") as f:
            write_seconds(f["global_fit"], 7, {"a": 8.0})
        self.assertEqual(run.seconds_per_operator().a.fillna(-1).tolist(), [-1, 1, -1])
        self.assertEqual(run.seconds_per_operator(thin=2).a.to_dict(), {1: 1.0})
        self.assertNotIn("seconds", run.record().index)

    def test_it_is_small_and_goes_into_a_shared_copy(self):
        _stores.make_store(self.path, 1, ["psd"])
        moves = {f"move_number_{i}": 1.0 + i for i in range(15)}
        before = os.path.getsize(self.path)
        for row in range(300):                          # as a run does it: open, save, close
            with h5py.File(self.path, "a") as f:
                write_seconds(f["global_fit"], row, {k: v + row * 1e-3 for k, v in moves.items()})
        self.assertLess(os.path.getsize(self.path) - before, 100 * 300 + 8000)
        target = os.path.join(self.folder, "copy.h5")
        copy_for_sharing(self.path, target)
        self.assertEqual(lisatools.open_store(target).seconds_per_operator().move_number_3[0], 4.0)


class ResponseTest(TimerCase):
    def test_the_stages_of_the_response(self):
        from lisatools.response.tdionfly import TDIonTheFly
        from tests._orbits import small_orbits

        with environment(MBHTDIONFLY_TIMING="1"), warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            stagetimer.set_mode(stagetimer.mode_from_environment())
        TDIonTheFly(0.1, 1, orbits=small_orbits(), force_backend="cpu")
        self.assertEqual(
            {name: calls for name, (_, calls) in stagetimer.summary().items()},
            {"3a_orbits_setter": 1, "3a_orbits_setter/3a1_get_configured_orbits": 1,
             "3a_orbits_setter/3a2_OrbitsWrap": 1, "3b_tdi_config_setter": 1})

    def test_jax_is_waited_for(self):
        if not lisatools.has_backend("jax"):
            self.skipTest("JAX is not installed")
        from gpubackendtools.gpubackendtools import Backend

        backend = lisatools.get_backend("jax")
        self.assertIsNot(type(backend).synchronize, Backend.synchronize)
        with mock.patch("jax.block_until_ready") as wait:
            stagetimer.wait()
        wait.assert_called_once()


if __name__ == "__main__":
    unittest.main()

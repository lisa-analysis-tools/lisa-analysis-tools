"""Prepare a run, change its residuals, then sample: fit.prepare() and run.sample()."""

import os
import tempfile
import unittest
from unittest import mock

import numpy as np

from lisatools.globalfit import FunctionMove
from lisatools.globalfit.hdfbackend import GFHDFBackend
from tests._line_fit import (
    PRIORS,
    TRUTH,
    add_to_data,
    blank_fit,
    in_domain,
    line_template,
    log_like_by_hand,
)

KNOWN = line_template(-20.0, 7.0)  # louder than the source of the fit, at another frequency
STEP = np.array([1e-2, 1.5e-3])

#: Last coordinates of make_fit(random_walk) after 30 iterations with the seed 11, computed on
#: 30 December 2026 with the code as it was before fit.prepare() existed.
CHAIN_BEFORE = np.array([[-21.490907946706336, 2.999405632792806],
                         [-21.497823507728295, 2.999865564720173],
                         [-21.498729904395574, 2.999638322577903],
                         [-21.494427888171007, 3.000278666977135]])
LOG_LIKE_BEFORE = np.array([-2.121014729507031, -0.112890137996102,
                            -0.427219336209806, -0.631140281046688])


def do_nothing(model, state):
    return state, None


def random_walk(model, state):
    """One Metropolis step per walker, with all the bookkeeping by hand: for ``residual="full"``."""
    coords = state.branches["line"].coords
    accepted = np.zeros(state.log_like.shape)
    for w in range(coords.shape[1]):
        r = model.analysis_container_arr[w]
        old = coords[0, w, 0].copy()
        new = old + STEP * model.random.randn(2)
        if not (-23 < new[0] < -20 and 2.5 < new[1] < 3.5):
            continue
        before = float(r.likelihood(complex=False))
        r.add_signal_to_data({"line": old})
        r.subtract_signal_from_data({"line": new})
        after = float(r.likelihood(complex=False))
        if np.log(model.random.rand()) < after - before:
            coords[0, w, 0] = new
            accepted[0, w] = 1
        else:
            r.add_signal_to_data({"line": new})
            r.subtract_signal_from_data({"line": old})
    return state, accepted


class PrepareAdjustLoopTest(unittest.TestCase):
    def setUp(self):
        self._dir = tempfile.TemporaryDirectory(prefix="gf_prepare_")
        self.addCleanup(self._dir.cleanup)
        np.random.seed(11)

    def make_fit(self, move, folder="run", known=False, scatter="1e-5"):
        fit = blank_fit(os.path.join(self._dir.name, folder))
        fit.add_branch("line", ndim=2, priors=PRIORS, signal_gen=line_template,
                       injection=TRUTH[None, :], moves=[FunctionMove(move, residual="full")])
        self.enterContext(mock.patch.dict(os.environ, LINE_START_FACTOR=scatter))
        fit.build()
        add_to_data(fit, line_template(*TRUTH), *([KNOWN] if known else []))
        return fit

    @staticmethod
    def remove_known(run):
        aca = run.model.analysis_container_arr
        template = KNOWN.transform(aca.settings)
        aca.add_signal_to_residual([template] * len(aca))

    @staticmethod
    def by_hand(fit, model, state, *removed):
        """Log-likelihood of every walker from the data, the coordinates and the noise."""
        data = fit.general_info.input_data_residual_array
        out = []
        for w, x in enumerate(state.branches["line"].coords[0, :, 0]):
            residual = data.arr - in_domain(line_template(*x), data.settings)
            for signal in removed:
                residual = residual - in_domain(signal, data.settings)
            out.append(log_like_by_hand(residual, model.analysis_container_arr[w].sens_mat))
        return np.array(out)

    # -- the change before the first iteration --------------------------------------

    def test_a_known_signal_is_gone_at_iteration_one(self):
        seen = []

        def look(model, state):
            seen.append(state.log_like[0].copy())
            return state, None

        fit = self.make_fit(look, known=True, scatter="3e-4")
        run = fit.prepare()
        with_known = self.by_hand(fit, run.model, run.state)
        np.testing.assert_allclose(run.state.log_like[0], with_known, rtol=1e-9)
        self.assertTrue(np.all(with_known < -1e4))

        self.remove_known(run)
        expected = self.by_hand(fit, run.model, run.state, KNOWN)
        self.assertEqual(len(np.unique(expected.round(6))), 4)  # four different walkers
        aca = run.model.analysis_container_arr
        for model, state in run.sample(iterations=1):
            self.assertIs(model, run.model)
            self.assertIs(state, run.state)
            self.assertIs(model.analysis_container_arr, aca)
            np.testing.assert_allclose(state.log_like[0], expected, rtol=1e-8)
        np.testing.assert_allclose(seen, [expected], rtol=1e-8)  # what the first move is given
        stored = GFHDFBackend(fit.general_info.main_file_path).get_last_sample()
        np.testing.assert_allclose(stored.log_like[0], expected, rtol=1e-8)

    def test_a_known_signal_stays_away_while_sampling(self):
        fit = self.make_fit(random_walk, known=True)
        run = fit.prepare()
        self.remove_known(run)
        for model, state in run.sample(iterations=20, store=False):
            pass
        np.testing.assert_allclose(state.log_like[0], self.by_hand(fit, model, state, KNOWN),
                                   rtol=1e-7)

    # -- what goes on as before -------------------------------------------------------

    def test_sample_gives_the_chain_of_before(self):
        fit = self.make_fit(random_walk)
        for model, state in fit.sample(iterations=30, store=False):
            pass
        self.assertIsNone(fit._runner)
        np.testing.assert_allclose(state.branches["line"].coords[0, :, 0], CHAIN_BEFORE, rtol=1e-9)
        np.testing.assert_allclose(state.log_like[0], LOG_LIKE_BEFORE, rtol=1e-6)

    def test_prepare_then_sample_gives_the_same_chain(self):
        run = self.make_fit(random_walk).prepare()
        for n in (10, 5, 15):  # a later call goes on where the last one stopped
            for model, state in run.sample(iterations=n, store=False):
                pass
        np.testing.assert_allclose(run.state.branches["line"].coords[0, :, 0], CHAIN_BEFORE,
                                   rtol=1e-9)

    def test_two_loops_fill_one_store(self):
        run = self.make_fit(random_walk).prepare()
        rows = [state.log_like[0].copy() for _ in range(2)
                for _, state in run.sample(iterations=3)]
        stored = GFHDFBackend(run.curr.general_info.main_file_path)
        self.assertEqual(stored.iteration, 6)
        np.testing.assert_allclose(stored.get_log_like()[:, 0], rows, rtol=1e-12)

    # -- a restart, a second time, several ranks ------------------------------------------

    def test_a_restart_rebuilds_the_residual_and_the_script_changes_it_again(self):
        fit = self.make_fit(random_walk, known=True)
        run = fit.prepare()
        self.remove_known(run)
        for _, last in run.sample(iterations=4):
            pass

        again = self.make_fit(random_walk, known=True).prepare()
        np.testing.assert_array_equal(again.state.branches["line"].coords[0],
                                      last.branches["line"].coords[0])
        self.assertTrue(np.all(again.state.log_like[0] < -1e4))  # the known signal is back
        self.remove_known(again)
        for _, state in again.sample(iterations=1):
            np.testing.assert_allclose(
                state.log_like[0],
                self.by_hand(again.curr, again.model, state, KNOWN), rtol=1e-7)
        self.assertEqual(again.run_backend.iteration, 5)

    def test_a_second_prepare_starts_again_and_closes_the_first(self):
        fit = self.make_fit(do_nothing, known=True)
        first = fit.prepare()
        self.remove_known(first)
        second = fit.prepare()
        self.assertTrue(np.all(second.state.log_like[0] < -1e4))
        self.assertIsNone(first.model)
        with self.assertRaisesRegex(RuntimeError, "replaced by a later run"):
            next(first.sample(iterations=1))

    def test_other_calls_do_not_drop_the_change(self):
        fit = self.make_fit(do_nothing)
        run = fit.prepare()
        for call in (lambda: next(fit.sample(iterations=1)), fit.run):
            with self.assertRaisesRegex(RuntimeError, "run.sample"):
                call()
        with self.assertRaisesRegex(RuntimeError, "Add branches before"):
            fit.add_branch("late", ndim=1, priors={0: PRIORS[0]}, moves=[do_nothing])
        self.assertEqual(len(list(run.sample(iterations=2, store=False))), 2)
        self.assertEqual(len(list(fit.sample(iterations=1, store=False))), 1)  # now it may
        with self.assertRaisesRegex(RuntimeError, "replaced by a later run"):
            next(run.sample(iterations=1))

    def test_a_move_added_after_prepare_runs(self):
        fit = self.make_fit(do_nothing)
        run = fit.prepare()
        calls = []
        fit.add_move(lambda model, state: calls.append(1), name="late", branch="line")
        self.assertEqual(len(list(run.sample(iterations=3, store=False))), 3)
        self.assertEqual(len(calls), 3)

    def test_reset_build_closes_the_run(self):
        fit = self.make_fit(do_nothing)
        run = fit.prepare()
        fit.reset_build()
        self.assertFalse(fit.built)
        with self.assertRaisesRegex(RuntimeError, "replaced by a later run"):
            next(run.sample(iterations=1))
        fit.add_branch("more", ndim=1, priors={0: PRIORS[0]}, moves=[random_walk])

    def test_several_ranks_are_refused(self):
        from lisatools.globalfit.communication.fakecomm import FakeWorld
        from lisatools.globalfit.run import GlobalFit

        fit = self.make_fit(do_nothing)
        with mock.patch("lisatools.globalfit.communication.ranks.world_size", return_value=4):
            with self.assertRaisesRegex(RuntimeError, r"fit\.run\(\)"):
                fit.prepare()
            fit.prepare(comm=FakeWorld(1).comm(0))  # this rank alone, on purpose
            # each rank would run a fit of its own, and all write into one file
            other = self.make_fit(do_nothing, folder="other")
            with self.assertRaisesRegex(RuntimeError, r"fit\.sample\(\) works in one.*fit\.run\(\)"):
                other.sample(iterations=1)
            self.assertFalse(os.path.exists(other.general_info.main_file_path))
            self.assertEqual(len(list(other.sample(iterations=1, comm=FakeWorld(1).comm(0)))), 1)
        with self.assertRaisesRegex(RuntimeError, r"fit\.run\(\)"):
            fit.prepare(comm=FakeWorld(2).comm(0))
        run = GlobalFit(fit)
        run.comm = FakeWorld(2).comm(0)
        for call in (run.prepare, lambda: next(run.sample())):
            with self.assertRaisesRegex(RuntimeError, "single-process"):
                call()


if __name__ == "__main__":
    unittest.main()

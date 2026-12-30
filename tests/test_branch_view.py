"""The view of one branch: the residual always matches the parameters."""

import tempfile
import unittest
from types import SimpleNamespace

import numpy as np
from eryn.priors import UniformDistribution

from lisatools.globalfit import branch_view
from lisatools.globalfit.hdfbackend import ModuleSubBackend
from lisatools.globalfit.state import MBHState, ModuleSubState
from lisatools.utils.exceptions import WaveformDomainError
from tests._line_fit import (
    PRIORS,
    TRUTH,
    add_to_data,
    blank_fit,
    in_domain,
    line_template,
    log_like_by_hand,
)

OTHER = np.array([[-21.0, 7.0], [-21.2, 9.0]])


def do_nothing(model, state):
    return state, None


def line_or_error(log10_amp, f_mhz):
    if f_mhz > 3.4:
        raise WaveformDomainError("outside the model")
    if f_mhz < 2.6:
        raise RuntimeError("defect in the template function")
    return line_template(log10_amp, f_mhz)


class BranchViewTest(unittest.TestCase):
    """Three branches: "line" (one source), "pair" (none to two sources), "warm" (a ladder)."""

    def setUp(self):
        self._dir = tempfile.TemporaryDirectory(prefix="gf_view_")
        self.addCleanup(self._dir.cleanup)
        np.random.seed(3)
        fit = self.fit = blank_fit(self._dir.name, nwalkers=3)
        wide = {0: UniformDistribution(-23.0, -20.0), 1: UniformDistribution(6.0, 10.0)}
        fit.add_branch("line", ndim=2, priors=PRIORS, signal_gen=line_or_error,
                       injection=TRUTH[None, :], moves=[do_nothing])
        fit.add_branch("pair", ndim=2, nleaves_max=2, nleaves_min=0, priors=wide,
                       signal_gen=line_template, moves=[lambda model, state: None])
        fit.add_branch("warm", ndim=2, priors=wide, signal_gen=line_template, ntemps=3,
                       sub_state=ModuleSubState, sub_backend=ModuleSubBackend)
        fit.add_branch("silent", ndim=1, priors={0: UniformDistribution(0.0, 1.0)})
        for name in ("warm", "silent"):
            fit.add_move(do_nothing, name=name, branch=name)
        fit.build()
        self.data = add_to_data(fit, line_template(*TRUTH), *[line_template(*p) for p in OTHER])
        self.run_ = fit.prepare()
        self.model, self.state = self.run_.model, self.run_.state
        self.random = np.random.RandomState(1)

    def view(self, name="line"):
        return branch_view(self.model, self.state, name)

    def residual_by_hand(self, w, skip=()):
        """The data minus the templates of all branches, rebuilt from the state."""
        out = self.data.arr.copy()
        for name in ("line", "pair", "warm"):
            branch = self.state.branches[name]
            for x in branch.coords[0, w][branch.inds[0, w]]:
                if name not in skip:
                    out -= in_domain(line_template(*x), self.data.settings)
        return out

    def check_residuals(self):
        for w in range(3):
            live = self.model.analysis_container_arr[w].data.arr
            np.testing.assert_allclose(live, self.residual_by_hand(w), rtol=0,
                                       atol=1e-12 * np.abs(self.data.arr).max())
        self.state.sub_states["warm"].check_cold_row(self.state, "warm")

    # -- the residual matches the parameters ---------------------------------------------

    def test_after_commits_rejections_and_errors(self):
        self.check_residuals()
        done = {"commit": 0, "reject": 0, "error": 0}
        for step in range(120):
            name = ("line", "pair", "warm")[self.random.randint(3)]
            view, w = self.view(name), self.random.randint(3)
            n = self.random.randint(3) if name == "pair" else 1
            low, high = ([-22, 2.7], [-21, 3.3]) if name == "line" else ([-22, 6], [-21, 10])
            new = self.random.uniform(low, high, size=(n, 2))
            what = ("commit", "reject", "error")[self.random.randint(3)]
            done[what] += 1
            inside = self.random.randint(2)  # commit inside or after the with block
            try:
                with view.conditional_residual(w):
                    view.log_like(w, new)
                    if what == "error":
                        raise KeyError("the user's code")
                    if what == "commit" and inside:
                        view.commit(w, new)
                        view.log_like(w, new)
                if what == "commit" and not inside:
                    view.commit(w, new)
            except KeyError:
                self.assertEqual(what, "error")
            if what == "commit":
                np.testing.assert_array_equal(view.coords(w), new)
            self.check_residuals()
        self.assertTrue(min(done.values()) > 25, done)

    def test_inside_the_block_only_this_branch_is_missing(self):
        self.view("pair").commit(1, OTHER)
        for name in ("line", "pair", "warm"):
            with self.view(name).conditional_residual(1) as residual:
                np.testing.assert_allclose(residual.arr, self.residual_by_hand(1, skip=(name,)),
                                           atol=1e-12 * np.abs(self.data.arr).max())
                self.assertIs(residual, self.model.analysis_container_arr[1].data)

    def test_a_copy_is_the_users_own(self):
        expected = self.residual_by_hand(0, skip=("line",))
        with self.view().conditional_residual(0, copy=True) as residual:
            np.testing.assert_allclose(residual.arr, expected, atol=1e-12 * np.abs(expected).max())
            residual.arr[:] = 7.0
            self.check_residuals()  # the live one is closed already
        self.check_residuals()

    def test_a_template_that_fails_changes_nothing(self):
        view, before = self.view(), self.view().coords(0)
        with self.assertRaisesRegex(RuntimeError, "defect"):
            view.commit(0, [-21.5, 2.55])
        with self.assertRaisesRegex(RuntimeError, "defect"):
            view.log_like(0, [-21.5, 2.55])
        for wrong in ([1.0, 2.0, 3.0], [TRUTH, TRUTH], 1.0):
            with self.assertRaisesRegex(ValueError, "at most 1 source"):
                view.commit(0, wrong)
        np.testing.assert_array_equal(view.coords(0), before)
        self.check_residuals()

    # -- the numbers ---------------------------------------------------------------------

    def test_log_like_is_what_the_run_stores_after_a_commit(self):
        view, new = self.view(), np.array([-21.52, 3.001])
        expected = view.log_like(2, new)
        with view.conditional_residual(2):
            self.assertEqual(view.log_like(2, [-21.5, 3.45]), -np.inf)  # WaveformDomainError
            self.assertAlmostEqual(view.log_like(2, new), expected, delta=1e-9 * abs(expected))
        view.commit(2, new)
        self.assertAlmostEqual(log_like_by_hand(self.residual_by_hand(2), view.noise(2)), expected,
                               delta=1e-9 * abs(expected))
        for _, state in self.run_.sample(iterations=1, store=False):
            self.assertAlmostEqual(state.log_like[0, 2], expected, delta=1e-9 * abs(expected))
            np.testing.assert_array_equal(state.branches["line"].coords[0, 2, 0], new)

    def test_what_commit_writes(self):
        warm, sub = self.state.branches["warm"], self.state.sub_states["warm"]
        hot = sub.coords[1:].copy()
        self.view("warm").commit(1, [-21.3, 8.0])
        np.testing.assert_array_equal(warm.coords[0, 1, 0], [-21.3, 8.0])
        np.testing.assert_array_equal(sub.coords[0, 1, 0], [-21.3, 8.0])
        np.testing.assert_array_equal(sub.coords[1:], hot)

        pair, view = self.state.branches["pair"], self.view("pair")
        self.assertEqual(view.coords(0).shape, (0, 2))
        view.commit(0, OTHER)
        self.assertEqual(pair.inds[0].tolist(), [[True, True], [False, False], [False, False]])
        view.commit(0, [])
        self.assertFalse(pair.inds.any())
        pair.coords[0, 0, 1], pair.inds[0, 0, 1] = OTHER[1], True  # only the second slot in use
        self.view("pair").commit(0, OTHER[0])
        self.assertEqual(pair.inds[0, 0].tolist(), [False, True])

    # -- the branches it refuses ------------------------------------------------------------

    def test_refusals(self):
        with self.assertRaisesRegex(KeyError, "line"):
            self.view("nothing")
        with self.assertRaisesRegex(ValueError, "no signal_gen"):
            self.view("silent")
        self.state.sub_states["line"] = MBHState(None)
        with self.assertRaisesRegex(ValueError, "MBHState"):
            self.view("line")
        self.state.sub_states["line"] = None
        part = SimpleNamespace(analysis_container_arr=self.model.analysis_container_arr[:2])
        with self.assertRaisesRegex(RuntimeError, "2 of 3 walkers"):
            branch_view(part, self.state, "line")


if __name__ == "__main__":
    unittest.main()

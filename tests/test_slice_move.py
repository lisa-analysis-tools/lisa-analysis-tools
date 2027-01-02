"""The move of a branch that was added without one: does it sample the right distribution?

The statistical checks compare a mean with its exact value in units of the Monte Carlo error,
which is measured on the chain itself: the average over the walkers is taken for every
iteration, the iterations are cut into 30 blocks that are much longer than the correlation
time (up to 12 iterations here), and the spread of the 30 block means gives the error of their
mean. The ratio then follows Student's t distribution with 29 degrees of freedom, which
exceeds 7 with a probability of 1e-7. So the criterion holds for any seed, and a chain that is
longer tests more sharply.
"""

import copy
import os
import pickle
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np
from eryn.priors import Normal, ProbDistContainer, UniformDistribution
from scipy import stats

from lisatools.domains import WDMSignal
from lisatools.globalfit import MoveBuildContext, branch_view
from lisatools.globalfit.communication.ranks import self_comm
from lisatools.globalfit.hdfbackend import GFHDFBackend, ModuleSubBackend
from lisatools.globalfit.moves import SliceMove
from lisatools.globalfit.state import GFState, ModuleSubState
from tests._line_fit import PRIORS, TRUTH, add_to_data, blank_fit, in_domain, line_template

BLOCKS, LIMIT = 30, 7.0


def errors_off(values, exact):
    """How many Monte Carlo errors the mean of ``values[iteration, walker]`` is off."""
    series = values.mean(axis=1)
    blocks = np.array([block.mean() for block in np.array_split(series, BLOCKS)])
    return abs(blocks.mean() - exact) / (blocks.std(ddof=1) / np.sqrt(BLOCKS))


def check_moments(test, chain, mean, cov):
    """Every mean and every element of the covariance of ``chain[iteration, walker, parameter]``."""
    mean, cov = np.asarray(mean), np.asarray(cov)
    for i in range(len(mean)):
        test.assertLess(errors_off(chain[..., i], mean[i]), LIMIT, f"mean {i}")
        for j in range(i + 1):
            product = (chain[..., i] - mean[i]) * (chain[..., j] - mean[j])
            test.assertLess(errors_off(product, cov[i, j]), LIMIT, f"covariance {i}, {j}")


class Containers(list):
    """Stands in for the containers of a run. The residual is the list of sources taken out,
    and the log-likelihood any function of the sources: fast enough for long chains."""

    xp, gpus = np, None

    def __init__(self, nwalkers, log_like):
        super().__init__(
            SimpleNamespace(model_names=["mine"], data=np.zeros((0, 1)), log_like=log_like)
            for _ in range(nwalkers)
        )
        for c in self:
            c.build_template = lambda params: params["mine"]
            c.likelihood = lambda complex, c=c: c.log_like(c.data)

    def signal_operation(self, sign, templates, data_index):
        self[data_index[0]].data = templates[0] if sign < 0 else None


def sample(log_like, priors, nwalkers, iterations, nleaves=1, seed=0):
    """Chain ``[iteration, walker, source, parameter]`` of a SliceMove."""
    np.random.seed(seed)
    prior = ProbDistContainer(priors)
    state = GFState({"mine": prior.rvs(size=(1, nwalkers, nleaves))},
                    sub_state_bases={"mine": None})
    state.log_like = np.zeros((1, nwalkers))
    containers = Containers(nwalkers, log_like)
    for c, x in zip(containers, state.branches["mine"].coords[0]):
        c.data = x.copy()
    info = SimpleNamespace(signal_gen=log_like, nleaves_min=nleaves, nleaves_max=nleaves,
                           branch_state=None)
    curr = SimpleNamespace(source_info={"mine": info})
    move = SliceMove("mine")
    move.setup(MoveBuildContext(
        recipe=None, engine_info=None, curr=curr, acs=containers, priors={"mine": prior},
        state=state, stock_moves={}, ntemps=1, nwalkers=nwalkers))
    model = SimpleNamespace(analysis_container_arr=containers,
                            random=np.random.RandomState(seed + 1))
    chain = []
    for _ in range(iterations):
        state, accepted = move.fn(model, state)
        chain.append(state.branches["mine"].coords[0].copy())
    np.testing.assert_array_equal(accepted, np.ones((1, nwalkers)))
    return np.array(chain)


class DistributionTest(unittest.TestCase):
    def test_a_flat_likelihood_gives_the_prior(self):
        priors = {0: UniformDistribution(-3.0, 1.0), 1: Normal(5.0, 0.1),
                  2: UniformDistribution(0.0, 1e-3)}
        mean, cov = [-1.0, 5.0, 5e-4], np.diag([16 / 12, 0.01, 1e-6 / 12])
        for nwalkers, iterations in ((1, 3000), (4, 1500)):
            with self.subTest(nwalkers=nwalkers):
                chain = sample(lambda x: 0.0, priors, nwalkers, iterations)[:, :, 0]
                check_moments(self, chain, mean, cov)
                for i, (low, high) in {0: (-3.0, 1.0), 2: (0.0, 1e-3)}.items():
                    width = high - low
                    self.assertTrue(low <= chain[..., i].min() < low + 0.01 * width)
                    self.assertTrue(high - 0.01 * width < chain[..., i].max() <= high)

    def test_a_correlated_posterior_cut_by_the_prior(self):
        # a Gaussian with correlation 0.95 in two scales, 1000 times narrower than the prior,
        # and an independent parameter whose Gaussian is cut at one standard deviation
        scale = np.array([1e-3, 1e-1])
        cov = np.outer(scale, scale) * [[1.0, 0.95], [0.95, 1.0]]
        inverse = np.linalg.inv(cov)

        def log_like(x):
            y = x[0, :2] - [0.2, 30.0]
            return -0.5 * (y @ inverse @ y + x[0, 2] ** 2)

        priors = {0: UniformDistribution(0.0, 1.0), 1: UniformDistribution(-20.0, 80.0),
                  2: UniformDistribution(-1.0, 50.0)}
        chain = sample(log_like, priors, 4, 1700)[200:, :, 0]
        cut = stats.truncnorm(-1.0, 50.0)
        full = np.zeros((3, 3))
        full[:2, :2], full[2, 2] = cov, cut.var()
        check_moments(self, chain, [0.2, 30.0, cut.mean()], full)

    def test_two_sources(self):
        # the log-likelihood depends on the sum and on the difference of the two sources
        def log_like(x):
            return -0.5 * ((x[0, 0] + x[1, 0] - 1.0) ** 2 / 0.1**2 + (x[0, 0] - x[1, 0]) ** 2 / 0.4**2)

        chain = sample(log_like, {0: UniformDistribution(-10.0, 10.0)}, 4, 2600, nleaves=2)
        same, other = (0.1**2 + 0.4**2) / 4, (0.1**2 - 0.4**2) / 4
        check_moments(self, chain[200:, :, :, 0], [0.5, 0.5], [[same, other], [other, same]])


class InAFitTest(unittest.TestCase):
    def setUp(self):
        self._dir = tempfile.TemporaryDirectory(prefix="gf_slice_")
        self.addCleanup(self._dir.cleanup)
        np.random.seed(5)

    def test_a_linear_source_against_the_exact_posterior(self):
        """Data = noise + x0 * s0 + x1 * s1, with prior and likelihood of similar width."""
        fit = blank_fit(self._dir.name, include_noise=True)
        shapes = []

        def template(x0, x1):
            return WDMSignal(x0 * shapes[0] + x1 * shapes[1], shapes[2])

        prior_mean, prior_sigma = np.array([1.0, 2.0]), np.array([0.02, 0.03])
        fit.add_branch("mine", ndim=2, signal_gen=template,
                       priors={i: Normal(prior_mean[i], prior_sigma[i]) for i in range(2)})
        fit.build()
        data = fit.general_info.input_data_residual_array
        shapes += [in_domain(line_template(-21.5, 3.0), data.settings),
                   in_domain(line_template(-21.5, 3.02), data.settings), data.settings]
        data.add_signal(template(1.0, 2.0))

        run = fit.prepare()
        self.assertEqual(fit.recipe.move_names(), ["mine_slice"])
        inv_c = run.model.analysis_container_arr[0].sens_mat.invC
        weighted = np.einsum("niab,ijab->njab", np.array(shapes[:2]), inv_c)
        precision = np.einsum("niab,miab->nm", weighted, np.array(shapes[:2]))
        cov = np.linalg.inv(precision + np.diag(prior_sigma**-2.0))
        mean = cov @ (np.einsum("niab,iab->n", weighted, data.arr) + prior_mean / prior_sigma**2)
        self.assertGreater(abs(cov[0, 1]) / np.sqrt(cov[0, 0] * cov[1, 1]), 0.5)

        chain = []
        for model, state in run.sample(iterations=630, store=False):
            chain.append(state.branches["mine"].coords[0, :, 0].copy())
        check_moments(self, np.array(chain[30:]), mean, cov)

        # the numbers that a run stores
        x = state.branches["mine"].coords[0, :, 0]
        expected = stats.norm(prior_mean, prior_sigma).logpdf(x).sum(axis=-1)
        np.testing.assert_allclose(state.log_prior, [expected], rtol=1e-10)
        view = branch_view(model, state, "mine")
        np.testing.assert_allclose(state.log_like[0], [view.log_like(w, x[w]) for w in range(4)],
                                   rtol=1e-9)

    def line_fit(self, folder="run", **branch):
        fit = blank_fit(os.path.join(self._dir.name, folder))
        fit.add_branch("line", **{**dict(ndim=2, priors=PRIORS, signal_gen=line_template,
                                         injection=TRUTH[None, :]), **branch})
        fit.build()
        add_to_data(fit, line_template(*TRUTH))
        return fit

    def test_the_run_can_be_continued(self):
        for _ in self.line_fit().sample(iterations=3):
            pass
        fit = self.line_fit()
        fit.general_info.num_iterations = 2
        fit.run(comm=self_comm())
        stored = GFHDFBackend(fit.general_info.main_file_path)
        self.assertEqual(stored.iteration, 5)
        chain = stored.get_chain()["line"][:, 0, :, 0]
        self.assertEqual(len(np.unique(chain.reshape(-1, 2), axis=0)), 20)  # a new point each time
        self.assertTrue(np.all(stored.get_log_like()[-1] > -20))
        self.assertTrue(np.all(np.abs(chain[-1] - TRUTH) < [0.05, 0.01]))

    def test_only_a_branch_without_moves_gets_it(self):
        def my_move(model, state):
            return state, None

        own = self.line_fit("own", moves=[my_move])
        later = self.line_fit("later")
        later.add_move(my_move, branch="line")
        for fit in (own, later):
            fit.prepare()
            self.assertEqual(fit.recipe.move_names(), ["my_move"])
        with self.assertRaisesRegex(ValueError, "no operator targets"):
            self.line_fit("none", moves=[]).prepare()

        gone = self.line_fit("gone")
        gone.add_branch("more", ndim=1, priors={0: PRIORS[0]})
        gone.remove_branch("more")
        gone.reset_build()
        gone.prepare()
        self.assertEqual(gone.recipe.move_names(), ["line_slice"])
        gone.prepare()  # not a second one
        self.assertEqual(gone.recipe.move_names(), ["line_slice"])
        clone = pickle.loads(pickle.dumps(copy.deepcopy(gone)))
        self.assertEqual(clone.recipe.move_names(), ["line_slice"])

    def test_branches_it_cannot_sample(self):
        for why, branch in (
            ("no signal_gen", dict(signal_gen=None)),
            ("number of sources may change", dict(nleaves_max=3, nleaves_min=0, injection=None)),
            ("sub-state", dict(sub_state=ModuleSubState, sub_backend=ModuleSubBackend, ntemps=2)),
        ):
            with self.assertRaisesRegex(ValueError, f"{why}.*operators="):
                self.line_fit(why[:3], **branch).prepare()
        outside = self.line_fit("outside", injection=[[-19.0, 3.0]])
        with self.assertRaisesRegex(ValueError, "Start inside the prior"):
            next(outside.sample(iterations=1))

    def test_the_other_temperatures_stay(self):
        fit = self.line_fit("hot")
        fit.general.ntemps = 2  # the default of erebor.blank
        fit.build(force=True)
        add_to_data(fit, line_template(*TRUTH))
        run = fit.prepare()
        start = run.state.branches["line"].coords.copy()
        for _, state in run.sample(iterations=2):
            pass
        after = state.branches["line"].coords
        np.testing.assert_array_equal(after[1], start[1])
        self.assertTrue(np.all(np.any(after[0] != start[0], axis=-1)))


if __name__ == "__main__":
    unittest.main()

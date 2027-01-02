"""A block that knows one state, in a fit with several walkers: ``fit.add_block``.

The tests with blocks of enchilada need that package (``pip install enchilada``). With
``ENCHILADA_EXAMPLES`` set to the folder ``examples`` of its source distribution, the example blocks
that it publishes are used too.
"""

import contextlib
import importlib.util
import os
import sys
import tempfile
import threading
import unittest
import warnings

import h5py
import numpy as np

import lisatools
from lisatools.domains import TDSettings, TDSignal, WDMSettings, WDMSignal
from lisatools.globalfit import branch_view
from lisatools.globalfit.blocks import BlockState
from lisatools.globalfit.moves import BlockError, ExternalBlockOperator
from lisatools.globalfit.moves.externalblock import first_generator
from lisatools.globalfit.recipe import Recipe, Stage
from lisatools.globalfit.singlewalker import EnchiladaOrchestrator
from lisatools.globalfit.stock import erebor
from lisatools.globalfit.stock.erebor.injections import UserDataProcessor
from tests._single_walker_blocks import (
    FREQUENCY,
    PRIOR_WIDTH,
    SCALE,
    SHAPE,
    Sine,
    TheirSine,
    TheirWhite,
    White,
    make_data,
    sine,
    white,
)

HAS_ENCHILADA = importlib.util.find_spec("enchilada") is not None
DT, NF, NT, SEED = 10.0, 64, 64, 5
GRID = TDSettings(NF * NT, DT, force_backend="cpu")


def other_line(strength):
    """A source of lisatools beside the blocks: a sine wave at 9 mHz."""
    return TDSignal(strength * sine(0.009, NF * NT, DT, 0.0)[None], GRID)


class Uncopyable(Sine):
    """A lock cannot be copied, and neither can an object that wraps a C library."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.lock = threading.Lock()


class Stateless(Uncopyable):
    stateless = True


class FitTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name
        warnings.simplefilter("ignore")
        self.addCleanup(warnings.resetwarnings)

    def fit(self, *blocks, data=None, name="fit", nf=NF, dt=DT, t_start=0.0, **kwargs):
        """A fit to ``data`` with ``blocks``: ``(name, block)``, or with settings or keywords after them."""
        data = make_data() if data is None else data
        kwargs = {"nwalkers": 4, "min_freq": 0.0, "max_freq": None, "random_seed": SEED, **kwargs}
        fit = erebor.blank(
            ntemps=1, nf=nf, nt=data.shape[1] // nf, dt=dt, t_start=t_start, make_diagnostic_plots=False,
            file_store_dir=os.path.join(self.folder, name), data_processor_class=UserDataProcessor,
            processor_init_kwargs=dict(data=data, dt=dt, t_start=t_start, verbose=False), **kwargs)
        for name, block, *rest in blocks:
            options = rest.pop() if rest and "data_domain" in rest[-1] else {}
            fit.add_block(name, block, *rest, **options)
        return fit

    def add_line(self, fit, strengths=(0.3, 0.1, -0.1, -0.3)):
        """A second source, which is different in each walker and does not move."""
        from eryn.priors import UniformDistribution

        fit.add_branch("line", ndim=1, priors={0: UniformDistribution(-1.0, 1.0)}, signal_gen=other_line,
                       operators=[lambda model, state: (state, None)])
        run = fit.prepare()
        view = branch_view(run.model, run.state, "line")
        for w in view.walkers:
            view.commit(w, [strengths[w]])
        return run

    @staticmethod
    def rows(state, *names):
        """The parameters of all walkers, ``{name: (walkers, parameters)}``."""
        return {name: state.branches[name].coords[0, :, 0].copy() for name in names or state.branches}

    def chain(self, fit, n, **kwargs):
        """``{name: (first state and n iterations, walkers, parameters)}``."""
        run = fit.prepare()
        rows = [self.rows(run.state)]
        rows += [self.rows(state) for _, state in run.sample(n, **kwargs)]
        return {name: np.array([row[name] for row in rows]) for name in rows[0]}

    def assert_consistent(self, model, state, data, blocks, atol=1e-10):
        """Residual, noise and log-likelihood of every walker, from the parameters in the state alone."""
        grid, containers = WDMSettings(NF, NT, DT, force_backend="cpu"), model.analysis_container_arr
        # the buffers that compiled code reads
        inverses = containers.linear_psd_arr[0].reshape(len(containers), len(data), len(data), NF, NT)
        for w, container in enumerate(containers):
            left = data.copy()
            for name, frequency in blocks.items():
                left -= state.branches[name].coords[0, w, 0, 0] * sine(frequency, NF * NT, DT, 0.0)
            want = TDSignal(left, GRID).transform(grid).arr
            np.testing.assert_allclose(container.data.arr, want, atol=atol)
            variance = state.branches["noise"].coords[0, w, 0, 0]
            np.testing.assert_allclose(container.sens_mat.sens_mat, white(grid, len(data), variance).sens_mat)
            np.testing.assert_allclose(inverses[w][0, 0], 1 / (variance * DT))
            log_like = -0.5 * ((want**2).sum() / (variance * DT) + want.size * np.log(variance * DT))
            self.assertAlmostEqual(state.log_like[0, w] / log_like, 1.0, places=10)


# ----------------------------------------------------------------------
# The right numbers
# ----------------------------------------------------------------------


class WithStream:
    """A block in a ``Wheel``, with the random numbers that our fit gives it."""

    def __init__(self, block, name):
        self.block, self.name, self.role = block, name, block.role
        self.rng = first_generator(SEED, name, 0)

    def initial_sample(self, conditional_residual, covariance, *, rng):
        return self.block.initial_sample(conditional_residual, covariance, rng=self.rng)

    def sample(self, conditional_residual, covariance, current_block_state, *, rng):
        return self.block.sample(conditional_residual, covariance, current_block_state, rng=self.rng)

    def state_from_parameters(self, parameters, reference_data):
        return self.block.state_from_parameters(parameters, reference_data)


@unittest.skipUnless(HAS_ENCHILADA, "needs enchilada: pip install enchilada")
class SameNumbersAsTheWheelTest(FitTest):
    """One walker, and the same random numbers: the chain is that of the ``Wheel``."""

    N_CYCLES = 8

    def compare(self, observed, nf, blocks):
        """Run ``blocks()``, a list of ``(name, block, domain)``, in both."""
        from enchilada import Wheel

        with Wheel(observed, num_frequency_divisions=nf, output_path=os.path.join(self.folder, "wheel")) as wheel:
            for name, block, domain in blocks():
                wheel.add(WithStream(block, name), data_domain=domain)
            wheel.run(self.N_CYCLES)
            theirs = {name: [wheel.l2_data.chain(name, key) for key in wheel.ledger[name].parameters]
                      for name in wheel.ledger}
            residual = wheel.working_residual
        fit = self.fit(
            *((name, block, dict(data_domain=domain, channels=observed.channel_names)) for name, block, domain in blocks()),
            data=np.stack([observed.channel_data[ch] for ch in observed.channel_names]), nwalkers=1,
            dt=observed.dt, nf=nf, t_start=observed.t0)
        ours = self.chain(fit, self.N_CYCLES)
        self.assertEqual(set(ours), set(theirs))
        for name, parameters in theirs.items():
            for i, chain in enumerate(parameters):
                np.testing.assert_allclose(ours[name][:, 0, i], chain, rtol=1e-10, err_msg=name)
        live = fit._runner.model.analysis_container_arr[0].data.wdm_to_td()
        for i, ch in enumerate(observed.channel_names):
            np.testing.assert_allclose(live.arr[i], residual.channel_data[ch], atol=1e-10)

    @staticmethod
    def observed(nchannels):
        from enchilada import L1Data

        return L1Data(dict(zip("AET", make_data(nchannels))), sample_rate_hz=1 / DT, tdi_generation="2.0",
                      physical_observable="fractional_frequency")

    def test_signals_in_every_domain_with_noise(self):
        for domain in ("time", "frequency", "wdm"):
            with self.subTest(domain), tempfile.TemporaryDirectory() as self.folder:
                self.compare(self.observed(2), 32, lambda: [
                    ("noise", TheirWhite(), "time"), ("one", TheirSine("one"), domain),
                    ("two", TheirSine("two", 0.011), domain)])

    def test_a_signal_before_the_noise(self):
        self.compare(self.observed(1), 64, lambda: [
            ("one", TheirSine("one"), "time"), ("noise", TheirWhite(), "time")])

    @unittest.skipUnless(os.environ.get("ENCHILADA_EXAMPLES"), "set ENCHILADA_EXAMPLES")
    def test_the_published_examples(self):
        import enchilada

        sys.path.insert(0, os.environ["ENCHILADA_EXAMPLES"])
        self.addCleanup(sys.path.pop, 0)
        import frequency_block
        import noise_floor
        import toy_fit

        with self.subTest("toy_fit"), tempfile.TemporaryDirectory() as self.folder:
            self.compare(toy_fit.make_observed(), 64, lambda: [
                ("slow", toy_fit.SineBlock("slow", 0.004), "time"), ("fast", toy_fit.SineBlock("fast", 0.011), "time"),
                ("noise", toy_fit.WhiteNoiseBlock("noise"), "time")])
        observed = noise_floor.make_observed()
        with self.subTest("noise_floor"), tempfile.TemporaryDirectory() as self.folder:
            floor = noise_floor.white_noise(observed, 0.25)
            self.compare(observed, 32, lambda: [
                ("floor", enchilada.FixedNoiseBlock("floor", floor), "time"),
                ("excess", noise_floor.ExcessNoiseBlock("excess"), "time")])
        observed = frequency_block.make_observed()
        with self.subTest("frequency_block"), tempfile.TemporaryDirectory() as self.folder:
            noise = enchilada.Covariance.from_psd(enchilada.transform(observed, "frequency"), 2 / observed.fs)
            self.compare(observed, 64, lambda: [
                ("floor", enchilada.FixedNoiseBlock("floor", noise), "frequency"),
                ("sine", frequency_block.FrequencySineBlock("sine", 0.011), "frequency")])


class KnownPosteriorTest(FitTest):
    """Four walkers are four independent chains, and each has the right distribution."""

    def posterior(self, data):
        """Mean and width of the amplitude and of the variance, on a grid: the exact joint posterior."""
        x, wave = data[0], sine(FREQUENCY, data.size, DT, 0.0)
        a, v = np.linspace(0.35, 0.65, 400)[:, None], np.linspace(0.42, 0.56, 401)[None]
        power = x @ x - 2 * a * (x @ wave) + a**2 * (wave @ wave)
        log_p = (-0.5 * power / v - 0.5 * x.size * np.log(v) - 0.5 * a**2 / PRIOR_WIDTH**2
                 - (SHAPE + 1) * np.log(v) - SCALE / v)
        p = np.exp(log_p - log_p.max())
        p /= p.sum()
        out = {}
        for name, values in (("sine", a), ("noise", v)):
            mean = float((p * values).sum())
            out[name] = mean, float((p * (values - mean) ** 2).sum()) ** 0.5
        return out

    def check(self, chain, data, burn=5):
        for name, (mean, width) in self.posterior(data).items():
            samples = chain[name][burn:, :, 0]
            n, walkers = samples.shape
            self.assertEqual(walkers, 4)
            for w in range(walkers):
                with self.subTest(name=name, walker=w):
                    self.assertLess(abs(samples[:, w].mean() - mean), 4.5 * width / n**0.5)
                    self.assertLess(abs(samples[:, w].std() / width - 1), 4.5 / (2 * n) ** 0.5)
            off = np.corrcoef(samples.T)[np.triu_indices(walkers, 1)]
            with self.subTest("independent", name=name):
                self.assertLess(np.abs(off).max(), 4.5 / n**0.5)

    def test_signal_and_noise_together(self):
        data = make_data()
        self.check(self.chain(self.fit(("noise", White), ("sine", Sine), data=data), 500, store=False), data)

    @unittest.skipUnless(HAS_ENCHILADA, "needs enchilada: pip install enchilada")
    def test_the_same_with_blocks_of_enchilada(self):
        data = make_data()
        blocks = ("noise", TheirWhite), ("sine", TheirSine, {}, dict(data_domain="frequency"))
        self.check(self.chain(self.fit(*blocks, data=data), 250, store=False), data)

    def test_beside_a_source_of_lisatools(self):
        """The block sees the residual of its walker, without the other source and with its own."""
        seen = []

        class Spy(Sine):
            def sample(self, residual, noise, current, *, rng):
                seen.append((residual.arr.copy(), noise.sens_mat.copy(), dict(current.parameters)))
                return super().sample(residual, noise, current, rng=rng)

        data, strengths = make_data(), (0.3, 0.1, -0.1, -0.3)
        fit = self.fit(("noise", White), ("sine", Spy), data=data)
        run = self.add_line(fit, strengths)
        frequencies = {"sine": FREQUENCY, "line": 0.009}
        grid = WDMSettings(NF, NT, DT, force_backend="cpu")
        before = self.rows(run.state)
        for model, state in run.sample(3):
            self.assert_consistent(model, state, data, frequencies)
            for w, (residual, noise, parameters) in enumerate(seen):
                want = TDSignal(data - strengths[w] * sine(0.009, NF * NT, DT, 0.0), GRID).transform(grid).arr
                np.testing.assert_allclose(residual, want, atol=1e-10)
                variance = state.branches["noise"].coords[0, w, 0, 0]
                np.testing.assert_allclose(noise, white(grid, 1, variance).sens_mat)
                self.assertEqual(parameters["amplitude"], before["sine"][w, 0])
            self.assertEqual(len(seen), 4)
            seen.clear()
            before = self.rows(state)
            np.testing.assert_array_equal(before["line"][:, 0], strengths)

    def test_a_noise_block_gets_the_noise_of_the_others(self):
        seen = []

        class Level(White):
            def __init__(self, name, variance):
                self.name, self.variance = name, variance

            def initial_sample(self, residual, noise, *, rng):
                return self.state_from_parameters({"variance": self.variance}, residual)

            def sample(self, residual, noise, current, *, rng):
                seen.append((self.name, None if noise is None else noise.sens_mat[0, 0, 1, 0] / DT))
                return current

        fit = self.fit(("a", Level, {"name": "a", "variance": 1.0}), nwalkers=1)
        list(fit.sample(1))
        self.assertEqual(seen, [("a", None)])
        seen.clear()
        fit = self.fit(nwalkers=2, name="two")
        for name, variance in (("a", 1.0), ("b", 2.0)):
            fit.add_block(name, Level, dict(name=name, variance=variance))
        for model, state in fit.sample(1):
            self.assertAlmostEqual(model.analysis_container_arr[1].sens_mat.sens_mat[0, 0, 1, 0] / DT, 3.0)
        self.assertEqual(seen, [("a", 2.0)] * 2 + [("b", 1.0)] * 2)


@unittest.skipUnless(os.environ.get("RUN_GF_SMOKE", "") not in ("", "0"), "set RUN_GF_SMOKE=1 (3.5 GB)")
class SampledNoiseTest(FitTest):
    def test_a_signal_block_beside_the_noise_of_a_ready_made_fit(self):
        """The block gets the noise that the operators of lisatools have left in its walker."""
        seen = {}

        class Spy(Sine):
            def template(self, amplitude, reference):
                return super().template(1e-20 * amplitude, reference)

            def sample(self, residual, noise, current, *, rng):
                seen[len(seen)] = noise.sens_mat.copy()
                return super().sample(residual, noise, current, rng=rng)

        fit = erebor.noise_only_lite(nwalkers=4, file_store_dir=self.folder, make_diagnostic_plots=False)
        fit.add_block("sine", Spy)
        run = fit.prepare()
        data = fit.general_info.input_data_residual_array.arr
        before = self.rows(run.state)
        for model, state in run.sample(2, store=False):
            for w, container in enumerate(model.analysis_container_arr):
                np.testing.assert_allclose(seen[w], container.sens_mat.sens_mat, rtol=1e-12)
                template = container.build_template({"sine": state.branches["sine"].coords[0, w]}).arr
                off = np.abs(container.data.arr + template - data).max()
                self.assertLess(off, 1e-12 * np.abs(data).max())       # rounding
                self.assertGreater(np.abs(template).max(), 1e-9 * np.abs(data).max())
            seen.clear()
        after = self.rows(state)
        self.assertEqual(len(set(after["sine"][:, 0])), 4)
        for name in before:
            self.assertFalse(np.array_equal(before[name], after[name]), name)


@unittest.skipUnless(HAS_ENCHILADA, "needs enchilada: pip install enchilada")
class PartOfTheGridTest(FitTest):
    """enchilada has only whole grids, and a real fit uses a band."""

    def setUp(self):
        super().setUp()
        self.data = 1e-20 * sine(FREQUENCY, NF * 128, DT, 0.0) * np.ones((3, 1))
        self.cut = dict(data=self.data, min_freq=2e-3, max_freq=2e-2, nwalkers=2)

    def test_a_signal_block_with_the_instrument_noise(self):
        """All answers are those of a block of lisatools on the band itself."""
        found = {}
        for name, block, options in (("ours", Sine, {}), ("wdm", TheirSine, dict(data_domain="wdm")),
                                     ("frequency", TheirSine, dict(data_domain="frequency"))):
            fit = self.fit(("sine", self.scaled(block), {}, options) if options else ("sine", self.scaled(block)),
                           name=name, **self.cut)
            found[name] = self.chain(fit, 400, store=False)["sine"][5:, :, 0]
            self.assertGreater(fit.general_info.domain_settings.ind_min_f, 1)
        mean, width = found["ours"].mean(), found["ours"].std()
        self.assertAlmostEqual(mean, 1.0, delta=5 * width)
        # TheirSine leaves out the correlations between the channels, so its width is not that of ours
        for name in ("wdm", "frequency"):
            with self.subTest(name):
                self.assertAlmostEqual(found[name].mean(), 1.0, delta=5 * found[name].std())
        self.assertAlmostEqual(found["frequency"].std() / found["wdm"].std(), 1.0, delta=0.15)

    @staticmethod
    def scaled(block):
        """``block`` for a template in units of 1e-20."""
        name = "_template" if issubclass(block, TheirSine) else "template"

        def template(self, amplitude, data):
            return getattr(block, name)(self, 1e-20 * amplitude, data)
        return type("Scaled", (block,), {name: template})

    def test_what_is_refused(self):
        for text, blocks in (("data_domain='time'", [("sine", TheirSine, {}, dict(data_domain="time"))]),
                             ("noise block", [("noise", TheirWhite)])):
            with self.subTest(text), self.assertRaisesRegex(BlockError, f"{text} needs the whole grid"):
                self.fit(*blocks, **self.cut).prepare()
        edges = {**self.cut, "min_freq": 2e-3, "edge_crop_wavelets": 4}
        with self.assertRaisesRegex(BlockError, "needs the whole grid"):
            self.fit(("sine", TheirSine, {}, dict(data_domain="frequency")), **edges).prepare()
        self.fit(("sine", self.scaled(TheirSine), {}, dict(data_domain="wdm")), **edges, name="edges").prepare()

    def test_the_start_time_of_the_data(self):
        """A block is told when the data start, in both kinds of fit."""
        seen = []

        class Spy(TheirSine):
            def initial_sample(self, conditional_residual, covariance, *, rng):
                seen.append(conditional_residual.t0)
                return super().initial_sample(conditional_residual, covariance, rng=rng)

        self.fit(("noise", White), ("sine", Spy), t_start=1.0e6).prepare()
        self.assertEqual(set(seen), {1.0e6})
        seen.clear()
        fit = EnchiladaOrchestrator(make_data(), DT, t_start=1.0e6, nf=NF, file_store_dir=self.folder)
        fit.add(White())
        fit.add(Spy())
        fit.prepare()
        self.assertEqual(seen, [1.0e6])


# ----------------------------------------------------------------------
# When something goes wrong
# ----------------------------------------------------------------------


class FailureTest(FitTest):
    def everything(self, run, w):
        """All that belongs to walker ``w``."""
        state, container = run.state, run.model.analysis_container_arr[w]
        return [container.data.arr.copy(), container.sens_mat.sens_mat.copy(),
                *(branch.coords[0, w].copy() for branch in state.branches.values()),
                state.sub_states["sine"].streams[w].copy()]

    def test_a_block_that_raises(self):
        """The walker stays as it was, and the run can go on with the same numbers as without the error."""
        calls = []

        class Fails(Sine):
            fail_at = None

            def sample(self, residual, noise, current, *, rng):
                calls.append(1)
                state = super().sample(residual, noise, current, rng=rng)
                residual.arr[:] = 0.0                       # it spoils all that it got
                noise.sens_mat[:] = 0.0
                current.parameters["amplitude"] = -1.0
                current.template.arr[:] = 7.0
                if len(calls) == Fails.fail_at:
                    raise RuntimeError("on purpose")
                return state

        data = make_data()
        fit = self.fit(("noise", White), ("sine", Fails), data=data)
        run = fit.prepare()
        operator = next(m for m in fit.recipe.stages[0].operators if m.name == "sine")
        list(run.sample(1))
        model, state = run.model, run.state
        before = [self.everything(run, w) for w in range(4)]
        calls.clear()
        Fails.fail_at = 3                                   # walker 2
        with self.assertRaisesRegex(BlockError, r"Block 'sine', walker 2: sample\(\) failed.*RuntimeError: on purpose"):
            operator.propose(model, state)
        for w in (2, 3):
            for now, then in zip(self.everything(run, w), before[w]):
                np.testing.assert_array_equal(now, then)
        for w in (0, 1):                                    # these have made their step
            self.assertNotEqual(state.branches["sine"].coords[0, w, 0, 0], before[w][3][0, 0])
        self.assert_consistent(model, state, data, {"sine": FREQUENCY})

        # the next step of walker 2 has the same random numbers as the one that failed
        operator.propose(model, state)
        after = state.branches["sine"].coords[0, 2, 0, 0]
        without = self.fit(("noise", White), ("sine", Sine), data=data, name="without")
        again = without.prepare()
        list(again.sample(1))
        next(m for m in without.recipe.stages[0].operators if m.name == "sine").propose(again.model, again.state)
        self.assertAlmostEqual(after, again.state.branches["sine"].coords[0, 2, 0, 0], places=12)

        # an iteration of a run that fails takes its state with it, and the residuals are ahead of the last
        # one. So the run cannot simply go on, but it can go on from the store
        calls.clear()
        with self.assertRaisesRegex(BlockError, "on purpose"):
            list(run.sample(1))
        with self.assertRaisesRegex(BlockError, r"Call fit\.prepare\(\) again"):
            list(run.sample(1))
        for model, state in fit.prepare().sample(2):
            self.assert_consistent(model, state, data, {"sine": FREQUENCY})

    def test_what_a_block_may_not_return(self):
        nan = np.full((1, NF, NT), np.nan)
        grid = WDMSettings(NF, NT, DT, force_backend="cpu")
        other = WDMSettings(32, 128, DT, force_backend="cpu")
        good = {"amplitude": 1.0}
        for text, returned in (
            ("must return a BlockState", (1.0, 2.0)),
            ("a noise matrix, but the role", BlockState(good, noise=white(grid, 1, 1.0))),
            ("signal with numbers that are not finite", BlockState(good, WDMSignal(nan, grid))),
            ("the data have", BlockState(good, WDMSignal(np.zeros((2, NF, NT)), grid))),
            ("names, shapes or types", BlockState({"amplitude": 1.0, "phase": 2.0})),
            ("numbers as its value", BlockState({"amplitude": "one"})),
        ):
            self.refused(text, Sine, returned)
        for text, noise in (("no noise matrix, but the role", None), ("on their grid", white(other, 1, 1.0)),
                            ("the data need", white(grid, 2, 1.0))):
            self.refused(text, White, BlockState({"variance": 1.0}, noise=noise))

    def refused(self, text, block, returned):
        """A block that returns ``returned`` for walker 1."""
        class Wrong(block):
            calls = 0

            def sample(self, residual, noise, current, *, rng):
                Wrong.calls += 1
                return returned if Wrong.calls == 2 else super().sample(residual, noise, current, rng=rng)

        blocks = [("sine", Wrong)] if block is Sine else [("sine", Sine), ("noise", Wrong)]
        with self.subTest(text), tempfile.TemporaryDirectory() as self.folder:
            fit = self.fit(*([("noise", White)] if block is Sine else []), *blocks)
            run, name = fit.prepare(), blocks[-1][0]
            with self.assertRaisesRegex(BlockError, f"Block '{name}', walker 1.*{text}"):
                list(run.sample(1, store=False))
            for model, state in fit.prepare().sample(1, store=False):
                self.assert_consistent(model, state, make_data(), {"sine": FREQUENCY})

    def test_an_error_at_the_start_names_the_walker(self):
        class Fails(Sine):
            made = 0

            def __init__(self):
                super().__init__()
                Fails.made += 1
                self.number = Fails.made

            def initial_sample(self, residual, noise, *, rng):
                if self.number == 4:        # the first one is the spare block
                    raise ValueError("no start")
                return super().initial_sample(residual, noise, rng=rng)

        with self.assertRaisesRegex(BlockError, r"Block 'sine', walker 2: initial_sample\(\) failed.*no start"):
            self.fit(("noise", White), ("sine", Fails)).prepare()

    def test_an_error_before_there_are_walkers(self):
        class Fails(Sine):
            def initial_sample(self, residual, noise, *, rng):
                raise ValueError("no start")

        with self.assertRaisesRegex(BlockError, "Block 'sine': initial_sample.*names of the parameters.*no start"):
            self.fit(("noise", White), ("sine", Fails)).prepare()

    def test_parameters_that_do_not_give_the_state_again(self):
        """Then a restart would go on somewhere else. This is found at the start."""
        class Loses(Sine):
            def initial_sample(self, residual, noise, *, rng):
                state = super().initial_sample(residual, noise, rng=rng)
                return BlockState({"amplitude": 2 * state.parameters["amplitude"]}, state.template)

        with self.assertRaisesRegex(BlockError, "state_from_parameters.*does not give"):
            self.fit(("noise", White), ("sine", Loses)).prepare()


# ----------------------------------------------------------------------
# The parameters in the state are the record
# ----------------------------------------------------------------------


class SomebodyElseTest(FitTest):
    """Another operator may change the parameters of a block between two of its steps."""

    def test_another_operator_changes_the_parameters(self):
        """A template that was kept would be out of date, and leave an error in the residual."""
        data, started, wanted = make_data(), [], []

        class Spy(Sine):
            def sample(self, residual, noise, current, *, rng):
                started.append(current.parameters["amplitude"])
                unit = self.template(1.0, residual).arr
                np.testing.assert_allclose(current.template.arr, started[-1] * unit, atol=1e-12)
                return super().sample(residual, noise, current, rng=rng)

        def exchange(model, state):
            """Walkers 0 and 1 swap their parameters, and the others get new ones."""
            view = branch_view(model, state, "sine")
            rows = [view.coords(w) for w in view.walkers]
            for w, row in enumerate((rows[1], rows[0], rows[2] + 0.1, [[-0.3]])):
                view.commit(w, row)
            wanted.extend(self.rows(state)["sine"][:, 0])
            return state, None

        for kwargs in ({}, {"keep_templates": False}, {"walkers_per_visit": 1}):
            with self.subTest(**kwargs), tempfile.TemporaryDirectory() as self.folder:
                started.clear()
                wanted.clear()
                fit = self.fit(("noise", White), data=data)
                fit.add_operator(exchange)
                fit.add_block("sine", Spy, **kwargs)
                steps = 1 if "walkers_per_visit" in kwargs else 4
                for i, (model, state) in enumerate(fit.sample(4)):
                    self.assert_consistent(model, state, data, {"sine": FREQUENCY})
                    turn = [i] if steps == 1 else range(4)
                    self.assertEqual(started[-steps:], [wanted[4 * i + w] for w in turn])

    def test_another_operator_changes_a_noise_block(self):
        """The next step of any noise block brings the whole noise of the walker up to date."""
        def louder(model, state):
            for target in (state.branches["b"], state.sub_states["b"]):
                target.coords[:, :, 0, 0] *= 1.5
            return state, None

        class Still(White):
            def sample(self, residual, noise, current, *, rng):
                self.others = noise.sens_mat[0, 0, 1, 0] / DT
                return current

        fit = self.fit(("b", Still))
        fit.add_operator(louder)
        fit.add_block("a", Still)
        operator = fit.recipe.stages[0].operators[-1]
        for model, state in fit.sample(2):
            rows = self.rows(state)
            for w, container in enumerate(model.analysis_container_arr):
                want = rows["a"][w, 0] + rows["b"][w, 0]
                np.testing.assert_allclose(container.sens_mat.sens_mat, want * DT, rtol=1e-12)
                self.assertAlmostEqual(operator._blocks[w].others / rows["b"][w, 0], 1.0, places=12)

    def test_kept_templates_change_nothing_but_the_time(self):
        calls = []

        class Counted(Sine):
            def state_from_parameters(self, parameters, reference):
                calls.append(1)
                return super().state_from_parameters(parameters, reference)

            def sample(self, residual, noise, current, *, rng):
                new = Sine().sample(residual, noise, current, rng=rng)
                return BlockState(new.parameters, new.template)

        found = {}
        for keep in (True, False):
            fit = self.fit(("noise", White), name=f"{keep}")
            fit.add_block("sine", Counted, keep_templates=keep)
            with self.assertLogs("lisatools.globalfit.moves.externalblock", "INFO") as log:
                run = fit.prepare()
            self.assertEqual("No template stays in memory" in log.output[-1], not keep)
            calls.clear()
            rows = [self.rows(state)["sine"] for _, state in run.sample(3, store=False)]
            found[keep] = np.array(rows), len(calls), len(fit.recipe.stages[0].operators[-1]._kept)
        np.testing.assert_array_equal(found[True][0], found[False][0])
        self.assertEqual(found[True][1:], (12, 4))      # the new template of 3 steps of 4 walkers
        self.assertEqual(found[False][1:], (24, 0))     # the old one as well

    def test_what_is_subtracted_belongs_to_the_parameters(self):
        """Not the array that the block returned, which may differ from it in the last digits."""
        class Rounded(Sine):
            def sample(self, residual, noise, current, *, rng):
                state = super().sample(residual, noise, current, rng=rng)
                return BlockState(state.parameters, WDMSignal(state.template.arr * (1 + 1e-10), residual.settings))

        data = make_data()
        fit = self.fit(("noise", White), ("sine", Rounded), data=data)
        for model, state in fit.sample(2):
            self.assert_consistent(model, state, data, {"sine": FREQUENCY}, atol=1e-13)

        class Wrong(Sine):
            def sample(self, residual, noise, current, *, rng):
                state = super().sample(residual, noise, current, rng=rng)
                return BlockState(state.parameters, WDMSignal(state.template.arr * (1 + 1e-6), residual.settings))

        run = self.fit(("noise", White), ("sine", Wrong), data=data, name="wrong").prepare()
        with self.assertRaisesRegex(BlockError, "walker 0: sample.*state_from_parameters.*does not give"):
            list(run.sample(1))


# ----------------------------------------------------------------------
# One object and several walkers
# ----------------------------------------------------------------------


class WhichObjectTest(FitTest):
    def operator(self, fit, name="sine"):
        return next(operator for stage in fit.recipe.stages for operator in stage.operators if operator.name == name)

    def objects(self, fit):
        return {id(block) for block in self.operator(fit)._blocks}

    def log(self, fit, name="sine"):
        """What the operator says in the log when the run is prepared."""
        with self.assertLogs("lisatools.globalfit.moves.externalblock", "INFO") as log:
            fit.prepare()
        return "\n".join(line for line in log.output if f"block '{name}'" in line)

    def test_a_class_and_its_settings(self):
        made = []

        class Counted(Sine):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                made.append(self)

        fit = self.fit(("noise", White), ("sine", Counted, {"name": "mine", "frequency": 0.011}))
        text = self.log(fit)
        self.assertEqual(len(self.objects(fit)), 4)
        self.assertEqual({block.frequency for block in made}, {0.011})
        self.assertEqual(len(made), 5)      # and a spare one, for the names of the parameters
        self.assertIn("one object for each walker", text)
        # 1 channel, 64 x 64 numbers of 8 bytes, 4 walkers
        self.assertIn("to save time: 0.131 MB, 0.0328 MB for each walker", text)
        fit = self.fit(("noise", White), ("sine", lambda: Sine("mine", 0.011)), name="function")
        fit.prepare()
        self.assertEqual(len(self.objects(fit)), 4)

    def test_copies_of_an_object(self):
        """Made before the first step, so what one walker leaves in its object stays there."""
        class Remembers(Sine):
            def __init__(self):
                super().__init__()
                self.seen = []

            def initial_sample(self, residual, noise, *, rng):
                state = super().initial_sample(residual, noise, rng=rng)
                self.seen.append(state.parameters["amplitude"])
                return state

        block = Remembers()
        fit = self.fit(("noise", White), ("sine", block))
        self.assertIn("a copy of the object for each walker", self.log(fit))
        self.assertEqual((block.seen, len(self.objects(fit))), ([], 4))
        rows = self.rows(fit._runner.state)["sine"][:, 0]
        self.assertEqual([each.seen for each in self.operator(fit)._blocks], [[row] for row in rows])

    def test_an_object_that_serves_all_walkers(self):
        data = make_data()
        fit = self.fit(("noise", White), ("sine", Stateless()), data=data)
        self.assertIn("one object that serves the walkers in turn", self.log(fit))
        self.assertEqual(len(self.objects(fit)), 1)
        shared = self.chain(self.fit(("noise", White), ("sine", Stateless()), data=data, name="shared"), 4)
        apart = self.chain(self.fit(("noise", White), ("sine", Sine), data=data, name="apart"), 4)
        for name in apart:
            np.testing.assert_array_equal(shared[name], apart[name])

    def test_an_object_that_is_not_stateless_after_all(self):
        class Adapts(Stateless):
            steps = 0

            def sample(self, residual, noise, current, *, rng):
                state = super().sample(residual, noise, current, rng=rng)
                self.steps += 1
                return self.state_from_parameters(
                    {"amplitude": state.parameters["amplitude"] + 1e-3 * self.steps}, residual)

        for nwalkers in (1, 4):
            with self.subTest(nwalkers), self.assertRaisesRegex(BlockError, "says that it is stateless, and it is not"):
                self.fit(("noise", White), ("sine", Adapts()), nwalkers=nwalkers, name=f"{nwalkers}").prepare()

    def test_an_object_that_cannot_be_copied_is_refused(self):
        with self.assertRaises(ValueError) as caught:
            self.fit(("noise", White), ("sine", Uncopyable())).prepare()
        for way in ("the class and its settings", "stateless = True", "nwalkers=1", "anchor=0"):
            self.assertIn(way, str(caught.exception))

    def test_an_object_that_cannot_be_copied_with_one_walker(self):
        fit = self.fit(("noise", White), ("sine", Uncopyable()), nwalkers=1)
        with self.assertRaisesRegex(ValueError, "names of its parameters"):
            fit.prepare()
        fit = self.fit(("noise", White), nwalkers=1, name="named")
        fit.add_block("sine", Uncopyable(), parameters={"amplitude": 0.0})
        self.assertIn("for the only walker", self.log(fit))
        got = self.chain(fit, 3)
        want = self.chain(self.fit(("noise", White), ("sine", Sine), nwalkers=1, name="other"), 3)
        np.testing.assert_allclose(got["sine"], want["sine"], rtol=1e-12)

    def test_one_walker_samples_for_all(self):
        """Only when it is asked for, and the log and the store say it."""
        data, strengths = make_data(), (0.3, 0.1, -0.1, -0.3)
        calls = []

        class Counted(Uncopyable):
            def sample(self, residual, noise, current, *, rng):
                calls.append(residual.arr.copy())
                return super().sample(residual, noise, current, rng=rng)

        fit = self.fit(("noise", White), data=data)
        fit.add_block("sine", Counted(), parameters={"amplitude": 0.0}, anchor=1)
        text = self.log(fit)
        self.assertIn("SHARED", text)
        self.assertIn("walker 1 alone", text)
        fit = self.fit(("noise", White), data=data, name="again")
        fit.add_block("sine", Counted(), parameters={"amplitude": 0.0}, anchor=1)
        run = self.add_line(fit, strengths)
        for model, state in run.sample(3):
            amplitudes = self.rows(state)["sine"][:, 0]
            self.assertEqual(len(set(amplitudes)), 1)
            self.assert_consistent(model, state, data, {"sine": FREQUENCY, "line": 0.009})
        self.assertEqual(len(calls), 3)
        want = TDSignal(data - 0.1 * sine(0.009, NF * NT, DT, 0.0), GRID).transform(run.acs[0].data.settings).arr
        np.testing.assert_allclose(calls[-1], want, atol=1e-10)
        store = lisatools.open_store(fit.general_info.main_file_path)
        np.testing.assert_array_equal(store["sine"].backend.get_value("state_from_walker"), np.ones((3, 4)))
        np.testing.assert_array_equal(store["noise"].backend.get_value("state_from_walker"), [[0, 1, 2, 3]] * 3)

    def test_one_walker_samples_the_noise_for_all(self):
        data = make_data()
        fit = self.fit(data=data)
        fit.add_block("noise", White, anchor=0)
        fit.add_block("sine", Sine)
        for model, state in fit.sample(3):
            self.assert_consistent(model, state, data, {"sine": FREQUENCY})
            self.assertEqual(len(set(self.rows(state)["noise"][:, 0])), 1)
            self.assertEqual(len(set(self.rows(state)["sine"][:, 0])), 4)
        with self.assertRaisesRegex(ValueError, "walkers 0 to 3"):
            fit = self.fit(name="none")
            fit.add_block("noise", White, anchor=4)
            fit.prepare()

    def test_a_few_walkers_at_a_time(self):
        fit = self.fit(("noise", White))
        fit.add_block("sine", Sine, walkers_per_visit=1)
        run = fit.prepare()
        before, moved = self.rows(run.state)["sine"], []
        for model, state in run.sample(8):
            now = self.rows(state)["sine"]
            moved.append(np.flatnonzero(now != before).tolist())
            self.assert_consistent(model, state, make_data(), {"sine": FREQUENCY})
            before = now
        self.assertEqual(moved, [[0], [1], [2], [3]] * 2)
        np.testing.assert_array_equal(state.sub_states["sine"].visits, 2)

    def test_the_lowest_layer_without_the_instrument_model(self):
        """The warning about its noise at zero frequency is for fits that use it."""
        logger = "lisatools.globalfit.stock.erebor.fit"
        for block in (White, White()):
            with self.subTest(block), self.assertNoLogs(logger, "WARNING"):
                self.fit(("noise", block), ("sine", Sine)).build()
        with self.assertLogs(logger, "WARNING") as log:
            self.fit(("sine", Sine), data=make_data(3)).build()
        self.assertIn("min_freq=0 Hz", log.output[0])

    def test_what_is_refused_when_a_block_is_added(self):
        fit = self.fit(("noise", White))
        for text, error, args, kwargs in (
            ("ready-made branch", ValueError, ("gb", Sine), {}),
            ("already", ValueError, ("noise", Sine), {}),
            ("a method sample", TypeError, ("x", 3), {}),
            ("settings go with a class", TypeError, ("x", Sine(), {"frequency": 1.0}), {}),
            ("at least 1", ValueError, ("x", Sine), {"walkers_per_visit": 0}),
        ):
            with self.subTest(text), self.assertRaisesRegex(error, text):
                fit.add_block(*args, **kwargs)
        for text, block in (("needs a name", type("X", (Sine,), {"__init__": lambda self: setattr(self, "name", "")})),
                            ("role", type("X", (Sine,), {"role": "both"})),
                            ("no method sample", type("X", (Sine,), {"sample": None}))):
            with self.subTest(text), self.assertRaisesRegex((ValueError, TypeError), text):
                self.fit(("x", block), name="x").prepare()
        fit.prepare()
        with self.assertRaisesRegex(RuntimeError, "before the fit is built"):
            fit.add_block("late", Sine)

    def test_noise_from_blocks_and_from_ready_made_branches(self):
        fit = erebor.noise_only(nwalkers=4, file_store_dir=self.folder, make_diagnostic_plots=False)
        fit.add_block("noise", White)
        with self.assertRaisesRegex(ValueError, r"\['psd'"):
            fit.build()


# ----------------------------------------------------------------------
# The store, a restart, stages and ranks
# ----------------------------------------------------------------------


class RestartTest(FitTest):
    def test_a_restart_gives_the_numbers_of_an_uninterrupted_run(self):
        blocks = ("noise", White), ("sine", Sine)
        whole = self.chain(self.fit(*blocks, name="whole"), 6)
        first = self.fit(*blocks, name="parts")
        self.chain(first, 3)
        residual = [c.data.arr.copy() for c in first._runner.model.analysis_container_arr]
        second = self.fit(*blocks, name="parts")
        run = second.prepare()
        for w, container in enumerate(run.model.analysis_container_arr):
            np.testing.assert_allclose(container.data.arr, residual[w], atol=1e-12)
        self.assert_consistent(run.model, run.state, make_data(), {"sine": FREQUENCY})
        for model, state in run.sample(3):
            self.assert_consistent(model, state, make_data(), {"sine": FREQUENCY})
        store = lisatools.open_store(second.general_info.main_file_path)
        self.assertEqual((store.iterations, store.nwalkers, list(store)), (6, 4, ["noise", "sine"]))
        for name, column in (("noise", "variance"), ("sine", "amplitude")):
            table = store[name].samples()
            self.assertEqual(list(table.columns)[-1], column)
            np.testing.assert_allclose(table[column], whole[name][1:].ravel(), rtol=1e-11)

    def test_the_arrays_are_not_in_the_store(self):
        fit = self.fit(("noise", White), ("sine", Sine))
        list(fit.sample(1))
        sizes = []
        with h5py.File(fit.general_info.main_file_path) as f:
            f.visititems(lambda name, each: sizes.append(each.size) if isinstance(each, h5py.Dataset) else None)
        self.assertLess(max(sizes), NF * NT)

    def test_a_store_of_another_block_is_refused(self):
        list(self.fit(("noise", White), ("sine", Sine)).sample(1))

        class Renamed(Sine):
            def state_from_parameters(self, parameters, reference):
                state = super().state_from_parameters({"amplitude": 1.0}, reference)
                return BlockState({"height": 1.0}, state.template)

        with self.assertRaisesRegex(ValueError, "had the parameters .*amplitude.*height"):
            self.fit(("noise", White), ("sine", Renamed)).prepare()

    def test_a_fit_that_is_built_again(self):
        fit = self.fit(("noise", White), ("sine", Sine))
        once = self.chain(fit, 2, store=False)
        fit.reset_build()
        twice = self.chain(fit, 2, store=False)
        self.assertEqual(list(fit.branches), ["noise", "sine"])
        for name in once:
            np.testing.assert_array_equal(once[name], twice[name])

    def test_another_seed_gives_other_numbers(self):
        blocks = ("noise", White), ("sine", Sine)
        one, same, other = (self.chain(self.fit(*blocks, name=f"{i}", random_seed=seed), 1)["sine"]
                            for i, seed in enumerate((1, 1, 2)))
        np.testing.assert_array_equal(one, same)
        self.assertGreater(np.abs(one - other).min(), 1e-6)
        self.assertEqual(len(np.unique(one)), one.size)

    def test_two_stages(self):
        """The block has one state in a run, whichever stage it is sampled in."""
        starts = []

        class Counted(Sine):
            def initial_sample(self, residual, noise, *, rng):
                starts.append(1)
                return super().initial_sample(residual, noise, rng=rng)

        fit = self.fit(recipe=Recipe([Stage("first", kind="search"), Stage("main", kind="pe")]))
        fit.add_block("noise", White)
        fit.add_block("sine", Counted)
        self.assertEqual([stage.operator_names() for stage in fit.recipe.stages], [["noise", "sine"]] * 2)
        for model, state in fit.sample(3):
            self.assert_consistent(model, state, make_data(), {"sine": FREQUENCY})
        self.assertEqual(len(starts), 5)    # one for each walker, and the spare one


class SeveralRanksTest(FitTest):
    def world(self, size, name, n=3):
        """The store of a run on ``size`` ranks, which are threads of this process."""
        from lisatools.globalfit.communication.fakecomm import FakeWorld
        from lisatools.globalfit.communication.ranks import prepare_rank
        from lisatools.globalfit.run import GlobalFit

        fits = [self.fit(("noise", White), ("sine", Sine), name=name) for _ in range(size)]

        def one_rank(rank, comm):
            fit = fits[rank]
            fit.general.num_iterations = n
            prepare_rank(fit, comm)
            fit.build()
            GlobalFit(fit, comm).run_global_fit()
            return fit.general_info.main_file_path

        return lisatools.open_store(FakeWorld(size, timeout=300.0).run(one_rank)[0])

    def test_the_same_numbers_on_every_number_of_ranks(self):
        """Two ranks with two walkers each, and four with one and a rank that saves."""
        want = self.chain(self.fit(("noise", White), ("sine", Sine), name="one"), 3)
        for size in (2, 5):
            store = self.world(size, f"ranks{size}")
            self.assertEqual(store.iterations, 3)
            for name in want:
                with self.subTest(name, size=size):
                    np.testing.assert_allclose(
                        store[name].samples().iloc[:, -1], want[name][1:].ravel(), rtol=1e-11)
                    np.testing.assert_array_equal(store[name].backend.get_value("visits")[-1], 3)

    def test_what_works_in_one_process_only(self):
        from lisatools.globalfit.communication.fakecomm import FakeWorld
        from lisatools.globalfit.communication.ranks import prepare_rank
        from lisatools.globalfit.run import GlobalFit

        def one_rank(rank, comm):
            fit = self.fit(("noise", White), name="anchor")
            fit.add_block("sine", Sine, anchor=0)
            prepare_rank(fit, comm)
            fit.build()
            GlobalFit(fit, comm).run_global_fit()

        with self.assertRaisesRegex(Exception, "one process only"), contextlib.redirect_stderr(None):
            FakeWorld(2, timeout=60.0).run(one_rank)


if __name__ == "__main__":
    unittest.main()

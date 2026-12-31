"""SingleWalkerTestGlobalFit: blocks in turn, with one walker.

The tests against enchilada need that package (``pip install enchilada``). With
``ENCHILADA_EXAMPLES`` set to the folder ``examples`` of its source distribution, the example
blocks that it publishes are compared too.
"""

import importlib.util
import os
import sys
import tempfile
import unittest
import warnings

import numpy as np

import lisatools
from lisatools.domains import FDSettings, TDSettings, TDSignal, WDMSettings, WDMSignal
from lisatools.globalfit.singlewalker import (
    BlockState,
    EnchiladaOrchestrator,
    SingleWalkerTestGlobalFit,
)
from lisatools.sensitivity import SensitivityMatrix, XYZ2SensitivityMatrix
from tests._single_walker_blocks import (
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

try:
    import cupy
    cupy.cuda.runtime.getDeviceCount()
except Exception:
    cupy = None

HAS_ENCHILADA = importlib.util.find_spec("enchilada") is not None
DT, NF = 10.0, 64


class FitTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name

    def fit(self, *blocks, data=None, name="fit", cls=SingleWalkerTestGlobalFit, **kwargs):
        kwargs = {"dt": DT, "nf": NF, "seed": 5, "file_store_dir": self.folder, "base_file_name": name, **kwargs}
        fit = cls(make_data() if data is None else data, **kwargs)
        for block in blocks:
            fit.add_block(*block[:1], **block[1]) if isinstance(block, tuple) else fit.add_block(block)
        return fit

    def chain(self, fit, n, **kwargs):
        """The parameters of the first state and of ``n`` cycles, ``{block: {key: array}}``."""
        fit.prepare()
        rows = [fit.states]
        fit.run(n, lambda cycle, f: rows.append(f.states), **kwargs)
        return {name: {key: np.array([row[name].parameters[key] for row in rows])
                       for key in state.parameters} for name, state in rows[0].items()}


# ----------------------------------------------------------------------
# Against enchilada
# ----------------------------------------------------------------------


@unittest.skipUnless(HAS_ENCHILADA, "needs enchilada: pip install enchilada")
class SameNumbersAsEnchiladaTest(FitTest):
    N_CYCLES = 8

    def compare(self, observed, nf, blocks, seed=11):
        """Run ``blocks()``, a list of ``(block, keywords of add)``, in both and compare every cycle."""
        from enchilada import Wheel

        with Wheel(observed, num_frequency_divisions=nf, random_seed=seed,
                   output_path=os.path.join(self.folder, "wheel")) as wheel:
            for block, kwargs in blocks():
                wheel.add(block, **kwargs)
            wheel.run(self.N_CYCLES)
            theirs = {name: {key: wheel.l2_data.chain(name, key) for key in wheel.ledger[name].parameters}
                      for name in wheel.ledger}
            residual = wheel.working_residual

        fit = self.fit(*blocks(), data=np.stack([observed.channel_data[ch] for ch in observed.channel_names]),
                       dt=observed.dt, nf=nf, channels=observed.channel_names, seed=seed, cls=EnchiladaOrchestrator)
        ours = self.chain(fit, self.N_CYCLES)
        self.assertEqual({k: set(v) for k, v in ours.items()}, {k: set(v) for k, v in theirs.items()})
        for name, parameters in theirs.items():
            for key, chain in parameters.items():
                np.testing.assert_allclose(ours[name][key], chain, rtol=1e-11, err_msg=f"{name}.{key}")
        for i, ch in enumerate(observed.channel_names):
            np.testing.assert_allclose(fit.residual().wdm_to_td().arr[i], residual.channel_data[ch], atol=1e-10)

    @staticmethod
    def observed(nchannels):
        from enchilada import L1Data

        return L1Data(dict(zip("AET", make_data(nchannels))), sample_rate_hz=1 / DT, tdi_generation="2.0",
                      physical_observable="fractional_frequency")

    def test_blocks_in_every_domain(self):
        for domain in (None, "time", "frequency", "wdm"):
            with self.subTest(domain), tempfile.TemporaryDirectory() as self.folder:
                self.compare(self.observed(2), 32, lambda: [
                    (TheirWhite(), {}), (TheirSine("one"), {"data_domain": domain}),
                    (TheirSine("two", 0.011), {"data_domain": domain})])

    def test_a_signal_before_the_noise_and_a_fixed_block(self):
        self.compare(self.observed(1), 64, lambda: [
            (TheirSine("known", 0.02), {"fixed": True}), (TheirSine("one"), {}), (TheirWhite(), {})])

    def test_two_noise_blocks_of_which_one_is_coloured(self):
        import enchilada

        observed = self.observed(1)
        floor = enchilada.Covariance.from_psd(
            enchilada.transform(observed, "frequency"), lambda f: 5.0 + 3.0 * np.cos(f * 60))

        class Rest(TheirWhite):
            def sample(self, conditional_residual, covariance, current_block_state, *, rng):
                # uses everything that a block gets, though not for a correct draw
                total = covariance + current_block_state.covariance
                x = conditional_residual.channel_data["A"]
                return self.state_from_parameters(
                    {"variance": rng.gamma(9.0) * float(np.mean(x**2 / total.A))}, conditional_residual)

        self.compare(observed, 32, lambda: [
            (enchilada.FixedNoiseBlock("floor", floor), {"data_domain": "frequency"}), (Rest(), {}), (TheirSine(), {})])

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
                (toy_fit.SineBlock("slow", 0.004), {"data_domain": "time"}),
                (toy_fit.SineBlock("fast", 0.011), {"data_domain": "time"}),
                (toy_fit.WhiteNoiseBlock("noise"), {"data_domain": "time"})])
        observed = noise_floor.make_observed()
        with self.subTest("noise_floor"), tempfile.TemporaryDirectory() as self.folder:
            self.compare(observed, 32, lambda: [
                (enchilada.FixedNoiseBlock("floor", noise_floor.white_noise(observed, 0.25)), {}),
                (noise_floor.ExcessNoiseBlock("excess"), {})])
        observed = frequency_block.make_observed()
        with self.subTest("frequency_block"), tempfile.TemporaryDirectory() as self.folder:
            noise = enchilada.Covariance.from_psd(enchilada.transform(observed, "frequency"), 2 / observed.fs)
            self.compare(observed, 64, lambda: [
                (enchilada.FixedNoiseBlock("noise", noise), {"data_domain": "frequency"}),
                (frequency_block.FrequencySineBlock("sine", 0.011), {"data_domain": "frequency"})])

    def test_the_same_model_written_for_either_package(self):
        """This fixes the factor between a noise matrix and a covariance: it is one."""
        chains = [self.chain(self.fit(noise, signal, data=make_data(2), name=f"run{i}"), self.N_CYCLES)
                  for i, (noise, signal) in enumerate([
                      (White(), Sine()), (TheirWhite(), TheirSine()), (White(), TheirSine()), (TheirWhite(), Sine())])]
        for other in chains[1:]:
            np.testing.assert_allclose(other["noise"]["variance"], chains[0]["noise"]["variance"], rtol=1e-10)
            np.testing.assert_allclose(other["sine"]["amplitude"], chains[0]["sine"]["amplitude"], rtol=1e-10)

    def test_noise_that_correlates_pixels_is_refused(self):
        import enchilada

        class Correlated(TheirWhite):
            def state_from_parameters(self, parameters, reference_data):
                spectrum = enchilada.Covariance.from_psd(enchilada.transform(reference_data, "frequency"), 2.0)
                covariance = enchilada.BlockTridiagonalCovariance.stationary(spectrum, num_frequency_divisions=NF)
                return enchilada.BlockState(covariance=covariance, parameters={"variance": 1.0})

        fit = self.fit((Correlated(), {"data_domain": "wdm"}))
        with self.assertRaisesRegex(NotImplementedError, "neighbouring pixels"):
            fit.prepare()


# ----------------------------------------------------------------------
# Without enchilada
# ----------------------------------------------------------------------


class RightAnswerTest(FitTest):
    def test_the_joint_posterior_of_signal_and_noise(self):
        data, n = make_data(), 1500
        chain = self.chain(self.fit(White(), Sine(), data=data), n, store=False)
        amplitude, variance = chain["sine"]["amplitude"][5:], chain["noise"]["variance"][5:]

        # the exact posterior on a grid: Gaussian likelihood of the samples, and the two priors
        x, wave = data[0], sine(0.004, data.size, DT, 0.0)
        a = np.linspace(0.35, 0.65, 400)[:, None]
        v = np.linspace(0.42, 0.56, 401)[None]
        power = x @ x - 2 * a * (x @ wave) + a**2 * (wave @ wave)
        log_p = (-0.5 * power / v - 0.5 * x.size * np.log(v) - 0.5 * a**2 / PRIOR_WIDTH**2
                 - (SHAPE + 1) * np.log(v) - SCALE / v)
        p = np.exp(log_p - log_p.max())
        p /= p.sum()
        for name, samples, values in (("amplitude", amplitude, a), ("variance", variance, v)):
            mean = float((p * values).sum())
            width = float((p * (values - mean) ** 2).sum()) ** 0.5
            with self.subTest(name):
                self.assertLess(abs(samples.mean() - mean), 4 * width / n**0.5)
                self.assertLess(abs(samples.std() / width - 1), 4 / (2 * n) ** 0.5)

    def test_residual_noise_and_likelihood_after_every_cycle(self):
        """The engine holds the data minus the signals, computed here from the parameters alone."""
        data = make_data(3)
        fit = self.fit(White(), Sine("one"), (Sine("two", 0.011), {"fixed": True}), data=data)
        settings = WDMSettings(NF, NF, DT, force_backend="cpu")
        for model, state in fit.sample(4):
            p = {name: branch.coords[0, 0, 0, 0] for name, branch in state.branches.items()}
            left = data - p["one"] * sine(0.004, 4096, DT, 0.0) - p["two"] * sine(0.011, 4096, DT, 0.0)
            want = TDSignal(left, TDSettings(4096, DT, force_backend="cpu")).transform(settings).arr
            container = model.analysis_container_arr[0]
            np.testing.assert_allclose(container.data.arr, want, atol=1e-10)
            np.testing.assert_allclose(fit.residual().arr, want, atol=1e-10)
            np.testing.assert_allclose(fit.residual("one").arr - fit.contribution("one").arr, want, atol=1e-10)
            variance = p["noise"] * DT
            np.testing.assert_allclose(container.sens_mat.sens_mat, white(settings, 3, p["noise"]).sens_mat)
            log_like = -0.5 * ((want**2).sum() / variance + want.size * np.log(variance))
            self.assertAlmostEqual(state.log_like[0, 0] / log_like, 1.0, places=10)
            # the buffers that compiled code reads
            containers = model.analysis_container_arr
            np.testing.assert_allclose(containers.linear_data_arr[0], want.ravel(), atol=1e-10)
            inverse = np.eye(3)[..., None, None] / variance * np.ones(want.shape[1:])
            np.testing.assert_allclose(containers.linear_psd_arr[0], inverse.ravel())

    def test_a_signal_in_the_time_or_the_frequency_domain(self):
        time = TDSettings(4096, DT, force_backend="cpu")
        frequency = FDSettings(2049, 1 / (4096 * DT), force_backend="cpu")
        found = {}
        for domain in ("wavelet", time, frequency):
            class In(Sine):
                def template(self, amplitude, reference):
                    wave = TDSignal(amplitude * sine(0.004, 4096, DT, 0.0)[None], time)
                    return wave if domain == time else wave.transform(domain)

                def sample(self, residual, noise, current, *, rng):
                    return self.state_from_parameters(Sine().sample(residual, noise, None, rng=rng).parameters, None)

            block = Sine() if domain == "wavelet" else In()
            fit = self.fit(White(), block, name=f"in{len(found)}")
            found[str(domain)] = self.chain(fit, 3)["sine"]["amplitude"], fit.contribution("sine").arr
        self.assertEqual(len(found), 3)
        first, *others = found.values()
        for chain, signal in others:
            np.testing.assert_allclose(chain, first[0], rtol=1e-9)
            np.testing.assert_allclose(signal, first[1], atol=1e-10)

    def test_a_block_with_a_signal_and_noise(self):
        class Both(White):
            """White noise and the sine wave, one after the other."""

            name, parts = "both", (White(), Sine())

            def initial_sample(self, residual, noise, *, rng):
                return self.join([part.initial_sample(residual, noise, rng=rng) for part in self.parts])

            def sample(self, residual, noise, current, *, rng):
                assert noise is None        # nobody else has any
                without = WDMSignal(residual.arr - current.template.arr, residual.settings)
                first = self.parts[0].sample(without, None, None, rng=rng)
                return self.join([first, self.parts[1].sample(residual, first.noise, None, rng=rng)])

            def state_from_parameters(self, parameters, reference):
                return self.join([part.state_from_parameters(parameters, reference) for part in self.parts])

            @staticmethod
            def join(states):
                return BlockState({**states[0].parameters, **states[1].parameters},
                                  states[1].template, states[0].noise)

        together = self.chain(self.fit(Both(), name="one"), 5)["both"]
        apart = self.chain(self.fit(White(), Sine(), name="two"), 5)
        np.testing.assert_allclose(together["variance"], apart["noise"]["variance"], rtol=1e-11)
        np.testing.assert_allclose(together["amplitude"], apart["sine"]["amplitude"], rtol=1e-11)

    def test_channels_that_are_correlated(self):
        """Full matrices of one, two and three channels."""
        for n in (1, 2, 3):
            mix = np.linalg.cholesky(np.full((n, n), 0.6) + 0.4 * np.eye(n))

            class Mixed(White):
                def state_from_parameters(self, parameters, reference):
                    s = reference.settings
                    return BlockState({}, noise=SensitivityMatrix(
                        s, (mix @ mix.T)[..., None, None] * DT * np.ones(s.basis_shape_active)))

            with self.subTest(n), tempfile.TemporaryDirectory() as self.folder:
                data = mix @ make_data(n, amplitude=0.0, variance=1.0)
                fit = self.fit(Mixed(), data=data)
                fit.run(1)
                r = np.linalg.solve(mix, data)
                want = -0.5 * (r**2).sum() - 4096 * (np.log(np.diag(mix)).sum() + 0.5 * n * np.log(DT))
                self.assertAlmostEqual(fit._run().state.log_like[0, 0] / want, 1.0, places=10)


class SafeTest(FitTest):
    def test_a_block_that_raises_leaves_everything_as_it_was(self):
        class Fails(Sine):
            calls, fail_at = 0, None

            def sample(self, *args, **kwargs):
                Fails.calls += 1
                state = super().sample(*args, **kwargs)
                args[0].arr[:] = 0.0                    # it spoils all that it got
                args[2].parameters["amplitude"] = -1.0
                if Fails.calls == Fails.fail_at:
                    raise RuntimeError("on purpose")
                return state

        def run(fail_at, name):
            Fails.calls, Fails.fail_at = 0, fail_at
            fit = self.fit(White(), Sine("one"), Fails("two", 0.011), name=name)
            fit.prepare()
            rows, failures = [], 0
            while len(rows) < 6:
                before = fit.states, fit.residual().arr, fit._run().model.analysis_container_arr[0].data.arr.copy()
                try:
                    fit.run(1)
                except RuntimeError:
                    failures += 1
                    after = fit.states, fit.residual().arr, fit._run().model.analysis_container_arr[0].data.arr
                    self.assertEqual([s.parameters for s in before[0].values()],
                                     [s.parameters for s in after[0].values()])
                    np.testing.assert_array_equal(before[1], after[1])
                    np.testing.assert_array_equal(before[2], after[2])
                    continue
                rows.append([s.parameters for s in fit.states.values()])
            return rows, failures

        never, _ = run(None, "never")
        once, failures = run(3, "once")
        self.assertEqual(failures, 1)
        self.assertEqual(once, never)       # also the random numbers

    def test_a_block_may_change_what_it_returned(self):
        class Keeps(Sine):
            def state_from_parameters(self, parameters, reference):
                self.last = super().state_from_parameters(parameters, reference)
                return self.last

        block = Keeps()
        fit = self.fit(White(), block)
        fit.run(1)
        before, residual = fit.states["sine"], fit.residual().arr
        block.last.template.arr[:] = 0.0
        block.last.parameters["amplitude"] = 99.0
        self.assertEqual(fit.states["sine"].parameters, before.parameters)
        np.testing.assert_array_equal(fit.residual().arr, residual)

    def test_a_stopped_run_goes_on_from_its_store(self):
        first = self.fit(White(), Sine(), (Sine("known", 0.02), {"fixed": True}))
        rows = self.chain(first, 3)
        stopped = {name: state.parameters for name, state in first.states.items()}
        residual = first.residual().arr
        path = first.general_info.main_file_path

        second = self.fit(White(), Sine(), (Sine("known", 0.02), {"fixed": True}))
        run = second.prepare()
        self.assertEqual({name: state.parameters for name, state in second.states.items()}, stopped)
        np.testing.assert_allclose(second.residual().arr, residual, atol=1e-12)
        np.testing.assert_allclose(run.model.analysis_container_arr[0].data.arr, residual, atol=1e-12)
        more = self.chain(second, 3)
        # not the random numbers of the first three cycles again
        self.assertGreater(np.abs(more["sine"]["amplitude"][1:] - rows["sine"]["amplitude"][1:]).min(), 1e-6)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            store = lisatools.open_store(path)
        self.assertEqual((store.iterations, store.nwalkers, list(store)), (6, 1, ["noise", "sine", "known"]))
        table = store["sine"].samples()
        np.testing.assert_array_equal(
            table["amplitude"], np.concatenate([rows["sine"]["amplitude"][1:], more["sine"]["amplitude"][1:]]))
        np.testing.assert_array_equal(store["known"].samples()["amplitude"], stopped["known"]["amplitude"])

    def test_every_restart_has_random_numbers_of_its_own(self):
        class Draw(White):
            def initial_sample(self, residual, noise, *, rng):
                return self.sample(residual, noise, None, rng=rng)

            def sample(self, residual, noise, current, *, rng):
                return self.state_from_parameters({"variance": 1 + rng.random()}, residual)

        for _ in range(3):
            self.fit(Draw()).run(2)
        table = lisatools.open_store(os.path.join(self.folder, "fit_testing.h5"))["noise"].samples()
        self.assertEqual((len(table), len(set(table["variance"]))), (6, 6))

    def test_a_store_of_other_blocks_is_refused(self):
        self.fit(White(), Sine()).run(2)

        class Renamed(Sine):
            def state_from_parameters(self, parameters, reference):
                state = super().state_from_parameters({"amplitude": 1.0}, reference)
                return BlockState({"height": 1.0}, state.template)

        for text, blocks in (("one more", [White(), Sine(), Sine("two")]), ("one less", [White()]),
                             ("another name", [White(), Sine("b")]), ("another parameter", [White(), Renamed()])):
            with self.subTest(text), self.assertRaisesRegex(ValueError, "other blocks"):
                self.fit(*blocks).prepare()
        self.fit(Sine(), White()).run(1)        # another order is fine
        # nothing with parameters, twice
        still = _with(Sine(), dict(sample=lambda residual, noise, current, *, rng: current,
                                   initial_sample=lambda *args, rng: BlockState()))
        for _ in range(2):
            self.fit(still, data=make_data(3), min_freq=3e-3, name="still").run(1)

    def test_a_second_call_goes_on(self):
        a = self.fit(White(), Sine(), name="a")
        a.run(2)
        a.run(3)
        b = self.fit(White(), Sine(), name="b")
        b.run(5)
        self.assertEqual(a.states["sine"].parameters, b.states["sine"].parameters)

    def test_blocks_with_the_names_of_stock_branches(self):
        def blocks():
            names = "gb", "vgb", "mbh", "emri", "sobbh", "galfor", "sgwb", "idle"
            return [_with(White(), dict(name="psd"))] + [Sine(n, 0.003 + 0.002 * i) for i, n in enumerate(names)]

        first = self.fit(*blocks())
        first.run(2)
        second = self.fit(*blocks())
        second.prepare()
        self.assertEqual({k: v.parameters for k, v in second.states.items()},
                         {k: v.parameters for k, v in first.states.items()})
        store = lisatools.open_store(first.general_info.main_file_path)
        self.assertEqual(store["gb_block"].samples()["amplitude"].iloc[-1], first.states["gb"].parameters["amplitude"])
        with self.assertRaisesRegex(ValueError, "already"):
            self.fit(Sine("gb"), Sine("gb_block"))

    def test_parameters_of_every_kind(self):
        values = dict(x=1.5, n=7, on=True, z=1 + 2j, list=np.array([1.0, np.nan]), flags=np.array([[1, 2], [3, 4]]),
                      waves=np.array([1j, 2.0]))

        class Many(White):
            def state_from_parameters(self, parameters, reference):
                return BlockState(dict(parameters), noise=white(reference.settings, 1, 1.0))

            def initial_sample(self, residual, noise, *, rng):
                return self.state_from_parameters(values, residual)

            def sample(self, residual, noise, current, *, rng):
                return self.state_from_parameters(current.parameters, residual)

        fit = self.fit(Many())
        fit.run(2)
        columns = fit._columns["noise"]
        self.assertEqual(columns.names, [
            "x", "n", "on", "z.real", "z.imag", "list[0]", "list[1]", "flags[0,0]", "flags[0,1]", "flags[1,0]",
            "flags[1,1]", "waves[0].real", "waves[0].imag", "waves[1].real", "waves[1].imag"])
        again = self.fit(Many())
        again.prepare()
        for key, value in again.states["noise"].parameters.items():
            np.testing.assert_array_equal(value, values[key])
            self.assertEqual(np.asarray(value).dtype.kind, np.asarray(values[key]).dtype.kind)


class ContractTest(FitTest):
    def test_the_second_name_is_the_same_class(self):
        self.assertTrue(issubclass(EnchiladaOrchestrator, SingleWalkerTestGlobalFit))
        self.assertEqual(set(vars(EnchiladaOrchestrator)) - {"__module__", "__doc__", "__firstlineno__",
                                                             "__static_attributes__"}, set())

    def test_what_is_refused_when_a_block_is_added(self):
        fit = self.fit(Sine())
        for text, bad, kwargs in (("needs a name", dict(name=""), {}), ("already", dict(), {}),
                                  ("role", dict(name="x", role="both"), {}),
                                  ("no method sample", dict(name="x", sample=None), {}),
                                  ("data_domain", dict(name="x"), dict(data_domain="time"))):
            with self.subTest(text), self.assertRaisesRegex((ValueError, TypeError), text):
                fit.add_block(_with(Sine(), bad), **kwargs)
        fit.add_block(White())
        fit.prepare()
        with self.assertRaisesRegex(RuntimeError, "before the fit starts"):
            fit.add_block(Sine("late"))

    def test_what_is_refused_when_a_block_returns(self):
        nan = np.full((1, 64, 64), np.nan)
        grid = WDMSettings(64, 64, DT, force_backend="cpu")
        other = WDMSettings(32, 128, DT, force_backend="cpu")
        good = {"amplitude": 1.0}
        for text, returned in (
            ("must return a BlockState", (1.0, 2.0)),
            ("a noise matrix, but the role", BlockState(good, noise=white(grid, 1, 1.0))),
            ("signal with numbers that are not finite", BlockState(good, WDMSignal(nan, grid))),
            ("the data have", BlockState(good, WDMSignal(np.zeros((2, 64, 64)), grid))),
            ("names, shapes or types", BlockState({"amplitude": 1.0, "phase": 2.0})),
            ("names, shapes or types", BlockState({"amplitude": np.ones(2)})),
            ("numbers as its value", BlockState({"amplitude": "one"})),
        ):
            fit = self.fit(White(), _with(Sine(), dict(sample=lambda *a, **k: returned)), name="x")
            with self.subTest(text), self.assertRaisesRegex((ValueError, TypeError), text):
                fit.run(1, store=False)
        for text, noise in (("no noise matrix, but the role", None), ("on their grid", white(other, 1, 1.0)),
                            ("the data need", white(grid, 2, 1.0))):
            fit = self.fit(_with(White(), dict(sample=lambda *a, **k: BlockState({"variance": 1.0}, noise=noise))))
            with self.subTest(text), self.assertRaisesRegex(ValueError, text):
                fit.run(1, store=False)

    def test_the_grid_and_the_number_of_walkers(self):
        with self.assertRaisesRegex(ValueError, "4096 samples, which is not nf = 100"):
            self.fit(nf=100)
        with self.assertRaisesRegex(TypeError, "dt"):
            SingleWalkerTestGlobalFit(make_data())
        with self.assertRaisesRegex(ValueError, "one walker"):
            self.fit(Sine(), nwalkers=2).prepare()

    def test_what_a_block_gets(self):
        seen, residuals = {}, {}

        def spy(block):
            def sample(residual, noise, current, *, rng):
                seen[block.name] = None if noise is None else float(noise.sens_mat[0, 0, 1, 0]) / DT
                residuals[block.name] = residual
                return current
            return _with(block, dict(sample=sample))

        def level(name, variance):
            return spy(_with(White(), dict(name=name, initial_sample=lambda residual, noise, *, rng: White(
                ).state_from_parameters({"variance": variance}, residual))))

        fit = self.fit(level("a", 1.0), spy(Sine()), level("b", 2.0), name="two")
        fit.run(1)
        self.assertEqual(seen, {"a": 2.0, "sine": 3.0, "b": 1.0})
        # the data, without the signals of the others
        settings = residuals["sine"].settings
        data = TDSignal(make_data(), TDSettings(4096, DT, force_backend="cpu")).transform(settings).arr
        np.testing.assert_allclose(residuals["sine"].arr, data, atol=1e-10)
        np.testing.assert_allclose(residuals["a"].arr, data - fit.contribution("sine").arr, atol=1e-10)
        self.fit(level("a", 1.0), name="one").run(1)
        self.assertIsNone(seen["a"])

    def test_without_a_noise_block_the_noise_is_that_of_the_blank_fit(self):
        data = 1e-21 * make_data(3, n=64 * 128)
        fit = self.fit(Sine("s"), data=data, min_freq=3e-3, max_freq=2e-2)
        fit.run(2)
        settings = fit.residual().settings
        self.assertGreater(settings.ind_min_f, 1)
        want = np.asarray(XYZ2SensitivityMatrix(settings, model="scirdv1").sens_mat)
        np.testing.assert_allclose(fit.covariance.sens_mat, want, rtol=1e-6)


@unittest.skipIf(cupy is None, "needs a GPU")
class GPUTest(FitTest):
    def test_the_same_run_with_arrays_on_the_gpu(self):
        blocks = [White(), Sine()] + ([TheirSine("theirs", 0.011)] if HAS_ENCHILADA else [])
        seen = []
        blocks[1] = _with(Sine(), dict(template=lambda amplitude, reference: (
            seen.append(type(reference.arr)), Sine().template(amplitude, reference))[1]))
        cpu = self.chain(self.fit(*blocks, name="cpu"), 5)
        self.assertEqual(set(seen), {np.ndarray})
        seen.clear()
        gpu = self.chain(self.fit(*blocks, data=cupy.asarray(make_data()), use_gpu=True, name="gpu"), 5)
        self.assertEqual(set(seen), {cupy.ndarray})
        for name, parameters in cpu.items():
            for key, chain in parameters.items():
                np.testing.assert_allclose(gpu[name][key], chain, rtol=1e-9)


def _with(block, changes):
    for key, value in changes.items():
        setattr(block, key, value)
    return block


if __name__ == "__main__":
    unittest.main()

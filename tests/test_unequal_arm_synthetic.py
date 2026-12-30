"""Unequal arms without a delay table: the arm lengths come from the run's orbits.

The fit and the synthetic noise use the same light travel times, so that the noise has the
covariance the fit assumes. The mojito path, which reads the delays from the NOISE brick, is
in ``test_unequal_arm_wiring.py``.
"""

import logging
import tempfile
import types
import unittest

import numpy as np

from lisatools.detector import EqualArmlengthOrbits, ESAOrbits
from lisatools.domains import TDSettings, TDSignal, WDMSettings
from lisatools.globalfit.engine import GeneralSetup
from lisatools.globalfit.stock import erebor
from lisatools.globalfit.stock.erebor.injections import (
    SyntheticDataProcessor,
    SyntheticNoiseProcessingStep,
)
from lisatools.sensitivity import (
    CompositeSensitivityBackend,
    InstrumentNoise,
    LinkDelayTable,
    UnequalArmInstrumentNoise,
    generate_correlated_instrument_noise_td,
    link_delays_of_span,
)

DAY = 86400.0
T0 = 10000.0
LEVELS = (15e-12, 3e-15)
NF, NT, DT = 720, 480, 5.0          # 20 days, layers of one hour
SPAN = NF * NT * DT


def grid(min_freq=2.5e-4, max_freq=2.2e-2):
    return WDMSettings(NF, NT, DT, t0=T0, min_freq=min_freq, max_freq=max_freq,
                       force_backend="cpu")


def covariance(settings, ltts=None, method="layer_calibrated", levels=LEVELS):
    """The fit's instrument covariance ``(3, 3, Nf, Nt)``."""
    unequal = {} if ltts is None else dict(
        instrument_component_cls=UnequalArmInstrumentNoise,
        instrument_component_kwargs=dict(ltts=ltts))
    backend = CompositeSensitivityBackend(settings, tdi_generation=2, wdm_psd_method=method,
                                          **unequal)
    return np.real(np.asarray(backend("model", levels).sens_mat))


def whitened(data, cov, edge=20):
    """Mean of ``w w^T`` over the pixels, with ``w`` the data whitened by ``cov``: the
    identity when the data have that covariance. The edges are left out, as in the fits: a
    stream whose arms have moved does not join up with its start, and the transform is
    periodic."""
    data, cov = data[:, :, edge:-edge], cov[:, :, :, edge:-edge]
    root = np.linalg.cholesky(np.moveaxis(cov, (0, 1), (-2, -1)))
    w = np.linalg.solve(root, np.moveaxis(data, 0, -1)[..., None])[..., 0].reshape(-1, 3)
    return w.T @ w / w.shape[0]


def breathing_table():
    """Six different delays, moving by one per cent within the data."""
    t = T0 + np.linspace(0.0, SPAN, 400)
    base = 8.339 * np.array([1.006, 0.994, 1.001, 1.0012, 0.9941, 1.0063])
    return LinkDelayTable(t, base * (1.0 + 0.01 * (t[:, None] - T0) / SPAN), data_t0=T0)


class DelaysFromOrbitsTest(unittest.TestCase):
    def test_equal_arms_are_six_constant_and_equal_delays(self):
        ltts = link_delays_of_span(EqualArmlengthOrbits(), T0, SPAN)
        self.assertEqual(ltts.shape, (6,))
        # up to the Sagnac effect, which the two directions of an arm have with
        # opposite signs
        np.testing.assert_allclose(ltts, 2.5e9 / 299792458.0, rtol=2e-4)
        np.testing.assert_allclose(ltts[[0, 1, 2]] + ltts[[5, 4, 3]], 5e9 / 299792458.0,
                                   rtol=1e-6)
        year = link_delays_of_span(EqualArmlengthOrbits(), T0, 720 * DAY)
        self.assertEqual(year.shape, (6,))

    def test_unequal_arms_give_the_delays_of_the_orbits(self):
        orbits = ESAOrbits()
        table = link_delays_of_span(orbits, T0, SPAN)
        self.assertIsInstance(table, LinkDelayTable)
        self.assertFalse(orbits.configured)          # the 2 GB grid was not built
        self.assertLessEqual(table.t[0], T0)
        self.assertGreaterEqual(table.t[-1], T0 + SPAN)
        used = ESAOrbits(t_arr=np.arange(0.0, T0 + SPAN + DAY, 600.0),
                         linear_interp_setup=False)
        k = 1234
        for i, link in enumerate((12, 23, 31, 13, 32, 21)):
            want = float(np.interp(table.t[k], used.t, used.ltt[:, used.LINKS.index(link)]))
            self.assertAlmostEqual(table.ltts[k, i], want, places=9)
            self.assertAlmostEqual(
                float(used.get_light_travel_times(float(table.t[k]), link)), want, places=9)
        # the same delays through an orbits object that is already in use
        again = link_delays_of_span(used, T0, SPAN)
        np.testing.assert_allclose(again.ltts, table.ltts, rtol=1e-9)

    def test_orbits_may_end_with_the_last_sample(self):
        """The table of a data file has no entry for the end of the last sample."""
        t = np.arange(0.0, T0 + SPAN, 100.0)
        orbits = ESAOrbits(t_arr=t, linear_interp_setup=False)
        orbits.t                                  # in use from here on
        table = link_delays_of_span(orbits, T0, SPAN)
        self.assertGreater(float(table.ltts.min()), 8.0)
        self.assertAlmostEqual(table.ltts[-1, 0], table.ltts[-2, 0], places=5)

    def test_data_beyond_the_orbits_are_refused(self):
        with self.assertRaisesRegex(ValueError, "no arm lengths for part of the data"):
            link_delays_of_span(ESAOrbits(), T0, 40 * 365.25 * DAY)


class CovarianceTest(unittest.TestCase):
    def test_equal_delays_reproduce_the_equal_arm_model(self):
        """Element by element, relative to the diagonal of the same pixel."""
        settings = grid()
        ltts = link_delays_of_span(EqualArmlengthOrbits(), T0, SPAN)
        for method in ("fold", "layer_calibrated"):
            with self.subTest(method=method):
                old = covariance(settings, None, method)
                new = covariance(settings, ltts, method)
                scale = np.sqrt(np.einsum("iift->ift", old))
                error = np.abs(new - old) / (scale[:, None] * scale[None])
                self.assertLess(error.max(), 1e-5)

    def test_unequal_arms_put_power_into_the_null_combination(self):
        """Around 1 mHz ``T = (X + Y + Z) / sqrt(3)`` cancels the acceleration noise only
        when the arms are equal."""
        settings = grid(7e-4, 1.5e-3)
        quiet_laser = (1e-16, 3e-15)
        power = lambda c: c.sum(axis=(0, 1)) / (3 * c[0, 0])
        equal = power(covariance(settings, levels=quiet_laser))
        unequal = power(covariance(settings, link_delays_of_span(ESAOrbits(), T0, SPAN),
                                   levels=quiet_laser))
        self.assertGreater(float((unequal / equal).min()), 30.0)
        self.assertGreater(float(unequal.min()), 1e-5)


class DrawTest(unittest.TestCase):
    """A synthetic draw has the covariance of the model; 0.5 % is one standard error."""

    def off_with_equal_arms(self, data_on):
        """The control: at low frequency the equal-arm model misses the null channel."""
        low = grid(4e-4, 2e-3)
        self.assertGreater(whitened(data_on(low), covariance(low)).max(), 1.5)   # 2 % error

    def to_wdm(self, x, settings):
        td = TDSignal(x, TDSettings(x.shape[-1], DT, t0=T0, force_backend="cpu"))
        return np.asarray(td.wdmtransform(settings).arr)

    def test_time_domain_draw_with_moving_arms(self):
        settings, table = grid(), breathing_table()
        x = generate_correlated_instrument_noise_td(
            NF * NT, DT, Soms_d=LEVELS[0], Sa_a=LEVELS[1], tdi_generation=2, seed=3, ltts=table)
        self.assertEqual(x.shape, (3, NF * NT))
        data = self.to_wdm(x, settings)
        np.testing.assert_allclose(whitened(data, covariance(settings, table)), np.eye(3),
                                   atol=0.03)
        self.off_with_equal_arms(lambda low: self.to_wdm(x, low))

    def test_time_domain_draw_is_the_old_one_for_equal_arms(self):
        kwargs = dict(Soms_d=LEVELS[0], Sa_a=LEVELS[1], tdi_generation=2, seed=5)
        old = generate_correlated_instrument_noise_td(4096, DT, **kwargs)
        new = generate_correlated_instrument_noise_td(
            4096, DT, ltts=link_delays_of_span(EqualArmlengthOrbits(), T0, 4096 * DT), **kwargs)
        # the last factor of the decomposition is nearly zero for equal arms
        self.assertLess(np.abs(new - old).max(), 1e-3 * old.std())

    def test_wavelet_domain_draw(self):
        settings = grid()
        step = SyntheticNoiseProcessingStep(
            Tobs=SPAN, dt=DT, psd_injection=LEVELS, seed=1, t_start=T0, verbose=False,
            orbits=ESAOrbits(), unequal_arm=True, wdm_psd_method="layer_calibrated")
        data_on = lambda settings: np.asarray(step.pour(settings).arr)
        data = data_on(settings)
        cov = covariance(settings, link_delays_of_span(ESAOrbits(), T0, SPAN))
        np.testing.assert_allclose(whitened(data, cov), np.eye(3), atol=0.03)
        self.off_with_equal_arms(data_on)

    def test_the_combined_synthetic_stream_uses_the_same_delays(self):
        none = np.empty((0, 14)), np.empty((0, 11)), np.empty((0, 11))
        kwargs = dict(Tobs=4096 * DT, dt=DT, t_start=T0,
                      emri_injection_params_full_basis=none[0],
                      sobbh_injection_params_full_basis=none[1],
                      mbh_injection_params_sampling_basis=none[2],
                      add_instrument_noise=True, noise_seed=9, verbose=False)
        orbits = ESAOrbits()
        got = SyntheticDataProcessor(orbits=orbits, unequal_arm=True, **kwargs).data
        want = generate_correlated_instrument_noise_td(
            4096, DT, Soms_d=15e-12, Sa_a=3e-15, tdi_generation=2, seed=9,
            ltts=link_delays_of_span(orbits, T0, 4096 * DT))
        np.testing.assert_allclose(got, want, rtol=1e-12)


class WiringTest(unittest.TestCase):
    def synthetic(self, **kwargs):
        fit = erebor.all_sources(lite=True, data_mode="synthetic", **kwargs)
        gs = fit.general
        fit.finalize_general(gs)
        return fit, gs

    def test_unequal_arms_are_the_default_everywhere(self):
        self.assertTrue(erebor.all_sources().general.unequal_arm)
        self.assertTrue(erebor.noise_only().general.unequal_arm)

    def test_synthetic_data_take_the_delays_of_the_orbits(self):
        fit, gs = self.synthetic()
        self.assertIs(fit.psd.instrument_component_cls, UnequalArmInstrumentNoise)
        kwargs = dict(gs.sensitivity_init_kwargs)
        self.assertTrue(kwargs["instrument_component_kwargs"]["ltts_from_orbits"])
        engine = types.SimpleNamespace(data_t0=T0, Tobs=SPAN, orbits=ESAOrbits(),
                                       logger=logging.getLogger("unequal-arm-test"))
        out = GeneralSetup._resolve_deferred_noise_model(engine, kwargs)
        table = out["instrument_component_kwargs"]["ltts"]
        self.assertIsInstance(table, LinkDelayTable)
        self.assertNotIn("ltts_from_orbits", out["instrument_component_kwargs"])
        self.assertTrue(engine.noise_model_identity["unequal_arm"])
        self.assertTrue(engine.noise_model_identity["ltts_digest"])

    def test_the_processors_get_the_run_s_orbits(self):
        orbits = ESAOrbits()
        fit = erebor.all_sources(lite=True, data_mode="synthetic")
        fit.general.orbits = orbits
        gs = fit.make_general_settings()
        specs = {cls.__name__: kw for cls, kw in gs.processor_init_kwargs["processor_specs"]}
        orbits = specs["SyntheticDataProcessor"]["orbits"]
        self.assertIsInstance(orbits, ESAOrbits)
        self.assertEqual(orbits.frame, "icrs")  # as the sky angles
        self.assertTrue(specs["SyntheticDataProcessor"]["unequal_arm"])
        self.assertIs(specs["SyntheticGBProcessingStep"]["orbits"], orbits)

    def test_a_fixed_noise_model_gets_the_arm_lengths_too(self):
        fit = erebor.all_sources(lite=True, data_mode="synthetic")
        fit.remove_branch("psd")
        fit.finalize_general(fit.general)
        kwargs = fit.general.sensitivity_init_kwargs
        self.assertIs(kwargs["instrument_component_cls"], UnequalArmInstrumentNoise)
        self.assertTrue(kwargs["instrument_component_kwargs"]["ltts_from_orbits"])

    def test_it_can_be_switched_off(self):
        fit, gs = self.synthetic(unequal_arm=False)
        self.assertIsNone(gs.sensitivity_init_kwargs.get("instrument_component_cls"))

    def test_a_noise_class_of_your_own_stays(self):
        fit = erebor.all_sources(lite=True, data_mode="synthetic")
        fit.psd.instrument_component_cls = InstrumentNoise
        fit.finalize_general(fit.general)
        self.assertIs(fit.psd.instrument_component_cls, InstrumentNoise)
        self.assertFalse(fit.psd.instrument_component_kwargs)


class BuiltFitTest(unittest.TestCase):
    def test_the_fit_models_the_noise_it_was_given(self):
        """Build a synthetic noise fit on unequal orbits, and whiten its data with its own
        covariance at the injected levels."""
        with tempfile.TemporaryDirectory() as folder:
            fit = erebor.noise_only(lite=True, data_mode="synthetic", file_store_dir=folder,
                                    wdm_psd_method="layer_calibrated")
            fit.general.orbits = ESAOrbits()
            general = fit.build_general()
            component = general.sensitivity_init_kwargs["instrument_component_kwargs"]
            self.assertIsInstance(component["ltts"], LinkDelayTable)
            data = np.asarray(general.input_data_residual_array.arr)
            gs = fit.general
            model = general.sensitivity_backend("fit", gs.psd_injection,
                                                galfor_params=gs.galfor_injection)
            cov = np.real(np.asarray(model.sens_mat))
            np.testing.assert_allclose(whitened(data, cov), np.eye(3), atol=0.03)


if __name__ == "__main__":
    unittest.main()

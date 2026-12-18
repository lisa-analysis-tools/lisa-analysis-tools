"""The resolvability prior of the GB moves (``GBResolvabilitySettings`` in ``gbspecialmove``).

The source prior is pi_0 w(rho) / Z(C), with the Hill weight w = rho^k / (rho^k + rho_50^k) of the optimal SNR at the
walker's noise and Z the mean of w under pi_0 over the full prior. These tests check the weight, its closed-form mean
over a log-uniform amplitude, the value checks of the settings, ln Z per walker and its draws (GBResolvability), the
terms in the moves, and the block-level setting of the run configuration.
"""

import os
import unittest
from unittest import mock

import numpy as np
from scipy.special import log_expit

from lisatools.globalfit.moves.gbspecialmove import (
    GBResolvability,
    GBResolvabilitySettings,
    log_resolvability,
    resolvability_amplitude_mean,
)

from .test_gbspecial_flow_stft import NTEMPS, NWALKERS, _have_gbgpu_stft, build_fixture
from .test_l2d_gb import _GBConfig

# Amplitude range of the production GB prior (erebor-priors mojitolight): ln A uniform on [10^-23.5, 10^-20]
LOG_AMP_MIN, LOG_AMP_MAX = np.log(10**-23.5), np.log(10**-20.0)


class LogResolvabilityTest(unittest.TestCase):
    def setUp(self):
        self.settings = GBResolvabilitySettings(enabled=True)

    def test_matches_log_expit(self):
        snr = np.logspace(-3, 3, 2001)
        expected = log_expit(self.settings.slope * np.log(snr / self.settings.snr_50))
        np.testing.assert_allclose(log_resolvability(snr**2, self.settings), expected, rtol=0.0, atol=1e-12)

    def test_half_at_snr_50(self):
        value = log_resolvability(np.array([self.settings.snr_50**2]), self.settings)[0]
        self.assertAlmostEqual(value, np.log(0.5), places=14)

    def test_finite_at_zero_norm(self):
        # * A template the kernel dropped has h_h = 0; its ln w must stay finite.
        self.assertTrue(np.isfinite(log_resolvability(np.array([0.0]), self.settings)[0]))

    @unittest.skipUnless(
        __import__("importlib").util.find_spec("cupy") is not None, "cupy is not installed"
    )
    def test_cupy_matches_numpy(self):
        import cupy

        try:
            cupy.cuda.runtime.getDeviceCount()
        except cupy.cuda.runtime.CUDARuntimeError:
            self.skipTest("no CUDA device")
        h_h = np.logspace(-6, 6, 1001)
        np.testing.assert_allclose(
            cupy.asnumpy(log_resolvability(cupy.asarray(h_h), self.settings, xp=cupy)),
            log_resolvability(h_h, self.settings),
            rtol=0.0, atol=1e-12,
        )


class AmplitudeMeanTest(unittest.TestCase):
    def setUp(self):
        self.settings = GBResolvabilitySettings(enabled=True)

    def test_matches_monte_carlo(self):
        rng = np.random.default_rng(20261215)
        log_amp = rng.uniform(LOG_AMP_MIN, LOG_AMP_MAX, 2_000_000)
        # * rho_1 that puts rho_50 at the middle of the range, near the top and near the bottom
        for log_unit_snr in (np.log(3.5) + 21.5 * np.log(10), 54.1, 52.0):
            weights = np.exp(log_resolvability(np.exp(2.0 * (log_amp + log_unit_snr)), self.settings))
            standard_error = weights.std() / np.sqrt(weights.size)
            closed = resolvability_amplitude_mean(2.0 * log_unit_snr, self.settings, LOG_AMP_MIN, LOG_AMP_MAX)
            self.assertLess(abs(closed - weights.mean()), 4.0 * standard_error)

    def test_limits(self):
        # * Far below the range every draw has w = 0, far above w = 1.
        means = resolvability_amplitude_mean(np.array([0.0, 300.0]), self.settings, LOG_AMP_MIN, LOG_AMP_MAX)
        self.assertLess(means[0], 1e-100)
        self.assertAlmostEqual(means[1], 1.0, places=12)

    def test_step_limit(self):
        # * A steep weight is a step at rho_50: the mean is the share of the ln A range above the step.
        steep = GBResolvabilitySettings(enabled=True, slope=1e4)
        log_unit_snr = np.log(steep.snr_50) - 0.5 * (LOG_AMP_MIN + LOG_AMP_MAX)
        mean = resolvability_amplitude_mean(2.0 * log_unit_snr, steep, LOG_AMP_MIN, LOG_AMP_MAX)
        self.assertAlmostEqual(float(mean), 0.5, places=6)


class SettingsTest(unittest.TestCase):
    def test_defaults(self):
        settings = GBResolvabilitySettings()
        self.assertFalse(settings.enabled)
        self.assertEqual((settings.snr_50, settings.slope, settings.normalise), (3.5, 10.0, True))

    def test_value_checks(self):
        for bad in (
            dict(enabled=1), dict(normalise="yes"), dict(snr_50=0.0), dict(slope=-1.0), dict(slope=np.inf),
            dict(z_pilot_draws_per_band=1), dict(z_num_draws=2.5), dict(z_min_draws_per_band=1), dict(z_seed=-1),
        ):
            with self.subTest(**{key: repr(value) for key, value in bad.items()}):
                with self.assertRaises(ValueError):
                    GBResolvabilitySettings(**bad)


@unittest.skipUnless(_have_gbgpu_stft(), "requires gbgpu.gbcomps.STFTGBComputations")
class NormalisationTest(unittest.TestCase):
    """ln Z per walker (GBResolvability) on the small STFT fixture of ``test_gbspecial_flow_stft`` (CPU).

    The fixture's sources have an SNR of 9 to 180, so rho_50 = 40 puts Z well inside (0, 1).
    """

    SNR_50 = 40.0

    def settings(self, **changes):
        return GBResolvabilitySettings(**{
            "enabled": True, "snr_50": self.SNR_50, "z_pilot_draws_per_band": 50, "z_num_draws": 400, **changes})

    def make_move(self, fixture, resolvability=None):
        from lisatools.globalfit.moves.gbspecialmove import GBSpecialRJPriorMove

        move = GBSpecialRJPriorMove(
            *fixture["move_args"], is_rj_prop=True, name="rj_resolvability", resolvability=resolvability,
            **{**fixture["move_kwargs"], "rj_proposal_distribution": fixture["priors"]},
        )
        move.temperature_control = fixture["temperature_control"]
        move.time = 0
        # * set by propose; update reads it
        move.nwalkers, move.ntemps = NWALKERS, NTEMPS
        return move

    def test_restart_gives_the_same_values(self):
        fixture = build_fixture()
        move = self.make_move(fixture)
        first, second = GBResolvability(self.settings()), GBResolvability(self.settings())
        first.update(move, fixture["model"])
        second.update(move, fixture["model"])
        np.testing.assert_array_equal(first.draws_phys, second.draws_phys)
        np.testing.assert_array_equal(first.log_z, second.log_z)
        self.assertEqual(first.log_z.shape, (NWALKERS,))
        self.assertTrue(np.all((first.log_z < 0.0) & (first.log_z > np.log(1e-3))))

    def test_draws_leave_the_run_stream_alone(self):
        fixture = build_fixture()
        before = np.random.get_state()
        GBResolvability(self.settings()).build_draws(
            fixture["priors"]["gb"], fixture["transform"], fixture["band_edges"])
        after = np.random.get_state()
        np.testing.assert_array_equal(before[1], after[1])
        self.assertEqual(before[2], after[2])

    def test_matches_a_band_by_band_sum(self):
        # * Recompute ln Z without the tiling: per walker, per band, at three times the draws' amplitude.
        fixture = build_fixture()
        move = self.make_move(fixture)
        resolvability = GBResolvability(self.settings())
        resolvability.update(move, fixture["model"])
        engine, scale = move._likelihood_engine, 3.0
        bands = np.unique(resolvability.draw_bands)
        expected = np.zeros(NWALKERS)
        for walker in range(NWALKERS):
            for share, band in zip(resolvability.band_shares, bands):
                params = resolvability.draws_phys[resolvability.draw_bands == band].copy()
                params[:, 0] *= scale
                rows = np.full(params.shape[0], walker, dtype=np.int32)
                engine.get_ll(fixture["acs"], params, data_index=rows, noise_index=rows, N_vals=None,
                              waveform_kwargs=move.waveform_kwargs)
                log_unit_snr2 = np.log(engine.h_h_out.real) - 2.0 * (resolvability.log_amp_ref + np.log(scale))
                expected[walker] += share * np.mean(resolvability_amplitude_mean(
                    log_unit_snr2, resolvability.settings, *resolvability.log_amp_bounds))
        np.testing.assert_allclose(resolvability.log_z, np.log(expected), rtol=0.0, atol=1e-10)

    def test_follows_each_walkers_noise(self):
        # * Scaling the inverse covariance of one walker by s moves its ln rho_1^2 by ln s and leaves the others.
        fixture = build_fixture()
        move = self.make_move(fixture)
        resolvability = GBResolvability(self.settings())
        resolvability.update(move, fixture["model"])
        before_snr2, before_log_z = resolvability.log_unit_snr2.copy(), resolvability.log_z.copy()
        walker, scale = 1, 0.25
        fixture["acs"].linear_psd_arr[0].reshape(NWALKERS, -1)[walker] *= scale
        resolvability.update(move, fixture["model"])
        shift = np.zeros((NWALKERS, 1))
        shift[walker] = np.log(scale)
        np.testing.assert_allclose(resolvability.log_unit_snr2, before_snr2 + shift, rtol=0.0, atol=1e-9)
        others = np.arange(NWALKERS) != walker
        np.testing.assert_array_equal(resolvability.log_z[others], before_log_z[others])
        self.assertLess(resolvability.log_z[walker], before_log_z[walker])

    def test_error_estimate_covers_more_draws(self):
        fixture = build_fixture()
        move = self.make_move(fixture)
        few, many = GBResolvability(self.settings()), GBResolvability(self.settings(z_num_draws=6000))
        few.update(move, fixture["model"])
        many.update(move, fixture["model"])
        combined = np.sqrt(few.log_z_error**2 + many.log_z_error**2)
        self.assertTrue(np.all(few.log_z_error > many.log_z_error))
        self.assertTrue(np.all(np.abs(few.log_z - many.log_z) < 4.0 * combined), (few.log_z - many.log_z) / combined)

    def test_allocation_follows_the_pilot_spread(self):
        # * The counts are the Neyman counts of the pilot: n_c ~ p_c s_c, with the floor.
        fixture = build_fixture()
        move = self.make_move(fixture)
        resolvability = GBResolvability(self.settings())
        resolvability.update(move, fixture["model"])
        pilot = GBResolvability(self.settings())
        pilot.build_draws(fixture["priors"]["gb"], fixture["transform"], fixture["band_edges"])
        pilot_snr2, _ = pilot._score(move, fixture["model"], [0])
        _, variances = pilot.band_statistics(
            resolvability_amplitude_mean(pilot_snr2, pilot.settings, *pilot.log_amp_bounds))
        weights = pilot.band_shares * np.sqrt(variances[0])
        np.testing.assert_array_equal(resolvability.band_counts, pilot.neyman_counts(np.sqrt(variances[0])))
        self.assertEqual(int(np.argmax(resolvability.band_counts)), int(np.argmax(weights)))
        self.assertLessEqual(abs(int(resolvability.band_counts.sum()) - 400), 2 * weights.size)

    def test_allocation_file_keeps_the_draws(self):
        import tempfile

        fixture = build_fixture()
        move = self.make_move(fixture)
        with tempfile.TemporaryDirectory() as folder:
            path = f"{folder}/artifacts/resolvability_z_allocation.npz"
            first = GBResolvability(self.settings(z_allocation_file=path))
            first.update(move, fixture["model"])
            self.assertIn("written to", first.allocation_source)
            # * The restart: a new object reads the counts, makes no pilot, and rebuilds the same draws.
            second = GBResolvability(self.settings(z_allocation_file=path))
            with mock.patch.object(GBResolvability, "_score", wraps=second._score) as scored:
                second.update(move, fixture["model"])
            self.assertEqual(scored.call_count, 1)
            self.assertIn("read from", second.allocation_source)
            np.testing.assert_array_equal(first.draws_phys, second.draws_phys)
            np.testing.assert_array_equal(first.log_z, second.log_z)
            # * A file made with other settings is refused.
            with self.assertRaises(ValueError):
                GBResolvability(self.settings(z_allocation_file=path, z_num_draws=500)).update(move, fixture["model"])

    def test_propose_updates_only_when_enabled(self):
        fixture = build_fixture()
        enabled, disabled = GBResolvability(self.settings()), GBResolvability(self.settings(enabled=False))
        for resolvability, expected_updates in ((enabled, 1), (disabled, 0)):
            move = self.make_move(fixture, resolvability)
            move.propose(fixture["model"], fixture["state"])
            self.assertEqual(resolvability.num_updates, expected_updates)

    def test_move_takes_only_the_shared_object(self):
        with self.assertRaises(TypeError):
            self.make_move(build_fixture(), resolvability=self.settings())


class SweepTermsTest(unittest.TestCase):
    """The resolvability table in the swap sweep (``sweep_tempering_rows``), on hand-made rows."""

    def sweep(self, res_prior_values, log_uniform, num_temps=2):
        from lisatools.globalfit.moves.gbspecialmove import sweep_tempering_rows

        nleaves_max = 10
        return sweep_tempering_rows(
            np.zeros((1, num_temps, num_temps)), np.ones((1, num_temps)), np.full((1, num_temps - 1), log_uniform),
            np.zeros(1, dtype=int), np.arange(num_temps)[None, :], np.full((1, num_temps), 2),
            np.full((num_temps, num_temps), 5), nleaves_max, np.arange(nleaves_max + 1, dtype=float),
            res_prior_values=res_prior_values,
        )

    def test_prior_decides_the_swap(self):
        # * Equal counts, zero likelihood change: the swap goes with the change of the table, +1 or -1 against 0.5.
        for change, expected in ((1.0, True), (-1.0, False)):
            table = np.zeros((1, 2, 2))
            table[0, 0, 1] = change
            _, accepted = self.sweep(table, 0.5)
            self.assertEqual(bool(accepted[0, 0]), expected)

    def test_unreachable_entries_are_not_read(self):
        # * Column j reaches t <= j + 1: with three temperatures (t = 2, j = 0) is never read.
        rng = np.random.default_rng(3)
        table = rng.normal(size=(1, 3, 3))
        outcomes = []
        for filler in (0.0, 1e300, -1e300):
            filled = table.copy()
            filled[0, 2, 0] = filler
            outcomes.append(self.sweep(filled, -0.1, num_temps=3))
        for columns, accepted in outcomes[1:]:
            np.testing.assert_array_equal(columns, outcomes[0][0])
            np.testing.assert_array_equal(accepted, outcomes[0][1])


@unittest.skipUnless(_have_gbgpu_stft(), "requires gbgpu.gbcomps.STFTGBComputations")
class MoveTermsTest(unittest.TestCase):
    """The resolvability terms in the GB moves, on the small STFT fixture (CPU)."""

    SNR_50 = 40.0
    SEED = 11

    def settings(self, **changes):
        return GBResolvabilitySettings(**{
            "enabled": True, "snr_50": self.SNR_50, "z_pilot_draws_per_band": 20, "z_num_draws": 100, **changes})

    def make_move(self, fixture, resolvability=None, split_merge=False, run_swaps=True):
        from lisatools.globalfit.moves.gbspecialmove import GBFStatSplitMergeRJMove, GBSpecialRJPriorMove

        move_class = GBFStatSplitMergeRJMove if split_merge else GBSpecialRJPriorMove
        windows = {"stft_store_windows": fixture["windows"]} if "windows" in fixture else {}
        move = move_class(
            *fixture["move_args"], is_rj_prop=True, name="rj_resolvability_terms", resolvability=resolvability,
            **{**fixture["move_kwargs"], "rj_proposal_distribution": fixture["priors"], "run_swaps": run_swaps,
               **windows},
        )
        move.temperature_control = fixture["temperature_control"]
        move.time = 0
        return move

    @staticmethod
    def walker_noise_fixture(dffr=False):
        # * Each walker its own noise level, so that the swap terms between walkers differ. The split and merge move
        # * takes the DFFR response only, so it runs on the DFFR fixture of test_gb_update_order.
        from .test_gb_update_order import build_dffr_fixture

        fixture = build_dffr_fixture() if dffr else build_fixture()
        rows = fixture["acs"].linear_psd_arr[0].reshape(NWALKERS, -1)
        for walker in range(NWALKERS):
            rows[walker] *= 1.0 + 0.4 * walker
        return fixture

    def seeded_propose(self, move, fixture):
        np.random.seed(self.SEED)
        new_state, accepted = move.propose(fixture["model"], fixture["state"])
        return new_state, accepted

    def test_switched_off_changes_nothing(self):
        outcomes = []
        for resolvability in (None, GBResolvability(self.settings(enabled=False))):
            fixture = self.walker_noise_fixture()
            new_state, accepted = self.seeded_propose(self.make_move(fixture, resolvability), fixture)
            outcomes.append((new_state.branches["gb"].coords.copy(), new_state.branches["gb"].inds.copy(),
                             np.asarray(new_state.log_like).copy(), np.asarray(accepted).copy()))
        for first, second in zip(*outcomes):
            np.testing.assert_array_equal(first, second)

    def test_swap_table_matches_direct_norms(self):
        from lisatools.utils.utility import asnumpy

        fixture = self.walker_noise_fixture()
        resolvability = GBResolvability(self.settings())
        move = self.make_move(fixture, resolvability)
        captured = []
        table_method = move._tempering_res_prior_table

        def capture(band_sorter, buffer_obj, chunk_slots, chunk_specials, chunk_walkers):
            table = table_method(band_sorter, buffer_obj, chunk_slots, chunk_specials, chunk_walkers)
            captured.append((table, chunk_specials.copy(), chunk_walkers.copy(),
                             asnumpy(band_sorter.special_band_inds).copy(), asnumpy(band_sorter.inds).copy(),
                             asnumpy(band_sorter.coords).copy()))
            return table

        move._tempering_res_prior_table = capture
        self.seeded_propose(move, fixture)
        self.assertTrue(captured, "the swap pass computed no resolvability table")

        engine, settings, log_z = move._likelihood_engine, resolvability.settings, resolvability.log_z
        num_checked = 0
        for table, specials, walkers, source_specials, alive, coords in captured:
            num_rows, num_temps = specials.shape
            for row in range(num_rows):
                for column in range(num_temps):
                    sources = np.flatnonzero(alive & (source_specials == specials[row, column]))
                    params = move.parameter_transforms.both_transforms(coords[sources])
                    for target in range(num_temps):
                        value = table[row, target, column]
                        if target > column + 1:
                            self.assertTrue(np.isnan(value))
                            continue
                        expected = -len(sources) * log_z[walkers[row, target]]
                        if len(sources):
                            index = np.full(len(sources), walkers[row, target], dtype=np.int32)
                            engine.get_ll(fixture["acs"], params, data_index=index, noise_index=index, N_vals=None,
                                          waveform_kwargs=move.waveform_kwargs)
                            expected += np.sum(log_resolvability(engine.h_h_out.real, settings))
                            num_checked += 1
                        self.assertAlmostEqual(value, expected, delta=1e-8 * max(1.0, abs(expected)))
        self.assertGreater(num_checked, 0)

    def test_moves_run_with_the_prior(self):
        for split_merge in (False, True):
            with self.subTest(split_merge=split_merge):
                fixture = self.walker_noise_fixture(dffr=split_merge)
                resolvability = GBResolvability(self.settings())
                new_state, _ = self.seeded_propose(self.make_move(fixture, resolvability, split_merge), fixture)
                self.assertTrue(np.all(np.isfinite(new_state.log_like)))
                self.assertEqual(resolvability.num_updates, 1)

    def test_split_merge_term_matches_direct_norms(self):
        # * Weak sources (the noise scale of test_gb_update_order) so that splits and merges pass their gates.
        from lisatools.utils.utility import asnumpy

        from .test_gb_update_order import WEAK_SOURCES_INVC_SCALE
        from .test_gbspecial_flow_stft import INVC_SCALE

        fixture = self.walker_noise_fixture(dffr=True)
        fixture["acs"].linear_psd_arr[0][:] *= WEAK_SOURCES_INVC_SCALE / INVC_SCALE
        resolvability = GBResolvability(self.settings(snr_50=3.5))
        move = self.make_move(fixture, resolvability, split_merge=True, run_swaps=False)
        captured = []
        changes_method = move._likelihood_changes

        def capture(buffer_obj, picked, proposal):
            delta_ll = changes_method(buffer_obj, picked, proposal)
            captured.append({name: asnumpy(value).copy() for name, value in proposal.items()
                             if name in ("ok", "split", "old_primary", "middle", "last", "log_resolvability")}
                            | {"walkers": asnumpy(picked["walker_inds"]).copy()})
            return delta_ll

        move._likelihood_changes = capture
        self.seeded_propose(move, fixture)
        engine, settings, log_z = move._likelihood_engine, resolvability.settings, resolvability.log_z

        def log_weights(points, walkers):
            index = np.asarray(walkers, dtype=np.int32)
            engine.get_ll(fixture["acs"], move.parameter_transforms.both_transforms(points), data_index=index,
                          noise_index=index, N_vals=None, waveform_kwargs=move.waveform_kwargs)
            return log_resolvability(engine.h_h_out.real, settings)

        num_checked = 0
        for proposal in captured:
            rows = np.flatnonzero(proposal["ok"])
            if rows.size == 0:
                continue
            walkers, split = proposal["walkers"][rows], proposal["split"][rows]
            middle = log_weights(proposal["middle"][rows], walkers) - log_z[walkers]
            expected = (log_weights(proposal["last"][rows], walkers) - log_weights(proposal["old_primary"][rows], walkers)
                        + np.where(split, middle, -middle))
            np.testing.assert_allclose(proposal["log_resolvability"][rows], expected, rtol=0.0, atol=1e-8)
            num_checked += rows.size
        self.assertGreater(num_checked, 0, "no split or merge passed its gates")

    def test_classic_swaps_refuse_the_prior(self):
        fixture = build_fixture()
        move = self.make_move(fixture, GBResolvability(self.settings()))
        move.TEMPERING_CROSS_TERMS = False
        with self.assertRaises(NotImplementedError):
            self.seeded_propose(move, fixture)


class BlockSettingTest(_GBConfig):
    """The block-level ``resolvability`` mapping of the gb block, and the one object the builders make from it."""

    def test_mapping_becomes_the_settings(self):
        from lisatools.globalfit.stock.l2d.blocks.gb import block_resolvability_settings

        block = self.config({"resolvability": {"enabled": True, "snr_50": 4.0}}).blocks["gb"]
        self.assertEqual(block_resolvability_settings(block), GBResolvabilitySettings(enabled=True, snr_50=4.0))
        self.assertIsNone(block_resolvability_settings(self.config().blocks["gb"]))

    def test_mapping_is_checked_at_load(self):
        self.assertConfigError("does not accept", {"resolvability": {"snr50": 4.0}})
        self.assertConfigError("resolvability: ", {"resolvability": {"enabled": True, "slope": -1.0}})

    def test_moves_cannot_set_their_own(self):
        pe_move = {"class": "GBSpecialRJPriorMove", "kwargs": {"resolvability": None}}
        self.assertConfigError("filled in by the builder", {"pe_move": pe_move})

    def test_builder_object(self):
        from lisatools.globalfit.recipe import RESOLVABILITY_ALLOCATION_FILE, make_gb_resolvability

        artifacts = os.path.join(str(self.run_dir), "run_artifacts")
        self.assertIsNone(make_gb_resolvability(None, artifacts))
        self.assertIsNone(make_gb_resolvability(GBResolvabilitySettings(), artifacts))
        made = make_gb_resolvability(GBResolvabilitySettings(enabled=True), artifacts)
        self.assertIsInstance(made, GBResolvability)
        self.assertEqual(made.settings.z_allocation_file, os.path.join(artifacts, RESOLVABILITY_ALLOCATION_FILE))
        own = make_gb_resolvability(GBResolvabilitySettings(enabled=True, z_allocation_file="own.npz"), artifacts)
        self.assertEqual(own.settings.z_allocation_file, "own.npz")


if __name__ == "__main__":
    unittest.main()

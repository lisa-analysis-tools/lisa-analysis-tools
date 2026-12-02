"""Seeding the walkers of a source around several points (the modes of its posterior): ``multimodal=True`` of a
``point_estimate`` search. The toy model and fixtures are those of ``test_search_info_matrix``."""

from __future__ import annotations

import os
import tempfile
import unittest
from unittest import mock

import numpy as np

from types import SimpleNamespace

from lisatools.globalfit import infomatrix
from lisatools.globalfit.searches import BaseSearchInterface, MBHBSearchInterface, seed_from_search_interfaces
from tests.test_search_info_matrix import (
    BRANCH,
    NDIM,
    POINTS,
    SEARCH_LOGGER,
    IdentityTransform,
    SearchInfoMatrixCase,
    ToyInterface,
    ToyWaveform,
)

# two leaves in the toy basis (amp, phi): 3 modes and 2 modes
MODES = [np.array([[1.5, 0.4], [1.5, 3.5], [1.6, 5.0]]), np.array([[2.2, 1.0], [2.2, 4.1]])]
PADDED = np.full((2, 3, NDIM), np.nan)
PADDED[0], PADDED[1, :2] = MODES


class FiniteOnlyTransform(IdentityTransform):
    """An inverse transform that refuses NaN, as a real one may."""

    @staticmethod
    def both_inverse_transforms(params):
        assert np.isfinite(params).all(), "padding reached the transform"
        return params


class MultimodalCase(SearchInfoMatrixCase):
    def new_folder(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        return folder.name

    def write_directory(self, modes=MODES):
        """One file per leaf; returns the directory."""
        folder = self.new_folder()
        for leaf, points in enumerate(modes):
            np.save(os.path.join(folder, f"candidate_{leaf}.npy"), points)
        return folder

    def write_single_file(self, array=PADDED):
        """All the leaves in one array, NaN rows as padding; returns the file."""
        path = os.path.join(self.new_folder(), "modes.npy")
        np.save(path, array)
        return path

    def make_multimodal(self, search_path=None, spread=1e-4, **kwargs):
        kwargs.setdefault("multimodal", True)
        return self.make_interface(
            spread=spread, search_path=self.write_directory() if search_path is None else search_path, **kwargs
        )


class ReadTest(MultimodalCase):
    def check_padded(self, result):
        self.assertEqual(result.shape, (2, 3, NDIM))
        np.testing.assert_array_equal(result[0], MODES[0])
        np.testing.assert_array_equal(result[1, :2], MODES[1])
        self.assertTrue(np.isnan(result[1, 2]).all())

    def test_directory_is_padded_not_subsampled(self):
        self.check_padded(self.make_multimodal().read_samples_from_file())

    def test_single_file_with_nan_padding(self):
        self.check_padded(self.make_multimodal(self.write_single_file()).read_samples_from_file())

    def test_one_d_file_is_one_mode(self):
        folder = self.write_directory([MODES[0][0]])
        self.assertEqual(self.make_multimodal(folder).read_samples_from_file().shape, (1, 1, NDIM))

    def test_padding_does_not_reach_the_transform(self):
        interface = ToyInterface(
            search_type="point_estimate", spread=1e-4, transform=FiniteOnlyTransform(), multimodal=True,
            search_path=self.write_single_file(),
        )
        self.check_padded(interface.read_samples_from_file())

    def test_mode_mask(self):
        np.testing.assert_array_equal(
            BaseSearchInterface.mode_mask(PADDED), [[True, True, True], [True, True, False]]
        )

    def test_partly_nan_row_is_refused(self):
        broken = PADDED.copy()
        broken[1, 1, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "leaf 1.*row 1"):
            BaseSearchInterface.mode_mask(broken)
        with self.assertRaisesRegex(ValueError, "modes.npy.*leaf 1.*row 1"):
            self.make_multimodal(self.write_single_file(broken)).read_samples_from_file()

    def test_leaf_without_modes_is_refused(self):
        empty = PADDED.copy()
        empty[1] = np.nan
        with self.assertRaisesRegex(ValueError, "leaf 1"):
            BaseSearchInterface.mode_mask(empty)

    def test_multimodal_needs_point_estimate(self):
        for search_type in ("samples", "catalog", "prior"):
            with self.assertRaisesRegex(ValueError, "multimodal"):
                self.make_interface(search_type=search_type, spread=0.1, multimodal=True)

    def test_multimodal_refuses_an_eryn_backend(self):
        # the samples of a chain are not modes
        with self.assertRaisesRegex(ValueError, "multimodal.*eryn"):
            self.make_multimodal(is_eryn_backend=True)

    def test_without_the_flag_sources_are_still_subsampled(self):
        interface = self.make_interface(search_type="samples", spread=None, search_path=self.write_directory())
        with self.assertLogs(SEARCH_LOGGER, level="WARNING"):
            self.assertEqual(interface.read_samples_from_file().shape, (2, 2, NDIM))


class AssignmentTest(unittest.TestCase):
    assign = staticmethod(BaseSearchInterface.assign_walkers_to_modes)

    def counts(self, num_walkers, num_modes, seed=0):
        np.random.seed(seed)
        return np.bincount(self.assign(num_walkers, num_modes), minlength=num_modes)

    def test_even_split(self):
        np.testing.assert_array_equal(self.counts(24, 8), np.full(8, 3))

    def test_remainder_goes_to_distinct_modes(self):
        np.testing.assert_array_equal(np.sort(self.counts(20, 8)), [2, 2, 2, 2, 3, 3, 3, 3])

    def test_which_modes_get_the_extra_is_random(self):
        had_three = np.zeros(8, dtype=bool)
        for seed in range(50):
            had_three |= self.counts(20, 8, seed) == 3
        self.assertTrue(had_three.all())

    def test_labels_are_shuffled_over_walkers(self):
        np.random.seed(0)
        first = self.assign(24, 8)
        np.random.seed(1)
        self.assertFalse(np.array_equal(first, self.assign(24, 8)))
        self.assertFalse(np.array_equal(first, np.arange(24) % 8))

    def test_fewer_walkers_than_modes(self):
        np.random.seed(0)
        labels = self.assign(3, 8)
        self.assertEqual(len(set(labels.tolist())), 3)
        self.assertTrue(((labels >= 0) & (labels < 8)).all())

    def test_one_mode_leaves_the_random_stream_alone(self):
        np.random.seed(7)
        expected = np.random.rand()
        np.random.seed(7)
        labels = self.assign(10, 1)
        self.assertEqual(np.random.rand(), expected)
        np.testing.assert_array_equal(labels, np.zeros(10, dtype=int))


class CovarianceTest(MultimodalCase):
    BETAS = np.array([1.0, 0.25])

    def test_numeric_spread_is_one_per_leaf(self):
        covs = self.make_multimodal(spread=0.1).covariances_from_spread(self.curr, PADDED, self.BETAS)
        np.testing.assert_allclose(covs, np.tile(0.01 * np.eye(NDIM), (2, 1, 1)))

    def test_info_matrix_shape_and_padding(self):
        covs = self.make_multimodal(spread="info_matrix").covariances_from_spread(self.curr, PADDED, self.BETAS)
        self.assertEqual(covs.shape, (2, 2, 3, NDIM, NDIM))
        self.assertTrue(np.isnan(covs[:, 1, 2]).all())
        self.assertTrue(np.isfinite(covs[:, 0]).all() and np.isfinite(covs[:, 1, :2]).all())

    def test_each_mode_is_the_covariance_at_its_own_point(self):
        covs = self.make_multimodal(spread="info_matrix").info_matrix_covariances(self.curr, PADDED, self.BETAS)
        for leaf, mode in ((0, 0), (0, 1), (0, 2), (1, 0), (1, 1)):
            self.setUp()  # a new generator: no cached steps
            alone = self.make_interface().info_matrix_covariances(self.curr, PADDED[leaf, mode][None], self.BETAS)
            # the first mode of a source is the one-point call; the others reuse its steps, a small difference
            # (atol: the off-diagonal terms are zero up to rounding, ~1e-17 against variances ~1e-5)
            if mode == 0:
                np.testing.assert_allclose(covs[:, leaf, mode], alone[:, 0], rtol=1e-12)
            else:
                np.testing.assert_allclose(covs[:, leaf, mode], alone[:, 0], rtol=0.05, atol=1e-12)

    def test_one_generator_call_per_mode_with_the_source_index(self):
        self.make_multimodal(spread="info_matrix").info_matrix_covariances(self.curr, PADDED, self.BETAS)
        self.assertEqual(self.gen.leaves, [0, 0, 0, 1, 1])
        self.assertEqual(self.gen.caps, [True] * 5)

    def test_steps_are_estimated_once_per_source(self):
        with mock.patch.object(infomatrix, "estimate_eps", wraps=infomatrix.estimate_eps) as estimate, \
                mock.patch.object(self.gen, "clear") as clear:
            self.make_multimodal(spread="info_matrix").info_matrix_covariances(self.curr, PADDED, self.BETAS)
        self.assertEqual(estimate.call_count, 2)  # the first mode of each of the two sources
        clear.assert_not_called()

    def test_a_failing_mode_takes_the_fallback(self):
        points = np.array([[[1.5, 0.4], [2.5, 3.5], [1.6, 5.0]]])  # the second mode (amp 2.5) fails
        curr = self.make_curr(signal_gen=ToyWaveform(self.settings, fail_above=2.0))
        interface = self.make_multimodal(spread="info_matrix", fallback_spread=0.05)
        with self.assertLogs(SEARCH_LOGGER, level="WARNING") as logs:
            covs = interface.info_matrix_covariances(curr, points, self.BETAS)
        self.assertRegex(logs.records[0].getMessage(), rf"{BRANCH}.*source 0, mode 1.*2\.5")
        self.assertEqual(interface.fallback_leaves, [(0, 1)])
        np.testing.assert_allclose(covs[0, 0, 1], 0.0025 * np.eye(NDIM))
        np.testing.assert_allclose(covs[1, 0, 1], 0.0025 * np.eye(NDIM) / 0.25)
        self.assertTrue((np.diag(covs[0, 0, 0]) < 1e-3).all() and (np.diag(covs[0, 0, 2]) < 1e-3).all())

    def test_two_d_input_is_unchanged(self):
        interface = self.make_interface()
        covs = interface.info_matrix_covariances(self.curr, POINTS, self.BETAS)
        self.assertEqual(covs.shape, (2, 2, NDIM, NDIM))
        self.assertEqual(interface.fallback_leaves, [])
        self.assertEqual(self.gen.leaves, [0, 1])


def every_mode():
    return [(temp, leaf, mode) for temp in range(2) for leaf in range(2) for mode in range(len(MODES[leaf]))]


class DrawTest(MultimodalCase):
    TIGHT = np.tile(1e-8 * np.eye(NDIM), (2, 1, 1))

    def setUp(self):
        super().setUp()
        self.interface = self.make_multimodal()

    def draw(self, points=PADDED, covariances=None, num_walkers=12, betas=(1.0, 1.0), seed=3):
        np.random.seed(seed)
        return self.interface.draw_from_point_value(
            starting_points=points,
            covariances=self.TIGHT[: len(points)] if covariances is None else covariances,
            num_walkers=num_walkers,
            priors=self.priors,
            betas=None if betas is None else np.asarray(betas),
        )

    @staticmethod
    def nearest_mode(draws, points):
        """(num_temps, num_walkers, num_leaves): the row of the leaf's nearest mode, and the distance to it."""
        distance = np.linalg.norm(draws[:, :, :, None, :] - points[None, None], axis=-1)
        distance = np.where(np.isnan(distance), np.inf, distance)
        return distance.argmin(axis=-1), distance.min(axis=-1)

    def test_every_walker_sits_on_its_mode(self):
        draws = self.draw()
        self.assertEqual(draws.shape, (2, 12, 2, NDIM))
        nearest, distance = self.nearest_mode(draws, PADDED)
        np.testing.assert_array_equal(nearest, self.interface.mode_labels)
        self.assertTrue((distance < 1e-3).all())

    def test_even_split_per_temperature_and_leaf(self):
        self.draw()
        labels = self.interface.mode_labels
        for temp in range(2):
            np.testing.assert_array_equal(np.bincount(labels[temp, :, 0], minlength=3), [4, 4, 4])
            np.testing.assert_array_equal(np.bincount(labels[temp, :, 1], minlength=3), [6, 6, 0])  # no padding row

    def test_assignments_differ_between_temperatures(self):
        differ = False
        for seed in range(5):
            self.draw(seed=seed)
            differ |= not np.array_equal(self.interface.mode_labels[0, :, 0], self.interface.mode_labels[1, :, 0])
        self.assertTrue(differ)

    def test_per_mode_covariances_are_used_as_they_are(self):
        covs = np.full((2, 2, 3, NDIM, NDIM), np.nan)
        for temp, leaf, mode in every_mode():
            covs[temp, leaf, mode] = 1e-8 * (1 + temp + 10 * mode) * np.eye(NDIM)
        draws = self.draw(covariances=covs, num_walkers=3000, betas=(1.0, 0.25))
        labels = self.interface.mode_labels
        for temp, leaf, mode in every_mode():
            walkers = draws[temp, labels[temp, :, leaf] == mode, leaf]
            variance = ((walkers - MODES[leaf][mode]) ** 2).mean(axis=0)
            np.testing.assert_allclose(variance, 1e-8 * (1 + temp + 10 * mode), rtol=0.2)  # no 1 / beta on top

    def test_per_leaf_covariance_is_divided_by_beta(self):
        draws = self.draw(num_walkers=3000, betas=(1.0, 0.25))
        _, distance = self.nearest_mode(draws, PADDED)
        variance = (distance**2).mean(axis=1) / NDIM  # (num_temps, num_leaves)
        np.testing.assert_allclose(variance[0], 1e-8, rtol=0.2)
        np.testing.assert_allclose(variance[1], 4e-8, rtol=0.2)

    def test_walkers_cut_by_the_prior_are_redrawn_from_the_same_mode(self):
        points = np.array([[[0.5 + 1e-4, 1.0], [1.5, 4.0]]])  # the first mode sits on the lower edge of amp
        draws = self.draw(points, covariances=np.array([1e-6 * np.eye(NDIM)]), num_walkers=200)
        self.assertTrue(self.inside_prior(draws))
        nearest, distance = self.nearest_mode(draws, points)
        np.testing.assert_array_equal(nearest, self.interface.mode_labels)
        np.testing.assert_array_equal(np.bincount(nearest[0, :, 0]), [100, 100])
        self.assertTrue((distance < 0.02).all())
        self.assertTrue((self.interface.resample_passes > 0).all())

    def test_a_mode_outside_the_prior_is_named(self):
        points = np.array([[[1.5, 1.0], [5.0, 4.0]]])  # amp 5 is outside the prior
        with self.assertRaisesRegex(RuntimeError, r"leaf=0.*modes \[1\].*outside prior support"):
            self.draw(points)

    def test_fewer_walkers_than_modes_warns(self):
        with self.assertLogs(SEARCH_LOGGER, level="WARNING") as logs:
            draws = self.draw(num_walkers=2)
        self.assertEqual(len(logs.records), 1)  # leaf 0 has 3 modes; leaf 1 has 2
        self.assertRegex(logs.records[0].getMessage(), "leaf 0 has 3 modes for 2 walkers")
        self.assertTrue(np.isfinite(draws).all())

    def test_wrong_covariance_shape_is_refused(self):
        with self.assertRaisesRegex(ValueError, "with modes"):
            self.draw(covariances=np.tile(1e-8 * np.eye(NDIM), (2, 2, 1, 1)))
        with self.assertRaisesRegex(ValueError, "3 temperatures"):
            self.draw(covariances=np.tile(1e-8 * np.eye(NDIM), (3, 2, 3, 1, 1)))

    def test_one_mode_per_source_keeps_the_random_stream(self):
        """One mode per source draws exactly what one point per source does (whose stream
        ``test_per_leaf_covariances_are_divided_by_beta_as_before`` pins)."""
        covs = np.array([np.diag([1e-6, 4e-6]), np.diag([9e-6, 1e-6])])
        plain = self.draw(POINTS, covs, betas=(1.0, 0.25), seed=11)
        np.testing.assert_array_equal(self.draw(POINTS[:, None], covs, betas=(1.0, 0.25), seed=11), plain)
        per_mode = (covs[None] / np.array([1.0, 0.25])[:, None, None, None])[:, :, None]
        np.testing.assert_array_equal(self.draw(POINTS[:, None], per_mode, betas=(1.0, 0.25), seed=11), plain)
        np.testing.assert_array_equal(self.interface.mode_labels, np.zeros((2, 12, 2), dtype=int))


class EndToEndTest(MultimodalCase):
    NUM_WALKERS = 60
    BETAS = np.array([1.0, 0.25])

    def check(self, draws):
        self.assertEqual(draws.shape, (2, self.NUM_WALKERS, 2, NDIM))
        self.assertTrue(self.inside_prior(draws))
        for leaf, modes in enumerate(MODES):
            distance = np.linalg.norm(draws[0, :, leaf, None] - modes[None], axis=-1)  # (walkers, modes), cold
            np.testing.assert_array_equal(
                np.bincount(distance.argmin(axis=1)), np.full(len(modes), self.NUM_WALKERS // len(modes))
            )
            self.assertTrue((distance.min(axis=1) < 0.05).all())

    def test_generate_initial_draws_numeric_spread(self):
        np.random.seed(5)
        interface = self.make_multimodal()
        self.check(interface.generate_initial_draws(self.curr, self.NUM_WALKERS, self.BETAS, priors=self.priors))
        self.assertEqual(self.gen.leaves, [])

    def test_generate_initial_draws_info_matrix(self):
        np.random.seed(5)
        interface = self.make_multimodal(spread="info_matrix")
        self.check(interface.generate_initial_draws(self.curr, self.NUM_WALKERS, self.BETAS, priors=self.priors))
        self.assertEqual(self.gen.leaves, [0, 0, 0, 1, 1])

    def test_periodic_modes_are_wrapped(self):
        folder = self.write_directory([np.array([[1.5, 2 * np.pi + 0.3], [1.5, 3.5]])])
        np.random.seed(5)
        draws = self.make_multimodal(folder).generate_initial_draws(self.curr, 20, self.BETAS, priors=self.priors)
        phi = draws[0, :, 0, 1]
        self.assertEqual(int((np.abs(phi - 0.3) < 1e-2).sum()), 10)
        self.assertEqual(int((np.abs(phi - 3.5) < 1e-2).sum()), 10)

    def test_seeding_fills_the_state(self):
        ntemps, nleaves_max = 3, 4
        state = SimpleNamespace(
            branches_coords={BRANCH: np.zeros((ntemps, self.NUM_WALKERS, nleaves_max, NDIM))},
            branches_inds={BRANCH: np.zeros((ntemps, self.NUM_WALKERS, nleaves_max), dtype=bool)},
        )
        np.random.seed(5)
        seed_from_search_interfaces(self.curr, state, {BRANCH: self.make_multimodal()}, self.priors, ntemps)
        inds = state.branches_inds[BRANCH]
        self.assertTrue(inds[:, :, :2].all())
        self.assertFalse(inds[:, :, 2:].any())
        self.check(state.branches_coords[BRANCH][:2, :, :2])

    def test_without_the_flag_several_rows_are_refused(self):
        interface = self.make_interface(spread=1e-4, search_path=self.write_directory())
        with self.assertLogs(SEARCH_LOGGER, level="WARNING"), self.assertRaisesRegex(ValueError, "multimodal=True"):
            interface.generate_initial_draws(self.curr, 8, self.BETAS, priors=self.priors)

    def test_one_mode_per_source_matches_the_unimodal_path(self):
        draws = []
        for multimodal in (False, True):
            self.setUp()  # a new generator: the same steps are estimated
            np.random.seed(5)
            interface = self.make_interface(multimodal=multimodal)  # info_matrix, the one-point file
            draws.append(interface.generate_initial_draws(self.curr, 16, self.BETAS, priors=self.priors))
        np.testing.assert_array_equal(draws[0], draws[1])


CANDIDATES = "/data/asantini/globalfit/erebor_org_setup/search_results/mbh/candidates_with_multimodality"


class RawRows:
    """A transform that leaves the 11 physical MBH columns as they are: the files are read without a waveform."""

    input_basis = [f"p{i}" for i in range(11)]
    ndim = ndim_full = 11

    @staticmethod
    def both_inverse_transforms(params):
        return params


@unittest.skipUnless(os.path.isdir(CANDIDATES), "the MBH search candidates are not on this machine")
class RealCandidatesTest(unittest.TestCase):
    def test_real_candidate_files(self):
        interface = MBHBSearchInterface(
            search_type="point_estimate", multimodal=True, spread=1e-3, transform=RawRows(), search_path=CANDIDATES
        )
        points = interface.read_samples_from_file()
        self.assertEqual(points.shape, (20, 8, 11))
        modes = interface.mode_mask(points)
        self.assertEqual(int(modes.sum()), 75)
        self.assertEqual((int(modes.sum(axis=1).min()), int(modes.sum(axis=1).max())), (2, 8))


if __name__ == "__main__":
    unittest.main()

"""Seeding the walkers of a source around several points (the modes of its posterior): ``multimodal=True`` of a
``point_estimate`` search. The toy model and fixtures are those of ``test_search_info_matrix``."""

from __future__ import annotations

import os
import tempfile
import unittest
from unittest import mock

import numpy as np

from lisatools.globalfit.searches import BaseSearchInterface
from tests.test_search_info_matrix import (
    BRANCH,
    NDIM,
    POINTS,
    SEARCH_LOGGER,
    IdentityTransform,
    SearchInfoMatrixCase,
    ToyInterface,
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

    def test_without_the_flag_sources_are_still_subsampled(self):
        interface = self.make_interface(search_type="samples", spread=None, search_path=self.write_directory())
        with self.assertLogs(SEARCH_LOGGER, level="WARNING"):
            self.assertEqual(interface.read_samples_from_file().shape, (2, 2, NDIM))


class AssignmentTest(unittest.TestCase):
    assign = staticmethod(BaseSearchInterface.assign_walkers_to_modes) if hasattr(
        BaseSearchInterface, "assign_walkers_to_modes") else None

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


if __name__ == "__main__":
    unittest.main()

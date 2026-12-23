"""Sample files written from the seeding of a search interface, and read back by a ``samples`` search.

``write_seed_samples`` draws the walkers a ``catalog`` or ``point_estimate`` search would seed with (here with the
information-matrix covariance of the toy packet of ``test_search_info_matrix``) and saves them in the waveform
basis, one file per source. The toy transform scales a parameter, adds a filled column and changes the order, so
a file is not the sampling basis.
"""

from __future__ import annotations

import os
import tempfile

import numpy as np

from lisatools.globalfit.searches import ROUND_TRIP_TOLERANCE
from tests.test_search_info_matrix import (
    BASIS, BRANCH, NDIM, POINTS, SEARCH_LOGGER, SearchInfoMatrixCase, ToyInterface, ToyWaveform,
)


class FileTransform:
    """Sampling basis (amp, phi) and file columns (1000 amp, 1, phi)."""

    input_basis = BASIS
    ndim = NDIM
    ndim_full = NDIM + 1

    @staticmethod
    def both_transforms(params):
        params = np.asarray(params)
        return np.stack([1e3 * params[..., 0], np.ones(params.shape[:-1]), params[..., 1]], axis=-1)

    @staticmethod
    def both_inverse_transforms(params):
        return np.stack([params[..., 0] / 1e3, params[..., 2]], axis=-1)


class ShiftedInverseTransform(FileTransform):
    """An inverse that does not undo the forward map: the amplitude comes back 1e-3 higher (0.2 of its spread)."""

    @staticmethod
    def both_inverse_transforms(params):
        return FileTransform.both_inverse_transforms(params) + np.array([1e-3, 0.0])


class FileInterface(ToyInterface):
    """The toy interface with catalogue rows in the file columns, as the EMRI catalogue rows are."""

    def unpack_catalog_entries(self, catalog_entry, curr):
        return FileTransform.both_transforms(np.array([catalog_entry[name] for name in BASIS]))


class SeedSamplesCase(SearchInfoMatrixCase):
    def setUp(self):
        super().setUp()
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.target = os.path.join(folder.name, "seeds")

    def make_interface(self, search_type="catalog", spread="info_matrix", transform=None, **kwargs):
        kwargs.setdefault("periodic", {BRANCH: {"phi": 2 * np.pi}})
        return FileInterface(
            search_type=search_type, spread=spread, transform=transform or FileTransform(), **kwargs
        )

    def write(self, interface=None, num_samples=2000, seed=5, curr=None):
        np.random.seed(seed)
        interface = interface or self.make_interface()
        return interface.write_seed_samples(curr or self.curr, self.priors, self.target, num_samples=num_samples)

    def reader(self):
        return self.make_interface(search_type="samples", spread=None, search_path=self.target)


class WriteSeedSamplesTest(SeedSamplesCase):
    def test_one_file_per_source_in_the_waveform_basis(self):
        paths = self.write()
        names = ["toy_000_source_0.npy", "toy_001_source_1.npy"]
        self.assertEqual([os.path.basename(path) for path in paths], names)
        self.assertEqual(sorted(os.listdir(self.target)), names)
        for path in paths:
            rows = np.load(path)
            self.assertEqual(rows.shape, (2000, FileTransform.ndim_full))
            self.assertEqual(rows.dtype, np.float64)
            np.testing.assert_array_equal(rows[:, 1], 1.0)  # the filled column
            self.assertTrue(self.inside_prior(FileTransform.both_inverse_transforms(rows)))

    def test_files_hold_the_covariance_the_seeding_uses(self):
        paths = self.write()
        walkers = FileTransform.both_inverse_transforms(np.load(paths[0]))  # far from every prior edge
        cov = self.make_interface().info_matrix_covariances(self.curr, POINTS, np.ones(1))[0, 0]
        sigma = np.sqrt(np.diag(cov))
        np.testing.assert_allclose(walkers.mean(axis=0), POINTS[0], atol=0.1 * sigma.max())
        values, vectors = np.linalg.eigh(cov / np.outer(sigma, sigma))
        ratios = (((walkers - POINTS[0]) / sigma) @ vectors).var(axis=0) / values
        self.assertTrue(np.all((ratios > 0.85) & (ratios < 1.18)), ratios)

    def test_numeric_spread_and_point_estimate_write_too(self):
        points_file = os.path.join(os.path.dirname(self.target), "points.npy")
        np.save(points_file, FileTransform.both_transforms(POINTS))
        interface = self.make_interface("point_estimate", spread=[1e-3, 2e-3], search_path=points_file)
        paths = self.write(interface, num_samples=400)
        self.assertEqual([os.path.basename(path) for path in paths], ["toy_000.npy", "toy_001.npy"])  # no ids
        walkers = FileTransform.both_inverse_transforms(np.load(paths[0]))
        np.testing.assert_allclose(walkers.std(axis=0), [1e-3, 2e-3], rtol=0.15)  # a numeric spread is a sigma
        self.assertEqual(self.gen.leaves, [])  # no information matrix was computed

    def test_file_order_is_the_leaf_order_past_ten_sources(self):
        ids = [3, 7, 10, 11, 20, 21, 22, 100, 101, 102, 103, 104]
        amps = 0.6 + 0.2 * np.arange(len(ids))
        self.curr.general_info.catalogue = {BRANCH: {i: dict(amp=amp, phi=1.0) for i, amp in zip(ids, amps)}}
        paths = self.write(self.make_interface(spread=[1e-6, 1e-6]), num_samples=20)
        names = [os.path.basename(path) for path in paths]
        self.assertEqual(names[1], "toy_001_source_7.npy")
        self.assertEqual(names[2], "toy_002_source_10.npy")
        self.assertEqual(sorted(os.listdir(self.target)), names)  # the order a samples search reads them in
        samples = self.reader().read_samples_from_file(self.curr)
        np.testing.assert_allclose(samples[:, :, 0].mean(axis=1), amps, atol=0.01)

    def test_folder_with_sample_files_is_refused(self):
        os.makedirs(self.target)
        kept = os.path.join(self.target, "toy_000_source_0.npy")
        np.save(kept, np.zeros(3))
        with self.assertRaisesRegex(ValueError, "already holds.*toy_000_source_0.npy"):
            self.write()
        np.testing.assert_array_equal(np.load(kept), np.zeros(3))
        self.assertEqual(os.listdir(self.target), ["toy_000_source_0.npy"])

    def test_source_seeded_with_the_fallback_spread_is_refused(self):
        self.waveform = ToyWaveform(self.settings, fail_above=2.0)  # the second source (amp 2.2) has no matrix
        curr = self.make_curr()
        interface = self.make_interface(fallback_spread=[1e-3, 1e-3])
        with self.assertLogs(SEARCH_LOGGER, "WARNING"), self.assertRaisesRegex(ValueError, r"sources \[1\].*fallback_spread"):
            self.write(interface, curr=curr)
        self.assertFalse(os.path.exists(self.target))

    def test_search_without_points_is_refused(self):
        for search_type in ("prior", "samples"):
            kwargs = dict(search_path=self.target) if search_type == "samples" else {}
            interface = self.make_interface(search_type, spread=None, **kwargs)
            with self.assertRaisesRegex(ValueError, "catalog or point_estimate"):
                self.write(interface)
        self.assertFalse(os.path.exists(self.target))

    def test_round_trip_error_is_logged(self):
        with self.assertLogs(SEARCH_LOGGER, "INFO") as logs:
            self.write()
        lines = [line for line in logs.output if "round trip" in line]
        self.assertEqual(len(lines), len(POINTS))
        self.assertFalse(any(line.startswith("WARNING") for line in lines), lines)

    def test_inexact_inverse_is_warned_about(self):
        self.assertLess(ROUND_TRIP_TOLERANCE, 0.1)
        interface = self.make_interface(transform=ShiftedInverseTransform())
        with self.assertLogs(SEARCH_LOGGER, "WARNING") as logs:
            self.write(interface)
        warned = [line for line in logs.output if "round trip" in line]
        self.assertEqual(len(warned), len(POINTS), logs.output)


class ReadSeedSamplesTest(SeedSamplesCase):
    def test_samples_search_gives_the_walkers_back(self):
        paths = self.write()
        samples = self.reader().read_samples_from_file(self.curr)
        self.assertEqual(samples.shape, (len(POINTS), 2000, NDIM))
        for leaf, path in enumerate(paths):
            np.testing.assert_allclose(
                samples[leaf], FileTransform.both_inverse_transforms(np.load(path)), rtol=0, atol=1e-12
            )

    def test_samples_search_seeds_with_the_written_spread(self):
        paths = self.write()
        np.random.seed(3)
        draws = self.reader().generate_initial_draws(
            self.curr, 1000, np.array([1.0, 0.5]), num_leaves_max=len(POINTS), priors=self.priors
        )
        self.assertEqual(draws.shape, (2, 1000, len(POINTS), NDIM))
        self.assertTrue(self.inside_prior(draws))
        written = FileTransform.both_inverse_transforms(np.load(paths[0]))
        np.testing.assert_allclose(draws[0, :, 0].std(axis=0), written.std(axis=0), rtol=0.15)
        np.testing.assert_allclose(draws[0, :, 0].mean(axis=0), written.mean(axis=0), atol=0.2 * written.std(axis=0).max())

    def test_one_source_seeds_one_leaf(self):
        # * one file of one source for a branch of three leaves: the other two stay off, with a warning
        self.write()
        os.remove(os.path.join(self.target, "toy_001_source_1.npy"))
        np.random.seed(3)
        with self.assertLogs(SEARCH_LOGGER, "WARNING") as logs:
            draws = self.reader().generate_initial_draws(
                self.curr, 50, np.array([1.0, 0.5]), num_leaves_max=3, priors=self.priors
            )
        self.assertEqual(draws.shape, (2, 50, 1, NDIM))
        self.assertTrue(any("1 source" in line and "3 leaves" in line for line in logs.output), logs.output)

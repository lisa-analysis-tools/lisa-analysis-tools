"""The accumulated union of GBFStatRJMove (FStatUnion), the move's walker choice and freeze, and the gate defaults.

CPU only: the union and the move's methods run on light stand-ins, not on a built move.
"""

import os
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np

from lisatools.globalfit.moves.gbspecialmove import FStatSearchMemory, FStatUnion, GBFStatRJMove, GBFStatSettings
from lisatools.sampling.prior import FullGaussianMixtureModel

BIN_MHZ = 1e3 / (713 * 86400.0)  # 1 / Tobs in mHz for 713 days
NDIM = 8


def make_fit(band_id, f0_mhz, num_components=2, search_number=0, walker=0, offsets_bins=None, weights=None):
    """A fit dict as FStatUnion.fits_of_search makes it, with every component mean at ``f0_mhz``, or ``offsets_bins``
    away from it (one per component)."""
    mins, maxs = np.full(NDIM, -1.0), np.full(NDIM, 1.0)
    mins[1], maxs[1] = f0_mhz - 10 * BIN_MHZ, f0_mhz + 10 * BIN_MHZ
    if offsets_bins is not None:
        num_components = len(offsets_bins)
    means = np.zeros((num_components, NDIM))  # the box's middle in every column, so f0 = f0_mhz
    if offsets_bins is not None:
        means[:, 1] = np.asarray(offsets_bins) / 10.0  # the box reaches 10 bins to each side
    covs = np.repeat(0.01 * np.eye(NDIM)[None], num_components, axis=0)
    weights = np.full(num_components, 1.0 / num_components) if weights is None else np.asarray(weights, dtype=float)
    return dict(weights=weights, means=means, covs=covs,
                invcovs=np.linalg.inv(covs), dets=np.linalg.det(covs), mins=mins, maxs=maxs, band_id=band_id,
                low_mhz=f0_mhz - 20 * BIN_MHZ, high_mhz=f0_mhz + 20 * BIN_MHZ, search_number=search_number,
                walker=walker, largest_snr=7.5, threshold=7.09)


class GateDefaultsTest(unittest.TestCase):
    def test_defaults_and_value_rules(self):
        settings = GBFStatSettings()
        self.assertEqual((settings.snr_eff_threshold, settings.galfor_inflation_factor, settings.search_walker),
                         (6.5, 1.0, "random"))
        GBFStatSettings(search_walker="max_ll")
        with self.assertRaisesRegex(ValueError, "search_walker must be one of"):
            GBFStatSettings(search_walker="maxll")
        with self.assertRaisesRegex(ValueError, "galfor_inflation_factor must be positive"):
            GBFStatSettings(galfor_inflation_factor=0.0)

    def test_one_cut_in_every_band(self):
        settings = GBFStatSettings()
        snr = np.zeros((2, settings.nsteps_1, settings.nwalkers))
        _detected, thresholds, targets = GBFStatRJMove.detection_gate(
            snr, np.array([3e-3, 8e-3]), settings.snr_eff_threshold, settings.shutoff_high_frequency_threshold,
            settings.galfor_inflation_factor)
        np.testing.assert_allclose(targets, [6.5, 6.5])
        # * sqrt(6.5^2 + 8 - drop), drop = chi2(4) median of the smallest of 9600: 0.024
        np.testing.assert_allclose(thresholds, [7.087, 7.087], atol=1e-3)


class FStatUnionTest(unittest.TestCase):
    def bound(self, path=None, resume=False):
        union = FStatUnion(path, resume=resume)
        union.bind(BIN_MHZ)
        return union

    def test_groups_by_band_and_half_a_bin(self):
        union = self.bound()
        f0 = 3.0
        new = union.add_fits([make_fit(0, f0), make_fit(0, f0 + 0.3 * BIN_MHZ), make_fit(0, f0 + 0.8 * BIN_MHZ),
                              make_fit(1, f0)])
        self.assertEqual(new, 3)
        self.assertEqual((union.num_fits, union.num_groups, union.num_components), (4, 3, 8))
        self.assertEqual([fit["component_groups"].tolist() for fit in union._fits], [[0, 0], [0, 0], [1, 1], [2, 2]])
        # a later fit joins the nearest group of its band
        self.assertEqual(union.add_fits([make_fit(0, f0 + 0.7 * BIN_MHZ)]), 0)
        self.assertEqual(union._fits[-1]["component_groups"].tolist(), [1, 1])

    def test_a_fit_over_several_sources_is_cut_into_peaks(self):
        union = self.bound()
        # * components out of order: a main peak of two, a side peak 4 bins above; then a fit of the side source alone
        new = union.add_fits([make_fit(0, 3.0, offsets_bins=[4.0, 0.2, 0.0], weights=[0.1, 0.6, 0.3])])
        self.assertEqual((new, union._fits[0]["component_groups"].tolist()), (2, [1, 0, 0]))
        np.testing.assert_allclose([f0 for _band, f0 in union._anchors],
                                   [3.0 + 0.2 * BIN_MHZ * 0.6 / 0.9, 3.0 + 4.0 * BIN_MHZ], rtol=1e-12)
        # * alone, the fit keeps its own weights: the side peak is not raised to the weight of the main one
        np.testing.assert_allclose(union.component_weights()[0], [0.1, 0.6, 0.3])
        self.assertEqual(union.add_fits([make_fit(0, 3.0 + 4.1 * BIN_MHZ, 2)]), 0)
        weights = union.component_weights()
        # * mean shares 0.9 and (0.1 + 1) / 2 = 0.55; the second group splits equally between its two fits
        total = 0.9 + 0.55
        np.testing.assert_allclose(weights[0], [0.55 / 2 / total, 0.6 / total, 0.3 / total])
        np.testing.assert_allclose(weights[1], [0.55 / 4 / total, 0.55 / 4 / total])
        mixture = FullGaussianMixtureModel(*union.components(), use_cupy=False)
        np.testing.assert_allclose(np.asarray(mixture.weights), np.concatenate(weights))

    def test_weights_of_a_large_union_sum_to_one(self):
        rng = np.random.default_rng(3)
        union = self.bound()
        for search in range(30):
            count = int(rng.integers(1, 9))
            union.add_fits([make_fit(int(rng.integers(3)), 3.0, offsets_bins=rng.uniform(-9, 9, count),
                                     weights=rng.dirichlet(np.ones(count)), search_number=search)])
        weights = union.component_weights()
        self.assertAlmostEqual(sum(float(np.sum(part)) for part in weights), 1.0)
        self.assertTrue(all(np.all(part > 0.0) for part in weights))
        # * every component lies within half a bin of a neighbour of its peak, and a peak has one group per band
        for fit in union._fits:
            for group in set(fit["component_groups"].tolist()):
                self.assertEqual(union._anchors[group][0], fit["band_id"])

    def test_equal_weight_per_group_then_per_fit(self):
        union = self.bound()
        union.add_fits([make_fit(0, 3.0, 2), make_fit(0, 3.0, 3), make_fit(0, 3.0 + 2 * BIN_MHZ, 1)])
        mixture = FullGaussianMixtureModel(*union.components(), use_cupy=False)
        per_fit = np.bincount(np.asarray(mixture.indexing), weights=np.asarray(mixture.weights))
        # * two groups of 1/2: the first holds two fits of 1/4 each
        np.testing.assert_allclose(per_fit, [0.25, 0.25, 0.5])
        self.assertAlmostEqual(float(np.sum(mixture.weights)), 1.0)
        self.assertIsNone(self.bound().components())

    def test_freeze(self):
        union = self.bound()
        union.add_fits([make_fit(0, 3.0)])
        union.freeze()
        union.freeze()
        self.assertTrue(union.frozen)
        with self.assertRaisesRegex(ValueError, "frozen"):
            union.add_fits([make_fit(0, 3.0)])
        with self.assertRaisesRegex(ValueError, "not bound"):
            FStatUnion().add_fits([make_fit(0, 3.0)])

    def test_save_and_resume(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "fstat_union_fstat.npz")
            union = self.bound(path)
            union.add_fits([make_fit(0, 3.0, 2, 4, 1), make_fit(2, 3.1, 3, 4, 1)])
            union.add_fits([make_fit(0, 3.0 + 0.2 * BIN_MHZ, 1, 5, 6)])
            union.freeze()
            # * a fresh run refuses the file; a resumed one loads it whole
            with self.assertRaisesRegex(ValueError, "does not resume"):
                self.bound(path)
            loaded = self.bound(path, resume=True)
            self.assertTrue(loaded.frozen)
            self.assertEqual(loaded._anchors, union._anchors)
            for kept, read in zip(union._fits, loaded._fits):
                self.assertEqual(kept.keys(), read.keys())
                for key in kept:
                    np.testing.assert_array_equal(kept[key], read[key])
            for kept, read in zip(union.components(), loaded.components()):
                for kept_part, read_part in zip(kept, read):
                    np.testing.assert_array_equal(kept_part, read_part)
            with self.assertRaisesRegex(ValueError, "bin width"):
                FStatUnion(path, resume=True).bind(2 * BIN_MHZ)

    def test_empty_union_saves_and_loads(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "union.npz")
            self.bound(path).freeze()
            loaded = self.bound(path, resume=True)
            self.assertEqual((loaded.num_fits, loaded.num_groups, loaded.frozen), (0, 0, True))

    def test_fits_of_search_follow_the_masks(self):
        # * 4 bands, the second not searched; of the 3 searched the first and third pass, and of those the first fits
        fit = make_fit(7, 3.0, 2, 0, 0)
        components = [[fit[part]] for part in FStatUnion.PARTS]
        search = dict(
            bands=dict(ids=np.array([1, 2, 3, 4]), active=np.array([True, False, True, True]),
                       low_mhz=np.array([2.9, 3.0, 3.1, 3.2]), high_mhz=np.array([3.0, 3.1, 3.2, 3.3])),
            gate=dict(detected=np.array([True, False, True]), thresholds=np.array([7.1, 7.2, 7.3]),
                      snr=np.arange(3 * 6, dtype=float).reshape(3, 2, 3)),
            mixtures=dict(usable=np.array([True, False]), components=components),
            num_proposals=12, walker=5)
        (made,) = FStatUnion.fits_of_search(search)
        self.assertEqual((made["band_id"], made["low_mhz"], made["search_number"], made["walker"]), (1, 2.9, 12, 5))
        self.assertEqual((made["largest_snr"], made["threshold"]), (5.0, 7.1))
        np.testing.assert_array_equal(made["covs"], fit["covs"])


class MoveUnionTest(unittest.TestCase):
    """GBFStatRJMove's walker choice, freeze and union bookkeeping on a stand-in for the move."""

    def stand_in(self, search_walker="random", union=None):
        if union is None:
            union = FStatUnion()
            union.bind(BIN_MHZ)
        move = SimpleNamespace(fstat_union=union, name="gb fstat move", num_proposals=3, calls=[],
                               fstat_settings=GBFStatSettings(search_walker=search_walker),
                               rj_proposal_distribution=None, fstat_search_memory=None,
                               backend=SimpleNamespace(uses_cupy=False), priors="prior")
        move._use_union_proposal = lambda: move.calls.append("union proposal")
        return move

    def test_search_walker(self):
        holder = SimpleNamespace(likelihood=lambda: np.array([-5.0, -1.0, -3.0, -2.0]))
        move = self.stand_in("max_ll")
        model = SimpleNamespace(random=np.random.RandomState(1))
        self.assertEqual(GBFStatRJMove._search_walker(move, model, holder), 1)
        move = self.stand_in("random")
        draws = [GBFStatRJMove._search_walker(move, model, holder) for _ in range(4000)]
        self.assertEqual(sorted(set(draws)), [0, 1, 2, 3])
        np.testing.assert_allclose(np.bincount(draws) / len(draws), 0.25, atol=0.03)

    def test_apply_settings_freezes_once(self):
        move = self.stand_in()
        GBFStatRJMove.apply_settings(move)
        GBFStatRJMove.apply_settings(move, fix_search_part=False)
        self.assertFalse(move.fstat_union.frozen)
        with self.assertRaisesRegex(ValueError, "True, False or None"):
            GBFStatRJMove.apply_settings(move, fix_search_part="yes")
        GBFStatRJMove.apply_settings(move, fix_search_part=True)
        GBFStatRJMove.apply_settings(move, fix_search_part=True)
        self.assertTrue(move.fstat_union.frozen)
        with self.assertRaisesRegex(ValueError, "cannot be released"):
            GBFStatRJMove.apply_settings(move, fix_search_part=False)

    def test_setup_of_a_frozen_union_searches_no_more(self):
        union = FStatUnion()
        union.bind(BIN_MHZ)
        union.add_fits([make_fit(0, 3.0)])
        union.freeze()
        move = self.stand_in(union=union)
        move._search = lambda model, branches: move.calls.append("search")
        GBFStatRJMove.setup(move, None, None)
        # * a restart rebuilds the proposal from the loaded union and does not search
        self.assertEqual(move.calls, ["union proposal"])

    def run_search(self, move, search):
        """GBFStatRJMove._search on the stand-in with a search that returns ``search``."""
        move.residual_search = SimpleNamespace(run=lambda *args, **kwargs: search,
                                               finish=lambda search, start, outcome, warn: move.calls.append(outcome),
                                               release_search_holder=lambda: None)
        move._search_walker = lambda model, holder: 0
        move._search_bands = lambda: None
        move._record_found_bands = lambda bands, gate: None
        move._likelihood_engine, move.periodic = None, None
        GBFStatRJMove._search(move, SimpleNamespace(analysis_container_arr=None), None)

    def test_shut_off_bands_keep_the_union(self):
        move = self.stand_in()
        self.run_search(move, dict(status="no_range"))
        self.assertEqual(move.rj_proposal_distribution, "prior")  # an empty union: the prior, as before
        move = self.stand_in()
        move.fstat_union.add_fits([make_fit(0, 3.0)])
        move.rj_proposal_distribution = "union"
        self.run_search(move, dict(status="no_range"))
        self.assertEqual(move.rj_proposal_distribution, "union")
        self.assertIn("the union stays the proposal", move.calls[-1])

    def test_a_fitted_search_adds_to_the_union(self):
        move = self.stand_in()
        fit = make_fit(0, 3.0)
        search = dict(status="fitted", num_proposals=0, walker=2,
                      bands=dict(ids=np.array([5]), active=np.array([True]), low_mhz=np.array([2.99]),
                                 high_mhz=np.array([3.01])),
                      gate=dict(detected=np.array([True]), thresholds=np.array([7.09]), snr=np.full((1, 2, 2), 8.0)),
                      mixtures=dict(usable=np.array([True]), components=[[fit[part]] for part in FStatUnion.PARTS]))
        self.run_search(move, search)
        self.run_search(move, search)
        self.assertEqual((move.fstat_union.num_fits, move.fstat_union.num_groups), (2, 1))
        self.assertEqual(move.calls.count("union proposal"), 2)

    def test_the_memory_mirrors_the_union(self):
        memory = FStatSearchMemory()
        memory.bind(np.array([2.9, 3.05, 3.2]), BIN_MHZ, np.array([0.01, 0.01]))
        move = self.stand_in()
        move.fstat_search_memory = memory
        # * band 0 holds two groups: one of two fits, one of one fit; a search that finds nothing changes nothing
        move.fstat_union.add_fits([make_fit(0, 3.0, 2), make_fit(0, 3.0, 3), make_fit(0, 3.0 + 3 * BIN_MHZ, 1)])
        GBFStatRJMove._write_fit_to_memory(move, dict(status="no_detection", num_proposals=1))
        self.assertEqual(memory.version, 0)
        GBFStatRJMove._write_fit_to_memory(move, dict(status="fitted", num_proposals=2))
        stored = memory.fits(kind=memory.KIND_RESIDUAL)
        np.testing.assert_allclose([fit.share for fit in stored], [0.25, 0.25, 0.5])
        mixture = memory.combined(0, {memory.KIND_RESIDUAL: 1.0})
        # * the components follow the fits: 2 + 3 + 1; each group gets half of the band's weight
        np.testing.assert_allclose([mixture["weights"][:5].sum(), mixture["weights"][5:].sum()], [0.5, 0.5])
        # * a later search replaces the memory's fits by the grown union
        move.fstat_union.add_fits([make_fit(0, 3.0 + 3 * BIN_MHZ, 1)])
        GBFStatRJMove._write_fit_to_memory(move, dict(status="fitted", num_proposals=3))
        np.testing.assert_allclose([fit.share for fit in memory.fits(kind=memory.KIND_RESIDUAL)], [0.25] * 4)

    def test_the_memory_weighs_peaks_as_the_union(self):
        memory = FStatSearchMemory()
        memory.bind(np.array([2.9, 3.05, 3.2]), BIN_MHZ, np.array([0.01, 0.01]))
        move = self.stand_in()
        move.fstat_search_memory = memory
        move.fstat_union.add_fits([make_fit(0, 3.0, offsets_bins=[0.0, 4.0], weights=[0.9, 0.1]),
                                   make_fit(0, 3.0, offsets_bins=[4.0], weights=[1.0])])
        GBFStatRJMove._write_fit_to_memory(move, dict(status="fitted", num_proposals=1))
        mixture = memory.combined(0, {memory.KIND_RESIDUAL: 1.0})
        np.testing.assert_allclose(mixture["weights"], np.concatenate(move.fstat_union.component_weights()))


class SearchMemoryShareTest(unittest.TestCase):
    def test_shares_weigh_the_fits_of_a_kind_and_survive_a_restart(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "memory.npz")
            memory = FStatSearchMemory(path)
            layout = (np.array([2.9, 3.05, 3.2]), BIN_MHZ, np.array([0.01, 0.01]))
            memory.bind(*layout)
            fits = [make_fit(0, 3.0, 1), make_fit(0, 3.0, 1)]
            descriptions = [{key: fit[key] for key in ("weights", "means", "covs", "mins", "maxs", "low_mhz",
                                                        "high_mhz")} for fit in fits]
            descriptions[0]["share"] = 3.0
            memory.set_fits(memory.KIND_RESIDUAL, descriptions)
            np.testing.assert_allclose(memory.combined(0, {memory.KIND_RESIDUAL: 1.0})["weights"], [0.75, 0.25])
            loaded = FStatSearchMemory(path, resume=True)
            loaded.bind(*layout)
            self.assertEqual([fit.share for fit in loaded.fits()], [3.0, 1.0])
            with self.assertRaisesRegex(ValueError, "share of a fit must be positive"):
                memory.set_fits(memory.KIND_RESIDUAL, [{**descriptions[1], "share": 0.0}])


if __name__ == "__main__":
    unittest.main()

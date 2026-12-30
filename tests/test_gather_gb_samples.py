"""Grouping the galactic-binary samples of a chain into sources.

``gather_gb_samples`` needs a GPU for its waveforms only. Here a stand-in
replaces them: the overlap of two binaries is a function of their frequency
difference, and the SNR is the first parameter.
"""

import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

from lisatools.globalfit import gathergalaxy as gg

F0_MHZ = np.array([3.0, 3.5, 4.0, 4.5])       # far apart: 0.5 mHz
SCATTER = 1e-7                                # mHz; the overlap falls off over 1e-5


class _Gen:
    """What ``gather_gb_samples`` uses of ``GBGPU``."""

    def __init__(self):
        self.backend = SimpleNamespace(set_cuda_device=lambda gpu: None)

    def get_ll(self, params, data, psd, **kwargs):
        self.h_h = params[:, 0] ** 2 + 0j

    def swap_likelihood_difference(self, add, remove, data, psd, **kwargs):
        self.add_add = add[:, 0] ** 2 + 0j
        self.remove_remove = remove[:, 0] ** 2 + 0j
        overlap = np.exp(-(((add[:, 1] - remove[:, 1]) / 1e-5) ** 2))
        self.add_remove = add[:, 0] * remove[:, 0] * overlap + 0j


def _gather(samples, inds, **kwargs):
    with mock.patch.object(gg, "GPU_AVAILABLE", True), mock.patch.object(gg, "xp", np):
        return gg.gather_gb_samples(
            np.linspace(0, 1e-2, 11), SimpleNamespace(both_transforms=lambda x: x), _Gen(),
            dict(tdi_channel_setup="XYZ", start_freq_ind=0), np.linspace(0, 1e-2, 11),
            np.full(10, 128), None, SimpleNamespace(invC=np.ones((3, 3, 11))), 0,
            gb_samples=samples, gb_inds=inds, **kwargs)


def _chain(rng, n_steps, present):
    """``n_steps`` samples; source ``s`` is in step ``t`` where ``present[t, s]``."""
    samples = np.zeros((n_steps, len(F0_MHZ), 2))
    samples[..., 0] = 20.0
    samples[..., 1] = F0_MHZ + SCATTER * rng.normal(size=(n_steps, len(F0_MHZ)))
    return samples, present


class MergeGroupsTest(unittest.TestCase):
    def _merge(self, n, new, old):
        """Merge ``n`` groups; group ``i`` has ``i + 1`` samples of value ``i``."""
        groups = [np.full((i + 1, 2), float(i)) for i in range(n)]
        merged = gg._merge_groups(groups, new, old)
        for i in range(n):                       # every sample is there, once
            self.assertEqual(sum(int(np.sum(g[:, 0] == i)) for g in merged), i + 1, i)
        return [sorted(set(g[:, 0].astype(int).tolist())) for g in merged]

    def test_partners_of_each_other(self):
        self.assertEqual(self._merge(3, [1, 0], [0, 1]), [[0, 1], [2]])

    def test_a_group_that_is_its_own_partner(self):
        self.assertEqual(self._merge(2, [0], [0]), [[0], [1]])

    def test_chains_and_circles(self):
        for new, old in (([1, 2], [0, 1]), ([1, 0], [2, 1]), ([1, 2, 0], [0, 1, 2]),
                         ([2, 0, 1], [0, 1, 2]), ([1, 0, 1], [0, 1, 2])):
            with self.subTest(new=new, old=old):
                self.assertEqual(self._merge(4, new, old), [[0, 1, 2], [3]])

    def test_nothing_to_merge(self):
        self.assertEqual(self._merge(2, [], []), [[0], [1]])


class GatherTest(unittest.TestCase):
    def _sources(self, groups):
        return sorted(int(np.argmin(np.abs(F0_MHZ - g[:, 1].mean()))) for g in groups)

    def test_every_source_is_found_once(self):
        rng = np.random.default_rng(1)
        np.random.seed(1)
        samples, inds = _chain(rng, 20, np.ones((20, 4), dtype=bool))
        groups = _gather(samples, inds, num_compare_samples=5)
        self.assertEqual(self._sources(groups), [0, 1, 2, 3])
        self.assertEqual([len(g) for g in groups], [20] * 4)

    def test_a_source_in_two_groups_is_merged_not_lost(self):
        """Source 1 scatters as far as the overlap cut, so its samples can fall
        into two groups, each the nearest neighbour of the other."""
        for seed in range(6):
            rng = np.random.default_rng(seed)
            np.random.seed(seed)
            samples, inds = _chain(rng, 20, np.ones((20, 4), dtype=bool))
            samples[:, 1, 1] = F0_MHZ[1] + 3e-6 * rng.normal(size=20)
            with self.subTest(seed=seed):
                groups = _gather(samples, inds, num_compare_samples=19, overlap_lim=0.5)
                self.assertEqual(self._sources(groups), [0, 1, 2, 3])

    def test_a_catalogue_of_one_source(self):
        np.random.seed(2)
        samples, inds = _chain(np.random.default_rng(2), 10, np.ones((10, 4), dtype=bool))
        groups = _gather(samples[:, :1], inds[:, :1], num_compare_samples=2)
        self.assertEqual([len(g) for g in groups], [10])


if __name__ == "__main__":
    unittest.main()

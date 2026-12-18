"""A BandSorter subset copies its parent's per-band and per-state arrays whole.

A subset copies the attributes of its parent sorter and keeps its own rows of every per-source array, which it
recognises by a first length equal to the parent's number of sources. band_N_vals (one entry per band), band_edges
(one more) and orig_inds (first length the number of temperatures) are not per source, but were cut as well when
their length matched the number of sources by chance: the subset's N_vals then raised IndexError or gave other bands'
values, and its buffers got wrong band edges. The sorters here hold exactly that many live sources.
"""

import unittest

import numpy as np

from .test_gbspecial_flow_stft import N_BANDS, NTEMPS, _have_gbgpu_stft, build_fixture


@unittest.skipUnless(_have_gbgpu_stft(), "requires gbgpu.gbcomps.STFTGBComputations")
class BandSorterSubsetTest(unittest.TestCase):
    def sorter_with(self, fixture, num_alive):
        """A sorter of the fixture's sources with ``num_alive`` of them alive, taken in turn from the temperatures,
        so that the subset of temperature 0 holds only some of them; band_N_vals differs per band."""
        from eryn.state import Branch

        from lisatools.globalfit.moves.gbbands import BandSorter

        branch = fixture["state"].branches["gb"]
        alive_per_temp = [np.argwhere(branch.inds[temp]) for temp in range(NTEMPS)]
        chosen = [(temp, *alive_per_temp[temp][rank]) for rank in range(len(alive_per_temp[0]))
                  for temp in range(NTEMPS)][:num_alive]
        inds = np.zeros_like(branch.inds)
        inds[tuple(np.asarray(chosen).T)] = True
        band_N_vals = 64 + 8 * np.arange(N_BANDS)
        sorter = BandSorter(Branch(branch.coords.copy(), inds=inds), fixture["band_edges"], band_N_vals,
                            force_backend="cpu", transform_fn=fixture["transform"])
        return sorter, band_N_vals

    def test_arrays_not_per_source_stay_whole(self):
        fixture = build_fixture()
        band_edges = np.asarray(fixture["band_edges"])
        # * the lengths of orig_inds, band_N_vals and band_edges
        for num_alive in (NTEMPS, N_BANDS, N_BANDS + 1):
            with self.subTest(num_alive=num_alive):
                sorter, band_N_vals = self.sorter_with(fixture, num_alive)
                self.assertEqual(sorter.num_sources, num_alive)
                subset = sorter.get_subset(temp=0)
                # ? a subset keeps its parent's num_sources, so its size is read from its rows
                subset_size = subset.coords.shape[0]
                self.assertLess(subset_size, num_alive)
                np.testing.assert_array_equal(subset.band_N_vals, band_N_vals)
                np.testing.assert_array_equal(subset.band_edges, band_edges)
                np.testing.assert_array_equal(subset.orig_inds, sorter.orig_inds)
                np.testing.assert_array_equal(subset.N_vals, band_N_vals[subset.band_inds])
                # * the per-source arrays are still cut to the subset's rows
                self.assertEqual(subset.band_inds.shape[0], subset_size)


if __name__ == "__main__":
    unittest.main()

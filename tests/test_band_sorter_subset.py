"""A subset of the source table keeps the tables of the band grid whole.

``BandSorter`` makes a subset by cutting every array that has one entry per
source. It recognised them by their length. When the number of sources was by
chance the number of bands, or one more, the band tables were cut as well: an
index error at best, the values of other bands at worst.
"""

import unittest

import numpy as np
from eryn.state import Branch

from lisatools.globalfit.moves.gbbands import BandSorter

EDGES = np.arange(1.0, 10.0) * 1e-3            # eight bands
N_VALS = np.array([64, 64, 128, 128, 256, 256, 512, 512])


class SubsetTest(unittest.TestCase):

    def _table(self, ntemps, nwalkers, nleaves):
        """One source every half band, the frequencies (mHz) in column 1."""
        n = ntemps * nwalkers * nleaves
        coords = np.zeros((n, 3))
        coords[:, 1] = 1.25 + 0.5 * (np.arange(n) % 16)
        return BandSorter(
            Branch(coords.reshape(ntemps, nwalkers, nleaves, 3)), EDGES, N_VALS,
            force_backend="cpu")

    def test_band_tables_are_not_cut(self):
        # 8 sources: as many as bands; 9: as many as edges; 2: as many as
        # temperatures (the mask of the state has the temperature first)
        for shape in ((2, 2, 2), (1, 1, 8), (3, 3, 1), (1, 1, 9), (2, 1, 1), (2, 3, 4)):
            with self.subTest(shape=shape):
                full = self._table(*shape)
                rows = np.arange(full.num_sources)[::-2]
                keep = np.zeros(full.num_sources, dtype=bool)
                keep[rows] = True
                part = full.get_subset(full_bool=keep)
                np.testing.assert_array_equal(part.band_edges, EDGES)
                np.testing.assert_array_equal(part.band_N_vals, N_VALS)
                np.testing.assert_array_equal(part.orig_inds, full.orig_inds)
                np.testing.assert_array_equal(part.coords, full.coords[keep])
                np.testing.assert_array_equal(part.band_inds, full.band_inds[keep])
                np.testing.assert_array_equal(part.N_vals, N_VALS[full.band_inds[keep]])


if __name__ == "__main__":
    unittest.main()

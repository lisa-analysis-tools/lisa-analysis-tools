"""R2, massive black holes: the per-row generator reproduces the recorded batched values.

The slow path scores one row at a time through the analysis containers, with the phentax
waveform and the response on the whole data grid. It is compared with the record of
``test_mbh.py``, so that this module does not compile the batched path as well.

The two differ by the window lattice, which production samples at twice the data step
(``MBH_WINDOW_DECIMATE=2``): up to 1.2e-5 of ``<h|h>``, a mismatch of 2e-8. On the full
lattice the difference is 2e-7.
"""

import unittest

import numpy as np

from tests.reference import test_mbh as batched
from tests.reference.fixed_inputs import ReferenceTest, load, norms


class MBHPerRowTest(ReferenceTest):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.record, cls.setup = load("mbh")["values"], batched.setup()

    def test_log_likelihood(self):
        move = self.setup.move
        slow = move.compute_acs_like(batched.ROWS, batched.WALKER, **move.waveform_like_kwargs)
        error = np.abs(slow - np.array(self.record["ll"])) / np.array(self.record["h_h"])
        self.assertLess(error.max(), 2e-5, error)

    def test_templates(self):
        """The size of every recorded layer, relative to the loudest.

        Seen: 1.1e-3 at the top of the band, where the coarser lattice shows most.
        """
        *_, n_layers, n_times, first_layer, first_time = self.record["box"]
        wdm = self.setup.wdm
        self.assertEqual((n_layers, first_layer), (wdm.Nf_active, wdm.ind_min_f))
        window = slice(first_time - wdm.ind_min_t, first_time - wdm.ind_min_t + n_times)
        for i, row in enumerate(batched.ROWS):
            slow = np.asarray(self.setup.per_row(*row).arr).reshape(3, wdm.Nf_active, -1)
            got = norms(slow[..., window])
            want = np.array(self.record[f"template_{i}/layer_norms"]["values"])
            self.assertLess(np.abs(got[:, ::16] - want).max() / got.max(), 2e-3)
            # nothing outside the window
            self.assertLess(abs(norms(got.ravel()) / norms(slow.ravel()) - 1), 1e-6)


if __name__ == "__main__":
    unittest.main()

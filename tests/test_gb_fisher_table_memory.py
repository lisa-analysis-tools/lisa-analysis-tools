"""The tables of the analytic Fisher matrix leave the cards after each call of the GB in-model pass.

The call hands a block of up to 4 GiB per card back to CuPy's pool and then makes its small result, which the pool may
place inside that block. A live array there keeps the whole block on the card, so the next call's tables take a second
block: a full-band run ran out of memory that way. ``_compute_fisher_sampling`` must leave no such block on any card.
"""

import types
import unittest

import numpy as np

from lisatools.globalfit.moves.gbspecialmove import GBSpecialBase

try:
    import cupy as cp

    NUM_CARDS = cp.cuda.runtime.getDeviceCount()
except Exception:  # noqa: BLE001
    cp, NUM_CARDS = None, 0

NUM_SOURCES, NUM_DIMS, TABLE_BYTES = 3000, 8, 256 * 2**20
RESULT_BYTES = NUM_SOURCES * NUM_DIMS**2 * 8


def make_move(xp, matrices, jacobian, gpus):
    """A stand-in with the arrays and methods that ``_compute_fisher_sampling`` reads."""

    def information_matrix(model, params_phys, walker_inds):
        # * As the routed Fisher call: tables on every card, freed before the result is made on the first
        for gpu in gpus or []:
            with cp.cuda.Device(gpu):
                tables = cp.empty(TABLE_BYTES, dtype=cp.uint8)
                del tables
        return xp.asarray(matrices)

    move = types.SimpleNamespace(
        xp=xp, backend=types.SimpleNamespace(uses_cupy=xp is not np), gb=types.SimpleNamespace(gpus=gpus),
        mempool=cp.get_default_memory_pool() if xp is not np else None,
        transform_fn=types.SimpleNamespace(both_transforms=lambda point, xp: point),
        _prior_box=lambda coords, cell_f0_lims: (xp.zeros_like(coords), xp.ones_like(coords)),
        _sampling_jacobian=lambda coords, lower, upper: (
            xp.asarray(jacobian), coords, xp.zeros(len(coords), dtype=bool)),
        _information_matrix_phys=information_matrix,
    )
    move._free_device_pools = types.MethodType(GBSpecialBase._free_device_pools, move)
    return move


class FisherTableMemoryTest(unittest.TestCase):
    def setUp(self):
        generator = np.random.default_rng(11)
        self.matrices = generator.normal(size=(NUM_SOURCES, NUM_DIMS, NUM_DIMS))
        self.jacobian = generator.uniform(0.5, 2.0, size=(NUM_SOURCES, NUM_DIMS))
        self.expected = self.matrices * self.jacobian[:, :, None] * self.jacobian[:, None, :]

    def run_once(self, xp, gpus):
        move = make_move(xp, self.matrices, self.jacobian, gpus)
        sorter = types.SimpleNamespace(coords=xp.zeros((NUM_SOURCES, NUM_DIMS)),
                                       walker_inds=xp.zeros(NUM_SOURCES, dtype=int))
        return GBSpecialBase._compute_fisher_sampling(move, None, sorter, xp.arange(NUM_SOURCES), (None, None))

    def test_matrices_on_the_cpu(self):
        info_sampling, widths, clipped = self.run_once(np, None)
        np.testing.assert_array_equal(info_sampling, self.expected)
        self.assertEqual((widths.shape, clipped.shape), ((NUM_SOURCES, NUM_DIMS), (NUM_SOURCES,)))

    @unittest.skipUnless(NUM_CARDS, "needs a card")
    def test_no_table_block_stays_on_a_card(self):
        pool, gpus = cp.get_default_memory_pool(), list(range(min(NUM_CARDS, 2)))

        def held_bytes():
            held = []
            for gpu in gpus:
                with cp.cuda.Device(gpu):
                    held.append(pool.total_bytes())
            return held

        for gpu in gpus:
            with cp.cuda.Device(gpu):
                pool.free_all_blocks()
        before, results = held_bytes(), []
        for _ in range(3):
            # ? The results stay alive, as the proposal factor does through the in-model repeats.
            results.append(self.run_once(cp, gpus))
            for start, held in zip(before, held_bytes()):
                self.assertLess(held - start, TABLE_BYTES // 2)
        for info_sampling, _, _ in results:
            np.testing.assert_array_equal(cp.asnumpy(info_sampling), self.expected)


if __name__ == "__main__":
    unittest.main()

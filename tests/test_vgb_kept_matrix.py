"""The information matrix of a known binary is kept through an estimation stage.

A matrix taken at the position of the chain at every block makes the step
depend on the position. The acceptance rule does not account for it, and the
posterior comes out shifted. In the estimation stages each binary therefore
keeps one matrix per temperature and walker: taken when the stage begins,
renewed once after a fixed number of steps, and not moved by a swap.

``RuleTest`` checks this with a stand-in for the matrix, ``FitTest`` in a small
fit with the real one.
"""

import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

from lisatools.globalfit.moves.gbspecialstretch import GBSpecialBase, VGBSpecialStretchMove

try:
    from tests.test_vgb_edge_bands import _small_vgb_fit
except ImportError:                      # run as a script
    from test_vgb_edge_bands import _small_vgb_fit


class RuleTest(unittest.TestCase):
    """Two temperatures, two walkers, three binaries; the matrix is the position."""

    REPEATS = 10

    def setUp(self):
        t, w, l = (a.ravel() for a in np.meshgrid(*map(np.arange, (2, 2, 3)), indexing="ij"))
        self.n = t.size
        self.sorter = SimpleNamespace(temp_inds=t, walker_inds=w, leaf_inds=l, nleaves_max=3)
        self.position = np.arange(1.0, self.n + 1)       # of the chain, by row
        self.computed = []                               # rows of every computation

        def chol(move, model, sorter, ids, slots=None, buffer_obj=None):
            self.computed.append(np.array(ids))
            np.testing.assert_array_equal(slots, 100 + np.asarray(ids))
            return self.position[ids][:, None, None] * np.eye(2)

        def snapshot(move, buffer_obj, ids, n_src):
            move._obs_rho[ids] = self.position[ids]

        def prepare(move, chol, ids, n_src):
            np.testing.assert_array_equal(chol[:, 0, 0], self.position[ids])
            move._obs_eigen_table[ids] = chol

        for name, stand_in in (("_proposal_cholesky", chol), ("_observable_rho_snapshot", snapshot),
                               ("_observable_eigen_prepare", prepare), ("xp", np)):
            patch = mock.patch.object(GBSpecialBase, name, stand_in)
            patch.start()
            self.addCleanup(patch.stop)
        self.move = self._move()

    def _move(self):
        move = VGBSpecialStretchMove.__new__(VGBSpecialStretchMove)
        move.__dict__.update(
            name="vgb_pe", ntemps=2, nwalkers=2, temper_vertical=False,
            gf_stage_kind="pe", gf_stage_name="full_pe", _block_repeats=self.REPEATS,
            _obs_rho=np.full(self.n, np.nan), _obs_eigen_table=np.full((self.n, 2, 2), np.nan))
        return move

    def _block(self, ids=None):
        """One block; returns what the steps of its rows use: factor, SNR, table."""
        ids = np.arange(self.n) if ids is None else np.asarray(ids)
        chol = self.move._proposal_cholesky(None, self.sorter, ids, slots=100 + ids)
        self.move._observable_rho_snapshot(None, ids, self.n)
        self.move._observable_eigen_prepare(chol, ids, self.n)
        return self._used(chol, ids)

    def _used(self, chol, ids):
        out = np.array([chol[:, 0, 0], self.move._obs_rho[ids],
                        self.move._obs_eigen_table[ids][:, 0, 0]])
        np.testing.assert_array_equal(out[0], out[1])
        np.testing.assert_array_equal(out[0], out[2])
        return out[0]

    def test_kept_while_the_chain_moves(self):
        first = self._block()
        np.testing.assert_array_equal(first, self.position)
        for _ in range(5):
            self.position = self.position + 100.0
            np.testing.assert_array_equal(self._block(), first)
        self.assertEqual(len(self.computed), 1)

    def test_a_swap_does_not_move_the_matrix(self):
        first = self._block()
        self.sorter.temp_inds = 1 - self.sorter.temp_inds          # every pair swaps
        np.testing.assert_array_equal(self._block(), np.roll(first, self.n // 2))

    def test_a_swap_inside_the_block_does_not_move_the_matrix(self):
        first, ids = self._block(), np.arange(self.n)
        self.sorter.temp_inds = 1 - self.sorter.temp_inds
        self.move.temper_vertical = True
        used = []

        def draw(move, coords, chol, sorter, source_ids):
            used.append(self._used(chol, source_ids))
            return coords, 0.0

        with mock.patch.object(GBSpecialBase, "_maybe_observable_proposal", draw):
            self.move.in_model_proposal(np.zeros((self.n, 2)), None, self.sorter, ids, None)
        np.testing.assert_array_equal(used[0], np.roll(first, self.n // 2))

    def test_binaries_come_in_blocks(self):
        """A block computes only the binaries that have no matrix yet."""
        a = self._block([0, 3, 4])
        self.position = self.position + 100.0
        b = self._block([3, 5])
        self.assertEqual([c.tolist() for c in self.computed], [[0, 3, 4], [5]])
        np.testing.assert_array_equal(b, [a[1], self.position[5]])

    def test_renewed_once_after_a_fixed_number_of_steps(self):
        self.move.kept_matrix_renew_after = 3 * self.REPEATS
        used = []
        for _ in range(12):
            used.append(self._block()[0])
            self.position = self.position + 1.0
        self.assertEqual(used, [1.0] * 3 + [4.0] * 9)

    def test_taken_anew_when_a_stage_begins(self):
        for stage in ("replica_pe", "full_pe"):
            self.move.gf_stage_name = stage
            self.position = self.position + 100.0
            np.testing.assert_array_equal(self._block(), self.position)
        self.move.gf_stage_kind = "search"
        self._block()
        self.move.gf_stage_kind = "pe"                             # the same stage once more
        self.position = self.position + 100.0
        np.testing.assert_array_equal(self._block(), self.position)

    def test_taken_anew_by_a_new_process(self):
        self._block()
        self.move = self._move()
        self.position = self.position + 100.0
        np.testing.assert_array_equal(self._block(), self.position)

    def test_other_stages_take_it_at_every_block(self):
        for kind in ("search", "rj", None):
            self.move.gf_stage_kind = kind
            for _ in range(3):
                self.position = self.position + 1.0
                np.testing.assert_array_equal(self._block(), self.position)
        self.assertEqual(len(self.computed), 9)

    def test_a_matrix_that_is_not_finite_is_not_kept(self):
        self.position[2] = np.nan
        self._block()
        self.position = np.arange(1.0, self.n + 1) + 100.0
        used = self._block()
        np.testing.assert_array_equal(self.computed[-1], [2])
        self.assertEqual(used[2], self.position[2])

    def test_a_renewal_that_is_not_finite_leaves_the_first_matrix(self):
        self.move.kept_matrix_renew_after = self.REPEATS
        first = self._block()
        self.position = self.position + 100.0
        self.position[2] = np.nan
        used = self._block()
        self.assertEqual(used[2], first[2])
        np.testing.assert_array_equal(np.delete(used, 2), np.delete(self.position, 2))
        self.position = np.arange(1.0, self.n + 1) + 200.0
        self.assertEqual(self._block()[2], self.position[2])       # taken at the next block
        np.testing.assert_array_equal(self.computed[-1], [2])

    def test_the_galactic_binaries_do_not_use_it(self):
        self.assertFalse(hasattr(GBSpecialBase, "_kept_matrices"))


class FitTest(unittest.TestCase):
    """Two binaries, two temperatures, two walkers, 10 rows of 10 steps."""

    RENEW_AFTER = 40

    @classmethod
    def setUpClass(cls):
        cls.steps = {}                 # (temperature, walker, leaf) -> table, SNR, position
        draw = VGBSpecialStretchMove.in_model_proposal

        def in_model_proposal(move, coords, chol, sorter, ids, model):
            for i, row in enumerate(np.asarray(ids)):
                cell = tuple(int(a[row]) for a in (
                    sorter.temp_inds, sorter.walker_inds, sorter.leaf_inds))
                cls.steps.setdefault(cell, []).append(
                    (move._obs_eigen_table[row].copy(), move._obs_rho[row], coords[i].copy()))
            cls.stage = move.gf_stage_kind
            return draw(move, coords, chol, sorter, ids, model)

        with mock.patch.object(VGBSpecialStretchMove, "in_model_proposal", in_model_proposal), \
                mock.patch.object(VGBSpecialStretchMove, "kept_matrix_renew_after", cls.RENEW_AFTER), \
                _small_vgb_fit((0.3117, 2.05), (0.01, 0.1)) as fit:
            for _, state in fit.sample(store=False):
                pass
            info = state.sub_states["vgb"].band_info
            cls.swaps = int(np.sum(info["band_swaps_accepted"]))

    def test_two_matrices_per_binary_temperature_and_walker(self):
        self.assertEqual(self.stage, "pe")
        self.assertEqual(len(self.steps), 8)
        self.assertGreater(self.swaps, 10)
        for cell, steps in self.steps.items():
            with self.subTest(cell=cell):
                table, rho, x = (np.array(a) for a in zip(*steps))
                self.assertEqual(len(x), 100)
                self.assertTrue(np.all(np.isfinite(table)))
                self.assertGreater(len(np.unique(x[:, 1])), 20)    # the chain moves
                for part in (slice(0, self.RENEW_AFTER), slice(self.RENEW_AFTER, None)):
                    self.assertEqual(np.ptp(table[part], axis=0).max(), 0.0)
                    self.assertEqual(np.ptp(rho[part]), 0.0)
                self.assertGreater(np.ptp(table, axis=0).max(), 0.0)


if __name__ == "__main__":
    unittest.main()

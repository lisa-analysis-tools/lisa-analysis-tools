"""The amplitude Gaussian of the F-statistic split and merge move on the CPU.

The precision of a row's amplitude Gaussian can fail to be positive definite. On the GPU cupy leaves NaN in that row and
the move makes no proposal there; numpy raises for the whole batch. The tests check that the CPU path gives the GPU's
behaviour: the other rows as when they are factorized alone, the failing row unusable.
"""

import types
import unittest

import numpy as np

# Rows of the batch: positive definite, indefinite with a positive trace, positive definite
POSITIVE_DEFINITE_DIAGONAL = (4.0, 3.0, 2.0, 1.0)
INDEFINITE_DIAGONAL = (4.0, 4.0, 4.0, -2.0)
RIDGE_FRACTION = 1.0e-3


def batch():
    """A batch of three systems in the filter basis, the middle one indefinite; its trace is positive, so the move's
    test of a finite system keeps it."""
    generator = np.random.default_rng(7)
    matrices = np.stack([np.diag(POSITIVE_DEFINITE_DIAGONAL), np.diag(INDEFINITE_DIAGONAL),
                         np.diag(POSITIVE_DEFINITE_DIAGONAL[::-1])])
    projections = generator.normal(size=(3, 4))
    beta = np.array([1.0, 1.0, 0.5])
    return projections, matrices, beta


class AmplitudeGaussianCpuTest(unittest.TestCase):

    def setUp(self):
        from lisatools.globalfit.moves.gbspecialmove import GBFStatSplitMergeRJMove

        self.move_class = GBFStatSplitMergeRJMove

    def test_indefinite_row_does_not_stop_the_batch(self):
        projections, matrices, beta = batch()
        mean, factor = self.move_class.amplitude_gaussian(projections, matrices, beta, RIDGE_FRACTION, xp=np)
        # * The indefinite row is NaN, as cupy leaves it; the others match their own factorization alone.
        self.assertTrue(np.all(np.isnan(factor[1])) and np.all(np.isnan(mean[1])))
        for row in (0, 2):
            alone_mean, alone_factor = self.move_class.amplitude_gaussian(
                projections[row:row + 1], matrices[row:row + 1], beta[row:row + 1], RIDGE_FRACTION, xp=np)
            np.testing.assert_allclose(factor[row], alone_factor[0], rtol=1e-14, atol=0.0)
            np.testing.assert_allclose(mean[row], alone_mean[0], rtol=1e-14, atol=0.0)
            np.testing.assert_allclose(factor[row] @ factor[row].T,
                                       beta[row] * matrices[row] + RIDGE_FRACTION * beta[row]
                                       * np.trace(matrices[row]) / 4 * np.eye(4), rtol=1e-12)

    def test_positive_definite_batch_takes_the_batched_path(self):
        projections, matrices, beta = batch()
        rows = [0, 2]
        mean, factor = self.move_class.amplitude_gaussian(projections[rows], matrices[rows], beta[rows],
                                                          RIDGE_FRACTION, xp=np)
        self.assertTrue(np.all(np.isfinite(mean)) and np.all(np.isfinite(factor)))

    def test_indefinite_row_is_unusable(self):
        """Through the move's own step: the system taken to the circular amplitudes, then its Gaussian."""
        projections, matrices, beta = batch()
        # The step reads its array module, the transform and the ridge from the move; a stand-in holds those.
        stand_in = types.SimpleNamespace(
            xp=np, circular_system=self.move_class.circular_system,
            amplitude_gaussian=self.move_class.amplitude_gaussian, RIDGE_FRACTION=self.move_class.RIDGE_FRACTION,
        )
        kept = np.ones(3, dtype=bool)
        _, _, usable = self.move_class._amplitude_gaussian(stand_in, projections, matrices, beta, kept)
        self.assertEqual(usable.tolist(), [True, False, True])


if __name__ == "__main__":
    unittest.main()

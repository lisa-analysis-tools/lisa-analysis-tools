"""The operator of the black holes, EMRIs and stellar-mass binaries warns about a negative log-likelihood.

With LISA noise the term of the noise is large and positive, so a negative value is a sign of trouble.
With fixed noise (``likelihood_source_only=True``) this term is left out, the log-likelihood is
``-1/2 (r|r)``, and the warning came after every step of a healthy fit (#77).
"""

import logging
import types
import unittest

import numpy as np

from lisatools.globalfit.moves.addremovemove import ResidualAddOneRemoveOneMove

LOGGER = "lisatools.globalfit.moves.addremovemove"
BEFORE = np.array([[-31.0, -12.0], [-40.0, -15.0]])


def check(now, **container):
    """Call the check of an operator whose containers have the given attributes."""
    containers = [types.SimpleNamespace(**container) for _ in range(2)]
    ResidualAddOneRemoveOneMove._warn_negative_likelihood(
        types.SimpleNamespace(acs=containers), np.asarray(now), BEFORE
    )


class NegativeLikelihoodTest(unittest.TestCase):
    def test_fixed_noise_is_silent(self):
        with self.assertNoLogs(LOGGER, level=logging.WARNING):
            check([-30.0, -10.0], likelihood_source_only=True)

    def test_a_negative_value_with_the_noise_term_is_reported(self):
        for container in ({"likelihood_source_only": False}, {}):
            with self.subTest(container), self.assertLogs(LOGGER, level=logging.WARNING) as log:
                check([2.0e6, -10.0], **container)
            self.assertIn("-10.0", log.output[0])
            self.assertIn("-40.0", log.output[0])

    def test_positive_values_are_silent(self):
        with self.assertNoLogs(LOGGER, level=logging.WARNING):
            check([2.0e6, 2.1e6], likelihood_source_only=False)


if __name__ == "__main__":
    unittest.main()

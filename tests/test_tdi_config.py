"""The native object of a TDI configuration, and the lengths of its tables."""

import unittest

import numpy as np

from lisatools.response.tdiconfig import TDIConfig

TABLES = ("unit_starts", "unit_lengths", "tdi_base_link", "tdi_link_combinations", "tdi_signs_in", "channels")


class TDIConfigTest(unittest.TestCase):
    def setUp(self):
        self.tdi = TDIConfig("2nd generation", force_backend="cpu")

    def test_the_native_object(self):
        self.assertIsInstance(self.tdi.pytdiconfig, self.tdi.backend.TDIConfigWrap)

    def test_a_table_that_is_too_short_is_refused(self):
        for i, name in enumerate(TABLES):
            args = list(self.tdi.pytdiconfig_args)
            args[i] = np.array(args[i][:-1])
            with self.subTest(name), self.assertRaisesRegex(ValueError, name):
                self.tdi.backend.TDIConfigWrap(*args)


if __name__ == "__main__":
    unittest.main()

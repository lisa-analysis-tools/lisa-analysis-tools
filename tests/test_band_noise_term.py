"""The band likelihood has no noise term for the correlated XYZ channels."""

import unittest

from lisatools.globalfit.moves.gbbands import SubBandBuffer


class XYZNoiseTermTest(unittest.TestCase):
    def test_it_is_refused(self):
        """The buffer sums over single entries of the inverse PSD; the noise
        term of correlated channels is a determinant."""
        buf = SubBandBuffer.__new__(SubBandBuffer)
        buf.tdi_channel_setup = "XYZ"
        for kwargs in ({}, dict(noise_only=True)):
            with self.subTest(kwargs), self.assertRaises(NotImplementedError) as cm:
                buf.likelihood(**kwargs)
            self.assertIn("source_only=True", str(cm.exception))


if __name__ == "__main__":
    unittest.main()

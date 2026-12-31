"""``GBAETWaveform`` returns the channels it names."""

import unittest
from types import SimpleNamespace

import numpy as np

from lisatools.sources.gb.waveform import GBAETWaveform


class GBAETWaveformTest(unittest.TestCase):
    def test_the_channels_are_a_e_t(self):
        class Gen(SimpleNamespace):
            def run_wave(self, *params, **kwargs):
                for i, name in enumerate(("freqs", "A", "E", "T", "X", "Y", "Z")):
                    setattr(self, name, np.full((1, 4), float(i)))

        wave = GBAETWaveform.__new__(GBAETWaveform)
        wave.wave_gen = Gen()
        self.assertEqual([c[0] for c in wave(1.0)], [1.0, 2.0, 3.0])
        self.assertEqual(wave(1.0, return_array=True)[:, 0].tolist(), [1.0, 2.0, 3.0])


if __name__ == "__main__":
    unittest.main()

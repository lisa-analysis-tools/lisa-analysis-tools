"""A waveform object that is no longer used gives its memory back at once.

It owns two copies of the orbit tables, gigabytes on the default grid. An object that holds a
method of itself waits for the garbage collector, and nobody knows when that runs.
"""

import gc
import unittest
import weakref

from lisatools.domains import TDSettings
from lisatools.sources.waveformbase import TDPyResponseWaveformBase
from tests._orbits import small_orbits


class WaveformFreedTest(unittest.TestCase):
    def test_it_is_freed_with_its_last_name(self):
        gc.collect()
        gc.disable()
        self.addCleanup(gc.enable)
        for stft_dt, transform in ((None, "fft"), (1000.0, "stft")):
            wave = TDPyResponseWaveformBase(
                waveform_t0=0.0, data_td_settings=TDSettings(2000, 10.0, t0=0.0, force_backend="cpu"),
                sampling_frequency=0.1, orbits=small_orbits(), stft_dt=stft_dt, force_backend="cpu")
            self.assertEqual(wave.transform_to_domain, getattr(wave, transform))
            gone = weakref.ref(wave)
            del wave
            self.assertIsNone(gone(), transform)


if __name__ == "__main__":
    unittest.main()

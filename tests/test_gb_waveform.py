"""The stand-alone waveform of a galactic binary against the response in the time domain."""

import sys
import types
import unittest
from unittest import mock

import numpy as np

from lisatools.detector import EqualArmlengthOrbits
from lisatools.response.directresponse import pyResponseTDI
from lisatools.response.tdiconfig import TDIConfig
from lisatools.sources.gb import GBAETWaveform, GBXYZTDIWaveform

DT, NUM, PAD = 20.0, 2**17, 1200  # a month


class GBWaveformTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.orbits = EqualArmlengthOrbits(
            dt=600.0, linear_interp_setup=False, frame="ecliptic", force_backend="cpu")
        # amplitude, f0, fdot, fddot, phi0, iota, psi, lam, beta
        cls.source = np.array([1e-22, 4.3217e-3, 2e-15, 0.0, 0.7, 0.9, 0.3, 1.4, 0.5])

    def reference(self, row, start):
        """h+ and hx on a fine grid, projected on the arms with interpolated delays: no waveform code of GBGPU."""
        amp, f0, fdot, fddot, phi0, iota, psi, lam, beta = row
        t = (np.arange(NUM + 2 * PAD) - PAD) * DT
        phase = 2 * np.pi * t * (f0 + t * (fdot / 2 + t * fddot / 6)) + phi0
        amp = amp * (1 + 2 / 3 * fdot / f0 * t)
        c = np.cos(iota)
        h = -amp * ((1 + c * c) * np.cos(phase) + 2j * c * np.sin(phase)) * np.exp(2j * psi)
        response = pyResponseTDI(
            1 / DT, len(t), order=25, tdi=TDIConfig("2nd generation", force_backend="cpu"),
            orbits=self.orbits, tdi_chan="XYZ", force_backend="cpu")
        response.get_projections(h, lam, beta, t0=start - PAD * DT, t_buffer=900 * DT)
        return np.array([np.fft.rfft(np.asarray(x)[PAD : PAD + NUM]) * DT for x in response.get_tdi_delays()])

    def test_against_the_time_domain(self):
        start = 3.0e6
        wave = GBXYZTDIWaveform(orbits=self.orbits, force_backend="cpu")
        wave.wave_gen.t0_abs = start
        out = wave(self.source, NUM * DT, DT)
        self.assertEqual(out.shape, (3, NUM // 2 + 1))
        reference = self.reference(self.source, start)
        error = np.sum(np.abs(out - reference) ** 2) / np.sum(np.abs(reference) ** 2)
        self.assertLess(error, 3e-4)  # what lies outside of the bins that are filled
        near = np.abs(reference[0]) > 1e-3 * np.abs(reference[0]).max()
        error = np.sum(np.abs((out - reference)[:, near]) ** 2) / np.sum(np.abs(reference) ** 2)
        self.assertLess(error, 1e-5)

    def test_sources_add_up(self):
        wave = GBXYZTDIWaveform(tdi_chan="AE", orbits=self.orbits, force_backend="cpu")
        other = self.source * np.array([1, 1.01, 1, 1, 1, 1, 1, 1, 1])
        both = wave(np.array([self.source, other]), NUM * DT, DT)
        self.assertEqual(both.shape, (2, NUM // 2 + 1))
        one = wave(self.source, NUM * DT, DT) + wave(other, NUM * DT, DT)
        np.testing.assert_allclose(both, one, atol=1e-12 * np.abs(one).max())

    def test_the_old_wrapper(self):
        with self.assertWarnsRegex(DeprecationWarning, "GBXYZTDIWaveform"):
            wave = GBAETWaveform(orbits=self.orbits, force_backend="cpu")
        A, E, _ = wave(*self.source, T=NUM * DT, dt=DT, tdi2=True)
        whole = GBXYZTDIWaveform(tdi_chan="AE", orbits=self.orbits, force_backend="cpu")(self.source, NUM * DT, DT)
        first = int(round(wave.f_arr[0] * NUM * DT))
        np.testing.assert_allclose(np.array([A, E]), whole[:, first : first + len(A)], atol=1e-12 * np.abs(whole).max())


class OldPackageTest(unittest.TestCase):
    """The kernels of gbgpu 1 hold 2048 points. Asked for more, they write over other memory."""

    def package(self, **names):
        """A stand-in for gbgpu, and the list of the generators that it makes."""
        made = []

        class GBGPU:
            def __init__(self, **kwargs):
                made.append(kwargs)

        module = types.ModuleType("gbgpu.gbgpu")
        module.__dict__.update(GBGPU=GBGPU, __file__="/somewhere/gbgpu/gbgpu.py", **names)
        return mock.patch.dict(sys.modules, {"gbgpu": types.ModuleType("gbgpu"), "gbgpu.gbgpu": module}), made

    def test_an_old_package_is_refused(self):
        package, made = self.package()
        with package, self.assertRaisesRegex(ImportError, "needs gbgpu 2.0 or newer.*/somewhere/gbgpu.*pip install"):
            GBXYZTDIWaveform(orbits=object(), force_backend="cpu")
        self.assertEqual(made, [])

    def test_a_new_package_is_taken(self):
        package, made = self.package(num_slow_points=lambda *args: 32)
        with package:
            GBXYZTDIWaveform(orbits=object(), force_backend="cpu")
        self.assertEqual(len(made), 1)


if __name__ == "__main__":
    unittest.main()

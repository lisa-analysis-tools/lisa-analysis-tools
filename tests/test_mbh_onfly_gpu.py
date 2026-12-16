"""Box gate: the MBH templates on a GPU equal the CPU ones.

``PhenomTHMTDIOnFlyWaveform`` (B: phentax modes -> TDI on the fly) and ``PhenomTHMTDIWaveform``
(A: phentax h+/hx -> pyResponseTDI) are built on the CPU and on a CUDA backend with the same
settings, fed the same host parameters, and compared on the data grid.

The on-the-fly cases span the evaluation-node counts of the C++ scratch tiers (shared memory below
~2300 nodes, then opt-in, then global): light coarse-grained 1647 nodes per mode (with the (2,1)
amplitude zero), heavy coarse-grained 4976, light 9723 and heavy 221545 (the production setting,
``coarse_grain=False``).

First thresholds, to tighten after the first box run: white mismatch < 1e-10 and peak
|GPU - CPU| < 1e-5 of the peak (a scratch overflow or a truncated grid is O(1)). The failure
messages print the measured values.

Skips without a CUDA backend. ``MBH_GPU_GATE_BACKEND=<name>`` forces the backend under test;
``cpu`` runs the comparison CPU against CPU, which checks this file without a GPU.
"""

import os
import sys as _sys

_sys.modules["scienceplots"] = None

import unittest

import numpy as np

import lisatools
from lisatools.detector import EqualArmlengthOrbits
from lisatools.domains import TDSettings
from lisatools.sources.bbh.waveform import (
    PhenomTHMTDIOnFlyWaveform,
    PhenomTHMTDIWaveform,
    phentax_available,
)

T0 = 97729089.327664
DT = 5.0
DAY = 86400.0
LIGHT = (4e5, 3e5, 0.3, -0.2, 3e4, 0.7, np.pi / 2, 1.1, 4.0, 0.9, 20 * DAY)
HEAVY = (1e6, 5e5, 0.3, -0.2, 3e4, 0.7, 1.0, 0.4, 1.3, -0.35, 20 * DAY)
PHENTAX = dict(higher_modes=[21, 33, 44], include_negative_modes=True, t_low_fit=True)


def _gpu_backend():
    forced = os.environ.get("MBH_GPU_GATE_BACKEND")
    if forced:
        return forced
    for name in ("cuda13x", "cuda12x", "cuda11x"):
        try:
            lisatools.get_backend(name).xp.zeros(1)
            return name
        except Exception:
            continue
    return None


BACKEND = _gpu_backend()


def _host(x):
    return x.get() if hasattr(x, "get") else np.asarray(x)


def _params(p):
    return [np.atleast_1d(float(v)) for v in p]


def _settings(backend):
    td = TDSettings(int(30 * DAY / DT), DT, t0=T0, force_backend=backend)
    common = dict(
        waveform_t0=T0, data_td_settings=td, tdi_generation="2nd generation", tdi_channels="XYZ",
        sampling_frequency=1.0 / DT, orbits=EqualArmlengthOrbits(force_backend=backend),
        use_reference_time=True, force_backend=backend,
    )
    return td, common


def _onfly(backend, coarse_grain, start_freq):
    td, common = _settings(backend)
    wave = PhenomTHMTDIOnFlyWaveform(
        waveform_kwargs={**PHENTAX, "coarse_grain": coarse_grain}, Tobs=30 * DAY, start_freq=start_freq,
        merger_response="onfly", **common,
    )
    return td, wave


def _pyresponse(backend, start_freq):
    td, common = _settings(backend)
    wave = PhenomTHMTDIWaveform(
        waveform_kwargs={**PHENTAX, "coarse_grain": False}, Tobs=30 * DAY, start_freq=start_freq,
        order=30, buffer_time=6000, **common,
    )
    return td, wave


def _channels(build, params):
    td, wave = build
    return _host(wave.get_td_signals(*_params(params), td_settings=td)[0].arr)


@unittest.skipIf(BACKEND is None or not phentax_available, "no usable GPU backend (or no phentax)")
class MBHTemplatesOnGPUTest(unittest.TestCase):
    def assert_same_template(self, cpu, dev):
        peak = np.abs(cpu).max()
        rel = np.abs(dev - cpu).max() / peak
        fc, fd = np.fft.rfft(cpu, axis=-1), np.fft.rfft(dev, axis=-1)
        overlap = np.sum((fc * fd.conj()).real) / np.sqrt(np.sum(np.abs(fc) ** 2) * np.sum(np.abs(fd) ** 2))
        mm = 1.0 - overlap
        self.assertLess(rel, 1e-5, f"peak |{BACKEND} - cpu| = {rel:.2e} of the peak (white mismatch {mm:.2e})")
        self.assertLess(mm, 1e-10, f"white mismatch {mm:.2e} (peak |{BACKEND} - cpu| = {rel:.2e})")

    def check_onfly(self, params, coarse_grain, start_freq):
        cpu = _channels(_onfly("cpu", coarse_grain, start_freq), params)
        dev = _channels(_onfly(BACKEND, coarse_grain, start_freq), params)
        self.assert_same_template(cpu, dev)

    def test_onfly_light_coarse_grained(self):
        self.check_onfly(LIGHT, True, 1e-3)

    def test_onfly_heavy_coarse_grained(self):
        self.check_onfly(HEAVY, True, 2e-4)

    def test_onfly_light(self):
        self.check_onfly(LIGHT, False, 1e-3)

    def test_onfly_heavy(self):
        self.check_onfly(HEAVY, False, 2e-4)

    def test_mode_zero_becomes_a_sign_change_on_the_device(self):
        _, wave = _onfly(BACKEND, True, 1e-3)
        _, amp, _ = wave.get_amp_phase(*_params(LIGHT))
        for k in (1, 5):  # (2, 1) and (2, -1)
            a = _host(amp)[0, k]
            s = np.sign(a[a != 0])
            self.assertEqual(int(np.count_nonzero(np.diff(s))), 1)

    def test_pyresponse_light(self):
        cpu = _channels(_pyresponse("cpu", 1e-3), LIGHT)
        dev = _channels(_pyresponse(BACKEND, 1e-3), LIGHT)
        self.assert_same_template(cpu, dev)


if __name__ == "__main__":
    unittest.main()

"""MBHB templates heterodyned with a reference: the adapter over the TDI-on-the-fly tracks.

A proposal near the reference is ``h0 + dh`` with its response run on the reference's marching
nodes only; one too far away, or whose signal moved in time, is the fallback's own template.
"""

import sys as _sys

_sys.modules["scienceplots"] = None

import types
import unittest
from unittest import mock

import numpy as np

from lisatools.detector import EqualArmlengthOrbits
from lisatools.domains import TDSettings
from lisatools.reftemplate import segment_grid
from lisatools.sources.bbh.reftemplate import mbh_heterodyned_template
from lisatools.sources.bbh.waveform import PhenomTHMTDIOnFlyWaveform, phentax_available

DAY, DT, T0 = 86400.0, 5.0, 97729089.327664
NAMES = ("m1", "m2", "s1z", "s2z", "dist", "phi", "inc", "psi", "ra", "dec", "t_merge")
THETA = (1e6, 5e5, 0.3, -0.2, 3e4, 0.7, 1.0, 0.4, 1.3, -0.35, 20 * DAY)


def _changed(**values):
    """``THETA`` with some parameters replaced."""
    return tuple({**dict(zip(NAMES, THETA)), **values}.values())


m1, dist, phi, t_merge = THETA[0], THETA[4], THETA[5], THETA[10]
NEAR = _changed(m1=m1 * (1 + 1e-6), phi=phi + 1e-3, dist=dist * 1.001)
FAR = _changed(m1=m1 * 1.01)
LATE = _changed(t_merge=t_merge + 2000.0)


def _waveform():
    """30 days at 5 s, one-day STFT segments; with start_freq = 2e-4 the signal lasts ~20 days."""
    return PhenomTHMTDIOnFlyWaveform(
        waveform_kwargs=dict(
            higher_modes=[21, 33, 44],
            include_negative_modes=True,
            t_low_fit=True,
            coarse_grain=True,
            atol=1e-12,
            rtol=1e-12,
        ),
        Tobs=30 * DAY,
        waveform_t0=T0,
        data_td_settings=TDSettings(int(30 * DAY / DT), DT, t0=T0, force_backend="cpu"),
        tdi_generation="2nd generation",
        tdi_channels="XYZ",
        sampling_frequency=1.0 / DT,
        orbits=EqualArmlengthOrbits(force_backend="cpu"),
        start_freq=2e-4,
        use_reference_time=True,
        stft_dt=DAY,
        freq_min=1e-5,
        freq_max=0.1,
        force_backend="cpu",
    )


def _relative(a, b, scale):
    return np.linalg.norm(a - b) / np.linalg.norm(scale)


class FactoryInputTest(unittest.TestCase):
    def test_needs_an_stft_waveform(self):
        with self.assertRaisesRegex(ValueError, "STFT"):
            mbh_heterodyned_template(types.SimpleNamespace(analysis_domain="FD"))


@unittest.skipUnless(phentax_available, "phentax not available")
class MBHHeterodynedTemplateTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.wf = _waveform()
        cls.grid = segment_grid(cls.wf)
        cls.het = mbh_heterodyned_template(cls.wf)
        cls.het.set_reference(*THETA)
        cls.h0 = cls.het.fallback(*THETA)[0]

    @classmethod
    def tearDownClass(cls):
        del cls.wf, cls.grid, cls.het, cls.h0

    def test_reference_reproduces_the_fallback(self):
        out = self.het(*THETA)
        self.assertTrue(self.het.last_heterodyned.all())
        template, _, start_times = self.wf(*THETA)
        np.testing.assert_array_equal(out[0], self.grid.place(template, start_times))
        np.testing.assert_array_equal(out[2], [self.wf.data_t0])

    def test_near_proposal(self):
        out = self.het(*NEAR)[0]
        self.assertTrue(self.het.last_heterodyned.all())
        own = self.het.fallback(*NEAR)[0]
        self.assertLess(_relative(out, own, own - self.h0), 1e-2)

    def test_far_proposal_is_the_fallback(self):
        out = self.het(*FAR)[0]
        self.assertFalse(self.het.last_heterodyned.any())
        np.testing.assert_array_equal(out, self.het.fallback(*FAR)[0])

    def test_late_merger_falls_back(self):
        # by the span rule (the tracks move by 2000 s > edge_margin) or by the drift
        out = self.het(*LATE)[0]
        self.assertFalse(self.het.last_heterodyned.any())
        np.testing.assert_array_equal(out, self.het.fallback(*LATE)[0])

    def test_proposal_runs_the_response_on_the_nodes(self):
        with mock.patch.object(self.wf, "build_tdi_tracks", wraps=self.wf.build_tdi_tracks) as spy:
            self.het(*NEAR)
        self.assertTrue(self.het.last_heterodyned.all())
        (call,) = spy.call_args_list  # one call: no fallback
        nodes = call.kwargs["evaluation_times"]
        self.assertEqual(np.size(nodes), self.het.correction.nodes.size)
        self.assertLess(np.size(nodes), 400)

    def test_single_precision(self):
        double = mbh_heterodyned_template(self.wf, precision="double")
        double.set_reference(*THETA)
        out64 = double(*NEAR)[0]
        out32 = self.het(*NEAR)[0]
        self.assertTrue(self.het.last_heterodyned.all() and double.last_heterodyned.all())
        own = self.het.fallback(*NEAR)[0]
        self.assertLess(_relative(out32, out64, own - self.h0), 1e-4)


if __name__ == "__main__":
    unittest.main()

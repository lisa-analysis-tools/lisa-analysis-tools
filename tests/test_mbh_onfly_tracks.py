"""TDI on the fly: the per-mode tracks of an MBH waveform, without the dense evaluation.

``build_tdi_tracks`` runs the response on its nodes (its own grid, or times given by the caller)
and ``evaluate_tdi_tracks`` turns the tracks into the dense TDI channels; together they are
``compute_tdi_channels``.
"""

import sys as _sys

_sys.modules["scienceplots"] = None

import unittest

import numpy as np

from lisatools.sources.bbh.waveform import phentax_available
from tests.test_tdionfly_wrapper_conditioning import _phentax_onfly

THETA = (1e6, 5e5, 0.3, -0.2, 3e4, 0.7, 1.0, 0.4, 1.3, -0.35, 20 * 86400.0)


def _envelope(output):
    """Complex envelope at the nodes; unlike its split into amplitude and phase, it does not
    depend on the neighbouring nodes."""
    return output.tdi_amp * np.exp(-1j * output.tdi_phase)


@unittest.skipUnless(phentax_available, "phentax not available")
class MBHOnFlyTracksTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.wf = _phentax_onfly()
        cls.full = cls.wf.build_tdi_tracks(*THETA)

    @classmethod
    def tearDownClass(cls):
        del cls.wf, cls.full

    def test_split_reproduces_compute_tdi_channels(self):
        t, x = self.wf.evaluate_tdi_tracks(self.wf.build_tdi_tracks(*THETA))
        t2, x2 = self.wf.compute_tdi_channels(*THETA)
        np.testing.assert_array_equal(x, x2)
        np.testing.assert_array_equal(t, t2)

    def test_tracks_fields(self):
        tracks = self.full
        self.assertEqual((tracks.num_binaries, tracks.num_modes), (1, 8))
        num_sub, num_nodes = tracks.eval_times.shape
        self.assertEqual(num_sub, 8)
        out = tracks.output
        self.assertEqual(out.x.shape, (num_sub, num_nodes))  # FD target: no STFT anchors
        self.assertEqual(out.tdi_amp.shape, (num_sub, 3, num_nodes))
        self.assertEqual(out.tdi_phase.shape, (num_sub, 3, num_nodes))
        self.assertEqual(out.phase_ref.shape, (num_sub, num_nodes))
        self.assertEqual(tracks.mode_times.shape[0], num_sub)
        self.assertEqual(tracks.mode_amplitudes.shape, tracks.mode_times.shape)
        self.assertTrue(np.all(np.diff(tracks.mode_times, axis=-1) > 0))
        # the default nodes are the mode samples, in the detector frame
        np.testing.assert_array_equal(tracks.eval_times, tracks.mode_times)
        self.assertIsNone(tracks.inside)

    def test_nodes_given_by_the_caller(self):
        full = self.full
        nodes = full.eval_times[0, ::40]
        sub = self.wf.build_tdi_tracks(*THETA, evaluation_times=nodes, fill_splines=False)
        np.testing.assert_allclose(
            _envelope(sub.output), _envelope(full.output)[..., ::40], rtol=1e-9, atol=1e-30
        )
        np.testing.assert_allclose(
            sub.output.phase_ref, full.output.phase_ref[..., ::40], rtol=0, atol=1e-6
        )
        self.assertTrue(sub.inside.all())

    def test_nodes_outside_the_span_are_flagged(self):
        t = self.full.eval_times[0]
        extension = 1000.0 * np.arange(1, 6)  # 5000 s at both ends
        nodes = np.concatenate([t[0] - extension[::-1], t[::40], t[-1] + extension])
        sub = self.wf.build_tdi_tracks(*THETA, evaluation_times=nodes, fill_splines=False)
        self.assertEqual(sub.inside.shape, (8, nodes.size))
        np.testing.assert_array_equal(sub.inside[:, :5], False)
        np.testing.assert_array_equal(sub.inside[:, -5:], False)
        self.assertTrue(sub.inside[:, 5:-5].all())
        for values in (sub.output.tdi_amp, sub.output.tdi_phase, sub.output.phase_ref):
            self.assertTrue(np.all(np.isfinite(values)))


if __name__ == "__main__":
    unittest.main()

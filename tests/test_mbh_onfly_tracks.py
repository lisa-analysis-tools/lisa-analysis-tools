"""TDI on the fly: the per-mode tracks of an MBH waveform, without the dense evaluation.

``build_tdi_tracks`` runs the response on its nodes (its own grid, or times given by the caller)
and ``evaluate_tdi_tracks`` turns the tracks into the dense TDI channels; together they are
``compute_tdi_channels``.
"""

import sys as _sys

_sys.modules["scienceplots"] = None

import unittest

import numpy as np

from lisatools.detector import EqualArmlengthOrbits
from lisatools.domains import TDSettings
from lisatools.sources.bbh.waveform import PhenomTHMTDIOnFlyWaveform, phentax_available
from tests.test_tdionfly_wrapper_conditioning import T0, _phentax_onfly

THETA = (1e6, 5e5, 0.3, -0.2, 3e4, 0.7, 1.0, 0.4, 1.3, -0.35, 20 * 86400.0)


def _phentax_onfly_stft(dt=5.0, stft_dt=3600.0):
    """``_phentax_onfly`` with an STFT target."""
    td = TDSettings(int(30 * 86400 / dt), dt, t0=T0, force_backend="cpu")
    return PhenomTHMTDIOnFlyWaveform(
        waveform_kwargs=dict(
            higher_modes=[21, 33, 44],
            include_negative_modes=True,
            t_low_fit=True,
            coarse_grain=True,
        ),
        Tobs=30 * 86400.0,
        waveform_t0=T0,
        data_td_settings=td,
        tdi_generation="2nd generation",
        tdi_channels="XYZ",
        sampling_frequency=1.0 / dt,
        orbits=EqualArmlengthOrbits(force_backend="cpu"),
        start_freq=1e-3,
        use_reference_time=True,
        stft_dt=stft_dt,
        force_backend="cpu",
    )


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
        # a clipped node is the edge node: its time and its envelope
        c, c_full = _envelope(sub.output), _envelope(self.full.output)
        for clipped, edge in ((slice(0, 5), 0), (slice(-5, None), -1)):
            edge_time = sub.mode_times[:, edge, None]
            np.testing.assert_array_equal(
                sub.eval_times[:, clipped], np.broadcast_to(edge_time, (8, 5))
            )
            np.testing.assert_allclose(
                c[..., clipped],
                np.broadcast_to(c_full[..., edge, None], (8, 3, 5)),
                rtol=1e-9,
                atol=1e-30,
            )

    def test_clipped_nodes_need_fill_splines_false(self):
        t = self.full.eval_times[0]
        with self.assertRaisesRegex(ValueError, "fill_splines=False"):
            self.wf.build_tdi_tracks(*THETA, evaluation_times=np.r_[t[0] - 1000.0, t[::40]])

    def test_caller_nodes_are_checked(self):
        t = self.full.eval_times[0, ::40]
        cases = [
            (t[None], "1-D"),
            (t[:1], "at least 2 nodes"),
            (t[::-1], "strictly increasing"),
            (np.r_[t[:3], t[2:]], "strictly increasing"),  # a repeated node
        ]
        for nodes, message in cases:
            with self.subTest(message=message, shape=nodes.shape):
                with self.assertRaisesRegex(ValueError, message):
                    self.wf.build_tdi_tracks(*THETA, evaluation_times=nodes)

    def test_evaluate_needs_the_splines(self):
        nodes = self.full.eval_times[0, ::40]
        sub = self.wf.build_tdi_tracks(*THETA, evaluation_times=nodes, fill_splines=False)
        with self.assertRaisesRegex(ValueError, "fill_splines=True"):
            self.wf.evaluate_tdi_tracks(sub)


@unittest.skipUnless(phentax_available, "phentax not available")
class MBHOnFlyTracksSTFTTest(unittest.TestCase):
    """An STFT target adds zero anchors at both ends of its own nodes, never to the caller's."""

    @classmethod
    def setUpClass(cls):
        cls.wf = _phentax_onfly_stft()
        cls.own = cls.wf.build_tdi_tracks(*THETA)

    @classmethod
    def tearDownClass(cls):
        del cls.wf, cls.own

    def test_own_nodes_get_the_zero_anchors(self):
        own = self.own
        num_sub, num_nodes = own.eval_times.shape
        self.assertEqual(own.output.x.shape, (num_sub, num_nodes + 2))
        self.assertEqual(own.output.tdi_amp.shape, (num_sub, 3, num_nodes + 2))
        self.assertEqual(own.output.phase_ref.shape, (num_sub, num_nodes + 2))
        np.testing.assert_array_equal(own.output.x[:, 1:-1], own.eval_times)
        np.testing.assert_array_equal(own.output.tdi_amp[..., [0, -1]], 0.0)

    def test_caller_nodes_get_no_anchors(self):
        nodes = self.own.eval_times[0, ::40]
        sub = self.wf.build_tdi_tracks(*THETA, evaluation_times=nodes, fill_splines=False)
        self.assertEqual(sub.output.x.shape, (8, nodes.size))
        self.assertEqual(sub.output.tdi_amp.shape, (8, 3, nodes.size))
        self.assertEqual(sub.output.phase_ref.shape, (8, nodes.size))
        np.testing.assert_array_equal(sub.output.x, sub.eval_times)


if __name__ == "__main__":
    unittest.main()

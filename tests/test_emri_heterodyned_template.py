"""EMRI templates heterodyned with a reference: the adapter over the sparse track source (real
FEW, CPU).

A proposal near the reference is ``h0 + dh`` from the reference's segment tables; one too far away
is the waveform's own template. One waveform for the module, with every segment from the exact
time series (``cubic_tol=-1``), so that the truth has no chirp-model error. A FEW waveform holds
about 5.5 GB while alive: it is released in ``tearDownClass``. Skips without FEW or its data files.

FEW's DOPR853 keeps its step-size controller from one trajectory to the next, which FEW documents
can change a trajectory at the integrator's tolerance: the adapter starts every FEW call from a
fresh stepper, and the reference values here are made the same way (:func:`_fresh`).
"""

import gc
import types
import unittest

import numpy as np

DAY = 86400.0
T0 = 2.0e7
DT = 10.0
STFT_DT = 21600.0
NAMES = ("m1", "m2", "a", "p0", "e0", "x0", "dist", "qK", "phiK", "Pp", "Pt", "Pr", "ra", "dec")
PAR = (1e6, 10.0, 0.9, 9.5, 0.3, 1.0, 1.0, 0.5, 2.0, 0.3, 0.0, 1.2, 1.1, 0.4)
KW = dict(mode_selection_threshold=1e-2)


def _changed(**values):
    """``PAR`` with some parameters replaced."""
    return tuple({**dict(zip(NAMES, PAR)), **values}.values())


NEAR = _changed(p0=PAR[3] + 1e-6, Pp=PAR[9] + 1e-3, dist=PAR[6] * 1.001)
FAR = _changed(m1=PAR[0] * 1.01)
REFUSED = _changed(e0=0.95)


def _batch(*rows):
    """One ``(len(rows),)`` array per parameter."""
    return [np.array(column) for column in zip(*rows)]


def _fresh(wf, params, **kwargs):
    """The waveform's templates of ``params`` from a fresh FEW stepper, as the adapter calls it."""
    from few.trajectory.pool import reset_stepper

    reset_stepper(wf.waveform.waveform_generator.inspiral_generator)
    return wf(*params, **kwargs)


def _release(obj, *names):
    """Drop the objects held in ``obj.<names>`` and collect (FEW's amplitude data is large)."""
    for name in names:
        if hasattr(obj, name):
            delattr(obj, name)
    gc.collect()


def _relative(a, b, scale):
    return np.linalg.norm(a - b) / np.linalg.norm(scale)


class EMRIHeterodynedTemplateTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            from few.waveform import FastKerrEccentricEquatorialFlux  # noqa: F401
            from lisatools.detector import EqualArmlengthOrbits
            from lisatools.domains import TDSettings
            from lisatools.sources.emri.response import EMRI_INSPIRAL_KWARGS, EMRI_SUM_KWARGS
            from lisatools.sources.emri.waveform import EMRISparseSTFTWaveform

            cls.wf = EMRISparseSTFTWaveform(
                orbits=EqualArmlengthOrbits(force_backend="cpu"),
                waveform_class="FastKerrEccentricEquatorialFlux",
                waveform_kwargs=dict(
                    inspiral_kwargs=dict(EMRI_INSPIRAL_KWARGS), sum_kwargs=dict(EMRI_SUM_KWARGS)
                ),
                waveform_t0=T0 - DAY,
                data_td_settings=TDSettings(N=int(6 * DAY / DT), dt=DT, t0=T0),
                sampling_frequency=1 / DT,
                tukey_alpha=0.5,
                stft_dt=STFT_DT,
                freq_min=1e-4,
                freq_max=3e-2,
                cubic_tol=-1.0,
                fallback_via_polarizations=True,
                force_backend="cpu",
            )
            cls.h0 = _fresh(cls.wf, PAR, **KW)[0]
        except Exception as exc:  # pragma: no cover
            raise unittest.SkipTest(f"FEW unavailable: {exc}")
        from lisatools.sources.emri.reftemplate import emri_heterodyned_template

        cls.het = emri_heterodyned_template(cls.wf)
        cls.het.set_reference(*PAR, **KW)
        modes = cls.het.tracks_of.modes
        # the waveform's own template of NEAR with the reference's modes, and two templates'
        # track source with them
        cls.own = _fresh(cls.wf, NEAR, **KW, mode_selection=modes)[0]
        cls.pair = cls.wf._track_source(*_batch(PAR, FAR), **KW, mode_selection=modes)[0]

    @classmethod
    def tearDownClass(cls):
        _release(cls, "het", "pair", "wf")

    def test_reference_reproduces_the_fallback(self):
        self.het.set_reference(*PAR, **KW)
        np.testing.assert_array_equal(self.het(*PAR, **KW)[0], self.h0)
        self.assertTrue(self.het.last_heterodyned[0])  # h0 + dh, dh exactly zero
        self.assertEqual(self.het.last_drift[0], 0.0)

    def test_near_proposal(self):
        out = self.het(*NEAR, **KW)[0]
        self.assertTrue(self.het.last_heterodyned[0])
        self.assertLess(_relative(out, self.own, self.own - self.h0), 1e-2)

    def test_far_proposal_is_the_fallback(self):
        out = self.het(*FAR, **KW)[0]
        self.assertFalse(self.het.last_heterodyned[0])
        np.testing.assert_array_equal(out, _fresh(self.wf, FAR, **KW)[0])

    def test_batch(self):
        """Rows (near, far) in one call, each equal to its single call."""
        # near first: inside _track_source (not ours to edit) a row's trajectory starts from the
        # previous row's FEW stepper, so only the first row's tracks are bit for bit those of its
        # single call; the far row falls back, and the fallback is called on it alone
        out, start_freqs, start_times = self.het(*_batch(NEAR, FAR), **KW)
        np.testing.assert_array_equal(self.het.last_heterodyned, [True, False])
        np.testing.assert_array_equal(start_times, [self.wf.data_t0] * 2)
        self.assertEqual(start_freqs.shape, (2,))
        np.testing.assert_array_equal(out[0], self.het(*NEAR, **KW)[0][0])
        np.testing.assert_array_equal(out[1], self.het(*FAR, **KW)[0][0])

    def test_single_precision(self):
        """Complex64 tables and coefficients add far less than the tables' own error."""
        from lisatools.sources.emri.reftemplate import emri_heterodyned_template

        het64 = emri_heterodyned_template(self.wf, precision="double")
        het64.set_reference(*PAR, **KW)
        out64 = het64(*NEAR, **KW)[0]
        self.assertTrue(het64.last_heterodyned[0])
        out32 = self.het(*NEAR, **KW)[0]
        self.assertTrue(self.het.last_heterodyned[0])
        self.assertEqual(self.het.correction.tables.dtype, np.complex64)
        self.assertEqual(het64.correction.tables.dtype, np.complex128)
        self.assertLess(_relative(out32, out64, self.own - self.h0), 1e-4)

    def test_refused_parameters_raise_as_the_fallback(self):
        with self.assertRaises(Exception) as expected:
            self.wf(*REFUSED, **KW)
        with self.assertRaises(Exception) as raised:
            self.het(*REFUSED, **KW)
        self.assertIs(type(raised.exception), type(expected.exception))

    def test_eval_envelope_agrees_with_eval_tracks(self):
        """The splines of eval_tracks for two templates, clipped to each one's track span the
        same way (two times outside it too); component_mkn is the (m, k, n) of each carrier."""
        source = self.pair
        lo, hi = source.track_span()
        inside = np.linspace(lo.max(), hi.min(), 50)
        t = np.concatenate([[lo.min() - DAY], inside, [hi.max() + DAY]])
        amp, residual, carrier = source.eval_envelope(t)
        amp_tracks, phase = source.eval_tracks(t)[:2]
        np.testing.assert_array_equal(amp, amp_tracks)
        np.testing.assert_allclose(
            np.cos(carrier[:, None] + residual), np.cos(phase), rtol=0, atol=1e-9
        )
        mkn = source.component_mkn
        self.assertEqual(mkn.shape, (amp.shape[0], 3))
        for row in range(source.num_rows):  # carrier = m Phi_phi + k Phi_theta + n Phi_r
            mine = source.component_row == row
            fundamental = np.linalg.lstsq(mkn[mine], carrier[mine], rcond=None)[0]
            np.testing.assert_allclose(
                mkn[mine] @ fundamental, carrier[mine], rtol=0, atol=1e-9 * np.abs(carrier).max()
            )

    def test_carrier_tracks_follow_the_convention(self):
        """Rows from the flat harmonics, E the signed amplitude, Psi increasing; rows with
        another harmonic list are not ok and hold zeros."""
        from lisatools.reftemplate import CarrierTracks
        from lisatools.sources.emri.reftemplate import EMRICarrierTracks

        source, mkn = self.pair, self.het.tracks_of.mkn
        tracks = EMRICarrierTracks(source, mkn)
        self.assertIsInstance(tracks, CarrierTracks)
        np.testing.assert_array_equal(tracks.ok, [True, True])
        self.assertEqual(tracks.num_components, len(mkn))
        lo, hi = tracks.span()
        first = [0, len(mkn)]  # the first harmonic of each row
        np.testing.assert_array_equal(lo, source.track_span()[0][first])
        np.testing.assert_array_equal(hi, source.track_span()[1][first])
        t = np.linspace(lo.max(), hi.min(), 50)
        amp = source.eval_envelope(t)[0]
        np.testing.assert_array_equal(tracks.envelope(t), amp.reshape(2, len(mkn), *amp.shape[1:]))
        self.assertTrue((np.diff(tracks.carrier(t), axis=-1) > 0).all())

        other = EMRICarrierTracks(source, mkn[::-1])
        np.testing.assert_array_equal(other.ok, [False, False])
        self.assertFalse(other.envelope(t).any())
        self.assertTrue(np.isfinite(other.carrier(t)).all())

    def test_custom_fallback_is_placed_on_the_data_grid(self):
        """A fallback on its own grid (the dense waveform's) lands on the data grid; with
        overlapping segments it must make that grid itself and is used as given."""
        from lisatools.sources.emri.reftemplate import emri_heterodyned_template

        local = self.h0[:, :, 2:5]
        output = (local, np.full(1, 1e-4), np.full(1, self.wf.data_t0 + 2 * STFT_DT))

        def dense(*params, **kwargs):
            return output

        template, _, start_times = emri_heterodyned_template(self.wf, fallback=dense).fallback(*PAR)
        expected = np.zeros_like(self.h0)
        expected[:, :, 2:5] = local
        np.testing.assert_array_equal(template, expected)
        np.testing.assert_array_equal(start_times, [self.wf.data_t0])
        overlapping = emri_heterodyned_template(self.wf, fallback=dense, overlap=2)
        self.assertIs(overlapping.fallback(*PAR), output)

    def test_factory_checks_its_inputs(self):
        from lisatools.sources.emri.reftemplate import emri_heterodyned_template

        with self.assertRaisesRegex(ValueError, "EMRISparseSTFTWaveform"):
            emri_heterodyned_template(types.SimpleNamespace(analysis_domain="STFT"))
        with self.assertRaisesRegex(ValueError, "overlap"):
            emri_heterodyned_template(self.wf, overlap=2)
        self.assertEqual(self.het.correction.n_side, self.wf.n_side)


if __name__ == "__main__":
    unittest.main()

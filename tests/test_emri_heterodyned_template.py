"""EMRI templates heterodyned with a reference: the adapter over the sparse track source (real
FEW, CPU).

A proposal near the reference is ``h0 + dh`` from the reference's segment tables; one too far away
is the waveform's own template. One waveform for the module, with every segment from the exact
time series (``cubic_tol=-1``), so that the truth has no chirp-model error. A FEW waveform holds
about 5.5 GB while alive: it is released in ``tearDownClass``. Skips without FEW or its data files.

The sparse response starts every FEW call from a fresh stepper, so a template does not depend on
the calls before it: plain calls of the waveform are the reference values.
"""

import gc
import inspect
import types
import unittest
from unittest import mock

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
NEAR2 = _changed(p0=PAR[3] - 1e-6, Pr=PAR[11] + 1e-3, dist=PAR[6] * 0.999)
FAR = _changed(m1=PAR[0] * 1.01)
SHIFTED = _changed(qK=PAR[7] + 0.03)  # near, but FEW's free selection drops the (2, 2, 0, 4) mode
REFUSED = _changed(e0=0.95)


def _batch(*rows):
    """One ``(len(rows),)`` array per parameter."""
    return [np.array(column) for column in zip(*rows)]


def _release(obj, *names):
    """Drop the objects held in ``obj.<names>`` and collect (FEW's amplitude data is large)."""
    for name in names:
        if hasattr(obj, name):
            delattr(obj, name)
    gc.collect()


def _relative(a, b, scale):
    return np.linalg.norm(a - b) / np.linalg.norm(scale)


def _few_unavailable():
    """The errors that mean FEW (gpu_backend) or its data files are not available here."""
    try:
        from few.utils.exceptions import FileManagerException, MissingDependency
    except ImportError:
        return (ImportError,)
    return (ImportError, FileManagerException, MissingDependency)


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
            cls.h0 = cls.wf(*PAR, **KW)[0]
        except _few_unavailable() as exc:  # pragma: no cover
            raise unittest.SkipTest(f"FEW unavailable: {exc}")
        from lisatools.sources.emri.reftemplate import emri_heterodyned_template

        # free fallback selection, the default before 2026-12-16: the tests on cls.het compare the
        # fallback with the plain waveform call. Factor 1 (the list before 2026-12-17): the
        # reference's template (made with the reference's list) is compared with the free call's
        # cls.h0, which has that list only at factor 1
        cls.het = emri_heterodyned_template(
            cls.wf, pin_fallback_modes=False, reference_threshold_factor=1
        )
        cls.het.set_reference(*PAR, **KW)
        modes = cls.het.tracks_of.modes
        # the waveform's own template of NEAR with the reference's modes, and two templates'
        # track source with them
        cls.own = cls.wf(*NEAR, **KW, mode_selection=modes)[0]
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
        np.testing.assert_array_equal(out, self.wf(*FAR, **KW)[0])

    def test_batch(self):
        """Every row of a batch is its single call bit for bit, in any order, heterodyned or not."""
        rows = dict(near=NEAR, near2=NEAR2, far=FAR)
        single = {name: self.het(*params, **KW)[0][0] for name, params in rows.items()}
        for names, heterodyned in (
            (("near", "far"), [True, False]),
            (("far", "near"), [False, True]),
            (("near", "near2"), [True, True]),
        ):
            with self.subTest(rows=names):
                out, start_freqs, start_times = self.het(*_batch(*map(rows.get, names)), **KW)
                np.testing.assert_array_equal(self.het.last_heterodyned, heterodyned)
                np.testing.assert_array_equal(start_times, [self.wf.data_t0] * 2)
                self.assertEqual(start_freqs.shape, (2,))
                for row, name in enumerate(names):
                    np.testing.assert_array_equal(out[row], single[name], err_msg=name)

    def test_batch_at_the_defaults(self):
        """At the factory's defaults (pinned, the 0.01 margin), every row of a batch, heterodyned
        or not, is its single call bit for bit."""
        from lisatools.sources.emri.reftemplate import emri_heterodyned_template

        het = emri_heterodyned_template(self.wf)
        het.set_reference(*PAR, **KW)
        rows = dict(near=NEAR, far=FAR)
        single = {name: het(*params, **KW)[0][0] for name, params in rows.items()}
        out = het(*_batch(NEAR, FAR), **KW)[0]
        np.testing.assert_array_equal(het.last_heterodyned, [True, False])
        for row, name in enumerate(rows):
            np.testing.assert_array_equal(out[row], single[name], err_msg=name)

    def test_single_precision(self):
        """Complex64 tables and coefficients add far less than the tables' own error."""
        from lisatools.sources.emri.reftemplate import emri_heterodyned_template

        het64 = emri_heterodyned_template(  # cls.het's settings, in double precision
            self.wf, precision="double", pin_fallback_modes=False, reference_threshold_factor=1
        )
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
        before = np.array([lo.min() - DAY])  # outside both rows' spans: no signal there
        self.assertFalse(tracks.envelope(before).any())
        self.assertTrue(np.isfinite(tracks.carrier(before)).all())

        other = EMRICarrierTracks(source, mkn[::-1])
        np.testing.assert_array_equal(other.ok, [False, False])
        self.assertFalse(other.envelope(t).any())
        self.assertTrue(np.isfinite(other.carrier(t)).all())

    def test_custom_fallback_is_placed_on_the_data_grid(self):
        """A fallback on its own grid (the dense waveform's) lands on the data grid; with
        overlapping segments it must make that grid itself, with the window it gives the
        tables, and is used as given."""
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
        hann = np.hanning(self.wf.nperseg)
        overlapping = emri_heterodyned_template(self.wf, fallback=dense, overlap=2, window=hann)
        self.assertIs(overlapping.fallback(*PAR), output)
        np.testing.assert_array_equal(overlapping.correction.grid.window, hann)

    def test_factory_checks_its_inputs(self):
        from lisatools.sources.emri.reftemplate import emri_heterodyned_template

        with self.assertRaisesRegex(ValueError, "EMRISparseSTFTWaveform"):
            emri_heterodyned_template(types.SimpleNamespace(analysis_domain="STFT"))
        with self.assertRaisesRegex(ValueError, "overlap"):
            emri_heterodyned_template(self.wf, overlap=2)
        with self.assertRaisesRegex(ValueError, "window of the fallback"):
            emri_heterodyned_template(self.wf, fallback=lambda *p, **k: None, overlap=2)
        # the default fallback makes h0 with the waveform's window: the tables must use it too
        with self.assertRaisesRegex(ValueError, "needs the fallback that uses it"):
            emri_heterodyned_template(self.wf, window=np.hanning(self.wf.nperseg))
        own = emri_heterodyned_template(self.wf, window=self.wf.stft_window)
        np.testing.assert_array_equal(own.correction.grid.window, self.wf.stft_window)
        # the tables' own band and tail, not the waveform's fill band (n_side 30)
        self.assertEqual((self.het.correction.n_side, self.het.correction.tail), (60, 64800.0))
        with self.assertRaisesRegex(ValueError, r"positionally.*\['dec', 'ra'\]"):
            self.het(*PAR[:12], ra=PAR[12], dec=PAR[13], **KW)

    def test_pinned_fallback_takes_the_reference_modes(self):
        """pin_fallback_modes: from the reference's own template on, the fallback is called with
        the reference's modes; a new reference's template takes the new list, never the old one.
        (Off: the plain waveform call, as test_far_proposal_is_the_fallback checks.)"""
        from lisatools.sources.emri.reftemplate import emri_heterodyned_template
        from lisatools.sources.emri.waveform import EMRISparseSTFTWaveform

        call = EMRISparseSTFTWaveform.__call__
        het = emri_heterodyned_template(self.wf, pin_fallback_modes=True)
        with mock.patch.object(EMRISparseSTFTWaveform, "__call__", autospec=True, side_effect=call):
            het.set_reference(*PAR, **KW)
            out = het(*FAR, **KW)[0]
            self.assertFalse(het.last_heterodyned[0])
            batch = het(*_batch(NEAR, FAR), **KW)[0]  # a mixed batch: FAR is rejected
            np.testing.assert_array_equal(het.last_heterodyned, [True, False])
            made_reference, made_far, made_batch = EMRISparseSTFTWaveform.__call__.call_args_list
        modes = het.tracks_of.modes
        self.assertEqual(made_reference.kwargs["mode_selection"], modes)
        self.assertEqual(made_far.kwargs["mode_selection"], modes)
        self.assertEqual(made_batch.kwargs["mode_selection"], modes)
        np.testing.assert_array_equal(out, self.wf(*FAR, **KW, mode_selection=modes)[0])
        np.testing.assert_array_equal(het.fallback(*FAR, **KW)[0], out)
        # in the batch, the rejected row is its pinned single call and the other its own
        np.testing.assert_array_equal(batch[1], het.fallback(*FAR, **KW)[0][0])
        np.testing.assert_array_equal(batch[0], het(*NEAR, **KW)[0][0])

        # SHIFTED's free selection drops a harmonic of PAR's: its reference takes its own list
        with mock.patch.object(EMRISparseSTFTWaveform, "__call__", autospec=True, side_effect=call):
            het.set_reference(*SHIFTED, **KW)
            (made_reference,) = EMRISparseSTFTWaveform.__call__.call_args_list
        shifted = het.tracks_of.modes
        self.assertNotEqual(shifted, modes)
        self.assertEqual(made_reference.kwargs["mode_selection"], shifted)
        own = self.wf(*SHIFTED, **KW, mode_selection=shifted)[0]
        np.testing.assert_array_equal(het(*SHIFTED, **KW)[0], own)
        self.assertTrue(het.last_heterodyned[0])

    def test_pinned_reference_is_the_pinned_fallback(self):
        """With pin_fallback_modes, the reference returns the pinned fallback's template, bit for
        bit."""
        from lisatools.sources.emri.reftemplate import emri_heterodyned_template

        het = emri_heterodyned_template(self.wf, pin_fallback_modes=True)
        het.set_reference(*PAR, **KW)
        out = het(*PAR, **KW)[0]
        self.assertTrue(het.last_heterodyned[0])
        np.testing.assert_array_equal(out, het.fallback(*PAR, **KW)[0])

    def test_default_pins_the_fallback_modes(self):
        """Without the keyword the template pins (the default since 2026-12-16): the reference's
        template is made with the reference's modes and is the pinned fallback's, bit for bit."""
        from lisatools.sources.emri.reftemplate import emri_heterodyned_template
        from lisatools.sources.emri.waveform import EMRISparseSTFTWaveform

        default = inspect.signature(emri_heterodyned_template).parameters["pin_fallback_modes"]
        self.assertIs(default.default, True)
        call = EMRISparseSTFTWaveform.__call__
        het = emri_heterodyned_template(self.wf)
        self.assertTrue(het.pin_fallback_modes)
        with mock.patch.object(EMRISparseSTFTWaveform, "__call__", autospec=True, side_effect=call):
            het.set_reference(*PAR, **KW)
            (made_reference,) = EMRISparseSTFTWaveform.__call__.call_args_list
        self.assertEqual(made_reference.kwargs["mode_selection"], het.tracks_of.modes)
        out = het(*PAR, **KW)[0]
        self.assertTrue(het.last_heterodyned[0])
        np.testing.assert_array_equal(out, het.fallback(*PAR, **KW)[0])

    def test_default_reference_list_has_a_margin(self):
        """By default (since 2026-12-17) the reference's FEW modes are those FEW selects at 1/100
        of the call's threshold, a list that holds the call's own; reference_threshold_factor=1
        gives the call's own list exactly, and an explicit mode_selection is used as given. The
        threshold read when the call gives none is the one FEW applies."""
        from lisatools.sources.emri.reftemplate import (
            _few_call_threshold,
            emri_heterodyned_template,
        )

        parameter = inspect.signature(emri_heterodyned_template).parameters
        self.assertEqual(parameter["reference_threshold_factor"].default, 0.01)
        tracks_of = self.het.tracks_of
        own = tracks_of._modes_of(PAR, KW)  # one FEW call, as before 2026-12-17
        scaled = {**KW, "mode_selection_threshold": 0.01 * KW["mode_selection_threshold"]}
        margin = tracks_of._modes_of(PAR, scaled)
        het = emri_heterodyned_template(self.wf)
        het.set_reference(*PAR, **KW)
        self.assertEqual(het.tracks_of.modes, margin)
        self.assertLess(set(own), set(margin))
        het.set_reference(*PAR, **KW, mode_selection=own)
        self.assertEqual(het.tracks_of.modes, own)
        one = emri_heterodyned_template(self.wf, reference_threshold_factor=1)
        one.set_reference(*PAR, **KW)
        self.assertEqual(one.tracks_of.modes, own)
        default = _few_call_threshold(self.wf._sparse_setup()[0].few_gen)
        explicit = tracks_of._modes_of(PAR, {"mode_selection_threshold": default})
        self.assertEqual(tracks_of._modes_of(PAR, {}), explicit)

    def test_unpinned_margin_near_proposal(self):
        """Unpinned, with the default margin: the reference's own template is made with the
        reference's list (the correction is relative to it), so the near proposal of
        test_near_proposal matches the fallback on that list within the same tolerance (with h0
        at the call's own list it was off by 1.0); a refused row keeps the free selection."""
        from lisatools.sources.emri.reftemplate import emri_heterodyned_template

        het = emri_heterodyned_template(self.wf, pin_fallback_modes=False)
        het.set_reference(*PAR, **KW)
        modes = het.tracks_of.modes
        h0 = self.wf(*PAR, **KW, mode_selection=modes)[0]
        np.testing.assert_array_equal(het(*PAR, **KW)[0], h0)
        own = self.wf(*NEAR, **KW, mode_selection=modes)[0]
        out = het(*NEAR, **KW)[0]
        self.assertTrue(het.last_heterodyned[0])
        self.assertLess(_relative(out, own, own - h0), 1e-2)
        out = het(*FAR, **KW)[0]
        self.assertFalse(het.last_heterodyned[0])
        np.testing.assert_array_equal(out, self.wf(*FAR, **KW)[0])

    def test_reference_threshold_factor_is_checked(self):
        from lisatools.sources.emri.reftemplate import emri_heterodyned_template

        for factor in (0, 0.0, -0.01, 1.01, 100.0, float("nan")):
            with self.subTest(factor=factor), self.assertRaises(ValueError):
                emri_heterodyned_template(self.wf, reference_threshold_factor=factor)

    def test_pinned_fallback_does_not_jump(self):
        """A proposal whose free selection differs from the reference's (SHIFTED drops one): with
        the option, its heterodyned and fallback templates differ by the small near-proposal
        error; the free fallback differs by O(1), the jump the option removes."""
        from lisatools.sources.emri.reftemplate import emri_heterodyned_template

        het = emri_heterodyned_template(self.wf, pin_fallback_modes=True)
        het.set_reference(*PAR, **KW)
        out = het(*SHIFTED, **KW)[0]
        self.assertTrue(het.last_heterodyned[0])
        pinned, free = het.fallback(*SHIFTED, **KW)[0], self.wf(*SHIFTED, **KW)[0]
        self.assertLess(_relative(out, pinned, pinned - self.h0), 1e-2)
        self.assertGreater(_relative(out, free, pinned - self.h0), 1.0)

    def test_boxcar_window(self):
        """tukey_alpha = 0 (a boxcar window, as the waveform makes its templates): the factory
        passes that window to the grid and the reference returns the fallback's template. The
        fixture's tukey_alpha is set to 0 for the test, rather than building a second waveform
        (5.5 GB): with cubic_tol=-1 every segment is windowed with stft_window."""
        from lisatools.sources.emri.reftemplate import emri_heterodyned_template

        alpha, self.wf.tukey_alpha = self.wf.tukey_alpha, 0.0
        try:
            # vs the free call, whose list the reference's template has only at factor 1
            het = emri_heterodyned_template(
                self.wf, pin_fallback_modes=False, reference_threshold_factor=1
            )
            np.testing.assert_array_equal(het.correction.grid.window, np.ones(self.wf.nperseg))
            het.set_reference(*PAR, **KW)
            out = het(*PAR, **KW)[0]
            self.assertTrue(het.last_heterodyned[0])
            np.testing.assert_array_equal(out, self.wf(*PAR, **KW)[0])
        finally:
            self.wf.tukey_alpha = alpha


HARMONICS = [(2, 0, 0), (-2, 0, 0), (2, 0, 1)]
REORDERED = [(-2, 0, 0), (2, 0, 0), (2, 0, 1)]
MORE = HARMONICS + [(3, 0, 0)]


def _fake_source(rows_mkn, spans, nch=3):
    """A track source whose row ``r`` has the harmonics ``rows_mkn[r]`` on ``spans[r]``:
    ``amp = (c + 1) cos t``, ``r = 0.01 sin t`` and carrier ``rate t`` in the direction of ``m``
    (of ``n`` for ``m = 0``), with times clipped to the span as the real source clips them.
    ``calls`` records the times of every ``eval_envelope``."""
    rows = np.array([r for r, mkn in enumerate(rows_mkn) for _ in mkn], dtype=np.int64)
    mkn = np.array([h for mkn in rows_mkn for h in mkn], dtype=np.int64).reshape(-1, 3)
    lo, hi = (np.array([spans[r][k] for r in rows], dtype=float) for k in (0, 1))
    direction = np.where(mkn[:, 0] != 0, np.sign(mkn[:, 0]), np.sign(mkn[:, 2]))
    rate = direction * (1.0 + np.arange(rows.size))
    calls = []

    def eval_envelope(t):
        calls.append(t)
        tc = np.clip(np.asarray(t, dtype=float)[None, :], lo[:, None], hi[:, None])
        level = np.ones((1, nch, 1))
        amp = (1.0 + np.arange(rows.size))[:, None, None] * np.cos(tc)[:, None, :] * level
        return amp, 0.01 * np.sin(tc)[:, None, :] * level, rate[:, None] * tc

    return types.SimpleNamespace(
        xp=np,
        num_rows=len(rows_mkn),
        component_row=rows,
        component_mkn=mkn,
        track_span=lambda: (lo, hi),
        signal_span=lambda: (lo, hi),
        eval_envelope=eval_envelope,
        td_channels=lambda row, t: np.zeros((nch, len(t))),
        calls=calls,
    )


def _fake_waveform(harmonics, spans):
    """A stand-in of the sparse waveform for the reference step: row ``r`` of a call has the
    harmonics ``harmonics[int(m1_r)]`` on ``spans[int(m1_r)]``, and FEW's modes of a template are
    ``(2, m, k, n)`` of its harmonics."""

    def few_holder(few_args, **kwargs):
        m, k, n = np.array(harmonics[int(few_args[0])]).T
        return types.SimpleNamespace(ls=np.full(m.size, 2), ms=m, ks=k, ns=n)

    def track_source(*params, mode_selection=None, **kwargs):
        rows = np.atleast_1d(params[0]).astype(int)
        return (_fake_source([harmonics[r] for r in rows], [spans[r] for r in rows]),)

    return types.SimpleNamespace(
        convert_sky_coords=lambda ra, dec: (ra, dec),
        _sparse_setup=lambda: (types.SimpleNamespace(few_holder=few_holder),),
        _track_source=track_source,
    )


class _StubCorrection:
    """A correction that asks the reference's tracks at one node and refuses it when told to."""

    nodes = np.array([50.0])

    def __init__(self):
        self.refuse = False

    def set_reference(self, tracks0, at_nodes):
        at_nodes(self.nodes)
        if self.refuse:
            raise ValueError("refused")


class EMRIReferenceStepTest(unittest.TestCase):
    """The factory's template over a fake waveform, without FEW: the reference step fixes the
    reference's modes and harmonics, tracks_of changes neither, and a failed reference leaves
    none (nor a pinned fallback)."""

    def setUp(self):
        try:  # the package imports few (no waveform is built here)
            from lisatools.sources.emri.reftemplate import (
                _EMRIHeterodynedTemplate,
                _ReferenceModeTracks,
            )
        except ImportError as exc:  # pragma: no cover
            raise unittest.SkipTest(f"lisatools.sources.emri unavailable: {exc}")
        waveform = _fake_waveform([HARMONICS, MORE], [(0.0, 100.0), (10.0, 90.0)])
        self.calls = []  # keywords of every fallback call

        def fallback(*params, **kwargs):
            self.calls.append(kwargs)
            return (np.zeros((1, 3, 2, 2)),)

        self.het = _EMRIHeterodynedTemplate(
            fallback, _ReferenceModeTracks(waveform), _StubCorrection(), pin_fallback_modes=True
        )
        self.modes = [(2, *h) for h in HARMONICS]

    @staticmethod
    def params(m1):
        """14 parameters, the first selecting the fake's harmonics."""
        return (float(m1),) + (0.0,) * 13

    def test_tracks_of_leaves_the_reference_alone(self):
        self.het.set_reference(*self.params(0))
        tracks_of = self.het.tracks_of
        self.assertEqual(tracks_of.modes, self.modes)
        np.testing.assert_array_equal(tracks_of.mkn, HARMONICS)
        self.assertEqual(self.calls[-1]["mode_selection"], self.modes)  # the pinned reference
        other = tracks_of(self.params(1), None)  # another harmonic list, asked at any time
        self.assertEqual(tracks_of.modes, self.modes)
        np.testing.assert_array_equal(tracks_of.mkn, HARMONICS)
        np.testing.assert_array_equal(other.ok, [False])

    def test_reference_threshold_of_the_factor(self):
        """The reference's FEW call is made at the factor times the call's threshold, else times
        FEW's call default (read from the generator; None there: its mode selector's); the
        factor 1 and an explicit mode_selection leave the keywords alone."""
        from lisatools.sources.emri.reftemplate import _few_call_threshold, _ReferenceModeTracks

        seen = []  # keywords of every FEW call

        class Generator:
            mode_selector = types.SimpleNamespace(mode_selection_threshold=7e-3)

            def _generate_waveform(self, *args, mode_selection_threshold=3e-3, **kwargs):
                raise AssertionError("not called")

        def few_holder(few_args, **kwargs):
            seen.append(kwargs)
            m, k, n = np.array(HARMONICS).T
            return types.SimpleNamespace(ls=np.full(m.size, 2), ms=m, ks=k, ns=n)

        response = types.SimpleNamespace(few_holder=few_holder, few_gen=Generator())
        waveform = types.SimpleNamespace(
            convert_sky_coords=lambda ra, dec: (ra, dec), _sparse_setup=lambda: (response,)
        )
        tracks_of = _ReferenceModeTracks(waveform)
        calls = [
            ({}, 0.01),
            ({"mode_selection_threshold": 1e-4}, 0.01),
            ({"mode_selection_threshold": None}, 0.5),
            ({"mode_selection_threshold": 1e-4}, 1.0),
            ({"mode_selection_threshold": 1e-4, "mode_selection": self.modes}, 0.01),
        ]
        for kwargs, factor in calls:
            self.assertEqual(tracks_of._modes_of(self.params(0), kwargs, factor), self.modes)
        thresholds = [kwargs.get("mode_selection_threshold") for kwargs in seen]
        self.assertEqual(thresholds[:3], [0.01 * 3e-3, 0.01 * 1e-4, 0.5 * 7e-3])
        self.assertEqual(seen[3:], [kwargs for kwargs, _ in calls[3:]])

        class Callable(Generator):  # a __call__ with the keyword comes first
            def __call__(self, *args, mode_selection_threshold=2e-3, **kwargs):
                raise AssertionError("not called")

        self.assertEqual(_few_call_threshold(Callable()), 2e-3)
        with self.assertRaises(ValueError):
            _few_call_threshold(types.SimpleNamespace())

    def test_failed_reference_leaves_nothing(self):
        self.het.set_reference(*self.params(0))
        self.het.correction.refuse = True
        with self.assertRaisesRegex(ValueError, "refused"):
            self.het.set_reference(*self.params(1))
        self.assertIsNone(self.het.tracks_of.modes)
        self.assertIsNone(self.het.tracks_of.mkn)
        self.het.fallback(*self.params(0))
        self.assertNotIn("mode_selection", self.calls[-1])  # nothing pinned

    def test_reference_refused_before_the_base_leaves_none(self):
        """A failure while reading the modes, before the base's set_reference: the previous
        reference is dropped too, so the object cannot go on with it unpinned."""
        self.het.set_reference(*self.params(0))
        with self.assertRaisesRegex(ValueError, "positionally"):  # 13 parameters
            self.het.set_reference(*self.params(0)[:13])
        with self.assertRaisesRegex(RuntimeError, "set_reference"):
            self.het(*self.params(0))
        self.assertIsNone(self.het.tracks_of.modes)
        self.assertIsNone(self.het.tracks_of.mkn)
        self.het.fallback(*self.params(0))
        self.assertNotIn("mode_selection", self.calls[-1])  # nothing pinned
        self.het.set_reference(*self.params(0))  # a valid reference works again
        self.assertEqual(self.het.tracks_of.modes, self.modes)
        self.assertEqual(self.calls[-1]["mode_selection"], self.modes)


class EMRICarrierTracksTest(unittest.TestCase):
    """EMRICarrierTracks over a fake track source, without a FEW waveform: rows of different
    harmonic counts, an untracked row, a reordered list, and the zero envelope outside a row's
    span."""

    @classmethod
    def setUpClass(cls):
        try:  # the package imports few (no waveform is built here)
            from lisatools.sources.emri.reftemplate import EMRICarrierTracks
        except ImportError as exc:  # pragma: no cover
            raise unittest.SkipTest(f"lisatools.sources.emri unavailable: {exc}")

        cls.Tracks = EMRICarrierTracks
        # row 1 is untracked (no harmonics), row 2 has one harmonic more, row 3 another order
        cls.source = _fake_source(
            [HARMONICS, [], MORE, REORDERED], [(0.0, 100.0), (0.0, 0.0), (10.0, 90.0), (5.0, 80.0)]
        )

    def test_rows_with_the_expected_harmonics_are_ok(self):
        t = np.linspace(20.0, 70.0, 7)  # inside every span
        amp = self.source.eval_envelope(t)[0]
        for expected, row, first in ((None, 0, 0), (MORE, 2, 3), (REORDERED, 3, 7)):
            tracks = self.Tracks(self.source, expected)
            size = len(tracks.mkn)
            np.testing.assert_array_equal(tracks.ok, np.arange(4) == row)
            self.assertEqual(tracks.num_components, size)
            envelope, carrier = tracks.envelope(t), tracks.carrier(t)
            self.assertEqual(envelope.shape, (4, size, 3, t.size))
            np.testing.assert_array_equal(envelope[row], amp[first : first + size])
            self.assertFalse(np.delete(envelope, row, axis=0).any())
            self.assertTrue(np.isfinite(carrier).all())
            self.assertTrue((np.diff(carrier[row], axis=-1) > 0).all())  # the -m partner too
        lo, hi = self.Tracks(self.source).span()
        np.testing.assert_array_equal(lo, [0.0, np.inf, 10.0, 5.0])  # empty for the untracked row
        np.testing.assert_array_equal(hi, [100.0, -np.inf, 90.0, 80.0])

    def test_envelope_is_zero_outside_the_span(self):
        tracks = self.Tracks(self.source, REORDERED)  # row 3, span [5, 80]
        t = np.array([0.0, 5.0, 40.0, 80.0, 95.0])
        envelope, amp = tracks.envelope(t)[3], self.source.eval_envelope(t)[0][7:]
        self.assertFalse(envelope[..., [0, 4]].any())
        np.testing.assert_array_equal(envelope[..., 1:4], amp[..., 1:4])
        self.assertTrue(np.isfinite(tracks.carrier(t)).all())

    def test_envelope_and_carrier_share_one_evaluation(self):
        tracks = self.Tracks(self.source)
        t = np.linspace(20.0, 70.0, 7)
        before = len(self.source.calls)
        tracks.envelope(t)
        tracks.carrier(t)
        self.assertEqual(len(self.source.calls) - before, 1)
        tracks.carrier(t.copy())  # other times: evaluated again
        self.assertEqual(len(self.source.calls) - before, 2)

    def test_source_without_harmonics(self):
        tracks = self.Tracks(_fake_source([[], []], [(0.0, 1.0), (0.0, 1.0)]))
        t = np.linspace(0.0, 1.0, 5)
        np.testing.assert_array_equal(tracks.ok, [False, False])
        self.assertEqual(tracks.envelope(t).shape, (2, 0, 3, 5))
        self.assertEqual(tracks.carrier(t).shape, (2, 0, 3, 5))


if __name__ == "__main__":
    unittest.main()

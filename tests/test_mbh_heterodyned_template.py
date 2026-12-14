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
from lisatools.response.local_clock import merger_day_origin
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


def _waveform(stft_dt=DAY, **kwargs):
    """30 days at 5 s, one-day STFT segments (``stft_dt=None``: an FD target); with
    start_freq = 2e-4 the signal lasts 12.8 days (days 7.2 to 20). ``kwargs`` go to the
    waveform; ``merger_response="onfly"`` unless given (the sparse template and the raw track
    APIs refuse the bounded merger)."""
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
        stft_dt=stft_dt,
        freq_min=1e-5,
        freq_max=0.1,
        force_backend="cpu",
        **{"merger_response": "onfly", **kwargs},
    )


def _relative(a, b, scale):
    return np.linalg.norm(a - b) / np.linalg.norm(scale)


def _settings(**changes):
    """A stand-in with the settings ``segment_grid`` reads (no phentax)."""
    settings = dict(
        analysis_domain="STFT",
        domain_settings=types.SimpleNamespace(N=int(30 * DAY / DT)),
        dt=DT,
        data_t0=T0,
        nperseg=int(DAY / DT),
        tukey_alpha=0.01,
        freq_min=1e-5,
        freq_max=0.1,
        xp=np,
    )
    return types.SimpleNamespace(**{**settings, **changes})


class FactoryInputTest(unittest.TestCase):
    def test_needs_an_stft_waveform(self):
        with self.assertRaisesRegex(ValueError, "STFT"):
            mbh_heterodyned_template(types.SimpleNamespace(analysis_domain="FD"), method="sparse")

    def test_fallback_on_another_grid(self):
        fewer_segments = types.SimpleNamespace(N=int(29 * DAY / DT))
        for changes in (
            dict(nperseg=int(DAY / DT) // 2),  # another stft_dt
            dict(domain_settings=fewer_segments),
            dict(freq_max=0.05),
            dict(dt=2 * DT),
        ):
            with self.subTest(**changes):
                with self.assertRaisesRegex(ValueError, "grid"):
                    mbh_heterodyned_template(
                        _settings(), method="sparse", fallback=_settings(**changes)
                    )
        with self.assertRaisesRegex(ValueError, "window"):
            mbh_heterodyned_template(
                _settings(), method="sparse", fallback=_settings(tukey_alpha=0.1)
            )
        for fallback in (_settings(), lambda *params: None):  # same grid; a plain callable
            mbh_heterodyned_template(_settings(), method="sparse", fallback=fallback)

    def test_fallback_with_some_grid_settings_is_checked(self):  # not taken for a plain callable
        seven = _settings()
        del seven.freq_max
        with self.assertRaisesRegex(AttributeError, "freq_max"):
            mbh_heterodyned_template(_settings(), method="sparse", fallback=seven)


@unittest.skipUnless(phentax_available, "phentax not available")
class MBHHeterodynedTemplateTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.wf = _waveform()
        cls.grid = segment_grid(cls.wf)
        cls.het = mbh_heterodyned_template(cls.wf, method="sparse")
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
        # Spied on the class: the template runs a copy of the waveform bound to the reference's day.
        cls = type(self.wf)
        with (
            mock.patch.object(cls, "build_tdi_tracks", autospec=True,
                              side_effect=cls.build_tdi_tracks) as spy,
            mock.patch.object(cls, "_response_at_nodes", autospec=True,
                              side_effect=cls._response_at_nodes) as response,
        ):
            self.het(*NEAR)
        self.assertTrue(self.het.last_heterodyned.all())
        (call,) = spy.call_args_list  # one call: no fallback
        self.assertIs(call.kwargs["fill_splines"], False)
        nodes = call.kwargs["evaluation_times"]
        np.testing.assert_array_equal(nodes, self.het.correction.nodes)
        self.assertLess(np.size(nodes), 500)  # 337 (141 marching), of 15316 phentax nodes
        day = float(merger_day_origin(self.wf.waveform_t0, THETA[-1])[0])  # the reference's
        self.assertEqual({c.kwargs.get("epoch") for c in response.call_args_list}, {day})

    def test_grid_is_refined_where_the_envelope_varies_fast(self):
        """The default grid is the marching grid plus sample times where the reference's TDI
        envelope varies fast relative to itself. This fixture has no near-null (no envelope dips
        below 30 % near the merger): the extra nodes go to the last hours before the merger, and
        a later arrival is followed more closely than on the marching grid alone."""
        marching = mbh_heterodyned_template(self.wf, method="sparse", refine=None)
        marching.set_reference(*THETA)
        refined, given = self.het.correction.nodes, marching.correction.nodes
        extra = np.setdiff1d(refined, given)
        self.assertTrue(np.isin(given, refined).all())
        self.assertTrue(np.isin(extra, self.het.correction.times).all())
        self.assertGreater(extra.size, 50)  # 196
        merger = T0 + t_merge
        self.assertTrue((np.abs(extra - merger) < 6 * 3600.0).all())  # -5.3 h to +17 min
        late = _changed(t_merge=t_merge + 1.0)
        own = self.het.fallback(*late)[0]
        errors = [_relative(het(*late)[0], own, own - self.h0) for het in (self.het, marching)]
        self.assertTrue(self.het.last_heterodyned.all() and marching.last_heterodyned.all())
        self.assertLess(errors[0], min(1e-4, errors[1] / 3))  # 2.4e-5 against 1.5e-4

    def test_batch_mode_samples_equal_single_calls(self):
        # Compare each row on its own valid samples, before the TDI or heterodyne.
        proposals = (NEAR, FAR)
        starts = np.array([2e-4, 2.1e-4])
        single = [
            self.wf.get_amp_phase(*(np.atleast_1d(p) for p in row), start_freq=f)
            for row, f in zip(proposals, starts)
        ]
        self.assertNotEqual(single[0][0].shape[-1], single[1][0].shape[-1])
        for order in ([0, 1], [1, 0]):
            columns = (np.array(p) for p in zip(*(proposals[i] for i in order)))
            batch = self.wf.get_amp_phase(
                *columns, start_freq=starts[order], ref_freq=None, synchronize=True,
                t_min=np.array([-1000.0, -2000.0]), unused_option=True,
            )
            for b, i in enumerate(order):
                n = single[i][0].shape[-1]
                for field, joined, own in zip(("time", "amplitude", "phase"), batch, single[i]):
                    with self.subTest(order=order, row=i, field=field):
                        self.assertTrue(np.array_equal(joined[b, ..., -n:], own[0]))

    def test_same_layout_with_shared_sky_keywords(self):
        # Only distance varies. Both binaries should use a single response part.
        sky = dict(zip(("inclination", "psi", "ra", "dec", "merger_time"), NEAR[6:]))
        nodes = dict(evaluation_times=self.het.correction.nodes, fill_splines=False)
        singles = []
        for distance in (dist, dist * 1.002):
            single = self.wf.build_tdi_tracks(*NEAR[:4], distance, NEAR[5], **sky, **nodes)
            singles.append(single.output)
        for order in ([0, 1], [1, 0]):
            distances = np.array([dist, dist * 1.002])[order]
            tracks = self.wf.build_tdi_tracks(*NEAR[:4], distances, NEAR[5], **sky, **nodes)
            self.assertIsNone(tracks.parts)
            for b, i in enumerate(order):
                modes = slice(b * tracks.num_modes, (b + 1) * tracks.num_modes)
                for field in ("x", "tdi_amp", "tdi_phase", "phase_ref"):
                    with self.subTest(order=order, row=i, field=field):
                        actual = getattr(tracks.output, field)[modes]
                        self.assertTrue(np.array_equal(actual, getattr(singles[i], field)))

    def test_batch_mixes_heterodyned_and_fallback_rows(self):
        # Two accepted rows exercise the batched correction, two rejected rows the batched fallback.
        proposals = (NEAR, _changed(dist=dist * 1.002), FAR, LATE)
        use_heterodyne = np.array([True, True, False, False])
        single = [self.het(*row) for row in proposals]
        ignored = dict(t_min=-1000.0, unused_option=True)
        self.assertTrue(np.array_equal(self.het(*NEAR, **ignored)[0], single[0][0]))
        for order in ([0, 2, 1, 3], [3, 1, 2, 0]):
            columns = (np.array(p) for p in zip(*(proposals[i] for i in order)))
            batch = self.het(*columns, start_freq=2e-4, synchronize=True, **ignored)
            np.testing.assert_array_equal(self.het.last_heterodyned, use_heterodyne[order])
            for b, i in enumerate(order):
                for field, joined, own in zip(("template", "start_freq", "start_time"), batch, single[i]):
                    with self.subTest(order=order, row=i, field=field):
                        self.assertTrue(np.array_equal(joined[b], own[0]))

    def test_face_on_reference(self):
        """inc = 0: 7 of the 8 modes vanish (amplitude 0, phase 0 or pi in phentax), so 21 of
        the 24 terms have no carrier. A tilted proposal gives them signal: it must fall back or
        be right (heterodyned, its error was 0.89); one that stays face-on is heterodyned."""
        het = mbh_heterodyned_template(self.wf, method="sparse")
        face = _changed(inc=0.0)
        het.set_reference(*face)
        h0 = het.fallback(*face)[0]
        tilted = _changed(inc=1e-2)
        out, own = het(*tilted)[0], het.fallback(*tilted)[0]
        if het.last_heterodyned[0]:
            self.assertLess(_relative(out, own, own - h0), 1e-2)
        else:  # by the rule on the modes without a carrier
            self.assertEqual(het.last_reason[0], "limit")
            np.testing.assert_array_equal(out, own)
        for params in (_changed(inc=0.0, dist=dist * 1.001), _changed(inc=0.0, phi=phi + 1e-3)):
            out = het(*params)[0]
            self.assertTrue(het.last_heterodyned[0])
            own = het.fallback(*params)[0]
            self.assertLess(_relative(out, own, own - h0), 1e-2)  # 7e-8 measured

    def test_single_precision(self):
        double = mbh_heterodyned_template(self.wf, method="sparse", precision="double")
        double.set_reference(*THETA)
        out64 = double(*NEAR)[0]
        out32 = self.het(*NEAR)[0]
        self.assertTrue(self.het.last_heterodyned.all() and double.last_heterodyned.all())
        own = self.het.fallback(*NEAR)[0]
        self.assertLess(_relative(out32, out64, own - self.h0), 1e-4)


if __name__ == "__main__":
    unittest.main()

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
from lisatools.reftemplate import segment_grid
from lisatools.reftemplate.marching import NativeKnotGrid, marching_node_grid
from lisatools.sources.bbh.waveform import PhenomTHMTDIOnFlyWaveform, phentax_available
from tests.test_mbh_heterodyned_template import DAY, DT, FAR, LATE, NEAR, _changed, _waveform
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
        merger_response="onfly",  # a track-API fixture: the bounded merger refuses raw tracks
    )


def _envelope(output):
    """Complex envelope at the nodes; unlike its split into amplitude and phase, it does not
    depend on the neighbouring nodes."""
    return output.tdi_amp * np.exp(-1j * output.tdi_phase)


class MergerNodeGeometryTest(unittest.TestCase):
    def test_detector_clock_and_row_permutation(self):
        from types import SimpleNamespace

        model = SimpleNamespace(xp=np, waveform=SimpleNamespace(coarse_grain=True),
                                node_grid=NativeKnotGrid(4), waveform_t0=1.e8,
                                dt=5., data_t0=1.e8 + .125, tdi_buffer_time=75., buffer_time=None)
        policy = PhenomTHMTDIOnFlyWaveform._response_node_refiner
        peaks = np.array([400., -180.])
        masses = np.array([1.e5, 1.5e5])
        times = model.waveform_t0 + np.arange(-2200., 2200., 18.75)
        selected = model.node_grid.select_times(times, xp=np)
        for i, delay in enumerate((281.5, -400.25)):
            mixed = policy(model, (masses[::-1], 1.e5), {}, peaks[::-1])
            alone = policy(model, (masses[i], 1.e5), {}, peaks[i:i+1])
            nodes = mixed(1 - i, times, selected, delay)
            np.testing.assert_array_equal(nodes, alone(0, times, selected, delay))
            detector = nodes + delay
            arrival = model.waveform_t0 + peaks[i] + delay
            k0 = int(np.ceil((arrival - model.data_t0) / model.dt))
            # The retarded eight-link response also needs the samples after arrival.
            labels = model.data_t0 + (k0 + np.arange(15)) * model.dt
            np.testing.assert_array_equal(detector[np.searchsorted(detector, labels)], labels)
            np.testing.assert_array_equal(nodes[nodes < times[4]], selected[selected < times[4]])

    def test_thinned_prefix_spans_the_discard_on_the_source_clock(self):
        from types import SimpleNamespace

        model = SimpleNamespace(xp=np, waveform=SimpleNamespace(coarse_grain=True),
                                node_grid=NativeKnotGrid(4), waveform_t0=1e8, dt=5.,
                                data_t0=1e8, buffer_time=15000., tdi_buffer_time=600.)
        times = model.waveform_t0 + 500. * np.arange(120)
        selected = model.node_grid.select_times(times, xp=np)
        # Merger is outside these knots, isolating the start of the response.
        refine = PhenomTHMTDIOnFlyWaveform._response_node_refiner(
            model, [1.e5, 1.e5], {}, np.array([2.e5])
        )
        for delay in (-415., 410.):
            end = np.searchsorted(times, times[0] + 15000. + model.dt - delay, side="right") + 4
            np.testing.assert_array_equal(refine(0, times, selected, delay),
                                          np.union1d(selected, times[:end]))

    def test_cupy_preserves_native_and_detector_clocks(self):
        from types import SimpleNamespace
        try:
            import cupy
        except ImportError:
            self.skipTest("CuPy unavailable")
        if not cupy.is_available():
            self.skipTest("No CUDA device")

        for selector in (None, NativeKnotGrid(4, edge_seconds=3600)):
            results = []
            for xp in (np, cupy):
                model = SimpleNamespace(xp=xp, waveform=SimpleNamespace(coarse_grain=True),
                                        node_grid=selector, waveform_t0=1.e8, dt=5.,
                                        data_t0=1.e8 + .125, tdi_buffer_time=600., buffer_time=15000.)
                times = model.waveform_t0 + xp.arange(-25000., 5000., 40.)
                selected = times if selector is None else selector.select_times(times, xp=xp)
                refine = PhenomTHMTDIOnFlyWaveform._response_node_refiner(
                    model, [xp.asarray(1.e5), xp.asarray(2.e5)], {}, xp.asarray([0.])
                )
                nodes = refine(0, times, selected, xp.asarray(-317.5))
                self.assertIsInstance(nodes, xp.ndarray)
                results.append(nodes if xp is np else nodes.get())
            np.testing.assert_array_equal(*results)

    def test_subdivision_cap_and_disjoint_support(self):
        from types import SimpleNamespace

        model = SimpleNamespace(xp=np, waveform=SimpleNamespace(coarse_grain=True),
                                node_grid=NativeKnotGrid(4), waveform_t0=1e8, dt=1e-5,
                                data_t0=1e8 + 0.125, tdi_buffer_time=600., buffer_time=None)
        refine = PhenomTHMTDIOnFlyWaveform._response_node_refiner(
            model, [1.e5], {"m2": 1.e5}, np.array([0., 1.e5])
        )
        times = model.waveform_t0 + np.arange(-2000., 2001., 100.)
        selected = model.node_grid.select_times(times, xp=np)
        nodes = refine(0, times, selected, 17.)
        self.assertTrue(np.all(np.diff(nodes + 17.) > 0))
        np.testing.assert_array_equal(nodes[np.searchsorted(nodes, selected)], selected)
        np.testing.assert_array_equal(nodes[[0, -1]], times[[0, -1]])
        self.assertLess(nodes.size, times.size * 33)
        self.assertIs(refine(1, times, selected, 17.), selected)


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
        # Native mode samples remain exact knots of the detector fit.
        indices = np.searchsorted(tracks.eval_times[0], tracks.mode_times[0])
        np.testing.assert_array_equal(tracks.eval_times[:, indices], tracks.mode_times)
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
            (t[:3], "at least 4 nodes"),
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


# FAR starts 2.4 h after NEAR, LATE merges 2000 s later, LIGHT lasts the whole 30 days
LIGHT = _changed(m1=3e5, m2=1.5e5)
SOURCES = dict(NEAR=NEAR, FAR=FAR, LATE=LATE, LIGHT=LIGHT)
BATCHES = (("NEAR", "FAR"), ("FAR", "NEAR"), ("NEAR", "LATE"), ("NEAR", "LIGHT"))


def _batch(*names):
    return tuple(np.array(column) for column in zip(*(SOURCES[name] for name in names)))


def _check_row(test, batch_out, b, single_out, num_modes=8):
    """Row ``b`` of a batch's ``(tracks, times, channels)`` against its single call's: the tracks
    at the single call's nodes, its channels on the samples they share and zero elsewhere, to
    1e-9 of the row's peak (1e-9 rad for phase_ref)."""
    batch, times, channels = batch_out
    single, (t1,), (x1,) = single_out
    rows = slice(b * num_modes, (b + 1) * num_modes)
    # the row's node nearest to each of the single call's: a node grid built on phentax's batched
    # modes may move a node by the last bits (7e-8 s), so the single call's tracks are read from
    # its output splines at the row's node times
    knots, knots_single = batch.output.x[b * num_modes], single.output.x[0]
    k = np.clip(np.searchsorted(knots, knots_single), 1, knots.size - 1)
    k = np.where(np.abs(knots[k - 1] - knots_single) <= np.abs(knots[k] - knots_single), k - 1, k)
    nodes = batch.output.x[rows][:, k]
    np.testing.assert_allclose(nodes, single.output.x, rtol=0, atol=1e-6)
    nch = single.output.tdi_amp.shape[1]
    env = single.output.tdi_envelope_spl(np.repeat(nodes[:, None], 2 * nch, axis=1))
    c, c1 = _envelope(batch.output)[rows][..., k], env[:, :nch] + 1j * env[:, nch:]
    test.assertLessEqual(np.abs(c - c1).max(), 1e-9 * np.abs(c1).max())
    phase_ref = batch.output.phase_ref[rows][:, k]
    test.assertLessEqual(np.abs(phase_ref - single.output.phase_ref_spl(nodes)).max(), 1e-9)
    # the channels: every sample of the single call is in the row, the others are zero
    t, x = times[b], channels[b]
    k0 = int(np.rint((t1[0] - t[0]) / DT))
    test.assertTrue(0 <= k0 <= t.size - t1.size, (k0, t.size, t1.size))
    shared = np.s_[k0 : k0 + t1.size]
    np.testing.assert_array_equal(t[shared], t1)
    test.assertLessEqual(np.abs(x[:, shared] - x1).max(), 1e-9 * np.abs(x1).max())
    np.testing.assert_array_equal(np.delete(x, shared, axis=-1), 0.0)


@unittest.skipUnless(phentax_available, "phentax not available")
class BatchIndependenceTest(unittest.TestCase):
    """A source's tracks, channels and template do not depend on its batch companions. phentax's
    batched modes differ from a single call's in the last bits (8e-17 of the amplitudes, 1e-12
    rad), hence the 1e-9 bounds."""

    @classmethod
    def setUpClass(cls):
        cls.out, cls.templates = {}, {}
        for domain, stft_dt in (("FD", None), ("STFT", DAY)):
            wf = _waveform(stft_dt=stft_dt)
            for names in [(name,) for name in SOURCES] + list(BATCHES):
                tracks = wf.build_tdi_tracks(*_batch(*names))
                cls.out[domain, names] = (tracks, *wf.evaluate_tdi_tracks(tracks))
                out = wf(*_batch(*names))  # FD: on the data grid already
                template = segment_grid(wf).place(out[0], out[2]) if stft_dt else out[0]
                cls.templates[domain, names] = template
            del wf

    @classmethod
    def tearDownClass(cls):
        del cls.out, cls.templates

    def _rows(self):
        for domain in ("FD", "STFT"):
            for names in BATCHES:
                for b, name in enumerate(names):
                    yield domain, names, b, name

    def test_a_row_equals_its_single_call(self):
        for domain, names, b, name in self._rows():
            with self.subTest(domain=domain, batch=names, row=name):
                _check_row(self, self.out[domain, names], b, self.out[domain, (name,)])

    def test_the_template_of_a_row_equals_its_single_call(self):
        # the waveform's __call__; an STFT template placed on the data grid
        for domain, names, b, name in self._rows():
            with self.subTest(domain=domain, batch=names, row=name):
                single = self.templates[domain, (name,)][0]
                difference = np.abs(self.templates[domain, names][b] - single).max()
                self.assertLessEqual(difference, 1e-9 * np.abs(single).max())


@unittest.skipUnless(phentax_available, "phentax not available")
class NodeGridTest(unittest.TestCase):
    """A pluggable response node grid: the marching grid of each binary's modes (FD target)."""

    @classmethod
    def setUpClass(cls):
        cls.default = _waveform(stft_dt=None)
        cls.march = _waveform(stft_dt=None, node_grid=marching_node_grid(a=1.0))

    @classmethod
    def tearDownClass(cls):
        del cls.default, cls.march

    def test_full_and_thinned_grids_preserve_delayed_merger_knots(self):
        from copy import copy

        wf = self.default
        full = wf.build_tdi_tracks(*THETA)
        thin_wf = copy(wf)
        thin_wf.node_grid = NativeKnotGrid(4)
        thin = thin_wf.build_tdi_tracks(*THETA)
        native = full.mode_times[0]
        all_nodes, thin_nodes = full.eval_times[0], thin.eval_times[0]
        peak = T0 + THETA[-1] + float(wf.detector_frame_delay(*THETA[-3:]).item())
        # Includes the geometric displacement of the emitting spacecraft and all
        # eight light times of a second-generation Michelson path.
        def near(x):
            return x[(x >= peak - 80.) & (x <= peak + 80.)]

        np.testing.assert_array_equal(near(thin_nodes), near(all_nodes))
        self.assertGreater(near(all_nodes).size, near(native).size)
        self.assertLess(thin_nodes.size, all_nodes.size)
        np.testing.assert_array_equal(all_nodes[np.searchsorted(all_nodes, native)], native)
        np.testing.assert_array_equal(all_nodes[[0, -1]], thin_nodes[[0, -1]])

    def test_marching_grid_template(self):
        tracks = self.march.build_tdi_tracks(*THETA)
        num_nodes = tracks.eval_times.shape[-1]
        self.assertLess(num_nodes, 600)  # phentax's grid has 4976 (237 measured)
        t, x = self.march.evaluate_tdi_tracks(tracks)
        t0, x0 = self.default.compute_tdi_channels(*THETA)
        np.testing.assert_array_equal(t, t0)
        mismatch = 1 - np.sum(x * x0) / np.sqrt(np.sum(x * x) * np.sum(x0 * x0))
        self.assertLess(mismatch, 1e-6)  # white noise, channels summed (7.6e-10 measured)

    def test_batch_rows_equal_their_single_calls(self):
        # NEAR and FAR: samples and marching grids of different lengths, so separate layouts
        out = {}
        for names in (("NEAR",), ("FAR",), ("NEAR", "FAR"), ("FAR", "NEAR")):
            tracks = self.march.build_tdi_tracks(*_batch(*names))
            out[names] = (tracks, *self.march.evaluate_tdi_tracks(tracks))
        for names in (("NEAR", "FAR"), ("FAR", "NEAR")):
            for b, name in enumerate(names):
                with self.subTest(batch=names, row=name):
                    self.assertIsNotNone(out[names][0].parts)
                    # the row's own nodes (a shorter row repeats its first one): its single call's
                    num_nodes = np.unique(out[names][0].eval_times[8 * b]).size
                    self.assertEqual(num_nodes, out[(name,)][0].eval_times.shape[-1])
                    _check_row(self, out[names], b, out[(name,)])

    def test_marching_grid_stft_template(self):
        templates, num_nodes = [], []
        for node_grid in (None, marching_node_grid(a=1.0)):
            wf = _waveform(node_grid=node_grid)
            template, _, start_times = wf(*THETA)
            templates.append(segment_grid(wf).place(template, start_times)[0])
            num_nodes.append(wf.build_tdi_tracks(*THETA).eval_times.shape[-1])
            del wf
        self.assertLess(num_nodes[1], 600)  # the marching grid was used, not phentax's
        self.assertGreater(num_nodes[0], 4 * num_nodes[1])
        h0, h1 = templates
        mismatch = 1 - np.vdot(h0, h1).real / (np.linalg.norm(h0) * np.linalg.norm(h1))
        self.assertLess(mismatch, 1e-8)  # white noise over the STFT pixels (5.8e-10 measured)


if __name__ == "__main__":
    unittest.main()

"""Device parity of the sparse EMRI front end: every path this branch moved onto the array module.

Each comparison is a method of :class:`_DevicePaths` that runs the SAME computation on two
backends, the ``cpu`` one and ``self.dev``, and compares the ``dev`` result, copied to the host,
with the CPU one: to ``1e-12`` of the largest CPU value, exactly where the path is indexing or
logic, and to a stated looser bound where a compiled kernel's own GPU parity is looser. The
results are kept by position, the CPU's first, never by backend name. No FEW generator is
needed: the inputs are the synthetic ones of the CPU tests of each path.

- :class:`DevicePathsGPUTest`: ``dev`` is the first usable CUDA backend (``_gpu_backend()`` of
  ``tests/test_emri_mode_sum_kernel.py``: cuda13x, cuda12x, cuda11x). It is the validation.
- :class:`CPUSelfCheckTest`: ``dev = "cpu"``. It compares two independent CPU runs of each
  computation, so state shared between the runs would show here, and it runs every test body
  (inputs, calls, comparisons) on a machine without CUDA, so that the GPU run does not fail on
  the test.

Run on the GPU box, from the repository root (CUDA build of lisatools and cupy installed)::

    .venv/bin/python -m pytest tests/test_emri_device_paths_gpu.py -v -rs -p no:cacheprovider

Every test of both classes must PASS there. ``DevicePathsGPUTest`` reported as SKIPPED ("no
usable GPU backend") means that no CUDA backend could allocate an array: NOTHING on the device
was validated, whatever ``CPUSelfCheckTest`` says.

Not covered (needs a FEW generator): ``EMRISparseResponse.few_holder`` / ``template_inputs`` and
the batched ``EMRISparseSTFTWaveform.__call__`` scored by ``EMRISpecialMove``; their device parts
are the functions tested here.
"""
import contextlib
import logging
import unittest
from unittest import mock

import numpy as np

import lisatools
import tests.test_emri_amplitude_cubics as ac
import tests.test_emri_batch_independence as bi
import tests.test_emri_exact_fill_bookkeeping as bk
import tests.test_emri_mode_sum_kernel as mk
import tests.test_emri_sparse_driver as sd
import tests.test_emri_track_evaluation as te
import tests.test_stft_track_classification as cl

GPU = mk._gpu_backend()

#: of the largest CPU value
TOL = 1e-12
#: of the largest CPU value, for a template through the compiled STFT accumulator: the bound of
#: that kernel's own GPU parity test (``tests/test_stft_track_sum.py``, rtol 1e-9); the paths of
#: this branch around it are indexing and logic, compared exactly
ACCUMULATOR_TOL = 1e-9


def _host(a):
    return a.get() if hasattr(a, "get") else np.asarray(a)


def _assert_close(got, ref, rel=TOL, atol=None):
    """``got`` against ``ref`` (any array module, compared on the host): same dtype and shape,
    same non-finite values in the same places, finite values within ``rel`` of the largest
    finite ``|ref|`` (or within ``atol``)."""
    got, ref = _host(got), _host(ref)
    assert (got.dtype, got.shape) == (ref.dtype, ref.shape), ((got.dtype, got.shape), (ref.dtype, ref.shape))
    finite = np.isfinite(ref)
    np.testing.assert_array_equal(np.isfinite(got), finite)
    np.testing.assert_array_equal(got[~finite], ref[~finite])
    if finite.any():
        if atol is None:
            atol = rel * np.abs(ref[finite]).max()
        np.testing.assert_allclose(got[finite], ref[finite], rtol=0, atol=atol)


def _assert_tree_close(got, ref, rel=TOL):
    if isinstance(ref, (tuple, list)):
        assert len(got) == len(ref), (len(got), len(ref))
        for g, r in zip(got, ref):
            _assert_tree_close(g, r, rel)
    else:
        _assert_close(got, ref, rel)


def _assert_identical(got, ref):
    cl._assert_identical(_host(got), _host(ref))


class _ExactRecorder(bk._Recorder):
    """``bk._Recorder`` whose fakes give the same bits on any array module (products and sums of
    separate elementwise kernels, no transcendental function), so that the device bookkeeping of
    ``_fallback_channels`` is compared exactly."""

    def polarizations_from_item(self, item, t_few, *, t_end, xp, backend):
        super().polarizations_from_item(item, t_few, t_end=t_end, xp=xp, backend=backend)
        return 1e-3 * t_few, -2e-3 * t_few

    def response_on_window(self, wf, span, k0, h_plus, h_cross, ra, dec, t_out):
        bits = bk._bits
        self.calls.append(("response", span, k0, bits(h_plus), bits(h_cross), ra, dec, bits(t_out)))
        xp = wf.xp
        ramp = xp.arange(t_out.size, dtype=xp.float64) * 0.5 + float(_host(t_out[:1])[0]) + k0
        return xp.stack([(c + 1.0) * ramp for c in range(3)])


def _response_waveform(name, offset, orbits, days=4.0):
    """``bk._response_waveform`` on the backend ``name`` (an ``EMRITDIWaveform`` with production's
    response and without its FEW generator)."""
    from lisatools.domains import TDSettings
    from lisatools.sources.emri.waveform import EMRITDIWaveform
    from lisatools.sources.waveformbase import TDPyResponseWaveformBase

    wf = EMRITDIWaveform.__new__(EMRITDIWaveform)
    data = TDSettings(N=int(days * 86400 / bk.DT), dt=bk.DT, t0=2.0e7)
    TDPyResponseWaveformBase.__init__(
        wf, waveform_t0=2.0e7 - offset, data_td_settings=data, sampling_frequency=1 / bk.DT, orbits=orbits,
        tukey_alpha=0.5, stft_dt=21600.0, freq_min=1e-4, freq_max=3e-2, force_backend=name)
    return wf


class _DevicePaths:
    """The comparisons, each a function of the backends ``"cpu"`` and ``self.dev``."""

    dev = None
    #: per backend name: response objects shared by the tests (orbit tables are large)
    _cache = {}

    def backends(self):
        """The two sides of a comparison, the reference first; a test keeps its results in this
        order (both are ``"cpu"`` in the self-check)."""
        return ("cpu", self.dev)

    @staticmethod
    def xp(name):
        return lisatools.get_backend(name).xp

    def cached(self, key, build):
        if key not in self._cache:
            self._cache[key] = build()
        return self._cache[key]

    @contextlib.contextmanager
    def pool_kept(self, xp):
        """The block inside leaves the cached blocks of cupy's default memory pool where they are
        (a ``free_all_blocks()`` would return them to the driver). No pool on numpy."""
        if xp is np:
            yield
            return
        pool = xp.get_default_memory_pool()
        block = xp.empty(8 * 2**20)                     # 64 MB, back in the pool as a free block
        del block
        total = pool.total_bytes()
        self.assertGreater(total - pool.used_bytes(), 0)
        yield
        self.assertGreaterEqual(pool.total_bytes(), total)

    def assert_on(self, a, name):
        self.assertIsInstance(a, self.xp(name).ndarray)

    # ---------------------------------------------------------------------------------------
    # 847da9b7: amplitude cubics and dense kernel inputs from a holder on the device
    # ---------------------------------------------------------------------------------------

    def test_amplitude_cubics(self):
        from lisatools.sources.emri.sparse_tracks import amplitude_cubics

        for K in (10, 4, 3, 2):
            with self.subTest(knots=K):
                rng = np.random.default_rng(100 + K)
                t_k = ac._knots(K, rng)
                teuk = ac._amplitudes(K, 5, rng)
                res = []
                for name in self.backends():
                    cr, ci = amplitude_cubics(t_k, self.xp(name).asarray(teuk), backend=name)
                    self.assert_on(cr, name)
                    self.assert_on(ci, name)
                    res.append([ac._cubic_values(t_k, _host(c)) for c in (cr, ci)])
                ref, got = res
                _assert_tree_close(got, ref)

    def test_dense_inputs_and_tracks_from_a_device_holder(self):
        from lisatools.sources.emri.sparse_tracks import dense_inputs_from_holder, harmonic_tracks_from_holder

        for K in (50, 4, 3, 2):
            with self.subTest(knots=K):
                res = []
                for name in self.backends():
                    rng = np.random.default_rng(11 + K)
                    t_k = ac._knots(K, rng)
                    H = ac._holder(t_k, 5, rng, wrap=self.xp(name).asarray)
                    integ = ac._integrator(t_k, rng)
                    t_out, C, mkn, are, aim = dense_inputs_from_holder(H, integ, a=0.9, xI0=1.0, backend=name)
                    for a in (t_out, C, mkn):
                        self.assertIsInstance(a, np.ndarray)
                    self.assert_on(are, name)
                    self.assert_on(aim, name)
                    t = np.sort(rng.uniform(t_k[0], t_k[-1], 50))
                    tracks = harmonic_tracks_from_holder(H, integ, t, a=0.9, xI0=1.0, phase_only=True)
                    res.append((t_out, C, mkn, [ac._cubic_values(t_k, _host(c)) for c in (are, aim)],
                                [vars(tr) for tr in tracks]))
                ref, (t_out, C, mkn, cubics, tracks) = res
                for got, want in zip((t_out, C, mkn), ref[:3]):
                    _assert_identical(got, want)
                _assert_tree_close(cubics, ref[3])
                # the tracks copy the holder to the host and are computed there: exact
                self.assertEqual(len(tracks), len(ref[4]))
                for got, want in zip(tracks, ref[4]):
                    self.assertEqual(got.keys(), want.keys())
                    for key in want:
                        np.testing.assert_array_equal(got[key], want[key], err_msg=key)

    # ---------------------------------------------------------------------------------------
    # 847da9b7 (_dense_kernel / tracks with device amplitudes) and Task 1 (track evaluators)
    # ---------------------------------------------------------------------------------------

    def response(self, name):
        def build():
            from lisatools.detector import EqualArmlengthOrbits
            from lisatools.response.tdiconfig import TDIConfig

            return sd._driver(t_window=(bi.W_LO, bi.W_LO + 2 * te.DAY), data_dt=bi.DT, sparse_dt=7200.0,
                              orbits=EqualArmlengthOrbits(force_backend=name),
                              tdi_config=TDIConfig("2nd generation", force_backend=name), force_backend=name)

        return self.cached(("response", name), build)

    def items_on(self, name, rows):
        """``bi.ROWS[r]`` with their amplitude cubics on the backend (as ``template_inputs``
        leaves them); knots, phase coefficients and modes stay host arrays."""
        xp = self.xp(name)
        return [((t_k, C, mkn, xp.asarray(are), xp.asarray(aim)), sky)
                for (t_k, C, mkn, are, aim), sky in (bi.ROWS[r] for r in rows)]

    def check_evaluators(self, outs, cases):
        """Every evaluator of the device output on ``cases`` (``(label, subs, times)``), against
        the CPU one (``outs``: one output per backend, in :meth:`backends` order); ``eval_tdi``
        to the rounding of its phase (``1e-14 max|amp| (1 + max|phase|)``: a phase of
        ``1e4 - 1e5`` rad moved by an ulp moves ``amp exp(-i phase)`` by that much), the others
        to ``TOL``."""
        ref_out, dev_out = outs
        for label, subs, t in cases:
            amp, phase = (np.abs(_host(a)).max() for a in ref_out.eval_tracer(t, subs)[:2])
            for fn, _ in te._EVALUATORS:
                with self.subTest(case=label, evaluator=fn):
                    got, ref = (getattr(out, fn)(self.xp(name).asarray(t), subs)
                                for out, name in ((dev_out, self.dev), (ref_out, "cpu")))
                    if fn == "eval_tdi":
                        _assert_close(got, _host(ref), atol=1e-14 * amp * (1 + phase))
                    else:
                        _assert_tree_close(got, ref)
        name = self.dev
        with self.pool_kept(self.xp(name)):
            dev_out.eval_tracer(self.xp(name).asarray(cases[0][2]), cases[0][1])

    def test_one_response_call_with_device_amplitudes(self):
        rows = (0, 2, 3)                          # two grid lengths: the shorter grid is padded
        outs = []
        for name in self.backends():
            resp = self.response(name)
            items = self.items_on(name, rows)
            grids = [resp.sparse_grid(bi._holder(it)) for it in items]
            outs.append(resp.tracks(items, grids))
            self.assert_on(outs[-1].x, name)
        ref, got = outs
        _assert_identical(got.x, ref.x)
        x = _host(ref.x)
        lo, hi = x[:, 0].max(), x[:, -1].min()
        rng = np.random.default_rng(3)
        inside = np.concatenate([rng.uniform(lo, hi, 200), np.unique(x[(x >= lo) & (x <= hi)]), [lo, hi]])
        temp = ref._temp
        cases = [("all", None, rng.permutation(inside)),
                 ("template 2", np.flatnonzero(temp == 2), inside)]
        self.check_evaluators(outs, cases)

    def test_track_evaluators_of_both_output_classes(self):
        from lisatools.response import tdionfly

        real = tdionfly.TDTDIOutput
        fixtures = []
        for name in self.backends():
            xp = self.xp(name)

            def on_backend(x, tdi_amp, tdi_phase, phase_ref, fill_splines=False, force_backend=None):
                return real(*(xp.asarray(a) for a in (x, tdi_amp, tdi_phase, phase_ref)),
                            fill_splines=fill_splines, force_backend=name)

            fixture = type("Fixture", (), {})
            with mock.patch.object(tdionfly, "TDTDIOutput", on_backend):
                te._TrackEvaluationTests.setUpClass.__func__(fixture)
            fixtures.append(fixture)
        ref, dev = fixtures
        cases = [(label, subs, t) for label, subs, _, t in te._TrackEvaluationTests._cases(ref)]
        for k, cls_name in enumerate(("SplinedTDIOutput", "ExactPhaseTDIOutput")):
            with self.subTest(output=cls_name):
                outs = (ref.outputs[k], dev.outputs[k])
                self.assertEqual(type(outs[1]).__name__, cls_name)
                self.assert_on(outs[1].x, self.dev)
                self.check_evaluators(outs, cases)

    # ---------------------------------------------------------------------------------------
    # Tasks 2 and 3: segment classification and dense loop of stft_templates_from_tracks
    # ---------------------------------------------------------------------------------------

    def test_classification_and_dense_loop(self):
        from lisatools.stft_tracks import STFTTrackAccumulator, stft_templates_from_tracks

        for empty, cap in ((False, None), (False, cl.MAX_HALF_WIDTH), (True, None)):
            with self.subTest(empty=empty, max_half_width=cap):
                res = []
                for name in self.backends():
                    src = cl._RandomTracks(xp=self.xp(name), empty=empty)
                    acc = STFTTrackAccumulator(cl.T_SEG, 5.0 / cl.T_SEG, 40, 0.3, force_backend=name)
                    res.append(stft_templates_from_tracks(src, acc, cl.SEG, cl.DT, return_info=True,
                                                          **dict(cl.KW, max_half_width=cap)))
                (ref, ref_info), (out, info) = res
                self.assertIsInstance(info["mode"], np.ndarray)
                _assert_identical(info["mode"], ref_info["mode"])
                self.assertTrue(np.any(ref_info["mode"] == 2))             # dense segments filled
                _assert_identical(info["half_width"], ref_info["half_width"])
                _assert_close(info["cubic"], _host(ref_info["cubic"]))
                self.assert_on(out, self.dev)
                _assert_close(out, _host(ref), rel=ACCUMULATOR_TOL)

    # ---------------------------------------------------------------------------------------
    # Task 3: exact-fill bookkeeping, kernel item, first label of the response
    # ---------------------------------------------------------------------------------------

    def fallback_channels(self, name, item, j, samples):
        """``EMRISparseSTFTWaveform._fallback_channels`` on a stand-in waveform of the backend,
        the sample times on its array module; returns ``(out, recorded calls)``."""
        from lisatools.sources.emri.waveform import EMRISparseSTFTWaveform

        xp = self.xp(name)
        wf = bk._stand_in_waveform(xp)
        t = xp.asarray(bk.D0 + np.asarray(j, dtype=np.int64) * bk.DT)
        rec = _ExactRecorder(wf)
        with contextlib.ExitStack() as stack:
            for patch in rec.patches():
                stack.enter_context(patch)
            stack.enter_context(mock.patch.object(bk, "_bits", _host_bits_of(bk._bits)))
            return EMRISparseSTFTWaveform._fallback_channels(wf, item, t, *samples), rec.calls

    def test_exact_fill_bookkeeping(self):
        item = mk.synthetic_item(mk.harmonics(), seed=5, K=6)
        for label, samples in bk.SAMPLES.items():
            for case, j in bk._cases().items():
                with self.subTest(samples=label, case=case):
                    (got, calls), (ref, ref_calls) = (self.fallback_channels(name, item, j, samples)
                                                      for name in (self.dev, "cpu"))
                    self.assert_on(got, self.dev)
                    _assert_identical(got, ref)
                    self.assertEqual(calls, ref_calls)
                    if j.size:
                        self.assertTrue(np.any(_host(ref) != 0))

    def test_kernel_item_through_the_mode_sum_kernel(self):
        from lisatools.sources.emri.sparse_tracks import T_END_SLACK, kernel_item, polarizations_from_item

        M = mk.MAX_INDEX
        item = mk.synthetic_item(mk.harmonics() + [(M, 0, 1), (-M, 0, -1), (37, -93, 200)], seed=90)
        (t_k, C, mkn, are, aim), angles = item
        rng = np.random.default_rng(91)
        t = rng.permutation(np.concatenate([t_k[0] - rng.uniform(0, 1e5, 20), mk.every_interval(t_k, seed=92),
                                            t_k[1:4], t_k[-1] + T_END_SLACK * np.array([0.5, 1.0, 2.0])]))
        t = t[: t.size // 4 * 4].reshape(4, -1)
        t_end = t_k[-1] + T_END_SLACK
        res = []
        for name in self.backends():
            xp = self.xp(name)
            on_device = tuple(xp.asarray(a) for a in (t_k, C, mkn, are, aim))   # every array, as FEW's
            k = kernel_item((on_device, angles), xp)
            self.assertIs(type(k.t_last), float)
            self.assertIs(type(k.max_index), int)
            self.assertEqual((k.t_last, k.max_index), (float(t_k[-1]), int(np.abs(mkn).max())))
            for a in k[0]:
                self.assert_on(a, name)
            # the lookup of polarizations_from_item: without the kernel it falls back to the
            # reference and logs that once per process, which assertNoLogs alone can miss
            self.assertIsNotNone(getattr(lisatools.get_backend(name), "emri_mode_sum", None))
            with self.assertNoLogs(mk.LOGGER, logging.WARNING):          # the compiled kernel ran
                res.append(polarizations_from_item(k, xp.asarray(t), t_end=t_end, amp_factor=mk.AMP,
                                                   xp=xp, backend=name))
            for a in res[-1]:
                self.assert_on(a, name)
        ref, got = res
        _assert_tree_close([_host(a) for a in got], [_host(a) for a in ref])

    def test_first_label_is_the_device_label(self):
        import lisatools.sources.windowed_response as wr

        offsets = {"on the grid": 86400.0, "3.7 s off": 1996.3, "tie": 86405.0}
        res = []
        for name in self.backends():
            orbits = self.response(name).orbits                     # one orbit table per backend
            xp = self.xp(name)
            res.append([])
            for label, offset in offsets.items():
                wf = self.cached(("waveform", name, label), lambda: _response_waveform(name, offset, orbits))
                for span, k0, hp, hc, t_out in bk.FirstLabelTest.windows(self, wf):
                    apply_response, labels = wf._apply_response, []

                    def recorded(*args, **kwargs):
                        times, chans = apply_response(*args, **kwargs)
                        labels.append(_host(times[:1])[0])
                        return times, chans

                    with mock.patch.object(wf, "_apply_response", side_effect=recorded):
                        chans = wr.response_on_window(wf, span, k0, xp.asarray(hp), xp.asarray(hc), 1.1, 0.4,
                                                      xp.asarray(t_out))
                    self.assertEqual(len(labels), 1)
                    first = wr._first_label(wf, span[0], k0)
                    with self.subTest(backend=name, waveform=label, window=len(res[-1])):
                        # the host label is the backend's own times[0], bit for bit
                        self.assertEqual(bk._bits(first), bk._bits(labels[0]))
                    res[-1].append((first, chans))
        ref, got = res
        self.assertEqual(len(got), len(ref))
        for i, ((first, chans), (ref_first, ref_chans)) in enumerate(zip(got, ref)):
            with self.subTest(window=i):
                self.assertEqual(bk._bits(first), bk._bits(ref_first))
                self.assert_on(chans, self.dev)
                self.assertTrue(np.any(_host(ref_chans) != 0))
                _assert_close(chans, _host(ref_chans))

    # ---------------------------------------------------------------------------------------
    # Task 5: one response per grid length, rows of different grid lengths and knot counts
    # ---------------------------------------------------------------------------------------

    def test_grouped_response_and_template(self):
        from lisatools.sources.emri.sparse_tracks import EMRITrackSource
        from lisatools.stft_tracks import STFTTrackAccumulator, stft_templates_from_tracks

        order = (3, 0, 4, 2, 1)                    # every handling of bi.ROWS, out of order
        t = bi._times(self.response("cpu"))
        nper = int(bi.T_SEG / bi.DT)
        res = []
        for name in self.backends():
            resp = self.response(name)
            items = self.items_on(name, order)
            holders = [bi._holder(bi.ROWS[r]) for r in order]
            grids = [resp.sparse_grid(bi._holder(bi.ROWS[r])) for r in (3, 0, 2)]
            groups = resp.tracks_by_grid_length(self.items_on(name, (3, 0, 2)), grids)
            src = EMRITrackSource(resp, items, holders)
            acc = STFTTrackAccumulator(bi.T_SEG, 0.0, nper // 2 + 1, bi.ALPHA, force_backend=name)
            res.append(dict(
                members=[m for m, _ in groups], x=[out.x for _, out in groups],
                tracks=src.eval_tracks(self.xp(name).asarray(t)), track_span=src.track_span(),
                signal_span=src.signal_span(), component_row=src.component_row,
                template=stft_templates_from_tracks(src, acc, bi.SEG, bi.DT, n_side=40, return_info=True)))
        ref, got = res
        self.assertEqual([m.tolist() for m in ref["members"]], [[0], [1, 2]])
        for key in ("members", "x", "track_span", "signal_span"):
            with self.subTest(key):
                self.assertEqual(len(got[key]), len(ref[key]))
                for g, r in zip(got[key], ref[key]):
                    _assert_identical(g, r)
        _assert_identical(got["component_row"], ref["component_row"])
        with self.subTest("tracks"):
            for g, r in zip(got["tracks"], ref["tracks"]):
                self.assert_on(g, self.dev)
                _assert_close(g, _host(r))
        (out, info), (ref_out, ref_info) = got["template"], ref["template"]
        with self.subTest("template"):
            _assert_identical(info["mode"], ref_info["mode"])
            self.assertTrue(np.any(ref_info["mode"] == 1) and np.any(ref_info["mode"] == 2))
            _assert_close(out, _host(ref_out), rel=ACCUMULATOR_TOL)


def _host_bits_of(bits):
    """``bits`` (``bk._bits``) that reads a device array back first."""
    return lambda a: bits(_host(a) if hasattr(a, "get") else a)


class CPUSelfCheckTest(_DevicePaths, unittest.TestCase):
    """Every comparison with the CPU on both sides: runs the test bodies where there is no GPU."""

    dev = "cpu"


@unittest.skipIf(GPU is None, "no usable GPU backend")
class DevicePathsGPUTest(_DevicePaths, unittest.TestCase):
    """Every comparison between the CPU and the first usable CUDA backend."""

    dev = GPU


if __name__ == "__main__":
    unittest.main()

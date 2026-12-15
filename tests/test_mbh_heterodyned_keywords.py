"""MBHB keyword dispatch on small NumPy chirps, including a custom fallback."""

import unittest

import numpy as np

from lisatools.reftemplate import segment_grid
from lisatools.sources.bbh.reftemplate import mbh_heterodyned_template
from tests._reftemplate_synthetic import stub_waveform, toy_fallback
from tests.test_reftemplate_core import NODE_SPACING, _chirps, _LinearBackend


class MBHKeywordTest(unittest.TestCase):
    def setUp(self):
        wf = stub_waveform(640, 5.0, 64)
        wf.xp = np
        grid = segment_grid(wf)
        generate = toy_fallback(_chirps, grid)
        self.calls = []

        # Merger time and start frequency set the drift. RA and the first positional
        # parameter distinguish the templates of rows taking the same route.
        def offsets(params, kw):
            start_offset = np.asarray(kw.get("start_freq", 1e-4)) - 1e-4
            frequency = np.asarray(kw["merger_time"]) + start_offset * 1e-3
            return params[0], frequency, kw["ra"]

        def fallback(*params, **kw):
            self.calls.append(kw)
            return generate(*offsets(params, kw))

        self.het = mbh_heterodyned_template(wf, method="sparse", fallback=fallback)
        self.het.tracks_of = lambda params, nodes, **kw: _chirps(offsets(params, kw))
        tail = generate(0.0, 0.0, 0.0)[0].shape[1:]
        self.het.correction = _LinearBackend(tail)
        self.intrinsic = (0.0,) * 6
        self.sky = dict(inclination=0.6, psi=0.4, ra=0.0, dec=-0.1, merger_time=0.0)
        self.het.set_reference(*self.intrinsic, **self.sky)

    def test_keywords_on_reordered_fallback_rows(self):
        far = 3.0 / (2 * np.pi * NODE_SPACING)
        row_kw = dict(
            inclination=[0.6, 0.7, 0.8, 0.9], psi=[0.4, 0.3, 0.2, 0.1],
            ra=[0.1, 0.2, 0.3, 0.4], dec=[-0.1, -0.2, -0.3, -0.4],
            merger_time=[0.0, far, 2e-8, -far], start_freq=[1e-4, 2e-4, 3e-4, 4e-4],
            ref_freq=[5e-4, 6e-4, 7e-4, 8e-4],
        )
        config = np.arange(4)  # custom generator option, coincidentally the batch length
        for mass in (0.0, np.arange(4) * 0.01):
            single = []
            for i, m in enumerate(np.broadcast_to(mass, (4,))):
                kw = {k: v[i] for k, v in row_kw.items()}
                single.append(self.het(m, *self.intrinsic[1:], **kw, config=config))
            for order in ([0, 1, 2, 3], [3, 2, 1, 0]):
                with self.subTest(scalar_mass=np.ndim(mass) == 0, order=order):
                    kw = {k: np.array(v)[order] for k, v in row_kw.items()}
                    m = mass if np.ndim(mass) == 0 else mass[order]
                    self.calls.clear()
                    out = self.het(m, *self.intrinsic[1:], **kw, config=config)
                    used = np.array([True, False, True, False])[order]
                    np.testing.assert_array_equal(self.het.last_heterodyned, used)
                    (rejected,) = self.calls
                    for key, value in kw.items():
                        np.testing.assert_array_equal(rejected[key], value[~used], err_msg=key)
                    self.assertIs(rejected["config"], config)
                    for field, joined in enumerate(out):
                        expected = np.concatenate([single[i][field] for i in order])
                        np.testing.assert_array_equal(joined, expected)

    def test_frequency_only_batch_with_shared_keywords(self):
        starts = np.array([1e-4, 4e-3, 3e-3])
        self.calls.clear()
        sky = dict(self.sky, ra=0.1, dec=[0.2])
        self.het(*self.intrinsic, **sky, ref_freq=None, start_freq=starts)
        np.testing.assert_array_equal(self.het.last_heterodyned, [True, False, False])
        (rejected,) = self.calls
        np.testing.assert_array_equal(rejected["start_freq"], starts[1:])
        np.testing.assert_array_equal(rejected["dec"], [0.2, 0.2])
        self.assertIsNone(rejected["ref_freq"])
        self.assertEqual(rejected["ra"], 0.1)

    def test_inactive_reference_frequency_does_not_create_rows(self):
        # With PhenomTHM's time reference, ref_freq does not enter the tracks.
        single = self.het(*self.intrinsic, **self.sky)
        out = self.het(*self.intrinsic, **self.sky, ref_freq=np.array([5e-4, 6e-4]))
        for got, expected in zip(out, single):
            np.testing.assert_array_equal(got, expected)


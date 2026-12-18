"""The dense ``EMRITDIWaveform`` as the pinned fallback of the heterodyned EMRI template (real FEW).

``emri_heterodyned_template(wf, fallback=dense)`` with the factory's defaults (pinned fallback,
the reference's list at 0.01 of the call's threshold): ``_PinnedFallback`` hands the dense
waveform ``mode_selection=tracks_of.modes``, a Python ``list``, so FEW takes its list branch
(``few/utils/modeselector.py``; a tuple or an array would fall to its threshold selection) and
sums those modes with their -m partners: the harmonics of the reference's tracks. The fixture is
that of ``tests/test_emri_heterodyned_template.py`` (6 days of data, every segment from the exact
time series), where NEAR is heterodyned and FAR falls back.

The dense waveform builds its own FEW generator, separate from the sparse waveform's: what FEW
records after a call (``ls, ms, ks, ns`` of its spherical-harmonic generator) is then the dense
call's own. Each FEW generator holds a few GB while alive: the classes release theirs.

- :class:`DenseFallbackTest`: CPU, every check.
- :class:`DenseFallbackCUDATest`: the reproducibility precondition, the harmonic set, the reference
  identity and the mixed batch on the first usable CUDA backend; skipped without one. On the GPU
  box (``waveform_gpu_checks.py --suite native``) it must pass, not skip.

If a bit-for-bit check fails, look first at ``test_dense_call_is_reproducible``: the dense calls
and the sparse waveform's exact segments go through the TDI response, which on the GPU sums its
terms with ``atomicAdd``; a failure there is a device response that is not reproducible (a library
finding against the reference identity, not the pin). Then at the dense FEW stepper's history (not
reset for a custom fallback), then at the batch tracks and the correction kernel.
"""

import unittest
from collections import Counter
from unittest import mock

import numpy as np

from tests.test_emri_heterodyned_template import (
    DAY,
    DT,
    FAR,
    KW,
    NEAR,
    PAR,
    STFT_DT,
    T0,
    _batch,
    _few_unavailable,
    _relative,
    _release,
)


def _cuda_backend():
    """The first CUDA backend that can allocate an array, else ``None``."""
    import lisatools

    for name in ("cuda13x", "cuda12x", "cuda11x"):
        try:
            lisatools.get_backend(name).xp.zeros(1)
            return name
        except Exception:
            continue
    return None


def _host(a):
    return a.get() if hasattr(a, "get") else np.asarray(a)


def _waveforms(backend):
    """The sparse waveform of the heterodyned-template fixture and the dense ``EMRITDIWaveform``
    on the same settings, both on ``backend``."""
    from lisatools.detector import EqualArmlengthOrbits
    from lisatools.domains import TDSettings
    from lisatools.sources.emri.response import EMRI_INSPIRAL_KWARGS, EMRI_SUM_KWARGS
    from lisatools.sources.emri.waveform import EMRISparseSTFTWaveform, EMRITDIWaveform

    def common():
        return dict(
            orbits=EqualArmlengthOrbits(force_backend=backend),
            waveform_class="FastKerrEccentricEquatorialFlux",
            waveform_kwargs=dict(
                inspiral_kwargs=dict(EMRI_INSPIRAL_KWARGS), sum_kwargs=dict(EMRI_SUM_KWARGS)
            ),
            waveform_t0=T0 - DAY,
            data_td_settings=TDSettings(N=int(6 * DAY / DT), dt=DT, t0=T0, force_backend=backend),
            sampling_frequency=1 / DT,
            tukey_alpha=0.5,
            stft_dt=STFT_DT,
            freq_min=1e-4,
            freq_max=3e-2,
            force_backend=backend,
        )

    sparse = EMRISparseSTFTWaveform(cubic_tol=-1.0, fallback_via_polarizations=True, **common())
    return sparse, EMRITDIWaveform(**common())


def _few_summed(few):
    """``(l, m, k, n)`` FEW summed in the last call of its spherical-harmonic generator ``few``:
    the modes it records (``ls, ms, ks, ns``, all ``m >= 0``) and, with its mode selector's
    ``include_minus_mkn`` (the dense call leaves FEW's default), the ``(l, -m, -k, -n)`` partner
    of every ``m > 0`` mode, as its sum adds them."""
    recorded = (_host(v) for v in (few.ls, few.ms, few.ks, few.ns))
    kept = [tuple(int(v) for v in mode) for mode in zip(*recorded)]
    if not few.mode_selector.include_minus_mkn:
        return kept
    return kept + [(l, -m, -k, -n) for l, m, k, n in kept if m > 0]


def _track_harmonics(tracks_of):
    """``(l, m, k, n)`` of the reference's tracks: its FEW modes, then the -m partner of every
    ``m != 0`` mode (the components of ``EMRITrackSource``), whose ``(m, k, n)`` are
    ``tracks_of.mkn``."""
    modes = [tuple(mode) for mode in tracks_of.modes]
    return modes + [(l, -m, -k, -n) for l, m, k, n in modes if m != 0]


class _DenseFallbackChecks:
    """The checks of both backends, on ``cls.het`` (the factory's defaults, the dense fallback,
    the reference PAR)."""

    backend = None

    @classmethod
    def setUpClass(cls):
        try:
            from few.waveform import FastKerrEccentricEquatorialFlux  # noqa: F401

            cls.wf, cls.dense = _waveforms(cls.backend)
        except _few_unavailable() as exc:  # pragma: no cover
            raise unittest.SkipTest(f"FEW unavailable: {exc}")
        from lisatools.sources.emri.reftemplate import emri_heterodyned_template

        cls.few = cls.dense.waveform.waveform_generator
        cls.het = emri_heterodyned_template(cls.wf, fallback=cls.dense)
        cls.het.set_reference(*PAR, **KW)

    @classmethod
    def tearDownClass(cls):
        _release(cls, "het", "few", "dense", "wf")

    def _assert_on_backend(self, out):
        """Both waveforms use the class's backend and the dense fallback returns its arrays:
        NumPy on ``cpu``, device arrays (with ``.get``) on CUDA. The CUDA class cannot pass on
        the host."""
        on_device = self.backend != "cpu"
        self.assertEqual(self.wf.xp is not np, on_device)
        self.assertEqual(self.dense.xp is not np, on_device)
        self.assertEqual(hasattr(out, "get"), on_device)

    def test_dense_call_is_reproducible(self):
        """The precondition of the bit-for-bit checks: two identical calls give the same bits,
        for the pinned dense fallback and for the sparse waveform's exact time series on the last
        segment (kept exact within the tables' tail). Both go through the TDI response."""
        first = self.het.fallback(*PAR, **KW)[0]
        self._assert_on_backend(first)
        self.assertTrue(_host(first).any())
        np.testing.assert_array_equal(_host(first), _host(self.het.fallback(*PAR, **KW)[0]))
        source = self.wf._track_source(*PAR, **KW, mode_selection=self.het.tracks_of.modes)[0]
        nper, num = self.wf.nperseg, int(self.wf.domain_settings.N)
        t = self.wf.xp.asarray(self.wf._sample_times(np.arange(num - nper, num)))
        exact = _host(source.td_channels(0, t))
        self.assertTrue(exact.any())
        np.testing.assert_array_equal(exact, _host(source.td_channels(0, t)))

    def test_dense_fallback_sums_the_track_harmonics(self):
        """Pinned, the harmonics FEW sums for the dense fallback (its recorded modes and their -m
        partners) are those of the reference's tracks, for the reference and for a row that
        falls back; FEW's free selection of that row is another set."""
        self.assertIsNot(self.few, self.wf.waveform.waveform_generator)  # the dense call's records
        tracks = _track_harmonics(self.het.tracks_of)
        self.assertEqual(
            Counter(map(tuple, self.het.tracks_of.mkn.tolist())),
            Counter(mode[1:] for mode in tracks),
        )
        self.het.fallback(*PAR, **KW)
        summed = _few_summed(self.few)
        self.assertEqual(len(summed), len(set(summed)))
        self.assertEqual(set(summed), set(tracks))
        self.het(*FAR, **KW)
        self.assertFalse(self.het.last_heterodyned[0])
        self.assertEqual(set(_few_summed(self.few)), set(tracks))
        self.dense(*FAR, **KW)  # free: FEW's threshold selection
        self.assertNotEqual(set(_few_summed(self.few)), set(tracks))

    def test_reference_is_the_dense_fallback(self):
        """``het(*theta0)`` is ``het.fallback(*theta0)`` bit for bit (``dh`` exactly zero)."""
        out = self.het(*PAR, **KW)[0]
        self.assertTrue(self.het.last_heterodyned[0])
        self.assertEqual(self.het.last_drift[0], 0.0)
        np.testing.assert_array_equal(_host(out), _host(self.het.fallback(*PAR, **KW)[0]))

    def test_mixed_batch_rows_are_their_single_calls(self):
        """In a batch [NEAR, FAR] the rejected row is its pinned single call and the accepted
        row its own single call, bit for bit."""
        out, _, start_times = self.het(*_batch(NEAR, FAR), **KW)
        np.testing.assert_array_equal(self.het.last_heterodyned, [True, False])
        np.testing.assert_array_equal(_host(start_times), [self.wf.data_t0] * 2)
        far = self.het.fallback(*FAR, **KW)[0][0]
        near = self.het(*NEAR, **KW)[0][0]
        self.assertTrue(self.het.last_heterodyned[0])
        np.testing.assert_array_equal(_host(out[1]), _host(far))
        np.testing.assert_array_equal(_host(out[0]), _host(near))


class DenseFallbackTest(_DenseFallbackChecks, unittest.TestCase):
    backend = "cpu"

    def test_pinned_mode_list_is_a_list(self):
        """While pinned, the reference's template and the rows that fall back (alone or in a
        batch) are asked of the dense waveform with the reference's modes as a Python list,
        and its FEW mode selector gets that list (FEW's list branch)."""
        from few.utils.modeselector import ModeSelector

        from lisatools.sources.emri.reftemplate import emri_heterodyned_template
        from lisatools.sources.emri.waveform import EMRITDIWaveform

        het = emri_heterodyned_template(self.wf, fallback=self.dense)
        dense_call, select = EMRITDIWaveform.__call__, ModeSelector.__call__
        with (
            mock.patch.object(EMRITDIWaveform, "__call__", autospec=True, side_effect=dense_call),
            mock.patch.object(ModeSelector, "__call__", autospec=True, side_effect=select),
        ):
            het.set_reference(*PAR, **KW)
            het(*FAR, **KW)
            het(*_batch(NEAR, FAR), **KW)
            np.testing.assert_array_equal(het.last_heterodyned, [True, False])
            made = EMRITDIWaveform.__call__.call_args_list
            mine = self.few.mode_selector  # the dense waveform's (the sparse one has its own)
            selected = [c for c in ModeSelector.__call__.call_args_list if c.args[0] is mine]
        modes = het.tracks_of.modes
        self.assertIs(type(modes), list)
        self.assertEqual(len(made), 3)  # the reference, FAR, FAR in the batch
        self.assertEqual(len(selected), 3)
        for handed in [c.kwargs["mode_selection"] for c in made + selected]:
            self.assertIs(type(handed), list)
            self.assertEqual(handed, modes)

    def test_near_proposal(self):
        """A near proposal matches the dense fallback on the reference's list within the
        tolerance of the sparse fallback's near tests."""
        out = self.het(*NEAR, **KW)[0]
        self.assertTrue(self.het.last_heterodyned[0])
        own = self.het.fallback(*NEAR, **KW)[0]
        h0 = self.het.fallback(*PAR, **KW)[0]
        self.assertLess(_relative(out, own, own - h0), 1e-2)


@unittest.skipIf(_cuda_backend() is None, "no usable CUDA backend")
class DenseFallbackCUDATest(_DenseFallbackChecks, unittest.TestCase):
    backend = _cuda_backend()


if __name__ == "__main__":
    unittest.main()

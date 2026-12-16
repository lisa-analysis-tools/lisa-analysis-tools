"""The MBHB adapter of the direct STFT (``lisatools.sources.bbh.direct_stft``).

Without phentax (NumPy only): a fake waveform whose ``build_tdi_tracks`` returns real
``OnFlyTracks`` around ``TDTDIOutput``s built from the synthetic nodes of
``tests/_direct_stft_synthetic.py`` (STFT zero anchors, a left-padded shorter row, batches built in
parts). Checked: the template against ``grid.transform`` of the fake's own dense series; the
coefficients handed to the core are the output splines' own; the fallback contract (shapes,
``start_freqs``, ``start_times``); rows built in parts equal each row alone, bitwise; the families
from the mode list; the grid check of ``mbh_heterodyned_template``, and its refusal of an adapter on
another grid; the adapter re-bound to the reference's merger day as the fallback, and refused by
the default template. With phentax (:class:`PhentaxTest`, heavy): the adapter against the
waveform's own dense template, on the recorded configuration and under the defaults.
"""

from __future__ import annotations

import inspect
import types
import unittest
import warnings
from copy import copy
from dataclasses import replace
from unittest import mock

import numpy as np
from scipy.signal.windows import hann
from scipy.special import expit

from lisatools.direct_stft import evaluate, knot_summary, plan_cells
from lisatools.reftemplate import HeterodynedTemplate, segment_grid
from lisatools.response.local_clock import merger_day_origin
from lisatools.response.tdionfly import TDTDIOutput
from lisatools.sources.bbh.direct_stft import MBHDirectSTFT
from lisatools.sources.bbh.reftemplate import (
    _GRID_SETTINGS,
    _check_same_grid,
    mbh_heterodyned_template,
)
from lisatools.sources.bbh.waveform import phentax_available
from lisatools.sources.waveformbase import OnFlyTracks, _join_tracks
from lisatools.utils.utility import tukey

try:
    from tests._direct_stft_synthetic import DAY, DT, T0, merger_tracks
except ImportError:  # direct invocation from inside tests/
    from _direct_stft_synthetic import DAY, DT, T0, merger_tracks

TOL = 1e-4
N_DATA, NPERSEG = 8 * 17280, 17280
#: Two binaries ``(t_merge, t_start)`` [s after T0]; the first is the shorter one.
SYSTEMS = (np.array([5.3 * DAY, 6.1 * DAY]), np.array([1.5 * DAY, 0.4 * DAY]))
#: One output with a left-padded shorter row; a batch built in two parts, listed in batch order
#: and against it (the part of the second binary first).
LAYOUTS = ([0, 0], [0, 1], [1, 0])
#: phentax's mode lists for the fixture's components of a row: (member 0, family 0), (member 0,
#: family 1), (member 1, family 0), (member 1, family 1) are the modes (2, 2), (3, 3), (2, -2),
#: (3, -3): the m >= 0 modes, then their partners.
MODES = dict(ells=[2, 3], mms=[2, 3], negative_ls=[2, 3], negative_mms=[-2, -3])
#: A segment's error is relative to its own dense norm; a segment below this fraction of its row's
#: largest is skipped (nothing there but the last ringing of the spline).
FLOOR = 1e-13


class FakeWaveform:
    """What :class:`MBHDirectSTFT` and ``segment_grid`` read of an on-the-fly MBH waveform with an
    STFT target: 8 days at 5 s, one-day segments; the tracks are ``merger_tracks``.

    ``build_tdi_tracks(t_merge, t_start, layout)``: one binary per entry. Binaries with the same
    ``layout`` label share one output (a shorter one left-padded by ``merger_tracks``); different
    labels make a batch built in parts, joined by the waveform's own ``_join_tracks``, as the
    waveform builds binaries of different layouts. ``smooth_start``: the tracks start with a
    logistic ramp (:func:`_smooth_start`) instead of a jump; ``anchors=False``: without the zero
    anchors (as for nodes given by the caller).
    """

    analysis_domain = "STFT"
    xp = np

    def __init__(
        self, *, tukey_alpha=0.1, freq_max=5e-2, modes=MODES, smooth_start=False, anchors=True
    ):
        self.nperseg, self.dt, self.data_t0 = NPERSEG, DT, T0
        self.domain_settings = types.SimpleNamespace(N=N_DATA)
        self.tukey_alpha, self.freq_min, self.freq_max = tukey_alpha, 5e-5, freq_max
        self.waveform = types.SimpleNamespace(**modes)  # phentax's IMRPhenomTHM
        self.smooth_start, self.anchors = smooth_start, anchors

    def build_tdi_tracks(self, t_merge, t_start, layout):
        t_merge, t_start, layout = (np.atleast_1d(a) for a in (t_merge, t_start, layout))
        parts = []
        for key in np.unique(layout):
            binaries = np.flatnonzero(layout == key)
            rows = (binaries[:, None] * 4 + np.arange(4)).ravel()
            nodes = merger_tracks(t_merge[binaries], t_start[binaries])
            nodes = _smooth_start(nodes) if self.smooth_start else nodes
            parts.append((rows, _on_fly(nodes, self.anchors)))
        return parts[0][1] if len(parts) == 1 else _join_tracks(parts, np)


def _smooth_start(nodes, width=0.04 * DAY, start_value=1e-9):
    """The nodes times a logistic ramp of ``width`` [s], ``start_value`` at each component's first
    real knot: a smooth onset, not a hard edge (as ``_logistic_onset`` of
    ``test_direct_stft_core``)."""
    first = np.where(nodes.real, nodes.knots, np.inf).min(axis=1, keepdims=True)
    ramp = np.where(nodes.real, expit((nodes.knots - first) / width + np.log(start_value)), 0.0)
    return replace(nodes, envelope=nodes.envelope * ramp[:, None, :])


def _on_fly(nodes, anchors=True) -> OnFlyTracks:
    """The tracks of ``merger_tracks`` nodes as the on-the-fly response returns them: one
    ``TDTDIOutput`` with its splines, ``c = tdi_amp exp(-1j tdi_phase)`` and ``phase_ref = phi``;
    with the nodes' zero anchors or without them."""
    inner = slice(1, -1)  # without the anchors
    keep = slice(None) if anchors else inner
    x, c, phi = nodes.knots[:, keep], nodes.envelope[..., keep], nodes.phase[:, keep]
    output = TDTDIOutput(x, np.abs(c), -np.angle(c), phi, fill_splines=True, force_backend="cpu")
    times, amplitudes = nodes.knots[:, inner], np.abs(nodes.envelope[:, 0, inner])
    return OnFlyTracks(output, nodes.num_rows, 4, times, times, amplitudes)


def _parts(on_fly):
    """``[(rows, OnFlyTracks)]``: the parts, or the whole batch as one."""
    return on_fly.parts or [(np.arange(on_fly.num_binaries * on_fly.num_modes), on_fly)]


def dense_template(on_fly, grid):
    """``grid.transform`` of the tracks' own dense series: each output's splines evaluated at every
    data sample as ``TDTDIOutput.eval_tdi`` does (zero outside their knots), modes summed.

    Only the samples inside an output's knots are asked of its splines: the spline call's row
    search fails for times far beyond them."""
    num_sub, n_data = on_fly.num_binaries * on_fly.num_modes, int(grid.start[-1]) + grid.nperseg
    times = grid.t0 + np.arange(n_data) * grid.dt
    series = np.zeros((num_sub, 3, n_data))
    for rows, part in _parts(on_fly):
        x = part.output.x
        inside = np.flatnonzero((times >= x.min()) & (times <= x.max()))
        for chunk in np.array_split(inside, 16):  # bounded memory
            t = np.tile(times[chunk], (rows.size, 1))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # "outside domain of spline": zeros there
                values = part.output.eval_tdi(t, error_out_of_bounds=False)
            series[np.ix_(rows, np.arange(3), chunk)] = values
    series = series.reshape(on_fly.num_binaries, on_fly.num_modes, 3, n_data).sum(axis=1)
    return grid.transform(series[:, :, grid.start[:, None] + np.arange(grid.nperseg)])


def segment_errors(got, want):
    """(R, NT) relative L2 difference of each (row, segment) over channels and bins against the
    segment's own dense norm; 0 for a segment skipped by ``FLOOR``; for one without dense signal,
    against the row's largest segment norm."""
    err = np.sqrt(np.sum(np.abs(got - want) ** 2, axis=(1, 3)))
    norm = np.sqrt(np.sum(np.abs(want) ** 2, axis=(1, 3)))
    largest = norm.max(axis=1, keepdims=True)
    measured = norm >= FLOOR * largest
    relative = err / np.where(norm > 0, norm, 1.0)
    empty = err / np.where(largest > 0, largest, 1.0)
    return np.where(norm == 0, empty, np.where(measured, relative, 0.0))


class AdapterTest(unittest.TestCase):
    """The template, the tracks handed to the core and the fallback contract on the fake."""

    @classmethod
    def setUpClass(cls):
        cls.waveform = FakeWaveform()
        cls.adapter = MBHDirectSTFT(cls.waveform, TOL, stats=True)
        cls.out = {tuple(layout): cls.adapter(*SYSTEMS, layout) for layout in LAYOUTS}

    def test_fixtures_hold_a_padded_row_and_parts(self):
        one = self.waveform.build_tdi_tracks(*SYSTEMS, [0, 0])
        self.assertIsNone(one.parts)
        amp = one.output.tdi_amp
        self.assertTrue(np.all(amp[:4, :, :3] == 0) and np.all(amp[4:, :, 1] > 0))  # anchor + pad
        two = self.waveform.build_tdi_tracks(*SYSTEMS, [0, 1])
        self.assertLess(*(part.output.x.shape[-1] for _, part in two.parts))
        against = self.waveform.build_tdi_tracks(*SYSTEMS, [1, 0])  # second binary's part first
        np.testing.assert_array_equal(against.parts[0][0], np.arange(4, 8))

    def test_template_equals_the_dense_one_to_tol(self):
        for layout in LAYOUTS:
            with self.subTest(layout=layout):
                on_fly = self.waveform.build_tdi_tracks(*SYSTEMS, layout)
                want = dense_template(on_fly, self.adapter.grid)
                errors = segment_errors(self.out[tuple(layout)][0], want)
                self.assertLessEqual(errors.max(), TOL)
                self.assertGreater(np.count_nonzero(errors), 4)  # segments really compared

    def test_coefficients_are_the_splines_own(self):
        rng = np.random.default_rng(1)
        for layout in LAYOUTS:
            with self.subTest(layout=layout):
                tracks = self.adapter.tracks(*SYSTEMS, layout)
                for rows, part in _parts(self.waveform.build_tdi_tracks(*SYSTEMS, layout)):
                    out, x = part.output, part.output.x

                    def draws(lo, hi, num):  # uniform in [x[:, lo], x[:, hi]] per component
                        start, end = x[:, [lo]], x[:, [hi]]
                        return start + (end - start) * rng.random((x.shape[0], num))

                    # the knots, random times, and random times in the two anchor intervals
                    t = np.concatenate(
                        [x, draws(0, -1, 400), draws(0, 1, 50), draws(-2, -1, 50)], 1
                    )
                    env = out.tdi_envelope_spl(np.repeat(t[:, None], 6, axis=1))
                    want_c = np.moveaxis(env[:, :3] + 1j * env[:, 3:], 1, -1)  # (S, T, nch)
                    want_phi = out.phase_ref_spl(t)
                    c, phi = evaluate(tracks, np.repeat(rows, t.shape[1]), t.ravel())
                    c, phi = c.reshape(want_c.shape), phi.reshape(want_phi.shape)
                    scale = np.abs(want_c).max(axis=(1, 2))[:, None, None]
                    self.assertLess((np.abs(c - want_c) / scale).max(), 1e-12)
                    scale = np.abs(want_phi).max(axis=1)[:, None]
                    self.assertLess((np.abs(phi - want_phi) / scale).max(), 1e-12)

    def test_components_rows_and_families(self):
        for layout in LAYOUTS:
            with self.subTest(layout=layout):
                tracks = self.adapter.tracks(*SYSTEMS, layout)
                self.assertEqual(tracks.num_rows, 2)
                np.testing.assert_array_equal(tracks.row, np.repeat([0, 1], 4))
                # a mode and its negative-m partner share a family: those of the fixture
                np.testing.assert_array_equal(tracks.family, np.tile([0, 1, 0, 1], 2))

    def test_parts_are_joined_on_the_waveforms_knots(self):
        for layout in LAYOUTS[1:]:
            with self.subTest(layout=layout):
                on_fly = self.waveform.build_tdi_tracks(*SYSTEMS, layout)
                tracks = self.adapter.tracks(*SYSTEMS, layout)
                # _join_tracks repeats a shorter row's first knot: so does the adapter
                np.testing.assert_array_equal(tracks.knots, on_fly.output.x)
                for rows, part in on_fly.parts:
                    pad = tracks.knots.shape[-1] - part.output.x.shape[-1]
                    for a in tracks.envelope:  # with zero envelope
                        np.testing.assert_array_equal(a[rows, :, :pad], 0)

    def test_rows_built_in_parts_equal_each_row_alone(self):
        """Bitwise, the shorter part padded, the parts listed in batch order and against it. Also
        with smooth starts, whose first cell is decimated, so that the planner reads the knots
        around a time before the first knot; and without anchors, where the carrier there is not
        held (an anchor repeats the phase): a padding that the planner could see would then move
        the band of that cell."""
        for knobs in (dict(), dict(smooth_start=True), dict(smooth_start=True, anchors=False)):
            adapter = MBHDirectSTFT(FakeWaveform(**knobs), TOL)
            alone = [adapter(tm, ts, 0)[0][0] for tm, ts in zip(*SYSTEMS)]
            for order, layout in ((o, l) for o in ([0, 1], [1, 0]) for l in LAYOUTS[1:]):
                with self.subTest(**knobs, order=order, layout=layout):
                    batch = adapter(*(a[order] for a in SYSTEMS), layout)[0]
                    for i, b in enumerate(order):
                        np.testing.assert_array_equal(batch[i], alone[b])
            if knobs:  # the first cell of each row (its first family, first segment)
                summary = knot_summary(adapter.tracks(*SYSTEMS, [0, 1]))
                cells = plan_cells(summary, adapter.grid, TOL)
                first = [np.flatnonzero(cells.row == r)[0] for r in range(2)]
                self.assertTrue(np.all(cells.D[first] > 1))

    def test_returns_what_an_stft_waveform_returns(self):
        grid = self.adapter.grid
        for layout in LAYOUTS:
            with self.subTest(layout=layout):
                template, start_freqs, start_times = self.out[tuple(layout)]
                self.assertEqual(template.shape, (2, 3, grid.start.size, grid.num_freqs))
                self.assertEqual(template.dtype, np.complex128)
                # the arithmetic of TDWaveformBase.fft, so the same bits
                freqs = np.arange(NPERSEG // 2 + 1, dtype=np.float64) / (NPERSEG * DT)
                np.testing.assert_array_equal(start_freqs, [freqs[grid.bin_lo]] * 2)
                np.testing.assert_array_equal(start_times, [T0] * 2)
                self.assertTrue(all(isinstance(a, np.ndarray) for a in (start_freqs, start_times)))
        self.assertGreater(self.adapter.last_stats["cells"], 0)  # asked for (stats=True)
        quiet = MBHDirectSTFT(self.waveform, TOL)  # not asked for: none kept
        quiet(*SYSTEMS, [0, 0])
        self.assertIsNone(quiet.last_stats)

    def test_overlapping_grid_with_its_own_window(self):
        adapter = MBHDirectSTFT(self.waveform, TOL, overlap=4, window=hann(NPERSEG, sym=False))
        grid = adapter.grid
        np.testing.assert_array_equal(np.diff(grid.start), NPERSEG // 4)
        on_fly = self.waveform.build_tdi_tracks(*SYSTEMS, [0, 1])
        errors = segment_errors(adapter(*SYSTEMS, [0, 1])[0], dense_template(on_fly, grid))
        self.assertLessEqual(errors.max(), TOL)


class ModeFamiliesTest(unittest.TestCase):
    def test_without_negative_modes_every_mode_is_its_own_family(self):
        modes = dict(ells=[2, 3, 4, 5], mms=[2, 3, 4, 5], negative_ls=[], negative_mms=[])
        adapter = MBHDirectSTFT(FakeWaveform(modes=modes))
        tracks = adapter.tracks(*SYSTEMS, [0, 0])
        np.testing.assert_array_equal(tracks.family, np.tile(np.arange(4), 2))

    def test_a_mode_list_of_another_length_is_refused(self):
        modes = dict(ells=[2], mms=[2], negative_ls=[2], negative_mms=[-2])
        adapter = MBHDirectSTFT(FakeWaveform(modes=modes))
        with self.assertRaisesRegex(ValueError, "modes"):
            adapter.tracks(*SYSTEMS, [0, 0])


class DefaultToleranceTest(unittest.TestCase):
    def test_default_tol_is_1e_5(self):
        """The default tolerance (1e-5 since 2026-12-16; 1e-4 before) is the one a template call
        gives direct_stft."""
        from lisatools.sources.bbh import direct_stft as module

        self.assertEqual(inspect.signature(MBHDirectSTFT).parameters["tol"].default, 1e-5)
        adapter = MBHDirectSTFT(FakeWaveform())
        self.assertEqual(adapter.tol, 1e-5)
        with mock.patch.object(module, "direct_stft", wraps=module.direct_stft) as transform:
            adapter(*SYSTEMS, [0, 0])
        self.assertEqual(transform.call_args.args[2], 1e-5)


class EpochWaveform(FakeWaveform):
    """A :class:`FakeWaveform` on the merger-day response clock of the defaults, with the merger
    time last as on the on-the-fly waveform (where ``_ReferenceClock`` reads it):
    ``build_tdi_tracks(t_start, layout, t_merge)``. Every call for tracks appends its
    ``response_epoch`` to :attr:`seen`, a list shared by the copies of
    :meth:`with_response_epoch`."""

    response_epoch = "merger_day"
    waveform_t0 = T0

    def __init__(self, **knobs):
        super().__init__(**knobs)
        self.seen = []

    def with_response_epoch(self, setting):
        bound = copy(self)
        bound.response_epoch = setting
        return bound

    def build_tdi_tracks(self, t_start, layout, t_merge):
        self.seen.append(self.response_epoch)
        return super().build_tdi_tracks(t_merge, t_start, layout)


#: One binary of :class:`EpochWaveform`: the first of ``SYSTEMS``, layout 0.
EPOCH_THETA = (SYSTEMS[1][0], 0, SYSTEMS[0][0])


class FallbackTest(unittest.TestCase):
    """As the ``fallback=`` of ``mbh_heterodyned_template``: checked, and only on the waveform's
    own grid; on the merger-day clock, bound to the reference's day; refused by the default
    (``native_hermite``) template."""

    def test_adapter_follows_the_waveform_epoch(self):
        waveform = EpochWaveform()
        adapter = MBHDirectSTFT(waveform, TOL, stats=True)
        self.assertEqual(adapter.response_epoch, "merger_day")
        bound = adapter.with_response_epoch(86400.0)
        self.assertIsNot(bound, adapter)
        self.assertEqual(bound.waveform.response_epoch, 86400.0)
        self.assertIs(adapter.waveform, waveform)
        self.assertIs(bound.grid, adapter.grid)
        self.assertEqual(bound.tol, adapter.tol)
        bound(*EPOCH_THETA)
        self.assertEqual(waveform.seen, [86400.0])  # the tracks of the bound waveform
        self.assertGreater(bound.last_stats["cells"], 0)  # its own statistics (stats=True)
        self.assertIsNone(adapter.last_stats)
        self.assertIsNone(type(adapter).response_epoch.fset)

    def test_bound_copy_starts_without_the_adapters_stats(self):
        adapter = MBHDirectSTFT(EpochWaveform(), TOL, stats=True)
        adapter(*EPOCH_THETA)
        before = adapter.last_stats
        self.assertIsNotNone(before)
        bound = adapter.with_response_epoch(86400.0)
        self.assertIsNone(bound.last_stats)  # not the adapter's statistics, copied over
        bound(*EPOCH_THETA)
        self.assertIsNotNone(bound.last_stats)
        self.assertIs(adapter.last_stats, before)  # the bound call leaves the adapter's alone

    def test_fallback_shares_the_reference_day(self):
        waveform = EpochWaveform()
        adapter = MBHDirectSTFT(waveform, TOL)
        het = mbh_heterodyned_template(waveform, method="sparse", fallback=adapter)
        theta = EPOCH_THETA
        other = (*theta[:-1], theta[-1] + DAY)  # its merger a day later
        with mock.patch.object(HeterodynedTemplate, "set_reference"):  # the clock only
            het.set_reference(*theta)
        waveform.seen.clear()
        het.fallback(*other)
        expected = float(merger_day_origin(waveform.waveform_t0, np.array([theta[-1]]))[0])
        own = float(merger_day_origin(waveform.waveform_t0, np.array([other[-1]]))[0])
        self.assertNotEqual(own, expected)  # the row's own day is another one
        self.assertTrue(waveform.seen)
        self.assertEqual(set(waveform.seen), {expected})
        self.assertEqual(adapter.response_epoch, "merger_day")  # the caller's adapter unchanged

    def test_default_template_refuses_a_separate_fallback(self):
        waveform = EpochWaveform()
        adapter = MBHDirectSTFT(waveform, TOL)
        with self.assertRaisesRegex(ValueError, "native_hermite requires the same waveform"):
            mbh_heterodyned_template(waveform, fallback=adapter)

    def test_carries_every_setting_segment_grid_reads(self):
        adapter = MBHDirectSTFT(FakeWaveform())
        for name in _GRID_SETTINGS:
            self.assertTrue(hasattr(adapter, name), name)
        theirs = segment_grid(adapter)
        for key in ("t0", "dt", "nperseg", "bin_lo", "num_freqs", "start", "window"):
            np.testing.assert_array_equal(getattr(theirs, key), getattr(adapter.grid, key), key)

    def test_is_checked_and_used_as_the_fallback(self):
        waveform = FakeWaveform()
        adapter = MBHDirectSTFT(waveform)
        _check_same_grid(adapter, segment_grid(waveform))
        het = mbh_heterodyned_template(waveform, fallback=adapter, method="sparse")
        template, _, start_times = het.fallback(*SYSTEMS, [0, 1])
        np.testing.assert_array_equal(template, adapter(*SYSTEMS, [0, 1])[0])
        np.testing.assert_array_equal(start_times, [T0] * 2)

    def test_a_waveform_on_another_grid_refuses_it(self):
        adapter = MBHDirectSTFT(FakeWaveform())
        for waveform, words in (
            (FakeWaveform(freq_max=2e-2), "grid"),
            (FakeWaveform(tukey_alpha=0.2), "window"),
        ):
            with self.subTest(words=words), self.assertRaisesRegex(ValueError, words):
                mbh_heterodyned_template(waveform, fallback=adapter, method="sparse")

    def test_an_adapter_on_another_grid_is_refused(self):
        """Its ``analysis_domain`` names the cause; ``segment_grid`` and the factory refuse it
        with their documented ``ValueError``."""
        waveform, hann_window = FakeWaveform(), hann(NPERSEG, sym=False)
        for knobs, cause in (
            (dict(overlap=4), r"overlap=4\)"),
            (dict(window=hann_window), r"another window\)"),
            (dict(overlap=4, window=hann_window), r"overlap=4, another window\)"),
        ):
            with self.subTest(knobs=list(knobs)):
                adapter = MBHDirectSTFT(waveform, **knobs)
                self.assertNotEqual(adapter.analysis_domain, "STFT")
                with self.assertRaisesRegex(ValueError, "own grid.*" + cause):
                    segment_grid(adapter)
                with self.assertRaisesRegex(ValueError, "own grid.*" + cause):
                    mbh_heterodyned_template(waveform, fallback=adapter, method="sparse")
        # the waveform's own window, given explicitly, is the waveform's grid
        same = MBHDirectSTFT(waveform, window=tukey(NPERSEG, 0.1, xp=np))
        self.assertEqual(same.analysis_domain, "STFT")
        mbh_heterodyned_template(waveform, fallback=same, method="sparse")


@unittest.skipUnless(phentax_available, "phentax not available")
class PhentaxTest(unittest.TestCase):
    """The adapter on ``PhenomTHMTDIOnFlyWaveform`` (its production tracks, zero anchors included)
    against the waveform's own dense template, per segment, for the prototype's default system,
    and a batch of two different binaries against each alone (within tolerance, and bit for bit
    on the recorded on-the-fly configuration). Under the waveform's defaults (bounded merger,
    merger-day clock): against that waveform's dense template, each default changing the
    template, and batch rows whose mergers fall on two days bit for bit against each alone.

    HEAVY (phentax + JAX, 30 days at 5 s, two waveforms): not run by the team. From the worktree
    root::

        .claude/pyoverlay/py -m pytest tests/test_mbh_direct_stft.py -q -k PhentaxTest
    """

    #: The prototype's default system (``scripts/mbh/direct_stft_spike.py``): m1, m2, s1z, s2z,
    #: dist, phi, inc, psi, ra, dec, t_merge.
    THETA = (1e6, 5e5, 0.3, -0.2, 3e4, 0.7, 1.0, 0.4, 1.3, -0.35, 20 * DAY)
    #: Another binary: other masses, spins, sky and merger time (so another layout: two parts).
    OTHER = (8e5, 6e5, 0.1, 0.2, 2e4, 1.9, 0.6, 1.1, 4.0, 0.5, 17 * DAY)

    @classmethod
    def setUpClass(cls):
        from lisatools.detector import EqualArmlengthOrbits
        from lisatools.domains import TDSettings
        from lisatools.sources.bbh.waveform import PhenomTHMTDIOnFlyWaveform

        def waveform(**settings):
            # the prototype's settings, with the STFT target of tests/test_mbh_heterodyned_template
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
                tukey_alpha=0.1,
                freq_min=5e-5,
                freq_max=5e-2,
                force_backend="cpu",
                **settings,
            )

        # the recorded on-the-fly configuration, and the defaults (bounded merger, merger day)
        cls.wf = waveform(merger_response="onfly", response_epoch=None)
        cls.adapter = MBHDirectSTFT(cls.wf, TOL)
        cls.grid = cls.adapter.grid
        cls.default_wf = waveform(buffer_time=15000.0)
        cls.default_adapter = MBHDirectSTFT(cls.default_wf, TOL)

    @classmethod
    def tearDownClass(cls):
        del cls.wf, cls.adapter, cls.grid, cls.default_wf, cls.default_adapter

    def _dense(self, theta, adapter=None):
        """The template of ``adapter``'s waveform (default: the recorded configuration) on its
        data grid, and its ``start_freqs``."""
        adapter = self.adapter if adapter is None else adapter
        template, start_freqs, start_times = adapter.waveform(*theta)
        return adapter.grid.place(template, start_times), start_freqs

    def test_default_system_against_the_dense_template(self):
        template, start_freqs, start_times = self.adapter(*self.THETA)
        dense, dense_freqs = self._dense(self.THETA)
        errors = segment_errors(template, dense)
        self.assertLessEqual(errors.max(), TOL)
        self.assertGreater(np.count_nonzero(errors), 5)  # segments really compared
        np.testing.assert_array_equal(start_freqs, dense_freqs)
        np.testing.assert_array_equal(start_times, [self.wf.data_t0])

    def test_batch_of_two_binaries_against_each_alone(self):
        thetas = (self.THETA, self.OTHER)
        batch = self.adapter(*(np.array(column) for column in zip(*thetas)))[0]
        for i, theta in enumerate(thetas):
            with self.subTest(binary=i):
                dense, _ = self._dense(theta)
                self.assertLessEqual(segment_errors(batch[i : i + 1], dense).max(), TOL)
                # kept as the tolerance statement; bit identity is asserted in the next test
                alone = self.adapter(*theta)[0]
                self.assertLessEqual(segment_errors(batch[i : i + 1], alone).max(), 2 * TOL)

    def test_historical_batch_rows_are_bit_identical_to_alone(self):
        thetas = (self.THETA, self.OTHER)
        columns = tuple(np.array(column) for column in zip(*thetas))
        tracks = self.adapter.tracks(*columns)
        batch = self.adapter(*columns)[0]
        for i, theta in enumerate(thetas):
            with self.subTest(binary=i):
                own = self.adapter.tracks(*theta)
                rows = np.flatnonzero(np.asarray(tracks.row) == i)
                n = own.knots.shape[-1]          # a shorter part is padded at its start
                np.testing.assert_array_equal(tracks.knots[rows][..., -n:], own.knots)
                for joined, single in zip((*tracks.envelope, *tracks.phase), (*own.envelope, *own.phase)):
                    np.testing.assert_array_equal(joined[rows][..., -single.shape[-1]:], single)
                np.testing.assert_array_equal(batch[i], self.adapter(*theta)[0][0])

    def test_constructed_defaults(self):
        self.assertEqual(self.default_wf.merger_response, "production")
        self.assertEqual(self.default_wf.response_epoch, "merger_day")
        self.assertEqual(self.default_adapter.response_epoch, "merger_day")

    def test_defaults_against_the_dense_template(self):
        template, start_freqs, start_times = self.default_adapter(*self.THETA)
        dense, dense_freqs = self._dense(self.THETA, self.default_adapter)
        errors = segment_errors(template, dense)
        self.assertLessEqual(errors.max(), TOL)
        self.assertGreater(np.count_nonzero(errors), 5)  # segments really compared
        np.testing.assert_array_equal(start_freqs, dense_freqs)
        np.testing.assert_array_equal(start_times, [self.default_wf.data_t0])

    def test_each_default_changes_the_direct_template(self):
        gold = self.default_adapter(*self.THETA)[0]
        historical = self.adapter(*self.THETA)[0]
        self.assertGreater(np.abs(historical - gold).max(), 0)
        absolute = type(self.default_wf)(**{**self.default_wf.kwargs, "response_epoch": None})
        self.assertGreater(np.abs(MBHDirectSTFT(absolute, TOL)(*self.THETA)[0] - gold).max(), 0)
        del absolute
        origin = float(self.default_wf._response_origins(np.array([self.THETA[-1]]), 1)[0])
        fixed = MBHDirectSTFT(self.default_wf.with_response_epoch(origin), TOL)
        np.testing.assert_array_equal(fixed(*self.THETA)[0], gold)

    def test_default_batch_rows_are_bit_identical_across_two_origins(self):
        day0 = np.floor((T0 + 20 * DAY) / DAY) * DAY
        half = day0 + 0.5 * DAY - T0  # [s after T0]: the mergers 60 s either side of it
        rows = ((*self.THETA[:-1], half - 60.0), (*self.OTHER[:-1], half + 60.0))
        origins = self.default_wf._response_origins(np.array([half - 60.0, half + 60.0]), 2)
        self.assertEqual(origins.tolist(), [day0, day0 + 86400.0])
        alone = [self.default_adapter(*row)[0][0] for row in rows]
        for order in ([0, 1], [1, 0]):
            with self.subTest(order=order):
                columns = tuple(np.array(column) for column in zip(*(rows[i] for i in order)))
                batch = self.default_adapter(*columns)[0]
                for i, row in enumerate(order):
                    np.testing.assert_array_equal(batch[i], alone[row])


if __name__ == "__main__":
    unittest.main()

"""Overlapping STFT grids: settings, the numerical STFT, its normalisation, the noise term, guards.

A contiguous grid (overlap = 1) must be unchanged bit for bit. An overlapping grid puts a Tukey
window with alpha = 1 (Hann) on segments of overlap hops, and differential_component weights the
pixels by the summed squares window_power of the windows covering a sample. The periodic window
sums to it exactly, so the pixels give the time-domain inner product exactly (white noise). The
symmetric window, the default and the window of the C++ templates' default, spans one sample
spacing less: its sum has the mean window_power and departs from it by up to 0.4 / N.
"""

import unittest

import numpy as np

from lisatools.diagnostic import noise_likelihood_term
from lisatools.domains import (
    STFTSettings,
    STFTSignal,
    TDSettings,
    TDSignal,
    _apply_stft_add,
    get_stft_settings,
)
from lisatools.utils.utility import tukey

T0 = 100.0
DT = 1.0
NPERSEG = 96
OVERLAP = 3
NHOP = NPERSEG // OVERLAP
# * Not a whole number of segments, so the contiguous grid truncates and the last overlapping
# * segment has to stop inside the record.
N = NPERSEG * 40 + 17


def record_times(n=N):
    return T0 + DT * np.arange(n)


def td_signal(x):
    return TDSignal(x, TDSettings(N=x.shape[-1], dt=DT, t0=T0, force_backend="cpu"))


def one_sided_weights(num_freqs, nperseg):
    """Parseval weights of an rfft: 1 at DC and at an even-length Nyquist bin, 2 elsewhere."""
    weights = np.full(num_freqs, 2.0)
    weights[0] = 1.0
    if nperseg % 2 == 0:
        weights[-1] = 1.0
    return weights


def white_record(rng, settings):
    """White noise on the samples every segment window covers fully, zero elsewhere."""
    x = np.zeros(N)
    # * Full coverage runs from the (overlap - 1)-th hop to the start of the last hop's successor.
    start = (settings.overlap - 1) * NHOP
    stop = settings.NT * NHOP
    x[start:stop] = rng.standard_normal(stop - start)
    return x


class _PSDStub:
    """What noise_likelihood_term reads from a sensitivity matrix."""

    def __init__(self, basis_settings, det_c):
        self.basis_settings = basis_settings
        self.detC = det_c
        self.shape = det_c.shape

    def __getitem__(self, index):
        return self.detC[index]


class ContiguousGridTest(unittest.TestCase):
    """overlap = 1 keeps today's grid, transform and normalisation."""

    def setUp(self):
        self.settings = get_stft_settings(record_times(), NPERSEG * DT, force_backend="cpu")

    def test_settings_unchanged(self):
        s = self.settings
        self.assertEqual(
            (s.t0, s.dt, s.df, s.NT, s.NF, s.overlap),
            (T0, NPERSEG * DT, 1.0 / (NPERSEG * DT), N // NPERSEG, NPERSEG // 2 + 1, 1),
        )
        self.assertEqual(s.seg_duration, s.dt)
        self.assertEqual(s.span, s.NT * s.dt)
        self.assertEqual(s.differential_component, s.df)
        self.assertEqual(s.redundancy, 1.0)
        self.assertIsNone(s.segment_window(DT))
        self.assertNotIn("overlap", s.kwargs)

    def test_stft_bit_identical(self):
        rng = np.random.default_rng(1)
        x = rng.standard_normal(N)
        window = tukey(NPERSEG, 0.2)
        out = td_signal(x).stft(self.settings, window=window).arr
        segments = x[: self.settings.NT * NPERSEG].reshape(self.settings.NT, NPERSEG)
        reference = DT * np.fft.rfft(window[None, :] * segments, axis=-1)
        np.testing.assert_array_equal(out, reference[None, :, self.settings.active_slice])

    def test_rectangular_parseval(self):
        """The Parseval identity the overlapping test relies on, on the contiguous grid."""
        rng = np.random.default_rng(2)
        x = rng.standard_normal(N)
        x[self.settings.NT * NPERSEG :] = 0.0
        pixels = td_signal(x).stft(self.settings).arr[0]
        weights = one_sided_weights(self.settings.NF, NPERSEG)
        stft_norm = self.settings.differential_component * np.sum(weights * np.abs(pixels) ** 2)
        self.assertAlmostEqual(stft_norm / (DT * np.sum(x**2)), 1.0, delta=1e-12)


class OverlappingGridTest(unittest.TestCase):
    """overlap = 3: Tukey alpha = 1 (Hann) segments of NPERSEG samples every NHOP samples, under
    the default symmetric window."""

    SYM_WINDOW = True
    WINDOW_POWER = 9.0 / 8.0 * (NPERSEG - 1) / NPERSEG
    WINDOW_KWARGS = {}

    def setUp(self):
        self.settings = get_stft_settings(
            record_times(), NPERSEG * DT, overlap=OVERLAP, force_backend="cpu",
            **self.WINDOW_KWARGS,
        )

    def _other_window_settings(self):
        return get_stft_settings(
            record_times(), NPERSEG * DT, overlap=OVERLAP, force_backend="cpu",
            sym_window=not self.SYM_WINDOW,
        )

    def test_grid(self):
        s = self.settings
        self.assertEqual((s.dt, s.seg_duration, s.overlap), (NHOP * DT, NPERSEG * DT, OVERLAP))
        self.assertAlmostEqual(s.df * s.seg_duration, 1.0, delta=1e-15)
        self.assertEqual(s.NF, NPERSEG // 2 + 1)
        self.assertEqual(s.get_nperseg(DT), NPERSEG)
        self.assertEqual(s.get_nhop(DT), NHOP)
        # * The last segment ends inside the record and one more would not.
        self.assertLessEqual((s.NT - 1) * NHOP + NPERSEG, N)
        self.assertGreater(s.NT * NHOP + NPERSEG, N)
        self.assertEqual((s.sym_window, s.sample_cadence), (self.SYM_WINDOW, DT))
        self.assertEqual(s.window_power, self.WINDOW_POWER)
        self.assertEqual(s.redundancy, 1.0 / 3.0)
        self.assertEqual(s.differential_component, s.df / self.WINDOW_POWER)
        # * From the first segment's start to the last one's end.
        self.assertEqual(s.span, (s.NT - 1) * NHOP * DT + NPERSEG * DT)

    def test_copies_keep_overlap(self):
        s = self.settings
        rebuilt = STFTSettings(*s.args, **s.kwargs)
        self.assertEqual(rebuilt, s)
        self.assertEqual((rebuilt.overlap, rebuilt.sym_window), (OVERLAP, self.SYM_WINDOW))
        # * Recorded only when it is not the default.
        self.assertEqual("sym_window" in s.kwargs, not self.SYM_WINDOW)
        self.assertNotEqual(get_stft_settings(record_times(), NPERSEG * DT), s)
        self.assertNotEqual(self._other_window_settings(), s)
        sliced = s.get_slice((slice(2, 10), slice(3, 20)))
        self.assertEqual((sliced.overlap, sliced.sym_window), (OVERLAP, self.SYM_WINDOW))
        signal = STFTSignal(np.zeros((1,) + s.basis_shape_active, dtype=complex), s)
        self.assertEqual(signal.settings.overlap, OVERLAP)

    def _coverage(self):
        """Summed squares of the windows covering a sample, per sample of a hop."""
        window = self.settings.segment_window(DT)
        return (window**2).reshape(OVERLAP, NHOP).sum(axis=0)

    def test_window(self):
        """The alpha = 1 limit of tukey(): zero on the first and the last sample of a segment."""
        window = self.settings.segment_window(DT)
        n = np.arange(NPERSEG)
        np.testing.assert_allclose(
            window, 0.5 * (1.0 - np.cos(2.0 * np.pi * n / (NPERSEG - 1))), rtol=0.0, atol=1e-15
        )
        self.assertEqual(window[0], 0.0)
        self.assertLess(window[-1], 1e-30)
        # * tukey() itself stops short of alpha = 1; next to it the two agree.
        np.testing.assert_allclose(window, tukey(NPERSEG, 1.0 - 1e-12), rtol=0.0, atol=1e-10)

    def test_window_squares_sum_to_window_power(self):
        """On average exactly, and within 0.4 / N of it at every sample."""
        window = self.settings.segment_window(DT)
        self.settings.check_segment_window(window, DT)
        coverage = self._coverage()
        self.assertAlmostEqual(coverage.mean() / self.WINDOW_POWER, 1.0, delta=1e-14)
        departure = np.abs(coverage / self.WINDOW_POWER - 1.0).max()
        self.assertLess(departure, 0.4 / NPERSEG)
        self.assertGreater(departure, 0.1 / NPERSEG)

    def test_other_window_is_refused(self):
        other = self._other_window_settings().segment_window(DT)
        with self.assertRaises(ValueError):
            self.settings.check_segment_window(other, DT)
        with self.assertRaises(ValueError):
            td_signal(np.zeros(N)).stft(self.settings, window=other)

    def test_frames(self):
        """Segment k holds samples k NHOP ... k NHOP + NPERSEG - 1 under the Tukey alpha = 1 window."""
        rng = np.random.default_rng(3)
        x = rng.standard_normal(N)
        out = td_signal(x).stft(self.settings).arr[0]
        window = self.settings.segment_window(DT)
        for k in (0, 1, self.settings.NT - 1):
            segment = x[k * NHOP : k * NHOP + NPERSEG]
            np.testing.assert_array_equal(out[k], DT * np.fft.rfft(window * segment))

    PARSEVAL_BOUND = 0.4 / NPERSEG  # the departure of the summed squares from window_power

    def test_white_noise_parseval(self):
        """Pixels weighted by differential_component give the time-domain inner product with each
        sample weighted by its summed squares over window_power: exactly, and so within
        PARSEVAL_BOUND of the plain inner product."""
        rng = np.random.default_rng(4)
        x = white_record(rng, self.settings)
        y = white_record(rng, self.settings)
        pixels_x = td_signal(x).stft(self.settings).arr[0]
        pixels_y = td_signal(y).stft(self.settings).arr[0]
        weights = one_sided_weights(self.settings.NF, NPERSEG)
        diff = self.settings.differential_component
        norm = diff * np.sum(weights * np.abs(pixels_x) ** 2)
        cross = diff * np.sum(weights * (pixels_x.conj() * pixels_y).real)
        sample_weight = self._coverage()[np.arange(N) % NHOP] / self.WINDOW_POWER
        self.assertAlmostEqual(norm / (DT * np.sum(sample_weight * x**2)), 1.0, delta=1e-12)
        self.assertAlmostEqual(cross / (DT * np.sum(sample_weight * x * y)), 1.0, delta=1e-10)
        self.assertAlmostEqual(norm / (DT * np.sum(x**2)), 1.0, delta=self.PARSEVAL_BOUND)

    def test_noise_term_weighted_by_redundancy(self):
        det_c = np.random.default_rng(5).uniform(0.5, 2.0, size=(4, 7))
        contiguous = get_stft_settings(record_times(), NPERSEG * DT, force_backend="cpu")
        full = noise_likelihood_term(_PSDStub(contiguous, det_c))
        redundant = noise_likelihood_term(_PSDStub(self.settings, det_c))
        self.assertAlmostEqual(redundant / full, 1.0 / OVERLAP, delta=1e-15)


class PeriodicWindowGridTest(OverlappingGridTest):
    """sym_window = False: the periodic window, whose squares sum to 9 / 8 at every sample."""

    SYM_WINDOW = False
    WINDOW_POWER = 9.0 / 8.0
    WINDOW_KWARGS = dict(sym_window=False)
    PARSEVAL_BOUND = 1e-12

    def test_window(self):
        """Zero on the first sample only: the next zero opens the following period."""
        window = self.settings.segment_window(DT)
        np.testing.assert_allclose(
            window, np.sin(np.pi * np.arange(NPERSEG) / NPERSEG) ** 2, rtol=0.0, atol=1e-15
        )
        self.assertEqual(window[0], 0.0)
        self.assertGreater(window[-1], 1e-4)

    def test_window_squares_sum_to_window_power(self):
        self.settings.check_segment_window(self.settings.segment_window(DT), DT)
        np.testing.assert_allclose(self._coverage(), 9.0 / 8.0, rtol=1e-14)

    def test_needs_no_sample_cadence(self):
        settings = STFTSettings(
            T0, NHOP * DT, 1.0 / (NPERSEG * DT), 10, NPERSEG // 2 + 1, overlap=OVERLAP,
            sym_window=False,
        )
        self.assertEqual(settings.window_power, 9.0 / 8.0)


def _gpu_available():
    try:
        import cupy

        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


@unittest.skipUnless(_gpu_available(), "requires a CUDA device")
class OverlappingGridGPUTest(unittest.TestCase):
    """The overlapping transform on CuPy arrays matches the NumPy one."""

    def test_gpu_matches_cpu(self):
        import cupy

        x = np.random.default_rng(6).standard_normal(N)
        cpu_settings = get_stft_settings(
            record_times(), NPERSEG * DT, overlap=OVERLAP, force_backend="cpu"
        )
        gpu_settings = get_stft_settings(
            record_times(), NPERSEG * DT, overlap=OVERLAP, force_backend="gpu"
        )
        gpu_signal = TDSignal(
            cupy.asarray(x), TDSettings(N=N, dt=DT, t0=T0, force_backend="gpu")
        )
        out_gpu = cupy.asnumpy(gpu_signal.stft(gpu_settings).arr)
        out_cpu = td_signal(x).stft(cpu_settings).arr
        np.testing.assert_allclose(out_gpu, out_cpu, rtol=0.0, atol=1e-12 * np.abs(out_cpu).max())


# * Native grid: one-day segments every third of a day, as in production.
DAY = 86400.0
NATIVE_CADENCE = 10.0
NATIVE_SAMPLES = 8640
#: A chirp 0.37 bins above bin 363 (4.2 mHz) and the bins of its transform around the carrier.
CHIRP_CARRIER = (363 + 0.37) / DAY
CHIRP_RATES = (4.0e-13, -4.0e-13, 1.0e-20)
CHIRP_BINS = 363 + np.array([-19, -7, -1, 0, 1, 2, 7, 18])
#: The templates against the direct sum over a segment's windowed samples, of the peak: with the
#: grid's window (measured 1.1e-13 at most) and with the other window (measured 2.0e-4).
OWN_WINDOW_BOUND = 1e-11
OTHER_WINDOW_FLOOR = 1e-5
NATIVE_T0 = 1.0e7


def _native_backends():
    import lisatools

    names = ["cpu"]
    if _gpu_available() and lisatools.has_backend("cuda12x"):
        names.append("cuda12x")
    return [(name, lisatools.get_backend(name)) for name in names]


_ORBITS = []


def _orbits():
    """One set of equal-arm orbits for every native test, on a coarse grid over the first days:
    the default grid, dense for linear interpolation over the mission, takes 2 GB per object."""
    if not _ORBITS:
        from lisatools.detector import EqualArmlengthOrbits

        _ORBITS.append(EqualArmlengthOrbits(
            force_backend="cpu", linear_interp_setup=False, t_arr=np.arange(0.0, 6.0 * DAY, 600.0)
        ))
    return _ORBITS[0]


def _host(array):
    return array.get() if hasattr(array, "get") else np.asarray(array)


class NativeGridTest(unittest.TestCase):
    """The C++ STFT objects separate the hop dt from the window length seg_duration (round 2a)."""

    NT, NF = 9, 16

    def _domain(self, backend, **kwargs):
        xp = backend.xp
        num = 2 * self.NT * self.NF
        rng = np.random.default_rng(7)
        data = xp.asarray(rng.standard_normal(num) + 1j * rng.standard_normal(num))
        invc = xp.asarray(1.0 + rng.random(num)).astype(xp.complex128)
        domain = backend.STFTDomainWrap(
            self.NT, self.NF, 2, NATIVE_T0, 1e-3, 1e-3 + self.NF / DAY, DAY / 3.0, 1.0 / DAY,
            data, invc, 1, 1, backend.TDITypeDict["AE"], **kwargs,
        )
        return domain, (data, invc)

    def test_wrap_defaults_are_the_contiguous_grid(self):
        for name, backend in _native_backends():
            with self.subTest(backend=name):
                domain, _ = self._domain(backend)
                self.assertEqual((domain.seg_duration, domain.diff_comp), (DAY / 3.0, 1.0 / DAY))
                domain, _ = self._domain(backend, seg_duration=DAY, diff_comp=8.0 / (9.0 * DAY))
                self.assertEqual((domain.seg_duration, domain.diff_comp), (DAY, 8.0 / (9.0 * DAY)))
                grid = (3, 4, 3, NATIVE_T0, 1e-3, 1e-3 + 4 / DAY, DAY / 3.0, 1.0 / DAY)
                fresnel = backend.STFTFresnelWrap(*grid, window_alpha=1.0)
                self.assertEqual((fresnel.seg_duration, fresnel.taper_duration), (DAY / 3.0, DAY / 6.0))
                fresnel = backend.STFTFresnelWrap(*grid, window_alpha=1.0, seg_duration=DAY)
                self.assertEqual((fresnel.seg_duration, fresnel.taper_duration), (DAY, DAY / 2.0))

    def test_symmetric_window_fills_the_segment(self):
        """The N samples of the symmetric window fill seg_duration, not the hop."""
        num_samples, cadence = 8640, DAY / 8640
        for name, backend in _native_backends():
            with self.subTest(backend=name):
                grid = (3, 4, 3, NATIVE_T0, 1e-3, 1e-3 + 4 / DAY, DAY / 3.0, 1.0 / DAY)
                window = dict(window_alpha=1.0, window_samples=num_samples, sample_cadence=cadence)
                fresnel = backend.STFTFresnelWrap(*grid, seg_duration=DAY, **window)
                span = (num_samples - 1) * cadence
                self.assertEqual((fresnel.seg_duration, fresnel.taper_duration), (DAY, span / 2.0))
                # ! Without seg_duration the segment is the hop, which these samples overfill.
                with self.assertRaises(ValueError):
                    backend.STFTFresnelWrap(*grid, **window)

    def test_inner_product_weight_is_diff_comp(self):
        for name, backend in _native_backends():
            with self.subTest(backend=name):
                xp = backend.xp
                values = []
                for kwargs in ({}, {"diff_comp": 8.0 / (9.0 * DAY)}):
                    domain, keep = self._domain(backend, **kwargs)
                    rng = np.random.default_rng(8)
                    num = 2 * self.NT * 5
                    template = xp.asarray(rng.standard_normal(num) + 1j * rng.standard_normal(num))
                    d_h, h_h = xp.zeros(1, dtype=complex), xp.zeros(1, dtype=complex)
                    domain.compute_likelihood_terms(
                        d_h, h_h, template, xp.asarray([NATIVE_T0]), xp.asarray([1e-3 + 3 / DAY]),
                        1, xp.zeros(1, dtype=xp.int32), xp.zeros(1, dtype=xp.int32), self.NT, 5,
                    )
                    values.append((_host(d_h)[0], _host(h_h)[0]))
                for default, weighted in zip(*values):
                    self.assertAlmostEqual(abs(weighted / default - 8.0 / 9.0), 0.0, delta=1e-15)

    def test_fresnel_window_is_seg_duration(self):
        """A pixel's value depends on the window length, never on the hop."""
        for name, backend in _native_backends():
            with self.subTest(backend=name):
                xp = backend.xp
                freqs = 2e-3 + np.arange(-4, 5) / DAY
                args = dict(
                    amps=xp.asarray([1.0]), phase0s=xp.asarray([0.3]), f0s=xp.asarray([2e-3 + 0.2 / DAY]),
                    fdot0s=xp.asarray([3e-15]), t0s=xp.asarray([NATIVE_T0 + 5.0 * DAY / 3.0]),
                    freqs=xp.asarray(freqs), window_factor=1.0, num_binaries=1, num_freqs=len(freqs),
                )

                def value(dt, **kwargs):
                    grid = (4, len(freqs), 3, NATIVE_T0, freqs[0], freqs[-1], dt, 1.0 / DAY)
                    out = xp.zeros(len(freqs), dtype=complex)
                    backend.STFTFresnelWrap(*grid, window_alpha=1.0, use_midpoint=True,
                                            **kwargs).compute_fourier_values(out, **args)
                    return _host(out)

                contiguous = value(DAY)
                np.testing.assert_array_equal(value(DAY / 3.0, seg_duration=DAY), contiguous)
                self.assertGreater(np.max(np.abs(value(DAY / 3.0) - contiguous)), 0.1 * np.max(np.abs(contiguous)))

    def test_kinematics_midpoints_and_spacing(self):
        """The group's kinematics table starts at the first window's midpoint and steps by the hop."""
        import contextlib
        from types import SimpleNamespace

        from lisatools.domaincomputation import STFTComputationGroup

        settings = STFTSettings(
            NATIVE_T0, DAY / 3.0, 1.0 / DAY, 30, 5, sample_cadence=NATIVE_CADENCE, overlap=3
        )
        calls = []

        class _Table:
            def __init__(self, *args):
                calls.append(args[:3])

            def build(self, orbits):
                pass

        stub = SimpleNamespace(
            settings=settings, xp=np, backend=SimpleNamespace(KinematicsTableWrap=_Table),
            group_device_context=contextlib.nullcontext,
        )
        stub.seg_duration = STFTComputationGroup.seg_duration.fget(stub)
        STFTComputationGroup.cpp_kinematics(stub, object())
        self.assertEqual(calls, [(NATIVE_T0 + 0.5 * DAY, DAY / 3.0, 30)])


class GroupWindowTest(unittest.TestCase):
    """The grid's sym_window is the one switch: the data's segment window and the window the
    group's C++ templates integrate are the same, for either value."""

    NT = 6

    def _settings(self, sym_window):
        return STFTSettings(
            t0=0.0, dt=DAY / 3.0, df=1.0 / DAY, NT=self.NT, NF=NATIVE_SAMPLES // 2 + 1,
            min_freq=340.0 / DAY, max_freq=390.0 / DAY, sample_cadence=NATIVE_CADENCE,
            overlap=3, sym_window=sym_window, force_backend="cpu",
        )

    def _group(self, settings, **window):
        from lisatools.analysiscontainer import AnalysisContainer, AnalysisContainerArray
        from lisatools.sensitivity import XYZSensitivityBackend

        shape = (3, settings.NT, settings.NF_active)
        sensitivity = XYZSensitivityBackend(
            orbits=_orbits(), settings=settings, force_backend="cpu"
        )
        sensitivity.sens_mat = np.zeros((3,) + shape, dtype=np.complex128)
        sensitivity.invC = np.ones((3,) + shape, dtype=np.complex128)
        sensitivity.detC = np.ones(shape[1:])
        sensitivity.channel_shape = (3, 3)
        container = AnalysisContainer(
            settings.associated_class(np.zeros(shape, dtype=np.complex128), settings), sensitivity
        )
        group_kwargs = dict(tdi_type="XYZ", window_alpha=1.0, use_midpoint=True, **window)
        return AnalysisContainerArray([container], domain_group_kwargs=group_kwargs).cpp_splits[0]

    @staticmethod
    def _template(fresnel, chirp_rate):
        """The windowed transform of exp(i [0.3 + 2 pi f0 tau + pi alpha tau^2]), tau from the
        midpoint of the segment starting at zero, at CHIRP_BINS."""
        frequencies = CHIRP_BINS / DAY
        output = np.zeros(frequencies.size, dtype=np.complex128)
        fresnel.compute_fourier_values(
            output, np.ones(1), np.full(1, 0.3), np.full(1, CHIRP_CARRIER), np.full(1, chirp_rate),
            np.zeros(1), frequencies, 1.0, 1, frequencies.size,
        )
        return output

    @staticmethod
    def _direct_sum(window, chirp_rate):
        """h sum_n w_n s(t_n) exp(-2 pi i f t_n) over the segment's samples t_n = n h."""
        times = np.arange(NATIVE_SAMPLES) * NATIVE_CADENCE
        tau = times - 0.5 * DAY
        signal = window * np.exp(
            1j * (0.3 + 2.0 * np.pi * CHIRP_CARRIER * tau + np.pi * chirp_rate * tau * tau)
        )
        return NATIVE_CADENCE * (np.exp(-2j * np.pi * np.outer(CHIRP_BINS / DAY, times)) @ signal)

    def test_templates_integrate_the_data_window(self):
        windows = {flag: self._settings(flag).segment_window(NATIVE_CADENCE) for flag in (True, False)}
        for sym_window in (True, False):
            settings = self._settings(sym_window)
            group = self._group(settings)
            self.assertEqual(group.use_sym_window, sym_window)
            self.assertEqual(group.cpp_domain.diff_comp, settings.differential_component)
            span = (NATIVE_SAMPLES - 1) * NATIVE_CADENCE if sym_window else DAY
            self.assertEqual(
                (group.cpp_fresnel.seg_duration, group.cpp_fresnel.taper_duration), (DAY, span / 2.0)
            )
            for chirp_rate in CHIRP_RATES:
                with self.subTest(sym_window=sym_window, chirp_rate=chirp_rate):
                    values = self._template(group.cpp_fresnel, chirp_rate)
                    own = self._direct_sum(windows[sym_window], chirp_rate)
                    other = self._direct_sum(windows[not sym_window], chirp_rate)
                    peak = np.abs(own).max()
                    own_error = np.abs(values - own).max() / peak
                    other_error = np.abs(values - other).max() / peak
                    self.assertLess(own_error, OWN_WINDOW_BOUND, msg=f"own: {own_error:.3e}")
                    self.assertGreater(
                        other_error, OTHER_WINDOW_FLOOR, msg=f"other: {other_error:.3e}"
                    )

    def test_group_agrees_with_the_grid(self):
        """An explicit use_sym_window may repeat the grid's window, not contradict it."""
        for sym_window in (True, False):
            settings = self._settings(sym_window)
            self.assertEqual(self._group(settings, use_sym_window=sym_window).use_sym_window,
                             sym_window)
            with self.assertRaises(ValueError):
                self._group(settings, use_sym_window=not sym_window)


class InvalidInputTest(unittest.TestCase):
    def test_overlap_two_is_refused(self):
        with self.assertRaises(ValueError):
            STFTSettings(T0, 48.0, 1.0 / 96.0, 10, 49, overlap=2)

    def test_df_must_match_segment(self):
        with self.assertRaises(ValueError):
            STFTSettings(T0, 32.0, 1.0 / 32.0, 10, 49, overlap=3)

    def test_symmetric_window_needs_the_sample_spacing(self):
        grid = (T0, NHOP * DT, 1.0 / (NPERSEG * DT), 10, NPERSEG // 2 + 1)
        with self.assertRaises(ValueError):
            STFTSettings(*grid, overlap=OVERLAP)
        settings = STFTSettings(*grid, sample_cadence=DT, overlap=OVERLAP)
        with self.assertRaises(ValueError):
            # * A signal sampled at another spacing would get another window.
            settings.check_segment_window(np.zeros(NPERSEG // 2), 2.0 * DT)

    def test_hop_must_be_whole_samples(self):
        with self.assertRaises(ValueError):
            get_stft_settings(record_times(), 95 * DT, overlap=3)

    def test_window_must_fit(self):
        settings = get_stft_settings(record_times(), NPERSEG * DT, overlap=OVERLAP)
        signal = td_signal(np.zeros(N))
        with self.assertRaises(ValueError):
            signal.stft(settings, window=np.ones(NPERSEG))  # squares sum to 3, not constant 9/8
        with self.assertRaises(ValueError):
            signal.stft(settings, window=np.ones(NPERSEG - 1))


class NoiseModelTest(unittest.TestCase):
    """The noise model and the batched PSD likelihood on an overlapping grid.

    The contiguous twin shares the grid's segment starts, bins and hence covariance, with the
    weight df and one degree of freedom per pixel: its log-likelihood at two data scales gives
    the quadratic and the log-det sums that the overlapping grid weights by df / window_power
    and by its redundancy."""

    NT, WALKERS = 6, 4

    def _settings(self, overlap, **kwargs):
        return STFTSettings(
            t0=0.0, dt=DAY / 3.0, df=1.0 / DAY, NT=self.NT, NF=NATIVE_SAMPLES // 2 + 1,
            min_freq=1.0e-3, max_freq=1.0e-3 + 120.0 / DAY, sample_cadence=NATIVE_CADENCE,
            overlap=overlap, force_backend="cpu", **kwargs,
        )

    def _backend(self, settings, **kwargs):
        from lisatools.sensitivity import XYZSensitivityBackend

        return XYZSensitivityBackend(
            orbits=_orbits(), settings=settings, force_backend="cpu", **kwargs
        )

    def setUp(self):
        rng = np.random.default_rng(11)
        k = self.WALKERS
        self.params = np.column_stack([
            15e-12 * (1 + 0.1 * rng.random(k)), 3e-15 * (1 + 0.1 * rng.random(k)),
            1e-43 * rng.random(k), 1.5 * rng.random(k), 1e-3 * rng.random(k) + 1e-4,
            2e-3 * rng.random(k) + 1e-3, 1e-3 * rng.random(k) + 5e-4,
        ])
        self.index = np.arange(k, dtype=np.int32)
        self.overlapping = self._settings(3)
        self.window = np.asarray(self.overlapping.segment_window(NATIVE_CADENCE))
        size = 3 * self.NT * self.overlapping.NF_active
        # * Noise-like: 2 df d^H C^-1 d of a few per pixel at these noise levels, so that the
        # * log-det sum weighs as much as the quadratic one.
        self.data = 2.4e-21 * (
            rng.standard_normal((k, size)) + 1j * rng.standard_normal((k, size))
        )

    def _sums(self, twin):
        """(-2 df sum Q, sum log|det C|) per walker, from the twin at two data scales."""
        once = twin.compute_log_like(self.data, self.index, *self.params.T)
        twice = twin.compute_log_like(np.sqrt(2.0) * self.data, self.index, *self.params.T)
        quadratic = twice - once
        return quadratic, quadratic - once

    def _expected(self, twin):
        quadratic, log_det = self._sums(twin)
        self.assertTrue(np.all(quadratic < 0.0) and np.all(np.isfinite(log_det)))
        s = self.overlapping
        return quadratic / s.window_power - s.redundancy * log_det

    def test_log_det_weighted_by_the_redundancy(self):
        expected = self._expected(self._backend(self._settings(1)))
        value = self._backend(self.overlapping).compute_log_like(
            self.data, self.index, *self.params.T
        )
        np.testing.assert_allclose(value, expected, rtol=1e-11)
        # * Not the plain sum: the log-det of every pixel counted in full differs.
        plain = self._sums(self._backend(self._settings(1)))
        self.assertGreater(
            np.abs(value - (plain[0] / self.overlapping.window_power - plain[1])).min(), 1.0
        )

    def test_window_values_keep_the_level(self):
        """The window's loss of power is in differential_component: the noise model of an
        overlapping grid takes the window's shape only."""
        power = np.sum(self.window**2) / self.window.size
        self.assertAlmostEqual(power * 3 / self.overlapping.window_power, 1.0, delta=1e-14)
        contiguous = self._backend(self._settings(1), window_values=self.window)
        np.testing.assert_allclose(contiguous.noise_normalization, power, rtol=1e-14)
        windowed = self._backend(self.overlapping, window_values=self.window)
        np.testing.assert_allclose(windowed.noise_normalization, 1.0, rtol=1e-14)
        plain = self._backend(self.overlapping)
        np.testing.assert_allclose(
            windowed.compute_log_like(self.data, self.index, *self.params.T),
            plain.compute_log_like(self.data, self.index, *self.params.T), rtol=1e-12,
        )

    def test_convolved_window_keeps_the_level(self):
        """The convolution kernel of an overlapping grid sums to one, and its likelihood is the
        twin's under the same unit-power window, weighted as above."""
        unit_window = self.window / np.sqrt(np.sum(self.window**2) / self.window.size)
        # * "exact" runs the kernel that assembles the covariance from convolved bases, "legacy"
        # * the first kernel on a convolved covariance handed in: both take the log-det weight.
        for mode in ("exact", "legacy"):
            with self.subTest(mode=mode):
                kwargs = dict(convolve_window=True, window_convolution_mode=mode)
                convolved = self._backend(self.overlapping, window_values=self.window, **kwargs)
                self.assertAlmostEqual(float(np.sum(convolved.window_kernel)), 1.0, delta=1e-13)
                twin = self._backend(self._settings(1), window_values=unit_window, **kwargs)
                self.assertAlmostEqual(float(np.sum(twin.window_kernel)), 1.0, delta=1e-13)
                value = convolved.compute_log_like(self.data, self.index, *self.params.T)
                np.testing.assert_allclose(value, self._expected(twin), rtol=1e-10)

    def test_log_det_weight_is_the_redundancy(self):
        """The weight the kernels take: one on a contiguous grid, 1 / overlap on an overlapping
        one, whatever run_async says (the kernels apply it themselves)."""
        self.assertEqual(self._backend(self._settings(1))._log_det_weight, 1.0)
        backend = self._backend(self.overlapping)
        self.assertEqual(backend._log_det_weight, 1.0 / 3.0)
        np.testing.assert_array_equal(
            backend.compute_log_like(self.data, self.index, *self.params.T, run_async=True),
            backend.compute_log_like(self.data, self.index, *self.params.T, run_async=False),
        )


class EngineWindowTest(unittest.TestCase):
    """The engine cuts the data of an overlapping grid with the grid's own segment window."""

    def _window(self, settings):
        import logging
        from types import SimpleNamespace

        from lisatools.globalfit.engine import GeneralSetup

        stub = SimpleNamespace(
            window_type="tukey", window_taper_duration=10.0 * DT,
            logger=logging.getLogger("test_stft_overlap"),
        )
        return GeneralSetup._stft_segment_window(stub, settings, DT)

    def test_contiguous_grid_keeps_the_configured_taper(self):
        settings = get_stft_settings(record_times(), NPERSEG * DT, force_backend="cpu")
        window, window_alpha = self._window(settings)
        self.assertEqual(window_alpha, 10.0 / NPERSEG)
        np.testing.assert_array_equal(window, tukey(NPERSEG, 10.0 / NPERSEG))

    def test_overlapping_grid_takes_its_segment_window(self):
        for sym_window in (True, False):
            settings = get_stft_settings(
                record_times(), NPERSEG * DT, overlap=OVERLAP, sym_window=sym_window,
                force_backend="cpu",
            )
            window, window_alpha = self._window(settings)
            self.assertEqual(window_alpha, 1.0)
            np.testing.assert_array_equal(window, settings.segment_window(DT))
            # * The transform takes it, and the group takes its taper fraction.
            td_signal(np.zeros(N)).stft(settings, window=window)


class WaveformTemplateTest(unittest.TestCase):
    """The TD waveforms' templates on an overlapping grid: the residual path
    (get_signals_for_residuals, added to the data) and the batched raw path (__call__, as the
    likelihood kernels read it) both equal the data grid's STFT of the source alone, for sources
    that start before the data, inside it at no hop boundary, and run past its end."""

    LENGTH = 500
    STARTS = np.array([-100, 1007, 3500])  # sample offsets from the data start

    def _waveform(self, sym_window=True, overlap=OVERLAP):
        from lisatools.sources.waveformbase import TDWaveformBase

        channels = np.random.default_rng(12).standard_normal((len(self.STARTS), 3, self.LENGTH))
        length = self.LENGTH

        class _Toy(TDWaveformBase):
            def compute_tdi_channels(self, starts):
                starts = np.atleast_1d(starts)
                times = T0 + (starts[:, None] + np.arange(length)[None, :]) * DT
                index = [int(np.flatnonzero(WaveformTemplateTest.STARTS == s)[0]) for s in starts]
                return times, channels[index].copy()

        wave = _Toy(
            waveform_t0=T0, data_td_settings=TDSettings(N=N, dt=DT, t0=T0, force_backend="cpu"),
            orbits=_orbits(), stft_dt=NPERSEG * DT, freq_min=0.0, freq_max=0.5,
            stft_overlap=overlap, stft_sym_window=sym_window, force_backend="cpu",
        )
        return wave, channels

    def _data_settings(self, sym_window=True):
        return get_stft_settings(
            record_times(), NPERSEG * DT, overlap=OVERLAP, sym_window=sym_window, min_freq=0.0,
            max_freq=0.5, force_backend="cpu",
        )

    def _references(self, settings, channels):
        """The data grid's STFT of each source alone, placed on the data samples."""
        references = []
        for start, source in zip(self.STARTS, channels):
            x = np.zeros((3, N))
            lo, hi = max(start, 0), min(start + self.LENGTH, N)
            x[:, lo:hi] = source[:, lo - start:hi - start]
            references.append(td_signal(x).stft(settings).arr)
        return references

    def test_kwargs(self):
        wave, _ = self._waveform()
        self.assertEqual((wave.nperseg, wave.nhop), (NPERSEG, NHOP))
        self.assertEqual(
            (wave.wrapper_kwargs["stft_overlap"], wave.wrapper_kwargs["stft_sym_window"]), (OVERLAP, True)
        )
        contiguous, _ = self._waveform(overlap=1)
        self.assertEqual(contiguous.nhop, NPERSEG)
        self.assertNotIn("stft_overlap", contiguous.wrapper_kwargs)
        with self.assertRaises(ValueError):
            self._waveform(overlap=2)

    def test_residual_path(self):
        for sym_window in (True, False):
            wave, channels = self._waveform(sym_window)
            settings = self._data_settings(sym_window)
            self.assertEqual(settings.NF_active, settings.NF)
            references = self._references(settings, channels)
            signals = wave.get_signals_for_residuals(self.STARTS).signals
            for start, signal, reference in zip(self.STARTS, signals, references):
                with self.subTest(sym_window=sym_window, start=int(start)):
                    self.assertEqual(
                        (signal.settings.overlap, signal.settings.sym_window), (OVERLAP, sym_window)
                    )
                    target = STFTSignal(np.zeros_like(reference), settings)
                    _apply_stft_add(target, 1.0, signal.arr, signal.settings)
                    np.testing.assert_allclose(
                        target.arr, reference, rtol=0.0, atol=1e-13 * np.abs(reference).max()
                    )
            # * A template under the other window is refused.
            other = self._data_settings(not sym_window)
            with self.assertRaises(ValueError):
                _apply_stft_add(
                    STFTSignal(np.zeros_like(references[0]), other), 1.0, signals[0].arr,
                    signals[0].settings,
                )

    def test_raw_path(self):
        for sym_window in (True, False):
            wave, channels = self._waveform(sym_window)
            settings = self._data_settings(sym_window)
            references = self._references(settings, channels)
            templates, start_freqs, start_times = wave(self.STARTS)
            self.assertEqual(float(start_freqs[0]), 0.0)
            num_segments = templates.shape[2]
            for i, reference in enumerate(references):
                with self.subTest(sym_window=sym_window, start=int(self.STARTS[i])):
                    first = int(round((float(start_times[i]) - T0) / settings.dt))
                    held = np.flatnonzero(np.abs(reference).max(axis=(0, 2)) > 0.0)
                    # * Every data segment that holds the source is in the template.
                    self.assertLessEqual(first, held[0])
                    self.assertGreaterEqual(first + num_segments - 1, held[-1])
                    for k in range(num_segments):
                        j = first + k
                        if 0 <= j < settings.NT:
                            np.testing.assert_allclose(
                                templates[i, :, k], reference[:, j], rtol=0.0,
                                atol=1e-13 * np.abs(reference).max(),
                            )

    def test_waveform_bases_accept_the_overlap(self):
        from lisatools.globalfit.stock.l2d.blocks.utility import accepted_kwargs
        from lisatools.sources.waveformbase import TDPyResponseWaveformBase, TDTDIOnFlyWaveformBase

        for cls in (TDPyResponseWaveformBase, TDTDIOnFlyWaveformBase):
            self.assertLessEqual({"stft_overlap", "stft_sym_window"}, accepted_kwargs(cls))


class BuilderTest(unittest.TestCase):
    """The run config and the block builder carry the overlap to the data and the waveforms."""

    def test_domain_factory(self):
        from lisatools.globalfit.stock.l2d.io import STFTDomain
        from lisatools.globalfit.stock.l2d.load_settings import _domain_factory

        for window, sym_window in (("symmetric", True), ("periodic", False)):
            domain = STFTDomain(
                type="stft", min_freq=0.05, max_freq=0.3, segment_duration=NPERSEG * DT,
                overlap=OVERLAP, segment_window=window,
            )
            settings = _domain_factory(domain)(record_times(), DT, "cpu")
            self.assertEqual(
                (settings.overlap, settings.sym_window, settings.seg_duration),
                (OVERLAP, sym_window, NPERSEG * DT),
            )
        contiguous = _domain_factory(
            STFTDomain(type="stft", min_freq=0.05, max_freq=0.3, segment_duration=NPERSEG * DT)
        )(record_times(), DT, "cpu")
        self.assertEqual((contiguous.overlap, contiguous.dt), (1, NPERSEG * DT))

    def test_engine_waveform_kwargs(self):
        from types import SimpleNamespace

        from lisatools.globalfit.engine import GeneralSetup
        from lisatools.globalfit.stock.l2d.blocks.base import engine_waveform_kwargs

        def kwargs(settings):
            general = SimpleNamespace(
                domain_settings=settings, data_td_settings=None, dt=DT, force_backend="cpu",
                gpu_backend="cuda12x", orbits="orbits", gpu_orbits=None, window_alpha=1.0,
                start_freq=0.05, end_freq=0.3,
            )
            general.stft_dt = GeneralSetup.stft_dt.fget(general)
            general.stft_overlap = GeneralSetup.stft_overlap.fget(general)
            block = SimpleNamespace(waveform_t0=lambda ctx: T0)
            return engine_waveform_kwargs(SimpleNamespace(general=general), block)

        periodic = get_stft_settings(
            record_times(), NPERSEG * DT, overlap=OVERLAP, sym_window=False, force_backend="cpu"
        )
        filled = kwargs(periodic)
        # * The waveforms' stft_dt is the segment length, not the hop.
        self.assertEqual(
            (filled["stft_dt"], filled["stft_overlap"], filled["stft_sym_window"]),
            (NPERSEG * DT, OVERLAP, False),
        )
        filled = kwargs(get_stft_settings(record_times(), NPERSEG * DT, force_backend="cpu"))
        self.assertEqual(filled["stft_dt"], NPERSEG * DT)
        self.assertFalse({"stft_overlap", "stft_sym_window"} & set(filled))


class GuardTest(unittest.TestCase):
    """Consumers that still assume contiguous segments refuse an overlapping grid."""

    def setUp(self):
        self.settings = get_stft_settings(
            record_times(), NPERSEG * DT, overlap=OVERLAP, min_freq=0.05, max_freq=0.3,
            force_backend="cpu",
        )

    def test_template_on_another_grid(self):
        contiguous = get_stft_settings(record_times(), NPERSEG * DT, force_backend="cpu")
        target = STFTSignal(
            np.zeros((1,) + self.settings.basis_shape_active, dtype=complex), self.settings
        )
        template = np.zeros((1,) + contiguous.basis_shape_active, dtype=complex)
        with self.assertRaises(ValueError):
            _apply_stft_add(target, 1.0, template, contiguous)

    def test_computation_group_needs_hann(self):
        """The group runs on an overlapping grid, but only with the window its data are cut with."""
        from types import SimpleNamespace

        from lisatools.domaincomputation import STFTComputationGroup

        with self.assertRaises(ValueError):
            STFTComputationGroup(SimpleNamespace(settings=self.settings), window_alpha=0.2)

    def test_computation_group_window_arguments(self):
        """The symmetric window hands the Fresnel wrap the N and h of a segment, not of a hop."""
        from types import SimpleNamespace

        from lisatools.domaincomputation import STFTComputationGroup

        def window_kwargs(settings, use_sym_window):
            stub = SimpleNamespace(
                settings=settings, window_alpha=1.0, use_sym_window=use_sym_window
            )
            return STFTComputationGroup._fresnel_window_kwargs(stub)

        symmetric = dict(window_samples=NPERSEG, sample_cadence=DT)
        self.assertEqual(window_kwargs(self.settings, True), symmetric)
        self.assertEqual(window_kwargs(self.settings, False), {})
        contiguous = get_stft_settings(record_times(), NPERSEG * DT, force_backend="cpu")
        self.assertEqual(window_kwargs(contiguous, True), symmetric)

    def test_computation_group_refuses_another_window(self):
        from types import SimpleNamespace

        from lisatools.domaincomputation import STFTComputationGroup

        periodic = get_stft_settings(
            record_times(), NPERSEG * DT, overlap=OVERLAP, sym_window=False, force_backend="cpu"
        )
        for settings, contradiction in ((self.settings, False), (periodic, True)):
            with self.assertRaises(ValueError):
                STFTComputationGroup(
                    SimpleNamespace(settings=settings), window_alpha=1.0,
                    use_sym_window=contradiction,
                )

    def test_store_window_cells_keep_overlap(self):
        """The GB band buffer's store-window cells are windows of the same overlapping grid."""
        from types import SimpleNamespace

        from lisatools.globalfit.moves.gbbands import Buffer

        stub = SimpleNamespace(_basis_settings=self.settings, stft_store_windows=object(),
                               _stft_cell_width=8)
        cell = Buffer._build_per_band_basis_settings(stub)
        self.assertEqual((cell.overlap, cell.dt, cell.seg_duration, cell.NF_active),
                         (OVERLAP, self.settings.dt, self.settings.seg_duration, 8))
        self.assertEqual(cell.differential_component, self.settings.differential_component)
        periodic = get_stft_settings(
            record_times(), NPERSEG * DT, overlap=OVERLAP, sym_window=False, min_freq=0.05,
            max_freq=0.3, force_backend="cpu",
        )
        stub._basis_settings = periodic
        cell = Buffer._build_per_band_basis_settings(stub)
        self.assertEqual((cell.sym_window, cell.differential_component),
                         (False, periodic.differential_component))

    def test_band_structure_spans_the_segments(self):
        """The band layout takes the time the segments cover, not NT hops."""
        from lisatools.globalfit.moves.gbbandstructure import stft_band_structure

        structure = stft_band_structure(self.settings, 1.0)
        self.assertEqual(structure.tobs_s, self.settings.span)
        self.assertGreater(structure.tobs_s, self.settings.NT * self.settings.dt)
        contiguous = get_stft_settings(
            record_times(), NPERSEG * DT, min_freq=0.05, max_freq=0.3, force_backend="cpu"
        )
        # * The record holds whole segments but for 17 samples: both grids span the same time.
        self.assertEqual(contiguous.span, self.settings.span)
        np.testing.assert_array_equal(
            np.asarray(structure.edges_hz), np.asarray(stft_band_structure(contiguous, 1.0).edges_hz)
        )


def _gwtf_segments_can_overlap():
    """Whether the installed pygwtf spaces its segments by config 'dT_hop' (overlapping segments)."""
    from pygwtf.generator import AnalyticTimeFrequencyWaveform
    from pygwtf.models import TaylorT3Spin

    config = dict(nT=2, nF=4, dT=3.0, dF=1.0 / 3.0, dT_hop=1.0, kernel_width=1)
    probe = AnalyticTimeFrequencyWaveform(TaylorT3Spin, config, tdi_type=None, spacecraft_ltts=np.zeros((2, 3)))
    return float(probe.t_tranche[1]) == 1.0


class GWTFGeneratorTest(unittest.TestCase):
    """``GWTF_generator`` (the SOBBH time-frequency template) on an overlapping grid: 4 days at 5 s, one-day
    segments a third of a day apart."""

    SAMPLE_DT, BIG_DT, T0, DAYS = 5.0, DAY, 1.0e5, 4
    # m1, m2, s1, s2, dist [Gpc], inc, f0 [Hz, data start], phi_coal, psi, ra, dec
    SOURCE = np.array([25.0, 18.0, -0.5, 0.4, 0.05, 2.1, 0.018, 0.3, 1.3, 4.5, -0.8])
    GRIDS = {"symmetric": dict(overlap=OVERLAP), "periodic": dict(overlap=OVERLAP, sym_window=False)}

    @classmethod
    def setUpClass(cls):
        try:
            from lisatools.sources.sobbh import waveform_gwtf
        except ImportError as error:
            raise unittest.SkipTest(f"pygwtf unavailable: {error}")
        cls.module = waveform_gwtf
        cls.segments_can_overlap = _gwtf_segments_can_overlap()
        cls.cache = {}

    def need_overlapping_segments(self):
        if not self.segments_can_overlap:
            self.skipTest("the installed pygwtf has no overlapping segments (config 'dT_hop')")

    def grid(self, **kwargs):
        times = self.T0 + np.arange(int(self.DAYS * DAY / self.SAMPLE_DT)) * self.SAMPLE_DT
        return get_stft_settings(
            times, self.BIG_DT, min_freq=4e-3, max_freq=4e-2, force_backend="cpu", **kwargs
        )

    def generator(self, settings, **kwargs):
        return self.module.GWTF_generator(
            settings=settings, orbits=_orbits(), T_obs=settings.span, fresnel_kernel_width=16,
            use_GPU=False, phase_at_coalescence=True, **kwargs,
        )

    def template(self, name, **kwargs):
        """(settings, generator, XYZ template (3, NT, NF)) on the named grid, built once."""
        key = (name, tuple(sorted(kwargs.items())))
        if key not in self.cache:
            settings = self.grid(**self.GRIDS.get(name, {}))
            generator = self.generator(settings, **kwargs)
            signal = np.asarray(generator.get_signals_for_residuals(*self.SOURCE).arr)
            self.cache[key] = (settings, generator, signal)
        return self.cache[key]

    def test_grid_is_the_segment_window(self):
        """Segments settings.dt apart, cut by the Tukey alpha = 1 kernel over the span of the grid's window."""
        self.need_overlapping_segments()
        nperseg = round(self.BIG_DT / self.SAMPLE_DT)
        spans = {"symmetric": (nperseg - 1) * self.SAMPLE_DT, "periodic": self.BIG_DT}
        for name, span in spans.items():
            with self.subTest(window=name):
                settings, generator, signal = self.template(name)
                config = generator.inner_product_statistics_object.config
                self.assertEqual(
                    (config["dT_hop"], config["dT"], config["dF"], config["alpha"]),
                    (settings.dt, span, settings.df, 1.0),
                )
                self.assertEqual(signal.shape, (3, settings.NT, settings.NF_active))
                self.assertTrue(np.all(np.any(signal != 0, axis=(0, 2))))
                # * the per-GPU replicas are rebuilt from kwargs
                replica = self.module.GWTF_generator(**generator.kwargs)
                self.assertEqual(replica.config, generator.config)

    def test_every_third_segment_is_a_contiguous_segment(self):
        """Segments 0, 3, 6, ... of the periodic grid are the one-day segments of the contiguous grid under the
        same window: the same kernel, with the response at the same midpoints."""
        self.need_overlapping_segments()
        _, _, overlapping = self.template("periodic")
        _, _, contiguous = self.template("contiguous", tukey_alpha=1.0)
        self.assertEqual(overlapping[:, ::OVERLAP].shape, contiguous.shape)
        np.testing.assert_allclose(
            overlapping[:, ::OVERLAP], contiguous, rtol=0, atol=1e-7 * np.abs(contiguous).max()
        )

    def test_inner_products_count_the_data_once(self):
        """<h|h> summed over the segments carries settings.differential_component: per unit of data it is the
        contiguous grid's, short of the two hops at each end that fewer than OVERLAP segments cover."""
        self.need_overlapping_segments()

        def h_h(name):
            settings, generator, signal = self.template(name)
            identity = np.zeros((3, 3) + signal.shape[1:], dtype=np.complex128)
            identity[np.arange(3), np.arange(3)] = 1.0
            products = generator.compute_inner_products(
                self.SOURCE[None], np.array([0]), generator.to_gwtf_layout_from_xyz(signal)[None],
                generator.invC_aet_from_invC(identity)[None],
            )
            direct = 4 * settings.differential_component * np.sum(np.abs(signal) ** 2)
            for product in products:
                np.testing.assert_allclose(product[0], direct, rtol=1e-10)
            return direct, settings

        box_car, contiguous = h_h("contiguous")
        for name in self.GRIDS:
            with self.subTest(window=name):
                value, settings = h_h(name)
                covered = settings.NT / (contiguous.NT * OVERLAP)  # 10 segments out of the 12 of a full cover
                self.assertAlmostEqual(value / box_car / covered, 1.0, delta=0.02)

    def test_matches_the_time_domain_waveform(self):
        """The template against the time-domain waveform through the grid's own STFT: closer than the
        contiguous box-car grid's, with the same phase offset (gwtf's coalescence time)."""
        self.need_overlapping_segments()
        from lisatools.domains import TDSettings
        from lisatools.sources.sobbh import SOBBHTaylorT3TDIWaveform

        def match(name):
            settings, _, template = self.template(name)
            samples = TDSettings(
                N=round(settings.span / self.SAMPLE_DT), dt=self.SAMPLE_DT, t0=settings.t0, force_backend="cpu"
            )
            try:
                waveform = SOBBHTaylorT3TDIWaveform(
                    phase_at_coalescence=True, data_td_settings=samples, tdi_generation="2nd generation",
                    tdi_channels="XYZ", sampling_frequency=1.0 / self.SAMPLE_DT, orbits=_orbits(), order=25,
                    buffer_time=1.0e4, force_backend="cpu", waveform_t0=settings.t0,
                )
            except ImportError as error:
                self.skipTest(f"the time-domain SOBBH waveform is unavailable: {error}")
            reference = np.asarray(
                waveform.get_td_signals(*self.SOURCE, td_settings=samples).transform(settings).arr
            )
            self.assertEqual(template.shape, reference.shape)
            norm = np.sqrt(np.sum(np.abs(template) ** 2) * np.sum(np.abs(reference) ** 2))
            return np.sum(np.conj(template) * reference) / norm

        box_car = match("contiguous")
        self.assertGreater(abs(box_car), 0.95)
        for name in self.GRIDS:
            with self.subTest(window=name):
                overlap = match(name)
                self.assertGreater(abs(overlap), 0.99)
                self.assertAlmostEqual(np.angle(overlap), np.angle(box_car), delta=0.01)

    def test_tukey_alpha_is_the_grid_window(self):
        settings = self.grid(overlap=OVERLAP)
        with self.assertRaisesRegex(ValueError, "tukey_alpha must be None or 1"):
            self.generator(settings, tukey_alpha=0.3)

    def test_refuses_a_pygwtf_without_overlapping_segments(self):
        """A pygwtf that ignores config 'dT_hop' would space the segments by their duration."""
        from unittest import mock

        class Contiguous(self.module.AnalyticTimeFrequencyWaveform):
            def __init__(self, *args, config, **kwargs):
                super().__init__(*args, config={k: v for k, v in config.items() if k != "dT_hop"}, **kwargs)

        with mock.patch.object(self.module, "AnalyticTimeFrequencyWaveform", Contiguous):
            with self.assertRaisesRegex(NotImplementedError, "dT_hop"):
                self.generator(self.grid(overlap=OVERLAP))
            self.generator(self.grid())  # the contiguous grid is unaffected


if __name__ == "__main__":
    unittest.main()

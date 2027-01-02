"""Signals, noise and responses that do not belong together are refused. What nobody has said is not compared."""

import copy
import unittest
import warnings

import numpy as np

from lisatools.analysiscontainer import AnalysisContainer
from lisatools.detector import EqualArmlengthOrbits, ESAOrbits
from lisatools.diagnostic import inner_product, snr
from lisatools.domains import (
    DomainBaseArray,
    FDSettings,
    FDSignal,
    STFTSettings,
    TDSettings,
    TDSignal,
    WDMSettings,
    WDMSignal,
)
from lisatools.response import ResponseWrapper, TDIConfig, pyResponseTDI
from lisatools.response.tdionfly import TDTDIonTheFly
from lisatools.sensitivity import (
    AET2SensitivityMatrix,
    CompositeSensitivityMatrix,
    GalacticForeground,
    InstrumentNoise,
    LISASensSensitivityMatrix,
    MojitoNoiseEstimates,
    SensitivityMatrix,
    XYZ1SensitivityMatrix,
    XYZ2SensitivityMatrix,
)
from lisatools.sources.waveformbase import TDPyResponseWaveformBase

CPU = dict(force_backend="cpu")
NF, NT, DT = 32, 64, 5.0
N = NF * NT
#: A start time as in real data, seconds after a date years ago.
T0 = 97729939.827664


def wave(t0=0.0, n=N, dt=DT):
    """Three channels of a sine, on ``n`` samples from ``t0``."""
    t = np.arange(n) * dt
    return TDSignal(np.stack([np.sin(2 * np.pi * 6e-3 * t + k) for k in range(3)]), TDSettings(n, dt, t0=t0, **CPU))


def fd_grid(n=N, df=None, **band):
    return FDSettings(n // 2 + 1, df or 1 / (n * DT), **{"min_freq": 1e-3, "max_freq": 2.5e-2, **band}, **CPU)


def wdm_grid(Nf=NF, Nt=NT, dt=DT, **kwargs):
    return WDMSettings(Nf, Nt, dt, **kwargs, **CPU)


class TwoSignalsTest(unittest.TestCase):
    """A template of another start time, step or grid."""

    def refused(self, text, one, two):
        """Every way to combine two signals ends in an error that has ``text``."""
        noise = None if isinstance(one, TDSignal) else XYZ2SensitivityMatrix(one.settings)
        ways = [lambda: one - two, lambda: one + two, lambda: one.subtract_signal(two, copy=True)]
        if noise is not None:
            ways += [lambda: inner_product(one, two, psd=noise),
                     lambda: AnalysisContainer(one, noise).template_inner_product(two)]
        for number, way in enumerate(ways):
            with self.subTest(way=number), self.assertRaisesRegex((ValueError, NotImplementedError), text):
                way()

    def test_another_start_time(self):
        for target in (fd_grid(), wdm_grid(min_freq=3e-3)):
            with self.subTest(type(target).__name__):
                one, two = wave(T0).transform(target), wave(T0 + 500.0).transform(target)
                self.assertEqual((one.start_time, two.start_time), (T0, T0 + 500.0))
                self.refused(r"97729939\.8.*97730439\.8", one, two)

    def test_another_start_time_of_two_wavelet_grids(self):
        ones = np.ones((3, NF, NT))
        self.refused("Different start times", WDMSignal(ones, wdm_grid(t0=T0)), WDMSignal(ones, wdm_grid(t0=T0 + 500.0)))

    def test_in_time_the_template_goes_to_its_own_place(self):
        data, later = wave(T0), wave(T0 + 10 * DT)
        with self.assertRaisesRegex(ValueError, "the other 97729989"):      # equal to 1e-6 of the number, but not the same
            data - later
        rest = data.subtract_signal(later, copy=True).arr
        np.testing.assert_array_equal(rest[:, :10], data.arr[:, :10])
        np.testing.assert_allclose(rest[:, 10:], data.arr[:, 10:] - later.arr[:, :-10])
        with self.assertRaisesRegex(ValueError, "0.4 steps of 5.0 s"):
            data.subtract_signal(wave(T0 + 0.4 * DT))
        with self.assertRaisesRegex(ValueError, "dt"):
            data.subtract_signal(TDSignal(data.arr, TDSettings(N, DT * (1 + 1e-3), t0=T0, **CPU)))

    def test_pieces_of_a_short_fourier_transform(self):
        grid = dict(dt=640.0, df=1 / 640.0, NT=8, NF=65, **CPU)
        arr = np.ones((3, 8, 65), complex)
        data = STFTSettings(t0=T0, **grid)
        with self.assertRaisesRegex(ValueError, "whole number"):
            data.associated_class(arr, data).subtract_signal(
                data.associated_class(arr, STFTSettings(t0=T0 + 100.0, **grid)))
        other = STFTSettings(t0=T0, **{**grid, "dt": 700.0})
        with self.assertRaisesRegex(ValueError, "dt"):
            data.associated_class(arr, data).subtract_signal(data.associated_class(arr, other))

    def test_another_layer_width(self):
        """The same number of active layers and pixels, from the same indices, at half the frequency."""
        one = wave().transform(wdm_grid(min_freq=3e-3, max_freq=2e-2))
        two = wave(n=2 * N).transform(wdm_grid(2 * NF, min_freq=1.5e-3, max_freq=1e-2))
        self.assertEqual(one.shape, two.shape)
        self.refused("Nf = 32, the other Nf = 64|Nf=64 .* vs data Nf=32", one, two)

    def test_another_step_in_frequency(self):
        """The same number of bins, for data that are 10 per cent longer."""
        one, df = wave().transform(fd_grid()), 1 / (1.1 * N * DT)
        other = FDSettings(one.N, df, min_freq=(one.ind_min - 0.5) * df, max_freq=(one.ind_max + 0.5) * df, **CPU)
        self.refused("df", one, FDSignal(one.arr, other))

    def test_a_shifted_band(self):
        one, df = wave().transform(fd_grid()), fd_grid().df
        other = fd_grid(min_freq=(one.ind_min + 0.5) * df, max_freq=(one.ind_max + 1.5) * df)
        self.assertEqual(one.shape[-1], other.N_active)
        with self.assertRaisesRegex(ValueError, "min_freq at bin"):
            inner_product(one, FDSignal(one.arr, other), psd=XYZ2SensitivityMatrix(one.settings))

    def test_two_domains(self):
        with self.assertRaisesRegex(ValueError, "one is FDSettings, the other WDMSettings"):
            inner_product(wave().transform(fd_grid()), wave().transform(wdm_grid()))

    def test_a_target_that_starts_at_another_time(self):
        stft = STFTSettings(t0=T0 + 640.0, dt=640.0, df=1 / 640.0, NT=8, NF=65, **CPU)
        for target in (wdm_grid(t0=T0 + 640.0), stft):
            with self.subTest(type(target).__name__), self.assertRaisesRegex(ValueError, "does not move a signal in time"):
                wave(T0).transform(target)
            self.assertEqual(wave(T0 + 640.0).transform(target).start_time, T0 + 640.0)


class NotSaidTest(unittest.TestCase):
    """``t0 = 0``, the default, is not compared: one counts from the first sample."""

    def test_time_from_the_first_sample(self):
        for target in (fd_grid(), wdm_grid(min_freq=3e-3)):
            data, template = wave(T0).transform(target), wave().transform(target)
            self.assertEqual((data.start_time, template.start_time), (T0, None))
            self.assertLess(np.abs((data - template).arr).max(), 1e-9)
            noise = XYZ2SensitivityMatrix(target)
            self.assertAlmostEqual(inner_product(data, template, psd=noise) / inner_product(data, data, psd=noise), 1.0)

    def test_a_wavelet_grid_that_gets_its_start_later(self):
        """The global fit does this: it writes the start time into the settings after the data were transformed."""
        grid = wdm_grid(min_freq=3e-3)
        data = wave(T0).transform(grid)
        grid.t0 = T0
        self.assertFalse((data - wave(T0).transform(grid)).arr.any())
        XYZ2SensitivityMatrix(grid)
        self.assertGreater(AnalysisContainer(data, XYZ2SensitivityMatrix(grid)).snr(), 0.0)

    def test_rounding(self):
        """A start time that was computed in another way is the same."""
        data, near = wave(T0).transform(fd_grid()), wave(T0 + 1e-6).transform(fd_grid())
        self.assertFalse((data - near).arr.any())
        self.assertEqual(wave(T0).settings, wave(T0 + 1e-6).settings)


class LabelsTest(unittest.TestCase):
    """What is known about a signal goes on to the signals that are made from it."""

    def test_it_is_kept(self):
        data = wave(T0)
        data.tdi_channels, data.tdi_generation = "XYZ", 2
        full = WDMSettings(NF, NT, DT, **CPU)
        spectrum, wavelets = data.transform(fd_grid()), data.transform(full)
        made = [
            spectrum, wavelets, spectrum * 2.0, spectrum / 2.0, spectrum + spectrum,
            spectrum - spectrum, spectrum.add_signal(spectrum, copy=True), spectrum.transform(fd_grid(max_freq=1e-2)),
            spectrum.transform(spectrum.settings), copy.deepcopy(spectrum), wavelets.wdm_to_fd(),
            wavelets.get_array_slice((slice(2, 5), slice(0, 9))), data.transform(data.settings),
            data.transform(TDSettings(N, DT, t0=T0 + DT, **CPU)), DomainBaseArray([data, data]).transform(full)[1],
            data.get_array_slice((slice(3, 9),)),
        ]
        for number, signal in enumerate(made):
            with self.subTest(number):
                self.assertEqual((signal.tdi_channels, signal.tdi_generation), ("XYZ", 2))
                start = signal.t0 if isinstance(signal, TDSignal) else T0
                self.assertEqual(signal.start_time, start)

    def test_noise_of_other_channels(self):
        grid = fd_grid()
        data = wave().transform(grid)
        unknown = AnalysisContainer(data, AET2SensitivityMatrix(grid)).snr()
        self.assertGreater(unknown, 0.0)                            # nobody said what the channels are
        data.tdi_channels = "XYZ"
        for text, call in (
            ("one has XYZ, the other .AET2SensitivityMatrix. has AET",
             lambda: AnalysisContainer(data, AET2SensitivityMatrix(grid))),
            ("has AET", lambda: inner_product(data, data, psd=AET2SensitivityMatrix(grid))),
            ("has AET", lambda: snr(data, psd=AET2SensitivityMatrix(grid))),
        ):
            with self.assertRaisesRegex(ValueError, text):
                call()
        AnalysisContainer(data, XYZ2SensitivityMatrix(grid))
        AnalysisContainer(data, LISASensSensitivityMatrix(grid, 3))     # no TDI channels, as before

    def test_noise_of_another_generation(self):
        grid = fd_grid()
        data = wave().transform(grid)
        data.tdi_generation = 2
        with self.assertRaisesRegex(ValueError, "TDI generation: one has 2, the other .XYZ1SensitivityMatrix. has 1"):
            AnalysisContainer(data, XYZ1SensitivityMatrix(grid))
        template = wave().transform(grid)
        template.tdi_generation = 1
        with self.assertRaisesRegex(ValueError, "TDI generation"):
            data - template


class NoiseTest(unittest.TestCase):
    def test_what_a_matrix_knows(self):
        grid = fd_grid()
        for matrix, known in (
            (XYZ2SensitivityMatrix(grid), ("XYZ", 2)), (XYZ1SensitivityMatrix(grid), ("XYZ", 1)),
            (AET2SensitivityMatrix(grid), ("AET", 2)),
            (SensitivityMatrix(grid, ["A1TDISens", "E1TDISens"]), ("AE", 1)),
            (SensitivityMatrix(grid, ["A1TDISens"]), (None, 1)),
            (LISASensSensitivityMatrix(grid, 3), (None, None)),
            (SensitivityMatrix(grid, [np.ones(grid.N_active)] * 3), (None, None)),
            (CompositeSensitivityMatrix(grid, [InstrumentNoise(tdi_generation=1)]), ("XYZ", 1)),
            (XYZ2SensitivityMatrix(grid) + np.ones((3, 3, grid.N_active)), ("XYZ", 2)),
        ):
            self.assertEqual((matrix.tdi_channels, matrix.tdi_generation), known, type(matrix).__name__)
        wavelets = XYZ2SensitivityMatrix(wdm_grid(min_freq=3e-3)).get_slice((slice(0, 3), slice(0, 4)))
        self.assertEqual((wavelets.tdi_channels, wavelets.tdi_generation), ("XYZ", 2))

    def test_data_and_noise_on_two_grids(self):
        data = wave().transform(fd_grid())
        longer = FDSettings(data.N, 1 / (1.1 * N * DT), **CPU)
        with self.assertRaisesRegex(ValueError, "df = .*with the settings of the data"):
            AnalysisContainer(data, XYZ2SensitivityMatrix(longer))

    def test_noise_of_another_time(self):
        """It can change with time: the arms do, and the foreground."""
        data = wave(T0).transform(wdm_grid(min_freq=3e-3))
        AnalysisContainer(data, XYZ2SensitivityMatrix(wdm_grid(min_freq=3e-3, t0=T0)))
        with self.assertRaisesRegex(ValueError, "start times: .*XYZ2SensitivityMatrix"):
            AnalysisContainer(data, XYZ2SensitivityMatrix(wdm_grid(min_freq=3e-3, t0=T0 + 500.0)))

    def test_a_sum_of_two_noises(self):
        df = 1 / (1.1 * N * DT)
        grid = fd_grid()
        longer = FDSettings(grid.N, df, min_freq=(grid.ind_min - 0.5) * df, max_freq=(grid.ind_max + 0.5) * df, **CPU)
        noise = XYZ2SensitivityMatrix(grid)
        for text, other in (("df", XYZ2SensitivityMatrix(longer)), ("tdi_generation", XYZ1SensitivityMatrix(grid))):
            with self.assertRaisesRegex(ValueError, text):
                noise + other
        np.testing.assert_allclose((noise + noise).sens_mat, 2.0 * noise.sens_mat)

    def test_parts_of_other_tdi(self):
        foreground = dict(foreground_params=np.array([2e-44, 2e-3, 1.5, 1e-3, 1e-3]))
        with self.assertRaisesRegex(ValueError, "tdi_generation: InstrumentNoise has 2, GalacticForeground has 1"):
            CompositeSensitivityMatrix(fd_grid(), [InstrumentNoise(), GalacticForeground(**foreground, tdi_generation=1)])
        with self.assertRaisesRegex(ValueError, "tdi_channels: .*XYZ.*AET"):
            CompositeSensitivityMatrix(fd_grid(), [InstrumentNoise(), MojitoNoiseEstimates("none.h5", which="aet")])


def orbits(cls=EqualArmlengthOrbits, **kwargs):
    return cls(linear_interp_setup=False, dt=600.0, **kwargs, **CPU)


class ResponseTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.orbits = orbits()
        cls.end = cls.orbits.t_base[-1]

    def wrapper(self, **kwargs):
        def source(f, T=None, dt=None):
            return 1e-21 * np.exp(2j * np.pi * f * np.arange(int(T * 31558149.763545603 / dt)) * dt)

        return ResponseWrapper(source, 0.01, 10.0, 1, 2, remove_sky_coords=True,
                               **{"orbits": self.orbits, **kwargs}, **CPU)

    def test_data_beyond_the_orbits(self):
        """Before the start of the orbits the signal was zero, after their end came an assertion without a text."""
        for t0 in (-2.0e6, self.end - 1e5, self.end + 1e6):
            with self.subTest(t0=t0), self.assertRaisesRegex(ValueError, "The orbits go from 0.0 s to 15"):
                self.wrapper(t0=t0)
        self.wrapper(t0=self.end - 4e5)
        self.wrapper(t0=-5000.0)                    # the first t_buffer = 10000 s are left out of the result
        self.wrapper(t0=-2.0e6, orbits=orbits(t0=-2.0e6))

    def test_a_waveform_that_is_too_short(self):
        response = pyResponseTDI(0.1, 5000, orbits=self.orbits, **CPU)
        with self.assertRaisesRegex(ValueError, "num_pts = 5000 .* there are only 4000"):
            response.get_projections(np.ones(4000, complex), 1.0, 0.3)
        with warnings.catch_warnings(), self.assertRaisesRegex(ValueError, "num_pts = 5000 .* orbits end after"):
            warnings.simplefilter("ignore")
            response.get_projections(np.ones(5000, complex), 1.0, 0.3, t0=self.end - 30000.0)

    def test_orbits_for_the_delays_only(self):
        """They were kept and never used."""
        same = orbits()
        pyResponseTDI(0.1, 5000, orbits=self.orbits, tdi_orbits=same, **CPU)
        with self.assertRaisesRegex(ValueError, "ESAOrbits, esa-.* are not the orbits of the response"):
            pyResponseTDI(0.1, 5000, orbits=self.orbits, tdi_orbits=orbits(ESAOrbits), **CPU)

    def test_what_a_response_knows(self):
        self.assertEqual((self.wrapper().tdi_channels, self.wrapper().tdi_generation), ("XYZ", 1))
        other = self.wrapper(tdi=TDIConfig("2nd generation", **CPU), tdi_chan="AET")
        self.assertEqual((other.tdi_channels, other.tdi_generation), ("AET", 2))
        self.assertEqual((other.response_model.tdi_channels, other.response_model.tdi_generation), ("AET", 2))
        one = {"link": 12, "links_for_delay": [], "sign": 1}
        self.assertIsNone(TDIConfig([one], **CPU).generation)

    def test_channels_that_do_not_exist(self):
        with self.assertRaisesRegex(ValueError, "'XYZ', 'AET' or 'AE'; got 'AEX'"):
            pyResponseTDI(0.1, 5000, orbits=self.orbits, tdi_chan="AEX", **CPU)
        t = np.linspace(1e5, 1e6, 50)
        with self.assertRaisesRegex(ValueError, "TDI on the fly gives the channels X, Y and Z"):
            TDTDIonTheFly(t, t[None], t[None], 0.1, 1, t_input=t, orbits=self.orbits, tdi_chan="AET", **CPU)

    def test_a_sampling_frequency_that_is_not_that_of_the_data(self):
        """The default is that of 2.5 s. With data of 10 s all delays were four times too long."""
        class Source(TDPyResponseWaveformBase):
            def compute_tdi_channels(self, *args, **kwargs):
                t = self.domain_settings.t_arr
                return t, np.ones((3, t.size))

        grid = TDSettings(N, 10.0, t0=1e6, **CPU)
        with self.assertRaisesRegex(ValueError, "dt = 10.0 s. Write sampling_frequency=0.1"):
            Source(0.0, grid, orbits=self.orbits, **CPU)
        source = Source(0.0, grid, sampling_frequency=0.1, orbits=self.orbits, **CPU)
        signal = source._td_to_output_domain(*source.compute_tdi_channels())
        self.assertEqual((signal.tdi_channels, signal.tdi_generation, signal.start_time), ("XYZ", 2, 1e6))
        self.assertEqual(signal.shape, (3, N // 2))                 # up to the last bin, and not to freq_max = 1 Hz
        with self.assertRaisesRegex(ValueError, "TDI generation"):
            inner_product(signal, signal, psd=XYZ1SensitivityMatrix(signal.settings))

    def test_tdi_of_given_projections(self):
        """It stopped for an attribute that the class does not have."""
        response = pyResponseTDI(0.1, 5000, tdi="2nd generation", orbits=self.orbits, **CPU)
        t = np.arange(5000) * 10.0
        response.get_projections(np.exp(2j * np.pi * 5e-3 * t), 1.0, 0.3)
        want, links = np.array(response.get_tdi_delays()), np.array(response.y_gw)
        np.testing.assert_allclose(response.get_tdi_delays(t_arr=t, y_gw=links), want, atol=1e-12 * abs(want).max())
        fresh = pyResponseTDI(0.1, 5000, tdi="2nd generation", orbits=self.orbits, **CPU)
        np.testing.assert_allclose(fresh.get_tdi_delays(t_arr=t, y_gw=links), want, atol=1e-12 * abs(want).max())
        for text, arrays in (("y_gw must have", (t, links[:5])), ("t_arr must have", (t[:-1], links))):
            with self.assertRaisesRegex(ValueError, text):
                fresh.get_tdi_delays(t_arr=arrays[0], y_gw=arrays[1])

    def test_the_shift_to_the_samples_of_the_data(self):
        t = T0 + np.arange(100) * DT
        for start in (T0 - 1.3, T0 + 7.1 * DT, T0 + 7000.3 * DT):
            shift = ResponseWrapper.get_t0_shift_to_data(t, DT, start)
            self.assertLessEqual(abs(shift), DT / 2)
            self.assertAlmostEqual((start + shift - T0) / DT, round((start + shift - T0) / DT), places=6)


if __name__ == "__main__":
    unittest.main()

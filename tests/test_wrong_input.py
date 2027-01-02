"""Wrong input to the library: a TypeError or a ValueError that names what came and what is expected.

The checks were assertions without a text. ``python -O`` leaves those out. The domains have their own file,
``test_domain_errors.py``, and two objects that do not belong together ``test_conventions.py``.
"""

import importlib.util
import unittest
import warnings
from unittest import mock

import numpy as np

from lisatools import diagnostic
from lisatools.analysiscontainer import AnalysisContainer, AnalysisContainerArray
from lisatools.datacontainer import DataResidualArray
from lisatools.detector import EqualArmlengthOrbits, ESAOrbits
from lisatools.diagnostic import cutler_vallisneri_bias, inner_product, noise_likelihood_term
from lisatools.domains import FDSettings, FDSignal, TDSettings, WDMSettings
from lisatools.response import ResponseWrapper, TDIConfig, pyResponseTDI
from lisatools.response.tdionfly import FDTDIonTheFly, TDIOutput, TDTDIonTheFly
from lisatools.sensitivity import (
    LISASens,
    SensitivityMatrix,
    SensitivityMatrixBase,
    X1TDISens,
    X2TDISens,
    XYZ2SensitivityMatrix,
    get_sensitivity,
)
from lisatools.sources.utils import evolve_galactic_binary
from lisatools.stochastic import StochasticContributionContainer
from lisatools.utils.utility import tukey

CPU = dict(force_backend="cpu")
GRID = FDSettings(N=101, df=1e-4, min_freq=1e-3, **CPU)
ONES = np.ones((3, GRID.N_active), complex)
MATPLOTLIB = importlib.util.find_spec("matplotlib") is not None


def container():
    return AnalysisContainer(FDSignal(ONES.copy(), GRID), XYZ2SensitivityMatrix(GRID))


class WrongInput(unittest.TestCase):
    def refused(self, *cases):
        for error, text, call in cases:
            with self.subTest(text), self.assertRaisesRegex(error, text) as caught:
                call()
            self.assertNotIsInstance(caught.exception, AssertionError)


class NoiseTest(WrongInput):
    def test_matrices(self):
        unknown = SensitivityMatrixBase(GRID)
        unknown.sens_mat = np.ones((2, 2, 3, GRID.N_active))
        self.refused(
            (TypeError, "needs the settings of a domain.*got ndarray", lambda: XYZ2SensitivityMatrix(np.ones(3))),
            (ValueError, r"last axes .* \(91,\); got the shape \(3, 90\)",
             lambda: SensitivityMatrix(GRID, np.ones((3, 90)))),
            (ValueError, r"its grid, \(91,\); got arrays of \(90,\)", lambda: SensitivityMatrix(GRID, [np.ones(90)] * 3)),
            (ValueError, "got int", lambda: SensitivityMatrix(GRID, [1, 2])),
            (ValueError, r"one dictionary for each element of the matrix, \(3,\); got \(2,\)",
             lambda: SensitivityMatrix(GRID, [LISASens] * 3, sens_kwargs_mat=[{}, {}])),
            (ValueError, r"one axis of channels .* got the channel shape \(2, 2, 3\)", lambda: unknown.detC),
        )

    def test_curves(self):
        model = mock.Mock(Sn_spl={"A": np.ones_like})
        levels = mock.Mock(units="displacement")
        wavelets = WDMSettings(Nf=8, Nt=8, dt=5.0, **CPU)
        self.refused(
            (ValueError, "one parameter, the length of the data in seconds; got stochastic_params=.1.0, 2.0.",
             lambda: LISASens.get_Sn(GRID.f_arr, stochastic_params=(1.0, 2.0))),
            (ValueError, r"splines for the channels \['A'\], and not for 'X', which X1TDISens needs",
             lambda: X1TDISens.get_Sn(GRID.f_arr, model=model)),
            (ValueError, "units of 'displacement'", lambda: X2TDISens.transform(GRID.f_arr, levels)),
            (TypeError, "fill_nans must be a float .or None.; got 'a'", lambda: get_sensitivity(GRID, fill_nans="a")),
            (TypeError, "kwargs_list must be a list .* got dict", lambda: get_sensitivity(wavelets, kwargs_list={})),
            (TypeError, "args_list must be a list .* got tuple", lambda: get_sensitivity(wavelets, args_list=())),
            (NotImplementedError, "no noise curve on a grid TDSettings",
             lambda: get_sensitivity(TDSettings(N=8, dt=5.0, **CPU))),
        )

    def test_a_new_background(self):
        """It failed for every matrix."""
        noise = XYZ2SensitivityMatrix(GRID, model="sangria")
        want = XYZ2SensitivityMatrix(GRID, model="sangria", stochastic_params=(3.15e7,))
        noise.update_stochastic(stochastic_params=(3.15e7,))
        np.testing.assert_array_equal(noise.sens_mat, want.sens_mat)

    @unittest.skipUnless(MATPLOTLIB, "needs matplotlib")
    def test_plots(self):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 3)
        self.addCleanup(plt.close, "all")
        noise, held = XYZ2SensitivityMatrix(GRID), container()
        _, drawn = noise.loglog(ax=axes[0], inds=(0, 1))            # a single axis stopped with a TypeError
        self.assertEqual((drawn[0], len(axes[0].lines)), (axes[0], 1))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            old = DataResidualArray(ONES, input_signal_domain=GRID)
        held.data = FDSignal(ONES, GRID).transform(TDSettings(N=200, dt=50.0, **CPU))
        self.refused(
            (ValueError, r"inds=\(0, 0\)", lambda: noise.loglog(ax=axes[0])),
            (ValueError, "ax has 3 axes, and the noise matrix 9", lambda: noise.loglog(ax=list(axes))),
            (ValueError, "got str", lambda: noise.loglog(ax="a")),
            (NotImplementedError, "ax=", lambda: noise.loglog(fig=fig)),
            (ValueError, "have the grid TDSettings", held.loglog),
            (ValueError, "ax has 2 axes, and the data 3", lambda: old.loglog(ax=list(axes[:2]))),
            (ValueError, "inds is a list", lambda: old.loglog(ax=list(axes), inds=[1])),
            (ValueError, "inds=0", lambda: old.loglog(ax=axes[0])),
            (NotImplementedError, "ax=", lambda: old.loglog(fig=fig)),
        )


class InnerProductTest(WrongInput):
    def test_signals(self):
        self.refused(
            (TypeError, "basis_settings says on which grid .* got float", lambda: inner_product(ONES, ONES, 5.0)),
            (TypeError, "data_res_in must be .* got dict", lambda: DataResidualArray({}, input_signal_domain=GRID)),
            (TypeError, "input_signal_domain must be .* got float",
             lambda: DataResidualArray(ONES, input_signal_domain=5.0)),
        )

    def test_a_noise_that_is_not_a_number_somewhere(self):
        noise = SensitivityMatrix(GRID, np.ones((3, GRID.N_active)))
        noise.sens_mat[1, 5:9] = np.nan
        self.refused((ValueError, "has 4 values that are nan or inf", lambda: noise_likelihood_term(noise)))

    def test_waveforms_of_two_lengths(self):
        known = dict(cov=np.eye(1), h_true=ONES, dh=[ONES])
        transform = mock.Mock(transform_base_parameters=lambda x: x)
        self.refused((ValueError, r"got the lengths \[91, 91, 91\] and \[90, 90, 90\]", lambda: cutler_vallisneri_bias(
            None, lambda *x: ONES[:, 1:], np.ones(1), 1e-3, input_diagnostics=known, parameter_transforms=transform)))

    def test_precision_that_is_not_there(self):
        """It was only printed."""
        with mock.patch.dict("sys.modules", {"mpmath": None}):
            with self.assertWarnsRegex(UserWarning, "needs mpmath"):
                diagnostic.get_eigeninfo(np.eye(2), high_precision=True)


class ContainerTest(WrongInput):
    def test_arrays_of_containers(self):
        one = container()
        array = AnalysisContainerArray([one, container()])
        template = FDSignal(ONES, GRID)
        self.refused(
            (TypeError, "must be AnalysisContainer objects; got str", lambda: AnalysisContainerArray([one, "a"])),
            (TypeError, "got float", lambda: AnalysisContainerArray(np.ones(2))),
            (ValueError, "is empty", lambda: AnalysisContainerArray([])),
            (ValueError, "got tuple", lambda: AnalysisContainerArray((one,))),
            (ValueError, r"templates \(1\) must equal .* \(2\)", lambda: array.signal_operation(1, [template])),
            (ValueError, "entry 2, and there are 2", lambda: array.signal_operation(1, [template], data_index=[2])),
        )

    def test_a_switch_that_contradicts_itself(self):
        held = container()
        held.signal_gen = lambda a: a * ONES
        self.assertLess(held.calculate_signal_likelihood(2.0, source_only=True, include_psd_info=False), 0.0)
        self.refused((ValueError, "contradicts", lambda: held.calculate_signal_likelihood(
            2.0, source_only=True, include_psd_info=True)))
        self.refused((ValueError, "signal_gen", lambda: container().eryn_likelihood_function([1.0])))


class ResponseInputTest(WrongInput):
    @classmethod
    def setUpClass(cls):
        cls.orbits = EqualArmlengthOrbits(linear_interp_setup=False, dt=600.0, **CPU)

    def test_orbits(self):
        t = np.linspace(1e5, 1e6, 50)
        wrapper = (lambda *x: None, 0.01, 10.0, 0, 1)
        end = self.orbits.t_base[-1]
        self.refused(
            (TypeError, "filename must be a string", lambda: EqualArmlengthOrbits.__mro__[1](5, **CPU)),
            (ValueError, "a float, in metres; got 2500000000", lambda: EqualArmlengthOrbits(armlength=2500000000, **CPU)),
            (ValueError, "t_arr goes from .* only from 0.0 s to",
             lambda: EqualArmlengthOrbits(t_arr=np.array([0.0, end + 1.0]), linear_interp_setup=False, **CPU).t),
            (TypeError, r"got the class EqualArmlengthOrbits, without \(\)",
             lambda: pyResponseTDI(0.1, 100, orbits=EqualArmlengthOrbits, **CPU)),
            (TypeError, "got str", lambda: ResponseWrapper(*wrapper, orbits="orbits.h5", **CPU)),
            (TypeError, "got str", lambda: TDTDIonTheFly(t, t[None], t[None], 0.1, 1, t_input=t, orbits="a", **CPU)),
        )

    def test_an_armlength_that_is_not_that_of_the_file(self):
        """It looks as if it makes the arms longer, and the response does not read it."""
        with self.assertWarnsRegex(UserWarning, "armlength = 5e.09 m, and the arms in equalarm.* are 2.5e.09 m"):
            EqualArmlengthOrbits(armlength=5e9, **CPU)
        for cls in (EqualArmlengthOrbits, ESAOrbits):
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                cls(**CPU)

    def test_projections(self):
        response = pyResponseTDI(0.1, 5000, orbits=self.orbits, **CPU)
        h = np.ones(5000, complex)
        self.refused(
            (ValueError, "t0_shift_to_data = 12.0 s must be less than .* dt = 10.0 s",
             lambda: response.get_projections(h, 1.0, 0.3, t0_shift_to_data=12.0)),
            (ValueError, r"1 waveforms .input_in. and 2 sky positions",
             lambda: response.get_projections(h, [1.0, 2.0], [0.3, 0.4])),
            (ValueError, "got .'float'", lambda: response.check_add_orbit_args(1.0)),
        )

    def test_terms_of_tdi(self):
        good = {"link": 12, "links_for_delay": [21], "sign": 1, "type": "delay"}
        self.assertEqual(TDIConfig([good], **CPU).num_units, 3)
        self.refused(
            (ValueError, "got '3rd generation'", lambda: TDIConfig("3rd generation", **CPU)),
            (ValueError, "no advances", lambda: TDIConfig([{**good, "type": "advance"}], **CPU)),
            (ValueError, "the links are", lambda: TDIConfig([{**good, "link": 11}], **CPU)),
            (ValueError, "the links are", lambda: TDIConfig([good, {**good, "links_for_delay": [14]}], **CPU)),
            (ValueError, "the sign is", lambda: TDIConfig([{**good, "sign": 2}], **CPU)),
            (ValueError, "'links_for_delay' and 'sign'", lambda: TDIConfig([{"link": 12}], **CPU)),
        )

    def test_on_the_fly(self):
        t, ones = np.linspace(1e5, 1e6, 50), np.ones((1, 50))
        kwargs = dict(orbits=self.orbits, **CPU)
        output = TDIOutput(t[None], ones[None], ones[None], ones, fill_splines=False, **CPU)
        self.refused(
            (ValueError, "tdi_config must be .* got int",
             lambda: TDTDIonTheFly(t, ones, ones, 0.1, 1, t_input=t, tdi_config=2, **kwargs)),
            (TypeError, "array of numpy, so phase, t, t_input have to be, too; t is list, t_input is missing",
             lambda: TDTDIonTheFly(list(t), ones, ones, 0.1, 1, **kwargs)),
            (TypeError, "freq is list", lambda: FDTDIonTheFly(t, ones, [1.0], ones, 0.1, 1, t_input=t, **kwargs)),
            (ValueError, "return_spline=True", lambda: output.phase_ref_spl),
            (NotImplementedError, "AET.X, Y, Z. makes A, E and T", lambda: output.Aamp),
        )


class SmallFunctionsTest(WrongInput):
    def test_values(self):
        self.refused(
            (ValueError, "between 0 and 1; got 1.5", lambda: tukey(100, 1.5)),
            (TypeError, "must be a dictionary .* got list", lambda: StochasticContributionContainer([])),
            (ValueError, r"phase_sign must be \+1 or -1; got 2",
             lambda: evolve_galactic_binary(0.0, 1.0, 1e-3, 0.0, 0.0, phase_sign=2)),
        )


if __name__ == "__main__":
    unittest.main()

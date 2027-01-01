"""A misspelt setting of a fit is an error, and the package does not use Eryn's deprecated module."""

import copy
import pickle
import subprocess
import sys

import pytest

from lisatools.globalfit.stock import erebor


@pytest.fixture(scope="module")
def noise_fit():
    return erebor.noise_only_lite(data_mode="synthetic")


@pytest.mark.parametrize("block, wrong, right", [
    ("psd", "ntempss", "ntemps"), ("general", "nwalker", "nwalkers"), ("general", "num_iteration", "num_iterations")])
def test_a_misspelt_setting_of_a_block(noise_fit, block, wrong, right):
    settings = getattr(noise_fit, block)
    with pytest.raises(AttributeError, match=f"has no setting '{wrong}'. Did you mean '{right}'"):
        setattr(settings, wrong, 7)
    assert not hasattr(settings, wrong)


def test_a_name_without_a_neighbour(noise_fit):
    with pytest.raises(AttributeError, match=r"has no setting 'xyzxyz'\. print"):
        noise_fit.psd.xyzxyz = 1


def test_a_setting_on_the_fit_itself(noise_fit):
    with pytest.raises(AttributeError, match="Did you mean 'nwalkers'"):
        noise_fit.nwalker = 8
    with pytest.raises(AttributeError, match=r"Write fit\.general\.plot_iterations"):
        noise_fit.plot_iterations = 10
    with pytest.raises(TypeError, match="Did you mean 'nwalkers'"):
        erebor.noise_only_lite(nwalker=8)


def test_right_names_copies_and_private_names(noise_fit):
    fit = copy.deepcopy(noise_fit)
    fit.psd.ntemps, fit.general.min_freq, fit.nwalkers = 7, 1e-3, 6
    assert (fit.psd.ntemps, fit.general.min_freq, fit.general.nwalkers) == (7, 1e-3, 6)
    fit.psd._note = "names with an underscore are free"
    again = pickle.loads(pickle.dumps(fit.psd))
    assert again.ntemps == 7 and again._note == fit.psd._note


def test_no_deprecated_module_of_eryn():
    code = ("import warnings; warnings.filterwarnings('error', message='.*eryn.prior.*'); "
            "import lisatools.globalfit.stock.erebor, lisatools.globalfit.recipe, lisatools.sampling.prior, sys; "
            "sys.exit('eryn.prior' in sys.modules)")
    subprocess.run([sys.executable, "-c", code], check=True)

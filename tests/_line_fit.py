"""A small, fast fit of a sine wave for tests: blank data, 64 x 32 samples of 5 s."""

import numpy as np
from eryn.priors import UniformDistribution

from lisatools.domains import TDSettings, TDSignal
from lisatools.globalfit.stock import erebor
from tests._orbits import small_orbits

NF, NT, DT = 64, 32, 5.0
T = np.arange(NF * NT) * DT
GRID = TDSettings(N=T.size, dt=DT, t0=0.0, force_backend="cpu")

#: log10 of the amplitude, frequency in mHz. The SNR is 67.
TRUTH = np.array([-21.5, 3.0])
PRIORS = {0: UniformDistribution(-23.0, -20.0), 1: UniformDistribution(2.5, 3.5)}


def line_template(log10_amp, f_mhz):
    phase = 2 * np.pi * f_mhz * 1e-3 * T
    xyz = [10**log10_amp * np.sin(phase + k * 2 * np.pi / 3) for k in range(3)]
    return TDSignal(np.stack(xyz), GRID)


def blank_fit(folder, nwalkers=4, **knobs):
    """``erebor.blank`` on the small grid. The data are zero until :func:`add_to_data`."""
    fit = erebor.blank(nwalkers=nwalkers, ntemps=1, nf=NF, nt=NT, min_freq=2e-3, max_freq=2e-2,
                       file_store_dir=str(folder), make_diagnostic_plots=False, **knobs)
    fit.general.orbits = fit.general.gpu_orbits = small_orbits()
    return fit


def add_to_data(fit, *signals):
    """Add time-domain signals to the data of a built fit."""
    data = fit.general_info.input_data_residual_array
    for signal in signals:
        data.add_signal(signal.transform(data.settings))
    return data


def in_domain(signal, settings):
    """The array of ``signal`` in the domain of the data."""
    return signal.transform(settings).arr


def log_like_by_hand(residual, noise):
    """``-1/2 <r|r>`` of a wavelet array ``(channel, layer, time)``, without lisatools' own sum."""
    return -0.5 * np.einsum("iab,ijab,jab->", residual, noise.invC, residual)

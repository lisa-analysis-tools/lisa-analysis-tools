"""The blocks of tests/test_single_walker_fit.py: a sine wave and white noise, for both packages.

Both models have exact draws, so the same random numbers give the same parameters whichever
package a block is written for.
"""

import numpy as np

from lisatools.diagnostic import inner_product
from lisatools.domains import TDSettings, TDSignal
from lisatools.globalfit.singlewalker import BlockState
from lisatools.sensitivity import SensitivityMatrix

FREQUENCY, PRIOR_WIDTH = 0.004, 10.0
SHAPE, SCALE = 2.0, 1.0         # of the inverse gamma prior of the variance


def sine(frequency, n, dt, t0):
    return np.sin(2 * np.pi * frequency * (t0 + np.arange(n) * dt))


def white(settings, nchannels, variance):
    """White noise: a variance ``variance * dt`` in every wavelet coefficient."""
    xp = settings.xp
    ones = xp.ones(settings.basis_shape_active) * settings.data_dt
    return SensitivityMatrix(settings, xp.eye(nchannels)[..., None, None] * variance * ones)


class Sine:
    """The amplitude of a sine wave, the same in all channels, with a Gaussian prior."""

    role = "signal"

    def __init__(self, name="sine", frequency=FREQUENCY):
        self.name, self.frequency = name, frequency

    def template(self, amplitude, reference):
        s = reference.settings
        wave = amplitude * sine(self.frequency, s.N, s.data_dt, s.t0)
        wave = reference.xp.asarray(np.tile(wave, (len(reference.arr), 1)))
        return TDSignal(wave, TDSettings(s.N, s.data_dt, t0=s.t0, force_backend=s.backend)).transform(s)

    def state_from_parameters(self, parameters, reference):
        amplitude = float(parameters["amplitude"])
        return BlockState({"amplitude": amplitude}, self.template(amplitude, reference))

    def initial_sample(self, residual, noise, *, rng):
        return self.state_from_parameters({"amplitude": rng.normal(0.0, PRIOR_WIDTH)}, residual)

    def sample(self, residual, noise, current, *, rng):
        unit = self.template(1.0, residual)
        precision = PRIOR_WIDTH**-2 + inner_product(unit, unit, psd=noise)
        mean = inner_product(unit, residual, psd=noise) / precision
        return self.state_from_parameters({"amplitude": rng.normal(mean, precision**-0.5)}, residual)


class White:
    """The variance of white noise, with an inverse gamma prior."""

    name, role = "noise", "noise"

    def state_from_parameters(self, parameters, reference):
        variance = float(parameters["variance"])
        return BlockState({"variance": variance}, noise=white(reference.settings, len(reference.arr), variance))

    def initial_sample(self, residual, noise, *, rng):
        return self.state_from_parameters({"variance": SCALE / rng.gamma(SHAPE)}, residual)

    def sample(self, residual, noise, current, *, rng):
        power = float((residual.arr**2).sum()) / residual.settings.data_dt
        scale = SCALE + 0.5 * power
        return self.state_from_parameters(
            {"variance": scale / rng.gamma(SHAPE + 0.5 * residual.arr.size)}, residual)


def make_data(nchannels=1, n=4096, dt=10.0, amplitude=0.5, variance=0.49, seed=3):
    """Time series of the two models together."""
    noise = np.random.default_rng(seed).normal(0.0, variance**0.5, (nchannels, n))
    return amplitude * sine(FREQUENCY, n, dt, 0.0) + noise


# ---- the same two models for enchilada ----------------------------------------


class TheirSine:
    """``Sine`` for enchilada. It works in the domain that it is registered for."""

    role = "signal"

    def __init__(self, name="sine", frequency=FREQUENCY):
        self.name, self.frequency = name, frequency

    def _template(self, amplitude, data):
        import enchilada

        wave = amplitude * sine(self.frequency, data.N, data.dt, data.t0)
        time = enchilada.L1Data(
            {ch: wave.copy() for ch in data.channel_names}, sample_rate_hz=data.fs, start_time_gps=data.t0,
            tdi_generation=data.tdi_generation, physical_observable=data.physical_observable)
        rows = None if data.wdm_grid is None else data.wdm_grid.num_frequency_divisions
        return enchilada.transform(time, data.data_domain, num_frequency_divisions=rows).channel_data

    @staticmethod
    def _product(a, b, data, covariance):
        weights = 1.0
        if data.data_domain == "frequency":
            weights = np.full(data.N // 2 + 1, 2.0)
            weights[[0, -1]] = 1.0
        return sum(float(np.sum(weights * (np.conj(a[ch]) * b[ch]).real / covariance.pair(ch, ch).real))
                   for ch in data.channel_names)

    def state_from_parameters(self, parameters, reference_data):
        amplitude = float(parameters["amplitude"])
        return reference_data.block_state(
            self._template(amplitude, reference_data), parameters={"amplitude": amplitude})

    def initial_sample(self, conditional_residual, covariance, *, rng):
        return self.state_from_parameters({"amplitude": rng.normal(0.0, PRIOR_WIDTH)}, conditional_residual)

    def sample(self, conditional_residual, covariance, current_block_state, *, rng):
        unit, data = self._template(1.0, conditional_residual), conditional_residual
        precision = PRIOR_WIDTH**-2 + self._product(unit, unit, data, covariance)
        mean = self._product(unit, data.channel_data, data, covariance) / precision
        return self.state_from_parameters({"amplitude": rng.normal(mean, precision**-0.5)}, data)


class TheirWhite:
    """``White`` for enchilada, on the time grid."""

    name, role = "noise", "noise"

    def state_from_parameters(self, parameters, reference_data):
        import enchilada

        variance = float(parameters["variance"])
        return enchilada.BlockState(
            covariance=enchilada.Covariance.like(
                reference_data, {ch: np.full(reference_data.N, variance) for ch in reference_data.channel_names}),
            parameters={"variance": variance})

    def initial_sample(self, conditional_residual, covariance, *, rng):
        return self.state_from_parameters({"variance": SCALE / rng.gamma(SHAPE)}, conditional_residual)

    def sample(self, conditional_residual, covariance, current_block_state, *, rng):
        values = conditional_residual.channel_data.values()
        scale = SCALE + 0.5 * sum(float(v @ v) for v in values)
        shape = SHAPE + 0.5 * sum(v.size for v in values)
        return self.state_from_parameters({"variance": scale / rng.gamma(shape)}, conditional_residual)

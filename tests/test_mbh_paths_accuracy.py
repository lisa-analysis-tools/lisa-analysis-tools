"""The two ways to compute the TDI signal of a massive black hole binary, against an exact one.

A, the default: h+ and hx on a grid in time, then the response in the time domain.
B, ``USE_TDIONFLY=1``: amplitude and phase of each mode at few points, then the response.

The exact signal has no grid: phentax gives h+ and hx at each of the delayed times that X, Y, Z of
second generation need, and the orbits are splines through the file. Then a low-pass filter takes
away what the signal has above half the sampling frequency, as it does for the data of an
instrument. Without the filter this part is folded into the band of the analysis.

The errors are weighted with the noise and given as the loss in log-likelihood at the true
parameters, for a signal-to-noise ratio of 1000. The page "Validation" of the documentation has more
sources.
"""

import functools
import importlib.util
import unittest

import numpy as np
from scipy.interpolate import CubicSpline

C_SI = 299792458.0
HOUR = 3600.0
T0 = 1.0e7                 # start of the data [s], inside the orbit file
DT, HOURS = 5.0, 44        # the sampling of the ready-made synthetic fits, and pixels of one hour
N = int(HOURS * HOUR / DT)
FINE = 16                  # the filter starts from samples that are so many times denser
SPAN = 2.5 * 86400.0       # the signals start this long before the merger


def _there(*names):
    return all(importlib.util.find_spec(name) is not None for name in names)


# ------------------------------------------------------------ the exact signal
def _terms(channel):
    """(sign, links of the delays, link) of X (0), Y (1), Z (2), second generation.

    X = [1 - D12 D21 - D12 D21 D13 D31 + D13 D31 D12 D21 D12 D21] (y13 + D13 y31)
      - [1 - D13 D31 - D13 D31 D12 D21 + D12 D21 D13 D31 D13 D31] (y12 + D12 y21)
    """
    def turn(link):
        return 10 * ((link // 10 - 1 + channel) % 3 + 1) + (link % 10 - 1 + channel) % 3 + 1

    for sign, a, b, one, two in ((+1, [12, 21], [13, 31], 13, 31), (-1, [13, 31], [12, 21], 12, 21)):
        for s, delays in ((+1, []), (-1, a), (-1, a + b), (+1, b + a + a)):
            yield sign * s, [turn(x) for x in delays], turn(one)
            yield sign * s, [turn(x) for x in delays + [one]], turn(two)


@functools.lru_cache(maxsize=None)
def _phentax():
    from lisatools.jax.configure import configure_jax

    jax = configure_jax()
    from phentax.waveform import IMRPhenomTHM

    wave = IMRPhenomTHM(higher_modes=[21, 33, 44], include_negative_modes=True, t_low_fit=True,
                        coarse_grain=False, atol=1e-12, rtol=1e-12, T=1000.0)
    one = jax.vmap(wave._compute_strain_single)
    return jax, wave, jax.jit(lambda t, ok, p, *rest: one(t, ok, p, *rest, p.inclination, p.phi_ref))


class _Exact:
    """X, Y, Z without any interpolation of the signal. Times count from the merger."""

    BLOCK = 2 ** 13

    def __init__(self, row, orbits):
        jax, wave, self.model = _phentax()
        self.row = row
        t = orbits.t_base - T0 - row[10]
        x, ltt = orbits.x_base, orbits.ltt_base
        self.pos = {sc: CubicSpline(t, x[:, sc - 1]) for sc in (1, 2, 3)}
        self.ltt = {link: CubicSpline(t, ltt[:, i]) for i, link in enumerate(orbits.LINKS)}
        p, _, _, amp, phase = wave.initial_processing(
            *[jax.numpy.atleast_1d(v) for v in row[:8]], delta_t=10.0, t_min=-SPAN, t_ref=-row[10], f_min=7e-5)
        self.source = (p, amp, phase)
        self.mass = float(p.M_sec[0])                 # total mass in seconds

    def strain(self, t):
        ok = (t >= -SPAN) & (t <= 500.0 * self.mass)
        h = np.where(ok, np.asarray(self.model((t / self.mass)[None], ok[None], *self.source))[0], 0.0)
        c, s = np.cos(2 * self.row[7]), np.sin(2 * self.row[7])
        return h.real * c + h.imag * s, h.real * s - h.imag * c

    def _block(self, t):
        lon, lat = self.row[8:10]
        k = -np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])
        u = np.array([np.sin(lon), -np.cos(lon), 0.0])
        v = np.array([-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)])
        times, weights = [], []
        for channel in range(3):
            for sign, delays, link in _terms(channel):
                rec = t - sum((self.ltt[d](t) for d in delays), np.zeros_like(t))
                em = rec - self.ltt[link](rec)
                x_rec, x_em = self.pos[link // 10](rec), self.pos[link % 10](em)
                n = (x_rec - x_em) / np.linalg.norm(x_rec - x_em, axis=1)[:, None]
                un, vn, scale = n @ u, n @ v, sign / (1.0 - n @ k)
                times += [em - x_em @ k / C_SI, rec - x_rec @ k / C_SI]
                weights.append((0.5 * (un ** 2 - vn ** 2) * scale, un * vn * scale))
        plus, cross = (a.reshape(48, 2, t.size) for a in self.strain(np.concatenate(times)))
        out = np.zeros((3, t.size))
        for i, (wp, wc) in enumerate(weights):
            out[i // 16] += wp * (plus[i, 0] - plus[i, 1]) + wc * (cross[i, 0] - cross[i, 1])
        return out

    def __call__(self, t):
        """X, Y, Z at the times ``t`` [s after the start of the data]."""
        t = t - self.row[10]
        whole = np.concatenate([t, t[-1] + np.arange(1, -t.size % self.BLOCK + 1)])   # one shape for JAX
        return np.concatenate([self._block(x) for x in whole.reshape(-1, self.BLOCK)], axis=1)[:, :t.size]


# ------------------------------------------------------------ data, noise, filter
@functools.lru_cache(maxsize=None)
def _data():
    from lisatools.detector import EqualArmlengthOrbits
    from lisatools.domains import TDSettings, WDMSettings
    from lisatools.sensitivity import XYZ2SensitivityMatrix

    # The first pixels are left out, as in the fits: path A has no signal in the first 15000 s.
    wdm = WDMSettings(int(HOUR / DT), HOURS, DT, min_freq=2.5e-4, max_freq=2.5e-2, min_time=16 * HOUR,
                      max_time=(HOURS - 11) * HOUR, force_backend="cpu")
    return (EqualArmlengthOrbits(force_backend="cpu"), TDSettings(N, DT, t0=T0, force_backend="cpu"),
            XYZ2SensitivityMatrix(wdm, model="scirdv1"))


def _loss(h, exact):
    """Loss in log-likelihood at the true parameters, scaled to a signal-to-noise ratio of 1000."""
    from lisatools.diagnostic import inner_product
    from lisatools.domains import TDSignal

    _, td, noise = _data()
    error, signal = (TDSignal(x, td).transform(noise.basis_settings) for x in (h - exact, exact))
    return 0.5e6 * inner_product(error, error, psd=noise) / inner_product(signal, signal, psd=noise)


def _near_merger(row):
    """First sample and number of samples of the four hours that are filtered, and dense times in them."""
    n = int(4 * HOUR / DT)
    first = int(row[10] / DT) - 3 * n // 4
    return first, n, first * DT + np.arange(n * FINE) * DT / FINE


def _filter(sampled, dense, row):
    """The samples of a signal after a low-pass filter below half the sampling frequency."""
    first, n, _ = _near_merger(row)
    x = np.arange(n * FINE) / (n * FINE)
    h = dense * np.sin(0.5 * np.pi * np.clip(np.minimum(x, 1 - x) / 0.1, 0, 1)) ** 2
    f = np.arange(n // 2 + 1) / (n // 2)
    keep = np.cos(0.5 * np.pi * np.clip((f - 0.5) / 0.45, 0, 1)) ** 2
    out = sampled.copy()
    out[:, first:first + n] += np.fft.irfft(np.fft.rfft(h)[:, :n // 2 + 1] * keep, n=n) / FINE - h[:, ::FINE]
    return out


def _exact(row):
    exact = _Exact(row, _data()[0])
    return _filter(exact(np.arange(N) * DT), exact(_near_merger(row)[2]), row)


# ------------------------------------------------------------ the two paths
def _path_a(row):
    from lisatools.domains import place_td_signal_on_grid
    from lisatools.globalfit.stock.erebor.wrappers import get_mbh_phenom_wave_gen

    orbits, td, _ = _data()
    gen = get_mbh_phenom_wave_gen(
        data_td_settings=td, waveform_t0=T0, dt=DT, orbits=orbits, waveform_duration=SPAN)
    times, channels = gen.compute_tdi_channels(*[float(v) for v in row])
    return np.asarray(place_td_signal_on_grid(np.asarray(channels), td, times=np.asarray(times)).arr)


def _path_b(row, t):
    from lisatools.globalfit.stock.erebor.wrappers import get_mbh_tdionfly_gen
    from lisatools.response.tdiconfig import TDIConfig

    gen = get_mbh_tdionfly_gen(dt=DT, t_start=T0, dur_s=SPAN, orbits=_data()[0],
                               tdi_config=TDIConfig("2nd generation", force_backend="cpu"))
    m1, m2, s1, s2, dist, phi, inc, psi, lon, lat, merger = [float(v) for v in row]
    return np.asarray(gen(m1, m2, s1, s2, dist, phi, inc, lon, lat, psi, merger,
                          upsample_t_arr=T0 + t, combine=True))


def _row(m1, m2):
    """A binary behind the Sun: the merger reaches LISA some 480 s after the barycentre of the solar system."""
    orbits, merger = _data()[0], 25.3 * HOUR + 1.234
    lisa = np.mean([CubicSpline(orbits.t_base, orbits.x_base[:, i])(T0 + merger) for i in range(3)], axis=0)
    longitude = np.arctan2(lisa[1], lisa[0]) + np.pi
    # m1, m2, s1, s2, distance [Mpc], phase, inclination, psi, longitude, latitude, merger [s]
    return np.array([m1, m2, 0.5, 0.3, 1.0e4, 1.0, np.pi / 3, 0.5, longitude, 0.3, merger])


@unittest.skipUnless(_there("jax", "phentax"), "needs jax and phentax")
class MBHPathsAccuracyTest(unittest.TestCase):
    """1.5e6 solar masses, as in the ready-made synthetic fits; in the last test 1.5e5."""

    @classmethod
    def setUpClass(cls):
        cls.row = _row(1.0e6, 5.0e5)
        cls.exact = _exact(cls.row)

    def test_path_a(self):
        loss = _loss(_path_a(self.row), self.exact)
        print(f"A: loss in ln L at SNR 1000: {loss:.1e}")
        self.assertLess(loss, 1e-3)

    @unittest.skipUnless(_there("bbhx"), "needs bbhx")
    def test_path_b(self):
        """The signal of B is right here. What it loses, it loses because it samples without a filter."""
        h = _path_b(self.row, np.concatenate([np.arange(N) * DT, _near_merger(self.row)[2]]))
        as_it_is, filtered = _loss(h[:, :N], self.exact), _loss(_filter(h[:, :N], h[:, N:], self.row), self.exact)
        print(f"B: loss in ln L at SNR 1000: {as_it_is:.1e}, with a low-pass filter {filtered:.1e}")
        self.assertLess(filtered, 1e-3)
        self.assertLess(as_it_is, 20.0)

    def test_path_a_has_the_merger_of_a_light_binary(self):
        """The waveform ends 370 s after the merger at the barycentre, before LISA has seen the merger."""
        row = _row(1.0e5, 5.0e4)
        loss = _loss(_path_a(row), _exact(row))
        print(f"A, 1.5e5 solar masses: loss in ln L at SNR 1000: {loss:.1e}")
        self.assertLess(loss, 100.0)


if __name__ == "__main__":
    unittest.main()

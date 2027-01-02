"""The two ways to compute the TDI signal of a massive black hole binary, against an exact one.

A, the default: h+ and hx on a grid in time, then the response in the time domain.
B, ``USE_TDIONFLY=1``: amplitude and phase of each mode at few points, then the response.

The exact signal has no grid: phentax gives h+ and hx at each of the delayed times that X, Y, Z of
second generation need, and the orbits are splines through the file. It is compared in two ways.
*Sampled*: its values at the times of the data. *Filtered*: the same after a low-pass filter, as the
data of an instrument are. The difference is what the signal has above half the sampling frequency,
which a plain sampling folds into the band of the analysis.

The errors are weighted with the noise and given as the loss in log-likelihood at the true
parameters, for a signal-to-noise ratio of 1000. The measurement with more sources, masses and
settings is described on the page "Validation" of the documentation.
"""

import importlib.util
import unittest

import numpy as np
from scipy.interpolate import CubicSpline

C_SI = 299792458.0
T0 = 1.0e7        # start of the data [s], inside the orbit file
HOUR = 3600.0


def _there(*names):
    return all(importlib.util.find_spec(name) is not None for name in names)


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


class _Exact:
    """X, Y, Z without any interpolation of the signal. Times count from the merger."""

    BLOCK = 2 ** 13

    def __init__(self, row, orbits, duration):
        from lisatools.jax.configure import configure_jax

        jax = configure_jax()
        from phentax.waveform import IMRPhenomTHM

        self.row, self.duration = row, duration
        t = orbits.t_base - T0 - row[10]
        x, ltt = orbits.x_base, orbits.ltt_base
        self.pos = {sc: CubicSpline(t, x[:, sc - 1]) for sc in (1, 2, 3)}
        self.ltt = {link: CubicSpline(t, ltt[:, i]) for i, link in enumerate(orbits.LINKS)}
        wf = IMRPhenomTHM(higher_modes=[21, 33, 44], include_negative_modes=True, t_low_fit=True,
                          coarse_grain=False, atol=1e-12, rtol=1e-12, T=1000.0)
        p, _, _, amp, phase = wf.initial_processing(
            *[jax.numpy.atleast_1d(v) for v in row[:8]], delta_t=10.0, t_min=-duration,
            t_ref=-row[10], f_min=7e-5)
        self.mass = float(p.M_sec[0])                 # total mass in seconds
        one = jax.vmap(wf._compute_strain_single)
        self.model = jax.jit(lambda t, ok: one(t, ok, p, amp, phase, p.inclination, p.phi_ref))

    def strain(self, t):
        ok = (t >= -self.duration) & (t <= 500.0 * self.mass)
        h = np.where(ok, np.asarray(self.model((t / self.mass)[None], ok[None]))[0], 0.0)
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
        whole = np.concatenate([t, t[-1] + np.arange(1, -t.size % self.BLOCK + 1)])   # JAX compiles once
        return np.concatenate([self._block(x) for x in whole.reshape(-1, self.BLOCK)], axis=1)[:, :t.size]


def _filtered_minus_sampled(h, fine):
    """What a low-pass filter below half the sampling frequency changes; ``h`` is ``fine`` times denser."""
    n = h.shape[-1] // fine
    x = np.arange(h.shape[-1]) / h.shape[-1]
    h = h * np.sin(0.5 * np.pi * np.clip(np.minimum(x, 1 - x) / 0.1, 0, 1)) ** 2
    f = np.arange(n // 2 + 1) / (n // 2)
    keep = np.cos(0.5 * np.pi * np.clip((f - 0.5) / 0.45, 0, 1)) ** 2
    return np.fft.irfft(np.fft.rfft(h)[:, :n // 2 + 1] * keep, n=n) / fine - h[:, ::fine]


class _Case:
    """One binary in short data, with the pixels and the band of the ready-made fits."""

    def __init__(self, row, dt, hours):
        from lisatools.detector import EqualArmlengthOrbits
        from lisatools.domains import TDSettings, WDMSettings
        from lisatools.sensitivity import XYZ2SensitivityMatrix

        self.row, self.dt = np.array(row, dtype=float), dt
        self.orbits = EqualArmlengthOrbits(force_backend="cpu")
        Nf = int(HOUR / dt)
        self.N = Nf * hours
        self.t = np.arange(self.N) * dt
        # A leaves out the first 15000 s of the data, as the fits do with their first 20 pixels
        self.wdm = WDMSettings(Nf, hours, dt, min_freq=2.5e-4, max_freq=2.5e-2, min_time=10 * HOUR,
                               force_backend="cpu")
        self.td = TDSettings(self.N, dt, t0=T0, force_backend="cpu")
        self.noise = XYZ2SensitivityMatrix(self.wdm, model="scirdv1")
        self.duration = self.N * dt + 0.5 * 86400.0

        exact = _Exact(self.row, self.orbits, self.duration)
        self.sampled = exact(self.t)
        n, fine = int(4 * HOUR / dt), 16
        i0 = int(self.row[10] / dt) - 3 * n // 4
        self.filtered = self.sampled.copy()
        self.filtered[:, i0:i0 + n] += _filtered_minus_sampled(
            exact(self.t[i0] + np.arange(n * fine) * dt / fine), fine)

    def pixels(self, h):
        from lisatools.domains import TDSignal

        return TDSignal(h, self.td).transform(self.wdm)

    def loss(self, h, exact):
        """Loss in log-likelihood at the true parameters, scaled to a signal-to-noise ratio of 1000."""
        from lisatools.diagnostic import inner_product

        error, signal = self.pixels(h - exact), self.pixels(exact)
        return 0.5e6 * inner_product(error, error, psd=self.noise) / inner_product(signal, signal, psd=self.noise)

    def path_a(self):
        from lisatools.domains import place_td_signal_on_grid
        from lisatools.globalfit.stock.erebor.wrappers import get_mbh_phenom_wave_gen

        gen = get_mbh_phenom_wave_gen(
            data_td_settings=self.td, waveform_t0=T0, dt=self.dt, orbits=self.orbits,
            waveform_duration=self.duration)
        times, channels = gen.compute_tdi_channels(*[float(v) for v in self.row])
        return np.asarray(place_td_signal_on_grid(np.asarray(channels), self.td, times=np.asarray(times)).arr)

    def path_b(self):
        from lisatools.globalfit.stock.erebor.wrappers import get_mbh_tdionfly_gen
        from lisatools.response.tdiconfig import TDIConfig

        gen = get_mbh_tdionfly_gen(
            dt=self.dt, t_start=T0, dur_s=self.duration, orbits=self.orbits,
            tdi_config=TDIConfig("2nd generation", force_backend="cpu"))
        m1, m2, s1, s2, dist, phi, inc, psi, lon, lat, t = [float(v) for v in self.row]
        return np.asarray(gen(m1, m2, s1, s2, dist, phi, inc, lon, lat, psi, t,
                              upsample_t_arr=T0 + self.t, combine=True))


@unittest.skipUnless(_there("jax", "phentax"), "needs jax and phentax")
class MBHPathsAccuracyTest(unittest.TestCase):
    """1.5e6 solar masses, the binary of the ready-made synthetic fits, a sample every 5 s."""

    @classmethod
    def setUpClass(cls):
        # m1, m2, s1, s2, distance [Mpc], phase, inclination, psi, longitude, latitude, merger [s]
        cls.case = _Case([1.0e6, 5.0e5, 0.5, 0.3, 1.0e4, 1.0, np.pi / 3, 0.5, 1.5, 0.3, 26.3 * HOUR],
                         dt=5.0, hours=36)

    def test_path_a_agrees_with_the_filtered_signal(self):
        loss = self.case.loss(self.case.path_a(), self.case.filtered)
        print(f"A against the filtered signal: loss in ln L at SNR 1000: {loss:.2e}")
        self.assertLess(loss, 2e-3)

    @unittest.skipUnless(_there("bbhx"), "needs bbhx")
    def test_path_b_agrees_with_the_samples_of_the_unfiltered_signal(self):
        b = self.case.path_b()
        sampled = self.case.loss(b, self.case.sampled)
        filtered = self.case.loss(b, self.case.filtered)
        print(f"B against the samples: {sampled:.2e}; against the filtered signal: {filtered:.2e}")
        self.assertLess(sampled, 0.1)
        # The known limit of B: it takes the samples without a low-pass filter. If this fails
        # because B has become better, change the page "Validation".
        self.assertLess(filtered, 10.0)
        self.assertGreater(filtered, 0.1)


@unittest.skipUnless(_there("jax", "phentax"), "needs jax and phentax")
class LightBinaryThatArrivesLateTest(unittest.TestCase):
    """1e5 solar masses, with the Sun between the binary and LISA.

    The merger reaches LISA some 480 s after the barycentre, but the waveform ends 250 s after the merger.
    """

    def test_path_a_has_the_merger(self):
        from lisatools.detector import EqualArmlengthOrbits

        merger = 17.3 * HOUR
        orbits = EqualArmlengthOrbits(force_backend="cpu")
        x = np.mean([CubicSpline(orbits.t_base, orbits.x_base[:, i])(T0 + merger) for i in range(3)], axis=0)
        behind = np.arctan2(x[1], x[0]) + np.pi
        case = _Case([6.0e4, 4.0e4, 0.3, 0.2, 1.0e4, 0.3, 0.9, 0.4, behind, 0.25, merger], dt=2.5, hours=24)
        loss = case.loss(case.path_a(), case.filtered)
        print(f"A, 1e5 solar masses, late: loss in ln L at SNR 1000: {loss:.2e}")
        self.assertLess(loss, 1e3)


if __name__ == "__main__":
    unittest.main()

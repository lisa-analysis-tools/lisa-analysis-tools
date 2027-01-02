"""How accurate are the two ways to compute the TDI signal of a massive black hole binary?

Path A (the default): h+ and hx on a dense grid in time, then the response in the time domain.
Path B (USE_TDIONFLY=1): amplitude and phase of each mode at few points, then the response.

The reference has no grid at all: phentax gives h+ and hx exactly at the delayed times that the
second-generation X, Y, Z need. The orbits are cubic splines through the file, made with scipy.
Nothing of the two responses is used for it.

Run one source:  python mbh_accuracy.py --source 1e6 --orbits esa --out 1e6_esa.json
"""
import argparse
import json
import time
from types import SimpleNamespace

import numpy as np
from scipy.interpolate import CubicSpline, make_interp_spline

DAY = 86400.0
C_SI = 299792458.0
MODES = (21, 33, 44)
T0 = 1.0e7                      # start of the data, well inside the orbit tables
MARGIN = 6 * DAY                # the reference starts this long before the data, or earlier
NAMES = ["lnM", "q", "s1", "s2", "lnD", "phi_ref", "cos_inc", "psi", "lon", "sin_lat", "t_merge"]

# total mass (detector frame, Msun), mass ratio, spins, distance (Gpc), phase, inclination,
# polarization, longitude relative to LISA at the merger, latitude, merger (day of 90 days of data)
SOURCES = {
    "1e5early": (1.0e5, 1.5, 0.30, 0.20, 10.0, 0.3, 0.9, 0.4, 0.0, 0.25, 45.3),
    "1e5late": (1.0e5, 1.5, 0.30, 0.20, 10.0, 0.3, 0.9, 0.4, np.pi, 0.25, 45.3),
    "3e5early": (3.0e5, 3.0, -0.20, 0.40, 15.0, 2.1, 0.6, 1.1, 0.3, -0.40, 45.3),
    "3e5late": (3.0e5, 3.0, -0.20, 0.40, 15.0, 2.1, 0.6, 1.1, np.pi + 0.3, -0.40, 45.3),
    "1e6": (1.0e6, 2.0, 0.60, 0.10, 20.0, 4.0, 1.2, 2.0, 1.9, 0.90, 88.4),     # near the end
    "1p5e6": (1.5e6, 2.0, 0.50, 0.30, 10.0, 1.0, np.pi / 3, 0.5, 4.2, 0.30, 45.3),
    "3e6": (3.0e6, 5.0, 0.95, 0.90, 20.0, 5.5, 2.3, 0.2, 2.8, -1.00, 45.3),    # high spins
    "1e7": (1.0e7, 8.0, 0.40, -0.30, 20.0, 0.9, 0.5, 2.7, 5.4, 0.10, 45.3),
}


def log(*args):
    print(f"[{time.strftime('%H:%M:%S')}]", *args, flush=True)


# ---------------------------------------------------------------- the reference
class Tables:
    """Positions and light travel times: cubic splines through the rows of the orbit file.

    Times count from ``zero``. Near it, 1e-16 of a time is nothing; of 1e7 seconds it is 2e-9 s.
    ``step``: read the splines every ``step`` seconds and go straight in between, as the library
    does with 50 s.
    """

    LINKS = [12, 23, 31, 13, 32, 21]

    def __init__(self, orbits, zero, step=None):
        t = orbits.t_base - zero
        x, ltt = orbits.x_base, orbits.ltt_base
        if step is not None:
            first = np.ceil((-1.2e7 - t[0]) / step) * step + t[0]
            fine = np.arange(max(first, t[0]), 1.8e7, step)
            x = CubicSpline(t, x)(fine)
            ltt = CubicSpline(t, ltt)(fine)
            self._pos = {sc: make_interp_spline(fine, x[:, sc - 1], k=1) for sc in (1, 2, 3)}
            self._ltt = make_interp_spline(fine, ltt, k=1)
            self._one = {link: make_interp_spline(fine, ltt[:, i], k=1) for i, link in enumerate(self.LINKS)}
            return
        self._pos = {sc: CubicSpline(t, x[:, sc - 1]) for sc in (1, 2, 3)}
        self._ltt = CubicSpline(t, ltt)
        self._one = {link: CubicSpline(t, ltt[:, i]) for i, link in enumerate(self.LINKS)}

    def pos(self, sc, t):
        return self._pos[sc](t)

    def ltt(self, link, t):
        return self._one[link](t)

    def all_ltt(self, t):
        y = self._ltt(t)
        return {link: y[:, i] for i, link in enumerate(self.LINKS)}

    def longitude(self, t):
        x = np.mean([self.pos(sc, t) for sc in (1, 2, 3)], axis=0)
        return float(np.arctan2(x[1], x[0]))


def michelson_terms(channel):
    """(sign, delays, link) of second-generation X (0), Y (1) or Z (2).

    X = [1 - D12 D21 - D12 D21 D13 D31 + D13 D31 D12 D21 D12 D21] (y13 + D13 y31)
      - [1 - D13 D31 - D13 D31 D12 D21 + D12 D21 D13 D31 D13 D31] (y12 + D12 y21)
    """
    def turn(link):
        a, b = (int(c) for c in str(link))
        return 10 * ((a - 1 + channel) % 3 + 1) + (b - 1 + channel) % 3 + 1

    a, b = [12, 21], [13, 31]
    out = []
    for sign, outer, inner, one, two in ((+1, a, b, 13, 31), (-1, b, a, 12, 21)):
        for s, delays in ((+1, []), (-1, outer), (-1, outer + inner), (+1, inner + outer + outer)):
            out.append((sign * s, [turn(x) for x in delays], turn(one)))
            out.append((sign * s, [turn(x) for x in delays + [one]], turn(two)))
    return out


class Reference:
    """X, Y, Z without any interpolation of the signal."""

    BLOCK = 2 ** 14

    def __init__(self, row, tables, duration, nested=False, epoch=0.0):
        """``tables``: with the merger as their zero of time. ``epoch``: where phi_ref holds, s after T0."""
        self.row, self.tables, self.nested = np.asarray(row, dtype=float), tables, nested
        self.epoch = epoch
        self.duration = float(duration)
        self._setup()

    def _setup(self):
        from lisatools.jax.configure import configure_jax

        jax = configure_jax()
        from phentax.waveform import IMRPhenomTHM

        wf = IMRPhenomTHM(higher_modes=list(MODES), include_negative_modes=True, t_low_fit=True,
                          coarse_grain=False, atol=1e-12, rtol=1e-12, T=1000.0)
        m1, m2, s1, s2, dist, phi, inc, psi = self.row[:8]
        p, _, _, amp, phase = wf.initial_processing(
            *[jax.numpy.atleast_1d(v) for v in (m1, m2, s1, s2, dist, phi, inc, psi)],
            delta_t=10.0, t_min=-self.duration, t_ref=self.epoch - self.row[10], f_min=7e-5)
        self.M_sec = float(p.M_sec[0])
        one = jax.vmap(wf._compute_strain_single)
        self._model = jax.jit(lambda t, ok: one(t, ok, p, amp, phase, p.inclination, p.phi_ref))

    def strain(self, tau):
        """h+ and hx at the times ``tau`` (s, 0 is the merger), turned by the polarization angle."""
        x = tau / self.M_sec
        ok = (tau >= -self.duration) & (x <= 500.0)
        h = np.asarray(self._model(x[None], ok[None]))[0]
        h = np.where(ok, h, 0.0)
        plus, cross = h.real, -h.imag
        c, s = np.cos(2 * self.row[7]), np.sin(2 * self.row[7])
        return plus * c - cross * s, plus * s + cross * c

    def _block(self, t):
        lon, lat = self.row[8:10]
        k = -np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])
        u = np.array([np.sin(lon), -np.cos(lon), 0.0])
        v = np.array([-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)])
        now = self.tables.all_ltt(t)
        tau, weights = [], []
        for channel in range(3):
            for sign, delays, link in michelson_terms(channel):
                t_rec = t
                for d in delays:
                    t_rec = t_rec - (self.tables.ltt(d, t_rec) if self.nested else now[d])
                t_em = t_rec - self.tables.ltt(link, t_rec)
                x_rec = self.tables.pos(link // 10, t_rec)
                x_em = self.tables.pos(link % 10, t_em)
                n = x_rec - x_em
                n /= np.sqrt(np.sum(n * n, axis=1))[:, None]
                scale = sign / (1.0 - n @ k)
                un, vn = n @ u, n @ v
                tau += [t_em - x_em @ k / C_SI, t_rec - x_rec @ k / C_SI]
                weights.append((0.5 * (un ** 2 - vn ** 2) * scale, un * vn * scale))
        plus, cross = (a.reshape(48, 2, t.size) for a in self.strain(np.concatenate(tau)))
        out = np.zeros((3, t.size))
        for i, (wp, wc) in enumerate(weights):
            out[i // 16] += wp * (plus[i, 0] - plus[i, 1]) + wc * (cross[i, 0] - cross[i, 1])
        return out

    def __call__(self, t):
        """X, Y, Z at the times ``t``, in seconds after T0."""
        t = np.asarray(t, dtype=float) - self.row[10]
        out = np.zeros((3, t.size))
        for lo in range(0, t.size, self.BLOCK):
            part = t[lo:lo + self.BLOCK]
            if part[0] > 500.0 * self.M_sec + 700.0:
                break
            full = part if part.size == self.BLOCK else np.concatenate(
                [part, part[-1] + np.arange(1, self.BLOCK - part.size + 1)])
            out[:, lo:lo + self.BLOCK] = self._block(full)[:, :part.size]
        return out


# ---------------------------------------------------------------- data grid and noise
class Grid:
    """The grid of the ready-made fits: pixels of one hour, 0.25 to 25 mHz, 20 pixels cut at each end."""

    def __init__(self, dt, days, orbits, tables, merger, kind):
        from lisatools.detector import scirdv1
        from lisatools.domains import TDSettings, WDMSettings
        from lisatools.sensitivity import (CompositeSensitivityMatrix, UnequalArmInstrumentNoise,
                                           XYZ2SensitivityMatrix)

        self.dt, self.Nf, self.Nt = float(dt), int(round(3600 / dt)), int(round(days * 24))
        self.N, self.orbits = self.Nf * self.Nt, orbits
        self.Tobs = self.N * self.dt
        self.wdm = WDMSettings(self.Nf, self.Nt, self.dt, min_freq=2.5e-4, max_freq=2.5e-2,
                               min_time=20 * 3600.0, max_time=(self.Nt - 20) * 3600.0,
                               force_backend="cpu")
        self.td = TDSettings(self.N, self.dt, t0=T0, force_backend="cpu")
        self.t = np.arange(self.N) * self.dt           # s after T0
        if kind == "equal":
            self.noise = XYZ2SensitivityMatrix(self.wdm, model="scirdv1")
        else:
            days = np.linspace(0, self.Tobs, 50) - merger
            ltts = np.array([tables.ltt(link, days).mean() for link in Tables.LINKS])
            self.noise = CompositeSensitivityMatrix(
                self.wdm, [UnequalArmInstrumentNoise(ltts=ltts, model=scirdv1)])
        inv = np.moveaxis(np.real(np.asarray(self.noise.invC)), (0, 1), (-2, -1))
        self.root = np.linalg.cholesky(inv) * np.sqrt(4 * self.wdm.differential_component)
        self.times = (np.arange(self.wdm.Nt_active) + self.wdm.ind_min_t) * 3600.0   # s after T0
        self.freqs = (np.arange(self.wdm.Nf_active) + self.wdm.ind_min_f) * self.wdm.layer_df

    def pixels(self, td):
        from lisatools.domains import TDSignal

        return np.asarray(TDSignal(np.asarray(td), self.td).transform(self.wdm).arr)

    def white(self, pixels):
        """Divide by the noise: afterwards <a|b> is the plain sum of a * b."""
        return np.einsum("ftji,jft->ift", self.root, pixels)


class Path:
    """Both paths, made by the functions that the fits call."""

    def __init__(self, grid, epoch=T0, **mbh_settings):
        from lisatools.globalfit.stock import erebor
        from lisatools.globalfit.stock.erebor import source_runtime as sr

        self.grid, self.sr = grid, sr
        fit = erebor.all_sources()
        fit.general.data_mode = "synthetic"
        for name, value in mbh_settings.items():
            setattr(fit.mbh, name, value)
        self.mbh = fit.mbh
        self.cfg = sr.source_signal_cfg(fit.general, fit.mbh, fit.sobbh, fit.emri,
                                        domain_settings=grid.wdm)
        self.cfg["mbh_waveform_t0"] = float(epoch)
        self.epoch = float(epoch)
        self.info = SimpleNamespace(
            gpus=None, gpu_orbits=None, orbits=grid.orbits, force_backend="cpu", dt=grid.dt,
            Tobs=grid.Tobs, data_t0=T0, data_td_settings=grid.td, domain_settings=grid.wdm,
            window_alpha=0.0)

    def settings(self):
        keep = ("mbh_likelihood", "mbh_window_decimate", "mbh_waveform_duration", "mbh_phenom_kwargs")
        out = {k: self.cfg[k] for k in keep}
        out["decimation"] = self.sr._mbh_window_decimation(self.cfg, self.info)
        return out

    def a_window(self, row):
        """A as the fit scores with it: one window around the merger, all steps of the batched move."""
        from lisatools.globalfit.moves.mbhbatchedmove import mbh_window_layers

        gen = self.sr.get_mbh_windowed_gen(self.info, self.cfg)
        geom = mbh_window_layers(
            self.grid.wdm, self.epoch + row[10], self.cfg["mbh_window_before"], self.cfg["mbh_window_after"],
            self.cfg["mbh_window_pad"], self.cfg["mbh_window_margin"], t0_abs=T0)
        gen.set_window(geom["n_start"], geom["Nt_keep"], geom["n_pad_lo"], geom["n_pad_hi"])
        row = np.array(row, dtype=float)
        row[10] -= gen.t_plunge_snap
        kept = np.asarray(gen(*row[:, None]).arr)[0]
        out = np.zeros((3,) + self.grid.wdm.basis_shape_active)
        lo = geom["n_start"] - self.grid.wdm.ind_min_t
        out[..., lo:lo + geom["Nt_keep"]] = kept
        self.box = slice(lo, lo + geom["Nt_keep"])       # the pixels that the fit compares
        return out

    def a_full(self, row):
        """A over all of the data, as the fit rebuilds its residual."""
        return np.asarray(self.sr.get_mbh_phenom_gen(self.info, self.cfg).get_signals_for_residuals(*row).arr)

    def b_time(self, row):
        return np.asarray(self.sr.get_mbh_tdionfly_wave_wrap(self.info, self.cfg).raw_td(*row))


def a_time(grid, row, order=8, finer=1, duration=None):
    """A in the time domain with another order or a finer step, at the samples of the data."""
    from lisatools.domains import TDSettings, place_td_signal_on_grid
    from lisatools.globalfit.stock.erebor.wrappers import get_mbh_phenom_wave_gen

    td = TDSettings(grid.N * finer, grid.dt / finer, t0=T0, force_backend="cpu")
    gen = get_mbh_phenom_wave_gen(
        data_td_settings=td, waveform_t0=T0, dt=grid.dt / finer, orbits=grid.orbits,
        waveform_duration=duration or 90 * DAY, response_order=order)
    times, channels = gen.compute_tdi_channels(*[float(v) for v in row])
    out = np.array(place_td_signal_on_grid(np.asarray(channels), td, times=np.asarray(times)).arr)
    from lisatools.globalfit.stock.erebor import wrappers
    wrappers._MBH_PHENOM_GEN_CACHE.clear()
    return out[:, ::finer]


def b_variant(grid, row, **kwargs):
    from lisatools.globalfit.stock.erebor import wrappers
    from lisatools.response.tdiconfig import TDIConfig

    span = grid.Tobs + MARGIN
    gen = wrappers.get_mbh_tdionfly_gen(
        dt=grid.dt, t_start=T0, dur_s=span, tdi_config=TDIConfig("2nd generation", force_backend="cpu"),
        orbits=grid.orbits, waveform_duration=span, force_backend="cpu", **kwargs)
    m1, m2, s1, s2, dist, phi, inc, psi, lon, lat, t = [float(v) for v in row]
    out = np.asarray(gen(m1, m2, s1, s2, dist, phi, inc, lon, lat, psi, t, upsample_t_arr=T0 + grid.t, combine=True))
    wrappers._MBH_TDIONFLY_GEN_CACHE.clear()
    return out


# ---------------------------------------------------------------- parameters
def to_row(x):
    """Sampled parameters (NAMES) -> m1, m2, s1, s2, distance [Mpc], phase, inclination, psi, lon, lat, t."""
    M, q = np.exp(x[0]), x[1]
    return np.array([M * q / (1 + q), M / (1 + q), x[2], x[3], np.exp(x[4]), x[5],
                     np.arccos(x[6]), x[7], x[8], np.arcsin(x[9]), x[10]])


def derivatives(x, signal, h0):
    """Central differences; each step moves the signal by about one per cent."""
    size = np.linalg.norm(h0)
    first = np.array([1e-7, 1e-5, 1e-5, 1e-5, 1e-2, 5e-3, 1e-3, 1e-3, 1e-5, 1e-5, 1e-2])
    out = []
    for i, step in enumerate(first):
        def both(s):
            up, down = x.copy(), x.copy()
            up[i], down[i] = up[i] + s, down[i] - s
            return signal(up) - signal(down)
        for _ in range(3):
            diff = both(step)
            r = np.linalg.norm(diff) / (2 * size)
            if 0.003 < r < 0.03:
                break
            step *= 0.01 / max(r, 1e-12)
            if i in (2, 3):
                step = min(step, 0.02)
        out.append(diff / (2 * step))
        log(f"  derivative {NAMES[i]}: step {step:.2e}, moves the signal by {r:.2e}")
    return np.array(out)


class Scorer:
    """Error of a signal against the reference: power, ln L, and the shift of the parameters."""

    def __init__(self, ref, D):
        self.ref, self.D = ref, D
        self.hh = float(np.sum(ref * ref))
        self.snr = np.sqrt(self.hh)
        if D is not None:
            flat = D.reshape(len(D), -1)
            self.length = np.linalg.norm(flat, axis=1)
            self.flat = flat / self.length[:, None]
            info = self.flat @ self.flat.T
            w, V = np.linalg.eigh(info)
            self.condition = float(w[-1] / w[0])
            self.cov = (V / w) @ V.T
            self.width = np.sqrt(np.diag(self.cov)) / self.length

    def __call__(self, h):
        d = h - self.ref
        dd = float(np.sum(d * d))
        overlap = float(np.sum(h * self.ref)) / np.sqrt(float(np.sum(h * h)) * self.hh)
        out = dict(error_in_power=dd / self.hh, mismatch=1 - overlap, loss=0.5 * dd,
                   loss_snr1000=0.5 * dd / self.hh * 1e6)
        if self.D is not None:
            b = self.flat @ d.ravel()
            move = -self.cov @ b
            shift = move / self.length / self.width
            i = int(np.argmax(np.abs(shift)))
            f = 1000.0 / self.snr
            out.update(shift=float(shift[i]), which=NAMES[i], shift_snr1000=float(shift[i] * f),
                       all_shift=float(np.sqrt(max(b @ self.cov @ b, 0.0))),
                       all_shift_snr1000=float(np.sqrt(max(b @ self.cov @ b, 0.0)) * f),
                       shifts_snr1000={n: round(float(s * f), 5) for n, s in zip(NAMES, shift)})
        return out


def where(grid, h, ref, t_merge):
    """The error in power (of the whole signal) by time and by frequency."""
    d = (h - ref) ** 2 / np.sum(ref * ref)
    by_t = d.sum(axis=(0, 1))
    t = grid.times - t_merge
    cuts = dict(before_90d=t < -90 * DAY, until_5d=(t >= -90 * DAY) & (t < -5 * DAY),
                until_12h=(t >= -5 * DAY) & (t < -DAY / 2), last_12h=(t >= -DAY / 2) & (t < -5400),
                merger=(t >= -5400) & (t < 2 * 3600), after=t >= 2 * 3600)
    by_f = d.sum(axis=(0, 2))
    f = grid.freqs
    bands = [2.5e-4, 1e-3, 3e-3, 1e-2, 2.6e-2]
    return dict(time={k: float(by_t[v].sum()) for k, v in cuts.items()},
                mHz={f"{1e3 * a:g}-{1e3 * b:g}": float(by_f[(f >= a) & (f < b)].sum())
                     for a, b in zip(bands[:-1], bands[1:])})


def filtered_minus_sampled(h, fine, edges=(0.5, 0.95)):
    """What a low-pass filter changes that removes all above half the sampling frequency.

    ``h``: samples that are ``fine`` times as dense. Result: at every ``fine``-th of them. The
    filter is 1 up to ``edges[0]`` of half the sampling frequency and 0 from ``edges[1]`` on.
    """
    n = h.shape[-1] // fine
    x = np.arange(h.shape[-1]) / h.shape[-1]
    h = h * np.sin(0.5 * np.pi * np.clip(np.minimum(x, 1 - x) / 0.1, 0, 1)) ** 2
    f = np.arange(n // 2 + 1) / (n // 2)
    keep = np.cos(0.5 * np.pi * np.clip((f - edges[0]) / (edges[1] - edges[0]), 0, 1)) ** 2
    low = np.fft.irfft(np.fft.rfft(h, axis=-1)[..., :n // 2 + 1] * keep, n=n, axis=-1) / fine
    return low - h[..., ::fine]


def aliasing(grid, ref_gen, row, fine=32, hours=4, edges=(0.5, 0.95)):
    """Samples of the exact signal, minus samples of the exact signal after a low-pass filter.

    What the signal has above half the sampling frequency falls into the band of the analysis when
    it is only sampled. The data of an instrument go through a low-pass filter first. The
    difference is made in the hours around the merger, from samples ``fine`` times as dense.
    """
    n = int(round(hours * 3600 / grid.dt))
    i0 = min(int(round(row[10] / grid.dt)) - 3 * n // 4, grid.N - n)
    t = i0 * grid.dt + np.arange(n * fine) * grid.dt / fine
    out = np.zeros((3, grid.N))
    out[:, i0:i0 + n] = -filtered_minus_sampled(ref_gen(t), fine, edges)
    return grid.white(grid.pixels(out))


class Longer:
    """A (the generator for all of the data) with zeros after the end of the signal.

    Without them the output stops 500 M after the merger at the barycentre of the solar system. LISA
    sees the merger up to 500 s later. ``fine``: also with a low-pass filter for h+ and hx, from
    samples ``fine`` times as dense in the last two hours.
    """

    def __init__(self, grid, duration=90 * DAY, order=8, fine=0, hours=2):
        from lisatools.globalfit.stock.erebor import wrappers

        wrappers._MBH_PHENOM_GEN_CACHE.clear()
        self.grid, self.duration, self.fine = grid, duration, fine
        self.gen = wrappers.get_mbh_phenom_wave_gen(
            data_td_settings=grid.td, waveform_t0=T0, dt=grid.dt, orbits=grid.orbits,
            waveform_duration=duration, response_order=order)
        wrappers._MBH_PHENOM_GEN_CACHE.clear()
        self.n = int(hours * 3600 / grid.dt)
        self.plain, self.gen.wave_gen = self.gen.wave_gen, self.wave_gen

    def wave_gen(self, *args, **kwargs):
        t, plus, cross = self.plain(*args, **kwargs)
        n, dt = self.n, self.grid.dt
        t = np.concatenate([t, t[-1] + dt * np.arange(1, n // 4 + 1)])
        h = np.zeros((2, t.size))
        h[0, :plus.size], h[1, :cross.size] = plus, cross
        if self.fine:
            exact = Reference(self.row, None, self.duration)
            dense = np.array(exact.strain(t[-n] + np.arange(n * self.fine) * dt / self.fine))
            h[:, -n:] += filtered_minus_sampled(dense, self.fine)
        return t, h[0], h[1]

    def __call__(self, row):
        from lisatools.domains import place_td_signal_on_grid

        self.row = row
        times, channels = self.gen.compute_tdi_channels(*[float(v) for v in row])
        return np.asarray(place_td_signal_on_grid(
            np.asarray(channels), self.grid.td, times=np.asarray(times)).arr)


def b_other(grid, row, arrival=None, scale=48.0, fine=0, hours=4):
    """B with its points in time moved to where the merger arrives at LISA, and cut by seconds.

    ``arrival``: seconds from the merger at the barycentre to the merger at LISA. ``None``: the
    points of BBHx as they are.

    ``fine``: and with a low-pass filter around the merger, from samples ``fine`` times as dense.

    The same steps as ``bbhx.mbhtdionfly.MBHTDIonFly.__call__``, except for ``t_eval``.
    """
    from lisatools.globalfit.stock.erebor import wrappers
    from lisatools.response.tdiconfig import TDIConfig
    from lisatools.response.tdionfly import TDTDIonTheFly

    span = grid.Tobs + MARGIN
    gen = wrappers.get_mbh_tdionfly_gen(
        dt=grid.dt, t_start=T0, dur_s=span, tdi_config=TDIConfig("2nd generation", force_backend="cpu"),
        orbits=grid.orbits, waveform_duration=span, force_backend="cpu", coarse_scale=scale)
    wrappers._MBH_TDIONFLY_GEN_CACHE.clear()
    m1, m2, s1, s2, dist, phi, inc, psi, lon, lat, tm = [float(v) for v in row]
    times, mask, amp, phase = gen.wave_gen.compute_strain_components_amp_phase(
        m1, m2, s1, s2, dist, phi, inc, psi, delta_t=gen.dt_min, t_min=-span, t_ref=-tm)
    ok = np.asarray(mask)[0]
    t = np.asarray(times)[0][ok] + tm + T0
    amp, phase = np.asarray(amp)[0][:, ok] / 2, np.pi - np.asarray(phase)[0][:, ok]
    n, tail = len(amp), 10.0 * np.arange(1, 121)
    t_in = np.tile(np.concatenate([t, t[-1] + tail]), (n, 1))
    amp = np.concatenate([amp, np.zeros((n, tail.size))], axis=1)
    phase = np.concatenate([phase, np.repeat(phase[:, -1:], tail.size, axis=1)], axis=1)
    if arrival is None:
        cut = int(1000 / grid.dt)
        t_eval = t[cut:-cut]
    else:
        t_eval = t[t > t[0] + 1200.0] + arrival
    out = TDTDIonTheFly(np.tile(t_eval, (n, 1)), amp, phase, sampling_frequency=1 / grid.dt, num_sub=n,
                        t_input=t_in, tdi_config=gen.tdi_config, orbits=gen.orbits, force_backend="cpu")(
        np.zeros(n), np.full(n, psi), np.full(n, lon), np.full(n, lat), return_spline=True)
    now = T0 + grid.t
    keep = (now >= t_eval[0]) & (now <= t_eval[-1])
    h = np.zeros((3, grid.N))
    h[:, keep] = np.asarray(out.eval_tdi(now[keep])).sum(axis=0)
    if fine:
        size = int(hours * 3600 / grid.dt)
        i0 = min(int(tm / grid.dt) - 3 * size // 4, grid.N - size)
        dense = now[i0] + np.arange(size * fine) * grid.dt / fine
        keep = (dense >= t_eval[0]) & (dense <= t_eval[-1])
        x = np.zeros((3, dense.size))
        x[:, keep] = np.asarray(out.eval_tdi(dense[keep])).sum(axis=0)
        h[:, i0:i0 + size] += filtered_minus_sampled(x, fine)
    return h


def run(args):
    from lisatools.detector import EqualArmlengthOrbits, ESAOrbits

    M, q, s1, s2, dist, phi, inc, psi, dlon, lat, day = SOURCES[args.source]
    if args.merger is not None:
        day = args.merger
    if args.mass is not None:
        M = args.mass
    orbits = {"esa": ESAOrbits, "equal": EqualArmlengthOrbits}[args.orbits](force_backend="cpu")
    tm = day * DAY + 1234.567
    tables = Tables(orbits, T0 + tm)
    lon = (tables.longitude(0.0) + dlon) % (2 * np.pi)
    x0 = np.array([np.log(M), q, s1, s2, np.log(dist * 1e3), phi, np.cos(inc), psi, lon, np.sin(lat), tm])
    row = to_row(x0)
    k = -np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])
    centre = np.mean([tables.pos(sc, 0.0) for sc in (1, 2, 3)], axis=0)
    res = dict(source=args.source, total_mass=M, orbits=args.orbits, days=args.days, row=[float(v) for v in row],
               arrival=float(centre @ k / C_SI), commits=args.note, steps={})
    log(args.source, args.orbits, "row", row, "arrives at LISA", round(res["arrival"], 1), "s after the merger time")

    D5 = None
    for dt in args.dt:
        grid = Grid(dt, args.days, orbits, tables, tm, args.orbits)
        log(f"== dt = {dt}: {grid.N} samples, active pixels {grid.wdm.basis_shape_active}")
        out = res["steps"][str(dt)] = {}
        gen = Reference(row, tables, grid.Tobs + MARGIN)
        t1 = time.time()
        ref_td = gen(grid.t)
        sampled = grid.white(grid.pixels(ref_td))
        alias = aliasing(grid, gen, row)
        ref = sampled - alias                    # the exact signal after a low-pass filter
        log(f"reference: {time.time() - t1:.0f} s, SNR {np.linalg.norm(ref):.2f}")

        if D5 is None and not args.no_shift:
            longer = Longer(grid, max(90 * DAY, grid.Tobs + MARGIN))
            D5 = derivatives(x0, lambda x: grid.white(grid.pixels(longer(to_row(x)))), ref)
            del longer
            score = Scorer(ref, D5)
            res["information"] = dict(condition=score.condition, width={
                n: float(w) for n, w in zip(NAMES, score.width)})
            log("widths at this SNR", res["information"])
        score, score_sampled = Scorer(ref, D5), Scorer(sampled, D5)
        out["snr"] = score.snr

        from lisatools.diagnostic import inner_product
        from lisatools.domains import WDMSignal
        pix = WDMSignal(grid.pixels(ref_td), grid.wdm)
        out["snr_lisatools"] = float(np.sqrt(inner_product(pix, pix, psd=grid.noise)))

        def add(name, h, place=True):
            """Compare with the filtered signal ("F") and with the samples of the unfiltered one ("S")."""
            f, u = score(h), score_sampled(h)
            f["against_samples"] = u
            if place:
                f["where"], u["where"] = where(grid, h, ref, tm), where(grid, h, sampled, tm)
            out[name] = f
            for tag, v in (("F", f), ("S", u)):
                w = v.get("where", {})
                log(f"{name:22s} {tag} mismatch {v['mismatch']:.2e} lnL loss {v['loss']:.2e} "
                    f"(SNR 1000: {v['loss_snr1000']:.2e}) shift at SNR 1000 {v.get('shift_snr1000', np.nan):+.2e} "
                    f"{v.get('which', '')} | " + " ".join(f"{k}:{x:.1e}" for g in w.values() for k, x in g.items()))

        path = Path(grid)
        out["settings"] = json.loads(json.dumps(path.settings(), default=str))
        log("settings", out["settings"])
        t1 = time.time(); h = path.a_window(row); log(f"A (window) {time.time() - t1:.1f} s")
        add("A window", grid.white(h))
        if args.box:
            own = Scorer(ref[..., path.box], None if D5 is None else D5[..., path.box])
            out["A window, its own pixels"] = v = own(grid.white(h)[..., path.box])
            log(f"A window, compared in its own {h[..., path.box].shape[-1]} pixels only: SNR {own.snr:.2f}", v)
            # the same window, with a waveform that fills it: 90 days, the margin of 1 and the edge of 4
            path = Path(grid)
            path.cfg["mbh_phenom_kwargs"]["waveform_duration"] = path.cfg["mbh_waveform_duration"] = 95 * DAY
            out["A window, 95 days of waveform, its own pixels"] = v = own(grid.white(path.a_window(row))[..., path.box])
            log("A window, 95 days of waveform, in the same pixels:", v)
            continue
        add("A full", grid.white(path.a_full(row)))
        t1 = time.time(); h = path.b_time(row); log(f"B {time.time() - t1:.1f} s")
        add("B", grid.white(grid.pixels(h)))
        add("A longer", grid.white(grid.pixels(Longer(grid)(row))))
        add("A longer, filtered", grid.white(grid.pixels(Longer(grid, fine=32)(row))))
        add("B filtered", grid.white(grid.pixels(b_other(grid, row, fine=32))))
        add("B shifted", grid.white(grid.pixels(b_other(grid, row, res["arrival"]))))
        add("B shifted, filtered", grid.white(grid.pixels(b_other(grid, row, res["arrival"], fine=32))))

        for days in args.before:
            add(f"A window, {days:g} days", grid.white(Path(grid, window_before_days=days).a_window(row)))
        if args.epoch:
            # the epoch of phi_ref lies between two samples, as in the mojito data
            late = row.copy()
            late[10] -= args.epoch
            h = grid.white(Path(grid, epoch=T0 + args.epoch).a_window(late))
            other = Reference(row, tables, grid.Tobs + MARGIN, epoch=args.epoch)
            exact = grid.white(grid.pixels(other(grid.t))) - aliasing(grid, other, row)
            add(f"A window, epoch {args.epoch:g}", ref + h - exact, place=False)

        # the references themselves
        add("unfiltered samples", sampled)
        add("filter, other numbers", sampled - aliasing(grid, gen, row, fine=64, hours=6, edges=(0.6, 0.9)), place=False)
        if args.conventions:
            nested = Reference(row, tables, grid.Tobs + MARGIN, nested=True)
            add("ref nested delays", grid.white(grid.pixels(nested(grid.t))))
            linear = Reference(row, Tables(orbits, T0 + tm, step=50.0), grid.Tobs + MARGIN)
            add("ref orbits as library", grid.white(grid.pixels(linear(grid.t))))
        for finer, order in args.check:
            add(f"A dt/{finer}, order {order}", grid.white(grid.pixels(
                a_time(grid, row, order=order, finer=finer, duration=max(90 * DAY, grid.Tobs + MARGIN)))))
        for order in args.orders:
            add(f"A order {order}", grid.white(grid.pixels(a_time(grid, row, order=order))), place=False)
        for scale in args.scales:
            add(f"B scale {scale:g}", grid.white(grid.pixels(b_variant(grid, row, coarse_scale=scale))), place=False)
        for scale in args.shifted:
            add(f"B shifted, filtered, scale {scale:g}", grid.white(grid.pixels(b_other(grid, row, res["arrival"], scale, fine=32))), place=False)
        with open(args.out, "w") as f:
            json.dump(res, f, indent=1)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)
    log("done")


def same_sign(args):
    """The comparison of issue 77: two fits, one with each path, whose data path A had made.

    Month of data, the stock source, starting points far from the truth. The log-likelihood of both
    paths, for data from path A and for data from the reference.
    """
    from lisatools.detector import EqualArmlengthOrbits
    from lisatools.globalfit.stock.erebor.injections import mbh_phentax_injection_full_basis

    orbits = EqualArmlengthOrbits(force_backend="cpu")
    tm = 0.5 * args.days * DAY + 1234.567
    row = mbh_phentax_injection_full_basis(tm)
    row[4] *= 1e3
    tables = Tables(orbits, T0 + tm)
    grid = Grid(args.dt[0], args.days, orbits, tables, tm, "equal")
    path = Path(grid, likelihood="full")
    log("settings", path.settings())
    M = row[0] + row[1]
    x0 = np.array([np.log(M), row[0] / row[1], row[2], row[3], np.log(row[4]), row[5], np.cos(row[6]),
                   row[7], row[8], np.sin(row[9]), tm])

    def a(x):
        return grid.white(path.a_full(to_row(x)))

    def b(x):
        return grid.white(grid.pixels(path.b_time(to_row(x))))

    def exact(x):
        return grid.white(grid.pixels(Reference(to_row(x), tables_for(x), grid.Tobs + MARGIN)(grid.t)))

    def tables_for(x):
        return Tables(orbits, T0 + x[10])

    ref = exact(x0) - aliasing(grid, Reference(row, tables, grid.Tobs + MARGIN), row)
    data = {"A": a(x0), "reference": ref}
    score = Scorer(ref, derivatives(x0, a, ref))
    log("SNR", score.snr, "at the truth: A", score(data["A"]), "B", score(b(x0)))
    w, V = np.linalg.eigh(score.cov)
    rng = np.random.default_rng(77)
    rows = []
    log("ln L(A), ln L(B) and their difference, for data made by A; the same for data of the reference")
    for i in range(args.points):
        size = 10 ** rng.uniform(0.0, 2.8)
        while True:
            x = x0 + size * (V @ (np.sqrt(w) * rng.standard_normal(11))) / score.length
            if max(abs(x[2]), abs(x[3])) < 0.99 and x[1] > 1.0 and abs(x[6]) < 1 and abs(x[9]) < 1:
                break
            size *= 0.9
        ha, hb = a(x), b(x)
        he = exact(x) - aliasing(grid, Reference(to_row(x), tables_for(x), grid.Tobs + MARGIN), to_row(x))
        L = {d: {n: -0.5 * float(np.sum((data[d] - h) ** 2)) for n, h in (("A", ha), ("B", hb), ("reference", he))}
             for d in data}
        rows.append(dict(size=size, lnL=L))
        log(f"{size:7.1f} sigma | data A: {L['A']['A']:14.2f} {L['A']['B']:14.2f} {L['A']['A'] - L['A']['B']:+9.3f}"
            f" | data reference: {L['reference']['A']:14.2f} {L['reference']['B']:14.2f} "
            f"{L['reference']['A'] - L['reference']['B']:+9.3f} | error of A {L['reference']['A'] - L['reference']['reference']:+9.3f}"
            f" of B {L['reference']['B'] - L['reference']['reference']:+9.3f}")
    with open(args.out, "w") as f:
        json.dump(rows, f, indent=1)


def early(args):
    """What a window leaves out that starts 90 days before the merger, in data that start 365 days before it."""
    from lisatools.detector import ESAOrbits

    orbits, out = ESAOrbits(force_backend="cpu"), {}
    for name, (M, q, s1, s2, dist, phi, inc, psi, dlon, lat, _) in SOURCES.items():
        tm = 365 * DAY
        tables = Tables(orbits, T0 + tm)
        lon = (tables.longitude(0.0) + dlon) % (2 * np.pi)
        row = to_row(np.array([np.log(M), q, s1, s2, np.log(dist * 1e3), phi, np.cos(inc), psi, lon, np.sin(lat), tm]))
        # data of the 275 days before, with a sample every 20 s: nothing is above 10 mHz
        grid = Grid(20.0, 275, orbits, tables, tm, "esa")
        snr = float(np.linalg.norm(grid.white(grid.pixels(Reference(row, tables, 400 * DAY)(grid.t)))))
        out[name] = snr
        log(f"{name:10s} signal-to-noise ratio from 365 to 90 days before the merger: {snr:.3f}")
    with open(args.out, "w") as f:
        json.dump(out, f)


def posterior(args):
    """What the error of path B does to the posterior.

    Points from the posterior of the stock source (a Gaussian from the information matrix), month
    of data, made by path A, which is exact here. The difference of the two log-likelihoods at
    these points, and the means of the parameters when the points are weighted with it.
    """
    from lisatools.detector import EqualArmlengthOrbits
    from lisatools.globalfit.stock.erebor.injections import mbh_phentax_injection_full_basis

    orbits = EqualArmlengthOrbits(force_backend="cpu")
    tm = 0.5 * args.days * DAY + 1234.567
    row = mbh_phentax_injection_full_basis(tm)
    row[4] *= 1e3
    grid = Grid(args.dt[0], args.days, orbits, Tables(orbits, T0 + tm), tm, "equal")
    path = Path(grid, likelihood="full")
    x0 = np.array([np.log(row[0] + row[1]), row[0] / row[1], row[2], row[3], np.log(row[4]), row[5],
                   np.cos(row[6]), row[7], row[8], np.sin(row[9]), tm])

    def a(x):
        return grid.white(path.a_full(to_row(x)))

    data = a(x0)
    score = Scorer(data, derivatives(x0, a, data))
    w, V = np.linalg.eigh(score.cov)
    rng = np.random.default_rng(7)
    z, diff = [], []
    log("SNR", score.snr)
    for i in range(args.points):
        step = (V @ (np.sqrt(w) * rng.standard_normal(11))) / score.length
        x = x0 + step
        hb = grid.white(grid.pixels(path.b_time(to_row(x))))
        la, lb = -0.5 * np.sum((data - a(x)) ** 2), -0.5 * np.sum((data - hb) ** 2)
        z.append(step / score.width)
        diff.append(lb - la)
        log(f"point {i}: ln L(A) {la:.2f}, ln L(B) - ln L(A) {lb - la:+.2f}")
    z, diff = np.array(z), np.array(diff)
    weight = np.exp(diff - diff.max())
    weight /= weight.sum()
    shift = weight @ z - z.mean(axis=0)
    used = 1 / np.sum(weight ** 2)
    log(f"ln L(B) - ln L(A): mean {diff.mean():.2f}, standard deviation {diff.std():.2f}, "
        f"from {diff.min():.2f} to {diff.max():.2f}; {used:.1f} of {len(z)} points are left after the weighting")
    log("shift of the means in widths:", {n: round(float(v), 2) for n, v in zip(NAMES, shift)},
        f"(statistical error about {np.sqrt(1 / used):.2f})")
    with open(args.out, "w") as f:
        json.dump(dict(snr=score.snr, z=z.tolist(), diff=diff.tolist()), f)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source", choices=list(SOURCES), default="1e6")
    p.add_argument("--orbits", choices=["esa", "equal"], default="esa")
    p.add_argument("--days", type=float, default=90)
    p.add_argument("--merger", type=float, default=None, help="day of the merger")
    p.add_argument("--mass", type=float, default=None, help="another total mass")
    p.add_argument("--dt", type=float, nargs="*", default=[5.0, 2.5])
    p.add_argument("--orders", type=int, nargs="*", default=[])
    p.add_argument("--scales", type=float, nargs="*", default=[])
    p.add_argument("--check", type=lambda s: tuple(int(v) for v in s.split(":")), nargs="*", default=[],
                   help="finer:order, such as 4:20")
    p.add_argument("--shifted", type=float, nargs="*", default=[], help="B shifted, with these scales")
    p.add_argument("--before", type=float, nargs="*", default=[], help="A with longer windows [days]")
    p.add_argument("--box", action="store_true", help="only: A compared in the pixels of its window, as the fit does")
    p.add_argument("--epoch", type=float, default=0.0, help="A with phi_ref at this time after the data start [s]")
    p.add_argument("--conventions", action="store_true", help="nested delays, orbits interpolated as in the library")
    p.add_argument("--no-shift", action="store_true")
    p.add_argument("--issue", action="store_true", help="the comparison of issue 77 instead")
    p.add_argument("--posterior", action="store_true", help="what the error of B does to the posterior instead")
    p.add_argument("--early", action="store_true", help="what is left out before the window instead")
    p.add_argument("--points", type=int, default=12)
    p.add_argument("--note", default="")
    p.add_argument("--out", default="result.json")
    args = p.parse_args()
    (same_sign if args.issue else posterior if args.posterior else early if args.early else run)(args)

"""The response on the fly in JAX: against the C++ code, and against the sum written out term by term.

Both codes split a channel into two weights, which hold inclination and polarization angle, and two
sums over the TDI terms (``LISATDIonTheFly::get_polarization_weights``). The sum that is written out
here does not: it evaluates the two polarizations of the signal four times for each term.
"""
import importlib.util
import unittest

import numpy as np

T_REF, YEAR = 9.7e7, 365.25 * 86400.0
#: A time of 3e8 s, at the end of the orbits, is rounded to 6e-8 s, and the channel is a small
#: difference of large terms. The inner products agree much better (test_jax_chunked_het).
TOLERANCE = 5e-7

# amplitude, f0, fdot, fddot, phi0, inclination, psi, longitude, latitude
PARAMS = np.array([[1e-22, 2e-3, 1e-17, 0.0, 0.4, 0.3, 0.2, 1.0, 0.5],
                   [1e-22, 5e-3, 2e-16, 1e-25, 2.0, 1.5, 1.1, 3.0, -0.9],
                   [1e-22, 2e-2, 1e-14, 0.0, 5.0, 2.8, 2.9, 5.5, 0.1]])


def written_out(t, params, source, orbits, tdi):
    """The channels ``(len(t), 3)``, term by term."""
    import jax.numpy as jnp
    from lisatools.jax.response.projection import C_INV, get_hp_hc, get_sky_vectors, xi_projections

    k, u, v = get_sky_vectors(params, source)
    channels = [0.0, 0.0, 0.0]
    for unit in range(tdi.num_units):
        start = tdi.unit_starts[unit]
        delay = sum(orbits.get_light_travel_time_extended(t, link) for link in
                    tdi.tdi_link_combinations[start:start + tdi.unit_lengths[unit]] if link != -11) + 0.0 * t
        link = int(tdi.tdi_base_links[unit])
        index = orbits.get_link_ind(link)
        received = t - delay
        emitted = received - orbits.get_light_travel_time_extended(received, link)
        x_rec = orbits.get_pos_extended(received, orbits.sc_r[index])
        x_em = orbits.get_pos_extended(emitted, orbits.sc_e[index])
        n = (x_rec - x_em) / jnp.linalg.norm(x_rec - x_em, axis=-1, keepdims=True)
        xi_p, xi_c = xi_projections(u, v, n)
        value = 0.0
        for factor, shift in ((1.0, 0.0), (1.0j, np.pi / 2)):
            for sign, time, x in ((1.0, emitted, x_em), (-1.0, received, x_rec)):
                h_p, h_c = get_hp_hc(time - x @ k * C_INV, params, source, shift)
                value = value + factor * sign * (h_p * xi_p + h_c * xi_c)
        channel = tdi.channels[unit]
        channels[channel] = channels[channel] + tdi.tdi_signs[unit] * value / (1.0 - n @ k)
    return jnp.stack(channels, axis=-1)


@unittest.skipUnless(importlib.util.find_spec("gbgpu") and importlib.util.find_spec("jax"), "needs gbgpu and jax")
class JaxResponseTest(unittest.TestCase):
    def setUp(self):
        import gbgpu
        from lisatools.detector import EqualArmlengthOrbits, ESAOrbits
        from lisatools.jax import configure_jax
        from lisatools.response.tdiconfig import TDIConfig

        configure_jax()
        self.native = gbgpu.get_backend("cpu")
        self.orbits = {
            "equal arms": EqualArmlengthOrbits(force_backend="cpu", linear_interp_setup=False, dt=86400.0),
            "ESA": ESAOrbits(force_backend="cpu", linear_interp_setup=False, dt=86400.0)}
        self.tdi = {name: TDIConfig(name, force_backend="cpu") for name in ("1st generation", "2nd generation")}

    def for_all(self, check):
        for arms, orbits in self.orbits.items():
            for generation, tdi in self.tdi.items():
                with self.subTest(arms=arms, generation=generation):
                    check(orbits, tdi)

    def jax_wraps(self, orbits, tdi):
        from gbgpu.jax.sources.ucb import JaxUCBSource
        from lisatools.jax.orbits import OrbitsWrapJAX
        from lisatools.jax.response.tdi_config import TDIConfigWrapJAX

        return (JaxUCBSource(T_REF), OrbitsWrapJAX(*orbits.pycppdetector_args),
                TDIConfigWrapJAX(*tdi.pytdiconfig_args))

    def both(self, orbits, tdi, t):
        """The complex channels ``(num_bin, 3, len(t))`` of the C++ code and of JAX."""
        from lisatools.jax.response.tdi_on_the_fly import run_wave_tdi

        num, N = len(PARAMS), len(t)
        channels, amp, phase = (np.zeros(num * 3 * N, dtype=d) for d in (complex, float, float))
        # the C++ wrap keeps pointers to the other two
        orbits_wrap = self.native.OrbitsWrap(*orbits.pycppdetector_args)
        tdi_wrap = self.native.TDIConfigWrap(*tdi.pytdiconfig_args)
        self.native.GBTDIonTheFlyWrap(orbits_wrap, tdi_wrap, YEAR, T_REF).run_wave_tdi_wrap(
            channels, amp, phase, np.zeros(num * N), PARAMS.flatten(), np.tile(t, num), N, num, 9, 3)
        return channels.reshape(num, 3, N), np.asarray(run_wave_tdi(PARAMS, t, *self.jax_wraps(orbits, tdi))[0])

    def assert_close(self, found, expected):
        size = np.abs(expected).max(axis=-1, keepdims=True)
        self.assertGreater(size.min(), 0.0)
        self.assertLess(np.abs((found - expected) / size).max(), TOLERANCE)

    def test_against_cpp(self):
        def check(orbits, tdi):
            cpp, jax = self.both(orbits, tdi, T_REF + np.linspace(0.1, 0.9, 40) * YEAR)
            self.assert_close(jax, cpp)
        self.for_all(check)

    def test_the_ends_of_the_orbits(self):
        """Times outside of the tables give zero. The first ones inside use delays from before the start."""
        def check(orbits, tdi):
            sc_t0, sc_dt, sc_N, ltt_t0, ltt_dt, ltt_N = orbits.pycppdetector_args[:6]
            first, last = max(sc_t0, ltt_t0), min(sc_t0 + (sc_N - 1) * sc_dt, ltt_t0 + (ltt_N - 1) * ltt_dt)
            t = np.concatenate([first + np.array([-1e5, -500.0, 0.0, 5.0, 100.0]),
                                last + np.array([-1e5, -5.0, 0.0, 500.0, 1e6])])
            cpp, jax = self.both(orbits, tdi, t)
            self.assert_close(jax, cpp)
            for channels in (cpp, jax):
                self.assertTrue((channels[:, :, [0, 1, 8, 9]] == 0.0).all())
                self.assertTrue((channels[:, :, 2:8] != 0.0).all())
        self.for_all(check)

    def test_against_the_sum_written_out(self):
        import jax.numpy as jnp
        from lisatools.jax.response.projection import get_sky_vectors, get_tdi_Xf_single

        t = jnp.asarray(T_REF + np.linspace(0.1, 0.9, 7) * YEAR)
        def check(orbits, tdi):
            wraps = self.jax_wraps(orbits, tdi)
            for params in jnp.asarray(PARAMS[:2]):
                found = get_tdi_Xf_single(t, params, *wraps, *get_sky_vectors(params, wraps[0]))
                self.assert_close(np.asarray(found).T, np.asarray(written_out(t, params, *wraps)).T)
        self.for_all(check)

    def test_a_signal_along_an_arm(self):
        """The factor 1 / (1 - k.n) has no finite value there; the C++ code leaves the term out."""
        import jax
        import jax.numpy as jnp
        from lisatools.jax.response.projection import get_sky_vectors, get_tdi_Xf_single

        source, orbits, tdi = self.jax_wraps(self.orbits["ESA"], self.tdi["1st generation"])
        t = jnp.asarray(T_REF + 0.3 * YEAR)
        orbits.x = orbits.x.at[:].set(orbits.x[1000])       # arms that do not move, so that k = n for each delay
        n = orbits.get_pos(t, orbits.sc_r[0]) - orbits.get_pos(t, orbits.sc_e[0])
        n = -np.asarray(n) / np.linalg.norm(n)              # the source is where the signal comes from
        params = PARAMS[0].copy()
        params[7:] = np.arctan2(n[1], n[0]), np.arcsin(n[2])

        def channels(p):
            return get_tdi_Xf_single(t, p, source, orbits, tdi, *get_sky_vectors(p, source))
        self.assertTrue(np.isfinite(channels(params)).all())
        self.assertTrue(np.isfinite(jax.jacfwd(channels)(params)).all())


if __name__ == "__main__":
    unittest.main()

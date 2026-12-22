"""Ordered TDI delays on flexing ESA orbits, checked against a monochromatic link."""

import unittest

import numpy as np

from lisatools.detector import ESAOrbits
from lisatools.response.directresponse import pyResponseTDI
from lisatools.response.tdiconfig import TDIConfig
from lisatools.response.tdionfly import TDTDIonTheFly
from lisatools.utils.constants import C_SI

OMEGA = 2 * np.pi * 0.013
ANGLES = (np.pi / 2, 0.0, 0.0, 0.0)  # edge-on, psi = longitude = latitude = 0
TIMES = np.arange(4300.0, 4500.0, 5.0)
# A commutator vanishes identically if all delays are evaluated at the output time.
COMMUTATOR = [
    {"link": 12, "links_for_delay": [13, 12], "sign": +1},
    {"link": 12, "links_for_delay": [12, 13], "sign": -1},
]
COMBINATIONS = ("1st generation", "2nd generation", COMMUTATOR)


def reference_xyz(orbits, config, *, sparse=False):
    """Apply the ordered delays, then evaluate the analytic one-way response."""
    position = orbits.get_pos
    if sparse:
        # Independent Hermite reference for the interior of the sparse orbit grid.
        from scipy.interpolate import CubicHermiteSpline

        t0, dt, size, *args = orbits.pycppdetector_args
        x = np.asarray(args[5]).reshape(size, 3, 3)
        spline = CubicHermiteSpline(t0 + dt * np.arange(size), x, np.gradient(x, dt, axis=0))

        def position(t, sc):
            return spline(t)[:, sc - 1]

    xyz = np.zeros((3, len(TIMES)), dtype=complex)
    for channel in range(3):

        def rotate(link):
            i, j = divmod(link, 10)
            return 10 * ((i - 1 + channel) % 3 + 1) + (j - 1 + channel) % 3 + 1

        for unit in config.tdi_combinations:
            tr = TIMES.copy()
            weight = np.full_like(tr, unit["sign"])
            for link in unit["links_for_delay"]:
                # Differentiate the independent tabulated delay at the current reception time.
                link = rotate(link)
                i = np.searchsorted(orbits.ltt_t, tr, side="right") - 1
                values = orbits.ltt[:, orbits.LINKS.index(link)]
                weight *= 1 - (values[i + 1] - values[i]) / (orbits.ltt_t[i + 1] - orbits.ltt_t[i])
                tr -= orbits.get_light_travel_times(tr, link)
            base = rotate(unit["link"])
            te = tr - orbits.get_light_travel_times(tr, base)
            xr = position(tr, base // 10)
            xe = position(te, base % 10)
            n = xr - xe
            n /= np.linalg.norm(n, axis=1, keepdims=True)
            # k = -x, u = -y, v = z. Only h+ contributes for these angles.
            hp_rec = -np.exp(-1j * OMEGA * (tr + xr[:, 0] / C_SI))
            hp_em = -np.exp(-1j * OMEGA * (te + xe[:, 0] / C_SI))
            factor = 0.5 * (n[:, 1] ** 2 - n[:, 2] ** 2) / (1 + n[:, 0])
            xyz[channel] += weight * factor * (hp_em - hp_rec)
    return xyz


class TestOrderedDelays(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.orbits = ESAOrbits(
            t_arr=np.arange(0.0, 10001.0, 1000.0), linear_interp_setup=False, force_backend="cpu"
        )

    def test_direct_xyz(self):
        self._check_direct("cpu", self.orbits)

    def test_cuda_xyz(self):
        import lisatools

        names = ("cuda13x", "cuda12x", "cuda11x")
        backend = next((name for name in names if lisatools.has_backend(name)), None)
        if backend is None:
            self.skipTest("CUDA backend unavailable")
        orbits = ESAOrbits(
            t_arr=np.arange(0.0, 10001.0, 1000.0), linear_interp_setup=False, force_backend=backend
        )
        self._check_direct(backend, orbits)
        self._check_spline(backend, orbits)

    def _check_direct(self, backend, orbits):
        grid = np.arange(8192.0)
        wave = orbits.xp.asarray(-np.cos(OMEGA * grid).astype(complex))
        for tdi in COMBINATIONS:
            with self.subTest(tdi=tdi):
                config = TDIConfig(tdi, force_backend=backend)
                response = pyResponseTDI(
                    1.0, len(grid), tdi=config, orbits=orbits, force_backend=backend
                )
                response.get_projections(wave, 0.0, 0.0, t_buffer=2000.0)
                actual = orbits.xp.stack(response.get_tdi_delays())[:, TIMES.astype(int)]
                if backend != "cpu":
                    actual = actual.get()
                expected = reference_xyz(self.orbits, config).real
                np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-12)

    def test_doppler_at_retarded_knot(self):
        """A flat input isolates the weight, including a change of slope during the walk."""
        from lisatools.detector import copy_orbits

        orbits = copy_orbits(self.orbits)
        args = list(orbits.pycppdetector_args)
        grid = orbits.ltt_t - 4000.0
        table = np.full((len(grid), 6), 8.0)
        table[:, orbits.LINKS.index(13)] += 0.0005 * grid
        table[:, orbits.LINKS.index(31)] += 0.001 * np.abs(grid)
        table[:, orbits.LINKS.index(12)] -= 0.0002 * grid  # base link only
        args[7] = table.ravel()
        orbits.pycppdetector_args = args
        clock = np.arange(8192.0)
        for chain, expected in [
            ([], np.ones(2)),
            ([13, 31], (1 - 0.0005) * np.array([1.001, 0.999])),
        ]:
            with self.subTest(chain=chain):
                config = TDIConfig(
                    [{"link": 12, "links_for_delay": chain, "sign": -1}], force_backend="cpu"
                )
                response = pyResponseTDI(
                    1.0, len(clock), tdi=config, orbits=orbits, force_backend="cpu"
                )
                response.tdi_start_ind = 2000
                links = np.ones((6, len(clock)))
                x, y, z = response.get_tdi_delays(t_arr=clock, y_gw=links)
                np.testing.assert_allclose(x[[4004, 4012]], -expected, rtol=0, atol=2e-14)
                # Y traverses 21 and 12, while both Z links are static.
                np.testing.assert_allclose(y[4004], -1.0002 if chain else -1, rtol=0, atol=2e-14)
                np.testing.assert_allclose(z[4004], -1, rtol=0, atol=2e-14)

    def test_spline_xyz(self):
        self._check_spline("cpu", self.orbits)

    def _check_spline(self, backend, orbits):
        knots = np.arange(0.0, 8193.0, 64.0)[None, :]
        for tdi in COMBINATIONS:
            with self.subTest(tdi=tdi):
                config = TDIConfig(tdi, force_backend=backend)
                model = TDTDIonTheFly(
                    TIMES,
                    np.ones_like(knots),
                    OMEGA * knots,
                    t_input=knots,
                    sampling_frequency=1.0,
                    num_sub=1,
                    tdi_config=config,
                    orbits=orbits,
                    force_backend=backend,
                )
                result = model(*ANGLES)
                actual = orbits.xp.vstack((result.X, result.Y, result.Z))
                if backend != "cpu":
                    actual = actual.get()
                np.testing.assert_allclose(
                    actual, reference_xyz(self.orbits, config, sparse=True), rtol=0, atol=2e-12
                )

    def test_jax_distinct_grids(self):
        """The interpolated light time and its derivative use the LTT grid on L1 orbits."""
        try:
            import jax
        except ImportError:
            self.skipTest("JAX is optional")
        import jax.numpy as jnp

        from lisatools.jax.orbits import OrbitsWrapJAX

        args = list(self.orbits.pycppdetector_args)
        args[3:6] = [4000.0, 2.5, 3]
        args[7] = np.repeat([8.0, 8.125, 7.875], 6)
        with jax.enable_x64(True):
            orbits = OrbitsWrapJAX(*args)
            times = jnp.array([4001.25, 4002.5, 4005.0])
            lookup = jax.jit(lambda t: orbits.get_light_travel_time_and_rate(t, 12))
            (delay, rate), (tangent, _) = jax.jvp(lookup, (times,), (jnp.ones_like(times),))
            np.testing.assert_allclose(delay, [8.0625, 8.125, 7.875])
            np.testing.assert_allclose(rate, [0.05, -0.1, -0.1])
            np.testing.assert_allclose(tangent, rate)
            self.assertEqual(float(orbits.get_light_travel_time(4002.5, 12)), 8.125)

    def test_jax_xyz(self):
        try:
            import jax
        except ImportError:
            self.skipTest("JAX is optional")
        import jax.numpy as jnp

        from lisatools.jax.orbits import OrbitsWrapJAX
        from lisatools.jax.response.base import JaxAmpPhaseSource
        from lisatools.jax.response.projection import get_sky_vectors, get_tdi_Xf_single
        from lisatools.jax.response.tdi_config import TDIConfigWrapJAX

        class Tone(JaxAmpPhaseSource):
            inc_index, psi_index, lam_index, beta_index = range(4)

            def amplitude(self, t, params):
                return jnp.ones_like(t)

            def phase(self, t, params):
                return OMEGA * t

        with jax.enable_x64(True):
            source = Tone()
            params = jnp.array(ANGLES)
            sky = get_sky_vectors(params, source)
            args = list(self.orbits.pycppdetector_args)
            epoch = 132796800.0
            args[0] += epoch
            args[3] += epoch
            orbits = OrbitsWrapJAX(*args, epoch=epoch)
            for tdi in COMBINATIONS:
                with self.subTest(tdi=tdi):
                    config = TDIConfig(tdi, force_backend="cpu")
                    wrapped = TDIConfigWrapJAX(*config.pytdiconfig_args)
                    actual = get_tdi_Xf_single(TIMES, params, source, orbits, wrapped, *sky)
                    if isinstance(tdi, str):
                        knots = np.arange(0.0, 8193.0, 64.0)[None, :]
                        model = TDTDIonTheFly(
                            TIMES, np.ones_like(knots), OMEGA * knots, t_input=knots,
                            sampling_frequency=1.0, num_sub=1, tdi_config=config,
                            orbits=self.orbits, force_backend="cpu",
                        )
                        raw = model(*ANGLES)
                        native = np.vstack([raw.X, raw.Y, raw.Z])
                        auto = np.vdot(native, native).real
                        np.testing.assert_allclose(
                            [np.vdot(actual.T, actual.T).real, np.vdot(actual.T, native).real],
                            [auto, auto], rtol=1e-12, atol=0,
                        )
                    np.testing.assert_allclose(
                        actual.T, reference_xyz(self.orbits, config, sparse=True), rtol=0, atol=2e-12
                    )

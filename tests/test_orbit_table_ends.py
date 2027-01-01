"""The orbit tables end at their last row and start at their first one.

A time outside of them gives 0, and so does a TDI sample at such a time, in every code that reads the tables.
Inside, a short table gives the numbers of a long one with the same rows, from the first row to the last. The light
of a sample comes from up to 70 s before it: for the first samples, the first interval goes on in a straight line.
"""

import unittest
from unittest import mock

import numpy as np
from scipy.interpolate import CubicSpline

import lisatools
from lisatools import detector
from lisatools.detector import EqualArmlengthOrbits, ESAOrbits
from lisatools.response.directresponse import pyResponseTDI
from lisatools.response.tdiconfig import TDIConfig
from lisatools.response.tdionfly import TDDenseTDIonTheFly, TDTDIonTheFly

try:
    from lisatools.jax.orbits import OrbitsWrapJAX
except ImportError:
    OrbitsWrapJAX = None

try:
    from gbgpu.gbcomps import GBWDMComputations
except ImportError:
    GBWDMComputations = None

STEP, ROWS, FIRST = 600.0, 200, 1.0e6
LAST = FIRST + (ROWS - 1) * STEP
SKY = dict(inc=0.7, psi=1.9, lam=4.0, beta=-0.8)


def orbits(before=0, after=0):
    """Orbits with ``ROWS`` rows from ``FIRST`` on, and with more of them before and after."""
    return EqualArmlengthOrbits(
        force_backend="cpu", linear_interp_setup=False, t_arr=FIRST + STEP * np.arange(-before, ROWS + after))


def longer_positions():
    """Orbits whose positions start before the light travel times."""
    made = orbits(before=20)
    args = made.pycppdetector_args
    args[3], args[5], args[7] = FIRST, ROWS, args[7][20 * 6:].copy()
    return made


def orbits_known_from(start, end):
    """Orbits with nonsense in every row that no time from ``start`` to ``end`` lies next to."""
    made = orbits()
    args, rows = made.pycppdetector_args, FIRST + STEP * np.arange(ROWS)
    for i in (6, 7, 8):
        table = args[i].reshape(ROWS, -1).copy()                # the tables are shared
        table[(rows < start - STEP) | (rows > end + STEP)] = 1.0e12
        args[i] = table.ravel()
    return made


def times():
    """Times around both ends, closer than a step and further away, and times inside."""
    near = np.array([-1000.0, -599.0, -300.0, -60.0, -9.0, -1.0, 0.0, 1.0, 9.0, 50.0, 62.0, 70.0, 300.0, 599.0, 1000.0])
    return np.concatenate([FIRST + near, np.linspace(FIRST + 1500.0, LAST - 1500.0, 50), LAST + near])


class TablesTest(unittest.TestCase):
    """Positions, light travel times and unit vectors, from two tables with different ends."""

    def setUp(self):
        rng = np.random.default_rng(3)
        self.grids = dict(sc=(100.0, 40.0, 50), ltt=(60.0, 110.0, 21))
        links, sc_r, sc_e = [12, 23, 31, 13, 32, 21], [1, 2, 3, 1, 3, 2], [2, 3, 1, 3, 2, 1]
        self.tables = dict(n=rng.normal(size=(50, 6, 3)), ltt=rng.normal(size=(21, 6)), x=rng.normal(size=(50, 3, 3)))
        self.args = [
            *self.grids["sc"], *self.grids["ltt"], *(self.tables[k].ravel() for k in ("n", "ltt", "x")),
            *(np.array(a, dtype=np.int32) for a in (links, sc_r, sc_e)), 2.5e9]
        self.links = links

    def native(self, name, t, index):
        wrap = lisatools.get_backend("cpu").OrbitsWrap(*self.args)
        out = [np.full(t.size, 7.0) for _ in range(1 if "travel" in name else 3)]
        getattr(wrap, name)(*out, t, np.full(t.size, index, dtype=np.int32), t.size)
        return np.stack(out, axis=-1)

    def check(self, read):
        """``read(what, t, i)`` gives the columns of the i-th spacecraft or link, as (times, 1 or 3)."""
        for what, grid, number in (("x", "sc", 3), ("n", "sc", 6), ("ltt", "ltt", 6)):
            t0, dt, rows = self.grids[grid]
            last = t0 + (rows - 1) * dt
            inside = np.concatenate([[t0, last], np.linspace(t0, last, 77)])
            outside = np.array([t0 - 9 * dt, t0 - 1.5 * dt, t0 - 0.99 * dt, t0 - 0.01 * dt,
                                last + 0.01 * dt, last + 0.99 * dt, last + 1.5 * dt, last + 9 * dt])
            for i in range(number):
                with self.subTest(table=what, column=i):
                    table = self.tables[what][:, i].reshape(rows, -1)
                    want = np.stack([np.interp(inside, t0 + dt * np.arange(rows), c) for c in table.T], axis=-1)
                    np.testing.assert_allclose(read(what, inside, i), want, rtol=0, atol=1e-13)
                    np.testing.assert_array_equal(read(what, outside, i), np.zeros((outside.size, table.shape[1])))

    def test_compiled(self):
        names = dict(x="get_pos_wrap", n="get_normal_unit_vec_wrap", ltt="get_light_travel_time_wrap")
        self.check(lambda what, t, i: self.native(names[what], t, i + 1 if what == "x" else self.links[i]))

    @unittest.skipIf(OrbitsWrapJAX is None, "needs jax")
    def test_jax(self):
        wrap = OrbitsWrapJAX(*self.args)
        read = dict(x=lambda t, i: wrap.get_pos(t, i + 1), n=lambda t, i: wrap.get_n(t, self.links[i]),
                    ltt=lambda t, i: wrap.get_light_travel_time(t, self.links[i])[:, None])
        self.check(lambda what, t, i: np.asarray(read[what](t, i)))


class ConstellationAnglesTest(unittest.TestCase):
    """Without positions there are no angles: a time outside is moved to the nearer end, or refused."""

    def test_both_ends(self):
        made = orbits()
        for end, outside in ((FIRST, FIRST - 300.0), (LAST, LAST + 300.0), (LAST, LAST + 1.0e6)):
            with self.subTest(outside=outside):
                self.assertEqual(made.get_constellation_angles(outside), made.get_constellation_angles(end))
                self.assertNotEqual(made.get_constellation_angles(end), (0.0, 0.0))
                with self.assertRaisesRegex(ValueError, "outside"):
                    made.get_constellation_angles(np.array([FIRST, outside]))


class GridTest(unittest.TestCase):
    """The compiled code knows only the start and the step: every row has to lie on a step."""

    def test_equal_steps_as_far_as_the_file_goes(self):
        for cls in (EqualArmlengthOrbits, ESAOrbits):
            for t0 in (0.0, 1.0e7):
                for settings in (dict(linear_interp_setup=False, dt=7000.0), dict(linear_interp_setup=True)):
                    with self.subTest(cls=cls.__name__, t0=t0, **settings), \
                            mock.patch.object(detector, "LINEAR_INTERP_TIMESTEP", 7000.0):
                        made = cls(force_backend="cpu", t0=t0, **settings)
                        t, t_file = np.asarray(made.t), made.t_base
                        np.testing.assert_array_equal(t, t0 + 7000.0 * np.arange(t.size))
                        self.assertLessEqual(t[-1], t_file[-1])
                        self.assertGreater(t[-1] + 7000.0, t_file[-1])

    def test_a_file_that_ends_on_a_step(self):
        made = EqualArmlengthOrbits(force_backend="cpu", linear_interp_setup=False, dt=86400.0)
        np.testing.assert_array_equal(made.t, made.t_base)

    def test_positions_in_the_last_interval(self):
        made = ESAOrbits(force_backend="cpu", linear_interp_setup=False, dt=7000.0)
        t = made.t[-1] - np.array([10.0, 1000.0, 3500.0, 6000.0])
        want = CubicSpline(made.t_base, made.x_base[:, 0])(t)
        got = np.asarray(made.get_pos(t, np.ones(t.size, dtype=np.int32)))
        self.assertLess(np.abs(got - want).max(), 1.0e5)          # a straight line for 7000 s: 40 km


class OnTheFlyTest(unittest.TestCase):
    """The TDI channels that are computed sample by sample."""

    def compare(self, channels):
        """``channels(orbits, t)`` with short tables against those with long ones."""
        t = times()
        want = channels(orbits(before=20, after=20), t)
        self.assertGreater(np.abs(want).max(axis=-1).min(), 0.0)
        inside = (t >= FIRST) & (t <= LAST)
        for name, table in (("both tables", orbits()), ("the light travel times", longer_positions())):
            with self.subTest(short=name):
                error = np.abs(channels(table, t) - want) / np.abs(want).max()
                self.assertLess(error[..., inside].max(), 1e-6)         # 1e-7 in the first 70 s, rows 600 s apart
                self.assertLess(error[..., inside & (t > FIRST + 75.0)].max(), 1e-8)
                np.testing.assert_array_equal(channels(table, t)[..., ~inside], 0.0)
        # a sample reads the rows next to it, and no others
        t = LAST - 20 * STEP + np.array([0.0, 100.0, 700.0])
        np.testing.assert_array_equal(channels(orbits_known_from(t[0] - 80.0, t[-1]), t), channels(orbits(), t))

    def test_from_splines(self):
        t_in = np.arange(FIRST - 1.0e4, LAST + 1.0e4, 100.0)
        amp, phase = np.ones((1, t_in.size)), 2 * np.pi * 3e-3 * (t_in - FIRST)[None]

        def channels(table, t):
            out = TDTDIonTheFly(t, amp, phase, 1.0, 1, t_input=t_in, orbits=table, force_backend="cpu",
                                tdi_config="2nd generation")(*SKY.values(), return_spline=False)
            return np.asarray(out.tdi_amp)[0] * np.exp(-1j * np.asarray(out.tdi_phase)[0])

        self.compare(channels)

    def test_from_the_dense_output_of_a_trajectory(self):
        knots = np.linspace(FIRST - 1.0e4, LAST + 1.0e4, 6)
        phases = np.zeros((1, 5, 3, 8))                     # phase = first coefficient + x * second one
        rate = 2 * np.pi * 1.5e-3 * (knots[1] - knots[0])
        phases[0, :, 0, 0], phases[0, :, 0, 1] = rate * np.arange(5), rate
        amp = np.zeros((1, 5, 4))
        amp[..., 0] = 1.0

        def channels(table, t):
            kernel = TDDenseTDIonTheFly(
                t[None], np.array([0, 1]), np.array([[2, 0, 0]]), knots[None], np.array([6]), phases, amp, 0 * amp,
                amp_factor=0.5, tdi_config=TDIConfig("2nd generation", force_backend="cpu"), orbits=table,
                force_backend="cpu")
            return np.asarray(kernel.channels(np.array([list(SKY.values())]), sum_subs=True))[0]

        self.compare(channels)

    @unittest.skipIf(OrbitsWrapJAX is None, "needs jax")
    def test_jax(self):
        import jax
        import jax.numpy as jnp

        from lisatools.jax.configure import configure_jax
        from lisatools.jax.response.base import JaxAmpPhaseSource
        from lisatools.jax.response.projection import get_sky_vectors, get_tdi_Xf_single
        from lisatools.jax.response.tdi_config import TDIConfigWrapJAX

        configure_jax()                                             # 64-bit numbers, before the first array

        class Wave(JaxAmpPhaseSource):
            n_params, inc_index, psi_index, lam_index, beta_index = 4, 0, 1, 2, 3

            def amplitude(self, t, params):
                return jnp.ones_like(t)

            def phase(self, t, params):
                return 2 * jnp.pi * 3e-3 * (t - FIRST)

        tdi = TDIConfigWrapJAX(*TDIConfig("2nd generation", force_backend="cpu").pytdiconfig_args)
        params = jnp.array(list(SKY.values()))

        def samples(params, table, t):
            return get_tdi_Xf_single(t, params, Wave(), OrbitsWrapJAX(*table.pycppdetector_args), tdi,
                                     *get_sky_vectors(params, Wave()))

        self.compare(lambda table, t: np.asarray(samples(params, table, jnp.asarray(t))).T)
        slope = jax.grad(lambda p: jnp.sum(jnp.abs(samples(p, orbits(), jnp.asarray(times()))) ** 2))(params)
        self.assertTrue(np.all(np.isfinite(slope)))


class TimeDomainResponseTest(unittest.TestCase):
    """The response to a waveform in the time domain: first the six links, then TDI from them."""

    DT, ORDER, POINTS = 10.0, 25, 3000

    def run_response(self, table, t0):
        t = self.DT * np.arange(self.POINTS)
        response = pyResponseTDI(1.0 / self.DT, self.POINTS, orbits=table, order=self.ORDER, tdi="2nd generation",
                                 tdi_chan="XYZ", force_backend="cpu")
        # without the step that cuts off the waveform at the end of the orbits
        with mock.patch.object(pyResponseTDI, "_data_time_check", lambda self, t, wave, t0: (t, wave)):
            response.get_projections(np.exp(-2j * np.pi * 3e-3 * t), SKY["lam"], SKY["beta"], t0=t0, t_buffer=10000.0)
        tdi = np.stack([np.asarray(c) for c in response.get_tdi_delays()])
        edge = response.projections_start_ind, response.tdi_start_ind
        return t0 + t, np.asarray(response.y_gw_flat).reshape(6, -1), tdi, edge

    def test_both_ends(self):
        # the computed samples start 10000 s after t0 and end 10000 s before the end of the waveform
        half = (self.ORDER + 1) // 2 * self.DT                            # the reach of the interpolation
        for name, table, t0 in (("start", orbits(), FIRST - 15000.0), ("end", orbits(), LAST - 15000.0),
                                ("start of the light travel times", longer_positions(), FIRST - 15000.0)):
            with self.subTest(name):
                t, links, tdi, edge = self.run_response(table, t0)
                _, links_long, tdi_long, _ = self.run_response(orbits(before=60, after=60), t0)
                # the links go on as far as the samples of TDI at the ends need them
                for got, want, cut, far in ((links, links_long, edge[0], 100.0 + half), (tdi, tdi_long, edge[1], 0.0)):
                    computed = np.zeros(t.size, dtype=bool)
                    computed[cut:-cut] = True
                    inside = computed & (t >= FIRST) & (t <= LAST)
                    outside = computed & ((t < FIRST - far) | (t > LAST + far))
                    self.assertGreater(inside.sum(), 100)
                    self.assertGreater(outside.sum(), 100)
                    self.assertGreater(np.abs(want[:, computed]).max(axis=-1).min(), 0.0)
                    error = np.abs(got - want) / np.abs(want).max()
                    self.assertLess(error[:, inside].max(), 1e-5)
                    self.assertLess(error[:, inside & (t > FIRST + 75.0 + half) & (t < LAST - half)].max(), 1e-8)
                    np.testing.assert_array_equal(got[:, outside], 0.0)

    def test_a_sample_reads_only_the_rows_next_to_it(self):
        t0 = FIRST + 20 * STEP
        known = self.run_response(orbits_known_from(t0, t0 + self.DT * self.POINTS), t0)
        for got, want in zip(known[1:3], self.run_response(orbits(), t0)[1:3]):
            self.assertGreater(np.abs(want).max(), 0.0)
            np.testing.assert_array_equal(got, want)


@unittest.skipIf(GBWDMComputations is None, "requires gbgpu")
class SplinedOrbitsTest(unittest.TestCase):
    """The kernels that read the orbits from splines over a chunk give what the tables themselves give."""

    class Data(list):
        """Data and inverse noise matrix of one state."""

    SPAN = 32 * 64 * 15.0

    def inner_products(self, t0, nodes, table):
        from lisatools.domains import WDMSettings

        Nf, Nt, dt = 32, 64, 15.0
        settings = WDMSettings(Nf, Nt, dt, t0=t0, force_backend="cpu")
        comp = GBWDMComputations(settings, t_ref=t0, Nt_sub=32, n_pad=4, N_sparse=64, N_cp_orbit=nodes,
                                 tukey_alpha=0.0, orbits=table, tdi_config="2nd generation", force_backend="cpu")
        comp.convert_to_ra_dec = False
        active = (3, int(settings.ind_max_f) + 1 - int(settings.ind_min_f), Nt)
        holder = self.Data([0])
        holder.linear_data_arr = [np.random.default_rng(5).normal(size=active).ravel()]
        holder.linear_psd_arr = [(np.eye(3)[:, :, None, None] * np.ones(active[1:])).ravel()]
        params = np.array([[1.0, 8e-3, 0.0, 0.0, 1.2, 0.7, 0.4, 2.0, 0.5]])
        comp.get_ll_wdm(params, holder)
        return np.array([comp.d_h_out[0], comp.h_h_out[0]])

    def test_data_that_start_or_end_with_the_tables(self):
        """Every sample counts, the first one too, whose light comes from before the first row."""
        for name, t0 in (("start", FIRST), ("30 s later", FIRST + 30.0), ("end", LAST - self.SPAN)):
            for nodes in (0, 32):
                with self.subTest(name, nodes=nodes):
                    want = self.inner_products(t0, nodes, orbits(before=20, after=20))
                    self.assertGreater(want[1], 0.0)
                    np.testing.assert_allclose(self.inner_products(t0, nodes, orbits()), want, rtol=1e-6)

    def test_chunks_that_reach_over_an_end(self):
        for name, t0 in (("start", FIRST - 5000.0), ("end", LAST - self.SPAN + 5000.0)):
            with self.subTest(name):
                want = self.inner_products(t0, 0, orbits())
                self.assertGreater(want[1], 0.0)
                np.testing.assert_allclose(self.inner_products(t0, 32, orbits()), want, rtol=1e-6)

    def test_a_chunk_reads_only_its_rows(self):
        t0 = FIRST + 20 * STEP
        for nodes in (0, 32):
            np.testing.assert_array_equal(
                self.inner_products(t0, nodes, orbits_known_from(t0 - 80.0, t0 + self.SPAN)),
                self.inner_products(t0, nodes, orbits()))


if __name__ == "__main__":
    unittest.main()

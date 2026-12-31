"""The orbits are in the frame that they say.

The packaged orbit files are ecliptic, and the files of Mojito are ICRS. Whichever frame is asked
for, the positions, velocities and unit vectors must have it, and the response to a source must not
depend on it once the sky position and the polarization of the source are in that frame as well.
"""

import copy
import importlib.util
import os
import pickle
import shutil
import tempfile
import types
import unittest
import warnings
from unittest import mock

import h5py
import numpy as np

from lisatools import detector
from lisatools.detector import EqualArmlengthOrbits, ESAOrbits, L1Orbits, Orbits
from lisatools.sources.utils import ecliptic_to_icrs
from lisatools.utils.constants import AU_SI, EPS_RAD

DAY = 86400.0
#: A small grid inside both files.
GRID = dict(t_arr=np.arange(20 * DAY, 400 * DAY, 0.25 * DAY), linear_interp_setup=False,
            force_backend="cpu")


def rotated(vectors):
    """Ecliptic vectors in ICRS, by the angles and not by a matrix."""
    size = np.linalg.norm(vectors, axis=-1)
    lon = np.arctan2(vectors[..., 1], vectors[..., 0])
    ra, dec = ecliptic_to_icrs(lon, np.arcsin(vectors[..., 2] / size))
    return size[..., None] * np.stack(
        [np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)], axis=-1)


class PackagedOrbitsTest(unittest.TestCase):
    def test_the_centre_moves_in_the_ecliptic(self):
        for cls in (EqualArmlengthOrbits, ESAOrbits):
            with self.subTest(cls.__name__):
                orbits = cls(**GRID)
                self.assertEqual(orbits.frame, "ecliptic")
                height = orbits.x.mean(axis=1)[:, 2] / AU_SI
                self.assertLess(np.abs(height).max(), 3e-4)
                height = cls(frame="icrs", **GRID).x.mean(axis=1)[:, 2] / AU_SI
                self.assertAlmostEqual(height.max(), np.sin(EPS_RAD), delta=1e-3)
                self.assertAlmostEqual(height.min(), -np.sin(EPS_RAD), delta=1e-3)

    def test_all_vectors_turn_once_and_the_travel_times_do_not_change(self):
        for cls in (EqualArmlengthOrbits, ESAOrbits):
            ecliptic, icrs = cls(**GRID), cls(frame="icrs", **GRID)
            for name in ("x", "v", "n"):
                with self.subTest(f"{cls.__name__}.{name}"):
                    want = rotated(getattr(ecliptic, name))
                    np.testing.assert_allclose(getattr(icrs, name), want, rtol=0, atol=1e-12 * np.abs(want).max())
            np.testing.assert_array_equal(icrs.ltt, ecliptic.ltt)

    def test_the_other_queries(self):
        ecliptic, icrs = ESAOrbits(**GRID), ESAOrbits(frame="icrs", **GRID)
        t = np.linspace(21 * DAY, 390 * DAY, 50)
        np.testing.assert_allclose(icrs.get_pos(t, 2), rotated(ecliptic.get_pos(t, 2)), rtol=0, atol=1.0)
        np.testing.assert_allclose(icrs.get_normal_unit_vec(t, 13), rotated(ecliptic.get_normal_unit_vec(t, 13)),
                                   rtol=0, atol=1e-11)
        for a, b in zip(icrs.get_constellation_angles(t), ecliptic.get_constellation_angles(t)):
            np.testing.assert_allclose(a, b, rtol=0, atol=1e-10)

    def test_the_rotation_is_that_of_astropy(self):
        try:
            import astropy  # noqa: F401
        except ImportError:
            self.skipTest("needs astropy")
        icrs = EqualArmlengthOrbits(frame="icrs", **GRID).x[::50]
        with_astropy = detector.icrs_to_ecliptic(icrs)
        ours = EqualArmlengthOrbits(**GRID).x[::50]
        off = np.linalg.norm(with_astropy - ours, axis=-1) / np.linalg.norm(ours, axis=-1)
        self.assertLess(np.degrees(off.max()) * 3600, 0.1)      # arcseconds


class OneFrameTest(unittest.TestCase):
    def test_in_frame(self):
        orbits = EqualArmlengthOrbits(t0=5.0, **GRID)
        self.assertIs(orbits.in_frame("ecliptic"), orbits)
        x = orbits.x.copy()
        icrs = orbits.in_frame("icrs")
        self.assertEqual((orbits.frame, icrs.frame, icrs.t0), ("ecliptic", "icrs", 5.0))
        np.testing.assert_array_equal(icrs.t, orbits.t)
        np.testing.assert_allclose(icrs.x, rotated(x), rtol=0, atol=1.0)
        np.testing.assert_array_equal(orbits.x, x)
        np.testing.assert_array_equal(icrs.in_frame("ecliptic").x, x)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            orbits.configure(dt=DAY)
        np.testing.assert_array_equal(orbits.in_frame("icrs").t, orbits.t)
        with self.assertRaisesRegex(ValueError, "in_frame"):
            orbits.frame = "icrs"
        with self.assertRaisesRegex(ValueError, "'galactic'"):
            orbits.in_frame("galactic")

    def test_copies_keep_the_frame(self):
        for used in (False, True):
            orbits = EqualArmlengthOrbits(frame="icrs", **GRID)
            if used:
                orbits.x
            for other in (copy.deepcopy(orbits), pickle.loads(pickle.dumps(orbits)),
                          EqualArmlengthOrbits(**{**orbits.kwargs, **GRID})):
                self.assertEqual(other.frame, "icrs")
                np.testing.assert_array_equal(other.x, orbits.x)

    def test_the_cache_of_configured_orbits_keeps_the_frames_apart(self):
        from lisatools.response import tdionfly

        with mock.patch.dict(tdionfly._ORBITS_CONFIGURED_CACHE, clear=True):
            for frame in ("ecliptic", "icrs", "ecliptic", "icrs"):
                got = tdionfly._get_configured_orbits(EqualArmlengthOrbits(frame=frame, **GRID))
                self.assertEqual(got.frame, frame)
                height = np.abs(got.x.mean(axis=1)[:, 2]).max() / AU_SI
                self.assertAlmostEqual(height, 0.0 if frame == "ecliptic" else np.sin(EPS_RAD), delta=1e-3)
            self.assertEqual(len(tdionfly._ORBITS_CONFIGURED_CACHE), 2)


class FileFrameTest(unittest.TestCase):
    """Files whose data are not what one expects."""

    def file(self, turn):
        folder = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, folder)
        path = os.path.join(folder, "orbits.h5")
        shutil.copy(EqualArmlengthOrbits(force_backend="cpu").filename, path)
        with h5py.File(path, "a") as f:
            for name in ("x", "v", "n"):
                f["tcb"][name][...] = turn(f["tcb"][name][:])
        return path

    def test_a_file_in_icrs(self):
        path = self.file(rotated)
        packaged = EqualArmlengthOrbits(**GRID).x
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            np.testing.assert_allclose(Orbits(path, **GRID).x, packaged, rtol=0, atol=1.0)
            icrs = Orbits(path, frame="icrs", **GRID)
        with h5py.File(path) as f:
            np.testing.assert_array_equal(icrs.x_base, f["tcb"]["x"][:])
        np.testing.assert_allclose(icrs.x, rotated(packaged), rtol=0, atol=1.0)

    def test_a_file_in_no_known_frame_gives_a_warning(self):
        path = self.file(lambda a: a[..., [2, 0, 1]])
        with self.assertWarnsRegex(UserWarning, "neither that of ecliptic nor that of ICRS"):
            orbits = Orbits(path, frame="icrs", **GRID)
        with h5py.File(path) as f:
            np.testing.assert_array_equal(orbits.x_base, f["tcb"]["x"][:])


def mojito_file(x, v):
    """What ``L1Orbits`` reads of a Mojito file."""
    t = np.arange(len(x)) * DAY
    clock = types.SimpleNamespace(t=lambda s=slice(None): t[s], dt=DAY)
    return mock.MagicMock(**{"__enter__.return_value": types.SimpleNamespace(
        ltts=types.SimpleNamespace(ltts=np.full((len(x), 6), 8.3), time_sampling=clock),
        orbits=types.SimpleNamespace(positions=x, velocities=v, time_sampling=clock))})


class MojitoOrbitsTest(unittest.TestCase):
    def setUp(self):
        packaged = EqualArmlengthOrbits(frame="icrs", force_backend="cpu")
        self.x, self.v = packaged.x_base[:30], packaged.v_base[:30]

    def make(self, x, v, **kwargs):
        with mock.patch.object(L1Orbits, "open", lambda _: mojito_file(x, v)), \
                mock.patch.object(L1Orbits, "filename", "mojito.h5"):
            return L1Orbits("mojito.h5", force_backend="cpu", linear_interp_dt=0.25 * DAY, **kwargs)

    def test_icrs_is_the_default_and_the_file_unchanged(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            orbits = self.make(self.x, self.v)
        self.assertEqual(orbits.frame, "icrs")
        np.testing.assert_array_equal(orbits.x_base, self.x)
        np.testing.assert_array_equal(orbits.v_base, self.v)
        self.assertIs(orbits.in_frame("icrs"), orbits)

    def test_ecliptic(self):
        try:
            import astropy  # noqa: F401
        except ImportError:
            self.skipTest("needs astropy")
        orbits = self.make(self.x, self.v, frame="ecliptic")
        np.testing.assert_array_equal(orbits.x_base, detector.icrs_to_ecliptic(self.x))
        self.assertLess(np.abs(orbits.x_base.mean(axis=1)[:, 2]).max() / AU_SI, 1e-5)

    def test_a_file_that_is_not_icrs_gives_a_warning(self):
        ecliptic = EqualArmlengthOrbits(force_backend="cpu")
        with self.assertWarnsRegex(UserWarning, "ICRS"):
            self.make(ecliptic.x_base[:30], ecliptic.v_base[:30])


class ResponseTest(unittest.TestCase):
    """One source in both frames."""

    T0, SPAN = 30 * DAY, 300 * DAY
    LAM, BETA, PSI = 1.9, -0.7, 0.4

    @classmethod
    def setUpClass(cls):
        cls.orbits = {frame: ESAOrbits(
            frame=frame, t_arr=np.arange(29 * DAY, 331 * DAY, 600.0), linear_interp_setup=False,
            force_backend="cpu") for frame in ("ecliptic", "icrs")}
        cls.sky = {"ecliptic": (cls.LAM, cls.BETA, cls.PSI), "icrs": ecliptic_to_icrs(cls.LAM, cls.BETA, cls.PSI)}

    def on_the_fly(self, frame, sky):
        import gbgpu  # noqa: F401  (its backend)

        from lisatools.response.tdiconfig import TDIConfig
        from lisatools.response.tdionfly import GBTDIonTheFly

        lam, beta, psi = self.sky[sky]
        generator = GBTDIonTheFly(
            np.linspace(self.T0, self.T0 + self.SPAN, 500), self.SPAN, self.T0, 0.1, 1,
            tdi_config=TDIConfig("2nd generation", force_backend="cpu"), orbits=self.orbits[frame],
            tdi_chan="XYZ", force_backend="cpu")
        out = generator(*[np.array([p]) for p in (1e-22, 4e-3, 1e-17, 0.0, 0.3, 1.1, psi, lam, beta)])
        return np.asarray(out.tdi_amp * np.exp(-1j * (out.tdi_phase + out.phase_ref[:, None])))

    def in_time(self, frame, sky):
        from lisatools.response.directresponse import pyResponseTDI

        lam, beta, psi = self.sky[sky]
        dt, n = 10.0, 20000
        t = np.arange(n) * dt
        wave = 1e-22 * (np.cos(2 * np.pi * 4e-3 * t) + 0.4j * np.sin(2 * np.pi * 4e-3 * t))
        response = pyResponseTDI(1 / dt, n, orbits=self.orbits[frame], order=20, tdi="2nd generation",
                                 tdi_chan="XYZ", force_backend="cpu")
        response.get_projections(wave * np.exp(2j * psi), lam, beta, t0=self.T0, t_buffer=1e4)
        return np.asarray(response.get_tdi_delays())[:, 2000:-2000]

    def test_the_same_source_in_both_frames(self):
        for response in (self.on_the_fly, self.in_time):
            with self.subTest(response.__name__):
                if response == self.on_the_fly and importlib.util.find_spec("gbgpu") is None:
                    self.skipTest("needs gbgpu")
                a, b = response("ecliptic", "ecliptic"), response("icrs", "icrs")
                self.assertLess(np.abs(a - b).max(), 1e-6 * np.abs(a).max())
                # the angles of one frame with the orbits of the other are another source
                wrong = response("ecliptic", "icrs")
                self.assertGreater(np.abs(a - wrong).max(), 0.1 * np.abs(a).max())


class FitsUseTheFrameOfTheirSkyAnglesTest(unittest.TestCase):
    def test_the_engine_turns_the_orbits(self):
        from lisatools.globalfit.engine import GeneralSetup

        for given, frame, want in ((None, "icrs", "icrs"), (None, None, "ecliptic"),
                                   (ESAOrbits(force_backend="cpu"), "icrs", "icrs"),
                                   (ESAOrbits(force_backend="cpu", frame="icrs"), "ecliptic", "ecliptic")):
            setup = types.SimpleNamespace(orbits=given, gpu_orbits=given, orbits_frame=frame, logger=mock.Mock(),
                                          force_backend="cpu", gpu_backend="cuda12x")
            GeneralSetup.init_orbit_information(setup)
            self.assertEqual((setup.orbits.frame, setup.gpu_orbits.frame), (want, want))
            if given is not None:
                self.assertIsInstance(setup.orbits, ESAOrbits)

    def test_synthetic_data_have_the_orbits_of_the_templates(self):
        from lisatools.globalfit.stock.erebor.fit import EreborFit

        settings = types.SimpleNamespace(orbits=None, gpu_orbits=None, orbits_frame="icrs")
        orbits = EreborFit.synthetic_data_orbits(settings, "cpu")
        self.assertEqual((type(orbits), orbits.frame), (EqualArmlengthOrbits, "icrs"))
        settings.orbits = ESAOrbits(**GRID)
        orbits = EreborFit.synthetic_data_orbits(settings, "cpu")
        self.assertEqual((type(orbits), orbits.frame), (ESAOrbits, "icrs"))
        np.testing.assert_array_equal(orbits.t, GRID["t_arr"])

    def test_synthetic_binaries_are_where_their_angles_say(self):
        if importlib.util.find_spec("gbgpu") is None:
            self.skipTest("needs gbgpu")
        from lisatools.globalfit.stock.erebor.injections import SyntheticGBProcessingStep

        row = np.array([1e-22, 4e-3, 1e-16, 0.0, 0.3, 1.1, 0.4, 1.9, -0.7])     # ..., psi, lam, beta
        other = row.copy()
        other[7], other[8], other[6] = ecliptic_to_icrs(row[7], row[8], row[6])
        grid = dict(t_arr=np.arange(DAY, 14 * DAY, 600.0), linear_interp_setup=False, force_backend="cpu")
        ecliptic, icrs = (
            SyntheticGBProcessingStep(4 * DAY, 10.0, 5 * DAY, params[None], orbits=EqualArmlengthOrbits(
                frame=frame, **grid), verbose=False).data
            for params, frame in ((row, "ecliptic"), (other, "icrs")))
        self.assertLess(np.abs(icrs - ecliptic).max(), 1e-6 * np.abs(ecliptic).max())

    def test_an_emri_uses_icrs_orbits(self):
        try:
            from lisatools.sources.emri.emritdionfly import EMRITDIonFly
        except ImportError:
            self.skipTest("needs FastEMRIWaveforms")
        orbits = EqualArmlengthOrbits(**GRID)
        for frame, want in (("icrs_special", "icrs"), ("ecliptic", "ecliptic")):
            fly = EMRITDIonFly(None, orbits, None, 10.0, DAY, 0.0, frame=frame)
            self.assertEqual(fly.orbits.frame, want)


if __name__ == "__main__":
    unittest.main()

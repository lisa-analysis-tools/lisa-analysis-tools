"""What a store says about its run: written once, never changed, and complete enough to go on."""

import contextlib
import hashlib
import io
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import h5py
import numpy as np
import pandas

from lisatools.cmd.store import main
from lisatools.detector import EqualArmlengthOrbits, ESAOrbits
from lisatools.domains import WDMSettings
from lisatools.globalfit import run_record
from lisatools.globalfit import store as store_module
from lisatools.globalfit.engine import array_digest
from lisatools.globalfit.run_record import (LEFT_OUT, check_data, check_log_like, copy_for_sharing,
                                            write_run)
from lisatools.globalfit.store import NotInStore, open_store
from lisatools.globalfit.store_record import (
    INFORMATION,
    MUST_MATCH,
    differences,
    fingerprint,
    read_record,
    records,
    share_record,
    write_record,
)
from lisatools.sensitivity import GalForTimeModulation
from tests import _stores
from tests._stores import a_run, everything, make_older, make_store, open_backend

ROOT = pathlib.Path(__file__).resolve().parents[1]


def setUpModule():
    patch = mock.patch.object(store_module, "QUIET", 0.0)
    patch.start()
    unittest.addModuleCleanup(patch.stop)


class Folder(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.folder)
        self.path = os.path.join(self.folder, "fit_testing.h5")

    @contextlib.contextmanager
    def file(self, mode="r"):
        with h5py.File(self.path, mode) as f:
            yield f["global_fit"] if "global_fit" in f else f


class PartsTest(Folder):
    """One function writes any part, one reads it."""

    CONTENT = {
        "number": 3, "real": 0.1, "yes": True, "nothing": None, "word": "µ-arc",
        "text": "two\nlines", "long": "x" * 70_000, "words": ["a", "b"],
        "array": np.arange(12.0).reshape(3, 4), "flags": np.array([True, False]),
        "table": [{"name": "f0", "low": 1.0, "n": 1, "on": True}, {"name": "", "low": np.nan, "n": 2,
                                                                 "on": False}],
        "inner": {"a": 1, "b": np.arange(1000.0)}}

    def test_what_is_written_is_read(self):
        with self.file("w") as f:
            write_record(f, "a/b", self.CONTENT, "All kinds", must_match=True,
                         units={"real": "s", "array": "Hz"}, axes={"array": "time, link"})
            stored = read_record(f, "a/b")
            np.testing.assert_equal(stored, self.CONTENT)
            self.assertEqual({k: type(v) for k, v in stored.items()},
                             {k: type(v) for k, v in self.CONTENT.items()})
            for name, content in (("text", "line\nline"), ("array", np.eye(3)), ("words", ["u"])):
                write_record(f, name, content, "One thing")
                np.testing.assert_equal(read_record(f, name), content)
            node = f["record/a/b"]
            self.assertEqual((node["array"].attrs["units"], node["array"].attrs["axes"],
                              node.attrs["real, unit"]), ("Hz", "time, link", "s"))
            self.assertTrue(h5py.check_string_dtype(node["long"].dtype).encoding == "utf-8")
            self.assertIsNone(read_record(f, "a/c"))
            listed = {part["path"]: part for part in records(f)}
            self.assertEqual(list(listed), ["a/b", "array", "text", "words"])
            self.assertEqual((listed["a/b"]["use"], listed["text"]["use"]), (MUST_MATCH, INFORMATION))

    def test_the_fingerprint(self):
        reordered = dict(reversed(self.CONTENT.items()))
        self.assertEqual(fingerprint(self.CONTENT), fingerprint(reordered))
        self.assertEqual(fingerprint({"a": (1, 2)}), fingerprint({"a": np.array([1, 2])}))
        for change in ({"number": 3.0}, {"real": 0.1 + 1e-16}, {"words": ["ab"]}, {"yes": 1},
                       {"array": np.arange(12.0).reshape(4, 3)}, {"nothing": ""}):
            self.assertNotEqual(fingerprint({**self.CONTENT, **change}), fingerprint(self.CONTENT),
                                change)

    def test_damage_is_noticed(self):
        def number(f):
            f["record/a/array"][1, 2] += 1e-12

        def attribute(f):
            f["record/a"].attrs["number"] = 4

        def missing(f):
            del f["record/a/inner/b"]

        for plant in (number, attribute, missing):
            with self.subTest(plant.__name__), self.file("w") as f:
                write_record(f, "a", self.CONTENT, "All kinds")
                plant(f)
                with self.assertRaisesRegex(ValueError, "/record/a in .* is damaged"):
                    read_record(f, "a")

    def test_nothing_is_rewritten(self):
        with self.file("w") as f:
            write_record(f, "a", {"x": 1}, "First")
            with self.assertRaisesRegex(ValueError, "not rewritten"):
                write_record(f, "a", {"x": 2}, "Second")
            self.assertEqual(read_record(f, "a"), {"x": 1})

    def test_a_part_that_a_crash_cut_off(self):
        """It counts as missing and is written again; the complete parts inside it stay."""
        with self.file("w") as f:
            write_record(f, "a/inside", "text", "Complete")
            f["record/a"].attrs["old"] = 1
            f["record/a/half"] = np.arange(3)
            self.assertIsNone(read_record(f, "a"))
            write_record(f, "a", {"x": 1}, "Again")
            self.assertEqual((read_record(f, "a"), read_record(f, "a/inside")), ({"x": 1}, "text"))
            f["record/b"] = 5
            write_record(f, "b", {"x": 1}, "Again")
            self.assertEqual(read_record(f, "b"), {"x": 1})

    def test_differences(self):
        old = {"a": 1, "b": {"c": np.arange(3)}, "d": '{"x": 1, "y": [1, 2]}', "gone": 1}
        new = {"a": 1, "b": {"c": np.arange(4)}, "d": '{"x": 1, "y": [1, 3]}', "new": "z"}
        self.assertEqual(differences(old, old), [])
        lines = differences(old, new, "here")
        self.assertEqual([line.split(":")[0] for line in lines],
                         ["here.b.c", "here.d.y", "here.gone", "here.new"])
        self.assertEqual(lines[1:], ["here.d.y: array (2,) " + fingerprint(np.array([1, 2]))
                                     + " -> array (2,) " + fingerprint(np.array([1, 3])),
                                     "here.gone: 1 -> (not set)", "here.new: (not set) -> z"])

    def test_a_second_name_takes_no_space(self):
        with self.file("w") as f:
            write_record(f, "a", np.random.default_rng(1).random(10_000), "Numbers")
        size = os.path.getsize(self.path)
        with self.file("a") as f:
            share_record(f, "b", "a")
        self.assertLess(os.path.getsize(self.path) - size, 3000)
        with self.file() as f:
            np.testing.assert_array_equal(read_record(f, "b"), read_record(f, "a"))


class RunTest(Folder):
    """A store that a run writes, and that is continued."""

    def again(self, first_row=None, names=_stores.NAMES, identity=_stores.IDENTITY, **run):
        """Start the run of the store once more, after a few rows."""
        backend = open_backend(self.path, names)
        for row in range(backend.iteration, first_row or backend.iteration + 1):
            _stores.save(backend, row, names)
        write_run(backend, a_run(names, **run), identity)

    def test_all_parts(self):
        make_store(self.path, 2, data={"start": 7.0})
        run = open_store(self.path)
        parts = run.record()
        self.assertEqual(set(parts.index[~parts.index.str.startswith("branches")]), {
            "README", "data/grid", "data/source", "data/orbits", "noise/model", "noise/settings",
            "sessions/000", "sessions/000/settings", "sessions/000/versions",
            "sessions/000/environment"})
        self.assertEqual(set(parts.index[parts.use == MUST_MATCH]),
                         {"data/grid", "noise/model", "branches/vgb/binaries"})
        self.assertTrue((parts.description.str.len() > 10).all())
        self.assertIn("lisatools_store", run.record("README"))
        source = run.record("data/source")
        self.assertEqual((source["start"], source["cadence"]), (7.0, 5.0))
        self.assertEqual(source["rms"].shape, (3,))
        for name, value in _stores.GRID.items():
            grid = run.record("data/grid")
            self.assertEqual({**grid, **grid["kwargs"]}[name], value)

        for name, branch in run.items():
            with self.subTest(name):
                priors, box = branch.priors(), np.array(_stores.RANGES[name], dtype=float)
                self.assertEqual(list(priors.index), branch.parameters())
                np.testing.assert_array_equal(priors[["low", "high"]], box)
                self.assertTrue((priors.prior == "uniform").all())
                self.assertEqual(dict(priors.unit), branch.units())
        self.assertEqual(run["gb"].units()["f0"], "mHz")
        self.assertEqual(run["gb"].units("physical")["f0"], "Hz")
        self.assertEqual(run["mbh"].units("physical")["m1"], "solar mass")
        self.assertEqual(run["galfor"].units()["log10_fk"], "log10(Hz)")
        self.assertEqual(set(run["line"].units().values()), {""})
        binaries = run.record("branches/vgb/binaries")
        self.assertEqual((binaries["source"], binaries["names"]), ("public", ["one", "two"]))
        with self.file() as f:                      # the edges are there once
            self.assertEqual(f["record/branches/gb/band_edges"], f["sub_backend/gb/band_edges"])

    def test_the_kinds_of_priors(self):
        from eryn.prior import ProbDistContainer
        from eryn.priors.analytical import UniformDistribution

        from lisatools.sampling.prior import LogUniformLinear

        class Joint:
            def rvs(self, size=1):
                return np.zeros((*np.atleast_1d(size), 2))

            def logpdf(self, x):
                return np.zeros(len(x))

        prior = ProbDistContainer({("alpha", "f0"): Joint(), "psi": UniformDistribution(0.0, 3.0),
                                   "Q": LogUniformLinear(1.0, 10.0)})
        order = ["f0", "psi", "Q", "alpha"]
        prior.reset_key_order(order)
        rows = run_record._parameter_table(order, [""] * 4, prior, {"psi": 3.0})
        self.assertEqual([row["prior"] for row in rows],
                         ["Joint of (alpha, f0)", "uniform", "uniform in the logarithm",
                          "Joint of (alpha, f0)"])
        np.testing.assert_equal([(row["low"], row["high"], row["period"]) for row in rows], [
            (np.nan, np.nan, np.nan), (0.0, 3.0, 3.0), (1.0, 10.0, np.nan), (np.nan,) * 3])
        rows = run_record._parameter_table(["a"], [""], None, None)      # a branch of someone else
        self.assertEqual(rows[0]["prior"], "NoneType")

    def test_programs_that_know_the_old_names(self):
        make_store(self.path, 1)
        with self.file() as f:
            self.assertEqual(f["domain_settings/args"].attrs["0"], _stores.GRID["Nf"])
            self.assertEqual(f["domain_settings"].attrs["class_name"], "WDMSettings")
            self.assertIn("window", f["domain_settings/kwargs"])
            self.assertEqual(f["noise_model_identity"].attrs["wdm_psd_method"], "fold")
        from lisatools.globalfit.stock.erebor.noise import read_noise_model_identity

        self.assertTrue(read_noise_model_identity(self.path)["galfor_log_sampling"])

    def test_a_continued_run_adds_a_session(self):
        with mock.patch.dict(os.environ, {"GB_NTEMPS": "4"}):
            make_store(self.path, 2)
            self.again(3)
        before = everything(self.path, without=())
        size = os.path.getsize(self.path)
        with mock.patch.dict(os.environ, {"GB_NTEMPS": "5"}):
            self.again(nwalkers=_stores.NWALKERS, random_seed=2,
                       branches={"mbh": {"transform": None}})
        after = everything(self.path, without=())
        self.assertGreater(len(before), 50)
        for name, content in before.items():
            if name.startswith(("/record/", "/domain", "/noise")) and name != "/record/sessions":
                self.assertEqual(after[name], content, name)
        run = open_store(self.path)
        sessions = run.sessions()
        self.assertEqual(list(sessions.first_iteration), [0, 3, 4])
        self.assertEqual(list(sessions.seed), [1, 1, 2])
        self.assertEqual(run.record("sessions/001/changes"), "nothing")
        changes = run.record("sessions/002/changes")
        self.assertIn("environment.GB_NTEMPS: 4 -> 5", changes)
        self.assertIn("branches/mbh.transform: mbh -> none", changes)
        self.assertEqual(run.settings(0), run.settings(1))
        self.assertIn("session", str(run))
        with self.file() as f:                      # what did not change is there once
            self.assertEqual(f["record/sessions/001/settings"], f["record/sessions/000/settings"])
            self.assertNotEqual(f["record/sessions/002/environment"],
                                f["record/sessions/001/environment"])
        self.assertLess(os.path.getsize(self.path) - size, 60_000)
        with self.assertRaisesRegex(NotInStore, "3 sessions"):
            run.settings(3)

    def test_a_store_from_before_the_record(self):
        """Continued, it gets one. Its rows and its groups stay as they were, to the last bit."""
        reference = os.path.join(self.folder, "reference.h5")
        table = GalForTimeModulation("modulation_unequal.dat", t0=5.0)
        delays = np.arange(8.0, 8.6, 0.1)
        identity = {**_stores.IDENTITY, "instrument_component": "UnequalArmInstrumentNoise",
                    "unequal_arm": True, "ltts_digest": array_digest(delays),
                    "galfor_modulation": "modulation_unequal.dat", "galfor_modulation_t0": 5.0,
                    "galfor_modulation_digest": array_digest(table._table())}
        noise = {"sensitivity_init_kwargs": {
            "instrument_component_kwargs": {"ltts": delays}, "galfor_modulation": table}}
        make_store(self.path, 3, records=False, identity=identity, **noise)
        shutil.copy(self.path, reference)
        run = open_store(self.path)
        self.assertEqual((len(run.record()), len(run.sessions())), (0, 0))
        with self.assertRaisesRegex(NotInStore, "light travel times"):
            run.noise_model()

        write_run(open_backend(self.path), a_run(**noise), identity)
        self.assertEqual(everything(self.path), everything(reference))
        run = open_store(self.path)
        self.assertEqual(run.record("sessions/000")["first_row"], 3)
        self.assertRegex(run.record("sessions/000")["earlier_rows"], "rows 0 to 2 .* not known")
        np.testing.assert_array_equal(run.record("noise/light_travel_times")["delays"], delays)
        np.testing.assert_array_equal(run.noise_model().galfor_modulation._table(), table._table())
        self.assertAlmostEqual(run["vgb"].samples(basis="physical").f0.iloc[0], 3.1e-3, 12)

        names = _stores.NAMES
        backend = open_backend(self.path, names)
        _stores.save(backend, 3, names)
        write_run(backend, a_run(**noise), identity)
        run = open_store(self.path)
        self.assertEqual(list(run.sessions().first_iteration), [3, 4])
        self.assertIsNone(run.record("sessions/001")["earlier_rows"])
        old = open_store(reference)
        for name in names:
            pandas.testing.assert_frame_equal(run[name].samples().query("iteration < 3"),
                                              old[name].samples())

    def test_the_grid_of_an_older_store_is_its_own(self):
        make_store(self.path, 2, ["psd"], records=False)
        wider = WDMSettings(**{**_stores.GRID, "min_freq": 0.02}, force_backend="cpu")
        write_run(open_backend(self.path, ["psd"]), a_run(["psd"], domain_settings=wider),
                  _stores.IDENTITY)
        self.assertEqual(open_store(self.path).domain_settings().min_freq,
                         WDMSettings(**_stores.GRID, force_backend="cpu").min_freq)

    def test_a_start_that_was_cut_off(self):
        make_store(self.path, 2, ["psd"])
        with self.file("a") as f:                   # everything but the end of a second session
            write_record(f, "sessions/001/settings", '{"left": "over"}', "A part")
            write_record(f, "sessions/001/files", "left over", "A part")
        self.assertEqual(len(open_store(self.path).sessions()), 1)
        self.again(names=["psd"])
        run = open_store(self.path)
        self.assertEqual(len(run.sessions()), 2)
        self.assertIn("general", run.settings(1))
        self.assertNotIn("sessions/001/files", run.record().index)

    def test_the_first_start_after_an_older_version_was_cut_off(self):
        make_store(self.path, 2, ["psd"], records=False)
        with self.file("a") as f:
            write_record(f, "README", "text", "What is where")
            f.create_group("record/data/grid/args")
        self.again(names=["psd"], first_row=2)
        run = open_store(self.path)
        self.assertRegex(run.record("sessions/000")["earlier_rows"], "rows 0 to 1 .* not known")
        self.assertEqual(run.record("data/grid")["Nf"], _stores.GRID["Nf"])

    def test_what_cannot_be_found_out_does_not_stop_a_run(self):
        """A missing orbit file, a damaged part, and settings that nobody can describe."""
        make_store(self.path, 2, ["psd"])
        with self.file("a") as f:
            f["record/branches/psd/physical_parameters"][0] = ("changed", "s")
        orbits = ESAOrbits(force_backend="cpu")
        orbits._filename = "/nowhere/orbits.h5"
        with self.assertLogs(run_record.logger, "WARNING") as logged, \
                mock.patch.object(run_record, "_settings", side_effect=RuntimeError("no")):
            self.again(names=["psd"], orbits=orbits)
        self.assertEqual(len(logged.output), 3, logged.output)
        run = open_store(self.path)
        self.assertEqual(len(run.sessions()), 2)
        self.assertEqual(len(run["psd"].samples()), 3 * _stores.NWALKERS)
        with self.assertRaisesRegex(ValueError, "is damaged"):
            run.record("branches/psd/physical_parameters")
        with self.assertRaisesRegex(NotInStore, "sessions/001/settings"):
            run.settings()


class DataTest(Folder):
    """A store goes on only with the data that it was made with."""

    def check(self, records=True, **now):
        make_store(self.path, 1, ["psd"], records=records)
        check_data(open_backend(self.path, ["psd"]), a_run(["psd"], **now).general_info)
        os.remove(self.path)

    def test_the_same_data_after_rounding(self):
        self.check()
        for size in (1e-12, 1e-7):
            self.check(data={"factor": 1 + size})

    def test_the_origin_of_the_grid_may_differ(self):
        """Building a fit sets it to 0 or to the start of the data, as it comes."""
        self.check(domain_settings=WDMSettings(**{**_stores.GRID, "t0": 7e6}, force_backend="cpu"))

    def test_other_data(self):
        for change, words in (({"data": {"factor": 1 + 1e-5}}, "rms of the channels"),
                              ({"data": {"start": 5.0}}, "start 0.0 -> 5.0"),
                              ({"data": {"duration": 1300.0}}, "duration"),
                              *(({"domain_settings": WDMSettings(**{**_stores.GRID, **limit},
                                                                 force_backend="cpu")}, words)
                                for limit, words in (({"min_freq": 0.02}, "min_freq 0.01 -> 0.02"),
                                                     ({"min_freq": None}, "min_freq 0.01 -> None"),
                                                     ({"max_freq": 0.05}, "max_freq None -> 0.05"),
                                                     ({"min_time": 100.0}, "min_time None -> 100.0")))):
            with self.subTest(words), self.assertRaisesRegex(ValueError, words) as caught:
                self.check(**change)
            self.assertIn("ON_OTHER_DATA=warn", str(caught.exception))
            os.remove(self.path)
            with self.assertLogs(run_record.logger, "WARNING") as logged:
                self.check(**change, on_other_data="warn")
            self.assertIn(words, logged.output[0])

    def test_an_older_store_says_only_its_grid(self):
        self.check(records=False, data={"factor": 2.0})
        with self.assertRaisesRegex(ValueError, "dt 5.0 -> 2.5"):
            self.check(records=False, domain_settings=WDMSettings(
                **{**_stores.GRID, "dt": 2.5}, force_backend="cpu"))


class LogLikeTest(Folder):
    """The log-likelihood of the last row, as it is stored and as a new start computes it."""

    def check(self, change, records=True, **general):
        make_store(self.path, 1, ["psd"], records=records)
        backend = open_backend(self.path, ["psd"])
        stored = np.array(backend.get_last_sample().log_like[0])
        try:
            check_log_like(backend, a_run(["psd"], **general).general_info, stored, stored + change)
        finally:
            os.remove(self.path)

    def test_the_largest_difference_is_always_logged(self):
        for records in (True, False):
            with self.assertLogs(run_record.logger, "INFO") as logged:
                self.check([1e-3, -0.25, 0.0], records, data_mode="synthetic")
            self.assertEqual([record.levelname for record in logged.records], ["INFO"])
            self.assertRegex(logged.output[0], r"is 0\.25, for walker 1")

    def test_a_run_is_warned_and_goes_on(self):
        """Real data, data that were compared, and a run that is told to go on."""
        for records, general in ((True, {"data_mode": "synthetic"}), (False, {"data_mode": "mojito"}),
                                 (False, {}), (False, {"data_mode": "synthetic", "on_other_data": "warn"})):
            for change in ([0.0, 0.0, -7.0], [0.0, 0.0, np.nan]):
                with self.subTest(records=records, **general), \
                        self.assertLogs(run_record.logger, "WARNING") as logged:
                    self.check(change, records, **general)
                self.assertRegex(logged.output[0], "for walker 2.*other data, other settings of the noise")

    def test_synthetic_data_that_the_store_does_not_name(self):
        with self.assertRaisesRegex(ValueError, "is 7, for walker 0.*did not record.*ON_OTHER_DATA=warn"):
            self.check([-7.0, 0.0, 0.0], records=False, data_mode="synthetic")


class OrbitsTest(Folder):
    def test_orbits_that_come_with_lisatools(self):
        for orbits in (ESAOrbits(force_backend="cpu", frame="ecliptic"),
                       EqualArmlengthOrbits(force_backend="cpu", armlength=2.4e9)):
            make_store(self.path, 1, ["psd"], orbits=orbits)
            run = open_store(self.path)
            stored, again = run.record("data/orbits"), run.orbits()
            self.assertIs(type(again), type(orbits))
            self.assertEqual((again.frame, stored["comes_with_lisatools"]), (orbits.frame, True))
            self.assertEqual(again.kwargs, orbits.kwargs)
            np.testing.assert_array_equal(again.ltt_base, orbits.ltt_base)
            self.assertEqual(stored["sha256"],
                             hashlib.sha256(pathlib.Path(orbits.filename).read_bytes()).hexdigest())
            self.assertFalse([key for key, value in stored.items() if np.ndim(value)])
            os.remove(self.path)

    def test_orbits_from_a_file(self):
        mine = os.path.join(self.folder, "my orbits.h5")
        shutil.copy(ESAOrbits(force_backend="cpu").filename, mine)
        orbits = ESAOrbits(force_backend="cpu")
        orbits._filename = mine
        make_store(self.path, 1, ["line"], orbits=orbits)
        run = open_store(self.path)
        digest = hashlib.sha256(pathlib.Path(mine).read_bytes()).hexdigest()
        for ask in (run.orbits, run["line"].template):
            with self.assertRaisesRegex(NotInStore, f"'my orbits.h5' .sha256 {digest}"):
                ask()
        with h5py.File(mine, "a") as f:
            f.attrs["other"] = 1
        with self.assertRaisesRegex(ValueError, "not the orbit file of the run"):
            run.orbits(mine)


class WarmStartTest(Folder):
    def test_it_is_kept_once_and_comes_back(self):
        parent = os.path.join(self.folder, "parent.h5")
        pathlib.Path(parent).write_bytes(b"the store of the parent")
        path = os.path.join(self.folder, "warm", "fit.npz")
        os.mkdir(os.path.dirname(path))
        content = {"means": np.random.default_rng(1).random((5, 3)), "meta": np.array('{"a": 1}')}
        np.savez_compressed(path, **content)
        pathlib.Path(f"{path}.source").write_text(parent)
        backend = make_store(self.path, 1, ["gb"])
        run = a_run(["gb"], main_file_path=self.path)
        run.source_info["gb"] = SimpleNamespace(**run.source_info["gb"], warm_start_components=path)

        run_record.write_warm_start(backend, run)
        stored = backend.read_record("branches/gb/warm_start")
        self.assertEqual((stored["file"], stored["source"]), ("fit.npz", "parent.h5"))
        self.assertEqual(stored["source_sha256"],
                         hashlib.sha256(b"the store of the parent").hexdigest())
        run_record.write_warm_start(backend, run)               # once
        shutil.rmtree(os.path.dirname(path))
        run_record.restore_warm_start(run)
        with np.load(path, allow_pickle=False) as again:
            self.assertEqual(set(again.files), set(content))
            for name, value in content.items():
                np.testing.assert_array_equal(again[name], value)
        self.assertEqual(os.listdir(os.path.dirname(path)), ["fit.npz"])

    def test_a_run_without_one(self):
        backend = make_store(self.path, 1, ["psd"])
        run = a_run(["psd"], main_file_path=self.path)
        run_record.write_warm_start(backend, run)
        run_record.restore_warm_start(run)
        self.assertEqual(os.listdir(self.folder), ["fit_testing.h5"])


class SurroundingsTest(unittest.TestCase):
    def test_the_environment(self):
        given = {"GB_FSTAT_REFIT_EVERY": "2", "SIGHET_TUKEY_ALPHA": "0.1", "LINE_AMPLITUD": "3",
                 "OMP_NUM_THREADS": "1", "LINE_API_TOKEN": "secret", "GF_PASSWORD": "secret",
                 "MAIL": "me@home", "MBH_NOTE": "a\nb"}
        with mock.patch.dict(os.environ, given, clear=True):
            text = run_record.environment(["line", "mbh"])
        self.assertEqual(text.split("\n"), [
            "GB_FSTAT_REFIT_EVERY=2", "LINE_AMPLITUD=3", "MBH_NOTE=a\\nb", "OMP_NUM_THREADS=1",
            "SIGHET_TUKEY_ALPHA=0.1"])

    def test_the_versions(self):
        rows = {row["package"]: row for row in run_record.versions()}
        self.assertTrue({"python", "HDF5", "lisatools", "eryn", "numpy"} <= set(rows))
        self.assertEqual(rows["numpy"]["version"], np.__version__)

    def test_a_checkout(self):
        with tempfile.TemporaryDirectory() as folder:
            def git(*arguments):
                return subprocess.run(
                    ["git", "-C", folder, "-c", "user.name=a", "-c", "user.email=a@b", *arguments],
                    capture_output=True, text=True, check=True).stdout.strip()

            for name in ("mine", "other"):
                pathlib.Path(folder, f"{name}.py").write_text("")
            mine, other = (SimpleNamespace(__file__=os.path.join(folder, f"{name}.py"))
                           for name in ("mine", "other"))
            self.assertEqual(run_record._checkout(mine), ("", ""))
            git("init")
            git("add", "mine.py")
            git("commit", "-m", "first")
            self.assertEqual(run_record._checkout(mine), (git("rev-parse", "HEAD"), "no"))
            self.assertEqual(run_record._checkout(other), ("", ""))     # not a part of it
            pathlib.Path(folder, "mine.py").write_text("changed = 1")
            self.assertEqual(run_record._checkout(mine)[1], "yes")


class SharingTest(Folder):
    """A copy for others."""

    SECRETS = ("a_private_folder", "someone", "4.25e-05", "PRIVATE_KNOB", "invented source")

    def make(self, **changes):
        delays = np.arange(8.0, 8.6, 0.1)
        self.delays = delays
        make_store(self.path, 2, identity={
            **_stores.IDENTITY, "instrument_component": "UnequalArmInstrumentNoise",
            "unequal_arm": True, "ltts_digest": array_digest(delays)},
            sensitivity_init_kwargs={"instrument_component_kwargs": {"ltts": delays}},
            settings={"processor_init_kwargs": {
                "path": "/home/someone/a_private_folder/input_of_the_run.h5"},
                "file_store_dir": "/home/someone/a_private_folder", "psd_injection": [4.25e-05],
                "note": "see ~/a_private_folder/x.txt, 3 Hz/s and G m1 / c^2"},
            branches={"vgb": {"table_record": {"source": "mojito",
                                               "names": ["invented source", "2"]}}}, **changes)

    def test_what_is_left_out(self):
        target = os.path.join(self.folder, "public.h5")
        with mock.patch.dict(os.environ, {"GB_PRIVATE_KNOB": "someone"}):
            self.make()
            _stores.save(open_backend(self.path), 2)
            write_run(open_backend(self.path), a_run(), _stores.IDENTITY)
        mine = open_store(self.path)
        self.assertIn("a_private_folder", mine.record("sessions/000/settings"))
        copy_for_sharing(self.path, target)
        raw = pathlib.Path(target).read_bytes()
        for secret in (*self.SECRETS, mine.record("data/source")["fingerprint_on_the_grid"],
                       mine.record("noise/model")["ltts_digest"]):
            self.assertIn(secret.encode(), pathlib.Path(self.path).read_bytes())
            self.assertNotIn(secret.encode(), raw, secret)
        for number in (mine.record("data/source")["rms"][0], self.delays[1]):
            self.assertNotIn(np.float64(number).tobytes(), raw)

        run = open_store(target)
        self.assertEqual(set(mine.record().index) - set(run.record().index), {
            "sessions/000/environment", "sessions/001/environment", "noise/light_travel_times",
            "branches/vgb/binaries"})
        readme = run.record("README")
        for words in ("COPY FOR OTHERS", "light travel times", "environment variables",
                      "verification binaries", "injected parameters", "values of the emri sources"):
            self.assertIn(words, readme)
        self.assertNotIn("orbits", readme.split("Left out")[1])
        self.assertEqual(run.settings(0)["general"]["processor_init_kwargs"]["path"],
                         "input_of_the_run.h5")
        self.assertEqual(run.settings(0)["general"]["note"], "see x.txt, 3 Hz/s and G m1 / c^2")
        with self.assertRaisesRegex(NotInStore, "light travel times"):
            run.sensitivity()
        with self.assertWarnsRegex(UserWarning, "yours are not checked"):
            theirs = run.sensitivity(noise_model=run.noise_model(link_delays=self.delays))
        np.testing.assert_array_equal(theirs.sens_mat, mine.sensitivity().sens_mat)
        for name in ("vgb", "emri"):
            with self.assertRaisesRegex(NotInStore, "transforms={"):
                run[name].samples(basis="physical")
        for name in run:
            pandas.testing.assert_frame_equal(run[name].samples(), mine[name].samples())
            if name not in ("vgb", "emri"):
                pandas.testing.assert_frame_equal(run[name].samples(basis="physical"),
                                                  mine[name].samples(basis="physical"))
        self.assertEqual(len(run.sessions()), 2)
        with self.assertRaises(FileExistsError):
            copy_for_sharing(self.path, target)

    def test_the_public_binaries_stay(self):
        make_store(self.path, 1)
        copy_for_sharing(self.path, target := os.path.join(self.folder, "public.h5"))
        run = open_store(target)
        self.assertEqual(run.record("branches/vgb/binaries")["names"], ["one", "two"])
        self.assertEqual(len(run["vgb"].samples(basis="physical")), 6)

    def test_a_store_from_before_the_record(self):
        self.make()
        make_older(self.path)
        copy_for_sharing(self.path, target := os.path.join(self.folder, "public.h5"))
        run = open_store(target)
        self.assertEqual(len(run.record()), 0)
        self.assertEqual(run._identity["ltts_digest"], LEFT_OUT)
        pandas.testing.assert_frame_equal(run["gb"].samples(), open_store(self.path)["gb"].samples())


class CommandTest(Folder):
    def run_it(self, *arguments):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = main([self.path, *arguments])
        return code, out.getvalue(), err.getvalue()

    def test_it(self):
        make_store(self.path, 2)
        code, text, _ = self.run_it()
        self.assertEqual(code, 0)
        for words in ("2 iterations, 3 walkers", "cos_iota", "solar mass", "noise/model", "started"):
            self.assertIn(words, text)
        self.assertIn('"wdm_psd_method": "fold"', self.run_it("--show", "noise/model")[1])
        self.assertIn("lisatools", self.run_it("--show", "sessions/000/versions")[1])
        code, _, problem = self.run_it("--show", "noise/nothing")
        self.assertEqual((code, "no 'noise/nothing'" in problem), (1, True))
        target = os.path.join(self.folder, "public.h5")
        self.assertEqual(self.run_it("--share", target)[0], 0)
        self.assertEqual(self.run_it("--share", target)[0], 1)
        make_older(self.path)
        self.assertIn("did not record more", self.run_it()[1])

    def test_on_the_command_line(self):
        make_store(self.path, 1, ["psd"])
        done = subprocess.run([sys.executable, "-m", "lisatools.cmd.store", self.path],
                              capture_output=True, text=True, cwd=ROOT, timeout=90)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("logSoms_d", done.stdout)


if __name__ == "__main__":
    unittest.main()

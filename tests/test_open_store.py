"""``lisatools.open_store``: every number equals what a run's own reader gives."""

import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
import warnings
from unittest import mock

import h5py
import numpy as np
import pandas

import lisatools
from lisatools.globalfit import store as store_module
from lisatools.globalfit.hdfbackend import (
    GBHDFBackend,
    GFHDFBackend,
    ModuleSubBackend,
    stamp_move_order,
)
from lisatools.globalfit.run_record import write_run
from lisatools.globalfit.state import ModuleSubState
from lisatools.globalfit.store import NotInStore
from lisatools.globalfit.store_record import read_record, write_record
from lisatools.sensitivity import (
    CompositeSensitivityBackend,
    LinkDelayTable,
    UnequalArmInstrumentNoise,
)
from tests import _stores
from tests._stores import NAMES, NLEAVES, NTEMPS, NWALKERS, make_store, open_backend

ROOT = pathlib.Path(__file__).resolve().parents[1]
ROWS = 6
COLD_ONLY = ("line",)       # a branch without a sub-store
NO_PRIOR = ("gb", "vgb", "line")


def setUpModule():
    """Read at once; the reader waits a second after the last write otherwise."""
    patch = mock.patch.object(store_module, "QUIET", 0.0)
    patch.start()
    unittest.addModuleCleanup(patch.stop)


class StoreCase(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.folder)
        self.path = os.path.join(self.folder, "fit_testing.h5")


class EqualsTheReadersTest(unittest.TestCase):
    """One store with all branches, read in both ways."""

    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.mkdtemp()
        cls.addClassCleanup(shutil.rmtree, cls.folder)
        cls.path = os.path.join(cls.folder, "fit_testing.h5")
        make_store(cls.path, ROWS)
        cls.reader = open_backend(cls.path)
        cls.states = [cls.reader.get_a_sample(row) for row in range(ROWS)]
        cls.run_ = lisatools.open_store(cls.path)

    def rows_of(self, name, rows, walker=None, temperature=0):
        """``(iteration, walker, leaf, parameters)`` from the states that a run would load."""
        out = []
        for row in rows:
            source = self.states[row].sub_states[name] if temperature else \
                self.states[row].branches[name]
            for w in range(NWALKERS) if walker is None else [walker]:
                for leaf in np.flatnonzero(source.inds[temperature, w]):
                    out.append((row, w, leaf, source.coords[temperature, w, leaf]))
        return out

    def check(self, table, expected, values):
        self.assertGreater(len(expected), 0)
        self.assertEqual(table.iloc[:, :3].to_numpy().tolist(), [list(e[:3]) for e in expected])
        np.testing.assert_array_equal(table.iloc[:, 3:].to_numpy(), values)

    def test_the_branches(self):
        self.assertEqual(list(self.run_), NAMES)
        self.assertEqual((self.run_.iterations, self.run_.nwalkers), (ROWS, NWALKERS))
        self.assertIn("gb", self.run_)
        with self.assertRaisesRegex(KeyError, "the branches are gb, vgb"):
            self.run_["bbh"]
        text = str(self.run_)
        for word in (self.path, "6 iterations", "3 walkers", *NAMES):
            self.assertIn(word, text)
        # As it was given, so that a stored output does not show the folders of a computer.
        given = os.path.relpath(self.path)
        self.assertTrue(str(lisatools.open_store(given)).startswith(f"Global fit {given}\n"))

    def test_samples(self):
        for at_once in (ROWS, 4, 1):                    # iterations that are read together
            for name in NAMES:
                size = at_once * NWALKERS * NLEAVES[name] * self.run_[name].ndim
                with mock.patch.object(store_module, "_BLOCK_SIZE", size):
                    with self.subTest(name, at_once=at_once):
                        expected = self.rows_of(name, range(ROWS))
                        table = self.run_[name].samples()
                        self.check(table, expected, [e[3] for e in expected])
                        self.assertEqual(list(table)[3:], self.run_[name].parameters())

    def test_walker_discard_and_thin(self):
        expected = self.rows_of("gb", range(ROWS)[1 + 2 - 1::2], walker=2)
        self.check(self.run_["gb"].samples(2, discard=1, thin=2), expected,
                   [e[3] for e in expected])
        rows = range(ROWS)[1 + 2 - 1::2]                 # what eryn selects
        chain = self.reader.get_chain(discard=1, thin=2)["mbh"]
        self.assertEqual(len(chain), len(rows))
        table = self.run_["mbh"].samples(discard=1, thin=2)
        np.testing.assert_array_equal(table.iloc[:, 3:], chain.reshape(-1, chain.shape[-1]))
        self.assertEqual(sorted(set(table.iteration)), list(rows))
        self.assertEqual(len(self.run_["mbh"].samples(discard=ROWS)), 0)
        self.assertEqual(len(self.run_["gb"].samples(discard=ROWS, basis="physical")), 0)
        with self.assertRaisesRegex(IndexError, "the walkers are 0 to 2"):
            self.run_["gb"].samples(walker=3)

    def test_physical_parameters(self):
        for name, transform in _stores.transforms().items():
            with self.subTest(name):
                expected = self.rows_of(name, range(ROWS))
                values = [e[3] if transform is None else transform.both_transforms(
                    e[3][None], leaf_inds=np.array([e[2]]))[0] for e in expected]
                table = self.run_[name].samples(basis="physical")
                self.check(table, expected, values)
        gb, mbh = self.run_["gb"], self.run_["mbh"]
        self.assertEqual(gb.parameters("physical"), ["A", "f0", "fdot", "fddot", "phi0", "iota",
                                                     "psi", "alpha", "delta"])
        self.assertEqual(mbh.parameters("physical")[:2], ["m1", "m2"])
        row = mbh.samples().iloc[0], mbh.samples(basis="physical").iloc[0]
        self.assertAlmostEqual(row[1].m1 + row[1].m2, np.exp(row[0].logM), delta=1e-3)
        self.assertAlmostEqual(np.cos(row[1].iota), row[0].cos_iota)
        with self.assertRaisesRegex(ValueError, "'sampling' or 'physical'"):
            gb.samples(basis="observed")

    def test_the_names_of_numbered_parameters(self):
        self.assertEqual(self.run_["vgb"].parameters(), _stores.VGB_BASIS)
        self.assertEqual(self.run_["galfor"].parameters()[0], "log10_amp")
        self.assertEqual(self.run_["psd"].parameters(), ["logSoms_d", "logSa_a"])
        self.assertIn("cosqS", self.run_["emri"].parameters())

    def test_other_temperatures(self):
        for name in set(NAMES) - set(COLD_ONLY):
            with self.subTest(name):
                expected = self.rows_of(name, range(ROWS), temperature=1)
                self.check(self.run_[name].samples(temperature=1), expected,
                           [e[3] for e in expected])
        with self.assertRaises(IndexError):
            self.run_["line"].samples(temperature=1)

    def test_inner_products(self):
        for name in ("gb", "mbh"):
            table = self.run_[name].samples(discard=1, inner_products=True)
            for row in table.itertuples():
                sub = self.states[row.iteration].sub_states[name]
                self.assertEqual((row.d_h, row.h_h),
                                 (sub.d_h[row.walker, row.leaf], sub.h_h[row.walker, row.leaf]))
        with self.assertRaisesRegex(NotInStore, "'line' stores only its parameters"):
            self.run_["line"].samples(inner_products=True)
        with self.assertRaises(ValueError):
            self.run_["gb"].samples(inner_products=True, temperature=1)

    def test_likelihood_and_prior(self):
        for mine, theirs in ((self.run_.log_like, self.reader.get_log_like),
                             (self.run_.log_prior, self.reader.get_log_prior)):
            np.testing.assert_array_equal(mine(), theirs()[:, 0])
            table = mine(discard=2, thin=2)
            np.testing.assert_array_equal(table, theirs(discard=2, thin=2)[:, 0])
            self.assertEqual(list(table.index), [3, 5])

    def test_prior_by_branch(self):
        table = self.run_.log_prior(by_branch=True)
        for row, state in enumerate(self.states):
            for w in range(NWALKERS):
                parts = {b: state.sub_states[b].log_prior[0, w] for b in ("psd", "galfor")}
                for b in ("mbh", "emri", "sobbh"):
                    live = state.branches_inds[b][0, w]
                    parts[b] = state.sub_states[b].log_prior[:, 0, w][live].sum()
                parts["gb + vgb + line"] = state.log_prior[0, w] - sum(parts.values())
                self.assertEqual(set(parts), set(table.columns.get_level_values("branch")))
                for name, value in parts.items():
                    self.assertAlmostEqual(table[name].loc[row, w], value, places=9)

    def test_number_of_sources(self):
        table, counts = self.run_.n_sources(discard=1), self.reader.get_nleaves(discard=1)
        for name in NAMES:
            np.testing.assert_array_equal(table[name], counts[name][:, 0])
            np.testing.assert_array_equal(self.run_[name].n_sources(1), counts[name][:, 0])

    def test_temperatures(self):
        for row in (1, -1):
            subs = self.states[row].sub_states
            for name in ("mbh", "emri", "sobbh"):
                np.testing.assert_array_equal(self.run_[name].temperatures(row),
                                              subs[name].betas_all)
            for name in ("gb", "vgb"):
                np.testing.assert_array_equal(self.run_[name].temperatures(row),
                                              subs[name].band_info["band_temps"][0])
            np.testing.assert_array_equal(self.run_["psd"].temperatures(row).iloc[0],
                                          subs["psd"].betas)
        self.assertEqual(self.run_["line"].temperatures().to_numpy().tolist(), [[1.0]])
        with self.assertRaisesRegex(IndexError, "the store has 6"):
            self.run_["gb"].temperatures(ROWS)

    def test_acceptance(self):
        for name, sub in self.reader.sub_backend.items():
            band = isinstance(sub, GBHDFBackend)
            for kind, key in (("in_model", "band_num_{}" if band else "in_model_{}"),
                              ("rj", "band_num_{}_rj" if band else "rj_{}"),
                              ("swaps", "band_swaps_{}" if band else "swaps_{}")):
                proposed, accepted = (np.atleast_2d(sub.get_value(key.format(what))[2:].sum(0))
                                      for what in ("proposed", "accepted"))
                n = proposed.shape[1]
                with self.subTest(name, kind=kind):
                    table = self.run_[name].acceptance(discard=2)
                    np.testing.assert_array_equal(table[f"{kind}_proposed"][:n], proposed.sum(0))
                    np.testing.assert_array_equal(table[kind][:n],
                                                  accepted.sum(0) / proposed.sum(0))
                    split = self.run_[name].acceptance(discard=2, split=True)
                    fractions = split[kind].to_numpy().reshape(-1, NTEMPS)
                    np.testing.assert_array_equal(fractions[:, :n], accepted / proposed)
                    if kind == "swaps":
                        self.assertTrue(np.isnan(fractions[:, -1]).all())
        with self.assertRaisesRegex(NotInStore, "'line' stores only its parameters"):
            self.run_["line"].acceptance()

    def test_grid_and_noise(self):
        settings = self.reader.read_domain_settings()
        self.assertEqual(self.run_.domain_settings(), settings)
        state, w = self.states[-2], 1
        psd, galfor = (_stores.transforms()[b].both_transforms(state.branches_coords[b][0, w, 0])
                       for b in ("psd", "galfor"))
        expected = CompositeSensitivityBackend(settings)("test", psd, galfor_params=galfor)
        np.testing.assert_array_equal(self.run_.sensitivity(-2, w).sens_mat, expected.sens_mat)
        louder = self.run_.sensitivity(-2, w, noise_model=self.run_.noise_model(), psd=2 * psd)
        self.assertGreater(louder.sens_mat[0, 0].sum(), expected.sens_mat[0, 0].sum())

    def test_template(self):
        """The function gets what the fit gives it: sampled parameters, except where each source
        has fixed values of its own."""
        settings = self.run_.domain_settings()
        given = []

        def signal_gen(*parameters, **options):
            given.append((list(parameters), options))
            return settings.associated_class(np.full((3, *settings.basis_shape_active), 2.0), settings)

        for name, options in (("mbh", {}), ("emri", {"apply_transform": False})):
            template = self.run_[name].template(signal_gen, leaf=1, walker=2, iteration=3)
            coords = self.states[3].branches[name].coords[0, 2, 1]
            if options:
                coords = _stores.transforms()[name].both_transforms(coords[None], leaf_inds=[1])[0]
            self.assertEqual(given[-1], (coords.tolist(), options))
            self.assertEqual(template.settings, settings)
        live = self.states[-1].branches["mbh"].inds[0, 0].sum()
        data = settings.associated_class(np.zeros((3, *settings.basis_shape_active)), settings)
        one = lisatools.open_store(self.path)
        for name in set(NAMES) - {"mbh"}:
            del one._branches[name]
        self.assertEqual(one.residual(-1, 0, data, {"mbh": signal_gen}).arr.mean(), -2.0 * live)
        self.assertEqual(data.arr.max(), 0.0)           # the data that were passed are unchanged
        with self.assertRaisesRegex(NotInStore, "template of 'gb'"):
            self.run_.residual(-1, 0, data, {"mbh": signal_gen})

    def test_tables(self):
        out = os.path.join(self.folder, "tables")
        files = self.run_.to_csv(out, discard=1, basis="physical")
        self.assertEqual({os.path.basename(f) for f in files},
                         {f"{name}.csv" for name in [*NAMES, "log_like"]})
        for name in NAMES:
            pandas.testing.assert_frame_equal(
                pandas.read_csv(os.path.join(out, f"{name}.csv"), float_precision="round_trip"),
                self.run_[name].samples(discard=1, basis="physical"))
        self.run_["gb"].to_csv(os.path.join(out, "one.csv"), walker=1)
        self.assertEqual(len(pandas.read_csv(os.path.join(out, "one.csv"))),
                         len(self.run_["gb"].samples(walker=1)))

    def test_the_file_is_not_changed(self):
        content = pathlib.Path(self.path).read_bytes()
        run = lisatools.open_store(self.path)
        str(run), run["gb"].samples(basis="physical"), run.log_prior(by_branch=True), run.stages()
        self.assertEqual(pathlib.Path(self.path).read_bytes(), content)
        with self.assertRaisesRegex(RuntimeError, "only reads"):
            run.backend.grow(1, None)


class CountersTest(StoreCase):
    def test_running_totals(self):
        """A run with a saver process stores totals; they give the same numbers."""
        make_store(self.path, ROWS, ["mbh", "gb"])
        before = lisatools.open_store(self.path)
        tables = [before[n].acceptance(d, split=True) for n in ("mbh", "gb") for d in (0, 2)]
        with h5py.File(self.path, "a") as f:
            for group in f["global_fit/sub_backend"].values():
                for key in group:
                    if "proposed" in key or "accepted" in key:
                        group[key][:] = np.cumsum(group[key][:], axis=0)
        run = lisatools.open_store(self.path)
        for table in tables:
            name = "gb" if "band" in table.index.names else "mbh"
            discard = 0 if table is tables[0] or table is tables[2] else 2
            pandas.testing.assert_frame_equal(run[name].acceptance(discard, split=True), table)

    def test_one_temperature(self):
        with mock.patch.object(_stores, "NTEMPS", 1):
            make_store(self.path, 3, ["gb", "psd"])
        run = lisatools.open_store(self.path)
        for name in run:
            self.assertEqual(run[name].ntemps, 1)
            table = run[name].acceptance()
            self.assertEqual((len(table), table.swaps_proposed[0]), (1, 0))
            self.assertTrue(np.isnan(table.swaps[0]))


class StagesTest(StoreCase):
    def test_the_stages(self):
        from lisatools.globalfit.recipe import Recipe

        backend = make_store(self.path, 0, ["psd"])
        self.assertEqual(len(lisatools.open_store(self.path).stages()), 0)
        recipe = Recipe([])
        for name in ("search", "pe"):
            recipe.add_recipe_component(None, name=name)
        backend.add_recipe(recipe)
        for row in range(3):
            _stores.save(backend, row, ["psd"])
        backend.completed_recipe_step("search", next_step_name="pe")
        _stores.save(backend, 3, ["psd"])
        with h5py.File(self.path, "a") as f:
            stamp_move_order(f["global_fit"], "pe", ["psd_pe"])
        run = lisatools.open_store(self.path)
        table = run.stages()
        self.assertEqual(list(table.index), ["search", "pe"])
        self.assertEqual((table.end["search"], table.first_iteration["pe"]), (3, 3))
        self.assertTrue(pandas.isna(table.end["pe"]))
        self.assertEqual(table.first_iteration["search"], 0)
        self.assertEqual(list(table.finished), [True, False])
        self.assertEqual(table.operators["pe"], ["psd_pe"])
        self.assertRegex(str(run), r"search +0 +3 +yes\npe +3 +- +no")
        with h5py.File(self.path, "a") as f:            # older runs did not record the start
            del f["global_fit/recipe/pe"].attrs["start_iteration"]
        self.assertEqual(list(run.stages().first_iteration), [0, 3])


class OlderStoresTest(StoreCase):
    """Stores from before the two additions, and branches that only their author knows."""

    def test_reads_the_same_without_the_records(self):
        make_store(self.path, ROWS)
        old = os.path.join(self.folder, "old_testing.h5")
        make_store(old, ROWS, records=False)
        with h5py.File(old) as f:
            self.assertNotIn("record", f["global_fit"])
        run, old = lisatools.open_store(self.path), lisatools.open_store(old)
        for name in NAMES:
            with self.subTest(name):
                self.assertEqual(type(old[name].backend).__name__, type(run[name].backend).__name__)
                if name != "line":
                    self.assertEqual(old[name].parameters(), run[name].parameters())
                for options in ({}, {"temperature": run[name].ntemps - 1}):
                    pandas.testing.assert_frame_equal(old[name].samples(**options),
                                                      run[name].samples(**options))
                if name in ("gb", "mbh", "sobbh", "psd", "galfor"):
                    pandas.testing.assert_frame_equal(old[name].samples(basis="physical"),
                                                      run[name].samples(basis="physical"))
        pandas.testing.assert_frame_equal(old.log_prior(by_branch=True),
                                          run.log_prior(by_branch=True))

    def test_says_what_is_missing(self):
        make_store(self.path, 2, records=False)
        run = lisatools.open_store(self.path)
        for name, reason in (("vgb", "f0, alpha and sin_delta"), ("emri", "xI0 and Phi_theta0"),
                             ("line", "transforms={'line': ...}")):
            with self.assertRaisesRegex(NotInStore, reason):
                run[name].samples(basis="physical")
        given = {name: _stores.transforms()[name] for name in ("vgb", "emri", "line")}
        run = lisatools.open_store(self.path, transforms=given)
        make_store(other := os.path.join(self.folder, "new.h5"), 2)
        for name in given:
            pandas.testing.assert_frame_equal(
                run[name].samples(basis="physical"),
                lisatools.open_store(other)[name].samples(basis="physical"))
        with self.assertRaisesRegex(ValueError, "only the branches"):
            lisatools.open_store(self.path, transforms={"lines": None})

    def test_parameters_that_do_not_fit_the_usual_transform(self):
        keys = {**_stores.KEY_ORDER, "mbh": ["logM", "q", *_stores.KEY_ORDER["mbh"][2:]]}
        with mock.patch.object(_stores, "KEY_ORDER", keys):
            make_store(self.path, 2, ["mbh"], records=False)
        run = lisatools.open_store(self.path)
        self.assertIn("q", run["mbh"].samples())
        with self.assertRaisesRegex(NotInStore, "not the usual ones"):
            run["mbh"].samples(basis="physical")

    def test_a_transform_without_a_name(self):
        from eryn.utils import TransformContainer

        own = TransformContainer(["log10_amp", "f_mhz"], ["amp", "f_mhz"],
                                 {"amp": np.exp2}, key_map={"log10_amp": "amp"})
        make_store(self.path, 2, ["line"], branches={"line": {"transform": own}})
        with self.assertRaisesRegex(NotInStore, "cannot name"):
            lisatools.open_store(self.path)["line"].samples(basis="physical")
        run = lisatools.open_store(self.path, transforms={"line": own})
        self.assertEqual(run["line"].parameters("physical"), ["amp", "f_mhz"])
        np.testing.assert_array_equal(run["line"].samples(basis="physical").amp,
                                      np.exp2(run["line"].samples().log10_amp))

    def test_nothing_in_a_file_can_name_other_code(self):
        make_store(self.path, 2, ["line"])
        for name, arguments in (("os.system", "{}"), ("mbh", '{"other": 1}')):
            with h5py.File(self.path, "a") as f:
                run, where = f["global_fit"], "branches/line"
                record = {**read_record(run, where), "transform": name}
                del run[f"record/{where}"]
                write_record(run, where, record, "changed")
                write_record(run, f"{where}/transform_arguments", arguments, "changed")
                write_record(run, f"{where}/parameters", [{"name": "a"}, {"name": "b"}], "changed")
            run = lisatools.open_store(self.path)
            self.assertGreater(len(run["line"].samples()), 0)
            with self.assertRaisesRegex(NotInStore, "this lisatools cannot build"):
                run["line"].samples(basis="physical")

    def test_a_sub_backend_of_a_user(self):
        class LineBackend(ModuleSubBackend):
            pass

        own = {**_stores.SUB, "line": (LineBackend, ModuleSubState)}
        with mock.patch.object(_stores, "SUB", own):
            make_store(self.path, 2, ["line"])
        run = lisatools.open_store(self.path)
        self.assertGreater(len(run["line"].samples()), 0)
        with self.assertRaisesRegex(NotInStore, "class LineBackend"):
            run["line"].acceptance()
        run = lisatools.open_store(self.path, sub_backends={"line": LineBackend})
        self.assertIsInstance(run["line"].backend, LineBackend)
        self.assertGreater(run["line"].acceptance().in_model_proposed.sum(), 0)

    def test_the_older_name_of_the_group(self):
        make_store(self.path, 3, ["gb"])
        expected = lisatools.open_store(self.path)["gb"].samples(temperature=1)
        with h5py.File(self.path, "a") as f:
            f.move("global_fit", "mcmc")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            table = lisatools.open_store(self.path)["gb"].samples(temperature=1)
        pandas.testing.assert_frame_equal(table, expected)

    def test_a_reduced_copy(self):
        from lisatools.globalfit.monitor import _store_extract

        make_store(self.path, ROWS, ["gb", "mbh"])
        small = os.path.join(self.folder, "fit_testing_extract.h5")
        with mock.patch.object(_store_extract, "LISTED_CAP", 0), mock.patch("builtins.print"):
            _store_extract.extract(self.path, small, keep=2)
        full, run = lisatools.open_store(self.path), lisatools.open_store(small)
        with self.assertWarnsRegex(UserWarning, "'gb' are missing from 4 iterations"):
            table = run["gb"].samples(basis="physical")
        pandas.testing.assert_frame_equal(table, full["gb"].samples(discard=4, basis="physical"))
        pandas.testing.assert_frame_equal(run["mbh"].samples(), full["mbh"].samples())
        pandas.testing.assert_frame_equal(run.n_sources(), full.n_sources())

    def test_other_files(self):
        with self.assertRaisesRegex(FileNotFoundError, "There is no file"):
            lisatools.open_store(self.path)
        with h5py.File(self.path, "w") as f:
            f["x"] = 1
        with self.assertRaisesRegex(ValueError, "not the store of a global fit"):
            lisatools.open_store(self.path)

    def test_no_iteration_yet(self):
        make_store(self.path, 0, ["gb"])
        run = lisatools.open_store(self.path)
        self.assertIn("0 iterations", str(run))
        for read in (run.log_like, run["gb"].samples, run["gb"].temperatures):
            with self.assertRaisesRegex(NotInStore, "no complete iteration yet"):
                read()


class NoiseTest(StoreCase):
    def identity(self, **changes):
        if os.path.exists(self.path):
            os.remove(self.path)
        backend = make_store(self.path, 2, ["psd"])
        backend.write_noise_model_identity({**backend.read_noise_model_identity(), **changes})

    def unequal_arms(self, delays, method="fold"):
        """A store as a run with these light travel times makes it; returns its backend."""
        from lisatools.globalfit.engine import array_digest

        tables = (delays.t, delays.ltts) if isinstance(delays, LinkDelayTable) else (delays,)
        if os.path.exists(self.path):
            os.remove(self.path)
        return make_store(
            self.path, 2, ["psd"], identity={
                **_stores.IDENTITY, "instrument_component": "UnequalArmInstrumentNoise",
                "unequal_arm": True, "wdm_psd_method": method,
                "data_t0": getattr(delays, "data_t0", 0.0), "ltts_digest": array_digest(*tables)},
            sensitivity_init_kwargs={"instrument_component_kwargs": {"ltts": delays}})

    def test_the_light_travel_times_in_the_store(self):
        """They give the same covariance as the table of the run, to the last bit."""
        t = 5000.0 + np.arange(-3.0, 1400.0, 7.0)
        breathing = 8.3 + 0.1 * np.sin(np.add.outer(t / 300, np.arange(6)))
        psd = _stores.transforms()["psd"]
        for delays, shape in ((LinkDelayTable(t, breathing, data_t0=5000.0), (16, 6)),
                              (breathing[:16], (16, 6)), (breathing[0], (6,))):
            for method in ("fold", "layer_calibrated"):
                self.unequal_arms(delays, method)
                run = lisatools.open_store(self.path)
                sampled = run["psd"].samples(discard=1).iloc[0, 3:].to_numpy(float)
                theirs = CompositeSensitivityBackend(
                    run.domain_settings(), instrument_component_cls=UnequalArmInstrumentNoise,
                    instrument_component_kwargs={"ltts": delays}, wdm_psd_method=method)(
                        "test", psd.both_transforms(sampled))
                np.testing.assert_array_equal(run.sensitivity(-1, 0).sens_mat, theirs.sens_mat)
                self.assertEqual(run.record("noise/light_travel_times")["delays"].shape, shape)
        self.assertEqual(run.record("noise/light_travel_times")["links"],
                         ["12", "23", "31", "13", "32", "21"])

        backend = self.unequal_arms(LinkDelayTable(t, breathing, data_t0=5000.0))
        record = backend.read_record("noise/light_travel_times")
        np.testing.assert_array_equal(          # the clock is the one of the table
            record["times"], 5000.0 + 80.0 * np.arange(16))
        column = (t >= 5000 + 80 * 4.5) & (t < 5000 + 80 * 5.5)
        np.testing.assert_allclose(record["delays"][5], breathing[column].mean(axis=0), rtol=1e-14)

    def test_wrong_light_travel_times_in_the_store(self):
        t = np.arange(0.0, 3000.0, 100.0)
        delays = LinkDelayTable(t, 8.3 + 1e-4 * np.add.outer(t / 1e3, np.arange(6)))
        other = LinkDelayTable(t, delays.ltts + 1e-3)

        def changed_number(run):
            run["record/noise/light_travel_times/delays"][3, 2] += 1e-9

        def of_another_run(run):
            record = {**read_record(run, "noise/light_travel_times"), "ltts_digest": "x"}
            del run["record/noise/light_travel_times"]
            write_record(run, "noise/light_travel_times", record, "changed")

        for plant, message in ((changed_number, "is damaged"), (of_another_run, "do not belong")):
            expected = lisatools.open_store(self.unequal_arms(delays).filename).sensitivity()
            with h5py.File(self.path, "a") as f:
                plant(f["global_fit"])
            run = lisatools.open_store(self.path)
            with self.subTest(plant.__name__), self.assertRaisesRegex(ValueError, message):
                run.sensitivity()
            # What is passed wins, after its own check.
            mine = run.sensitivity(noise_model=run.noise_model(link_delays=delays))
            np.testing.assert_array_equal(mine.sens_mat, expected.sens_mat)
            with self.assertRaisesRegex(ValueError, "not the ones that the run used"):
                run.noise_model(link_delays=other)

    def test_unequal_arms_in_an_older_store(self):
        from lisatools.globalfit.engine import array_digest

        t = np.arange(0.0, 3000.0, 100.0)
        delays = LinkDelayTable(t, 8.3 + 1e-4 * np.add.outer(t / 1e3, np.arange(6)))
        self.identity(instrument_component="UnequalArmInstrumentNoise", unequal_arm=True,
                      ltts_digest=array_digest(delays.t, delays.ltts))
        _stores.make_older(self.path)
        run = lisatools.open_store(self.path)
        with self.assertRaisesRegex(NotInStore, r"noise_model\(link_delays="):
            run.sensitivity()
        mine = run.sensitivity(noise_model=run.noise_model(link_delays=delays))
        psd = _stores.transforms()["psd"].both_transforms(
            open_backend(self.path, ["psd"]).get_chain()["psd"][-1, 0, 0, 0])
        theirs = CompositeSensitivityBackend(
            run.domain_settings(), instrument_component_cls=UnequalArmInstrumentNoise,
            instrument_component_kwargs={"ltts": delays})("test", psd)
        np.testing.assert_array_equal(mine.sens_mat, theirs.sens_mat)
        with self.assertRaisesRegex(ValueError, "not the ones that the run used"):
            run.noise_model(link_delays=LinkDelayTable(t, delays.ltts + 1e-3))

        constant = np.arange(8.0, 8.6, 0.1)             # one value per link, for the whole run
        self.identity(instrument_component="UnequalArmInstrumentNoise",
                      ltts_digest=array_digest(constant))
        run = lisatools.open_store(self.path)
        theirs = CompositeSensitivityBackend(
            run.domain_settings(), instrument_component_cls=UnequalArmInstrumentNoise,
            instrument_component_kwargs={"ltts": constant})("test", psd)
        mine = run.sensitivity(noise_model=run.noise_model(link_delays=constant))
        np.testing.assert_array_equal(mine.sens_mat, theirs.sens_mat)

    def test_the_modulation_of_the_foreground(self):
        from lisatools.globalfit.engine import array_digest
        from lisatools.sensitivity import GalForTimeModulation

        table = GalForTimeModulation("modulation_unequal.dat")
        self.identity(galfor_modulation="modulation_unequal.dat", galfor_modulation_t0=5.0,
                      galfor_modulation_digest=array_digest(table._table()))
        modulation = lisatools.open_store(self.path).noise_model().galfor_modulation
        self.assertEqual((modulation.path, modulation.t0), (table.path, 5.0))
        self.identity(galfor_modulation="modulation_unequal.dat", galfor_modulation_digest="other")
        with self.assertRaisesRegex(ValueError, "not the modulation"):
            lisatools.open_store(self.path).noise_model()
        self.identity(galfor_modulation="mine.dat")
        with self.assertRaisesRegex(NotInStore, "modulation 'mine.dat'"):
            lisatools.open_store(self.path).noise_model()

    def test_noise_that_was_not_sampled(self):
        make_store(self.path, 2, ["line"])
        run = lisatools.open_store(self.path)
        with self.assertRaisesRegex(NotInStore, "kept the instrument noise fixed"):
            run.sensitivity()
        given = run.sensitivity(psd=[1.5e-11, 3e-15])
        self.assertEqual(given.sens_mat.shape, (3, 3, *run.domain_settings().basis_shape_active))

        make_store(recorded := os.path.join(self.folder, "recorded.h5"), 2, ["line"],
                   fixed_psd_kwargs={"psd_params": [1.5e-11, 3e-15], "galfor_params": None})
        run = lisatools.open_store(recorded)
        np.testing.assert_array_equal(run.sensitivity().sens_mat, given.sens_mat)
        self.assertGreater(np.nanmax(run.sensitivity(psd=[3e-11, 3e-15]).sens_mat),
                           np.nanmax(given.sens_mat))

    def test_no_record(self):
        make_store(self.path, 2, ["psd"])
        with h5py.File(self.path, "a") as f:
            for name in ("record", "noise_model_identity", "domain_settings"):
                del f["global_fit"][name]
        run = lisatools.open_store(self.path)
        for read, word in ((run.noise_model, "noise model"), (run.domain_settings, "grid")):
            with self.assertRaisesRegex(NotInStore, f"does not record .*{word}"):
                read()


class WhileARunWritesTest(StoreCase):
    def tear(self, dataset, row):
        """Overwrite one compressed block, which gives the error of a torn row."""
        with h5py.File(self.path, "r") as f:
            data = f[f"global_fit/{dataset}"]
            place = data.id.get_chunk_info_by_coord((row,) + (0,) * (data.ndim - 1))
        with open(self.path, "r+b") as f:
            f.seek(place.byte_offset)
            f.write(b"\xff" * min(place.size, 64))

    def test_an_iteration_that_is_half_written(self):
        backend = make_store(self.path, 3)
        backend.grow(1, None)
        first_half = GFHDFBackend(self.path)            # knows nothing of the sub-stores
        first_half.save_step(_stores.state(3), np.zeros((1, NWALKERS)))
        self.assertEqual(backend.iteration, 4)
        run = lisatools.open_store(self.path)
        self.assertEqual(run.iterations, 3)
        self.assertEqual(run["mbh"].samples().iteration.max(), 2)
        self.assertEqual(len(run.log_like()), 3)

    def test_refresh(self):
        backend = make_store(self.path, 3, ["gb", "mbh"])
        run = lisatools.open_store(self.path)
        _stores.save(backend, 3, ["gb", "mbh"])
        self.assertEqual((run.iterations, len(run.log_like())), (3, 3))
        self.assertEqual((run.refresh(), run.iterations, len(run.log_like())), (4, 4, 4))
        self.assertEqual(run["gb"].samples().iteration.max(), 3)

    def test_a_read_during_a_save(self):
        """Wrong numbers and errors are both possible then. Both are read again."""
        make_store(self.path, 3, ["mbh"])
        run, real = lisatools.open_store(self.path), GFHDFBackend.get_chain
        expected = run["mbh"].samples()
        calls = []

        def disturbed(backend, **kwargs):
            calls.append(1)
            if len(calls) < 4:
                os.utime(self.path)                     # what a write does
            if len(calls) == 1:
                return {"mbh": 7 * real(backend, **kwargs)["mbh"]}
            if len(calls) == 2:
                raise ValueError("No chain in this backend.")
            if len(calls) == 3:
                raise OSError("Can't synchronously read data (filter returned failure)")
            return real(backend, **kwargs)

        with mock.patch.object(GFHDFBackend, "get_chain", disturbed):
            pandas.testing.assert_frame_equal(run["mbh"].samples(), expected)
        self.assertEqual(len(calls), 4)

    def test_waits_until_the_file_is_at_rest(self):
        make_store(self.path, 3, ["mbh"])
        run, start = lisatools.open_store(self.path), time.time()
        with mock.patch.object(store_module, "QUIET", 0.6):
            os.utime(self.path)
            run.log_like()
            self.assertGreater(time.time() - start, 0.6)
            with mock.patch.object(store_module, "PATIENCE", 0.2):
                os.utime(self.path)
                with self.assertRaisesRegex(OSError, "written all the time .* try again"):
                    run.stages()

    def test_a_torn_row(self):
        make_store(self.path, 4, ["mbh"])
        expected = lisatools.open_store(self.path)["mbh"].samples()
        shutil.copy(self.path, spare := self.path[:-3] + "_running_backup_copy.h5")
        self.tear("chain/mbh", 1)
        run, start = lisatools.open_store(self.path), time.monotonic()
        with self.assertWarnsRegex(UserWarning, "_running_backup_copy.h5"):
            pandas.testing.assert_frame_equal(run["mbh"].samples(), expected)
        os.remove(spare)
        with self.assertRaisesRegex(OSError, "cannot be read: .*filter returned failure"):
            run["mbh"].samples()
        self.assertLess(time.monotonic() - start, 15)      # eryn's reader waits half an hour

    def test_the_copy_is_not_used_for_rows_it_lacks(self):
        backend = make_store(self.path, 3, ["mbh"])
        shutil.copy(self.path, self.path[:-3] + "_running_backup_copy.h5")
        _stores.save(backend, 3, ["mbh"])
        run = lisatools.open_store(self.path)
        self.tear("chain/mbh", 1)
        with self.assertRaisesRegex(OSError, "cannot be read"):
            run["mbh"].samples()

    def test_a_reader_does_not_lock_the_store(self):
        """A run would have to wait for a lock."""
        make_store(self.path, 2, ["gb"])
        run = lisatools.open_store(self.path)
        code = f"import h5py; h5py.File({self.path!r}, 'a').close()"
        # scripts/diagnostics/gf_last_iteration.py, which another test imports, switches locks off.
        env = {key: v for key, v in os.environ.items() if key != "HDF5_USE_FILE_LOCKING"}

        def write():
            return subprocess.run([sys.executable, "-c", code], capture_output=True, env=env).returncode

        for backend in (run.backend, run["gb"].backend):
            with backend.open():
                self.assertEqual(write(), 0)
        with h5py.File(self.path, "r"):                 # the same with a lock
            self.assertNotEqual(write(), 0)
            self.assertEqual(len(run.log_like()), 2)    # and reading works next to it

    def test_a_run_in_another_process(self):
        make_store(self.path, 2, ["gb", "mbh"])
        code = textwrap.dedent(f"""
            import sys, time
            from tests import _stores
            backend = _stores.open_backend({self.path!r}, ["gb", "mbh"])
            print("ready", flush=True)
            end = time.monotonic() + 6
            row = 2
            while time.monotonic() < end:
                _stores.save(backend, row, ["gb", "mbh"])
                row += 1
                time.sleep(0.2)
            print(row, flush=True)
        """)
        writer = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True,
                                  cwd=ROOT)
        self.enterContext(mock.patch.object(store_module, "QUIET", 0.05))
        try:
            self.assertEqual(writer.stdout.readline(), "ready\n")
            run, seen = lisatools.open_store(self.path), set()
            while writer.poll() is None:
                run.refresh()
                seen.add(run.iterations)
                for name in run:
                    table = run[name].samples(discard=max(run.iterations - 3, 0), basis="physical")
                    row = int(table.iteration.max())
                    self.assertEqual(row, run.iterations - 1)
                    state = _stores.state(row, ["gb", "mbh"])
                    transform = _stores.transforms()[name]
                    branch = state.branches[name]
                    np.testing.assert_array_equal(
                        table[table.iteration == row].iloc[:, 3:],
                        transform.both_transforms(branch.coords[0][branch.inds[0]]))
                self.assertEqual(len(run.log_like()), run.iterations)
            saved = int(writer.stdout.readline())
        finally:
            writer.kill()
            writer.wait()
            writer.stdout.close()
        self.assertGreater(len(seen), 3)
        self.assertEqual(run.refresh(), saved)


class ARunTest(StoreCase):
    """A short fit of the instrument noise, the foreground and a sine wave of our own."""

    N, DT = 64 * 64, 5.0

    @classmethod
    def line(cls, log10_amp, f_mhz):
        from lisatools.domains import TDSettings, TDSignal

        t = np.arange(cls.N) * cls.DT
        phases = 2 * np.pi * (1e-3 * f_mhz * t + np.arange(3)[:, None] / 3)
        return TDSignal(10**log10_amp * np.sin(phases),
                        TDSettings(N=cls.N, dt=cls.DT, t0=0.0, force_backend="cpu"))

    def make_fit(self, delays=None, line=True, **general):
        """The fit with its store in the test's folder. ``delays``: unequal arms."""
        from eryn.prior import ProbDistContainer, uniform_dist

        from lisatools.globalfit import FunctionMove
        from lisatools.globalfit.stock import erebor
        from tests._orbits import small_orbits

        def move(model, state):
            for w, walker in enumerate(model.analysis_container_arr):
                leaf = state.branches["line"].coords[0, w, 0]
                walker.add_signal_to_data({"line": leaf.copy()})
                leaf[1] += 1e-3
                walker.subtract_signal_from_data({"line": leaf.copy()})
            return state, np.ones(state.log_like.shape, dtype=bool)

        fit = erebor.noise_only_lite(data_mode="synthetic", file_store_dir=self.folder,
                                     base_file_name="fit", make_diagnostic_plots=False)
        fit.general.nf = fit.general.nt = 64
        fit.general.orbits = fit.general.gpu_orbits = small_orbits()
        fit.general.unequal_arm = False
        for name, value in general.items():
            setattr(fit.general, name, value)
        fit.psd.log_sampling, fit.galfor.log_sampling = True, False
        if line:
            # with several ranks the function has the residuals of some walkers only, so it does the bookkeeping
            move = FunctionMove(move, residual="full")
            fit.add_branch("line", ndim=2, signal_gen=self.line, moves=[move],
                           priors=ProbDistContainer({"log10_amp": uniform_dist(-22.0, -20.0),
                                                     "f_mhz": uniform_dist(2.0, 6.0)}))
        if delays is not None:
            fit.psd.instrument_component_cls = UnequalArmInstrumentNoise
            fit.psd.instrument_component_kwargs = {"ltts": delays}
        return fit

    def fit(self, iterations, **options):
        """Continue the store in the test's folder, or start it."""
        fit = self.make_fit(**options)
        fit.build()
        for _, state in fit.sample(iterations=iterations):
            pass
        return fit, state

    def test_a_run_describes_its_store_and_continues_it(self):
        fit, state = self.fit(3)
        self.assertEqual(fit.general_info.main_file_path, self.path)
        run = lisatools.open_store(self.path)
        records = {name: run.record(f"branches/{name}") for name in run}
        self.assertEqual({k: (v["sub_backend"], v["transform"]) for k, v in records.items()},
                         {"psd": ("ModuleSubBackend", "psd_log"), "line": ("", "none"),
                          "galfor": ("ModuleSubBackend", "none")})
        self.assertEqual(run["line"].parameters("physical"), ["log10_amp", "f_mhz"])
        np.testing.assert_array_equal(run.log_like().iloc[-1], state.log_like[0])

        # The snapshot of the third iteration, and the same residual made from the parameters.
        residual = run.residual(walker=2)
        rebuilt = run.residual(2, 2, data=fit.general_info.input_data_residual_array,
                               signal_gen={"line": self.line})
        scale = np.abs(rebuilt.arr).max()
        np.testing.assert_allclose(residual.arr, rebuilt.arr, atol=1e-6 * scale)
        line = run["line"].template(self.line, walker=2)
        np.testing.assert_allclose(run.data().arr - line.arr, residual.arr, atol=1e-6 * scale)
        self.assertGreater(np.abs(line.arr).max(), 1e-3 * scale)
        self.assertIs(type(run.residual()), type(line))
        psd = run["psd"].samples(2, discard=2, basis="physical")
        noise = fit.general_info.sensitivity_backend(
            "test", psd[["Soms_d", "Sa_a"]].to_numpy()[0],
            galfor_params=run["galfor"].samples(2, discard=2).iloc[0, 3:].to_numpy(float))
        np.testing.assert_array_equal(run.sensitivity(walker=2).sens_mat, noise.sens_mat)
        # Together they give the stored likelihood, to the precision of the snapshot.
        again = lisatools.AnalysisContainer(residual, run.sensitivity(walker=2)).likelihood()
        self.assertAlmostEqual(again, run.log_like().loc[2, 2], delta=1e-2)
        with self.assertRaisesRegex(NotInStore, "holds iteration 2, not 0"):
            run.residual(0)
        with self.assertRaisesRegex(NotInStore, "Pass the function that makes the template"):
            run["line"].template()
        with self.assertRaisesRegex(NotInStore, "no source in leaf 1"):
            run["line"].template(self.line, leaf=1)

        # A second run continues the store.
        table = run["psd"].samples()
        self.fit(2)
        self.assertEqual(run.refresh(), 5)
        pandas.testing.assert_frame_equal(run["psd"].samples().iloc[:len(table)], table)
        with self.assertWarnsRegex(UserWarning, "does not belong to this store"):
            with np.load(snapshot := self.path[:-3] + "_residual_snapshot.npz") as old:
                np.savez(snapshot, **{**old, "store_row": 1})
            run.residual()
        os.remove(snapshot)
        with self.assertRaisesRegex(NotInStore, "holds parameters, not data"):
            run.data()

    def breathing(self):
        t = np.arange(-50.0, self.N * self.DT + 50.0, 25.0)
        return LinkDelayTable(t, 8.3 + 0.15 * np.sin(np.add.outer(t / 3000, np.arange(6))))

    def test_unequal_arms_need_nothing_from_outside(self):
        delays = self.breathing()
        fit, state = self.fit(3, delays=delays)
        run = lisatools.open_store(self.path)
        self.assertEqual(run.record("noise/light_travel_times")["delays"].shape, (64, 6))
        for walker in range(4):
            again = lisatools.AnalysisContainer(run.residual(walker=walker),
                                                run.sensitivity(walker=walker)).likelihood()
            self.assertAlmostEqual(again, state.log_like[0, walker], delta=1e-2)
        levels = run["psd"].samples(1, discard=2, basis="physical").iloc[0, 3:].to_numpy(float)
        np.testing.assert_array_equal(
            run.noise_model()("test", levels).sens_mat,
            fit.general_info.sensitivity_backend("test", levels).sens_mat)

    def test_an_older_store_is_continued(self):
        """It gets the record at the first start, and a session at the next. No row changes."""
        delays = self.breathing()
        self.fit(2, delays=delays)
        _stores.make_older(self.path)
        reference = os.path.join(self.folder, "reference.h5")
        shutil.copy(self.path, reference)

        other = LinkDelayTable(delays.t, delays.ltts + 1e-3)
        with self.assertRaisesRegex(ValueError, "noise-model identity differs"):
            self.fit(1, delays=other)
        with self.assertRaisesRegex(ValueError, "min_freq .*ON_OTHER_DATA=warn"):
            self.fit(1, delays=delays, min_freq=1.7e-3)
        everything = _stores.everything
        self.assertEqual(everything(self.path, without=()), everything(reference, without=()))

        for start in (2, 3):
            self.fit(1, delays=delays)
            run = lisatools.open_store(self.path)
            self.assertEqual(list(run.sessions().first_iteration), list(range(2, start + 1)))
        self.assertRegex(run.record("sessions/000")["earlier_rows"], "rows 0 to 1 .* not known")
        self.assertEqual(run.record("noise/light_travel_times")["delays"].shape, (64, 6))
        self.assertEqual(run.sensitivity(0).sens_mat.shape[0], 3)
        with h5py.File(reference) as old, h5py.File(self.path) as new:
            old, new = old["global_fit"], new["global_fit"]
            for group in ("domain_settings", "noise_model_identity"):
                self.assertEqual(everything(self.path, f"global_fit/{group}"),
                                 everything(reference, f"global_fit/{group}"))
            rows = []
            old.visititems(lambda name, node: rows.append(name)
                           if isinstance(node, h5py.Dataset) and node.maxshape[:1] == (None,)
                           else None)
            self.assertGreater(len(rows), 15)
            for name in rows:
                self.assertEqual(old[name][:2].tobytes(), new[name][:2].tobytes(), name)

    def test_an_older_store_with_synthetic_data(self):
        """It does not name its data. Others show in the log-likelihood of its last row."""
        self.fit(2)
        _stores.make_older(self.path)
        before = _stores.everything(self.path, without=())
        with self.assertRaisesRegex(ValueError, "Cannot resume.*log-likelihood.*ON_OTHER_DATA=warn"):
            self.fit(1, noise_seed=5)
        self.assertEqual(_stores.everything(self.path, without=()), before)
        with self.assertLogs("lisatools.globalfit.run_record", "WARNING") as logged:
            self.fit(1, noise_seed=5, on_other_data="warn")
        self.assertIn("The run goes on", logged.output[0])
        self.assertEqual(lisatools.open_store(self.path).iterations, 3)

    def test_the_log_likelihood_is_compared_at_every_start(self):
        self.fit(2)
        with self.assertLogs("lisatools.globalfit.run_record", "INFO") as logged:
            self.fit(1)
        lines = [record for record in logged.records if "log-likelihood" in record.getMessage()]
        self.assertEqual([line.levelname for line in lines], ["INFO"])
        # A tool has moved a source: a warning, and the run goes on.
        with h5py.File(self.path, "a") as f:
            f["global_fit/chain/line"][2, 0, 0, 1, 0, 0] = -20.5
        with self.assertLogs("lisatools.globalfit.run_record", "WARNING") as logged:
            self.fit(1)
        self.assertIn("for walker 1", logged.output[0])
        self.assertEqual(lisatools.open_store(self.path).iterations, 4)

    def test_the_coarse_likelihood_needs_only_the_store(self):
        """Its weights belong to the noise levels at the first start, which a side file holds."""
        def run(iterations):
            # This likelihood is for noise only.
            fit = self.make_fit(line=False, coarse_Q=4, coarse_fiducial="initial")
            fit.build()
            list(fit.sample(iterations=iterations))
            return fit

        fit = run(2)
        side = pathlib.Path(fit.general_info.artifacts_file_dir, "coarse_wdm_initial_fiducial.npz")
        with np.load(side) as saved:
            levels = {name: saved[name] for name in ("psd", "galfor")}
        weights = fit.general_info.coarse_wdm_statistic.Qeff
        side.unlink()
        again = run(1)
        self.assertFalse(side.exists())
        for name, values in levels.items():
            np.testing.assert_array_equal(again.general_info.coarse_fiducial_params[name], values)
        np.testing.assert_array_equal(again.general_info.coarse_wdm_statistic.Qeff, weights)
        self.assertEqual(lisatools.open_store(self.path).iterations, 3)

    def test_several_ranks_write_them_once(self):
        """A head, a computing rank and a rank that only saves."""
        from lisatools.globalfit.communication.fakecomm import FakeWorld
        from lisatools.globalfit.communication.ranks import prepare_rank
        from lisatools.globalfit.run import GlobalFit
        from tests._orbits import small_orbits

        small_orbits()                                  # made once, before the threads start
        roles, writers = {}, []

        def counted(*args, **kwargs):
            writers.append(1)
            return write_run(*args, **kwargs)

        def rank_body(rank, comm):
            fit = self.make_fit(delays=self.breathing())
            fit.general.num_iterations = 2
            roles[rank] = prepare_rank(fit, comm).role_of(rank).value
            fit.build()
            GlobalFit(fit, comm).run_global_fit()

        with mock.patch("lisatools.globalfit.run.write_run", counted):
            FakeWorld(3, timeout=120.0).run(rank_body)
        self.assertEqual(sorted(roles.values()), ["compute", "head", "saver"])
        self.assertEqual(len(writers), 1)
        run = lisatools.open_store(self.path)
        self.assertEqual((run.iterations, run.sensitivity().sens_mat.shape[0]), (2, 3))

    def test_a_store_with_the_records_continues(self):
        self.fit(1)
        run = lisatools.open_store(self.path)
        records, table = run.record(), run["psd"].samples()
        self.fit(1)
        self.assertEqual(run.refresh(), 2)
        pandas.testing.assert_frame_equal(run.record().loc[records.index], records)
        pandas.testing.assert_frame_equal(run["psd"].samples().iloc[:len(table)], table)


if __name__ == "__main__":
    unittest.main()

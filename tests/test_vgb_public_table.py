"""The public table of verification binaries, and when a fit uses it.

No test here reads the mojito data folder: every fit gets an empty folder, or one that holds a
small invented table in the format of the mojito one.
"""

import contextlib
import copy
import io
import os
import tempfile
import unittest
from types import SimpleNamespace

import h5py
import numpy as np

from lisatools.globalfit.hdfbackend import GFHDFBackend
from lisatools.globalfit.run import check_store_vgb_table
from lisatools.globalfit.run_record import write_binaries
from lisatools.globalfit.stock import erebor
from lisatools.globalfit.stock.erebor.vgb import (
    PUBLIC_VGB_TABLE,
    VGBSettings,
    VGBSetup,
    load_public_vgb_table,
    load_vgb_table,
    prepare_vgb_branch,
    vgb_fixed_basis,
    vgb_sampled_basis,
)

MSUN_S = 4.925491e-6        # G Msun / c^3
KPC_S = 1.029271e11         # kpc / c
LOG = "lisatools.globalfit.stock.erebor.vgb"


def invented_table(folder, n=3):
    """Write a table in the mojito format under ``folder``, and return its columns."""
    from gbgpu.utils.utility import get_fdot

    from lisatools.globalfit.stock.erebor.transforms import gb_amp_from_dist

    x = np.arange(n, dtype=float)
    f0, mc, d_kpc = 1e-3 * (1.5 + x), 0.2 + 0.1 * x, 1.0 + x
    columns = {
        "ID": np.array([f"invented {i}" for i in range(n)], dtype="S"),
        "Amplitude": gb_amp_from_dist(f0, mc, d_kpc),
        "ChirpMassSSBFrame": mc,
        "Declination": 0.1 + 0.2 * x,
        "GW22FrequencyDerivativeSourceFrame": get_fdot(f=f0, Mc=mc) * (1.0 - 0.5 * x),
        "GW22FrequencySSBFrame": f0,
        "InclinationAngle": 0.4 + 0.3 * x,
        "LuminosityDistance": d_kpc * 1e-3,
        "PolarisationAngle": 0.3 + 0.2 * x,
        "RightAscension": 1.0 + x,
        "TrueAnomaly": 0.5 + x,
    }
    os.makedirs(os.path.join(folder, "catalogues"), exist_ok=True)
    path = os.path.join(folder, "catalogues", "vgb_cat_mojito_lite_processed.hdf5")
    with h5py.File(path, "w") as f:
        for name, values in columns.items():
            f.create_dataset(f"Binaries/{name}", data=values)
    return columns


def general(folder, **kwargs):
    """What prepare_vgb_branch needs of a built general setup."""
    values = dict(
        catalogue={}, domain_settings=None, Tobs=3.15e7, min_freq=0.0, max_freq=1.0,
        mojito_data_path=folder, tdi_chan="XYZ", force_backend="cpu", ntemps=1, data_t0=1234.0,
    )
    return SimpleNamespace(**{**values, **kwargs})


class Folder(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = tmp.name


class ReadTable(Folder):
    def setUp(self):
        super().setUp()
        self.table = load_public_vgb_table()["vgb"]

    def test_the_binaries_of_the_paper(self):
        # The abstract: 18 verification binaries, and 22 more after 48 months
        self.assertEqual(len(set(self.table["ID"])), 40)
        with open(PUBLIC_VGB_TABLE, encoding="utf-8") as handle:
            text = handle.read()
        self.assertEqual(text.count(",verification,"), 18)
        self.assertEqual(text.count(",detectable,"), 22)
        for name, column in self.table.items():
            self.assertEqual(column.shape, (40,), name)
            if name not in ("ID", "GW22FrequencyError"):
                self.assertTrue(np.isfinite(column).all(), name)

    def test_units(self):
        """AM CVn, with the paper's formulas and the numbers of its tables."""
        i = list(self.table["ID"]).index("AM CVn")
        row = {name: column[i] for name, column in self.table.items()}
        f, m1, m2 = 2 / 1028.7322, 0.68, 0.125
        mc = (m1 * m2) ** (3 / 5) / (m1 + m2) ** (1 / 5)
        amplitude = 2 * (mc * MSUN_S) ** (5 / 3) * (np.pi * f) ** (2 / 3) / (0.302 * KPC_S)
        fdot = 96 / 5 * (mc * MSUN_S) ** (5 / 3) * (np.pi * f) ** (11 / 3) / np.pi
        self.assertAlmostEqual(row["GW22FrequencySSBFrame"] / f, 1, places=12)
        self.assertAlmostEqual(row["ChirpMassSSBFrame"] / mc, 1, places=12)
        self.assertAlmostEqual(row["Amplitude"] / amplitude, 1, places=4)
        self.assertAlmostEqual(row["GW22FrequencyDerivativeSourceFrame"] / fdot, 1, places=4)
        self.assertAlmostEqual(row["LuminosityDistance"], 302e-6, places=12)
        self.assertAlmostEqual(row["GW22FrequencyError"] / (f * 0.0003 / 1028.7322), 1, places=6)
        self.assertAlmostEqual(np.rad2deg(row["InclinationAngle"]), 43)
        # AM CVn is at 12h 34m 54.6s, +37d 37m 44s
        self.assertAlmostEqual(np.rad2deg(row["RightAscension"]) / 15, 12 + 34.91 / 60, places=3)
        self.assertAlmostEqual(np.rad2deg(row["Declination"]), 37.629, places=3)

    def test_the_positions_fit_the_names(self):
        import re

        checked = 0
        for name, ra in zip(self.table["ID"], np.rad2deg(self.table["RightAscension"])):
            digits = re.search(r"(?<!4U)J(\d\d)(\d\d)", name)
            if digits:
                checked += 1
                minutes = 60 * int(digits[1]) + int(digits[2])
                self.assertLess(abs(4 * ra - minutes), 1.6, name)
        self.assertGreater(checked, 25)

    def test_a_wrong_number_of_columns_is_refused(self):
        with open(PUBLIC_VGB_TABLE, encoding="utf-8") as handle:
            lines = handle.read().splitlines()
        head = next(i for i, line in enumerate(lines) if line.startswith("name,"))
        for i in (head, head + 5):
            for change in (lambda line: line + ",1", lambda line: line.rpartition(",")[0]):
                bad = os.path.join(self.folder, "bad.csv")
                with open(bad, "w", encoding="utf-8") as handle:
                    handle.write("\n".join(lines[:i] + [change(lines[i])] + lines[i + 1:]))
                with self.assertRaisesRegex(ValueError, "columns"):
                    load_public_vgb_table(bad)


class ChooseTable(Folder):
    def test_the_public_one_without_the_folder(self):
        table, source = load_vgb_table(os.path.join(self.folder, "nowhere"))
        self.assertEqual(source, "public")
        self.assertEqual(len(table["vgb"]["ID"]), 40)

    def test_the_mojito_one_where_it_is_found(self):
        columns = invented_table(self.folder)
        table, source = load_vgb_table(self.folder)
        self.assertEqual(source, "mojito")
        self.assertEqual(set(table["vgb"]), set(columns))
        for name, values in columns.items():
            np.testing.assert_array_equal(table["vgb"][name], values)

    def test_the_setting(self):
        invented_table(self.folder)
        self.assertEqual(load_vgb_table(self.folder, "public")[1], "public")
        with self.assertRaises(FileNotFoundError):
            load_vgb_table(os.path.join(self.folder, "nowhere"), "mojito")
        with self.assertRaisesRegex(ValueError, "VGB_TABLE"):
            load_vgb_table(self.folder, "Public")


class PrepareBranch(Folder):
    def test_all_sources_without_the_folder(self):
        for chirp in (False, True):
            with self.subTest(chirp_mass_basis=chirp):
                fit = erebor.get_stock("all_sources", mojito_data_path=self.folder)
                fit.vgb.chirp_mass_basis = chirp
                with self.assertLogs(LOG, "WARNING") as log:
                    vgb = fit._prepare_vgb(copy.deepcopy(fit.vgb), general(self.folder))
                self.assertEqual(len(log.output), 2 + (fit.general.data_mode == "mojito"))
                self.assertIn("the 40 of the public table, because the mojito table is not in",
                              log.output[0])
                for part in ("Kupfer et al., ApJ 963, 100 (March 2024)", "arXiv:2302.12719v3 of 25 "
                             "January 2024", "list of 19 February 2024", "made for lisatools on 30 "
                             "December 2026."):
                    self.assertIn(part, log.output[1])
                self.assertEqual((vgb.nleaves_min, vgb.nleaves_max), (40, 40))
                self.assertEqual(vgb.injection.shape, (40, len(vgb_sampled_basis(vgb))))
                self.assertEqual(vgb.fixed_params.shape, (40, len(vgb_fixed_basis(vgb))))
                self.assertEqual(vgb.table_record["source"], "public")
                self.assertEqual(vgb.table_record["names"][0], "HM Cnc")
                self.assertEqual(vgb.t0, 1234.0)            # the start of the data
                # a scatter that multiplies has to move every parameter but the ratio
                ratio = vgb_sampled_basis(vgb).index("fdot_astro_ratio")
                np.testing.assert_allclose(vgb.injection[:, ratio], 0, atol=1e-12)
                self.assertTrue((np.abs(np.delete(vgb.injection, ratio, axis=1)) > 1e-3).all())

    def test_the_mojito_table_takes_the_same_way_as_before(self):
        """From its file, or loaded with the data: the same numbers, and no message."""
        columns = invented_table(self.folder)
        prepared = []
        for catalogue in ({}, {"VGB": {0: columns}}):
            with self.assertNoLogs(LOG, "WARNING"):
                prepared.append(prepare_vgb_branch(
                    VGBSettings(), general(self.folder, catalogue=catalogue), data_mode="mojito"
                ))
        a, b = prepared
        np.testing.assert_array_equal(a.injection, b.injection)
        np.testing.assert_array_equal(a.fixed_params, b.fixed_params)
        self.assertEqual(a.nleaves_max, 3)
        self.assertNotEqual(a.t0, 1234.0)                   # the epoch of the mojito catalogue
        np.testing.assert_array_equal(a.fixed_params[:, 0], columns["GW22FrequencySSBFrame"] * 1e3)
        self.assertEqual(a.table_record, {"source": "mojito",
                                          "names": ["invented 0", "invented 1", "invented 2"]})

    def test_data_that_are_not_synthetic(self):
        """The binaries whose published period is not good enough are named."""
        with self.assertLogs(LOG, "WARNING") as log:
            prepare_vgb_branch(VGBSettings(), general(self.folder), data_mode="mojito")
        self.assertEqual(len(log.output), 3)
        self.assertIn("SDSSJ1351", log.output[2])
        self.assertNotIn("ZTFJ1539", log.output[2])


class SyntheticData(Folder):
    def rows(self, name, branches):
        fit = erebor.get_stock(name, mojito_data_path=self.folder, data_mode="synthetic")
        for branch in list(fit._branch_names):
            if branch not in branches:
                fit.remove_branch(branch)
        gs = copy.deepcopy(fit.general)
        fit.adjust_general(gs)
        fit.set_default_processor(gs)
        return gs.processor_init_kwargs

    def test_the_injected_binaries_are_those_of_the_table(self):
        public = load_public_vgb_table()["vgb"]
        for name in ("vgb", "all_sources"):
            with self.subTest(name):
                kwargs = self.rows(name, ("vgb",))
                if name == "all_sources":
                    ((_, kwargs),) = kwargs["processor_specs"]
                rows = kwargs["injection_params"]
                self.assertEqual(rows.shape, (40, 9))
                np.testing.assert_allclose(rows[:, 0], public["Amplitude"], rtol=1e-12)
                np.testing.assert_allclose(rows[:, 1], public["GW22FrequencySSBFrame"], rtol=1e-12)
                np.testing.assert_allclose(rows[:, 7], public["RightAscension"], rtol=1e-12)

    def test_with_the_mojito_table(self):
        invented_table(self.folder)
        self.assertEqual(self.rows("vgb", ("vgb",))["injection_params"].shape, (3, 9))
        vgb = self.rows("vgb", ("vgb",))["injection_params"]
        rows = {}
        for branches in (("gb",), ("vgb", "gb")):
            ((_, kwargs),) = self.rows("all_sources", branches)["processor_specs"]
            rows[branches] = kwargs["injection_params"]
        np.testing.assert_array_equal(rows["vgb", "gb"], np.vstack([rows["gb",], vgb]))


class ContinueRun(Folder):
    """A store keeps its table."""

    def branch(self, table):
        return prepare_vgb_branch(
            VGBSettings(table=table), general(self.folder), data_mode="synthetic"
        )

    def setUp(self):
        super().setUp()
        invented_table(self.folder)
        self.info = {name: self.branch(name) for name in ("public", "mojito")}

    def stored(self, name):
        path = os.path.join(self.folder, f"{name}.h5")
        backend = GFHDFBackend(path)
        with h5py.File(path, "w") as f:
            f.create_group(backend.name)
        self.assertIsNone(backend.read_record("branches/vgb/binaries"))
        info = self.info[name]
        with h5py.File(path, "a") as f:
            write_binaries(f[backend.name], "vgb", info.table_record, info.fixed_params)
        return backend.read_record("branches/vgb/binaries")

    def test_the_record(self):
        stored = self.stored("public")
        self.assertEqual(stored["source"], "public")
        self.assertEqual(stored["names"], list(load_public_vgb_table()["vgb"]["ID"]))
        np.testing.assert_array_equal(stored["fixed_params"], self.info["public"].fixed_params)

    def test_the_same_table_goes_on(self):
        for name, info in self.info.items():
            check_store_vgb_table(self.stored(name), info, "run.h5")
        check_store_vgb_table(None, None, "run.h5")                     # a fit without them
        check_store_vgb_table(None, self.info["mojito"], "run.h5")      # a store without a record

    def test_another_table_is_refused(self):
        with self.assertRaisesRegex(ValueError, "VGB_TABLE=public"):
            check_store_vgb_table(self.stored("public"), self.info["mojito"], "run.h5")
        for stored in (self.stored("mojito"), None):
            with self.assertRaisesRegex(ValueError, "MOJITO_DATA_PATH"):
                check_store_vgb_table(stored, self.info["public"], "run.h5")

    def test_synthetic_data_from_before_they_held_the_binaries(self):
        with self.assertRaisesRegex(ValueError, "did not contain the verification binaries"):
            check_store_vgb_table(None, self.info["mojito"], "run.h5", synthetic_data=True)
        for name, info in self.info.items():
            check_store_vgb_table(self.stored(name), info, "run.h5", synthetic_data=True)
        check_store_vgb_table(None, None, "run.h5", synthetic_data=True)   # without the branch

    def test_a_changed_position_is_refused(self):
        stored = self.stored("public")
        stored["fixed_params"][7, 1] += 1e-6
        with self.assertRaisesRegex(ValueError, "Cannot resume"):
            check_store_vgb_table(stored, self.info["public"], "run.h5")


class Cite(unittest.TestCase):
    def test_the_paper(self):
        from lisatools.cmd.citations import main

        self.assertIn("Kupfer", VGBSetup.citation())
        for argv in (["lisatools.globalfit.stock.erebor.vgb"], []):
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(main(argv), 0)
            self.assertIn("10.3847/1538-4357/ad2068", out.getvalue())


if __name__ == "__main__":
    unittest.main()

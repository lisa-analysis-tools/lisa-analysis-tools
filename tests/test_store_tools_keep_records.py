"""Every tool that copies or edits a store keeps what the store says about its run.

The record has the grid (with the wavelet window arrays), the noise model, the light travel times
and, per branch, the sub-backend class and the transform. A copy without them cannot give the noise
or the physical parameters any more. An older store has the first two in groups of their own.
"""

import contextlib
import io
import os
import shutil
import sys
import tempfile
import unittest
from unittest import mock

import h5py
import numpy as np

from lisatools.globalfit import store as store_module
from lisatools.globalfit.engine import array_digest
from lisatools.globalfit.hdfbackend import _atomic_backup_copy
from lisatools.globalfit.monitor import _store_extract
from lisatools.globalfit.recipe import Recipe
from lisatools.globalfit.run_record import write_run
from lisatools.globalfit.store import open_store
from lisatools.globalfit.store_record import write_seconds
from lisatools.sensitivity import LinkDelayTable
from tests import _stores

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "scripts", "fstat_proposal"))
import compact_gf_store  # noqa: E402
import rerung_store_branches  # noqa: E402
import rescale_store_walkers  # noqa: E402
import reset_recipe_stage  # noqa: E402
import salvage_recipe_group  # noqa: E402

OLD_NAMES = ("domain_settings", "noise_model_identity")
NAMES = ["gb", "vgb", "emri", "psd"]
ROWS, COLUMNS = 4, _stores.GRID["Nt"]


def make_store(path, delays):
    """A store of a run with unequal arms, with as many allocated rows as time columns."""
    tables = (delays.t, delays.ltts) if isinstance(delays, LinkDelayTable) else (delays,)
    identity = {**_stores.IDENTITY, "unequal_arm": True,
                "instrument_component": "UnequalArmInstrumentNoise",
                "ltts_digest": array_digest(*tables)}
    noise = {"sensitivity_init_kwargs": {"instrument_component_kwargs": {"ltts": delays}}}
    backend = _stores.make_store(path, ROWS, NAMES, identity=identity, **noise)
    write_run(backend, _stores.a_run(NAMES, **noise), identity)     # a second session
    recipe = Recipe([])
    recipe.add_recipe_component(None, name="pe")
    backend.add_recipe(recipe)
    with backend.open("a") as f:
        write_seconds(f["global_fit"], 1, {"in_model": 2.5})
    backend.grow(COLUMNS - ROWS, None)


def content(path):
    """``{name: (attributes, array)}`` of everything in the record, under all its names."""
    found = {}
    with h5py.File(path, "r") as f:
        def note(name, obj):
            value = obj[()] if isinstance(obj, h5py.Dataset) else None
            attrs = {k: np.asarray(v).tolist() for k, v in obj.attrs.items()}
            found[name] = (attrs, None if value is None else repr(np.asarray(value).tolist()))
            for key in obj if isinstance(obj, h5py.Group) else ():
                note(f"{name}/{key}", obj[key])

        run = f["global_fit"]
        for group in ("record", *OLD_NAMES):
            if group in run:
                note(group, run[group])
        if "record" in run:         # the parts that two sessions share are there once
            for part in ("settings", "versions"):
                first, second = (run[f"record/sessions/{i:03d}/{part}"] for i in (0, 1))
                found[f"shared {part}"] = first == second
            found["links"] = [run.get(name, getlink=True).path for name in OLD_NAMES]
    return found


def compacted(old, new):
    compact_gf_store.build_compacted(old, new, "global_fit", ROWS - 1)
    assert not compact_gf_store.verify(old, new, "global_fit", ROWS - 1)


def rescaled(mode):
    return lambda old, new: rescale_store_walkers.build_rescaled(old, new, "global_fit", 2, mode)


def salvaged(old, new):
    salvage_recipe_group.salvage(old, new, {"pe": {"status": False, "order num": 1}})


def backup_copy(old, new):
    _atomic_backup_copy(old)
    os.replace(old[:-3] + "_running_backup_copy.h5", new)


def edited_by(tool, *arguments):
    def edit(old, new):
        shutil.copy(old, new)
        tool.main([new, *arguments, "--apply"])
    return edit


TOOLS = {
    "rescale_store_walkers lag": rescaled("lag"),
    "rescale_store_walkers tile": rescaled("tile"),
    "compact_gf_store": compacted,
    "salvage_recipe_group": salvaged,
    "the short copy of the monitor": lambda old, new: _store_extract.extract(old, new, keep=2),
    "the running backup copy": backup_copy,
    "rerung_store_branches": edited_by(rerung_store_branches, "--set", "emri=3", "--no-backup"),
    "reset_recipe_stage": edited_by(reset_recipe_stage, "pe", "--iteration", "2"),
}


class StoreToolsKeepRecordsTest(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.folder)
        self.enterContext(mock.patch.object(store_module, "QUIET", 0.0))
        self.old = os.path.join(self.folder, "fit_testing.h5")

    def test_every_tool(self):
        t = np.arange(-40.0, COLUMNS * 80.0 + 40.0, 5.0)
        table = LinkDelayTable(t, 8.3 + 0.1 * np.sin(np.add.outer(t / 300, np.arange(6))))
        for delays in (table, table.ltts[0]):           # one set per time column, or one for all
            make_store(self.old, delays)
            before, run = content(self.old), open_store(self.old)
            self.assertIn("domain_settings/kwargs/window", before)
            self.assertIn("record/noise/light_travel_times/delays", before)
            self.assertIn("record/branches/vgb/binaries/names", before)
            self.assertTrue(before["shared settings"])
            for name, tool in TOOLS.items():
                with self.subTest(name, delays=type(delays).__name__):
                    new = os.path.join(self.folder, "new_testing.h5")
                    with contextlib.redirect_stdout(io.StringIO()):
                        tool(self.old, new)
                    self.assertEqual(content(new), before)
                    copy = open_store(new)
                    np.testing.assert_array_equal(copy.sensitivity(1, 0).sens_mat,
                                                  run.sensitivity(1, 0).sens_mat)
                    first = copy["emri"].samples(0, basis="physical").iloc[:2]
                    np.testing.assert_array_equal(
                        first, run["emri"].samples(0, basis="physical").iloc[:2])
                    os.remove(new)
            os.remove(self.old)

    def test_a_store_from_before_the_record(self):
        make_store(self.old, np.full(6, 8.3))
        _stores.make_older(self.old)
        before = content(self.old)
        self.assertEqual({name.split("/")[0] for name in before}, set(OLD_NAMES))
        for name, tool in TOOLS.items():
            with self.subTest(name):
                new = os.path.join(self.folder, "new_testing.h5")
                with contextlib.redirect_stdout(io.StringIO()):
                    tool(self.old, new)
                self.assertEqual(content(new), before)
                os.remove(new)

    def test_adding_walkers_twice(self):
        """Three walkers become six, and then the six links look like six walkers."""
        delays = 8.3 + 1e-3 * np.arange(6.0) + np.zeros((COLUMNS, 1))
        make_store(self.old, delays)
        six, twelve = (os.path.join(self.folder, f"{n}_testing.h5") for n in ("six", "twelve"))
        rescaled("lag")(self.old, six)
        rescaled("lag")(six, twelve)
        self.assertEqual(content(twelve), content(self.old))
        run, copy = open_store(self.old), open_store(twelve)
        self.assertEqual((run.nwalkers, copy.nwalkers), (3, 12))
        np.testing.assert_array_equal(copy.log_like()[[0, 1, 2]], run.log_like())
        self.assertEqual(copy.sensitivity(-1, 11).sens_mat.shape,
                         run.sensitivity(-1, 2).sens_mat.shape)

    def test_an_unknown_dataset_is_still_refused(self):
        make_store(self.old, np.full(6, 8.3))
        with h5py.File(self.old, "a") as f:
            f["global_fit"].create_dataset("something/new", data=np.zeros(3))
        with self.assertRaisesRegex(RuntimeError, "something/new: present in the store"):
            rescaled("lag")(self.old, os.path.join(self.folder, "new_testing.h5"))


if __name__ == "__main__":
    unittest.main()

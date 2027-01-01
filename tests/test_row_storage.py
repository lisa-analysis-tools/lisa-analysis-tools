"""Large rows: one per chunk, and the hot temperatures only for some rows when asked for."""

import contextlib
import dataclasses
import io
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import h5py
import numpy as np
import pandas

from lisatools.globalfit import row_storage
from lisatools.globalfit import store as store_module
from lisatools.globalfit.hdfbackend import (
    _atomic_backup_copy,
    _validate_resume_readable,
    promote_backup_if_store_unreadable,
)
from lisatools.globalfit.monitor import _store_extract
from lisatools.globalfit.recipe import Recipe
from lisatools.globalfit.row_storage import NotKept, kept_rows, one_row_per_chunk
from lisatools.globalfit.run_record import copy_for_sharing
from lisatools.globalfit.store import NotInStore, open_store
from tests import _stores

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "fstat_proposal"))
import compact_gf_store  # noqa: E402
import rescale_store_walkers  # noqa: E402
import reset_recipe_stage  # noqa: E402

NAMES = ["gb", "emri", "psd"]
#: So many bytes that of these branches only the rows of ``gb`` count as large.
LARGE = 2000


def setUpModule():
    for patch in (mock.patch.object(store_module, "QUIET", 0.0),
                  mock.patch.object(row_storage, "LARGE_ROW", LARGE)):
        patch.start()
        unittest.addModuleCleanup(patch.stop)


def make_store(path, rows, every=1, names=NAMES):
    """A store whose run keeps every ``every``-th row of the hot temperatures."""
    backend = _stores.make_store(path, 0, names, hot_rows_every=every)
    add_rows(backend, rows, every, names)
    return backend


def add_rows(backend, rows, every, names=NAMES):
    for sub in backend.sub_backend.values():
        sub.hot_rows_every = every
    for row in range(backend.iteration, backend.iteration + rows):
        _stores.save(backend, row, names)


class DefaultTest(unittest.TestCase):
    def test_every_tenth_row(self):
        """The ready-made fits and a fit without them have the same default."""
        from lisatools.globalfit.engine import GeneralSettings
        from lisatools.globalfit.stock import erebor

        field = {f.name: f for f in dataclasses.fields(GeneralSettings)}["hot_rows_every"]
        self.assertEqual(field.default, 10)
        with mock.patch.dict(os.environ):
            os.environ.pop("HOT_ROWS_EVERY", None)
            self.assertEqual(erebor.get_stock("gb_no_fg_lite").general.hot_rows_every, 10)
            os.environ["HOT_ROWS_EVERY"] = "1"
            self.assertEqual(erebor.get_stock("gb_no_fg_lite").general.hot_rows_every, 1)


class Folder(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.folder)
        self.path = os.path.join(self.folder, "fit_testing.h5")
        self.all = os.path.join(self.folder, "all_testing.h5")

    def assert_same_state(self, backend, row, reference=None):
        """The state at ``row`` is, to the last bit, the one that was saved."""
        got = backend.get_a_sample(row)
        want = (reference or _stores.open_backend(self.all, NAMES)).get_a_sample(row)
        for name in NAMES:
            for key in ("chain", "inds"):
                np.testing.assert_array_equal(
                    got.sub_states[name].storage_arrays()[key],
                    want.sub_states[name].storage_arrays()[key], f"{name} {key} {row}")
            np.testing.assert_array_equal(got.branches_coords[name], want.branches_coords[name])


class ChunkTest(Folder):
    def test_large_rows_have_their_own_chunk(self):
        make_store(self.path, 3)
        with h5py.File(self.path) as f:
            run = f["global_fit"]
            self.assertEqual(run["sub_backend/gb/chain"].chunks[0], 1)
            for name in ("sub_backend/gb/inds", "sub_backend/emri/chain", "chain/gb"):
                self.assertGreater(run[name].chunks[0], 1, name)

    def test_nothing_else_changes(self):
        with h5py.File(self.path, "w") as f:
            options = dict(maxshape=(None, 60, 9), dtype="f4", compression="gzip",
                           compression_opts=7, fillvalue=-1.0)
            f.create_dataset("empty", (0, 60, 9), **options).attrs["a"] = 1
            f.create_dataset("rows", (3, 60, 9), **options)
            f.create_dataset("small", (0, 4), maxshape=(None, 4))
            f.create_dataset("fixed", (0, 400, 9), chunks=(4, 400, 9), maxshape=(8, 400, 9))
            before = {name: f[name].chunks for name in f}
            for name in before:
                one_row_per_chunk(f, name)
            data = f["empty"]
            self.assertEqual((data.chunks, data.maxshape, data.dtype, data.compression_opts,
                              data.fillvalue, dict(data.attrs)),
                             ((1, *before["empty"][1:]), (None, 60, 9), "f4", 7, -1.0, {"a": 1}))
            self.assertEqual([f[n].chunks for n in ("rows", "small", "fixed")],
                             [before[n] for n in ("rows", "small", "fixed")])


class HotRowsTest(Folder):
    def test_every_row_by_default(self):
        make_store(self.path, 5)
        with h5py.File(self.path) as f:
            self.assertNotIn("hot_rows", f["global_fit"])
        self.assertEqual(open_store(self.path)["gb"].kept_iterations(), [0, 1, 2, 3, 4])

    def test_some_rows_and_the_latest(self):
        make_store(self.all, 11)
        backend = make_store(self.path, 0, every=4)
        for rows in range(1, 12):
            add_rows(backend, 1, 4)
            kept = open_store(self.path)["gb"].kept_iterations()
            regular = [row for row in range(rows) if row % 4 == 3]
            self.assertEqual(kept[-1], rows - 1)
            self.assertTrue(set(regular) <= set(kept) and len(kept) <= len(regular) + 2, kept)
            for row in kept:
                self.assert_same_state(backend, row)
        self.assertEqual(kept, [3, 7, 9, 10])
        for row in set(range(11)) - set(kept):
            with self.assertRaisesRegex(NotKept, f"Iteration {row} of 'gb' is not in the store"):
                backend.get_a_sample(row)

        # Everything but these rows is as in a store with every row.
        mine, theirs = (_stores.everything(p, without=("record", "hot_rows"))
                        for p in (self.path, self.all))
        self.assertEqual(set(mine), set(theirs))
        for name in mine:
            if name not in ("/sub_backend/gb/chain", "/sub_backend/gb/inds"):
                self.assertEqual(mine[name], theirs[name], name)
        with h5py.File(self.path) as f:
            chain = f["global_fit/sub_backend/gb/chain"]
            self.assertEqual(chain.id.get_num_chunks(), 2 * np.prod(np.ceil(
                np.array(chain.shape[1:]) / chain.chunks[1:])))         # two rows of ten take space

    def test_reading_with_the_backend(self):
        backend, full = make_store(self.path, 9, every=4), make_store(self.all, 9)
        mine, theirs = backend.sub_backend["gb"], full.sub_backend["gb"]
        for pick in (slice(3, 9, 4), (slice(3, 9, 4), 1), 8, (8, 1, 2), [3, 7, 8],
                     (slice(8, 9), slice(None), 0)):
            for name in ("chain", "inds"):
                np.testing.assert_array_equal(mine.get_value(name, slice_vals=pick),
                                              theirs.get_value(name, slice_vals=pick))
        np.testing.assert_array_equal(mine.get_value("chain", thin=4), theirs.get_value("chain", thin=4))
        for pick in (slice(None), (slice(0, 2), 0), 6):
            with self.assertRaises(NotKept):
                mine.get_value("chain", slice_vals=pick)
        np.testing.assert_array_equal(mine.get_value("d_h"), theirs.get_value("d_h"))

    def test_open_store_says_so(self):
        make_store(self.path, 10, every=4)
        make_store(self.all, 10)
        run, full = open_store(self.path), open_store(self.all)
        pandas.testing.assert_frame_equal(run["gb"].samples(), full["gb"].samples())
        pandas.testing.assert_frame_equal(run["emri"].samples(temperature=1),
                                          full["emri"].samples(temperature=1))
        with self.assertRaisesRegex(NotInStore, r"among them the latest, 9.*thin=4"):
            run["gb"].samples(temperature=1)
        pandas.testing.assert_frame_equal(run["gb"].samples(temperature=1, thin=4),
                                          full["gb"].samples(temperature=1, thin=4))
        pandas.testing.assert_frame_equal(run["gb"].samples(temperature=1, discard=9),
                                          full["gb"].samples(temperature=1, discard=9))
        self.assertEqual(list(run.sessions().hot_rows_every), [4])

    def test_switched_when_a_run_is_continued(self):
        make_store(self.all, 13)
        backend = make_store(self.path, 3)
        for rows, every, kept in ((4, 3, [0, 1, 2, 3, 5, 6]), (2, 1, [0, 1, 2, 3, 5, 6, 7, 8]),
                                  (4, 2, [0, 1, 2, 3, 5, 7, 8, 9, 11, 12])):
            add_rows(backend, rows, every)
            self.assertEqual(open_store(self.path)["gb"].kept_iterations(), kept)
            for row in kept:
                self.assert_same_state(backend, row)

    def test_a_run_that_was_stopped_between_the_two_halves_of_a_save(self):
        """First the cold chain is saved, then the sub-stores. Without them the row does not count."""
        names = ["gb", "psd"]           # gb is the first one that is read
        for every in (1, 4):
            with self.subTest(every=every):
                backend = make_store(self.path, 6, every, names)
                for sub in backend.sub_backend.values():
                    sub.save_step = lambda *args, **kwargs: None
                _stores.save(backend, 6, names)
                self.assertEqual(backend.iteration, 7)
                self.assertEqual(open_store(self.path).iterations, 6)
                os.remove(self.path)

    def test_the_end_of_a_stage_is_kept(self):
        make_store(self.all, 9)
        backend = make_store(self.path, 0, every=10)
        recipe = Recipe([])
        for name in ("search", "pe"):
            recipe.add_recipe_component(None, name=name)
        backend.add_recipe(recipe)
        add_rows(backend, 5, 10)
        backend.completed_recipe_step("search", next_step_name="pe")
        add_rows(backend, 4, 10)
        self.assertEqual(open_store(self.path)["gb"].kept_iterations(), [4, 7, 8])
        self.assert_same_state(backend, 4)

    def test_an_older_version_does_not_continue_it(self):
        """It compares the live sources of the cold chain in both halves of the last row."""
        make_store(self.path, 6, every=4)
        with h5py.File(self.path) as f:
            run = f["global_fit"]
            self.assertTrue(run["inds/gb"][5].any())
            self.assertFalse(run["sub_backend/gb/inds"][5].any())


class ResumeTest(Folder):
    def test_a_damaged_latest_row(self):
        backend = make_store(self.path, 5, every=10)
        _atomic_backup_copy(self.path)
        add_rows(backend, 1, 10)
        _validate_resume_readable(self.path)
        with h5py.File(self.path, "a") as f:
            f["global_fit/hot_rows/gb/row"][1] = -1         # as while it is written
        with self.assertRaises(NotKept):
            _validate_resume_readable(self.path)
        self.assertTrue(promote_backup_if_store_unreadable(self.path))
        self.assertEqual(open_store(self.path)["gb"].kept_iterations(), [3, 4])

        with h5py.File(self.path) as f:                         # row 4 is in the first place
            chunk = f["global_fit/hot_rows/gb/chain"].id.get_chunk_info(0)
        self.assertEqual(chunk.chunk_offset[0], 0)
        with open(self.path, "r+b") as f:
            f.seek(chunk.byte_offset + chunk.size // 2)
            f.write(bytes(16))
        with self.assertRaises(OSError):
            _validate_resume_readable(self.path)

    def test_killed_at_any_moment(self):
        """The run goes on from a complete row, and loses one row at most."""
        script = os.path.join(self.folder, "crash.py")
        pathlib.Path(script).write_text(CRASH)
        done = subprocess.run(
            [sys.executable, "-W", "ignore", script, self.path, str(LARGE)], cwd=ROOT,
            capture_output=True, text=True, timeout=300,
            env={**os.environ, "PYTHONPATH": os.pathsep.join([str(ROOT), *sys.path])})
        self.assertEqual(done.returncode, 0, done.stderr[-3000:])
        self.assertIn("25 kills", done.stdout)


#: Forks a writer that saves rows with a backup after each, kills it, and looks at what is left.
CRASH = """
import os, random, signal, sys, time
import numpy as np
from lisatools.globalfit import row_storage
from lisatools.globalfit.hdfbackend import _atomic_backup_copy, promote_backup_if_store_unreadable
from tests import _stores
path, row_storage.LARGE_ROW = sys.argv[1], int(sys.argv[2])
NAMES, EVERY = ["gb", "psd"], 4
def backend():
    out = _stores.open_backend(path, NAMES)
    out.sub_backend["gb"].hot_rows_every = EVERY
    return out
_stores.make_store(path, 0, NAMES)
run = backend(); _stores.save(run, 0, NAMES); _atomic_backup_copy(path)
rng, promoted = random.Random(5), 0
for kill in range(25):
    before = backend().iteration
    ready, say = os.pipe()
    child = os.fork()
    if child == 0:
        run, row = backend(), before
        os.write(say, b"x")
        while True:
            _stores.save(run, row, NAMES)
            _atomic_backup_copy(path)
            row += 1
    os.read(ready, 1); os.close(ready); os.close(say)
    time.sleep(rng.uniform(0.0, 0.25))
    seen = os.path.getsize(path)
    os.kill(child, signal.SIGKILL); os.waitpid(child, 0)
    promoted += promote_backup_if_store_unreadable(path)
    run = backend()
    last = run.iteration - 1
    assert last >= before - 1, (last, before)
    got, want = run.get_last_sample(), _stores.state(last, NAMES)
    for name in NAMES:
        mine, theirs = (s.sub_states[name].storage_arrays() for s in (got, want))
        live = np.asarray(theirs["inds"], dtype=bool)
        np.testing.assert_array_equal(mine["inds"].reshape(live.shape), live)
        np.testing.assert_array_equal(mine["chain"].reshape(theirs["chain"].shape)[live],
                                      theirs["chain"][live])
    _stores.save(run, last + 1, NAMES)          # and the run goes on
    _atomic_backup_copy(path)
print(f"25 kills, {backend().iteration} rows, {promoted} times from the backup")
"""


class ToolsTest(Folder):
    """No tool takes a row that is not there for an empty one."""

    def setUp(self):
        super().setUp()
        backend = make_store(self.path, 0, every=4)
        recipe = Recipe([])
        recipe.add_recipe_component(None, name="pe")
        backend.add_recipe(recipe)
        add_rows(backend, 10, 4)
        make_store(self.all, 10)
        self.new = os.path.join(self.folder, "new_testing.h5")

    def test_more_walkers(self):
        with self.assertRaisesRegex(RuntimeError, "lag mode takes earlier rows"):
            rescale_store_walkers.build_rescaled(self.path, self.new, "global_fit", 2, "lag")
        rescale_store_walkers.build_rescaled(self.path, self.new, "global_fit", 2, "tile")
        run, old = open_store(self.new), open_store(self.path)
        self.assertEqual((run.nwalkers, run["gb"].kept_iterations()),
                         (6, old["gb"].kept_iterations()))
        for walker in range(6):
            mine, theirs = (r["gb"].samples(w, temperature=1, discard=9).drop(columns="walker")
                            for r, w in ((run, walker), (old, walker % 3)))
            pandas.testing.assert_frame_equal(mine, theirs)

    def test_going_back(self):
        for stop, there in ((9, True), (8, True), (7, False), (4, True), (3, False)):
            with self.subTest(stop):
                if there:
                    compact_gf_store.build_compacted(self.path, self.new, "global_fit", stop)
                    self.assertFalse(compact_gf_store.verify(self.path, self.new, "global_fit", stop))
                    self.assert_same_state(_stores.open_backend(self.new, NAMES), stop - 1)
                    os.remove(self.new)
                else:
                    with self.assertRaises(NotKept):
                        compact_gf_store.build_compacted(self.path, self.new, "global_fit", stop)
                shutil.copy(self.path, self.new)
                out, arguments = io.StringIO(), [self.new, "pe", "--iteration", str(stop), "--apply"]
                with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
                    if there:
                        reset_recipe_stage.main(arguments)
                    else:
                        with self.assertRaises(SystemExit):
                            reset_recipe_stage.main(arguments)
                        self.assertIn("cannot go back to iteration", out.getvalue())
                self.assertEqual(_stores.open_backend(self.new, NAMES).iteration, stop if there else 10)

    def test_going_back_and_on(self):
        with contextlib.redirect_stdout(io.StringIO()):
            reset_recipe_stage.main([self.path, "pe", "--iteration", "8", "--apply"])
        backend = _stores.open_backend(self.path, NAMES)
        add_rows(backend, 6, 5)
        make_store(self.all, 14)
        self.assertEqual(open_store(self.path)["gb"].kept_iterations(), [3, 7, 9, 12, 13])
        for row in (3, 7, 9, 12, 13):
            self.assert_same_state(backend, row)

    def test_going_back_before_a_row_that_was_kept(self):
        """Row 7 was one of every 4. It comes again, as one that every 5 does not keep."""
        with contextlib.redirect_stdout(io.StringIO()):
            reset_recipe_stage.main([self.path, "pe", "--iteration", "4", "--apply"])
        add_rows(_stores.open_backend(self.path, NAMES), 8, 5)
        self.assertEqual(open_store(self.path)["gb"].kept_iterations(), [3, 4, 9, 10, 11])

    def test_copies(self):
        with contextlib.redirect_stdout(io.StringIO()):
            _store_extract.extract(self.path, self.new, keep=2)
        shared = os.path.join(self.folder, "shared.h5")
        copy_for_sharing(self.path, shared)
        for copy in (self.new, shared):
            run, old = open_store(copy), open_store(self.path)
            self.assertEqual(run["gb"].kept_iterations(), old["gb"].kept_iterations())
            pandas.testing.assert_frame_equal(run["gb"].samples(temperature=1, thin=4),
                                              old["gb"].samples(temperature=1, thin=4))

    def test_tools_that_cannot(self):
        with h5py.File(self.path) as f:
            with self.assertRaisesRegex(NotKept, "copying a leaf: this store keeps the hot"):
                row_storage.refuse(f["global_fit"], "gb", "copying a leaf")
            row_storage.refuse(f["global_fit"], "emri", "copying a leaf")
            self.assertEqual(kept_rows(f["global_fit"], "emri", 3).tolist(), [0, 1, 2])


if __name__ == "__main__":
    unittest.main()

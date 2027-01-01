"""The WDM lookup-table store: canonical names/paths, build once and save, find on restart,
one builder under a lock while other callers wait, never rebuild over a wrong-grid table."""
from __future__ import annotations

import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

import numpy as np

#: a tiny build (seconds): 4 offsets/layer x 6 layers x 3 fdot rows on an Nf=32 grid
TINY = dict(eps_freq=0.25, eps_fdot=0.5, fdot_max_factor=1.0, batch_size=16)
NF, DT = 32, 10.0


class NamesTest(unittest.TestCase):
    def test_canonical_names_are_the_existing_tables(self):
        from lisatools.wdm_lookup_store import lookup_table_name

        self.assertEqual(lookup_table_name(1440, 2.5), "wdm_lookup_emri_cx_NF1440_DT2p5_TL32_fd8x0p01_nld2.h5")
        self.assertEqual(lookup_table_name(180, 20.0), "wdm_lookup_emri_cx_NF180_DT20_TL32_fd8x0p01_nld2.h5")
        self.assertEqual(lookup_table_name(720, 5.0), "wdm_lookup_emri_cx_NF720_DT5_TL32_fd8x0p01_nld2.h5")

    def test_path_pointer_wins_else_the_run_folder(self):
        from lisatools.wdm_lookup_store import lookup_table_path

        self.assertEqual(lookup_table_path("/x/t.h5", "/run", 1440, 2.5), "/x/t.h5")
        self.assertEqual(lookup_table_path(None, "/run", 1440, 2.5),
                         "/run/wdm_lookup_emri_cx_NF1440_DT2p5_TL32_fd8x0p01_nld2.h5")
        self.assertEqual(lookup_table_path("", "/run", 180, 20.0),
                         "/run/wdm_lookup_emri_cx_NF180_DT20_TL32_fd8x0p01_nld2.h5")
        with self.assertRaises(ValueError):
            lookup_table_path(None, None, 1440, 2.5)


class EnsureTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from lisatools.wdm_lookup_store import build_lookup_table

        cls._dir = tempfile.TemporaryDirectory()
        cls.prebuilt = os.path.join(cls._dir.name, "prebuilt.h5")
        build_lookup_table(cls.prebuilt, Nf=NF, dt=DT, recipe=TINY)

    @classmethod
    def tearDownClass(cls):
        cls._dir.cleanup()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = os.path.join(self.tmp.name, "run", "table.h5")

    def _ensure(self, **kw):
        from lisatools.wdm_lookup_store import ensure_lookup_table

        return ensure_lookup_table(self.path, Nf=kw.pop("Nf", NF), dt=DT, recipe=TINY, **kw)

    def test_missing_is_built_and_saved_then_found_on_restart(self):
        import lisatools.wdm_lookup_store as store
        from lisatools.domains import WDMLookupTable

        self.assertEqual(self._ensure(), "built")
        self.assertTrue(os.path.isfile(self.path))
        t = WDMLookupTable.from_file(self.path, force_backend="cpu")
        self.assertEqual((int(t.Nf), float(t.data_dt)), (NF, DT))
        self.assertEqual(sorted(os.listdir(os.path.dirname(self.path))), ["table.h5"])  # no lock/tmp left
        with mock.patch.object(store, "build_lookup_table",
                               side_effect=AssertionError("rebuilt on restart")):
            self.assertEqual(self._ensure(), "found")

    def test_a_table_on_another_grid_is_refused_never_overwritten(self):
        os.makedirs(os.path.dirname(self.path))
        shutil.copy(self.prebuilt, self.path)
        before = os.path.getmtime(self.path)
        with self.assertRaisesRegex(ValueError, "built for Nf=32"):
            self._ensure(Nf=64)
        self.assertEqual(os.path.getmtime(self.path), before)

    def test_waits_for_another_builder_instead_of_building(self):
        import lisatools.wdm_lookup_store as store

        os.makedirs(os.path.dirname(self.path))
        lock = self.path + ".lock"
        open(lock, "w").close()

        def other_builder():
            time.sleep(0.4)
            shutil.copy(self.prebuilt, self.path + ".tmp")
            os.replace(self.path + ".tmp", self.path)
            os.remove(lock)

        th = threading.Thread(target=other_builder)
        th.start()
        with mock.patch.object(store, "build_lookup_table",
                               side_effect=AssertionError("built twice")):
            status = self._ensure(poll=0.05)
        th.join()
        self.assertEqual(status, "waited")

    def test_a_failed_builder_lock_is_taken_over(self):
        os.makedirs(os.path.dirname(self.path))
        lock = self.path + ".lock"
        open(lock, "w").close()
        threading.Timer(0.3, os.remove, args=(lock,)).start()     # died without a table
        self.assertEqual(self._ensure(poll=0.05), "built")

    def test_a_stale_lock_is_taken_over(self):
        os.makedirs(os.path.dirname(self.path))
        lock = self.path + ".lock"
        open(lock, "w").close()
        os.utime(lock, (time.time() - 100.0, time.time() - 100.0))
        self.assertEqual(self._ensure(poll=0.05, wait_timeout=50.0), "built")

    def test_a_failed_build_leaves_no_lock_and_no_partial_table(self):
        import lisatools.domains as domains

        with mock.patch.object(domains, "WDMLookupTable") as T:
            T.apply_eps_frequency.return_value = (None, None, 21)
            T.apply_eps_fdot.return_value = None
            T.side_effect = RuntimeError("cuda OOM stand-in")
            with self.assertRaisesRegex(RuntimeError, "OOM"):
                self._ensure()
        self.assertEqual(os.listdir(os.path.dirname(self.path)), [])

    def test_a_lock_of_a_process_that_died_here_is_taken_over_at_once(self):
        dead = subprocess.Popen([sys.executable, "-c", ""])
        dead.wait()
        os.makedirs(os.path.dirname(self.path))
        with open(self.path + ".lock", "w") as lock:
            lock.write(f"{socket.gethostname()} {dead.pid}\n")
        self.assertEqual(self._ensure(poll=0.05), "built")


class SharedTableTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.shared, self.run_dir = (os.path.join(self.tmp.name, x) for x in ("shared", "run"))
        os.makedirs(self.run_dir)
        patch = mock.patch.dict(os.environ, LISATOOLS_LOOKUP_TABLE_DIR=self.shared)
        patch.start()
        self.addCleanup(patch.stop)

    def _find(self, recipe=TINY, Nf=NF, dt=DT):
        from lisatools.wdm_lookup_store import find_or_build_lookup_table

        return find_or_build_lookup_table(self.run_dir, Nf=Nf, dt=dt, recipe=recipe)

    def test_built_once_for_all_runs(self):
        path, status = self._find()
        self.assertEqual((status, os.path.dirname(path)), ("built", self.shared))
        self.run_dir += "2"
        self.assertEqual(self._find(), (path, "found"))

    def test_a_table_in_the_folder_of_the_run_wins(self):
        from lisatools.wdm_lookup_store import build_lookup_table, lookup_table_path

        own = lookup_table_path(None, self.run_dir, NF, DT, TINY)
        build_lookup_table(own, Nf=NF, dt=DT, recipe=TINY)
        self.assertEqual(self._find(), (own, "found"))
        self.assertFalse(os.path.exists(self.shared))

    def test_everything_that_changes_the_table_changes_its_name(self):
        import lisatools.wdm_lookup_store as store

        paths = []
        with mock.patch.object(store, "ensure_lookup_table", lambda path, **kw: "found"):
            for change in ({}, dict(m_ref=20), dict(eps_freq=0.5), dict(eps_fdot=0.25),
                           dict(fdot_max_factor=2.0), dict(num_layers_diff=1), dict(time_layers=64)):
                paths.append(self._find(dict(TINY, **change))[0])
            paths += [self._find(Nf=64)[0], self._find(dt=5.0)[0]]
            with mock.patch.object(store, "TABLE_VERSION", 0):
                paths.append(self._find()[0])
            self.assertEqual(self._find(dict(TINY, batch_size=1))[0], paths[0])  # no change of content
        self.assertEqual(len(set(paths)), len(paths))

    def test_a_folder_that_cannot_be_written_is_replaced_by_that_of_the_run(self):
        open(self.shared, "w").close()                    # a file, where the folder should be
        with self.assertLogs("lisatools.wdm_lookup_store", "WARNING"):
            path, status = self._find()
        self.assertEqual((status, os.path.dirname(path)), ("built", self.run_dir))

    def test_several_processes_at_once_build_one_table(self):
        code = ("import sys, logging; logging.basicConfig(level='INFO')\n"
                "from lisatools.wdm_lookup_store import find_or_build_lookup_table as f\n"
                f"print(*f(None, Nf={NF}, dt={DT}, recipe={TINY!r}))")
        jobs = [subprocess.Popen([sys.executable, "-W", "ignore", "-c", code], text=True,
                                 stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) for _ in range(3)]
        found = [job.communicate()[0].split() for job in jobs]
        self.assertEqual(len({path for path, _ in found}), 1)
        self.assertEqual([status for _, status in found].count("built"), 1)
        self.assertEqual(len(os.listdir(self.shared)), 1)


class ContentTest(unittest.TestCase):
    """An entry is one pixel of the wavelet transform of a chirping cosine."""

    def test_entries_against_the_transform(self):
        from lisatools.domains import TDSettings, TDSignal, WDMLookupTable, WDMSettings

        for m_ref, time_layers in ((21, 32), (20, 32)):
            settings = WDMSettings(Nf=48, Nt=64, dt=DT, force_backend="cpu")
            offsets, blocks, m_ref = WDMLookupTable.apply_eps_frequency(0.25, settings, m_ref=m_ref)
            chirps = np.array([-3.0, -0.4, 0.0, 0.4, 1.7]) * settings.layer_df / settings.layer_dt
            with tempfile.TemporaryDirectory() as folder:
                table = WDMLookupTable(settings, 1, m_ref=m_ref, norm_freq_single_layer=offsets,
                                       m_diffs=blocks, fdot_vals=chirps, build_kind="n_ref_complex",
                                       store_path=os.path.join(folder, "t.h5"), time_layers=time_layers)
            sub = table.sub_settings
            t = np.arange(sub.N) * DT - table.t_ref
            wave = np.cos(2 * np.pi * (table.f_vals[None, :, None] + 0.5 * chirps[:, None, None] * t) * t)
            pixel = TDSignal(wave.reshape(-1, sub.N), TDSettings(sub.N, DT, force_backend="cpu")
                             ).wdmtransform(settings=sub, window=np.ones(sub.N))[:, m_ref, table.n_ref]
            # the sign and the order of the two quadratures depend on the block, their sizes do not
            pixel = pixel.reshape(table.table_cx.shape)
            self.assertLess(np.abs(np.abs(table.table_cx) - np.abs(pixel)).max(), 1e-12 * np.abs(pixel).max())
            pairs = np.sort(np.abs([[table.table_cx.real, table.table_cx.imag], [pixel.real, pixel.imag]]), axis=1)
            self.assertLess(np.abs(pairs[0] - pairs[1]).max(), 1e-12 * np.abs(pixel).max())

    def test_many_layers_are_sampled_more_coarsely(self):
        from lisatools.domains import WDMLookupTable
        from lisatools.wdm_lookup_store import build_lookup_table

        tables = []
        with tempfile.TemporaryDirectory() as folder:
            for Nf, dt in ((1440, 2.5), (2880, 1.25)):      # layers of the same duration
                path = build_lookup_table(os.path.join(folder, f"{Nf}.h5"), Nf=Nf, dt=dt, recipe=dict(
                    eps_freq=0.25, eps_fdot=2.0))
                tables.append(WDMLookupTable.from_file(path, force_backend="cpu"))
        self.assertEqual((tables[1].Nf, tables[1].data_dt), (2880, 1.25))
        largest = np.abs(tables[0].table_cx).max()
        self.assertLess(np.abs(tables[1].table_cx - tables[0].table_cx).max(), 1e-6 * largest)


if __name__ == "__main__":
    unittest.main()

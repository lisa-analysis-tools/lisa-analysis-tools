"""The old paths of the galactic-binary moves, which are in ``moves/gb`` now.

``gbspecialstretch`` has the names of all files. Two things must keep working
there: the import of every name, and the replacement of one, which has to reach
the file that uses it. ``gbbands`` and ``gb_chol_cache`` are the new modules
themselves.
"""

import ast
import builtins
import dis
import importlib
import inspect
import pathlib
import pickle
import types
import unittest
from unittest import mock

import numpy as np

from lisatools.globalfit.moves import gb, gb_chol_cache, gbbands
from lisatools.globalfit.moves import gbspecialstretch as gbs


class PageTest(unittest.TestCase):

    def test_the_pages_name_every_file_and_load_nothing(self):
        for package in (gb, gb.optional):
            page = pathlib.Path(package.__file__)
            self.assertEqual(len(ast.parse(page.read_text()).body), 1, "only the docstring")
            for path in page.parent.glob("*.py"):
                if path != page:
                    self.assertIn(path.name, package.__doc__)


class SameModuleTest(unittest.TestCase):

    def test_both_paths_give_one_module(self):
        for old, new in ((gbbands, "bands"), (gb_chol_cache, "chol_cache")):
            path = "lisatools.globalfit.moves."
            self.assertIs(old, importlib.import_module(path + "gb." + new))
            self.assertIs(old, importlib.import_module(path + old.logger.name.split(".")[-1]))
            self.assertIs(old, getattr(gb, new))
        self.assertEqual(gbbands.logger.name, "lisatools.globalfit.moves.gbbands")
        self.assertEqual(gb_chol_cache.logger.name, "lisatools.globalfit.moves.gb_chol_cache")

    def test_a_pickle_from_before_can_be_read(self):
        """It names the class by its old path."""
        for module, name, klass in (("gbbands", "BandScheduler", gb.bands.BandScheduler),
                                    ("gb_chol_cache", "_CholCache", gb.chol_cache._CholCache),
                                    ("gbspecialstretch", "GBRankSession", gb.ranks.GBRankSession)):
            old = f"clisatools.globalfit.moves.{module}\n{name}\n.".encode()
            self.assertIs(pickle.loads(old), klass)


class OldPathTest(unittest.TestCase):

    def test_a_name_replaced_here_reaches_the_code(self):
        """``run_tempering`` and the vertical pass live in ``gb.tempering``; the
        function that reads the setting is called there by its name."""
        table = np.zeros((1, 3))
        move = gbs.GBSpecialStretchMove.__new__(gbs.GBSpecialStretchMove)
        census = {}
        for on, wanted in ((True, [1, 1]), (False, [0, 0])):
            with mock.patch.object(gbs, "_vert_all_rungs_on", lambda: on):
                self.assertIs(gb.tempering._vert_all_rungs_on, gbs._vert_all_rungs_on)
                move._vertical_note_wanted(census, table.astype(bool) | np.array([[0, 1, 0]], dtype=bool))
            self.assertEqual(census["wanted"].sum(axis=0).tolist(), wanted)
        self.assertNotIn("lambda", inspect.getsource(gb.tempering._vert_all_rungs_on))    # put back

    def test_a_replaced_name_is_replaced_and_put_back_in_every_file(self):
        for name in ("cp", "logger", "pin_main_device", "get_array_module", "GBSpecialBase"):
            with self.subTest(name):
                files = [p for p in gbs._PARTS if name in vars(p)]
                before = [vars(p)[name] for p in files]
                self.assertTrue(files)
                with mock.patch.object(gbs, name, "another"):
                    self.assertEqual({vars(p)[name] for p in files}, {"another"})
                for p, value in zip(files, before):
                    self.assertIs(vars(p)[name], value)

    def test_a_new_name_stays_here(self):
        with mock.patch.object(gbs, "only_here", 1, create=True):
            self.assertEqual([p for p in gbs._PARTS if "only_here" in vars(p)], [])
        self.assertFalse(hasattr(gbs, "only_here"))

    def test_every_name_of_the_files_is_here(self):
        for part in gbs._PARTS:
            own = [n for n, v in vars(part).items() if getattr(v, "__module__", None) == part.__name__]
            self.assertTrue(own, part.__name__)
            if part.__name__.endswith("moves.common"):       # these came from gb_chol_cache
                there = {n for n in own if vars(gb_chol_cache).get(n) is vars(part)[n]}
                self.assertEqual(there, {"_env_float", "_regrow", "_take_rows"})
                own = [n for n in own if n not in there]
            self.assertEqual([n for n in own if vars(gbs).get(n) is not vars(part)[n]], [])

    def test_every_function_finds_its_names_in_its_own_file(self):
        """A function that is moved without its import fails only when it runs."""
        old_faults = {"PriorTransformFn.transform_from_prior_basis": {"xp"},
                      "GBSpecialRJRefitMove.setup": {"vec_fit_gmm_min_bic"}}

        def codes(code):
            yield code
            for const in code.co_consts:
                if isinstance(const, types.CodeType):
                    yield from codes(const)

        looked_at, missing = 0, {}
        for part in (*gbs._PARTS, gbbands, gb_chol_cache):
            known = {*vars(part), *dir(builtins)}
            tree = compile(pathlib.Path(part.__file__).read_text(), part.__file__, "exec")
            for code in codes(tree):
                used = {i.argval for i in dis.get_instructions(code) if i.opname == "LOAD_GLOBAL"}
                looked_at += len(used)
                if used - known:
                    missing[code.co_qualname] = used - known
        self.assertGreater(looked_at, 2000)
        self.assertEqual(missing, old_faults)

    def test_no_method_is_defined_twice(self):
        """Then the order of the mixins cannot matter."""
        seen = {}
        for klass in gbs.GBSpecialBase.__mro__:
            if klass.__name__.endswith("Mixin") or klass is gbs.GBSpecialBase:
                for name in vars(klass):
                    if not name.startswith("__"):
                        self.assertNotIn(name, seen, f"{klass.__name__} and {seen.get(name)}")
                        seen[name] = klass.__name__
        self.assertEqual(seen["_run_in_model_repeats"], "InModelMixin")
        self.assertEqual(seen["_cached_get_buffer"], gb.workspace.WorkspaceMixin.__name__)
        self.assertEqual(seen["gf_serve"], gb.ranks.RanksMixin.__name__)

    def test_the_log_lines_keep_their_name(self):
        for part in gbs._PARTS:
            if "logger" in vars(part):
                self.assertEqual(part.logger.name, "lisatools.globalfit.moves.gbspecialstretch")


if __name__ == "__main__":
    unittest.main()

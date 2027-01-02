"""The register of the environment variables is complete, and the code reads through it."""

import ast
import importlib.util
import os
import pathlib
import re
import unittest
import warnings
from unittest import mock

from lisatools.globalfit.stock import base, erebor
from lisatools.utils import env_register as register
from tests.reference import env_page, env_reads

KINDS = (int, float, str, bool)
WRITE = "python -m tests.reference.env_reads"
#: a default that is worked out when the code runs
WORKED_OUT = re.compile(r"^<.*>$")


def _reads():
    return list(env_reads.reads(register=register))


def _launcher(name="launcher.sh.in"):
    with open(os.path.join(env_reads.ROOT, "scripts", "flagship", name)) as fh:
        return fh.read()


class CompleteTest(unittest.TestCase):
    maxDiff = None

    @classmethod
    def setUpClass(cls):
        cls.reads = _reads()
        cls.names = set(register._DEFAULTS)

    def _entries(self, name):
        """The entries that a name in the code stands for."""
        if name in register.REGISTER:
            return [register.REGISTER[name]]
        pattern = env_reads.matches(name)
        return [register.REGISTER[entry] for entry in
                dict.fromkeys(register._ENTRY[full] for full in self.names if pattern.match(full))]

    def test_every_variable_that_is_read_has_an_entry(self):
        old = {name for names in register.ENV_ALIASES.values() for name in names}
        missing = {f"{read.file}:{read.line}: {read.name}" for read in self.reads
                   if read.name not in old and not self._entries(read.name) and read.name != "{BRANCH}_{BRANCH}"}
        self.assertEqual(missing, set(), "write an entry in lisatools/utils/env_register.py")

    def test_every_entry_has_a_reader(self):
        read = {entry.name for r in self.reads for entry in self._entries(r.name)}
        texts = self._texts()
        unread = []
        for entry in register.REGISTER.values():
            if entry.package or entry.name in read:
                continue
            if entry.use == "launcher":
                if not re.search(rf"\b{entry.name}\b", _launcher()):
                    unread.append(entry.name)
            elif not any(name in texts for name in (entry.name, *entry.names())):
                unread.append(entry.name)
        self.assertEqual(unread, [], "nothing reads these: remove the entries")

    @staticmethod
    def _texts():
        """Every text in the code that is a name, for the names that a function gets from a list."""
        found = set()
        for folder, _, files in os.walk(os.path.join(env_reads.ROOT, "src", "lisatools")):
            for file in files:
                if file.endswith((".py", ".cu", ".cc", ".hh")) and file != "env_register.py":
                    with open(os.path.join(folder, file), errors="ignore") as fh:
                        found.update(re.findall(r"""["']([A-Z{][A-Z0-9_{}]{2,})["']""", fh.read()))
        return found

    def test_a_default_that_differs_from_the_register_is_noted_there(self):
        wrong = []
        for read in self.reads:
            entries = self._entries(read.name)
            if read.default in (None, "not set", "empty", "?", "<unset>") or not entries:  # the last two are only printed
                continue
            if all(entry.default is None and "Not set:" in entry.text for entry in entries):
                continue  # the text says what is taken then
            noted = {env_reads.as_text(value) for entry in entries
                     for value in (*entry.names().values(), *self._elsewhere(entry, read.file))}
            if WORKED_OUT.match(read.default):
                if read.name not in self.PASSED_ON:
                    wrong.append(f"{read.file}:{read.line}: {read.call}")
            elif read.default.split(" (")[0] not in noted:
                wrong.append(f"{read.file}:{read.line}: {read.call}; the register has {sorted(noted)}")
        self.assertEqual(wrong, [], "give `elsewhere` in the entry, or take the default of the register")

    #: The default is an argument of the function that reads the variable, and has the same value
    PASSED_ON = ("EMRI_DIRECT_NUM_M_LAYERS", "MAXLOGL_MAX_ITER", "MAXLOGL_TOL", "TOBS_TARGET", "GB_DEBUG_PLOT_BAND",
                 "GB_INMODEL_PROPOSAL", "VGB_INMODEL_PROPOSAL",
                 "{BRANCH}_DEBUG_DIR", "{BRANCH}_LADDER_TMAX_MIN", "{BRANCH}_RECORD_DH")

    @staticmethod
    def _elsewhere(entry, file):
        place = os.path.splitext(os.path.basename(file))[0]
        place = "compose" if place == "describe" else place  # one puts the run together, the other prints it
        value = next((value for where, value in entry.elsewhere.items() if where.split(",")[0] == place), ())
        return value if isinstance(value, tuple) else (value,)

    def test_every_other_default_in_the_register_is_still_there(self):
        gone = []
        for entry in register.REGISTER.values():
            for place in (where.split(",")[0] for where in entry.elsewhere):
                there = {read.default for read in self.reads
                         if os.path.splitext(os.path.basename(read.file))[0] == place and entry in self._entries(read.name)}
                for value in self._elsewhere(entry, place):
                    if env_reads.as_text(value) not in there and not any(WORKED_OUT.match(d or "") for d in there):
                        gone.append(f"{entry.name}: {value!r} in {place}; the code has {sorted(map(str, there))}")
        self.assertEqual(gone, [])

    def test_nothing_reads_the_environment_past_the_register(self):
        past = [f"{read.file}:{read.line}: {read.call}" for read in self.reads
                if re.match(r"(_?os\.)?environ(\.get\(|\[)", read.call) and not read.file.startswith(env_reads.GENERATED)]
        written = {"MOJITO_INFO_PATH", "GF_MONITOR_ADD_INFO", "CUDA_VISIBLE_DEVICES", "XLA_PYTHON_CLIENT_MEM_FRACTION",
                   "NUM_ITERATIONS"}
        past = [p for p in past if not any(name in p for name in written) or ".get(" in p]
        # the page of a run sets the style of its plots before it imports anything of lisatools
        self.assertEqual([p for p in past if "GF_MONITOR_USETEX" not in p], [],
                         "use read_env of lisatools.utils.env_register")

    def test_the_page_is_new(self):
        with open(env_page.PAGE) as fh:
            self.assertEqual(fh.read(), env_page.page(register), f"run {WRITE}")


class EntryTest(unittest.TestCase):
    def test_a_default_has_the_kind_of_its_entry(self):
        for entry in register.REGISTER.values():
            values = list(entry.names().values())
            for value in values:
                if value is not None and entry.kind in KINDS:
                    self.assertIs(type(value), entry.kind, entry.name)
                elif value is not None and entry.kind == register.FLAG:
                    self.assertIn(value, (0, 1), entry.name)
            self.assertIn(entry.use, env_page.USES, entry.name)
            self.assertTrue(entry.text.endswith("."), entry.name)

    def test_the_settings_fields_are_right(self):
        """The fields that take their default from a variable, against the names in the register."""
        fields = {}
        for folder, _, files in os.walk(os.path.join(env_reads.ROOT, "src", "lisatools", "globalfit")):
            for file in files:
                if file.endswith(".py"):
                    with open(os.path.join(folder, file)) as fh:
                        tree = ast.parse(fh.read())
                    for node in ast.walk(tree):
                        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value:
                            for call in ast.walk(node.value):
                                if isinstance(call, ast.Call) and ast.unparse(call.func) in (
                                        "env_default", "_env_optional_duration"):
                                    fields.setdefault(call.args[0].value, set()).add(node.target.id)
        for name, attributes in fields.items():
            entry = register.REGISTER[register._ENTRY[name]]
            self.assertEqual({entry.field.rsplit(".", 1)[-1]}, attributes, name)
        # set in another way than with env_default
        others = {"{BRANCH}_IDS", "{BRANCH}_FIXED_PARAMS", "SOURCE_TYPES", "GF_STAGE_TIMING", "VGB_SIGHET_INMODEL"}
        for entry in register.REGISTER.values():
            if entry.field and entry.name not in others:
                self.assertTrue(set(entry.names()) & set(fields), f"{entry.name} has no field")

    def test_the_attributes_in_the_page_exist(self):
        """``fit.gb.ntemps`` is an attribute of one of the ready-made fits."""
        names = ("all_sources", "blank", "full_year_combined", "gb_no_fg", "noise_sgwb", "noise_mojito", "vgb")
        with mock.patch.dict(os.environ, {"FIT_SGWB": "1"}):
            fits = [getattr(erebor, name)() for name in names]
        missing = []
        for entry in register.REGISTER.values():
            blocks, attribute = entry.field.split(".") if entry.field else ("", "")
            for block in entry.of if blocks == "{branch}" else blocks.split("|"):
                if block and not any(hasattr(getattr(fit, block.lower(), None), attribute) for fit in fits):
                    missing.append(f"{entry.name}: fit.{block.lower()}.{attribute}")
        self.assertEqual(missing, [])

    def test_it_needs_only_the_standard_library(self):
        with open(register.__file__) as fh:
            tree = ast.parse(fh.read())
        modules = {alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
        modules |= {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
        self.assertEqual(modules - {"__future__", "difflib", "os", "re", "typing"}, set())


class ReadTest(unittest.TestCase):
    def test_as_the_environment_gives_it(self):
        read = register.read_env
        for entry in register.REGISTER.values():
            for name, default in entry.names().items():
                expected = None if default is None else str(int(default) if isinstance(default, bool) else default)
                self.assertEqual(read(name, env={}), expected)
                self.assertEqual(read(name, env={name: " x "}), " x ")
                self.assertEqual(read(name, env={name: ""}), "")
        self.assertIsNone(read("GB_NTEMPS", None, env={}))
        self.assertEqual(read("NWALKERS", "16", env={}), "16")
        self.assertEqual(read("{BRANCH}_CHECK_LL_TOL", of="EMRI", env={}), "1.0")
        self.assertEqual(read("{BRANCH}_CHECK_LL_TOL", of="EMRI", env={"EMRI_CHECK_LL_TOL": "3"}), "3")

    def test_a_branch_of_the_user(self):
        self.assertEqual(register.read_env("{BRANCH}_DEBUG", of="MINE", env={}), "0")
        self.assertEqual(register.read_env("{BRANCH}_START_FACTOR", "1e-5", of="MINE", env={"MINE_START_FACTOR": "0"}), "0")
        with self.assertRaisesRegex(KeyError, "MINE_CHECK_LL_TOL"):  # the branches differ: the reader has to say it
            register.read_env("{BRANCH}_CHECK_LL_TOL", of="MINE", env={})

    def test_settings_fields(self):
        with mock.patch.dict(os.environ, clear=True):
            self.assertEqual(base.env_resolve("GB_NTEMPS"), 24)
            self.assertEqual(base.env_resolve("GB_NTEMPS", 2), 2)
            os.environ["GB_NTEMPS"] = "7"
            self.assertEqual(base.env_resolve("GB_NTEMPS", 2), 7)
            self.assertEqual(base.env_default("MY_OWN", 3, int)(), 3)
            with self.assertRaisesRegex(KeyError, "MY_OWN"):
                base.env_default("MY_OWN")()


class MisspeltTest(unittest.TestCase):
    def _warnings(self, **variables):
        others = {name: value for name, value in os.environ.items()  # MPI needs some of them to start
                  if not name.startswith(register.PREFIXES) and name not in register.REMOVED_ENV}
        with mock.patch.dict(os.environ, {**others, **variables}, clear=True), \
                mock.patch.object(base, "_REMOVED_ENV_WARNED", set()), \
                warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            base.warn_removed_env()
            base.warn_removed_env()
        return [str(w.message) for w in caught]

    def test_one_warning_with_the_nearest_names(self):
        self.assertEqual(self._warnings(GB_NTEMP="12"), [
            "GB_NTEMP='12' has no effect: lisatools does not know this variable. Did you mean GB_NTEMPS or "
            "VGB_NTEMPS or SGWB_NTEMPS?"])
        self.assertEqual(self._warnings(STAGE_XYZZY="1"), [
            "STAGE_XYZZY='1' has no effect: lisatools does not know this variable."])

    def test_no_warning_for_what_belongs_to_others_or_is_known(self):
        self.assertEqual(self._warnings(PATH="/bin", GBGPU_X="1", MYBRANCH_START_FACTOR="0", GB_NTEMPS="3",
                                        GF_NUM_ITER="3", GF_SEED_STORE="x", GB_SIGHET_FOLD_MAX_BYTES="5"), [])

    def test_the_variables_of_the_other_packages_are_known(self):
        """GBGPU and BBHx read some with names like ours. They must not count as misspelt."""
        pattern = re.compile(r"""(?:environ\.get|infomat_knob|getenv)\(\s*["']([A-Z][A-Z0-9_]+)["']""")
        for package in ("gbgpu", "bbhx"):
            spec = importlib.util.find_spec(package)
            if spec is None:
                continue
            read = set()
            for folder in spec.submodule_search_locations:
                for file in pathlib.Path(folder).rglob("*"):
                    if file.suffix in (".py", ".cu", ".cxx", ".cc", ".hh", ".hpp"):
                        read.update(pattern.findall(file.read_text(errors="ignore")))
            self.assertEqual({name for name in read if name.startswith(register.PREFIXES)} - set(register._DEFAULTS),
                             set(), f"{package}: write an entry with package={package!r}")

    def test_the_launchers_set_only_known_variables(self):
        folder = os.path.join(env_reads.ROOT, "scripts", "flagship")
        for file in ["launcher.sh.in", *(f for f in os.listdir(folder) if f.startswith("submit_gf_"))]:
            exports = set(re.findall(r"^\s*export ([A-Z][A-Z0-9_]*)=", _launcher(file), re.M))
            self.assertGreater(len(exports), 200, file)
            self.assertEqual(exports - set(register._DEFAULTS), set(), file)


if __name__ == "__main__":
    unittest.main()
